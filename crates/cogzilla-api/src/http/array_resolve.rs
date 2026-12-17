use crate::engine::TileEngine;
use crate::http::format::{StacAssetLike, data_band_count, widest_sample_type};
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::resolve_custom_lut;
use crate::http::stac::helpers::{expand_stac_asset_bidx, stac_entry_options};
use bytes::Bytes;
use cogzilla_tiler::OutputFormat;
use cogzilla_tiler::TilerError;
use cogzilla_tiler::array_type::ArrayRule;
use cogzilla_tiler::geotiff::GeoTiffWriteOptions;
use cogzilla_tiler::output::array as tiler_ar;
use hyper::Response;
use std::sync::Arc;
pub(super) type ArrayAsked = tiler_ar::ArrayAsked<ParsedQuery>;

#[allow(clippy::too_many_arguments)]
pub(super) fn finalize_route_output(
    data: Bytes,
    ct: &'static str,
    fmt: OutputFormat,
    jxl_kind: Option<cogzilla_tiler::output::select::ScientificJxlKind>,
    auto_fmt: bool,
    out_w: u32,
    out_h: u32,
    bbox: [f64; 4],
    epsg: u16,
    jpeg_quality: u8,
    return_mask: bool,
    nodata: Option<&str>,
    tiff_options: GeoTiffWriteOptions,
) -> Result<(Bytes, &'static str), TilerError> {
    let grid = cogzilla_tiler::output::finalize::FinalGrid {
        width: out_w,
        height: out_h,
        bbox,
        epsg,
        return_mask,
        tiff_options,
    };
    let dst = cogzilla_tiler::output::finalize::FinalDestination::from_route_output(
        ct,
        fmt,
        jxl_kind,
        auto_fmt,
        grid,
        jpeg_quality,
        nodata,
    )?;
    let input = if auto_fmt {
        cogzilla_tiler::output::finalize::StagedInput::Rgba8 {
            bytes: data,
            width: out_w,
            height: out_h,
        }
    } else {
        cogzilla_tiler::output::finalize::StagedInput::from_output_format(
            data, fmt, ct, out_w, out_h,
        )
    };
    cogzilla_tiler::output::finalize::finalize_staged(input, dst)
}
pub(super) fn array_asked(pq: &ParsedQuery, last: Option<&&str>) -> Option<ArrayAsked> {
    let folded;
    let pq = if pq.asset_exprs.is_empty() {
        pq
    } else {
        let names: Vec<_> = pq
            .assets
            .iter()
            .map(|a| a.split('|').next().unwrap_or(a).to_string())
            .collect();
        let (expr, stages) = tiler_ar::fold_asset_math_expr(
            stac_entry_options(pq, &names)
                .into_iter()
                .map(|(o, _)| o)
                .collect(),
            pq.expr_raw.clone(),
        );
        folded = ParsedQuery {
            expr_raw: Some(expr),
            asset_math_stages: Some(stages),
            asset_exprs: Default::default(),
            ..pq.clone()
        };
        &folded
    };
    tiler_ar::build_array_asked(
        pq,
        last,
        pq.assets.clone(),
        pq.expr_raw.clone(),
        pq.return_mask,
        pq.asset_math_stages.clone(),
        pq.nodata,
        pq.format_param.as_deref(),
    )
}

pub(super) fn shown_array(
    pq: &ParsedQuery,
    first: Option<&cogzilla_tiler::OpenedCog>,
    data: &[u8],
) -> Result<Option<Bytes>, TilerError> {
    if cogzilla_tiler::output::select::is_geotiff(data) {
        return tiler_ar::rescale_expression_geotiff(
            data,
            &pq.numeric_rescales()?,
            pq.return_mask,
            pq.geotiff_write_options(),
        )
        .ok_or_else(|| TilerError::Internal("failed to rescale staged GeoTIFF".into()))
        .map(Some);
    }
    let spec = tiler_ar::ShownPaintSpec {
        return_mask: pq.return_mask,
        colormap: pq.colormap,
        has_expr: pq.expr_raw.is_some() || !pq.asset_exprs.is_empty(),
        has_rescale: !pq.rescale.is_empty(),
        rescale_ranges: pq.numeric_rescales().unwrap_or_default(),
        color_formula: pq.color_formula.as_deref(),
    };
    Ok(tiler_ar::shown_array_bytes(
        &spec,
        data,
        |req| match first {
            Some(f) => resolve_custom_lut(pq, f, req).ok(),
            None => pq
                .custom_colormap_json
                .as_deref()
                .map(|j| {
                    cogzilla_tiler::plan::dims::parse_custom_colormap(
                        j,
                        !pq.rescale.is_empty(),
                        cogzilla_tiler::plan::dims::colormap_json_kind(
                            pq.colormap_type_linear,
                            pq.colormap_space,
                        ),
                    )
                })
                .transpose()
                .ok()
                .map(Option::flatten),
        },
    ))
}

async fn resolve_shown(
    engine: &TileEngine,
    asked: ArrayAsked,
    cogs: &[Arc<cogzilla_tiler::OpenedCog>],
    slot_bands: Option<&[u16]>,
) -> ArrayAsked {
    let ArrayAsked::Shown(mut pq) = asked else {
        return asked;
    };
    if pq.has_percentile_rescale() && !cogs.is_empty() {
        let db = if cogs.len() > 1 {
            cogs.len() as u16
        } else {
            data_band_count(cogs[0].index.full_res())
        };
        let _ = crate::stats::auto_rescale::resolve_cog_rescale(
            engine,
            &mut pq,
            cogs,
            slot_bands,
            db,
            widest_sample_type(cogs),
        )
        .await;
    }
    ArrayAsked::Shown(pq)
}
fn apply_asked<A: StacAssetLike>(
    asked: ArrayAsked,
    assets: &[A],
    expr: Option<&str>,
    data: Bytes,
) -> Result<Bytes, TilerError> {
    tiler_ar::apply_array_asked(
        Some(asked),
        assets,
        expr,
        data,
        ParsedQuery::geotiff_write_options,
        shown_array,
    )
}
/// Producer-owned predicate deciding whether an encoded response is a staged array candidate
/// for [`ArrayAsked`] retyping/painting (eliminating post-render `may_be_f32_array` byte
/// sniffing; #3388).
#[inline]
pub(super) fn is_array_retype_candidate(fmt: OutputFormat, ct: &str) -> bool {
    if ct == cogzilla_tiler::output::select::GEOTIFF_CONTENT_TYPE {
        true
    } else if ct == "application/x-binary" || ct == "application/x-npy" {
        fmt == OutputFormat::Npy
    } else {
        false
    }
}

/// Apply typed-array retyping directly against the ALREADY-OPENED `cogs` from the same render,
/// eliminating post-render source reopens and A->B metadata drift (#3352, #3388).
///
/// For `<f4` `.npy` bodies whose target dtype is already [`cogzilla_raster::SampleType::Float32`],
/// the underlying retyper operates in place on uniquely owned `Bytes` (or zero-copy when shared
/// and already bit-identical) rather than allocating a second full-frame buffer.
pub(super) async fn cog_array_in_its_type_opened(
    engine: &TileEngine,
    asked: Option<ArrayAsked>,
    cogs: &[Arc<cogzilla_tiler::OpenedCog>],
    fmt: OutputFormat,
    ct: &str,
    data: Bytes,
) -> Result<Bytes, TilerError> {
    if !is_array_retype_candidate(fmt, ct) {
        return Ok(data);
    }
    let Some(asked) = asked else {
        return Ok(data);
    };
    apply_asked(
        resolve_shown(engine, asked, cogs, None).await,
        cogs,
        None,
        data,
    )
}

/// Apply typed-array retyping directly against the ALREADY-OPENED STAC assets from the same
/// render, with zero post-render source opens or byte-sniffing (#3388).
pub(super) async fn stac_array_in_its_type_opened(
    engine: &TileEngine,
    asked: Option<ArrayAsked>,
    opened: &super::stac::helpers::StacOpenedForRender,
    fmt: OutputFormat,
    ct: &str,
    data: Bytes,
) -> Result<Bytes, TilerError> {
    if !is_array_retype_candidate(fmt, ct) {
        return Ok(data);
    }
    let Some(asked) = asked else {
        return Ok(data);
    };
    if opened.logical_assets.is_empty() {
        return asked.fallback(data, ParsedQuery::geotiff_write_options);
    }
    let rw = opened.raw_rewritten_expr.as_deref();
    let mut asked = match opened.single_names.as_deref() {
        Some(names) => asked.remap_staged_if_needed(names),
        None => asked,
    };
    let is_geotiff_dest = ct == cogzilla_tiler::output::select::GEOTIFF_CONTENT_TYPE;
    if let ArrayAsked::Typed(ArrayRule::Data { unscale: false, .. }, _, None, false, None, None, pq) =
        &mut asked
        && let Some(names) = &opened.single_names
        && opened.logical_assets.len() > 1
        && !is_geotiff_dest
    {
        // Match the renderer's logical slots before applying the global bidx.
        let (expanded, _) = expand_stac_asset_bidx(
            pq,
            names,
            opened.logical_assets.clone(),
            opened.raw_rewritten_expr.clone(),
            true,
        )?;
        return apply_asked(asked, &expanded, rw, data);
    }
    let asked = match asked {
        ArrayAsked::Shown(mut pq)
            if pq.has_percentile_rescale()
                && opened.logical_assets.iter().all(|a| a.as_cog().is_some()) =>
        {
            let cogs: Vec<_> = opened
                .logical_assets
                .iter()
                .filter_map(|a| a.as_cog().cloned())
                .collect();
            let expanded = match &opened.single_names {
                Some(names) => expand_stac_asset_bidx(
                    &mut pq,
                    names,
                    cogs,
                    opened.raw_rewritten_expr.clone(),
                    true,
                )
                .ok(),
                None => {
                    if let Some(r) = rw {
                        pq.expr_raw = Some(r.to_string());
                    }
                    Some((cogs, opened.expanded.slot_bands.clone()))
                }
            };
            if let Some((exp, sb)) = expanded {
                return apply_asked(
                    resolve_shown(engine, ArrayAsked::Shown(pq), &exp, sb.as_deref()).await,
                    &exp,
                    rw,
                    data,
                );
            }
            ArrayAsked::Shown(pq)
        }
        other => other,
    };
    apply_asked(asked, &opened.logical_assets, rw, data)
}
#[allow(clippy::too_many_arguments)]
pub(super) async fn mosaic_array_in_its_type(
    engine: &TileEngine,
    asked: Option<ArrayAsked>,
    urls: &[String],
    sel: cogzilla_tiler::Selection,
    fmt: OutputFormat,
    ct: &str,
    data: Bytes,
    headers: Option<&cogzilla_tiler::mosaic::render_ops::MosaicHeaders>,
) -> Result<Bytes, TilerError> {
    if !is_array_retype_candidate(fmt, ct) {
        return Ok(data);
    }
    tiler_ar::apply_mosaic_array_asked(
        asked,
        urls,
        sel,
        data,
        |cap| async move {
            let mut cogs = Vec::with_capacity(cap);
            if let Some(headers) = headers {
                cogs.extend(urls.iter().filter_map(|url| headers.get(url)?.ok()));
            } else {
                for url in urls.iter().take(cap) {
                    if let Ok(cog) = engine.store.open_uri(url).await {
                        cogs.push(cog);
                    }
                }
            }
            cogs
        },
        ParsedQuery::geotiff_write_options,
        shown_array,
    )
    .await
}
pub(super) fn geotiff_stage_options(
    pq: &ParsedQuery,
    fmt: OutputFormat,
    ct: &str,
    will_retype: bool,
) -> GeoTiffWriteOptions {
    cogzilla_tiler::output::finalize::geotiff_stage_options(
        pq.geotiff_write_options(),
        fmt,
        ct,
        will_retype,
    )
}
pub(super) fn attach_x_assets<B>(resp: &mut Response<B>, assets: &[String]) {
    attach_redacted(resp, "x-assets", assets);
}
#[cfg(test)]
pub(super) fn attach_x_failed_assets<B>(resp: &mut Response<B>, failed: &[String]) {
    attach_redacted(resp, "x-failed-assets", failed);
}
fn attach_redacted<B>(resp: &mut Response<B>, name: &'static str, items: &[String]) {
    if resp.status().is_success()
        && let Some(j) = crate::api::format_redacted_asset_header(items)
        && let Ok(hv) = hyper::header::HeaderValue::from_str(&j)
    {
        resp.headers_mut().insert(name, hv);
    }
}

#[cfg(test)]
mod tests;
