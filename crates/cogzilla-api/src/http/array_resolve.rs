use crate::engine::TileEngine;
use crate::http::format::{StacAssetLike, data_band_count, may_be_f32_array, widest_sample_type};
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::{CogSource, resolve_custom_lut};
use crate::http::stac::helpers::{expand_stac_asset_bidx, stac_entry_options};
use crate::stac::StacSource;
use bytes::Bytes;
use cogzilla_tiler::OutputFormat;
use cogzilla_tiler::TilerError;
use cogzilla_tiler::array_type::ArrayRule;
use cogzilla_tiler::geotiff::GeoTiffWriteOptions;
use cogzilla_tiler::output::array as tiler_ar;
use hyper::Response;
use std::sync::Arc;
pub(super) type ArrayAsked = tiler_ar::ArrayAsked<ParsedQuery>;
pub(super) use cogzilla_tiler::output::finalize::{
    try_finalize_image_output, try_finalize_image_output_with_nodata,
};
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
pub(super) async fn cog_array_in_its_type(
    engine: &TileEngine,
    asked: Option<ArrayAsked>,
    source: CogSource<'_>,
    data: Bytes,
) -> Result<Bytes, TilerError> {
    let Some(asked) = asked.filter(|_| may_be_f32_array(&data)) else {
        return Ok(data);
    };
    let Ok(cogs) = source
        .open(engine, asked.shown_nodata(|pq| pq.nodata), None, None)
        .await
    else {
        return asked.fallback(data, ParsedQuery::geotiff_write_options);
    };
    apply_asked(
        resolve_shown(engine, asked, &cogs, None).await,
        &cogs,
        None,
        data,
    )
}
pub(super) async fn stac_items_array_in_its_type(
    engine: &TileEngine,
    asked: Option<ArrayAsked>,
    items: &[Arc<crate::stac::StacItem>],
    data: Bytes,
) -> Result<Bytes, TilerError> {
    let Some(asked) = asked.filter(|_| may_be_f32_array(&data)) else {
        return Ok(data);
    };
    let (pq_ref, expr, nodata) = asked.expr_and_nodata(|pq| pq.expr_raw.clone(), |pq| pq.nodata);
    let open_opts = pq_ref.stac_zarr_open_opts(nodata, true);
    let resolved = match items {
        [] => None,
        [item] => match crate::stac::select_stac_asset_names(item, &pq_ref.assets, expr.as_deref())
        {
            Ok(names) => crate::stac::resolve_stac_assets_poly(
                engine,
                item,
                &pq_ref.assets,
                &super::stac::helpers::stac_zarr_slot_opts(pq_ref, &names),
                expr.as_deref(),
                &open_opts,
            )
            .await
            .ok()
            .map(|(names, res, rw)| (res.into_raster_assets(), rw, None, Some(names))),
            Err(_) => None,
        },
        _ => match crate::stac::plan_multi_epoch_stac(
            items,
            &pq_ref.asset_entries,
            &pq_ref.asset_bidx_by_name,
            expr.as_deref(),
            &pq_ref.bidx,
        ) {
            Ok(plan) => {
                match crate::stac::open_multi_epoch_assets(engine, items, &plan, &open_opts).await {
                    Ok(res) => crate::stac::finalize_multi_epoch_expr(
                        items,
                        &plan,
                        res.as_polymorphic(),
                        expr.as_deref(),
                        pq_ref.asset_as_band,
                    )
                    .ok()
                    .map(|(exp, sb, rw, _)| (exp, rw, sb, None)),
                    Err(_) => None,
                }
            }
            Err(_) => None,
        },
    };
    let Some((assets, rw, sb, names_opt)) = resolved else {
        return asked.fallback(data, ParsedQuery::geotiff_write_options);
    };
    let mut asked = match names_opt.as_deref() {
        Some(names) => asked.remap_staged_if_needed(names),
        None => asked,
    };
    if let ArrayAsked::Typed(ArrayRule::Data { unscale: false, .. }, _, None, false, None, None, pq) =
        &mut asked
        && let Some(names) = &names_opt
        && assets.len() > 1
        && !cogzilla_tiler::output::select::is_geotiff(&data)
    {
        // Match the renderer's logical slots before applying the global bidx.
        let (expanded, _) = expand_stac_asset_bidx(pq, names, assets, rw.clone(), true)?;
        return apply_asked(asked, &expanded, rw.as_deref(), data);
    }
    let asked = match asked {
        ArrayAsked::Shown(mut pq)
            if pq.has_percentile_rescale() && assets.iter().all(|a| a.as_cog().is_some()) =>
        {
            let cogs: Vec<_> = assets.iter().filter_map(|a| a.as_cog().cloned()).collect();
            let expanded = match names_opt {
                Some(names) => expand_stac_asset_bidx(&mut pq, &names, cogs, rw.clone(), true).ok(),
                None => {
                    if let Some(ref r) = rw {
                        pq.expr_raw = Some(r.clone());
                    }
                    Some((cogs, sb))
                }
            };
            if let Some((exp, sb)) = expanded {
                return apply_asked(
                    resolve_shown(engine, ArrayAsked::Shown(pq), &exp, sb.as_deref()).await,
                    &exp,
                    rw.as_deref(),
                    data,
                );
            }
            ArrayAsked::Shown(pq)
        }
        other => other,
    };
    apply_asked(asked, &assets, rw.as_deref(), data)
}
pub(super) async fn mosaic_array_in_its_type(
    engine: &TileEngine,
    asked: Option<ArrayAsked>,
    urls: &[String],
    sel: cogzilla_tiler::Selection,
    data: Bytes,
    headers: Option<&cogzilla_tiler::mosaic::render_ops::MosaicHeaders>,
) -> Result<Bytes, TilerError> {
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
pub(super) async fn cog_tile_in_its_type(
    engine: &TileEngine,
    asked: Option<ArrayAsked>,
    source: CogSource<'_>,
    rendered: impl std::future::Future<
        Output = Result<(Bytes, &'static str, Option<String>), TilerError>,
    >,
) -> Result<(Bytes, &'static str, Option<String>), TilerError> {
    tiler_ar::tile_in_its_type(rendered, |data| {
        cog_array_in_its_type(engine, asked, source, data)
    })
    .await
}
pub(super) async fn stac_source_array_in_its_type(
    engine: &TileEngine,
    asked: Option<ArrayAsked>,
    source: &StacSource,
    data: Bytes,
) -> Result<Bytes, TilerError> {
    let Some(asked) = asked.filter(|_| may_be_f32_array(&data)) else {
        return Ok(data);
    };
    match source.load_epochs(engine).await {
        Ok(items) => stac_items_array_in_its_type(engine, Some(asked), &items, data).await,
        Err(_) => asked.fallback(data, ParsedQuery::geotiff_write_options),
    }
}
pub(super) async fn stac_tile_in_its_type(
    engine: &TileEngine,
    asked: Option<ArrayAsked>,
    source: StacSource,
    rendered: impl std::future::Future<
        Output = Result<(Bytes, &'static str, Option<String>), TilerError>,
    >,
) -> Result<(Bytes, &'static str, Option<String>), TilerError> {
    tiler_ar::tile_in_its_type(rendered, |data| async move {
        stac_source_array_in_its_type(engine, asked, &source, data).await
    })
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
