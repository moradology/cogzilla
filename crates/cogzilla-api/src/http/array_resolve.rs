use crate::engine::TileEngine;
use crate::http::format::StacAssetLike;
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::resolve_custom_lut;
use crate::http::stac::helpers::stac_entry_options;
use bytes::Bytes;
use cogzilla_tiler::OutputFormat;
use cogzilla_tiler::TilerError;
use cogzilla_tiler::geotiff::GeoTiffWriteOptions;
use cogzilla_tiler::output::array::{self as tiler_ar, ShownProduct, StagedTypingInput};
use hyper::Response;
use std::sync::Arc;
pub(super) type ArrayAsked = tiler_ar::ArrayAsked<ParsedQuery>;
pub(super) use cogzilla_tiler::output::finalize::{
    ArrayProduct, try_finalize_array_product_with_nodata, try_finalize_image_output,
    try_finalize_image_output_with_nodata,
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

pub(super) fn shown_array_product(
    pq: &ParsedQuery,
    first: Option<&cogzilla_tiler::OpenedCog>,
    product: ShownProduct<'_>,
) -> Result<Option<Bytes>, TilerError> {
    match product {
        ShownProduct::StagedTiff(data) => tiler_ar::rescale_expression_geotiff(
            data,
            &pq.numeric_rescales()?,
            pq.return_mask,
            pq.geotiff_write_options(),
        )
        .ok_or_else(|| TilerError::Internal("failed to rescale staged GeoTIFF".into()))
        .map(Some),
        ShownProduct::StagedF32Npy(data) => {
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
    }
}

/// Legacy byte-sniffing shown painter used only by `mosaic_array_in_its_type` until Part B (#3402).
pub(super) fn shown_array(
    pq: &ParsedQuery,
    first: Option<&cogzilla_tiler::OpenedCog>,
    data: &[u8],
) -> Result<Option<Bytes>, TilerError> {
    let product = if cogzilla_tiler::output::select::is_geotiff(data) {
        ShownProduct::StagedTiff(data)
    } else {
        ShownProduct::StagedF32Npy(data)
    };
    shown_array_product(pq, first, product)
}

/// Apply typed-array retyping synchronously against the ALREADY-OPENED `cogs` and
/// already-resolved `resolved_pq` from the same render, with zero source opens or header
/// sniffing (#3402).
pub(super) fn cog_array_product_in_its_type(
    asked: Option<ArrayAsked>,
    resolved_pq: &ParsedQuery,
    cogs: &[Arc<cogzilla_tiler::OpenedCog>],
    product: ArrayProduct,
) -> Result<Bytes, TilerError> {
    tiler_ar::apply_array_product(
        asked,
        Some(resolved_pq),
        cogs,
        None,
        None,
        product,
        ParsedQuery::geotiff_write_options,
        shown_array_product,
    )
}

/// Apply typed-array retyping synchronously against the ALREADY-OPENED STAC expanded assets
/// (carrying both pre-expansion `staged_sample_types`/`selection_opts` for staged band math and
/// post-expansion `assets` for per-band fills & nodata agreement) and already-resolved
/// `resolved_pq`, with zero STAC reloads, zero asset opens, and zero header sniffing (#3402).
pub(super) fn stac_array_product_in_its_type<A: StacAssetLike>(
    asked: Option<ArrayAsked>,
    resolved_pq: &ParsedQuery,
    assets: &[A],
    staged_sample_types: &[cogzilla_tiler::SampleType],
    selection_opts: &[(Option<String>, Option<Vec<u16>>)],
    rewritten_expr: Option<&str>,
    product: ArrayProduct,
) -> Result<Bytes, TilerError> {
    let own_exprs: Vec<Option<String>> =
        selection_opts.iter().map(|(own, _)| own.clone()).collect();
    let staged = (!staged_sample_types.is_empty()).then_some(StagedTypingInput {
        sample_types: staged_sample_types,
        own_exprs: &own_exprs,
    });
    tiler_ar::apply_array_product(
        asked,
        Some(resolved_pq),
        assets,
        staged,
        rewritten_expr,
        product,
        ParsedQuery::geotiff_write_options,
        shown_array_product,
    )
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
