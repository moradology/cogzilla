//! Thin HTTP adapter over [`cogzilla_tiler::stac::tile_helpers`].

use bytes::Bytes;
use cogzilla_tiler::deps::kernel::{ColorFormula, CustomColormap, OutputFormat, ResampleMode};
use cogzilla_tiler::RenderStyle;
use crate::engine::{EngineError, TileEngine};
use crate::http::format::{StacAssetLike, item_stack_names};
use crate::http::ogc::{compile_stats_parts, reads_type};
use crate::http::parsing::parse_wxh_ext;
use crate::http::query::ParsedQuery;
use crate::stats::PolygonMask;
use std::sync::Arc;
use cogzilla_tiler::stac::tile_helpers;


pub(super) use cogzilla_tiler::stac::tile_helpers::{
    expression_parts, names_in_expression, occurrences,
};

pub(super) fn stac_zarr_slot_opts(pq: &ParsedQuery, names: &[String]) -> Vec<crate::stac::StacZarrSlotOpts> {
    let to_opt = |e: &super::query::AssetEntry| crate::stac::StacZarrSlotOpts {
        variable: e.variable.clone(),
        group: e.group.clone(),
        sel: e.sel.clone(),
        bidx_0based: e.bands.as_ref().and_then(|b| b.first()).map(|&v| u64::from(v.saturating_sub(1))),
    };
    if pq.asset_entries.len() == names.len() && pq.asset_entries.iter().zip(names).all(|(e, n)| &e.name == n) {
        return pq.asset_entries.iter().map(to_opt).collect();
    }
    names.iter().map(|name| pq.asset_entries.iter().find(|e| &e.name == name).map(to_opt).unwrap_or_default()).collect()
}

fn stac_asset_expr_nth<'a>(pq: &'a ParsedQuery, asset_name: &str, nth: usize) -> Option<&'a str> {
    let mut of_it = pq.asset_exprs.iter().filter(|(n, _)| n == asset_name).map(|(_, e)| e.as_str());
    let last = of_it.clone().next_back();
    of_it.nth(nth).or(last)
}

pub(super) fn stac_entry_options(pq: &ParsedQuery, names: &[String]) -> Vec<(Option<String>, Option<Vec<u16>>)> {
    if pq.asset_entries.len() == names.len() && pq.asset_entries.iter().zip(names).all(|(e, n)| &e.name == n) {
        return pq.asset_entries.iter().map(|e| {
            let named = || pq.asset_bidx_by_name.iter().find(|(n, _)| n == &e.name).map(|(_, b)| b.clone());
            (e.expression.clone(), e.bands.clone().or_else(named))
        }).collect();
    }
    names.iter().zip(occurrences(names)).map(|(name, nth)| {
        (stac_asset_expr_nth(pq, name, nth).map(str::to_string), stac_asset_selected_bands(pq, name).map(<[u16]>::to_vec))
    }).collect()
}

pub(super) fn expand_stac_asset_bidx<A: StacAssetLike>(
    pq: &mut ParsedQuery,
    names: &[String],
    cogs: Vec<A>,
    rewritten: Option<String>,
    read_names: bool,
) -> Result<(Vec<A>, Option<Vec<u16>>), EngineError> {
    let original = pq.expr_raw.take();
    let options = stac_entry_options(pq, names);
    let band_counts: Vec<u16> = cogs.iter().map(StacAssetLike::asset_band_count).collect();
    let sample_types: Vec<cogzilla_tiler::deps::raster::SampleType> = cogs.iter().map(StacAssetLike::asset_sample_type).collect();
    let plan = tile_helpers::expand_stac_asset_bidx_plan(
        names, &band_counts, &sample_types, &options, original, rewritten,
        pq.asset_as_band, pq.unscale, pq.bidx.is_empty(), read_names,
    )?;
    pq.expr_raw = plan.expr_raw;
    if plan.band_math_type.is_some() { pq.band_math_type = plan.band_math_type; }
    if plan.clear_asset_exprs { pq.asset_exprs.clear(); }
    if plan.clear_asset_bidx { pq.asset_bidx.clear(); }
    if plan.clear_bidx { pq.bidx.clear(); } else if let Some(bidx) = plan.override_bidx { pq.bidx = bidx; }
    let Some(slots) = plan.expanded_slots else { return Ok((cogs, None)); };
    let (expanded_cogs, slot_bands): (Vec<_>, Vec<_>) = slots.into_iter().map(|(i, b)| (cogs[i].clone(), b)).unzip();
    Ok((expanded_cogs, Some(slot_bands)))
}

pub(super) type StacStatsBandMathResult<A> =
    (Vec<A>, Option<Vec<u16>>, Option<cogzilla_tiler::statistics::options::CompiledStatsParts>);

pub(super) fn stac_stats_band_math<A: StacAssetLike>(
    pq: &ParsedQuery,
    names: &[String],
    cogs: Vec<A>,
    rewritten_expr: Option<String>,
    on_stac: bool,
) -> Result<StacStatsBandMathResult<A>, EngineError> {
    let options = stac_entry_options(pq, names);
    if rewritten_expr.is_none() && options.iter().all(|(own, _)| own.is_none()) {
        return Ok((cogs, None, None));
    }
    let counts: Vec<u16> = cogs.iter().map(StacAssetLike::asset_band_count).collect();
    let stack_names = item_stack_names(names, &counts, &options, pq.asset_as_band);
    let one_band_each = counts.iter().all(|&c| c == 1) && options.iter().all(|(own, sel)| own.is_none() && sel.is_none());
    let (mut slot_bands, mut expanded) = (None, None);
    let (cogs, expr) = if one_band_each {
        (cogs, rewritten_expr.unwrap_or_default())
    } else {
        let mut stacked = pq.clone();
        let (cogs, slots) = expand_stac_asset_bidx(&mut stacked, names, cogs, rewritten_expr, on_stac)?;
        slot_bands = slots;
        let expr = stacked.expr_raw.clone().unwrap_or_default();
        expanded = Some(stacked);
        (cogs, expr)
    };
    let described = tile_helpers::describe_stac_stats_expr_parts(
        names, stack_names, pq.expr_raw.as_deref(), &expr, on_stac,
    )?;
    let compiled = compile_stats_parts(expanded.as_ref().unwrap_or(pq), described, Some(reads_type(&cogs)))?;
    Ok((cogs, slot_bands, Some(compiled)))
}

pub(super) struct StacBboxRenderSpec<'a> {
    pub(super) slot_bands: Option<&'a [u16]>,
    pub(super) bbox: [f64; 4],
    pub(super) dst_crs: &'a cogzilla_tiler::deps::proj::CrsModel,
    pub(super) native_preview: bool,
    pub(super) out_w: u32,
    pub(super) out_h: u32,
    pub(super) poly_mask: Option<&'a PolygonMask>,
    pub(super) bands: &'a RenderStyle,
    pub(super) resample: ResampleMode,
    pub(super) fmt: OutputFormat,
    pub(super) nodata: Option<f64>,
    pub(super) custom_lut: Option<&'a CustomColormap>,
    pub(super) cf: Option<&'a ColorFormula>,
    pub(super) return_mask: bool,
    pub(super) unscale: bool,
    pub(super) ortho: &'a cogzilla_tiler::ortho::OrthoOptions,
}

pub(super) async fn render_stac_bbox_opt_with_ortho(
    engine: &TileEngine,
    cogs: &[Arc<cogzilla_tiler::deps::io::OpenedCog>],
    spec: &StacBboxRenderSpec<'_>,
) -> Result<Bytes, EngineError> {
    tile_helpers::render_stac_bbox_opt_with_ortho(
        &engine.tiler,
        cogs,
        spec.slot_bands,
        &cogzilla_tiler::bbox::BboxRenderRequest {
            bbox: spec.bbox,
            dst_crs: spec.dst_crs,
            native_preview: spec.native_preview,
            width: spec.out_w,
            height: spec.out_h,
            poly_mask: spec.poly_mask,
            style: spec.bands,
            resample: spec.resample,
            format: spec.fmt,
            nodata_override: spec.nodata,
            custom_lut: spec.custom_lut,
            color_formula: spec.cf,
            return_mask: spec.return_mask,
            unscale: spec.unscale,
            ortho: spec.ortho,
        },
    )
    .await
}

pub(super) fn resolve_bbox_dst_crs(pq: &ParsedQuery) -> Option<(cogzilla_tiler::deps::proj::CrsModel, u16)> {
    pq.dst_crs.clone().or_else(|| pq.coord_crs.clone().zip(pq.coord_crs_epsg))
}

pub(super) fn stac_asset_selected_bands<'a>(pq: &'a ParsedQuery, asset_name: &str) -> Option<&'a [u16]> {
    pq.asset_bidx.iter().find(|(n, _)| n == asset_name).map(|(_, bands)| bands.as_slice())
}

pub(super) type ParsedDimsAndExt<'a> = (Option<(u32, u32)>, Option<&'a str>);

pub(super) fn parse_dims_and_ext<'a>(dims_ext_opt: Option<&'a str>, fallback_ext: Option<&'a str>) -> Result<ParsedDimsAndExt<'a>, EngineError> {
    match dims_ext_opt {
        Some(de) => { let (w, h, e) = parse_wxh_ext(de).map_err(|err| EngineError::BadRequest(err.to_string()))?; Ok((Some((w, h)), e)) }
        None => Ok((None, fallback_ext)),
    }
}
