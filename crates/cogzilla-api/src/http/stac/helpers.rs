//! Thin `/stac/*` asset-resolution, bounds, and multi-epoch planning glue over [`cogzilla_tiler::stac`].

use super::StacRouteMode;
use crate::stac::{EpochFootprintMode, ResolvedAssets, StacRasterAsset, select_stac_asset_names};
use bytes::Bytes;
use cogzilla_tiler::deps::kernel::ResampleMode;
use cogzilla_tiler::RenderStyle;
use cogzilla_tiler::metadata::build_cog_info_with_ortho;
use crate::engine::{EngineError, TileEngine};
use crate::http::band_request::{BboxDimsQuery, aspect_preserving_dims, resolve_bbox_query_dims_with_ortho, resolve_resample};
use crate::http::format::{StacAssetLike, item_stack_names};
use crate::http::geo::dataset_native_crs_and_bounds_with_ortho;
use crate::http::ogc::{
    OutputStyleSpec, build_resolved_style_for_output, build_style_for_output, compile_stats_parts,
    reads_type,
};
use crate::http::parsing::{apply_info_bounds_crs_with_native, parse_wxh_ext, resolve_query_dims};
use crate::http::query::ParsedQuery;
use crate::stac::{StacItem, StacSource};
use cogzilla_tiler::stac::tile_helpers;
use std::sync::Arc;
use cogzilla_tiler::stac::route_ops::{ResolvedMultiEpoch, ResolvedStacExpanded, ResolvedStacRaw};
use cogzilla_tiler::stac::server_helpers::check_epoch_bounds_overlap;
use cogzilla_tiler::stac::server_ops::compute_epochs_wgs84_bounds_native;
use cogzilla_tiler::stac::server_render::target_grid_asset_index;
use cogzilla_tiler::{CogReader, DatasetReader, RenderPath, RenderPlan, StacReader};
use cogzilla_tiler::deps::tms::GeoBox;

use crate::stac::resolve_stac_assets_poly;
use crate::http::query::AssetEntry;

fn stac_slots<'a>(pq: &'a ParsedQuery, names: &'a [String]) -> impl Iterator<Item = (Option<&'a AssetEntry>, Option<&'a Vec<u16>>)> {
    use std::collections::{HashMap, VecDeque};
    let mut entries = HashMap::<_, VecDeque<_>>::new();
    for entry in &pq.asset_entries {
        entries.entry(&entry.name).or_default().push_back(entry);
    }
    names.iter().map(move |name| {
        let entry = entries.get_mut(name).and_then(VecDeque::pop_front);
        let bands = entry.and_then(|e| e.bands.as_ref())
            .or_else(|| pq.asset_bidx_by_name.iter().find(|(n, _)| n == name).map(|(_, b)| b));
        (entry, bands)
    })
}

pub(in crate::http) fn stac_zarr_slot_opts(pq: &ParsedQuery, names: &[String]) -> Vec<crate::stac::StacZarrSlotOpts> {
    stac_slots(pq, names).map(|(entry, bands)| crate::stac::StacZarrSlotOpts {
        variable: entry.and_then(|e| e.variable.clone()),
        group: entry.and_then(|e| e.group.clone()),
        sel: entry.map(|e| e.sel.clone()).unwrap_or_default(),
        bidx_0based: bands.and_then(|b| b.first()).map(|v| u64::from(v.saturating_sub(1))),
    }).collect()
}

pub(in crate::http) fn stac_entry_options(pq: &ParsedQuery, names: &[String]) -> Vec<(Option<String>, Option<Vec<u16>>)> {
    // pgSTAC item routes can discard structured entries after resolving per-name selections.
    if pq.asset_entries.is_empty() && !(pq.asset_exprs.is_empty() && pq.asset_bidx.is_empty()) {
        return names.iter().zip(tile_helpers::occurrences(names)).map(|(name, nth)| {
            let mut exprs = pq.asset_exprs.iter().filter(|(n, _)| n == name);
            let expr = exprs.clone().nth(nth).or_else(|| exprs.next_back()).map(|(_, e)| e.clone());
            (expr, stac_asset_selected_bands(pq, name).map(<[u16]>::to_vec))
        }).collect();
    }
    stac_slots(pq, names).map(|(entry, bands)| (entry.and_then(|e| e.expression.clone()), bands.cloned())).collect()
}

pub(in crate::http) fn expand_stac_asset_bidx<A: StacAssetLike>(
    pq: &mut ParsedQuery, names: &[String], cogs: Vec<A>, rewritten: Option<String>, read_names: bool,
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
    match plan.query_edit {
        tile_helpers::AssetQueryEdit::Keep => {}
        tile_helpers::AssetQueryEdit::ReplaceGlobalBands(bidx) => pq.bidx = bidx,
        tile_helpers::AssetQueryEdit::ConsumeSingleAssetExpr => {
            pq.asset_exprs.clear();
            pq.asset_bidx.clear();
            pq.bidx.clear();
        }
        tile_helpers::AssetQueryEdit::ConsumeStackedAssetExpr => {
            pq.asset_exprs.clear();
            pq.bidx.clear();
        }
    }
    let Some(slots) = plan.expanded_slots else { return Ok((cogs, None)); };
    let (expanded_cogs, slot_bands): (Vec<_>, Vec<_>) = slots.into_iter().map(|(i, b)| (cogs[i].clone(), b)).unzip();
    Ok((expanded_cogs, Some(slot_bands)))
}

pub(in crate::http) type StacStatsBandMathResult<A> =
    (Vec<A>, Option<Vec<u16>>, Option<cogzilla_tiler::statistics::options::CompiledStatsParts>);

pub(in crate::http) fn stac_stats_band_math<A: StacAssetLike>(
    pq: &ParsedQuery, names: &[String], cogs: Vec<A>, rewritten_expr: Option<String>, on_stac: bool,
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
    let described = tile_helpers::describe_stac_stats_expr_parts(names, stack_names, pq.expr_raw.as_deref(), &expr, on_stac)?;
    let compiled = compile_stats_parts(expanded.as_ref().unwrap_or(pq), described, Some(reads_type(&cogs)))?;
    Ok((cogs, slot_bands, Some(compiled)))
}

pub(in crate::http) fn resolve_bbox_dst_crs(pq: &ParsedQuery) -> Option<(cogzilla_tiler::deps::proj::CrsModel, u16)> {
    pq.dst_crs.clone().or_else(|| pq.coord_crs.clone().zip(pq.coord_crs_epsg))
}

pub(in crate::http) fn stac_asset_selected_bands<'a>(pq: &'a ParsedQuery, asset_name: &str) -> Option<&'a [u16]> {
    pq.asset_bidx.iter().find(|(n, _)| n == asset_name).map(|(_, bands)| bands.as_slice())
}

pub(in crate::http) type ParsedDimsAndExt<'a> = (Option<(u32, u32)>, Option<&'a str>);

pub(in crate::http) fn parse_dims_and_ext<'a>(
    dims_ext_opt: Option<&'a str>,
    fallback_ext: Option<&'a str>,
) -> Result<ParsedDimsAndExt<'a>, EngineError> {
    match dims_ext_opt {
        Some(de) => {
            let (w, h, e) = parse_wxh_ext(de).map_err(|err| EngineError::BadRequest(err.to_string()))?;
            Ok((Some((w, h)), e))
        }
        None => Ok((None, fallback_ext)),
    }
}

type NativeStacReader = StacReader<cogzilla_tiler::deps::io::CogStore, Arc<cogzilla_tiler::deps::io::CogStore>>;

pub(super) fn stac_reader_from_assets(
    engine: &TileEngine,
    item: &Arc<StacItem>,
    names: Vec<String>,
    assets: &[StacRasterAsset],
    slot_bands: Option<Vec<u16>>,
    rewritten_expr: Option<String>,
) -> NativeStacReader {
    let resolved = cogzilla_tiler::stac::ResolvedAssets::from_vec(assets.to_vec());
    NativeStacReader::from_opened(
        Arc::clone(&engine.tiler),
        Arc::clone(item),
        names,
        resolved,
        slot_bands,
        rewritten_expr,
    )
}

pub(super) async fn render_stac_with_plan(
    engine: &TileEngine,
    item: &Arc<StacItem>,
    names: Vec<String>,
    assets: &[StacRasterAsset],
    slot_bands: Option<Vec<u16>>,
    geobox: &GeoBox,
    plan: &RenderPlan,
) -> Result<Bytes, EngineError> {
    let reader = stac_reader_from_assets(engine, item, names, assets, slot_bands, None);
    let out = reader.render(geobox, plan).await?;
    debug_assert_ne!(out.path, RenderPath::Generic);
    Ok(out.bytes)
}

pub(super) async fn resolve_stac_poly(
    engine: &TileEngine, item: &StacItem, pq: &ParsedQuery, expr_raw: Option<&str>, nodata: Option<f64>, require_pinned: bool,
) -> Result<(Vec<String>, ResolvedAssets, Option<String>), EngineError> {
    let names = select_stac_asset_names(item, &pq.assets, expr_raw)?;
    let slot_opts = stac_zarr_slot_opts(pq, &names);
    resolve_stac_assets_poly(
        engine, item, &pq.assets, &slot_opts, expr_raw,
        &pq.stac_zarr_open_opts(nodata, require_pinned),
    ).await
}

pub(super) fn primary_query_dims_with_ortho(
    engine: &TileEngine,
    asset: &StacRasterAsset,
    query: &BboxDimsQuery<'_>,
) -> (u32, u32) {
    match asset {
        StacRasterAsset::Cog(cog) => resolve_bbox_query_dims_with_ortho(engine, cog, query),
        StacRasterAsset::Zarr(_) => {
            let (dw, dh) = aspect_preserving_dims(query.dst_bbox, query.max_dim);
            resolve_query_dims(dw, dh, query.q_w, query.q_h)
        }
    }
}

pub(super) fn primary_resample(engine: &TileEngine, pq: &ParsedQuery, asset: &StacRasterAsset, dst_epsg: u16) -> ResampleMode {
    match asset { StacRasterAsset::Cog(cog) => resolve_resample(Some(engine), pq, Some(cog), dst_epsg), StacRasterAsset::Zarr(_) => pq.resample }
}

pub(super) fn target_grid_asset<'a>(assets: &'a [StacRasterAsset], style: &RenderStyle) -> &'a StacRasterAsset {
    &assets[target_grid_asset_index(assets.len(), style)]
}

pub(super) async fn build_resolved_style_for_assets(
    engine: &TileEngine,
    pq: &mut ParsedQuery,
    assets: &[StacRasterAsset],
    spec: &OutputStyleSpec<'_>,
) -> Result<RenderStyle, EngineError> {
    if assets.iter().all(|a| matches!(a, StacRasterAsset::Cog(_))) {
        let cogs: Vec<_> = assets.iter().filter_map(|a| a.as_cog().cloned()).collect();
        build_resolved_style_for_output(engine, pq, &cogs, spec).await
    } else {
        build_style_for_output(pq, spec.default_bands, spec.sample_type, spec.fmt, spec.ct)
    }
}

pub(super) fn asset_info_json(
    engine: &TileEngine, asset: &StacRasterAsset, bounds_crs: Option<&(cogzilla_tiler::deps::proj::CrsModel, u16)>, ortho: &cogzilla_tiler::ortho::OrthoOptions,
) -> Result<serde_json::Value, EngineError> {
    let (mut info, wgs84, native) = match asset {
        StacRasterAsset::Cog(cog) => {
            let native = if bounds_crs.is_some() && cog.index.full_res().gcp_poly.is_none() {
                Some(dataset_native_crs_and_bounds_with_ortho(engine, cog, ortho)?)
            } else {
                None
            };
            (
                build_cog_info_with_ortho(&engine.tiler, cog, ortho)?,
                CogReader::from_opened(Arc::clone(&engine.tiler), Arc::clone(cog)).info_with_ortho(ortho)?.bounds_wgs84,
                native,
            )
        }
        StacRasterAsset::Zarr(z) => (crate::http::zarr::build_zarr_asset_info_value(z), z.wgs84_bounds, None),
    };
    if bounds_crs.is_some() {
        let native_ref = native.as_ref().map(|(c, e, b)| (c, *e, *b));
        apply_info_bounds_crs_with_native(&mut info, wgs84, native_ref, bounds_crs)?;
    }
    Ok(info)
}

pub(super) type PreResolvedStacEpochAssets<'a> =
    (&'a [StacRasterAsset], &'a [usize], &'a [usize], EpochFootprintMode);

pub(super) async fn compute_epochs_wgs84_bounds(
    engine: &TileEngine, items: &[Arc<StacItem>],
    pre_resolved: Option<PreResolvedStacEpochAssets<'_>>, pq: &ParsedQuery,
) -> Result<[f64; 4], EngineError> {
    let ortho = pq.ortho_options();
    let specs: Vec<crate::stac::AssetSpec> = pq.asset_entries.iter().map(|e| crate::stac::AssetSpec {
        name: e.name.clone(), bands: e.bands.clone(), expression: e.expression.clone(),
        variable: e.variable.clone(), group: e.group.clone(), sel: e.sel.clone(),
    }).collect();
    compute_epochs_wgs84_bounds_native(
        &engine.tiler, items, pre_resolved, &pq.assets, &specs, &pq.asset_bidx_by_name,
        pq.expr_raw.as_deref(), &pq.bidx, &ortho,
        |item, names| async move {
            let slot_opts = stac_zarr_slot_opts(pq, &names);
            let (_, resolved, _) = resolve_stac_assets_poly(
                engine, &item, &names, &slot_opts, None, &pq.stac_zarr_open_opts(None, false),
            ).await?;
            Ok(resolved.as_polymorphic())
        },
    ).await
}

pub(super) fn check_epochs_intersect_wgs84(
    engine: &TileEngine, items: &[Arc<StacItem>], assets: &[StacRasterAsset],
    slot_epochs: &[usize], referenced_epochs: &[usize], footprint_mode: EpochFootprintMode, query_wgs: [f64; 4],
) -> Result<(), EngineError> {
    if items.len() <= 1 { return Ok(()); }
    let ortho = cogzilla_tiler::ortho::OrthoOptions::default();
    let bounds: Vec<_> = assets.iter().map(|a| a.wgs84_bounds_with_ortho(&engine.tiler, &ortho).ok()).collect();
    check_epoch_bounds_overlap(&bounds, slot_epochs, referenced_epochs, footprint_mode, query_wgs)
}

async fn open_multi_epoch_raw(
    engine: &TileEngine, items: Vec<Arc<StacItem>>, plan: crate::stac::MultiEpochPlan,
    pq: &ParsedQuery, nodata: Option<f64>, require_pinned: bool,
) -> Result<ResolvedMultiEpoch, EngineError> {
    let resolved = crate::stac::open_multi_epoch_assets(
        engine, &items, &plan, &pq.stac_zarr_open_opts(nodata, require_pinned),
    ).await?;
    Ok(ResolvedMultiEpoch { items, resolved, plan })
}

fn expand_raw_stac_for_render(
    raw: ResolvedStacRaw, pq: &mut ParsedQuery, route_mode: StacRouteMode<'_>,
) -> Result<ResolvedStacExpanded, EngineError> {
    match raw {
        ResolvedStacRaw::Single { item, names, resolved, rewritten_expr } => {
            let rewritten_expr = if route_mode.is_pgstac_item() { pq.expr_raw.clone() } else { rewritten_expr };
            let selection_opts = stac_entry_options(pq, &names);
            let (assets, slot_bands) = expand_stac_asset_bidx(pq, &names, resolved.as_polymorphic(), rewritten_expr, !route_mode.is_pgstac_item())?;
            let slot_epochs = vec![1usize; assets.len()];
            Ok(ResolvedStacExpanded {
                items: vec![item], names, assets, slot_bands, slot_epochs,
                referenced_epochs: vec![1], footprint_mode: EpochFootprintMode::Union,
                slot_descriptions: None, selection_opts, rewritten_expr: pq.expr_raw.clone(),
            })
        }
        ResolvedStacRaw::Multi(multi) => {
            let expr_orig = pq.expr_raw.take();
            let expanded = cogzilla_tiler::stac::route_ops::finalize_multi_epoch_render(multi, expr_orig.as_deref(), pq.asset_as_band)?;
            pq.expr_raw = expanded.rewritten_expr.clone();
            pq.asset_exprs.clear();
            pq.asset_bidx.clear();
            if expanded.clears_global_bidx() { pq.bidx.clear(); }
            Ok(expanded)
        }
    }
}

async fn resolve_stac_epochs_raw_from_items(
    engine: &TileEngine, items: Vec<Arc<crate::stac::StacItem>>, pq: &ParsedQuery,
    expr_raw: Option<&str>, nodata: Option<f64>, require_pinned: bool,
) -> Result<ResolvedStacRaw, EngineError> {
    let items = match <[_; 1]>::try_from(items) {
        Ok([item]) => {
            let (names, resolved, rewritten_expr) = resolve_stac_poly(engine, &item, pq, expr_raw, nodata, require_pinned).await?;
            return Ok(ResolvedStacRaw::Single { item, names, resolved, rewritten_expr });
        }
        Err(items) => items,
    };
    let plan = crate::stac::plan_multi_epoch_stac(&items, &pq.asset_entries, &pq.asset_bidx_by_name, expr_raw, &pq.bidx)?;
    Ok(ResolvedStacRaw::Multi(open_multi_epoch_raw(engine, items, plan, pq, nodata, require_pinned).await?))
}

pub(super) async fn resolve_stac_epochs_raw(
    engine: &TileEngine, stac_source: &StacSource, pq: &ParsedQuery,
    expr_raw: Option<&str>, nodata: Option<f64>, require_pinned: bool,
) -> Result<ResolvedStacRaw, EngineError> {
    let items = stac_source.load_epochs(engine).await?;
    resolve_stac_epochs_raw_from_items(engine, items, pq, expr_raw, nodata, require_pinned).await
}

pub(super) async fn resolve_stac_multi_epoch_raw(
    engine: &TileEngine, stac_source: &StacSource, pq: &ParsedQuery,
    expr_raw: Option<&str>, nodata: Option<f64>, require_pinned: bool,
) -> Result<ResolvedMultiEpoch, EngineError> {
    let items = stac_source.load_epochs(engine).await?;
    let plan = crate::stac::plan_multi_epoch_stac(&items, &pq.asset_entries, &pq.asset_bidx_by_name, expr_raw, &pq.bidx)?;
    open_multi_epoch_raw(engine, items, plan, pq, nodata, require_pinned).await
}

pub(super) struct SelectedStacTilePlan {
    pub(super) items: Vec<Arc<StacItem>>,
    pub(super) names: Vec<String>,
    pub(super) multi_epoch_plan: Option<crate::stac::MultiEpochPlan>,
    pub(super) zarr_urls: Vec<String>,
    pub(super) cog_urls: Vec<String>,
}

fn push_unique_url(out: &mut Vec<String>, url: &str) {
    if !out.iter().any(|existing| existing == url) {
        out.push(url.to_string());
    }
}

/// Metadata-only STAC tile asset selection: loads item documents (from cache or store) and
/// resolves ONLY the selected asset names and hrefs (plus any auxiliary DEM dependency) without
/// opening any raster/pixel files.
pub(super) async fn plan_stac_tile_assets(
    engine: &TileEngine,
    stac_source: &StacSource,
    pq: &ParsedQuery,
) -> Result<SelectedStacTilePlan, EngineError> {
    let items = stac_source.load_epochs(engine).await?;
    let mut zarr_urls = Vec::new();
    let mut cog_urls = Vec::new();

    let (names, multi_epoch_plan) = if items.len() == 1 {
        let item = &items[0];
        let names = select_stac_asset_names(item, &pq.assets, pq.expr_raw.as_deref())?;
        for name in &names {
            if let Some(meta) = item.assets.get(name) {
                if meta.format == crate::stac::AssetFormat::Zarr {
                    push_unique_url(&mut zarr_urls, &meta.href);
                } else {
                    push_unique_url(&mut cog_urls, &meta.href);
                }
            }
        }
        (names, None)
    } else {
        let plan = crate::stac::plan_multi_epoch_stac(
            &items,
            &pq.asset_entries,
            &pq.asset_bidx_by_name,
            pq.expr_raw.as_deref(),
            &pq.bidx,
        )?;
        let names = plan.qualified_names.clone();
        for sel in &plan.selections {
            if let Some(item) = items.get(sel.epoch_1based.saturating_sub(1))
                && let Some(meta) = item.assets.get(&sel.asset_name)
            {
                if meta.format == crate::stac::AssetFormat::Zarr {
                    push_unique_url(&mut zarr_urls, &meta.href);
                } else {
                    push_unique_url(&mut cog_urls, &meta.href);
                }
            }
        }
        (names, Some(plan))
    };

    Ok(SelectedStacTilePlan {
        items,
        names,
        multi_epoch_plan,
        zarr_urls,
        cog_urls,
    })
}

/// Open the raster/Zarr assets for a pre-selected [`SelectedStacTilePlan`] (invoked only by the
/// singleflight leader on cache miss).
pub(super) async fn open_stac_tile_plan_for_render(
    engine: &TileEngine,
    plan: SelectedStacTilePlan,
    pq: &mut ParsedQuery,
    route_mode: StacRouteMode<'_>,
    require_pinned: bool,
) -> Result<ResolvedStacExpanded, EngineError> {
    let raw = match <[_; 1]>::try_from(plan.items) {
        Ok([item]) => {
            let slot_opts = stac_zarr_slot_opts(pq, &plan.names);
            let (names, resolved, rewritten_expr) = resolve_stac_assets_poly(
                engine,
                &item,
                &pq.assets,
                &slot_opts,
                pq.expr_raw.as_deref(),
                &pq.stac_zarr_open_opts(pq.nodata, require_pinned),
            )
            .await?;
            ResolvedStacRaw::Single { item, names, resolved, rewritten_expr }
        }
        Err(items) => {
            let Some(multi_plan) = plan.multi_epoch_plan else {
                return Err(EngineError::BadRequest("internal error: multi-epoch plan missing".into()));
            };
            ResolvedStacRaw::Multi(open_multi_epoch_raw(engine, items, multi_plan, pq, pq.nodata, require_pinned).await?)
        }
    };
    expand_raw_stac_for_render(raw, pq, route_mode)
}

pub(in crate::http) async fn resolve_stac_epochs_for_render_items(
    engine: &TileEngine, items: Vec<Arc<crate::stac::StacItem>>, pq: &mut ParsedQuery, route_mode: StacRouteMode<'_>, require_pinned: bool,
) -> Result<ResolvedStacExpanded, EngineError> {
    let raw = resolve_stac_epochs_raw_from_items(engine, items, pq, pq.expr_raw.as_deref(), pq.nodata, require_pinned).await?;
    expand_raw_stac_for_render(raw, pq, route_mode)
}

pub(in crate::http) async fn resolve_stac_epochs_for_render(
    engine: &TileEngine, stac_source: &StacSource, pq: &mut ParsedQuery, route_mode: StacRouteMode<'_>, require_pinned: bool,
) -> Result<ResolvedStacExpanded, EngineError> {
    let items = stac_source.load_epochs(engine).await?;
    resolve_stac_epochs_for_render_items(engine, items, pq, route_mode, require_pinned).await
}

#[cfg(test)]
mod tests;
