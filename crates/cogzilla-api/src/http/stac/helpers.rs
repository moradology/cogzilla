//! Thin `/stac/*` asset-resolution, bounds, and multi-epoch planning glue over [`cogzilla_tiler::stac`].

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
use cogzilla_tiler::stac::tile_helpers::occurrences;

pub(in crate::http) fn stac_zarr_slot_opts(pq: &ParsedQuery, names: &[String]) -> Vec<crate::stac::StacZarrSlotOpts> {
    let to_opt = |e: &crate::http::query::AssetEntry| crate::stac::StacZarrSlotOpts {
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

pub(in crate::http) fn stac_entry_options(pq: &ParsedQuery, names: &[String]) -> Vec<(Option<String>, Option<Vec<u16>>)> {
    if pq.asset_entries.len() == names.len() && pq.asset_entries.iter().zip(names).all(|(e, n)| &e.name == n) {
        return pq.asset_entries.iter().map(|e| {
            let named = || pq.asset_bidx_by_name.iter().find(|(n, _)| n == &e.name).map(|(_, b)| b.clone());
            (e.expression.clone(), e.bands.clone().or_else(named))
        }).collect();
    }
    names.iter().zip(occurrences(names))
        .map(|(name, nth)| (stac_asset_expr_nth(pq, name, nth).map(str::to_string), stac_asset_selected_bands(pq, name).map(<[u16]>::to_vec)))
        .collect()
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
    raw: ResolvedStacRaw, pq: &mut ParsedQuery, stac_prefix: &str,
) -> Result<ResolvedStacExpanded, EngineError> {
    match raw {
        ResolvedStacRaw::Single { item, names, resolved, rewritten_expr } => {
            let rewritten_expr = if stac_prefix != "stac" { pq.expr_raw.clone() } else { rewritten_expr };
            let selection_opts = stac_entry_options(pq, &names);
            let (assets, slot_bands) = expand_stac_asset_bidx(pq, &names, resolved.as_polymorphic(), rewritten_expr, stac_prefix == "stac")?;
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

pub(super) async fn resolve_stac_epochs_raw(
    engine: &TileEngine, stac_source: &StacSource, pq: &ParsedQuery,
    expr_raw: Option<&str>, nodata: Option<f64>, require_pinned: bool,
) -> Result<ResolvedStacRaw, EngineError> {
    let items = stac_source.load_epochs(engine).await?;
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
    stac_prefix: &str,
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
    expand_raw_stac_for_render(raw, pq, stac_prefix)
}

pub(super) async fn resolve_stac_epochs_for_render(
    engine: &TileEngine, stac_source: &StacSource, pq: &mut ParsedQuery, stac_prefix: &str, require_pinned: bool,
) -> Result<ResolvedStacExpanded, EngineError> {
    let raw = resolve_stac_epochs_raw(engine, stac_source, pq, pq.expr_raw.as_deref(), pq.nodata, require_pinned).await?;
    expand_raw_stac_for_render(raw, pq, stac_prefix)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http::query::parse_query as parse_query_opt;
    use crate::stac::stac_item_from_json;
    use cogzilla_tiler::deps::proj::CrsModel;
    use cogzilla_tiler::deps::raster::SampleType;
    
    

    fn parse_query(raw: &str) -> ParsedQuery {
        parse_query_opt((!raw.is_empty()).then_some(raw))
    }

    use crate::http::test_support::TempTestFile;

    fn write_tiny_cog(tag: &str, bounds: [f64; 4], fill: f64) -> TempTestFile {
        TempTestFile::write_geotiff(tag, 4326, bounds, 1, SampleType::Uint8, &[fill; 16], 4, 4)
    }

    fn item_json_with_assets(
        id: &str,
        bbox: [f64; 4],
        red_href: &str,
        nir_href: &str,
        zarr_href: Option<&str>,
    ) -> serde_json::Value {
        let mut assets = serde_json::json!({
            "red": {
                "href": red_href,
                "type": "image/tiff; application=geotiff; profile=cloud-optimized"
            },
            "red_dup": {
                "href": red_href,
                "type": "image/tiff; application=geotiff; profile=cloud-optimized"
            },
            "nir": {
                "href": nir_href,
                "type": "image/tiff; application=geotiff; profile=cloud-optimized"
            }
        });
        if let Some(zh) = zarr_href {
            assets["temp"] = serde_json::json!({
                "href": zh,
                "type": "application/vnd+zarr"
            });
        }
        serde_json::json!({
            "type": "Feature",
            "stac_version": "1.0.0",
            "id": id,
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [bbox[0], bbox[1]], [bbox[2], bbox[1]],
                    [bbox[2], bbox[3]], [bbox[0], bbox[3]], [bbox[0], bbox[1]]
                ]]
            },
            "bbox": bbox,
            "properties": { "datetime": "2025-06-01T00:00:00Z" },
            "links": [],
            "assets": assets
        })
    }

    fn item_with_assets(
        id: &str,
        bbox: [f64; 4],
        red_href: &str,
        nir_href: &str,
        zarr_href: Option<&str>,
    ) -> Arc<StacItem> {
        let json = item_json_with_assets(id, bbox, red_href, nir_href, zarr_href);
        let base = std::env::temp_dir().join("cogzilla_stac_base_item.json");
        Arc::new(stac_item_from_json(&json, &base.to_string_lossy()))
    }

    fn write_item_json(tag: &str, json: &serde_json::Value) -> TempTestFile {
        TempTestFile::write_json(tag, json)
    }

    #[test]
    fn push_unique_url_deduplicates_preserving_order() {
        let mut urls = Vec::new();
        push_unique_url(&mut urls, "https://a.example/1.tif");
        push_unique_url(&mut urls, "https://a.example/2.tif");
        push_unique_url(&mut urls, "https://a.example/1.tif");
        push_unique_url(&mut urls, "https://a.example/3.tif");
        assert_eq!(
            urls,
            vec![
                "https://a.example/1.tif".to_string(),
                "https://a.example/2.tif".to_string(),
                "https://a.example/3.tif".to_string(),
            ]
        );
    }

    #[tokio::test]
    async fn plan_stac_tile_assets_single_epoch_handles_cogs_zarr_dedup_expr_and_errors() {
        let engine = TileEngine::new(1024 * 1024);
        let item = item_with_assets(
            "single-1",
            [0.0, 0.0, 1.0, 1.0],
            "https://example.com/red.tif",
            "https://example.com/nir.tif",
            Some("https://example.com/temp.zarr"),
        );
        let src = StacSource::Item(Arc::clone(&item));

        // Duplicate href across red + red_dup is deduplicated in cog_urls
        let pq_dup = parse_query("assets=red&assets=red_dup");
        let plan_dup = plan_stac_tile_assets(&engine, &src, &pq_dup).await.unwrap();
        assert_eq!(plan_dup.names, vec!["red", "red_dup"]);
        assert!(plan_dup.multi_epoch_plan.is_none());
        assert_eq!(plan_dup.cog_urls, vec!["https://example.com/red.tif"]);
        assert!(plan_dup.zarr_urls.is_empty());

        // Zarr asset goes to zarr_urls
        let pq_zarr = parse_query("assets=temp");
        let plan_zarr = plan_stac_tile_assets(&engine, &src, &pq_zarr).await.unwrap();
        assert_eq!(plan_zarr.zarr_urls, vec!["https://example.com/temp.zarr"]);
        assert!(plan_zarr.cog_urls.is_empty());

        // Expression resolves referenced assets without explicit assets=
        let pq_expr = parse_query("expression=(nir-red)/(nir+red)");
        let plan_expr = plan_stac_tile_assets(&engine, &src, &pq_expr).await.unwrap();
        assert_eq!(plan_expr.cog_urls.len(), 2);
        assert!(plan_expr.cog_urls.contains(&"https://example.com/red.tif".to_string()));
        assert!(plan_expr.cog_urls.contains(&"https://example.com/nir.tif".to_string()));

        // Unknown asset name leaves cog_urls/zarr_urls empty; item with no assets errors when none requested
        let pq_missing = parse_query("assets=does_not_exist");
        let plan_missing = plan_stac_tile_assets(&engine, &src, &pq_missing).await.unwrap();
        assert!(plan_missing.cog_urls.is_empty() && plan_missing.zarr_urls.is_empty());

        let empty_json = serde_json::json!({
            "type": "Feature",
            "stac_version": "1.0.0",
            "id": "empty",
            "geometry": null,
            "properties": {},
            "links": [],
            "assets": {}
        });
        let empty_item = Arc::new(stac_item_from_json(&empty_json, "/tmp/empty.json"));
        let pq_empty = parse_query("");
        assert!(plan_stac_tile_assets(&engine, &StacSource::Item(empty_item), &pq_empty).await.is_err());
    }

    #[tokio::test]
    async fn plan_stac_tile_assets_multi_epoch_loads_local_items_offline() {
        let engine = TileEngine::new(1024 * 1024);
        let j1 = item_json_with_assets(
            "ep-1",
            [0.0, 0.0, 1.0, 1.0],
            "https://example.com/e1_red.tif",
            "https://example.com/e1_nir.tif",
            Some("https://example.com/e1_temp.zarr"),
        );
        let j2 = item_json_with_assets(
            "ep-2",
            [0.5, 0.5, 1.5, 1.5],
            "https://example.com/e2_red.tif",
            "https://example.com/e2_nir.tif",
            Some("https://example.com/e2_temp.zarr"),
        );
        let f1 = write_item_json("multi_plan_1", &j1);
        let f2 = write_item_json("multi_plan_2", &j2);

        let src = StacSource::Urls(vec![
            f1.url(),
            f2.url(),
        ]);
        let pq = parse_query("assets=red&assets=temp");
        let plan = plan_stac_tile_assets(&engine, &src, &pq).await.unwrap();
        assert_eq!(plan.items.len(), 2);
        assert!(plan.multi_epoch_plan.is_some());
        assert_eq!(plan.cog_urls.len(), 2);
        assert_eq!(plan.zarr_urls.len(), 2);
    }

    #[tokio::test]
    async fn open_stac_tile_plan_for_render_errors_when_multi_epoch_plan_missing() {
        let engine = TileEngine::new(1024 * 1024);
        let item1 = item_with_assets("e1", [0.0, 0.0, 1.0, 1.0], "a.tif", "b.tif", None);
        let item2 = item_with_assets("e2", [0.0, 0.0, 1.0, 1.0], "c.tif", "d.tif", None);
        let plan = SelectedStacTilePlan {
            items: vec![item1, item2],
            names: vec!["1:red".into(), "2:red".into()],
            multi_epoch_plan: None,
            zarr_urls: vec![],
            cog_urls: vec![],
        };
        let mut pq = parse_query("assets=red");
        let err = open_stac_tile_plan_for_render(&engine, plan, &mut pq, "stac", false)
            .await
            .expect_err("missing multi-epoch plan should error");
        assert!(matches!(err, EngineError::BadRequest(ref s) if s.contains("multi-epoch plan missing")));
    }

    #[tokio::test]
    async fn single_and_multi_epoch_cog_helpers_work_offline_with_synthetic_tiffs() {
        let engine = TileEngine::new(8 * 1024 * 1024);
        let cog1 = write_tiny_cog("ep1_red", [0.0, 0.0, 2.0, 2.0], 10.0);
        let cog2 = write_tiny_cog("ep2_red", [1.0, 1.0, 3.0, 3.0], 20.0);
        let href1 = cog1.url();
        let href2 = cog2.url();

        let item1 = item_with_assets("synth-1", [0.0, 0.0, 2.0, 2.0], &href1, &href1, None);

        // Single-epoch resolve + plan + open + metadata/style/dims/resample helpers
        let src1 = StacSource::Item(Arc::clone(&item1));
        let mut pq1 = parse_query("assets=red&resampling=bilinear");
        let expanded1 = resolve_stac_epochs_for_render(&engine, &src1, &mut pq1, "stac", false)
            .await
            .expect("single-epoch resolve");
        assert_eq!(expanded1.assets.len(), 1);
        assert_eq!(expanded1.slot_epochs, vec![1]);

        let asset0 = &expanded1.assets[0];
        let ortho = cogzilla_tiler::ortho::OrthoOptions::default();

        // primary_resample & primary_query_dims_with_ortho
        assert_eq!(primary_resample(&engine, &pq1, asset0, 4326), ResampleMode::Bilinear);
        let dims = primary_query_dims_with_ortho(
            &engine,
            asset0,
            &BboxDimsQuery {
                wgs_bbox: [0.0, 0.0, 2.0, 2.0],
                dst_bbox: [0.0, 0.0, 2.0, 2.0],
                dst_crs: &CrsModel::Geographic,
                q_w: Some(64),
                q_h: Some(32),
                max_dim: 256,
                ortho: &ortho,
            },
        );
        assert_eq!(dims, (64, 32));

        // asset_info_json (default WGS84 + explicit EPSG:3857 bounds_crs)
        let info_wgs = asset_info_json(&engine, asset0, None, &ortho).unwrap();
        assert!(info_wgs.get("bounds").is_some());
        let info_3857 = asset_info_json(&engine, asset0, Some(&(CrsModel::Epsg3857, 3857)), &ortho).unwrap();
        assert!(info_3857.get("bounds").is_some());

        // build_resolved_style_for_assets & target_grid_asset & stac_reader_from_assets
        let spec = OutputStyleSpec {
            default_bands: 1,
            sample_type: SampleType::Uint8,
            fmt: cogzilla_tiler::OutputFormat::Png,
            ct: "image/png",
            slot_bands: None,
        };
        let style = build_resolved_style_for_assets(&engine, &mut pq1, &expanded1.assets, &spec)
            .await
            .unwrap();
        let grid_asset = target_grid_asset(&expanded1.assets, &style);
        assert!(matches!(grid_asset, StacRasterAsset::Cog(_)));
        let _reader = stac_reader_from_assets(
            &engine,
            &item1,
            expanded1.names.clone(),
            &expanded1.assets,
            expanded1.slot_bands.clone(),
            None,
        );

        // check_epochs_intersect_wgs84 short-circuits for <= 1 item
        assert!(
            check_epochs_intersect_wgs84(
                &engine,
                &[Arc::clone(&item1)],
                &[],
                &[],
                &[1],
                EpochFootprintMode::Union,
                [100.0, 50.0, 101.0, 51.0],
            )
            .is_ok()
        );

        // Multi-epoch via local JSON files: plan -> open -> bounds -> overlap check
        let j1 = item_json_with_assets("synth-1", [0.0, 0.0, 2.0, 2.0], &href1, &href1, None);
        let j2 = item_json_with_assets("synth-2", [1.0, 1.0, 3.0, 3.0], &href2, &href2, None);
        let f1 = write_item_json("synth_item_1", &j1);
        let f2 = write_item_json("synth_item_2", &j2);
        let src2 = StacSource::Urls(vec![
            f1.url(),
            f2.url(),
        ]);

        let mut pq2 = parse_query("assets=red");
        let plan2 = plan_stac_tile_assets(&engine, &src2, &pq2).await.unwrap();
        let expanded2 = open_stac_tile_plan_for_render(&engine, plan2, &mut pq2, "stac", false)
            .await
            .expect("multi-epoch open");
        assert_eq!(expanded2.items.len(), 2);
        assert_eq!(expanded2.assets.len(), 2);

        let epoch_bounds = compute_epochs_wgs84_bounds(
            &engine,
            &expanded2.items,
            Some((
                &expanded2.assets,
                &expanded2.slot_epochs,
                &expanded2.referenced_epochs,
                expanded2.footprint_mode,
            )),
            &pq2,
        )
        .await
        .unwrap();
        let expected_bounds = match expanded2.footprint_mode {
            EpochFootprintMode::Intersection => [1.0, 1.0, 2.0, 2.0],
            EpochFootprintMode::Union => [0.0, 0.0, 3.0, 3.0],
        };
        for (got, want) in epoch_bounds.iter().zip(expected_bounds.iter()) {
            assert!((got - want).abs() < 1e-6, "got {epoch_bounds:?}, want {expected_bounds:?}");
        }

        // Overlapping query succeeds; disjoint query fails
        assert!(
            check_epochs_intersect_wgs84(
                &engine,
                &expanded2.items,
                &expanded2.assets,
                &expanded2.slot_epochs,
                &expanded2.referenced_epochs,
                expanded2.footprint_mode,
                [0.5, 0.5, 1.5, 1.5],
            )
            .is_ok()
        );
        assert!(
            check_epochs_intersect_wgs84(
                &engine,
                &expanded2.items,
                &expanded2.assets,
                &expanded2.slot_epochs,
                &expanded2.referenced_epochs,
                expanded2.footprint_mode,
                [50.0, 50.0, 51.0, 51.0],
            )
            .is_err()
        );
    }

    #[derive(Clone, Debug)]
    struct MockAsset {
        bands: u16,
        sample_type: cogzilla_tiler::deps::raster::SampleType,
    }

    impl StacAssetLike for MockAsset {
        fn asset_band_count(&self) -> u16 { self.bands }
        fn asset_sample_type(&self) -> cogzilla_tiler::deps::raster::SampleType { self.sample_type }
        fn asset_scale_offset(&self, _band_0based: usize) -> (f32, f32) { (1.0, 0.0) }
        fn asset_nodata_f64(&self) -> Option<f64> { None }
        fn asset_as_cog(&self) -> Option<&cogzilla_tiler::deps::io::OpenedCog> { None }
    }

    #[test]
    fn stac_zarr_slot_opts_aligned_and_fallback_lookup() {
        use crate::http::query::{AssetEntry, parse_query};
        let mut pq = parse_query(None);
        pq.asset_entries = vec![
            AssetEntry {
                name: "temp".into(),
                variable: Some("t2m".into()),
                group: Some("surface".into()),
                sel: vec!["time=0".into()],
                bands: Some(vec![3]),
                ..Default::default()
            },
            AssetEntry {
                name: "precip".into(),
                variable: Some("tp".into()),
                bands: Some(vec![1]),
                ..Default::default()
            },
        ];
        let aligned = stac_zarr_slot_opts(&pq, &["temp".into(), "precip".into()]);
        assert_eq!(aligned.len(), 2);
        assert_eq!(aligned[0].variable.as_deref(), Some("t2m"));
        assert_eq!(aligned[0].group.as_deref(), Some("surface"));
        assert_eq!(aligned[0].sel, vec!["time=0"]);
        assert_eq!(aligned[0].bidx_0based, Some(2));
        assert_eq!(aligned[1].variable.as_deref(), Some("tp"));
        assert_eq!(aligned[1].bidx_0based, Some(0));

        let unaligned = stac_zarr_slot_opts(&pq, &["precip".into(), "missing".into()]);
        assert_eq!(unaligned.len(), 2);
        assert_eq!(unaligned[0].variable.as_deref(), Some("tp"));
        assert_eq!(unaligned[1].variable, None);
        assert_eq!(unaligned[1].bidx_0based, None);
    }

    #[test]
    fn stac_asset_expr_nth_and_selected_bands_handle_duplicates_and_missing() {
        use crate::http::query::parse_query;
        let mut pq = parse_query(None);
        pq.asset_exprs = vec![
            ("visual".into(), "b1*2".into()),
            ("visual".into(), "b2+1".into()),
        ];
        pq.asset_bidx = vec![("visual".into(), vec![1, 3])];

        assert_eq!(stac_asset_expr_nth(&pq, "visual", 0), Some("b1*2"));
        assert_eq!(stac_asset_expr_nth(&pq, "visual", 1), Some("b2+1"));
        assert_eq!(stac_asset_expr_nth(&pq, "visual", 5), Some("b2+1"));
        assert_eq!(stac_asset_expr_nth(&pq, "other", 0), None);
        assert_eq!(stac_asset_selected_bands(&pq, "visual"), Some([1, 3].as_slice()));
        assert_eq!(stac_asset_selected_bands(&pq, "other"), None);
    }

    #[test]
    fn stac_entry_options_aligned_uses_named_bidx_fallback_and_unaligned_uses_occurrences() {
        use crate::http::query::{AssetEntry, parse_query};
        let mut pq = parse_query(None);
        pq.asset_entries = vec![
            AssetEntry { name: "red".into(), expression: Some("b1/10000".into()), bands: None, ..Default::default() },
            AssetEntry { name: "nir".into(), expression: None, bands: Some(vec![2]), ..Default::default() },
        ];
        pq.asset_bidx_by_name = vec![("red".into(), vec![1])];

        let aligned = stac_entry_options(&pq, &["red".into(), "nir".into()]);
        assert_eq!(aligned[0], (Some("b1/10000".into()), Some(vec![1])));
        assert_eq!(aligned[1], (None, Some(vec![2])));

        pq.asset_exprs = vec![("b".into(), "b1".into()), ("b".into(), "b2".into())];
        pq.asset_bidx = vec![("b".into(), vec![1, 2])];
        let unaligned = stac_entry_options(&pq, &["b".into(), "b".into()]);
        assert_eq!(unaligned[0], (Some("b1".into()), Some(vec![1, 2])));
        assert_eq!(unaligned[1], (Some("b2".into()), Some(vec![1, 2])));
    }

    #[test]
    fn expand_stac_asset_bidx_and_stats_band_math_work() {
        use crate::http::query::parse_query;
        use cogzilla_tiler::deps::raster::SampleType;
        let mut pq_single = parse_query(Some("asset_bidx=visual|1,2"));
        let (single_cogs, single_slots) = expand_stac_asset_bidx(
            &mut pq_single,
            &["visual".to_string()],
            vec![MockAsset { bands: 3, sample_type: SampleType::Uint8 }],
            None,
            true,
        )
        .unwrap();
        assert_eq!(single_cogs.len(), 1);
        assert!(single_slots.is_none());
        assert_eq!(pq_single.bidx, vec![1, 2]);

        let mut pq_multi = parse_query(Some("asset_bidx=visual|1,2"));
        let names = vec!["visual".to_string(), "nir".to_string()];
        let cogs = vec![
            MockAsset { bands: 3, sample_type: SampleType::Uint8 },
            MockAsset { bands: 1, sample_type: SampleType::Uint8 },
        ];
        let (expanded, slot_bands) = expand_stac_asset_bidx(&mut pq_multi, &names, cogs, None, true).unwrap();
        assert_eq!(expanded.len(), 3);
        assert_eq!(slot_bands, Some(vec![1, 2, 1]));

        let pq_plain = parse_query(None);
        let names = vec!["red".to_string(), "nir".to_string()];
        let cogs = vec![
            MockAsset { bands: 1, sample_type: SampleType::Uint16 },
            MockAsset { bands: 1, sample_type: SampleType::Uint16 },
        ];
        let (out_cogs, slots, compiled) =
            stac_stats_band_math(&pq_plain, &names, cogs.clone(), None, true).unwrap();
        assert_eq!(out_cogs.len(), 2);
        assert!(slots.is_none());
        assert!(compiled.is_none());

        let pq_expr = parse_query(Some("expression=(nir-red)/(nir+red)"));
        let (out_cogs2, slots2, compiled2) = stac_stats_band_math(
            &pq_expr,
            &names,
            cogs,
            Some("(b2-b1)/(b2+b1)".into()),
            true,
        )
        .unwrap();
        assert_eq!(out_cogs2.len(), 2);
        assert!(slots2.is_none());
        assert!(compiled2.is_some());
    }

    #[test]
    fn resolve_bbox_dst_crs_and_parse_dims_and_ext_work() {
        use crate::http::query::parse_query;
        assert!(resolve_bbox_dst_crs(&parse_query(None)).is_none());
        assert_eq!(resolve_bbox_dst_crs(&parse_query(Some("coord_crs=EPSG:4326"))).unwrap().1, 4326);
        assert_eq!(
            resolve_bbox_dst_crs(&parse_query(Some("coord_crs=EPSG:4326&dst_crs=EPSG:3857"))).unwrap().1,
            3857
        );
        assert_eq!(parse_dims_and_ext(Some("256x128.png"), Some("jpg")).unwrap(), (Some((256, 128)), Some("png")));
        assert_eq!(parse_dims_and_ext(Some("512x512"), Some("jpg")).unwrap(), (Some((512, 512)), None));
        assert_eq!(parse_dims_and_ext(None, Some("webp")).unwrap(), (None, Some("webp")));
        assert!(matches!(parse_dims_and_ext(Some("badxdims"), None), Err(EngineError::BadRequest(_))));
    }
}
