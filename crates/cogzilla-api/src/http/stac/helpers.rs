//! Thin `/stac/*` asset-resolution, bounds, and multi-epoch planning glue over [`cogzilla_tiler::stac`].

use super::StacRouteMode;
use crate::engine::TileEngine;
use crate::http::band_request::{
    BboxDimsQuery, resolve_bbox_query_dims_with_ortho, resolve_resample, resolve_resample_for_tms,
};
use crate::http::format::StacAssetLike;
use crate::http::geo::reproject_wgs84_bounds;
use crate::http::ogc::{OutputStyleSpec, build_resolved_style_for_output, build_style_for_output};
use crate::http::parsing::{apply_info_bounds_crs_with_native, parse_wxh_ext};
use crate::http::query::ParsedQuery;
use crate::stac::{EpochFootprintMode, StacRasterAsset, select_stac_asset_names};
use crate::stac::{StacItem, StacSource};
use bytes::Bytes;
use cogzilla_tiler::RenderStyle;
use cogzilla_tiler::ResampleMode;
use cogzilla_tiler::TilerError;
use cogzilla_tiler::geo::dataset_native_crs_and_bounds_resolved;
use cogzilla_tiler::metadata::{build_cog_info_resolved, resolve_metadata_rpc};
use cogzilla_tiler::stac::route_ops::{ResolvedMultiEpoch, ResolvedStacExpanded, ResolvedStacRaw};
use cogzilla_tiler::stac::server_helpers::check_epoch_bounds_overlap;
use cogzilla_tiler::stac::server_ops::compute_epochs_wgs84_bounds_native;
use cogzilla_tiler::stac::server_render::target_grid_asset_index;
use cogzilla_tiler::stac::tile_helpers;
use cogzilla_tiler::{CogReader, DatasetReader, RenderPath, RenderPlan, StacReader};
use cogzilla_tiler::{CrsModel, GeoBox, PolygonMask};
use std::sync::Arc;

use crate::http::query::AssetEntry;
use crate::stac::resolve_stac_assets_poly;

pub(in crate::http) fn bind_stac_band_names(
    pq: &mut ParsedQuery,
    item: &StacItem,
) -> Result<(), TilerError> {
    for entry in &mut pq.asset_entries {
        let Some(names) = entry.band_names.take() else {
            continue;
        };
        let meta = item.assets.get(&entry.name).ok_or_else(|| {
            TilerError::NotFound(format!("STAC asset '{}' not found", entry.name))
        })?;
        let bands =
            cogzilla_tiler::stac::item::resolve_band_names(&entry.name, &meta.band_names, &names)?;
        entry.bands = Some(bands.clone());
        pq.asset_bidx.retain(|(name, _)| name != &entry.name);
        pq.asset_bidx.push((entry.name.clone(), bands));
    }
    Ok(())
}

fn stac_slots<'a>(
    pq: &'a ParsedQuery,
    names: &'a [String],
) -> impl Iterator<Item = (Option<&'a AssetEntry>, Option<&'a Vec<u16>>)> {
    use std::collections::{HashMap, VecDeque};
    let mut entries = HashMap::<_, VecDeque<_>>::new();
    for entry in &pq.asset_entries {
        entries.entry(&entry.name).or_default().push_back(entry);
    }
    names.iter().map(move |name| {
        let entry = entries.get_mut(name).and_then(VecDeque::pop_front);
        let bands = entry.and_then(|e| e.bands.as_ref()).or_else(|| {
            pq.asset_bidx_by_name
                .iter()
                .find(|(n, _)| n == name)
                .map(|(_, b)| b)
        });
        (entry, bands)
    })
}

pub(in crate::http) fn stac_zarr_slot_opts(
    pq: &ParsedQuery,
    names: &[String],
) -> Vec<crate::stac::StacZarrSlotOpts> {
    stac_slots(pq, names)
        .map(|(entry, bands)| crate::stac::StacZarrSlotOpts {
            variable: entry.and_then(|e| e.variable.clone()),
            group: entry.and_then(|e| e.group.clone()),
            sel: entry.map(|e| e.sel.clone()).unwrap_or_default(),
            bidx_0based: bands
                .and_then(|b| b.first())
                .map(|v| u64::from(v.saturating_sub(1))),
        })
        .collect()
}

pub(in crate::http) fn stac_entry_options(
    pq: &ParsedQuery,
    names: &[String],
) -> Vec<(Option<String>, Option<Vec<u16>>)> {
    // pgSTAC item routes can discard structured entries after resolving per-name selections.
    if pq.asset_entries.is_empty() && !(pq.asset_exprs.is_empty() && pq.asset_bidx.is_empty()) {
        return names
            .iter()
            .zip(tile_helpers::occurrences(names))
            .map(|(name, nth)| {
                let mut exprs = pq.asset_exprs.iter().filter(|(n, _)| n == name);
                let expr = exprs
                    .clone()
                    .nth(nth)
                    .or_else(|| exprs.next_back())
                    .map(|(_, e)| e.clone());
                (
                    expr,
                    stac_asset_selected_bands(pq, name).map(<[u16]>::to_vec),
                )
            })
            .collect();
    }
    stac_slots(pq, names)
        .map(|(entry, bands)| (entry.and_then(|e| e.expression.clone()), bands.cloned()))
        .collect()
}

pub(in crate::http) fn expand_stac_asset_bidx<A: StacAssetLike>(
    pq: &mut ParsedQuery,
    names: &[String],
    cogs: Vec<A>,
    rewritten: Option<String>,
    read_names: bool,
) -> Result<(Vec<A>, Option<Vec<u16>>), TilerError> {
    let options = stac_entry_options(pq, names);
    let default_bands: Vec<_> = cogs
        .iter()
        .map(StacAssetLike::asset_default_bands)
        .collect();
    let sample_types: Vec<cogzilla_tiler::SampleType> =
        cogs.iter().map(StacAssetLike::asset_sample_type).collect();
    let plan = tile_helpers::expand_stac_asset_bidx_plan(
        names,
        &default_bands,
        &sample_types,
        &options,
        pq.expr_raw.clone(),
        rewritten,
        pq.asset_as_band,
        pq.unscale,
        pq.bidx.is_empty(),
        read_names,
    )?;
    pq.expr_raw = plan.expr_raw;
    if plan.band_math_type.is_some() {
        pq.band_math_type = plan.band_math_type;
    }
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
    let Some(slots) = plan.expanded_slots else {
        return Ok((cogs, None));
    };
    let (expanded_cogs, slot_bands): (Vec<_>, Vec<_>) =
        slots.into_iter().map(|(i, b)| (cogs[i].clone(), b)).unzip();
    Ok((expanded_cogs, Some(slot_bands)))
}

pub(in crate::http) fn resolve_bbox_dst_crs(
    pq: &ParsedQuery,
) -> Option<(cogzilla_tiler::CrsModel, u16)> {
    pq.dst_crs
        .clone()
        .or_else(|| pq.coord_crs.clone().zip(pq.coord_crs_epsg))
}

/// Project the polygon vertices, since projecting its WGS84 envelope can enlarge the grid.
pub(in crate::http) fn resolve_feature_target(
    pq: &ParsedQuery,
    mask: &PolygonMask,
) -> Result<(CrsModel, [f64; 4], u16), TilerError> {
    let Some((dst_crs, epsg)) = resolve_bbox_dst_crs(pq) else {
        return Ok((CrsModel::WGS84, mask.bbox, 4326));
    };
    let bounds = if pq.coord_crs_epsg == Some(epsg) {
        mask.raw_bbox
    } else if let Some(bounds) = mask.bbox_in_crs(&dst_crs) {
        bounds
    } else {
        reproject_wgs84_bounds(mask.bbox, &dst_crs)?
    };
    Ok((dst_crs, bounds, epsg))
}

pub(in crate::http) fn stac_asset_selected_bands<'a>(
    pq: &'a ParsedQuery,
    asset_name: &str,
) -> Option<&'a [u16]> {
    pq.asset_bidx
        .iter()
        .find(|(n, _)| n == asset_name)
        .map(|(_, bands)| bands.as_slice())
}

pub(in crate::http) type ParsedDimsAndExt<'a> = (Option<(u32, u32)>, Option<&'a str>);

pub(in crate::http) fn parse_dims_and_ext<'a>(
    dims_ext_opt: Option<&'a str>,
    fallback_ext: Option<&'a str>,
) -> Result<ParsedDimsAndExt<'a>, TilerError> {
    match dims_ext_opt {
        Some(de) => {
            let (w, h, e) =
                parse_wxh_ext(de).map_err(|err| TilerError::BadRequest(err.to_string()))?;
            Ok((Some((w, h)), e))
        }
        None => Ok((None, fallback_ext)),
    }
}

type NativeStacReader = StacReader<cogzilla_tiler::CogStore, Arc<cogzilla_tiler::CogStore>>;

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
) -> Result<Bytes, TilerError> {
    // Resolved multi-asset requests omit the slot map when every slot selects
    // band 1. StacReader interprets an absent map as all bands of each asset.
    let slot_bands = slot_bands.or_else(|| {
        (assets.len() > 1 && assets.iter().any(|asset| asset.band_count() > 1))
            .then(|| vec![1; assets.len()])
    });
    let reader = stac_reader_from_assets(engine, item, names, assets, slot_bands, None);
    let out = reader.render(geobox, plan).await?;
    debug_assert_ne!(out.path, RenderPath::Generic);
    Ok(out.bytes)
}

pub(super) fn primary_query_dims_with_ortho(
    engine: &TileEngine,
    asset: &StacRasterAsset,
    query: &BboxDimsQuery<'_>,
) -> (u32, u32) {
    match asset {
        StacRasterAsset::Cog(cog) => resolve_bbox_query_dims_with_ortho(engine, cog, query),
        StacRasterAsset::Zarr(_) => cogzilla_tiler::plan::dims::bbox_aspect_dims(
            query.dst_bbox,
            query.max_dim,
            query.q_w,
            query.q_h,
        ),
    }
}

pub(super) fn primary_resample(
    engine: &TileEngine,
    pq: &ParsedQuery,
    asset: &StacRasterAsset,
    dst_epsg: u16,
) -> ResampleMode {
    match asset {
        StacRasterAsset::Cog(cog) => resolve_resample(Some(engine), pq, Some(cog), dst_epsg),
        StacRasterAsset::Zarr(z) => {
            let same_crs = CrsModel::from_epsg(u32::from(dst_epsg)).is_ok_and(|dst| {
                cogzilla_tiler::plan::dims::is_same_resample_crs(&z.geo.crs.model, &dst, false)
            });
            if same_crs { pq.resample } else { pq.reproject }
        }
    }
}

pub(super) fn primary_resample_for_tms(
    engine: &TileEngine,
    pq: &ParsedQuery,
    asset: &StacRasterAsset,
    tms_id: &str,
) -> ResampleMode {
    match asset {
        StacRasterAsset::Cog(cog) => resolve_resample_for_tms(Some(engine), pq, Some(cog), tms_id),
        StacRasterAsset::Zarr(z) => cogzilla_tiler::plan::dims::resolve_resample_for_crs_and_tms(
            pq.resample,
            pq.reproject,
            &z.geo.crs.model,
            tms_id,
        ),
    }
}

pub(super) fn target_grid_asset<'a>(
    assets: &'a [StacRasterAsset],
    style: &RenderStyle,
) -> &'a StacRasterAsset {
    &assets[target_grid_asset_index(assets.len(), style)]
}

pub(super) async fn build_resolved_style_for_assets(
    engine: &TileEngine,
    pq: &mut ParsedQuery,
    assets: &[StacRasterAsset],
    spec: &OutputStyleSpec<'_>,
) -> Result<RenderStyle, TilerError> {
    if assets.iter().all(|a| matches!(a, StacRasterAsset::Cog(_))) {
        let cogs: Vec<_> = assets.iter().filter_map(|a| a.as_cog().cloned()).collect();
        build_resolved_style_for_output(engine, pq, &cogs, spec).await
    } else {
        build_style_for_output(pq, spec.default_bands, spec.sample_type, spec.fmt, spec.ct)
    }
}

pub(super) async fn asset_info_json(
    engine: &TileEngine,
    asset: &StacRasterAsset,
    bounds_crs: Option<&(cogzilla_tiler::CrsModel, u16)>,
    ortho: &cogzilla_tiler::ortho::OrthoOptions,
) -> Result<(serde_json::Value, [f64; 4]), TilerError> {
    let (mut info, wgs84, native) = match asset {
        StacRasterAsset::Cog(cog) => {
            let rpc = resolve_metadata_rpc(&engine.tiler, cog, ortho).await?;
            let native = if bounds_crs.is_some() && cog.index.full_res().gcp_poly.is_none() {
                Some(dataset_native_crs_and_bounds_resolved(
                    &engine.tiler,
                    cog,
                    rpc.as_ref(),
                )?)
            } else {
                None
            };
            let info = build_cog_info_resolved(&engine.tiler, cog, rpc.as_ref())?;
            let wgs84 = CogReader::from_opened(Arc::clone(&engine.tiler), Arc::clone(cog))
                .info_resolved(rpc)?
                .bounds_wgs84;
            (info, wgs84, native)
        }
        StacRasterAsset::Zarr(z) => (
            crate::http::zarr::build_zarr_asset_info_value(z),
            z.wgs84_bounds,
            None,
        ),
    };
    if bounds_crs.is_some() {
        let native_ref = native.as_ref().map(|(c, e, b)| (c, *e, *b));
        apply_info_bounds_crs_with_native(&mut info, wgs84, native_ref, bounds_crs)?;
    }
    Ok((info, wgs84))
}

pub(super) type PreResolvedStacEpochAssets<'a> = (
    &'a [StacRasterAsset],
    &'a [usize],
    &'a [usize],
    EpochFootprintMode,
);

pub(super) async fn compute_epochs_wgs84_bounds(
    engine: &TileEngine,
    items: &[Arc<StacItem>],
    pre_resolved: Option<PreResolvedStacEpochAssets<'_>>,
    pq: &ParsedQuery,
) -> Result<[f64; 4], TilerError> {
    let ortho = pq.ortho_options();
    let specs = crate::stac::asset_specs(&pq.asset_entries);
    compute_epochs_wgs84_bounds_native(
        &engine.tiler,
        items,
        pre_resolved,
        &pq.assets,
        &specs,
        &pq.asset_bidx_by_name,
        pq.expr_raw.as_deref(),
        &pq.bidx,
        &ortho,
        |item, names| async move {
            let slot_opts = stac_zarr_slot_opts(pq, &names);
            let (_, resolved, _) = resolve_stac_assets_poly(
                engine,
                &item,
                &names,
                &slot_opts,
                None,
                &pq.stac_zarr_open_opts(None, false),
            )
            .await?;
            Ok(resolved.as_polymorphic())
        },
    )
    .await
}

/// [`compute_epochs_wgs84_bounds`] over `raw`'s already opened `assets`.
pub(super) async fn raw_epochs_wgs84_bounds(
    engine: &TileEngine,
    raw: &ResolvedStacRaw,
    assets: &[StacRasterAsset],
    pq: &ParsedQuery,
) -> Result<[f64; 4], TilerError> {
    let slot_epochs = raw.slot_epochs();
    let pre_resolved = (
        assets,
        slot_epochs.as_slice(),
        raw.referenced_epochs(),
        raw.footprint_mode(),
    );
    compute_epochs_wgs84_bounds(engine, raw.items(), Some(pre_resolved), pq).await
}

pub(super) fn check_epochs_intersect_wgs84(
    engine: &TileEngine,
    r: &ResolvedStacExpanded,
    query_wgs: [f64; 4],
) -> Result<(), TilerError> {
    if r.items.len() <= 1 {
        return Ok(());
    }
    let bounds: Vec<_> = r
        .assets
        .iter()
        .map(|a| a.wgs84_bounds(&engine.tiler).ok())
        .collect();
    check_epoch_bounds_overlap(
        &bounds,
        &r.slot_epochs,
        &r.referenced_epochs,
        r.footprint_mode,
        query_wgs,
    )
}

async fn open_multi_epoch_raw(
    engine: &TileEngine,
    items: Vec<Arc<StacItem>>,
    plan: crate::stac::MultiEpochPlan,
    pq: &ParsedQuery,
    nodata: Option<f64>,
    require_pinned: bool,
) -> Result<ResolvedMultiEpoch, TilerError> {
    let resolved = crate::stac::open_multi_epoch_assets(
        engine,
        &items,
        &plan,
        &pq.stac_zarr_open_opts(nodata, require_pinned),
    )
    .await?;
    Ok(ResolvedMultiEpoch {
        items,
        resolved,
        plan,
    })
}

pub(super) fn apply_epoch_selection(pq: &mut ParsedQuery, expanded: &ResolvedStacExpanded) {
    pq.expr_raw = expanded.rewritten_expr.clone();
    pq.asset_exprs.clear();
    pq.asset_bidx.clear();
    if expanded.clears_global_bidx() {
        pq.bidx.clear();
    }
}

/// Opened STAC assets bundled with both the pre-expansion logical view (for per-asset dtype
/// rules) and the post-expansion slot view (for rendering and per-slot fills), eliminating
/// post-render STAC reopens (#3388).
#[derive(Debug)]
pub(in crate::http) struct StacOpenedForRender {
    pub(in crate::http) expanded: ResolvedStacExpanded,
    pub(in crate::http) logical_assets: Vec<StacRasterAsset>,
    pub(in crate::http) single_names: Option<Vec<String>>,
    pub(in crate::http) raw_rewritten_expr: Option<String>,
}

impl std::ops::Deref for StacOpenedForRender {
    type Target = ResolvedStacExpanded;
    fn deref(&self) -> &Self::Target {
        &self.expanded
    }
}

impl StacOpenedForRender {
    /// [`compute_epochs_wgs84_bounds`] over the assets already opened here.
    pub(super) async fn epochs_wgs84_bounds(
        &self,
        engine: &TileEngine,
        pq: &ParsedQuery,
    ) -> Result<[f64; 4], TilerError> {
        let pre_resolved = (
            self.assets.as_slice(),
            self.slot_epochs.as_slice(),
            self.referenced_epochs.as_slice(),
            self.footprint_mode,
        );
        compute_epochs_wgs84_bounds(engine, &self.items, Some(pre_resolved), pq).await
    }
}

fn expand_raw_stac_for_render(
    raw: ResolvedStacRaw,
    pq: &mut ParsedQuery,
    route_mode: StacRouteMode<'_>,
) -> Result<StacOpenedForRender, TilerError> {
    match raw {
        ResolvedStacRaw::Single {
            item,
            names,
            resolved,
            rewritten_expr,
        } => {
            let raw_rewritten_expr = rewritten_expr.clone();
            let rewritten_expr = if route_mode.is_pgstac_item() {
                pq.expr_raw.clone()
            } else {
                rewritten_expr
            };
            let selection_opts = stac_entry_options(pq, &names);
            let logical_assets = resolved.as_polymorphic();
            let (assets, slot_bands) = expand_stac_asset_bidx(
                pq,
                &names,
                logical_assets.clone(),
                rewritten_expr,
                !route_mode.is_pgstac_item(),
            )?;
            let slot_epochs = vec![1usize; assets.len()];
            let single_names = Some(names.clone());
            Ok(StacOpenedForRender {
                expanded: ResolvedStacExpanded {
                    items: vec![item],
                    names,
                    assets,
                    slot_bands,
                    slot_epochs,
                    referenced_epochs: vec![1],
                    footprint_mode: EpochFootprintMode::Union,
                    slot_descriptions: None,
                    selection_opts,
                    rewritten_expr: pq.expr_raw.clone(),
                },
                logical_assets,
                single_names,
                raw_rewritten_expr,
            })
        }
        ResolvedStacRaw::Multi(multi) => {
            let expanded = cogzilla_tiler::stac::route_ops::finalize_multi_epoch_render(
                multi,
                pq.expr_raw.as_deref(),
                pq.asset_as_band,
            )?;
            apply_epoch_selection(pq, &expanded);
            let logical_assets = expanded.assets.clone();
            let raw_rewritten_expr = expanded.rewritten_expr.clone();
            Ok(StacOpenedForRender {
                expanded,
                logical_assets,
                single_names: None,
                raw_rewritten_expr,
            })
        }
    }
}

pub(super) async fn resolve_stac_epochs_raw_from_items(
    engine: &TileEngine,
    items: Vec<Arc<crate::stac::StacItem>>,
    pq: &ParsedQuery,
    expr_raw: Option<&str>,
    nodata: Option<f64>,
    require_pinned: bool,
) -> Result<ResolvedStacRaw, TilerError> {
    cogzilla_tiler::stac::route_ops::resolve_epoch_assets(
        &engine.tiler,
        &engine.store,
        items,
        &pq.assets,
        pq.stac_zarr_open_opts(nodata, require_pinned)
            .to_tiler_opts(&[], expr_raw),
        |names| stac_zarr_slot_opts(pq, names),
        || crate::stac::asset_specs(&pq.asset_entries),
        &pq.asset_bidx_by_name,
        &pq.bidx,
    )
    .await
}

pub(super) async fn resolve_stac_epochs_raw(
    engine: &TileEngine,
    stac_source: &StacSource,
    pq: &ParsedQuery,
    expr_raw: Option<&str>,
    nodata: Option<f64>,
    require_pinned: bool,
) -> Result<ResolvedStacRaw, TilerError> {
    let items = stac_source.load_epochs(engine).await?;
    resolve_stac_epochs_raw_from_items(engine, items, pq, expr_raw, nodata, require_pinned).await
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
) -> Result<SelectedStacTilePlan, TilerError> {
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
) -> Result<StacOpenedForRender, TilerError> {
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
            ResolvedStacRaw::Single {
                item,
                names,
                resolved,
                rewritten_expr,
            }
        }
        Err(items) => {
            let Some(multi_plan) = plan.multi_epoch_plan else {
                return Err(TilerError::BadRequest(
                    "internal error: multi-epoch plan missing".into(),
                ));
            };
            ResolvedStacRaw::Multi(
                open_multi_epoch_raw(engine, items, multi_plan, pq, pq.nodata, require_pinned)
                    .await?,
            )
        }
    };
    expand_raw_stac_for_render(raw, pq, route_mode)
}

pub(in crate::http) async fn resolve_stac_epochs_for_render_items(
    engine: &TileEngine,
    items: Vec<Arc<crate::stac::StacItem>>,
    pq: &mut ParsedQuery,
    route_mode: StacRouteMode<'_>,
    require_pinned: bool,
) -> Result<StacOpenedForRender, TilerError> {
    let raw = resolve_stac_epochs_raw_from_items(
        engine,
        items,
        pq,
        pq.expr_raw.as_deref(),
        pq.nodata,
        require_pinned,
    )
    .await?;
    expand_raw_stac_for_render(raw, pq, route_mode)
}

pub(in crate::http) async fn resolve_stac_epochs_for_render(
    engine: &TileEngine,
    stac_source: &StacSource,
    pq: &mut ParsedQuery,
    route_mode: StacRouteMode<'_>,
    require_pinned: bool,
) -> Result<StacOpenedForRender, TilerError> {
    let items = stac_source.load_epochs(engine).await?;
    resolve_stac_epochs_for_render_items(engine, items, pq, route_mode, require_pinned).await
}

#[cfg(test)]
mod tests;
