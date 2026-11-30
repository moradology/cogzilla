//! Thin `/stac/*` asset-resolution, bounds, and multi-epoch planning glue over [`cogzilla_tiler::stac`].

use cogzilla_tiler::stac::server_helpers::check_epoch_bounds_overlap;
use cogzilla_tiler::stac::server_ops::{
    check_epochs_intersect_tile_native, compute_epochs_wgs84_bounds_native,
};

use super::*;
use crate::stac::{MultiEpochPlan, resolve_stac_assets_poly};

pub(super) async fn resolve_stac_poly(
    engine: &TileEngine,
    item: &StacItem,
    pq: &ParsedQuery,
    expr_raw: Option<&str>,
    nodata: Option<f32>,
    require_pinned: bool,
) -> Result<(Vec<String>, ResolvedAssets, Option<String>), EngineError> {
    let names = select_stac_asset_names(item, &pq.assets, expr_raw)?;
    let slot_opts = stac_zarr_slot_opts(pq, &names);
    resolve_stac_assets_poly(
        engine, item, &pq.assets, &slot_opts,
        pq.zarr_variable.as_deref(), pq.zarr_group.as_deref(), &pq.zarr_sel,
        pq.zarr_decode_times, expr_raw, nodata, require_pinned,
    )
    .await
}

pub(super) fn asset_crs_and_bounds(
    engine: &TileEngine,
    asset: &StacRasterAsset,
) -> Result<(cogzilla_proj::CrsModel, u32, u32, [f64; 4], f64, Option<u16>, Option<[f64; 4]>), EngineError> {
    asset.crs_and_bounds_with_ortho(&engine.tiler, &cogzilla_tiler::ortho::OrthoOptions::default())
        .map_err(Into::into)
}

pub(super) fn asset_crs_and_bounds_with_ortho(
    engine: &TileEngine,
    asset: &StacRasterAsset,
    ortho: &cogzilla_tiler::ortho::OrthoOptions,
) -> Result<(cogzilla_proj::CrsModel, u32, u32, [f64; 4], f64, Option<u16>, Option<[f64; 4]>), EngineError> {
    asset.crs_and_bounds_with_ortho(&engine.tiler, ortho).map_err(Into::into)
}

pub(super) fn asset_zoom_range(
    engine: &TileEngine,
    asset: &StacRasterAsset,
    tms: &cogzilla_tms::TmsDef,
    ortho: &cogzilla_tiler::ortho::OrthoOptions,
) -> Result<(u8, u8), EngineError> {
    asset.zoom_range(&engine.tiler, tms, ortho).map_err(Into::into)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn primary_query_dims_with_ortho(
    engine: &TileEngine,
    asset: &StacRasterAsset,
    dst_crs: &cogzilla_proj::CrsModel,
    src_wgs84: [f64; 4],
    dst_bbox: [f64; 4],
    max_size: u32,
    req_w: Option<u32>,
    req_h: Option<u32>,
    ortho: &cogzilla_tiler::ortho::OrthoOptions,
) -> (u32, u32) {
    match asset {
        StacRasterAsset::Cog(cog) => resolve_bbox_query_dims_with_ortho(
            engine, cog, dst_crs, src_wgs84, dst_bbox, max_size, req_w, req_h, ortho,
        ),
        StacRasterAsset::Zarr(_) => {
            let (dw, dh) = aspect_preserving_dims(dst_bbox, max_size);
            resolve_query_dims(dw, dh, req_w, req_h)
        }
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
        StacRasterAsset::Zarr(_) => pq.resample,
    }
}

pub(super) fn target_grid_asset<'a>(
    assets: &'a [StacRasterAsset],
    bands: &BandRequest,
) -> &'a StacRasterAsset {
    if let BandRequest::Pansharpen { bands_1based, band_count, .. } = bands
        && assets.len() > 1
    {
        let last_idx = usize::from(*band_count).saturating_sub(1).min(4);
        let pan_slot = usize::from(bands_1based[last_idx].saturating_sub(1)).min(assets.len() - 1);
        return &assets[pan_slot];
    }
    &assets[0]
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn build_resolved_band_request_for_assets(
    engine: &TileEngine,
    pq: &mut ParsedQuery,
    assets: &[StacRasterAsset],
    slot_bands: Option<&[u16]>,
    data_bands: u16,
    st: cogzilla_raster::SampleType,
    fmt: OutputFormat,
    ct: &str,
) -> Result<BandRequest, EngineError> {
    if assets.iter().all(|a| matches!(a, StacRasterAsset::Cog(_))) {
        let cogs: Vec<_> = assets.iter().filter_map(|a| a.as_cog().cloned()).collect();
        build_resolved_band_request_for_output(engine, pq, &cogs, slot_bands, data_bands, st, fmt, ct).await
    } else {
        build_band_request_for_output(pq, data_bands, st, fmt, ct)
    }
}

pub(super) fn asset_info_json(
    engine: &TileEngine,
    asset: &StacRasterAsset,
    bounds_crs: Option<&(cogzilla_proj::CrsModel, u16)>,
    ortho: &cogzilla_tiler::ortho::OrthoOptions,
) -> Result<serde_json::Value, EngineError> {
    let (mut info, wgs84) = match asset {
        StacRasterAsset::Cog(cog) => (
            build_cog_info_with_ortho(&engine.tiler, cog, ortho)?,
            cogzilla_tiler::ortho::cog_wgs84_bounds_with_ortho(&engine.tiler, cog, ortho)?,
        ),
        StacRasterAsset::Zarr(z) => (crate::http::zarr::build_zarr_asset_info_value(z), z.wgs84_bounds),
    };
    if bounds_crs.is_some() {
        apply_info_bounds_crs(&mut info, wgs84, bounds_crs)?;
    }
    Ok(info)
}

pub(super) async fn compute_epochs_wgs84_bounds(
    engine: &TileEngine,
    items: &[Arc<StacItem>],
    pre_resolved: Option<(&[StacRasterAsset], &[usize], &[usize], EpochFootprintMode)>,
    pq: &ParsedQuery,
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
                engine, &item, &names, &slot_opts, pq.zarr_variable.as_deref(),
                pq.zarr_group.as_deref(), &pq.zarr_sel, pq.zarr_decode_times, None, None, false,
            ).await.map_err(crate::stac::engine_err_to_tiler)?;
            Ok(resolved.as_polymorphic())
        },
    ).await.map_err(Into::into)
}

pub(super) fn check_epochs_intersect_wgs84(
    engine: &TileEngine,
    items: &[Arc<StacItem>],
    assets: &[StacRasterAsset],
    slot_epochs: &[usize],
    referenced_epochs: &[usize],
    footprint_mode: EpochFootprintMode,
    query_wgs: [f64; 4],
) -> Result<(), EngineError> {
    if items.len() <= 1 {
        return Ok(());
    }
    let default_ortho = cogzilla_tiler::ortho::OrthoOptions::default();
    let bounds: Vec<Option<[f64; 4]>> = assets
        .iter()
        .map(|a| a.wgs84_bounds_with_ortho(&engine.tiler, &default_ortho).ok())
        .collect();
    check_epoch_bounds_overlap(&bounds, slot_epochs, referenced_epochs, footprint_mode, query_wgs)
        .map_err(Into::into)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn check_epochs_intersect_tile(
    engine: &TileEngine,
    assets: &[StacRasterAsset],
    slot_epochs: &[usize],
    referenced_epochs: &[usize],
    footprint_mode: EpochFootprintMode,
    tms: &str,
    coord: TileCoord,
    buffer: f32,
    tile_size: u32,
    dst_crs: &cogzilla_proj::CrsModel,
    tile_bbox: [f64; 4],
    ortho: &cogzilla_tiler::ortho::OrthoOptions,
) -> Result<bool, EngineError> {
    check_epochs_intersect_tile_native(
        &engine.tiler, assets, slot_epochs, referenced_epochs, footprint_mode,
        tms, coord, buffer, tile_size, dst_crs, tile_bbox, ortho,
    )
    .map_err(Into::into)
}

pub(super) struct ResolvedStacRaw {
    pub(super) items: Vec<Arc<StacItem>>,
    pub(super) names: Vec<String>,
    pub(super) resolved: ResolvedAssets,
    pub(super) rewritten_expr: Option<String>,
    pub(super) plan: Option<MultiEpochPlan>,
    pub(super) slot_epochs: Vec<usize>,
    pub(super) referenced_epochs: Vec<usize>,
    pub(super) footprint_mode: EpochFootprintMode,
}

pub(super) async fn resolve_stac_epochs_raw(
    engine: &TileEngine,
    stac_source: &StacSource,
    pq: &ParsedQuery,
    expr_raw: Option<&str>,
    nodata: Option<f32>,
    require_pinned: bool,
) -> Result<ResolvedStacRaw, EngineError> {
    let items = stac_source.load_epochs(engine).await?;
    if items.len() == 1 {
        let (names, resolved, rewritten_expr) =
            resolve_stac_poly(engine, &items[0], pq, expr_raw, nodata, require_pinned).await?;
        let slot_epochs = vec![1usize; names.len()];
        return Ok(ResolvedStacRaw {
            items, names, resolved, rewritten_expr, plan: None, slot_epochs,
            referenced_epochs: vec![1], footprint_mode: EpochFootprintMode::Union,
        });
    }
    let plan = crate::stac::plan_multi_epoch_stac(
        &items, &pq.asset_entries, &pq.asset_bidx_by_name, expr_raw, &pq.bidx,
    )?;
    let resolved = crate::stac::open_multi_epoch_assets(
        engine, &items, &plan, pq.zarr_variable.as_deref(), pq.zarr_group.as_deref(),
        &pq.zarr_sel, pq.zarr_decode_times, nodata, require_pinned,
    ).await?;
    Ok(ResolvedStacRaw {
        slot_epochs: plan.selections.iter().map(|s| s.epoch_1based).collect(),
        names: plan.qualified_names.clone(),
        rewritten_expr: plan.rewritten_expr.clone(),
        referenced_epochs: plan.referenced_epochs.clone(),
        footprint_mode: plan.footprint_mode,
        items, resolved, plan: Some(plan),
    })
}

pub(super) struct ResolvedStacExpanded {
    pub(super) items: Vec<Arc<StacItem>>,
    pub(super) names: Vec<String>,
    pub(super) assets: Vec<StacRasterAsset>,
    pub(super) slot_bands: Option<Vec<u16>>,
    pub(super) slot_epochs: Vec<usize>,
    pub(super) referenced_epochs: Vec<usize>,
    pub(super) footprint_mode: EpochFootprintMode,
    pub(super) slot_descriptions: Option<Vec<String>>,
    pub(super) selection_opts: Vec<(Option<String>, Option<Vec<u16>>)>,
    pub(super) rewritten_expr: Option<String>,
}

pub(super) async fn resolve_stac_epochs_for_render(
    engine: &TileEngine,
    stac_source: &StacSource,
    pq: &mut ParsedQuery,
    stac_prefix: &str,
    require_pinned: bool,
) -> Result<ResolvedStacExpanded, EngineError> {
    let raw = resolve_stac_epochs_raw(
        engine, stac_source, pq, pq.expr_raw.as_deref(), pq.nodata, require_pinned,
    ).await?;
    if raw.items.len() == 1 {
        let rewritten_expr = if stac_prefix != "stac" { pq.expr_raw.clone() } else { raw.rewritten_expr };
        let selection_opts = stac_entry_options(pq, &raw.names);
        let (assets, slot_bands) = expand_stac_asset_bidx(
            pq, &raw.names, raw.resolved.as_polymorphic(), rewritten_expr, stac_prefix == "stac",
        )?;
        let slot_epochs = vec![1usize; assets.len()];
        return Ok(ResolvedStacExpanded {
            items: raw.items, names: raw.names, assets, slot_bands, slot_epochs,
            referenced_epochs: vec![1], footprint_mode: EpochFootprintMode::Union,
            slot_descriptions: None, selection_opts, rewritten_expr: pq.expr_raw.clone(),
        });
    }
    let plan = raw.plan.expect("multi-epoch plan present");
    let selection_opts = plan.selections.iter().map(|s| (s.own_expr.clone(), s.explicit_bidx.clone())).collect();
    let pre_assets = raw.resolved.as_polymorphic();
    let slot_epochs = crate::stac::multi_epoch_slot_epochs(&plan, &pre_assets, pq.asset_as_band);
    let expr_orig = pq.expr_raw.take();
    let (assets, slot_bands, rewritten_expr, slot_descriptions) =
        crate::stac::finalize_multi_epoch_expr(&raw.items, &plan, pre_assets, expr_orig.as_deref(), pq.asset_as_band)?;
    pq.expr_raw = rewritten_expr.clone();
    pq.asset_exprs.clear();
    pq.asset_bidx.clear();
    if rewritten_expr.is_some() || plan.selections.iter().any(|s| s.explicit_bidx.is_some()) {
        pq.bidx.clear();
    }
    Ok(ResolvedStacExpanded {
        items: raw.items, names: raw.names, assets, slot_bands, slot_epochs,
        referenced_epochs: raw.referenced_epochs, footprint_mode: raw.footprint_mode,
        slot_descriptions: Some(slot_descriptions), selection_opts, rewritten_expr,
    })
}
