//! Shared asset-resolution, bounds, and multi-epoch planning helpers for `/stac/*`.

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
        engine,
        item,
        &pq.assets,
        &slot_opts,
        pq.zarr_variable.as_deref(),
        pq.zarr_group.as_deref(),
        &pq.zarr_sel,
        pq.zarr_decode_times,
        expr_raw,
        nodata,
        require_pinned,
    )
    .await
}

pub(super) fn asset_crs_and_bounds(
    engine: &TileEngine,
    asset: &StacRasterAsset,
) -> Result<(cogzilla_proj::CrsModel, u32, u32, [f64; 4], f64, Option<u16>, Option<[f64; 4]>), EngineError> {
    asset_crs_and_bounds_with_ortho(engine, asset, &cogzilla_tiler::ortho::OrthoOptions::default())
}

pub(super) fn asset_crs_and_bounds_with_ortho(
    engine: &TileEngine,
    asset: &StacRasterAsset,
    ortho: &cogzilla_tiler::ortho::OrthoOptions,
) -> Result<(cogzilla_proj::CrsModel, u32, u32, [f64; 4], f64, Option<u16>, Option<[f64; 4]>), EngineError> {
    match asset {
        StacRasterAsset::Cog(cog) => {
            let crs = engine.get_or_build_crs(cog)?;
            let full = cog.index.full_res();
            let wgs84 = cogzilla_tiler::ortho::cog_wgs84_bounds_with_ortho(&engine.tiler, cog, ortho)?;
            let coarsest = cog.index.ifds.last().unwrap();
            let ov_factor = (full.width as f64 / coarsest.width.max(1) as f64)
                .max(full.height as f64 / coarsest.height.max(1) as f64);
            let (nat_epsg, nat_bbox) = cog_native_epsg_and_bounds(cog);
            Ok((crs, full.width, full.height, wgs84, ov_factor, nat_epsg, Some(nat_bbox)))
        }
        StacRasterAsset::Zarr(z) => {
            let w = z.meta.shape[z.dims.x_axis] as u32;
            let h = z.meta.shape[z.dims.y_axis] as u32;
            Ok((
                z.geo.crs.model.clone(),
                w,
                h,
                z.wgs84_bounds,
                1.0,
                z.geo.crs.epsg,
                Some(z.geo.bounds),
            ))
        }
    }
}

pub(super) fn asset_zoom_range(
    engine: &TileEngine,
    asset: &StacRasterAsset,
    tms: &cogzilla_tms::TmsDef,
    ortho: &cogzilla_tiler::ortho::OrthoOptions,
) -> Result<(u8, u8), EngineError> {
    match asset {
        StacRasterAsset::Cog(cog) => {
            cogzilla_tiler::ortho::cog_tms_zoom_range_with_ortho(&engine.tiler, cog, tms.id, ortho)
                .map_err(Into::into)
        }
        StacRasterAsset::Zarr(z) => Ok(crate::http::zarr::zarr_zoom_range(tms, z)),
    }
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
    if let BandRequest::Pansharpen {
        bands_1based,
        band_count,
        ..
    } = bands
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
        let cogs: Vec<Arc<cogzilla_io::OpenedCog>> =
            assets.iter().filter_map(|a| a.as_cog().cloned()).collect();
        build_resolved_band_request_for_output(engine, pq, &cogs, slot_bands, data_bands, st, fmt, ct)
            .await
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
    match asset {
        StacRasterAsset::Cog(cog) => {
            let mut info = build_cog_info_with_ortho(&engine.tiler, cog, ortho)?;
            if bounds_crs.is_some() {
                let wgs84 = cogzilla_tiler::ortho::cog_wgs84_bounds_with_ortho(&engine.tiler, cog, ortho)?;
                apply_info_bounds_crs(&mut info, wgs84, bounds_crs)?;
            }
            Ok(info)
        }
        StacRasterAsset::Zarr(z) => {
            let mut info = crate::http::zarr::build_zarr_asset_info_value(z);
            if bounds_crs.is_some() {
                apply_info_bounds_crs(&mut info, z.wgs84_bounds, bounds_crs)?;
            }
            Ok(info)
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn asset_intersects_tile(
    engine: &TileEngine,
    asset: &StacRasterAsset,
    tms: &str,
    coord: TileCoord,
    buffer: f32,
    tile_size: u32,
    dst_crs: &cogzilla_proj::CrsModel,
    tile_bbox: [f64; 4],
    ortho: &cogzilla_tiler::ortho::OrthoOptions,
) -> Result<bool, EngineError> {
    match asset {
        StacRasterAsset::Cog(cog) => {
            tile_intersects_cog_with_ortho(engine, cog, tms, coord, buffer, tile_size, ortho)
        }
        StacRasterAsset::Zarr(z) => Ok(crate::http::zarr::zarr_asset_covers_bbox(z, dst_crs, tile_bbox)),
    }
}

fn wgs84_boxes_intersect(a: [f64; 4], b: [f64; 4]) -> bool {
    a[0] < b[2] && a[2] > b[0] && a[1] < b[3] && a[3] > b[1]
}

fn combine_epoch_bboxes(
    per_epoch: &[[f64; 4]],
    mode: EpochFootprintMode,
) -> Result<[f64; 4], EngineError> {
    let mut acc = match mode {
        EpochFootprintMode::Intersection => [
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::INFINITY,
        ],
        EpochFootprintMode::Union => [
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ],
    };
    for b in per_epoch {
        match mode {
            EpochFootprintMode::Intersection => {
                acc[0] = acc[0].max(b[0]);
                acc[1] = acc[1].max(b[1]);
                acc[2] = acc[2].min(b[2]);
                acc[3] = acc[3].min(b[3]);
            }
            EpochFootprintMode::Union => {
                acc[0] = acc[0].min(b[0]);
                acc[1] = acc[1].min(b[1]);
                acc[2] = acc[2].max(b[2]);
                acc[3] = acc[3].max(b[3]);
            }
        }
    }
    if !acc.iter().all(|v| v.is_finite()) || acc[0] >= acc[2] || acc[1] >= acc[3] {
        return Err(EngineError::NotFound(
            "multi-epoch STAC items have no spatial overlap".into(),
        ));
    }
    Ok(acc)
}

pub(super) async fn compute_epochs_wgs84_bounds(
    engine: &TileEngine,
    items: &[Arc<StacItem>],
    pre_resolved: Option<(&[StacRasterAsset], &[usize], &[usize], EpochFootprintMode)>,
    pq: &ParsedQuery,
) -> Result<[f64; 4], EngineError> {
    let ortho = pq.ortho_options();
    let union_assets = |assets: &[StacRasterAsset]| -> Result<[f64; 4], EngineError> {
        let mut acc = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
        for asset in assets {
            let b = asset.wgs84_bounds_with_ortho(engine, &ortho)?;
            acc[0] = acc[0].min(b[0]);
            acc[1] = acc[1].min(b[1]);
            acc[2] = acc[2].max(b[2]);
            acc[3] = acc[3].max(b[3]);
        }
        if !acc.iter().all(|v| v.is_finite()) {
            return Err(EngineError::BadRequest("STAC item has no valid bounds".into()));
        }
        Ok(acc)
    };
    if items.len() <= 1 {
        let item = items
            .first()
            .ok_or_else(|| EngineError::BadRequest("missing STAC item".into()))?;
        if let Some(b) = item.bbox.filter(|_| !ortho.is_explicitly_requested()) {
            return Ok(b);
        }
        if let Some((a, _, _, _)) = pre_resolved {
            return union_assets(a);
        }
        let names: Vec<String> = if pq.assets.is_empty() && pq.expr_raw.is_none() {
            item.assets.keys().take(16).cloned().collect()
        } else {
            select_stac_asset_names(item, &pq.assets, pq.expr_raw.as_deref())?
        };
        let slot_opts = stac_zarr_slot_opts(pq, &names);
        let (_, resolved, _) = resolve_stac_assets_poly(
            engine,
            item,
            &names,
            &slot_opts,
            pq.zarr_variable.as_deref(),
            pq.zarr_group.as_deref(),
            &pq.zarr_sel,
            pq.zarr_decode_times,
            None,
            None,
            false,
        )
        .await?;
        return union_assets(&resolved.as_polymorphic());
    }

    let (mode, referenced_epochs) = if let Some((_, _, refs, mode)) = pre_resolved {
        (mode, refs.to_vec())
    } else if !pq.assets.is_empty() || pq.expr_raw.is_some() {
        let plan = crate::stac::plan_multi_epoch_stac(
            items,
            &pq.asset_entries,
            &pq.asset_bidx_by_name,
            pq.expr_raw.as_deref(),
            &pq.bidx,
        )?;
        (plan.footprint_mode, plan.referenced_epochs)
    } else {
        (EpochFootprintMode::Intersection, (1..=items.len()).collect())
    };

    let mut per_epoch = Vec::with_capacity(referenced_epochs.len());
    for epoch in referenced_epochs {
        let item = &items[epoch - 1];
        if let Some(b) = item.bbox {
            per_epoch.push(b);
            continue;
        }
        let mut ep_assets = Vec::new();
        if let Some((assets, epochs, _, _)) = pre_resolved {
            for (asset, &ep) in assets.iter().zip(epochs) {
                if ep == epoch {
                    ep_assets.push(asset.clone());
                }
            }
        }
        if ep_assets.is_empty() {
            let names: Vec<String> = item.assets.keys().take(16).cloned().collect();
            let slot_opts = stac_zarr_slot_opts(pq, &names);
            let (_, resolved, _) = resolve_stac_assets_poly(
                engine,
                item,
                &names,
                &slot_opts,
                pq.zarr_variable.as_deref(),
                pq.zarr_group.as_deref(),
                &pq.zarr_sel,
                pq.zarr_decode_times,
                None,
                None,
                false,
            )
            .await?;
            ep_assets = resolved.as_polymorphic();
        }
        let b = union_assets(&ep_assets).map_err(|_| {
            EngineError::BadRequest(format!("STAC epoch t{epoch} has no valid bounds"))
        })?;
        per_epoch.push(b);
    }
    combine_epoch_bboxes(&per_epoch, mode)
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
    let mut epoch_hit = vec![false; referenced_epochs.len()];
    let default_ortho = cogzilla_tiler::ortho::OrthoOptions::default();
    for (idx, asset) in assets.iter().enumerate() {
        let ep = slot_epochs.get(idx).copied().unwrap_or(1);
        let Some(pos) = referenced_epochs.iter().position(|&e| e == ep) else {
            continue;
        };
        if !epoch_hit[pos]
            && let Ok(b) = asset.wgs84_bounds_with_ortho(engine, &default_ortho)
            && wgs84_boxes_intersect(b, query_wgs)
        {
            epoch_hit[pos] = true;
        }
    }
    let ok = match footprint_mode {
        EpochFootprintMode::Intersection => !epoch_hit.is_empty() && epoch_hit.iter().all(|&h| h),
        EpochFootprintMode::Union => epoch_hit.iter().any(|&h| h),
    };
    if !ok {
        return Err(EngineError::NotFound(
            "query bounds are outside multi-epoch STAC overlap".into(),
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn check_epochs_intersect_tile(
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
    let mut epoch_hit = vec![false; referenced_epochs.len()];
    let mut any_intersects = false;
    for (idx, asset) in assets.iter().enumerate() {
        if asset_intersects_tile(
            engine, asset, tms, coord, buffer, tile_size, dst_crs, tile_bbox, ortho,
        )
        .await?
        {
            any_intersects = true;
            let ep = slot_epochs.get(idx).copied().unwrap_or(1);
            if let Some(pos) = referenced_epochs.iter().position(|&e| e == ep) {
                epoch_hit[pos] = true;
            }
            if footprint_mode == EpochFootprintMode::Union {
                return Ok(true);
            }
        }
    }
    Ok(match footprint_mode {
        EpochFootprintMode::Intersection => !epoch_hit.is_empty() && epoch_hit.iter().all(|&h| h),
        EpochFootprintMode::Union => any_intersects,
    })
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
            items,
            names,
            resolved,
            rewritten_expr,
            plan: None,
            slot_epochs,
            referenced_epochs: vec![1],
            footprint_mode: EpochFootprintMode::Union,
        });
    }
    let plan = crate::stac::plan_multi_epoch_stac(
        &items,
        &pq.asset_entries,
        &pq.asset_bidx_by_name,
        expr_raw,
        &pq.bidx,
    )?;
    let resolved = crate::stac::open_multi_epoch_assets(
        engine,
        &items,
        &plan,
        pq.zarr_variable.as_deref(),
        pq.zarr_group.as_deref(),
        &pq.zarr_sel,
        pq.zarr_decode_times,
        nodata,
        require_pinned,
    )
    .await?;
    let slot_epochs: Vec<usize> = plan.selections.iter().map(|s| s.epoch_1based).collect();
    let names = plan.qualified_names.clone();
    let rewritten_expr = plan.rewritten_expr.clone();
    let referenced_epochs = plan.referenced_epochs.clone();
    let footprint_mode = plan.footprint_mode;
    Ok(ResolvedStacRaw {
        items,
        names,
        resolved,
        rewritten_expr,
        plan: Some(plan),
        slot_epochs,
        referenced_epochs,
        footprint_mode,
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
        engine,
        stac_source,
        pq,
        pq.expr_raw.as_deref(),
        pq.nodata,
        require_pinned,
    )
    .await?;
    if raw.items.len() == 1 {
        let rewritten_expr = if stac_prefix != "stac" {
            pq.expr_raw.clone()
        } else {
            raw.rewritten_expr
        };
        let selection_opts = stac_entry_options(pq, &raw.names);
        let (assets, slot_bands) = expand_stac_asset_bidx(
            pq,
            &raw.names,
            raw.resolved.as_polymorphic(),
            rewritten_expr.clone(),
            stac_prefix == "stac",
        )?;
        let slot_epochs = vec![1usize; assets.len()];
        return Ok(ResolvedStacExpanded {
            items: raw.items,
            names: raw.names,
            assets,
            slot_bands,
            slot_epochs,
            referenced_epochs: vec![1],
            footprint_mode: EpochFootprintMode::Union,
            slot_descriptions: None,
            selection_opts,
            rewritten_expr: pq.expr_raw.clone(),
        });
    }
    let plan = raw.plan.expect("multi-epoch plan present");
    let selection_opts: Vec<(Option<String>, Option<Vec<u16>>)> = plan
        .selections
        .iter()
        .map(|s| (s.own_expr.clone(), s.explicit_bidx.clone()))
        .collect();
    let pre_assets = raw.resolved.as_polymorphic();
    let slot_epochs = crate::stac::multi_epoch_slot_epochs(&plan, &pre_assets, pq.asset_as_band);
    let expr_orig = pq.expr_raw.take();
    let (assets, slot_bands, rewritten_expr, slot_descriptions) =
        crate::stac::finalize_multi_epoch_expr(
            &raw.items,
            &plan,
            pre_assets,
            expr_orig.as_deref(),
            pq.asset_as_band,
        )?;
    pq.expr_raw = rewritten_expr.clone();
    pq.asset_exprs.clear();
    pq.asset_bidx.clear();
    if rewritten_expr.is_some() || plan.selections.iter().any(|s| s.explicit_bidx.is_some()) {
        pq.bidx.clear();
    }
    Ok(ResolvedStacExpanded {
        items: raw.items,
        names: raw.names,
        assets,
        slot_bands,
        slot_epochs,
        referenced_epochs: raw.referenced_epochs,
        footprint_mode: raw.footprint_mode,
        slot_descriptions: Some(slot_descriptions),
        selection_opts,
        rewritten_expr,
    })
}
