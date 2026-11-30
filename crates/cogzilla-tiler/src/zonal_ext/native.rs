//! Native-grid exact zonal statistics for multi-COG expressions and mosaic folds,
//! plus `GeoBox`-aligned zone label burning.

use std::sync::Arc;

use cogzilla_catalog::CatalogError;
use cogzilla_catalog::pixel_selection::{Fold, Selected, Selection};
use cogzilla_io::OpenedCog;
use cogzilla_io::zones::ZoneFeature;
use cogzilla_proj::CrsModel;
use cogzilla_tiff::PlanarConfig;
use cogzilla_tms::GeoBox;
use cogzilla_zonal::{
    BurnMode, BurnedLabels, HistDtype, PolygonMask, StatsOptions, geom_kind_for_mask,
};
use futures_util::future::try_join_all;

use crate::block_store::CogBlockStore;
use crate::cog::{TilerContext, block_in_place_if_multithread};
use crate::error::TilerError;
use crate::multi_cog::validate_multi_cog_grid;
use crate::zonal_native::{
    ExactGeomContext, ExactWindowAdmission, ExactWindowCaps, MAX_EXACT_BLOCKS, TileWindow,
    admit_exact_window, band_description, empty_zonal_stats_json, needed_expr_bands, scale_offset,
    select_default_bands, stitch_parallel,
};

pub use crate::zonal_native::compute_native_exact_polygon_stats;

fn catalog_err_to_tiler(err: CatalogError) -> TilerError {
    match err {
        CatalogError::Io(e) => TilerError::Io(e),
        CatalogError::NotFound(msg) => TilerError::NotFound(msg),
        CatalogError::BadRequest(msg)
        | CatalogError::InvalidJson(msg)
        | CatalogError::InvalidCql2(msg) => TilerError::BadRequest(msg),
        CatalogError::Parquet(e) => TilerError::BadRequest(e.to_string()),
        CatalogError::Codec(e) => TilerError::BadRequest(e.to_string()),
    }
}

/// Burn vector zone features onto a [`GeoBox`] grid, delegating to [`cogzilla_zonal::burn_zones_to_grid`].
pub fn burn_zones_to_geobox(
    geobox: &GeoBox,
    features: &[ZoneFeature],
    source_crs: &CrsModel,
    mode: BurnMode<'_>,
) -> Result<BurnedLabels, TilerError> {
    cogzilla_zonal::burn_zones_to_grid(
        &geobox.crs,
        geobox.affine,
        geobox.width,
        geobox.height,
        features,
        source_crs,
        mode,
    )
    .map_err(Into::into)
}

/// Compute exact analytical coverage-weighted & ellipsoidal area-weighted expression statistics
/// across 1 or more same-grid STAC assets (`cogs[0]` = `b1`, `cogs[1]` = `b2`, ...) on their
/// native pixel grid. Returns `Ok(None)` if `cogs` have heterogeneous grids (so the caller can
/// fall back to reprojected bbox rendering).
#[allow(clippy::too_many_arguments)]
pub async fn compute_native_exact_multi_cog_expr_stats<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    slot_bands: Option<&[u16]>,
    pm: &PolygonMask,
    max_size: u32,
    unscale: bool,
    nodata_override: Option<f32>,
    exprs: &[(String, cogzilla_kernel::ExprProgram)],
    opts: &StatsOptions,
) -> Result<Option<serde_json::Value>, TilerError> {
    if cogs.is_empty() {
        return Err(TilerError::BadRequest("no assets provided".into()));
    }
    let primary = &cogs[0];
    let crs = ctx.get_or_build_crs(primary)?;
    if cogs.len() == 1 && slot_bands.is_none() {
        let mut opts_e = opts.clone();
        opts_e.expressions = Some(exprs.to_vec());
        return compute_native_exact_polygon_stats(
            ctx, primary, &crs, pm, max_size, unscale, nodata_override, &opts_e,
        )
        .await;
    }

    let slot_band = |slot: usize| {
        slot_bands
            .and_then(|s| s.get(slot))
            .map_or(0, |&b| usize::from(b.saturating_sub(1)))
    };
    let geom_kind = geom_kind_for_mask(pm);
    let ref_slots = needed_expr_bands(exprs);

    let (ifd_idx, proj) = match admit_exact_window(
        &primary.index.ifds, pm, &crs, max_size, opts,
        ExactWindowCaps { block_multiplier: Some(ref_slots.len().max(1)), retained_bands: Some(ref_slots.len()) },
        |i| validate_multi_cog_grid(cogs, i).is_ok(),
    )? {
        ExactWindowAdmission::Empty => {
            let entries = exprs
                .iter()
                .enumerate()
                .map(|(ei, (desc, _))| (format!("b{}", ei + 1), desc.clone()));
            return Ok(Some(empty_zonal_stats_json(entries, geom_kind, opts)));
        }
        ExactWindowAdmission::FallbackToResampled => return Ok(None),
        ExactWindowAdmission::Admitted(idx, proj) => (idx, *proj),
    };

    let ifd = &primary.index.ifds[ifd_idx];
    let win = TileWindow::from_proj(ifd, &proj);
    let base_indices = win.plane_indices(ifd, 0);

    for &b1 in &ref_slots {
        if (b1 as usize) == 0 || (b1 as usize) > cogs.len() {
            return Err(TilerError::BadRequest(format!(
                "expression band b{b1} out of range for {} asset(s)",
                cogs.len()
            )));
        }
    }

    let fetch_futs = ref_slots.iter().map(|&b1| {
        let slot = (b1 - 1) as usize;
        let asset_cog = &cogs[slot];
        let plane = slot_band(slot);
        let asset_ifd = &asset_cog.index.ifds[ifd_idx];
        let idx_vec = if slot_bands.is_some()
            && plane > 0
            && matches!(asset_ifd.planar_config, PlanarConfig::Planar)
        {
            win.plane_indices(asset_ifd, plane as u16)
        } else {
            base_indices.clone()
        };
        async move {
            let tiles = ctx.get_blocks(asset_cog, ifd_idx, &idx_vec).await?;
            Ok::<_, TilerError>((b1, slot, tiles))
        }
    });
    let fetched = try_join_all(fetch_futs).await?;

    let band_bufs: Vec<(u16, Vec<f32>)> = stitch_parallel(&fetched, win.n_px, &|_, (b1, slot, tiles)| {
        let asset_cog = &cogs[*slot];
        let asset_ifd = &asset_cog.index.ifds[ifd_idx];
        let b0 = slot_band(*slot);
        let in_block =
            if slot_bands.is_none() || matches!(asset_ifd.planar_config, PlanarConfig::Planar) { 0 } else { b0 };
        let px = win.stitch_tiles(
            tiles, in_block, asset_ifd.tile_width as usize, asset_ifd.tile_height as usize,
            nodata_override.or(asset_cog.index.nodata), scale_offset(asset_cog, b0, unscale),
        );
        (*b1, px)
    });

    let crs_owned = crs.clone();
    let p2c = ifd.pixel_to_crs;
    let opts_owned = opts.clone();
    let exprs_owned = exprs.to_vec();
    let band_dtype = if cogs.iter().all(|c| {
        HistDtype::for_sample_type(c.index.ifds[ifd_idx].sample_type, unscale) == HistDtype::Float32
    }) {
        HistDtype::Float32
    } else {
        HistDtype::Float64
    };
    let gpu_opt = ctx.gpu.as_ref().map(Arc::clone);
    let gpu_stats_counter = Arc::clone(&ctx.stats);
    let compute_cpu = move || -> serde_json::Value {
        let geom = ExactGeomContext::build(&proj, &crs_owned, &p2c, 0.0);
        geom.eval_expr_stats(
            &band_bufs,
            &exprs_owned,
            &opts_owned,
            band_dtype,
            gpu_opt.as_deref(),
            &gpu_stats_counter,
        )
    };

    let val = block_in_place_if_multithread(win.n_px >= 65_536, compute_cpu);
    Ok(Some(val))
}

/// Exact analytical zonal statistics for a mosaic polygon/line/point query when all
/// contributing assets share one native pixel grid (always true for a single-asset mosaic).
#[allow(clippy::too_many_arguments)]
pub async fn compute_native_exact_mosaic_fold_stats<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    assets: &[(String, Arc<OpenedCog>)],
    pm: &PolygonMask,
    max_size: u32,
    unscale: bool,
    nodata_override: Option<f32>,
    method: Selection,
    quality_expr: Option<&str>,
    max_fold_bytes: usize,
    opts: &StatsOptions,
) -> Result<Option<(serde_json::Value, Vec<String>)>, TilerError> {
    if assets.is_empty() {
        return Ok(None);
    }
    let primary = &assets[0].1;
    let crs = ctx.get_or_build_crs(primary)?;

    if assets.len() == 1
        && !matches!(
            method,
            Selection::Count
                | Selection::Stdev
                | Selection::Iqr
                | Selection::LastBandHigh
                | Selection::LastBandLow
                | Selection::QualityHigh
                | Selection::QualityLow
        )
    {
        let Some(stats) = compute_native_exact_polygon_stats(
            ctx, primary, &crs, pm, max_size, unscale, nodata_override, opts,
        )
        .await?
        else {
            return Ok(None);
        };
        return Ok(Some((stats, vec![assets[0].0.clone()])));
    }

    let cogs: Vec<Arc<OpenedCog>> = assets.iter().map(|(_, c)| c.clone()).collect();
    if cogs.iter().any(|c| c.index.full_res().gcp_poly.is_some())
        || validate_multi_cog_grid(&cogs, 0).is_err()
    {
        return Ok(None);
    }

    let full = primary.index.full_res();
    if let Some(b) = opts.bidx.as_deref() {
        for &b1 in b {
            if b1 == 0 || b1 > full.samples_per_pixel {
                return Err(TilerError::BadRequest(format!(
                    "band index b{b1} out of range (dataset has {} bands)",
                    full.samples_per_pixel
                )));
            }
        }
    }
    let mut sel_bands = select_default_bands(full, opts.bidx.as_deref());
    if method == Selection::Count && sel_bands.len() > 1 {
        sel_bands.truncate(1);
    }
    let nb = sel_bands.len();
    if nb == 0 {
        return Ok(None);
    }
    if method.by_last_band() && nb < 2 {
        return Err(TilerError::BadRequest(
            "pixel_selection by the last band needs at least two bands".into(),
        ));
    }

    let band_descs: Vec<String> = sel_bands.iter().map(|&b| band_description(primary, b)).collect();
    let geom_kind = geom_kind_for_mask(pm);
    let out_key_desc = |bi: usize| {
        if method == Selection::Count {
            ("b1".to_string(), "count".to_string())
        } else {
            (format!("b{}", sel_bands[bi]), band_descs[bi].clone())
        }
    };
    let empty_result = || {
        let out_nb = if method == Selection::Count {
            1
        } else if method.by_last_band() {
            nb.saturating_sub(1).max(1)
        } else {
            nb
        };
        empty_zonal_stats_json((0..out_nb).map(out_key_desc), geom_kind, opts)
    };

    let (ifd_idx, proj) = match admit_exact_window(
        &primary.index.ifds, pm, &crs, max_size, opts,
        ExactWindowCaps { block_multiplier: None, retained_bands: None },
        |i| validate_multi_cog_grid(&cogs, i).is_ok(),
    )? {
        ExactWindowAdmission::Empty => return Ok(Some((empty_result(), Vec::new()))),
        ExactWindowAdmission::FallbackToResampled => return Ok(None),
        ExactWindowAdmission::Admitted(idx, proj) => (idx, *proj),
    };
    if method == Selection::Count && proj.clipped_outside {
        return Ok(None);
    }

    let ifd = &primary.index.ifds[ifd_idx];
    let win = TileWindow::from_proj(ifd, &proj);
    let scene_samples = nb
        .checked_mul(win.n_px)
        .ok_or_else(|| TilerError::BadRequest("pixel_selection buffer size overflow".into()))?;
    let scene_bytes = scene_samples
        .checked_mul(4)
        .ok_or_else(|| TilerError::BadRequest("pixel_selection buffer size overflow".into()))?;
    if scene_bytes > max_fold_bytes {
        return Err(TilerError::BadRequest(format!(
            "pixel_selection working buffer exceeds memory budget ({} MiB limit); reduce max_size or band count",
            max_fold_bytes / (1024 * 1024)
        )));
    }
    Fold::<f32>::check_working_limit(method, nb, win.n_px, max_fold_bytes, "max_size or band count")
        .map_err(catalog_err_to_tiler)?;
    Fold::<f32>::check_held_limit(method, 1, nb, win.n_px, max_fold_bytes, "max_size or band count")
        .map_err(catalog_err_to_tiler)?;

    let grid_blocks = win.blocks_x.saturating_mul(win.blocks_y);
    let any_planar = cogs
        .iter()
        .any(|c| matches!(c.index.ifds[ifd_idx].planar_config, PlanarConfig::Planar));
    let max_per_asset_blocks = if any_planar {
        nb.saturating_mul(grid_blocks)
    } else {
        grid_blocks
    };
    if grid_blocks > MAX_EXACT_BLOCKS || max_per_asset_blocks > MAX_EXACT_BLOCKS {
        return Ok(None);
    }

    let integer = !unscale && !matches!(
        ifd.sample_type,
        cogzilla_raster::SampleType::Float16
            | cogzilla_raster::SampleType::Float32
            | cogzilla_raster::SampleType::Float64
    );
    let absent = nodata_override.or(primary.index.nodata).unwrap_or(0.0);
    let mut fold = Fold::<f32>::new(method, nb, win.n_px, integer)
        .absent_as(absent)
        .with_quality_expr(quality_expr)
        .map_err(catalog_err_to_tiler)?;
    let mut taken = 0usize;
    let mut used_assets: Vec<String> = Vec::new();
    let mut scene_buf = vec![f32::NAN; scene_samples];

    for (scene_i, (url, asset_cog)) in assets.iter().enumerate() {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        if scene_i > 0 {
            tokio::task::consume_budget().await;
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        let _ = scene_i;
        let asset_ifd = &asset_cog.index.ifds[ifd_idx];
        if sel_bands.iter().any(|&b1| b1 > asset_ifd.samples_per_pixel) {
            continue;
        }
        taken += 1;
        Fold::<f32>::check_held_limit(method, taken, nb, win.n_px, max_fold_bytes, "max_size or band count")
            .map_err(catalog_err_to_tiler)?;
        scene_buf.fill(f32::NAN);
        let eff_nodata = nodata_override.or(asset_cog.index.nodata);
        let (all_tiles, is_planar) = win.fetch_cog_tiles(ctx, asset_cog, ifd_idx, &sel_bands).await?;
        let per_plane = win.blocks_x * win.blocks_y;
        for (plane_i, &b1) in sel_bands.iter().enumerate() {
            let b0 = (b1 - 1) as usize;
            let (slice, band_in_tile) = if is_planar {
                (&all_tiles[plane_i * per_plane..(plane_i + 1) * per_plane], 0)
            } else {
                (&all_tiles[..], b0)
            };
            let dst_plane = &mut scene_buf[plane_i * win.n_px..(plane_i + 1) * win.n_px];
            win.stitch_tiles_into(
                slice, band_in_tile, win.tw, win.th, eff_nodata,
                scale_offset(asset_cog, b0, unscale), dst_plane,
            );
        }
        fold.add(scene_buf.iter().copied());
        used_assets.push(url.clone());
        if fold.is_done() {
            break;
        }
    }

    let (out_nb, combined): (usize, Vec<f32>) = match fold.finish() {
        Some(Selected { bands, values }) => (bands, values),
        None => return Ok(Some((empty_result(), used_assets))),
    };

    let crs_owned = crs.clone();
    let p2c = ifd.pixel_to_crs;
    let opts_owned = opts.clone();
    let compute_cpu = move || -> serde_json::Value {
        let geom = ExactGeomContext::build(&proj, &crs_owned, &p2c, 1.0);
        let mut out = serde_json::Map::new();
        for bi in 0..out_nb {
            let plane = &combined[bi * win.n_px..(bi + 1) * win.n_px];
            let (key, desc) = out_key_desc(bi);
            out.insert(key, geom.stats_for_plane(plane, &desc, &opts_owned));
        }
        serde_json::Value::Object(out)
    };

    let val = block_in_place_if_multithread(win.n_px >= 65_536, compute_cpu);
    Ok(Some((val, used_assets)))
}
