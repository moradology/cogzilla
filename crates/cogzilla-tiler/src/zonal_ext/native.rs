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
    BurnMode, BurnedLabels, COV_EPS, HistDtype, PixelAreaModel, PolygonMask, ProjectedMaskWindow,
    StatsOptions, ZonalGeomKind, compute_f32_band_stats, compute_weighted_band_stats_with_geom,
    geom_kind_for_mask, insert_empty_geom_fields, rasterize_exact_coverage,
    rasterize_line_geodesic_lengths_m,
};
use futures_util::future::try_join_all;

use crate::block_store::CogBlockStore;
use crate::cog::{TilerContext, block_in_place_if_multithread};
use crate::error::TilerError;
use crate::gpu::{try_gpu_weighted_polygon_bands, try_gpu_weighted_polygon_exprs};
use crate::multi_cog::validate_multi_cog_grid;
use crate::zonal_native::{
    ExactWindowAdmission, ExactWindowCaps, MAX_EXACT_BLOCKS, admit_exact_window,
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
    match slot_bands {
        None => {
            exact_multi_cog_expr_stats::<S, false>(
                ctx,
                cogs,
                &[],
                pm,
                max_size,
                unscale,
                nodata_override,
                exprs,
                opts,
            )
            .await
        }
        Some(slots) => {
            exact_multi_cog_expr_stats::<S, true>(
                ctx,
                cogs,
                slots,
                pm,
                max_size,
                unscale,
                nodata_override,
                exprs,
                opts,
            )
            .await
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn exact_multi_cog_expr_stats<S: CogBlockStore, const SLOTS: bool>(
    ctx: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    slot_bands: &[u16],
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
    let slot_band = |slot: usize| {
        if SLOTS {
            slot_bands
                .get(slot)
                .map_or(0, |&b| usize::from(b.saturating_sub(1)))
        } else {
            0
        }
    };
    if cogs.len() == 1 && !SLOTS {
        let mut opts_e = opts.clone();
        opts_e.expressions = Some(exprs.to_vec());
        return compute_native_exact_polygon_stats(
            ctx,
            primary,
            &crs,
            pm,
            max_size,
            unscale,
            nodata_override,
            &opts_e,
        )
        .await;
    }

    let geom_kind = geom_kind_for_mask(pm);

    let empty_expr_result = || -> serde_json::Value {
        let mut out = serde_json::Map::new();
        for (ei, (desc, _)) in exprs.iter().enumerate() {
            let mut empty = compute_f32_band_stats(&[], desc, opts);
            if let Some(o) = empty.as_object_mut() {
                insert_empty_geom_fields(geom_kind, o);
            }
            out.insert(format!("b{}", ei + 1), empty);
        }
        serde_json::Value::Object(out)
    };

    let mut ref_slots: Vec<u16> = Vec::new();
    for (_, prog) in exprs {
        for &b1 in &prog.used_bands {
            if !ref_slots.contains(&b1) {
                ref_slots.push(b1);
            }
        }
    }

    let (ifd_idx, proj) = match admit_exact_window(
        &primary.index.ifds,
        pm,
        &crs,
        max_size,
        opts,
        ExactWindowCaps {
            block_multiplier: Some(ref_slots.len().max(1)),
            retained_bands: Some(ref_slots.len()),
        },
        |i| validate_multi_cog_grid(cogs, i).is_ok(),
    )? {
        ExactWindowAdmission::Empty => return Ok(Some(empty_expr_result())),
        ExactWindowAdmission::FallbackToResampled => return Ok(None),
        ExactWindowAdmission::Admitted(idx, proj) => (idx, *proj),
    };
    let ProjectedMaskWindow {
        polys_px,
        poly_area_px: total_poly_area_px_val,
        lines_px,
        pts_px,
        c0,
        c1,
        r0,
        r1,
        ..
    } = proj;
    let ifd = &primary.index.ifds[ifd_idx];
    let win_w = c1 - c0;
    let win_h = r1 - r0;
    let n_px = win_w.saturating_mul(win_h);

    let tw = ifd.tile_width as usize;
    let th = ifd.tile_height as usize;
    let tx0 = c0 / tw;
    let tx1 = (c1 - 1) / tw;
    let ty0 = r0 / th;
    let ty1 = (r1 - 1) / th;
    let blocks_x = tx1 - tx0 + 1;
    let blocks_y = ty1 - ty0 + 1;

    let mut indices = Vec::with_capacity(blocks_x * blocks_y);
    for ty in ty0..=ty1 {
        for tx in tx0..=tx1 {
            indices.push(Some(ifd.tile_index(tx as u32, ty as u32, 0) as u32));
        }
    }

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
        let idx_vec =
            if SLOTS && plane > 0 && matches!(asset_ifd.planar_config, PlanarConfig::Planar) {
                let mut planar = Vec::with_capacity(indices.len());
                for ty in ty0..=ty1 {
                    for tx in tx0..=tx1 {
                        planar.push(Some(
                            asset_ifd.tile_index(tx as u32, ty as u32, plane as u16) as u32,
                        ));
                    }
                }
                planar
            } else {
                indices.clone()
            };
        async move {
            let tiles = ctx.get_blocks(asset_cog, ifd_idx, &idx_vec).await?;
            Ok::<_, TilerError>((b1, slot, tiles))
        }
    });
    let fetched = try_join_all(fetch_futs).await?;

    let stitch_asset =
        |slot: usize, tiles: &[Option<Arc<cogzilla_codec::DecodedTile>>]| -> Vec<f32> {
            let asset_cog = &cogs[slot];
            let asset_ifd = &asset_cog.index.ifds[ifd_idx];
            let asset_tw = asset_ifd.tile_width as usize;
            let asset_th = asset_ifd.tile_height as usize;
            let eff_nodata = nodata_override.or(asset_cog.index.nodata);
            let b0 = slot_band(slot);
            let scale_off = unscale.then(|| {
                (
                    asset_cog.index.scales.get(b0).copied().unwrap_or(1.0),
                    asset_cog.index.offsets.get(b0).copied().unwrap_or(0.0),
                )
            });
            let in_block = if !SLOTS || matches!(asset_ifd.planar_config, PlanarConfig::Planar) {
                0
            } else {
                b0
            };
            let mut pixels = vec![f32::NAN; n_px];
            for (bi, tile_opt) in tiles.iter().enumerate() {
                let Some(tile) = tile_opt else { continue };
                let Some(band) = tile.bands.get(in_block) else {
                    continue;
                };
                let ty = ty0 + bi / blocks_x;
                let tx = tx0 + bi % blocks_x;
                let tile_x0 = tx * asset_tw;
                let tile_y0 = ty * asset_th;
                let rx0 = c0.max(tile_x0);
                let rx1 = c1.min(tile_x0 + asset_tw);
                let ry0 = r0.max(tile_y0);
                let ry1 = r1.min(tile_y0 + asset_th);
                let copy_w = rx1.saturating_sub(rx0);
                let copy_h = ry1.saturating_sub(ry0);
                cogzilla_kernel::copy_band_data_rect_to_f32(
                    &band.data,
                    asset_tw,
                    rx0 - tile_x0,
                    ry0 - tile_y0,
                    copy_w,
                    copy_h,
                    &mut pixels,
                    win_w,
                    rx0 - c0,
                    ry0 - r0,
                    eff_nodata,
                    scale_off,
                    true,
                );
            }
            pixels
        };

    #[cfg(not(target_arch = "wasm32"))]
    let band_bufs: Vec<(u16, Vec<f32>)> = if fetched.len() > 1 && n_px >= 65_536 {
        std::thread::scope(|s| {
            let handles: Vec<_> = fetched
                .iter()
                .map(|(b1, slot, tiles)| {
                    let b1 = *b1;
                    let slot = *slot;
                    let stitch_ref = &stitch_asset;
                    s.spawn(move || (b1, stitch_ref(slot, tiles)))
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    } else {
        fetched
            .iter()
            .map(|(b1, slot, tiles)| (*b1, stitch_asset(*slot, tiles)))
            .collect()
    };
    #[cfg(target_arch = "wasm32")]
    let band_bufs: Vec<(u16, Vec<f32>)> = fetched
        .iter()
        .map(|(b1, slot, tiles)| (*b1, stitch_asset(*slot, tiles)))
        .collect();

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
        let total_poly_area_px =
            (geom_kind == ZonalGeomKind::Polygon).then_some(total_poly_area_px_val);
        let cov = rasterize_exact_coverage(&polys_px, &lines_px, &pts_px, c0, r0, win_w, win_h);
        let line_len_m = if geom_kind == ZonalGeomKind::Line {
            Some(rasterize_line_geodesic_lengths_m(
                &lines_px, &crs_owned, &p2c, c0, r0, win_w, win_h,
            ))
        } else {
            None
        };
        let area_model = if geom_kind == ZonalGeomKind::Polygon {
            PixelAreaModel::build(&crs_owned, &p2c, c0, r0, win_w, win_h)
        } else {
            PixelAreaModel::Constant(0.0)
        };
        let mut out = serde_json::Map::new();
        if geom_kind == ZonalGeomKind::Polygon
            && let Some(ref gpu) = gpu_opt
            && let Some(vals) = try_gpu_weighted_polygon_exprs(
                gpu,
                &band_bufs,
                &exprs_owned,
                &cov,
                win_w,
                win_h,
                &area_model,
                total_poly_area_px,
                &opts_owned,
                band_dtype,
            )
        {
            gpu_stats_counter
                .gpu_dispatches
                .fetch_add(vals.len() as u64, std::sync::atomic::Ordering::Relaxed);
            for (ei, val) in vals.into_iter().enumerate() {
                out.insert(format!("b{}", ei + 1), val);
            }
            return serde_json::Value::Object(out);
        }
        let mut expr_bufs: Vec<(&str, Vec<f32>)> = Vec::with_capacity(exprs_owned.len());
        for (desc, prog) in &exprs_owned {
            let mut expr_px = vec![f32::NAN; n_px];
            let slot_bufs: Vec<Option<&[f32]>> = prog
                .used_bands
                .iter()
                .map(|&b1| {
                    band_bufs
                        .iter()
                        .find(|(k, _)| *k == b1)
                        .map(|(_, buf)| buf.as_slice())
                })
                .collect();
            let allow_nan = prog.contains_where();
            let eval_chunk = |start: usize, dst: &mut [f32]| {
                let mut b_vals = vec![0.0_f32; slot_bufs.len()];
                for (j, out_v) in dst.iter_mut().enumerate() {
                    let i = start + j;
                    if cov[i] <= COV_EPS {
                        continue;
                    }
                    let mut all_valid = true;
                    for (slot, buf_opt) in slot_bufs.iter().enumerate() {
                        let v = buf_opt.map_or(f32::NAN, |buf| buf[i]);
                        if !v.is_finite() {
                            if allow_nan {
                                b_vals[slot] = f32::NAN;
                                continue;
                            }
                            all_valid = false;
                            break;
                        }
                        b_vals[slot] = v;
                    }
                    if all_valid {
                        let r = prog.eval(&b_vals);
                        if r.is_finite() {
                            *out_v = r;
                        }
                    }
                }
            };
            #[cfg(not(target_arch = "wasm32"))]
            if n_px >= 65_536 {
                let threads = std::thread::available_parallelism()
                    .map(|p| p.get().clamp(2, 8))
                    .unwrap_or(4);
                let chunk = n_px.div_ceil(threads);
                std::thread::scope(|s| {
                    for (ci, dst) in expr_px.chunks_mut(chunk).enumerate() {
                        let off = ci * chunk;
                        s.spawn(move || eval_chunk(off, dst));
                    }
                });
            } else {
                eval_chunk(0, &mut expr_px);
            }
            #[cfg(target_arch = "wasm32")]
            eval_chunk(0, &mut expr_px);
            expr_bufs.push((desc.as_str(), expr_px));
        }
        if geom_kind == ZonalGeomKind::Polygon
            && let Some(ref gpu) = gpu_opt
        {
            let pairs: Vec<(&str, &[f32])> = expr_bufs
                .iter()
                .map(|(d, b)| (*d, b.as_slice()))
                .collect();
            if let Some(vals) = try_gpu_weighted_polygon_bands(
                gpu,
                &pairs,
                &cov,
                win_w,
                win_h,
                &area_model,
                total_poly_area_px,
                &opts_owned,
            ) {
                gpu_stats_counter
                    .gpu_dispatches
                    .fetch_add(vals.len() as u64, std::sync::atomic::Ordering::Relaxed);
                for (ei, val) in vals.into_iter().enumerate() {
                    out.insert(format!("b{}", ei + 1), val);
                }
                return serde_json::Value::Object(out);
            }
        }
        for (ei, (desc, expr_px)) in expr_bufs.into_iter().enumerate() {
            let expr_opts = StatsOptions {
                hist_dtype: opts_owned
                    .hist_dtype
                    .or(Some(HistDtype::for_expression(desc, band_dtype))),
                ..opts_owned.clone()
            };
            out.insert(
                format!("b{}", ei + 1),
                compute_weighted_band_stats_with_geom(
                    &expr_px,
                    &cov,
                    win_w,
                    win_h,
                    &area_model,
                    opts_owned.area_weighted,
                    geom_kind,
                    line_len_m.as_deref(),
                    total_poly_area_px,
                    desc,
                    &expr_opts,
                ),
            );
        }
        serde_json::Value::Object(out)
    };

    let val = block_in_place_if_multithread(n_px >= 65_536, compute_cpu);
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
            ctx,
            primary,
            &crs,
            pm,
            max_size,
            unscale,
            nodata_override,
            opts,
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
    let alpha_idx =
        cogzilla_codec::alpha_channel_index(full.samples_per_pixel as usize, &full.extra_samples);
    let mut sel_bands: Vec<u16> = match &opts.bidx {
        Some(b) if !b.is_empty() => {
            for &b1 in b {
                if b1 == 0 || b1 > full.samples_per_pixel {
                    return Err(TilerError::BadRequest(format!(
                        "band index b{b1} out of range (dataset has {} bands)",
                        full.samples_per_pixel
                    )));
                }
            }
            b.clone()
        }
        _ => (1..=full.samples_per_pixel)
            .filter(|&b| Some((b - 1) as usize) != alpha_idx)
            .collect(),
    };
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

    let band_descs: Vec<String> = sel_bands
        .iter()
        .map(|&b| {
            primary
                .index
                .band_descriptions
                .get((b - 1) as usize)
                .filter(|s| !s.is_empty())
                .cloned()
                .unwrap_or_else(|| format!("b{b}"))
        })
        .collect();

    let geom_kind = geom_kind_for_mask(pm);

    let empty_result = || -> serde_json::Value {
        let mut out = serde_json::Map::new();
        let out_nb = if method == Selection::Count {
            1
        } else if method.by_last_band() {
            nb.saturating_sub(1).max(1)
        } else {
            nb
        };
        for bi in 0..out_nb {
            let key = if method == Selection::Count {
                "b1".to_string()
            } else {
                format!("b{}", sel_bands[bi])
            };
            let desc = if method == Selection::Count {
                "count".to_string()
            } else {
                band_descs[bi].clone()
            };
            let mut empty = compute_f32_band_stats(&[], &desc, opts);
            if let Some(o) = empty.as_object_mut() {
                insert_empty_geom_fields(geom_kind, o);
            }
            out.insert(key, empty);
        }
        serde_json::Value::Object(out)
    };

    let (ifd_idx, proj) = match admit_exact_window(
        &primary.index.ifds,
        pm,
        &crs,
        max_size,
        opts,
        ExactWindowCaps {
            block_multiplier: None,
            retained_bands: None,
        },
        |i| validate_multi_cog_grid(&cogs, i).is_ok(),
    )? {
        ExactWindowAdmission::Empty => return Ok(Some((empty_result(), Vec::new()))),
        ExactWindowAdmission::FallbackToResampled => return Ok(None),
        ExactWindowAdmission::Admitted(idx, proj) => (idx, *proj),
    };
    let ProjectedMaskWindow {
        polys_px,
        poly_area_px: total_poly_area_px_val,
        lines_px,
        pts_px,
        c0,
        c1,
        r0,
        r1,
        clipped_outside,
    } = proj;
    if method == Selection::Count && clipped_outside {
        return Ok(None);
    }

    let ifd = &primary.index.ifds[ifd_idx];
    let win_w = c1 - c0;
    let win_h = r1 - r0;
    let n_px = win_w.saturating_mul(win_h);
    let scene_samples = nb
        .checked_mul(n_px)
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
    Fold::<f32>::check_working_limit(method, nb, n_px, max_fold_bytes, "max_size or band count")
        .map_err(catalog_err_to_tiler)?;
    Fold::<f32>::check_held_limit(method, 1, nb, n_px, max_fold_bytes, "max_size or band count")
        .map_err(catalog_err_to_tiler)?;

    let tw = ifd.tile_width as usize;
    let th = ifd.tile_height as usize;
    let tx0 = c0 / tw;
    let tx1 = (c1 - 1) / tw;
    let ty0 = r0 / th;
    let ty1 = (r1 - 1) / th;
    let blocks_x = tx1 - tx0 + 1;
    let blocks_y = ty1 - ty0 + 1;
    let grid_blocks = blocks_x.saturating_mul(blocks_y);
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

    let integer = !unscale
        && matches!(
            ifd.sample_type,
            cogzilla_raster::SampleType::Uint1
                | cogzilla_raster::SampleType::Uint4
                | cogzilla_raster::SampleType::Uint12
                | cogzilla_raster::SampleType::Uint8
                | cogzilla_raster::SampleType::Uint16
                | cogzilla_raster::SampleType::Uint32
                | cogzilla_raster::SampleType::Uint64
                | cogzilla_raster::SampleType::Int8
                | cogzilla_raster::SampleType::Int16
                | cogzilla_raster::SampleType::Int32
                | cogzilla_raster::SampleType::Int64
        );
    let absent = nodata_override.or(primary.index.nodata).unwrap_or(0.0);
    let mut fold = Fold::<f32>::new(method, nb, n_px, integer)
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
        Fold::<f32>::check_held_limit(
            method,
            taken,
            nb,
            n_px,
            max_fold_bytes,
            "max_size or band count",
        )
        .map_err(catalog_err_to_tiler)?;
        scene_buf.fill(f32::NAN);
        let eff_nodata = nodata_override.or(asset_cog.index.nodata);
        match asset_ifd.planar_config {
            PlanarConfig::Chunky => {
                let mut indices = Vec::with_capacity(blocks_x * blocks_y);
                for ty in ty0..=ty1 {
                    for tx in tx0..=tx1 {
                        indices.push(Some(
                            asset_ifd.tile_index(tx as u32, ty as u32, 0) as u32
                        ));
                    }
                }
                let tiles = ctx.get_blocks(asset_cog, ifd_idx, &indices).await?;
                for (plane_i, &b1) in sel_bands.iter().enumerate() {
                    let b0 = (b1 - 1) as usize;
                    let sc = if unscale {
                        asset_cog.index.scales.get(b0).copied().unwrap_or(1.0)
                    } else {
                        1.0
                    };
                    let off = if unscale {
                        asset_cog.index.offsets.get(b0).copied().unwrap_or(0.0)
                    } else {
                        0.0
                    };
                    let dst_plane = &mut scene_buf[plane_i * n_px..(plane_i + 1) * n_px];
                    for (bi, tile_opt) in tiles.iter().enumerate() {
                        let Some(tile) = tile_opt else { continue };
                        let Some(band) = tile.bands.get(b0) else {
                            continue;
                        };
                        let ty = ty0 + bi / blocks_x;
                        let tx = tx0 + bi % blocks_x;
                        let tile_x0 = tx * tw;
                        let tile_y0 = ty * th;
                        let rx0 = c0.max(tile_x0);
                        let rx1 = c1.min(tile_x0 + tw);
                        let ry0 = r0.max(tile_y0);
                        let ry1 = r1.min(tile_y0 + th);
                        for row in ry0..ry1 {
                            let ly = row - tile_y0;
                            let dst_row = (row - r0) * win_w;
                            for col in rx0..rx1 {
                                let lx = col - tile_x0;
                                let mut v = band.data.get_f32(ly * tw + lx);
                                if !v.is_finite() {
                                    continue;
                                }
                                if let Some(nd) = eff_nodata
                                    && (nd.is_nan() && v.is_nan() || v == nd)
                                {
                                    continue;
                                }
                                if unscale {
                                    v = v * sc + off;
                                }
                                dst_plane[dst_row + (col - c0)] = v;
                            }
                        }
                    }
                }
            }
            PlanarConfig::Planar => {
                for (plane_i, &b1) in sel_bands.iter().enumerate() {
                    let b0 = (b1 - 1) as usize;
                    let mut indices = Vec::with_capacity(blocks_x * blocks_y);
                    for ty in ty0..=ty1 {
                        for tx in tx0..=tx1 {
                            indices.push(Some(
                                asset_ifd.tile_index(tx as u32, ty as u32, b0 as u16) as u32,
                            ));
                        }
                    }
                    let tiles = ctx.get_blocks(asset_cog, ifd_idx, &indices).await?;
                    let sc = if unscale {
                        asset_cog.index.scales.get(b0).copied().unwrap_or(1.0)
                    } else {
                        1.0
                    };
                    let off = if unscale {
                        asset_cog.index.offsets.get(b0).copied().unwrap_or(0.0)
                    } else {
                        0.0
                    };
                    let dst_plane = &mut scene_buf[plane_i * n_px..(plane_i + 1) * n_px];
                    for (bi, tile_opt) in tiles.iter().enumerate() {
                        let Some(tile) = tile_opt else { continue };
                        let Some(band) = tile.bands.first() else {
                            continue;
                        };
                        let ty = ty0 + bi / blocks_x;
                        let tx = tx0 + bi % blocks_x;
                        let tile_x0 = tx * tw;
                        let tile_y0 = ty * th;
                        let rx0 = c0.max(tile_x0);
                        let rx1 = c1.min(tile_x0 + tw);
                        let ry0 = r0.max(tile_y0);
                        let ry1 = r1.min(tile_y0 + th);
                        for row in ry0..ry1 {
                            let ly = row - tile_y0;
                            let dst_row = (row - r0) * win_w;
                            for col in rx0..rx1 {
                                let lx = col - tile_x0;
                                let mut v = band.data.get_f32(ly * tw + lx);
                                if !v.is_finite() {
                                    continue;
                                }
                                if let Some(nd) = eff_nodata
                                    && (nd.is_nan() && v.is_nan() || v == nd)
                                {
                                    continue;
                                }
                                if unscale {
                                    v = v * sc + off;
                                }
                                dst_plane[dst_row + (col - c0)] = v;
                            }
                        }
                    }
                }
            }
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
        let total_poly_area_px =
            (geom_kind == ZonalGeomKind::Polygon).then_some(total_poly_area_px_val);
        let cov = rasterize_exact_coverage(&polys_px, &lines_px, &pts_px, c0, r0, win_w, win_h);
        let line_len_m = if geom_kind == ZonalGeomKind::Line {
            Some(rasterize_line_geodesic_lengths_m(
                &lines_px, &crs_owned, &p2c, c0, r0, win_w, win_h,
            ))
        } else {
            None
        };
        let area_model = if geom_kind == ZonalGeomKind::Polygon {
            PixelAreaModel::build(&crs_owned, &p2c, c0, r0, win_w, win_h)
        } else {
            PixelAreaModel::Constant(1.0)
        };
        let mut out = serde_json::Map::new();
        for bi in 0..out_nb {
            let plane = &combined[bi * n_px..(bi + 1) * n_px];
            let key = if method == Selection::Count {
                "b1".to_string()
            } else {
                format!("b{}", sel_bands[bi])
            };
            let desc = if method == Selection::Count {
                "count".to_string()
            } else {
                band_descs[bi].clone()
            };
            out.insert(
                key,
                compute_weighted_band_stats_with_geom(
                    plane,
                    &cov,
                    win_w,
                    win_h,
                    &area_model,
                    opts_owned.area_weighted,
                    geom_kind,
                    line_len_m.as_deref(),
                    total_poly_area_px,
                    &desc,
                    &opts_owned,
                ),
            );
        }
        serde_json::Value::Object(out)
    };

    let val = block_in_place_if_multithread(n_px >= 65_536, compute_cpu);
    Ok(Some((val, used_assets)))
}
