//! Exact analytical coverage-weighted & area-weighted polygon zonal statistics
//! directly on a COG native pixel grid (zero resampling).

use std::sync::Arc;

use cogzilla_io::OpenedCog;
use cogzilla_proj::CrsModel;
use cogzilla_tiff::PlanarConfig;
use cogzilla_zonal::{
    COV_EPS, HistDtype, PixelAreaModel, PolygonMask, ProjectedMaskWindow, StatsOptions,
    ZonalGeomKind, compute_f32_band_stats, compute_weighted_band_stats_with_geom,
    geom_kind_for_mask, insert_empty_geom_fields, project_mask_to_ifd, rasterize_exact_coverage,
    rasterize_line_geodesic_lengths_m,
};

use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::error::TilerError as EngineError;
use crate::gpu::{try_gpu_weighted_polygon_bands, try_gpu_weighted_polygon_exprs};

/// Maximum pixel count admitted for a single native exact-statistics window (`4096 × 4096`).
pub(crate) const MAX_EXACT_WINDOW_PX: usize = 4096 * 4096;
/// Maximum internal TIFF blocks admitted for a single native exact-statistics read.
pub(crate) const MAX_EXACT_BLOCKS: usize = 512;
/// Maximum retained band-samples (`pixels × bands`) admitted for a single exact-statistics read
/// (~256 MiB in `f32`).
pub(crate) const MAX_EXACT_TOTAL_SAMPLES: usize = 67_108_864;

/// How a caller enforces the block-count and total-sample caps on an admitted native window.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ExactWindowCaps {
    /// Multiplier applied to `blocks_x * blocks_y` for the [`MAX_EXACT_BLOCKS`] check.
    /// `None` means the caller checks blocks itself (e.g. mosaic fold falls back to resampled
    /// instead of refusing with 400 when a planar asset exceeds [`MAX_EXACT_BLOCKS`]).
    pub block_multiplier: Option<usize>,
    /// Retained band count for the [`MAX_EXACT_TOTAL_SAMPLES`] check (`None` when streaming one
    /// chunky band at a time or when the caller enforces a separate memory budget).
    pub retained_bands: Option<usize>,
}

/// Outcome of [`admit_exact_window`].
pub(crate) enum ExactWindowAdmission {
    /// Polygon does not intersect any source pixel -> return empty statistics.
    Empty,
    /// Native grid cannot satisfy the request (unaligned multi-COG grid or explicit `max_size`
    /// smaller than any valid overview) -> fall back to the resampled `max_size`-capped grid.
    FallbackToResampled,
    /// Native IFD index and projected mask window that passed all admission caps.
    Admitted(usize, Box<ProjectedMaskWindow>),
}

/// Pick the IFD an exact-statistics read should use and enforce the shared pixel/block/sample
/// admission caps in one place (#534).
///
/// `validate(ifd_idx)` selects which IFDs this caller may use:
/// - single-COG exact stats passes `|i| i == 0` (full-res only; explicit `max_size` smaller than
///   the native window falls back to the resampled `max_size`-capped grid);
/// - multi-COG / mosaic-fold exact stats passes `|i| validate_multi_cog_grid(cogs, i).is_ok()`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn admit_exact_window(
    ifds: &[cogzilla_tiff::IfdMeta],
    pm: &PolygonMask,
    crs: &CrsModel,
    max_size: u32,
    opts: &StatsOptions,
    caps: ExactWindowCaps,
    validate: impl Fn(usize) -> bool,
) -> Result<ExactWindowAdmission, EngineError> {
    if ifds.is_empty() || !validate(0) {
        return Ok(ExactWindowAdmission::FallbackToResampled);
    }
    let is_geo = crs.is_geographic();
    let densify_lonlat = !is_geo && !pm.coord_crs_projected;
    let total_verts = pm.vertex_count();

    let mut ifd_idx = 0usize;
    let mut proj = project_mask_to_ifd(pm, crs, &ifds[0], is_geo, densify_lonlat, total_verts)?;
    if proj.is_empty() {
        return Ok(ExactWindowAdmission::Empty);
    }
    if opts.max_size_explicit && max_size > 0 && proj.max_dim() > max_size as usize {
        for (i, ov) in ifds.iter().enumerate().skip(1) {
            if !validate(i) {
                break;
            }
            proj = project_mask_to_ifd(pm, crs, ov, is_geo, densify_lonlat, total_verts)?;
            ifd_idx = i;
            if proj.max_dim() <= max_size as usize {
                break;
            }
        }
        // If explicit max_size could not be satisfied by matching native overviews, fall back
        // to the resampled exact-grid path (which caps to max_size cleanly).
        if proj.max_dim() > max_size as usize {
            return Ok(ExactWindowAdmission::FallbackToResampled);
        }
        if proj.is_empty() {
            return Ok(ExactWindowAdmission::Empty);
        }
    }

    let ifd = &ifds[ifd_idx];
    let win_w = proj.c1 - proj.c0;
    let win_h = proj.r1 - proj.r0;
    let n_px = win_w.saturating_mul(win_h);
    if n_px > MAX_EXACT_WINDOW_PX {
        return Err(EngineError::BadRequest(format!(
            "polygon window ({win_w}x{win_h} = {n_px} px) exceeds maximum exact statistics window ({MAX_EXACT_WINDOW_PX} px); pass max_size to downsample"
        )));
    }
    if let Some(mult) = caps.block_multiplier {
        let tw = ifd.tile_width as usize;
        let th = ifd.tile_height as usize;
        let blocks_x = (proj.c1 - 1) / tw - proj.c0 / tw + 1;
        let blocks_y = (proj.r1 - 1) / th - proj.r0 / th + 1;
        let total_blocks = mult.saturating_mul(blocks_x.saturating_mul(blocks_y));
        if total_blocks > MAX_EXACT_BLOCKS {
            return Err(EngineError::BadRequest(format!(
                "polygon window requires {total_blocks} blocks (max {MAX_EXACT_BLOCKS}); pass max_size to downsample"
            )));
        }
    }
    if let Some(bands) = caps.retained_bands {
        let total_samples = n_px.saturating_mul(bands);
        if total_samples > MAX_EXACT_TOTAL_SAMPLES {
            return Err(EngineError::BadRequest(format!(
                "polygon window requires {total_samples} band-samples across {bands} bands (max {MAX_EXACT_TOTAL_SAMPLES}); pass bidx or max_size to narrow"
            )));
        }
    }

    Ok(ExactWindowAdmission::Admitted(ifd_idx, Box::new(proj)))
}

#[allow(clippy::too_many_arguments)]
pub async fn compute_native_exact_polygon_stats<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &Arc<OpenedCog>,
    crs: &CrsModel,
    pm: &PolygonMask,
    max_size: u32,
    unscale: bool,
    nodata_override: Option<f32>,
    opts: &StatsOptions,
) -> Result<Option<serde_json::Value>, EngineError> {
    let full = cog.index.full_res();
    let count = full.samples_per_pixel;
    let alpha_idx = cogzilla_codec::alpha_channel_index(count as usize, &full.extra_samples);
    let sel_bands: Vec<u16> = if let Some(ref exprs) = opts.expressions {
        let mut needed: Vec<u16> = Vec::new();
        for (_, prog) in exprs {
            for &b in &prog.used_bands {
                if !needed.contains(&b) {
                    needed.push(b);
                }
            }
        }
        needed.sort_unstable();
        needed
    } else {
        match &opts.bidx {
            Some(b) if !b.is_empty() => b.clone(),
            _ => (1..=count)
                .filter(|&b| Some((b - 1) as usize) != alpha_idx)
                .collect(),
        }
    };

    let geom_kind = geom_kind_for_mask(pm);

    let empty_result = || -> serde_json::Value {
        let mut out = serde_json::Map::new();
        if let Some(ref exprs) = opts.expressions {
            for (i, (desc, _)) in exprs.iter().enumerate() {
                let mut e = compute_f32_band_stats(&[], desc, opts);
                if let Some(o) = e.as_object_mut() {
                    insert_empty_geom_fields(geom_kind, o);
                }
                out.insert(format!("b{}", i + 1), e);
            }
        } else {
            for &b1 in &sel_bands {
                let desc = cog
                    .index
                    .band_descriptions
                    .get((b1 - 1) as usize)
                    .map(String::as_str)
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .unwrap_or_else(|| format!("b{b1}"));
                let mut e = compute_f32_band_stats(&[], &desc, opts);
                if let Some(o) = e.as_object_mut() {
                    insert_empty_geom_fields(geom_kind, o);
                }
                out.insert(format!("b{b1}"), e);
            }
        }
        serde_json::Value::Object(out)
    };

    let stream_chunky =
        matches!(full.planar_config, PlanarConfig::Chunky) && opts.expressions.is_none();
    let block_mult = match full.planar_config {
        PlanarConfig::Chunky => 1,
        PlanarConfig::Planar => sel_bands.len(),
    };
    let (ifd_idx, proj) = match admit_exact_window(
        &cog.index.ifds,
        pm,
        crs,
        max_size,
        opts,
        ExactWindowCaps {
            block_multiplier: Some(block_mult),
            retained_bands: (!stream_chunky).then_some(sel_bands.len()),
        },
        // Single-COG exact stats runs on full-res IFD 0; explicit max_size smaller than the
        // native window falls back to the resampled max_size-capped exact-grid path.
        |i| i == 0,
    )? {
        ExactWindowAdmission::Empty => return Ok(Some(empty_result())),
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

    let ifd = &cog.index.ifds[ifd_idx];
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

    // Validate requested bands against the selected IFD's actual band count (guards against
    // out-of-range expression bands like `b99` or heterogeneous overview band counts).
    for &b1 in &sel_bands {
        if b1 == 0 || b1 > ifd.samples_per_pixel {
            return Err(EngineError::BadRequest(format!(
                "band index b{b1} out of range for {}-band dataset",
                ifd.samples_per_pixel
            )));
        }
    }

    // Fetch intersecting data blocks in parallel (get_blocks already applies internal mask IFDs).
    let eff_nodata = nodata_override.or(cog.index.nodata);

    let stitch_band = |tiles: &[Option<Arc<cogzilla_codec::DecodedTile>>],
                       band_in_tile: usize,
                       sc: f32,
                       off: f32|
     -> Vec<f32> {
        let mut pixels = vec![f32::NAN; n_px];
        let scale_off = unscale.then_some((sc, off));
        for (bi, tile_opt) in tiles.iter().enumerate() {
            let Some(tile) = tile_opt else { continue };
            let Some(band) = tile.bands.get(band_in_tile) else { continue };
            let ty = ty0 + bi / blocks_x;
            let tx = tx0 + bi % blocks_x;
            let tile_x0 = tx * tw;
            let tile_y0 = ty * th;
            let rx0 = c0.max(tile_x0);
            let rx1 = c1.min(tile_x0 + tw);
            let ry0 = r0.max(tile_y0);
            let ry1 = r1.min(tile_y0 + th);
            let copy_w = rx1.saturating_sub(rx0);
            let copy_h = ry1.saturating_sub(ry0);
            cogzilla_kernel::copy_band_data_rect_to_f32(
                &band.data,
                tw,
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

    let mut streamed_chunky_tiles = None;
    let band_bufs: Vec<(u16, Vec<f32>)> = match ifd.planar_config {
        PlanarConfig::Chunky => {
            let mut indices = Vec::with_capacity(blocks_x * blocks_y);
            for ty in ty0..=ty1 {
                for tx in tx0..=tx1 {
                    indices.push(Some(ifd.tile_index(tx as u32, ty as u32, 0) as u32));
                }
            }
            let tiles = engine.get_blocks(cog, ifd_idx, &indices).await?;
            if stream_chunky {
                streamed_chunky_tiles = Some(tiles);
                Vec::new()
            } else if sel_bands.len() > 1 && n_px >= 65_536 {
                std::thread::scope(|s| {
                    let handles: Vec<_> = sel_bands
                        .iter()
                        .map(|&b1| {
                            let b0 = (b1 - 1) as usize;
                            let sc = if unscale {
                                cog.index.scales.get(b0).copied().unwrap_or(1.0)
                            } else {
                                1.0
                            };
                            let off = if unscale {
                                cog.index.offsets.get(b0).copied().unwrap_or(0.0)
                            } else {
                                0.0
                            };
                            let tiles_ref = &tiles;
                            let stitch_ref = &stitch_band;
                            s.spawn(move || (b1, stitch_ref(tiles_ref, b0, sc, off)))
                        })
                        .collect();
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                })
            } else {
                sel_bands
                    .iter()
                    .map(|&b1| {
                        let b0 = (b1 - 1) as usize;
                        let sc = if unscale {
                            cog.index.scales.get(b0).copied().unwrap_or(1.0)
                        } else {
                            1.0
                        };
                        let off = if unscale {
                            cog.index.offsets.get(b0).copied().unwrap_or(0.0)
                        } else {
                            0.0
                        };
                        (b1, stitch_band(&tiles, b0, sc, off))
                    })
                    .collect()
            }
        }
        PlanarConfig::Planar => {
            // Fetch ALL requested planar bands in ONE parallel `get_blocks` batch!
            let per_band = blocks_x * blocks_y;
            let mut indices = Vec::with_capacity(per_band * sel_bands.len());
            for &b1 in &sel_bands {
                let b0 = b1 - 1;
                for ty in ty0..=ty1 {
                    for tx in tx0..=tx1 {
                        indices.push(Some(ifd.tile_index(tx as u32, ty as u32, b0) as u32));
                    }
                }
            }
            let all_tiles = engine.get_blocks(cog, ifd_idx, &indices).await?;
            if sel_bands.len() > 1 && n_px >= 65_536 {
                std::thread::scope(|s| {
                    let handles: Vec<_> = sel_bands
                        .iter()
                        .enumerate()
                        .map(|(bi, &b1)| {
                            let b0 = (b1 - 1) as usize;
                            let sc = if unscale {
                                cog.index.scales.get(b0).copied().unwrap_or(1.0)
                            } else {
                                1.0
                            };
                            let off = if unscale {
                                cog.index.offsets.get(b0).copied().unwrap_or(0.0)
                            } else {
                                0.0
                            };
                            let slice = &all_tiles[bi * per_band..(bi + 1) * per_band];
                            let stitch_ref = &stitch_band;
                            s.spawn(move || (b1, stitch_ref(slice, 0, sc, off)))
                        })
                        .collect();
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                })
            } else {
                sel_bands
                    .iter()
                    .enumerate()
                    .map(|(bi, &b1)| {
                        let b0 = (b1 - 1) as usize;
                        let sc = if unscale {
                            cog.index.scales.get(b0).copied().unwrap_or(1.0)
                        } else {
                            1.0
                        };
                        let off = if unscale {
                            cog.index.offsets.get(b0).copied().unwrap_or(0.0)
                        } else {
                            0.0
                        };
                        let slice = &all_tiles[bi * per_band..(bi + 1) * per_band];
                        (b1, stitch_band(slice, 0, sc, off))
                    })
                    .collect()
            }
        }
    };

    // Compute exact coverage, ellipsoidal area model (or geodesic line lengths), and weighted statistics.
    let crs_owned = crs.clone();
    let p2c = ifd.pixel_to_crs;
    let mut opts_owned = opts.clone();
    // numpy builds the histogram's edges in the band's own type (or the expression's).
    let band_dtype = HistDtype::for_sample_type(ifd.sample_type, unscale);
    if opts_owned.expressions.is_none() {
        opts_owned.hist_dtype.get_or_insert(band_dtype);
    }
    let descs_owned = cog.index.band_descriptions.clone();
    let scales_owned = if stream_chunky && unscale {
        cog.index.scales.clone()
    } else {
        Vec::new()
    };
    let offsets_owned = if stream_chunky && unscale {
        cog.index.offsets.clone()
    } else {
        Vec::new()
    };
    let geom_kind = if !polys_px.is_empty() {
        ZonalGeomKind::Polygon
    } else if !lines_px.is_empty() {
        ZonalGeomKind::Line
    } else {
        ZonalGeomKind::Point
    };
    let gpu_opt = engine.gpu.as_ref().map(Arc::clone);
    let gpu_stats_counter = Arc::clone(&engine.stats);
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
        if let Some(ref exprs) = opts_owned.expressions {
            if geom_kind == ZonalGeomKind::Polygon
                && let Some(ref gpu) = gpu_opt
                && let Some(vals) = try_gpu_weighted_polygon_exprs(
                    gpu,
                    &band_bufs,
                    exprs,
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
            let mut expr_bufs: Vec<(&str, Vec<f32>)> = Vec::with_capacity(exprs.len());
            for (desc, prog) in exprs {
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
        } else if let Some(ref tiles) = streamed_chunky_tiles {
            let mut pixels = vec![f32::NAN; n_px];
            for (bi_sel, &b1) in sel_bands.iter().enumerate() {
                if bi_sel > 0 {
                    pixels.fill(f32::NAN);
                }
                let b0 = (b1 - 1) as usize;
                let sc = if unscale {
                    scales_owned.get(b0).copied().unwrap_or(1.0)
                } else {
                    1.0
                };
                let off = if unscale {
                    offsets_owned.get(b0).copied().unwrap_or(0.0)
                } else {
                    0.0
                };
                for (bi, tile_opt) in tiles.iter().enumerate() {
                    let Some(tile) = tile_opt else { continue };
                    let Some(band) = tile.bands.get(b0) else { continue };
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
                            let src_i = ly * tw + lx;
                            let mut v = band.data.get_f32(src_i);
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
                            pixels[dst_row + (col - c0)] = v;
                        }
                    }
                }
                let desc = descs_owned
                    .get(b0)
                    .map(String::as_str)
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .unwrap_or_else(|| format!("b{b1}"));
                out.insert(
                    format!("b{b1}"),
                    compute_weighted_band_stats_with_geom(
                        &pixels,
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
        } else {
            let band_descs: Vec<String> = band_bufs
                .iter()
                .map(|(b1, _)| {
                    descs_owned
                        .get((*b1 - 1) as usize)
                        .map(String::as_str)
                        .filter(|s| !s.is_empty())
                        .map(String::from)
                        .unwrap_or_else(|| format!("b{b1}"))
                })
                .collect();
            if geom_kind == ZonalGeomKind::Polygon
                && let Some(ref gpu) = gpu_opt
            {
                let pairs: Vec<(&str, &[f32])> = band_bufs
                    .iter()
                    .zip(band_descs.iter())
                    .map(|((_, px), d)| (d.as_str(), px.as_slice()))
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
                    for ((b1, _), val) in band_bufs.iter().zip(vals) {
                        out.insert(format!("b{b1}"), val);
                    }
                    return serde_json::Value::Object(out);
                }
            }
            for ((b1, pixels), desc) in band_bufs.iter().zip(band_descs.iter()) {
                out.insert(
                    format!("b{b1}"),
                    compute_weighted_band_stats_with_geom(
                        pixels,
                        &cov,
                        win_w,
                        win_h,
                        &area_model,
                        opts_owned.area_weighted,
                        geom_kind,
                        line_len_m.as_deref(),
                        total_poly_area_px,
                        desc,
                        &opts_owned,
                    ),
                );
            }
        }
        serde_json::Value::Object(out)
    };

    if n_px >= 65_536 {
        Ok(Some(engine.run_heavy_cpu(compute_cpu).await))
    } else {
        Ok(Some(compute_cpu()))
    }
}
