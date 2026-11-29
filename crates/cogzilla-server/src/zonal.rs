//! Exact analytical (`exactextract`-style) coverage-weighted & ellipsoidal area-weighted
//! zonal statistics on native raster pixel grids.
//!
//! Core grid/geometry algorithms live in [`cogzilla_zonal`] and are re-exported here;
//! `TileEngine` and `GpuBackend` wrappers remain in `cogzilla-server` until Wave 2.

use std::sync::Arc;

use cogzilla_io::OpenedCog;
use cogzilla_proj::CrsModel;
use cogzilla_tiff::PlanarConfig;

pub use cogzilla_zonal::{
    COV_EPS, PIXEL_SET_EPS, PixelAreaModel, ProjectedMaskWindow, StreamingZonalAcc, ZonalGeomKind,
    compute_exact_grid_polygon_stats, compute_exact_grid_polygon_stats_in_crs,
    compute_weighted_band_stats, compute_weighted_band_stats_with_geom,
    compute_weighted_f64_band_stats_with_geom, densify_ring_lonlat_to_pixel,
    densify_ring_lonlat_to_pixel_for_zarr, geom_kind_for_mask, insert_empty_geom_fields,
    polygon_total_area_px, project_mask_to_ifd, rasterize_exact_coverage,
    rasterize_line_geodesic_lengths_m, snap_near_int, sort_f32_radix,
    weighted_valid_percent_and_masked, wgs84_authalic_q, wgs84_geographic_cell_area_m2,
    zarr_ring_lon_shifts,
};

use crate::engine::{EngineError, TileEngine};
use crate::stats::histogram::HistDtype;
use crate::stats::{PolygonMask, StatsOptions, compute_f32_band_stats};

struct GpuZonalWeights {
    row_areas: Vec<f32>,
    area_scale: f64,
    cov_f32: Vec<f32>,
    pcts: Vec<f64>,
}

fn prepare_gpu_zonal_weights(
    cov: &[f64],
    win_h: usize,
    area_model: &PixelAreaModel,
    opts: &StatsOptions,
) -> Option<GpuZonalWeights> {
    let (row_areas, area_scale): (Vec<f32>, f64) = match area_model {
        PixelAreaModel::Constant(a) => {
            let scale = if *a > 0.0 { *a } else { 1.0 };
            (vec![(*a / scale) as f32; win_h], scale)
        }
        PixelAreaModel::PerRow(rows) => {
            if rows.len() != win_h {
                return None;
            }
            let max_a = rows.iter().copied().fold(0.0_f64, f64::max);
            let scale = if max_a > 0.0 { max_a } else { 1.0 };
            (rows.iter().map(|&a| (a / scale) as f32).collect(), scale)
        }
        PixelAreaModel::Lattice { .. }
        | PixelAreaModel::Separable { .. }
        | PixelAreaModel::PerCell { .. } => return None,
    };
    let cov_f32: Vec<f32> = if cov.len() >= 256 * 256 {
        let mut out = vec![0.0f32; cov.len()];
        let threads = std::thread::available_parallelism()
            .map(|p| p.get().clamp(2, 8))
            .unwrap_or(4);
        let chunk = cov.len().div_ceil(threads);
        std::thread::scope(|s| {
            for (dst, src) in out.chunks_mut(chunk).zip(cov.chunks(chunk)) {
                s.spawn(move || {
                    for (d, &c) in dst.iter_mut().zip(src.iter()) {
                        *d = c as f32;
                    }
                });
            }
        });
        out
    } else {
        cov.iter().map(|&c| c as f32).collect()
    };
    let pcts: Vec<f64> = if opts.percentiles.is_empty() {
        vec![2.0, 98.0]
    } else {
        opts.percentiles.clone()
    };
    Some(GpuZonalWeights {
        row_areas,
        area_scale,
        cov_f32,
        pcts,
    })
}

/// Compute exact analytical coverage-weighted & ellipsoidal area-weighted zonal statistics
/// directly on the COG's native pixel grid (zero resampling).
///
/// `values` (with `cov`), when at hand, are binned here as numpy bins them, in coverage units;
/// without them the GPU's own counts are kept against numpy's edges (or synthesized directly
/// when the band is constant so widened edges receive all coverage in the exact bin of `min`).
#[allow(clippy::too_many_arguments)]
fn weighted_gpu_stats_to_json(
    gs: &crate::gpu_backend::GpuWeightedBandStats,
    area_scale: f64,
    total_poly_area_px: Option<f64>,
    description: &str,
    opts: &StatsOptions,
    dtype: HistDtype,
    values: Option<(&[f32], &[f64])>,
) -> serde_json::Value {
    let edges = opts.histogram_bin_edges(Some((gs.min, gs.max)), dtype);
    let counts = match values {
        Some((v, cov)) => crate::stats::histogram::unsorted_weighted_counts(v, cov, COV_EPS, &edges),
        None if gs.min == gs.max => {
            let mut c = vec![0.0f64; edges.len().saturating_sub(1)];
            if let Some(b) = crate::stats::histogram::bin_of(&edges, gs.min) {
                c[b] = gs.count_cov;
            }
            c
        }
        None => gs.hist_counts.clone(),
    };
    let count_out = snap_near_int(gs.count_cov);
    let (valid_percent, masked_pixels) = weighted_valid_percent_and_masked(
        gs.count_cov,
        gs.valid_pixels,
        gs.masked_pixels,
        total_poly_area_px,
    );
    crate::stats::BandStats {
        min: Some(crate::stats::StatScalar::F64(gs.min)),
        max: Some(crate::stats::StatScalar::F64(gs.max)),
        mean: Some(gs.mean),
        count: crate::stats::StatCount::Float(count_out),
        sum: gs.sum_cov,
        std: Some(gs.std),
        median: Some(crate::stats::StatScalar::F64(gs.median)),
        majority: Some(crate::stats::StatScalar::F64(gs.majority)),
        minority: Some(crate::stats::StatScalar::F64(gs.minority)),
        unique: crate::stats::StatCount::Float(gs.unique_bins as f64),
        valid_percent,
        masked_pixels: crate::stats::StatCount::Float(masked_pixels),
        valid_pixels: crate::stats::StatCount::Float(gs.valid_pixels as f64),
        percentiles: gs
            .percentiles
            .iter()
            .map(|&(p, val)| (p, Some(crate::stats::StatScalar::F64(val))))
            .collect(),
        histogram: crate::stats::BandHistogram::NumericFloat(counts, edges),
        categories: None,
        category_areas: None,
        area: Some(Some(gs.area_valid_m2 * area_scale)),
        length: None,
        description: (!description.is_empty()).then(|| description.to_string()),
    }
    .to_json()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_gpu_weighted_polygon_bands(
    gpu: &crate::gpu_backend::GpuBackend,
    bands: &[(&str, &[f32])],
    cov: &[f64],
    win_w: usize,
    win_h: usize,
    area_model: &PixelAreaModel,
    total_poly_area_px: Option<f64>,
    opts: &StatsOptions,
) -> Option<Vec<serde_json::Value>> {
    if opts.categorical || opts.histogram_edges.is_some() || bands.is_empty() {
        return None;
    }
    let weights = prepare_gpu_zonal_weights(cov, win_h, area_model, opts)?;
    let slices: Vec<&[f32]> = bands.iter().map(|&(_, s)| s).collect();
    let gs_list = gpu.try_reduce_weighted_zonal_stats(
        &slices,
        &weights.cov_f32,
        win_w,
        &weights.row_areas,
        opts.area_weighted,
        COV_EPS as f32,
        PIXEL_SET_EPS as f32,
        opts.histogram_bins.clamp(1, 1000),
        opts.histogram_range,
        &weights.pcts,
    )?;
    // If any band hit 0 valid_pixels (e.g. microscopic sub-pixel polygon), fall back to CPU.
    if gs_list.iter().any(|gs| gs.valid_pixels == 0) {
        return None;
    }
    Some(
        gs_list
            .iter()
            .zip(bands.iter())
            .map(|(gs, &(desc, values))| {
                let dtype = opts
                    .hist_dtype
                    .unwrap_or_else(|| HistDtype::infer(values.iter().copied()));
                weighted_gpu_stats_to_json(
                    gs,
                    weights.area_scale,
                    total_poly_area_px,
                    desc,
                    opts,
                    dtype,
                    Some((values, cov)),
                )
            })
            .collect(),
    )
}

#[allow(clippy::too_many_arguments)]
fn try_gpu_weighted_polygon_exprs(
    gpu: &crate::gpu_backend::GpuBackend,
    band_bufs: &[(u16, Vec<f32>)],
    exprs: &[(String, cogzilla_kernel::ExprProgram)],
    cov: &[f64],
    win_w: usize,
    win_h: usize,
    area_model: &PixelAreaModel,
    total_poly_area_px: Option<f64>,
    opts: &StatsOptions,
    band_dtype: HistDtype,
) -> Option<Vec<serde_json::Value>> {
    if opts.categorical
        || opts.histogram_edges.is_some()
        || exprs.is_empty()
        || band_bufs.is_empty()
        || band_bufs.len() > 8
        || exprs
            .iter()
            .any(|(_, prog)| prog.contains_where())
    {
        return None;
    }

    // Compile each expression to GPU bytecode and remap LoadBand(local_slot) -> shared raw_bands index.
    let mut compiled: Vec<(Vec<crate::gpu_backend::GpuInstr>, u32)> = Vec::with_capacity(exprs.len());
    for (_, prog) in exprs {
        let mut instrs = crate::gpu_backend::GpuBackend::compile_expr_to_gpu(prog)?;
        let mut band_mask = 0u32;
        let mut slot_remap: Vec<u32> = Vec::with_capacity(prog.used_bands.len());
        for &b1 in &prog.used_bands {
            let shared_idx = band_bufs.iter().position(|(k, _)| *k == b1)?;
            slot_remap.push(shared_idx as u32);
            band_mask |= 1u32 << (shared_idx as u32);
        }
        for ins in &mut instrs {
            if ins.opcode == 1 {
                let local = ins.imm_u32 as usize;
                ins.imm_u32 = *slot_remap.get(local)?;
            }
        }
        compiled.push((instrs, band_mask));
    }

    let weights = prepare_gpu_zonal_weights(cov, win_h, area_model, opts)?;
    let raw_slices: Vec<&[f32]> = band_bufs.iter().map(|(_, b)| b.as_slice()).collect();
    let expr_refs: Vec<(&[crate::gpu_backend::GpuInstr], u32)> = compiled
        .iter()
        .map(|(ins, mask)| (ins.as_slice(), *mask))
        .collect();
    let gs_list = gpu.try_reduce_weighted_zonal_expr_stats(
        &raw_slices,
        &expr_refs,
        &weights.cov_f32,
        win_w,
        &weights.row_areas,
        opts.area_weighted,
        COV_EPS as f32,
        PIXEL_SET_EPS as f32,
        opts.histogram_bins.clamp(1, 1000),
        opts.histogram_range,
        &weights.pcts,
    )?;
    if gs_list.iter().any(|gs| gs.valid_pixels == 0) {
        return None;
    }
    Some(
        gs_list
            .iter()
            .zip(exprs.iter())
            .map(|(gs, (desc, _))| {
                let dtype = opts
                    .hist_dtype
                    .unwrap_or(HistDtype::for_expression(desc, band_dtype));
                weighted_gpu_stats_to_json(
                    gs,
                    weights.area_scale,
                    total_poly_area_px,
                    desc,
                    opts,
                    dtype,
                    None,
                )
            })
            .collect(),
    )
}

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
pub async fn compute_native_exact_polygon_stats(
    engine: &TileEngine,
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
            let tiles = engine.store.get_blocks(cog, ifd_idx, &indices).await?;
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
            let all_tiles = engine.store.get_blocks(cog, ifd_idx, &indices).await?;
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
        Ok(Some(engine.store.run_heavy_cpu(compute_cpu).await?))
    } else {
        Ok(Some(compute_cpu()))
    }
}

/// Compute exact analytical coverage-weighted & ellipsoidal area-weighted expression statistics
/// across 1 or more same-grid STAC assets (`cogs[0]` = `b1`, `cogs[1]` = `b2`, ...) on their
/// native pixel grid. Returns `Ok(None)` if `cogs` have heterogeneous grids (so the caller can
/// fall back to reprojected bbox rendering).
/// `slot_bands`: the band (from one) each of `cogs` is read for, when not its first (the
/// assets of a STAC item stacked band by band, one slot per band).
#[allow(clippy::too_many_arguments)]
pub async fn compute_native_exact_multi_cog_expr_stats(
    engine: &TileEngine,
    cogs: &[Arc<OpenedCog>],
    slot_bands: Option<&[u16]>,
    pm: &PolygonMask,
    max_size: u32,
    unscale: bool,
    nodata_override: Option<f32>,
    exprs: &[(String, cogzilla_kernel::ExprProgram)],
    opts: &StatsOptions,
) -> Result<Option<serde_json::Value>, EngineError> {
    // Two builds of one body: reading the first band of each asset compiles as it did
    // before slots were read (measured: the slot handling slowed it by 1.5% otherwise).
    match slot_bands {
        None => exact_multi_cog_expr_stats::<false>(engine, cogs, &[], pm, max_size, unscale, nodata_override, exprs, opts).await,
        Some(slots) => {
            exact_multi_cog_expr_stats::<true>(engine, cogs, slots, pm, max_size, unscale, nodata_override, exprs, opts).await
        }
    }
}

/// [`compute_native_exact_multi_cog_expr_stats`]; `SLOTS`: `slot_bands` gives each asset's band.
#[allow(clippy::too_many_arguments)]
async fn exact_multi_cog_expr_stats<const SLOTS: bool>(
    engine: &TileEngine,
    cogs: &[Arc<OpenedCog>],
    slot_bands: &[u16],
    pm: &PolygonMask,
    max_size: u32,
    unscale: bool,
    nodata_override: Option<f32>,
    exprs: &[(String, cogzilla_kernel::ExprProgram)],
    opts: &StatsOptions,
) -> Result<Option<serde_json::Value>, EngineError> {
    if cogs.is_empty() {
        return Err(EngineError::BadRequest("no assets provided".into()));
    }
    let primary = &cogs[0];
    let crs = engine.get_or_build_crs(primary)?;
    // The band each slot reads (from zero).
    let slot_band = |slot: usize| {
        if SLOTS {
            slot_bands.get(slot).map_or(0, |&b| usize::from(b.saturating_sub(1)))
        } else {
            0
        }
    };
    if cogs.len() == 1 && !SLOTS {
        let mut opts_e = opts.clone();
        opts_e.expressions = Some(exprs.to_vec());
        return compute_native_exact_polygon_stats(
            engine,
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
        |i| crate::engine::validate_multi_cog_grid(cogs, i).is_ok(),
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
            return Err(EngineError::BadRequest(format!(
                "expression band b{b1} out of range for {} asset(s)",
                cogs.len()
            )));
        }
    }

    // Fetch all referenced asset COGs concurrently via JoinSet, then stitch each band with hoisted block loops.
    let mut js = tokio::task::JoinSet::new();
    for (order, &b1) in ref_slots.iter().enumerate() {
        let slot = (b1 - 1) as usize;
        let store = Arc::clone(&engine.store);
        let asset_cog = Arc::clone(&cogs[slot]);
        // A planar raster keeps each band in its own blocks.
        let plane = slot_band(slot);
        let asset_ifd = &asset_cog.index.ifds[ifd_idx];
        let idx_clone = if SLOTS && plane > 0 && matches!(asset_ifd.planar_config, PlanarConfig::Planar) {
            let mut planar = Vec::with_capacity(indices.len());
            for ty in ty0..=ty1 {
                for tx in tx0..=tx1 {
                    planar.push(Some(asset_ifd.tile_index(tx as u32, ty as u32, plane as u16) as u32));
                }
            }
            planar
        } else {
            indices.clone()
        };
        js.spawn(async move {
            let tiles = store.get_blocks(&asset_cog, ifd_idx, &idx_clone).await?;
            Ok::<_, EngineError>((order, b1, slot, tiles))
        });
    }
    let mut fetched_ord = Vec::with_capacity(ref_slots.len());
    while let Some(res) = js.join_next().await {
        let item = res.map_err(|e| EngineError::BadGateway(format!("multi-cog fetch join: {e}")))??;
        fetched_ord.push(item);
    }
    fetched_ord.sort_by_key(|(ord, _, _, _)| *ord);
    let fetched: Vec<_> = fetched_ord
        .into_iter()
        .map(|(_, b1, slot, tiles)| (b1, slot, tiles))
        .collect();

    let stitch_asset = |slot: usize, tiles: &[Option<std::sync::Arc<cogzilla_codec::DecodedTile>>]| -> Vec<f32> {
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
        // A chunky block holds every band; a planar one, the band its plane is.
        let in_block = if !SLOTS || matches!(asset_ifd.planar_config, PlanarConfig::Planar) { 0 } else { b0 };
        let mut pixels = vec![f32::NAN; n_px];
        for (bi, tile_opt) in tiles.iter().enumerate() {
            let Some(tile) = tile_opt else { continue };
            let Some(band) = tile.bands.get(in_block) else { continue };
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

    let crs_owned = crs.clone();
    let p2c = ifd.pixel_to_crs;
    let opts_owned = opts.clone();
    let exprs_owned = exprs.to_vec();
    // numexpr keeps float32 only when every asset is float32.
    let band_dtype = if cogs.iter().all(|c| {
        HistDtype::for_sample_type(c.index.ifds[ifd_idx].sample_type, unscale) == HistDtype::Float32
    }) {
        HistDtype::Float32
    } else {
        HistDtype::Float64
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
        serde_json::Value::Object(out)
    };

    let val = if n_px >= 65_536 {
        engine.store.run_heavy_cpu(compute_cpu).await?
    } else {
        compute_cpu()
    };
    Ok(Some(val))
}

/// Exact analytical zonal statistics for a MosaicJSON polygon/line/point query when all
/// contributing assets share one native pixel grid (always true for a single-asset mosaic).
///
/// - For a single contributing asset with an identity selection (`first`/`highest`/`lowest`/
///   `mean`/`median`), delegates directly to `compute_native_exact_polygon_stats` for exact
///   bit-for-bit parity with `POST /cog/statistics`.
/// - For multi-asset same-grid mosaics (or `count`/`stdev`/`lastband*`), reads each asset's
///   native window directly into `pixel_selection::Fold` (honouring `max_fold_bytes` and
///   `fold.is_done()` early exit) and computes exact coverage + ellipsoidal area statistics.
/// - Returns `Ok(None)` when contributing assets have heterogeneous grids so the caller can
///   fall back to the resampled mosaic grid with `compute_exact_grid_polygon_stats`.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn compute_native_exact_mosaic_fold_stats(
    engine: &TileEngine,
    assets: &[(String, Arc<OpenedCog>)],
    pm: &PolygonMask,
    max_size: u32,
    unscale: bool,
    nodata_override: Option<f32>,
    method: crate::http::pixel_selection::Selection,
    quality_expr: Option<&str>,
    max_fold_bytes: usize,
    opts: &StatsOptions,
) -> Result<Option<(serde_json::Value, Vec<String>)>, EngineError> {
    use crate::http::pixel_selection::{Fold, Selected, Selection};
    if assets.is_empty() {
        return Ok(None);
    }
    let primary = &assets[0].1;
    let crs = engine.get_or_build_crs(primary)?;

    // Single-asset fast path: exact parity with POST /cog/statistics for identity methods.
    // Exclude non-identity aggregations (`count`, dispersion `stdev`/`iqr`, last-band selectors)
    // and defer `quality_*` validation until band count is known below when needed.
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
            engine,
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
        || crate::engine::validate_multi_cog_grid(&cogs, 0).is_err()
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
                    return Err(EngineError::BadRequest(format!(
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
        return Err(EngineError::BadRequest(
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
        |i| crate::engine::validate_multi_cog_grid(&cogs, i).is_ok(),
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
    // For Selection::Count, pixels outside the raster extent have valid count 0.0 rather than
    // being masked; fall back to the full-polygon resampled exact-grid path when straddling.
    if method == Selection::Count && clipped_outside {
        return Ok(None);
    }

    let ifd = &primary.index.ifds[ifd_idx];
    let win_w = c1 - c0;
    let win_h = r1 - r0;
    let n_px = win_w.saturating_mul(win_h);
    let scene_samples = nb.checked_mul(n_px).ok_or_else(|| {
        EngineError::BadRequest("pixel_selection buffer size overflow".into())
    })?;
    let scene_bytes = scene_samples.checked_mul(4).ok_or_else(|| {
        EngineError::BadRequest("pixel_selection buffer size overflow".into())
    })?;
    if scene_bytes > max_fold_bytes {
        return Err(EngineError::BadRequest(format!(
            "pixel_selection working buffer exceeds memory budget ({} MiB limit); reduce max_size or band count",
            max_fold_bytes / (1024 * 1024)
        )));
    }
    Fold::<f32>::check_working_limit(method, nb, n_px, max_fold_bytes, "max_size or band count")?;
    Fold::<f32>::check_held_limit(method, 1, nb, n_px, max_fold_bytes, "max_size or band count")?;

    let tw = ifd.tile_width as usize;
    let th = ifd.tile_height as usize;
    let tx0 = c0 / tw;
    let tx1 = (c1 - 1) / tw;
    let ty0 = r0 / th;
    let ty1 = (r1 - 1) / th;
    let blocks_x = tx1 - tx0 + 1;
    let blocks_y = ty1 - ty0 + 1;
    // Match CogStore::get_blocks MAX_BLOCKS_PER_REQUEST (512); fall back to the resampled
    // exact-grid path if the native window would exceed it on any asset.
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
        .with_quality_expr(quality_expr)?;
    let mut taken = 0usize;
    let mut used_assets: Vec<String> = Vec::new();
    let mut scene_buf = vec![f32::NAN; scene_samples];

    for (scene_i, (url, asset_cog)) in assets.iter().enumerate() {
        if scene_i > 0 {
            tokio::task::consume_budget().await;
        }
        let asset_ifd = &asset_cog.index.ifds[ifd_idx];
        if sel_bands.iter().any(|&b1| b1 > asset_ifd.samples_per_pixel) {
            continue;
        }
        taken += 1;
        Fold::<f32>::check_held_limit(method, taken, nb, n_px, max_fold_bytes, "max_size or band count")?;
        scene_buf.fill(f32::NAN);
        let eff_nodata = nodata_override.or(asset_cog.index.nodata);
        match asset_ifd.planar_config {
            PlanarConfig::Chunky => {
                let mut indices = Vec::with_capacity(blocks_x * blocks_y);
                for ty in ty0..=ty1 {
                    for tx in tx0..=tx1 {
                        indices.push(Some(asset_ifd.tile_index(tx as u32, ty as u32, 0) as u32));
                    }
                }
                let tiles = engine.store.get_blocks(asset_cog, ifd_idx, &indices).await?;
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
                    let tiles = engine.store.get_blocks(asset_cog, ifd_idx, &indices).await?;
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
                        let Some(band) = tile.bands.first() else { continue };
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

    let val = if n_px >= 65_536 {
        engine.store.run_heavy_cpu(compute_cpu).await?
    } else {
        compute_cpu()
    };
    Ok(Some((val, used_assets)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admit_exact_window_enforces_overview_stepdown_and_all_caps() {
        use cogzilla_raster::{Affine2D, SampleType};
        use cogzilla_tiff::{Compression, IfdMeta, PlanarConfig, Predictor};

        let make_ifd = |w: u32, h: u32, tile: u32, deg_per_px: f64| {
            let pixel_to_crs = Affine2D {
                a: deg_per_px,
                b: 0.0,
                c: 0.0,
                d: 0.0,
                e: -deg_per_px,
                f: (h as f64) * deg_per_px,
            };
            let crs_to_pixel = pixel_to_crs.invert().unwrap();
            IfdMeta {
                width: w,
                height: h,
                tile_width: tile,
                tile_height: tile,
                tiles_across: w.div_ceil(tile),
                tiles_down: h.div_ceil(tile),
                sample_type: SampleType::Uint8,
                samples_per_pixel: 3,
                planar_config: PlanarConfig::Chunky,
                compression: Compression::None,
                predictor: Predictor::None,
                photometric: 2,
                extra_samples: Vec::new(),
                jpeg_tables: None,
                mask_ifd: None,
                is_stripped: false,
                pixel_to_crs,
                crs_to_pixel,
                gcp_poly: None,
                tile_offsets: Box::new([]),
                tile_byte_counts: Box::new([]),
            }
        };
        let make_box = |x0: f64, y0: f64, x1: f64, y1: f64| {
            let gj = serde_json::json!({
                "type": "Polygon",
                "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]
            });
            PolygonMask::from_geojson(&gj).unwrap().0
        };

        let crs = CrsModel::Geographic;
        let ifds = vec![
            make_ifd(8192, 8192, 256, 0.001),
            make_ifd(1024, 1024, 256, 0.008),
        ];
        let default_caps = ExactWindowCaps {
            block_multiplier: Some(1),
            retained_bands: Some(3),
        };
        let mut opts = StatsOptions::default();

        // 1. Disjoint polygon -> Empty
        let empty_pm = make_box(20.0, 20.0, 21.0, 21.0);
        assert!(matches!(
            admit_exact_window(&ifds, &empty_pm, &crs, 0, &opts, default_caps, |_| true).unwrap(),
            ExactWindowAdmission::Empty
        ));

        // 2. Small polygon under cap -> Admitted on IFD 0
        let small_pm = make_box(0.0, 0.0, 0.256, 0.256);
        assert!(matches!(
            admit_exact_window(&ifds, &small_pm, &crs, 0, &opts, default_caps, |i| i == 0).unwrap(),
            ExactWindowAdmission::Admitted(0, _)
        ));

        // 3. Explicit max_size=512 on a 2048x2048 window:
        //    - single-COG (`|i| i == 0`) falls back to resampled grid
        //    - multi-COG (`|_| true`) steps down to overview 1 (256x256 <= 512)
        //    - multi-COG with max_size=128 (smaller than overview 1) falls back to resampled grid
        let med_pm = make_box(0.0, 0.0, 2.048, 2.048);
        opts.max_size_explicit = true;
        assert!(matches!(
            admit_exact_window(&ifds, &med_pm, &crs, 512, &opts, default_caps, |i| i == 0).unwrap(),
            ExactWindowAdmission::FallbackToResampled
        ));
        assert!(matches!(
            admit_exact_window(&ifds, &med_pm, &crs, 512, &opts, default_caps, |_| true).unwrap(),
            ExactWindowAdmission::Admitted(1, _)
        ));
        assert!(matches!(
            admit_exact_window(&ifds, &med_pm, &crs, 128, &opts, default_caps, |_| true).unwrap(),
            ExactWindowAdmission::FallbackToResampled
        ));

        // 4. Over MAX_EXACT_WINDOW_PX without explicit max_size -> canonical 400
        opts.max_size_explicit = false;
        let huge_pm = make_box(0.0, 0.0, 5.0, 5.0);
        let err_px = admit_exact_window(&ifds, &huge_pm, &crs, 0, &opts, default_caps, |_| true)
            .err()
            .expect("over MAX_EXACT_WINDOW_PX must fail");
        assert!(
            err_px.to_string().contains("exceeds maximum exact statistics window"),
            "unexpected px refusal: {err_px}"
        );

        // 5. Over MAX_EXACT_BLOCKS (64 blocks * 9 multiplier = 576 > 512) -> canonical 400
        let err_blk = admit_exact_window(
            &ifds,
            &med_pm,
            &crs,
            0,
            &opts,
            ExactWindowCaps {
                block_multiplier: Some(9),
                retained_bands: Some(1),
            },
            |_| true,
        )
        .err()
        .expect("over MAX_EXACT_BLOCKS must fail");
        assert!(
            err_blk.to_string().contains("blocks (max 512)"),
            "unexpected block refusal: {err_blk}"
        );

        // 6. Over MAX_EXACT_TOTAL_SAMPLES (4_194_304 px * 17 bands > 67_108_864) -> canonical 400
        let err_samp = admit_exact_window(
            &ifds,
            &med_pm,
            &crs,
            0,
            &opts,
            ExactWindowCaps {
                block_multiplier: Some(1),
                retained_bands: Some(17),
            },
            |_| true,
        )
        .err()
        .expect("over MAX_EXACT_TOTAL_SAMPLES must fail");
        assert!(
            err_samp.to_string().contains("pass bidx or max_size to narrow"),
            "unexpected sample refusal: {err_samp}"
        );
    }
}
