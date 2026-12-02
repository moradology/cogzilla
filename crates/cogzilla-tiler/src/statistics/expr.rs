//! Expression-based statistics computation (CPU + GPU fast paths).

use cogzilla_io::OpenedCog;
use cogzilla_kernel::{BandSource, ResampleMode};
use cogzilla_zonal::{HistDtype, PolygonMask, StatsOptions};

use crate::band_stats::{BandStatsAcc, BandStatsFinalize, gpu_band_stats_to_json};

use super::tiles::StatsTiles;

pub(super) fn build_stats_separable_coords(
    ifd: &cogzilla_tiff::IfdMeta,
    step: usize,
    tile_xs: &Option<Vec<Vec<usize>>>,
    tile_ys: &Option<Vec<Vec<usize>>>,
) -> (Vec<f32>, Vec<f32>) {
    if let (Some(xs_all), Some(ys_all)) = (tile_xs, tile_ys) {
        let mut u = Vec::new();
        for (tx, xs) in xs_all.iter().enumerate() {
            let base_x = tx as u32 * ifd.tile_width;
            for &lx in xs {
                u.push((base_x + lx as u32) as f32);
            }
        }
        let mut v = Vec::new();
        for (ty, ys) in ys_all.iter().enumerate() {
            let base_y = ty as u32 * ifd.tile_height;
            for &ly in ys {
                v.push((base_y + ly as u32) as f32);
            }
        }
        (u, v)
    } else {
        let st = step.max(1);
        let u = (0..ifd.width as usize)
            .step_by(st)
            .map(|x| x as f32)
            .collect();
        let v = (0..ifd.height as usize)
            .step_by(st)
            .map(|y| y as f32)
            .collect();
        (u, v)
    }
}

pub(super) fn stats_band_blocks(
    fetched: &StatsTiles,
    n_tiles: usize,
    bi: usize,
) -> Vec<Option<&cogzilla_codec::DecodedBand>> {
    match fetched {
        StatsTiles::Chunky { tiles, .. } => tiles
            .iter()
            .take(n_tiles)
            .map(|o| {
                o.as_ref()
                    .and_then(|t| t.bands.get(bi))
                    .filter(|tb| !tb.stats.all_nodata)
            })
            .collect(),
        StatsTiles::Planar { band_tiles, .. } => {
            if let Some(bt) = band_tiles.get(bi) {
                bt.iter()
                    .take(n_tiles)
                    .map(|o| {
                        o.as_ref()
                            .and_then(|t| t.bands.first())
                            .filter(|tb| !tb.stats.all_nodata)
                    })
                    .collect()
            } else {
                vec![None; n_tiles]
            }
        }
    }
}

pub(super) struct ExprStatsParams<'a> {
    pub(super) cog: &'a OpenedCog,
    pub(super) ifd_idx: usize,
    pub(super) ifd: &'a cogzilla_tiff::IfdMeta,
    pub(super) poly_mask: Option<&'a PolygonMask>,
    pub(super) unscale: bool,
    pub(super) nodata_override: Option<f64>,
    pub(super) step: usize,
    pub(super) tile_xs: &'a Option<Vec<Vec<usize>>>,
    pub(super) tile_ys: &'a Option<Vec<Vec<usize>>>,
    pub(super) total_pixels: usize,
    pub(super) mask_total_pixels: usize,
    pub(super) opts: &'a StatsOptions,
    pub(super) exprs: &'a [(String, cogzilla_kernel::ExprProgram)],
    pub(super) gpu: Option<&'a crate::gpu::GpuBackend>,
}

pub(super) fn compute_expression_statistics_cpu(
    p: &ExprStatsParams<'_>,
    fetched: StatsTiles,
) -> serde_json::Value {
    let ExprStatsParams {
        cog,
        ifd_idx,
        ifd,
        poly_mask,
        unscale,
        nodata_override,
        step,
        tile_xs,
        tile_ys,
        total_pixels,
        mask_total_pixels,
        opts,
        exprs,
        gpu,
    } = *p;
    let denom_pixels = if poly_mask.is_some() {
        mask_total_pixels
    } else {
        total_pixels
    };
    let tile_masks = match &fetched {
        StatsTiles::Chunky { tile_masks, .. } | StatsTiles::Planar { tile_masks, .. } => tile_masks,
    };

    // 1-pass fused GPU fast path for unmasked `/cog/statistics?expression=...`:
    // evaluates each expression + 3-stage histogram/percentile reduction directly on the GPU
    // (12 KB readback, zero CPU pixel loop, zero 67 MB Vec<f32> alloc/upload).
    if poly_mask.is_none()
        && tile_masks.is_none()
        && !opts.categorical
        && opts.histogram_edges.is_none()
        && let Some(gpu_ref) = gpu
        && exprs
            .iter()
            .all(|(_, prog)| !prog.used_bands.is_empty() && prog.used_bands.len() <= 8)
    {
        let (u_cols, v_rows) = build_stats_separable_coords(ifd, step, tile_xs, tile_ys);
        if u_cols.len().saturating_mul(v_rows.len()) == denom_pixels
            && !u_cols.is_empty()
            && !v_rows.is_empty()
        {
            let coords = crate::gpu::BboxCoordSource::Separable {
                u: &u_cols,
                v: &v_rows,
            };
            let hist_bins = opts.histogram_bins.clamp(1, 1000);
            let n_tiles = (ifd.tiles_across * ifd.tiles_down) as usize;
            let eval_expr = |i: usize, expr_str: &str, prog: &cogzilla_kernel::ExprProgram| -> Option<(String, serde_json::Value)> {
                type BandBlocksWithScale<'a> = (Vec<Option<&'a cogzilla_codec::DecodedBand>>, (f32, f32));
                let ref_vecs: Vec<BandBlocksWithScale<'_>> = prog
                    .used_bands
                    .iter()
                    .map(|&b1| {
                        let bi = b1.saturating_sub(1) as usize;
                        let so = if unscale {
                            (
                                cog.index.scales.get(bi).copied().unwrap_or(1.0),
                                cog.index.offsets.get(bi).copied().unwrap_or(0.0),
                            )
                        } else {
                            (1.0, 0.0)
                        };
                        (stats_band_blocks(&fetched, n_tiles, bi), so)
                    })
                    .collect();
                let srcs: Vec<BandSource<'_>> = ref_vecs
                    .iter()
                    .map(|(blocks, (sc, off))| {
                        BandSource::new(
                            ifd.width,
                            ifd.height,
                            ifd.tile_width,
                            ifd.tile_height,
                            0,
                            0,
                            ifd.tiles_across,
                            ifd.tiles_down,
                            blocks,
                        )
                        .with_nodata_override(nodata_override)
                        .with_scale_offset(*sc, *off)
                    })
                    .collect();
                let cache_key = crate::gpu::GpuBackend::multiband_key(
                    cog.id,
                    ifd_idx,
                    &prog.used_bands,
                    &srcs,
                );
                let gs = gpu_ref
                    .try_render_bbox(
                        coords,
                        &crate::gpu::GpuBboxBands::Expr {
                            cache_key,
                            srcs: &srcs,
                            prog,
                        },
                        &crate::gpu::GpuBboxOutput::Stats {
                            resample: ResampleMode::Nearest,
                            num_bins: hist_bins,
                            hist_range: opts.histogram_range,
                            percentiles: &opts.percentiles,
                        },
                    )
                    .and_then(crate::gpu::GpuBboxResult::into_stats)?;
                Some((
                    format!("b{}", i + 1),
                    gpu_band_stats_to_json(
                        &gs,
                        denom_pixels,
                        expr_str,
                        opts,
                        HistDtype::for_expression(
                            expr_str,
                            HistDtype::for_sample_type(ifd.sample_type, unscale),
                        ),
                        None,
                    ),
                ))
            };
            let results: Vec<Option<(String, serde_json::Value)>> = if exprs.len() <= 1 {
                exprs
                    .iter()
                    .enumerate()
                    .map(|(i, (expr_str, prog))| eval_expr(i, expr_str, prog))
                    .collect()
            } else {
                let max_threads = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
                    .min(exprs.len());
                let chunk_size = exprs.len().div_ceil(max_threads);
                std::thread::scope(|s| {
                    let handles: Vec<_> = exprs
                        .chunks(chunk_size)
                        .enumerate()
                        .map(|(ci, chunk)| {
                            let base = ci * chunk_size;
                            let len = chunk.len();
                            (
                                len,
                                s.spawn(move || {
                                    chunk
                                        .iter()
                                        .enumerate()
                                        .map(|(j, (expr_str, prog))| {
                                            eval_expr(base + j, expr_str, prog)
                                        })
                                        .collect::<Vec<_>>()
                                }),
                            )
                        })
                        .collect();
                    handles
                        .into_iter()
                        .flat_map(|(len, h)| h.join().unwrap_or_else(|_| vec![None; len]))
                        .collect()
                })
            };
            if results.iter().all(Option::is_some) {
                let mut gpu_out = serde_json::Map::new();
                for item in results.into_iter().flatten() {
                    gpu_out.insert(item.0, item.1);
                }
                return serde_json::Value::Object(gpu_out);
            }
        }
    }

    let mut accs: Vec<Vec<f32>> = (0..exprs.len())
        .map(|_| Vec::with_capacity(denom_pixels.min(1 << 20)))
        .collect();
    let n_tiles = (ifd.tiles_across * ifd.tiles_down) as usize;
    let count = ifd.samples_per_pixel as usize;
    let tw = ifd.tile_width as usize;

    let has_where: Vec<bool> = exprs
        .iter()
        .map(|(_, prog)| prog.contains_where())
        .collect();
    let has_const_expr = exprs.iter().any(|(_, prog)| prog.used_bands.is_empty());
    let needs_empty_tiles = has_const_expr || has_where.iter().any(|&w| w);

    let mut eval_px = |bands: &[Option<&cogzilla_codec::BandData>], idx: usize| {
        let mut slot_vals = [0.0f32; 16];
        for (ei, (_, prog)) in exprs.iter().enumerate() {
            let allow_nan = has_where[ei];
            let mut valid = true;
            for (si, &b1) in prog.used_bands.iter().enumerate() {
                let bi = (b1.saturating_sub(1)) as usize;
                let Some(Some(bd)) = bands.get(bi) else {
                    if allow_nan {
                        slot_vals[si] = f32::NAN;
                        continue;
                    }
                    valid = false;
                    break;
                };
                let raw = bd.get_f32(idx);
                if !raw.is_finite() {
                    if allow_nan {
                        slot_vals[si] = f32::NAN;
                        continue;
                    }
                    valid = false;
                    break;
                }
                if let Some(nd) = nodata_override
                    && f64::from(raw) == nd
                {
                    if allow_nan {
                        slot_vals[si] = f32::NAN;
                        continue;
                    }
                    valid = false;
                    break;
                }
                let v = if unscale {
                    let sc = cog.index.scales.get(bi).copied().unwrap_or(1.0);
                    let off = cog.index.offsets.get(bi).copied().unwrap_or(0.0);
                    raw * sc + off
                } else {
                    raw
                };
                slot_vals[si] = v;
            }
            if valid {
                let r = prog.eval(&slot_vals[..prog.used_bands.len()]);
                if r.is_finite() {
                    accs[ei].push(r);
                }
            }
        }
    };

    let mut band_ptrs: Vec<Option<&cogzilla_codec::BandData>> = vec![None; count];
    for ti in 0..n_tiles {
        let mut any_band = false;
        match &fetched {
            StatsTiles::Chunky { tiles, .. } => {
                if let Some(tile) = &tiles[ti] {
                    for (b, slot) in band_ptrs.iter_mut().enumerate().take(count) {
                        *slot = tile
                            .bands
                            .get(b)
                            .filter(|tb| !tb.stats.all_nodata)
                            .map(|tb| &tb.data);
                        any_band |= slot.is_some();
                    }
                } else if needs_empty_tiles {
                    band_ptrs.fill(None);
                } else {
                    continue;
                }
            }
            StatsTiles::Planar { band_tiles, .. } => {
                for (b, slot) in band_ptrs.iter_mut().enumerate().take(count) {
                    *slot = band_tiles
                        .get(b)
                        .and_then(|bt| bt[ti].as_ref())
                        .and_then(|t| t.bands.first())
                        .filter(|tb| !tb.stats.all_nodata)
                        .map(|tb| &tb.data);
                    any_band |= slot.is_some();
                }
            }
        }
        if !any_band && !needs_empty_tiles {
            continue;
        }
        let tx = (ti as u32) % ifd.tiles_across;
        let ty = (ti as u32) / ifd.tiles_across;
        let x_max = (ifd.width - tx * ifd.tile_width).min(ifd.tile_width) as usize;
        let y_max = (ifd.height - ty * ifd.tile_height).min(ifd.tile_height) as usize;

        if let (Some(xs_all), Some(ys_all)) = (tile_xs, tile_ys) {
            let xs = &xs_all[tx as usize];
            let ys = &ys_all[ty as usize];
            for &ly in ys {
                let row = ly * tw;
                for &lx in xs {
                    eval_px(&band_ptrs, row + lx);
                }
            }
        } else if step > 1 {
            let x0_tile = (tx * ifd.tile_width) as usize;
            let y0_tile = (ty * ifd.tile_height) as usize;
            let lx0 = (step - (x0_tile % step)) % step;
            let ly0 = (step - (y0_tile % step)) % step;
            let mask_bits = match tile_masks {
                Some(masks) => match &masks[ti] {
                    Some(bits) => Some(bits.as_slice()),
                    None => continue,
                },
                None => None,
            };
            let mut ly = ly0;
            let mut m_idx = 0usize;
            while ly < y_max {
                let row = ly * tw;
                let mut lx = lx0;
                while lx < x_max {
                    if mask_bits.is_none_or(|m| m.get(m_idx).copied().unwrap_or(0) != 0) {
                        eval_px(&band_ptrs, row + lx);
                    }
                    m_idx += 1;
                    lx += step;
                }
                ly += step;
            }
        } else if let Some(masks) = tile_masks {
            let Some(ref mask_bits) = masks[ti] else {
                continue;
            };
            for ly in 0..y_max {
                let row = ly * tw;
                let mrow = ly * x_max;
                for lx in 0..x_max {
                    if mask_bits[mrow + lx] != 0 {
                        eval_px(&band_ptrs, row + lx);
                    }
                }
            }
        } else {
            for ly in 0..y_max {
                let row = ly * tw;
                for lx in 0..x_max {
                    eval_px(&band_ptrs, row + lx);
                }
            }
        }
    }

    let mut out = serde_json::Map::new();
    for (i, ((expr_str, _), vals)) in exprs.iter().zip(accs).enumerate() {
        if !opts.categorical
            && opts.histogram_edges.is_none()
            && let Some(gpu_ref) = gpu
            && let Some(gs) = gpu_ref.try_reduce_f32_stats(
                &vals,
                None,
                opts.histogram_bins.clamp(1, 1000),
                opts.histogram_range,
                &opts.percentiles,
            )
        {
            out.insert(
                format!("b{}", i + 1),
                gpu_band_stats_to_json(
                    &gs,
                    denom_pixels,
                    expr_str,
                    opts,
                    opts.hist_dtype.unwrap_or_else(|| {
                        HistDtype::for_expression(
                            expr_str,
                            HistDtype::for_sample_type(ifd.sample_type, unscale),
                        )
                    }),
                    Some(&vals),
                ),
            );
            continue;
        }
        let acc = BandStatsAcc::Floats(vals);
        let dtype = opts.hist_dtype.unwrap_or_else(|| {
            HistDtype::for_expression(expr_str, HistDtype::for_sample_type(ifd.sample_type, unscale))
        });
        let val = acc.finalize(&BandStatsFinalize {
            denom_pixels,
            unscale: false,
            scale: 1.0,
            offset: 0.0,
            nodata_override: None,
            description: expr_str,
            opts,
            dtype: Some(dtype),
        });
        out.insert(format!("b{}", i + 1), val);
    }
    serde_json::Value::Object(out)
}
