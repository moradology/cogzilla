//! Expression-based statistics computation (CPU + GPU fast paths).

use cogzilla_io::OpenedCog;
use cogzilla_kernel::{BandSource, ResampleMode};
use cogzilla_zonal::{HistDtype, PolygonMask, StatsOptions};

use crate::band_stats::{BandStatsAcc, BandStatsFinalize, gpu_band_stats_to_json};

use super::band_unscale_needs_f64;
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
    // The GPU unscales in f32, so a scale/offset f32 cannot hold takes the CPU's f64 unscale.
    if poly_mask.is_none()
        && tile_masks.is_none()
        && !opts.categorical
        && opts.histogram_edges.is_none()
        && let Some(gpu_ref) = gpu
        && exprs
            .iter()
            .all(|(_, prog)| !prog.used_bands.is_empty() && prog.used_bands.len() <= 8)
        && !(unscale
            && exprs.iter().any(|(_, prog)| {
                prog.used_bands
                    .iter()
                    .any(|&b1| band_unscale_needs_f64(cog, usize::from(b1.saturating_sub(1))))
            }))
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
                type BandBlocksWithScale<'a> = (Vec<Option<&'a cogzilla_codec::DecodedBand>>, (f64, f64));
                let ref_vecs: Vec<BandBlocksWithScale<'_>> = prog
                    .used_bands
                    .iter()
                    .map(|&b1| {
                        let bi = b1.saturating_sub(1) as usize;
                        let so = if unscale {
                            (
                                cog.index.band_scale_f64(bi),
                                cog.index.band_offset_f64(bi),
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
                        .with_scale_offset_f64(*sc, *off)
                    })
                    .collect();
                let cache_key = crate::gpu::GpuBackend::multiband_key(
                    cog.id,
                    ifd_idx,
                    cogzilla_raster::DecodeMask::Apply,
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
                    let sc = cog.index.band_scale_f64(bi);
                    let off = cog.index.band_offset_f64(bi);
                    (f64::from(raw) * sc + off) as f32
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

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use cogzilla_codec::{
        AlignedF32Slab, BandData, BlockLayout, BlockStats, ByteOrder, Compression, DecodedBand,
        DecodedTile, PlanarConfig, Predictor,
    };
    use cogzilla_kernel::ExprProgram;
    use cogzilla_raster::{Affine2D, GeoKeys, SampleType};
    use cogzilla_tiff::{CogIndex, IfdMeta};

    use super::*;

    fn make_f32_band(w: u32, h: u32, vals: &[f32], all_nodata: bool) -> DecodedBand {
        assert_eq!(vals.len(), (w * h) as usize);
        let mut slab = AlignedF32Slab::new_uninit(vals.len());
        slab.as_mut_slice().copy_from_slice(vals);
        DecodedBand {
            data: BandData::F32(slab),
            width: w,
            height: h,
            stats: BlockStats {
                all_nodata,
                no_nodata: !all_nodata && vals.iter().all(|v| v.is_finite()),
                min: vals
                    .iter()
                    .copied()
                    .filter(|v| v.is_finite())
                    .fold(f32::INFINITY, f32::min),
                max: vals
                    .iter()
                    .copied()
                    .filter(|v| v.is_finite())
                    .fold(f32::NEG_INFINITY, f32::max),
            },
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn make_opened_cog(
        id: u64,
        width: u32,
        height: u32,
        tile_w: u32,
        tile_h: u32,
        bands: u16,
        planar: PlanarConfig,
        scales: Vec<f32>,
        offsets: Vec<f32>,
    ) -> OpenedCog {
        let tiles_across = width.div_ceil(tile_w);
        let tiles_down = height.div_ceil(tile_h);
        let n_entries = match planar {
            PlanarConfig::Chunky => (tiles_across * tiles_down) as usize,
            PlanarConfig::Planar => (bands as usize) * (tiles_across * tiles_down) as usize,
        };
        let layout = BlockLayout {
            tile_width: tile_w,
            tile_height: tile_h,
            sample_type: SampleType::Float32,
            samples_per_pixel: bands,
            planar_config: planar,
            compression: Compression::None,
            predictor: Predictor::None,
            byte_order: ByteOrder::Little,
            photometric: 1,
            extra_samples: Vec::new(),
            jpeg_tables: None,
            is_stripped: false,
            ycbcr: Default::default(),
        };
        let identity = Affine2D::from_gdal([0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
        let ifd = IfdMeta {
            width,
            height,
            tile_width: tile_w,
            tile_height: tile_h,
            tiles_across,
            tiles_down,
            sample_type: SampleType::Float32,
            samples_per_pixel: bands,
            planar_config: planar,
            compression: Compression::None,
            predictor: Predictor::None,
            photometric: 1,
            extra_samples: Vec::new(),
            jpeg_tables: None,
            mask_ifd: None,
            is_stripped: false,
            layout,
            pixel_to_crs: identity,
            crs_to_pixel: identity,
            gcp_poly: None,
            tile_offsets: vec![0u64; n_entries].into_boxed_slice(),
            tile_byte_counts: vec![1u32; n_entries].into_boxed_slice(),
        };
        let scales_f64 = scales.iter().map(|&v| f64::from(v)).collect();
        let offsets_f64 = offsets.iter().map(|&v| f64::from(v)).collect();
        let index = CogIndex {
            byte_order: ByteOrder::Little,
            is_bigtiff: false,
            is_georeferenced: true,
            has_geo_transform: true,
            has_rpc: false,
            rpc: None,
            main_ifd_offset: 8,
            ifd_offsets: vec![8],
            gcp_residual_px: None,
            nodata: None,
            nodata_f64: None,
            nodata_i64: None,
            nodata_u64: None,
            nodata_raw: None,
            scales,
            offsets,
            scales_f64,
            offsets_f64,
            band_metadata: vec![Vec::new(); bands as usize],
            band_descriptions: Vec::new(),
            color_map: None,
            geo_keys: GeoKeys::default(),
            ifds: vec![ifd].into(),
        };
        OpenedCog::from_index(id, format!("mem://stats_expr_{id}.tif"), index)
    }

    fn dummy_poly_mask() -> PolygonMask {
        PolygonMask {
            polygons: Vec::new(),
            lines: Vec::new(),
            points: Vec::new(),
            bbox: [0.0; 4],
            raw_bbox: [0.0; 4],
            coord_crs_projected: false,
        }
    }

    fn compile_exprs(raw: &[&str]) -> Vec<(String, ExprProgram)> {
        raw.iter()
            .map(|&s| (s.to_string(), ExprProgram::compile(s).expect("valid expr")))
            .collect()
    }

    #[test]
    fn build_stats_separable_coords_from_tile_indices() {
        let cog = make_opened_cog(
            1001,
            10,
            7,
            4,
            4,
            1,
            PlanarConfig::Chunky,
            vec![1.0],
            vec![0.0],
        );
        let ifd = &cog.index.ifds[0];
        // 3 tiles across (bases 0, 4, 8), 2 tiles down (bases 0, 4); middle x tile empty.
        let tile_xs = Some(vec![vec![0, 3], vec![], vec![1]]);
        let tile_ys = Some(vec![vec![1, 2], vec![0]]);
        let (u, v) = build_stats_separable_coords(ifd, 1, &tile_xs, &tile_ys);
        assert_eq!(u, vec![0.0, 3.0, 9.0]);
        assert_eq!(v, vec![1.0, 2.0, 4.0]);
    }

    #[test]
    fn build_stats_separable_coords_step_fallback() {
        let cog = make_opened_cog(
            1002,
            7,
            5,
            4,
            4,
            1,
            PlanarConfig::Chunky,
            vec![1.0],
            vec![0.0],
        );
        let ifd = &cog.index.ifds[0];

        // step == 0 clamps to 1
        let (u0, v0) = build_stats_separable_coords(ifd, 0, &None, &None);
        assert_eq!(u0, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(v0, vec![0.0, 1.0, 2.0, 3.0, 4.0]);

        // step == 3 on non-divisible dims
        let (u3, v3) = build_stats_separable_coords(ifd, 3, &None, &None);
        assert_eq!(u3, vec![0.0, 3.0, 6.0]);
        assert_eq!(v3, vec![0.0, 3.0]);

        // Asymmetric (Some, None) falls back to step branch
        let partial_xs = Some(vec![vec![0]]);
        let (ua, va) = build_stats_separable_coords(ifd, 2, &partial_xs, &None);
        assert_eq!(ua, vec![0.0, 2.0, 4.0, 6.0]);
        assert_eq!(va, vec![0.0, 2.0, 4.0]);
    }

    #[test]
    fn stats_band_blocks_chunky_and_planar() {
        let tile_ok = Arc::new(DecodedTile {
            bands: vec![
                make_f32_band(2, 2, &[1.0, 2.0, 3.0, 4.0], false),
                make_f32_band(2, 2, &[f32::NAN; 4], true),
            ],
        });
        let tile_extra = Arc::new(DecodedTile {
            bands: vec![make_f32_band(2, 2, &[9.0; 4], false)],
        });

        let chunky = StatsTiles::Chunky {
            tiles: vec![Some(Arc::clone(&tile_ok)), None, Some(Arc::clone(&tile_extra))],
            tile_masks: None,
            mask_total_pixels: 0,
        };
        // Take only n_tiles = 2
        let b0 = stats_band_blocks(&chunky, 2, 0);
        assert_eq!(b0.len(), 2);
        assert!(b0[0].is_some());
        assert!(b0[1].is_none());

        // Band 1 is all_nodata -> filtered to None
        let b1 = stats_band_blocks(&chunky, 2, 1);
        assert_eq!(b1.len(), 2);
        assert!(b1[0].is_none());
        assert!(b1[1].is_none());

        // Out-of-bounds band index -> all None
        let b5 = stats_band_blocks(&chunky, 3, 5);
        assert_eq!(b5.len(), 3);
        assert!(b5.iter().all(Option::is_none));

        let planar_b0_t0 = Arc::new(DecodedTile {
            bands: vec![make_f32_band(2, 2, &[5.0; 4], false)],
        });
        let planar_b0_t1 = Arc::new(DecodedTile {
            bands: vec![make_f32_band(2, 2, &[f32::NAN; 4], true)],
        });
        let planar = StatsTiles::Planar {
            band_tiles: vec![vec![
                Some(planar_b0_t0),
                Some(planar_b0_t1),
                None,
                Some(Arc::clone(&tile_extra)),
            ]],
            tile_masks: None,
            mask_total_pixels: 0,
        };
        let pb0 = stats_band_blocks(&planar, 3, 0);
        assert_eq!(pb0.len(), 3);
        assert!(pb0[0].is_some());
        assert!(pb0[1].is_none());
        assert!(pb0[2].is_none());

        // Out-of-bounds band in Planar -> vec![None; n_tiles]
        let pb2 = stats_band_blocks(&planar, 3, 2);
        assert_eq!(pb2.len(), 3);
        assert!(pb2.iter().all(Option::is_none));
    }

    #[test]
    fn single_and_multi_expression_statistics_full_metrics() {
        let cog = make_opened_cog(
            1003,
            2,
            2,
            2,
            2,
            2,
            PlanarConfig::Chunky,
            vec![1.0, 1.0],
            vec![0.0, 0.0],
        );
        let tile = Arc::new(DecodedTile {
            bands: vec![
                make_f32_band(2, 2, &[10.0, 20.0, 30.0, 40.0], false),
                make_f32_band(2, 2, &[1.0, 2.0, 3.0, 4.0], false),
            ],
        });

        // Empty expressions -> empty JSON object
        let opts_empty = StatsOptions::default();
        let empty_out = compute_expression_statistics_cpu(
            &ExprStatsParams {
                cog: &cog,
                ifd_idx: 0,
                ifd: &cog.index.ifds[0],
                poly_mask: None,
                unscale: false,
                nodata_override: None,
                step: 1,
                tile_xs: &None,
                tile_ys: &None,
                total_pixels: 4,
                mask_total_pixels: 0,
                opts: &opts_empty,
                exprs: &[],
                gpu: None,
            },
            StatsTiles::Chunky {
                tiles: vec![Some(Arc::clone(&tile))],
                tile_masks: None,
                mask_total_pixels: 0,
            },
        );
        assert_eq!(empty_out.as_object().unwrap().len(), 0);

        // Multi-expression with percentiles and histogram
        let exprs = compile_exprs(&["b1 + b2", "b1 - b2", "b1 / b2"]);
        let opts = StatsOptions {
            percentiles: vec![25.0, 50.0, 75.0, 98.0],
            histogram_bins: 4,
            ..StatsOptions::default()
        };
        let out = compute_expression_statistics_cpu(
            &ExprStatsParams {
                cog: &cog,
                ifd_idx: 0,
                ifd: &cog.index.ifds[0],
                poly_mask: None,
                unscale: false,
                nodata_override: None,
                step: 1,
                tile_xs: &None,
                tile_ys: &None,
                total_pixels: 4,
                mask_total_pixels: 0,
                opts: &opts,
                exprs: &exprs,
                gpu: None,
            },
            StatsTiles::Chunky {
                tiles: vec![Some(tile)],
                tile_masks: None,
                mask_total_pixels: 0,
            },
        );
        let obj = out.as_object().unwrap();
        assert_eq!(obj.len(), 3);

        // b1: b1 + b2 = [11, 22, 33, 44]
        let s1 = &obj["b1"];
        assert_eq!(s1["description"].as_str(), Some("b1 + b2"));
        assert_eq!(s1["valid_pixels"].as_u64(), Some(4));
        assert_eq!(s1["masked_pixels"].as_u64(), Some(0));
        assert_eq!(s1["valid_percent"].as_f64(), Some(100.0));
        assert_eq!(s1["min"].as_f64(), Some(11.0));
        assert_eq!(s1["max"].as_f64(), Some(44.0));
        assert!((s1["mean"].as_f64().unwrap() - 27.5).abs() < 1e-5);
        assert_eq!(s1["median"].as_f64(), Some(22.0));
        assert!((s1["sum"].as_f64().unwrap() - 110.0).abs() < 1e-5);
        // Population std of [11, 22, 33, 44] = sqrt(((16.5^2 + 5.5^2)*2)/4) = sqrt(151.25)
        let expected_std = 151.25f64.sqrt();
        assert!((s1["std"].as_f64().unwrap() - expected_std).abs() < 1e-4);
        assert_eq!(s1["percentile_25"].as_f64(), Some(11.0));
        assert_eq!(s1["percentile_50"].as_f64(), Some(22.0));
        assert_eq!(s1["percentile_75"].as_f64(), Some(33.0));
        assert_eq!(s1["percentile_98"].as_f64(), Some(44.0));

        let hist = s1["histogram"].as_array().unwrap();
        assert_eq!(hist.len(), 2);
        let counts: u64 = hist[0]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .sum();
        assert_eq!(counts, 4);
        assert_eq!(hist[1].as_array().unwrap().len(), 5);

        // b2: b1 - b2 = [9, 18, 27, 36]
        let s2 = &obj["b2"];
        assert_eq!(s2["description"].as_str(), Some("b1 - b2"));
        assert_eq!(s2["min"].as_f64(), Some(9.0));
        assert_eq!(s2["max"].as_f64(), Some(36.0));
        assert!((s2["mean"].as_f64().unwrap() - 22.5).abs() < 1e-5);

        // b3: b1 / b2 = [10, 10, 10, 10]
        let s3 = &obj["b3"];
        assert_eq!(s3["description"].as_str(), Some("b1 / b2"));
        assert_eq!(s3["min"].as_f64(), Some(10.0));
        assert_eq!(s3["max"].as_f64(), Some(10.0));
        assert_eq!(s3["std"].as_f64(), Some(0.0));
    }

    #[test]
    fn nodata_nan_inf_and_nonfinite_expr_results() {
        // 4x2 = 8 pixels:
        // idx 0: (10, 2) -> b1/b2 = 5.0 (valid)
        // idx 1: (20, 4) -> b1/b2 = 5.0 (valid)
        // idx 2: (NaN, 1) -> non-finite input (skipped)
        // idx 3: (+Inf, 1) -> non-finite input (skipped)
        // idx 4: (-Inf, 1) -> non-finite input (skipped)
        // idx 5: (-9999, 1) -> nodata_override in b1 (skipped)
        // idx 6: (10, -9999) -> nodata_override in b2 (skipped)
        // idx 7: (10, 0) -> finite inputs, but 10/0 = +Inf (filtered out)
        let cog = make_opened_cog(
            1004,
            4,
            2,
            4,
            2,
            2,
            PlanarConfig::Chunky,
            vec![1.0, 1.0],
            vec![0.0, 0.0],
        );
        let tile = Arc::new(DecodedTile {
            bands: vec![
                make_f32_band(
                    4,
                    2,
                    &[
                        10.0,
                        20.0,
                        f32::NAN,
                        f32::INFINITY,
                        f32::NEG_INFINITY,
                        -9999.0,
                        10.0,
                        10.0,
                    ],
                    false,
                ),
                make_f32_band(
                    4,
                    2,
                    &[2.0, 4.0, 1.0, 1.0, 1.0, 1.0, -9999.0, 0.0],
                    false,
                ),
            ],
        });
        let exprs = compile_exprs(&["b1 / b2", "b1 + b2"]);
        let opts = StatsOptions::default();
        let out = compute_expression_statistics_cpu(
            &ExprStatsParams {
                cog: &cog,
                ifd_idx: 0,
                ifd: &cog.index.ifds[0],
                poly_mask: None,
                unscale: false,
                nodata_override: Some(-9999.0),
                step: 1,
                tile_xs: &None,
                tile_ys: &None,
                total_pixels: 8,
                mask_total_pixels: 0,
                opts: &opts,
                exprs: &exprs,
                gpu: None,
            },
            StatsTiles::Chunky {
                tiles: vec![Some(tile)],
                tile_masks: None,
                mask_total_pixels: 0,
            },
        );

        // b1 / b2: only idx 0 and idx 1 are finite -> [5.0, 5.0]
        let div = &out["b1"];
        assert_eq!(div["valid_pixels"].as_u64(), Some(2));
        assert_eq!(div["masked_pixels"].as_u64(), Some(6));
        assert!((div["valid_percent"].as_f64().unwrap() - 25.0).abs() < 1e-2);
        assert_eq!(div["min"].as_f64(), Some(5.0));
        assert_eq!(div["max"].as_f64(), Some(5.0));

        // b1 + b2: idx 0 (12), idx 1 (24), and idx 7 (10+0=10) are valid -> [12, 24, 10]
        let add = &out["b2"];
        assert_eq!(add["valid_pixels"].as_u64(), Some(3));
        assert_eq!(add["masked_pixels"].as_u64(), Some(5));
        assert_eq!(add["min"].as_f64(), Some(10.0));
        assert_eq!(add["max"].as_f64(), Some(24.0));
        assert!((add["sum"].as_f64().unwrap() - 46.0).abs() < 1e-5);
    }

    #[test]
    fn where_expression_receives_nan_on_missing_nodata_and_empty_tiles() {
        // 4x2 image with 2x2 tiles (2 tiles across, 1 tile down):
        // Tile 0: b1 = [10.0, NaN, Inf, -999.0], b2 = all_nodata
        // Tile 1: None (missing sparse tile)
        let cog = make_opened_cog(
            1005,
            4,
            2,
            2,
            2,
            2,
            PlanarConfig::Chunky,
            vec![1.0, 1.0],
            vec![0.0, 0.0],
        );
        let t0 = Arc::new(DecodedTile {
            bands: vec![
                make_f32_band(2, 2, &[10.0, f32::NAN, f32::INFINITY, -999.0], false),
                make_f32_band(2, 2, &[f32::NAN; 4], true),
            ],
        });
        let exprs = compile_exprs(&[
            "where(isnan(b1), -1.0, b1)",
            "b1",
            "where(isnan(b2), 7.0, b2)",
            "where(isnan(b5), 3.0, b5)",
        ]);
        let opts = StatsOptions::default();
        let out = compute_expression_statistics_cpu(
            &ExprStatsParams {
                cog: &cog,
                ifd_idx: 0,
                ifd: &cog.index.ifds[0],
                poly_mask: None,
                unscale: false,
                nodata_override: Some(-999.0),
                step: 1,
                tile_xs: &None,
                tile_ys: &None,
                total_pixels: 8,
                mask_total_pixels: 0,
                opts: &opts,
                exprs: &exprs,
                gpu: None,
            },
            StatsTiles::Chunky {
                tiles: vec![Some(t0), None],
                tile_masks: None,
                mask_total_pixels: 0,
            },
        );

        // Expr 1: where(isnan(b1), -1, b1)
        // Tile 0 -> [10, -1, -1, -1], Tile 1 (None) -> [-1, -1, -1, -1]
        // Sum = 10 - 7 = 3, valid = 8
        let e1 = &out["b1"];
        assert_eq!(e1["valid_pixels"].as_u64(), Some(8));
        assert_eq!(e1["masked_pixels"].as_u64(), Some(0));
        assert_eq!(e1["min"].as_f64(), Some(-1.0));
        assert_eq!(e1["max"].as_f64(), Some(10.0));
        assert!((e1["sum"].as_f64().unwrap() - 3.0).abs() < 1e-5);

        // Expr 2: plain b1 -> only 1 valid pixel (10.0)
        let e2 = &out["b2"];
        assert_eq!(e2["valid_pixels"].as_u64(), Some(1));
        assert_eq!(e2["masked_pixels"].as_u64(), Some(7));
        assert_eq!(e2["min"].as_f64(), Some(10.0));
        assert_eq!(e2["max"].as_f64(), Some(10.0));

        // Expr 3: where(isnan(b2), 7, b2) -> b2 is all_nodata in tile 0 and None in tile 1 -> all 8 pixels = 7.0
        let e3 = &out["b3"];
        assert_eq!(e3["valid_pixels"].as_u64(), Some(8));
        assert_eq!(e3["min"].as_f64(), Some(7.0));
        assert_eq!(e3["max"].as_f64(), Some(7.0));

        // Expr 4: out-of-bounds band b5 inside where -> treated as NaN -> all 8 pixels = 3.0
        let e4 = &out["b4"];
        assert_eq!(e4["valid_pixels"].as_u64(), Some(8));
        assert_eq!(e4["min"].as_f64(), Some(3.0));
        assert_eq!(e4["max"].as_f64(), Some(3.0));
    }

    #[test]
    fn constant_expression_evaluates_on_empty_and_all_nodata_tiles() {
        // Chunky with all None tiles
        let cog_chunky = make_opened_cog(
            1006,
            3,
            2,
            2,
            2,
            1,
            PlanarConfig::Chunky,
            vec![1.0],
            vec![0.0],
        );
        let exprs = compile_exprs(&["42.0"]);
        let opts = StatsOptions::default();
        let out_chunky = compute_expression_statistics_cpu(
            &ExprStatsParams {
                cog: &cog_chunky,
                ifd_idx: 0,
                ifd: &cog_chunky.index.ifds[0],
                poly_mask: None,
                unscale: false,
                nodata_override: None,
                step: 1,
                tile_xs: &None,
                tile_ys: &None,
                total_pixels: 6,
                mask_total_pixels: 0,
                opts: &opts,
                exprs: &exprs,
                gpu: None,
            },
            StatsTiles::Chunky {
                tiles: vec![None, None],
                tile_masks: None,
                mask_total_pixels: 0,
            },
        );
        assert_eq!(out_chunky["b1"]["valid_pixels"].as_u64(), Some(6));
        assert_eq!(out_chunky["b1"]["min"].as_f64(), Some(42.0));
        assert_eq!(out_chunky["b1"]["max"].as_f64(), Some(42.0));
        assert_eq!(out_chunky["b1"]["std"].as_f64(), Some(0.0));

        // Planar with all_nodata tiles
        let cog_planar = make_opened_cog(
            1007,
            2,
            2,
            2,
            2,
            1,
            PlanarConfig::Planar,
            vec![1.0],
            vec![0.0],
        );
        let all_nd = Arc::new(DecodedTile {
            bands: vec![make_f32_band(2, 2, &[f32::NAN; 4], true)],
        });
        let out_planar = compute_expression_statistics_cpu(
            &ExprStatsParams {
                cog: &cog_planar,
                ifd_idx: 0,
                ifd: &cog_planar.index.ifds[0],
                poly_mask: None,
                unscale: false,
                nodata_override: None,
                step: 1,
                tile_xs: &None,
                tile_ys: &None,
                total_pixels: 4,
                mask_total_pixels: 0,
                opts: &opts,
                exprs: &exprs,
                gpu: None,
            },
            StatsTiles::Planar {
                band_tiles: vec![vec![Some(all_nd)]],
                tile_masks: None,
                mask_total_pixels: 0,
            },
        );
        assert_eq!(out_planar["b1"]["valid_pixels"].as_u64(), Some(4));
        assert_eq!(out_planar["b1"]["mean"].as_f64(), Some(42.0));
    }

    #[test]
    fn unscale_applies_per_band_scale_offset_after_raw_nodata_check() {
        // Band 1: scale=0.1, offset=10.0; Band 2: scale=2.0, offset=-5.0
        // Raw pixels:
        //   idx 0: b1=0.0 (matches nodata_override=0.0 -> skipped even when unscale=true!)
        //   idx 1: b1=100.0, b2=5.0 -> unscaled: b1=20.0, b2=5.0 -> sum=25.0; raw sum=105.0
        //   idx 2: b1=200.0, b2=10.0 -> unscaled: b1=30.0, b2=15.0 -> sum=45.0; raw sum=210.0
        //   idx 3: b1=300.0, b2=15.0 -> unscaled: b1=40.0, b2=25.0 -> sum=65.0; raw sum=315.0
        let cog = make_opened_cog(
            1008,
            2,
            2,
            2,
            2,
            2,
            PlanarConfig::Chunky,
            vec![0.1, 2.0],
            vec![10.0, -5.0],
        );
        let tile = Arc::new(DecodedTile {
            bands: vec![
                make_f32_band(2, 2, &[0.0, 100.0, 200.0, 300.0], false),
                make_f32_band(2, 2, &[1.0, 5.0, 10.0, 15.0], false),
            ],
        });
        let exprs = compile_exprs(&["b1 + b2"]);
        let opts = StatsOptions::default();

        let out_raw = compute_expression_statistics_cpu(
            &ExprStatsParams {
                cog: &cog,
                ifd_idx: 0,
                ifd: &cog.index.ifds[0],
                poly_mask: None,
                unscale: false,
                nodata_override: Some(0.0),
                step: 1,
                tile_xs: &None,
                tile_ys: &None,
                total_pixels: 4,
                mask_total_pixels: 0,
                opts: &opts,
                exprs: &exprs,
                gpu: None,
            },
            StatsTiles::Chunky {
                tiles: vec![Some(Arc::clone(&tile))],
                tile_masks: None,
                mask_total_pixels: 0,
            },
        );
        assert_eq!(out_raw["b1"]["valid_pixels"].as_u64(), Some(3));
        assert_eq!(out_raw["b1"]["min"].as_f64(), Some(105.0));
        assert_eq!(out_raw["b1"]["max"].as_f64(), Some(315.0));
        assert!((out_raw["b1"]["mean"].as_f64().unwrap() - 210.0).abs() < 1e-5);

        let out_unscaled = compute_expression_statistics_cpu(
            &ExprStatsParams {
                cog: &cog,
                ifd_idx: 0,
                ifd: &cog.index.ifds[0],
                poly_mask: None,
                unscale: true,
                nodata_override: Some(0.0),
                step: 1,
                tile_xs: &None,
                tile_ys: &None,
                total_pixels: 4,
                mask_total_pixels: 0,
                opts: &opts,
                exprs: &exprs,
                gpu: None,
            },
            StatsTiles::Chunky {
                tiles: vec![Some(tile)],
                tile_masks: None,
                mask_total_pixels: 0,
            },
        );
        assert_eq!(out_unscaled["b1"]["valid_pixels"].as_u64(), Some(3));
        assert_eq!(out_unscaled["b1"]["masked_pixels"].as_u64(), Some(1));
        assert!((out_unscaled["b1"]["min"].as_f64().unwrap() - 25.0).abs() < 1e-4);
        assert!((out_unscaled["b1"]["max"].as_f64().unwrap() - 65.0).abs() < 1e-4);
        assert!((out_unscaled["b1"]["mean"].as_f64().unwrap() - 45.0).abs() < 1e-4);
    }

    #[test]
    fn planar_layout_clips_edge_tiles_and_handles_missing_band_tiles() {
        // 5x3 image with 4x4 tiles (2x1 tiles):
        // Tile 0 (x=0..4, y=0..3): 12 in-bounds pixels (row 3 is out-of-bounds sentinel 9999)
        //   b1 = 10.0 in-bounds, b2 = 2.0 in-bounds -> b1 + b2 = 12.0 (12 pixels)
        // Tile 1 (x=0..1, y=0..3): 3 in-bounds pixels (cols 1..4 & row 3 are sentinel 9999)
        //   b1 = 20.0 in-bounds, b2 = None (missing tile for band 2)
        //   -> b1 + b2 skipped on Tile 1, b1 alone gets 12*10 + 3*20 = 180 over 15 pixels.
        let cog = make_opened_cog(
            1009,
            5,
            3,
            4,
            4,
            2,
            PlanarConfig::Planar,
            vec![1.0, 1.0],
            vec![0.0, 0.0],
        );

        let mut t0_b1 = vec![9999.0f32; 16];
        let mut t0_b2 = vec![9999.0f32; 16];
        for y in 0..3 {
            for x in 0..4 {
                t0_b1[y * 4 + x] = 10.0;
                t0_b2[y * 4 + x] = 2.0;
            }
        }
        let mut t1_b1 = vec![9999.0f32; 16];
        for y in 0..3 {
            t1_b1[y * 4] = 20.0;
        }

        let band_tiles = vec![
            vec![
                Some(Arc::new(DecodedTile {
                    bands: vec![make_f32_band(4, 4, &t0_b1, false)],
                })),
                Some(Arc::new(DecodedTile {
                    bands: vec![make_f32_band(4, 4, &t1_b1, false)],
                })),
            ],
            vec![
                Some(Arc::new(DecodedTile {
                    bands: vec![make_f32_band(4, 4, &t0_b2, false)],
                })),
                None,
            ],
        ];

        let exprs = compile_exprs(&["b1 + b2", "b1", "b3"]);
        let opts = StatsOptions::default();
        let out = compute_expression_statistics_cpu(
            &ExprStatsParams {
                cog: &cog,
                ifd_idx: 0,
                ifd: &cog.index.ifds[0],
                poly_mask: None,
                unscale: false,
                nodata_override: None,
                step: 1,
                tile_xs: &None,
                tile_ys: &None,
                total_pixels: 15,
                mask_total_pixels: 0,
                opts: &opts,
                exprs: &exprs,
                gpu: None,
            },
            StatsTiles::Planar {
                band_tiles,
                tile_masks: None,
                mask_total_pixels: 0,
            },
        );

        // b1 + b2: 12 valid pixels, all 12.0
        assert_eq!(out["b1"]["valid_pixels"].as_u64(), Some(12));
        assert_eq!(out["b1"]["masked_pixels"].as_u64(), Some(3));
        assert_eq!(out["b1"]["min"].as_f64(), Some(12.0));
        assert_eq!(out["b1"]["max"].as_f64(), Some(12.0));

        // b1: 15 valid pixels, 12*10 + 3*20 = 180, mean = 12.0
        assert_eq!(out["b2"]["valid_pixels"].as_u64(), Some(15));
        assert_eq!(out["b2"]["min"].as_f64(), Some(10.0));
        assert_eq!(out["b2"]["max"].as_f64(), Some(20.0));
        assert!((out["b2"]["sum"].as_f64().unwrap() - 180.0).abs() < 1e-5);

        // b3: out-of-bounds band without where -> 0 valid pixels
        assert_eq!(out["b3"]["valid_pixels"].as_u64(), Some(0));
        assert_eq!(out["b3"]["masked_pixels"].as_u64(), Some(15));
        assert!(out["b3"]["min"].is_null());
    }

    #[test]
    fn sampling_modes_tile_xs_ys_and_step_gt_1_with_and_without_masks() {
        // 8x8 image with 4x4 tiles (2x2 tiles), pixel value at (x, y) = (y * 10 + x) as f32.
        let cog = make_opened_cog(
            1010,
            8,
            8,
            4,
            4,
            1,
            PlanarConfig::Chunky,
            vec![1.0],
            vec![0.0],
        );
        let make_tile = |tx: u32, ty: u32| -> Arc<DecodedTile> {
            let mut vals = Vec::with_capacity(16);
            for ly in 0..4 {
                for lx in 0..4 {
                    let gx = tx * 4 + lx;
                    let gy = ty * 4 + ly;
                    vals.push((gy * 10 + gx) as f32);
                }
            }
            Arc::new(DecodedTile {
                bands: vec![make_f32_band(4, 4, &vals, false)],
            })
        };
        let tiles = vec![
            Some(make_tile(0, 0)),
            Some(make_tile(1, 0)),
            Some(make_tile(0, 1)),
            Some(make_tile(1, 1)),
        ];
        let exprs = compile_exprs(&["b1"]);
        let opts = StatsOptions::default();

        // 1. Explicit tile_xs / tile_ys:
        //    xs = tile0:[1], tile1:[2] -> global x in {1, 6}
        //    ys = tile0:[0], tile1:[3] -> global y in {0, 7}
        //    sampled values: (1,0)=1, (6,0)=6, (1,7)=71, (6,7)=76 -> sum = 154
        let tile_xs = Some(vec![vec![1], vec![2]]);
        let tile_ys = Some(vec![vec![0], vec![3]]);
        let out_xy = compute_expression_statistics_cpu(
            &ExprStatsParams {
                cog: &cog,
                ifd_idx: 0,
                ifd: &cog.index.ifds[0],
                poly_mask: None,
                unscale: false,
                nodata_override: None,
                step: 1,
                tile_xs: &tile_xs,
                tile_ys: &tile_ys,
                total_pixels: 4,
                mask_total_pixels: 0,
                opts: &opts,
                exprs: &exprs,
                gpu: None,
            },
            StatsTiles::Chunky {
                tiles: tiles.clone(),
                tile_masks: None,
                mask_total_pixels: 0,
            },
        );
        assert_eq!(out_xy["b1"]["valid_pixels"].as_u64(), Some(4));
        assert_eq!(out_xy["b1"]["min"].as_f64(), Some(1.0));
        assert_eq!(out_xy["b1"]["max"].as_f64(), Some(76.0));
        assert!((out_xy["b1"]["sum"].as_f64().unwrap() - 154.0).abs() < 1e-5);

        // 2. step = 3 (not dividing tile_width=4) without tile_masks:
        //    global coords x in {0, 3, 6}, y in {0, 3, 6} -> 9 pixels:
        //    (0,0)=0, (3,0)=3, (6,0)=6,
        //    (0,3)=30, (3,3)=33, (6,3)=36,
        //    (0,6)=60, (3,6)=63, (6,6)=66 -> sum = 297
        let out_step = compute_expression_statistics_cpu(
            &ExprStatsParams {
                cog: &cog,
                ifd_idx: 0,
                ifd: &cog.index.ifds[0],
                poly_mask: None,
                unscale: false,
                nodata_override: None,
                step: 3,
                tile_xs: &None,
                tile_ys: &None,
                total_pixels: 9,
                mask_total_pixels: 0,
                opts: &opts,
                exprs: &exprs,
                gpu: None,
            },
            StatsTiles::Chunky {
                tiles: tiles.clone(),
                tile_masks: None,
                mask_total_pixels: 0,
            },
        );
        assert_eq!(out_step["b1"]["valid_pixels"].as_u64(), Some(9));
        assert_eq!(out_step["b1"]["min"].as_f64(), Some(0.0));
        assert_eq!(out_step["b1"]["max"].as_f64(), Some(66.0));
        assert!((out_step["b1"]["sum"].as_f64().unwrap() - 297.0).abs() < 1e-5);

        // 3. step = 2 WITH tile_masks and poly_mask:
        //    Tile 0 (x in {0,2}, y in {0,2}): 4 strided samples -> (0,0)=0, (2,0)=2, (0,2)=20, (2,2)=22
        //      mask bits = [1, 0, 0, 1] -> keeps 0 and 22
        //    Tile 1, 2, 3: mask = None (skipped)
        //    mask_total_pixels = 4 -> valid_pixels=2, masked_pixels=2, valid_percent=50.0
        let poly = dummy_poly_mask();
        let out_step_masked = compute_expression_statistics_cpu(
            &ExprStatsParams {
                cog: &cog,
                ifd_idx: 0,
                ifd: &cog.index.ifds[0],
                poly_mask: Some(&poly),
                unscale: false,
                nodata_override: None,
                step: 2,
                tile_xs: &None,
                tile_ys: &None,
                total_pixels: 16,
                mask_total_pixels: 4,
                opts: &opts,
                exprs: &exprs,
                gpu: None,
            },
            StatsTiles::Chunky {
                tiles,
                tile_masks: Some(vec![Some(vec![1, 0, 0, 1]), None, None, None]),
                mask_total_pixels: 4,
            },
        );
        assert_eq!(out_step_masked["b1"]["valid_pixels"].as_u64(), Some(2));
        assert_eq!(out_step_masked["b1"]["masked_pixels"].as_u64(), Some(2));
        assert!((out_step_masked["b1"]["valid_percent"].as_f64().unwrap() - 50.0).abs() < 1e-2);
        assert_eq!(out_step_masked["b1"]["min"].as_f64(), Some(0.0));
        assert_eq!(out_step_masked["b1"]["max"].as_f64(), Some(22.0));
    }

    #[test]
    fn step_1_with_tile_masks_and_poly_mask_denominator() {
        // 5x2 image with 4x4 tiles (2x1 tiles):
        // Tile 0: None mask -> skipped
        // Tile 1: edge-clipped x_max=1, y_max=2 -> mask has 2 entries (ly*x_max + lx):
        //   (0,0) = 100.0 (masked in), (0,1) = 200.0 (masked out)
        let cog = make_opened_cog(
            1011,
            5,
            2,
            4,
            4,
            1,
            PlanarConfig::Chunky,
            vec![1.0],
            vec![0.0],
        );
        let t0 = Arc::new(DecodedTile {
            bands: vec![make_f32_band(4, 4, &[50.0; 16], false)],
        });
        let mut t1_vals = vec![999.0f32; 16];
        t1_vals[0] = 100.0; // (lx=0, ly=0)
        t1_vals[4] = 200.0; // (lx=0, ly=1)
        let t1 = Arc::new(DecodedTile {
            bands: vec![make_f32_band(4, 4, &t1_vals, false)],
        });

        let poly = dummy_poly_mask();
        let exprs = compile_exprs(&["b1 * 2"]);
        let opts = StatsOptions::default();
        let out = compute_expression_statistics_cpu(
            &ExprStatsParams {
                cog: &cog,
                ifd_idx: 0,
                ifd: &cog.index.ifds[0],
                poly_mask: Some(&poly),
                unscale: false,
                nodata_override: None,
                step: 1,
                tile_xs: &None,
                tile_ys: &None,
                total_pixels: 10,
                mask_total_pixels: 4,
                opts: &opts,
                exprs: &exprs,
                gpu: None,
            },
            StatsTiles::Chunky {
                tiles: vec![Some(t0), Some(t1)],
                tile_masks: Some(vec![None, Some(vec![1, 0])]),
                mask_total_pixels: 4,
            },
        );
        assert_eq!(out["b1"]["valid_pixels"].as_u64(), Some(1));
        assert_eq!(out["b1"]["masked_pixels"].as_u64(), Some(3));
        assert!((out["b1"]["valid_percent"].as_f64().unwrap() - 25.0).abs() < 1e-2);
        assert_eq!(out["b1"]["min"].as_f64(), Some(200.0));
        assert_eq!(out["b1"]["max"].as_f64(), Some(200.0));
    }

    #[test]
    fn empty_and_all_masked_inputs_report_zero_valid_and_null_metrics() {
        let cog = make_opened_cog(
            1012,
            2,
            2,
            2,
            2,
            1,
            PlanarConfig::Chunky,
            vec![1.0],
            vec![0.0],
        );
        let exprs = compile_exprs(&["b1 * 2"]);
        let opts = StatsOptions {
            percentiles: vec![50.0],
            ..StatsOptions::default()
        };

        // Case 1: All None tiles
        let out_none = compute_expression_statistics_cpu(
            &ExprStatsParams {
                cog: &cog,
                ifd_idx: 0,
                ifd: &cog.index.ifds[0],
                poly_mask: None,
                unscale: false,
                nodata_override: None,
                step: 1,
                tile_xs: &None,
                tile_ys: &None,
                total_pixels: 4,
                mask_total_pixels: 0,
                opts: &opts,
                exprs: &exprs,
                gpu: None,
            },
            StatsTiles::Chunky {
                tiles: vec![None],
                tile_masks: None,
                mask_total_pixels: 0,
            },
        );
        assert_eq!(out_none["b1"]["valid_pixels"].as_u64(), Some(0));
        assert_eq!(out_none["b1"]["masked_pixels"].as_u64(), Some(4));
        assert_eq!(out_none["b1"]["valid_percent"].as_f64(), Some(0.0));
        assert!(out_none["b1"]["min"].is_null());
        assert!(out_none["b1"]["max"].is_null());
        assert!(out_none["b1"]["mean"].is_null());
        assert!(out_none["b1"]["std"].is_null());
        assert!(out_none["b1"]["percentile_50"].is_null());

        // Case 2: All pixels masked out by tile_masks
        let tile = Arc::new(DecodedTile {
            bands: vec![make_f32_band(2, 2, &[1.0, 2.0, 3.0, 4.0], false)],
        });
        let poly = dummy_poly_mask();
        let out_masked = compute_expression_statistics_cpu(
            &ExprStatsParams {
                cog: &cog,
                ifd_idx: 0,
                ifd: &cog.index.ifds[0],
                poly_mask: Some(&poly),
                unscale: false,
                nodata_override: None,
                step: 1,
                tile_xs: &None,
                tile_ys: &None,
                total_pixels: 4,
                mask_total_pixels: 0,
                opts: &opts,
                exprs: &exprs,
                gpu: None,
            },
            StatsTiles::Chunky {
                tiles: vec![Some(tile)],
                tile_masks: Some(vec![Some(vec![0, 0, 0, 0])]),
                mask_total_pixels: 0,
            },
        );
        assert_eq!(out_masked["b1"]["valid_pixels"].as_u64(), Some(0));
        assert_eq!(out_masked["b1"]["masked_pixels"].as_u64(), Some(0));
        assert_eq!(out_masked["b1"]["valid_percent"].as_f64(), Some(0.0));
        assert!(out_masked["b1"]["min"].is_null());
    }

    #[test]
    fn histogram_edges_range_and_categorical_options() {
        let cog = make_opened_cog(
            1013,
            2,
            2,
            2,
            2,
            1,
            PlanarConfig::Chunky,
            vec![1.0],
            vec![0.0],
        );
        let tile = Arc::new(DecodedTile {
            bands: vec![make_f32_band(2, 2, &[5.0, 15.0, 15.0, 25.0], false)],
        });
        let exprs = compile_exprs(&["b1"]);

        // Custom histogram_edges + explicit hist_dtype
        let opts_edges = StatsOptions {
            histogram_edges: Some(vec![0.0, 10.0, 20.0, 30.0]),
            hist_dtype: Some(HistDtype::Float64),
            ..StatsOptions::default()
        };
        let out_edges = compute_expression_statistics_cpu(
            &ExprStatsParams {
                cog: &cog,
                ifd_idx: 0,
                ifd: &cog.index.ifds[0],
                poly_mask: None,
                unscale: false,
                nodata_override: None,
                step: 1,
                tile_xs: &None,
                tile_ys: &None,
                total_pixels: 4,
                mask_total_pixels: 0,
                opts: &opts_edges,
                exprs: &exprs,
                gpu: None,
            },
            StatsTiles::Chunky {
                tiles: vec![Some(Arc::clone(&tile))],
                tile_masks: None,
                mask_total_pixels: 0,
            },
        );
        let hist = out_edges["b1"]["histogram"].as_array().unwrap();
        assert_eq!(
            hist[0].as_array().unwrap(),
            &vec![serde_json::json!(1), serde_json::json!(2), serde_json::json!(1)]
        );
        assert_eq!(
            hist[1].as_array().unwrap(),
            &vec![
                serde_json::json!(0.0),
                serde_json::json!(10.0),
                serde_json::json!(20.0),
                serde_json::json!(30.0),
            ]
        );

        // Categorical mode with filtered categories
        let opts_cat = StatsOptions {
            categorical: true,
            categories: Some(vec![5.0, 15.0]),
            ..StatsOptions::default()
        };
        let out_cat = compute_expression_statistics_cpu(
            &ExprStatsParams {
                cog: &cog,
                ifd_idx: 0,
                ifd: &cog.index.ifds[0],
                poly_mask: None,
                unscale: false,
                nodata_override: None,
                step: 1,
                tile_xs: &None,
                tile_ys: &None,
                total_pixels: 4,
                mask_total_pixels: 0,
                opts: &opts_cat,
                exprs: &exprs,
                gpu: None,
            },
            StatsTiles::Chunky {
                tiles: vec![Some(tile)],
                tile_masks: None,
                mask_total_pixels: 0,
            },
        );
        let cats = out_cat["b1"]["categories"].as_object().unwrap();
        assert_eq!(cats.get("5").and_then(|v| v.as_u64()), Some(1));
        assert_eq!(cats.get("15").and_then(|v| v.as_u64()), Some(2));
        assert!(!cats.contains_key("25"));
    }

    #[test]
    fn invalid_expression_compile_errors() {
        for bad in ["", "b1 +", "unknown_fn(b1)", "(b1 + b2", "b0"] {
            assert!(
                ExprProgram::compile(bad).is_err(),
                "expected compile error for invalid expression `{bad}`"
            );
        }
    }
}
