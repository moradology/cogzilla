//! CPU per-band statistics aggregation over decoded COG tiles.

use cogzilla_io::OpenedCog;
use cogzilla_kernel::{BandSource, ResampleMode};
use cogzilla_zonal::{HistDtype, PolygonMask, StatsOptions, TileStrideWindow, TileTransformParams};

use crate::band_stats::{BandStatsAcc, BandStatsFinalize, gpu_band_stats_to_json};

use super::expr::{
    ExprStatsParams, build_stats_separable_coords, compute_expression_statistics_cpu,
    stats_band_blocks,
};
use super::tiles::StatsTiles;

pub(super) struct CpuStatsParams<'a> {
    pub(super) cog: &'a OpenedCog,
    pub(super) ifd_idx: usize,
    pub(super) poly_mask: Option<&'a PolygonMask>,
    pub(super) unscale: bool,
    pub(super) nodata_override: Option<f64>,
    pub(super) step: usize,
    pub(super) sample_dims: Option<(usize, usize)>,
    pub(super) opts: &'a StatsOptions,
    pub(super) gpu: Option<&'a crate::gpu::GpuBackend>,
}

pub(super) fn compute_statistics_cpu(
    p: &CpuStatsParams<'_>,
    fetched: StatsTiles,
) -> serde_json::Value {
    let CpuStatsParams {
        cog,
        ifd_idx,
        poly_mask,
        unscale,
        nodata_override,
        step,
        sample_dims,
        opts,
        gpu,
    } = *p;
    let ifd = &cog.index.ifds[ifd_idx];
    let count = ifd.samples_per_pixel as usize;
    let total_pixels = if let Some((ow, oh)) = sample_dims {
        ow * oh
    } else if step > 1 {
        (ifd.width as usize).div_ceil(step) * (ifd.height as usize).div_ceil(step)
    } else {
        (ifd.width as usize) * (ifd.height as usize)
    };
    let mask_total_pixels = match &fetched {
        StatsTiles::Chunky {
            mask_total_pixels, ..
        }
        | StatsTiles::Planar {
            mask_total_pixels, ..
        } => *mask_total_pixels,
    };
    let capacity_hint = if poly_mask.is_some() {
        mask_total_pixels
    } else {
        total_pixels
    };

    // Precompute exact target grid local coordinates per tile column/row when sampling
    // unmasked full-image statistics at exact `(out_w, out_h)` (matching rio-tiler's max_size).
    type TileCoordTable = Vec<Vec<usize>>;
    let (tile_xs, tile_ys): (Option<TileCoordTable>, Option<TileCoordTable>) =
        if let Some((ow, oh)) = sample_dims {
            let mut xs_by_tx = vec![Vec::new(); ifd.tiles_across as usize];
            for px in 0..ow {
                let col = (((px as f64 + 0.5) * (ifd.width as f64) / (ow as f64)).floor() as u32)
                    .min(ifd.width - 1);
                let tx = (col / ifd.tile_width) as usize;
                let lx = (col % ifd.tile_width) as usize;
                xs_by_tx[tx].push(lx);
            }
            let mut ys_by_ty = vec![Vec::new(); ifd.tiles_down as usize];
            for py in 0..oh {
                let row = (((py as f64 + 0.5) * (ifd.height as f64) / (oh as f64)).floor() as u32)
                    .min(ifd.height - 1);
                let ty = (row / ifd.tile_height) as usize;
                let ly = (row % ifd.tile_height) as usize;
                ys_by_ty[ty].push(ly);
            }
            (Some(xs_by_tx), Some(ys_by_ty))
        } else {
            (None, None)
        };

    if let Some(ref exprs) = opts.expressions
        && !exprs.is_empty()
    {
        return compute_expression_statistics_cpu(
            &ExprStatsParams {
                cog,
                ifd_idx,
                ifd,
                poly_mask,
                unscale,
                nodata_override,
                step,
                tile_xs: &tile_xs,
                tile_ys: &tile_ys,
                total_pixels,
                mask_total_pixels,
                opts,
                exprs,
                gpu,
            },
            fetched,
        );
    }

    // 1-pass fused GPU fast path for unmasked float/int `/cog/statistics`:
    // skips CPU pixel extraction and per-band Vec<f32> allocations completely, and
    // submits multi-band requests concurrently so GpuCoalescer packs all bands into 1 submit.
    {
        let tile_masks_none = match &fetched {
            StatsTiles::Chunky { tile_masks, .. } | StatsTiles::Planar { tile_masks, .. } => {
                tile_masks.is_none()
            }
        };
        if poly_mask.is_none()
            && tile_masks_none
            && !opts.categorical
            && opts.histogram_edges.is_none()
            && !matches!(
                ifd.sample_type,
                cogzilla_raster::SampleType::Uint8
                    | cogzilla_raster::SampleType::Uint12
                    | cogzilla_raster::SampleType::Uint16
            )
            && !ifd.sample_type.needs_f64()
            && let Some(gpu_ref) = gpu
        {
            let alpha_idx = cogzilla_codec::alpha_channel_index(count, &ifd.extra_samples);
            let selected_bands: Option<&[u16]> = opts.bidx.as_deref().filter(|b| !b.is_empty());
            let sel_bands: Vec<usize> = (0..count)
                .filter(|&b| {
                    let b1 = (b + 1) as u16;
                    if let Some(sel) = selected_bands {
                        sel.contains(&b1)
                    } else {
                        Some(b) != alpha_idx
                    }
                })
                .collect();
            let (u_cols, v_rows) = build_stats_separable_coords(ifd, step, &tile_xs, &tile_ys);
            if !sel_bands.is_empty()
                && u_cols.len().saturating_mul(v_rows.len()) == total_pixels
                && !u_cols.is_empty()
                && !v_rows.is_empty()
            {
                let coords = crate::gpu::BboxCoordSource::Separable {
                    u: &u_cols,
                    v: &v_rows,
                };
                let hist_bins = opts.histogram_bins.clamp(1, 1000);
                let n_tiles = (ifd.tiles_across * ifd.tiles_down) as usize;
                let eval_band = |b: usize| -> Option<(String, serde_json::Value)> {
                    let blocks = stats_band_blocks(&fetched, n_tiles, b);
                    let (sc, off) = if unscale {
                        (
                            cog.index.scales.get(b).copied().unwrap_or(1.0),
                            cog.index.offsets.get(b).copied().unwrap_or(0.0),
                        )
                    } else {
                        (1.0, 0.0)
                    };
                    let src = BandSource::new(
                        ifd.width,
                        ifd.height,
                        ifd.tile_width,
                        ifd.tile_height,
                        0,
                        0,
                        ifd.tiles_across,
                        ifd.tiles_down,
                        &blocks,
                    )
                    .with_nodata_override(nodata_override)
                    .with_scale_offset(sc, off);
                    let gs = gpu_ref
                        .try_render_bbox(
                            coords,
                            &crate::gpu::GpuBboxBands::Single {
                                cache_key: crate::gpu::GpuBackend::cog_slab_key(
                                    cog.id,
                                    ifd_idx,
                                    b as u16,
                                    &src,
                                ),
                                src: &src,
                            },
                            &crate::gpu::GpuBboxOutput::Stats {
                                resample: ResampleMode::Nearest,
                                num_bins: hist_bins,
                                hist_range: opts.histogram_range,
                                percentiles: &opts.percentiles,
                            },
                        )
                        .and_then(crate::gpu::GpuBboxResult::into_stats)?;
                    let bname = format!("b{}", b + 1);
                    let dtype = HistDtype::for_sample_type(ifd.sample_type, unscale);
                    let json = gpu_band_stats_to_json(&gs, total_pixels, &bname, opts, dtype, None);
                    Some((bname, json))
                };
                let results: Vec<Option<(String, serde_json::Value)>> = if sel_bands.len() <= 1 {
                    sel_bands.iter().map(|&b| eval_band(b)).collect()
                } else {
                    let max_threads = std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(4)
                        .min(sel_bands.len());
                    let chunk_size = sel_bands.len().div_ceil(max_threads);
                    std::thread::scope(|s| {
                        let handles: Vec<_> = sel_bands
                            .chunks(chunk_size)
                            .map(|chunk| {
                                let len = chunk.len();
                                (
                                    len,
                                    s.spawn(move || {
                                        chunk.iter().map(|&b| eval_band(b)).collect::<Vec<_>>()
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
    }

    let mut per_band: Vec<BandStatsAcc> = (0..count)
        .map(|_| BandStatsAcc::for_sample_type(ifd.sample_type, capacity_hint))
        .collect();

    match fetched {
        StatsTiles::Chunky {
            tiles, tile_masks, ..
        } => {
            for (ti, tile_opt) in tiles.iter().enumerate() {
                let Some(tile) = tile_opt else { continue };
                let tx = (ti as u32) % ifd.tiles_across;
                let ty = (ti as u32) / ifd.tiles_across;
                let x_max = (ifd.width - tx * ifd.tile_width).min(ifd.tile_width) as usize;
                let y_max = (ifd.height - ty * ifd.tile_height).min(ifd.tile_height) as usize;
                let tw = ifd.tile_width as usize;

                if let (Some(xs_all), Some(ys_all)) = (&tile_xs, &tile_ys) {
                    let xs = &xs_all[tx as usize];
                    let ys = &ys_all[ty as usize];
                    if xs.is_empty() || ys.is_empty() {
                        continue;
                    }
                    for b in 0..count.min(tile.bands.len()) {
                        if tile.bands[b].stats.all_nodata {
                            continue;
                        }
                        let transform = TileTransformParams {
                            unscale,
                            scale: cog.index.scales.get(b).copied().unwrap_or(1.0),
                            offset: cog.index.offsets.get(b).copied().unwrap_or(0.0),
                            nodata_override,
                        };
                        let _ = per_band[b].push_tile_coords(
                            &tile.bands[b].data,
                            tw,
                            xs,
                            ys,
                            transform,
                        );
                    }
                } else if step > 1 {
                    let x0_tile = (tx * ifd.tile_width) as usize;
                    let y0_tile = (ty * ifd.tile_height) as usize;
                    let lx0 = (step - (x0_tile % step)) % step;
                    let ly0 = (step - (y0_tile % step)) % step;
                    if lx0 >= x_max || ly0 >= y_max {
                        continue;
                    }
                    let mask_bits = match tile_masks {
                        Some(ref masks) => match masks[ti] {
                            Some(ref bits) => Some(bits.as_slice()),
                            None => continue,
                        },
                        None => None,
                    };
                    let window = TileStrideWindow {
                        tile_width: tw,
                        x_max,
                        y_max,
                        lx0,
                        ly0,
                        step,
                    };
                    for b in 0..count.min(tile.bands.len()) {
                        if tile.bands[b].stats.all_nodata {
                            continue;
                        }
                        let transform = TileTransformParams {
                            unscale,
                            scale: cog.index.scales.get(b).copied().unwrap_or(1.0),
                            offset: cog.index.offsets.get(b).copied().unwrap_or(0.0),
                            nodata_override,
                        };
                        let _ = per_band[b].push_tile_strided_with(
                            &tile.bands[b].data,
                            window,
                            mask_bits,
                            transform,
                        );
                    }
                } else if let Some(ref masks) = tile_masks {
                    let Some(ref mask_bits) = masks[ti] else {
                        continue;
                    };
                    for b in 0..count.min(tile.bands.len()) {
                        if tile.bands[b].stats.all_nodata {
                            continue;
                        }
                        let transform = TileTransformParams {
                            unscale,
                            scale: cog.index.scales.get(b).copied().unwrap_or(1.0),
                            offset: cog.index.offsets.get(b).copied().unwrap_or(0.0),
                            nodata_override,
                        };
                        let _ = per_band[b].push_tile_masked(
                            &tile.bands[b].data,
                            tw,
                            x_max,
                            y_max,
                            mask_bits,
                            transform,
                        );
                    }
                } else {
                    for b in 0..count.min(tile.bands.len()) {
                        if tile.bands[b].stats.all_nodata {
                            continue;
                        }
                        let transform = TileTransformParams {
                            unscale,
                            scale: cog.index.scales.get(b).copied().unwrap_or(1.0),
                            offset: cog.index.offsets.get(b).copied().unwrap_or(0.0),
                            nodata_override,
                        };
                        let _ = per_band[b].push_tile_unmasked(
                            &tile.bands[b].data,
                            tw,
                            x_max,
                            y_max,
                            transform,
                        );
                    }
                }
            }
        }
        StatsTiles::Planar {
            band_tiles,
            tile_masks,
            ..
        } => {
            for (b, tiles) in band_tiles.iter().enumerate() {
                let transform = TileTransformParams {
                    unscale,
                    scale: cog.index.scales.get(b).copied().unwrap_or(1.0),
                    offset: cog.index.offsets.get(b).copied().unwrap_or(0.0),
                    nodata_override,
                };
                for (ti, tile_opt) in tiles.iter().enumerate() {
                    let Some(tile) = tile_opt else { continue };
                    let band = &tile.bands[0];
                    if band.stats.all_nodata {
                        continue;
                    }
                    let tx = (ti as u32) % ifd.tiles_across;
                    let ty = (ti as u32) / ifd.tiles_across;
                    let x_max = (ifd.width - tx * ifd.tile_width).min(ifd.tile_width) as usize;
                    let y_max = (ifd.height - ty * ifd.tile_height).min(ifd.tile_height) as usize;
                    let tw = ifd.tile_width as usize;
                    if let (Some(xs_all), Some(ys_all)) = (&tile_xs, &tile_ys) {
                        let xs = &xs_all[tx as usize];
                        let ys = &ys_all[ty as usize];
                        if xs.is_empty() || ys.is_empty() {
                            continue;
                        }
                        let _ = per_band[b].push_tile_coords(&band.data, tw, xs, ys, transform);
                    } else if step > 1 {
                        let x0_tile = (tx * ifd.tile_width) as usize;
                        let y0_tile = (ty * ifd.tile_height) as usize;
                        let lx0 = (step - (x0_tile % step)) % step;
                        let ly0 = (step - (y0_tile % step)) % step;
                        if lx0 >= x_max || ly0 >= y_max {
                            continue;
                        }
                        let mask_bits = match tile_masks {
                            Some(ref masks) => match masks[ti] {
                                Some(ref bits) => Some(bits.as_slice()),
                                None => continue,
                            },
                            None => None,
                        };
                        let _ = per_band[b].push_tile_strided_with(
                            &band.data,
                            TileStrideWindow {
                                tile_width: tw,
                                x_max,
                                y_max,
                                lx0,
                                ly0,
                                step,
                            },
                            mask_bits,
                            transform,
                        );
                    } else if let Some(ref masks) = tile_masks {
                        if let Some(ref mask_bits) = masks[ti] {
                            let _ = per_band[b].push_tile_masked(
                                &band.data,
                                tw,
                                x_max,
                                y_max,
                                mask_bits,
                                transform,
                            );
                        }
                    } else {
                        let _ = per_band[b].push_tile_unmasked(
                            &band.data,
                            tw,
                            x_max,
                            y_max,
                            transform,
                        );
                    }
                }
            }
        }
    }

    let denom_pixels = if poly_mask.is_some() {
        mask_total_pixels
    } else {
        total_pixels
    };

    let alpha_idx = cogzilla_codec::alpha_channel_index(count, &ifd.extra_samples);
    let mut out = serde_json::Map::new();
    let selected_bands: Option<&[u16]> = opts.bidx.as_deref().filter(|b| !b.is_empty());
    for (b, acc) in per_band.into_iter().enumerate() {
        let band_1based = (b + 1) as u16;
        if let Some(sel) = selected_bands {
            if !sel.contains(&band_1based) {
                continue;
            }
        } else if Some(b) == alpha_idx {
            continue;
        }
        let scale = cog.index.scales.get(b).copied().unwrap_or(1.0);
        let offset = cog.index.offsets.get(b).copied().unwrap_or(0.0);
        let bname = format!("b{band_1based}");
        if let BandStatsAcc::Floats(ref vals) = acc
            && !opts.categorical
            && opts.histogram_edges.is_none()
            && let Some(gpu_ref) = gpu
            && let Some(gs) = gpu_ref.try_reduce_f32_stats(
                vals,
                None,
                opts.histogram_bins.clamp(1, 1000),
                opts.histogram_range,
                &opts.percentiles,
            )
        {
            out.insert(
                bname.clone(),
                gpu_band_stats_to_json(
                    &gs,
                    denom_pixels,
                    &bname,
                    opts,
                    HistDtype::for_sample_type(ifd.sample_type, unscale),
                    Some(vals),
                ),
            );
            continue;
        }
        let val = acc.finalize(&BandStatsFinalize {
            denom_pixels,
            unscale,
            scale,
            offset,
            nodata_override,
            description: &bname,
            opts,
            dtype: Some(HistDtype::for_sample_type(ifd.sample_type, unscale)),
        });
        out.insert(bname, val);
    }

    serde_json::Value::Object(out)
}
