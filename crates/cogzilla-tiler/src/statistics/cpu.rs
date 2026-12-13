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
use super::{band_hist_dtype, band_unscale_needs_f64, scale_offset_needs_f64};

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

pub(super) fn build_full_ifd_band_source<'a>(
    ifd: &cogzilla_tiff::IfdMeta,
    blocks: &'a [Option<&'a cogzilla_codec::DecodedBand>],
    nodata_override: Option<f64>,
    scale: f64,
    offset: f64,
) -> BandSource<'a> {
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
    .with_scale_offset_f64(scale, offset)
}

pub(super) fn run_parallel_gpu_stats<T: Sync>(
    items: &[T],
    eval: impl Fn(usize, &T) -> Option<(String, serde_json::Value)> + Sync,
) -> Option<serde_json::Value> {
    let results: Vec<Option<(String, serde_json::Value)>> = if items.len() <= 1 {
        items
            .iter()
            .enumerate()
            .map(|(i, item)| eval(i, item))
            .collect()
    } else {
        let max_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(items.len());
        let chunk_size = items.len().div_ceil(max_threads);
        std::thread::scope(|s| {
            let handles: Vec<_> = items
                .chunks(chunk_size)
                .enumerate()
                .map(|(ci, chunk)| {
                    let base = ci * chunk_size;
                    let len = chunk.len();
                    let eval_ref = &eval;
                    (
                        len,
                        s.spawn(move || {
                            chunk
                                .iter()
                                .enumerate()
                                .map(|(j, item)| eval_ref(base + j, item))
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
        Some(serde_json::Value::Object(gpu_out))
    } else {
        None
    }
}

pub(super) fn finalize_acc_with_optional_gpu(
    acc: BandStatsAcc,
    gpu: Option<&crate::gpu::GpuBackend>,
    gpu_dtype: HistDtype,
    finalize: &BandStatsFinalize<'_>,
) -> serde_json::Value {
    if let Some(vals) = acc.f32_values()
        && !finalize.opts.categorical
        && finalize.opts.histogram_edges.is_none()
        && let Some(gpu_ref) = gpu
        && crate::band_stats::constant_finite_samples(vals)
        && let Some(gs) = gpu_ref.try_reduce_f32_stats(
            vals,
            None,
            finalize.opts.histogram_bins.clamp(1, 1000),
            finalize.opts.histogram_range,
            &finalize.opts.percentiles,
        )
        && let Some(stats) = gpu_band_stats_to_json(
            &gs,
            finalize.denom_pixels,
            finalize.description,
            finalize.opts,
            gpu_dtype,
            None,
        )
    {
        return stats;
    }
    acc.finalize(finalize)
}

struct StatsTileSampler<'a> {
    ifd: &'a cogzilla_tiff::IfdMeta,
    tile_xs: Option<&'a [Vec<usize>]>,
    tile_ys: Option<&'a [Vec<usize>]>,
    step: usize,
    tile_masks: Option<&'a [Option<Vec<u8>>]>,
}

impl StatsTileSampler<'_> {
    fn push_band_tile(
        &self,
        acc: &mut BandStatsAcc,
        band: &cogzilla_codec::DecodedBand,
        ti: usize,
        transform: TileTransformParams,
    ) {
        if band.stats.all_nodata {
            return;
        }
        let tx = (ti as u32) % self.ifd.tiles_across;
        let ty = (ti as u32) / self.ifd.tiles_across;
        let x_max = (self.ifd.width - tx * self.ifd.tile_width).min(self.ifd.tile_width) as usize;
        let y_max =
            (self.ifd.height - ty * self.ifd.tile_height).min(self.ifd.tile_height) as usize;
        let tw = self.ifd.tile_width as usize;
        if let (Some(xs_all), Some(ys_all)) = (self.tile_xs, self.tile_ys) {
            let xs = &xs_all[tx as usize];
            let ys = &ys_all[ty as usize];
            if !xs.is_empty() && !ys.is_empty() {
                let _ = acc.push_tile_coords(
                    &cogzilla_zonal::band_data(&band.data),
                    tw,
                    xs,
                    ys,
                    transform,
                );
            }
        } else if self.step > 1 {
            let x0_tile = (tx * self.ifd.tile_width) as usize;
            let y0_tile = (ty * self.ifd.tile_height) as usize;
            let lx0 = (self.step - (x0_tile % self.step)) % self.step;
            let ly0 = (self.step - (y0_tile % self.step)) % self.step;
            if lx0 >= x_max || ly0 >= y_max {
                return;
            }
            let mask_bits = match self.tile_masks {
                Some(masks) => match masks[ti] {
                    Some(ref bits) => Some(bits.as_slice()),
                    None => return,
                },
                None => None,
            };
            let _ = acc.push_tile_strided_with(
                &cogzilla_zonal::band_data(&band.data),
                TileStrideWindow {
                    tile_width: tw,
                    x_max,
                    y_max,
                    lx0,
                    ly0,
                    step: self.step,
                },
                mask_bits,
                transform,
            );
        } else if let Some(masks) = self.tile_masks {
            if let Some(ref mask_bits) = masks[ti] {
                let _ = acc.push_tile_masked(
                    &cogzilla_zonal::band_data(&band.data),
                    tw,
                    x_max,
                    y_max,
                    mask_bits,
                    transform,
                );
            }
        } else {
            let _ = acc.push_tile_unmasked(
                &cogzilla_zonal::band_data(&band.data),
                tw,
                x_max,
                y_max,
                transform,
            );
        }
    }
}

#[cfg(test)]
fn compute_statistics_cpu(p: &CpuStatsParams<'_>, fetched: StatsTiles) -> serde_json::Value {
    compute_statistics_checked(p, fetched, &Default::default()).unwrap()
}

pub(super) fn compute_statistics_checked(
    p: &CpuStatsParams<'_>,
    fetched: StatsTiles,
    probe: &cogzilla_rt::work::CancelProbe,
) -> Result<serde_json::Value, crate::TilerError> {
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
    let denom_pixels = if poly_mask.is_some() {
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
        let exprs = &crate::ExprProgram::wrap_all(exprs);
        return Ok(compute_expression_statistics_cpu(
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
                denom_pixels,
                opts,
                exprs,
                gpu,
            },
            fetched,
        ));
    }

    let alpha_idx = cogzilla_codec::alpha_channel_index(count, &ifd.extra_samples);
    let selected_bands: Option<&[u16]> = opts.bidx.as_deref().filter(|b| !b.is_empty());
    let is_selected_band = |b: usize| -> bool {
        let b1 = (b + 1) as u16;
        selected_bands.map_or(Some(b) != alpha_idx, |sel| sel.contains(&b1))
    };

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
            let sel_bands: Vec<usize> = (0..count).filter(|&b| is_selected_band(b)).collect();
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
                if let Some(gpu_val) = run_parallel_gpu_stats(&sel_bands, |_, &b| {
                    let blocks = stats_band_blocks(&fetched, n_tiles, b);
                    let (sc, off) = if unscale {
                        let sc_f64 = cog.index.band_scale_f64(b);
                        let off_f64 = cog.index.band_offset_f64(b);
                        if scale_offset_needs_f64(sc_f64, off_f64) {
                            return None;
                        }
                        (sc_f64, off_f64)
                    } else {
                        (1.0, 0.0)
                    };
                    let src = build_full_ifd_band_source(ifd, &blocks, nodata_override, sc, off);
                    let gs = gpu_ref
                        .try_render_bbox(
                            coords,
                            &crate::gpu::GpuBboxBands::Single {
                                cache_key: crate::gpu::GpuBackend::cog_slab_key(
                                    cog.id,
                                    ifd_idx,
                                    cogzilla_raster::DecodeMask::Apply,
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
                    let dtype = cogzilla_zonal::hist_dtype_for(ifd.sample_type, unscale);
                    Some((
                        bname.clone(),
                        gpu_band_stats_to_json(&gs, total_pixels, &bname, opts, dtype, None)?,
                    ))
                }) {
                    return Ok(gpu_val);
                }
            }
        }
    }

    let mut per_band: Vec<BandStatsAcc> = (0..count)
        .map(|b| {
            if unscale && band_unscale_needs_f64(cog, b) {
                BandStatsAcc::f64_with_capacity(denom_pixels)
            } else {
                cogzilla_zonal::band_stats_acc_for(ifd.sample_type, denom_pixels)
            }
        })
        .collect();
    let band_transform = |b: usize| TileTransformParams {
        unscale,
        scale: cog.index.band_scale_f64(b),
        offset: cog.index.band_offset_f64(b),
        nodata_override,
    };

    match fetched {
        StatsTiles::Chunky {
            tiles, tile_masks, ..
        } => {
            let sampler = StatsTileSampler {
                ifd,
                tile_xs: tile_xs.as_deref(),
                tile_ys: tile_ys.as_deref(),
                step,
                tile_masks: tile_masks.as_deref(),
            };
            for (ti, tile_opt) in tiles.iter().enumerate() {
                probe.check()?;
                let Some(tile) = tile_opt else { continue };
                for b in 0..count.min(tile.bands.len()) {
                    sampler.push_band_tile(&mut per_band[b], &tile.bands[b], ti, band_transform(b));
                }
            }
        }
        StatsTiles::Planar {
            band_tiles,
            tile_masks,
            ..
        } => {
            let sampler = StatsTileSampler {
                ifd,
                tile_xs: tile_xs.as_deref(),
                tile_ys: tile_ys.as_deref(),
                step,
                tile_masks: tile_masks.as_deref(),
            };
            for (b, tiles) in band_tiles.iter().enumerate() {
                let transform = band_transform(b);
                for (ti, tile_opt) in tiles.iter().enumerate() {
                    probe.check()?;
                    if let Some(tile) = tile_opt {
                        sampler.push_band_tile(&mut per_band[b], &tile.bands[0], ti, transform);
                    }
                }
            }
        }
    }

    let mut out = serde_json::Map::new();
    for (b, acc) in per_band.into_iter().enumerate() {
        probe.check()?;
        if !is_selected_band(b) {
            continue;
        }
        let bname = format!("b{}", b + 1);
        let val = finalize_acc_with_optional_gpu(
            acc,
            gpu,
            cogzilla_zonal::hist_dtype_for(ifd.sample_type, unscale),
            &BandStatsFinalize {
                denom_pixels,
                unscale,
                scale: cog.index.band_scale_f64(b),
                offset: cog.index.band_offset_f64(b),
                nodata_override,
                description: &bname,
                opts,
                dtype: Some(band_hist_dtype(
                    ifd.sample_type,
                    unscale,
                    unscale && band_unscale_needs_f64(cog, b),
                )),
            },
        );
        out.insert(bname, val);
    }

    Ok(serde_json::Value::Object(out))
}

#[cfg(test)]
mod tests;
