//! CPU per-band statistics aggregation over decoded COG tiles.

use cogzilla_io::OpenedCog;
use cogzilla_kernel::{BandSource, ResampleMode};
use cogzilla_zonal::{HistDtype, PolygonMask, StatsOptions, TileStrideWindow, TileTransformParams};

use crate::band_stats::{BandStatsAcc, BandStatsFinalize, gpu_band_stats_to_json};

use super::expr::{
    ExprStatsParams, build_stats_separable_coords, compute_expression_statistics_cpu,
    stats_band_blocks,
};
use super::{band_hist_dtype, band_unscale_needs_f64, scale_offset_needs_f64};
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
                        let sc_f64 = cog.index.band_scale_f64(b);
                        let off_f64 = cog.index.band_offset_f64(b);
                        if scale_offset_needs_f64(sc_f64, off_f64) {
                            return None;
                        }
                        (sc_f64, off_f64)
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
                    .with_scale_offset_f64(sc, off);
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
        .map(|b| {
            if unscale && band_unscale_needs_f64(cog, b) {
                BandStatsAcc::Floats64(Vec::with_capacity(capacity_hint))
            } else {
                BandStatsAcc::for_sample_type(ifd.sample_type, capacity_hint)
            }
        })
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
                            scale: cog.index.band_scale_f64(b),
                            offset: cog.index.band_offset_f64(b),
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
                            scale: cog.index.band_scale_f64(b),
                            offset: cog.index.band_offset_f64(b),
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
                            scale: cog.index.band_scale_f64(b),
                            offset: cog.index.band_offset_f64(b),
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
                            scale: cog.index.band_scale_f64(b),
                            offset: cog.index.band_offset_f64(b),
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
                    scale: cog.index.band_scale_f64(b),
                    offset: cog.index.band_offset_f64(b),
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
        let scale = cog.index.band_scale_f64(b) as f32;
        let offset = cog.index.band_offset_f64(b) as f32;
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
            dtype: Some(band_hist_dtype(
                ifd.sample_type,
                unscale,
                unscale && band_unscale_needs_f64(cog, b),
            )),
        });
        out.insert(bname, val);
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
                min: vals.iter().copied().filter(|v| v.is_finite()).fold(f32::INFINITY, f32::min),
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
        extra_samples: Vec<u16>,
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
            extra_samples: extra_samples.clone(),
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
            extra_samples,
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
        let scales_f64 = scales.iter().map(|&v| v as f64).collect();
        let offsets_f64 = offsets.iter().map(|&v| v as f64).collect();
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
        OpenedCog::from_index(id, format!("mem://stats_cpu_{id}.tif"), index)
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

    #[test]
    fn chunky_unmasked_clips_edge_tiles_skips_missing_and_all_nodata() {
        // 6x5 image with 4x4 tiles (2x2 tiles):
        //   (0,0): x_max=4, y_max=4 -> 16 pixels, val = 10
        //   (1,0): x_max=2, y_max=4 -> 8 pixels (right-padded cols ignored!), val = 20 in-bounds, 999 out-of-bounds
        //   (0,1): None (missing sparse tile -> skipped)
        //   (1,1): x_max=2, y_max=1 -> 2 pixels, val = 30 in-bounds, 999 out-of-bounds
        // Band 2 has all_nodata=true on every tile -> 0 valid pixels.
        let cog = make_opened_cog(
            9001,
            6,
            5,
            4,
            4,
            2,
            PlanarConfig::Chunky,
            vec![],
            vec![1.0, 1.0],
            vec![0.0, 0.0],
        );

        let mut t10_b1 = vec![999.0f32; 16];
        for y in 0..4 {
            for x in 0..2 {
                t10_b1[y * 4 + x] = 20.0;
            }
        }
        let mut t11_b1 = vec![999.0f32; 16];
        t11_b1[0] = 30.0;
        t11_b1[1] = 30.0;

        let t00 = Arc::new(DecodedTile {
            bands: vec![
                make_f32_band(4, 4, &[10.0; 16], false),
                make_f32_band(4, 4, &[f32::NAN; 16], true),
            ],
        });
        let t10 = Arc::new(DecodedTile {
            bands: vec![
                make_f32_band(4, 4, &t10_b1, false),
                make_f32_band(4, 4, &[f32::NAN; 16], true),
            ],
        });
        let t11 = Arc::new(DecodedTile {
            bands: vec![
                make_f32_band(4, 4, &t11_b1, false),
                make_f32_band(4, 4, &[f32::NAN; 16], true),
            ],
        });

        let opts = StatsOptions::default();
        let json = compute_statistics_cpu(
            &CpuStatsParams {
                cog: &cog,
                ifd_idx: 0,
                poly_mask: None,
                unscale: false,
                nodata_override: None,
                step: 1,
                sample_dims: None,
                opts: &opts,
                gpu: None,
            },
            StatsTiles::Chunky {
                tiles: vec![Some(t00), Some(t10), None, Some(t11)],
                tile_masks: None,
                mask_total_pixels: 0,
            },
        );

        // b1: 16*10 + 8*20 + 2*30 = 380 over 26 valid pixels (total 6*5 = 30).
        let b1 = &json["b1"];
        assert_eq!(b1["valid_pixels"].as_u64(), Some(26));
        assert_eq!(b1["masked_pixels"].as_u64(), Some(4));
        assert_eq!(b1["min"].as_f64(), Some(10.0));
        assert_eq!(b1["max"].as_f64(), Some(30.0));
        assert!((b1["sum"].as_f64().unwrap() - 380.0).abs() < 1e-5);
        assert!((b1["mean"].as_f64().unwrap() - (380.0 / 26.0)).abs() < 1e-5);

        // b2: all_nodata tiles skipped -> 0 valid pixels.
        assert_eq!(json["b2"]["valid_pixels"].as_u64(), Some(0));
    }

    #[test]
    fn chunky_masked_strided_and_sample_dims_paths() {
        // 8x4 image, 2x1 tiles of 4x4.
        let cog = make_opened_cog(
            9002,
            8,
            4,
            4,
            4,
            1,
            PlanarConfig::Chunky,
            vec![],
            vec![1.0],
            vec![0.0],
        );
        let vals0: Vec<f32> = (1..=16).map(|v| v as f32).collect();
        let vals1: Vec<f32> = (17..=32).map(|v| v as f32).collect();
        let t0 = Arc::new(DecodedTile {
            bands: vec![make_f32_band(4, 4, &vals0, false)],
        });
        let t1 = Arc::new(DecodedTile {
            bands: vec![make_f32_band(4, 4, &vals1, false)],
        });
        let opts = StatsOptions::default();

        // 1. Masked path with poly_mask: only first 4 pixels of tile 0 masked in; tile 1 has None mask.
        let mut mask0 = vec![0u8; 16];
        mask0[0] = 1;
        mask0[1] = 1;
        mask0[2] = 1;
        mask0[3] = 1;
        let poly = dummy_poly_mask();
        let json_masked = compute_statistics_cpu(
            &CpuStatsParams {
                cog: &cog,
                ifd_idx: 0,
                poly_mask: Some(&poly),
                unscale: false,
                nodata_override: None,
                step: 1,
                sample_dims: None,
                opts: &opts,
                gpu: None,
            },
            StatsTiles::Chunky {
                tiles: vec![Some(Arc::clone(&t0)), Some(Arc::clone(&t1))],
                tile_masks: Some(vec![Some(mask0), None]),
                mask_total_pixels: 4,
            },
        );
        assert_eq!(json_masked["b1"]["valid_pixels"].as_u64(), Some(4));
        assert_eq!(json_masked["b1"]["masked_pixels"].as_u64(), Some(0));
        assert_eq!(json_masked["b1"]["min"].as_f64(), Some(1.0));
        assert_eq!(json_masked["b1"]["max"].as_f64(), Some(4.0));

        // 2. Strided path (step = 3) with phase offset on tile 1:
        //    cols sampled: 0, 3 (in tile 0: lx=0,3), 6 (in tile 1: x0=4, lx0=2 -> col 6)
        //    rows sampled: 0, 3 -> 3 * 2 = 6 total pixels.
        let json_strided = compute_statistics_cpu(
            &CpuStatsParams {
                cog: &cog,
                ifd_idx: 0,
                poly_mask: None,
                unscale: false,
                nodata_override: None,
                step: 3,
                sample_dims: None,
                opts: &opts,
                gpu: None,
            },
            StatsTiles::Chunky {
                tiles: vec![Some(Arc::clone(&t0)), Some(Arc::clone(&t1))],
                tile_masks: None,
                mask_total_pixels: 0,
            },
        );
        assert_eq!(json_strided["b1"]["valid_pixels"].as_u64(), Some(6));
        assert_eq!(json_strided["b1"]["masked_pixels"].as_u64(), Some(0));
        // Tile 0 (lx,ly): (0,0)=1, (3,0)=4, (0,3)=13, (3,3)=16; Tile 1: (2,0)=19, (2,3)=31
        // Sum = 1 + 4 + 13 + 16 + 19 + 31 = 84.
        assert!((json_strided["b1"]["sum"].as_f64().unwrap() - 84.0).abs() < 1e-5);

        // 3. sample_dims = Some((2, 1)):
        //    px=0 -> col = floor(0.5 * 8 / 2) = 2 (tile 0, lx=2)
        //    px=1 -> col = floor(1.5 * 8 / 2) = 6 (tile 1, lx=2)
        //    py=0 -> row = floor(0.5 * 4 / 1) = 2 (ly=2)
        //    Tile 0 (2,2)=11, Tile 1 (2,2)=27 -> sum=38, valid_pixels=2.
        let json_sampled = compute_statistics_cpu(
            &CpuStatsParams {
                cog: &cog,
                ifd_idx: 0,
                poly_mask: None,
                unscale: false,
                nodata_override: None,
                step: 1,
                sample_dims: Some((2, 1)),
                opts: &opts,
                gpu: None,
            },
            StatsTiles::Chunky {
                tiles: vec![Some(t0), Some(t1)],
                tile_masks: None,
                mask_total_pixels: 0,
            },
        );
        assert_eq!(json_sampled["b1"]["valid_pixels"].as_u64(), Some(2));
        assert_eq!(json_sampled["b1"]["min"].as_f64(), Some(11.0));
        assert_eq!(json_sampled["b1"]["max"].as_f64(), Some(27.0));
    }

    #[test]
    fn planar_layout_covers_unmasked_masked_strided_and_sample_dims() {
        let cog = make_opened_cog(
            9003,
            4,
            4,
            4,
            4,
            2,
            PlanarConfig::Planar,
            vec![],
            vec![1.0, 1.0],
            vec![0.0, 0.0],
        );
        let b1_tile = Arc::new(DecodedTile {
            bands: vec![make_f32_band(
                4,
                4,
                &(1..=16).map(|v| v as f32).collect::<Vec<_>>(),
                false,
            )],
        });
        let b2_tile = Arc::new(DecodedTile {
            bands: vec![make_f32_band(4, 4, &[100.0; 16], false)],
        });
        let opts = StatsOptions::default();

        // 1. Unmasked planar
        let json_unmasked = compute_statistics_cpu(
            &CpuStatsParams {
                cog: &cog,
                ifd_idx: 0,
                poly_mask: None,
                unscale: false,
                nodata_override: None,
                step: 1,
                sample_dims: None,
                opts: &opts,
                gpu: None,
            },
            StatsTiles::Planar {
                band_tiles: vec![
                    vec![Some(Arc::clone(&b1_tile))],
                    vec![Some(Arc::clone(&b2_tile))],
                ],
                tile_masks: None,
                mask_total_pixels: 0,
            },
        );
        assert_eq!(json_unmasked["b1"]["valid_pixels"].as_u64(), Some(16));
        assert_eq!(json_unmasked["b1"]["min"].as_f64(), Some(1.0));
        assert_eq!(json_unmasked["b1"]["max"].as_f64(), Some(16.0));
        assert_eq!(json_unmasked["b2"]["mean"].as_f64(), Some(100.0));

        // 2. Masked planar
        let mut mask = vec![0u8; 16];
        mask[0] = 1;
        mask[15] = 1;
        let poly = dummy_poly_mask();
        let json_masked = compute_statistics_cpu(
            &CpuStatsParams {
                cog: &cog,
                ifd_idx: 0,
                poly_mask: Some(&poly),
                unscale: false,
                nodata_override: None,
                step: 1,
                sample_dims: None,
                opts: &opts,
                gpu: None,
            },
            StatsTiles::Planar {
                band_tiles: vec![
                    vec![Some(Arc::clone(&b1_tile))],
                    vec![Some(Arc::clone(&b2_tile))],
                ],
                tile_masks: Some(vec![Some(mask.clone())]),
                mask_total_pixels: 2,
            },
        );
        assert_eq!(json_masked["b1"]["valid_pixels"].as_u64(), Some(2));
        assert_eq!(json_masked["b1"]["min"].as_f64(), Some(1.0));
        assert_eq!(json_masked["b1"]["max"].as_f64(), Some(16.0));

        // 3. Strided masked planar (step = 2 -> only (0,0) of mask[0], mask[15] is at (3,3) off-stride)
        let json_strided_masked = compute_statistics_cpu(
            &CpuStatsParams {
                cog: &cog,
                ifd_idx: 0,
                poly_mask: Some(&poly),
                unscale: false,
                nodata_override: None,
                step: 2,
                sample_dims: None,
                opts: &opts,
                gpu: None,
            },
            StatsTiles::Planar {
                band_tiles: vec![
                    vec![Some(Arc::clone(&b1_tile))],
                    vec![Some(Arc::clone(&b2_tile))],
                ],
                tile_masks: Some(vec![Some(mask)]),
                mask_total_pixels: 1,
            },
        );
        assert_eq!(json_strided_masked["b1"]["valid_pixels"].as_u64(), Some(1));
        assert_eq!(json_strided_masked["b1"]["min"].as_f64(), Some(1.0));
        assert_eq!(json_strided_masked["b1"]["max"].as_f64(), Some(1.0));

        // 4. sample_dims planar (1x1 -> center pixel (2,2) = 11)
        let json_sampled = compute_statistics_cpu(
            &CpuStatsParams {
                cog: &cog,
                ifd_idx: 0,
                poly_mask: None,
                unscale: false,
                nodata_override: None,
                step: 1,
                sample_dims: Some((1, 1)),
                opts: &opts,
                gpu: None,
            },
            StatsTiles::Planar {
                band_tiles: vec![vec![Some(b1_tile)], vec![Some(b2_tile)]],
                tile_masks: None,
                mask_total_pixels: 0,
            },
        );
        assert_eq!(json_sampled["b1"]["valid_pixels"].as_u64(), Some(1));
        assert_eq!(json_sampled["b1"]["min"].as_f64(), Some(11.0));
        assert_eq!(json_sampled["b2"]["min"].as_f64(), Some(100.0));
    }

    #[test]
    fn alpha_exclusion_bidx_unscale_nodata_override_and_expressions() {
        // 4-band RGBA COG with scale=2.0, offset=10.0 on b1 and unassociated alpha on b4.
        let cog = make_opened_cog(
            9004,
            2,
            2,
            2,
            2,
            4,
            PlanarConfig::Chunky,
            vec![2],
            vec![2.0, 1.0, 1.0, 1.0],
            vec![10.0, 0.0, 0.0, 0.0],
        );
        let tile = Arc::new(DecodedTile {
            bands: vec![
                make_f32_band(2, 2, &[1.0, 2.0, 3.0, 4.0], false),
                make_f32_band(2, 2, &[10.0, 20.0, 30.0, 40.0], false),
                make_f32_band(2, 2, &[5.0, 5.0, 5.0, 5.0], false),
                make_f32_band(2, 2, &[255.0, 255.0, 255.0, 255.0], false),
            ],
        });

        // 1. Default bidx skips alpha (b4); unscale=true scales b1 -> [12, 14, 16, 18]; nodata_override=2.0 masks raw 2.0.
        let opts_default = StatsOptions::default();
        let json_default = compute_statistics_cpu(
            &CpuStatsParams {
                cog: &cog,
                ifd_idx: 0,
                poly_mask: None,
                unscale: true,
                nodata_override: Some(2.0),
                step: 1,
                sample_dims: None,
                opts: &opts_default,
                gpu: None,
            },
            StatsTiles::Chunky {
                tiles: vec![Some(Arc::clone(&tile))],
                tile_masks: None,
                mask_total_pixels: 0,
            },
        );
        let obj = json_default.as_object().unwrap();
        assert!(obj.contains_key("b1"));
        assert!(obj.contains_key("b2"));
        assert!(obj.contains_key("b3"));
        assert!(!obj.contains_key("b4"), "alpha band should be excluded by default");
        assert_eq!(obj["b1"]["valid_pixels"].as_u64(), Some(3));
        assert_eq!(obj["b1"]["min"].as_f64(), Some(12.0));
        assert_eq!(obj["b1"]["max"].as_f64(), Some(18.0));

        // 2. Explicit bidx=[2, 4] returns only b2 and b4 (alpha included when explicitly requested).
        let opts_bidx = StatsOptions {
            bidx: Some(vec![2, 4]),
            ..StatsOptions::default()
        };
        let json_bidx = compute_statistics_cpu(
            &CpuStatsParams {
                cog: &cog,
                ifd_idx: 0,
                poly_mask: None,
                unscale: false,
                nodata_override: None,
                step: 1,
                sample_dims: None,
                opts: &opts_bidx,
                gpu: None,
            },
            StatsTiles::Chunky {
                tiles: vec![Some(Arc::clone(&tile))],
                tile_masks: None,
                mask_total_pixels: 0,
            },
        );
        let obj_bidx = json_bidx.as_object().unwrap();
        assert_eq!(obj_bidx.len(), 2);
        assert!(obj_bidx.contains_key("b2"));
        assert!(obj_bidx.contains_key("b4"));

        // 3. Expression delegation: b1 + b2 -> [11, 22, 33, 44].
        let prog = ExprProgram::compile("b1 + b2").expect("compile expr");
        let opts_expr = StatsOptions {
            expressions: Some(vec![("b1 + b2".to_string(), prog)]),
            ..StatsOptions::default()
        };
        let json_expr = compute_statistics_cpu(
            &CpuStatsParams {
                cog: &cog,
                ifd_idx: 0,
                poly_mask: None,
                unscale: false,
                nodata_override: None,
                step: 1,
                sample_dims: None,
                opts: &opts_expr,
                gpu: None,
            },
            StatsTiles::Chunky {
                tiles: vec![Some(tile)],
                tile_masks: None,
                mask_total_pixels: 0,
            },
        );
        let expr_obj = &json_expr["b1"];
        assert_eq!(expr_obj["valid_pixels"].as_u64(), Some(4));
        assert_eq!(expr_obj["min"].as_f64(), Some(11.0));
        assert_eq!(expr_obj["max"].as_f64(), Some(44.0));
        assert!((expr_obj["mean"].as_f64().unwrap() - 27.5).abs() < 1e-5);
    }

    #[test]
    fn unscale_high_precision_f64_scale_offset_preserves_exact_f64_with_or_without_gpu() {
        // Band 1: high-precision scale + offset that both lose precision in f32.
        // Band 2: cancellation case (2^24 * (1 + 2^-24) - 2^24 == 1.0 in f64, 0.0 in f32).
        let scale1 = 1.0000001_f64;
        let offset1 = 100_000_000.25_f64;
        let scale2 = 1.0_f64 + 1.0_f64 / 16_777_216.0_f64;
        let offset2 = -16_777_216.0_f64;
        assert!(scale_offset_needs_f64(scale1, offset1));
        assert!(scale_offset_needs_f64(scale2, offset2));
        assert_eq!(scale2 as f32, 1.0_f32);

        let mut cog = make_opened_cog(
            9005,
            256,
            256,
            256,
            256,
            2,
            PlanarConfig::Chunky,
            vec![],
            vec![scale1 as f32, scale2 as f32],
            vec![offset1 as f32, offset2 as f32],
        );
        Arc::make_mut(&mut cog.index).scales_f64 = vec![scale1, scale2];
        Arc::make_mut(&mut cog.index).offsets_f64 = vec![offset1, offset2];

        let n_px = 256 * 256;
        let raw1 = 1000.0_f32;
        let raw2 = 16_777_216.0_f32;
        let expected1 = f64::from(raw1) * scale1 + offset1;
        let expected2 = f64::from(raw2) * scale2 + offset2;
        assert_eq!(expected2, 1.0_f64);

        let tile = Arc::new(DecodedTile {
            bands: vec![
                make_f32_band(256, 256, &vec![raw1; n_px], false),
                make_f32_band(256, 256, &vec![raw2; n_px], false),
            ],
        });
        let opts = StatsOptions::default();
        let expr_opts = StatsOptions {
            expressions: Some(vec![("b2".to_string(), ExprProgram::compile("b2").unwrap())]),
            ..StatsOptions::default()
        };
        let run = |opts: &StatsOptions, gpu| {
            compute_statistics_cpu(
                &CpuStatsParams {
                    cog: &cog,
                    ifd_idx: 0,
                    poly_mask: None,
                    unscale: true,
                    nodata_override: None,
                    step: 1,
                    sample_dims: None,
                    opts,
                    gpu,
                },
                StatsTiles::Chunky {
                    tiles: vec![Some(Arc::clone(&tile))],
                    tile_masks: None,
                    mask_total_pixels: 0,
                },
            )
        };

        // Exact zonal statistics unscale with the same full-precision coefficients.
        assert_eq!(crate::zonal_native::scale_offset_f64(&cog, 1, true), Some((scale2, offset2)));

        // Check CPU-only path and (when available) with a live GPU backend attached.
        let mut gpu_opt = crate::gpu::GpuBackend::try_init(16 * 1024 * 1024);
        // 256x256 is below the GPU's size threshold: force dispatch so the GPU path really runs.
        if let Some(g) = gpu_opt.as_mut().and_then(Arc::get_mut) {
            g.set_policy_always();
        }
        let backends: [Option<&crate::gpu::GpuBackend>; 2] = [None, gpu_opt.as_deref()];
        for gpu in backends {
            // Expression statistics take the f64 unscale too (the GPU's is f32).
            let expr = &run(&expr_opts, gpu)["b1"];
            assert_eq!(expr["min"].as_f64(), Some(1.0));
            assert_eq!(expr["max"].as_f64(), Some(1.0));

            let json = run(&opts, gpu);

            let b1 = &json["b1"];
            assert_eq!(b1["valid_pixels"].as_u64(), Some(n_px as u64));
            assert!(
                (b1["min"].as_f64().unwrap() - expected1).abs() < 1e-9,
                "b1 min mismatch: got {:?}, expected {expected1}",
                b1["min"]
            );
            assert!(
                (b1["max"].as_f64().unwrap() - expected1).abs() < 1e-9,
                "b1 max mismatch: got {:?}, expected {expected1}",
                b1["max"]
            );
            assert!(
                (b1["mean"].as_f64().unwrap() - expected1).abs() < 1e-3,
                "b1 mean mismatch: got {:?}, expected {expected1}",
                b1["mean"]
            );

            let b2 = &json["b2"];
            assert_eq!(b2["valid_pixels"].as_u64(), Some(n_px as u64));
            assert_eq!(b2["min"].as_f64(), Some(1.0));
            assert_eq!(b2["max"].as_f64(), Some(1.0));
            assert_eq!(b2["mean"].as_f64(), Some(1.0));
            assert_eq!(b2["sum"].as_f64(), Some(n_px as f64));
        }
    }
}
