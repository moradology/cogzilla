//! Sized tile rendering implementation across all `RenderStyle` modes.

use std::sync::atomic::Ordering;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{
    BandSource, ResampleMode, RgbStyle, SingleBandStyle, empty_tile_bytes, render_bandmath,
    render_complex_coherence_tile, render_complex_tile, render_dem_algorithm, render_expr_vm,
    render_lupton_rgb, render_rgb_bands, render_sar_rgb, render_single_band, render_speckle_tile,
    render_terrain_tile,
};
use cogzilla_proj::{CoordPlan, tile_bounds_3857};
use cogzilla_tiff::PlanarConfig;

use crate::block_store::CogBlockStore;
use crate::error::TilerError;
use crate::plan::{RenderPath, RenderStyle};

use super::context::band_scale_offset;
use super::{TileDispatch, TilerContext, run_cpu_render, tile_fetch_range_for_plan};

impl<S: CogBlockStore> TilerContext<S> {
    pub(super) async fn render_tile_sized_with_ortho<const N: usize>(
        &self,
        cog: &OpenedCog,
        req: TileDispatch<'_>,
        ortho: &crate::ortho::OrthoOptions,
    ) -> Result<(Bytes, RenderPath), TilerError> {
        let rpc_active = crate::ortho::resolve_cog_rpc(cog, ortho)?.is_some();
        let (ifd_idx, plan) = if rpc_active {
            let Some((_crs, ifd_idx, plan)) =
                self.build_tile_plan_with_ortho::<N>(cog, req.tile, ortho).await?
            else {
                self.stats.empty_short_circuits.fetch_add(1, Ordering::Relaxed);
                return Ok((empty_tile_bytes(N as u32, req.format, req.style.output_bands()), RenderPath::FusedCpu));
            };
            (ifd_idx, plan)
        } else {
            let crs = self.get_or_build_crs_arc(cog)?;
            let (target_rx, target_ry) = crs.target_resolution_for_tile(req.tile, N as u32);
            let ifd_idx = cog.index.select_ifd(target_rx, target_ry);
            let ifd = &cog.index.ifds[ifd_idx];

            // Zero-decode pass-through for WebMercator-aligned JPEG/WebP COGs:
            // when the requested XYZ tile matches an internal IFD tile 1:1 with identity RGB
            // styling and matching compression, stream raw compressed bytes straight through
            // without decoding, resampling, or re-encoding.
            if let Some(bytes) = self
                .try_zero_decode_passthrough::<N>(cog, &crs, ifd_idx, ifd, req)
                .await?
            {
                return Ok((bytes, RenderPath::Passthrough));
            }

            let Some(plan) = CoordPlan::<N>::build(
                &crs,
                &ifd.crs_to_pixel,
                ifd.gcp_poly.as_deref(),
                ifd.width,
                ifd.height,
                req.tile,
            ) else {
                self.stats.empty_short_circuits.fetch_add(1, Ordering::Relaxed);
                return Ok((empty_tile_bytes(N as u32, req.format, req.style.output_bands()), RenderPath::FusedCpu));
            };
            (ifd_idx, plan)
        };
        let ifd = &cog.index.ifds[ifd_idx];

        let (bx0, _, bx1, _) = tile_bounds_3857(req.tile);
        let tile_pixel_size_m = (bx1 - bx0) / N as f64;
        let (tx0, tx1, ty0, ty1) = tile_fetch_range_for_plan(
            &plan,
            req.resample,
            req.style.halo_out_px_for_pixel_size(tile_pixel_size_m),
            ifd,
        );
        let grid_w = tx1 - tx0 + 1;
        let grid_h = ty1 - ty0 + 1;
        let grid_len = (grid_w * grid_h) as usize;

        match req.style {
            RenderStyle::SingleBand {
                band_1based,
                rescale,
                colormap,
            } => {
                let band0 = band_1based.saturating_sub(1);
                if band0 >= ifd.samples_per_pixel {
                    return Err(TilerError::BadRequest(format!(
                        "band {} out of range (dataset has {} bands)",
                        band_1based, ifd.samples_per_pixel
                    )));
                }
                let mut indices = Vec::with_capacity(grid_len);
                for ty in ty0..=ty1 {
                    for tx in tx0..=tx1 {
                        let idx = ifd.tile_index(tx, ty, band0) as u32;
                        indices.push(Some(idx));
                    }
                }
                let tiles = self.get_blocks(cog, ifd_idx, &indices).await?;
                let band_in_decoded = match ifd.planar_config {
                    PlanarConfig::Chunky => band0 as usize,
                    PlanarConfig::Planar => 0,
                };
                let block_refs: Vec<Option<&cogzilla_codec::DecodedBand>> = tiles
                    .iter()
                    .map(|opt| opt.as_ref().and_then(|t| t.bands.get(band_in_decoded)))
                    .collect();

                let apply_unscale = req.unscale && req.style.needs_source_unscale(req.format);
                let (sc, off) = if apply_unscale {
                    (
                        cog.index.scales.get(band0 as usize).copied().unwrap_or(1.0),
                        cog.index.offsets.get(band0 as usize).copied().unwrap_or(0.0),
                    )
                } else {
                    (1.0, 0.0)
                };
                let src = BandSource::new(
                    ifd.width,
                    ifd.height,
                    ifd.tile_width,
                    ifd.tile_height,
                    tx0,
                    ty0,
                    grid_w,
                    grid_h,
                    &block_refs,
                )
                .with_scale_offset(sc, off);
                if src.all_nodata() {
                    self.stats.empty_short_circuits.fetch_add(1, Ordering::Relaxed);
                }
                let style = SingleBandStyle {
                    rescale_min: rescale.0,
                    rescale_max: rescale.1,
                    colormap: *colormap,
                    resample: req.resample,
                    format: req.format,
                };
                if let Some(gpu) = &self.gpu
                    && let Some(bytes) = gpu
                        .try_render_single_band::<N>(
                            cog.id, ifd_idx, band0, tx0, ty0, &plan, &src, &style,
                        )
                        .await
                    {
                        self.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                        return Ok((bytes, RenderPath::Gpu));
                    }
                Ok((run_cpu_render(N, style.resample, || {
                    render_single_band::<N>(&plan, &src, &style)
                }).await, RenderPath::FusedCpu))
            }
            RenderStyle::Terrain {
                band_1based,
                algorithm,
                math,
            } => {
                let band0 = band_1based.saturating_sub(1);
                let mut math_read = match math {
                    Some(prog) => Some(
                        Box::pin(self.read_terrain_blocks(
                            cog,
                            ifd_idx,
                            (tx0, tx1, ty0, ty1),
                            *band_1based,
                            Some(prog),
                            req.unscale,
                            self.gpu.is_some(),
                        ))
                        .await?,
                    ),
                    None => None,
                };
                if let Some(prog) = math
                    && let Some(read) = math_read.as_mut()
                {
                    if let Some(gpu) = self.gpu.as_ref() {
                        let ref_vecs: Vec<_> =
                            prog.used_bands.iter().map(|&b| read.band(b)).collect();
                        let srcs: Vec<BandSource<'_>> = prog
                            .used_bands
                            .iter()
                            .zip(&ref_vecs)
                            .map(|(&b, refs)| {
                                let (sc, off) = if req.unscale {
                                    band_scale_offset(cog, b)
                                } else {
                                    (1.0, 0.0)
                                };
                                BandSource::new(
                                    ifd.width, ifd.height, ifd.tile_width, ifd.tile_height,
                                    tx0, ty0, grid_w, grid_h, refs,
                                )
                                .with_scale_offset(sc, off)
                            })
                            .collect();
                        let cache_key = crate::gpu::GpuBackend::multiband_key(
                            cog.id,
                            ifd_idx,
                            &prog.used_bands,
                            &srcs,
                        );
                        if let Some(bytes) = gpu
                            .try_render_terrain_from_expr::<N>(
                                cache_key,
                                &plan,
                                &srcs,
                                prog,
                                *algorithm,
                                req.resample,
                                req.format,
                            )
                            .await
                        {
                            self.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                            return Ok((bytes, RenderPath::Gpu));
                        }
                    }
                    read.compute_math(cog, prog, req.unscale);
                }
                let tiles;
                let (block_refs, (sc, off)) = if let Some(read) = &math_read {
                    (read.refs(*band_1based), (1.0, 0.0))
                } else {
                    if band0 >= ifd.samples_per_pixel {
                        return Err(TilerError::BadRequest(format!(
                            "band {} out of range (dataset has {} bands)",
                            band_1based, ifd.samples_per_pixel
                        )));
                    }
                    let mut indices = Vec::with_capacity((grid_w * grid_h) as usize);
                    for ty in ty0..=ty1 {
                        for tx in tx0..=tx1 {
                            let idx = ifd.tile_index(tx, ty, band0) as u32;
                            indices.push(Some(idx));
                        }
                    }
                    tiles = self.get_blocks(cog, ifd_idx, &indices).await?;
                    let band_in_decoded = match ifd.planar_config {
                        PlanarConfig::Chunky => band0 as usize,
                        PlanarConfig::Planar => 0,
                    };
                    let block_refs: Vec<Option<&cogzilla_codec::DecodedBand>> = tiles
                        .iter()
                        .map(|opt| opt.as_ref().and_then(|t| t.bands.get(band_in_decoded)))
                        .collect();
                    let so = if req.unscale {
                        (
                            cog.index.scales.get(band0 as usize).copied().unwrap_or(1.0),
                            cog.index.offsets.get(band0 as usize).copied().unwrap_or(0.0),
                        )
                    } else {
                        (1.0, 0.0)
                    };
                    (block_refs, so)
                };
                let src = BandSource::new(
                    ifd.width,
                    ifd.height,
                    ifd.tile_width,
                    ifd.tile_height,
                    tx0,
                    ty0,
                    grid_w,
                    grid_h,
                    &block_refs,
                )
                .with_scale_offset(sc, off);
                if src.all_nodata() {
                    self.stats.empty_short_circuits.fetch_add(1, Ordering::Relaxed);
                }
                if math.is_none()
                    && let Some(gpu) = self.gpu.as_ref()
                    && let Some(bytes) = gpu
                        .try_render_terrain::<N>(
                            Some((cog.id, ifd_idx, band0)),
                            tx0,
                            ty0,
                            &plan,
                            &src,
                            *algorithm,
                            req.resample,
                            req.format,
                        )
                        .await
                    {
                        self.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                        return Ok((bytes, RenderPath::Gpu));
                    }
                Ok((run_cpu_render(N, req.resample, || {
                    render_terrain_tile::<N>(&plan, &src, *algorithm, req.resample, req.format)
                }).await, RenderPath::FusedCpu))
            }
            RenderStyle::Dem {
                band_1based,
                algorithm,
                rescale,
                colormap,
                math,
            } => {
                let band0 = band_1based.saturating_sub(1);
                let pixel_size_m = tile_pixel_size_m as f32;
                let resolved_algorithm = algorithm.resolve_for_pixel_size(tile_pixel_size_m);
                let style = SingleBandStyle {
                    rescale_min: rescale.0,
                    rescale_max: rescale.1,
                    colormap: *colormap,
                    resample: req.resample,
                    format: req.format,
                };
                let mut math_read = match math {
                    Some(prog) => Some(
                        Box::pin(self.read_terrain_blocks(
                            cog,
                            ifd_idx,
                            (tx0, tx1, ty0, ty1),
                            *band_1based,
                            Some(prog),
                            req.unscale,
                            self.gpu.is_some(),
                        ))
                        .await?,
                    ),
                    None => None,
                };
                if let Some(prog) = math
                    && let Some(read) = math_read.as_mut()
                {
                    if let Some(gpu) = self.gpu.as_ref() {
                        let ref_vecs: Vec<_> =
                            prog.used_bands.iter().map(|&b| read.band(b)).collect();
                        let srcs: Vec<BandSource<'_>> = prog
                            .used_bands
                            .iter()
                            .zip(&ref_vecs)
                            .map(|(&b, refs)| {
                                let (sc, off) = if req.unscale {
                                    band_scale_offset(cog, b)
                                } else {
                                    (1.0, 0.0)
                                };
                                BandSource::new(
                                    ifd.width, ifd.height, ifd.tile_width, ifd.tile_height,
                                    tx0, ty0, grid_w, grid_h, refs,
                                )
                                .with_scale_offset(sc, off)
                            })
                            .collect();
                        let cache_key = crate::gpu::GpuBackend::multiband_key(
                            cog.id,
                            ifd_idx,
                            &prog.used_bands,
                            &srcs,
                        );
                        if let Some(bytes) = gpu
                            .try_render_dem_from_expr::<N>(
                                cache_key,
                                &plan,
                                &srcs,
                                prog,
                                resolved_algorithm,
                                pixel_size_m,
                                &style,
                            )
                            .await
                        {
                            self.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                            return Ok((bytes, RenderPath::Gpu));
                        }
                    }
                    read.compute_math(cog, prog, req.unscale);
                }
                let tiles;
                let (block_refs, (sc, off)) = if let Some(read) = &math_read {
                    (read.refs(*band_1based), (1.0, 0.0))
                } else {
                    if band0 >= ifd.samples_per_pixel {
                        return Err(TilerError::BadRequest(format!(
                            "band {} out of range (dataset has {} bands)",
                            band_1based, ifd.samples_per_pixel
                        )));
                    }
                    let mut indices = Vec::with_capacity((grid_w * grid_h) as usize);
                    for ty in ty0..=ty1 {
                        for tx in tx0..=tx1 {
                            let idx = ifd.tile_index(tx, ty, band0) as u32;
                            indices.push(Some(idx));
                        }
                    }
                    tiles = self.get_blocks(cog, ifd_idx, &indices).await?;
                    let band_in_decoded = match ifd.planar_config {
                        PlanarConfig::Chunky => band0 as usize,
                        PlanarConfig::Planar => 0,
                    };
                    let block_refs: Vec<Option<&cogzilla_codec::DecodedBand>> = tiles
                        .iter()
                        .map(|opt| opt.as_ref().and_then(|t| t.bands.get(band_in_decoded)))
                        .collect();
                    let so = if req.unscale {
                        (
                            cog.index.scales.get(band0 as usize).copied().unwrap_or(1.0),
                            cog.index.offsets.get(band0 as usize).copied().unwrap_or(0.0),
                        )
                    } else {
                        (1.0, 0.0)
                    };
                    (block_refs, so)
                };
                let src = BandSource::new(
                    ifd.width,
                    ifd.height,
                    ifd.tile_width,
                    ifd.tile_height,
                    tx0,
                    ty0,
                    grid_w,
                    grid_h,
                    &block_refs,
                )
                .with_scale_offset(sc, off);
                if src.all_nodata() {
                    self.stats.empty_short_circuits.fetch_add(1, Ordering::Relaxed);
                }
                let resolved_algorithm = algorithm.resolve_for_pixel_size(tile_pixel_size_m);
                let pixel_size_m = if resolved_algorithm.uses_ground_meters() {
                    cogzilla_proj::tile_ground_dxy_3857(req.tile, N as u32).0 as f32
                } else {
                    tile_pixel_size_m as f32
                };
                let style = SingleBandStyle {
                    rescale_min: rescale.0,
                    rescale_max: rescale.1,
                    colormap: *colormap,
                    resample: req.resample,
                    format: req.format,
                };
                if math.is_none()
                    && let Some(gpu) = self.gpu.as_ref()
                    && let Some(bytes) = gpu
                        .try_render_dem::<N>(
                            Some((cog.id, ifd_idx, band0)),
                            tx0,
                            ty0,
                            &plan,
                            &src,
                            resolved_algorithm,
                            pixel_size_m,
                            &style,
                        )
                        .await
                    {
                        self.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                        return Ok((bytes, RenderPath::Gpu));
                    }
                Ok((run_cpu_render(N, style.resample, || {
                    render_dem_algorithm::<N>(&plan, &src, resolved_algorithm, pixel_size_m, &style)
                }).await, RenderPath::FusedCpu))
            }
            RenderStyle::Spectral {
                expr,
                bands_1based,
                rescale,
                colormap,
            } => {
                let nb = expr.required_bands();
                let active_1based = &bands_1based[..nb];
                let b0: Vec<u16> = active_1based.iter().map(|b| b.saturating_sub(1)).collect();
                for &b in &b0 {
                    if b >= ifd.samples_per_pixel {
                        return Err(TilerError::BadRequest(format!(
                            "band {} out of range (dataset has {} bands)",
                            b + 1,
                            ifd.samples_per_pixel
                        )));
                    }
                }
                let style = SingleBandStyle {
                    rescale_min: rescale.0,
                    rescale_max: rescale.1,
                    colormap: *colormap,
                    resample: req.resample,
                    format: req.format,
                };
                let so = |b: u16| -> (f32, f32) {
                    if req.unscale {
                        (
                            cog.index.scales.get(b as usize).copied().unwrap_or(1.0),
                            cog.index.offsets.get(b as usize).copied().unwrap_or(0.0),
                        )
                    } else {
                        (1.0, 0.0)
                    }
                };
                match ifd.planar_config {
                    PlanarConfig::Chunky => {
                        let mut indices = Vec::with_capacity(grid_len);
                        for ty in ty0..=ty1 {
                            for tx in tx0..=tx1 {
                                indices.push(Some(ifd.tile_index(tx, ty, 0) as u32));
                            }
                        }
                        let tiles = self.get_blocks(cog, ifd_idx, &indices).await?;
                        let refs: Vec<Vec<Option<&cogzilla_codec::DecodedBand>>> = b0
                            .iter()
                            .map(|&band| tiles.iter().map(|o| o.as_ref().and_then(|t| t.bands.get(band as usize))).collect())
                            .collect();
                        let srcs: Vec<BandSource<'_>> = b0
                            .iter()
                            .zip(&refs)
                            .map(|(&band, r)| {
                                let (sc, off) = so(band);
                                BandSource::new(
                                    ifd.width, ifd.height, ifd.tile_width, ifd.tile_height, tx0, ty0,
                                    grid_w, grid_h, r,
                                )
                                .with_scale_offset(sc, off)
                            })
                            .collect();
                        if let Some(gpu) = &self.gpu
                            && let Some(bytes) = gpu
                                .try_render_spectral::<N>(
                                    cog.id,
                                    ifd_idx,
                                    active_1based,
                                    &plan,
                                    &srcs,
                                    *expr,
                                    &style,
                                )
                                .await
                            {
                                self.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                                return Ok((bytes, RenderPath::Gpu));
                            }
                        Ok((run_cpu_render(N, style.resample, || {
                            render_bandmath::<N>(&plan, &srcs, *expr, &style)
                        })
                        .await, RenderPath::FusedCpu))
                    }
                    PlanarConfig::Planar => {
                        let mut indices = Vec::with_capacity(grid_len * nb);
                        for &band in &b0 {
                            for ty in ty0..=ty1 {
                                for tx in tx0..=tx1 {
                                    indices.push(Some(ifd.tile_index(tx, ty, band) as u32));
                                }
                            }
                        }
                        let tiles = self.get_blocks(cog, ifd_idx, &indices).await?;
                        let refs: Vec<Vec<Option<&cogzilla_codec::DecodedBand>>> = (0..nb)
                            .map(|slot| {
                                tiles[slot * grid_len..(slot + 1) * grid_len]
                                    .iter()
                                    .map(|o| o.as_ref().and_then(|t| t.bands.first()))
                                    .collect()
                            })
                            .collect();
                        let srcs: Vec<BandSource<'_>> = b0
                            .iter()
                            .zip(&refs)
                            .map(|(&band, r)| {
                                let (sc, off) = so(band);
                                BandSource::new(
                                    ifd.width, ifd.height, ifd.tile_width, ifd.tile_height, tx0, ty0,
                                    grid_w, grid_h, r,
                                )
                                .with_scale_offset(sc, off)
                            })
                            .collect();
                        if let Some(gpu) = &self.gpu
                            && let Some(bytes) = gpu
                                .try_render_spectral::<N>(
                                    cog.id,
                                    ifd_idx,
                                    active_1based,
                                    &plan,
                                    &srcs,
                                    *expr,
                                    &style,
                                )
                                .await
                            {
                                self.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                                return Ok((bytes, RenderPath::Gpu));
                            }
                        Ok((run_cpu_render(N, style.resample, || {
                            render_bandmath::<N>(&plan, &srcs, *expr, &style)
                        })
                        .await, RenderPath::FusedCpu))
                    }
                }
            }
            RenderStyle::LuptonRgb {
                bands_1based,
                params,
            } => {
                let b0 = [
                    bands_1based[0].saturating_sub(1),
                    bands_1based[1].saturating_sub(1),
                    bands_1based[2].saturating_sub(1),
                ];
                for &b in &b0 {
                    if b >= ifd.samples_per_pixel {
                        return Err(TilerError::BadRequest(format!(
                            "band {} out of range (dataset has {} bands)",
                            b + 1,
                            ifd.samples_per_pixel
                        )));
                    }
                }
                let so = |b: u16| -> (f32, f32) {
                    if req.unscale {
                        (
                            cog.index.scales.get(b as usize).copied().unwrap_or(1.0),
                            cog.index.offsets.get(b as usize).copied().unwrap_or(0.0),
                        )
                    } else {
                        (1.0, 0.0)
                    }
                };
                match ifd.planar_config {
                    PlanarConfig::Chunky => {
                        let mut indices = Vec::with_capacity(grid_len);
                        for ty in ty0..=ty1 {
                            for tx in tx0..=tx1 {
                                indices.push(Some(ifd.tile_index(tx, ty, 0) as u32));
                            }
                        }
                        let tiles = self.get_blocks(cog, ifd_idx, &indices).await?;
                        let r_refs: Vec<_> = tiles.iter().map(|o| o.as_ref().and_then(|t| t.bands.get(b0[0] as usize))).collect();
                        let g_refs: Vec<_> = tiles.iter().map(|o| o.as_ref().and_then(|t| t.bands.get(b0[1] as usize))).collect();
                        let b_refs: Vec<_> = tiles.iter().map(|o| o.as_ref().and_then(|t| t.bands.get(b0[2] as usize))).collect();
                        let (s0, o0) = so(b0[0]);
                        let (s1, o1) = so(b0[1]);
                        let (s2, o2) = so(b0[2]);
                        let srcs = [
                            BandSource::new(ifd.width, ifd.height, ifd.tile_width, ifd.tile_height, tx0, ty0, grid_w, grid_h, &r_refs).with_scale_offset(s0, o0),
                            BandSource::new(ifd.width, ifd.height, ifd.tile_width, ifd.tile_height, tx0, ty0, grid_w, grid_h, &g_refs).with_scale_offset(s1, o1),
                            BandSource::new(ifd.width, ifd.height, ifd.tile_width, ifd.tile_height, tx0, ty0, grid_w, grid_h, &b_refs).with_scale_offset(s2, o2),
                        ];
                        if let Some(gpu) = &self.gpu
                            && let Some(bytes) = gpu
                                .try_render_lupton_rgb::<N>(
                                    cog.id,
                                    ifd_idx,
                                    *bands_1based,
                                    &plan,
                                    &srcs,
                                    params,
                                    req.resample,
                                    req.format,
                                )
                                .await
                        {
                            self.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                            return Ok((bytes, RenderPath::Gpu));
                        }
                        Ok((run_cpu_render(N, req.resample, || {
                            render_lupton_rgb::<N>(&plan, &srcs, params, req.resample, req.format)
                        })
                        .await, RenderPath::FusedCpu))
                    }
                    PlanarConfig::Planar => {
                        let mut indices = Vec::with_capacity(grid_len * 3);
                        for &band in &b0 {
                            for ty in ty0..=ty1 {
                                for tx in tx0..=tx1 {
                                    indices.push(Some(ifd.tile_index(tx, ty, band) as u32));
                                }
                            }
                        }
                        let tiles = self.get_blocks(cog, ifd_idx, &indices).await?;
                        let r_refs: Vec<_> = tiles[0..grid_len].iter().map(|o| o.as_ref().and_then(|t| t.bands.first())).collect();
                        let g_refs: Vec<_> = tiles[grid_len..2 * grid_len].iter().map(|o| o.as_ref().and_then(|t| t.bands.first())).collect();
                        let b_refs: Vec<_> = tiles[2 * grid_len..3 * grid_len].iter().map(|o| o.as_ref().and_then(|t| t.bands.first())).collect();
                        let (s0, o0) = so(b0[0]);
                        let (s1, o1) = so(b0[1]);
                        let (s2, o2) = so(b0[2]);
                        let srcs = [
                            BandSource::new(ifd.width, ifd.height, ifd.tile_width, ifd.tile_height, tx0, ty0, grid_w, grid_h, &r_refs).with_scale_offset(s0, o0),
                            BandSource::new(ifd.width, ifd.height, ifd.tile_width, ifd.tile_height, tx0, ty0, grid_w, grid_h, &g_refs).with_scale_offset(s1, o1),
                            BandSource::new(ifd.width, ifd.height, ifd.tile_width, ifd.tile_height, tx0, ty0, grid_w, grid_h, &b_refs).with_scale_offset(s2, o2),
                        ];
                        if let Some(gpu) = &self.gpu
                            && let Some(bytes) = gpu
                                .try_render_lupton_rgb::<N>(
                                    cog.id,
                                    ifd_idx,
                                    *bands_1based,
                                    &plan,
                                    &srcs,
                                    params,
                                    req.resample,
                                    req.format,
                                )
                                .await
                        {
                            self.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                            return Ok((bytes, RenderPath::Gpu));
                        }
                        Ok((run_cpu_render(N, req.resample, || {
                            render_lupton_rgb::<N>(&plan, &srcs, params, req.resample, req.format)
                        })
                        .await, RenderPath::FusedCpu))
                    }
                }
            }
            RenderStyle::SarRgb {
                bands_1based,
                rescale_min,
                rescale_max,
            } => {
                let b0 = [
                    bands_1based[0].saturating_sub(1),
                    bands_1based[1].saturating_sub(1),
                ];
                for &b in &b0 {
                    if b >= ifd.samples_per_pixel {
                        return Err(TilerError::BadRequest(format!(
                            "band {} out of range (dataset has {} bands)",
                            b + 1,
                            ifd.samples_per_pixel
                        )));
                    }
                }
                let style = RgbStyle {
                    rescale_min: *rescale_min,
                    rescale_max: *rescale_max,
                    resample: req.resample,
                    format: req.format,
                };
                let so = |b: u16| -> (f32, f32) {
                    if req.unscale {
                        (
                            cog.index.scales.get(b as usize).copied().unwrap_or(1.0),
                            cog.index.offsets.get(b as usize).copied().unwrap_or(0.0),
                        )
                    } else {
                        (1.0, 0.0)
                    }
                };
                match ifd.planar_config {
                    PlanarConfig::Chunky => {
                        let mut indices = Vec::with_capacity(grid_len);
                        for ty in ty0..=ty1 {
                            for tx in tx0..=tx1 {
                                indices.push(Some(ifd.tile_index(tx, ty, 0) as u32));
                            }
                        }
                        let tiles = self.get_blocks(cog, ifd_idx, &indices).await?;
                        let a_refs: Vec<_> = tiles
                            .iter()
                            .map(|o| o.as_ref().and_then(|t| t.bands.get(b0[0] as usize)))
                            .collect();
                        let b_refs: Vec<_> = tiles
                            .iter()
                            .map(|o| o.as_ref().and_then(|t| t.bands.get(b0[1] as usize)))
                            .collect();
                        let (s0, o0) = so(b0[0]);
                        let (s1, o1) = so(b0[1]);
                        let srcs = [
                            BandSource::new(
                                ifd.width, ifd.height, ifd.tile_width, ifd.tile_height, tx0, ty0,
                                grid_w, grid_h, &a_refs,
                            )
                            .with_scale_offset(s0, o0),
                            BandSource::new(
                                ifd.width, ifd.height, ifd.tile_width, ifd.tile_height, tx0, ty0,
                                grid_w, grid_h, &b_refs,
                            )
                            .with_scale_offset(s1, o1),
                        ];
                        if let Some(gpu) = &self.gpu
                            && let Some(bytes) = gpu
                                .try_render_sar_rgb::<N>(
                                    cog.id,
                                    ifd_idx,
                                    *bands_1based,
                                    &plan,
                                    &srcs,
                                    &style,
                                )
                                .await
                            {
                                self.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                                return Ok((bytes, RenderPath::Gpu));
                            }
                        Ok((run_cpu_render(N, style.resample, || {
                    render_sar_rgb::<N>(&plan, &srcs, &style)
                }).await, RenderPath::FusedCpu))
                    }
                    PlanarConfig::Planar => {
                        let mut indices = Vec::with_capacity(grid_len * 2);
                        for &band in &b0 {
                            for ty in ty0..=ty1 {
                                for tx in tx0..=tx1 {
                                    indices.push(Some(ifd.tile_index(tx, ty, band) as u32));
                                }
                            }
                        }
                        let all_tiles = self.get_blocks(cog, ifd_idx, &indices).await?;
                        let a_refs: Vec<_> = all_tiles[0..grid_len]
                            .iter()
                            .map(|o| o.as_ref().and_then(|t| t.bands.first()))
                            .collect();
                        let b_refs: Vec<_> = all_tiles[grid_len..grid_len * 2]
                            .iter()
                            .map(|o| o.as_ref().and_then(|t| t.bands.first()))
                            .collect();
                        let (s0, o0) = so(b0[0]);
                        let (s1, o1) = so(b0[1]);
                        let srcs = [
                            BandSource::new(
                                ifd.width, ifd.height, ifd.tile_width, ifd.tile_height, tx0, ty0,
                                grid_w, grid_h, &a_refs,
                            )
                            .with_scale_offset(s0, o0),
                            BandSource::new(
                                ifd.width, ifd.height, ifd.tile_width, ifd.tile_height, tx0, ty0,
                                grid_w, grid_h, &b_refs,
                            )
                            .with_scale_offset(s1, o1),
                        ];
                        if let Some(gpu) = &self.gpu
                            && let Some(bytes) = gpu
                                .try_render_sar_rgb::<N>(
                                    cog.id,
                                    ifd_idx,
                                    *bands_1based,
                                    &plan,
                                    &srcs,
                                    &style,
                                )
                                .await
                            {
                                self.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                                return Ok((bytes, RenderPath::Gpu));
                            }
                        Ok((run_cpu_render(N, style.resample, || {
                    render_sar_rgb::<N>(&plan, &srcs, &style)
                }).await, RenderPath::FusedCpu))
                    }
                }
            }
            RenderStyle::Rgb {
                bands_1based,
                rescale_min,
                rescale_max,
            } => {
                let b0 = [
                    bands_1based[0].saturating_sub(1),
                    bands_1based[1].saturating_sub(1),
                    bands_1based[2].saturating_sub(1),
                ];
                for &b in &b0 {
                    if b >= ifd.samples_per_pixel {
                        return Err(TilerError::BadRequest(format!(
                            "band {} out of range (dataset has {} bands)",
                            b + 1,
                            ifd.samples_per_pixel
                        )));
                    }
                }

                let style = RgbStyle {
                    rescale_min: *rescale_min,
                    rescale_max: *rescale_max,
                    resample: req.resample,
                    format: req.format,
                };

                match ifd.planar_config {
                    PlanarConfig::Chunky => {
                        // All 3 bands live inside the exact same decoded tiles!
                        let mut indices = Vec::with_capacity(grid_len);
                        for ty in ty0..=ty1 {
                            for tx in tx0..=tx1 {
                                indices.push(Some(ifd.tile_index(tx, ty, 0) as u32));
                            }
                        }
                        let tiles = self.get_blocks(cog, ifd_idx, &indices).await?;
                        let r_refs: Vec<_> = tiles
                            .iter()
                            .map(|o| o.as_ref().and_then(|t| t.bands.get(b0[0] as usize)))
                            .collect();
                        let g_refs: Vec<_> = tiles
                            .iter()
                            .map(|o| o.as_ref().and_then(|t| t.bands.get(b0[1] as usize)))
                            .collect();
                        let b_refs: Vec<_> = tiles
                            .iter()
                            .map(|o| o.as_ref().and_then(|t| t.bands.get(b0[2] as usize)))
                            .collect();

                        let apply_unscale =
                            req.unscale && req.style.needs_source_unscale(req.format);
                        let so = |b: u16| -> (f32, f32) {
                            if apply_unscale {
                                (
                                    cog.index.scales.get(b as usize).copied().unwrap_or(1.0),
                                    cog.index.offsets.get(b as usize).copied().unwrap_or(0.0),
                                )
                            } else {
                                (1.0, 0.0)
                            }
                        };
                        let (s0, o0) = so(b0[0]);
                        let (s1, o1) = so(b0[1]);
                        let (s2, o2) = so(b0[2]);
                        let srcs = [
                            BandSource::new(
                                ifd.width, ifd.height, ifd.tile_width, ifd.tile_height, tx0, ty0,
                                grid_w, grid_h, &r_refs,
                            )
                            .with_scale_offset(s0, o0),
                            BandSource::new(
                                ifd.width, ifd.height, ifd.tile_width, ifd.tile_height, tx0, ty0,
                                grid_w, grid_h, &g_refs,
                            )
                            .with_scale_offset(s1, o1),
                            BandSource::new(
                                ifd.width, ifd.height, ifd.tile_width, ifd.tile_height, tx0, ty0,
                                grid_w, grid_h, &b_refs,
                            )
                            .with_scale_offset(s2, o2),
                        ];
                        if srcs[0].all_nodata() && srcs[1].all_nodata() && srcs[2].all_nodata() {
                            self.stats.empty_short_circuits.fetch_add(1, Ordering::Relaxed);
                        }
                        if let Some(gpu) = &self.gpu
                            && let Some(bytes) = gpu
                                .try_render_rgb::<N>(cog.id, ifd_idx, *bands_1based, &plan, &srcs, &style)
                                .await
                            {
                                self.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                                return Ok((bytes, RenderPath::Gpu));
                            }
                        Ok((run_cpu_render(N, style.resample, || {
                            render_rgb_bands::<N>(&plan, &srcs, &style)
                        }).await, RenderPath::FusedCpu))
                    }
                    PlanarConfig::Planar => {
                        // Fetch all 3 planes in one coalesced call
                        let mut indices = Vec::with_capacity(grid_len * 3);
                        for &band in &b0 {
                            for ty in ty0..=ty1 {
                                for tx in tx0..=tx1 {
                                    indices.push(Some(ifd.tile_index(tx, ty, band) as u32));
                                }
                            }
                        }
                        let tiles = self.get_blocks(cog, ifd_idx, &indices).await?;
                        let r_refs: Vec<_> = tiles[0..grid_len]
                            .iter()
                            .map(|o| o.as_ref().and_then(|t| t.bands.first()))
                            .collect();
                        let g_refs: Vec<_> = tiles[grid_len..2 * grid_len]
                            .iter()
                            .map(|o| o.as_ref().and_then(|t| t.bands.first()))
                            .collect();
                        let b_refs: Vec<_> = tiles[2 * grid_len..3 * grid_len]
                            .iter()
                            .map(|o| o.as_ref().and_then(|t| t.bands.first()))
                            .collect();

                        let apply_unscale =
                            req.unscale && req.style.needs_source_unscale(req.format);
                        let so = |b: u16| -> (f32, f32) {
                            if apply_unscale {
                                (
                                    cog.index.scales.get(b as usize).copied().unwrap_or(1.0),
                                    cog.index.offsets.get(b as usize).copied().unwrap_or(0.0),
                                )
                            } else {
                                (1.0, 0.0)
                            }
                        };
                        let (s0, o0) = so(b0[0]);
                        let (s1, o1) = so(b0[1]);
                        let (s2, o2) = so(b0[2]);
                        let srcs = [
                            BandSource::new(
                                ifd.width, ifd.height, ifd.tile_width, ifd.tile_height, tx0, ty0,
                                grid_w, grid_h, &r_refs,
                            )
                            .with_scale_offset(s0, o0),
                            BandSource::new(
                                ifd.width, ifd.height, ifd.tile_width, ifd.tile_height, tx0, ty0,
                                grid_w, grid_h, &g_refs,
                            )
                            .with_scale_offset(s1, o1),
                            BandSource::new(
                                ifd.width, ifd.height, ifd.tile_width, ifd.tile_height, tx0, ty0,
                                grid_w, grid_h, &b_refs,
                            )
                            .with_scale_offset(s2, o2),
                        ];
                        if srcs[0].all_nodata() && srcs[1].all_nodata() && srcs[2].all_nodata() {
                            self.stats.empty_short_circuits.fetch_add(1, Ordering::Relaxed);
                        }
                        if let Some(gpu) = &self.gpu
                            && let Some(bytes) = gpu
                                .try_render_rgb::<N>(cog.id, ifd_idx, *bands_1based, &plan, &srcs, &style)
                                .await
                            {
                                self.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                                return Ok((bytes, RenderPath::Gpu));
                            }
                        Ok((run_cpu_render(N, style.resample, || {
                            render_rgb_bands::<N>(&plan, &srcs, &style)
                        }).await, RenderPath::FusedCpu))
                    }
                }
            }
            RenderStyle::ExprRgb { .. }
            | RenderStyle::ExprMulti { .. }
            | RenderStyle::Pansharpen { .. }
            | RenderStyle::MultiBand { .. }
            | RenderStyle::Vector { .. } => Err(TilerError::BadRequest(
                "multi-band custom expressions, pansharpening, and vector extraction are rendered via bbox/vector pipeline".into(),
            )),
            RenderStyle::ExprVm {
                prog,
                rescale,
                colormap,
            } => {
                let style = SingleBandStyle {
                    rescale_min: rescale.0,
                    rescale_max: rescale.1,
                    colormap: *colormap,
                    resample: req.resample,
                    format: req.format,
                };
                let nb = prog.used_bands.len();
                for &b in &prog.used_bands {
                    if b == 0 || b > ifd.samples_per_pixel {
                        return Err(TilerError::BadRequest(format!(
                            "expression band b{b} out of range (dataset has {} bands)",
                            ifd.samples_per_pixel
                        )));
                    }
                }
                if nb == 0 {
                    return Ok((
                        render_expr_vm::<N>(&plan, &[], prog, &style, (ifd.width, ifd.height)),
                        RenderPath::FusedCpu,
                    ));
                }
                match ifd.planar_config {
                    PlanarConfig::Chunky => {
                        let mut indices = Vec::with_capacity(grid_len);
                        for ty in ty0..=ty1 {
                            for tx in tx0..=tx1 {
                                indices.push(Some(ifd.tile_index(tx, ty, 0) as u32));
                            }
                        }
                        let tiles = self.get_blocks(cog, ifd_idx, &indices).await?;
                        let mut band_vecs: Vec<Vec<Option<&cogzilla_codec::DecodedBand>>> =
                            Vec::with_capacity(nb);
                        for &b in &prog.used_bands {
                            let b0 = (b - 1) as usize;
                            band_vecs.push(
                                tiles
                                    .iter()
                                    .map(|o| o.as_ref().and_then(|t| t.bands.get(b0)))
                                    .collect(),
                            );
                        }
                        let srcs: Vec<BandSource<'_>> = band_vecs
                            .iter()
                            .enumerate()
                            .map(|(k, refs)| {
                                let b0 = prog.used_bands[k].saturating_sub(1) as usize;
                                let (sc, off) = if req.unscale {
                                    (
                                        cog.index.scales.get(b0).copied().unwrap_or(1.0),
                                        cog.index.offsets.get(b0).copied().unwrap_or(0.0),
                                    )
                                } else {
                                    (1.0, 0.0)
                                };
                                BandSource::new(
                                    ifd.width, ifd.height, ifd.tile_width, ifd.tile_height, tx0,
                                    ty0, grid_w, grid_h, refs,
                                )
                                .with_scale_offset(sc, off)
                            })
                            .collect();
                        if let Some(gpu) = &self.gpu
                            && let Some(bytes) = gpu
                                .try_render_expr::<N>(cog.id, ifd_idx, &plan, &srcs, prog, &style)
                                .await
                            {
                                self.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                                return Ok((bytes, RenderPath::Gpu));
                            }
                        Ok((run_cpu_render(N, style.resample, || {
                    render_expr_vm::<N>(&plan, &srcs, prog, &style, (ifd.width, ifd.height))
                }).await, RenderPath::FusedCpu))
                    }
                    PlanarConfig::Planar => {
                        let mut indices = Vec::with_capacity(grid_len * nb);
                        for &b in &prog.used_bands {
                            let b0 = b - 1;
                            for ty in ty0..=ty1 {
                                for tx in tx0..=tx1 {
                                    indices.push(Some(ifd.tile_index(tx, ty, b0) as u32));
                                }
                            }
                        }
                        let tiles = self.get_blocks(cog, ifd_idx, &indices).await?;
                        let mut band_vecs: Vec<Vec<Option<&cogzilla_codec::DecodedBand>>> =
                            Vec::with_capacity(nb);
                        for i in 0..nb {
                            band_vecs.push(
                                tiles[i * grid_len..(i + 1) * grid_len]
                                    .iter()
                                    .map(|o| o.as_ref().and_then(|t| t.bands.first()))
                                    .collect(),
                            );
                        }
                        let srcs: Vec<BandSource<'_>> = band_vecs
                            .iter()
                            .enumerate()
                            .map(|(k, refs)| {
                                let b0 = prog.used_bands[k].saturating_sub(1) as usize;
                                let (sc, off) = if req.unscale {
                                    (
                                        cog.index.scales.get(b0).copied().unwrap_or(1.0),
                                        cog.index.offsets.get(b0).copied().unwrap_or(0.0),
                                    )
                                } else {
                                    (1.0, 0.0)
                                };
                                BandSource::new(
                                    ifd.width, ifd.height, ifd.tile_width, ifd.tile_height, tx0,
                                    ty0, grid_w, grid_h, refs,
                                )
                                .with_scale_offset(sc, off)
                            })
                            .collect();
                        if let Some(gpu) = &self.gpu
                            && let Some(bytes) = gpu
                                .try_render_expr::<N>(cog.id, ifd_idx, &plan, &srcs, prog, &style)
                                .await
                            {
                                self.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                                return Ok((bytes, RenderPath::Gpu));
                            }
                        Ok((run_cpu_render(N, style.resample, || {
                    render_expr_vm::<N>(&plan, &srcs, prog, &style, (ifd.width, ifd.height))
                }).await, RenderPath::FusedCpu))
                    }
                }
            }
            RenderStyle::Speckle {
                bands_1based,
                algorithm,
                post,
                rescale_min,
                rescale_max,
                colormap,
            } => {
                for &b1 in bands_1based {
                    let b0 = b1.saturating_sub(1);
                    if b1 == 0 || b0 >= ifd.samples_per_pixel {
                        return Err(TilerError::BadRequest(format!(
                            "band {} out of range (dataset has {} bands)",
                            b1, ifd.samples_per_pixel
                        )));
                    }
                }
                let so = |b0: u16| -> (f32, f32) {
                    if req.unscale {
                        (
                            cog.index.scales.get(b0 as usize).copied().unwrap_or(1.0),
                            cog.index.offsets.get(b0 as usize).copied().unwrap_or(0.0),
                        )
                    } else {
                        (1.0, 0.0)
                    }
                };
                let single_style = SingleBandStyle {
                    rescale_min: rescale_min[0],
                    rescale_max: rescale_max[0],
                    colormap: *colormap,
                    resample: req.resample,
                    format: req.format,
                };
                let rgb_style = RgbStyle {
                    rescale_min: *rescale_min,
                    rescale_max: *rescale_max,
                    resample: req.resample,
                    format: req.format,
                };
                let (tile_groups, per_band_group_idx): (Vec<_>, Vec<usize>) = match ifd.planar_config {
                    PlanarConfig::Chunky => {
                        let mut indices = Vec::with_capacity(grid_len);
                        for ty in ty0..=ty1 {
                            for tx in tx0..=tx1 {
                                indices.push(Some(ifd.tile_index(tx, ty, 0) as u32));
                            }
                        }
                        let tiles = self.get_blocks(cog, ifd_idx, &indices).await?;
                        (vec![tiles], vec![0; bands_1based.len()])
                    }
                    PlanarConfig::Planar => {
                        let mut uniq: Vec<u16> = Vec::new();
                        let mut map_idx = Vec::with_capacity(bands_1based.len());
                        for &b1 in bands_1based {
                            let b0 = b1 - 1;
                            let pos = uniq.iter().position(|&x| x == b0).unwrap_or_else(|| {
                                uniq.push(b0);
                                uniq.len() - 1
                            });
                            map_idx.push(pos);
                        }
                        let mut indices = Vec::with_capacity(grid_len * uniq.len());
                        for &b0 in &uniq {
                            for ty in ty0..=ty1 {
                                for tx in tx0..=tx1 {
                                    indices.push(Some(ifd.tile_index(tx, ty, b0) as u32));
                                }
                            }
                        }
                        let all_tiles = self.get_blocks(cog, ifd_idx, &indices).await?;
                        let groups = all_tiles.chunks(grid_len).map(|c| c.to_vec()).collect();
                        (groups, map_idx)
                    }
                };
                let ref_vecs: Vec<Vec<Option<&cogzilla_codec::DecodedBand>>> = bands_1based
                    .iter()
                    .enumerate()
                    .map(|(i, &b1)| {
                        let g = per_band_group_idx[i];
                        let band_in_decoded = match ifd.planar_config {
                            PlanarConfig::Chunky => (b1 - 1) as usize,
                            PlanarConfig::Planar => 0,
                        };
                        tile_groups[g]
                            .iter()
                            .map(|o| o.as_ref().and_then(|t| t.bands.get(band_in_decoded)))
                            .collect()
                    })
                    .collect();
                let srcs: Vec<BandSource<'_>> = bands_1based
                    .iter()
                    .enumerate()
                    .map(|(i, &b1)| {
                        let (sc, off) = so(b1 - 1);
                        BandSource::new(
                            ifd.width, ifd.height, ifd.tile_width, ifd.tile_height, tx0, ty0,
                            grid_w, grid_h, &ref_vecs[i],
                        )
                        .with_scale_offset(sc, off)
                    })
                    .collect();
                if let Some(ref gpu) = self.gpu
                    && let Some(bytes) = gpu
                        .try_render_speckle::<N>(
                            cog.id,
                            ifd_idx,
                            bands_1based,
                            &plan,
                            &srcs,
                            *algorithm,
                            *post,
                            &single_style,
                            Some(&rgb_style),
                        )
                        .await
                {
                    self.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                    return Ok((bytes, RenderPath::Gpu));
                }
                let src_refs: Vec<&BandSource<'_>> = srcs.iter().collect();
                Ok((run_cpu_render(N, ResampleMode::Cubic, || {
                    render_speckle_tile::<N>(
                        &plan,
                        &src_refs,
                        *algorithm,
                        *post,
                        &single_style,
                        Some(&rgb_style),
                    )
                })
                .await, RenderPath::FusedCpu))
            }
            RenderStyle::Complex {
                band_1based,
                mode,
                rescale,
                colormap,
            } => {
                let band0 = band_1based.saturating_sub(1);
                if *band_1based == 0 || band0 >= ifd.samples_per_pixel {
                    return Err(TilerError::BadRequest(format!(
                        "band {} out of range (dataset has {} bands)",
                        band_1based, ifd.samples_per_pixel
                    )));
                }
                let mut indices = Vec::with_capacity(grid_len);
                for ty in ty0..=ty1 {
                    for tx in tx0..=tx1 {
                        indices.push(Some(ifd.tile_index(tx, ty, band0) as u32));
                    }
                }
                let tiles = self.get_blocks(cog, ifd_idx, &indices).await?;
                let band_in_decoded = match ifd.planar_config {
                    PlanarConfig::Chunky => band0 as usize,
                    PlanarConfig::Planar => 0,
                };
                let block_refs: Vec<Option<&cogzilla_codec::DecodedBand>> = tiles
                    .iter()
                    .map(|opt| opt.as_ref().and_then(|t| t.bands.get(band_in_decoded)))
                    .collect();
                let src = BandSource::new(
                    ifd.width,
                    ifd.height,
                    ifd.tile_width,
                    ifd.tile_height,
                    tx0,
                    ty0,
                    grid_w,
                    grid_h,
                    &block_refs,
                );
                let style = SingleBandStyle {
                    rescale_min: rescale.0,
                    rescale_max: rescale.1,
                    colormap: *colormap,
                    resample: req.resample,
                    format: req.format,
                };
                let mode = *mode;
                Ok((run_cpu_render(N, req.resample, || {
                    render_complex_tile::<N>(&plan, &src, &style, mode)
                })
                .await, RenderPath::FusedCpu))
            }
            RenderStyle::ComplexCoherence {
                bands_1based,
                window,
                rescale,
                colormap,
            } => {
                for &b1 in bands_1based {
                    let b0 = b1.saturating_sub(1);
                    if b1 == 0 || b0 >= ifd.samples_per_pixel {
                        return Err(TilerError::BadRequest(format!(
                            "band {} out of range (dataset has {} bands)",
                            b1, ifd.samples_per_pixel
                        )));
                    }
                }
                let (tiles0, tiles1, b0_idx, b1_idx) = match ifd.planar_config {
                    PlanarConfig::Chunky => {
                        let mut indices = Vec::with_capacity(grid_len);
                        for ty in ty0..=ty1 {
                            for tx in tx0..=tx1 {
                                indices.push(Some(ifd.tile_index(tx, ty, 0) as u32));
                            }
                        }
                        let tiles = self.get_blocks(cog, ifd_idx, &indices).await?;
                        (
                            tiles.clone(),
                            tiles,
                            (bands_1based[0] - 1) as usize,
                            (bands_1based[1] - 1) as usize,
                        )
                    }
                    PlanarConfig::Planar => {
                        let b0 = bands_1based[0] - 1;
                        let b1 = bands_1based[1] - 1;
                        let mut indices = Vec::with_capacity(grid_len * 2);
                        for &b in &[b0, b1] {
                            for ty in ty0..=ty1 {
                                for tx in tx0..=tx1 {
                                    indices.push(Some(ifd.tile_index(tx, ty, b) as u32));
                                }
                            }
                        }
                        let all_tiles = self.get_blocks(cog, ifd_idx, &indices).await?;
                        let t0 = all_tiles[..grid_len].to_vec();
                        let t1 = all_tiles[grid_len..].to_vec();
                        (t0, t1, 0usize, 0usize)
                    }
                };
                let refs0: Vec<Option<&cogzilla_codec::DecodedBand>> = tiles0
                    .iter()
                    .map(|opt| opt.as_ref().and_then(|t| t.bands.get(b0_idx)))
                    .collect();
                let refs1: Vec<Option<&cogzilla_codec::DecodedBand>> = tiles1
                    .iter()
                    .map(|opt| opt.as_ref().and_then(|t| t.bands.get(b1_idx)))
                    .collect();
                let src0 = BandSource::new(
                    ifd.width,
                    ifd.height,
                    ifd.tile_width,
                    ifd.tile_height,
                    tx0,
                    ty0,
                    grid_w,
                    grid_h,
                    &refs0,
                );
                let src1 = BandSource::new(
                    ifd.width,
                    ifd.height,
                    ifd.tile_width,
                    ifd.tile_height,
                    tx0,
                    ty0,
                    grid_w,
                    grid_h,
                    &refs1,
                );
                let style = SingleBandStyle {
                    rescale_min: rescale.0,
                    rescale_max: rescale.1,
                    colormap: *colormap,
                    resample: req.resample,
                    format: req.format,
                };
                let window = *window;
                Ok((run_cpu_render(N, ResampleMode::Cubic, || {
                    render_complex_coherence_tile::<N>(&plan, &src0, &src1, window, &style)
                })
                .await, RenderPath::FusedCpu))
            }
        }
    }
}
