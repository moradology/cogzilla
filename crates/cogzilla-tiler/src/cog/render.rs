//! Sized tile rendering implementation across all `RenderStyle` modes.

use std::sync::Arc;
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
use cogzilla_tiff::{IfdMeta, PlanarConfig};

use crate::block_store::CogBlockStore;
use crate::error::TilerError;
use crate::plan::{RenderPath, RenderStyle};

use super::context::band_scale_offset;
use super::{TileDispatch, TilerContext, run_cpu_render, tile_fetch_range_for_plan};

struct FetchedTileBands {
    tiles: Vec<Option<Arc<cogzilla_codec::DecodedTile>>>,
    planar: PlanarConfig,
    grid_len: usize,
    b0: Vec<u16>,
    plane_slots: Vec<usize>,
}

impl FetchedTileBands {
    fn band_refs(&self) -> Vec<Vec<Option<&cogzilla_codec::DecodedBand>>> {
        match self.planar {
            PlanarConfig::Chunky => self
                .b0
                .iter()
                .map(|&band| {
                    self.tiles
                        .iter()
                        .map(|o| o.as_ref().and_then(|t| t.bands.get(band as usize)))
                        .collect()
                })
                .collect(),
            PlanarConfig::Planar => self
                .plane_slots
                .iter()
                .map(|&slot| {
                    self.tiles[slot * self.grid_len..(slot + 1) * self.grid_len]
                        .iter()
                        .map(|o| o.as_ref().and_then(|t| t.bands.first()))
                        .collect()
                })
                .collect(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn make_source<'a>(
        &self,
        slot_idx: usize,
        ifd: &IfdMeta,
        tx0: u32,
        ty0: u32,
        grid_w: u32,
        grid_h: u32,
        refs: &'a [Option<&'a cogzilla_codec::DecodedBand>],
        cog: &OpenedCog,
        apply_unscale: bool,
    ) -> BandSource<'a> {
        let band = self.b0[slot_idx];
        let (sc, off) = if apply_unscale {
            (
                cog.index.scales.get(band as usize).copied().unwrap_or(1.0),
                cog.index.offsets.get(band as usize).copied().unwrap_or(0.0),
            )
        } else {
            (1.0, 0.0)
        };
        BandSource::new(
            ifd.width,
            ifd.height,
            ifd.tile_width,
            ifd.tile_height,
            tx0,
            ty0,
            grid_w,
            grid_h,
            refs,
        )
        .with_scale_offset(sc, off)
    }

    #[allow(clippy::too_many_arguments)]
    fn band_sources<'a>(
        &self,
        ifd: &IfdMeta,
        tx0: u32,
        ty0: u32,
        grid_w: u32,
        grid_h: u32,
        refs: &'a [Vec<Option<&'a cogzilla_codec::DecodedBand>>],
        cog: &OpenedCog,
        apply_unscale: bool,
    ) -> Vec<BandSource<'a>> {
        (0..self.b0.len())
            .map(|i| self.make_source(i, ifd, tx0, ty0, grid_w, grid_h, &refs[i], cog, apply_unscale))
            .collect()
    }
}

impl<S: CogBlockStore> TilerContext<S> {
    async fn fetch_tile_bands(
        &self,
        cog: &OpenedCog,
        ifd_idx: usize,
        (tx0, tx1, ty0, ty1): (u32, u32, u32, u32),
        bands_1based: &[u16],
        require_nonzero: bool,
        expr_err_fmt: bool,
    ) -> Result<FetchedTileBands, TilerError> {
        let ifd = &cog.index.ifds[ifd_idx];
        let mut b0 = Vec::with_capacity(bands_1based.len());
        for &b1 in bands_1based {
            let idx0 = b1.saturating_sub(1);
            if (require_nonzero && b1 == 0) || idx0 >= ifd.samples_per_pixel {
                return Err(TilerError::BadRequest(if expr_err_fmt {
                    format!(
                        "expression band b{b1} out of range (dataset has {} bands)",
                        ifd.samples_per_pixel
                    )
                } else {
                    format!(
                        "band {} out of range (dataset has {} bands)",
                        if require_nonzero { b1 } else { idx0 + 1 },
                        ifd.samples_per_pixel
                    )
                }));
            }
            b0.push(idx0);
        }
        let grid_w = tx1 - tx0 + 1;
        let grid_h = ty1 - ty0 + 1;
        let grid_len = (grid_w * grid_h) as usize;
        let (tiles, plane_slots) = match ifd.planar_config {
            PlanarConfig::Chunky => {
                let mut indices = Vec::with_capacity(grid_len);
                for ty in ty0..=ty1 {
                    for tx in tx0..=tx1 {
                        indices.push(Some(ifd.tile_index(tx, ty, 0) as u32));
                    }
                }
                let tiles = self.get_blocks(cog, ifd_idx, &indices).await?;
                (tiles, Vec::new())
            }
            PlanarConfig::Planar => {
                let mut uniq: Vec<u16> = Vec::new();
                let mut slots = Vec::with_capacity(b0.len());
                for &band in &b0 {
                    let pos = uniq.iter().position(|&x| x == band).unwrap_or_else(|| {
                        uniq.push(band);
                        uniq.len() - 1
                    });
                    slots.push(pos);
                }
                let mut indices = Vec::with_capacity(grid_len * uniq.len());
                for &band in &uniq {
                    for ty in ty0..=ty1 {
                        for tx in tx0..=tx1 {
                            indices.push(Some(ifd.tile_index(tx, ty, band) as u32));
                        }
                    }
                }
                let tiles = self.get_blocks(cog, ifd_idx, &indices).await?;
                (tiles, slots)
            }
        };
        Ok(FetchedTileBands {
            tiles,
            planar: ifd.planar_config,
            grid_len,
            b0,
            plane_slots,
        })
    }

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
                return Ok((
                    empty_tile_bytes(N as u32, req.format, req.style.output_bands()),
                    RenderPath::FusedCpu,
                ));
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
                return Ok((
                    empty_tile_bytes(N as u32, req.format, req.style.output_bands()),
                    RenderPath::FusedCpu,
                ));
            };
            (ifd_idx, plan)
        };
        let ifd = &cog.index.ifds[ifd_idx];

        let (bx0, _, bx1, _) = tile_bounds_3857(req.tile);
        let tile_pixel_size_m = (bx1 - bx0) / N as f64;
        let tile_range @ (tx0, tx1, ty0, ty1) = tile_fetch_range_for_plan(
            &plan,
            req.resample,
            req.style.halo_out_px_for_pixel_size(tile_pixel_size_m),
            ifd,
        );
        let grid_w = tx1 - tx0 + 1;
        let grid_h = ty1 - ty0 + 1;

        match req.style {
            RenderStyle::SingleBand {
                band_1based,
                rescale,
                colormap,
            } => {
                let band0 = band_1based.saturating_sub(1);
                let fetched = self
                    .fetch_tile_bands(cog, ifd_idx, tile_range, &[*band_1based], false, false)
                    .await?;
                let refs = fetched.band_refs();
                let apply_unscale = req.unscale && req.style.needs_source_unscale(req.format);
                let src = fetched.make_source(
                    0,
                    ifd,
                    tx0,
                    ty0,
                    grid_w,
                    grid_h,
                    &refs[0],
                    cog,
                    apply_unscale,
                );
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
                Ok((
                    run_cpu_render(N, style.resample, || {
                        render_single_band::<N>(&plan, &src, &style)
                    })
                    .await,
                    RenderPath::FusedCpu,
                ))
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
                            tile_range,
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
                                    ifd.width, ifd.height, ifd.tile_width, ifd.tile_height, tx0,
                                    ty0, grid_w, grid_h, refs,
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
                let fetched;
                let fetched_refs;
                let math_refs;
                let src = if let Some(read) = &math_read {
                    math_refs = read.refs(*band_1based);
                    BandSource::new(
                        ifd.width,
                        ifd.height,
                        ifd.tile_width,
                        ifd.tile_height,
                        tx0,
                        ty0,
                        grid_w,
                        grid_h,
                        &math_refs,
                    )
                } else {
                    fetched = self
                        .fetch_tile_bands(cog, ifd_idx, tile_range, &[*band_1based], false, false)
                        .await?;
                    fetched_refs = fetched.band_refs();
                    fetched.make_source(
                        0,
                        ifd,
                        tx0,
                        ty0,
                        grid_w,
                        grid_h,
                        &fetched_refs[0],
                        cog,
                        req.unscale,
                    )
                };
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
                Ok((
                    run_cpu_render(N, req.resample, || {
                        render_terrain_tile::<N>(&plan, &src, *algorithm, req.resample, req.format)
                    })
                    .await,
                    RenderPath::FusedCpu,
                ))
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
                            tile_range,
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
                                    ifd.width, ifd.height, ifd.tile_width, ifd.tile_height, tx0,
                                    ty0, grid_w, grid_h, refs,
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
                let fetched;
                let fetched_refs;
                let math_refs;
                let src = if let Some(read) = &math_read {
                    math_refs = read.refs(*band_1based);
                    BandSource::new(
                        ifd.width,
                        ifd.height,
                        ifd.tile_width,
                        ifd.tile_height,
                        tx0,
                        ty0,
                        grid_w,
                        grid_h,
                        &math_refs,
                    )
                } else {
                    fetched = self
                        .fetch_tile_bands(cog, ifd_idx, tile_range, &[*band_1based], false, false)
                        .await?;
                    fetched_refs = fetched.band_refs();
                    fetched.make_source(
                        0,
                        ifd,
                        tx0,
                        ty0,
                        grid_w,
                        grid_h,
                        &fetched_refs[0],
                        cog,
                        req.unscale,
                    )
                };
                if src.all_nodata() {
                    self.stats.empty_short_circuits.fetch_add(1, Ordering::Relaxed);
                }
                let pixel_size_m = if resolved_algorithm.uses_ground_meters() {
                    cogzilla_proj::tile_ground_dxy_3857(req.tile, N as u32).0 as f32
                } else {
                    tile_pixel_size_m as f32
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
                Ok((
                    run_cpu_render(N, style.resample, || {
                        render_dem_algorithm::<N>(
                            &plan,
                            &src,
                            resolved_algorithm,
                            pixel_size_m,
                            &style,
                        )
                    })
                    .await,
                    RenderPath::FusedCpu,
                ))
            }
            RenderStyle::Spectral {
                expr,
                bands_1based,
                rescale,
                colormap,
            } => {
                let nb = expr.required_bands();
                let active_1based = &bands_1based[..nb];
                let style = SingleBandStyle {
                    rescale_min: rescale.0,
                    rescale_max: rescale.1,
                    colormap: *colormap,
                    resample: req.resample,
                    format: req.format,
                };
                let fetched = self
                    .fetch_tile_bands(cog, ifd_idx, tile_range, active_1based, false, false)
                    .await?;
                let refs = fetched.band_refs();
                let srcs = fetched.band_sources(
                    ifd,
                    tx0,
                    ty0,
                    grid_w,
                    grid_h,
                    &refs,
                    cog,
                    req.unscale,
                );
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
                Ok((
                    run_cpu_render(N, style.resample, || {
                        render_bandmath::<N>(&plan, &srcs, *expr, &style)
                    })
                    .await,
                    RenderPath::FusedCpu,
                ))
            }
            RenderStyle::LuptonRgb {
                bands_1based,
                params,
            } => {
                let fetched = self
                    .fetch_tile_bands(cog, ifd_idx, tile_range, bands_1based, false, false)
                    .await?;
                let refs = fetched.band_refs();
                let srcs = [
                    fetched.make_source(0, ifd, tx0, ty0, grid_w, grid_h, &refs[0], cog, req.unscale),
                    fetched.make_source(1, ifd, tx0, ty0, grid_w, grid_h, &refs[1], cog, req.unscale),
                    fetched.make_source(2, ifd, tx0, ty0, grid_w, grid_h, &refs[2], cog, req.unscale),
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
                Ok((
                    run_cpu_render(N, req.resample, || {
                        render_lupton_rgb::<N>(&plan, &srcs, params, req.resample, req.format)
                    })
                    .await,
                    RenderPath::FusedCpu,
                ))
            }
            RenderStyle::SarRgb {
                bands_1based,
                rescale_min,
                rescale_max,
            } => {
                let style = RgbStyle {
                    rescale_min: *rescale_min,
                    rescale_max: *rescale_max,
                    resample: req.resample,
                    format: req.format,
                };
                let fetched = self
                    .fetch_tile_bands(cog, ifd_idx, tile_range, bands_1based, false, false)
                    .await?;
                let refs = fetched.band_refs();
                let srcs = [
                    fetched.make_source(0, ifd, tx0, ty0, grid_w, grid_h, &refs[0], cog, req.unscale),
                    fetched.make_source(1, ifd, tx0, ty0, grid_w, grid_h, &refs[1], cog, req.unscale),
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
                Ok((
                    run_cpu_render(N, style.resample, || {
                        render_sar_rgb::<N>(&plan, &srcs, &style)
                    })
                    .await,
                    RenderPath::FusedCpu,
                ))
            }
            RenderStyle::Rgb {
                bands_1based,
                rescale_min,
                rescale_max,
            } => {
                let style = RgbStyle {
                    rescale_min: *rescale_min,
                    rescale_max: *rescale_max,
                    resample: req.resample,
                    format: req.format,
                };
                let fetched = self
                    .fetch_tile_bands(cog, ifd_idx, tile_range, bands_1based, false, false)
                    .await?;
                let refs = fetched.band_refs();
                let apply_unscale = req.unscale && req.style.needs_source_unscale(req.format);
                let srcs = [
                    fetched.make_source(0, ifd, tx0, ty0, grid_w, grid_h, &refs[0], cog, apply_unscale),
                    fetched.make_source(1, ifd, tx0, ty0, grid_w, grid_h, &refs[1], cog, apply_unscale),
                    fetched.make_source(2, ifd, tx0, ty0, grid_w, grid_h, &refs[2], cog, apply_unscale),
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
                Ok((
                    run_cpu_render(N, style.resample, || {
                        render_rgb_bands::<N>(&plan, &srcs, &style)
                    })
                    .await,
                    RenderPath::FusedCpu,
                ))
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
                if prog.used_bands.is_empty() {
                    return Ok((
                        render_expr_vm::<N>(&plan, &[], prog, &style, (ifd.width, ifd.height)),
                        RenderPath::FusedCpu,
                    ));
                }
                let fetched = self
                    .fetch_tile_bands(cog, ifd_idx, tile_range, &prog.used_bands, true, true)
                    .await?;
                let refs = fetched.band_refs();
                let srcs = fetched.band_sources(
                    ifd,
                    tx0,
                    ty0,
                    grid_w,
                    grid_h,
                    &refs,
                    cog,
                    req.unscale,
                );
                if let Some(gpu) = &self.gpu
                    && let Some(bytes) = gpu
                        .try_render_expr::<N>(cog.id, ifd_idx, &plan, &srcs, prog, &style)
                        .await
                {
                    self.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                    return Ok((bytes, RenderPath::Gpu));
                }
                Ok((
                    run_cpu_render(N, style.resample, || {
                        render_expr_vm::<N>(&plan, &srcs, prog, &style, (ifd.width, ifd.height))
                    })
                    .await,
                    RenderPath::FusedCpu,
                ))
            }
            RenderStyle::Speckle {
                bands_1based,
                algorithm,
                post,
                rescale_min,
                rescale_max,
                colormap,
            } => {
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
                let fetched = self
                    .fetch_tile_bands(cog, ifd_idx, tile_range, bands_1based, true, false)
                    .await?;
                let refs = fetched.band_refs();
                let srcs = fetched.band_sources(
                    ifd,
                    tx0,
                    ty0,
                    grid_w,
                    grid_h,
                    &refs,
                    cog,
                    req.unscale,
                );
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
                Ok((
                    run_cpu_render(N, ResampleMode::Cubic, || {
                        render_speckle_tile::<N>(
                            &plan,
                            &src_refs,
                            *algorithm,
                            *post,
                            &single_style,
                            Some(&rgb_style),
                        )
                    })
                    .await,
                    RenderPath::FusedCpu,
                ))
            }
            RenderStyle::Complex {
                band_1based,
                mode,
                rescale,
                colormap,
            } => {
                let fetched = self
                    .fetch_tile_bands(cog, ifd_idx, tile_range, &[*band_1based], true, false)
                    .await?;
                let refs = fetched.band_refs();
                let src = fetched.make_source(0, ifd, tx0, ty0, grid_w, grid_h, &refs[0], cog, false);
                let style = SingleBandStyle {
                    rescale_min: rescale.0,
                    rescale_max: rescale.1,
                    colormap: *colormap,
                    resample: req.resample,
                    format: req.format,
                };
                let mode = *mode;
                Ok((
                    run_cpu_render(N, req.resample, || {
                        render_complex_tile::<N>(&plan, &src, &style, mode)
                    })
                    .await,
                    RenderPath::FusedCpu,
                ))
            }
            RenderStyle::ComplexCoherence {
                bands_1based,
                window,
                rescale,
                colormap,
            } => {
                let fetched = self
                    .fetch_tile_bands(cog, ifd_idx, tile_range, bands_1based, true, false)
                    .await?;
                let refs = fetched.band_refs();
                let src0 = fetched.make_source(0, ifd, tx0, ty0, grid_w, grid_h, &refs[0], cog, false);
                let src1 = fetched.make_source(1, ifd, tx0, ty0, grid_w, grid_h, &refs[1], cog, false);
                let style = SingleBandStyle {
                    rescale_min: rescale.0,
                    rescale_max: rescale.1,
                    colormap: *colormap,
                    resample: req.resample,
                    format: req.format,
                };
                let window = *window;
                Ok((
                    run_cpu_render(N, ResampleMode::Cubic, || {
                        render_complex_coherence_tile::<N>(&plan, &src0, &src1, window, &style)
                    })
                    .await,
                    RenderPath::FusedCpu,
                ))
            }
        }
    }
}
