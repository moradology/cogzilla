//! Fixed-size XYZ tile and micro-batch GPU rendering entrypoints.

use std::sync::atomic::Ordering;

use bytes::Bytes;
use cogzilla_gpu::{
    BatchRenderOptions, DispatchRequest, GpuPixelOutput, MultiBandSlabKey, SlabKey,
    TileCoordSlice, pack_rgb_lut,
};
use cogzilla_kernel::{
    BandSource, ExprProgram, LuptonParams, OutputFormat, ResampleMode, RgbStyle, SingleBandStyle,
    SpectralExpr,
};
use cogzilla_proj::CoordPlan;

use super::*;

impl GpuBackend {
    /// Attempt GPU-accelerated SAR speckle tile rendering (non-blocking async coalesced).
    pub async fn try_render_speckle<const N: usize>(
        &self,
        source_id: CogMultiBandSourceId<'_>,
        plan: &CoordPlan<N>,
        srcs: &[BandSource<'_>],
        spec: &SpeckleTileSpec<'_>,
    ) -> Option<Bytes> {
        if srcs.is_empty() || srcs.len() > 8 || srcs.iter().all(|s| s.all_nodata()) {
            return None;
        }
        let cache_key = if source_id.cog_id != 0 {
            Self::multiband_key(
                source_id.cog_id,
                source_id.ifd_idx,
                DecodeMask::Apply,
                source_id.bands_1based,
                srcs,
            )
        } else {
            None
        };
        let coords = BboxCoordSource::from_coord_plan(plan);
        let speckle = SpeckleFilterSpec {
            algorithm: spec.algorithm,
            post: spec.post,
        };
        let out_ch = Self::speckle_out_channels(srcs.len(), speckle.post);
        let (active, _guard) = self.enter_in_flight();

        if spec.single_style.format == OutputFormat::RawF32 {
            let (job, _, _) = self.prepare_bbox_speckle_f32(
                cache_key,
                coords,
                srcs,
                speckle,
                spec.single_style.resample,
                active,
            )?;
            return self.submit_coalesced_async(job).await.map(Bytes::from);
        }
        if out_ch == 1 {
            let out = StyledOutput {
                style: spec.single_style,
                rgb_lut: &spec.single_style.colormap.lut().rgb,
                return_mask: true,
            };
            let (job, out_kind, dst_w, dst_h) =
                self.prepare_bbox_speckle_lut(cache_key, coords, srcs, speckle, out, active)?;
            return self
                .submit_styled_async(job, out_kind, (dst_w, dst_h), out)
                .await;
        }
        if out_ch == 3 {
            let fallback = RgbStyle {
                rescale_min: [spec.single_style.rescale_min; 3],
                rescale_max: [spec.single_style.rescale_max; 3],
                resample: spec.single_style.resample,
                format: spec.single_style.format,
            };
            let style = spec.rgb_style.unwrap_or(&fallback);
            let (job, dst_w, dst_h) = self.prepare_bbox_speckle_rgb(
                cache_key,
                coords,
                srcs,
                speckle,
                RgbRenderOpts {
                    style,
                    lupton: None,
                    color_formula: None,
                },
                active,
            )?;
            return self
                .submit_rgba_async(job, dst_w, dst_h, style.format, true)
                .await;
        }
        None
    }

    /// Attempt GPU-accelerated single-band tile rendering with an explicit [`SlabKey`].
    pub(crate) async fn try_render_single_band_with_key<const N: usize>(
        &self,
        cache_key: Option<SlabKey>,
        plan: &CoordPlan<N>,
        src: &BandSource<'_>,
        style: &SingleBandStyle,
    ) -> Option<Bytes> {
        let coords = BboxCoordSource::from_coord_plan(plan);
        let (active, _guard) = self.enter_in_flight();
        let out = StyledOutput {
            style,
            rgb_lut: &style.colormap.lut().rgb,
            return_mask: true,
        };
        let (job, out_kind, dst_w, dst_h) =
            self.prepare_bbox_single_band(cache_key, coords, src, out, active)?;
        self.submit_styled_async(job, out_kind, (dst_w, dst_h), out)
            .await
    }

    /// Attempt GPU-accelerated raw float32 tile rendering with an explicit [`SlabKey`].
    pub(crate) async fn try_render_single_band_f32_with_key<const N: usize>(
        &self,
        cache_key: Option<SlabKey>,
        plan: &CoordPlan<N>,
        src: &BandSource<'_>,
        resample: ResampleMode,
    ) -> Option<Bytes> {
        let coords = BboxCoordSource::from_coord_plan(plan);
        self.try_render_bbox_single_band_f32(cache_key, coords, src, resample)
    }

    /// Attempt GPU-accelerated single-band tile rendering (non-blocking async coalesced).
    pub async fn try_render_single_band<const N: usize>(
        &self,
        source_id: CogBandSourceId,
        plan: &CoordPlan<N>,
        src: &BandSource<'_>,
        style: &SingleBandStyle,
    ) -> Option<Bytes> {
        let cache_key = Self::cog_slab_key(
            source_id.cog_id,
            source_id.ifd_idx,
            DecodeMask::Apply,
            source_id.band0,
            src,
        );
        self.try_render_single_band_with_key(cache_key, plan, src, style)
            .await
    }

    /// Attempt GPU-accelerated DEM Horn 3×3 tile rendering (non-blocking async coalesced).
    /// Pass `source_id = None` for derived planes (e.g. band-math outputs) that have no
    /// `(cog_id, ifd_idx, band0)` slab-cache identity.
    pub async fn try_render_dem<const N: usize>(
        &self,
        source_id: Option<CogBandSourceId>,
        plan: &CoordPlan<N>,
        src: &BandSource<'_>,
        dem: DemTileParams,
        style: &SingleBandStyle,
    ) -> Option<Bytes> {
        let coords = BboxCoordSource::from_coord_plan(plan);
        let (active, _guard) = self.enter_in_flight();
        let styled = StyledOutput {
            style,
            rgb_lut: &style.colormap.lut().rgb,
            return_mask: true,
        };
        let cache_key = source_id.and_then(|id| {
            source_slab_key(id.cog_id, id.ifd_idx, DecodeMask::Apply, id.band0, src)
        });
        let (job, out_kind, dst_w, dst_h) = self.prepare_bbox_dem(
            cache_key,
            coords,
            src,
            dem,
            StyledDemOutput {
                styled,
                color_formula: None,
            },
            active,
        )?;
        self.submit_styled_async(job, out_kind, (dst_w, dst_h), styled)
            .await
    }

    /// Attempt GPU-accelerated VRAM-only `ExprVM -> DEM` tile rendering (non-blocking async coalesced).
    pub(crate) async fn try_render_dem_from_expr<const N: usize>(
        &self,
        cache_key: Option<MultiBandSlabKey>,
        plan: &CoordPlan<N>,
        srcs: &[BandSource<'_>],
        prog: &ExprProgram,
        dem: DemTileParams,
        style: &SingleBandStyle,
    ) -> Option<Bytes> {
        let coords = BboxCoordSource::from_coord_plan(plan);
        let (active, _guard) = self.enter_in_flight();
        let styled = StyledOutput {
            style,
            rgb_lut: &style.colormap.lut().rgb,
            return_mask: true,
        };
        let (job, out_kind, dst_w, dst_h) = self.prepare_bbox_dem_from_expr(
            coords,
            ExprBands {
                cache_key,
                srcs,
                prog,
            },
            dem,
            StyledDemOutput {
                styled,
                color_formula: None,
            },
            active,
        )?;
        self.submit_styled_async(job, out_kind, (dst_w, dst_h), styled)
            .await
    }

    /// Attempt GPU-accelerated `Terrarium` / `TerrainRgb` / `Contours` tile rendering (non-blocking async coalesced).
    /// Pass `source_id = None` for derived planes (e.g. band-math outputs) that have no
    /// `(cog_id, ifd_idx, band0)` slab-cache identity.
    pub async fn try_render_terrain<const N: usize>(
        &self,
        source_id: Option<CogBandSourceId>,
        plan: &CoordPlan<N>,
        src: &BandSource<'_>,
        terrain: TerrainOutputParams,
    ) -> Option<Bytes> {
        let coords = BboxCoordSource::from_coord_plan(plan);
        let (active, _guard) = self.enter_in_flight();
        let cache_key = source_id.and_then(|id| {
            source_slab_key(id.cog_id, id.ifd_idx, DecodeMask::Apply, id.band0, src)
        });
        let (job, dst_w, dst_h) =
            self.prepare_bbox_terrain(cache_key, coords, src, terrain, active)?;
        self.submit_rgba_async(job, dst_w, dst_h, terrain.format, true)
            .await
    }

    /// Attempt GPU-accelerated VRAM-only `ExprVM -> Terrain` tile rendering (non-blocking async coalesced).
    pub(crate) async fn try_render_terrain_from_expr<const N: usize>(
        &self,
        cache_key: Option<MultiBandSlabKey>,
        plan: &CoordPlan<N>,
        srcs: &[BandSource<'_>],
        prog: &ExprProgram,
        terrain: TerrainOutputParams,
    ) -> Option<Bytes> {
        let coords = BboxCoordSource::from_coord_plan(plan);
        let (active, _guard) = self.enter_in_flight();
        let (job, dst_w, dst_h) = self.prepare_bbox_terrain_from_expr(
            coords,
            ExprBands {
                cache_key,
                srcs,
                prog,
            },
            terrain,
            active,
        )?;
        self.submit_rgba_async(job, dst_w, dst_h, terrain.format, true)
            .await
    }

    pub async fn try_render_spectral<const N: usize>(
        &self,
        source_id: CogMultiBandSourceId<'_>,
        plan: &CoordPlan<N>,
        srcs: &[BandSource<'_>],
        expr: SpectralExpr,
        style: &SingleBandStyle,
    ) -> Option<Bytes> {
        let instrs = Self::compile_spectral_to_gpu(expr)?;
        let coords = BboxCoordSource::from_coord_plan(plan);
        let cache_key = Self::multiband_key(
            source_id.cog_id,
            source_id.ifd_idx,
            DecodeMask::Apply,
            source_id.bands_1based,
            srcs,
        );
        let (active, _guard) = self.enter_in_flight();
        let out = StyledOutput {
            style,
            rgb_lut: &style.colormap.lut().rgb,
            return_mask: true,
        };
        let (job, out_kind, dst_w, dst_h) =
            self.prepare_bbox_instrs(cache_key, coords, srcs, &instrs, out, active)?;
        self.submit_styled_async(job, out_kind, (dst_w, dst_h), out)
            .await
    }

    /// Attempt GPU-accelerated multi-band `ExprProgram` tile rendering (non-blocking async coalesced).
    pub async fn try_render_expr<const N: usize>(
        &self,
        cog_id: u64,
        ifd_idx: usize,
        plan: &CoordPlan<N>,
        srcs: &[BandSource<'_>],
        prog: &ExprProgram,
        style: &SingleBandStyle,
    ) -> Option<Bytes> {
        let instrs = Self::compile_expr_to_gpu(prog).ok()?;
        let coords = BboxCoordSource::from_coord_plan(plan);
        let cache_key =
            Self::multiband_key(cog_id, ifd_idx, DecodeMask::Apply, &prog.used_bands, srcs);
        let (active, _guard) = self.enter_in_flight();
        let out = StyledOutput {
            style,
            rgb_lut: &style.colormap.lut().rgb,
            return_mask: true,
        };
        let (job, out_kind, dst_w, dst_h) =
            self.prepare_bbox_instrs(cache_key, coords, srcs, &instrs, out, active)?;
        self.submit_styled_async(job, out_kind, (dst_w, dst_h), out)
            .await
    }

    /// Attempt GPU-accelerated 3-band RGB tile rendering (non-blocking async coalesced).
    pub async fn try_render_rgb<const N: usize>(
        &self,
        cog_id: u64,
        ifd_idx: usize,
        bands_1based: [u16; 3],
        plan: &CoordPlan<N>,
        srcs: &[BandSource<'_>; 3],
        style: &RgbStyle,
    ) -> Option<Bytes> {
        let coords = BboxCoordSource::from_coord_plan(plan);
        let cache_key =
            Self::multiband_key(cog_id, ifd_idx, DecodeMask::Apply, &bands_1based, srcs);
        let (active, _guard) = self.enter_in_flight();
        let (job, dst_w, dst_h) = self.prepare_bbox_rgb(
            cache_key,
            coords,
            srcs,
            RgbRenderOpts {
                style,
                lupton: None,
                color_formula: None,
            },
            active,
        )?;
        self.submit_rgba_async(job, dst_w, dst_h, style.format, true)
            .await
    }

    /// Attempt GPU-accelerated 3-band Lupton `asinh` RGB tile rendering.
    pub async fn try_render_lupton_rgb<const N: usize>(
        &self,
        source_id: CogMultiBandSourceId<'_>,
        plan: &CoordPlan<N>,
        srcs: &[BandSource<'_>; 3],
        params: &LuptonParams,
        resample: ResampleMode,
        format: OutputFormat,
    ) -> Option<Bytes> {
        let coords = BboxCoordSource::from_coord_plan(plan);
        let cache_key = Self::multiband_key(
            source_id.cog_id,
            source_id.ifd_idx,
            DecodeMask::Apply,
            source_id.bands_1based,
            srcs,
        );
        let style = RgbStyle {
            rescale_min: params.minimum,
            rescale_max: [0.0; 3],
            resample,
            format,
        };
        let (active, _guard) = self.enter_in_flight();
        let (job, dst_w, dst_h) = self.prepare_bbox_rgb(
            cache_key,
            coords,
            srcs,
            RgbRenderOpts {
                style: &style,
                lupton: Some(params),
                color_formula: None,
            },
            active,
        )?;
        self.submit_rgba_async(job, dst_w, dst_h, format, true).await
    }

    /// Attempt 3D micro-batched GPU single-band rendering of `K >= 2` separable tiles sharing the
    /// same source slab in ONE GPU dispatch and ONE readback, amortizing the dispatch floor
    /// (~1.5 ms Metal / ~50–240 µs Vulkan) across the entire viewport batch.
    pub fn try_render_single_band_batch(
        &self,
        source_id: CogBandSourceId,
        tile_size: usize,
        tile_uvs: &[(&[f32], &[f32])],
        src: &BandSource<'_>,
        style: &SingleBandStyle,
    ) -> Option<Vec<Bytes>> {
        let batch_size = tile_uvs.len();
        if batch_size < 2 || tile_size == 0 || !tile_size.is_multiple_of(4) {
            return None;
        }
        // Every tile in the batch must stay within the GPU widened-scale limit.
        let mut gpu_mode = None;
        for &(u, v) in tile_uvs {
            gpu_mode = Some(map_resample_on_widened(
                style.resample,
                &BboxCoordSource::Separable { u, v },
            )?);
        }
        let gpu_mode = gpu_mode?;
        let out_kind = match style.format {
            OutputFormat::Png => GpuPixelOutput::IndexedU8,
            OutputFormat::Webp { .. } | OutputFormat::Jpeg { .. } | OutputFormat::RawRgba => {
                GpuPixelOutput::Rgba8
            }
            _ => return None,
        };

        let key = source_slab_key(
            source_id.cog_id,
            source_id.ifd_idx,
            DecodeMask::Apply,
            source_id.band0,
            src,
        );
        let warm_slab = key.and_then(|k| self.slab_cache.get(&k));
        let upload_bytes = Self::estimate_upload_bytes(&warm_slab, src);
        let per_tile_bytes = match out_kind {
            GpuPixelOutput::IndexedU8 => tile_size * tile_size,
            GpuPixelOutput::Rgba8 => tile_size * tile_size * 4,
        };
        if !self.decide_gpu(&DispatchRequest {
            op: gpu_mode.to_policy_op(),
            dst_pixels: tile_size * tile_size,
            upload_bytes,
            readback_bytes: per_tile_bytes.saturating_mul(batch_size),
            batch_size,
            in_flight: self.in_flight.load(Ordering::Relaxed) / 32,
        }) {
            return None;
        }

        self.in_flight.fetch_add(1, Ordering::Relaxed);
        let _guard = InFlightGuard(&self.in_flight);

        let (slab, base_col, base_row) = self.resolve_source_slab(key, warm_slab, src)?;
        let bc = base_col as f32;
        let br = base_row as f32;
        let mut local_u: Vec<Vec<f32>> = Vec::with_capacity(batch_size);
        let mut local_v: Vec<Vec<f32>> = Vec::with_capacity(batch_size);
        for &(u, v) in tile_uvs {
            if u.len() != tile_size || v.len() != tile_size {
                return None;
            }
            local_u.push(u.iter().map(|&x| x - bc).collect());
            local_v.push(v.iter().map(|&y| y - br).collect());
        }
        let slices: Vec<TileCoordSlice<'_>> = local_u
            .iter()
            .zip(local_v.iter())
            .map(|(u, v)| TileCoordSlice {
                u_coords: u.as_slice(),
                v_coords: v.as_slice(),
            })
            .collect();

        let lut = style.colormap.lut();
        let lut_u32 = pack_rgb_lut(&lut.rgb);
        let raw = self.map_gpu_result(
            self.lock_or_fallback(&self.batcher)?.render_batch(
                &slab,
                &slices,
                BatchRenderOptions {
                    mode: gpu_mode,
                    rescale_min: style.rescale_min,
                    rescale_max: style.rescale_max,
                    lut_rgba_u32: &lut_u32,
                    output: out_kind,
                },
            ),
        )?;

        if raw.len() != per_tile_bytes * batch_size {
            return None;
        }

        let mut out = Vec::with_capacity(batch_size);
        match out_kind {
            GpuPixelOutput::IndexedU8 => {
                for i in 0..batch_size {
                    let chunk = &raw[i * per_tile_bytes..(i + 1) * per_tile_bytes];
                    out.push(encode_indexed_u8_png(chunk, tile_size as u32, tile_size as u32, &lut.rgb));
                }
            }
            GpuPixelOutput::Rgba8 => {
                if style.format == OutputFormat::RawRgba {
                    let shared = Bytes::from(raw);
                    for i in 0..batch_size {
                        out.push(shared.slice(i * per_tile_bytes..(i + 1) * per_tile_bytes));
                    }
                } else {
                    for i in 0..batch_size {
                        let chunk = &raw[i * per_tile_bytes..(i + 1) * per_tile_bytes];
                        out.push(encode_rgba_tile(chunk, tile_size as u32, false, style.format));
                    }
                }
            }
        }
        Some(out)
    }

    /// Attempt GPU-accelerated 2-band Dual-Pol SAR False-Color RGB (`[VV_dB, VH_dB, VV_dB - VH_dB]`)
    /// tile rendering (non-blocking async coalesced).
    pub async fn try_render_sar_rgb<const N: usize>(
        &self,
        cog_id: u64,
        ifd_idx: usize,
        bands_1based: [u16; 2],
        plan: &CoordPlan<N>,
        srcs: &[BandSource<'_>; 2],
        style: &RgbStyle,
    ) -> Option<Bytes> {
        let coords = BboxCoordSource::from_coord_plan(plan);
        let cache_key =
            Self::multiband_key(cog_id, ifd_idx, DecodeMask::Apply, &bands_1based, srcs);
        let (active, _guard) = self.enter_in_flight();
        let (job, dst_w, dst_h) = self.prepare_bbox_sar_rgb(
            cache_key,
            coords,
            srcs,
            RgbRenderOpts {
                style,
                lupton: None,
                color_formula: None,
            },
            active,
        )?;
        self.submit_rgba_async(job, dst_w, dst_h, style.format, true)
            .await
    }
}
