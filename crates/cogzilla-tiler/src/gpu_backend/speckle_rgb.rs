//! Speckle filter, RGB, Lupton RGB, SAR RGB, pansharpen, and expr-RGB GPU rendering.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_gpu::{
    CoalescedJob, CoalescedOutput, DispatchRequest, GpuBandStats, GpuColorFormula,
    GpuColormapMode, GpuOp, GpuPixelOutput, GpuSpecklePost,
    MultiBandSlabKey, OwnedCoordPlan, pack_rgb_lut,
};
use cogzilla_kernel::{
    BandSource, ColorFormula, ExprProgram,
    LuptonParams, OutputFormat, PansharpenParams, ResampleMode, RgbStyle, SingleBandStyle,
    SpeckleAlgorithm, SpectralExpr,
};

use super::*;

impl GpuBackend {
    pub(super) fn translate_speckle_post(post: Option<SpectralExpr>) -> Option<GpuSpecklePost> {
        match post {
            None => Some(GpuSpecklePost::None),
            Some(SpectralExpr::SarRgb) => Some(GpuSpecklePost::SarRgb),
            Some(expr) => Some(GpuSpecklePost::Expr(Self::compile_spectral_to_gpu(expr)?)),
        }
    }

    pub(super) fn speckle_out_channels(num_bands: usize, post: Option<SpectralExpr>) -> usize {
        if matches!(post, Some(SpectralExpr::SarRgb)) || (post.is_none() && num_bands >= 3) {
            3
        } else if post.is_none() {
            num_bands
        } else {
            1
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_bbox_speckle_lut(
        &self,
        cache_key: Option<MultiBandSlabKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>],
        algorithm: SpeckleAlgorithm,
        post: Option<SpectralExpr>,
        style: &SingleBandStyle,
        rgb_lut: &[[u8; 3]; 256],
        return_mask: bool,
        active: usize,
    ) -> Option<(CoalescedJob, GpuPixelOutput, usize, usize)> {
        let gpu_mode = map_resample_on(style.resample, &coords)?;
        let (dst_w, dst_h, coord_upload_bytes) = coords.dims_and_upload_bytes()?;
        if dst_w == 0
            || dst_h == 0
            || srcs.is_empty()
            || srcs.len() > 8
            || Self::speckle_out_channels(srcs.len(), post) != 1
        {
            return None;
        }
        let gpu_post = Self::translate_speckle_post(post)?;
        let out_kind = styled_pixel_output(style.format, return_mask, false)?;
        let readback_bytes = match out_kind {
            GpuPixelOutput::IndexedU8 => dst_w * dst_h,
            GpuPixelOutput::Rgba8 => dst_w * dst_h * 4,
        };
        let (slab, base_col, base_row) = self.gate_and_resolve_multiband(
            cache_key,
            srcs,
            GpuOp::SpeckleWindowed,
            dst_w * dst_h * srcs.len(),
            coord_upload_bytes,
            readback_bytes,
            active,
        )?;
        let plan = to_owned_plan(coords, base_col as f32, base_row as f32);
        Some((
            CoalescedJob::Speckle {
                slab,
                plan,
                mode: gpu_mode,
                alg: algorithm,
                post: gpu_post,
                rescale_min: [style.rescale_min; 3],
                rescale_max: [style.rescale_max; 3],
                lut_u32: pack_rgb_lut(rgb_lut),
                formula: GpuColorFormula {
                    rgb_lut: None,
                    saturation: None,
                },
                output: out_kind.into(),
            },
            out_kind,
            dst_w,
            dst_h,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_bbox_speckle_rgb(
        &self,
        cache_key: Option<MultiBandSlabKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>],
        algorithm: SpeckleAlgorithm,
        post: Option<SpectralExpr>,
        style: &RgbStyle,
        color_formula: Option<&ColorFormula>,
        active: usize,
    ) -> Option<(CoalescedJob, usize, usize)> {
        let gpu_mode = map_resample_on(style.resample, &coords)?;
        let (dst_w, dst_h, coord_upload_bytes) = coords.dims_and_upload_bytes()?;
        let out_ch = Self::speckle_out_channels(srcs.len(), post);
        if dst_w == 0
            || dst_h == 0
            || srcs.is_empty()
            || srcs.len() > 8
            || out_ch != 3
            || !is_rgba_format(style.format)
        {
            return None;
        }
        let gpu_post = Self::translate_speckle_post(post)?;
        let gpu_formula = Self::translate_color_formula(color_formula)?;
        let (slab, base_col, base_row) = self.gate_and_resolve_multiband(
            cache_key,
            srcs,
            GpuOp::SpeckleWindowed,
            dst_w * dst_h * srcs.len(),
            coord_upload_bytes,
            dst_w * dst_h * 4,
            active,
        )?;
        let plan = to_owned_plan(coords, base_col as f32, base_row as f32);
        Some((
            CoalescedJob::Speckle {
                slab,
                plan,
                mode: gpu_mode,
                alg: algorithm,
                post: gpu_post,
                rescale_min: style.rescale_min,
                rescale_max: style.rescale_max,
                lut_u32: [0u32; 256],
                formula: gpu_formula,
                output: CoalescedOutput::Rgba8,
            },
            dst_w,
            dst_h,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_bbox_speckle_f32(
        &self,
        cache_key: Option<MultiBandSlabKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>],
        algorithm: SpeckleAlgorithm,
        post: Option<SpectralExpr>,
        resample: ResampleMode,
        active: usize,
    ) -> Option<(CoalescedJob, usize, usize)> {
        let gpu_mode = map_resample_on(resample, &coords)?;
        let (dst_w, dst_h, coord_upload_bytes) = coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 || srcs.is_empty() || srcs.len() > 8 {
            return None;
        }
        let gpu_post = Self::translate_speckle_post(post)?;
        let out_ch = Self::speckle_out_channels(srcs.len(), post);
        let (slab, base_col, base_row) = self.gate_and_resolve_multiband(
            cache_key,
            srcs,
            GpuOp::SpeckleWindowed,
            dst_w * dst_h * srcs.len(),
            coord_upload_bytes,
            dst_w * dst_h * out_ch * 4,
            active,
        )?;
        let plan = to_owned_plan(coords, base_col as f32, base_row as f32);
        Some((
            CoalescedJob::Speckle {
                slab,
                plan,
                mode: gpu_mode,
                alg: algorithm,
                post: gpu_post,
                rescale_min: [0.0; 3],
                rescale_max: [1.0; 3],
                lut_u32: [0u32; 256],
                formula: GpuColorFormula {
                    rgb_lut: None,
                    saturation: None,
                },
                output: CoalescedOutput::RawF32,
            },
            dst_w,
            dst_h,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_render_bbox_speckle_with_lut(
        &self,
        cache_key: Option<MultiBandSlabKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>],
        algorithm: SpeckleAlgorithm,
        post: Option<SpectralExpr>,
        style: &SingleBandStyle,
        rgb_lut: &[[u8; 3]; 256],
        return_mask: bool,
    ) -> Option<Bytes> {
        let (active, _guard) = self.enter_in_flight();
        let (job, out_kind, dst_w, dst_h) = self.prepare_bbox_speckle_lut(
            cache_key, coords, srcs, algorithm, post, style, rgb_lut, return_mask, active,
        )?;
        self.submit_styled(job, out_kind, dst_w, dst_h, style, rgb_lut, return_mask)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_render_bbox_speckle_rgb(
        &self,
        cache_key: Option<MultiBandSlabKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>],
        algorithm: SpeckleAlgorithm,
        post: Option<SpectralExpr>,
        style: &RgbStyle,
        color_formula: Option<&ColorFormula>,
        return_mask: bool,
    ) -> Option<Bytes> {
        let (active, _guard) = self.enter_in_flight();
        let (job, dst_w, dst_h) = self.prepare_bbox_speckle_rgb(
            cache_key,
            coords,
            srcs,
            algorithm,
            post,
            style,
            color_formula,
            active,
        )?;
        self.submit_rgba(job, dst_w, dst_h, style.format, return_mask)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_render_bbox_speckle_f32(
        &self,
        cache_key: Option<MultiBandSlabKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>],
        algorithm: SpeckleAlgorithm,
        post: Option<SpectralExpr>,
        resample: ResampleMode,
    ) -> Option<Bytes> {
        let (active, _guard) = self.enter_in_flight();
        let (job, _dst_w, _dst_h) = self.prepare_bbox_speckle_f32(
            cache_key, coords, srcs, algorithm, post, resample, active,
        )?;
        let raw = self.coalescer.submit(job).ok()?;
        Some(Bytes::from(raw))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_render_bbox_speckle_stats(
        &self,
        cache_key: Option<MultiBandSlabKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>],
        algorithm: SpeckleAlgorithm,
        post: Option<SpectralExpr>,
        resample: ResampleMode,
        num_bins: usize,
        hist_range: Option<(f64, f64)>,
        percentiles: &[f64],
    ) -> Option<GpuBandStats> {
        let gpu_mode = map_resample_on(resample, &coords)?;
        let (dst_w, dst_h, _) = coords.dims_and_upload_bytes()?;
        if dst_w == 0
            || dst_h == 0
            || srcs.is_empty()
            || srcs.len() > 8
            || Self::speckle_out_channels(srcs.len(), post) != 1
            || dst_w.saturating_mul(dst_h) < self.fused_stats_min_pixels()
        {
            return None;
        }
        let gpu_post = Self::translate_speckle_post(post)?;
        let warm_slab = cache_key.and_then(|k| self.multi_slab_cache.get(&k));
        let (_active, _guard) = self.enter_in_flight();
        let (slab, base_col, base_row) = self.resolve_multiband_slab(cache_key, warm_slab, srcs)?;
        let plan = to_owned_plan(coords, base_col as f32, base_row as f32);
        self.submit_fused_stats(
            CoalescedJob::Speckle {
                slab,
                plan,
                mode: gpu_mode,
                alg: algorithm,
                post: gpu_post,
                rescale_min: [0.0; 3],
                rescale_max: [1.0; 3],
                lut_u32: [0u32; 256],
                formula: GpuColorFormula {
                    rgb_lut: None,
                    saturation: None,
                },
                output: CoalescedOutput::RawF32,
            },
            dst_w * dst_h,
            num_bins,
            hist_range,
            percentiles,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_bbox_rgb(
        &self,
        cache_key: Option<MultiBandSlabKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>; 3],
        style: &RgbStyle,
        lupton: Option<&LuptonParams>,
        color_formula: Option<&ColorFormula>,
        active: usize,
    ) -> Option<(CoalescedJob, usize, usize)> {
        let gpu_mode = map_resample_on(style.resample, &coords)?;
        let gpu_formula = Self::translate_color_formula(color_formula)?;
        let (dst_w, dst_h, coord_upload_bytes) = coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 || !is_rgba_format(style.format) {
            return None;
        }
        let (slab, base_col, base_row) = self.gate_and_resolve_multiband(
            cache_key,
            srcs,
            multiband_policy_op(gpu_mode),
            dst_w * dst_h,
            coord_upload_bytes,
            dst_w * dst_h * 4,
            active,
        )?;
        let plan = to_owned_plan(coords, base_col as f32, base_row as f32);
        let (rescale_min, rescale_max, lupton_pair) = match lupton {
            Some(lp) => (lp.minimum, [0.0; 3], Some([lp.q, lp.stretch])),
            None => (style.rescale_min, style.rescale_max, None),
        };
        Some((
            CoalescedJob::Rgb {
                slab,
                plan,
                mode: gpu_mode,
                rescale_min,
                rescale_max,
                nodata_fill: [
                    srcs[0].nodata_fill(),
                    srcs[1].nodata_fill(),
                    srcs[2].nodata_fill(),
                ],
                formula: gpu_formula,
                lupton: lupton_pair,
                output: CoalescedOutput::Rgba8,
            },
            dst_w,
            dst_h,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_render_bbox_lupton_rgb_f32(
        &self,
        cache_key: Option<MultiBandSlabKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>; 3],
        params: &LuptonParams,
        resample: ResampleMode,
    ) -> Option<Bytes> {
        let gpu_mode = map_resample_on(resample, &coords)?;
        let (dst_w, dst_h, coord_upload_bytes) = coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 {
            return None;
        }
        let (active, _guard) = self.enter_in_flight();
        let (slab, base_col, base_row) = self.gate_and_resolve_multiband(
            cache_key,
            srcs,
            multiband_policy_op(gpu_mode),
            dst_w * dst_h,
            coord_upload_bytes,
            dst_w * dst_h * 12,
            active,
        )?;
        let plan = to_owned_plan(coords, base_col as f32, base_row as f32);
        let raw = self
            .coalescer
            .submit(CoalescedJob::Rgb {
                slab,
                plan,
                mode: gpu_mode,
                rescale_min: params.minimum,
                rescale_max: [0.0; 3],
                nodata_fill: [
                    srcs[0].nodata_fill(),
                    srcs[1].nodata_fill(),
                    srcs[2].nodata_fill(),
                ],
                formula: GpuColorFormula {
                    rgb_lut: None,
                    saturation: None,
                },
                lupton: Some([params.q, params.stretch]),
                output: CoalescedOutput::RawF32,
            })
            .ok()?;
        Some(Bytes::from(raw))
    }

    /// Dual-`CoordPlan` GPU pansharpening across `(ms_coords, ms_srcs)` (`3..=4` bands) and
    /// independent `(pan_coords, pan_src)` (`1` PAN band), supporting visual (`Rgba8`/`Jpeg`) and
    /// 3-plane planar `RawF32` / `.npy` outputs in a single `CommandEncoder`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_render_pansharpen_dual(
        &self,
        ms_cache_key: Option<MultiBandSlabKey>,
        ms_coords: BboxCoordSource<'_>,
        ms_srcs: &[BandSource<'_>],
        pan_cog_id: u64,
        pan_ifd_idx: usize,
        pan_band0: u16,
        pan_coords: BboxCoordSource<'_>,
        pan_src: &BandSource<'_>,
        params: &PansharpenParams,
        ms_resample: ResampleMode,
        pan_resample: ResampleMode,
        rescale_min: [f32; 3],
        rescale_max: [f32; 3],
        format: OutputFormat,
        color_formula: Option<&ColorFormula>,
        return_mask: bool,
    ) -> Option<Bytes> {
        let expected_ms = if params.has_nir { 4 } else { 3 };
        if ms_srcs.len() != expected_ms {
            return None;
        }
        let ms_mode = map_resample_on(ms_resample, &ms_coords)?;
        let pan_mode = map_resample_on(pan_resample, &pan_coords)?;
        let (dst_w, dst_h, ms_coord_bytes) = ms_coords.dims_and_upload_bytes()?;
        let (pan_w, pan_h, pan_coord_bytes) = pan_coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 || dst_w != pan_w || dst_h != pan_h {
            return None;
        }
        let is_float = matches!(format, OutputFormat::RawF32 | OutputFormat::Npy);
        if !is_float && !is_rgba_format(format) {
            return None;
        }
        let gpu_formula = if is_float {
            GpuColorFormula {
                rgb_lut: None,
                saturation: None,
            }
        } else {
            Self::translate_color_formula(color_formula)?
        };

        let (active, _guard) = self.enter_in_flight();
        let warm_ms = ms_cache_key.and_then(|k| self.multi_slab_cache.get(&k));
        let pan_key = source_slab_key(pan_cog_id, pan_ifd_idx, pan_band0, pan_src);
        let warm_pan = pan_key.and_then(|k| self.slab_cache.get(&k));
        let ms_upload: usize = if warm_ms.is_some() {
            0
        } else {
            ms_srcs
                .iter()
                .map(|s| Self::estimate_upload_bytes(&None, s))
                .sum()
        };
        let pan_upload = Self::estimate_upload_bytes(&warm_pan, pan_src);
        let readback_bytes = if is_float {
            dst_w * dst_h * 12
        } else if self.fused_jpeg_quality(dst_w, dst_h, format).is_some() {
            dst_w.div_ceil(16) * dst_h.div_ceil(16) * 192 * 4
        } else {
            dst_w * dst_h * 4
        };
        let decision = self.policy.decide(&DispatchRequest {
            op: GpuOp::Pansharpen,
            dst_pixels: dst_w * dst_h,
            upload_bytes: ms_upload + pan_upload + ms_coord_bytes + pan_coord_bytes,
            readback_bytes,
            batch_size: active.min(32),
            in_flight: (active - 1) / 32,
        });
        if !decision.use_gpu {
            return None;
        }

        let (ms_slab, ms_bc, ms_br) = self.resolve_multiband_slab(ms_cache_key, warm_ms, ms_srcs)?;
        let (pan_slab, pan_bc, pan_br) = self.resolve_source_slab(pan_key, warm_pan, pan_src)?;
        let ms_plan = to_owned_plan(ms_coords, ms_bc as f32, ms_br as f32);
        let pan_plan = to_owned_plan(pan_coords, pan_bc as f32, pan_br as f32);
        let job = CoalescedJob::Pansharpen {
            ms_slab,
            ms_plan: Box::new(ms_plan),
            ms_mode,
            pan_slab,
            pan_plan: Box::new(pan_plan),
            pan_mode,
            params: *params,
            rescale_min,
            rescale_max,
            formula: gpu_formula,
            output: if is_float {
                CoalescedOutput::RawF32
            } else {
                CoalescedOutput::Rgba8
            },
        };
        if is_float {
            let raw = self.coalescer.submit(job).ok()?;
            Some(Bytes::from(raw))
        } else {
            self.submit_rgba(job, dst_w, dst_h, format, return_mask)
        }
    }


    /// Evaluate Lupton `asinh` RGB stretch on already-sampled 3-band `f32` planes (used by
    /// `multi_asset` mixed-grid composites for both visual and `.npy`/`.f32` outputs).
    #[allow(clippy::too_many_arguments)]
    pub fn try_eval_lupton_rgb_planes(
        &self,
        planes: [&[f32]; 3],
        w: usize,
        h: usize,
        params: &LuptonParams,
        format: OutputFormat,
        color_formula: Option<&ColorFormula>,
        return_mask: bool,
    ) -> Option<Bytes> {
        let is_float = matches!(format, OutputFormat::RawF32 | OutputFormat::Npy);
        if w == 0 || h == 0 || (!is_float && !is_rgba_format(format)) {
            return None;
        }
        let npix = w.checked_mul(h)?;
        if planes.iter().any(|p| p.len() < npix) {
            return None;
        }
        let gpu_formula = if is_float {
            GpuColorFormula {
                rgb_lut: None,
                saturation: None,
            }
        } else {
            Self::translate_color_formula(color_formula)?
        };
        let (active, _guard) = self.enter_in_flight();
        let readback_bytes = if is_float { npix * 12 } else { npix * 4 };
        let decision = self.policy.decide(&DispatchRequest {
            op: GpuOp::FusedColormapBilinear,
            dst_pixels: npix,
            upload_bytes: npix * 12 + (w + h) * 4,
            readback_bytes,
            batch_size: active.min(32),
            in_flight: (active - 1) / 32,
        });
        if !decision.use_gpu {
            return None;
        }
        let slab = Arc::new(
            cogzilla_gpu::GpuMultiBandSlab::upload_bands(
                &self.ctx.device,
                &planes,
                w as u32,
                h as u32,
                w as u32,
            )
            .ok()?,
        );
        let plan = OwnedCoordPlan::Separable1D {
            u: (0..w).map(|x| x as f32).collect(),
            v: (0..h).map(|y| y as f32).collect(),
        };
        let job = CoalescedJob::Rgb {
            slab,
            plan,
            mode: GpuColormapMode::Nearest,
            rescale_min: params.minimum,
            rescale_max: [0.0; 3],
            nodata_fill: [0.0; 3],
            formula: gpu_formula,
            lupton: Some([params.q, params.stretch]),
            output: if is_float {
                CoalescedOutput::RawF32
            } else {
                CoalescedOutput::Rgba8
            },
        };
        if is_float {
            let raw = self.coalescer.submit(job).ok()?;
            Some(Bytes::from(raw))
        } else {
            self.submit_rgba(job, w, h, format, return_mask)
        }
    }

    /// Attempt GPU-accelerated 3-band RGB rendering (with optional fused `ColorFormula`:
    /// Gamma/Sigmoidal LUT + CIE LCH Saturation) for arbitrary `BboxCoordSource`
    /// (`Separable`, `Grid2D`, or `Exact2D` for `/cog/preview`, `/cog/bbox`, `/cog/feature`, and tiles).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_render_bbox_rgb(
        &self,
        cache_key: Option<MultiBandSlabKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>; 3],
        style: &RgbStyle,
        color_formula: Option<&ColorFormula>,
        return_mask: bool,
    ) -> Option<Bytes> {
        let (active, _guard) = self.enter_in_flight();
        let (job, dst_w, dst_h) =
            self.prepare_bbox_rgb(cache_key, coords, srcs, style, None, color_formula, active)?;
        self.submit_rgba(job, dst_w, dst_h, style.format, return_mask)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_render_bbox_lupton_rgb(
        &self,
        cache_key: Option<MultiBandSlabKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>; 3],
        params: &LuptonParams,
        resample: ResampleMode,
        format: OutputFormat,
        color_formula: Option<&ColorFormula>,
        return_mask: bool,
    ) -> Option<Bytes> {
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
            &style,
            Some(params),
            color_formula,
            active,
        )?;
        self.submit_rgba(job, dst_w, dst_h, format, return_mask)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_bbox_sar_rgb(
        &self,
        cache_key: Option<MultiBandSlabKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>; 2],
        style: &RgbStyle,
        color_formula: Option<&ColorFormula>,
        active: usize,
    ) -> Option<(CoalescedJob, usize, usize)> {
        let gpu_mode = map_resample_on(style.resample, &coords)?;
        let gpu_formula = Self::translate_color_formula(color_formula)?;
        let (dst_w, dst_h, coord_upload_bytes) = coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 || !is_rgba_format(style.format) {
            return None;
        }
        let (slab, base_col, base_row) = self.gate_and_resolve_multiband(
            cache_key,
            srcs,
            multiband_policy_op(gpu_mode),
            dst_w * dst_h,
            coord_upload_bytes,
            dst_w * dst_h * 4,
            active,
        )?;
        let plan = to_owned_plan(coords, base_col as f32, base_row as f32);
        Some((
            CoalescedJob::SarRgb {
                slab,
                plan,
                mode: gpu_mode,
                rescale_min: style.rescale_min,
                rescale_max: style.rescale_max,
                formula: gpu_formula,
            },
            dst_w,
            dst_h,
        ))
    }

    /// Attempt GPU-accelerated Dual-Pol SAR False-Color RGB (with optional fused `ColorFormula`
    /// and `GpuMultiBandCache`) for `/cog/preview`, `/cog/bbox`, `/cog/feature`, and tiles.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_render_bbox_sar_rgb(
        &self,
        cache_key: Option<MultiBandSlabKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>; 2],
        style: &RgbStyle,
        color_formula: Option<&ColorFormula>,
        return_mask: bool,
    ) -> Option<Bytes> {
        let (active, _guard) = self.enter_in_flight();
        let (job, dst_w, dst_h) =
            self.prepare_bbox_sar_rgb(cache_key, coords, srcs, style, color_formula, active)?;
        self.submit_rgba(job, dst_w, dst_h, style.format, return_mask)
    }

    /// Attempt GPU-accelerated 3-expression `CustomExprRgb` rendering (with optional fused
    /// `ColorFormula` and `GpuMultiBandCache`) for `/cog/preview`, `/cog/bbox`, `/cog/crop`,
    /// and `/cog/feature`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_render_bbox_expr_rgb(
        &self,
        cache_key: Option<MultiBandSlabKey>,
        coords: BboxCoordSource<'_>,
        unique_bands: &[u16],
        srcs: &[BandSource<'_>],
        progs: &[ExprProgram; 3],
        style: &RgbStyle,
        color_formula: Option<&ColorFormula>,
        return_mask: bool,
    ) -> Option<Bytes> {
        let gpu_mode = map_resample_on(style.resample, &coords)?;
        let gpu_formula = Self::translate_color_formula(color_formula)?;
        let (instrs, lens) = Self::compile_expr_rgb_to_gpu(progs, unique_bands)?;
        let (dst_w, dst_h, coord_upload_bytes) = coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 || srcs.len() != unique_bands.len() || !is_rgba_format(style.format) {
            return None;
        }
        let (active, _guard) = self.enter_in_flight();
        let (slab, base_col, base_row) = self.gate_and_resolve_multiband(
            cache_key,
            srcs,
            multiband_policy_op(gpu_mode),
            dst_w * dst_h,
            coord_upload_bytes,
            dst_w * dst_h * 4,
            active,
        )?;
        let plan = to_owned_plan(coords, base_col as f32, base_row as f32);
        let job = CoalescedJob::ExprRgb {
            slab,
            plan,
            mode: gpu_mode,
            instrs,
            lens,
            rescale_min: style.rescale_min,
            rescale_max: style.rescale_max,
            formula: gpu_formula,
        };
        self.submit_rgba(job, dst_w, dst_h, style.format, return_mask)
    }

    /// Attempt GPU-accelerated multi-band planar `(num_bands, dst_h, dst_w)` Float32 resampling
    /// for `.npy`, Float32 `.tif`, and `.f32` scientific ML tensor cubes (`1..=8` bands).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_render_bbox_multiband_f32(
        &self,
        cache_key: Option<MultiBandSlabKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>],
        resample: ResampleMode,
    ) -> Option<Bytes> {
        let gpu_mode = map_resample_on(resample, &coords)?;
        let (dst_w, dst_h, coord_upload_bytes) = coords.dims_and_upload_bytes()?;
        let nb = srcs.len();
        if dst_w == 0 || dst_h == 0 || nb == 0 || nb > 8 {
            return None;
        }
        let (active, _guard) = self.enter_in_flight();
        let (slab, base_col, base_row) = self.gate_and_resolve_multiband(
            cache_key,
            srcs,
            gpu_mode.to_policy_op(),
            dst_w * dst_h * nb,
            coord_upload_bytes,
            dst_w * dst_h * nb * 4,
            active,
        )?;
        let plan = to_owned_plan(coords, base_col as f32, base_row as f32);
        let raw = self
            .coalescer
            .submit(CoalescedJob::MultiBandF32 {
                slab,
                plan,
                mode: gpu_mode,
            })
            .ok()?;
        Some(Bytes::from(raw))
    }


    /// Attempt GPU-accelerated planar `(3, dst_h, dst_w)` Float32 evaluation for 3-expression
    /// `CustomExprRgb` `.npy` / Float32 `.tif` / `.f32` exports.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_render_bbox_expr_rgb_f32(
        &self,
        cache_key: Option<MultiBandSlabKey>,
        coords: BboxCoordSource<'_>,
        unique_bands: &[u16],
        srcs: &[BandSource<'_>],
        progs: &[ExprProgram; 3],
        resample: ResampleMode,
    ) -> Option<Bytes> {
        let gpu_mode = map_resample_on(resample, &coords)?;
        let (instrs, lens) = Self::compile_expr_rgb_to_gpu(progs, unique_bands)?;
        let (dst_w, dst_h, coord_upload_bytes) = coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 || srcs.len() != unique_bands.len() {
            return None;
        }
        let (active, _guard) = self.enter_in_flight();
        let (slab, base_col, base_row) = self.gate_and_resolve_multiband(
            cache_key,
            srcs,
            multiband_policy_op(gpu_mode),
            dst_w * dst_h * 3,
            coord_upload_bytes,
            dst_w * dst_h * 3 * 4,
            active,
        )?;
        let plan = to_owned_plan(coords, base_col as f32, base_row as f32);
        let raw = self
            .coalescer
            .submit(CoalescedJob::ExprRgbF32 {
                slab,
                plan,
                mode: gpu_mode,
                instrs,
                lens,
            })
            .ok()?;
        Some(Bytes::from(raw))
    }

}
