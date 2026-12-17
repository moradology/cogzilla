//! Speckle filter, RGB, Lupton RGB, SAR RGB, pansharpen, and expr-RGB GPU rendering.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_gpu::{
    CoalescedJob, CoalescedOutput, GpuBandStats, GpuColorFormula, GpuColormapMode, GpuOp,
    GpuPixelOutput, GpuSpecklePost, OwnedCoordPlan, pack_rgb_lut,
};
use cogzilla_kernel::{
    BandSource, LuptonParams, OutputFormat, ResampleMode, RgbStyle, SpectralExpr,
};

use super::*;

struct SpeckleRenderSpec {
    rescale_min: [f32; 3],
    rescale_max: [f32; 3],
    lut_u32: [u32; 256],
    formula: GpuColorFormula,
    output: CoalescedOutput,
    readback_bpp: usize,
}

impl GpuBackend {
    #[allow(clippy::too_many_arguments)]
    fn resolve_multiband_plan(
        &self,
        cache_key: Option<MultiBandCacheKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>],
        op: GpuOp,
        pixel_mult: usize,
        readback_bpp: usize,
        active: usize,
    ) -> Option<(
        Arc<cogzilla_gpu::GpuMultiBandSlab>,
        OwnedCoordPlan,
        usize,
        usize,
    )> {
        let (dst_w, dst_h, coord_upload_bytes) = coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 {
            return None;
        }
        let (slab, base_col, base_row) = self.gate_and_resolve_multiband(
            cache_key,
            srcs,
            PolicyGate {
                op,
                dst_pixels: dst_w * dst_h * pixel_mult,
                coord_upload_bytes,
                readback_bytes: dst_w * dst_h * readback_bpp,
                active,
            },
        )?;
        let plan = to_owned_plan(
            coords,
            super::local_base(base_col, srcs[0].origin().col),
            super::local_base(base_row, srcs[0].origin().row),
        );
        Some((slab, plan, dst_w, dst_h))
    }

    #[allow(clippy::too_many_arguments)]
    fn build_speckle_job(
        &self,
        cache_key: Option<MultiBandCacheKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>],
        speckle: SpeckleFilterSpec,
        resample: ResampleMode,
        required_ch: Option<usize>,
        active: usize,
        spec: SpeckleRenderSpec,
    ) -> Option<(CoalescedJob, usize, usize)> {
        let gpu_mode = self.resolve_eligible(GpuEligibility::resample_fixed(resample, &coords))?;
        self.resolve_eligible(GpuEligibility::bands(srcs.len()))?;
        if required_ch
            .is_some_and(|req| Self::speckle_out_channels(srcs.len(), speckle.post) != req)
        {
            return None;
        }
        self.require(GpuEligibility::speckle(speckle.algorithm))?;
        let gpu_post = self.supported(Self::translate_speckle_post(speckle.post))?;
        let (slab, plan, dst_w, dst_h) = self.resolve_multiband_plan(
            cache_key,
            coords,
            srcs,
            GpuOp::SpeckleWindowed,
            srcs.len(),
            spec.readback_bpp,
            active,
        )?;
        Some((
            CoalescedJob::Speckle {
                slab,
                plan,
                mode: gpu_mode,
                alg: speckle.algorithm,
                post: gpu_post,
                rescale_min: spec.rescale_min,
                rescale_max: spec.rescale_max,
                lut_u32: spec.lut_u32,
                formula: spec.formula,
                output: spec.output,
            },
            dst_w,
            dst_h,
        ))
    }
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

    pub(super) fn prepare_bbox_speckle_lut(
        &self,
        cache_key: Option<MultiBandCacheKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>],
        speckle: SpeckleFilterSpec,
        out: StyledOutput<'_>,
        active: usize,
    ) -> Option<(CoalescedJob, GpuPixelOutput, usize, usize)> {
        let out_kind =
            styled_pixel_output_for_lut(out.style.format, out.return_mask, false, out.rgb_lut)?;
        let bpp = match out_kind {
            GpuPixelOutput::IndexedU8 => 1,
            GpuPixelOutput::Rgba8 => 4,
        };
        let (job, dst_w, dst_h) = self.build_speckle_job(
            cache_key,
            coords,
            srcs,
            speckle,
            out.style.resample,
            Some(1),
            active,
            SpeckleRenderSpec {
                rescale_min: [out.style.rescale_min; 3],
                rescale_max: [out.style.rescale_max; 3],
                lut_u32: pack_rgb_lut(out.rgb_lut),
                formula: NO_FORMULA,
                output: out_kind.into(),
                readback_bpp: bpp,
            },
        )?;
        Some((job, out_kind, dst_w, dst_h))
    }

    pub(super) fn prepare_bbox_speckle_rgb(
        &self,
        cache_key: Option<MultiBandCacheKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>],
        speckle: SpeckleFilterSpec,
        opts: RgbRenderOpts<'_>,
        active: usize,
    ) -> Option<(CoalescedJob, usize, usize)> {
        if !is_rgba_format(opts.style.format) {
            return None;
        }
        let gpu_formula =
            self.resolve_eligible(GpuEligibility::color_formula(opts.color_formula))?;
        self.build_speckle_job(
            cache_key,
            coords,
            srcs,
            speckle,
            opts.style.resample,
            Some(3),
            active,
            SpeckleRenderSpec {
                rescale_min: opts.style.rescale_min,
                rescale_max: opts.style.rescale_max,
                lut_u32: [0u32; 256],
                formula: gpu_formula,
                output: CoalescedOutput::Rgba8,
                readback_bpp: 4,
            },
        )
    }

    pub(super) fn prepare_bbox_speckle_f32(
        &self,
        cache_key: Option<MultiBandCacheKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>],
        speckle: SpeckleFilterSpec,
        resample: ResampleMode,
        active: usize,
    ) -> Option<(CoalescedJob, usize, usize)> {
        let out_ch = Self::speckle_out_channels(srcs.len(), speckle.post);
        self.build_speckle_job(
            cache_key,
            coords,
            srcs,
            speckle,
            resample,
            None,
            active,
            SpeckleRenderSpec {
                rescale_min: [0.0; 3],
                rescale_max: [1.0; 3],
                lut_u32: [0u32; 256],
                formula: NO_FORMULA,
                output: CoalescedOutput::RawF32,
                readback_bpp: out_ch * 4,
            },
        )
    }

    pub(super) fn try_render_bbox_speckle_with_lut(
        &self,
        cache_key: Option<MultiBandCacheKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>],
        speckle: SpeckleFilterSpec,
        out: StyledOutput<'_>,
    ) -> Option<Bytes> {
        let ticket = self.admit()?;
        let active = ticket.active();
        let (job, out_kind, dst_w, dst_h) =
            self.prepare_bbox_speckle_lut(cache_key, coords, srcs, speckle, out, active)?;
        self.submit_styled(job, out_kind, (dst_w, dst_h), out)
    }

    pub(super) fn try_render_bbox_speckle_rgb(
        &self,
        cache_key: Option<MultiBandCacheKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>],
        speckle: SpeckleFilterSpec,
        opts: RgbRenderOpts<'_>,
        return_mask: bool,
    ) -> Option<Bytes> {
        let ticket = self.admit()?;
        let active = ticket.active();
        let (job, dst_w, dst_h) =
            self.prepare_bbox_speckle_rgb(cache_key, coords, srcs, speckle, opts, active)?;
        self.submit_rgba(job, dst_w, dst_h, opts.style.format, return_mask)
    }

    pub(super) fn try_render_bbox_speckle_f32(
        &self,
        cache_key: Option<MultiBandCacheKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>],
        speckle: SpeckleFilterSpec,
        resample: ResampleMode,
    ) -> Option<Bytes> {
        let ticket = self.admit()?;
        let active = ticket.active();
        let (job, _dst_w, _dst_h) =
            self.prepare_bbox_speckle_f32(cache_key, coords, srcs, speckle, resample, active)?;
        let raw = self.submit_coalesced_sync(job, cogzilla_gpu::WorkClass::Auto)?;
        Some(Bytes::from(raw))
    }

    pub(super) fn try_render_bbox_speckle_stats(
        &self,
        cache_key: Option<MultiBandCacheKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>],
        speckle: SpeckleFilterSpec,
        stats: BboxStatsSpec<'_>,
    ) -> Option<GpuBandStats> {
        let gpu_mode =
            self.resolve_eligible(GpuEligibility::resample_fixed(stats.resample, &coords))?;
        let (dst_w, dst_h, _) = coords.dims_and_upload_bytes()?;
        if dst_w == 0
            || dst_h == 0
            || GpuEligibility::bands(srcs.len()).is_err()
            || Self::speckle_out_channels(srcs.len(), speckle.post) != 1
        {
            self.record_fallback(if dst_w == 0 || dst_h == 0 {
                GpuFallbackReason::InvalidDimensions
            } else {
                GpuFallbackReason::Unsupported
            });
            return None;
        }
        self.require(GpuEligibility::speckle(speckle.algorithm))?;
        self.require(GpuEligibility::sources(srcs, GpuOp::SpeckleWindowed))?;
        let gpu_post = self.supported(Self::translate_speckle_post(speckle.post))?;
        if !self.decide_deterministic_gpu(GpuOp::Stats, dst_w.saturating_mul(dst_h), 1) {
            return None;
        }
        let warm_slab = cache_key.and_then(|k| self.multi_slab_cache.get(&k.raw));
        let _ticket = self.admit()?;
        let (slab, base_col, base_row) = self.resolve_multiband_slab(cache_key, warm_slab, srcs)?;
        let plan = to_owned_plan(
            coords,
            super::local_base(base_col, srcs[0].origin().col),
            super::local_base(base_row, srcs[0].origin().row),
        );
        self.submit_fused_stats(
            CoalescedJob::Speckle {
                slab,
                plan,
                mode: gpu_mode,
                alg: speckle.algorithm,
                post: gpu_post,
                rescale_min: [0.0; 3],
                rescale_max: [1.0; 3],
                lut_u32: [0u32; 256],
                formula: NO_FORMULA,
                output: CoalescedOutput::RawF32,
            },
            dst_w * dst_h,
            stats.num_bins,
            stats.hist_range,
            stats.percentiles,
        )
    }

    pub(super) fn prepare_bbox_rgb(
        &self,
        cache_key: Option<MultiBandCacheKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>; 3],
        opts: RgbRenderOpts<'_>,
        active: usize,
    ) -> Option<(CoalescedJob, usize, usize)> {
        if !is_rgba_format(opts.style.format) {
            return None;
        }
        let gpu_mode = self.resolve_eligible(GpuEligibility::resample_widened(
            opts.style.resample,
            &coords,
        ))?;
        let gpu_formula =
            self.resolve_eligible(GpuEligibility::color_formula(opts.color_formula))?;
        let (slab, plan, dst_w, dst_h) = self.resolve_multiband_plan(
            cache_key,
            coords,
            srcs,
            GpuOp::Rgb(gpu_mode),
            1,
            4,
            active,
        )?;
        let (rescale_min, rescale_max, lupton_pair) = match opts.lupton {
            Some(lp) => (lp.minimum, [0.0; 3], Some([lp.q, lp.stretch])),
            None => (opts.style.rescale_min, opts.style.rescale_max, None),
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

    pub(super) fn prepare_bbox_lupton_rgb_f32(
        &self,
        cache_key: Option<MultiBandCacheKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>; 3],
        params: &LuptonParams,
        resample: ResampleMode,
        active: usize,
    ) -> Option<CoalescedJob> {
        let gpu_mode =
            self.resolve_eligible(GpuEligibility::resample_widened(resample, &coords))?;
        let (slab, plan, _, _) = self.resolve_multiband_plan(
            cache_key,
            coords,
            srcs,
            GpuOp::Rgb(gpu_mode),
            1,
            12,
            active,
        )?;
        Some(CoalescedJob::Rgb {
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
            formula: NO_FORMULA,
            lupton: Some([params.q, params.stretch]),
            output: CoalescedOutput::RawF32,
        })
    }

    pub(super) fn try_render_bbox_lupton_rgb_f32(
        &self,
        cache_key: Option<MultiBandCacheKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>; 3],
        params: &LuptonParams,
        resample: ResampleMode,
    ) -> Option<Bytes> {
        let ticket = self.admit()?;
        let active = ticket.active();
        let job =
            self.prepare_bbox_lupton_rgb_f32(cache_key, coords, srcs, params, resample, active)?;
        self.submit_coalesced_sync(job, cogzilla_gpu::WorkClass::Auto)
            .map(Bytes::from)
    }

    pub(super) fn prepare_pansharpen_dual(
        &self,
        req: &PansharpenDualRequest<'_>,
        active: usize,
    ) -> Option<super::PreparedGpuBboxJob> {
        if !self.ctx.is_healthy() {
            self.record_fallback(GpuFallbackReason::Unhealthy);
            return None;
        }
        self.require(GpuEligibility::pansharpen(req.params))?;
        self.require(GpuEligibility::sources(req.ms_srcs, GpuOp::Pansharpen))?;
        self.require(GpuEligibility::sources(
            std::slice::from_ref(req.pan_src),
            GpuOp::Pansharpen,
        ))?;
        let expected_ms = if req.params.has_nir { 4 } else { 3 };
        if req.ms_srcs.len() != expected_ms {
            return None;
        }
        let ms_mode = self.resolve_eligible(GpuEligibility::resample_fixed(
            req.ms_resample,
            &req.ms_coords,
        ))?;
        let pan_mode = self.resolve_eligible(GpuEligibility::resample_fixed(
            req.pan_resample,
            &req.pan_coords,
        ))?;
        let (dst_w, dst_h, ms_coord_bytes) = req.ms_coords.dims_and_upload_bytes()?;
        let (pan_w, pan_h, pan_coord_bytes) = req.pan_coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 || dst_w != pan_w || dst_h != pan_h {
            return None;
        }
        let is_float = matches!(req.format, OutputFormat::RawF32 | OutputFormat::Npy);
        if !is_float && !is_rgba_format(req.format) {
            return None;
        }
        let gpu_formula = if is_float {
            NO_FORMULA
        } else {
            self.resolve_eligible(GpuEligibility::color_formula(req.color_formula))?
        };

        let warm_ms = req
            .ms_cache_key
            .and_then(|k| self.multi_slab_cache.get(&k.raw));
        let pan_key = source_slab_key(
            req.pan_cog_id,
            req.pan_ifd_idx,
            req.pan_decode_mask,
            req.pan_band0,
            req.pan_src,
        );
        let warm_pan = pan_key.and_then(|k| self.slab_cache.get(&k.raw));
        let ms_upload: usize = if warm_ms.is_some() {
            0
        } else {
            req.ms_srcs
                .iter()
                .map(|s| Self::estimate_upload_bytes(&None, s))
                .sum()
        };
        let pan_upload = Self::estimate_upload_bytes(&warm_pan, req.pan_src);
        let readback_bytes = if is_float {
            dst_w * dst_h * 12
        } else if self.would_use_fused_jpeg(dst_w, dst_h, req.format) {
            dst_w.div_ceil(16) * dst_h.div_ceil(16) * 192 * 4
        } else {
            dst_w * dst_h * 4
        };
        if !self.decide_at_load(
            active,
            GateRequest {
                op: GpuOp::Pansharpen,
                dst_pixels: dst_w * dst_h,
                upload_bytes: ms_upload + pan_upload + ms_coord_bytes + pan_coord_bytes,
                readback_bytes,
                batch_size: active.min(IN_FLIGHT_UNIT),
            },
        ) {
            return None;
        }

        let (ms_slab, ms_bc, ms_br) =
            self.resolve_multiband_slab(req.ms_cache_key, warm_ms, req.ms_srcs)?;
        let (pan_slab, pan_bc, pan_br) =
            self.resolve_source_slab(pan_key, warm_pan, req.pan_src)?;
        let ms_plan = to_owned_plan(
            req.ms_coords,
            super::local_base(ms_bc, req.ms_srcs[0].origin().col),
            super::local_base(ms_br, req.ms_srcs[0].origin().row),
        );
        let pan_plan = to_owned_plan(
            req.pan_coords,
            super::local_base(pan_bc, req.pan_src.origin().col),
            super::local_base(pan_br, req.pan_src.origin().row),
        );
        let job = CoalescedJob::Pansharpen {
            ms_slab,
            ms_plan: Box::new(ms_plan),
            ms_mode,
            pan_slab,
            pan_plan: Box::new(pan_plan),
            pan_mode,
            params: *req.params,
            rescale_min: req.rescale_min,
            rescale_max: req.rescale_max,
            formula: gpu_formula,
            output: if is_float {
                CoalescedOutput::RawF32
            } else {
                CoalescedOutput::Rgba8
            },
        };
        let post = if is_float {
            super::PreparedGpuBboxPost::RawF32
        } else {
            super::PreparedGpuBboxPost::Rgba {
                dst_w,
                dst_h,
                format: req.format,
                return_mask: req.return_mask,
            }
        };
        Some(super::PreparedGpuBboxJob { job, post })
    }

    /// Async, class-aware dual-`CoordPlan` GPU pansharpening (#3403).
    pub(crate) async fn try_render_pansharpen_dual_async(
        &self,
        req: &PansharpenDualRequest<'_>,
        work_class: crate::gpu_types::GpuWorkClass,
        working_mem: &Arc<cogzilla_rt::WorkingMemoryBudget>,
    ) -> Option<Bytes> {
        let prepared = self.prepare_pansharpen_dual(req, self.in_flight().saturating_add(1))?;
        let completed = self
            .await_prepared_bbox_job(prepared, None, work_class, None)
            .await?;
        Some(self.finish_prepared_bbox_job(completed, working_mem))
    }

    /// Dual-`CoordPlan` GPU pansharpening across `(ms_coords, ms_srcs)` (`3..=4` bands) and
    /// independent `(pan_coords, pan_src)` (`1` PAN band), supporting visual (`Rgba8`/`Jpeg`) and
    /// 3-plane planar `RawF32` / `.npy` outputs in a single `CommandEncoder`.
    pub(crate) fn try_render_pansharpen_dual(
        &self,
        req: &PansharpenDualRequest<'_>,
    ) -> Option<Bytes> {
        let ticket = self.admit()?;
        let active = ticket.active();
        let prepared = self.prepare_pansharpen_dual(req, active)?;
        match prepared.post {
            super::PreparedGpuBboxPost::RawF32 => self
                .submit_coalesced_sync(prepared.job, cogzilla_gpu::WorkClass::Auto)
                .map(Bytes::from),
            super::PreparedGpuBboxPost::Rgba {
                dst_w,
                dst_h,
                format,
                return_mask,
            } => self.submit_rgba(prepared.job, dst_w, dst_h, format, return_mask),
            super::PreparedGpuBboxPost::StyledIndexed { .. } => None,
        }
    }

    pub(super) fn prepare_lupton_rgb_planes(
        &self,
        req: &LuptonPlanesRequest<'_>,
        active: usize,
    ) -> Option<super::PreparedGpuBboxJob> {
        if !self.ctx.is_healthy() {
            self.record_fallback(GpuFallbackReason::Unhealthy);
            return None;
        }
        let is_float = matches!(req.format, OutputFormat::RawF32 | OutputFormat::Npy);
        if req.w == 0 || req.h == 0 || (!is_float && !is_rgba_format(req.format)) {
            return None;
        }
        let npix = req.w.checked_mul(req.h)?;
        if req.planes.iter().any(|p| p.len() < npix) {
            return None;
        }
        let gpu_formula = if is_float {
            NO_FORMULA
        } else {
            self.resolve_eligible(GpuEligibility::color_formula(req.color_formula))?
        };
        self.require(GpuEligibility::lupton(&req.planes))?;
        let readback_bytes = if is_float { npix * 12 } else { npix * 4 };
        if !self.decide_at_load(
            active,
            GateRequest {
                op: GpuOp::Rgb(GpuColormapMode::Bilinear),
                dst_pixels: npix,
                upload_bytes: npix * 12 + (req.w + req.h) * 4,
                readback_bytes,
                batch_size: active.min(IN_FLIGHT_UNIT),
            },
        ) {
            return None;
        }
        let slab = Arc::new(
            self.map_gpu_result(cogzilla_gpu::GpuMultiBandSlab::upload_bands(
                &self.ctx.device,
                &req.planes,
                req.w as u32,
                req.h as u32,
                req.w as u32,
            ))?,
        );
        let plan = OwnedCoordPlan::Separable1D {
            u: (0..req.w).map(|x| x as f32).collect(),
            v: (0..req.h).map(|y| y as f32).collect(),
        };
        let job = CoalescedJob::Rgb {
            slab,
            plan,
            mode: GpuColormapMode::Nearest,
            rescale_min: req.params.minimum,
            rescale_max: [0.0; 3],
            nodata_fill: [0.0; 3],
            formula: gpu_formula,
            lupton: Some([req.params.q, req.params.stretch]),
            output: if is_float {
                CoalescedOutput::RawF32
            } else {
                CoalescedOutput::Rgba8
            },
        };
        let post = if is_float {
            super::PreparedGpuBboxPost::RawF32
        } else {
            super::PreparedGpuBboxPost::Rgba {
                dst_w: req.w,
                dst_h: req.h,
                format: req.format,
                return_mask: req.return_mask,
            }
        };
        Some(super::PreparedGpuBboxJob { job, post })
    }

    /// Async, class-aware Lupton `asinh` RGB stretch on already-sampled 3-band `f32` planes (#3403).
    pub(crate) async fn try_eval_lupton_rgb_planes_async(
        &self,
        req: &LuptonPlanesRequest<'_>,
        work_class: crate::gpu_types::GpuWorkClass,
        working_mem: &Arc<cogzilla_rt::WorkingMemoryBudget>,
    ) -> Option<Bytes> {
        let prepared = self.prepare_lupton_rgb_planes(req, self.in_flight().saturating_add(1))?;
        let completed = self
            .await_prepared_bbox_job(prepared, None, work_class, None)
            .await?;
        Some(self.finish_prepared_bbox_job(completed, working_mem))
    }

    /// Evaluate Lupton `asinh` RGB stretch on already-sampled 3-band `f32` planes (used by
    /// `multi_asset` mixed-grid composites for both visual and `.npy`/`.f32` outputs).
    pub fn try_eval_lupton_rgb_planes(&self, req: &LuptonPlanesRequest<'_>) -> Option<Bytes> {
        let ticket = self.admit()?;
        let active = ticket.active();
        let prepared = self.prepare_lupton_rgb_planes(req, active)?;
        match prepared.post {
            super::PreparedGpuBboxPost::RawF32 => self
                .submit_coalesced_sync(prepared.job, cogzilla_gpu::WorkClass::Auto)
                .map(Bytes::from),
            super::PreparedGpuBboxPost::Rgba {
                dst_w,
                dst_h,
                format,
                return_mask,
            } => self.submit_rgba(prepared.job, dst_w, dst_h, format, return_mask),
            super::PreparedGpuBboxPost::StyledIndexed { .. } => None,
        }
    }

    /// Attempt GPU-accelerated 3-band RGB rendering (with optional fused `ColorFormula`:
    /// Gamma/Sigmoidal LUT + CIE LCH Saturation) for arbitrary `BboxCoordSource`
    /// (`Separable`, `Grid2D`, or `Exact2D` for `/cog/preview`, `/cog/bbox`, `/cog/feature`, and tiles).
    pub(super) fn try_render_bbox_rgb(
        &self,
        cache_key: Option<MultiBandCacheKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>; 3],
        opts: RgbRenderOpts<'_>,
        return_mask: bool,
    ) -> Option<Bytes> {
        let ticket = self.admit()?;
        let active = ticket.active();
        let (job, dst_w, dst_h) = self.prepare_bbox_rgb(cache_key, coords, srcs, opts, active)?;
        self.submit_rgba(job, dst_w, dst_h, opts.style.format, return_mask)
    }

    pub(super) fn try_render_bbox_lupton_rgb(
        &self,
        cache_key: Option<MultiBandCacheKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>; 3],
        opts: LuptonRenderOpts<'_>,
    ) -> Option<Bytes> {
        let style = RgbStyle {
            rescale_min: opts.params.minimum,
            rescale_max: [0.0; 3],
            resample: opts.resample,
            format: opts.format,
        };
        let ticket = self.admit()?;
        let active = ticket.active();
        let (job, dst_w, dst_h) = self.prepare_bbox_rgb(
            cache_key,
            coords,
            srcs,
            RgbRenderOpts {
                style: &style,
                lupton: Some(opts.params),
                color_formula: opts.color_formula,
            },
            active,
        )?;
        self.submit_rgba(job, dst_w, dst_h, opts.format, opts.return_mask)
    }

    pub(super) fn prepare_bbox_sar_rgb(
        &self,
        cache_key: Option<MultiBandCacheKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>; 2],
        opts: RgbRenderOpts<'_>,
        active: usize,
    ) -> Option<(CoalescedJob, usize, usize)> {
        if !is_rgba_format(opts.style.format) {
            return None;
        }
        let gpu_mode =
            self.resolve_eligible(GpuEligibility::resample_fixed(opts.style.resample, &coords))?;
        let gpu_formula =
            self.resolve_eligible(GpuEligibility::color_formula(opts.color_formula))?;
        let (slab, plan, dst_w, dst_h) = self.resolve_multiband_plan(
            cache_key,
            coords,
            srcs,
            GpuOp::SarRgb(gpu_mode),
            1,
            4,
            active,
        )?;
        Some((
            CoalescedJob::SarRgb {
                slab,
                plan,
                mode: gpu_mode,
                rescale_min: opts.style.rescale_min,
                rescale_max: opts.style.rescale_max,
                formula: gpu_formula,
            },
            dst_w,
            dst_h,
        ))
    }

    /// Attempt GPU-accelerated Dual-Pol SAR False-Color RGB (with optional fused `ColorFormula`
    /// and `GpuMultiBandCache`) for `/cog/preview`, `/cog/bbox`, `/cog/feature`, and tiles.
    pub(super) fn try_render_bbox_sar_rgb(
        &self,
        cache_key: Option<MultiBandCacheKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>; 2],
        opts: RgbRenderOpts<'_>,
        return_mask: bool,
    ) -> Option<Bytes> {
        let ticket = self.admit()?;
        let active = ticket.active();
        let (job, dst_w, dst_h) =
            self.prepare_bbox_sar_rgb(cache_key, coords, srcs, opts, active)?;
        self.submit_rgba(job, dst_w, dst_h, opts.style.format, return_mask)
    }

    /// Attempt GPU-accelerated 3-expression `CustomExprRgb` rendering (with optional fused
    /// `ColorFormula` and `GpuMultiBandCache`) for `/cog/preview`, `/cog/bbox`, `/cog/crop`,
    /// and `/cog/feature`.
    pub(super) fn prepare_bbox_expr_rgb(
        &self,
        coords: BboxCoordSource<'_>,
        bands: ExprRgbBands<'_>,
        opts: RgbRenderOpts<'_>,
        active: usize,
    ) -> Option<(CoalescedJob, usize, usize)> {
        if bands.srcs.len() != bands.unique_bands.len() || !is_rgba_format(opts.style.format) {
            return None;
        }
        let gpu_mode =
            self.resolve_eligible(GpuEligibility::resample_fixed(opts.style.resample, &coords))?;
        let gpu_formula =
            self.resolve_eligible(GpuEligibility::color_formula(opts.color_formula))?;
        for prog in bands.progs {
            self.require(GpuEligibility::expr_constants(prog))?;
        }
        let (instrs, lens) = self.supported(Self::compile_expr_rgb_to_gpu(
            bands.progs,
            bands.unique_bands,
        ))?;
        self.require(GpuEligibility::expression(&instrs, bands.srcs))?;
        let (slab, plan, dst_w, dst_h) = self.resolve_multiband_plan(
            bands.cache_key,
            coords,
            bands.srcs,
            GpuOp::Expr(gpu_mode),
            1,
            4,
            active,
        )?;
        let job = CoalescedJob::ExprRgb {
            slab,
            plan,
            mode: gpu_mode,
            instrs,
            lens,
            rescale_min: opts.style.rescale_min,
            rescale_max: opts.style.rescale_max,
            formula: gpu_formula,
        };
        Some((job, dst_w, dst_h))
    }

    pub(super) fn try_render_bbox_expr_rgb(
        &self,
        coords: BboxCoordSource<'_>,
        bands: ExprRgbBands<'_>,
        opts: RgbRenderOpts<'_>,
        return_mask: bool,
    ) -> Option<Bytes> {
        let ticket = self.admit()?;
        let active = ticket.active();
        let (job, dst_w, dst_h) = self.prepare_bbox_expr_rgb(coords, bands, opts, active)?;
        self.submit_rgba(job, dst_w, dst_h, opts.style.format, return_mask)
    }

    pub(super) fn prepare_bbox_multiband_f32(
        &self,
        cache_key: Option<MultiBandCacheKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>],
        resample: ResampleMode,
        active: usize,
    ) -> Option<CoalescedJob> {
        let nb = srcs.len();
        let gpu_mode = self.resolve_eligible(GpuEligibility::resample_fixed(resample, &coords))?;
        self.resolve_eligible(GpuEligibility::bands(nb))?;
        let (slab, plan, _, _) = self.resolve_multiband_plan(
            cache_key,
            coords,
            srcs,
            gpu_mode.to_policy_op(),
            nb,
            nb * 4,
            active,
        )?;
        Some(CoalescedJob::MultiBandF32 {
            slab,
            plan,
            mode: gpu_mode,
        })
    }

    /// Attempt GPU-accelerated multi-band planar `(num_bands, dst_h, dst_w)` Float32 resampling
    /// for `.npy`, Float32 `.tif`, and `.f32` scientific ML tensor cubes (`1..=8` bands).
    pub(super) fn try_render_bbox_multiband_f32(
        &self,
        cache_key: Option<MultiBandCacheKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>],
        resample: ResampleMode,
    ) -> Option<Bytes> {
        let ticket = self.admit()?;
        let active = ticket.active();
        let job = self.prepare_bbox_multiband_f32(cache_key, coords, srcs, resample, active)?;
        self.submit_coalesced_sync(job, cogzilla_gpu::WorkClass::Auto)
            .map(Bytes::from)
    }

    pub(super) fn prepare_bbox_expr_rgb_f32(
        &self,
        coords: BboxCoordSource<'_>,
        bands: ExprRgbBands<'_>,
        resample: ResampleMode,
        active: usize,
    ) -> Option<CoalescedJob> {
        if bands.srcs.len() != bands.unique_bands.len() {
            return None;
        }
        let gpu_mode = self.resolve_eligible(GpuEligibility::resample_fixed(resample, &coords))?;
        for prog in bands.progs {
            self.require(GpuEligibility::expr_constants(prog))?;
        }
        let (instrs, lens) = self.supported(Self::compile_expr_rgb_to_gpu(
            bands.progs,
            bands.unique_bands,
        ))?;
        self.require(GpuEligibility::expression(&instrs, bands.srcs))?;
        let (slab, plan, _, _) = self.resolve_multiband_plan(
            bands.cache_key,
            coords,
            bands.srcs,
            GpuOp::Expr(gpu_mode),
            3,
            12,
            active,
        )?;
        Some(CoalescedJob::ExprRgbF32 {
            slab,
            plan,
            mode: gpu_mode,
            instrs,
            lens,
        })
    }

    /// Attempt GPU-accelerated planar `(3, dst_h, dst_w)` Float32 evaluation for 3-expression
    /// `CustomExprRgb` `.npy` / Float32 `.tif` / `.f32` exports.
    pub(super) fn try_render_bbox_expr_rgb_f32(
        &self,
        coords: BboxCoordSource<'_>,
        bands: ExprRgbBands<'_>,
        resample: ResampleMode,
    ) -> Option<Bytes> {
        let ticket = self.admit()?;
        let active = ticket.active();
        let job = self.prepare_bbox_expr_rgb_f32(coords, bands, resample, active)?;
        self.submit_coalesced_sync(job, cogzilla_gpu::WorkClass::Auto)
            .map(Bytes::from)
    }
}
