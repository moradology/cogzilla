//! Fused GPU band, expression, and weighted polygon zonal statistics.


use cogzilla_gpu::{
    CoalescedJob, CoalescedOutput, GpuBandStats, GpuInstr,
    GpuWeightedBandStats,
    MultiBandSlabKey, SlabKey,
};
use cogzilla_kernel::{
    BandSource, DemAlgorithm, ExprProgram, ResampleMode, SpectralExpr,
};

use super::*;

impl GpuBackend {
    #[inline]
    pub(super) fn fused_stats_min_pixels(&self) -> usize {
        if self.ctx.info.unified_memory {
            512 * 1024
        } else {
            512 * 512
        }
    }

    pub(super) fn submit_fused_stats(
        &self,
        inner: CoalescedJob,
        total_pixels: usize,
        num_bins: usize,
        hist_range: Option<(f64, f64)>,
        percentiles: &[f64],
    ) -> Option<GpuBandStats> {
        let raw = self
            .coalescer
            .submit(CoalescedJob::WithStats {
                inner: Box::new(inner),
                nodata: None,
                num_bins,
                hist_range,
            })
            .ok()?;
        Some(cogzilla_gpu::decode_stats_readback(
            &raw,
            total_pixels,
            num_bins,
            hist_range,
            percentiles,
        ))
    }

    /// Compute GPU-accelerated band statistics, histogram, and percentiles for large `f32`
    /// rasters (`>= 262_144` pixels on discrete/Vulkan, `>= 524_288` on unified/Metal).
    pub fn try_reduce_f32_stats(
        &self,
        pixels: &[f32],
        nodata: Option<f32>,
        num_bins: usize,
        hist_range: Option<(f64, f64)>,
        percentiles: &[f64],
    ) -> Option<GpuBandStats> {
        let min_px = if self.ctx.info.unified_memory {
            512 * 1024
        } else {
            512 * 512
        };
        if pixels.len() < min_px {
            return None;
        }
        let mut guard = self.stats.lock().ok()?;
        guard
            .reduce_f32(pixels, nodata, num_bins, hist_range, percentiles)
            .ok()
    }

    /// Single-submit GPU weighted zonal statistics across one or more aligned bands sharing
    /// the same analytical coverage mask `covs` and normalized per-row areas `row_areas`.
    #[allow(clippy::too_many_arguments)]
    pub fn try_reduce_weighted_zonal_stats(
        &self,
        bands: &[&[f32]],
        covs: &[f32],
        win_w: usize,
        row_areas: &[f32],
        area_weighted: bool,
        cov_eps: f32,
        pixel_set_eps: f32,
        num_bins: usize,
        hist_range: Option<(f64, f64)>,
        percentiles: &[f64],
    ) -> Option<Vec<GpuWeightedBandStats>> {
        let min_px = if self.ctx.info.unified_memory {
            512 * 512
        } else {
            256 * 256
        };
        if covs.len() < min_px || bands.is_empty() {
            return None;
        }
        let mut guard = self.weighted_stats.lock().ok()?;
        guard
            .reduce_weighted_bands(
                bands,
                covs,
                win_w,
                row_areas,
                area_weighted,
                cov_eps,
                pixel_set_eps,
                num_bins,
                hist_range,
                percentiles,
            )
            .ok()
    }

    /// 1-pass fused GPU expression VM + single-submit weighted zonal statistics across `E`
    /// expressions sharing `1..=8` raw input bands, analytical coverage `covs`, and normalized
    /// per-row areas `row_areas`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_reduce_weighted_zonal_expr_stats(
        &self,
        raw_bands: &[&[f32]],
        exprs: &[(&[GpuInstr], u32)],
        covs: &[f32],
        win_w: usize,
        row_areas: &[f32],
        area_weighted: bool,
        cov_eps: f32,
        pixel_set_eps: f32,
        num_bins: usize,
        hist_range: Option<(f64, f64)>,
        percentiles: &[f64],
    ) -> Option<Vec<GpuWeightedBandStats>> {
        let min_px = if self.ctx.info.unified_memory && exprs.len() < 2 {
            512 * 512
        } else {
            256 * 256
        };
        if covs.len() < min_px || raw_bands.is_empty() || raw_bands.len() > 8 || exprs.is_empty() {
            return None;
        }
        let mut guard = self.weighted_stats.lock().ok()?;
        guard
            .reduce_weighted_exprs(
                raw_bands,
                exprs,
                covs,
                win_w,
                row_areas,
                area_weighted,
                cov_eps,
                pixel_set_eps,
                num_bins,
                hist_range,
                percentiles,
            )
            .ok()
    }

    /// 1-pass fused GPU single-band resampling + band statistics/histogram/percentiles
    /// (`CoalescedJob::WithStats` — zero `f32` readback, zero re-upload, 12 KB readback).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_render_bbox_single_band_stats(
        &self,
        cache_key: Option<SlabKey>,
        coords: BboxCoordSource<'_>,
        src: &BandSource<'_>,
        resample: ResampleMode,
        num_bins: usize,
        hist_range: Option<(f64, f64)>,
        percentiles: &[f64],
    ) -> Option<GpuBandStats> {
        let gpu_mode = map_resample_on(resample, &coords)?;
        let (dst_w, dst_h, _) = coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 || dst_w.saturating_mul(dst_h) < self.fused_stats_min_pixels() {
            return None;
        }
        let warm_slab = cache_key.and_then(|k| self.slab_cache.get(&k));
        let (_active, _guard) = self.enter_in_flight();
        let (slab, base_col, base_row) = self.resolve_source_slab(cache_key, warm_slab, src)?;
        let plan = to_owned_plan(coords, base_col as f32, base_row as f32);
        self.submit_fused_stats(
            CoalescedJob::Colormap {
                slab,
                plan,
                mode: gpu_mode,
                rescale_min: 0.0,
                rescale_max: 1.0,
                lut_u32: [0u32; 256],
                output: CoalescedOutput::RawF32,
            },
            dst_w * dst_h,
            num_bins,
            hist_range,
            percentiles,
        )
    }

    /// 1-pass fused GPU expression evaluation + band statistics/histogram/percentiles
    /// (`CoalescedJob::WithStats` — zero `f32` readback, zero re-upload, 12 KB readback).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_render_bbox_expr_stats(
        &self,
        cache_key: Option<MultiBandSlabKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>],
        prog: &ExprProgram,
        resample: ResampleMode,
        num_bins: usize,
        hist_range: Option<(f64, f64)>,
        percentiles: &[f64],
    ) -> Option<GpuBandStats> {
        let instrs = Self::compile_expr_to_gpu(prog)?;
        self.try_render_bbox_instrs_stats(
            cache_key,
            coords,
            srcs,
            instrs,
            resample,
            num_bins,
            hist_range,
            percentiles,
        )
    }

    /// 1-pass fused GPU built-in spectral index (`SpectralExpr`) + band statistics/histogram/percentiles
    /// (`CoalescedJob::WithStats` — zero `f32` readback, zero re-upload, 12 KB readback).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_render_bbox_spectral_stats(
        &self,
        cache_key: Option<MultiBandSlabKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>],
        expr: SpectralExpr,
        resample: ResampleMode,
        num_bins: usize,
        hist_range: Option<(f64, f64)>,
        percentiles: &[f64],
    ) -> Option<GpuBandStats> {
        let instrs = Self::compile_spectral_to_gpu(expr)?;
        self.try_render_bbox_instrs_stats(
            cache_key,
            coords,
            srcs,
            instrs,
            resample,
            num_bins,
            hist_range,
            percentiles,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_render_bbox_instrs_stats(
        &self,
        cache_key: Option<MultiBandSlabKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>],
        instrs: Vec<GpuInstr>,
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
            || dst_w.saturating_mul(dst_h) < self.fused_stats_min_pixels()
        {
            return None;
        }
        let warm_slab = cache_key.and_then(|k| self.multi_slab_cache.get(&k));
        let (_active, _guard) = self.enter_in_flight();
        let (slab, base_col, base_row) = self.resolve_multiband_slab(cache_key, warm_slab, srcs)?;
        let plan = to_owned_plan(coords, base_col as f32, base_row as f32);
        self.submit_fused_stats(
            CoalescedJob::Expr {
                slab,
                plan,
                mode: gpu_mode,
                instrs,
                rescale_min: 0.0,
                rescale_max: 1.0,
                lut_u32: [0u32; 256],
                output: CoalescedOutput::RawF32,
            },
            dst_w * dst_h,
            num_bins,
            hist_range,
            percentiles,
        )
    }

    /// 1-pass fused GPU DEM Horn 3×3 (`Hillshade` / `Slope` / `Aspect`) + band statistics/histogram/percentiles
    /// (`CoalescedJob::WithStats` — zero `f32` readback, zero re-upload, 12 KB readback).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_render_bbox_dem_stats(
        &self,
        cache_key: Option<SlabKey>,
        coords: BboxCoordSource<'_>,
        src: &BandSource<'_>,
        alg: DemAlgorithm,
        pixel_size_x_m: f32,
        pixel_size_y_m: f32,
        resample: ResampleMode,
        num_bins: usize,
        hist_range: Option<(f64, f64)>,
        percentiles: &[f64],
    ) -> Option<GpuBandStats> {
        let gpu_mode = map_resample_on(resample, &coords)?;
        let gpu_alg = alg.resolve_for_pixel_size(0.5 * (pixel_size_x_m as f64 + pixel_size_y_m as f64));
        if gpu_alg.is_pointwise_terrain() || gpu_alg.output_channels() != 1 {
            return None;
        }
        gpu_alg.gpu_mode()?;
        let (dst_w, dst_h, _) = coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 || dst_w.saturating_mul(dst_h) < self.fused_stats_min_pixels() {
            return None;
        }
        let warm_slab = cache_key.and_then(|k| self.slab_cache.get(&k));
        let (_active, _guard) = self.enter_in_flight();
        let (slab, base_col, base_row) = self.resolve_source_slab(cache_key, warm_slab, src)?;
        let plan = to_owned_plan(coords, base_col as f32, base_row as f32);
        self.submit_fused_stats(
            CoalescedJob::Terrain {
                slab,
                plan,
                mode: gpu_mode,
                alg: gpu_alg,
                pixel_size_x_m,
                pixel_size_y_m,
                rescale_min: 0.0,
                rescale_max: 255.0,
                lut_u32: [0u32; 256],
                formula: None,
                output: CoalescedOutput::RawF32,
            },
            dst_w * dst_h,
            num_bins,
            hist_range,
            percentiles,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_render_bbox_dem_from_expr_stats(
        &self,
        cache_key: Option<MultiBandSlabKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>],
        prog: &ExprProgram,
        alg: DemAlgorithm,
        pixel_size_x_m: f32,
        pixel_size_y_m: f32,
        resample: ResampleMode,
        num_bins: usize,
        hist_range: Option<(f64, f64)>,
        percentiles: &[f64],
    ) -> Option<GpuBandStats> {
        let gpu_mode = map_resample_on(resample, &coords)?;
        let gpu_alg = alg.resolve_for_pixel_size(0.5 * (pixel_size_x_m as f64 + pixel_size_y_m as f64));
        if gpu_alg.is_pointwise_terrain()
            || gpu_alg.output_channels() != 1
            || srcs.is_empty()
            || srcs.len() > 8
        {
            return None;
        }
        gpu_alg.gpu_mode()?;
        let instrs = Self::compile_expr_to_gpu(prog)?;
        let (dst_w, dst_h, _) = coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 || dst_w.saturating_mul(dst_h) < self.fused_stats_min_pixels() {
            return None;
        }
        let warm_slab = cache_key.and_then(|k| self.multi_slab_cache.get(&k));
        let (_active, _guard) = self.enter_in_flight();
        let (slab, base_col, base_row) = self.resolve_multiband_slab(cache_key, warm_slab, srcs)?;
        let plan = to_owned_plan(coords, base_col as f32, base_row as f32);
        self.submit_fused_stats(
            CoalescedJob::TerrainFromExpr {
                slab,
                plan,
                mode: gpu_mode,
                instrs,
                alg: gpu_alg,
                pixel_size_x_m,
                pixel_size_y_m,
                rescale_min: 0.0,
                rescale_max: 255.0,
                lut_u32: [0u32; 256],
                formula: None,
                output: CoalescedOutput::RawF32,
            },
            dst_w * dst_h,
            num_bins,
            hist_range,
            percentiles,
        )
    }

}
