//! Fused GPU band, expression, and weighted polygon zonal statistics.


use cogzilla_gpu::{
    CoalescedJob, CoalescedOutput, GpuBandStats, GpuInstr, GpuWeightedBandStats,
    MultiBandSlabKey, SlabKey, WeightedStatsRequest,
};
use cogzilla_kernel::{BandSource, SpectralExpr};

use super::*;

impl GpuBackend {
    /// Deterministic `Auto` minimum pixel cutoff for unmasked / bbox / speckle GPU band
    /// statistics (`512×1024` on unified memory / Apple GPUs, `512×512` on discrete GPUs) so
    /// small rasters stay on exact CPU and large rasters never flip non-deterministically.
    #[inline]
    pub(super) fn stats_auto_min_pixels(&self) -> usize {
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
        let raw = self.submit_coalesced_sync(CoalescedJob::WithStats {
            inner: Box::new(inner),
            nodata: None,
            num_bins,
            hist_range,
        })?;
        Some(cogzilla_gpu::decode_stats_readback(
            &raw,
            total_pixels,
            num_bins,
            hist_range,
            percentiles,
        ))
    }

    /// Compute GPU-accelerated band statistics, histogram, and percentiles for `f32` rasters,
    /// gated deterministically by pixel cutoff under `Auto` (and `Always`/`Never` overrides).
    pub fn try_reduce_f32_stats(
        &self,
        pixels: &[f32],
        nodata: Option<f64>,
        num_bins: usize,
        hist_range: Option<(f64, f64)>,
        percentiles: &[f64],
    ) -> Option<GpuBandStats> {
        if !self.ctx.is_healthy() {
            self.record_fallback(GpuFallbackReason::Unhealthy);
            return None;
        }
        if pixels.is_empty() {
            self.record_fallback(GpuFallbackReason::InvalidDimensions);
            return None;
        }
        let nodata_f32 = match nodata {
            None => None,
            Some(nd) if nd.is_nan() => Some(f32::NAN),
            Some(nd) if f64::from(nd as f32) == nd => Some(nd as f32),
            Some(_) => {
                self.record_fallback(GpuFallbackReason::Unsupported);
                return None;
            }
        };
        if !self.allow_deterministic_gpu(pixels.len(), self.stats_auto_min_pixels()) {
            return None;
        }
        let mut guard = self.lock_or_fallback(&self.stats)?;
        self.map_gpu_result(guard.reduce_f32(pixels, nodata_f32, num_bins, hist_range, percentiles))
    }

    /// Single-submit GPU weighted zonal statistics across one or more aligned bands sharing
    /// the same analytical coverage mask `covs` and normalized per-row areas `row_areas`,
    /// gated deterministically by pixel cutoff under `Auto` (`512×512` unified / `256×256` discrete).
    pub fn try_reduce_weighted_zonal_stats(
        &self,
        bands: &[&[f32]],
        cfg: &WeightedZonalConfig<'_>,
    ) -> Option<Vec<GpuWeightedBandStats>> {
        if !self.ctx.is_healthy() {
            self.record_fallback(GpuFallbackReason::Unhealthy);
            return None;
        }
        if bands.is_empty() {
            self.record_fallback(GpuFallbackReason::Unsupported);
            return None;
        }
        if cfg.covs.is_empty() {
            self.record_fallback(GpuFallbackReason::InvalidDimensions);
            return None;
        }
        let min_px = if self.ctx.info.unified_memory {
            512 * 512
        } else {
            256 * 256
        };
        if !self.allow_deterministic_gpu(cfg.covs.len(), min_px) {
            return None;
        }
        let mut guard = self.lock_or_fallback(&self.weighted_stats)?;
        self.map_gpu_result(guard.reduce_weighted_bands(
            bands,
            WeightedStatsRequest {
                covs: cfg.covs,
                win_w: cfg.win_w,
                row_areas: cfg.row_areas,
                area_weighted: cfg.area_weighted,
                cov_eps: cfg.cov_eps,
                pixel_set_eps: cfg.pixel_set_eps,
                num_bins: cfg.num_bins,
                hist_range: cfg.hist_range,
                percentiles: cfg.percentiles,
            },
        ))
    }

    /// 1-pass fused GPU expression VM + single-submit weighted zonal statistics across `E`
    /// expressions sharing `1..=8` raw input bands, analytical coverage `covs`, and normalized
    /// per-row areas `row_areas`. Enforces the `1..=8` band hard cap BEFORE policy checks,
    /// and gates `Auto` deterministically (`512×512` unified for 1 expr, `256×256` otherwise).
    pub(crate) fn try_reduce_weighted_zonal_expr_stats(
        &self,
        raw_bands: &[&[f32]],
        exprs: &[(&[GpuInstr], u32)],
        cfg: &WeightedZonalConfig<'_>,
    ) -> Option<Vec<GpuWeightedBandStats>> {
        if !self.ctx.is_healthy() {
            self.record_fallback(GpuFallbackReason::Unhealthy);
            return None;
        }
        if raw_bands.is_empty() || raw_bands.len() > 8 || exprs.is_empty() {
            self.record_fallback(GpuFallbackReason::Unsupported);
            return None;
        }
        if cfg.covs.is_empty() {
            self.record_fallback(GpuFallbackReason::InvalidDimensions);
            return None;
        }
        let min_px = if self.ctx.info.unified_memory && exprs.len() < 2 {
            512 * 512
        } else {
            256 * 256
        };
        if !self.allow_deterministic_gpu(cfg.covs.len(), min_px) {
            return None;
        }
        let mut guard = self.lock_or_fallback(&self.weighted_stats)?;
        self.map_gpu_result(guard.reduce_weighted_exprs(
            raw_bands,
            exprs,
            WeightedStatsRequest {
                covs: cfg.covs,
                win_w: cfg.win_w,
                row_areas: cfg.row_areas,
                area_weighted: cfg.area_weighted,
                cov_eps: cfg.cov_eps,
                pixel_set_eps: cfg.pixel_set_eps,
                num_bins: cfg.num_bins,
                hist_range: cfg.hist_range,
                percentiles: cfg.percentiles,
            },
        ))
    }

    /// 1-pass fused GPU single-band resampling + band statistics/histogram/percentiles
    /// (`CoalescedJob::WithStats` — zero `f32` readback, zero re-upload, 12 KB readback).
    pub(super) fn try_render_bbox_single_band_stats(
        &self,
        cache_key: Option<SlabKey>,
        coords: BboxCoordSource<'_>,
        src: &BandSource<'_>,
        stats: BboxStatsSpec<'_>,
    ) -> Option<GpuBandStats> {
        let gpu_mode = map_resample_on(stats.resample, &coords)?;
        let (dst_w, dst_h, _) = coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 {
            self.record_fallback(GpuFallbackReason::InvalidDimensions);
            return None;
        }
        if !self.allow_deterministic_gpu(dst_w.saturating_mul(dst_h), self.stats_auto_min_pixels())
        {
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
            stats.num_bins,
            stats.hist_range,
            stats.percentiles,
        )
    }

    /// 1-pass fused GPU expression evaluation + band statistics/histogram/percentiles
    /// (`CoalescedJob::WithStats` — zero `f32` readback, zero re-upload, 12 KB readback).
    pub(super) fn try_render_bbox_expr_stats(
        &self,
        coords: BboxCoordSource<'_>,
        expr: ExprBands<'_>,
        stats: BboxStatsSpec<'_>,
    ) -> Option<GpuBandStats> {
        let instrs = Self::compile_expr_to_gpu(expr.prog).ok()?;
        self.try_render_bbox_instrs_stats(expr.cache_key, coords, expr.srcs, instrs, stats)
    }

    /// 1-pass fused GPU built-in spectral index (`SpectralExpr`) + band statistics/histogram/percentiles
    /// (`CoalescedJob::WithStats` — zero `f32` readback, zero re-upload, 12 KB readback).
    pub(super) fn try_render_bbox_spectral_stats(
        &self,
        cache_key: Option<MultiBandSlabKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>],
        expr: SpectralExpr,
        stats: BboxStatsSpec<'_>,
    ) -> Option<GpuBandStats> {
        let instrs = Self::compile_spectral_to_gpu(expr)?;
        self.try_render_bbox_instrs_stats(cache_key, coords, srcs, instrs, stats)
    }

    pub(super) fn try_render_bbox_instrs_stats(
        &self,
        cache_key: Option<MultiBandSlabKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>],
        instrs: Vec<GpuInstr>,
        stats: BboxStatsSpec<'_>,
    ) -> Option<GpuBandStats> {
        let gpu_mode = map_resample_on(stats.resample, &coords)?;
        let (dst_w, dst_h, _) = coords.dims_and_upload_bytes()?;
        if srcs.is_empty() || srcs.len() > 8 {
            self.record_fallback(GpuFallbackReason::Unsupported);
            return None;
        }
        if dst_w == 0 || dst_h == 0 {
            self.record_fallback(GpuFallbackReason::InvalidDimensions);
            return None;
        }
        if !self.allow_deterministic_gpu(dst_w.saturating_mul(dst_h), self.stats_auto_min_pixels())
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
            stats.num_bins,
            stats.hist_range,
            stats.percentiles,
        )
    }

    /// 1-pass fused GPU DEM Horn 3×3 (`Hillshade` / `Slope` / `Aspect`) + band statistics/histogram/percentiles
    /// (`CoalescedJob::WithStats` — zero `f32` readback, zero re-upload, 12 KB readback).
    pub(super) fn try_render_bbox_dem_stats(
        &self,
        cache_key: Option<SlabKey>,
        coords: BboxCoordSource<'_>,
        src: &BandSource<'_>,
        dem: DemTileParams,
        stats: BboxStatsSpec<'_>,
    ) -> Option<GpuBandStats> {
        let gpu_mode = map_resample_on(stats.resample, &coords)?;
        let gpu_alg = dem
            .algorithm
            .resolve_for_pixel_size(0.5 * (dem.pixel_size_x_m as f64 + dem.pixel_size_y_m as f64));
        if gpu_alg.is_pointwise_terrain() || gpu_alg.output_channels() != 1 {
            return None;
        }
        gpu_alg.gpu_mode()?;
        let (dst_w, dst_h, _) = coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 {
            self.record_fallback(GpuFallbackReason::InvalidDimensions);
            return None;
        }
        if !self.allow_deterministic_gpu(dst_w.saturating_mul(dst_h), self.stats_auto_min_pixels())
        {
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
                pixel_size_x_m: dem.pixel_size_x_m,
                pixel_size_y_m: dem.pixel_size_y_m,
                rescale_min: 0.0,
                rescale_max: 255.0,
                lut_u32: [0u32; 256],
                formula: None,
                output: CoalescedOutput::RawF32,
            },
            dst_w * dst_h,
            stats.num_bins,
            stats.hist_range,
            stats.percentiles,
        )
    }

    pub(super) fn try_render_bbox_dem_from_expr_stats(
        &self,
        coords: BboxCoordSource<'_>,
        expr: ExprBands<'_>,
        dem: DemTileParams,
        stats: BboxStatsSpec<'_>,
    ) -> Option<GpuBandStats> {
        let gpu_mode = map_resample_on(stats.resample, &coords)?;
        let gpu_alg = dem
            .algorithm
            .resolve_for_pixel_size(0.5 * (dem.pixel_size_x_m as f64 + dem.pixel_size_y_m as f64));
        if gpu_alg.is_pointwise_terrain()
            || gpu_alg.output_channels() != 1
            || expr.srcs.is_empty()
            || expr.srcs.len() > 8
        {
            self.record_fallback(GpuFallbackReason::Unsupported);
            return None;
        }
        gpu_alg.gpu_mode()?;
        let instrs = Self::compile_expr_to_gpu(expr.prog).ok()?;
        let (dst_w, dst_h, _) = coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 {
            self.record_fallback(GpuFallbackReason::InvalidDimensions);
            return None;
        }
        if !self.allow_deterministic_gpu(dst_w.saturating_mul(dst_h), self.stats_auto_min_pixels())
        {
            return None;
        }
        let warm_slab = expr.cache_key.and_then(|k| self.multi_slab_cache.get(&k));
        let (_active, _guard) = self.enter_in_flight();
        let (slab, base_col, base_row) =
            self.resolve_multiband_slab(expr.cache_key, warm_slab, expr.srcs)?;
        let plan = to_owned_plan(coords, base_col as f32, base_row as f32);
        self.submit_fused_stats(
            CoalescedJob::TerrainFromExpr {
                slab,
                plan,
                mode: gpu_mode,
                instrs,
                alg: gpu_alg,
                pixel_size_x_m: dem.pixel_size_x_m,
                pixel_size_y_m: dem.pixel_size_y_m,
                rescale_min: 0.0,
                rescale_max: 255.0,
                lut_u32: [0u32; 256],
                formula: None,
                output: CoalescedOutput::RawF32,
            },
            dst_w * dst_h,
            stats.num_bins,
            stats.hist_range,
            stats.percentiles,
        )
    }

}
