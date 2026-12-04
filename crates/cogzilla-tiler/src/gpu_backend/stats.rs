//! Fused GPU band, expression, and weighted polygon zonal statistics.


use cogzilla_gpu::{
    CoalescedJob, CoalescedOutput, GpuBandStats, GpuInstr, GpuWeightedBandStats,
    MultiBandSlabKey, SlabKey, WeightedStatsRequest,
};
use cogzilla_kernel::{BandSource, SpectralExpr};

use super::*;

const STATS_READBACK_BYTES: usize = 12 * 1024;

impl GpuBackend {
    /// Measured `Auto` minimum pixel cutoff for GPU band statistics so small rasters (e.g.
    /// 256×256 `f32` ramps) stay on CPU, preserving exact `unique` counts (> 1024 CDF bins).
    #[inline]
    fn stats_auto_min_pixels(&self) -> usize {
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
    /// gated by [`DispatchPolicy`] (`GpuOp::Stats`) before acquiring the reducer lock.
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
        if self.policy.override_mode == PolicyOverride::Auto
            && pixels.len() < self.stats_auto_min_pixels()
        {
            self.record_fallback(GpuFallbackReason::BelowSizeThreshold);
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
        if !self.decide_gpu(&DispatchRequest {
            op: GpuOp::Stats,
            dst_pixels: pixels.len(),
            upload_bytes: pixels.len().saturating_mul(4),
            readback_bytes: STATS_READBACK_BYTES,
            batch_size: 1,
            in_flight: self.in_flight(),
        }) {
            return None;
        }
        let mut guard = self.lock_or_fallback(&self.stats)?;
        self.map_gpu_result(guard.reduce_f32(pixels, nodata_f32, num_bins, hist_range, percentiles))
    }

    /// Single-submit GPU weighted zonal statistics across one or more aligned bands sharing
    /// the same analytical coverage mask `covs` and normalized per-row areas `row_areas`,
    /// gated by [`DispatchPolicy`] (`GpuOp::WeightedStats`) before acquiring the reducer lock.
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
        let nb = bands.len();
        if !self.decide_gpu(&DispatchRequest {
            op: GpuOp::WeightedStats,
            dst_pixels: cfg.covs.len().saturating_mul(nb),
            upload_bytes: cfg.covs.len().saturating_mul(nb + 1).saturating_mul(4),
            readback_bytes: nb.saturating_mul(STATS_READBACK_BYTES),
            // Single full submission floor for the entire multi-band weighted request.
            batch_size: 1,
            in_flight: self.in_flight(),
        }) {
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
    /// per-row areas `row_areas`. Enforces the `1..=8` band hard cap BEFORE `decide_gpu`.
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
        let ne = exprs.len();
        if !self.decide_gpu(&DispatchRequest {
            op: GpuOp::WeightedStats,
            dst_pixels: cfg.covs.len().saturating_mul(ne),
            upload_bytes: cfg
                .covs
                .len()
                .saturating_mul(raw_bands.len() + 1)
                .saturating_mul(4),
            readback_bytes: ne.saturating_mul(STATS_READBACK_BYTES),
            // Single full submission floor for the entire multi-expression weighted request.
            batch_size: 1,
            in_flight: self.in_flight(),
        }) {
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
        let (dst_w, dst_h, coord_upload_bytes) = coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 {
            self.record_fallback(GpuFallbackReason::InvalidDimensions);
            return None;
        }
        if self.policy.override_mode == PolicyOverride::Auto
            && dst_w.saturating_mul(dst_h) < self.stats_auto_min_pixels()
        {
            self.record_fallback(GpuFallbackReason::BelowSizeThreshold);
            return None;
        }
        let (active, _guard) = self.enter_in_flight();
        let (slab, base_col, base_row) = self.gate_and_resolve_single_band(
            cache_key,
            src,
            PolicyGate {
                op: GpuOp::Stats,
                dst_pixels: dst_w * dst_h,
                coord_upload_bytes,
                readback_bytes: STATS_READBACK_BYTES,
                active,
            },
        )?;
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
        let instrs = Self::compile_expr_to_gpu(expr.prog)?;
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
        let (dst_w, dst_h, coord_upload_bytes) = coords.dims_and_upload_bytes()?;
        if srcs.is_empty() || srcs.len() > 8 {
            self.record_fallback(GpuFallbackReason::Unsupported);
            return None;
        }
        if dst_w == 0 || dst_h == 0 {
            self.record_fallback(GpuFallbackReason::InvalidDimensions);
            return None;
        }
        if self.policy.override_mode == PolicyOverride::Auto
            && dst_w.saturating_mul(dst_h) < self.stats_auto_min_pixels()
        {
            self.record_fallback(GpuFallbackReason::BelowSizeThreshold);
            return None;
        }
        let (active, _guard) = self.enter_in_flight();
        let (slab, base_col, base_row) = self.gate_and_resolve_multiband(
            cache_key,
            srcs,
            PolicyGate {
                op: GpuOp::Stats,
                dst_pixels: dst_w * dst_h,
                coord_upload_bytes,
                readback_bytes: STATS_READBACK_BYTES,
                active,
            },
        )?;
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
        let (dst_w, dst_h, coord_upload_bytes) = coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 {
            self.record_fallback(GpuFallbackReason::InvalidDimensions);
            return None;
        }
        if self.policy.override_mode == PolicyOverride::Auto
            && dst_w.saturating_mul(dst_h) < self.stats_auto_min_pixels()
        {
            self.record_fallback(GpuFallbackReason::BelowSizeThreshold);
            return None;
        }
        let (active, _guard) = self.enter_in_flight();
        let (slab, base_col, base_row) = self.gate_and_resolve_single_band(
            cache_key,
            src,
            PolicyGate {
                op: dem_policy_op(gpu_alg, gpu_mode),
                dst_pixels: dst_w * dst_h,
                coord_upload_bytes,
                readback_bytes: STATS_READBACK_BYTES,
                active,
            },
        )?;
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
        let instrs = Self::compile_expr_to_gpu(expr.prog)?;
        let (dst_w, dst_h, coord_upload_bytes) = coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 {
            self.record_fallback(GpuFallbackReason::InvalidDimensions);
            return None;
        }
        if self.policy.override_mode == PolicyOverride::Auto
            && dst_w.saturating_mul(dst_h) < self.stats_auto_min_pixels()
        {
            self.record_fallback(GpuFallbackReason::BelowSizeThreshold);
            return None;
        }
        let (active, _guard) = self.enter_in_flight();
        let (slab, base_col, base_row) = self.gate_and_resolve_multiband(
            expr.cache_key,
            expr.srcs,
            PolicyGate {
                op: dem_policy_op(gpu_alg, gpu_mode),
                dst_pixels: dst_w * dst_h,
                coord_upload_bytes,
                readback_bytes: STATS_READBACK_BYTES,
                active,
            },
        )?;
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
