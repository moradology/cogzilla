//! Fused GPU band, expression, and weighted polygon zonal statistics.

use cogzilla_gpu::{
    CoalescedJob, CoalescedOutput, GpuBandStats, GpuInstr, GpuWeightedBandStats,
    WeightedStatsRequest,
};
use cogzilla_kernel::{BandSource, SpectralExpr};

use super::*;

impl GpuBackend {
    pub(super) fn submit_fused_stats(
        &self,
        inner: CoalescedJob,
        total_pixels: usize,
        num_bins: usize,
        hist_range: Option<(f64, f64)>,
        percentiles: &[f64],
    ) -> Option<GpuBandStats> {
        let raw = self.submit_coalesced_sync(
            inner.with_stats(None, num_bins, hist_range),
            cogzilla_gpu::WorkClass::Auto,
        )?;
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
    ) -> Option<ReducedBandStats> {
        let _ticket = self.admit()?;
        if pixels.is_empty() {
            self.record_fallback(GpuFallbackReason::InvalidDimensions);
            return None;
        }
        let nodata_f32 = match nodata {
            None => None,
            Some(nd) if nd.is_nan() => Some(f32::NAN),
            Some(nd) if f64::from(nd as f32) == nd => Some(nd as f32),
            Some(_) => {
                self.record_fallback(GpuFallbackReason::PrecisionDomainExceeded);
                return None;
            }
        };
        self.require(GpuEligibility::stats(pixels))?;
        if !self.decide_deterministic_gpu(GpuOp::Stats, pixels.len(), 1) {
            return None;
        }
        let mut guard = self.lock_or_fallback(&self.stats)?;
        self.map_gpu_result(guard.reduce_f32(pixels, nodata_f32, num_bins, hist_range, percentiles))
            .map(Into::into)
    }

    /// Single-submit GPU weighted zonal statistics across one or more aligned bands sharing
    /// the same analytical coverage mask `covs` and normalized per-row areas `row_areas`,
    /// gated deterministically by pixel cutoff under `Auto` (`512×512` unified / `256×256` discrete).
    pub fn try_reduce_weighted_zonal_stats(
        &self,
        bands: &[&[f32]],
        cfg: &WeightedZonalConfig<'_>,
    ) -> Option<Vec<ReducedWeightedBandStats>> {
        let _ticket = self.admit()?;
        if bands.is_empty() {
            self.record_fallback(GpuFallbackReason::Unsupported);
            return None;
        }
        if cfg.covs.is_empty() {
            self.record_fallback(GpuFallbackReason::InvalidDimensions);
            return None;
        }
        self.require(GpuEligibility::weighted(bands, cfg))?;
        if !self.decide_deterministic_gpu(GpuOp::WeightedStats, cfg.covs.len(), 1) {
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
        .map(|v| v.into_iter().map(Into::into).collect())
    }

    /// 1-pass fused GPU expression VM + single-submit weighted zonal statistics across `E`
    /// expressions sharing `1..=8` raw input bands, analytical coverage `covs`, and normalized
    /// per-row areas `row_areas`. Enforces the `1..=8` band hard cap BEFORE policy checks,
    /// and gates `Auto` deterministically (`512×512` unified for 1 expr, `256×256` otherwise).
    pub(crate) fn try_reduce_weighted_zonal_expr_stats(
        &self,
        band_ids: &[u16],
        raw_bands: &[&[f32]],
        progs: &[&ExprProgram],
        cfg: &WeightedZonalConfig<'_>,
    ) -> Option<Vec<ReducedWeightedBandStats>> {
        let _ticket = self.admit()?;
        if GpuEligibility::bands(raw_bands.len()).is_err()
            || progs.is_empty()
            || band_ids.len() != raw_bands.len()
        {
            self.record_fallback(GpuFallbackReason::Unsupported);
            return None;
        }
        if cfg.covs.is_empty() {
            self.record_fallback(GpuFallbackReason::InvalidDimensions);
            return None;
        }
        self.require(GpuEligibility::weighted(raw_bands, cfg))?;
        // Compile each program and remap its band slots onto the shared `raw_bands` order
        // before cost-policy routing so semantic declines precede policy counters.
        let mut compiled: Vec<(Vec<GpuInstr>, u32)> = Vec::with_capacity(progs.len());
        for prog in progs {
            let mut instrs = self.resolve_eligible(GpuEligibility::expr(prog))?;
            self.require(GpuEligibility::weighted_expression(&instrs, raw_bands))?;
            let mut band_mask = 0u32;
            let mut slot_remap: Vec<u32> = Vec::with_capacity(prog.used_bands.len());
            for &b1 in &prog.used_bands {
                let Some(shared_idx) = band_ids.iter().position(|k| *k == b1) else {
                    self.record_fallback(GpuFallbackReason::Unsupported);
                    return None;
                };
                slot_remap.push(shared_idx as u32);
                band_mask |= 1u32 << (shared_idx as u32);
            }
            for ins in &mut instrs {
                if ins.opcode == 1 {
                    let local = ins.imm_u32 as usize;
                    let Some(&mapped) = slot_remap.get(local) else {
                        self.record_fallback(GpuFallbackReason::Unsupported);
                        return None;
                    };
                    ins.imm_u32 = mapped;
                }
            }
            compiled.push((instrs, band_mask));
        }
        if !self.decide_deterministic_gpu(GpuOp::WeightedStats, cfg.covs.len(), progs.len()) {
            return None;
        }
        let exprs: Vec<(&[GpuInstr], u32)> = compiled
            .iter()
            .map(|(ins, mask)| (ins.as_slice(), *mask))
            .collect();
        let mut guard = self.lock_or_fallback(&self.weighted_stats)?;
        self.map_gpu_result(guard.reduce_weighted_exprs(
            raw_bands,
            &exprs,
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
        .map(|v| v.into_iter().map(Into::into).collect())
    }

    /// 1-pass fused GPU single-band resampling + band statistics/histogram/percentiles
    /// (`CoalescedJob::WithStats` — zero `f32` readback, zero re-upload, 12 KB readback).
    pub(super) fn try_render_bbox_single_band_stats(
        &self,
        cache_key: Option<SlabCacheKey>,
        coords: BboxCoordSource<'_>,
        src: &BandSource<'_>,
        stats: BboxStatsSpec<'_>,
    ) -> Option<GpuBandStats> {
        let gpu_mode =
            self.resolve_eligible(GpuEligibility::resample_fixed(stats.resample, &coords))?;
        let (dst_w, dst_h, _) = coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 {
            self.record_fallback(GpuFallbackReason::InvalidDimensions);
            return None;
        }
        if !self.decide_deterministic_gpu(GpuOp::Stats, dst_w.saturating_mul(dst_h), 1) {
            return None;
        }
        self.require(GpuEligibility::sources(
            std::slice::from_ref(src),
            GpuOp::Stats,
        ))?;
        let warm_slab = cache_key.and_then(|k| self.slab_cache.get(&k.raw));
        let _ticket = self.admit()?;
        let (slab, base_col, base_row) = self.resolve_source_slab(cache_key, warm_slab, src)?;
        let plan = to_owned_plan(
            coords,
            super::local_base(base_col, src.origin().col),
            super::local_base(base_row, src.origin().row),
        );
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
        let instrs = self.resolve_eligible(GpuEligibility::expr(expr.prog))?;
        self.try_render_bbox_instrs_stats(expr.cache_key, coords, expr.srcs, instrs, stats)
    }

    /// 1-pass fused GPU built-in spectral index (`SpectralExpr`) + band statistics/histogram/percentiles
    /// (`CoalescedJob::WithStats` — zero `f32` readback, zero re-upload, 12 KB readback).
    pub(super) fn try_render_bbox_spectral_stats(
        &self,
        cache_key: Option<MultiBandCacheKey>,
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
        cache_key: Option<MultiBandCacheKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>],
        instrs: Vec<GpuInstr>,
        stats: BboxStatsSpec<'_>,
    ) -> Option<GpuBandStats> {
        let gpu_mode =
            self.resolve_eligible(GpuEligibility::resample_fixed(stats.resample, &coords))?;
        let (dst_w, dst_h, _) = coords.dims_and_upload_bytes()?;
        if GpuEligibility::bands(srcs.len()).is_err() {
            self.record_fallback(GpuFallbackReason::Unsupported);
            return None;
        }
        if dst_w == 0 || dst_h == 0 {
            self.record_fallback(GpuFallbackReason::InvalidDimensions);
            return None;
        }
        if !self.decide_deterministic_gpu(GpuOp::Stats, dst_w.saturating_mul(dst_h), 1) {
            return None;
        }
        self.require(GpuEligibility::sources(srcs, GpuOp::Stats))?;
        self.require(GpuEligibility::expression(&instrs, srcs))?;
        let warm_slab = cache_key.and_then(|k| self.multi_slab_cache.get(&k.raw));
        let _ticket = self.admit()?;
        let (slab, base_col, base_row) = self.resolve_multiband_slab(cache_key, warm_slab, srcs)?;
        let plan = to_owned_plan(
            coords,
            super::local_base(base_col, srcs[0].origin().col),
            super::local_base(base_row, srcs[0].origin().row),
        );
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
    pub(super) fn try_render_bbox_dem_stats_input(
        &self,
        input: super::dem_terrain::DemInput<'_>,
        coords: BboxCoordSource<'_>,
        dem: DemTileParams,
        stats: BboxStatsSpec<'_>,
    ) -> Option<GpuBandStats> {
        let gpu_mode =
            self.resolve_eligible(GpuEligibility::resample_fixed(stats.resample, &coords))?;
        let gpu_alg = dem
            .algorithm
            .resolve_for_pixel_size(0.5 * (dem.pixel_size_x_m as f64 + dem.pixel_size_y_m as f64));
        if gpu_alg.is_pointwise_terrain() || gpu_alg.output_channels() != 1 {
            if matches!(input, super::dem_terrain::DemInput::Expr(_)) {
                self.record_fallback(GpuFallbackReason::Unsupported);
            }
            return None;
        }
        self.require(GpuEligibility::terrain(
            gpu_alg,
            dem.pixel_size_x_m,
            dem.pixel_size_y_m,
        ))?;
        let (dst_w, dst_h, _) = coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 {
            self.record_fallback(GpuFallbackReason::InvalidDimensions);
            return None;
        }
        // Validate DEM-expression hard caps and bytecode BEFORE the deterministic policy gate so
        // unsupported band counts or opcodes are rejected before `Auto`/`Never` policy routing.
        let compiled_expr = match &input {
            super::dem_terrain::DemInput::Single { .. } => None,
            super::dem_terrain::DemInput::Expr(expr) => {
                if GpuEligibility::bands(expr.srcs.len()).is_err() {
                    self.record_fallback(GpuFallbackReason::Unsupported);
                    return None;
                }
                Some(self.resolve_eligible(GpuEligibility::expr(expr.prog))?)
            }
        };
        if !self.decide_deterministic_gpu(GpuOp::Stats, dst_w.saturating_mul(dst_h), 1) {
            return None;
        }
        let _ticket = self.admit()?;
        let job = match input {
            super::dem_terrain::DemInput::Single { cache_key, src } => {
                let warm_slab = cache_key.and_then(|k| self.slab_cache.get(&k.raw));
                self.require(GpuEligibility::sources(
                    std::slice::from_ref(src),
                    GpuOp::Stats,
                ))?;
                let (slab, base_col, base_row) =
                    self.resolve_source_slab(cache_key, warm_slab, src)?;
                let plan = to_owned_plan(
                    coords,
                    super::local_base(base_col, src.origin().col),
                    super::local_base(base_row, src.origin().row),
                );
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
                }
            }
            super::dem_terrain::DemInput::Expr(expr) => {
                let instrs = compiled_expr?;
                let warm_slab = expr
                    .cache_key
                    .and_then(|k| self.multi_slab_cache.get(&k.raw));
                self.require(GpuEligibility::sources(expr.srcs, GpuOp::Stats))?;
                self.require(GpuEligibility::expression(&instrs, expr.srcs))?;
                let (slab, base_col, base_row) =
                    self.resolve_multiband_slab(expr.cache_key, warm_slab, expr.srcs)?;
                let plan = to_owned_plan(
                    coords,
                    super::local_base(base_col, expr.srcs[0].origin().col),
                    super::local_base(base_row, expr.srcs[0].origin().row),
                );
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
                }
            }
        };
        self.submit_fused_stats(
            job,
            dst_w * dst_h,
            stats.num_bins,
            stats.hist_range,
            stats.percentiles,
        )
    }
}

impl From<GpuBandStats> for ReducedBandStats {
    fn from(g: GpuBandStats) -> Self {
        let GpuBandStats {
            total_pixels,
            valid_pixels,
            masked_pixels,
            valid_percent,
            min,
            max,
            mean,
            sum,
            std,
            median,
            majority,
            minority,
            unique_bins,
            percentiles,
            hist_counts,
            hist_edges,
        } = g;
        Self {
            total_pixels,
            valid_pixels,
            masked_pixels,
            valid_percent,
            min,
            max,
            mean,
            sum,
            std,
            median,
            majority,
            minority,
            unique_bins,
            percentiles,
            hist_counts,
            hist_edges,
        }
    }
}

impl From<GpuWeightedBandStats> for ReducedWeightedBandStats {
    fn from(g: GpuWeightedBandStats) -> Self {
        let GpuWeightedBandStats {
            valid_pixels,
            masked_pixels,
            count_cov,
            sum_cov,
            w_total,
            area_valid_m2,
            min,
            max,
            mean,
            std,
            median,
            majority,
            minority,
            unique_bins,
            percentiles,
            hist_counts,
            hist_edges,
        } = g;
        Self {
            valid_pixels,
            masked_pixels,
            count_cov,
            sum_cov,
            w_total,
            area_valid_m2,
            min,
            max,
            mean,
            std,
            median,
            majority,
            minority,
            unique_bins,
            percentiles,
            hist_counts,
            hist_edges,
        }
    }
}
