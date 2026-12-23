//! Fused GPU band, expression, and weighted polygon zonal statistics.

use cogzilla_gpu::{GpuBandStats, GpuInstr, GpuWeightedBandStats, WeightedStatsRequest};

use super::*;

impl GpuBackend {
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
        self.map_gpu_result(guard.reduce_weighted_bands(bands, cfg.into()))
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
        self.map_gpu_result(guard.reduce_weighted_exprs(raw_bands, &exprs, cfg.into()))
            .map(|v| v.into_iter().map(Into::into).collect())
    }
}

impl<'a> From<&WeightedZonalConfig<'a>> for WeightedStatsRequest<'a> {
    fn from(cfg: &WeightedZonalConfig<'a>) -> Self {
        Self {
            covs: cfg.covs,
            win_w: cfg.win_w,
            row_areas: cfg.row_areas,
            area_weighted: cfg.area_weighted,
            cov_eps: cfg.cov_eps,
            pixel_set_eps: cfg.pixel_set_eps,
            num_bins: cfg.num_bins,
            hist_range: cfg.hist_range,
            percentiles: cfg.percentiles,
        }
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
