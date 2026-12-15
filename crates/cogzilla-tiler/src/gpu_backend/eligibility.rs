//! Semantic dispatch gates. These are independent of device health and cost policy.
use super::*;

pub(super) fn map_resample(mode: ResampleMode) -> Option<GpuColormapMode> {
    match mode {
        ResampleMode::Nearest => Some(GpuColormapMode::Nearest),
        ResampleMode::Bilinear => Some(GpuColormapMode::Bilinear),
        ResampleMode::Cubic => Some(GpuColormapMode::Cubic),
        ResampleMode::Lanczos => Some(GpuColormapMode::Lanczos3),
        _ => None,
    }
}

/// Maximum post-overview GDAL kernel scale eligible for widened GPU shading (up to 24 taps per
/// axis for Lanczos3, fitting in the shader's precomputed 32-tap 1D horizontal weight buffer).
/// Larger shrink ratios stay on the CPU path.
pub(super) const MAX_GPU_WIDEN_SCALE: f32 = cogzilla_gpu::MAX_GPU_WIDENED_SCALE;

/// Maximum stacked multi-band count supported by GPU slabs and expression/speckle shaders.
pub(super) const MAX_GPU_BANDS: usize = cogzilla_kernel::expr_vm::GPU_MAX_BANDS;
/// Minimum and maximum aligned scene counts supported by `mosaic.wgsl`.
pub(super) const MIN_GPU_MOSAIC_SCENES: usize = 2;
pub(super) const MAX_GPU_MOSAIC_SCENES: usize = 32;

/// Structured reason a request is ineligible for GPU offload before [`DispatchPolicy`] routing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum GpuEligibilityError {
    UnsupportedResample(ResampleMode),
    ScaleExceedsCap {
        scale_x: f32,
        scale_y: f32,
        max: f32,
    },
    KernelWidensFixedTap {
        scale_x: f32,
        scale_y: f32,
    },
    BandCountOutOfRange {
        count: usize,
        max: usize,
    },
    MosaicScenesOutOfRange {
        count: usize,
        min: usize,
        max: usize,
    },
    UnsupportedColorFormula,
    Numeric(GpuFallbackReason),
    ExprFallback(GpuExprFallback),
}

/// Validated and translated inputs produced by [`GpuRequirements::check`].
#[derive(Debug, Default)]
pub(super) struct EligibleGpuInputs {
    pub(super) mode: Option<GpuColormapMode>,
    pub(super) formula: Option<cogzilla_gpu::GpuColorFormula>,
    pub(super) instrs: Option<Vec<cogzilla_gpu::GpuInstr>>,
}

/// Declarative GPU eligibility gate unifying hard shader caps and translation preconditions:
/// resample mode & widened (`<= 4.0`) vs fixed-tap scale caps, band count (`1..=8`), mosaic scene
/// count (`2..=32`), [`ColorFormula`] LUT+saturation compatibility, and expression VM compilation.
#[derive(Debug, Default)]
pub(super) struct GpuRequirements<'a> {
    pub(super) resample: Option<(ResampleMode, &'a BboxCoordSource<'a>, bool)>,
    pub(super) bands: Option<usize>,
    pub(super) color_formula: Option<&'a cogzilla_kernel::ColorFormula>,
    pub(super) expr: Option<&'a crate::ExprProgram>,
}

impl<'a> GpuRequirements<'a> {
    pub(super) fn check(self) -> Result<EligibleGpuInputs, GpuEligibilityError> {
        let mut out = EligibleGpuInputs::default();

        if let Some((mode, coords, widened)) = self.resample {
            let gpu_mode =
                map_resample(mode).ok_or(GpuEligibilityError::UnsupportedResample(mode))?;
            if mode != ResampleMode::Nearest {
                let (sx, sy) = coords.scale();
                if !sx.is_finite() || !sy.is_finite() {
                    return Err(GpuEligibilityError::UnsupportedResample(mode));
                }
                if widened {
                    let eff = cogzilla_kernel::render::gdal_kernel_scale(sx)
                        .max(cogzilla_kernel::render::gdal_kernel_scale(sy));
                    if eff > MAX_GPU_WIDEN_SCALE {
                        return Err(GpuEligibilityError::ScaleExceedsCap {
                            scale_x: sx,
                            scale_y: sy,
                            max: MAX_GPU_WIDEN_SCALE,
                        });
                    }
                } else if cogzilla_kernel::kernel_widens(mode, sx, sy) {
                    return Err(GpuEligibilityError::KernelWidensFixedTap {
                        scale_x: sx,
                        scale_y: sy,
                    });
                }
            }
            out.mode = Some(gpu_mode);
        }

        if let Some(count) = self.bands
            && (count == 0 || count > MAX_GPU_BANDS)
        {
            return Err(GpuEligibilityError::BandCountOutOfRange {
                count,
                max: MAX_GPU_BANDS,
            });
        }

        if let Some(cf) = self.color_formula {
            let sp = cf
                .as_single_pass()
                .ok_or(GpuEligibilityError::UnsupportedColorFormula)?;
            let rgb_lut = sp
                .luts
                .map(|[r, g, b]| cogzilla_gpu::GpuColorFormula::pack_rgb_luts(r, g, b));
            out.formula = Some(cogzilla_gpu::GpuColorFormula {
                rgb_lut,
                saturation: sp.saturation,
            });
        }

        if let Some(prog) = self.expr {
            if let GpuEligibility::Fallback(reason) = GpuEligibility::expr_constants(prog) {
                return Err(GpuEligibilityError::Numeric(reason));
            }
            let instrs =
                GpuBackend::compile_expr_to_gpu(prog).map_err(GpuEligibilityError::ExprFallback)?;
            out.instrs = Some(instrs);
        }

        Ok(out)
    }
}

impl GpuEligibility {
    #[inline]
    pub(super) fn resample_widened(
        mode: ResampleMode,
        coords: &BboxCoordSource<'_>,
    ) -> Result<GpuColormapMode, GpuEligibilityError> {
        GpuRequirements {
            resample: Some((mode, coords, true)),
            ..GpuRequirements::default()
        }
        .check()
        .and_then(|ok| {
            ok.mode
                .ok_or(GpuEligibilityError::UnsupportedResample(mode))
        })
    }

    #[inline]
    pub(super) fn resample_fixed(
        mode: ResampleMode,
        coords: &BboxCoordSource<'_>,
    ) -> Result<GpuColormapMode, GpuEligibilityError> {
        GpuRequirements {
            resample: Some((mode, coords, false)),
            ..GpuRequirements::default()
        }
        .check()
        .and_then(|ok| {
            ok.mode
                .ok_or(GpuEligibilityError::UnsupportedResample(mode))
        })
    }

    #[inline]
    pub(super) fn bands(count: usize) -> Result<(), GpuEligibilityError> {
        GpuRequirements {
            bands: Some(count),
            ..GpuRequirements::default()
        }
        .check()
        .map(|_| ())
    }

    #[inline]
    pub(super) fn mosaic_scenes(count: usize) -> Result<(), GpuEligibilityError> {
        if !(MIN_GPU_MOSAIC_SCENES..=MAX_GPU_MOSAIC_SCENES).contains(&count) {
            return Err(GpuEligibilityError::MosaicScenesOutOfRange {
                count,
                min: MIN_GPU_MOSAIC_SCENES,
                max: MAX_GPU_MOSAIC_SCENES,
            });
        }
        Ok(())
    }

    #[inline]
    pub(super) fn color_formula(
        cf: Option<&cogzilla_kernel::ColorFormula>,
    ) -> Result<cogzilla_gpu::GpuColorFormula, GpuEligibilityError> {
        match cf {
            None => Ok(cogzilla_gpu::GpuColorFormula {
                rgb_lut: None,
                saturation: None,
            }),
            Some(formula) => GpuRequirements {
                color_formula: Some(formula),
                ..GpuRequirements::default()
            }
            .check()
            .and_then(|ok| {
                ok.formula
                    .ok_or(GpuEligibilityError::UnsupportedColorFormula)
            }),
        }
    }

    #[inline]
    pub(super) fn expr_constants(prog: &crate::ExprProgram) -> GpuEligibility {
        use cogzilla_kernel::expr_vm::Op;
        if prog.ops().iter().any(|op| {
            matches!(op, Op::PushConst(x) if {
                !x.is_finite() || x.is_subnormal() || x.abs() > WEIGHTED_LIMIT
            })
        }) {
            return GpuEligibility::Fallback(GpuFallbackReason::DynamicRangeRisk);
        }
        GpuEligibility::Eligible
    }

    #[inline]
    pub(super) fn expr(
        prog: &crate::ExprProgram,
    ) -> Result<Vec<cogzilla_gpu::GpuInstr>, GpuEligibilityError> {
        GpuRequirements {
            expr: Some(prog),
            ..GpuRequirements::default()
        }
        .check()
        .and_then(|ok| {
            ok.instrs.ok_or(GpuEligibilityError::ExprFallback(
                GpuExprFallback::EmptyProgram,
            ))
        })
    }
}

/// An operation can be safe on a healthy device yet outside the WGSL domain.
/// A decline is local to the request, including under PolicyOverride::Always.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[must_use]
pub(super) enum GpuEligibility {
    Eligible,
    Fallback(GpuFallbackReason),
}

impl GpuBackend {
    pub(super) fn require(&self, decision: GpuEligibility) -> Option<()> {
        match decision {
            GpuEligibility::Eligible => Some(()),
            GpuEligibility::Fallback(reason) => {
                self.record_fallback(reason);
                None
            }
        }
    }

    pub(super) fn resolve_eligible<T>(&self, result: Result<T, GpuEligibilityError>) -> Option<T> {
        result
            .map_err(|err| {
                use GpuEligibilityError::*;
                self.record_fallback(match err {
                    UnsupportedResample(_)
                    | ScaleExceedsCap { .. }
                    | KernelWidensFixedTap { .. } => GpuFallbackReason::UnsupportedResample,
                    BandCountOutOfRange { .. } | MosaicScenesOutOfRange { .. } => {
                        GpuFallbackReason::Unsupported
                    }
                    UnsupportedColorFormula | ExprFallback(_) => GpuFallbackReason::UnsupportedSpec,
                    Numeric(reason) => reason,
                })
            })
            .ok()
    }

    pub(super) fn supported<T>(&self, value: Option<T>) -> Option<T> {
        value.or_else(|| {
            self.record_fallback(GpuFallbackReason::UnsupportedSpec);
            None
        })
    }
}

// With at most u32::MAX samples, (2 * 2^46)^2 * n fits in f32.
// Scaled weighted moments tolerate larger values, but pass 1 still sums
// w*v without scaling: reserve 24 bits for weight and 32 for count.
const SQUARE_LIMIT: f32 = (1u64 << 46) as f32;
const WEIGHT_LIMIT: f32 = (1u32 << 24) as f32;
const WEIGHTED_LIMIT: f32 = (1u128 << 70) as f32;

impl GpuEligibility {
    pub(super) fn sources(srcs: &[BandSource<'_>], op: GpuOp) -> Self {
        use cogzilla_raster::BandData;
        let limit = match op {
            GpuOp::Dem { .. } | GpuOp::SpeckleWindowed | GpuOp::Stats => SQUARE_LIMIT,
            // The single-band nearest/linear path has no squared or
            // reciprocal sample intermediates. Keep full-range rescaling.
            GpuOp::FusedColormapBilinear | GpuOp::ResampleBilinear => f32::MAX,
            _ => WEIGHTED_LIMIT,
        };
        for src in srcs {
            // GPU coordinate plans and slab offsets are f32 pixel centers.
            if src.ifd_w().max(src.ifd_h()) > 1 << 23 {
                return Self::Fallback(GpuFallbackReason::PrecisionDomainExceeded);
            }
            let (scale, offset) = src.scale_offset_f64().unwrap_or((1., 0.));
            if [scale, offset]
                .iter()
                .any(|&v| !v.is_finite() || f64::from(v as f32) != v)
            {
                return Self::Fallback(GpuFallbackReason::PrecisionDomainExceeded);
            }
            for block in src.blocks().iter().flatten() {
                if matches!(
                    block.data,
                    BandData::F64(_)
                        | BandData::U64 { .. }
                        | BandData::I64 { .. }
                        | BandData::ComplexF64 { .. }
                ) {
                    return Self::Fallback(GpuFallbackReason::PrecisionDomainExceeded);
                }
                if !block.stats.all_nodata
                    && [block.stats.min, block.stats.max].into_iter().any(|v| {
                        let value = v * scale as f32 + offset as f32;
                        v.is_finite()
                            && (!value.is_finite() || value.abs() > limit || value.is_subnormal())
                    })
                {
                    return Self::Fallback(GpuFallbackReason::DynamicRangeRisk);
                }
            }
        }
        Self::Eligible
    }

    pub(super) fn weighted_expression(instrs: &[cogzilla_gpu::GpuInstr], bands: &[&[f32]]) -> Self {
        if Self::uses_trig(instrs)
            && (instrs.iter().any(|ins| ins.imm_f32.abs() >= 1e7)
                || bands.iter().any(|band| band.iter().any(|x| x.abs() >= 1e7)))
        {
            return Self::Fallback(GpuFallbackReason::PrecisionDomainExceeded);
        }
        Self::Eligible
    }

    fn uses_trig(instrs: &[cogzilla_gpu::GpuInstr]) -> bool {
        use cogzilla_kernel::expr_vm::Op;
        [Op::Sin, Op::Cos, Op::Tan].iter().any(|op| {
            instrs
                .iter()
                .any(|ins| Some(ins.opcode) == op.wire_opcode())
        })
    }

    pub(super) fn expression(instrs: &[cogzilla_gpu::GpuInstr], srcs: &[BandSource<'_>]) -> Self {
        // Metal range reduction for native trig loses the quadrant at large
        // angles. Check both literal and decoded input ranges.
        if Self::uses_trig(instrs) {
            let large = |v: f32| v.abs() >= 1e7;
            if instrs.iter().any(|ins| large(ins.imm_f32))
                || srcs.iter().any(|src| {
                    let (scale, offset) = src.scale_offset().unwrap_or((1., 0.));
                    src.blocks().iter().flatten().any(|b| {
                        [b.stats.min, b.stats.max]
                            .iter()
                            .any(|v| large(v * scale + offset))
                    })
                })
            {
                return Self::Fallback(GpuFallbackReason::PrecisionDomainExceeded);
            }
        }
        Self::Eligible
    }

    pub(super) fn stats(pixels: &[f32]) -> Self {
        Self::samples(pixels, SQUARE_LIMIT)
    }

    fn samples(pixels: &[f32], limit: f32) -> Self {
        if pixels
            .iter()
            .any(|v| v.is_finite() && (v.abs() > limit || v.is_subnormal()))
        {
            return Self::Fallback(GpuFallbackReason::DynamicRangeRisk);
        }
        Self::Eligible
    }

    pub(super) fn lupton(planes: &[&[f32]; 3]) -> Self {
        if planes
            .iter()
            .any(|p| Self::samples(p, SQUARE_LIMIT) != Self::Eligible)
        {
            return Self::Fallback(GpuFallbackReason::DynamicRangeRisk);
        }
        Self::Eligible
    }

    pub(super) fn weighted(bands: &[&[f32]], cfg: &WeightedZonalConfig<'_>) -> Self {
        if [cfg.cov_eps, cfg.pixel_set_eps]
            .iter()
            .any(|v| !v.is_finite() || *v < 0.)
            || cfg.covs.iter().any(|&v| !(0.0..=1.0).contains(&v))
            || cfg.row_areas.iter().any(|&v| !v.is_finite() || v < 0.)
        {
            return Self::Fallback(GpuFallbackReason::UnsupportedSpec);
        }
        if cfg
            .row_areas
            .iter()
            .any(|&v| v > WEIGHT_LIMIT || v.is_subnormal())
            || cfg.covs.iter().any(|v| v.is_subnormal())
            || bands
                .iter()
                .any(|p| Self::samples(p, WEIGHTED_LIMIT) != Self::Eligible)
        {
            return Self::Fallback(GpuFallbackReason::DynamicRangeRisk);
        }
        Self::Eligible
    }

    pub(super) fn mosaic(
        method: cogzilla_gpu::GpuPixelSelection,
        input: &MosaicCompositeInput<'_>,
    ) -> Self {
        use cogzilla_gpu::GpuPixelSelection as Method;
        // Only the multi-band medoid squares unscaled distances. The
        // online mean and normalized stdev support high-magnitude scenes.
        let limit = match method {
            Method::Medoid if !matches!(input, MosaicCompositeInput::Single(_)) => SQUARE_LIMIT,
            _ => return Self::Eligible,
        };
        let risky = |plane: &&[f32]| Self::samples(plane, limit) != Self::Eligible;
        let outside = match input {
            MosaicCompositeInput::Single(p) => p.iter().any(risky),
            MosaicCompositeInput::Bands(p) => p.iter().flatten().any(risky),
            MosaicCompositeInput::Rgb(p) => p.iter().any(|band| band.iter().any(risky)),
        };
        if outside {
            Self::Fallback(GpuFallbackReason::DynamicRangeRisk)
        } else {
            Self::Eligible
        }
    }

    pub(super) fn terrain(alg: cogzilla_kernel::DemAlgorithm, dx: f32, dy: f32) -> Self {
        if alg.gpu_mode().is_none() || [dx, dy].iter().any(|v| !v.is_normal() || *v < 0.) {
            return Self::Fallback(GpuFallbackReason::UnsupportedSpec);
        }
        Self::Eligible
    }

    pub(super) fn pansharpen(params: &cogzilla_kernel::PansharpenParams) -> Self {
        if params.method.gpu_mode().is_none()
            || params
                .weights
                .iter()
                .any(|w| !w.is_finite() || w.is_subnormal() || w.abs() > 1.0)
        {
            return Self::Fallback(GpuFallbackReason::UnsupportedSpec);
        }
        Self::Eligible
    }

    pub(super) fn speckle(alg: SpeckleAlgorithm) -> Self {
        if alg.gpu_mode().is_none() || !alg.looks().is_finite() || alg.looks() > WEIGHT_LIMIT {
            Self::Fallback(GpuFallbackReason::UnsupportedSpec)
        } else {
            Self::Eligible
        }
    }

    #[cfg(feature = "zarr")]
    pub(super) fn temporal(
        op: cogzilla_zarr::TemporalOp,
        slices: &[cogzilla_zarr::TemporalSlice],
    ) -> Self {
        if !op.supports_gpu() || slices.is_empty() {
            return Self::Fallback(GpuFallbackReason::UnsupportedSpec);
        }
        for s in slices {
            let t = s.t_val;
            if !t.is_finite() || t.abs() > f64::from(SQUARE_LIMIT) {
                return Self::Fallback(GpuFallbackReason::DynamicRangeRisk);
            }
            // Any pair can be the only surviving observations after masking.
            if op == cogzilla_zarr::TemporalOp::TrendSlope
                && (f64::from(t as f32) != t || (t != 0. && t.abs() < 1e-12))
            {
                return Self::Fallback(GpuFallbackReason::PrecisionDomainExceeded);
            }
        }
        Self::Eligible
    }
}
