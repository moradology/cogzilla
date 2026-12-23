//! Numerical contracts shared by raster consumers.

/// Byte ramp with the original endpoints. A rounded reciprocal alone cannot
/// distinguish the upper endpoint from a value just below it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RescaleSpec {
    min: f32,
    max: f32,
    scale: f32,
}

impl RescaleSpec {
    pub const fn new(min: f32, max: f32) -> Self {
        let span = max - min;
        let scale = if span.abs() < 1e-20 || !span.is_finite() {
            0.0
        } else {
            255.0 / span
        };
        Self { min, max, scale }
    }

    /// Independent ramps for three channels.
    pub fn rgb(min: [f32; 3], max: [f32; 3]) -> [Self; 3] {
        std::array::from_fn(|i| Self::new(min[i], max[i]))
    }

    pub const fn min(self) -> f32 {
        self.min
    }
    pub const fn max(self) -> f32 {
        self.max
    }

    /// Approximate interior multiplier for vector kernels. Clamp endpoints separately.
    /// Zero signals that the kernel must use the endpoints directly.
    pub const fn scale(self) -> f32 {
        self.scale
    }

    /// Saturate in ramp order (including reversed ramps), then truncate.
    /// NaN samples, NaN bounds and zero-width ramps yield zero.
    #[inline]
    pub fn apply_u8(self, value: f32) -> u8 {
        if self.min < self.max {
            if value <= self.min {
                return 0;
            }
            if value >= self.max {
                return 255;
            }
        } else if self.min > self.max {
            if value >= self.min {
                return 0;
            }
            if value <= self.max {
                return 255;
            }
        } else {
            return 0;
        }
        self.interpolate_u8(value)
    }

    /// [`Self::apply_u8`], or `None` for a missing sample (`NaN`, `±Inf`).
    #[inline(always)]
    pub fn apply_finite_u8(self, value: f32) -> Option<u8> {
        // A value strictly inside the ramp is finite, so most samples need no separate test.
        if (value > self.min && value < self.max) || (value < self.min && value > self.max) {
            return Some(self.interpolate_u8(value));
        }
        value.is_finite().then(|| self.apply_u8(value))
    }

    #[inline(always)]
    fn interpolate_u8(self, value: f32) -> u8 {
        // Widen before subtraction and divide last so a rounded reciprocal
        // cannot move an exact integer ratio below its byte boundary.
        let min = f64::from(self.min);
        let span = f64::from(self.max) - min;
        ((f64::from(value) - min) * 255.0 / span) as u8
    }
}

/// Rounding applied before subsequent processing (e.g. rescaling hillshade).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rounding {
    Truncate,
    Floor,
    NearestEven,
    NearestAway,
}

impl Rounding {
    #[inline]
    pub fn apply_f32(self, value: f32) -> f32 {
        match self {
            Self::Truncate => value.trunc(),
            Self::Floor => value.floor(),
            Self::NearestEven => value.round_ties_even(),
            Self::NearestAway => value.round(),
        }
    }
}

/// Apply CF/GDAL linear unscaling `value * scale + offset` to an integer sample.
///
/// When both `scale` and `offset` are exact integers representable in `i128`, computes
/// `value * scale + offset` in exact `i128` arithmetic before casting to `f64` (preserving
/// cancellation precision above `2^53`). Fractional scales fall back to `(value as f64) * scale + offset`.
#[inline]
pub fn unpack_int_f64(value: i128, scale: f64, offset: f64) -> f64 {
    let exact_i128 = |f: f64| {
        (f.is_finite() && f.fract() == 0.0 && f >= i128::MIN as f64 && f < -(i128::MIN as f64))
            .then_some(f as i128)
    };
    if let (Some(s), Some(o)) = (exact_i128(scale), exact_i128(offset))
        && let Some(n) = value.checked_mul(s).and_then(|n| n.checked_add(o))
    {
        return n as f64;
    }
    (value as f64) * scale + offset
}

/// Which samples participate in an order statistic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PopulationPolicy {
    FiniteOnly,
    ExcludeNan,
}

/// Filter without allocating or converting the retained samples. The projection
/// is used only for classification, so exact integer order is preserved.
pub fn filter_quantile_population<T: Copy>(
    values: impl Iterator<Item = T>,
    policy: PopulationPolicy,
    project: impl Fn(T) -> f64,
) -> impl Iterator<Item = T> {
    values.filter(move |&v| match policy {
        PopulationPolicy::FiniteOnly => project(v).is_finite(),
        PopulationPolicy::ExcludeNan => !project(v).is_nan(),
    })
}

/// Weight of the center pixel relative to the local mean in linear power.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpeckleWeightModel {
    Lee1980,
    Kuan1985,
}

impl SpeckleWeightModel {
    /// Squared coefficients of variation of the image (variance / mean²)
    /// and multiplicative noise (1 / looks), respectively.
    #[inline]
    pub fn weight(self, ci2: f64, cu2: f64) -> f64 {
        if ci2 <= 0.0 {
            return 0.0;
        }
        let w = 1.0 - cu2 / ci2;
        match self {
            Self::Lee1980 => w,
            Self::Kuan1985 => w / (1.0 + cu2),
        }
        .clamp(0.0, 1.0)
    }
}

/// Mask inactive samples **before** multiplication. Even infinite and NaN
/// padding must contribute zero, while active samples retain their values.
#[inline]
pub fn sanitize_inactive_tap(value: f32, weight: f32) -> f32 {
    if weight == 0.0 { 0.0 } else { value }
}
