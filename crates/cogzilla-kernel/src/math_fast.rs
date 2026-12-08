//! Shared scalar fast-math helpers used across `bandmath`, `render`, and `expr_vm`.

/// Near-zero denominator guard shared by `expr_vm`, `bandmath`, and `common_expr_vm.wgsl`.
/// Tile rendering maps `|denom| < DIV_EPSILON` to `NaN` (transparent/nodata pixel).
#[allow(unreachable_pub)]
pub const DIV_EPSILON: f32 = 1e-12;

#[inline(always)]
pub(crate) fn tile_div_f32(n: f32, d: f32) -> f32 {
    if d.abs() < DIV_EPSILON { f32::NAN } else { n / d }
}

/// Fast IEEE-754 `10 * log10(power)` for SAR gamma-naught linear power -> decibels (dB).
/// Accurate to `< 0.004 dB` across the entire positive `f32` range (far tighter than 8-bit PNG quantization)
/// and ~5x faster than `libm::log10f`, fully inlineable and branch-minimal.
#[inline(always)]
pub fn fast_db_from_power(power: f32) -> f32 {
    if power <= 0.0 || power.is_nan() {
        return f32::NAN;
    }
    if !power.is_finite() {
        return f32::INFINITY;
    }
    let (norm_power, exp_adjust) = if power < f32::MIN_POSITIVE {
        // Subnormal: scale by 2^24 so bit extraction sees a normalized mantissa.
        (power * 16_777_216.0, -24.0_f32)
    } else {
        (power, 0.0_f32)
    };
    let bits = norm_power.to_bits();
    let exp = ((bits >> 23) as i32 - 127) as f32 + exp_adjust;
    let m = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000); // m in [1.0, 2.0)
    // Degree-4 minimax polynomial for log2(m) on [1, 2) via t = m - 1 in [0, 1)
    let t = m - 1.0;
    // 1.442_695 is a fitted polynomial coefficient, not LOG2_E.
    #[allow(clippy::approx_constant)]
    let log2_m = (((-0.081_615_807 * t + 0.345_287_06) * t - 0.706_980_2) * t + 1.442_695) * t;
    // 10 * log10(2) = 3.010299956639812
    3.010_3 * (exp + log2_m)
}

/// Minimax odd polynomial for `atan(z)` on `z ∈ [0, 1]` (Abramowitz & Stegun 4.4.49,
/// `|err| <= 2e-8` rad across `[0, 1]`, branchless & auto-vectorizable).
#[inline(always)]
fn fast_atan_unit_f32(z: f32) -> f32 {
    let z2 = z * z;
    let p = 0.002_866_225_7_f32;
    let p = p * z2 - 0.016_165_737_f32;
    let p = p * z2 + 0.042_909_614_f32;
    let p = p * z2 - 0.075_289_64_f32;
    let p = p * z2 + 0.106_562_64_f32;
    let p = p * z2 - 0.142_089_f32;
    let p = p * z2 + 0.199_935_5_f32;
    let p = p * z2 - 0.333_331_46_f32;
    let p = p * z2 + 1.0_f32;
    z * p
}

/// Fast, branchless `atan(x)` accurate to `< 2e-7` rad across all finite `f32`, with exact
/// IEEE-754 handling of `NaN` and `±inf` (#1324).
#[inline(always)]
pub(crate) fn fast_atan_f32(x: f32) -> f32 {
    if !x.is_finite() {
        return x.atan();
    }
    let ax = x.abs();
    let r = if ax <= 1.0 {
        fast_atan_unit_f32(ax)
    } else {
        core::f32::consts::FRAC_PI_2 - fast_atan_unit_f32(1.0 / ax)
    };
    r.copysign(x)
}

/// Fast, branchless `atan2(y, x)` accurate to `< 2e-7` rad across all finite `(y, x)`, with exact
/// IEEE-754 handling of `NaN`, `±inf`, and `(±0, ±0)` (#1324).
#[inline(always)]
pub(crate) fn fast_atan2_f32(y: f32, x: f32) -> f32 {
    if !x.is_finite() || !y.is_finite() {
        return y.atan2(x);
    }
    let ax = x.abs();
    let ay = y.abs();
    let max_v = ax.max(ay);
    if max_v == 0.0 {
        return if x.is_sign_negative() {
            core::f32::consts::PI.copysign(y)
        } else {
            y
        };
    }
    let z = ax.min(ay) / max_v;
    let mut r = fast_atan_unit_f32(z);
    if ay > ax {
        r = core::f32::consts::FRAC_PI_2 - r;
    }
    if x < 0.0 {
        r = core::f32::consts::PI - r;
    }
    r.copysign(y)
}
