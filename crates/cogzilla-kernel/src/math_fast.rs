//! Fast approximations shared with rastermath 0.3, whose math helpers are private.

/// Near-zero denominator guard shared with `rastermath` and `common_expr_vm.wgsl`: tile
/// rendering maps `|denom| < DIV_EPSILON` to `NaN` (transparent/nodata pixel).
pub(crate) const DIV_EPSILON: f32 = rastermath::Program::DIV_EPSILON;

/// Fast IEEE-754 `10 * log10(power)` for linear power to decibels (dB).
///
/// Accurate to `< 0.01 dB` across the entire positive `f32` range (including subnormals),
/// returning `NaN` for `power <= 0.0` or `NaN` and `+inf` for `+inf`.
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

/// Fast, branchless `atan(x)` accurate to `< 5e-7` rad across all finite `f32`, with exact
/// IEEE-754 handling of `NaN`, `±inf`, and `±0.0`.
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

/// Fast, branchless `atan2(y, x)` accurate to `< 5e-7` rad across all finite `(y, x)`, with exact
/// IEEE-754 handling of `NaN`, `±inf`, and `(±0, ±0)`.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_atan_matches_std_and_special_values() {
        for x in [
            -1e6_f32, -10.0, -2.0, -1.0, -0.5, -0.1, -0.0, 0.0, 0.1, 0.5, 1.0, 2.0, 10.0, 1e6,
        ] {
            let got = fast_atan_f32(x);
            let want = x.atan();
            assert!(
                (got - want).abs() < 5e-7,
                "atan({x}): got {got}, want {want}"
            );
        }
        assert!(fast_atan_f32(f32::NAN).is_nan());
        assert_eq!(fast_atan_f32(f32::INFINITY), f32::INFINITY.atan());
        assert_eq!(fast_atan_f32(f32::NEG_INFINITY), f32::NEG_INFINITY.atan());
        assert_eq!(fast_atan_f32(0.0).to_bits(), 0.0_f32.to_bits());
        assert_eq!(fast_atan_f32(-0.0).to_bits(), (-0.0_f32).to_bits());
    }

    #[test]
    fn fast_atan2_matches_std_quadrants_and_special_values() {
        let coords = [-3.0_f32, -1.0, -0.25, -0.0, 0.0, 0.25, 1.0, 3.0];
        for &y in &coords {
            for &x in &coords {
                let got = fast_atan2_f32(y, x);
                let want = y.atan2(x);
                assert!(
                    (got - want).abs() < 5e-7 && got.is_sign_negative() == want.is_sign_negative(),
                    "atan2({y}, {x}): got {got}, want {want}"
                );
            }
        }
        assert!(fast_atan2_f32(f32::NAN, 1.0).is_nan());
        assert!(fast_atan2_f32(1.0, f32::NAN).is_nan());
        assert_eq!(fast_atan2_f32(f32::INFINITY, 1.0), f32::INFINITY.atan2(1.0));
        assert_eq!(
            fast_atan2_f32(1.0, f32::NEG_INFINITY),
            1.0_f32.atan2(f32::NEG_INFINITY)
        );
        assert_eq!(
            fast_atan2_f32(f32::INFINITY, f32::NEG_INFINITY),
            f32::INFINITY.atan2(f32::NEG_INFINITY)
        );
    }

    #[cfg(feature = "expr-vm")]
    #[test]
    fn fast_db_matches_rastermath_vm() {
        // Tripwire against silent drift: rastermath does not guarantee exact bit patterns
        // across 0.3.x patch releases, so update this copy if upstream changes the approximation.
        let prog = rastermath::PointwiseProgram::compile("db(b1)").expect("compile db(b1)");
        for p in [
            f32::NAN,
            f32::NEG_INFINITY,
            -1.0,
            -0.0,
            0.0,
            f32::from_bits(1),
            1e-20,
            1e-6,
            1.0,
            10.0,
            1e10,
            f32::INFINITY,
        ] {
            let got = fast_db_from_power(p);
            let want = prog.eval_by_band_number(&[p]);
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "db({p}): local {got} != rastermath {want}"
            );
        }
    }
}
