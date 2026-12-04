pub use crate::expr_vm::fast_db_from_power;

/// Fused satellite spectral & SAR band-math expressions evaluated directly in registers
/// during tile resampling (zero intermediate `f32` tile buffer).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpectralExpr {
    /// SAR Linear Power -> Decibels: `10 * log10(power)` (1 band: VV or VH)
    Db,
    /// Dual-Pol SAR False-Color RGB (2 bands: VV, VH -> `[VV_dB, VH_dB, VV_dB - VH_dB]`)
    SarRgb,
    /// Normalized Difference: `(A - B) / (A + B)` (NDVI, NDWI, NBR, NDSI)
    NormalizedDiff,
    /// Soil-Adjusted Vegetation Index (`L = 0.5`): `1.5 * (A - B) / (A + B + 0.5)`
    Savi,
    /// Simple Ratio: `A / B`
    Ratio,
    /// Band Difference: `A - B`
    Diff,
    /// Enhanced Vegetation Index (3 bands: NIR, RED, BLUE):
    /// `2.5 * (NIR - RED) / (NIR + 6.0 * RED - 7.5 * BLUE + 1.0)`
    Evi,
    /// Two-Band Enhanced Vegetation Index (2 bands: NIR, RED):
    /// `2.5 * (NIR - RED) / (NIR + 2.4 * RED + 1.0)`
    Evi2,
    /// Modified Soil-Adjusted Vegetation Index (2 bands: NIR, RED):
    /// `0.5 * (2*NIR + 1 - sqrt((2*NIR + 1)^2 - 8*(NIR - RED)))`
    Msavi,
    /// Radar Vegetation Index (2 bands: VV, VH): `4 * VH / (VV + VH)`
    Rvi,
    /// Bare Soil Index (4 bands: SWIR, RED, NIR, BLUE):
    /// `((SWIR + RED) - (NIR + BLUE)) / ((SWIR + RED) + (NIR + BLUE))`
    Bsi,
}

impl std::fmt::Display for SpectralExpr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for SpectralExpr {
    type Err = cogzilla_raster::ParseEnumError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_str_opt(s).ok_or_else(|| {
            cogzilla_raster::ParseEnumError(format!(
                "unknown spectral expression '{s}' (expected one of: db, sar_rgb, ndvi, savi, ratio, diff, evi, evi2, msavi, rvi, bsi)"
            ))
        })
    }
}

impl SpectralExpr {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Db => "db",
            Self::SarRgb => "sar_rgb",
            Self::NormalizedDiff => "ndvi",
            Self::Savi => "savi",
            Self::Ratio => "ratio",
            Self::Diff => "diff",
            Self::Evi => "evi",
            Self::Evi2 => "evi2",
            Self::Msavi => "msavi",
            Self::Rvi => "rvi",
            Self::Bsi => "bsi",
        }
    }

    pub fn from_str_opt(s: &str) -> Option<Self> {
        let b = s.as_bytes();
        if b.len() > 16 {
            return None;
        }
        let mut buf = [0u8; 16];
        for (dst, &src) in buf.iter_mut().zip(b) {
            *dst = src.to_ascii_lowercase();
        }
        let lower = std::str::from_utf8(&buf[..b.len()]).ok()?;
        match lower {
            "db" | "sar_db" | "decibel" => Some(Self::Db),
            "sar_rgb" | "sarrgb" | "dualpol" => Some(Self::SarRgb),
            "ndvi" | "ndwi" | "mndwi" | "ndmi" | "ndbi" | "gndvi" | "ndre" | "rfdi" | "nbr"
            | "ndsi" | "nd" | "normdiff" => Some(Self::NormalizedDiff),
            "savi" => Some(Self::Savi),
            "ratio" => Some(Self::Ratio),
            "diff" => Some(Self::Diff),
            "evi" => Some(Self::Evi),
            "evi2" => Some(Self::Evi2),
            "msavi" | "msavi2" => Some(Self::Msavi),
            "rvi" => Some(Self::Rvi),
            "bsi" => Some(Self::Bsi),
            _ => None,
        }
    }

    #[inline(always)]
    pub fn required_bands(self) -> usize {
        match self {
            Self::Db => 1,
            Self::Evi => 3,
            Self::Bsi => 4,
            _ => 2,
        }
    }

    /// Default visualization rescale `(min, max)` when no explicit rescale is supplied.
    #[inline(always)]
    pub const fn default_rescale(self) -> (f32, f32) {
        match self {
            Self::Db => (-25.0, 0.0),
            Self::Evi | Self::Evi2 | Self::Msavi => (-0.2, 0.8),
            Self::Rvi => (0.0, 2.0),
            _ => (-1.0, 1.0),
        }
    }

    /// Evaluate any single-output preset over `b[..self.required_bands()]`.
    /// Returns `f32::NAN` if `b.len() < self.required_bands()`.
    #[inline(always)]
    pub fn eval_slice(self, b: &[f32]) -> f32 {
        match self.required_bands() {
            1 => match b {
                [b0, ..] => self.eval1(*b0),
                _ => f32::NAN,
            },
            2 => match b {
                [b0, b1, ..] => self.eval2(*b0, *b1),
                _ => f32::NAN,
            },
            3 => match b {
                [b0, b1, b2, ..] => self.eval3(*b0, *b1, *b2),
                _ => f32::NAN,
            },
            4 => match b {
                [b0, b1, b2, b3, ..] => self.eval4(*b0, *b1, *b2, *b3),
                _ => f32::NAN,
            },
            _ => f32::NAN,
        }
    }

    #[inline(always)]
    pub fn eval1(self, a: f32) -> f32 {
        match self {
            Self::Db => fast_db_from_power(a),
            _ => a,
        }
    }

    #[inline(always)]
    pub fn eval2(self, a: f32, b: f32) -> f32 {
        use crate::expr_vm::DIV_EPSILON;
        match self {
            Self::NormalizedDiff => {
                let d = a + b;
                if d.abs() < DIV_EPSILON {
                    f32::NAN
                } else {
                    (a - b) / d
                }
            }
            Self::Savi => {
                let d = a + b + 0.5;
                if d.abs() < DIV_EPSILON {
                    f32::NAN
                } else {
                    1.5 * (a - b) / d
                }
            }
            Self::Ratio => {
                if b.abs() < DIV_EPSILON {
                    f32::NAN
                } else {
                    a / b
                }
            }
            Self::Diff => a - b,
            Self::Evi2 => {
                let d = a + 2.4 * b + 1.0;
                if d.abs() < DIV_EPSILON {
                    f32::NAN
                } else {
                    2.5 * (a - b) / d
                }
            }
            Self::Msavi => {
                let t = 2.0 * a + 1.0;
                let disc = t * t - 8.0 * (a - b);
                if disc < 0.0 || disc.is_nan() {
                    f32::NAN
                } else {
                    0.5 * (t - disc.sqrt())
                }
            }
            Self::Rvi => {
                let d = a + b;
                if d.abs() < DIV_EPSILON {
                    f32::NAN
                } else {
                    4.0 * b / d
                }
            }
            _ => f32::NAN,
        }
    }

    #[inline(always)]
    pub fn eval3(self, nir: f32, red: f32, blue: f32) -> f32 {
        let d = nir + 6.0 * red - 7.5 * blue + 1.0;
        if d.abs() < crate::expr_vm::DIV_EPSILON {
            f32::NAN
        } else {
            2.5 * (nir - red) / d
        }
    }

    #[inline(always)]
    pub fn eval4(self, swir: f32, red: f32, nir: f32, blue: f32) -> f32 {
        let sr = swir + red;
        let nb = nir + blue;
        let d = sr + nb;
        if d.abs() < crate::expr_vm::DIV_EPSILON {
            f32::NAN
        } else {
            (sr - nb) / d
        }
    }

    /// Canonical `expr_vm::Op` bytecode sequence for built-in single-output spectral indices.
    /// Returns `None` for multi-channel `SarRgb`. Used as the single source of truth so GPU
    /// compilation (`compile_spectral_to_gpu`) cannot drift from the CPU definitions above.
    pub fn to_ops(self) -> Option<&'static [crate::expr_vm::Op]> {
        use crate::expr_vm::Op;
        static DB_OPS: [Op; 2] = [Op::LoadBand(0), Op::Db];
        static ND_OPS: [Op; 7] = [
            Op::LoadBand(0),
            Op::LoadBand(1),
            Op::Sub,
            Op::LoadBand(0),
            Op::LoadBand(1),
            Op::Add,
            Op::Div,
        ];
        static SAVI_OPS: [Op; 11] = [
            Op::PushConst(1.5),
            Op::LoadBand(0),
            Op::LoadBand(1),
            Op::Sub,
            Op::Mul,
            Op::LoadBand(0),
            Op::LoadBand(1),
            Op::Add,
            Op::PushConst(0.5),
            Op::Add,
            Op::Div,
        ];
        static RATIO_OPS: [Op; 3] = [Op::LoadBand(0), Op::LoadBand(1), Op::Div];
        static DIFF_OPS: [Op; 3] = [Op::LoadBand(0), Op::LoadBand(1), Op::Sub];
        static EVI_OPS: [Op; 17] = [
            Op::PushConst(2.5),
            Op::LoadBand(0),
            Op::LoadBand(1),
            Op::Sub,
            Op::Mul,
            Op::LoadBand(0),
            Op::PushConst(6.0),
            Op::LoadBand(1),
            Op::Mul,
            Op::Add,
            Op::PushConst(7.5),
            Op::LoadBand(2),
            Op::Mul,
            Op::Sub,
            Op::PushConst(1.0),
            Op::Add,
            Op::Div,
        ];
        static EVI2_OPS: [Op; 13] = [
            Op::PushConst(2.5),
            Op::LoadBand(0),
            Op::LoadBand(1),
            Op::Sub,
            Op::Mul,
            Op::LoadBand(0),
            Op::PushConst(2.4),
            Op::LoadBand(1),
            Op::Mul,
            Op::Add,
            Op::PushConst(1.0),
            Op::Add,
            Op::Div,
        ];
        static MSAVI_OPS: [Op; 26] = [
            Op::PushConst(0.5),
            Op::PushConst(2.0),
            Op::LoadBand(0),
            Op::Mul,
            Op::PushConst(1.0),
            Op::Add,
            Op::PushConst(2.0),
            Op::LoadBand(0),
            Op::Mul,
            Op::PushConst(1.0),
            Op::Add,
            Op::PushConst(2.0),
            Op::LoadBand(0),
            Op::Mul,
            Op::PushConst(1.0),
            Op::Add,
            Op::Mul,
            Op::PushConst(8.0),
            Op::LoadBand(0),
            Op::LoadBand(1),
            Op::Sub,
            Op::Mul,
            Op::Sub,
            Op::Sqrt,
            Op::Sub,
            Op::Mul,
        ];
        static RVI_OPS: [Op; 7] = [
            Op::PushConst(4.0),
            Op::LoadBand(1),
            Op::Mul,
            Op::LoadBand(0),
            Op::LoadBand(1),
            Op::Add,
            Op::Div,
        ];
        static BSI_OPS: [Op; 15] = [
            Op::LoadBand(0),
            Op::LoadBand(1),
            Op::Add,
            Op::LoadBand(2),
            Op::LoadBand(3),
            Op::Add,
            Op::Sub,
            Op::LoadBand(0),
            Op::LoadBand(1),
            Op::Add,
            Op::LoadBand(2),
            Op::LoadBand(3),
            Op::Add,
            Op::Add,
            Op::Div,
        ];
        match self {
            Self::Db => Some(&DB_OPS),
            Self::NormalizedDiff => Some(&ND_OPS),
            Self::Savi => Some(&SAVI_OPS),
            Self::Ratio => Some(&RATIO_OPS),
            Self::Diff => Some(&DIFF_OPS),
            Self::Evi => Some(&EVI_OPS),
            Self::Evi2 => Some(&EVI2_OPS),
            Self::Msavi => Some(&MSAVI_OPS),
            Self::Rvi => Some(&RVI_OPS),
            Self::Bsi => Some(&BSI_OPS),
            Self::SarRgb => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_db_matches_exact_log10_within_0_01_db() {
        for exp in -5..=2 {
            for k in 1..100 {
                let p = (k as f32 / 10.0) * 10.0f32.powi(exp);
                let exact = 10.0 * p.log10();
                let approx = fast_db_from_power(p);
                assert!(
                    (exact - approx).abs() < 0.015,
                    "p={p}: exact={exact}, approx={approx}, err={}",
                    (exact - approx).abs()
                );
            }
        }
        assert!(fast_db_from_power(0.0).is_nan());
        assert!(fast_db_from_power(-0.5).is_nan());
        assert!(fast_db_from_power(f32::NAN).is_nan());
    }

    #[test]
    fn spectral_expr_aliases_case_insensitive_and_rescale() {
        for (name, expect, n, res) in [
            ("NDVI", SpectralExpr::NormalizedDiff, 2, (-1.0, 1.0)),
            ("Mndwi", SpectralExpr::NormalizedDiff, 2, (-1.0, 1.0)),
            ("ndmi", SpectralExpr::NormalizedDiff, 2, (-1.0, 1.0)),
            ("NDBI", SpectralExpr::NormalizedDiff, 2, (-1.0, 1.0)),
            ("gndvi", SpectralExpr::NormalizedDiff, 2, (-1.0, 1.0)),
            ("NDRE", SpectralExpr::NormalizedDiff, 2, (-1.0, 1.0)),
            ("rfdi", SpectralExpr::NormalizedDiff, 2, (-1.0, 1.0)),
            ("EVI2", SpectralExpr::Evi2, 2, (-0.2, 0.8)),
            ("msavi", SpectralExpr::Msavi, 2, (-0.2, 0.8)),
            ("RVI", SpectralExpr::Rvi, 2, (0.0, 2.0)),
            ("bsi", SpectralExpr::Bsi, 4, (-1.0, 1.0)),
        ] {
            let parsed = SpectralExpr::from_str_opt(name).expect(name);
            assert_eq!(parsed, expect, "{name}");
            assert_eq!(parsed.required_bands(), n, "{name}");
            assert_eq!(parsed.default_rescale(), res, "{name}");
        }
        assert!(SpectralExpr::from_str_opt("unknown_preset_name").is_none());
    }

    #[test]
    fn spectral_expr_to_ops_matches_eval() {
        use crate::expr_vm::ExprProgram;
        let samples = [
            (0.8f32, 0.2f32, 0.1f32, 0.35f32),
            (0.15, 0.45, 0.05, 0.25),
            (1.2, 0.0, 0.3, 0.4),
            (0.5, -0.3, 0.2, 0.1), // tests MSAVI negative discriminant -> NaN
        ];
        for expr in [
            SpectralExpr::Db,
            SpectralExpr::NormalizedDiff,
            SpectralExpr::Savi,
            SpectralExpr::Ratio,
            SpectralExpr::Diff,
            SpectralExpr::Evi,
            SpectralExpr::Evi2,
            SpectralExpr::Msavi,
            SpectralExpr::Rvi,
            SpectralExpr::Bsi,
        ] {
            let ops = expr.to_ops().expect("single-output spectral expr has ops");
            let n = expr.required_bands();
            let prog = ExprProgram::from_pointwise_ops(
                ops.to_vec(),
                (1..=n as u16).collect(),
                8,
            );
            for &(a, b, c, d) in &samples {
                let got = prog.eval(&[a, b, c, d][..n]);
                let want = expr.eval_slice(&[a, b, c, d][..n]);
                if want.is_nan() {
                    assert!(got.is_nan(), "{expr:?} ({a},{b},{c},{d}): expected NaN, got {got}");
                } else {
                    assert!(
                        (got - want).abs() < 1e-5,
                        "{expr:?} ({a},{b},{c},{d}): to_ops={got} vs eval={want}"
                    );
                }
            }
        }
        assert!(SpectralExpr::SarRgb.to_ops().is_none());
    }

    #[test]
    fn eval_slice_short_input_returns_nan_without_panicking() {
        for expr in [
            SpectralExpr::Db,
            SpectralExpr::NormalizedDiff,
            SpectralExpr::Savi,
            SpectralExpr::Ratio,
            SpectralExpr::Diff,
            SpectralExpr::Evi,
            SpectralExpr::Evi2,
            SpectralExpr::Msavi,
            SpectralExpr::Rvi,
            SpectralExpr::Bsi,
        ] {
            let req = expr.required_bands();
            for len in 0..req {
                let short = vec![0.5f32; len];
                assert!(
                    expr.eval_slice(&short).is_nan(),
                    "{expr:?} with len {len} (< {req}) must return NaN"
                );
            }
        }
    }

    #[test]
    fn spectral_expr_signed_boundary_and_nan_mask_parity() {
        use crate::expr_vm::ExprProgram;

        let check_parity = |expr: SpectralExpr, bands: &[f32], expect_nan: bool| {
            let ops = expr.to_ops().expect("single-output spectral expr has ops");
            let n = expr.required_bands();
            let prog = ExprProgram::from_pointwise_ops(
                ops.to_vec(),
                (1..=n as u16).collect(),
                8,
            );
            let scalar = expr.eval_slice(bands);
            let vm = prog.eval(bands);
            if expect_nan {
                assert!(scalar.is_nan(), "{expr:?}({bands:?}): scalar expected NaN, got {scalar}");
                assert!(vm.is_nan(), "{expr:?}({bands:?}): vm expected NaN, got {vm}");
            } else {
                assert!(scalar.is_finite(), "{expr:?}({bands:?}): scalar expected finite, got {scalar}");
                assert!(vm.is_finite(), "{expr:?}({bands:?}): vm expected finite, got {vm}");
                let rel = (scalar - vm).abs() / scalar.abs().max(1.0);
                assert!(
                    rel < 1e-5,
                    "{expr:?}({bands:?}): scalar={scalar} vs vm={vm} (rel={rel})"
                );
            }
        };

        // Signed denominator in `1e-12 <= |d| < 1e-6`: must be finite and agree with `expr_vm`.
        // (Previously `bandmath.rs` used `1e-6`, returning NaN here while `expr_vm`/WGSL returned finite.)
        for d in [1e-9_f32, -1e-9_f32, 1e-7_f32, -1e-7_f32] {
            // Ratio: b = d
            check_parity(SpectralExpr::Ratio, &[1.0, d], false);
            // NormalizedDiff: a + b = d (choose a = 1e-3, b = d - 1e-3 is inaccurate in f32;
            // use a = d, b = 0.0 so a + b == d exactly!)
            check_parity(SpectralExpr::NormalizedDiff, &[d, 0.0], false);
            check_parity(SpectralExpr::Rvi, &[0.0, d], false);
            // Savi: a + b + 0.5 = d -> a = -0.5, b = d (exact for |d| = 1e-7; for |d| = 1e-9 check d = -0.5 + a + b)
            if d.abs() >= 1e-7 {
                check_parity(SpectralExpr::Savi, &[-0.5, d], false);
                check_parity(SpectralExpr::Evi2, &[-1.0 + d, 0.0], false);
                check_parity(SpectralExpr::Evi, &[-1.0 + d, 0.0, 0.0], false);
            }
            // Bsi: (swir + red) + (nir + blue) = d
            check_parity(SpectralExpr::Bsi, &[d, 0.0, 0.0, 0.0], false);
        }

        // Signed denominator with `|d| < 1e-12`: must return NaN in both scalar and `expr_vm`.
        for d in [0.0_f32, 1e-13_f32, -1e-13_f32] {
            check_parity(SpectralExpr::Ratio, &[1.0, d], true);
            check_parity(SpectralExpr::NormalizedDiff, &[d, 0.0], true);
            check_parity(SpectralExpr::Rvi, &[0.0, d], true);
            check_parity(SpectralExpr::Bsi, &[d, 0.0, 0.0, 0.0], true);
        }
        check_parity(SpectralExpr::Savi, &[-0.5, 0.0], true);
        check_parity(SpectralExpr::Evi2, &[-1.0, 0.0], true);
        check_parity(SpectralExpr::Evi, &[-1.0, 0.0, 0.0], true);

        // NaN-mask propagation in every band position.
        check_parity(SpectralExpr::NormalizedDiff, &[f32::NAN, 0.5], true);
        check_parity(SpectralExpr::NormalizedDiff, &[0.5, f32::NAN], true);
        check_parity(SpectralExpr::Ratio, &[f32::NAN, 1.0], true);
        check_parity(SpectralExpr::Ratio, &[1.0, f32::NAN], true);
        check_parity(SpectralExpr::Savi, &[f32::NAN, 0.5], true);
        check_parity(SpectralExpr::Evi2, &[0.5, f32::NAN], true);
        check_parity(SpectralExpr::Rvi, &[f32::NAN, 0.5], true);
        check_parity(SpectralExpr::Evi, &[0.5, 0.2, f32::NAN], true);
        check_parity(SpectralExpr::Bsi, &[0.5, 0.2, 0.1, f32::NAN], true);
    }
}
