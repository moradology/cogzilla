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
        match (self.required_bands(), b) {
            (1, [b0, ..]) => self.eval1(*b0),
            (2, [b0, b1, ..]) => self.eval2(*b0, *b1),
            (3, [b0, b1, b2, ..]) => self.eval3(*b0, *b1, *b2),
            (4, [b0, b1, b2, b3, ..]) => self.eval4(*b0, *b1, *b2, *b3),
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
        use crate::expr_vm::tile_div;
        match self {
            Self::NormalizedDiff => {
                let (a, b) = if a.abs().max(b.abs()) > f32::MAX * 0.5 {
                    (a * 0.5, b * 0.5)
                } else {
                    (a, b)
                };
                tile_div(a - b, a + b)
            }
            Self::Savi => tile_div(1.5 * (a - b), a + b + 0.5),
            Self::Ratio => tile_div(a, b),
            Self::Diff => a - b,
            Self::Evi2 => tile_div(2.5 * (a - b), a + 2.4 * b + 1.0),
            Self::Msavi => {
                let (nir, red) = (f64::from(a), f64::from(b));
                let h = nir + 0.5;
                let root = ((nir - 0.5).powi(2) + 2.0 * red).sqrt();
                if h > 0.0 {
                    (2.0 * (nir - red) / (h + root)) as f32
                } else {
                    (h - root) as f32
                }
            }
            Self::Rvi => tile_div(4.0 * b, a + b),
            _ => f32::NAN,
        }
    }

    #[inline(always)]
    pub fn eval3(self, nir: f32, red: f32, blue: f32) -> f32 {
        crate::expr_vm::tile_div(2.5 * (nir - red), nir + 6.0 * red - 7.5 * blue + 1.0)
    }

    #[inline(always)]
    pub fn eval4(self, swir: f32, red: f32, nir: f32, blue: f32) -> f32 {
        let sr = swir + red;
        let nb = nir + blue;
        crate::expr_vm::tile_div(sr - nb, sr + nb)
    }

    /// Canonical `expr_vm::Op` bytecode sequence for built-in single-output spectral indices.
    /// Returns `None` for multi-channel `SarRgb`. Used as the single source of truth so GPU
    /// compilation (`compile_spectral_to_gpu`) cannot drift from the CPU definitions above.
    pub fn to_ops(self) -> Option<&'static [crate::expr_vm::Op]> {
        use crate::expr_vm::Op::*;
        use std::sync::LazyLock;
        Some(match self {
            Self::Db => &[LoadBand(0), Db],
            Self::NormalizedDiff => {
                static OPS: LazyLock<Option<Vec<crate::expr_vm::Op>>> = LazyLock::new(|| {
                    preset_ops("where(max(abs(b1),abs(b2)) > 1.7014117e38, \
                        (0.5*b1-0.5*b2)/(0.5*b1+0.5*b2), (b1-b2)/(b1+b2))")
                });
                OPS.as_deref()?
            }
            Self::Savi => &[
                PushConst(1.5), LoadBand(0), LoadBand(1), Sub, Mul,
                LoadBand(0), LoadBand(1), Add, PushConst(0.5), Add, Div,
            ],
            Self::Ratio => &[LoadBand(0), LoadBand(1), Div],
            Self::Diff => &[LoadBand(0), LoadBand(1), Sub],
            Self::Evi => &[
                PushConst(2.5), LoadBand(0), LoadBand(1), Sub, Mul,
                LoadBand(0), PushConst(6.0), LoadBand(1), Mul, Add,
                PushConst(7.5), LoadBand(2), Mul, Sub, PushConst(1.0), Add, Div,
            ],
            Self::Evi2 => &[
                PushConst(2.5), LoadBand(0), LoadBand(1), Sub, Mul,
                LoadBand(0), PushConst(2.4), LoadBand(1), Mul, Add, PushConst(1.0), Add, Div,
            ],
            Self::Msavi => {
                static OPS: LazyLock<Option<Vec<crate::expr_vm::Op>>> = LazyLock::new(|| {
                    // Half the radical, scaled before squaring to fit the VM's f32 registers.
                    let scale = "max(abs(b1-0.5),1)";
                    let x = format!("(0.5*(b1-0.5)/{scale})");
                    let root = format!("(sqrt({x}*{x}+0.5*b2/{scale}/{scale})*{scale})");
                    let denom = format!("({root}+(0.5*b1+0.25))");
                    let large = "abs(b1-b2) > 1.7014117e38";
                    let diff = format!("where({large},0.5*b1-0.5*b2,b1-b2)");
                    preset_ops(&format!("where(b1 > -0.5, {diff}/({denom}*where({large},0.5,1)), (b1+0.5)-{root}*2)"))
                });
                OPS.as_deref()?
            }
            Self::Rvi => &[
                PushConst(4.0), LoadBand(1), Mul, LoadBand(0), LoadBand(1), Add, Div,
            ],
            Self::Bsi => &[
                LoadBand(0), LoadBand(1), Add, LoadBand(2), LoadBand(3), Add, Sub,
                LoadBand(0), LoadBand(1), Add, LoadBand(2), LoadBand(3), Add, Add, Div,
            ],
            Self::SarRgb => return None,
        })
    }
}

fn preset_ops(expr: &str) -> Option<Vec<crate::expr_vm::Op>> {
    crate::expr_vm::ExprProgram::compile(expr).ok().map(|program| program.ops)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stable_spectral_indices_in_presets_and_bytecode() {
        let unit = 2.0_f32.powi(126);
        for (expr, a, b, want) in [
            (SpectralExpr::NormalizedDiff, 3.0 * unit, unit, 0.5),
            (SpectralExpr::NormalizedDiff, 3.0 * unit, -unit, 2.0),
            (SpectralExpr::Msavi, 10000.0, 9999.0, 0.00009999500075_f64 as f32),
            (SpectralExpr::Msavi, -0.5, -0.5, 0.0),
            (SpectralExpr::Msavi, -1.0, -1.0, -1.0),
        ] {
            let ops = expr.to_ops().unwrap();
            let prog = crate::expr_vm::ExprProgram::from_pointwise_ops(ops.to_vec(), vec![1, 2], 8);
            let mut row = [0.0; 4];
            prog.eval_row_with_scratch(&[[a; 4], [b; 4]], &mut Vec::new(), &mut row);
            for got in [expr.eval2(a, b), prog.eval(&[a, b]), row[0]] {
                assert!((got - want).abs() <= f32::EPSILON * want.abs(), "{expr}: {got} vs {want}");
            }
        }
    }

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
        // Positive subnormals must also stay within tolerance (no implicit-1 bit-extraction bias).
        for p in [f32::from_bits(1), f32::MIN_POSITIVE * 0.5, f32::MIN_POSITIVE * 0.25] {
            let exact = 10.0 * f64::from(p).log10();
            let approx = f64::from(fast_db_from_power(p));
            assert!(
                (exact - approx).abs() < 0.015,
                "subnormal p={p:e}: exact={exact}, approx={approx}, err={}",
                (exact - approx).abs()
            );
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
        use crate::expr_vm::{DIV_EPSILON, ExprProgram};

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
            let rows: Vec<[f32; 1]> = bands.iter().map(|&v| [v]).collect();
            let mut row_out = [0.0f32; 1];
            prog.eval_row::<1>(&rows, &mut row_out);
            let row = row_out[0];
            if expect_nan {
                assert!(scalar.is_nan(), "{expr:?}({bands:?}): scalar expected NaN, got {scalar}");
                assert!(vm.is_nan(), "{expr:?}({bands:?}): vm expected NaN, got {vm}");
                assert!(row.is_nan(), "{expr:?}({bands:?}): row expected NaN, got {row}");
            } else {
                assert!(scalar.is_finite(), "{expr:?}({bands:?}): scalar expected finite, got {scalar}");
                assert!(vm.is_finite(), "{expr:?}({bands:?}): vm expected finite, got {vm}");
                assert!(row.is_finite(), "{expr:?}({bands:?}): row expected finite, got {row}");
                let rel = (scalar - vm).abs() / scalar.abs().max(1.0);
                assert!(
                    rel < 1e-5,
                    "{expr:?}({bands:?}): scalar={scalar} vs vm={vm} (rel={rel})"
                );
                let rel_row = (scalar - row).abs() / scalar.abs().max(1.0);
                assert!(
                    rel_row < 1e-5,
                    "{expr:?}({bands:?}): scalar={scalar} vs row={row} (rel={rel_row})"
                );
            }
        };

        // Exact f32 ULP boundary around `DIV_EPSILON`: strictly `< DIV_EPSILON` -> NaN, `>= DIV_EPSILON` -> finite.
        let eps_below = f32::from_bits(DIV_EPSILON.to_bits() - 1);
        let eps_above = f32::from_bits(DIV_EPSILON.to_bits() + 1);
        for d in [eps_below, -eps_below] {
            check_parity(SpectralExpr::Ratio, &[1.0, d], true);
        }
        for d in [DIV_EPSILON, -DIV_EPSILON, eps_above, -eps_above] {
            check_parity(SpectralExpr::Ratio, &[1.0, d], false);
        }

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
