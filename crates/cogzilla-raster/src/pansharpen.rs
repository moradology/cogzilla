//! Shared pansharpening types and WGSL wire-mode mappings (`#726` / `#806`).

/// Supported pansharpening intensity-injection methods.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PansharpenMethod {
    /// Classic multiplicative Brovey ratio: `OUT_i = MS_i * PAN / I`.
    Brovey,
    /// Generalized Intensity-Hue-Saturation additive injection: `OUT_i = MS_i + (PAN - I)`.
    Ihs,
    /// Weighted pseudo-panchromatic multiplicative injection (supports 4th NIR weight).
    Weighted,
    /// High-Pass Modulation: `OUT_i = MS_i * PAN / (PAN_lowpass + eps)`.
    Hpm,
}

impl PansharpenMethod {
    /// Parse a method name or alias (`"brovey"`, `"ihs"`, `"weighted"`, `"vey"`, `"hpm"`), ASCII case-insensitive.
    pub fn from_str_opt(s: &str) -> Option<Self> {
        let b = s.as_bytes();
        if b.len() > 16 {
            return None;
        }
        let mut buf = [0u8; 16];
        for (dst, &src) in buf.iter_mut().zip(b) {
            *dst = src.to_ascii_lowercase();
        }
        match std::str::from_utf8(&buf[..b.len()]).ok()? {
            "brovey" => Some(Self::Brovey),
            "ihs" => Some(Self::Ihs),
            "weighted" | "vey" => Some(Self::Weighted),
            "hpm" => Some(Self::Hpm),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Brovey => "brovey",
            Self::Ihs => "ihs",
            Self::Weighted => "weighted",
            Self::Hpm => "hpm",
        }
    }

    /// All [`PansharpenMethod`] variants in declaration order.
    pub const ALL: [Self; 4] = [Self::Brovey, Self::Ihs, Self::Weighted, Self::Hpm];

    /// GPU wire-mode opcode in `expr.wgsl` (`0 = Brovey/Weighted` multiplicative, `1 = Ihs` additive,
    /// `None` for CPU-only `Hpm` which requires a spatial low-pass PAN halo).
    #[inline(always)]
    pub const fn gpu_mode(self) -> Option<u32> {
        match self {
            Self::Brovey | Self::Weighted => Some(0),
            Self::Ihs => Some(1),
            Self::Hpm => None,
        }
    }
}

impl std::fmt::Display for PansharpenMethod {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for PansharpenMethod {
    type Err = crate::ParseEnumError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_str_opt(s).ok_or_else(|| {
            crate::ParseEnumError(format!(
                "unknown pansharpen method '{s}' (expected one of: brovey, ihs, weighted, hpm)"
            ))
        })
    }
}

/// Validated parameters for multi-band / multi-asset pansharpening.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PansharpenParams {
    pub method: PansharpenMethod,
    /// Normalized channel weights over `[R, G, B, NIR]` summing to `1.0`.
    pub weights: [f32; 4],
    /// `true` when 4 multispectral bands `[R, G, B, NIR]` + `PAN` are supplied (`5` total inputs).
    pub has_nir: bool,
    /// MS-to-PAN GSD ratio (`>= 1.0`, default `2.0`) used by [`PansharpenMethod::Hpm`].
    pub hpm_ratio: f32,
}

/// Default MS-to-PAN GSD ratio used by [`PansharpenMethod::Hpm`].
pub const DEFAULT_HPM_RATIO: f32 = 2.0;

impl Default for PansharpenParams {
    fn default() -> Self {
        Self {
            method: PansharpenMethod::Brovey,
            weights: [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0],
            has_nir: false,
            hpm_ratio: DEFAULT_HPM_RATIO,
        }
    }
}

impl PansharpenParams {
    /// Construct normalized parameters for `3` (`[R, G, B]`) or `4` (`[R, G, B, NIR]`) MS bands.
    pub fn from_weights(
        method: PansharpenMethod,
        weights: Option<&[f32]>,
        has_nir: bool,
    ) -> Result<Self, String> {
        let expected = if has_nir { 4 } else { 3 };
        let mut w = [0.0f32; 4];
        match weights {
            Some(slice) => {
                if slice.len() != expected {
                    return Err(format!(
                        "pansharpen weights length ({}) must match multispectral band count ({expected})",
                        slice.len()
                    ));
                }
                if slice.iter().any(|x| !x.is_finite()) {
                    return Err("pansharpen weights must all be finite numbers".into());
                }
                let sum: f64 = slice.iter().map(|&x| f64::from(x)).sum();
                if !sum.is_finite() || sum <= 1e-6 {
                    return Err("sum of pansharpen weights must be strictly positive".into());
                }
                for (dst, &src) in w.iter_mut().zip(slice) {
                    *dst = (f64::from(src) / sum) as f32;
                }
            }
            None => {
                if has_nir {
                    w = [0.25, 0.25, 0.25, 0.25];
                } else {
                    w = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0];
                }
            }
        }
        Ok(Self {
            method,
            weights: w,
            has_nir,
            hpm_ratio: DEFAULT_HPM_RATIO,
        })
    }

    /// Override the MS-to-PAN GSD ratio (`1.0..=32.0`) used by [`PansharpenMethod::Hpm`].
    ///
    /// Any positive finite ratio is accepted and clamped to `1.0..=32.0`; non-positive or
    /// non-finite values are ignored.
    #[inline]
    pub fn with_hpm_ratio(mut self, ratio: f32) -> Self {
        if ratio.is_finite() && ratio > 0.0 {
            self.hpm_ratio = ratio.clamp(1.0, 32.0);
        }
        self
    }

    /// Derive an equivalent MS-to-PAN GSD ratio from an explicit Gaussian low-pass `sigma`.
    #[inline]
    pub fn with_hpm_sigma(mut self, sigma: f32) -> Self {
        if sigma.is_finite() && sigma > 0.0 {
            let box_r = (1.732_050_8 * sigma - 0.5).round().clamp(1.0, 16.0);
            self.hpm_ratio = (box_r * 2.0).clamp(1.0, 32.0);
        }
        self
    }

    /// Low-pass box filter half-width in PAN pixels (`0` for pointwise methods, `>= 1` for `Hpm`).
    #[inline]
    pub fn hpm_radius(self) -> usize {
        if self.method != PansharpenMethod::Hpm {
            return 0;
        }
        let ratio = if self.hpm_ratio >= 1.0 { self.hpm_ratio } else { 2.0 };
        ((ratio * 0.5).round() as usize).clamp(1, 16)
    }

    /// Halo collar in PAN pixels required on all 4 sides of the PAN strip/tile (`hpm_radius()`).
    #[inline]
    pub fn hpm_halo(self) -> usize {
        self.hpm_radius()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_weights_initializes_default_hpm_ratio_and_with_hpm_ratio_applies_positive_values() {
        let p = PansharpenParams::from_weights(PansharpenMethod::Hpm, None, false).unwrap();
        assert_eq!(p.hpm_ratio, 2.0);
        assert_eq!(p.hpm_radius(), 1);
        assert_eq!(PansharpenParams::default().hpm_ratio, 2.0);

        // Positive finite ratios < 1.0 are applied and clamped to 1.0 instead of ignored.
        let p_half = p.with_hpm_ratio(0.5);
        assert_eq!(p_half.hpm_ratio, 1.0);
        assert_eq!(p_half.hpm_radius(), 1);

        // Standard ratios in 1.0..=32.0 are preserved; ratios > 32.0 clamp to 32.0.
        let p4 = p.with_hpm_ratio(4.0);
        assert_eq!(p4.hpm_ratio, 4.0);
        assert_eq!(p4.hpm_radius(), 2);
        assert_eq!(p.with_hpm_ratio(100.0).hpm_ratio, 32.0);

        // Non-positive and non-finite ratios are ignored (preserving existing value).
        assert_eq!(p4.with_hpm_ratio(0.0).hpm_ratio, 4.0);
        assert_eq!(p4.with_hpm_ratio(-2.0).hpm_ratio, 4.0);
        assert_eq!(p4.with_hpm_ratio(f32::NAN).hpm_ratio, 4.0);
        assert_eq!(p4.with_hpm_ratio(f32::INFINITY).hpm_ratio, 4.0);
    }

    #[test]
    fn method_parsing_aliases_and_gpu_modes() {
        for method in PansharpenMethod::ALL {
            assert_eq!(PansharpenMethod::from_str_opt(method.as_str()), Some(method));
            assert_eq!(method.to_string(), method.as_str());
        }
        assert_eq!(PansharpenMethod::from_str_opt("BROVEY"), Some(PansharpenMethod::Brovey));
        assert_eq!(PansharpenMethod::from_str_opt("Ihs"), Some(PansharpenMethod::Ihs));
        assert_eq!(PansharpenMethod::from_str_opt("vey"), Some(PansharpenMethod::Weighted));
        assert_eq!(PansharpenMethod::from_str_opt("VEY"), Some(PansharpenMethod::Weighted));
        assert_eq!(PansharpenMethod::from_str_opt("HPM"), Some(PansharpenMethod::Hpm));
        assert_eq!(PansharpenMethod::from_str_opt(""), None);
        assert_eq!(PansharpenMethod::from_str_opt("this_string_is_way_too_long"), None);

        assert_eq!(PansharpenMethod::Brovey.gpu_mode(), Some(0));
        assert_eq!(PansharpenMethod::Weighted.gpu_mode(), Some(0));
        assert_eq!(PansharpenMethod::Ihs.gpu_mode(), Some(1));
        assert_eq!(PansharpenMethod::Hpm.gpu_mode(), None);
    }

    #[test]
    fn from_weights_normalization_and_validation_errors() {
        // Default weights for 3-band and 4-band
        let rgb = PansharpenParams::from_weights(PansharpenMethod::Brovey, None, false).unwrap();
        assert!(!rgb.has_nir);
        assert!((rgb.weights[0] + rgb.weights[1] + rgb.weights[2] - 1.0).abs() < 1e-6);
        assert_eq!(rgb.weights[3], 0.0);

        let rgbn = PansharpenParams::from_weights(PansharpenMethod::Weighted, None, true).unwrap();
        assert!(rgbn.has_nir);
        assert_eq!(rgbn.weights, [0.25, 0.25, 0.25, 0.25]);

        // Custom weights are normalized to sum to 1.0
        let custom3 = PansharpenParams::from_weights(PansharpenMethod::Ihs, Some(&[2.0, 4.0, 4.0]), false).unwrap();
        assert!((custom3.weights[0] - 0.2).abs() < 1e-6);
        assert!((custom3.weights[1] - 0.4).abs() < 1e-6);
        assert!((custom3.weights[2] - 0.4).abs() < 1e-6);
        assert_eq!(custom3.weights[3], 0.0);

        let custom4 = PansharpenParams::from_weights(PansharpenMethod::Weighted, Some(&[1.0, 2.0, 3.0, 4.0]), true).unwrap();
        assert!((custom4.weights[0] - 0.1).abs() < 1e-6);
        assert!((custom4.weights[3] - 0.4).abs() < 1e-6);

        // Length mismatches
        assert!(PansharpenParams::from_weights(PansharpenMethod::Brovey, Some(&[1.0, 1.0]), false).is_err());
        assert!(PansharpenParams::from_weights(PansharpenMethod::Brovey, Some(&[1.0, 1.0, 1.0, 1.0]), false).is_err());
        assert!(PansharpenParams::from_weights(PansharpenMethod::Brovey, Some(&[1.0, 1.0, 1.0]), true).is_err());

        // Non-finite and non-positive sum
        assert!(PansharpenParams::from_weights(PansharpenMethod::Brovey, Some(&[f32::NAN, 1.0, 1.0]), false).is_err());
        assert!(PansharpenParams::from_weights(PansharpenMethod::Brovey, Some(&[f32::INFINITY, 1.0, 1.0]), false).is_err());
        assert!(PansharpenParams::from_weights(PansharpenMethod::Brovey, Some(&[0.0, 0.0, 0.0]), false).is_err());
        assert!(PansharpenParams::from_weights(PansharpenMethod::Brovey, Some(&[-2.0, 1.0, 1.0]), false).is_err());
        assert!(PansharpenParams::from_weights(PansharpenMethod::Brovey, Some(&[1e-7, 1e-7, 1e-7]), false).is_err());
    }

    #[test]
    fn with_hpm_sigma_and_halo_radius_behaviour() {
        // Pointwise methods always have 0 halo/radius
        for method in [PansharpenMethod::Brovey, PansharpenMethod::Ihs, PansharpenMethod::Weighted] {
            let p = PansharpenParams::from_weights(method, None, false).unwrap().with_hpm_ratio(8.0);
            assert_eq!(p.hpm_radius(), 0);
            assert_eq!(p.hpm_halo(), 0);
        }

        // HPM sigma conversion and clamping
        let base = PansharpenParams::from_weights(PansharpenMethod::Hpm, None, false).unwrap();
        let s1 = base.with_hpm_sigma(2.0);
        // 1.7320508 * 2.0 - 0.5 = 2.964 -> round = 3.0 -> ratio = 6.0 -> radius = 3
        assert_eq!(s1.hpm_ratio, 6.0);
        assert_eq!(s1.hpm_radius(), 3);
        assert_eq!(s1.hpm_halo(), 3);

        // Very small positive sigma clamps box_r to 1.0 -> ratio 2.0
        assert_eq!(base.with_hpm_sigma(0.01).hpm_ratio, 2.0);
        // Large sigma clamps box_r to 16.0 -> ratio 32.0 -> radius 16
        let big = base.with_hpm_sigma(50.0);
        assert_eq!(big.hpm_ratio, 32.0);
        assert_eq!(big.hpm_radius(), 16);

        // Non-positive / non-finite sigma ignored
        assert_eq!(s1.with_hpm_sigma(0.0).hpm_ratio, 6.0);
        assert_eq!(s1.with_hpm_sigma(-1.0).hpm_ratio, 6.0);
        assert_eq!(s1.with_hpm_sigma(f32::NAN).hpm_ratio, 6.0);
        assert_eq!(s1.with_hpm_sigma(f32::INFINITY).hpm_ratio, 6.0);

        // Struct with manually constructed sub-1.0 hpm_ratio falls back to 2.0 -> radius 1
        let manual = PansharpenParams {
            method: PansharpenMethod::Hpm,
            hpm_ratio: 0.25,
            ..PansharpenParams::default()
        };
        assert_eq!(manual.hpm_radius(), 1);
    }
}
