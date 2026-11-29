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
}

impl PansharpenMethod {
    /// Parse a method name or alias (`"brovey"`, `"ihs"`, `"weighted"`, `"vey"`), ASCII case-insensitive.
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
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Brovey => "brovey",
            Self::Ihs => "ihs",
            Self::Weighted => "weighted",
        }
    }

    /// GPU wire-mode opcode in `expr.wgsl` (`0 = Brovey/Weighted` multiplicative, `1 = Ihs` additive).
    #[inline(always)]
    pub const fn gpu_mode(self) -> u32 {
        match self {
            Self::Brovey | Self::Weighted => 0,
            Self::Ihs => 1,
        }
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
}

impl Default for PansharpenParams {
    fn default() -> Self {
        Self {
            method: PansharpenMethod::Brovey,
            weights: [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0],
            has_nir: false,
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
        })
    }
}
