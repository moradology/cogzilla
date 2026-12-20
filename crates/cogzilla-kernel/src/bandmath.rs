const DIV_EPSILON: f32 = rastermath::Program::DIV_EPSILON;
pub use rastermath::math::fast_db_from_power;

/// Tile-rendering division policy: `|d| < DIV_EPSILON` maps to `NaN` (transparent/nodata).
#[inline(always)]
pub(crate) fn tile_div_f32(n: f32, d: f32) -> f32 {
    if d.abs() < DIV_EPSILON {
        f32::NAN
    } else {
        n / d
    }
}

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
        use crate::bandmath::tile_div_f32 as tile_div;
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
        tile_div_f32(2.5 * (nir - red), nir + 6.0 * red - 7.5 * blue + 1.0)
    }

    #[inline(always)]
    pub fn eval4(self, swir: f32, red: f32, nir: f32, blue: f32) -> f32 {
        let sr = swir + red;
        let nb = nir + blue;
        tile_div_f32(sr - nb, sr + nb)
    }

    /// Canonical `expr_vm::Op` bytecode sequence for built-in single-output spectral indices.
    /// Returns `None` for multi-channel `SarRgb`. Used as the single source of truth so GPU
    /// compilation (`compile_spectral_to_gpu`) cannot drift from the CPU definitions above.
    #[cfg(feature = "expr-vm")]
    pub fn to_ops(self) -> Option<&'static [crate::expr_vm::Op]> {
        use crate::expr_vm::Op::*;
        use std::sync::LazyLock;
        Some(match self {
            Self::Db => &[LoadBand(0), Db],
            Self::NormalizedDiff => {
                static OPS: LazyLock<Option<Vec<crate::expr_vm::Op>>> = LazyLock::new(|| {
                    preset_ops(
                        "where(max(abs(b1),abs(b2)) > 1.7014117e38, \
                        (0.5*b1-0.5*b2)/(0.5*b1+0.5*b2), (b1-b2)/(b1+b2))",
                    )
                });
                OPS.as_deref()?
            }
            Self::Savi => &[
                PushConst(1.5),
                LoadBand(0),
                LoadBand(1),
                Sub,
                Mul,
                LoadBand(0),
                LoadBand(1),
                Add,
                PushConst(0.5),
                Add,
                Div,
            ],
            Self::Ratio => &[LoadBand(0), LoadBand(1), Div],
            Self::Diff => &[LoadBand(0), LoadBand(1), Sub],
            Self::Evi => &[
                PushConst(2.5),
                LoadBand(0),
                LoadBand(1),
                Sub,
                Mul,
                LoadBand(0),
                PushConst(6.0),
                LoadBand(1),
                Mul,
                Add,
                PushConst(7.5),
                LoadBand(2),
                Mul,
                Sub,
                PushConst(1.0),
                Add,
                Div,
            ],
            Self::Evi2 => &[
                PushConst(2.5),
                LoadBand(0),
                LoadBand(1),
                Sub,
                Mul,
                LoadBand(0),
                PushConst(2.4),
                LoadBand(1),
                Mul,
                Add,
                PushConst(1.0),
                Add,
                Div,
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
                    preset_ops(&format!(
                        "where(b1 > -0.5, {diff}/({denom}*where({large},0.5,1)), (b1+0.5)-{root}*2)"
                    ))
                });
                OPS.as_deref()?
            }
            Self::Rvi => &[
                PushConst(4.0),
                LoadBand(1),
                Mul,
                LoadBand(0),
                LoadBand(1),
                Add,
                Div,
            ],
            Self::Bsi => &[
                LoadBand(0),
                LoadBand(1),
                Add,
                LoadBand(2),
                LoadBand(3),
                Add,
                Sub,
                LoadBand(0),
                LoadBand(1),
                Add,
                LoadBand(2),
                LoadBand(3),
                Add,
                Add,
                Div,
            ],
            Self::SarRgb => return None,
        })
    }
}

#[cfg(feature = "expr-vm")]
fn preset_ops(expr: &str) -> Option<Vec<crate::expr_vm::Op>> {
    crate::expr_vm::PointwiseProgram::compile(expr)
        .ok()
        .map(|program| program.ops().to_vec())
}

#[cfg(test)]
mod tests;
