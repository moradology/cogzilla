/// Windowed SAR multiplicative speckle filter configuration shared across raster, kernel, and server crates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SpeckleAlgorithm {
    /// Lee (1980) local-statistics MMSE speckle filter in linear power domain.
    /// Uses [Lee weighting](crate::SpeckleWeightModel::Lee1980) on the full window.
    Lee {
        /// Odd filter kernel width in pixels (`3..=15`, default `7`).
        window: u8,
        /// Equivalent number of looks (`>= 0.25`, default `1.0`).
        looks: f32,
        /// Convert filtered linear power output to decibels (`10 * log10(x)`).
        to_db: bool,
    },
    /// Gamma-MAP (Lopes et al. 1990) maximum a posteriori speckle filter in linear power domain.
    GammaMap {
        /// Odd filter kernel width in pixels (`3..=15`, default `7`).
        window: u8,
        /// Equivalent number of looks (`>= 0.25`, default `1.0`).
        looks: f32,
        /// Convert filtered linear power output to decibels (`10 * log10(x)`).
        to_db: bool,
    },
    /// Lee (1981) 8-directional edge-aligned Refined Lee speckle filter in linear power domain.
    /// Uses the same Lee weight on directional statistics, or the full window without an edge.
    RefinedLee {
        /// Odd filter kernel width in pixels (`3..=15`, default `7`).
        window: u8,
        /// Equivalent number of looks (`>= 0.25`, default `1.0`).
        looks: f32,
        /// Convert filtered linear power output to decibels (`10 * log10(x)`).
        to_db: bool,
    },
}

impl SpeckleAlgorithm {
    /// Canonical TiTiler/cogzilla algorithm identifier.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Lee { .. } => "lee",
            Self::GammaMap { .. } => "gamma_map",
            Self::RefinedLee { .. } => "refined_lee",
        }
    }

    /// Odd window size in pixels (clamped to valid odd `[3, 15]`).
    #[inline]
    pub const fn window(self) -> u8 {
        let w = match self {
            Self::Lee { window, .. }
            | Self::GammaMap { window, .. }
            | Self::RefinedLee { window, .. } => window,
        };
        if w < 3 {
            3
        } else if w > 15 {
            15
        } else if w % 2 == 0 {
            w + 1
        } else {
            w
        }
    }

    /// Equivalent number of looks (`looks >= 0.25`).
    #[inline]
    pub const fn looks(self) -> f32 {
        match self {
            Self::Lee { looks, .. }
            | Self::GammaMap { looks, .. }
            | Self::RefinedLee { looks, .. } => {
                if looks < 0.25 {
                    0.25
                } else {
                    looks
                }
            }
        }
    }

    /// Whether to apply `10 * log10` dB conversion after filtering in linear power space.
    #[inline]
    pub const fn to_db(self) -> bool {
        match self {
            Self::Lee { to_db, .. }
            | Self::GammaMap { to_db, .. }
            | Self::RefinedLee { to_db, .. } => to_db,
        }
    }

    /// Return a copy of this speckle algorithm configuration with `to_db` overridden.
    #[inline]
    pub const fn with_to_db(self, to_db: bool) -> Self {
        match self {
            Self::Lee { window, looks, .. } => Self::Lee {
                window,
                looks,
                to_db,
            },
            Self::GammaMap { window, looks, .. } => Self::GammaMap {
                window,
                looks,
                to_db,
            },
            Self::RefinedLee { window, looks, .. } => Self::RefinedLee {
                window,
                looks,
                to_db,
            },
        }
    }

    /// Destination pixel halo radius `(window - 1) / 2` required on every side of an output grid.
    #[inline]
    pub const fn halo_pixels(self) -> usize {
        (self.window() as usize) / 2
    }

    /// GPU shader mode integer (`0` = Lee MMSE, `1` = Gamma-MAP; `None` for CPU-only `RefinedLee`).
    #[inline(always)]
    pub const fn gpu_mode(self) -> Option<u32> {
        match self {
            Self::Lee { .. } => Some(0),
            Self::GammaMap { .. } => Some(1),
            Self::RefinedLee { .. } => None,
        }
    }
}

impl std::fmt::Display for SpeckleAlgorithm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::str::FromStr for SpeckleAlgorithm {
    type Err = crate::ParseEnumError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "lee" => Ok(Self::Lee {
                window: 7,
                looks: 1.0,
                to_db: false,
            }),
            "gamma_map" | "gammamap" => Ok(Self::GammaMap {
                window: 7,
                looks: 1.0,
                to_db: false,
            }),
            "refined_lee" | "refinedlee" => Ok(Self::RefinedLee {
                window: 7,
                looks: 1.0,
                to_db: false,
            }),
            _ => Err(crate::ParseEnumError(format!(
                "unknown speckle algorithm '{s}' (expected one of: lee, gamma_map, refined_lee)"
            ))),
        }
    }
}

#[cfg(test)]
mod tests;
