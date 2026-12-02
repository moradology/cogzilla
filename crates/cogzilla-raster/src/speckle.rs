/// Windowed SAR multiplicative speckle filter configuration shared across raster, kernel, and server crates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SpeckleAlgorithm {
    /// Lee (1980) local-statistics MMSE speckle filter in linear power domain.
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
                if looks < 0.25 { 0.25 } else { looks }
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
            Self::Lee { window, looks, .. } => Self::Lee { window, looks, to_db },
            Self::GammaMap { window, looks, .. } => Self::GammaMap { window, looks, to_db },
            Self::RefinedLee { window, looks, .. } => Self::RefinedLee { window, looks, to_db },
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
mod tests {
    use super::*;

    #[test]
    fn window_clamping_odd_enforcing_and_halo_pixels() {
        let cases = [
            (0u8, 3u8, 1usize),
            (1, 3, 1),
            (2, 3, 1),
            (3, 3, 1),
            (4, 5, 2),
            (5, 5, 2),
            (6, 7, 3),
            (7, 7, 3),
            (14, 15, 7),
            (15, 15, 7),
            (16, 15, 7),
            (255, 15, 7),
        ];
        for (raw, expected_w, expected_halo) in cases {
            for alg in [
                SpeckleAlgorithm::Lee { window: raw, looks: 1.0, to_db: false },
                SpeckleAlgorithm::GammaMap { window: raw, looks: 1.0, to_db: false },
                SpeckleAlgorithm::RefinedLee { window: raw, looks: 1.0, to_db: false },
            ] {
                assert_eq!(alg.window(), expected_w, "raw={raw}, alg={alg:?}");
                assert_eq!(alg.halo_pixels(), expected_halo, "raw={raw}, alg={alg:?}");
            }
        }
    }

    #[test]
    fn looks_clamping_to_db_toggle_and_gpu_mode() {
        for (raw, expected) in [(-10.0f32, 0.25), (0.0, 0.25), (0.1, 0.25), (0.25, 0.25), (4.5, 4.5)] {
            let lee = SpeckleAlgorithm::Lee { window: 7, looks: raw, to_db: false };
            assert_eq!(lee.looks(), expected);
            let gm = SpeckleAlgorithm::GammaMap { window: 7, looks: raw, to_db: false };
            assert_eq!(gm.looks(), expected);
            let rl = SpeckleAlgorithm::RefinedLee { window: 7, looks: raw, to_db: false };
            assert_eq!(rl.looks(), expected);
        }

        let lee = SpeckleAlgorithm::Lee { window: 9, looks: 2.0, to_db: false };
        assert!(!lee.to_db());
        assert_eq!(lee.with_to_db(true), SpeckleAlgorithm::Lee { window: 9, looks: 2.0, to_db: true });
        assert!(lee.with_to_db(true).to_db());
        assert_eq!(lee.gpu_mode(), Some(0));

        let gm = SpeckleAlgorithm::GammaMap { window: 5, looks: 3.0, to_db: true };
        assert!(gm.to_db());
        assert_eq!(gm.with_to_db(false), SpeckleAlgorithm::GammaMap { window: 5, looks: 3.0, to_db: false });
        assert_eq!(gm.gpu_mode(), Some(1));

        let rl = SpeckleAlgorithm::RefinedLee { window: 11, looks: 4.0, to_db: false };
        assert_eq!(rl.with_to_db(true), SpeckleAlgorithm::RefinedLee { window: 11, looks: 4.0, to_db: true });
        assert_eq!(rl.gpu_mode(), None);
    }

    #[test]
    fn from_str_aliases_whitespace_and_errors() {
        assert_eq!(
            "  LEE  ".parse::<SpeckleAlgorithm>().unwrap(),
            SpeckleAlgorithm::Lee { window: 7, looks: 1.0, to_db: false }
        );
        assert_eq!(
            "GammaMap".parse::<SpeckleAlgorithm>().unwrap(),
            SpeckleAlgorithm::GammaMap { window: 7, looks: 1.0, to_db: false }
        );
        assert_eq!(
            "gamma_map".parse::<SpeckleAlgorithm>().unwrap(),
            SpeckleAlgorithm::GammaMap { window: 7, looks: 1.0, to_db: false }
        );
        assert_eq!(
            "refinedlee".parse::<SpeckleAlgorithm>().unwrap(),
            SpeckleAlgorithm::RefinedLee { window: 7, looks: 1.0, to_db: false }
        );
        assert_eq!(
            "  REFINED_LEE\n".parse::<SpeckleAlgorithm>().unwrap(),
            SpeckleAlgorithm::RefinedLee { window: 7, looks: 1.0, to_db: false }
        );
        assert!("".parse::<SpeckleAlgorithm>().is_err());
        assert!("frost".parse::<SpeckleAlgorithm>().is_err());
    }
}
