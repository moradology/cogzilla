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
}

impl SpeckleAlgorithm {
    /// Canonical TiTiler/cogzilla algorithm identifier.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Lee { .. } => "lee",
            Self::GammaMap { .. } => "gamma_map",
        }
    }

    /// Odd window size in pixels (clamped to valid odd `[3, 15]`).
    #[inline]
    pub const fn window(self) -> u8 {
        let w = match self {
            Self::Lee { window, .. } | Self::GammaMap { window, .. } => window,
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
            Self::Lee { looks, .. } | Self::GammaMap { looks, .. } => {
                if looks < 0.25 { 0.25 } else { looks }
            }
        }
    }

    /// Whether to apply `10 * log10` dB conversion after filtering in linear power space.
    #[inline]
    pub const fn to_db(self) -> bool {
        match self {
            Self::Lee { to_db, .. } | Self::GammaMap { to_db, .. } => to_db,
        }
    }

    /// Destination pixel halo radius `(window - 1) / 2` required on every side of an output grid.
    #[inline]
    pub const fn halo_pixels(self) -> usize {
        (self.window() as usize) / 2
    }

    /// GPU shader mode integer (`0` = Lee MMSE, `1` = Gamma-MAP).
    #[inline(always)]
    pub const fn gpu_mode(self) -> u32 {
        match self {
            Self::Lee { .. } => 0,
            Self::GammaMap { .. } => 1,
        }
    }
}
