//! Shared 2-band `(U, V)` vector-field algorithm vocabulary across raster, kernel, and server crates.

/// Reference frame of the input `(U, V)` velocity components.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UvFrame {
    /// Auto-detect: `"grid"` for projected CRSes or rotated affines unless overridden by CF
    /// metadata (`eastward_*` / `northward_*`), `"earth"` otherwise.
    #[default]
    Auto,
    /// Input `(U, V)` are already true geographic `(East, North)` components.
    Earth,
    /// Input `(U, V)` are grid-aligned along source `(X, Y)` / pixel axes and must be rotated
    /// through the local Jacobian / meridian convergence angle into `(East, North)`.
    Grid,
}

impl UvFrame {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Earth => "earth",
            Self::Grid => "grid",
        }
    }

    #[inline]
    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "earth" => Some(Self::Earth),
            "grid" => Some(Self::Grid),
            _ => None,
        }
    }

    /// Resolve `Auto` into concrete `Earth` or `Grid` using CF `standard_name` attributes
    /// (when present), source CRS type, and source affine orientation.
    #[inline]
    pub fn resolve(
        self,
        src_crs_is_geographic_or_cylindrical: bool,
        src_affine_is_axis_aligned: bool,
        cf_standard_names: Option<(&str, &str)>,
    ) -> Self {
        match self {
            Self::Earth | Self::Grid => self,
            Self::Auto => {
                if let Some((u_name, v_name)) = cf_standard_names {
                    let u_low = u_name.trim().to_ascii_lowercase();
                    let v_low = v_name.trim().to_ascii_lowercase();
                    if u_low.starts_with("eastward_") && v_low.starts_with("northward_") {
                        return Self::Earth;
                    }
                    if (u_low.starts_with("x_") || u_low.contains("grid_eastward"))
                        && (v_low.starts_with("y_") || v_low.contains("grid_northward"))
                    {
                        return Self::Grid;
                    }
                }
                if src_crs_is_geographic_or_cylindrical && src_affine_is_axis_aligned {
                    Self::Earth
                } else {
                    Self::Grid
                }
            }
        }
    }
}

/// Speed units for meteorological wind barbs (`"m/s"` or `"kt"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VectorUnits {
    #[default]
    MetersPerSecond,
    Knots,
}

impl VectorUnits {
    /// Conversion factor from `m/s` to knots (`1 m/s = 1.943844 kt`).
    pub const MS_TO_KT: f32 = 1.943_844;

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MetersPerSecond => "m/s",
            Self::Knots => "kt",
        }
    }

    #[inline]
    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "m/s" | "ms" | "mps" => Some(Self::MetersPerSecond),
            "kt" | "kts" | "kn" | "knots" => Some(Self::Knots),
            _ => None,
        }
    }

    /// Multiplier that converts input speeds into WMO knots.
    #[inline]
    pub const fn to_knots_scale(self) -> f32 {
        match self {
            Self::MetersPerSecond => Self::MS_TO_KT,
            Self::Knots => 1.0,
        }
    }
}

/// Differential kinematic scalar measure computed from `(u_east, v_north)` in `s^-1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorKinematicsKind {
    Divergence,
    Vorticity,
    ShearStrain,
}

/// On-the-fly 2-band `(U, V)` vector-field algorithms.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VectorFieldAlgorithm {
    /// Horizontal divergence `du/dx + dv/dy - v * tan(lat) / R` (`s^-1`).
    Divergence { frame: UvFrame },
    /// Vertical relative vorticity `dv/dx - du/dy + u * tan(lat) / R` (`s^-1`).
    Vorticity { frame: UvFrame },
    /// Total horizontal shear strain `sqrt(D1^2 + D2^2)` (`s^-1`).
    ShearStrain { frame: UvFrame },
    /// Mapbox GL / Deck.gl-compatible RGBA8 or RGBA16 velocity texture (`R=u, G=v, B=speed, A=mask`).
    WindPng {
        frame: UvFrame,
        bit_depth: u8,
        u_range: Option<(f32, f32)>,
        v_range: Option<(f32, f32)>,
    },
    /// WMO meteorological wind barbs rasterized on a global deterministic pixel lattice.
    WindBarbs {
        frame: UvFrame,
        spacing_px: u16,
        barb_size_px: u16,
        units: VectorUnits,
        color: [u8; 4],
    },
    /// Downstream vector arrows scaled by speed up to `max_len_px`.
    Quiver {
        frame: UvFrame,
        spacing_px: u16,
        max_len_px: u16,
        max_speed: f32,
        color: [u8; 4],
    },
}

impl VectorFieldAlgorithm {
    /// Canonical algorithm name.
    #[inline]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Divergence { .. } => "divergence",
            Self::Vorticity { .. } => "vorticity",
            Self::ShearStrain { .. } => "shear_strain",
            Self::WindPng { .. } => "wind_png",
            Self::WindBarbs { .. } => "wind_barbs",
            Self::Quiver { .. } => "quiver",
        }
    }

    /// Reference frame setting of this algorithm.
    #[inline]
    pub const fn frame(&self) -> UvFrame {
        match *self {
            Self::Divergence { frame }
            | Self::Vorticity { frame }
            | Self::ShearStrain { frame }
            | Self::WindPng { frame, .. }
            | Self::WindBarbs { frame, .. }
            | Self::Quiver { frame, .. } => frame,
        }
    }

    /// Kinematic scalar variant when this is `Divergence`, `Vorticity`, or `ShearStrain`.
    #[inline]
    pub const fn kinematics_kind(&self) -> Option<VectorKinematicsKind> {
        match self {
            Self::Divergence { .. } => Some(VectorKinematicsKind::Divergence),
            Self::Vorticity { .. } => Some(VectorKinematicsKind::Vorticity),
            Self::ShearStrain { .. } => Some(VectorKinematicsKind::ShearStrain),
            _ => None,
        }
    }

    /// Destination-pixel halo radius required around the output tile/bbox.
    #[inline]
    pub fn halo_pixels(&self) -> u32 {
        match *self {
            Self::Divergence { .. } | Self::Vorticity { .. } | Self::ShearStrain { .. } => 1,
            Self::WindPng { .. } => 0,
            Self::WindBarbs { barb_size_px, .. } => {
                (((barb_size_px as f32) * 1.25).ceil() as u32 + 2).max(26)
            }
            Self::Quiver { max_len_px, .. } => {
                (((max_len_px as f32) * 1.25).ceil() as u32 + 2).max(26)
            }
        }
    }

    /// Output channel count (`1` for scalar kinematics, `4` for RGBA vector encodings/glyphs).
    #[inline]
    pub const fn output_channels(&self) -> usize {
        match self {
            Self::Divergence { .. } | Self::Vorticity { .. } | Self::ShearStrain { .. } => 1,
            Self::WindPng { .. } | Self::WindBarbs { .. } | Self::Quiver { .. } => 4,
        }
    }

    /// True when the algorithm outputs direct colorized/packed RGBA rather than scalar physics.
    #[inline]
    pub const fn is_rgba_output(&self) -> bool {
        self.output_channels() == 4
    }

    /// True for visual glyph overlays (`wind_barbs`, `quiver`) that are rejected on `/statistics`.
    #[inline]
    pub const fn is_visual_only(&self) -> bool {
        matches!(self, Self::WindBarbs { .. } | Self::Quiver { .. })
    }
}
