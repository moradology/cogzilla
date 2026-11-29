//! Shared DEM derivative and terrain RGB encoding algorithm vocabulary.
//!
//! One declaration shared by `cogzilla-kernel`, `cogzilla-gpu`, and `cogzilla-server`.
//! The `alg_mode` wire integers written into `terrain.wgsl` are derived directly from
//! [`DemAlgorithm::gpu_mode`].

/// Surface curvature measure evaluated from a 3x3 elevation stencil (`m^-1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CurvatureKind {
    /// Classical differential-geometry mean curvature `H = (kappa_p + kappa_t) / 2`.
    #[default]
    Mean,
    /// Profile curvature along the line of steepest descent (`kappa_p`).
    Profile,
    /// Planform curvature of the contour line (`kappa_c`).
    Planform,
    /// Tangential normal curvature perpendicular to steepest descent (`kappa_t`).
    Tangential,
    /// Gaussian curvature `K = kappa_1 * kappa_2 = (z_xx * z_yy - z_xy^2) / (1 + p^2 + q^2)^2`.
    Gaussian,
}

impl CurvatureKind {
    /// Canonical lowercase name accepted by query parameters and `algorithm_params`.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mean => "mean",
            Self::Profile => "profile",
            Self::Planform => "planform",
            Self::Tangential => "tangential",
            Self::Gaussian => "gaussian",
        }
    }

    /// Parse a curvature kind string (case-sensitive canonical values).
    #[inline]
    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s {
            "mean" => Some(Self::Mean),
            "profile" => Some(Self::Profile),
            "planform" => Some(Self::Planform),
            "tangential" => Some(Self::Tangential),
            "gaussian" => Some(Self::Gaussian),
            _ => None,
        }
    }

    /// Sub-mode integer written into `TerrainParams._pad1` for `alg_mode == 7`.
    #[inline(always)]
    pub const fn gpu_submode(self) -> u32 {
        match self {
            Self::Mean => 0,
            Self::Profile => 1,
            Self::Planform => 2,
            Self::Tangential => 3,
            Self::Gaussian => 4,
        }
    }
}

/// Flow-partitioning method used for specific catchment area accumulation in `Twi` and `Spi`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FlowMethod {
    /// Tarboton (1997) D-infinity continuous triangular-facet flow partitioning.
    #[default]
    DInf,
    /// Quinn et al. (1991) Multiple Flow Direction weighted by slope × contour width.
    Mfd,
    /// Single steepest-descent D8 neighbor flow routing.
    D8,
}

impl FlowMethod {
    /// Canonical lowercase name accepted by query parameters and `algorithm_params`.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DInf => "d_inf",
            Self::Mfd => "mfd",
            Self::D8 => "d8",
        }
    }

    /// Parse a flow-routing method string (ASCII case-insensitive).
    #[inline]
    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "d_inf" | "dinf" => Some(Self::DInf),
            "mfd" => Some(Self::Mfd),
            "d8" => Some(Self::D8),
            _ => None,
        }
    }
}

/// Flow-direction integer encoding convention for `D8Flow`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum D8Convention {
    /// ESRI power-of-two clockwise from East (`E=1, SE=2, S=4, SW=8, W=16, NW=32, N=64, NE=128`; `0` = pit/outlet).
    #[default]
    Esri,
    /// TauDEM `1..=8` counter-clockwise from East (`E=1, NE=2, N=3, NW=4, W=5, SW=6, S=7, SE=8`; `0` = pit/outlet).
    TauDem,
}

impl D8Convention {
    /// Canonical lowercase name accepted by query parameters and `algorithm_params`.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Esri => "esri",
            Self::TauDem => "tau_dem",
        }
    }

    /// Parse a D8 flow convention string (ASCII case-insensitive).
    #[inline]
    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "esri" => Some(Self::Esri),
            "tau_dem" | "taudem" => Some(Self::TauDem),
            _ => None,
        }
    }
}

/// On-the-fly DEM derivative algorithms and RGB elevation encodings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DemAlgorithm {
    /// TiTiler's shaded relief in `[0.0, 255.0]`: lit from the gradient per pixel.
    Hillshade {
        azimuth_deg: f32,
        altitude_deg: f32,
        z_factor: f32,
    },
    /// Four-azimuth aspect-weighted multidirectional hillshade (`225°`, `270°`, `315°`, `360°`) in `[0.0, 255.0]`.
    MultidirectionalHillshade {
        altitude_deg: f32,
        z_factor: f32,
    },
    /// Fused hypsometric colormapped elevation with OKLab lightness hillshade modulation (3-band RGBA8).
    ShadedRelief {
        azimuth_deg: f32,
        altitude_deg: f32,
        z_factor: f32,
        blend_intensity: f32,
        multidirectional: bool,
    },
    /// Terrain slope in degrees `[0.0, 90.0]`, over the grid's pixel size in its own units.
    Slope { z_factor: f32 },
    /// Compass aspect in degrees `[0.0, 360.0)` clockwise from North (`0=N, 90=E, 180=S, 270=W`).
    Aspect,
    /// Surface curvature (`mean`, `profile`, `planform`, `tangential`, `gaussian`) in `m^-1`.
    Curvature {
        kind: CurvatureKind,
        z_factor: f32,
    },
    /// Terrain Ruggedness Index (Riley 1999): `sqrt(sum_{i != c}(z_i - z_c)^2)` over 3x3 window.
    /// When `normalize` is true, divides by ground pixel size `dx` for zoom-invariant dimensionless relief.
    Tri { normalize: bool },
    /// Terrain roughness (`max_9 - min_9`) over all 9 cells of the 3x3 window (including center).
    /// When `normalize` is true, divides by ground pixel size `dx` for zoom-invariant dimensionless relief.
    Roughness { normalize: bool },
    /// Multi-scale Topographic Position Index: `z_c - mean(neighbors)` over `(2*r+1)x(2*r+1)` window (`r=1..=32`).
    /// When `radius_m` is set, `radius` is resolved from `round(radius_m / pixel_size_m).clamp(1, 32)` per render.
    /// When `normalize` is true, divides by `effective_radius * pixel_size_m` for zoom-invariant prominence.
    Tpi {
        radius: u8,
        radius_m: Option<f32>,
        normalize: bool,
    },
    /// Topographic Wetness Index: `ln(a / max(tan_beta, min_slope))` over a Priority-Flood conditioned halo.
    Twi {
        halo: u8,
        method: FlowMethod,
        min_slope: f32,
        z_factor: f32,
    },
    /// Stream Power Index: `a * tan_beta` over a Priority-Flood conditioned halo.
    Spi {
        halo: u8,
        method: FlowMethod,
        min_slope: f32,
        z_factor: f32,
    },
    /// Discrete D8 steepest-descent flow direction code (`esri` powers of 2 or `tau_dem` `1..=8`, `0` = pit/outlet).
    D8Flow {
        halo: u8,
        convention: D8Convention,
    },
    /// Tarboton (1997) D-infinity continuous steepest-descent flow angle in `[0, 2*pi)` CCW from East.
    DInf {
        halo: u8,
    },
    /// Elevation contour lines at multiples of `increment` overlaid on `[minz, maxz]`.
    Contours {
        increment: f32,
        thickness: u32,
        minz: f32,
        maxz: f32,
    },
    /// Mapzen / AWS Terrarium: `elev = (R * 256 + G + B / 256) - 32768` (~3.9 mm precision).
    Terrarium,
    /// Mapbox Terrain-RGB: `elev = -10000 + ((R * 65536 + G * 256 + B) * 0.1)` (0.1 m precision).
    TerrainRgb,
}

impl DemAlgorithm {
    /// The `alg_mode` written into `terrain.wgsl`'s uniform params, or `None` when the
    /// algorithm runs on CPU only (`Contours`, `Tpi { radius > 1 }`).
    #[inline(always)]
    pub const fn gpu_mode(self) -> Option<u32> {
        match self {
            Self::Hillshade { .. } => Some(0),
            Self::Slope { .. } => Some(1),
            Self::Aspect => Some(2),
            Self::Terrarium => Some(3),
            Self::TerrainRgb => Some(4),
            Self::MultidirectionalHillshade { .. } => Some(5),
            Self::ShadedRelief { .. } => Some(6),
            Self::Curvature { .. } => Some(7),
            Self::Tri { .. } => Some(8),
            Self::Roughness { .. } => Some(9),
            Self::Tpi {
                radius: 1,
                radius_m: None,
                ..
            } => Some(10),
            Self::Tpi { .. }
            | Self::Twi { .. }
            | Self::Spi { .. }
            | Self::D8Flow { .. }
            | Self::DInf { .. }
            | Self::Contours { .. } => None,
        }
    }

    /// Resolve world-space parameters (such as `Tpi { radius_m: Some(_) }`) into concrete pixel-space
    /// parameters for a destination grid whose ground pixel size is `pixel_size_m` metres.
    #[inline]
    pub fn resolve_for_pixel_size(self, pixel_size_m: f64) -> Self {
        match self {
            Self::Tpi {
                radius,
                radius_m: Some(rm),
                normalize,
            } => {
                let resolved_radius = if rm.is_finite()
                    && rm > 0.0
                    && pixel_size_m.is_finite()
                    && pixel_size_m > 0.0
                {
                    ((rm as f64) / pixel_size_m).round().clamp(1.0, 32.0) as u8
                } else {
                    radius.clamp(1, 32)
                };
                Self::Tpi {
                    radius: resolved_radius,
                    radius_m: None,
                    normalize,
                }
            }
            other => other,
        }
    }

    /// Output-pixel neighbourhood halo radius required around the destination grid (`0` for
    /// point-wise RGB encodings, `1` for 3x3 stencils, `radius` for multi-scale TPI, `halo` for hydrology).
    #[inline(always)]
    pub const fn halo_pixels(self) -> u32 {
        match self {
            Self::Terrarium | Self::TerrainRgb | Self::Contours { .. } => 0,
            Self::Tpi { radius, .. } => radius as u32,
            Self::Twi { halo, .. }
            | Self::Spi { halo, .. }
            | Self::D8Flow { halo, .. }
            | Self::DInf { halo } => {
                if halo > 128 {
                    128
                } else {
                    halo as u32
                }
            }
            Self::Hillshade { .. }
            | Self::MultidirectionalHillshade { .. }
            | Self::ShadedRelief { .. }
            | Self::Slope { .. }
            | Self::Aspect
            | Self::Curvature { .. }
            | Self::Tri { .. }
            | Self::Roughness { .. } => 1,
        }
    }

    /// Output-pixel halo radius after resolving any world-space parameters against `pixel_size_m`.
    #[inline]
    pub fn halo_pixels_for_pixel_size(self, pixel_size_m: f64) -> u32 {
        self.resolve_for_pixel_size(pixel_size_m).halo_pixels()
    }

    /// Number of value channels produced (`3` for RGB-encoded/colorized algorithms, `1` for scalars).
    #[inline(always)]
    pub const fn output_channels(self) -> usize {
        match self {
            Self::Terrarium | Self::TerrainRgb | Self::Contours { .. } | Self::ShadedRelief { .. } => 3,
            Self::Hillshade { .. }
            | Self::MultidirectionalHillshade { .. }
            | Self::Slope { .. }
            | Self::Aspect
            | Self::Curvature { .. }
            | Self::Tri { .. }
            | Self::Roughness { .. }
            | Self::Tpi { .. }
            | Self::Twi { .. }
            | Self::Spi { .. }
            | Self::D8Flow { .. }
            | Self::DInf { .. } => 1,
        }
    }

    /// True when the algorithm outputs direct colorized RGB/RGBA bytes rather than scalar data
    /// (requires true-color RGBA8 rather than 256-entry palette indexing and skips 1-band stats).
    #[inline(always)]
    pub const fn is_colorized_rgba(self) -> bool {
        self.output_channels() == 3
    }

    /// Optional GPU sub-mode written into `TerrainParams._pad1`.
    #[inline(always)]
    pub const fn gpu_submode(self) -> u32 {
        match self {
            Self::Curvature { kind, .. } => kind.gpu_submode(),
            Self::Tri { normalize }
            | Self::Roughness { normalize }
            | Self::Tpi { normalize, .. } => normalize as u32,
            _ => 0,
        }
    }
    /// True for direct 24-bit RGB elevation encodings (`Terrarium`, `TerrainRgb`) that run
    /// through the `dem_terrain_rgb` entry point rather than the 3x3 stencil derivative path.
    #[inline(always)]
    pub const fn is_terrain_rgb_encoding(self) -> bool {
        matches!(self, Self::Terrarium | Self::TerrainRgb)
    }

    /// True for local hydrology & flow-routing algorithms (`Twi`, `Spi`, `D8Flow`, `DInf`).
    #[inline(always)]
    pub const fn is_hydrology(self) -> bool {
        matches!(
            self,
            Self::Twi { .. } | Self::Spi { .. } | Self::D8Flow { .. } | Self::DInf { .. }
        )
    }

    /// True when the algorithm requires physical ground-metre `(dx_m, dy_m)` cell spacing
    /// (`Curvature`, `Twi`, `Spi`, `D8Flow`, `DInf`).
    #[inline(always)]
    pub const fn needs_ground_meters(self) -> bool {
        matches!(
            self,
            Self::Curvature { .. }
                | Self::Twi { .. }
                | Self::Spi { .. }
                | Self::D8Flow { .. }
                | Self::DInf { .. }
        )
    }
}
