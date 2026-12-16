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

    /// All [`CurvatureKind`] variants in declaration order.
    pub const ALL: [Self; 5] = [
        Self::Mean,
        Self::Profile,
        Self::Planform,
        Self::Tangential,
        Self::Gaussian,
    ];

    /// Sub-mode integer written into `TerrainParams.alg_submode` for `alg_mode == 7`.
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

impl std::fmt::Display for CurvatureKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for CurvatureKind {
    type Err = crate::ParseEnumError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_str_opt(s).ok_or_else(|| {
            crate::ParseEnumError(format!(
                "unknown curvature kind '{s}' (expected one of: mean, profile, planform, tangential, gaussian)"
            ))
        })
    }
}

/// Topographic Openness measure evaluated across horizon rays (Yokoyama et al. 2002).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OpennessKind {
    /// Mean zenith horizon angle `90° - max(atan(dz/d))` (`[0°, 180°]`; ridges > 90°, valleys < 90°).
    #[default]
    Positive,
    /// Mean nadir horizon angle `90° + min(atan(dz/d))` (`[0°, 180°]`; valleys > 90°, ridges < 90°).
    Negative,
}

impl OpennessKind {
    /// Canonical lowercase name accepted by query parameters and `algorithm_params`.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Positive => "positive",
            Self::Negative => "negative",
        }
    }

    /// Parse an openness kind string (`"positive"` or `"negative"`).
    #[inline]
    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s {
            "positive" => Some(Self::Positive),
            "negative" => Some(Self::Negative),
            _ => None,
        }
    }

    /// All [`OpennessKind`] variants in declaration order.
    pub const ALL: [Self; 2] = [Self::Positive, Self::Negative];

    /// Sub-mode integer written into `TerrainParams.alg_submode` for `alg_mode == 12`.
    #[inline(always)]
    pub const fn gpu_submode(self) -> u32 {
        match self {
            Self::Positive => 0,
            Self::Negative => 1,
        }
    }
}

impl std::fmt::Display for OpennessKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for OpennessKind {
    type Err = crate::ParseEnumError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_str_opt(s).ok_or_else(|| {
            crate::ParseEnumError(format!(
                "unknown openness kind '{s}' (expected one of: positive, negative)"
            ))
        })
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
    MultidirectionalHillshade { altitude_deg: f32, z_factor: f32 },
    /// Fused hypsometric colormapped elevation with OKLab lightness hillshade modulation (3-band RGBA8),
    /// optionally fused with ray-marched cast shadows and Sky-View Factor ambient occlusion.
    ShadedRelief {
        azimuth_deg: f32,
        altitude_deg: f32,
        z_factor: f32,
        blend_intensity: f32,
        multidirectional: bool,
        cast_shadows: bool,
        ambient_svf: f32,
        shadow_radius: u8,
        penumbra_deg: f32,
    },
    /// Terrain slope in degrees `[0.0, 90.0]`, over the grid's pixel size in its own units.
    Slope { z_factor: f32 },
    /// Compass aspect in degrees `[0.0, 360.0)` clockwise from North (`0=N, 90=E, 180=S, 270=W`).
    Aspect,
    /// Surface curvature (`mean`, `profile`, `planform`, `tangential`, `gaussian`) in `m^-1`.
    Curvature { kind: CurvatureKind, z_factor: f32 },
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
    /// Zaksek, Ostir & Kokalj (2011) horizontal-plane Sky-View Factor in `[0.0, 1.0]`.
    Svf {
        radius: u8,
        directions: u8,
        z_factor: f32,
    },
    /// Yokoyama, Shirasawa & Pike (2002) positive or negative topographic openness in `[0.0°, 180.0°]`.
    Openness {
        kind: OpennessKind,
        radius: u8,
        directions: u8,
        z_factor: f32,
    },
    /// Directional ray-marched solar cast shadows & self-shadowing in `[0.0, 1.0]` (`0=umbra, 1=sunlit`).
    Shadows {
        azimuth_deg: f32,
        altitude_deg: f32,
        radius: u8,
        z_factor: f32,
        penumbra_deg: f32,
    },
    /// Elevation contour lines at multiples of `increment` overlaid on `[minz, maxz]`.
    Contours {
        increment: f32,
        thickness: u32,
        minz: f32,
        maxz: f32,
    },
    /// Mapzen / AWS Terrarium: `elev = (R * 256 + G + B / 256) - 32768` (~3.9 mm precision).
    ///
    /// `nodata_height` is the elevation written where the DEM has no sample; see
    /// [`DemAlgorithm::nodata_height`].
    Terrarium { nodata_height: Option<f32> },
    /// Mapbox Terrain-RGB: `elev = -10000 + ((R * 65536 + G * 256 + B) * 0.1)` (0.1 m precision).
    ///
    /// `nodata_height` is the elevation written where the DEM has no sample; see
    /// [`DemAlgorithm::nodata_height`].
    TerrainRgb { nodata_height: Option<f32> },
    /// Non-default quantization. Keep the original variant for Mapbox callers.
    TerrainRgbCustom {
        spec: crate::TerrainRgbSpec,
        nodata_height: Option<f32>,
    },
}

impl DemAlgorithm {
    /// The `alg_mode` written into `terrain.wgsl`'s uniform params, or `None` when the
    /// algorithm needs CPU quantization or must first resolve `radius_m` against pixel size (`Tpi { radius_m: Some(_) }`).
    #[inline(always)]
    pub const fn gpu_mode(self) -> Option<u32> {
        match self {
            Self::Hillshade { .. } => Some(0),
            Self::Slope { .. } => Some(1),
            Self::Aspect => Some(2),
            Self::Terrarium { .. } => Some(3),
            Self::TerrainRgb { .. } => Some(4),
            Self::TerrainRgbCustom { .. } => None,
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
            Self::Svf { .. } => Some(11),
            Self::Openness { .. } => Some(12),
            Self::Shadows { .. } => Some(13),
            Self::Contours { .. } => Some(14),
            Self::Tpi {
                radius: 2..=32,
                radius_m: None,
                ..
            } => Some(15),
            Self::Tpi { .. } => None,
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
                let resolved_radius =
                    if rm.is_finite() && rm > 0.0 && pixel_size_m.is_finite() && pixel_size_m > 0.0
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
    /// point-wise RGB encodings, `1` for 3x3 stencils, `radius` for multi-scale TPI and
    /// horizon ray-marching algorithms).
    #[inline(always)]
    pub const fn halo_pixels(self) -> u32 {
        match self {
            Self::Terrarium { .. }
            | Self::TerrainRgb { .. }
            | Self::TerrainRgbCustom { .. }
            | Self::Contours { .. } => 0,
            Self::Tpi { radius, .. } => radius as u32,
            Self::Svf { radius, .. }
            | Self::Openness { radius, .. }
            | Self::Shadows { radius, .. } => radius as u32,
            Self::ShadedRelief {
                cast_shadows,
                ambient_svf,
                shadow_radius,
                ..
            } => {
                if cast_shadows || ambient_svf > 0.0 {
                    if shadow_radius < 8 {
                        8
                    } else if shadow_radius > 64 {
                        64
                    } else {
                        shadow_radius as u32
                    }
                } else {
                    1
                }
            }
            Self::Hillshade { .. }
            | Self::MultidirectionalHillshade { .. }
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
            Self::Terrarium { .. }
            | Self::TerrainRgb { .. }
            | Self::TerrainRgbCustom { .. }
            | Self::Contours { .. }
            | Self::ShadedRelief { .. } => 3,
            Self::Hillshade { .. }
            | Self::MultidirectionalHillshade { .. }
            | Self::Slope { .. }
            | Self::Aspect
            | Self::Curvature { .. }
            | Self::Tri { .. }
            | Self::Roughness { .. }
            | Self::Tpi { .. }
            | Self::Svf { .. }
            | Self::Openness { .. }
            | Self::Shadows { .. } => 1,
        }
    }

    /// True when the algorithm outputs direct colorized RGB/RGBA bytes rather than scalar data
    /// (requires true-color RGBA8 rather than 256-entry palette indexing and skips 1-band stats).
    #[inline(always)]
    pub const fn is_colorized_rgba(self) -> bool {
        self.output_channels() == 3
    }

    /// True when a scalar DEM algorithm emits quantized `uint8` values (`[0..=255]`) rather than
    /// continuous `float32` values (#3316).
    #[inline(always)]
    pub const fn is_uint8_scalar_output(self) -> bool {
        matches!(
            self,
            Self::Hillshade { .. } | Self::MultidirectionalHillshade { .. }
        )
    }

    /// True when the algorithm's canonical output dtype is `uint8` (either quantized 1-band
    /// hillshade or 3-channel colorized RGB/RGBA), keeping it off the `float32` scientific JXL
    /// and `float32` GeoTIFF paths (#3316).
    #[inline(always)]
    pub const fn is_uint8_output(self) -> bool {
        self.is_uint8_scalar_output() || self.is_colorized_rgba()
    }

    /// Optional GPU sub-mode written into `TerrainParams.alg_submode`.
    #[inline(always)]
    pub const fn gpu_submode(self) -> u32 {
        match self {
            Self::Curvature { kind, .. } => kind.gpu_submode(),
            Self::Openness { kind, .. } => kind.gpu_submode(),
            Self::Tri { normalize }
            | Self::Roughness { normalize }
            | Self::Tpi { normalize, .. } => normalize as u32,
            _ => 0,
        }
    }

    /// True when the algorithm operates in physical ground metres (requiring `cos(lat)` scaling on
    /// `EPSG:3857` Web Mercator tiles and ellipsoidal `meters_per_degree` on `EPSG:4326` grids),
    /// rather than raw CRS units (such as TiTiler-parity `Slope` and `Aspect`).
    #[inline(always)]
    pub const fn uses_ground_meters(self) -> bool {
        match self {
            Self::Curvature { .. }
            | Self::Svf { .. }
            | Self::Openness { .. }
            | Self::Shadows { .. }
            | Self::Tri { normalize: true }
            | Self::Roughness { normalize: true }
            | Self::Tpi {
                normalize: true, ..
            }
            | Self::Tpi {
                radius_m: Some(_), ..
            } => true,
            Self::ShadedRelief {
                cast_shadows,
                ambient_svf,
                ..
            } => cast_shadows || ambient_svf > 0.0,
            _ => false,
        }
    }

    /// True for standalone horizon ray-marching algorithms (`Svf`, `Openness`, `Shadows`).
    #[inline(always)]
    pub const fn is_horizon(self) -> bool {
        matches!(
            self,
            Self::Svf { .. } | Self::Openness { .. } | Self::Shadows { .. }
        )
    }

    /// True when `ShadedRelief` enables horizon cast shadows or ambient SVF occlusion.
    #[inline(always)]
    pub const fn uses_horizon_lighting(self) -> bool {
        match self {
            Self::ShadedRelief {
                cast_shadows,
                ambient_svf,
                ..
            } => cast_shadows || ambient_svf > 0.0,
            _ => false,
        }
    }

    /// True for direct 24-bit RGB elevation encodings (`Terrarium`, `TerrainRgb`) that run
    /// through the `dem_terrain_rgb` entry point rather than the 3x3 stencil derivative path.
    #[inline(always)]
    pub const fn is_terrain_rgb_encoding(self) -> bool {
        matches!(
            self,
            Self::Terrarium { .. } | Self::TerrainRgb { .. } | Self::TerrainRgbCustom { .. }
        )
    }

    /// The elevation, in metres, that a terrain encoding (`Terrarium`, `TerrainRgb`) was asked
    /// to write where the DEM has no sample: outside the raster, or on a nodata pixel.
    ///
    /// This is TiTiler's `nodata_height`. `Some(h)` writes `h` there and marks the pixel as
    /// data. A `raster-dem` layer needs this: a map renderer decodes the colour and takes no
    /// account of the mask, so a masked pixel reads as the encoding's floor of -32,768 m or
    /// -10,000 m.
    ///
    /// `None` (the default) leaves the pixel masked.
    #[inline(always)]
    pub const fn nodata_height(self) -> Option<f32> {
        match self {
            Self::Terrarium { nodata_height }
            | Self::TerrainRgb { nodata_height }
            | Self::TerrainRgbCustom { nodata_height, .. } => nodata_height,
            _ => None,
        }
    }

    /// This algorithm with no [`Self::nodata_height`]: where there is no sample the pixel stays
    /// masked. One scene of a mosaic is drawn this way, so that the next scene can fill it.
    #[inline(always)]
    pub const fn without_nodata_height(self) -> Self {
        match self {
            Self::Terrarium { .. } => Self::Terrarium {
                nodata_height: None,
            },
            Self::TerrainRgbCustom { spec, .. } => Self::TerrainRgbCustom {
                spec,
                nodata_height: None,
            },
            Self::TerrainRgb { .. } => Self::TerrainRgb {
                nodata_height: None,
            },
            other => other,
        }
    }

    /// True for `Contours` elevation band rendering.
    #[inline(always)]
    pub const fn is_contours(self) -> bool {
        matches!(self, Self::Contours { .. })
    }

    /// True for point-wise RGB terrain encodings (`Terrarium`, `TerrainRgb`, `Contours`)
    /// evaluated via `dem_terrain_rgb` / `dem_terrain_rgb_f32` without a 3x3 stencil halo.
    #[inline(always)]
    pub const fn is_pointwise_terrain(self) -> bool {
        matches!(
            self,
            Self::Terrarium { .. }
                | Self::TerrainRgb { .. }
                | Self::TerrainRgbCustom { .. }
                | Self::Contours { .. }
        )
    }
}

#[cfg(test)]
mod tests;
