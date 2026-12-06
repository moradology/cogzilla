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
    MultidirectionalHillshade {
        altitude_deg: f32,
        z_factor: f32,
    },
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
}

impl DemAlgorithm {
    /// The `alg_mode` written into `terrain.wgsl`'s uniform params, or `None` when the
    /// algorithm must first resolve `radius_m` against pixel size (`Tpi { radius_m: Some(_) }`).
    #[inline(always)]
    pub const fn gpu_mode(self) -> Option<u32> {
        match self {
            Self::Hillshade { .. } => Some(0),
            Self::Slope { .. } => Some(1),
            Self::Aspect => Some(2),
            Self::Terrarium { .. } => Some(3),
            Self::TerrainRgb { .. } => Some(4),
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
    /// point-wise RGB encodings, `1` for 3x3 stencils, `radius` for multi-scale TPI and
    /// horizon ray-marching algorithms).
    #[inline(always)]
    pub const fn halo_pixels(self) -> u32 {
        match self {
            Self::Terrarium { .. } | Self::TerrainRgb { .. } | Self::Contours { .. } => 0,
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
            Self::Terrarium { .. } | Self::TerrainRgb { .. } | Self::Contours { .. } | Self::ShadedRelief { .. } => 3,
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
            | Self::Tpi { radius_m: Some(_), .. } => true,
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
        matches!(self, Self::Terrarium { .. } | Self::TerrainRgb { .. })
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
            Self::Terrarium { nodata_height } | Self::TerrainRgb { nodata_height } => nodata_height,
            _ => None,
        }
    }

    /// This algorithm with no [`Self::nodata_height`]: where there is no sample the pixel stays
    /// masked. One scene of a mosaic is drawn this way, so that the next scene can fill it.
    #[inline(always)]
    pub const fn without_nodata_height(self) -> Self {
        match self {
            Self::Terrarium { .. } => Self::Terrarium { nodata_height: None },
            Self::TerrainRgb { .. } => Self::TerrainRgb { nodata_height: None },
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
        matches!(self, Self::Terrarium { .. } | Self::TerrainRgb { .. } | Self::Contours { .. })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_shaded_relief(cast_shadows: bool, ambient_svf: f32, shadow_radius: u8) -> DemAlgorithm {
        DemAlgorithm::ShadedRelief {
            azimuth_deg: 315.0,
            altitude_deg: 45.0,
            z_factor: 1.0,
            blend_intensity: 0.5,
            multidirectional: false,
            cast_shadows,
            ambient_svf,
            shadow_radius,
            penumbra_deg: 0.53,
        }
    }

    #[test]
    fn curvature_and_openness_kinds_exhaustive_properties() {
        assert_eq!(CurvatureKind::default(), CurvatureKind::Mean);
        for (idx, kind) in CurvatureKind::ALL.into_iter().enumerate() {
            assert_eq!(kind.gpu_submode(), idx as u32);
            assert_eq!(CurvatureKind::from_str_opt(kind.as_str()), Some(kind));
            assert_eq!(kind.to_string(), kind.as_str());
            assert_eq!(kind.as_str().parse::<CurvatureKind>().unwrap(), kind);
        }
        // Case-sensitive canonical names
        assert_eq!(CurvatureKind::from_str_opt("Mean"), None);
        assert_eq!(CurvatureKind::from_str_opt(""), None);
        assert!("invalid".parse::<CurvatureKind>().is_err());

        assert_eq!(OpennessKind::default(), OpennessKind::Positive);
        for (idx, kind) in OpennessKind::ALL.into_iter().enumerate() {
            assert_eq!(kind.gpu_submode(), idx as u32);
            assert_eq!(OpennessKind::from_str_opt(kind.as_str()), Some(kind));
            assert_eq!(kind.to_string(), kind.as_str());
            assert_eq!(kind.as_str().parse::<OpennessKind>().unwrap(), kind);
        }
        assert_eq!(OpennessKind::from_str_opt("Positive"), None);
        assert!("invalid".parse::<OpennessKind>().is_err());
    }

    #[test]
    fn tpi_resolve_for_pixel_size_clamps_and_handles_invalid_inputs() {
        let tpi = |radius, radius_m, normalize| DemAlgorithm::Tpi {
            radius,
            radius_m,
            normalize,
        };

        // Normal resolution and rounding
        assert_eq!(
            tpi(1, Some(150.0), true).resolve_for_pixel_size(30.0),
            tpi(5, None, true)
        );
        // Clamps low to 1 and high to 32
        assert_eq!(
            tpi(10, Some(1.0), false).resolve_for_pixel_size(100.0),
            tpi(1, None, false)
        );
        assert_eq!(
            tpi(1, Some(10_000.0), false).resolve_for_pixel_size(10.0),
            tpi(32, None, false)
        );
        // Invalid radius_m or pixel_size_m falls back to clamped pixel radius
        for bad_rm in [0.0, -50.0, f32::NAN, f32::INFINITY] {
            assert_eq!(
                tpi(0, Some(bad_rm), false).resolve_for_pixel_size(10.0),
                tpi(1, None, false)
            );
            assert_eq!(
                tpi(50, Some(bad_rm), true).resolve_for_pixel_size(10.0),
                tpi(32, None, true)
            );
        }
        for bad_px in [0.0, -10.0, f64::NAN, f64::INFINITY] {
            assert_eq!(
                tpi(7, Some(300.0), false).resolve_for_pixel_size(bad_px),
                tpi(7, None, false)
            );
        }
        // Without radius_m, or non-Tpi variants, returned unchanged
        assert_eq!(tpi(4, None, true).resolve_for_pixel_size(10.0), tpi(4, None, true));
        assert_eq!(DemAlgorithm::Aspect.resolve_for_pixel_size(10.0), DemAlgorithm::Aspect);

        // gpu_mode for Tpi boundaries
        assert_eq!(tpi(0, None, false).gpu_mode(), None);
        assert_eq!(tpi(1, None, false).gpu_mode(), Some(10));
        assert_eq!(tpi(2, None, false).gpu_mode(), Some(15));
        assert_eq!(tpi(32, None, false).gpu_mode(), Some(15));
        assert_eq!(tpi(33, None, false).gpu_mode(), None);
        assert_eq!(tpi(1, Some(100.0), false).gpu_mode(), None);
        assert_eq!(tpi(1, Some(100.0), false).resolve_for_pixel_size(25.0).gpu_mode(), Some(15));
    }

    #[test]
    fn shaded_relief_halo_clamping_and_horizon_flags() {
        let plain = sample_shaded_relief(false, 0.0, 32);
        assert_eq!(plain.halo_pixels(), 1);
        assert!(!plain.uses_horizon_lighting());
        assert!(!plain.uses_ground_meters());
        assert!(!plain.is_horizon());

        // shadow_radius clamps to [8, 64] when cast_shadows or ambient_svf > 0
        assert_eq!(sample_shaded_relief(true, 0.0, 2).halo_pixels(), 8);
        assert_eq!(sample_shaded_relief(true, 0.0, 24).halo_pixels(), 24);
        assert_eq!(sample_shaded_relief(false, 0.25, 100).halo_pixels(), 64);
        assert!(sample_shaded_relief(false, 0.25, 16).uses_horizon_lighting());
        assert!(sample_shaded_relief(false, 0.25, 16).uses_ground_meters());
        // Negative ambient_svf without cast_shadows does not enable horizon lighting
        assert!(!sample_shaded_relief(false, -0.5, 32).uses_horizon_lighting());
        assert_eq!(sample_shaded_relief(false, -0.5, 32).halo_pixels(), 1);
    }

    #[test]
    fn nodata_height_and_classification_predicates() {
        let terrarium = DemAlgorithm::Terrarium { nodata_height: Some(0.0) };
        assert_eq!(terrarium.nodata_height(), Some(0.0));
        assert_eq!(
            terrarium.without_nodata_height(),
            DemAlgorithm::Terrarium { nodata_height: None }
        );
        assert!(terrarium.is_terrain_rgb_encoding());
        assert!(terrarium.is_pointwise_terrain());
        assert!(!terrarium.is_contours());
        assert!(terrarium.is_colorized_rgba());
        assert_eq!(terrarium.output_channels(), 3);
        assert_eq!(terrarium.halo_pixels(), 0);

        let trgb = DemAlgorithm::TerrainRgb { nodata_height: Some(-500.0) };
        assert_eq!(trgb.nodata_height(), Some(-500.0));
        assert_eq!(
            trgb.without_nodata_height(),
            DemAlgorithm::TerrainRgb { nodata_height: None }
        );
        assert!(trgb.is_terrain_rgb_encoding());
        assert!(trgb.is_pointwise_terrain());
        assert_eq!(trgb.halo_pixels(), 0);

        let contours = DemAlgorithm::Contours {
            increment: 10.0,
            thickness: 2,
            minz: 0.0,
            maxz: 1000.0,
        };
        assert_eq!(contours.nodata_height(), None);
        assert_eq!(contours.without_nodata_height(), contours);
        assert!(contours.is_contours());
        assert!(contours.is_pointwise_terrain());
        assert!(!contours.is_terrain_rgb_encoding());
        assert!(contours.is_colorized_rgba());
        assert_eq!(contours.halo_pixels(), 0);

        let svf = DemAlgorithm::Svf { radius: 16, directions: 8, z_factor: 1.0 };
        let openness = DemAlgorithm::Openness {
            kind: OpennessKind::Positive,
            radius: 12,
            directions: 8,
            z_factor: 1.0,
        };
        let shadows = DemAlgorithm::Shadows {
            azimuth_deg: 180.0,
            altitude_deg: 30.0,
            radius: 20,
            z_factor: 1.0,
            penumbra_deg: 0.5,
        };
        for alg in [svf, openness, shadows] {
            assert!(alg.is_horizon());
            assert!(alg.uses_ground_meters());
            assert!(!alg.is_pointwise_terrain());
            assert!(!alg.is_colorized_rgba());
            assert_eq!(alg.output_channels(), 1);
            assert_eq!(alg.nodata_height(), None);
        }
        assert_eq!(svf.halo_pixels(), 16);
        assert_eq!(openness.halo_pixels(), 12);
        assert_eq!(shadows.halo_pixels(), 20);
        assert_eq!(openness.gpu_submode(), 0);
        assert_eq!(svf.gpu_submode(), 0);

        // Non-normalized vs normalized gpu_submode
        assert_eq!(DemAlgorithm::Tri { normalize: false }.gpu_submode(), 0);
        assert_eq!(DemAlgorithm::Roughness { normalize: false }.gpu_submode(), 0);
        assert_eq!(DemAlgorithm::Tpi { radius: 1, radius_m: None, normalize: true }.gpu_submode(), 1);
        assert_eq!(DemAlgorithm::Tpi { radius: 1, radius_m: None, normalize: false }.gpu_submode(), 0);
    }
}
