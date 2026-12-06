//! Canonical DEM / terrain algorithm parameter resolution and defaults.

use cogzilla_kernel::{ColormapName, CurvatureKind, DemAlgorithm, OpennessKind};

use super::AlgorithmId;

/// Canonical compass solar azimuth in degrees clockwise from North (`315.0` = NW).
pub const DEFAULT_AZIMUTH_DEG: f64 = 315.0;
/// Canonical TiTiler-convention azimuth in degrees (`45`, where `azimuth - 90` = `315°` NW).
pub const DEFAULT_TITILER_AZIMUTH_DEG: i64 = 45;
/// Canonical solar altitude angle in degrees for `hillshade` and `shaded_relief`.
pub const DEFAULT_ALTITUDE_DEG: f64 = 45.0;
/// Canonical solar altitude angle in degrees for `multidirectional_hillshade`.
pub const DEFAULT_MULTI_HILLSHADE_ALTITUDE_DEG: f64 = 30.0;
/// Canonical solar altitude angle in degrees for `shadows`.
pub const DEFAULT_SHADOWS_ALTITUDE_DEG: f64 = 25.0;
/// Canonical DEM vertical exaggeration factor (`z_factor` / `z_exaggeration`).
pub const DEFAULT_Z_FACTOR: f64 = 1.0;
/// Canonical DEM edge buffer in pixels (`buffer`).
pub const DEFAULT_DEM_BUFFER: u8 = 3;
/// Canonical `shaded_relief` hillshade blend intensity in `[0, 1]`.
pub const DEFAULT_BLEND_INTENSITY: f64 = 0.6;
/// Canonical `shaded_relief` multidirectional toggle.
pub const DEFAULT_MULTIDIRECTIONAL: bool = false;
/// Canonical `shaded_relief` ray-marched cast shadows toggle.
pub const DEFAULT_CAST_SHADOWS: bool = false;
/// Canonical `shaded_relief` ambient Sky-View Factor strength in `[0, 1]`.
pub const DEFAULT_AMBIENT_SVF: f64 = 0.0;
/// Canonical `shaded_relief` horizon ray-march shadow radius in output pixels.
pub const DEFAULT_SHADOW_RADIUS: u8 = 32;
/// Canonical solar angular penumbra diameter in degrees (`0.53` = solar disk).
pub const DEFAULT_PENUMBRA_DEG: f64 = 0.53;
/// Canonical DEM pixel-size normalization toggle (`tri`, `roughness`, `tpi`).
pub const DEFAULT_DEM_NORMALIZE: bool = false;
/// Canonical `tpi` window radius in pixels (`1` = 3x3 GDAL TPI).
pub const DEFAULT_TPI_RADIUS: u8 = 1;
/// Canonical horizon search radius in output pixels (`svf`, `openness`, `shadows`).
pub const DEFAULT_HORIZON_RADIUS: u8 = 32;
/// Canonical number of evenly spaced horizon azimuths (`svf`, `openness`).
pub const DEFAULT_DIRECTIONS: u8 = 8;
/// Canonical `shaded_relief` fallback lower elevation bound when `rescale` is omitted.
pub const DEFAULT_SHADED_RELIEF_MINZ: f64 = 0.0;
/// Canonical `shaded_relief` fallback upper elevation bound when `rescale` is omitted.
pub const DEFAULT_SHADED_RELIEF_MAXZ: f64 = 4000.0;
/// Canonical contour elevation increment.
pub const DEFAULT_CONTOUR_INCREMENT: f64 = 35.0;
/// Canonical contour line thickness.
pub const DEFAULT_CONTOUR_THICKNESS: u32 = 1;
/// Canonical contour minimum elevation bound.
pub const DEFAULT_CONTOUR_MINZ: f64 = -12_000.0;
/// Canonical contour maximum elevation bound.
pub const DEFAULT_CONTOUR_MAXZ: f64 = 8_000.0;
/// Canonical `bitonal` threshold.
pub const DEFAULT_BITONAL_THRESHOLD: f64 = 127.0;
/// Canonical SAR speckle filter window size (odd integer in `3..=15`).
pub const DEFAULT_SPECKLE_WINDOW: u8 = 7;
/// Canonical SAR speckle filter equivalent number of looks (ENL).
pub const DEFAULT_SPECKLE_LOOKS: f64 = 1.0;
/// Canonical SAR speckle filter dB conversion toggle.
pub const DEFAULT_SPECKLE_TO_DB: bool = false;
/// Canonical `terrainrgb` elevation encoding interval.
pub const DEFAULT_TERRAINRGB_INTERVAL: f64 = 0.1;
/// Canonical `terrainrgb` elevation encoding base value.
pub const DEFAULT_TERRAINRGB_BASEVAL: f64 = -10_000.0;
/// Canonical `lupton_rgb` non-linearity softening parameter (`Q`).
pub const DEFAULT_LUPTON_Q: f64 = 8.0;
/// Canonical `lupton_rgb` linear normalization scale (`stretch`).
pub const DEFAULT_LUPTON_STRETCH: f64 = 0.5;

/// Canonical query parameters for resolving DEM / terrain algorithms (#848 / #818).
///
/// Single source of truth consumed by `cogzilla-server` (`/cog`, `/stac`, `/mosaicjson`,
/// `/searches`, `/zarr`) and `cogzilla-wasm` so defaults never drift across callers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DemParams {
    pub azimuth: f32,
    pub azimuth_param: Option<f32>,
    pub altitude: Option<f32>,
    pub z_factor: f32,
    pub blend_intensity: f32,
    pub multidirectional: bool,
    pub cast_shadows: bool,
    pub ambient_svf: f32,
    pub shadow_radius: u8,
    pub penumbra_deg: f32,
    pub curvature_kind: CurvatureKind,
    pub dem_normalize: bool,
    pub radius: Option<u8>,
    pub tpi_radius_m: Option<f32>,
    pub directions: u8,
    pub openness_kind: OpennessKind,
    pub minz_opt: Option<f32>,
    pub maxz_opt: Option<f32>,
    pub contour_increment: f32,
    pub contour_thickness: u32,
    pub contour_minz: f32,
    pub contour_maxz: f32,
    /// Elevation `terrarium` and `terrainrgb` write where the DEM has no sample
    /// (TiTiler's `nodata_height`); see [`DemAlgorithm::nodata_height`].
    pub nodata_height: Option<f32>,
}

impl Default for DemParams {
    fn default() -> Self {
        Self {
            azimuth: DEFAULT_AZIMUTH_DEG as f32,
            azimuth_param: None,
            altitude: None,
            z_factor: DEFAULT_Z_FACTOR as f32,
            blend_intensity: DEFAULT_BLEND_INTENSITY as f32,
            multidirectional: DEFAULT_MULTIDIRECTIONAL,
            cast_shadows: DEFAULT_CAST_SHADOWS,
            ambient_svf: DEFAULT_AMBIENT_SVF as f32,
            shadow_radius: DEFAULT_SHADOW_RADIUS,
            penumbra_deg: DEFAULT_PENUMBRA_DEG as f32,
            curvature_kind: CurvatureKind::Mean,
            dem_normalize: DEFAULT_DEM_NORMALIZE,
            radius: None,
            tpi_radius_m: None,
            directions: DEFAULT_DIRECTIONS,
            openness_kind: OpennessKind::Positive,
            minz_opt: None,
            maxz_opt: None,
            contour_increment: DEFAULT_CONTOUR_INCREMENT as f32,
            contour_thickness: DEFAULT_CONTOUR_THICKNESS,
            contour_minz: DEFAULT_CONTOUR_MINZ as f32,
            contour_maxz: DEFAULT_CONTOUR_MAXZ as f32,
            nodata_height: None,
        }
    }
}

/// Canonical default rescale and colormap for a resolved [`DemAlgorithm`] (#848 / #818).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DemDefaults {
    pub rescale: (f32, f32),
    pub colormap: Option<ColormapName>,
    /// True for algorithms that directly encode RGB/RGBA pixels (`Terrarium`, `TerrainRgb`, `Contours`).
    pub is_direct_terrain: bool,
}

/// Resolve a DEM / terrain [`AlgorithmId`] into its concrete [`DemAlgorithm`] using canonical
/// parameter defaults and clamping rules (#848 / #818).
///
/// Returns `None` for non-DEM algorithms (e.g. band-math, speckle, vector-only).
pub fn resolve_dem_algorithm(id: AlgorithmId, p: &DemParams) -> Option<DemAlgorithm> {
    Some(match id {
        AlgorithmId::Hillshade => DemAlgorithm::Hillshade {
            azimuth_deg: p.azimuth,
            altitude_deg: p.altitude.unwrap_or(DEFAULT_ALTITUDE_DEG as f32),
            z_factor: p.z_factor,
        },
        AlgorithmId::MultidirectionalHillshade => DemAlgorithm::MultidirectionalHillshade {
            altitude_deg: p
                .altitude
                .unwrap_or(DEFAULT_MULTI_HILLSHADE_ALTITUDE_DEG as f32)
                .clamp(0.0, 90.0),
            z_factor: p.z_factor,
        },
        AlgorithmId::ShadedRelief => DemAlgorithm::ShadedRelief {
            azimuth_deg: p.azimuth,
            altitude_deg: p.altitude.unwrap_or(DEFAULT_ALTITUDE_DEG as f32),
            z_factor: p.z_factor,
            blend_intensity: p.blend_intensity,
            multidirectional: p.multidirectional,
            cast_shadows: p.cast_shadows,
            ambient_svf: p.ambient_svf,
            shadow_radius: p.shadow_radius,
            penumbra_deg: p.penumbra_deg,
        },
        AlgorithmId::Slope => DemAlgorithm::Slope { z_factor: p.z_factor },
        AlgorithmId::Aspect => DemAlgorithm::Aspect,
        AlgorithmId::Curvature => DemAlgorithm::Curvature {
            kind: p.curvature_kind,
            z_factor: p.z_factor,
        },
        AlgorithmId::Tri => DemAlgorithm::Tri { normalize: p.dem_normalize },
        AlgorithmId::Roughness => DemAlgorithm::Roughness { normalize: p.dem_normalize },
        AlgorithmId::Tpi => DemAlgorithm::Tpi {
            radius: p.radius.unwrap_or(DEFAULT_TPI_RADIUS).clamp(1, 32),
            radius_m: p.tpi_radius_m,
            normalize: p.dem_normalize,
        },
        AlgorithmId::Svf => DemAlgorithm::Svf {
            radius: p.radius.unwrap_or(DEFAULT_HORIZON_RADIUS).clamp(8, 64),
            directions: p.directions.clamp(4, 32),
            z_factor: p.z_factor,
        },
        AlgorithmId::Openness => DemAlgorithm::Openness {
            kind: p.openness_kind,
            radius: p.radius.unwrap_or(DEFAULT_HORIZON_RADIUS).clamp(8, 64),
            directions: p.directions.clamp(4, 32),
            z_factor: p.z_factor,
        },
        AlgorithmId::Shadows => DemAlgorithm::Shadows {
            azimuth_deg: p.azimuth_param.unwrap_or(p.azimuth),
            altitude_deg: p
                .altitude
                .unwrap_or(DEFAULT_SHADOWS_ALTITUDE_DEG as f32)
                .clamp(0.0, 90.0),
            radius: p.radius.unwrap_or(DEFAULT_HORIZON_RADIUS).clamp(8, 64),
            z_factor: p.z_factor,
            penumbra_deg: p.penumbra_deg,
        },
        AlgorithmId::Terrarium => DemAlgorithm::Terrarium { nodata_height: p.nodata_height },
        AlgorithmId::TerrainRgb => DemAlgorithm::TerrainRgb { nodata_height: p.nodata_height },
        AlgorithmId::Contours => DemAlgorithm::Contours {
            increment: p.contour_increment.max(1e-6),
            thickness: p.contour_thickness,
            minz: p.contour_minz,
            maxz: p.contour_maxz,
        },
        _ => return None,
    })
}

/// Canonical default rescale and colormap for a resolved [`DemAlgorithm`] (#848 / #818).
pub fn dem_defaults(alg: &DemAlgorithm, p: &DemParams) -> DemDefaults {
    let cmap = |name: &str, fallback: ColormapName| Some(ColormapName::from_str_opt(name).unwrap_or(fallback));
    let (rescale, colormap, is_direct_terrain) = match alg {
        DemAlgorithm::Hillshade { .. } | DemAlgorithm::MultidirectionalHillshade { .. } => {
            ((0.0, 255.0), cmap("gray", ColormapName::Grayscale), false)
        }
        DemAlgorithm::ShadedRelief { .. } => (
            (
                p.minz_opt.unwrap_or(DEFAULT_SHADED_RELIEF_MINZ as f32),
                p.maxz_opt.unwrap_or(DEFAULT_SHADED_RELIEF_MAXZ as f32),
            ),
            cmap("terrain", ColormapName::Viridis),
            false,
        ),
        DemAlgorithm::Slope { .. } => ((0.0, 90.0), None, false),
        DemAlgorithm::Aspect => ((0.0, 360.0), None, false),
        DemAlgorithm::Curvature { .. } => ((-0.05, 0.05), cmap("rdbu_r", ColormapName::Viridis), false),
        DemAlgorithm::Tri { normalize } | DemAlgorithm::Roughness { normalize } => {
            (if *normalize { (0.0, 2.5) } else { (0.0, 50.0) }, None, false)
        }
        DemAlgorithm::Tpi { normalize, .. } => (
            if *normalize { (-0.2, 0.2) } else { (-20.0, 20.0) },
            cmap("rdbu_r", ColormapName::Viridis),
            false,
        ),
        DemAlgorithm::Svf { .. } | DemAlgorithm::Shadows { .. } => ((0.0, 1.0), None, false),
        DemAlgorithm::Openness { .. } => ((45.0, 135.0), None, false),
        DemAlgorithm::Terrarium { .. } | DemAlgorithm::TerrainRgb { .. } | DemAlgorithm::Contours { .. } => {
            ((0.0, 255.0), None, true)
        }
    };
    DemDefaults { rescale, colormap, is_direct_terrain }
}

/// Resolve both [`DemAlgorithm`] and [`DemDefaults`] in one canonical call (#848 / #818).
pub fn resolve_dem_spec(id: AlgorithmId, p: &DemParams) -> Option<(DemAlgorithm, DemDefaults)> {
    let alg = resolve_dem_algorithm(id, p)?;
    let defs = dem_defaults(&alg, p);
    Some((alg, defs))
}

/// Resolved DEM algorithm, effective `(dx_m, dy_m)` spacing, and halo radius for one render grid.
///
/// Computed once in `f64` before halo planning, tile fetch, or CPU/GPU dispatch so same-grid CPU,
/// GPU, mixed-grid, Zarr, COG-tile, and PMTiles routes always agree on spacing and `radius_m`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResolvedDemGrid {
    pub algorithm: DemAlgorithm,
    pub dx_m: f32,
    pub dy_m: f32,
    pub halo: usize,
}

impl ResolvedDemGrid {
    /// Resolve from raw `(dx, dy)` in CRS units and an optional `(mx, my)` ground-metre scale
    /// multiplier (`meters_per_degree` for geographic CRSs or `mercator_cos_lat` for EPSG:3857).
    #[inline]
    pub fn from_scaled(
        algorithm: DemAlgorithm,
        dx: f64,
        dy: f64,
        is_geographic: bool,
        ground_scale: Option<(f64, f64)>,
        min_clamp: f64,
    ) -> Self {
        let mut dx_f64 = dx.abs().max(1e-9);
        let mut dy_f64 = dy.abs().max(1e-9);
        if (is_geographic || algorithm.uses_ground_meters())
            && let Some((mx, my)) = ground_scale
        {
            dx_f64 = (dx_f64 * mx).max(min_clamp);
            dy_f64 = (dy_f64 * my).max(min_clamp);
        }
        let resolved = algorithm.resolve_for_pixel_size(0.5 * (dx_f64 + dy_f64));
        let halo = resolved.halo_pixels().max(1) as usize;
        Self {
            algorithm: resolved,
            dx_m: dx_f64 as f32,
            dy_m: dy_f64 as f32,
            halo,
        }
    }

    /// Resolve for a bbox `[min_x, min_y, max_x, max_y]` in `crs` at output size `(w, h)`.
    pub fn from_bbox(
        algorithm: DemAlgorithm,
        bbox: [f64; 4],
        crs: &cogzilla_proj::CrsModel,
        w: usize,
        h: usize,
    ) -> Self {
        let dx = ((bbox[2] - bbox[0]) / w.max(1) as f64).abs().max(1e-12);
        let dy = ((bbox[3] - bbox[1]) / h.max(1) as f64).abs().max(1e-12);
        let mid_y = 0.5 * (bbox[1] + bbox[3]);
        let ground_scale = if crs.is_geographic() {
            Some(cogzilla_proj::Ellipsoid::WGS84.meters_per_degree(mid_y))
        } else if matches!(crs, cogzilla_proj::CrsModel::Epsg3857) {
            let c = cogzilla_proj::mercator_cos_lat(mid_y);
            Some((c, c))
        } else {
            None
        };
        Self::from_scaled(algorithm, dx, dy, crs.is_geographic(), ground_scale, 1e-6)
    }

    /// Resolve for a bbox `[min_x, min_y, max_x, max_y]` in `epsg` at output size `(w, h)`.
    ///
    /// Falls back to raw CRS spacing if `epsg` is not a recognized [`cogzilla_proj::CrsModel`].
    pub fn from_bbox_epsg(
        algorithm: DemAlgorithm,
        bbox: [f64; 4],
        epsg: u16,
        w: usize,
        h: usize,
    ) -> Self {
        if let Ok(crs) = cogzilla_proj::CrsModel::from_epsg(epsg) {
            Self::from_bbox(algorithm, bbox, &crs, w, h)
        } else {
            let dx = ((bbox[2] - bbox[0]) / w.max(1) as f64).abs().max(1e-12);
            let dy = ((bbox[3] - bbox[1]) / h.max(1) as f64).abs().max(1e-12);
            Self::from_scaled(algorithm, dx, dy, false, None, 1e-6)
        }
    }

    /// Resolve for an EPSG:3857 Web Mercator tile with raw map spacing `tile_pixel_size_m`.
    #[inline]
    pub fn from_tile_3857(
        algorithm: DemAlgorithm,
        tile: cogzilla_proj::TileCoord,
        tile_size: u32,
        tile_pixel_size_m: f64,
    ) -> Self {
        let (dx_f64, dy_f64) = if algorithm.uses_ground_meters() {
            cogzilla_proj::tile_ground_dxy_3857(tile, tile_size)
        } else {
            (tile_pixel_size_m, tile_pixel_size_m)
        };
        let resolved = algorithm.resolve_for_pixel_size(0.5 * (dx_f64 + dy_f64));
        let halo = resolved.halo_pixels().max(1) as usize;
        Self {
            algorithm: resolved,
            dx_m: dx_f64 as f32,
            dy_m: dy_f64 as f32,
            halo,
        }
    }
}

#[cfg(all(test, feature = "mosaic"))]
mod tests {
    use super::*;
    use crate::algorithms::{ParamDefault, lookup_algorithm};
    use crate::pgstac_ops::BandAlgorithm;

    fn param_f64(alg: &str, param: &str) -> f64 {
        let def = lookup_algorithm(alg).unwrap();
        let p = def.params.iter().find(|p| p.name == param).unwrap();
        match p.default {
            ParamDefault::Int(i) => i as f64,
            ParamDefault::Float(f) => f,
            other => panic!("expected numeric default for {alg}.{param}, got {other:?}"),
        }
    }

    fn param_bool(alg: &str, param: &str) -> bool {
        let def = lookup_algorithm(alg).unwrap();
        let p = def.params.iter().find(|p| p.name == param).unwrap();
        match p.default {
            ParamDefault::Bool(b) => b,
            other => panic!("expected bool default for {alg}.{param}, got {other:?}"),
        }
    }

    #[test]
    fn dem_params_registry_and_band_algorithm_defaults_agree_919() {
        let dp = DemParams::default();
        let empty = serde_json::Map::new();
        let band_alg = |name: &str| {
            BandAlgorithm::from_checked_params(lookup_algorithm(name).unwrap(), &empty)
                .unwrap()
                .unwrap()
        };

        // Shaded relief: blend_intensity, altitude, z_factor, shadow_radius, penumbra_deg, etc.
        assert_eq!(f64::from(dp.blend_intensity), param_f64("shaded_relief", "blend_intensity") as f32 as f64);
        assert_eq!(dp.multidirectional, param_bool("shaded_relief", "multidirectional"));
        assert_eq!(dp.cast_shadows, param_bool("shaded_relief", "cast_shadows"));
        assert_eq!(f64::from(dp.ambient_svf), param_f64("shaded_relief", "ambient_svf"));
        assert_eq!(dp.shadow_radius as f64, param_f64("shaded_relief", "shadow_radius"));
        assert_eq!(f64::from(dp.penumbra_deg), param_f64("shaded_relief", "penumbra_deg") as f32 as f64);
        let (DemAlgorithm::ShadedRelief { azimuth_deg, altitude_deg, z_factor, blend_intensity, multidirectional, cast_shadows, ambient_svf, shadow_radius, penumbra_deg }, sr_defs) =
            resolve_dem_spec(AlgorithmId::ShadedRelief, &dp).unwrap() else { panic!("expected ShadedRelief") };
        let BandAlgorithm::ShadedRelief {
            azimuth: ba_az, altitude: ba_alt, z: ba_z, blend_intensity: ba_blend,
            multidirectional: ba_md, minz: ba_minz, maxz: ba_maxz, cast_shadows: ba_cs,
            ambient_svf: ba_svf, shadow_radius: ba_sr, penumbra_deg: ba_pen, ..
        } = band_alg("shaded_relief") else { panic!("expected BandAlgorithm::ShadedRelief") };
        assert_eq!(azimuth_deg, (ba_az as f32 - 90.0).rem_euclid(360.0));
        assert_eq!(ba_az, param_f64("shaded_relief", "azimuth"));
        assert_eq!(altitude_deg, ba_alt as f32);
        assert_eq!(ba_alt, param_f64("shaded_relief", "angle_altitude"));
        assert_eq!(z_factor, ba_z as f32);
        assert_eq!(blend_intensity, ba_blend as f32);
        assert_eq!(multidirectional, ba_md);
        assert_eq!(sr_defs.rescale, (ba_minz as f32, ba_maxz as f32));
        assert_eq!(cast_shadows, ba_cs);
        assert_eq!(ambient_svf, ba_svf as f32);
        assert_eq!(usize::from(shadow_radius), ba_sr);
        assert_eq!(penumbra_deg, ba_pen as f32);

        // SVF / Openness directions & radius
        assert_eq!(dp.directions as f64, param_f64("svf", "directions"));
        assert_eq!(dp.directions as f64, param_f64("openness", "directions"));
        let (DemAlgorithm::Svf { radius: svf_r, directions: svf_d, z_factor: svf_z }, _) =
            resolve_dem_spec(AlgorithmId::Svf, &dp).unwrap() else { panic!("expected Svf") };
        let BandAlgorithm::Svf { radius: ba_svf_r, directions: ba_svf_d, z: ba_svf_z } =
            band_alg("svf") else { panic!("expected BandAlgorithm::Svf") };
        assert_eq!(usize::from(svf_r), ba_svf_r);
        assert_eq!(svf_r as f64, param_f64("svf", "radius"));
        assert_eq!(usize::from(svf_d), ba_svf_d);
        assert_eq!(svf_z, ba_svf_z as f32);

        // Shadows
        let (DemAlgorithm::Shadows { azimuth_deg: sh_az, altitude_deg: sh_alt, radius: sh_r, z_factor: sh_z, penumbra_deg: sh_pen }, _) =
            resolve_dem_spec(AlgorithmId::Shadows, &dp).unwrap() else { panic!("expected Shadows") };
        let BandAlgorithm::Shadows { azimuth: ba_sh_az, altitude: ba_sh_alt, radius: ba_sh_r, z: ba_sh_z, penumbra_deg: ba_sh_pen } =
            band_alg("shadows") else { panic!("expected BandAlgorithm::Shadows") };
        assert_eq!(sh_az, ba_sh_az as f32);
        assert_eq!(ba_sh_az, param_f64("shadows", "azimuth"));
        assert_eq!(sh_alt, ba_sh_alt as f32);
        assert_eq!(ba_sh_alt, param_f64("shadows", "altitude"));
        assert_eq!(usize::from(sh_r), ba_sh_r);
        assert_eq!(sh_z, ba_sh_z as f32);
        assert_eq!(sh_pen, ba_sh_pen as f32);

        // Contours: increment, thickness, minz, maxz
        assert_eq!(f64::from(dp.contour_increment), param_f64("contours", "increment"));
        assert_eq!(f64::from(dp.contour_thickness), param_f64("contours", "thickness"));
        assert_eq!(f64::from(dp.contour_minz), param_f64("contours", "minz"));
        assert_eq!(f64::from(dp.contour_maxz), param_f64("contours", "maxz"));
        let BandAlgorithm::Contours { increment, thickness, minz, maxz } =
            band_alg("contours") else { panic!("expected BandAlgorithm::Contours") };
        assert_eq!((increment, thickness, minz, maxz), (35.0, 1.0, -12000.0, 8000.0));
        assert_eq!(dp.contour_increment, increment as f32);
        assert_eq!(dp.contour_thickness, thickness as u32);
        assert_eq!(dp.contour_minz, minz as f32);
        assert_eq!(dp.contour_maxz, maxz as f32);

        // TPI / TRI / Roughness
        assert_eq!(dp.dem_normalize, param_bool("tri", "normalize"));
        assert_eq!(dp.dem_normalize, param_bool("roughness", "normalize"));
        assert_eq!(dp.dem_normalize, param_bool("tpi", "normalize"));
        let (DemAlgorithm::Tpi { radius: tpi_r, normalize: tpi_n, .. }, _) =
            resolve_dem_spec(AlgorithmId::Tpi, &dp).unwrap() else { panic!("expected Tpi") };
        let BandAlgorithm::Tpi { radius: ba_tpi_r } = band_alg("tpi") else { panic!("expected BandAlgorithm::Tpi") };
        assert_eq!(usize::from(tpi_r), ba_tpi_r);
        assert_eq!(tpi_r as f64, param_f64("tpi", "radius"));
        assert!(!tpi_n);
    }
}

#[cfg(test)]
mod resolved_grid_tests {
    use super::*;

    #[test]
    fn resolved_dem_grid_matches_mean_spacing_ground_meters_and_f64_tie() {
        let tpi = |rm: f32| DemAlgorithm::Tpi {
            radius: 1,
            radius_m: Some(rm),
            normalize: false,
        };

        // 1. Rectangular 10m x 30m EPSG:3857 bbox at equator: mean spacing is 20m -> r = 2.
        let rect = ResolvedDemGrid::from_bbox(
            tpi(40.0),
            [0.0, -150.0, 100.0, 150.0],
            &cogzilla_proj::CrsModel::Epsg3857,
            10,
            10,
        );
        assert_eq!(
            rect.algorithm,
            DemAlgorithm::Tpi { radius: 2, radius_m: None, normalize: false }
        );
        assert_eq!(rect.halo, 2);

        // 2. 60°N Web Mercator: 100m map spacing -> 50m ground spacing -> 200m / 50m = r 4.
        let (_, y60) = cogzilla_proj::CrsModel::Epsg3857.from_lonlat_deg(0.0, 60.0);
        let merc60 = ResolvedDemGrid::from_bbox(
            tpi(200.0),
            [0.0, y60 - 500.0, 1000.0, y60 + 500.0],
            &cogzilla_proj::CrsModel::Epsg3857,
            10,
            10,
        );
        assert_eq!(
            merc60.algorithm,
            DemAlgorithm::Tpi { radius: 4, radius_m: None, normalize: false }
        );
        assert_eq!(merc60.halo, 4);
        assert!((merc60.dx_m - 50.0).abs() < 0.05);

        // 3. f64 tie-break: dx = 1, dy = 1 + 2^-23 => mean > 1 => 2.5 / mean < 2.5 => r = 2.
        let tie = ResolvedDemGrid::from_scaled(
            tpi(2.5),
            1.0,
            1.0 + 2.0_f64.powi(-23),
            false,
            None,
            1e-9,
        );
        assert_eq!(
            tie.algorithm,
            DemAlgorithm::Tpi { radius: 2, radius_m: None, normalize: false }
        );
        assert_eq!(tie.halo, 2);
    }
}
