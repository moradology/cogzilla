//! Canonical DEM / terrain algorithm parameter resolution and defaults.

use cogzilla_kernel::{ColormapName, CurvatureKind, DemAlgorithm, OpennessKind};

use super::AlgorithmId;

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
}

impl Default for DemParams {
    fn default() -> Self {
        Self {
            azimuth: 315.0,
            azimuth_param: None,
            altitude: None,
            z_factor: 1.0,
            blend_intensity: 0.45,
            multidirectional: false,
            cast_shadows: false,
            ambient_svf: 0.0,
            shadow_radius: 32,
            penumbra_deg: 0.53,
            curvature_kind: CurvatureKind::Mean,
            dem_normalize: false,
            radius: None,
            tpi_radius_m: None,
            directions: 16,
            openness_kind: OpennessKind::Positive,
            minz_opt: None,
            maxz_opt: None,
            contour_increment: 100.0,
            contour_thickness: 1,
            contour_minz: -12000.0,
            contour_maxz: 9000.0,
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
            altitude_deg: p.altitude.unwrap_or(45.0),
            z_factor: p.z_factor,
        },
        AlgorithmId::MultidirectionalHillshade => DemAlgorithm::MultidirectionalHillshade {
            altitude_deg: p.altitude.unwrap_or(30.0).clamp(0.0, 90.0),
            z_factor: p.z_factor,
        },
        AlgorithmId::ShadedRelief => DemAlgorithm::ShadedRelief {
            azimuth_deg: p.azimuth,
            altitude_deg: p.altitude.unwrap_or(45.0),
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
            radius: p.radius.unwrap_or(1).clamp(1, 32),
            radius_m: p.tpi_radius_m,
            normalize: p.dem_normalize,
        },
        AlgorithmId::Svf => DemAlgorithm::Svf {
            radius: p.radius.unwrap_or(32).clamp(8, 64),
            directions: p.directions.clamp(4, 32),
            z_factor: p.z_factor,
        },
        AlgorithmId::Openness => DemAlgorithm::Openness {
            kind: p.openness_kind,
            radius: p.radius.unwrap_or(32).clamp(8, 64),
            directions: p.directions.clamp(4, 32),
            z_factor: p.z_factor,
        },
        AlgorithmId::Shadows => DemAlgorithm::Shadows {
            azimuth_deg: p.azimuth_param.unwrap_or(p.azimuth),
            altitude_deg: p.altitude.unwrap_or(25.0).clamp(0.0, 90.0),
            radius: p.radius.unwrap_or(32).clamp(8, 64),
            z_factor: p.z_factor,
            penumbra_deg: p.penumbra_deg,
        },
        AlgorithmId::Terrarium => DemAlgorithm::Terrarium,
        AlgorithmId::TerrainRgb => DemAlgorithm::TerrainRgb,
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
            (p.minz_opt.unwrap_or(0.0), p.maxz_opt.unwrap_or(4000.0)),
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
        DemAlgorithm::Terrarium | DemAlgorithm::TerrainRgb | DemAlgorithm::Contours { .. } => {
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
