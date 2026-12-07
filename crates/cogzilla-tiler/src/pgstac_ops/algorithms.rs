//! Band algorithms for pgSTAC mosaic statistics and plane-based processing.

use cogzilla_kernel::{PansharpenMethod, PansharpenParams, SpeckleAlgorithm};
use cogzilla_raster::{CurvatureKind, DemAlgorithm, OpennessKind};
use serde_json::Value;

use crate::algorithms::{
    AlgorithmDef, AlgorithmId, DEFAULT_ALTITUDE_DEG, DEFAULT_AMBIENT_SVF, DEFAULT_BITONAL_THRESHOLD,
    DEFAULT_BLEND_INTENSITY, DEFAULT_CAST_SHADOWS, DEFAULT_CONTOUR_INCREMENT, DEFAULT_CONTOUR_MAXZ,
    DEFAULT_CONTOUR_MINZ, DEFAULT_CONTOUR_THICKNESS, DEFAULT_DEM_BUFFER,
    DEFAULT_MULTI_HILLSHADE_ALTITUDE_DEG, DEFAULT_MULTIDIRECTIONAL, DEFAULT_PENUMBRA_DEG,
    DEFAULT_SHADED_RELIEF_MAXZ, DEFAULT_SHADED_RELIEF_MINZ, DEFAULT_SHADOW_RADIUS,
    DEFAULT_SPECKLE_LOOKS, DEFAULT_SPECKLE_TO_DB, DEFAULT_SPECKLE_WINDOW, DEFAULT_TERRAINRGB_BASEVAL,
    DEFAULT_TERRAINRGB_INTERVAL, DEFAULT_TITILER_AZIMUTH_DEG, DEFAULT_Z_FACTOR, lookup_algorithm,
    params as alg_params,
};
use crate::error::TilerError;

/// One of rio-tiler's algorithms (`titiler.core.algorithm`) applied to a mosaic's bands
/// for statistics, a pixel without a value being NaN in every band.
#[derive(Clone, Debug, PartialEq)]
pub enum BandAlgorithm {
    Min,
    Max,
    Sum,
    Mean,
    Median,
    Std,
    Var,
    Grayscale,
    Bitonal,
    BitonalThreshold { threshold: f64 },
    Cast,
    Ceil,
    Floor,
    Terrarium,
    TerrainRgb { interval: f64, baseval: f64 },
    Hillshade { azimuth: f64, altitude: f64, buffer: usize, z: f64 },
    MultidirectionalHillshade { altitude: f64, buffer: usize, z: f64 },
    ShadedRelief {
        azimuth: f64,
        altitude: f64,
        buffer: usize,
        z: f64,
        blend_intensity: f64,
        multidirectional: bool,
        minz: f64,
        maxz: f64,
        cast_shadows: bool,
        ambient_svf: f64,
        shadow_radius: usize,
        penumbra_deg: f64,
    },
    Slope { buffer: usize, z: f64 },
    Aspect { buffer: usize, z: f64 },
    KernelDem { algorithm: DemAlgorithm, name: &'static str, buffer: usize },
    Contours { increment: f64, thickness: f64, minz: f64, maxz: f64 },
    Speckle(SpeckleAlgorithm),
    LuptonRgb { q: f32, stretch: f32, minimum: [f32; 3] },
    Pansharpen { method: PansharpenMethod, weights: Option<Vec<f32>>, hpm_ratio: Option<f32> },
}

impl BandAlgorithm {
    /// Parse an algorithm name and JSON params string, using `check_params` to validate
    /// against TiTiler's pydantic bounds before extracting lax values.
    pub fn parse_with_validator(
        name: &str,
        params: Option<&str>,
        check_params: impl FnOnce(&str, &serde_json::Map<String, Value>) -> Result<(), TilerError>,
    ) -> Result<Option<Self>, TilerError> {
        let Some(def) = lookup_algorithm(name) else {
            return Ok(None);
        };
        let parsed: Value = params.and_then(|p| serde_json::from_str(p).ok()).unwrap_or(Value::Null);
        let empty = serde_json::Map::new();
        let map = parsed.as_object().unwrap_or(&empty);
        check_params(def.name, map)?;
        Self::from_checked_params(def, map)
    }

    /// Build a [`BandAlgorithm`] from an already-validated [`AlgorithmDef`] and parameter map.
    pub fn from_checked_params(
        def: &'static AlgorithmDef,
        params: &serde_json::Map<String, Value>,
    ) -> Result<Option<Self>, TilerError> {
        let num = |key: &str, default: f64| alg_params::number(params, key).unwrap_or(default);
        let buf = || num("buffer", f64::from(DEFAULT_DEM_BUFFER)) as usize;
        let z = || num("z_exaggeration", DEFAULT_Z_FACTOR);
        Ok(Some(match def.id {
            AlgorithmId::Min => Self::Min,
            AlgorithmId::Max => Self::Max,
            AlgorithmId::Sum => Self::Sum,
            AlgorithmId::Mean => Self::Mean,
            AlgorithmId::Median => Self::Median,
            AlgorithmId::Std => Self::Std,
            AlgorithmId::Var => Self::Var,
            AlgorithmId::Grayscale => Self::Grayscale,
            AlgorithmId::Bitonal => {
                let threshold = num("threshold", DEFAULT_BITONAL_THRESHOLD);
                if (threshold - DEFAULT_BITONAL_THRESHOLD).abs() == 0.0 {
                    Self::Bitonal
                } else {
                    Self::BitonalThreshold { threshold }
                }
            }
            AlgorithmId::Cast => Self::Cast,
            AlgorithmId::Ceil => Self::Ceil,
            AlgorithmId::Floor => Self::Floor,
            AlgorithmId::Terrarium => Self::Terrarium,
            AlgorithmId::TerrainRgb => Self::TerrainRgb {
                interval: num("interval", DEFAULT_TERRAINRGB_INTERVAL),
                baseval: num("baseval", DEFAULT_TERRAINRGB_BASEVAL),
            },
            AlgorithmId::Hillshade => Self::Hillshade {
                azimuth: num("azimuth", DEFAULT_TITILER_AZIMUTH_DEG as f64),
                altitude: num("angle_altitude", DEFAULT_ALTITUDE_DEG),
                buffer: buf(),
                z: z(),
            },
            AlgorithmId::MultidirectionalHillshade => Self::MultidirectionalHillshade {
                altitude: num("altitude", DEFAULT_MULTI_HILLSHADE_ALTITUDE_DEG).clamp(0.0, 90.0),
                buffer: buf(),
                z: z(),
            },
            AlgorithmId::ShadedRelief => Self::ShadedRelief {
                azimuth: num("azimuth", DEFAULT_TITILER_AZIMUTH_DEG as f64),
                altitude: num("angle_altitude", DEFAULT_ALTITUDE_DEG).clamp(-90.0, 90.0),
                buffer: buf(),
                z: z(),
                blend_intensity: num("blend_intensity", DEFAULT_BLEND_INTENSITY).clamp(0.0, 1.0),
                multidirectional: alg_params::boolean(params, "multidirectional")
                    .unwrap_or(DEFAULT_MULTIDIRECTIONAL),
                minz: num("minz", DEFAULT_SHADED_RELIEF_MINZ),
                maxz: num("maxz", DEFAULT_SHADED_RELIEF_MAXZ),
                cast_shadows: alg_params::boolean(params, "cast_shadows")
                    .unwrap_or(DEFAULT_CAST_SHADOWS),
                ambient_svf: num("ambient_svf", DEFAULT_AMBIENT_SVF).clamp(0.0, 1.0),
                shadow_radius: (num("shadow_radius", f64::from(DEFAULT_SHADOW_RADIUS)) as usize)
                    .clamp(8, 64),
                penumbra_deg: num("penumbra_deg", DEFAULT_PENUMBRA_DEG).clamp(0.0, 10.0),
            },
            AlgorithmId::Slope => Self::Slope { buffer: buf(), z: z() },
            AlgorithmId::Aspect => Self::Aspect { buffer: buf(), z: z() },
            AlgorithmId::Curvature | AlgorithmId::Tri | AlgorithmId::Roughness | AlgorithmId::Tpi
            | AlgorithmId::Svf | AlgorithmId::Openness | AlgorithmId::Shadows => {
                use crate::algorithms::{DemParams, resolve_dem_algorithm};

                let mut dem = DemParams::default();
                if let Some(kind) = alg_params::string(params, "kind") {
                    match def.id {
                        AlgorithmId::Curvature => dem.curvature_kind = CurvatureKind::from_str_opt(kind)
                            .ok_or_else(|| TilerError::BadRequest(format!("unknown curvature kind '{kind}'")))?,
                        AlgorithmId::Openness => dem.openness_kind = OpennessKind::from_str_opt(kind)
                            .ok_or_else(|| TilerError::BadRequest(format!("unknown openness kind '{kind}'")))?,
                        _ => {}
                    }
                }
                dem.azimuth_param = alg_params::number(params, "azimuth").map(|v| v as f32);
                dem.altitude = alg_params::number(params, "altitude").map(|v| v as f32);
                dem.z_factor = z() as f32;
                dem.radius = alg_params::int_in(params, "radius", 1, 64);
                dem.directions = alg_params::int_in(params, "directions", 4, 32).unwrap_or(dem.directions);
                dem.tpi_radius_m = alg_params::radius_m(params);
                dem.dem_normalize = alg_params::boolean(params, "normalize").unwrap_or(dem.dem_normalize);
                dem.penumbra_deg = num("penumbra_deg", DEFAULT_PENUMBRA_DEG).clamp(0.0, 10.0) as f32;
                return Ok(resolve_dem_algorithm(def.id, &dem).map(|algorithm| Self::KernelDem {
                    algorithm,
                    name: def.name,
                    buffer: if def.id == AlgorithmId::Curvature { buf() } else { 0 },
                }));
            }
            AlgorithmId::Contours => {
                let increment = num("increment", DEFAULT_CONTOUR_INCREMENT);
                let thickness = num("thickness", f64::from(DEFAULT_CONTOUR_THICKNESS));
                let minz = num("minz", DEFAULT_CONTOUR_MINZ);
                let maxz = num("maxz", DEFAULT_CONTOUR_MAXZ);
                if !increment.is_finite() || increment <= 0.0 {
                    return Err(TilerError::BadRequest(format!(
                        "invalid contour increment '{increment}': must be finite and > 0"
                    )));
                }
                if !thickness.is_finite() || thickness < 0.0 {
                    return Err(TilerError::BadRequest(format!(
                        "invalid contour thickness '{thickness}': must be finite and >= 0"
                    )));
                }
                if !minz.is_finite() || !maxz.is_finite() || minz >= maxz {
                    return Err(TilerError::BadRequest(format!(
                        "invalid contour bounds: minz ({minz}) must be finite and < maxz ({maxz})"
                    )));
                }
                Self::Contours { increment, thickness, minz, maxz }
            }
            AlgorithmId::LuptonRgb => {
                let p = alg_params::lupton_params(Some(params));
                Self::LuptonRgb { q: p.q, stretch: p.stretch, minimum: p.minimum }
            }
            AlgorithmId::Pansharpen => {
                let method_str = alg_params::string(params, "method").unwrap_or("brovey");
                let method = PansharpenMethod::from_str_opt(method_str).ok_or_else(|| {
                    TilerError::BadRequest(format!("unknown pansharpen method '{method_str}'"))
                })?;
                let weights = alg_params::float_list(params, "weights");
                let hpm_ratio = alg_params::number(params, "ratio").map(|r| r as f32).or_else(|| {
                    alg_params::number(params, "sigma")
                        .map(|s| PansharpenParams::default().with_hpm_sigma(s as f32).hpm_ratio)
                });
                Self::Pansharpen { method, weights, hpm_ratio }
            }
            AlgorithmId::NormalizedIndex => return Ok(None),
            AlgorithmId::Lee | AlgorithmId::GammaMap | AlgorithmId::RefinedLee => {
                let window = num("window", f64::from(DEFAULT_SPECKLE_WINDOW)).clamp(3.0, 15.0) as u8;
                let looks = num("looks", DEFAULT_SPECKLE_LOOKS).max(0.25) as f32;
                let to_db = alg_params::boolean(params, "to_db").unwrap_or(DEFAULT_SPECKLE_TO_DB);
                let alg = def.id.to_speckle_algorithm(window, looks, to_db).ok_or_else(|| {
                    TilerError::BadRequest(format!("invalid speckle algorithm '{}'", def.name))
                })?;
                Self::Speckle(alg)
            }
            AlgorithmId::Isobands | AlgorithmId::Polygonize => {
                return Err(TilerError::BadRequest(format!(
                    "algorithm '{}' is only supported on vector outputs (.mvt, .pbf, .geojson, or /contours)",
                    def.name
                )));
            }
        }))
    }

    /// The pixels read around the grid on every side, and taken off after.
    pub fn buffer(&self) -> usize {
        match self {
            Self::Hillshade { buffer, .. }
            | Self::MultidirectionalHillshade { buffer, .. }
            | Self::ShadedRelief { buffer, .. }
            | Self::Slope { buffer, .. }
            | Self::Aspect { buffer, .. }
            | Self::KernelDem { buffer, .. } => *buffer,
            Self::Speckle(alg) => alg.halo_pixels(),
            Self::Pansharpen { method: PansharpenMethod::Hpm, hpm_ratio, .. } => {
                let p = PansharpenParams::default().with_hpm_ratio(hpm_ratio.unwrap_or(2.0));
                PansharpenParams { method: PansharpenMethod::Hpm, ..p }.hpm_halo()
            }
            _ => 0,
        }
    }

    /// Whether a pixel's value comes from its neighbours too.
    pub fn looks_around(&self) -> bool {
        matches!(
            self,
            Self::Hillshade { .. } | Self::MultidirectionalHillshade { .. } | Self::ShadedRelief { .. }
                | Self::Slope { .. } | Self::Aspect { .. } | Self::KernelDem { .. }
                | Self::Speckle(_) | Self::Pansharpen { method: PansharpenMethod::Hpm, .. }
        )
    }

    /// Whether the algorithm operates in physical ground metres rather than raw CRS units.
    pub fn uses_ground_meters(&self) -> bool {
        matches!(
            self,
            Self::KernelDem { algorithm, .. } if algorithm.uses_ground_meters() || matches!(algorithm,
                DemAlgorithm::Tri { normalize: true } | DemAlgorithm::Roughness { normalize: true }
                    | DemAlgorithm::Tpi { normalize: true, .. })
        ) || matches!(self, Self::ShadedRelief { cast_shadows, ambient_svf, .. } if *cast_shadows || *ambient_svf > 0.0)
    }

    /// Whether the values are float32, as rio-tiler's statistics then count them.
    pub fn float32(&self) -> bool {
        matches!(
            self,
            Self::Slope { .. } | Self::Aspect { .. } | Self::KernelDem { .. } | Self::Speckle(_)
        )
    }
}

#[cfg(test)]
mod tests;
