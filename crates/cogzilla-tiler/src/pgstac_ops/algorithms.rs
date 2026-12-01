//! Band algorithms for pgSTAC mosaic statistics and plane-based processing.

use cogzilla_kernel::{PansharpenMethod, PansharpenParams, SpeckleAlgorithm};
use cogzilla_raster::{CurvatureKind, OpennessKind};
use serde_json::Value;

use crate::algorithms::{
    AlgorithmDef, AlgorithmId, DEFAULT_ALTITUDE_DEG, DEFAULT_AMBIENT_SVF, DEFAULT_AZIMUTH_DEG,
    DEFAULT_BITONAL_THRESHOLD, DEFAULT_BLEND_INTENSITY, DEFAULT_CAST_SHADOWS,
    DEFAULT_CONTOUR_INCREMENT, DEFAULT_CONTOUR_MAXZ, DEFAULT_CONTOUR_MINZ,
    DEFAULT_CONTOUR_THICKNESS, DEFAULT_DEM_BUFFER, DEFAULT_DEM_NORMALIZE, DEFAULT_DIRECTIONS,
    DEFAULT_HORIZON_RADIUS, DEFAULT_MULTI_HILLSHADE_ALTITUDE_DEG, DEFAULT_MULTIDIRECTIONAL,
    DEFAULT_PENUMBRA_DEG, DEFAULT_SHADED_RELIEF_MAXZ, DEFAULT_SHADED_RELIEF_MINZ,
    DEFAULT_SHADOW_RADIUS, DEFAULT_SHADOWS_ALTITUDE_DEG, DEFAULT_SPECKLE_LOOKS,
    DEFAULT_SPECKLE_TO_DB, DEFAULT_SPECKLE_WINDOW, DEFAULT_TERRAINRGB_BASEVAL,
    DEFAULT_TERRAINRGB_INTERVAL, DEFAULT_TITILER_AZIMUTH_DEG, DEFAULT_TPI_RADIUS, DEFAULT_Z_FACTOR,
    lookup_algorithm,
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
    Curvature { kind: CurvatureKind, buffer: usize, z: f64 },
    Tri,
    TriNormalized,
    Roughness,
    RoughnessNormalized,
    Tpi { radius: usize },
    TpiScaled { radius: usize, radius_m: Option<f32>, normalize: bool },
    Svf { radius: usize, directions: usize, z: f64 },
    Openness { kind: OpennessKind, radius: usize, directions: usize, z: f64 },
    Shadows { azimuth: f64, altitude: f64, radius: usize, z: f64, penumbra_deg: f64 },
    Contours { increment: f64, thickness: f64, minz: f64, maxz: f64 },
    Speckle(SpeckleAlgorithm),
    LuptonRgb { q: f32, stretch: f32, minimum: [f32; 3] },
    Pansharpen { method: PansharpenMethod, weights: Option<Vec<f32>>, hpm_ratio: Option<f32> },
}

fn value_f64(v: &Value) -> Option<f64> {
    match v {
        Value::Bool(b) => Some(f64::from(u8::from(*b))),
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse::<f64>().ok(),
        _ => None,
    }
}

fn lax_number(params: &serde_json::Map<String, Value>, key: &str) -> Option<f64> {
    params.get(key).and_then(value_f64)
}

fn lax_bool(params: &serde_json::Map<String, Value>, key: &str) -> Option<bool> {
    match params.get(key)? {
        Value::Bool(b) => Some(*b),
        Value::Number(n) => n.as_i64().map(|i| i != 0).or_else(|| n.as_f64().map(|f| f != 0.0)),
        Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
            "true" | "1" | "t" | "y" | "yes" | "on" => Some(true),
            "false" | "0" | "f" | "n" | "no" | "off" => Some(false),
            _ => None,
        },
        _ => None,
    }
}

fn lax_string<'a>(params: &'a serde_json::Map<String, Value>, key: &str) -> Option<&'a str> {
    params.get(key).and_then(Value::as_str).map(str::trim)
}

fn lax_float_list(params: &serde_json::Map<String, Value>, key: &str) -> Option<Vec<f32>> {
    match params.get(key)? {
        Value::Array(arr) => arr.iter().map(|v| value_f64(v).map(|f| f as f32)).collect(),
        Value::String(s) => s.split(',').map(|p| p.trim().parse::<f32>().ok()).collect(),
        _ => None,
    }
}

fn lax_float3(params: &serde_json::Map<String, Value>, key: &str) -> Option<[f32; 3]> {
    if let Some(n) = params.get(key).and_then(Value::as_f64) {
        let v = n as f32;
        return Some([v, v, v]);
    }
    let list = lax_float_list(params, key)?;
    match list.as_slice() {
        [v] => Some([*v, *v, *v]),
        [a, b, c] => Some([*a, *b, *c]),
        _ => None,
    }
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
        let num = |key: &str, default: f64| lax_number(params, key).unwrap_or(default);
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
                multidirectional: lax_bool(params, "multidirectional")
                    .unwrap_or(DEFAULT_MULTIDIRECTIONAL),
                minz: num("minz", DEFAULT_SHADED_RELIEF_MINZ),
                maxz: num("maxz", DEFAULT_SHADED_RELIEF_MAXZ),
                cast_shadows: lax_bool(params, "cast_shadows").unwrap_or(DEFAULT_CAST_SHADOWS),
                ambient_svf: num("ambient_svf", DEFAULT_AMBIENT_SVF).clamp(0.0, 1.0),
                shadow_radius: (num("shadow_radius", f64::from(DEFAULT_SHADOW_RADIUS)) as usize)
                    .clamp(8, 64),
                penumbra_deg: num("penumbra_deg", DEFAULT_PENUMBRA_DEG).clamp(0.0, 10.0),
            },
            AlgorithmId::Slope => Self::Slope { buffer: buf(), z: z() },
            AlgorithmId::Aspect => Self::Aspect { buffer: buf(), z: z() },
            AlgorithmId::Curvature => {
                let kind_str = lax_string(params, "kind").unwrap_or("mean");
                let kind = CurvatureKind::from_str_opt(kind_str)
                    .ok_or_else(|| TilerError::BadRequest(format!("unknown curvature kind '{kind_str}'")))?;
                Self::Curvature { kind, buffer: buf(), z: z() }
            }
            AlgorithmId::Tri => {
                if lax_bool(params, "normalize").unwrap_or(DEFAULT_DEM_NORMALIZE) {
                    Self::TriNormalized
                } else {
                    Self::Tri
                }
            }
            AlgorithmId::Roughness => {
                if lax_bool(params, "normalize").unwrap_or(DEFAULT_DEM_NORMALIZE) {
                    Self::RoughnessNormalized
                } else {
                    Self::Roughness
                }
            }
            AlgorithmId::Tpi => {
                let radius = (num("radius", f64::from(DEFAULT_TPI_RADIUS)) as usize).clamp(1, 32);
                let radius_m = lax_number(params, "radius_m")
                    .filter(|rm| rm.is_finite() && (1.0..=100_000.0).contains(rm))
                    .map(|rm| rm as f32);
                let normalize = lax_bool(params, "normalize").unwrap_or(DEFAULT_DEM_NORMALIZE);
                if normalize || radius_m.is_some() {
                    Self::TpiScaled { radius, radius_m, normalize }
                } else {
                    Self::Tpi { radius }
                }
            }
            AlgorithmId::Svf => Self::Svf {
                radius: (num("radius", f64::from(DEFAULT_HORIZON_RADIUS)) as usize).clamp(8, 64),
                directions: (num("directions", f64::from(DEFAULT_DIRECTIONS)) as usize)
                    .clamp(4, 32),
                z: z(),
            },
            AlgorithmId::Openness => {
                let kind_str = lax_string(params, "kind").unwrap_or("positive");
                let kind = OpennessKind::from_str_opt(kind_str)
                    .ok_or_else(|| TilerError::BadRequest(format!("unknown openness kind '{kind_str}'")))?;
                Self::Openness {
                    kind,
                    radius: (num("radius", f64::from(DEFAULT_HORIZON_RADIUS)) as usize)
                        .clamp(8, 64),
                    directions: (num("directions", f64::from(DEFAULT_DIRECTIONS)) as usize)
                        .clamp(4, 32),
                    z: z(),
                }
            }
            AlgorithmId::Shadows => Self::Shadows {
                azimuth: num("azimuth", DEFAULT_AZIMUTH_DEG),
                altitude: lax_number(params, "altitude")
                    .or_else(|| lax_number(params, "angle_altitude"))
                    .unwrap_or(DEFAULT_SHADOWS_ALTITUDE_DEG)
                    .clamp(0.0, 90.0),
                radius: (num("radius", f64::from(DEFAULT_HORIZON_RADIUS)) as usize).clamp(8, 64),
                z: z(),
                penumbra_deg: num("penumbra_deg", DEFAULT_PENUMBRA_DEG).clamp(0.0, 10.0),
            },
            AlgorithmId::Contours => {
                let increment = num("increment", DEFAULT_CONTOUR_INCREMENT);
                let thickness = num("thickness", f64::from(DEFAULT_CONTOUR_THICKNESS));
                let minz = num("minz", DEFAULT_CONTOUR_MINZ);
                let maxz = num("maxz", DEFAULT_CONTOUR_MAXZ);
                if !increment.is_finite() || increment < 0.0 {
                    return Err(TilerError::BadRequest(format!(
                        "invalid contour increment '{increment}': must be finite and >= 0"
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
            AlgorithmId::LuptonRgb => Self::LuptonRgb {
                q: lax_number(params, "q").or_else(|| lax_number(params, "Q")).unwrap_or(8.0) as f32,
                stretch: num("stretch", 0.5) as f32,
                minimum: lax_float3(params, "minimum").or_else(|| lax_float3(params, "min")).unwrap_or([0.0; 3]),
            },
            AlgorithmId::Pansharpen => {
                let method_str = lax_string(params, "method").unwrap_or("brovey");
                let method = PansharpenMethod::from_str_opt(method_str).ok_or_else(|| {
                    TilerError::BadRequest(format!("unknown pansharpen method '{method_str}'"))
                })?;
                let weights = lax_float_list(params, "weights");
                let hpm_ratio = lax_number(params, "ratio").map(|r| r as f32).or_else(|| {
                    lax_number(params, "sigma").map(|s| {
                        let box_r = (1.732_050_8 * (s as f32) - 0.5).round().clamp(1.0, 16.0);
                        (box_r * 2.0).clamp(1.0, 32.0)
                    })
                });
                Self::Pansharpen { method, weights, hpm_ratio }
            }
            AlgorithmId::NormalizedIndex => return Ok(None),
            AlgorithmId::Lee | AlgorithmId::GammaMap | AlgorithmId::RefinedLee => {
                let window = num("window", f64::from(DEFAULT_SPECKLE_WINDOW)).clamp(3.0, 15.0) as u8;
                let looks = num("looks", DEFAULT_SPECKLE_LOOKS).max(0.25) as f32;
                let to_db = lax_bool(params, "to_db").unwrap_or(DEFAULT_SPECKLE_TO_DB);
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
            | Self::Curvature { buffer, .. } => *buffer,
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
                | Self::Slope { .. } | Self::Aspect { .. } | Self::Curvature { .. }
                | Self::Tri | Self::TriNormalized
                | Self::Roughness | Self::RoughnessNormalized
                | Self::Tpi { .. } | Self::TpiScaled { .. }
                | Self::Svf { .. } | Self::Openness { .. } | Self::Shadows { .. }
                | Self::Speckle(_) | Self::Pansharpen { method: PansharpenMethod::Hpm, .. }
        )
    }

    /// Whether the algorithm operates in physical ground metres rather than raw CRS units.
    pub fn uses_ground_meters(&self) -> bool {
        matches!(
            self,
            Self::Curvature { .. }
                | Self::TriNormalized
                | Self::RoughnessNormalized
                | Self::TpiScaled { .. }
                | Self::Svf { .. }
                | Self::Openness { .. }
                | Self::Shadows { .. }
        ) || matches!(self, Self::ShadedRelief { cast_shadows, ambient_svf, .. } if *cast_shadows || *ambient_svf > 0.0)
    }

    /// Whether the values are float32, as rio-tiler's statistics then count them.
    pub fn float32(&self) -> bool {
        matches!(
            self,
            Self::Slope { .. } | Self::Aspect { .. } | Self::Curvature { .. }
                | Self::Tri | Self::TriNormalized
                | Self::Roughness | Self::RoughnessNormalized
                | Self::Tpi { .. } | Self::TpiScaled { .. }
                | Self::Svf { .. } | Self::Openness { .. } | Self::Shadows { .. } | Self::Speckle(_)
        )
    }
}
