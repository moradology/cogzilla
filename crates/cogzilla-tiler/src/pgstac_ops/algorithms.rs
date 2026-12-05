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
    DEFAULT_PENUMBRA_DEG,
    DEFAULT_SHADED_RELIEF_MAXZ, DEFAULT_SHADED_RELIEF_MINZ, DEFAULT_SHADOW_RADIUS,
    DEFAULT_SHADOWS_ALTITUDE_DEG, DEFAULT_SPECKLE_LOOKS, DEFAULT_SPECKLE_TO_DB,
    DEFAULT_SPECKLE_WINDOW, DEFAULT_TERRAINRGB_BASEVAL, DEFAULT_TERRAINRGB_INTERVAL,
    DEFAULT_TITILER_AZIMUTH_DEG, DEFAULT_TPI_RADIUS, DEFAULT_Z_FACTOR, lookup_algorithm,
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
            AlgorithmId::Curvature => {
                let kind_str = alg_params::string(params, "kind").unwrap_or("mean");
                let kind = CurvatureKind::from_str_opt(kind_str)
                    .ok_or_else(|| TilerError::BadRequest(format!("unknown curvature kind '{kind_str}'")))?;
                Self::Curvature { kind, buffer: buf(), z: z() }
            }
            AlgorithmId::Tri => {
                if alg_params::boolean(params, "normalize").unwrap_or(DEFAULT_DEM_NORMALIZE) {
                    Self::TriNormalized
                } else {
                    Self::Tri
                }
            }
            AlgorithmId::Roughness => {
                if alg_params::boolean(params, "normalize").unwrap_or(DEFAULT_DEM_NORMALIZE) {
                    Self::RoughnessNormalized
                } else {
                    Self::Roughness
                }
            }
            AlgorithmId::Tpi => {
                let radius = (num("radius", f64::from(DEFAULT_TPI_RADIUS)) as usize).clamp(1, 32);
                let radius_m = alg_params::number(params, "radius_m")
                    .filter(|rm| rm.is_finite() && (1.0..=100_000.0).contains(rm))
                    .map(|rm| rm as f32);
                let normalize =
                    alg_params::boolean(params, "normalize").unwrap_or(DEFAULT_DEM_NORMALIZE);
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
                let kind_str = alg_params::string(params, "kind").unwrap_or("positive");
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
                altitude: alg_params::number(params, "altitude")
                    .or_else(|| alg_params::number(params, "angle_altitude"))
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algorithms::{DEFAULT_LUPTON_Q, DEFAULT_LUPTON_STRETCH};
    use serde_json::json;

    fn parse(name: &str, v: Value) -> BandAlgorithm {
        let def = lookup_algorithm(name).unwrap();
        BandAlgorithm::from_checked_params(def, v.as_object().unwrap())
            .unwrap()
            .unwrap()
    }

    #[test]
    fn from_checked_params_matches_canonical_params_and_pansharpen_sigma() {
        // LuptonRgb defaults and aliases (Q / min scalar / minimum array / lax string numbers)
        assert_eq!(
            parse("lupton_rgb", json!({})),
            BandAlgorithm::LuptonRgb {
                q: DEFAULT_LUPTON_Q as f32,
                stretch: DEFAULT_LUPTON_STRETCH as f32,
                minimum: [0.0; 3],
            }
        );
        assert_eq!(
            parse("lupton_rgb", json!({"Q": "12.5", "stretch": 0.25, "min": 2.0})),
            BandAlgorithm::LuptonRgb { q: 12.5, stretch: 0.25, minimum: [2.0; 3] }
        );
        assert_eq!(
            parse("lupton_rgb", json!({"q": 4.0, "minimum": ["1", 2.5, 3]})),
            BandAlgorithm::LuptonRgb { q: 4.0, stretch: 0.5, minimum: [1.0, 2.5, 3.0] }
        );
        // Canonical keys win over aliases when both are present (`q` > `Q`, `minimum` > `min`)
        assert_eq!(
            parse("lupton_rgb", json!({"q": 3.0, "Q": 9.0, "minimum": [1.0, 2.0, 3.0], "min": 5.0})),
            BandAlgorithm::LuptonRgb { q: 3.0, stretch: 0.5, minimum: [1.0, 2.0, 3.0] }
        );

        // Pansharpen: method trimming, float_list weights, and sigma delegated to PansharpenParams::with_hpm_sigma
        let expected_ratio = PansharpenParams::default().with_hpm_sigma(1.5).hpm_ratio;
        assert_eq!(
            parse("pansharpen", json!({"method": " hpm ", "weights": [0.3, "0.4", 0.3], "sigma": 1.5})),
            BandAlgorithm::Pansharpen {
                method: PansharpenMethod::Hpm,
                weights: Some(vec![0.3, 0.4, 0.3]),
                hpm_ratio: Some(expected_ratio),
            }
        );
        assert_eq!(
            parse("pansharpen", json!({"method": "brovey", "ratio": "4.0", "sigma": 1.5})),
            BandAlgorithm::Pansharpen {
                method: PansharpenMethod::Brovey,
                weights: None,
                hpm_ratio: Some(4.0),
            }
        );

        // Lax booleans and trimmed string enums
        assert_eq!(
            parse("lee", json!({"window": "9", "looks": "4.5", "to_db": "yes"})),
            BandAlgorithm::Speckle(SpeckleAlgorithm::Lee { window: 9, looks: 4.5, to_db: true })
        );
        assert_eq!(
            parse("curvature", json!({"kind": " profile ", "buffer": true})),
            BandAlgorithm::Curvature { kind: CurvatureKind::Profile, buffer: 1, z: 1.0 }
        );
        assert_eq!(
            parse("openness", json!({"kind": " negative ", "radius": 16, "directions": 12})),
            BandAlgorithm::Openness { kind: OpennessKind::Negative, radius: 16, directions: 12, z: 1.0 }
        );
        assert_eq!(
            parse("shadows", json!({"angle_altitude": "35.5"})),
            BandAlgorithm::Shadows {
                azimuth: DEFAULT_AZIMUTH_DEG,
                altitude: 35.5,
                radius: usize::from(DEFAULT_HORIZON_RADIUS),
                z: DEFAULT_Z_FACTOR,
                penumbra_deg: DEFAULT_PENUMBRA_DEG,
            }
        );
    }
}
