//! Band algorithms for pgSTAC mosaic statistics and plane-based processing.

use cogzilla_kernel::{PansharpenMethod, PansharpenParams, SpeckleAlgorithm};
use cogzilla_raster::{CurvatureKind, OpennessKind};
use serde_json::Value;

use crate::algorithms::{AlgorithmDef, AlgorithmId, lookup_algorithm};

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
    /// ITU-R 601-2 luma of the first three bands, in the bands' own type.
    Grayscale,
    /// 255 where the luma (or the one band) is above 127, else 0.
    Bitonal,
    /// To bytes, the way numpy's `astype("uint8")` wraps: after `ceil` or `floor`, or as they are.
    Cast,
    Ceil,
    Floor,
    /// Mapzen's Terrarium encoding of the first band.
    Terrarium,
    /// Mapbox's Terrain-RGB encoding of the first band.
    TerrainRgb { interval: f64, baseval: f64 },
    /// titiler's hillshade of the first band: numpy's gradient in the grid's own pixels, as bytes.
    Hillshade { azimuth: f64, altitude: f64, buffer: usize, z: f64 },
    /// 4-azimuth weighted multidirectional hillshade (`225°`, `270°`, `315°`, `360°`).
    MultidirectionalHillshade { altitude: f64, buffer: usize, z: f64 },
    /// Hypsometric terrain colormap fused with OKLab hillshade lightness modulation (3 RGB bands).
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
    /// Degrees of slope of the first band, the gradient over the grid's pixel size, as float32.
    Slope { buffer: usize, z: f64 },
    /// Compass aspect in degrees `[0, 360)` of the first band, as float32 (NaN where flat).
    Aspect { buffer: usize, z: f64 },
    /// Surface curvature (`mean`, `profile`, `planform`, `tangential`, `gaussian`) in `m^-1`.
    Curvature {
        kind: CurvatureKind,
        buffer: usize,
        z: f64,
    },
    /// Terrain Ruggedness Index (Riley 1999 / gdaldem TRI).
    Tri,
    /// Terrain roughness (`max_9 - min_9`).
    Roughness,
    /// Multi-scale Topographic Position Index (`z_c - mean(neighbors)` over radius `1..=32`).
    Tpi { radius: usize },
    /// Zaksek et al. (2011) horizontal-plane Sky-View Factor in `[0, 1]`.
    Svf { radius: usize, directions: usize, z: f64 },
    /// Yokoyama et al. (2002) positive/negative topographic openness in `[0°, 180°]`.
    Openness {
        kind: OpennessKind,
        radius: usize,
        directions: usize,
        z: f64,
    },
    /// Ray-marched solar cast shadows in `[0, 1]` (`0=umbra, 1=sunlit`).
    Shadows {
        azimuth: f64,
        altitude: f64,
        radius: usize,
        z: f64,
        penumbra_deg: f64,
    },
    /// The first band rescaled from `minz..maxz` to 1..255 and coloured with `terrain`, black
    /// where `height % increment < thickness`.
    Contours { increment: f64, thickness: f64, minz: f64, maxz: f64 },
    /// Windowed SAR multiplicative speckle filter (`lee`, `gamma_map`, `refined_lee`).
    Speckle(SpeckleAlgorithm),
    /// Lupton (2004) intensity-coupled `asinh` highlight-preserving 3-band RGB stretch.
    LuptonRgb { q: f32, stretch: f32, minimum: [f32; 3] },
    /// Multi-resolution pansharpening over `[R, G, B, PAN]` (`4` bands) or `[R, G, B, NIR, PAN]` (`5` bands).
    Pansharpen {
        method: PansharpenMethod,
        weights: Option<Vec<f32>>,
        hpm_ratio: Option<f32>,
    },
}

fn lax_number(params: &serde_json::Map<String, Value>, key: &str) -> Option<f64> {
    match params.get(key)? {
        Value::Bool(b) => Some(f64::from(u8::from(*b))),
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse::<f64>().ok(),
        _ => None,
    }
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
        Value::Array(arr) => arr
            .iter()
            .map(|v| match v {
                Value::Number(n) => n.as_f64().map(|f| f as f32),
                Value::String(s) => s.trim().parse::<f32>().ok(),
                _ => None,
            })
            .collect(),
        Value::String(s) => s.split(',').map(|p| p.trim().parse::<f32>().ok()).collect(),
        _ => None,
    }
}

fn lax_float3(params: &serde_json::Map<String, Value>, key: &str) -> Option<[f32; 3]> {
    match params.get(key)? {
        Value::Number(n) => {
            let v = n.as_f64()? as f32;
            Some([v, v, v])
        }
        Value::Array(arr) if arr.len() == 3 => {
            let mut out = [0.0f32; 3];
            for (dst, v) in out.iter_mut().zip(arr) {
                *dst = match v {
                    Value::Number(n) => n.as_f64()? as f32,
                    Value::String(s) => s.trim().parse::<f32>().ok()?,
                    _ => return None,
                };
            }
            Some(out)
        }
        Value::String(s) => {
            let parts: Vec<f32> = s.split(',').filter_map(|p| p.trim().parse::<f32>().ok()).collect();
            match parts.as_slice() {
                [v] => Some([*v, *v, *v]),
                [a, b, c] => Some([*a, *b, *c]),
                _ => None,
            }
        }
        _ => None,
    }
}

impl BandAlgorithm {
    /// Parse an algorithm name and JSON params string, using `check_params` to validate
    /// against TiTiler's pydantic bounds before extracting lax values.
    pub fn parse_with_validator(
        name: &str,
        params: Option<&str>,
        check_params: impl FnOnce(&str, &serde_json::Map<String, Value>) -> Result<(), String>,
    ) -> Result<Option<Self>, String> {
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
    ) -> Result<Option<Self>, String> {
        let number = |key: &str, default: f64| lax_number(params, key).unwrap_or(default);
        Ok(Some(match def.id {
            AlgorithmId::Min => Self::Min,
            AlgorithmId::Max => Self::Max,
            AlgorithmId::Sum => Self::Sum,
            AlgorithmId::Mean => Self::Mean,
            AlgorithmId::Median => Self::Median,
            AlgorithmId::Std => Self::Std,
            AlgorithmId::Var => Self::Var,
            AlgorithmId::Grayscale => Self::Grayscale,
            AlgorithmId::Bitonal => Self::Bitonal,
            AlgorithmId::Cast => Self::Cast,
            AlgorithmId::Ceil => Self::Ceil,
            AlgorithmId::Floor => Self::Floor,
            AlgorithmId::Terrarium => Self::Terrarium,
            AlgorithmId::TerrainRgb => {
                Self::TerrainRgb { interval: number("interval", 0.1), baseval: number("baseval", -10000.0) }
            }
            AlgorithmId::Hillshade => Self::Hillshade {
                azimuth: number("azimuth", 45.0),
                altitude: number("angle_altitude", 45.0),
                buffer: number("buffer", 3.0) as usize,
                z: number("z_exaggeration", 1.0),
            },
            AlgorithmId::MultidirectionalHillshade => Self::MultidirectionalHillshade {
                altitude: number("altitude", 30.0).clamp(0.0, 90.0),
                buffer: number("buffer", 3.0) as usize,
                z: number("z_exaggeration", 1.0),
            },
            AlgorithmId::ShadedRelief => Self::ShadedRelief {
                azimuth: number("azimuth", 45.0),
                altitude: number("angle_altitude", 45.0).clamp(-90.0, 90.0),
                buffer: number("buffer", 3.0) as usize,
                z: number("z_exaggeration", 1.0),
                blend_intensity: number("blend_intensity", 0.6).clamp(0.0, 1.0),
                multidirectional: lax_bool(params, "multidirectional").unwrap_or(false),
                minz: number("minz", 0.0),
                maxz: number("maxz", 4000.0),
                cast_shadows: lax_bool(params, "cast_shadows").unwrap_or(false),
                ambient_svf: number("ambient_svf", 0.0).clamp(0.0, 1.0),
                shadow_radius: (number("shadow_radius", 32.0) as usize).clamp(8, 64),
                penumbra_deg: number("penumbra_deg", 0.53).clamp(0.0, 10.0),
            },
            AlgorithmId::Slope => Self::Slope {
                buffer: number("buffer", 3.0) as usize,
                z: number("z_exaggeration", 1.0),
            },
            AlgorithmId::Aspect => Self::Aspect {
                buffer: number("buffer", 3.0) as usize,
                z: number("z_exaggeration", 1.0),
            },
            AlgorithmId::Curvature => {
                let kind_str = lax_string(params, "kind").unwrap_or("mean");
                let kind = CurvatureKind::from_str_opt(kind_str)
                    .ok_or_else(|| format!("unknown curvature kind '{kind_str}'"))?;
                Self::Curvature {
                    kind,
                    buffer: number("buffer", 3.0) as usize,
                    z: number("z_exaggeration", 1.0),
                }
            }
            AlgorithmId::Tri => Self::Tri,
            AlgorithmId::Roughness => Self::Roughness,
            AlgorithmId::Tpi => Self::Tpi {
                radius: (number("radius", 1.0) as usize).clamp(1, 32),
            },
            AlgorithmId::Svf => Self::Svf {
                radius: (number("radius", 32.0) as usize).clamp(8, 64),
                directions: (number("directions", 8.0) as usize).clamp(4, 32),
                z: number("z_exaggeration", 1.0),
            },
            AlgorithmId::Openness => {
                let kind_str = lax_string(params, "kind").unwrap_or("positive");
                let kind = OpennessKind::from_str_opt(kind_str)
                    .ok_or_else(|| format!("unknown openness kind '{kind_str}'"))?;
                Self::Openness {
                    kind,
                    radius: (number("radius", 32.0) as usize).clamp(8, 64),
                    directions: (number("directions", 8.0) as usize).clamp(4, 32),
                    z: number("z_exaggeration", 1.0),
                }
            }
            AlgorithmId::Shadows => Self::Shadows {
                azimuth: number("azimuth", 315.0),
                altitude: lax_number(params, "altitude")
                    .or_else(|| lax_number(params, "angle_altitude"))
                    .unwrap_or(25.0)
                    .clamp(0.0, 90.0),
                radius: (number("radius", 32.0) as usize).clamp(8, 64),
                z: number("z_exaggeration", 1.0),
                penumbra_deg: number("penumbra_deg", 0.53).clamp(0.0, 10.0),
            },
            AlgorithmId::Contours => Self::Contours {
                increment: number("increment", 35.0),
                thickness: number("thickness", 1.0),
                minz: number("minz", -12000.0),
                maxz: number("maxz", 8000.0),
            },
            AlgorithmId::LuptonRgb => {
                let q = lax_number(params, "q")
                    .or_else(|| lax_number(params, "Q"))
                    .unwrap_or(8.0) as f32;
                let stretch = number("stretch", 0.5) as f32;
                let minimum = lax_float3(params, "minimum")
                    .or_else(|| lax_float3(params, "min"))
                    .unwrap_or([0.0; 3]);
                Self::LuptonRgb { q, stretch, minimum }
            }
            AlgorithmId::Pansharpen => {
                let method_str = lax_string(params, "method").unwrap_or("brovey");
                let method = PansharpenMethod::from_str_opt(method_str)
                    .ok_or_else(|| format!("unknown pansharpen method '{method_str}'"))?;
                let weights = lax_float_list(params, "weights");
                let hpm_ratio = if let Some(r) = lax_number(params, "ratio") {
                    Some(r as f32)
                } else if let Some(s) = lax_number(params, "sigma") {
                    let box_r = (1.732_050_8 * (s as f32) - 0.5).round().clamp(1.0, 16.0);
                    Some((box_r * 2.0).clamp(1.0, 32.0))
                } else {
                    None
                };
                Self::Pansharpen { method, weights, hpm_ratio }
            }
            AlgorithmId::NormalizedIndex => return Ok(None),
            AlgorithmId::Lee | AlgorithmId::GammaMap | AlgorithmId::RefinedLee => {
                let window = number("window", 7.0).clamp(3.0, 15.0) as u8;
                let looks = number("looks", 1.0).max(0.25) as f32;
                let to_db = lax_bool(params, "to_db").unwrap_or(false);
                Self::Speckle(
                    def.id
                        .to_speckle_algorithm(window, looks, to_db)
                        .expect("speckle AlgorithmId"),
                )
            }
            AlgorithmId::Isobands | AlgorithmId::Polygonize => {
                return Err(format!(
                    "algorithm '{}' is only supported on vector outputs (.mvt, .pbf, .geojson, or /contours)",
                    def.name
                ));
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
            Self::Hillshade { .. }
                | Self::MultidirectionalHillshade { .. }
                | Self::ShadedRelief { .. }
                | Self::Slope { .. }
                | Self::Aspect { .. }
                | Self::Curvature { .. }
                | Self::Tri
                | Self::Roughness
                | Self::Tpi { .. }
                | Self::Svf { .. }
                | Self::Openness { .. }
                | Self::Shadows { .. }
                | Self::Speckle(_)
                | Self::Pansharpen { method: PansharpenMethod::Hpm, .. }
        )
    }

    /// Whether the algorithm operates in physical ground metres rather than raw CRS units.
    pub fn uses_ground_meters(&self) -> bool {
        match self {
            Self::Curvature { .. }
            | Self::Svf { .. }
            | Self::Openness { .. }
            | Self::Shadows { .. } => true,
            Self::ShadedRelief { cast_shadows, ambient_svf, .. } => *cast_shadows || *ambient_svf > 0.0,
            _ => false,
        }
    }

    /// Whether the values are float32, as rio-tiler's statistics then count them.
    pub fn float32(&self) -> bool {
        matches!(
            self,
            Self::Slope { .. }
                | Self::Aspect { .. }
                | Self::Curvature { .. }
                | Self::Tri
                | Self::Roughness
                | Self::Tpi { .. }
                | Self::Svf { .. }
                | Self::Openness { .. }
                | Self::Shadows { .. }
                | Self::Speckle(_)
        )
    }
}
