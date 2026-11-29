//! Single authoritative registry of supported TiTiler / cogzilla raster algorithms.
//!
//! Every downstream site — `/algorithms` and `/algorithms/{id}` metadata, query validation,
//! pydantic-compatible `algorithm_params` validation, output dtype inference (`array_type`),
//! DEM margin / output band count queries, `http.rs` `BandRequest` dispatch, and `pgstac.rs`
//! `BandAlgorithm` dispatch — derives its behaviour from [`ALGORITHMS`] and [`AlgorithmId`].

use cogzilla_kernel::{ColormapName, CurvatureKind, DemAlgorithm, OpennessKind};
use cogzilla_raster::SampleType;
use serde_json::{Map, Value, json};

use crate::error::TilerError as EngineError;

/// Canonical identifier for every supported raster algorithm.
///
/// Exhaustive matches on `AlgorithmId` ensure adding a new entry to [`ALGORITHMS`]
/// cannot silently be dropped by either the COG/STAC or pgSTAC route stacks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AlgorithmId {
    Hillshade,
    MultidirectionalHillshade,
    ShadedRelief,
    Slope,
    Aspect,
    Curvature,
    Tri,
    Roughness,
    Tpi,
    Svf,
    Openness,
    Shadows,
    Terrarium,
    TerrainRgb,
    NormalizedIndex,
    Cast,
    Ceil,
    Floor,
    Min,
    Max,
    Median,
    Mean,
    Std,
    Var,
    Sum,
    Grayscale,
    Bitonal,
    Contours,
    Isobands,
    Polygonize,
    Lee,
    GammaMap,
    RefinedLee,
    LuptonRgb,
    Pansharpen,
}

impl AlgorithmId {
    /// Convert a speckle [`AlgorithmId`] (`Lee`, `GammaMap`, `RefinedLee`) into [`cogzilla_raster::SpeckleAlgorithm`].
    #[inline]
    pub const fn to_speckle_algorithm(
        self,
        window: u8,
        looks: f32,
        to_db: bool,
    ) -> Option<cogzilla_raster::SpeckleAlgorithm> {
        match self {
            Self::Lee => Some(cogzilla_raster::SpeckleAlgorithm::Lee { window, looks, to_db }),
            Self::GammaMap => {
                Some(cogzilla_raster::SpeckleAlgorithm::GammaMap { window, looks, to_db })
            }
            Self::RefinedLee => {
                Some(cogzilla_raster::SpeckleAlgorithm::RefinedLee { window, looks, to_db })
            }
            _ => None,
        }
    }
}

/// Dispatch family for an algorithm: neighbourhood/terrain DEM kernel, spatial windowed
/// filter (e.g. SAR speckle), per-pixel band math, or vector extraction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlgorithmKind {
    Dem,
    Windowed,
    BandMath,
    Vector,
}

/// How an algorithm parameter is typed for pydantic-lax validation and `/algorithms/{id}` JSON schema.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParamKind {
    /// Strict integer in both validation and JSON schema (`"type": "integer"`).
    Int,
    /// Strict odd integer in `[min, max]` (`"type": "integer"` in JSON schema).
    OddInt,
    /// Boolean flag (`"type": "boolean"` in JSON schema).
    Bool,
    /// Floating-point number in both validation and JSON schema (`"type": "number"`).
    Float,
    /// Accepts fractional numbers in validation (wider than TiTiler), advertised as `"integer"` in JSON schema.
    FloatSchemaInt,
    /// Optional floating-point number (`number | null`).
    OptionalFloat,
    /// Discrete string enum in both validation (`literal_error`) and JSON schema (`"type": "string", "enum": [...]`).
    Enum(&'static [&'static str]),
    /// Single float or 3-element float array (`minimum` in Lupton RGB).
    FloatOrFloat3,
    /// Case-insensitive string matching one of `choices`.
    StringEnum(&'static [&'static str]),
    /// Optional list of numbers (`number[] | null`).
    FloatList,
}

/// Default value advertised in `/algorithms/{id}` JSON schema.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ParamDefault {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(&'static str),
    Null,
}

/// Schema + validation metadata for a single `algorithm_params` field.
#[derive(Clone, Copy, Debug)]
pub struct ParamDef {
    pub name: &'static str,
    pub title: &'static str,
    pub description: Option<&'static str>,
    pub kind: ParamKind,
    pub default: ParamDefault,
    pub min: f64,
    pub max: f64,
}

/// Output sample-type rule for an algorithm, shared between `/algorithms/{id}` and `array_type`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputDtype {
    /// Always outputs this fixed sample type (`uint8`, `float32`, `float64`).
    Fixed(SampleType),
    /// Preserves the input bands' sample type (`min`, `max`, `grayscale`).
    SameAsInput,
    /// Widens integer types to 64-bit (`sum`), preserving floats.
    SumWiden,
    /// Keeps `float32`, promotes everything else to `float64` (`median`).
    MedianWiden,
    /// Determined by `algorithm_params.dtype` (`cast`, default `uint8`).
    CastParam,
    /// Cogzilla-native `aspect`: advertises `"float32"` in schema, leaves array retyping untouched.
    AspectNative,
}

impl OutputDtype {
    /// JSON schema `outputs.dtype` string, or `None` for JSON `null`.
    pub const fn schema_name(self) -> Option<&'static str> {
        match self {
            Self::Fixed(SampleType::Uint8) | Self::CastParam => Some("uint8"),
            Self::Fixed(SampleType::Float32) | Self::AspectNative => Some("float32"),
            Self::Fixed(SampleType::Float64) | Self::MedianWiden => Some("float64"),
            Self::Fixed(_) | Self::SameAsInput | Self::SumWiden => None,
        }
    }

    /// Resolve the concrete output [`SampleType`] for raw array responses (`npy`/`tif`).
    pub const fn resolve(self, cast: Option<SampleType>, read: SampleType) -> Option<SampleType> {
        use SampleType as T;
        match self {
            Self::CastParam => cast,
            Self::Fixed(t) => Some(t),
            Self::SameAsInput => Some(read),
            Self::SumWiden => Some(match read {
                T::Bool | T::Uint1 | T::Uint4 | T::Uint8 | T::Uint12 | T::Uint16 | T::Uint32 | T::Uint64 => T::Uint64,
                T::Int8 | T::Int16 | T::Int32 | T::Int64 => T::Int64,
                T::Float16 | T::CInt16 | T::CFloat32 => T::Float32,
                T::CInt32 | T::CFloat64 => T::Float64,
                T::Float32 | T::Float64 => read,
            }),
            Self::MedianWiden => Some(if matches!(read, T::Float32) { T::Float32 } else { T::Float64 }),
            Self::AspectNative => None,
        }
    }

    /// Whether raw/GeoTIFF outputs emit 8-bit unsigned integers instead of floating-point arrays.
    pub const fn is_uint8(self) -> bool {
        matches!(self, Self::Fixed(SampleType::Uint8))
    }
}

impl AlgorithmDef {
    /// True for algorithms that directly emit 3-band colorized RGB/RGBA bytes (`shaded_relief`,
    /// `contours`, `terrarium`, `terrainrgb`), bypassing post-render `shown_array` re-rescaling.
    pub const fn emits_color_bytes(&self) -> bool {
        matches!(self.out_bands, Some(3))
            && matches!(self.out_dtype, OutputDtype::Fixed(SampleType::Uint8))
    }

    /// True for visual cartographic RGB composites whose outputs are not quantitative inputs
    /// for `/statistics` (`shaded_relief`).
    pub const fn is_visual_only(&self) -> bool {
        matches!(self.id, AlgorithmId::ShadedRelief)
    }
}

/// Complete definition of one supported algorithm.
#[derive(Clone, Copy, Debug)]
pub struct AlgorithmDef {
    pub id: AlgorithmId,
    /// Canonical id advertised in `/algorithms` and `/algorithms/{id}`.
    pub name: &'static str,
    /// Additional accepted query-string aliases (matched case-insensitively).
    pub aliases: &'static [&'static str],
    /// Human-readable title in `/algorithms/{id}`.
    pub title: &'static str,
    /// Pydantic model name used in validation errors (when this algorithm has parameters).
    pub pydantic_name: Option<&'static str>,
    pub description: &'static str,
    pub input_bands: Option<u8>,
    /// Fixed output band count (`None` when it preserves the input band count).
    pub out_bands: Option<u8>,
    pub out_dtype: OutputDtype,
    pub out_min: Option<f64>,
    pub out_max: Option<f64>,
    /// Default edge-buffer crop subtracted from `?buffer=` on DEM stencil algorithms (`Some(3.0)`
    /// for `hillshade`/`slope`/`aspect`, `None` for non-stencil algorithms).
    pub dem_margin: Option<f32>,
    pub kind: AlgorithmKind,
    pub params: &'static [ParamDef],
}

impl AlgorithmDef {
    /// Whether `query` matches this algorithm's canonical name or any of its aliases (ASCII case-insensitive).
    pub fn matches_name(&self, query: &str) -> bool {
        self.name.eq_ignore_ascii_case(query)
            || self.aliases.iter().any(|alias| alias.eq_ignore_ascii_case(query))
    }

    /// Build the TiTiler 2.4 `GET /algorithms/{algorithmId}` JSON payload from this definition.
    pub fn to_metadata_json(&self) -> Value {
        let mut parameters = Map::new();
        for p in self.params {
            let mut obj = Map::new();
            match p.kind {
                ParamKind::OptionalFloat => {
                    obj.insert(
                        "anyOf".into(),
                        json!([
                            { "maximum": p.max, "minimum": p.min, "type": "number" },
                            { "type": "null" }
                        ]),
                    );
                    obj.insert("default".into(), default_to_json(p.default));
                    obj.insert("title".into(), Value::String(p.title.into()));
                }
                ParamKind::Int | ParamKind::OddInt | ParamKind::FloatSchemaInt => {
                    obj.insert("default".into(), default_to_json(p.default));
                    if let Some(desc) = p.description {
                        obj.insert("description".into(), Value::String(desc.into()));
                    }
                    obj.insert("maximum".into(), json!(p.max as i64));
                    obj.insert("minimum".into(), json!(p.min as i64));
                    obj.insert("title".into(), Value::String(p.title.into()));
                    obj.insert("type".into(), Value::String("integer".into()));
                }
                ParamKind::Bool => {
                    obj.insert("default".into(), default_to_json(p.default));
                    if let Some(desc) = p.description {
                        obj.insert("description".into(), Value::String(desc.into()));
                    }
                    obj.insert("title".into(), Value::String(p.title.into()));
                    obj.insert("type".into(), Value::String("boolean".into()));
                }
                ParamKind::Float | ParamKind::FloatOrFloat3 => {
                    obj.insert("default".into(), default_to_json(p.default));
                    if let Some(desc) = p.description {
                        obj.insert("description".into(), Value::String(desc.into()));
                    }
                    obj.insert("maximum".into(), json!(p.max));
                    obj.insert("minimum".into(), json!(p.min));
                    obj.insert("title".into(), Value::String(p.title.into()));
                    obj.insert("type".into(), Value::String("number".into()));
                }
                ParamKind::Enum(variants) => {
                    obj.insert("default".into(), default_to_json(p.default));
                    if let Some(desc) = p.description {
                        obj.insert("description".into(), Value::String(desc.into()));
                    }
                    obj.insert("enum".into(), json!(variants));
                    obj.insert("title".into(), Value::String(p.title.into()));
                    obj.insert("type".into(), Value::String("string".into()));
                }
                ParamKind::StringEnum(choices) => {
                    obj.insert("default".into(), default_to_json(p.default));
                    if let Some(desc) = p.description {
                        obj.insert("description".into(), Value::String(desc.into()));
                    }
                    obj.insert("enum".into(), json!(choices));
                    obj.insert("title".into(), Value::String(p.title.into()));
                    obj.insert("type".into(), Value::String("string".into()));
                }
                ParamKind::FloatList => {
                    obj.insert("default".into(), default_to_json(p.default));
                    if let Some(desc) = p.description {
                        obj.insert("description".into(), Value::String(desc.into()));
                    }
                    obj.insert("items".into(), json!({"type": "number", "minimum": p.min, "maximum": p.max}));
                    obj.insert("title".into(), Value::String(p.title.into()));
                    obj.insert("type".into(), Value::String("array".into()));
                }
            }
            parameters.insert(p.name.into(), Value::Object(obj));
        }

        let min_json = self.out_min.map(|v| json!([v])).unwrap_or(Value::Null);
        let max_json = self.out_max.map(|v| json!([v])).unwrap_or(Value::Null);

        json!({
            "title": self.title,
            "description": self.description,
            "inputs": { "nbands": self.input_bands },
            "outputs": {
                "nbands": self.out_bands,
                "dtype": self.out_dtype.schema_name(),
                "min": min_json,
                "max": max_json,
            },
            "parameters": Value::Object(parameters),
        })
    }
}

fn default_to_json(d: ParamDefault) -> Value {
    match d {
        ParamDefault::Int(i) => json!(i),
        ParamDefault::Float(f) => json!(f),
        ParamDefault::Bool(b) => json!(b),
        ParamDefault::Str(s) => Value::String(s.into()),
        ParamDefault::Null => Value::Null,
    }
}

const SPECKLE_PARAMS: &[ParamDef] = &[
    ParamDef {
        name: "window",
        title: "Window Size",
        description: Some("Odd local window width in pixels (3..=15)."),
        kind: ParamKind::OddInt,
        default: ParamDefault::Int(7),
        min: 3.0,
        max: 15.0,
    },
    ParamDef {
        name: "looks",
        title: "Number of Looks",
        description: Some("Equivalent number of looks (ENL) >= 0.25."),
        kind: ParamKind::Float,
        default: ParamDefault::Float(1.0),
        min: 0.25,
        max: 256.0,
    },
    ParamDef {
        name: "to_db",
        title: "Convert to dB",
        description: Some("Apply 10*log10 decibel conversion after filtering in linear power."),
        kind: ParamKind::Bool,
        default: ParamDefault::Bool(false),
        min: 0.0,
        max: 1.0,
    },
];

const HILLSHADE_PARAMS: &[ParamDef] = &[
    ParamDef {
        name: "azimuth",
        title: "Azimuth",
        description: None,
        kind: ParamKind::Int,
        default: ParamDefault::Int(45),
        min: 0.0,
        max: 360.0,
    },
    ParamDef {
        name: "angle_altitude",
        title: "Angle Altitude",
        description: None,
        kind: ParamKind::Float,
        default: ParamDefault::Float(45.0),
        min: -90.0,
        max: 90.0,
    },
    ParamDef {
        name: "buffer",
        title: "Buffer",
        description: None,
        kind: ParamKind::Int,
        default: ParamDefault::Int(3),
        min: 0.0,
        max: 99.0,
    },
    ParamDef {
        name: "z_exaggeration",
        title: "Z Exaggeration",
        description: None,
        kind: ParamKind::Float,
        default: ParamDefault::Float(1.0),
        min: 1e-6,
        max: 1_000_000.0,
    },
];

const MULTIDIRECTIONAL_HILLSHADE_PARAMS: &[ParamDef] = &[
    ParamDef {
        name: "altitude",
        title: "Altitude",
        description: Some("Solar elevation angle in degrees [0, 90]."),
        kind: ParamKind::Float,
        default: ParamDefault::Float(30.0),
        min: 0.0,
        max: 90.0,
    },
    ParamDef {
        name: "buffer",
        title: "Buffer",
        description: None,
        kind: ParamKind::Int,
        default: ParamDefault::Int(3),
        min: 0.0,
        max: 99.0,
    },
    ParamDef {
        name: "z_exaggeration",
        title: "Z Exaggeration",
        description: None,
        kind: ParamKind::Float,
        default: ParamDefault::Float(1.0),
        min: 1e-6,
        max: 1_000_000.0,
    },
];

const SHADED_RELIEF_PARAMS: &[ParamDef] = &[
    ParamDef {
        name: "azimuth",
        title: "Azimuth",
        description: None,
        kind: ParamKind::Int,
        default: ParamDefault::Int(45),
        min: 0.0,
        max: 360.0,
    },
    ParamDef {
        name: "angle_altitude",
        title: "Angle Altitude",
        description: None,
        kind: ParamKind::Float,
        default: ParamDefault::Float(45.0),
        min: -90.0,
        max: 90.0,
    },
    ParamDef {
        name: "z_exaggeration",
        title: "Z Exaggeration",
        description: None,
        kind: ParamKind::Float,
        default: ParamDefault::Float(1.0),
        min: 1e-6,
        max: 1_000_000.0,
    },
    ParamDef {
        name: "blend_intensity",
        title: "Blend Intensity",
        description: Some("Hillshade lightness modulation strength in [0, 1]."),
        kind: ParamKind::Float,
        default: ParamDefault::Float(0.6),
        min: 0.0,
        max: 1.0,
    },
    ParamDef {
        name: "multidirectional",
        title: "Multidirectional",
        description: Some("Use 4-azimuth aspect-weighted hillshading instead of single azimuth."),
        kind: ParamKind::Bool,
        default: ParamDefault::Bool(false),
        min: 0.0,
        max: 1.0,
    },
    ParamDef {
        name: "minz",
        title: "Min Elevation",
        description: Some("Fallback lower elevation bound when ?rescale= is not set."),
        kind: ParamKind::Float,
        default: ParamDefault::Float(0.0),
        min: -12000.0,
        max: 10000.0,
    },
    ParamDef {
        name: "maxz",
        title: "Max Elevation",
        description: Some("Fallback upper elevation bound when ?rescale= is not set."),
        kind: ParamKind::Float,
        default: ParamDefault::Float(4000.0),
        min: -12000.0,
        max: 10000.0,
    },
    ParamDef {
        name: "buffer",
        title: "Buffer",
        description: None,
        kind: ParamKind::Int,
        default: ParamDefault::Int(3),
        min: 0.0,
        max: 99.0,
    },
    ParamDef {
        name: "cast_shadows",
        title: "Cast Shadows",
        description: Some("Enable ray-marched solar cast shadows and self-shadowing."),
        kind: ParamKind::Bool,
        default: ParamDefault::Bool(false),
        min: 0.0,
        max: 1.0,
    },
    ParamDef {
        name: "ambient_svf",
        title: "Ambient SVF",
        description: Some("Sky-View Factor ambient occlusion strength in [0, 1]."),
        kind: ParamKind::Float,
        default: ParamDefault::Float(0.0),
        min: 0.0,
        max: 1.0,
    },
    ParamDef {
        name: "shadow_radius",
        title: "Shadow Radius",
        description: Some("Horizon ray-march radius in output pixels (8..=64) when shadows or ambient SVF are enabled."),
        kind: ParamKind::Int,
        default: ParamDefault::Int(32),
        min: 8.0,
        max: 64.0,
    },
    ParamDef {
        name: "penumbra_deg",
        title: "Solar Penumbra (deg)",
        description: Some("Solar angular diameter in degrees for soft shadow penumbra (0 = hard, 0.53 = solar disk)."),
        kind: ParamKind::Float,
        default: ParamDefault::Float(0.53),
        min: 0.0,
        max: 10.0,
    },
];

const SLOPE_PARAMS: &[ParamDef] = &[
    ParamDef {
        name: "buffer",
        title: "Buffer",
        description: Some("Buffer size for edge effects"),
        kind: ParamKind::Int,
        default: ParamDefault::Int(3),
        min: 0.0,
        max: 99.0,
    },
    ParamDef {
        name: "z_exaggeration",
        title: "Z Exaggeration",
        description: None,
        kind: ParamKind::Float,
        default: ParamDefault::Float(1.0),
        min: 1e-6,
        max: 1_000_000.0,
    },
];

const ASPECT_PARAMS: &[ParamDef] = &[
    ParamDef {
        name: "buffer",
        title: "Buffer",
        description: Some("Buffer size for edge effects"),
        kind: ParamKind::Int,
        default: ParamDefault::Int(3),
        min: 0.0,
        max: 99.0,
    },
    ParamDef {
        name: "z_exaggeration",
        title: "Z Exaggeration",
        description: None,
        kind: ParamKind::Float,
        default: ParamDefault::Float(1.0),
        min: 1e-6,
        max: 1_000_000.0,
    },
];

const CURVATURE_KINDS: &[&str] = &["mean", "profile", "planform", "tangential", "gaussian"];

const CURVATURE_PARAMS: &[ParamDef] = &[
    ParamDef {
        name: "buffer",
        title: "Buffer",
        description: Some("Buffer size for edge effects"),
        kind: ParamKind::Int,
        default: ParamDefault::Int(3),
        min: 0.0,
        max: 99.0,
    },
    ParamDef {
        name: "kind",
        title: "Kind",
        description: Some("Curvature measure: mean, profile, planform, tangential, or gaussian"),
        kind: ParamKind::Enum(CURVATURE_KINDS),
        default: ParamDefault::Str("mean"),
        min: 0.0,
        max: 0.0,
    },
    ParamDef {
        name: "z_exaggeration",
        title: "Z Exaggeration",
        description: None,
        kind: ParamKind::Float,
        default: ParamDefault::Float(1.0),
        min: 1e-6,
        max: 1_000_000.0,
    },
];

const NORMALIZE_DEM_PARAMS: &[ParamDef] = &[ParamDef {
    name: "normalize",
    title: "Normalize by Pixel Size",
    description: Some("Divide output by ground pixel spacing (dx) for zoom-invariant dimensionless relief"),
    kind: ParamKind::Bool,
    default: ParamDefault::Bool(false),
    min: 0.0,
    max: 1.0,
}];

const TPI_PARAMS: &[ParamDef] = &[
    ParamDef {
        name: "radius",
        title: "Radius",
        description: Some("Window radius in pixels (1 = 3x3 GDAL TPI; 2..=32 = multi-scale TPI)"),
        kind: ParamKind::Int,
        default: ParamDefault::Int(1),
        min: 1.0,
        max: 32.0,
    },
    ParamDef {
        name: "radius_m",
        title: "Radius (metres)",
        description: Some("World-space window radius in metres (overrides pixel radius via round(radius_m / dx).clamp(1, 32))"),
        kind: ParamKind::OptionalFloat,
        default: ParamDefault::Null,
        min: 1.0,
        max: 100_000.0,
    },
    ParamDef {
        name: "normalize",
        title: "Normalize by Window Radius",
        description: Some("Divide TPI by effective window radius in metres (radius * dx) for zoom-invariant prominence"),
        kind: ParamKind::Bool,
        default: ParamDefault::Bool(false),
        min: 0.0,
        max: 1.0,
    },
];

const SVF_PARAMS: &[ParamDef] = &[
    ParamDef {
        name: "radius",
        title: "Radius",
        description: Some("Horizon search radius in output pixels (8..=64)"),
        kind: ParamKind::Int,
        default: ParamDefault::Int(32),
        min: 8.0,
        max: 64.0,
    },
    ParamDef {
        name: "directions",
        title: "Directions",
        description: Some("Number of evenly spaced horizon azimuths (4..=32)"),
        kind: ParamKind::Int,
        default: ParamDefault::Int(8),
        min: 4.0,
        max: 32.0,
    },
    ParamDef {
        name: "z_exaggeration",
        title: "Z Exaggeration",
        description: None,
        kind: ParamKind::Float,
        default: ParamDefault::Float(1.0),
        min: 1e-6,
        max: 1_000_000.0,
    },
];

const OPENNESS_KINDS: &[&str] = &["positive", "negative"];

const OPENNESS_PARAMS: &[ParamDef] = &[
    ParamDef {
        name: "kind",
        title: "Kind",
        description: Some("Topographic openness variant: positive (zenith) or negative (nadir)"),
        kind: ParamKind::Enum(OPENNESS_KINDS),
        default: ParamDefault::Str("positive"),
        min: 0.0,
        max: 0.0,
    },
    ParamDef {
        name: "radius",
        title: "Radius",
        description: Some("Horizon search radius in output pixels (8..=64)"),
        kind: ParamKind::Int,
        default: ParamDefault::Int(32),
        min: 8.0,
        max: 64.0,
    },
    ParamDef {
        name: "directions",
        title: "Directions",
        description: Some("Number of evenly spaced horizon azimuths (4..=32)"),
        kind: ParamKind::Int,
        default: ParamDefault::Int(8),
        min: 4.0,
        max: 32.0,
    },
    ParamDef {
        name: "z_exaggeration",
        title: "Z Exaggeration",
        description: None,
        kind: ParamKind::Float,
        default: ParamDefault::Float(1.0),
        min: 1e-6,
        max: 1_000_000.0,
    },
];

const SHADOWS_PARAMS: &[ParamDef] = &[
    ParamDef {
        name: "azimuth",
        title: "Solar Azimuth (deg)",
        description: Some("Compass solar azimuth in degrees clockwise from North (0=N, 90=E, 180=S, 270=W, 315=NW)"),
        kind: ParamKind::Float,
        default: ParamDefault::Float(315.0),
        min: 0.0,
        max: 360.0,
    },
    ParamDef {
        name: "altitude",
        title: "Solar Altitude (deg)",
        description: Some("Solar elevation angle above horizon in degrees [0, 90]"),
        kind: ParamKind::Float,
        default: ParamDefault::Float(25.0),
        min: 0.0,
        max: 90.0,
    },
    ParamDef {
        name: "radius",
        title: "Radius",
        description: Some("Ray-march search radius in output pixels (8..=64)"),
        kind: ParamKind::Int,
        default: ParamDefault::Int(32),
        min: 8.0,
        max: 64.0,
    },
    ParamDef {
        name: "z_exaggeration",
        title: "Z Exaggeration",
        description: None,
        kind: ParamKind::Float,
        default: ParamDefault::Float(1.0),
        min: 1e-6,
        max: 1_000_000.0,
    },
    ParamDef {
        name: "penumbra_deg",
        title: "Solar Penumbra (deg)",
        description: Some("Solar angular diameter in degrees for soft penumbra (0 = crisp edge, 0.53 = solar disk)"),
        kind: ParamKind::Float,
        default: ParamDefault::Float(0.53),
        min: 0.0,
        max: 10.0,
    },
];

const TERRARIUM_PARAMS: &[ParamDef] = &[ParamDef {
    name: "nodata_height",
    title: "Nodata Height",
    description: None,
    kind: ParamKind::OptionalFloat,
    default: ParamDefault::Null,
    min: -99_999.0,
    max: 99_999.0,
}];

const TERRAINRGB_PARAMS: &[ParamDef] = &[
    ParamDef {
        name: "interval",
        title: "Interval",
        description: None,
        kind: ParamKind::Float,
        default: ParamDefault::Float(0.1),
        min: 0.0,
        max: 1.0,
    },
    ParamDef {
        name: "baseval",
        title: "Baseval",
        description: None,
        kind: ParamKind::Float,
        default: ParamDefault::Float(-10_000.0),
        min: -99_999.0,
        max: 99_999.0,
    },
    ParamDef {
        name: "nodata_height",
        title: "Nodata Height",
        description: None,
        kind: ParamKind::OptionalFloat,
        default: ParamDefault::Null,
        min: -99_999.0,
        max: 99_999.0,
    },
];

const CONTOURS_PARAMS: &[ParamDef] = &[
    ParamDef {
        name: "increment",
        title: "Increment",
        description: None,
        // TiTiler's is a whole number; a fraction is accepted here for data whose values lie
        // between whole numbers (reflectance, say).
        kind: ParamKind::FloatSchemaInt,
        default: ParamDefault::Int(35),
        min: 0.0,
        max: 999.0,
    },
    ParamDef {
        name: "thickness",
        title: "Thickness",
        description: None,
        kind: ParamKind::Int,
        default: ParamDefault::Int(1),
        min: 0.0,
        max: 10.0,
    },
    ParamDef {
        name: "minz",
        title: "Minz",
        description: None,
        kind: ParamKind::Int,
        default: ParamDefault::Int(-12_000),
        min: -99_999.0,
        max: 99_999.0,
    },
    ParamDef {
        name: "maxz",
        title: "Maxz",
        description: None,
        kind: ParamKind::Int,
        default: ParamDefault::Int(8_000),
        min: -99_999.0,
        max: 99_999.0,
    },
];

const LUPTON_PARAMS: &[ParamDef] = &[
    ParamDef {
        name: "q",
        title: "Q",
        description: Some("Non-linearity softening parameter"),
        kind: ParamKind::Float,
        default: ParamDefault::Float(8.0),
        min: 0.01,
        max: 1_000.0,
    },
    ParamDef {
        name: "stretch",
        title: "Stretch",
        description: Some("Linear normalization scale"),
        kind: ParamKind::Float,
        default: ParamDefault::Float(0.5),
        min: 1e-4,
        max: 1e6,
    },
    ParamDef {
        name: "minimum",
        title: "Minimum",
        description: Some("Per-channel or scalar black-level pedestal"),
        kind: ParamKind::FloatOrFloat3,
        default: ParamDefault::Float(0.0),
        min: -1e6,
        max: 1e6,
    },
];

const PANSHARPEN_PARAMS: &[ParamDef] = &[
    ParamDef {
        name: "method",
        title: "Method",
        description: Some("Pansharpening intensity-injection method"),
        kind: ParamKind::StringEnum(&["brovey", "ihs", "weighted", "vey", "hpm"]),
        default: ParamDefault::Str("brovey"),
        min: 0.0,
        max: 0.0,
    },
    ParamDef {
        name: "weights",
        title: "Weights",
        description: Some("Optional per-MS-band pseudo-pan weights [w_r, w_g, w_b[, w_nir]]"),
        kind: ParamKind::FloatList,
        default: ParamDefault::Null,
        min: -10.0,
        max: 10.0,
    },
    ParamDef {
        name: "ratio",
        title: "Ratio",
        description: Some("Optional MS-to-PAN GSD ratio for HPM low-pass filtering (auto-inferred when omitted)"),
        kind: ParamKind::OptionalFloat,
        default: ParamDefault::Null,
        min: 1.0,
        max: 32.0,
    },
    ParamDef {
        name: "sigma",
        title: "Sigma",
        description: Some("Optional Gaussian low-pass sigma in PAN pixels for HPM"),
        kind: ParamKind::OptionalFloat,
        default: ParamDefault::Null,
        min: 0.25,
        max: 16.0,
    },
];

/// The single authoritative table of all supported algorithms.
pub const ALGORITHMS: &[AlgorithmDef] = &[
    AlgorithmDef {
        id: AlgorithmId::Hillshade,
        name: "hillshade",
        aliases: &[],
        title: "Hillshade",
        pydantic_name: Some("HillShade"),
        description: "Create hillshade from DEM dataset.",
        input_bands: Some(1),
        out_bands: Some(1),
        out_dtype: OutputDtype::Fixed(SampleType::Uint8),
        out_min: None,
        out_max: None,
        dem_margin: Some(3.0),
        kind: AlgorithmKind::Dem,
        params: HILLSHADE_PARAMS,
    },
    AlgorithmDef {
        id: AlgorithmId::MultidirectionalHillshade,
        name: "multidirectional_hillshade",
        aliases: &[],
        title: "Multidirectional Hillshade",
        pydantic_name: Some("MultidirectionalHillshade"),
        description: "Create 4-azimuth weighted multidirectional hillshade from DEM dataset.",
        input_bands: Some(1),
        out_bands: Some(1),
        out_dtype: OutputDtype::Fixed(SampleType::Uint8),
        out_min: Some(0.0),
        out_max: Some(255.0),
        dem_margin: Some(3.0),
        kind: AlgorithmKind::Dem,
        params: MULTIDIRECTIONAL_HILLSHADE_PARAMS,
    },
    AlgorithmDef {
        id: AlgorithmId::ShadedRelief,
        name: "shaded_relief",
        aliases: &[],
        title: "Shaded Relief",
        pydantic_name: Some("ShadedRelief"),
        description: "Fuse hypsometric elevation colormap with OKLab hillshade lightness modulation in a single pass.",
        input_bands: Some(1),
        out_bands: Some(3),
        out_dtype: OutputDtype::Fixed(SampleType::Uint8),
        out_min: Some(0.0),
        out_max: Some(255.0),
        dem_margin: Some(3.0),
        kind: AlgorithmKind::Dem,
        params: SHADED_RELIEF_PARAMS,
    },
    AlgorithmDef {
        id: AlgorithmId::Slope,
        name: "slope",
        aliases: &[],
        title: "Slope",
        pydantic_name: Some("Slope"),
        description: "Calculate degrees of slope from DEM dataset.",
        input_bands: Some(1),
        out_bands: Some(1),
        out_dtype: OutputDtype::Fixed(SampleType::Float32),
        out_min: Some(0.0),
        out_max: Some(90.0),
        dem_margin: Some(3.0),
        kind: AlgorithmKind::Dem,
        params: SLOPE_PARAMS,
    },
    AlgorithmDef {
        id: AlgorithmId::Aspect,
        name: "aspect",
        aliases: &[],
        title: "Aspect",
        pydantic_name: Some("Aspect"),
        description: "Calculate compass aspect in degrees (0-360) from DEM dataset.",
        input_bands: Some(1),
        out_bands: Some(1),
        out_dtype: OutputDtype::AspectNative,
        out_min: Some(0.0),
        out_max: Some(360.0),
        dem_margin: Some(3.0),
        kind: AlgorithmKind::Dem,
        params: ASPECT_PARAMS,
    },
    AlgorithmDef {
        id: AlgorithmId::Terrarium,
        name: "terrarium",
        aliases: &[],
        title: "Terrarium",
        pydantic_name: Some("Terrarium"),
        description: "Encode DEM into RGB (Mapzen Terrarium).",
        input_bands: Some(1),
        out_bands: Some(3),
        out_dtype: OutputDtype::Fixed(SampleType::Uint8),
        out_min: None,
        out_max: None,
        dem_margin: None,
        kind: AlgorithmKind::Dem,
        params: TERRARIUM_PARAMS,
    },
    AlgorithmDef {
        id: AlgorithmId::TerrainRgb,
        name: "terrainrgb",
        aliases: &["terrain-rgb", "mapbox"],
        title: "TerrainRGB",
        pydantic_name: Some("TerrainRGB"),
        description: "Encode DEM into RGB (Mapbox Terrain RGB).",
        input_bands: Some(1),
        out_bands: Some(3),
        out_dtype: OutputDtype::Fixed(SampleType::Uint8),
        out_min: None,
        out_max: None,
        dem_margin: None,
        kind: AlgorithmKind::Dem,
        params: TERRAINRGB_PARAMS,
    },
    AlgorithmDef {
        id: AlgorithmId::NormalizedIndex,
        name: "normalizedIndex",
        aliases: &[],
        title: "Normalized Difference Index",
        pydantic_name: None,
        description: "Compute normalized difference index from two bands.",
        input_bands: Some(2),
        out_bands: Some(1),
        out_dtype: OutputDtype::Fixed(SampleType::Float32),
        out_min: Some(-1.0),
        out_max: Some(1.0),
        dem_margin: None,
        kind: AlgorithmKind::BandMath,
        params: &[],
    },
    AlgorithmDef {
        id: AlgorithmId::Cast,
        name: "cast",
        aliases: &[],
        title: "Cast data to Integer",
        pydantic_name: None,
        description: "Cast data to Integer.",
        input_bands: None,
        out_bands: None,
        out_dtype: OutputDtype::CastParam,
        out_min: Some(0.0),
        out_max: Some(255.0),
        dem_margin: None,
        kind: AlgorithmKind::BandMath,
        params: &[],
    },
    AlgorithmDef {
        id: AlgorithmId::Ceil,
        name: "ceil",
        aliases: &[],
        title: "Round data to the smallest integer",
        pydantic_name: None,
        description: "Round data to the smallest integer.",
        input_bands: None,
        out_bands: None,
        out_dtype: OutputDtype::Fixed(SampleType::Uint8),
        out_min: Some(0.0),
        out_max: Some(255.0),
        dem_margin: None,
        kind: AlgorithmKind::BandMath,
        params: &[],
    },
    AlgorithmDef {
        id: AlgorithmId::Floor,
        name: "floor",
        aliases: &[],
        title: "Round data to the largest integer",
        pydantic_name: None,
        description: "Round data to the largest integer.",
        input_bands: None,
        out_bands: None,
        out_dtype: OutputDtype::Fixed(SampleType::Uint8),
        out_min: Some(0.0),
        out_max: Some(255.0),
        dem_margin: None,
        kind: AlgorithmKind::BandMath,
        params: &[],
    },
    AlgorithmDef {
        id: AlgorithmId::Min,
        name: "min",
        aliases: &[],
        title: "Minimum",
        pydantic_name: None,
        description: "Return the Minimum along the `bands` axis.",
        input_bands: None,
        out_bands: Some(1),
        out_dtype: OutputDtype::SameAsInput,
        out_min: None,
        out_max: None,
        dem_margin: None,
        kind: AlgorithmKind::BandMath,
        params: &[],
    },
    AlgorithmDef {
        id: AlgorithmId::Max,
        name: "max",
        aliases: &[],
        title: "Maximum",
        pydantic_name: None,
        description: "Return the Maximum along the `bands` axis.",
        input_bands: None,
        out_bands: Some(1),
        out_dtype: OutputDtype::SameAsInput,
        out_min: None,
        out_max: None,
        dem_margin: None,
        kind: AlgorithmKind::BandMath,
        params: &[],
    },
    AlgorithmDef {
        id: AlgorithmId::Median,
        name: "median",
        aliases: &[],
        title: "Median",
        pydantic_name: None,
        description: "Return the Median along the `bands` axis.",
        input_bands: None,
        out_bands: Some(1),
        out_dtype: OutputDtype::MedianWiden,
        out_min: None,
        out_max: None,
        dem_margin: None,
        kind: AlgorithmKind::BandMath,
        params: &[],
    },
    AlgorithmDef {
        id: AlgorithmId::Mean,
        name: "mean",
        aliases: &[],
        title: "Mean",
        pydantic_name: None,
        description: "Return the Mean along the `bands` axis.",
        input_bands: None,
        out_bands: Some(1),
        out_dtype: OutputDtype::Fixed(SampleType::Float64),
        out_min: None,
        out_max: None,
        dem_margin: None,
        kind: AlgorithmKind::BandMath,
        params: &[],
    },
    AlgorithmDef {
        id: AlgorithmId::Std,
        name: "std",
        aliases: &[],
        title: "Standard deviation",
        pydantic_name: None,
        description: "Return the Standard Deviation along the `bands` axis.",
        input_bands: None,
        out_bands: Some(1),
        out_dtype: OutputDtype::Fixed(SampleType::Float64),
        out_min: None,
        out_max: None,
        dem_margin: None,
        kind: AlgorithmKind::BandMath,
        params: &[],
    },
    AlgorithmDef {
        id: AlgorithmId::Var,
        name: "var",
        aliases: &[],
        title: "Variance",
        pydantic_name: None,
        description: "Return Variance along the `bands` axis.",
        input_bands: None,
        out_bands: Some(1),
        out_dtype: OutputDtype::Fixed(SampleType::Float64),
        out_min: None,
        out_max: None,
        dem_margin: None,
        kind: AlgorithmKind::BandMath,
        params: &[],
    },
    AlgorithmDef {
        id: AlgorithmId::Sum,
        name: "sum",
        aliases: &[],
        title: "Sum",
        pydantic_name: None,
        description: "Return the Sum along the `bands` axis.",
        input_bands: None,
        out_bands: Some(1),
        out_dtype: OutputDtype::SumWiden,
        out_min: None,
        out_max: None,
        dem_margin: None,
        kind: AlgorithmKind::BandMath,
        params: &[],
    },
    AlgorithmDef {
        id: AlgorithmId::Grayscale,
        name: "grayscale",
        aliases: &[],
        title: "Transform a RGB Image to Grayscale",
        pydantic_name: None,
        description: "Transform a RGB Image to Grayscale using the ITU-R 601-2 luma.",
        input_bands: None,
        out_bands: Some(1),
        out_dtype: OutputDtype::SameAsInput,
        out_min: None,
        out_max: None,
        dem_margin: None,
        kind: AlgorithmKind::BandMath,
        params: &[],
    },
    AlgorithmDef {
        id: AlgorithmId::Bitonal,
        name: "bitonal",
        aliases: &[],
        title: "Transform an Image to Bitonal",
        pydantic_name: None,
        description: "All values larger than 127 are set to 255 (white), all other values to 0 (black).",
        input_bands: None,
        out_bands: Some(1),
        out_dtype: OutputDtype::Fixed(SampleType::Uint8),
        out_min: None,
        out_max: None,
        dem_margin: None,
        kind: AlgorithmKind::BandMath,
        params: &[],
    },
    AlgorithmDef {
        id: AlgorithmId::Contours,
        name: "contours",
        aliases: &[],
        title: "Contours",
        pydantic_name: Some("Contours"),
        description: "Create contours from DEM dataset.",
        input_bands: Some(1),
        out_bands: Some(3),
        out_dtype: OutputDtype::Fixed(SampleType::Uint8),
        out_min: None,
        out_max: None,
        dem_margin: None,
        kind: AlgorithmKind::Dem,
        params: CONTOURS_PARAMS,
    },
    AlgorithmDef {
        id: AlgorithmId::Lee,
        name: "lee",
        aliases: &[],
        title: "Lee Speckle Filter",
        pydantic_name: Some("LeeFilter"),
        description: "Edge-preserving O(1)/px Lee MMSE SAR speckle filter in linear power domain.",
        input_bands: None,
        out_bands: None,
        out_dtype: OutputDtype::Fixed(SampleType::Float32),
        out_min: None,
        out_max: None,
        dem_margin: None,
        kind: AlgorithmKind::Windowed,
        params: SPECKLE_PARAMS,
    },
    AlgorithmDef {
        id: AlgorithmId::GammaMap,
        name: "gamma_map",
        aliases: &["gammamap", "gamma-map"],
        title: "Gamma-MAP Speckle Filter",
        pydantic_name: Some("GammaMapFilter"),
        description: "Edge-preserving O(1)/px Gamma-MAP SAR speckle filter in linear power domain.",
        input_bands: None,
        out_bands: None,
        out_dtype: OutputDtype::Fixed(SampleType::Float32),
        out_min: None,
        out_max: None,
        dem_margin: None,
        kind: AlgorithmKind::Windowed,
        params: SPECKLE_PARAMS,
    },
    AlgorithmDef {
        id: AlgorithmId::RefinedLee,
        name: "refined_lee",
        aliases: &["refinedlee", "refined-lee"],
        title: "Refined Lee Speckle Filter",
        pydantic_name: Some("RefinedLeeFilter"),
        description: "8-directional edge-aligned O(1)/px Refined Lee (1981) SAR speckle filter in linear power domain.",
        input_bands: None,
        out_bands: None,
        out_dtype: OutputDtype::Fixed(SampleType::Float32),
        out_min: None,
        out_max: None,
        dem_margin: None,
        kind: AlgorithmKind::Windowed,
        params: SPECKLE_PARAMS,
    },
    AlgorithmDef {
        id: AlgorithmId::Curvature,
        name: "curvature",
        aliases: &[],
        title: "Surface Curvature",
        pydantic_name: Some("Curvature"),
        description: "Calculate differential-geometry surface curvature (mean, profile, planform, tangential, gaussian) in m^-1.",
        input_bands: Some(1),
        out_bands: Some(1),
        out_dtype: OutputDtype::Fixed(SampleType::Float32),
        out_min: Some(-1.0),
        out_max: Some(1.0),
        dem_margin: Some(3.0),
        kind: AlgorithmKind::Dem,
        params: CURVATURE_PARAMS,
    },
    AlgorithmDef {
        id: AlgorithmId::LuptonRgb,
        name: "lupton_rgb",
        aliases: &["lupton", "asinh_rgb", "asinh"],
        title: "Lupton Asinh RGB Stretch",
        pydantic_name: Some("LuptonRGB"),
        description: "Highlight-preserving intensity-coupled asinh RGB stretch (Lupton et al. 2004).",
        input_bands: Some(3),
        out_bands: Some(3),
        out_dtype: OutputDtype::Fixed(SampleType::Uint8),
        out_min: Some(0.0),
        out_max: Some(255.0),
        dem_margin: None,
        kind: AlgorithmKind::BandMath,
        params: LUPTON_PARAMS,
    },
    AlgorithmDef {
        id: AlgorithmId::Tri,
        name: "tri",
        aliases: &[],
        title: "Terrain Ruggedness Index",
        pydantic_name: Some("Tri"),
        description: "Calculate Terrain Ruggedness Index (Riley 1999 / gdaldem TRI) over a 3x3 neighborhood.",
        input_bands: Some(1),
        out_bands: Some(1),
        out_dtype: OutputDtype::Fixed(SampleType::Float32),
        out_min: Some(0.0),
        out_max: None,
        dem_margin: None,
        kind: AlgorithmKind::Dem,
        params: NORMALIZE_DEM_PARAMS,
    },
    AlgorithmDef {
        id: AlgorithmId::Roughness,
        name: "roughness",
        aliases: &[],
        title: "Roughness",
        pydantic_name: Some("Roughness"),
        description: "Calculate terrain roughness (max - min elevation over a 3x3 neighborhood, matching gdaldem roughness).",
        input_bands: Some(1),
        out_bands: Some(1),
        out_dtype: OutputDtype::Fixed(SampleType::Float32),
        out_min: Some(0.0),
        out_max: None,
        dem_margin: None,
        kind: AlgorithmKind::Dem,
        params: NORMALIZE_DEM_PARAMS,
    },
    AlgorithmDef {
        id: AlgorithmId::Tpi,
        name: "tpi",
        aliases: &[],
        title: "Topographic Position Index",
        pydantic_name: Some("Tpi"),
        description: "Calculate Topographic Position Index (z_center - mean(neighbors)) over radius 1..=32 px.",
        input_bands: Some(1),
        out_bands: Some(1),
        out_dtype: OutputDtype::Fixed(SampleType::Float32),
        out_min: None,
        out_max: None,
        dem_margin: None,
        kind: AlgorithmKind::Dem,
        params: TPI_PARAMS,
    },
    AlgorithmDef {
        id: AlgorithmId::Pansharpen,
        name: "pansharpen",
        aliases: &["pan_sharpen"],
        title: "Pansharpening",
        pydantic_name: Some("Pansharpen"),
        description: "Multi-resolution RGB pansharpening over [R, G, B, PAN] or [R, G, B, NIR, PAN].",
        input_bands: None,
        out_bands: Some(3),
        out_dtype: OutputDtype::SameAsInput,
        out_min: None,
        out_max: None,
        dem_margin: None,
        kind: AlgorithmKind::BandMath,
        params: PANSHARPEN_PARAMS,
    },
    AlgorithmDef {
        id: AlgorithmId::Isobands,
        name: "isobands",
        aliases: &[],
        title: "Filled Isobands",
        pydantic_name: Some("Isobands"),
        description: "Extract saddle-consistent filled elevation/scalar polygon bands (.mvt, .pbf, .geojson, or /contours).",
        input_bands: Some(1),
        out_bands: None,
        out_dtype: OutputDtype::Fixed(SampleType::Float32),
        out_min: None,
        out_max: None,
        dem_margin: None,
        kind: AlgorithmKind::Vector,
        params: CONTOURS_PARAMS,
    },
    AlgorithmDef {
        id: AlgorithmId::Polygonize,
        name: "polygonize",
        aliases: &[],
        title: "Discrete Polygonize",
        pydantic_name: Some("Polygonize"),
        description: "Polygonize discrete/categorical raster classes along exact pixel-corner boundaries (.mvt, .pbf, .geojson, or /contours).",
        input_bands: Some(1),
        out_bands: None,
        out_dtype: OutputDtype::Fixed(SampleType::Float32),
        out_min: None,
        out_max: None,
        dem_margin: None,
        kind: AlgorithmKind::Vector,
        params: &[],
    },
    AlgorithmDef {
        id: AlgorithmId::Svf,
        name: "svf",
        aliases: &["sky_view_factor"],
        title: "Sky-View Factor",
        pydantic_name: Some("SkyViewFactor"),
        description: "Calculate horizontal-plane Sky-View Factor (Zaksek et al. 2011) in [0, 1] via horizon ray-marching.",
        input_bands: Some(1),
        out_bands: Some(1),
        out_dtype: OutputDtype::Fixed(SampleType::Float32),
        out_min: Some(0.0),
        out_max: Some(1.0),
        dem_margin: None,
        kind: AlgorithmKind::Dem,
        params: SVF_PARAMS,
    },
    AlgorithmDef {
        id: AlgorithmId::Openness,
        name: "openness",
        aliases: &["topographic_openness"],
        title: "Topographic Openness",
        pydantic_name: Some("Openness"),
        description: "Calculate positive or negative topographic openness (Yokoyama et al. 2002) in degrees [0, 180].",
        input_bands: Some(1),
        out_bands: Some(1),
        out_dtype: OutputDtype::Fixed(SampleType::Float32),
        out_min: Some(0.0),
        out_max: Some(180.0),
        dem_margin: None,
        kind: AlgorithmKind::Dem,
        params: OPENNESS_PARAMS,
    },
    AlgorithmDef {
        id: AlgorithmId::Shadows,
        name: "shadows",
        aliases: &["cast_shadows"],
        title: "Solar Cast Shadows",
        pydantic_name: Some("Shadows"),
        description: "Calculate ray-marched solar terrain cast shadows and self-shadowing in [0, 1] (0=umbra, 1=sunlit).",
        input_bands: Some(1),
        out_bands: Some(1),
        out_dtype: OutputDtype::Fixed(SampleType::Float32),
        out_min: Some(0.0),
        out_max: Some(1.0),
        dem_margin: None,
        kind: AlgorithmKind::Dem,
        params: SHADOWS_PARAMS,
    },
];

/// Canonical list of advertised algorithm names, derived from [`ALGORITHMS`].
pub const SUPPORTED_ALGORITHMS: &[&str] = &[
    ALGORITHMS[0].name,
    ALGORITHMS[1].name,
    ALGORITHMS[2].name,
    ALGORITHMS[3].name,
    ALGORITHMS[4].name,
    ALGORITHMS[5].name,
    ALGORITHMS[6].name,
    ALGORITHMS[7].name,
    ALGORITHMS[8].name,
    ALGORITHMS[9].name,
    ALGORITHMS[10].name,
    ALGORITHMS[11].name,
    ALGORITHMS[12].name,
    ALGORITHMS[13].name,
    ALGORITHMS[14].name,
    ALGORITHMS[15].name,
    ALGORITHMS[16].name,
    ALGORITHMS[17].name,
    ALGORITHMS[18].name,
    ALGORITHMS[19].name,
    ALGORITHMS[20].name,
    ALGORITHMS[21].name,
    ALGORITHMS[22].name,
    ALGORITHMS[23].name,
    ALGORITHMS[24].name,
    ALGORITHMS[25].name,
    ALGORITHMS[26].name,
    ALGORITHMS[27].name,
    ALGORITHMS[28].name,
    ALGORITHMS[29].name,
    ALGORITHMS[30].name,
    ALGORITHMS[31].name,
    ALGORITHMS[32].name,
    ALGORITHMS[33].name,
    ALGORITHMS[34].name,
];

/// Look up an algorithm definition by canonical name or alias (ASCII case-insensitive).
pub fn lookup_algorithm(name: &str) -> Option<&'static AlgorithmDef> {
    ALGORITHMS.iter().find(|def| def.matches_name(name))
}

/// Returns true if `name` (case-insensitive) matches any supported TiTiler algorithm or alias.
pub fn is_supported_algorithm(name: &str) -> bool {
    lookup_algorithm(name).is_some()
}

/// Comma-separated canonical algorithm names for error messages.
pub fn supported_algorithms_display() -> String {
    ALGORITHMS.iter().map(|a| a.name).collect::<Vec<_>>().join(", ")
}

/// TiTiler 2.4 `AlgorithmFactory` `GET /algorithms` response.
pub fn list_algorithms_json(host: &str) -> Value {
    let origin = if host.starts_with("http://") || host.starts_with("https://") {
        host.trim_end_matches('/').to_string()
    } else {
        format!("http://{}", host.trim_end_matches('/'))
    };
    let algorithms: Vec<Value> = ALGORITHMS
        .iter()
        .map(|def| {
            let id = def.name;
            json!({
                "id": id,
                "links": [
                    {
                        "href": format!("{origin}/algorithms/{id}"),
                        "rel": "item",
                        "type": "application/json",
                        "title": format!("Definition of {id} Algorithm"),
                    }
                ]
            })
        })
        .collect();
    json!({ "algorithms": algorithms })
}

/// TiTiler 2.4 `AlgorithmFactory` `GET /algorithms/{algorithmId}` response.
pub fn get_algorithm_json(id: &str) -> Result<Value, EngineError> {
    match lookup_algorithm(id) {
        Some(def) => Ok(def.to_metadata_json()),
        None => Err(EngineError::NotFound(format!(
            "unknown algorithm '{id}' (supported: {})",
            supported_algorithms_display()
        ))),
    }
}

/// Canonical query parameters for resolving DEM / terrain algorithms (#848 / #818).
///
/// Single source of truth consumed by `cogzilla-server` (`/cog`, `/stac`, `/mosaicjson`,
/// `/searches`, `/zarr`) and `cogzilla-wasm` so defaults (`penumbra_deg`, `shadow_radius`,
/// `altitude`, `rescale`, `colormap`) never drift across callers.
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
        AlgorithmId::Slope => DemAlgorithm::Slope {
            z_factor: p.z_factor,
        },
        AlgorithmId::Aspect => DemAlgorithm::Aspect,
        AlgorithmId::Curvature => DemAlgorithm::Curvature {
            kind: p.curvature_kind,
            z_factor: p.z_factor,
        },
        AlgorithmId::Tri => DemAlgorithm::Tri {
            normalize: p.dem_normalize,
        },
        AlgorithmId::Roughness => DemAlgorithm::Roughness {
            normalize: p.dem_normalize,
        },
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
    match alg {
        DemAlgorithm::Hillshade { .. } | DemAlgorithm::MultidirectionalHillshade { .. } => {
            DemDefaults {
                rescale: (0.0, 255.0),
                colormap: Some(
                    ColormapName::from_str_opt("gray").unwrap_or(ColormapName::Grayscale),
                ),
                is_direct_terrain: false,
            }
        }
        DemAlgorithm::ShadedRelief { .. } => DemDefaults {
            rescale: (p.minz_opt.unwrap_or(0.0), p.maxz_opt.unwrap_or(4000.0)),
            colormap: Some(
                ColormapName::from_str_opt("terrain").unwrap_or(ColormapName::Viridis),
            ),
            is_direct_terrain: false,
        },
        DemAlgorithm::Slope { .. } => DemDefaults {
            rescale: (0.0, 90.0),
            colormap: None,
            is_direct_terrain: false,
        },
        DemAlgorithm::Aspect => DemDefaults {
            rescale: (0.0, 360.0),
            colormap: None,
            is_direct_terrain: false,
        },
        DemAlgorithm::Curvature { .. } => DemDefaults {
            rescale: (-0.05, 0.05),
            colormap: Some(
                ColormapName::from_str_opt("rdbu_r").unwrap_or(ColormapName::Viridis),
            ),
            is_direct_terrain: false,
        },
        DemAlgorithm::Tri { normalize } | DemAlgorithm::Roughness { normalize } => DemDefaults {
            rescale: if *normalize { (0.0, 2.5) } else { (0.0, 50.0) },
            colormap: None,
            is_direct_terrain: false,
        },
        DemAlgorithm::Tpi { normalize, .. } => DemDefaults {
            rescale: if *normalize {
                (-0.2, 0.2)
            } else {
                (-20.0, 20.0)
            },
            colormap: Some(
                ColormapName::from_str_opt("rdbu_r").unwrap_or(ColormapName::Viridis),
            ),
            is_direct_terrain: false,
        },
        DemAlgorithm::Svf { .. } | DemAlgorithm::Shadows { .. } => DemDefaults {
            rescale: (0.0, 1.0),
            colormap: None,
            is_direct_terrain: false,
        },
        DemAlgorithm::Openness { .. } => DemDefaults {
            rescale: (45.0, 135.0),
            colormap: None,
            is_direct_terrain: false,
        },
        DemAlgorithm::Terrarium | DemAlgorithm::TerrainRgb | DemAlgorithm::Contours { .. } => {
            DemDefaults {
                rescale: (0.0, 255.0),
                colormap: None,
                is_direct_terrain: true,
            }
        }
    }
}

/// Resolve both [`DemAlgorithm`] and [`DemDefaults`] in one canonical call (#848 / #818).
pub fn resolve_dem_spec(id: AlgorithmId, p: &DemParams) -> Option<(DemAlgorithm, DemDefaults)> {
    let alg = resolve_dem_algorithm(id, p)?;
    let defs = dem_defaults(&alg, p);
    Some((alg, defs))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_and_supported_names_are_in_lockstep() {
        assert_eq!(SUPPORTED_ALGORITHMS.len(), ALGORITHMS.len());
        for (name, def) in SUPPORTED_ALGORITHMS.iter().zip(ALGORITHMS.iter()) {
            assert_eq!(*name, def.name);
            assert!(is_supported_algorithm(def.name));
            assert_eq!(lookup_algorithm(def.name).map(|d| d.id), Some(def.id));
            assert!(get_algorithm_json(def.name).is_ok());
            for alias in def.aliases {
                assert!(is_supported_algorithm(alias));
                assert_eq!(lookup_algorithm(alias).map(|d| d.id), Some(def.id));
            }
        }
        // Check metadata shape for representative algorithms.
        let hs = get_algorithm_json("hillshade").unwrap();
        assert_eq!(hs["title"], "Hillshade");
        assert_eq!(hs["outputs"]["dtype"], "uint8");
        assert_eq!(hs["parameters"]["azimuth"]["maximum"], 360);
        let aspect = get_algorithm_json("aspect").unwrap();
        assert_eq!(aspect["outputs"]["dtype"], "float32");
        assert_eq!(aspect["outputs"]["max"], json!([360.0]));
        assert_eq!(aspect["parameters"]["buffer"]["default"], 3);
        let contours = get_algorithm_json("contours").unwrap();
        assert_eq!(contours["outputs"]["nbands"], 3);
        assert_eq!(contours["parameters"]["increment"]["type"], "integer");
        let ni = get_algorithm_json("normalizedIndex").unwrap();
        assert_eq!(ni["title"], "Normalized Difference Index");
        assert_eq!(get_algorithm_json("normalizedindex").unwrap(), ni);
        let lee = get_algorithm_json("lee").unwrap();
        assert_eq!(lee["title"], "Lee Speckle Filter");
        assert_eq!(lee["outputs"]["dtype"], "float32");
        assert_eq!(lee["parameters"]["window"]["default"], 7);
        assert_eq!(lee["parameters"]["to_db"]["type"], "boolean");

        let curv = get_algorithm_json("curvature").unwrap();
        assert_eq!(curv["outputs"]["dtype"], "float32");
        assert_eq!(curv["parameters"]["kind"]["type"], "string");
        assert_eq!(curv["parameters"]["kind"]["default"], "mean");
        assert_eq!(
            curv["parameters"]["kind"]["enum"],
            json!(["mean", "profile", "planform", "tangential", "gaussian"])
        );
    }
}
