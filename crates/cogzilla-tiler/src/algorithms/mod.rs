//! Single authoritative registry of supported TiTiler / cogzilla raster algorithms.
//!
//! Every downstream site — `/algorithms` and `/algorithms/{id}` metadata, query validation,
//! pydantic-compatible `algorithm_params` validation, output dtype inference (`array_type`),
//! DEM margin / output band count queries, `http.rs` `BandRequest` dispatch, and `pgstac.rs`
//! `BandAlgorithm` dispatch — derives its behaviour from [`ALGORITHMS`] and [`AlgorithmId`].

mod dem;
mod registry;

use cogzilla_raster::SampleType;
use serde_json::{Map, Value, json};

use crate::error::TilerError;

pub use self::dem::{
    DEFAULT_ALTITUDE_DEG, DEFAULT_AMBIENT_SVF, DEFAULT_AZIMUTH_DEG, DEFAULT_BITONAL_THRESHOLD,
    DEFAULT_BLEND_INTENSITY, DEFAULT_CAST_SHADOWS, DEFAULT_CONTOUR_INCREMENT,
    DEFAULT_CONTOUR_MAXZ, DEFAULT_CONTOUR_MINZ, DEFAULT_CONTOUR_THICKNESS, DEFAULT_DEM_BUFFER,
    DEFAULT_DEM_NORMALIZE, DEFAULT_DIRECTIONS, DEFAULT_HORIZON_RADIUS,
    DEFAULT_MULTI_HILLSHADE_ALTITUDE_DEG, DEFAULT_MULTIDIRECTIONAL, DEFAULT_PENUMBRA_DEG,
    DEFAULT_SHADED_RELIEF_MAXZ, DEFAULT_SHADED_RELIEF_MINZ, DEFAULT_SHADOW_RADIUS,
    DEFAULT_SHADOWS_ALTITUDE_DEG, DEFAULT_SPECKLE_LOOKS, DEFAULT_SPECKLE_TO_DB,
    DEFAULT_SPECKLE_WINDOW, DEFAULT_TERRAINRGB_BASEVAL, DEFAULT_TERRAINRGB_INTERVAL,
    DEFAULT_TITILER_AZIMUTH_DEG, DEFAULT_TPI_RADIUS, DEFAULT_Z_FACTOR, DemDefaults, DemParams,
    dem_defaults, resolve_dem_algorithm, resolve_dem_spec,
};
pub use self::registry::{ALGORITHMS, SUPPORTED_ALGORITHMS};

/// Canonical identifier for every supported raster algorithm.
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
    /// Canonical algorithm name as advertised by `GET /algorithms`.
    pub fn as_str(self) -> &'static str {
        ALGORITHMS
            .iter()
            .find(|def| def.id == self)
            .map_or("", |def| def.name)
    }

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
            Self::GammaMap => Some(cogzilla_raster::SpeckleAlgorithm::GammaMap { window, looks, to_db }),
            Self::RefinedLee => Some(cogzilla_raster::SpeckleAlgorithm::RefinedLee { window, looks, to_db }),
            _ => None,
        }
    }
}

impl std::fmt::Display for AlgorithmId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for AlgorithmId {
    type Err = cogzilla_raster::ParseEnumError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        lookup_algorithm(s.trim()).map(|def| def.id).ok_or_else(|| {
            cogzilla_raster::ParseEnumError(format!(
                "unknown algorithm '{s}' (expected one of: {})",
                supported_algorithms_display()
            ))
        })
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
    Int,
    OddInt,
    Bool,
    Float,
    FloatSchemaInt,
    OptionalFloat,
    Enum(&'static [&'static str]),
    FloatOrFloat3,
    StringEnum(&'static [&'static str]),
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

impl ParamDef {
    pub(crate) const fn new(
        name: &'static str,
        title: &'static str,
        kind: ParamKind,
        default: ParamDefault,
        min: f64,
        max: f64,
    ) -> Self {
        Self { name, title, description: None, kind, default, min, max }
    }

    pub(crate) const fn int(name: &'static str, title: &'static str, default: i64, min: f64, max: f64) -> Self {
        Self::new(name, title, ParamKind::Int, ParamDefault::Int(default), min, max)
    }

    pub(crate) const fn float(name: &'static str, title: &'static str, default: f64, min: f64, max: f64) -> Self {
        Self::new(name, title, ParamKind::Float, ParamDefault::Float(default), min, max)
    }

    pub(crate) const fn bool_param(name: &'static str, title: &'static str, default: bool) -> Self {
        Self::new(name, title, ParamKind::Bool, ParamDefault::Bool(default), 0.0, 1.0)
    }

    pub(crate) const fn opt_float(name: &'static str, title: &'static str, min: f64, max: f64) -> Self {
        Self::new(name, title, ParamKind::OptionalFloat, ParamDefault::Null, min, max)
    }

    pub(crate) const fn desc(mut self, description: &'static str) -> Self {
        self.description = Some(description);
        self
    }
}

/// Output sample-type rule for an algorithm, shared between `/algorithms/{id}` and `array_type`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputDtype {
    Fixed(SampleType),
    SameAsInput,
    SumWiden,
    MedianWiden,
    CastParam,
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

/// Complete definition of one supported algorithm.
#[derive(Clone, Copy, Debug)]
pub struct AlgorithmDef {
    pub id: AlgorithmId,
    pub name: &'static str,
    pub aliases: &'static [&'static str],
    pub title: &'static str,
    pub pydantic_name: Option<&'static str>,
    pub description: &'static str,
    pub input_bands: Option<u8>,
    pub out_bands: Option<u8>,
    pub out_dtype: OutputDtype,
    pub out_min: Option<f64>,
    pub out_max: Option<f64>,
    pub dem_margin: Option<f32>,
    pub kind: AlgorithmKind,
    pub params: &'static [ParamDef],
}

impl AlgorithmDef {
    pub(crate) const fn new(
        id: AlgorithmId,
        name: &'static str,
        title: &'static str,
        description: &'static str,
        kind: AlgorithmKind,
        out_dtype: OutputDtype,
    ) -> Self {
        Self {
            id,
            name,
            aliases: &[],
            title,
            pydantic_name: None,
            description,
            input_bands: None,
            out_bands: None,
            out_dtype,
            out_min: None,
            out_max: None,
            dem_margin: None,
            kind,
            params: &[],
        }
    }

    pub(crate) const fn aliases(mut self, aliases: &'static [&'static str]) -> Self {
        self.aliases = aliases;
        self
    }

    pub(crate) const fn pydantic(mut self, name: &'static str) -> Self {
        self.pydantic_name = Some(name);
        self
    }

    pub(crate) const fn bands(mut self, input: Option<u8>, output: Option<u8>) -> Self {
        self.input_bands = input;
        self.out_bands = output;
        self
    }

    pub(crate) const fn range(mut self, min: f64, max: f64) -> Self {
        self.out_min = Some(min);
        self.out_max = Some(max);
        self
    }

    pub(crate) const fn min(mut self, min: f64) -> Self {
        self.out_min = Some(min);
        self
    }

    pub(crate) const fn dem_margin(mut self, margin: f32) -> Self {
        self.dem_margin = Some(margin);
        self
    }

    pub(crate) const fn params(mut self, params: &'static [ParamDef]) -> Self {
        self.params = params;
        self
    }

    /// True for algorithms that directly emit 3-band colorized RGB/RGBA bytes.
    pub const fn emits_color_bytes(&self) -> bool {
        matches!(self.out_bands, Some(3)) && matches!(self.out_dtype, OutputDtype::Fixed(SampleType::Uint8))
    }

    /// True for visual cartographic RGB composites whose outputs are not quantitative inputs for `/statistics`.
    pub const fn is_visual_only(&self) -> bool {
        matches!(self.id, AlgorithmId::ShadedRelief)
    }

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
            obj.insert("default".into(), default_to_json(p.default));
            obj.insert("title".into(), Value::String(p.title.into()));
            if matches!(p.kind, ParamKind::OptionalFloat) {
                obj.insert(
                    "anyOf".into(),
                    json!([{ "maximum": p.max, "minimum": p.min, "type": "number" }, { "type": "null" }]),
                );
            } else {
                if let Some(desc) = p.description {
                    obj.insert("description".into(), Value::String(desc.into()));
                }
                let ty = match p.kind {
                    ParamKind::Int | ParamKind::OddInt | ParamKind::FloatSchemaInt => {
                        obj.insert("maximum".into(), json!(p.max as i64));
                        obj.insert("minimum".into(), json!(p.min as i64));
                        "integer"
                    }
                    ParamKind::Bool => "boolean",
                    ParamKind::Float | ParamKind::FloatOrFloat3 => {
                        obj.insert("maximum".into(), json!(p.max));
                        obj.insert("minimum".into(), json!(p.min));
                        "number"
                    }
                    ParamKind::Enum(variants) | ParamKind::StringEnum(variants) => {
                        obj.insert("enum".into(), json!(variants));
                        "string"
                    }
                    ParamKind::FloatList => {
                        obj.insert("items".into(), json!({"type": "number", "minimum": p.min, "maximum": p.max}));
                        "array"
                    }
                    ParamKind::OptionalFloat => unreachable!(),
                };
                obj.insert("type".into(), Value::String(ty.into()));
            }
            parameters.insert(p.name.into(), Value::Object(obj));
        }
        json!({
            "title": self.title,
            "description": self.description,
            "inputs": { "nbands": self.input_bands },
            "outputs": {
                "nbands": self.out_bands,
                "dtype": self.out_dtype.schema_name(),
                "min": self.out_min.map(|v| json!([v])).unwrap_or(Value::Null),
                "max": self.out_max.map(|v| json!([v])).unwrap_or(Value::Null),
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
                "links": [{
                    "href": format!("{origin}/algorithms/{id}"),
                    "rel": "item",
                    "type": "application/json",
                    "title": format!("Definition of {id} Algorithm"),
                }]
            })
        })
        .collect();
    json!({ "algorithms": algorithms })
}

/// TiTiler 2.4 `AlgorithmFactory` `GET /algorithms/{algorithmId}` response.
pub fn get_algorithm_json(id: &str) -> Result<Value, TilerError> {
    match lookup_algorithm(id) {
        Some(def) => Ok(def.to_metadata_json()),
        None => Err(TilerError::NotFound(format!(
            "unknown algorithm '{id}' (supported: {})",
            supported_algorithms_display()
        ))),
    }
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
        assert_eq!(curv["parameters"]["kind"]["enum"], json!(["mean", "profile", "planform", "tangential", "gaussian"]));
    }
}
