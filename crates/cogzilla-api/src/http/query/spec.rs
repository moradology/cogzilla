//! Resampling names, defaults, and OpenAPI parameters for `rescale`, `resampling`, and
//! `return_mask`. Query parsing reads the same resampling table and defaults.

use cogzilla_tiler::deps::kernel::ResampleMode;
use serde_json::{Value, json};

pub(crate) const DEFAULT_RESAMPLE: ResampleMode = ResampleMode::Nearest;
pub(crate) const DEFAULT_RETURN_MASK: bool = true;

/// Every accepted resampling name, its mode, and whether pgSTAC reads accept it.
const RESAMPLE_MODES: &[(&str, ResampleMode, bool)] = &[
    ("nearest", ResampleMode::Nearest, true),
    ("bilinear", ResampleMode::Bilinear, true),
    ("cubic", ResampleMode::Cubic, true),
    ("cubic_spline", ResampleMode::CubicSpline, true),
    ("cubicspline", ResampleMode::CubicSpline, false),
    ("lanczos", ResampleMode::Lanczos, true),
    ("average", ResampleMode::Average, true),
    ("mode", ResampleMode::Mode, true),
    ("gauss", ResampleMode::Gauss, true),
    ("rms", ResampleMode::Rms, true),
    ("min", ResampleMode::Min, false),
    ("max", ResampleMode::Max, false),
    ("med", ResampleMode::Med, false),
    ("q1", ResampleMode::Q1, false),
    ("q3", ResampleMode::Q3, false),
    ("sum", ResampleMode::Sum, false),
];

/// Route family, which decides the accepted values and the emitted schema.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ParamDialect {
    Raster,
    /// Batch point, profile, and timeseries sampling.
    Point,
    /// pgSTAC mosaic tiles, parts, and statistics.
    #[cfg(feature = "pgstac")]
    PgMosaicTile,
    /// pgSTAC TileJSON, WMTS, and map pages, which check render parameters strictly.
    #[cfg(feature = "pgstac")]
    PgRenderCheck,
}

impl ParamDialect {
    fn accepts(self, entry: &(&str, ResampleMode, bool)) -> bool {
        match self {
            Self::Raster => true,
            Self::Point => matches!(entry.1, ResampleMode::Nearest | ResampleMode::Bilinear | ResampleMode::Cubic),
            #[cfg(feature = "pgstac")]
            Self::PgMosaicTile | Self::PgRenderCheck => entry.2,
        }
    }

    /// Match a lowercase resampling name against what this dialect accepts.
    pub(crate) fn parse_resample(self, name: &str) -> Option<ResampleMode> {
        RESAMPLE_MODES.iter().find(|m| m.0 == name).filter(|m| self.accepts(m)).map(|m| m.1)
    }

    pub(crate) fn resampling_param(self) -> Value {
        let default = DEFAULT_RESAMPLE.as_str();
        let description = match self {
            Self::Raster => format!("Resampling method (case-insensitive; alias 'resample' also accepted; default '{default}')"),
            Self::Point => format!("Point interpolation method (case-insensitive; default '{default}')"),
            #[cfg(feature = "pgstac")]
            Self::PgMosaicTile => format!("Resampling method (lowercase; alias 'resample' accepted when 'resampling' is omitted; default '{default}')"),
            #[cfg(feature = "pgstac")]
            Self::PgRenderCheck => format!("Resampling method (lowercase; default '{default}')"),
        };
        let names: Vec<&str> = RESAMPLE_MODES.iter().filter(|m| self.accepts(m)).map(|m| m.0).collect();
        let mut p = query_param("resampling", &description, json!({ "type": "string", "default": default, "enum": names }));
        p["example"] = json!("bilinear");
        p
    }

    pub(crate) fn rescale_param(self) -> Value {
        let (description, examples) = match self {
            Self::Raster | Self::Point => (
                "Repeatable numeric min,max rescale range(s) (comma- or semicolon-separated, optional brackets), or overview-backed quantile stretch 'auto' / p<lo>,p<hi> (e.g. p2,p98) on /cog, /stac, and /zarr",
                json!({
                    "single_range": { "summary": "Single numeric range", "value": ["0,10"] },
                    "repeated_ranges": { "summary": "Repeated numeric ranges (one per RGB band)", "value": ["0,10", "20,30", "40,50"] },
                    "semicolon_groups": { "summary": "Semicolon-separated groups with optional brackets", "value": ["[0,10];20,30;40,50"] },
                    "auto_stretch": { "summary": "Automatic 2-98% overview percentile stretch (/cog, /stac, /zarr)", "value": ["auto"] },
                    "percentile_stretch": { "summary": "Explicit percentile stretch (/cog, /stac, /zarr)", "value": ["p2,p98"] },
                }),
            ),
            #[cfg(feature = "pgstac")]
            Self::PgMosaicTile => (
                "Repeatable numeric min,max rescale range(s) (semicolon-separated groups also accepted on non-temporal mosaic tiles). Percentile stretches ('auto', p<lo>,p<hi>) are rejected.",
                json!({
                    "single_range": { "summary": "Single numeric range", "value": ["0,10"] },
                    "repeated_ranges": { "summary": "Repeated numeric ranges (one per band)", "value": ["0,10", "20,30"] },
                    "semicolon_groups": { "summary": "Semicolon-separated numeric ranges", "value": ["0,10;20,30"] },
                }),
            ),
            #[cfg(feature = "pgstac")]
            Self::PgRenderCheck => (
                "Repeatable numeric min,max rescale range(s), JSON numeric pair [min,max], or JSON list of pairs [[min,max],...] (Python underscore digits allowed in min,max). Percentile stretches ('auto', p<lo>,p<hi>) are rejected.",
                json!({
                    "single_range": { "summary": "Single numeric range", "value": ["0,10"] },
                    "repeated_ranges": { "summary": "Repeated numeric ranges (one per band)", "value": ["0,10", "20,30"] },
                    "python_number": { "summary": "Python numeric underscore spelling", "value": ["1_0,20"] },
                    "json_pair": { "summary": "JSON numeric pair", "value": ["[0,10]"] },
                    "json_pairs": { "summary": "JSON list of numeric pairs", "value": ["[[0,10],[20,30]]"] },
                }),
            ),
        };
        let mut p = query_param("rescale", description, json!({ "type": "array", "items": { "type": "string" } }));
        p["examples"] = examples;
        p
    }
}

pub(crate) fn return_mask_param() -> Value {
    let description = format!(
        "Include alpha/validity mask in output (default {DEFAULT_RETURN_MASK}; accepts true/false, 1/0, yes/no, on/off, t/f, y/n)"
    );
    let mut p = query_param("return_mask", &description, json!({ "type": "boolean", "default": DEFAULT_RETURN_MASK }));
    p["example"] = json!(false);
    p
}

fn query_param(name: &str, description: &str, schema: Value) -> Value {
    json!({
        "name": name, "in": "query", "required": false, "style": "form", "explode": true,
        "description": description, "schema": schema,
    })
}
