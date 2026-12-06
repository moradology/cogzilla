//! One declaration for `resampling`, `rescale`, and `return_mask`: the resampling names each
//! [`QueryDialect`](super::QueryDialect) parses, the defaults the parser starts from, and the
//! OpenAPI parameters each route surface advertises.

use cogzilla_tiler::deps::kernel::ResampleMode;
use cogzilla_tiler::point_batch::PointResample;
use serde_json::{Value, json};

pub(crate) const DEFAULT_RESAMPLE: ResampleMode = ResampleMode::Nearest;
/// `POST /*/profile` draws smooth curves unless the caller names a method.
pub(crate) const DEFAULT_PROFILE_RESAMPLE: ResampleMode = ResampleMode::Bilinear;
pub(crate) const DEFAULT_RETURN_MASK: bool = true;

/// A resampling name, its mode, and whether titiler-pgstac accepts it for `resampling`
/// (a read) and for `reproject` (a warp).
#[cfg_attr(not(any(feature = "pgstac", test)), allow(dead_code))]
struct ResampleName {
    name: &'static str,
    mode: ResampleMode,
    strict_read: bool,
    strict_warp: bool,
}

const fn n(name: &'static str, mode: ResampleMode, strict_read: bool, strict_warp: bool) -> ResampleName {
    ResampleName { name, mode, strict_read, strict_warp }
}

const RESAMPLE_NAMES: &[ResampleName] = &[
    n("nearest", ResampleMode::Nearest, true, true),
    n("bilinear", ResampleMode::Bilinear, true, true),
    n("cubic", ResampleMode::Cubic, true, true),
    n("cubic_spline", ResampleMode::CubicSpline, true, true),
    n("cubicspline", ResampleMode::CubicSpline, false, false),
    n("lanczos", ResampleMode::Lanczos, true, true),
    n("average", ResampleMode::Average, true, true),
    n("mode", ResampleMode::Mode, true, true),
    n("gauss", ResampleMode::Gauss, true, false),
    n("rms", ResampleMode::Rms, true, true),
    n("min", ResampleMode::Min, false, true),
    n("max", ResampleMode::Max, false, true),
    n("med", ResampleMode::Med, false, true),
    n("q1", ResampleMode::Q1, false, true),
    n("q3", ResampleMode::Q3, false, true),
    n("sum", ResampleMode::Sum, false, true),
];

/// Every resampling name Cogzilla's standard dialect accepts (lowercase).
pub(in crate::http) fn parse_standard(name: &str) -> Option<ResampleMode> {
    RESAMPLE_NAMES.iter().find(|r| r.name == name).map(|r| r.mode)
}

/// titiler-pgstac's allowlist: `reproject` is a warp, anything else a read.
#[cfg(any(feature = "pgstac", test))]
pub(in crate::http) fn parse_strict(parameter: &str, name: &str) -> Option<ResampleMode> {
    let warp = parameter == "reproject";
    RESAMPLE_NAMES
        .iter()
        .find(|r| r.name == name && if warp { r.strict_warp } else { r.strict_read })
        .map(|r| r.mode)
}

/// The routes that advertise these parameters, by what their handlers accept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ParamSurface {
    /// `/cog`, `/stac`, and `/zarr` rendering.
    Raster,
    /// `/mosaicjson`, `/mosaic`, and `/pmtiles`: the raster names, numeric `rescale` only.
    NumericRaster,
    /// `*/contours`, whose default depends on `algorithm`.
    Vector,
    /// Batch points and `GET /zarr/timeseries/{lon},{lat}`.
    Point,
    /// `POST /zarr/timeseries`: point interpolation applies only to Point/MultiPoint inputs.
    ZarrTimeseriesPost,
    /// `POST /*/profile`.
    Profile,
    /// pgSTAC mosaic tiles, points, parts, and statistics.
    #[cfg(feature = "pgstac")]
    PgStac,
    /// pgSTAC TileJSON, map, and WMTS documents, which check render parameters before answering.
    #[cfg(feature = "pgstac")]
    PgRenderCheck,
    /// pgSTAC item routes other than the point and `POST /statistics`: strict like titiler-pgstac
    /// for `.npy`, `.tif`, and per-asset options, lenient for other renders (#2300).
    #[cfg(feature = "pgstac")]
    PgItem,
}

impl ParamSurface {
    fn accepts(self, r: &ResampleName) -> bool {
        match self {
            Self::Raster | Self::NumericRaster | Self::Vector => true,
            Self::Point | Self::ZarrTimeseriesPost | Self::Profile => PointResample::from_mode(r.mode).is_ok(),
            #[cfg(feature = "pgstac")]
            Self::PgStac | Self::PgRenderCheck => r.strict_read,
            #[cfg(feature = "pgstac")]
            Self::PgItem => true,
        }
    }

    pub(crate) fn resampling_param(self) -> Value {
        let default = match self {
            Self::Profile => DEFAULT_PROFILE_RESAMPLE,
            _ => DEFAULT_RESAMPLE,
        }
        .as_str();
        let description = match self {
            Self::Raster | Self::NumericRaster => format!("Resampling method (case-insensitive; alias 'resample' also accepted; default '{default}')"),
            Self::Vector => "Resampling method (case-insensitive; alias 'resample' also accepted; default 'bilinear', or 'nearest' with algorithm=polygonize)".to_string(),
            Self::Point | Self::Profile => format!("Point interpolation method (case-insensitive; default '{default}')"),
            Self::ZarrTimeseriesPost => format!("Point interpolation method (case-insensitive; default '{default}'). Applies only to Point/MultiPoint inputs; ignored for Polygon/MultiPolygon zonal inputs"),
            #[cfg(feature = "pgstac")]
            Self::PgStac => format!("Resampling method (lowercase; alias 'resample' accepted on mosaic tiles when 'resampling' is omitted; default '{default}')"),
            #[cfg(feature = "pgstac")]
            Self::PgRenderCheck => format!("Resampling method (lowercase; default '{default}')"),
            #[cfg(feature = "pgstac")]
            Self::PgItem => format!("Resampling method (default '{default}'). PNG, JPEG, and WebP renders without per-asset options accept all listed values (case-insensitive); .npy, .tif, and per-asset-option renders accept only lowercase nearest, bilinear, cubic, cubic_spline, lanczos, average, mode, gauss, and rms"),
        };
        let names: Vec<&str> = RESAMPLE_NAMES.iter().filter(|r| self.accepts(r)).map(|r| r.name).collect();
        let schema = if self == Self::Vector {
            json!({ "type": "string", "enum": names })
        } else {
            json!({ "type": "string", "default": default, "enum": names })
        };
        let mut p = query_param("resampling", &description, schema);
        p["example"] = json!("bilinear");
        p
    }

    pub(crate) fn rescale_param(self) -> Value {
        let (description, examples) = match self {
            Self::Raster | Self::Vector | Self::Point | Self::ZarrTimeseriesPost | Self::Profile => (
                "Repeatable numeric min,max rescale range(s) (comma- or semicolon-separated, optional brackets), or overview-backed quantile stretch 'auto' / p<lo>,p<hi> (e.g. p2,p98) on /cog, /stac, and /zarr",
                json!({
                    "single_range": { "summary": "Single numeric range", "value": ["0,10"] },
                    "repeated_ranges": { "summary": "Repeated numeric ranges (one per RGB band)", "value": ["0,10", "20,30", "40,50"] },
                    "semicolon_groups": { "summary": "Semicolon-separated groups with optional brackets", "value": ["[0,10];20,30;40,50"] },
                    "auto_stretch": { "summary": "Automatic 2-98% overview percentile stretch (/cog, /stac, /zarr)", "value": ["auto"] },
                    "percentile_stretch": { "summary": "Explicit percentile stretch (/cog, /stac, /zarr)", "value": ["p2,p98"] },
                }),
            ),
            Self::NumericRaster => (
                "Repeatable numeric min,max rescale range(s) (comma- or semicolon-separated, optional brackets). Percentile stretches ('auto', p<lo>,p<hi>) are rejected.",
                json!({
                    "single_range": { "summary": "Single numeric range", "value": ["0,10"] },
                    "repeated_ranges": { "summary": "Repeated numeric ranges (one per RGB band)", "value": ["0,10", "20,30", "40,50"] },
                    "semicolon_groups": { "summary": "Semicolon-separated groups with optional brackets", "value": ["[0,10];20,30;40,50"] },
                }),
            ),
            #[cfg(feature = "pgstac")]
            Self::PgItem => (
                "Repeatable numeric min,max rescale range(s) (semicolon-separated groups also accepted). PNG, JPEG, and WebP renders without per-asset options also accept percentile stretches ('auto', p<lo>,p<hi>).",
                json!({
                    "single_range": { "summary": "Single numeric range", "value": ["0,10"] },
                    "repeated_ranges": { "summary": "Repeated numeric ranges (one per RGB band)", "value": ["0,10", "20,30", "40,50"] },
                    "semicolon_groups": { "summary": "Semicolon-separated numeric ranges", "value": ["0,10;20,30;40,50"] },
                }),
            ),
            #[cfg(feature = "pgstac")]
            Self::PgStac => (
                "Repeatable numeric min,max rescale range(s) (semicolon-separated groups also accepted). Percentile stretches ('auto', p<lo>,p<hi>) are rejected.",
                json!({
                    "single_range": { "summary": "Single numeric range", "value": ["0,10"] },
                    "repeated_ranges": { "summary": "Repeated numeric ranges (one per RGB band)", "value": ["0,10", "20,30", "40,50"] },
                    "semicolon_groups": { "summary": "Semicolon-separated numeric ranges", "value": ["0,10;20,30;40,50"] },
                }),
            ),
            #[cfg(feature = "pgstac")]
            Self::PgRenderCheck => (
                "Repeatable numeric min,max rescale range(s), JSON numeric pair [min,max], or JSON list of pairs [[min,max],...] (Python underscore digits allowed in min,max). Percentile stretches ('auto', p<lo>,p<hi>) are rejected.",
                json!({
                    "single_range": { "summary": "Single numeric range", "value": ["0,10"] },
                    "repeated_ranges": { "summary": "Repeated numeric ranges (one per RGB band)", "value": ["0,10", "20,30", "40,50"] },
                    "python_number": { "summary": "Python numeric underscore spelling", "value": ["1_0,20"] },
                    "json_pair": { "summary": "JSON numeric pair", "value": ["[0,10]"] },
                    "json_pairs": { "summary": "JSON list of numeric pairs", "value": ["[[0,10],[20,30],[40,50]]"] },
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
