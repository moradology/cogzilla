//! Explicit query-parsing dialect policy separating Cogzilla's standard lenient rules from
//! titiler-pgstac's strict FastAPI/pydantic compatibility contract.

use cogzilla_tiler::deps::kernel::{ColormapName, ResampleMode};

use super::types::parse_resample_mode;
#[cfg(feature = "pgstac")]
use crate::http::parsing::percent_decode;

/// Wire-level query parsing & validation policy for an HTTP route family.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum QueryDialect {
    /// Default Cogzilla dialect (`/cog`, `/stac`, `/mosaicjson`, `/mosaic`, `/zarr`, `/pmtiles`).
    ///
    /// - Case-insensitive `colormap_name` and resampling/reproject modes.
    /// - Lenient resampling allowlist (accepts `cubicspline` alias and all GDAL modes).
    /// - Accepts `rescale=auto` and percentile `p<lo>,p<hi>` syntax alongside numeric pairs.
    #[default]
    StandardCogzilla,
    /// Strict titiler-pgstac / FastAPI compatibility dialect (`/searches`, `/collections`).
    ///
    /// - Lowercase-only `colormap_name`.
    /// - Parameter-specific resampling allowlist (`gauss` read-only, `max`/`min`/`med`/`q1`/`q3`/`sum`
    ///   warp-only, rejects `cubicspline` alias).
    /// - Strict numeric/JSON `rescale` syntax (rejects `auto` / `p<lo>,p<hi>`).
    /// - Strict FastAPI 422 `detail` array error shapes for schema-checked parameters.
    #[cfg(any(feature = "pgstac", test))]
    StrictTiTilerPgStac,
}

impl QueryDialect {
    /// Parse a `resample` / `resampling` / `reproject` value according to this dialect.
    pub(crate) fn parse_resample(self, parameter: &str, decoded: &str) -> Option<ResampleMode> {
        #[cfg(not(any(feature = "pgstac", test)))]
        let _ = parameter;
        match self {
            Self::StandardCogzilla => parse_resample_mode(&decoded.trim().to_ascii_lowercase()),
            #[cfg(any(feature = "pgstac", test))]
            Self::StrictTiTilerPgStac => parse_resample_mode_strict(parameter, decoded),
        }
    }

    /// Parse a `colormap_name` value according to this dialect.
    pub(crate) fn parse_colormap_name(self, decoded: &str) -> Option<ColormapName> {
        match self {
            Self::StandardCogzilla => ColormapName::from_str_opt(decoded.trim()),
            #[cfg(any(feature = "pgstac", test))]
            Self::StrictTiTilerPgStac => {
                (!decoded.chars().any(char::is_uppercase))
                    .then(|| ColormapName::from_str_opt(decoded))
                    .flatten()
            }
        }
    }

    /// Whether this dialect uses strict titiler-pgstac rules.
    #[cfg(feature = "pgstac")]
    pub(crate) fn is_strict(self) -> bool {
        matches!(self, Self::StrictTiTilerPgStac)
    }
}

/// Parameter-specific titiler-pgstac resampling allowlist:
/// - `cubicspline` alias is rejected (`cubic_spline` only).
/// - `gauss` is accepted for `resampling`/`resample` only (not `reproject`).
/// - `max`, `min`, `med`, `q1`, `q3`, `sum` are accepted for `reproject` only.
#[cfg(any(feature = "pgstac", test))]
pub(in crate::http) fn parse_resample_mode_strict(parameter: &str, method: &str) -> Option<ResampleMode> {
    let of_the_warp = parameter == "reproject";
    match method {
        "gauss" if of_the_warp => None,
        "max" | "min" | "med" | "q1" | "q3" | "sum" if !of_the_warp => None,
        "cubicspline" => None,
        _ => parse_resample_mode(method),
    }
}

/// Scope for strict titiler-pgstac render query validation.
#[cfg(feature = "pgstac")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::http) enum StrictRenderScope {
    /// Full picture/metadata render check (`tilejson.json`, `map.html`, `WMTSCapabilities.xml`).
    Picture,
    /// Point query subset (`resampling`, `nodata`, `unscale` only).
    Point,
}

/// Validate a decoded `(key, value)` slice under [`QueryDialect::StrictTiTilerPgStac`].
#[cfg(feature = "pgstac")]
pub(in crate::http) fn strict_render_error(
    pairs: &[(String, String)],
    scope: StrictRenderScope,
) -> Option<crate::pgstac_http::query_params::ParamError> {
    use crate::pgstac_http::query_params::{
        ParamError, parse_bool_strict, py_number, py_whole, query_value, tile_bounds_error,
        validate_colormap_name,
    };
    use cogzilla_tiler::deps::kernel::pixel_selection::Selection;
    use serde_json::Value;

    let dialect = QueryDialect::StrictTiTilerPgStac;

    if scope == StrictRenderScope::Point {
        for (key, value) in pairs {
            let wrong = match key.as_str() {
                "resampling" => dialect
                    .parse_resample("resampling", value)
                    .is_none()
                    .then_some(("resampling", "Input should be a resampling method")),
                "nodata" => py_number(value).is_none().then_some(("nodata", "Input should be a valid number")),
                "unscale" => parse_bool_strict(value).is_none().then_some(("unscale", "Input should be a valid boolean")),
                _ => None,
            };
            if let Some((name, msg)) = wrong {
                return Some(ParamError::invalid("query", name, msg));
            }
        }
        return None;
    }

    if let Some(err) = tile_bounds_error(pairs) {
        return Some(err);
    }
    if let Some(map) = query_value(pairs, "colormap")
        && !map.is_empty()
        && !matches!(map.trim(), "NaN" | "Infinity" | "-Infinity")
        && serde_json::from_str::<Value>(map).map_or(true, |v| v.is_string())
    {
        return Some(ParamError::BadRequest("Could not parse the colormap value.".into()));
    }
    if let Some(err) = validate_colormap_name(pairs, |n| dialect.parse_colormap_name(n).is_some()) {
        return Some(err);
    }
    for (key, value) in pairs {
        let wrong = match key.as_str() {
            "rescale" => (!is_valid_strict_rescale(value))
                .then_some(("rescale", "Input should be a range, as min,max")),
            "resampling" => dialect
                .parse_resample("resampling", value)
                .is_none()
                .then_some(("resampling", "Input should be a resampling method")),
            "reproject" => dialect
                .parse_resample("reproject", value)
                .is_none()
                .then_some(("reproject", "Input should be a resampling method")),
            "pixel_selection" => Selection::parse(value)
                .is_none()
                .then_some(("pixel_selection", "Input should be a pixel selection method")),
            "color_formula" => (value.is_empty()
                || value.starts_with(char::is_whitespace)
                || (cogzilla_tiler::deps::kernel::ColorFormula::parse(value).is_err()
                    && !value.split_whitespace().next().is_some_and(|op| {
                        matches!(op.to_ascii_lowercase().as_str(), "gamma" | "sigmoidal" | "saturation")
                    })))
            .then_some(("color_formula", "Input should be a colour formula")),
            "nodata" => py_number(value).is_none().then_some(("nodata", "Input should be a valid number")),
            "unscale" => parse_bool_strict(value).is_none().then_some(("unscale", "Input should be a valid boolean")),
            "return_mask" => parse_bool_strict(value).is_none().then_some(("return_mask", "Input should be a valid boolean")),
            "asset_as_band" => parse_bool_strict(value).is_none().then_some(("asset_as_band", "Input should be a valid boolean")),
            "exitwhenfull" => parse_bool_strict(value).is_none().then_some(("exitwhenfull", "Input should be a valid boolean")),
            "skipcovered" => parse_bool_strict(value).is_none().then_some(("skipcovered", "Input should be a valid boolean")),
            "items_limit" => (!py_whole(value)).then_some(("items_limit", "Input should be a valid integer")),
            "time_limit" => (!py_whole(value)).then_some(("time_limit", "Input should be a valid integer")),
            "scan_limit" => (!py_whole(value)).then_some(("scan_limit", "Input should be a valid integer")),
            "algorithm" => crate::stats::get_algorithm_json(value)
                .is_err()
                .then_some(("algorithm", "Input should be the name of an algorithm")),
            "algorithm_params" => serde_json::from_str::<Value>(value)
                .is_err()
                .then_some(("algorithm_params", "Input should be valid JSON")),
            _ => None,
        };
        if let Some((name, msg)) = wrong {
            return Some(ParamError::invalid("query", name, msg));
        }
    }
    None
}

/// Validate a single `rescale` parameter under [`QueryDialect::StrictTiTilerPgStac`]:
/// JSON `[min, max]`, JSON `[[min, max], ...]`, or Python-number `min,max`.
#[cfg(feature = "pgstac")]
pub(in crate::http) fn is_valid_strict_rescale(value: &str) -> bool {
    use crate::pgstac_http::query_params::py_number;
    use serde_json::Value;

    let pair = |v: &Value| {
        v.as_array().is_some_and(|a| a.len() == 2 && a.iter().all(Value::is_number))
    };
    if value.trim_start().starts_with('[') {
        serde_json::from_str::<Value>(value).is_ok_and(|v| {
            pair(&v) || v.as_array().is_some_and(|a| !a.is_empty() && a.iter().all(pair))
        })
    } else {
        let parts: Vec<&str> = value.split(',').collect();
        parts.len() == 2 && parts.iter().all(|p| py_number(p).is_some())
    }
}

/// Normalize one raw `key=value` query segment for pgSTAC routes:
/// - Returns `None` to drop zero-valued `width`/`height`/`max_size` (matching TiTiler's unset semantics).
/// - Returns `Some(Cow::Owned(...))` when Python-spelled numbers are normalized or `padding` is capped at 64.
/// - Returns `Some(Cow::Borrowed(part))` when unchanged.
#[cfg(feature = "pgstac")]
pub(in crate::http) fn normalize_pgstac_part(part: &str) -> Option<std::borrow::Cow<'_, str>> {
    use crate::pgstac_http::query_params::{py_number, py_whole};

    let Some((raw_key, raw_value)) = part.split_once('=') else {
        return Some(std::borrow::Cow::Borrowed(part));
    };
    let key = crate::http::query_key(raw_key);
    let value = percent_decode(raw_value);
    if matches!(key.as_ref(), "width" | "height" | "max_size")
        && py_whole(&value)
        && py_number(&value) == Some(0.0)
    {
        return None;
    }
    let written = match key.as_ref() {
        "tilesize" | "padding" | "items_limit" | "scan_limit" | "time_limit" | "width" | "height" | "max_size"
            if py_whole(&value) =>
        {
            py_number(&value).and_then(|n| {
                let n = if key.as_ref() == "padding" { n.min(64.0) } else { n };
                (n.abs() < 1e15).then(|| format!("{}", n as i64))
            })
        }
        "buffer" => py_number(&value).filter(|n| n.is_finite()).map(|n| format!("{n}")),
        _ => None,
    };
    match written {
        Some(w) if w != value => Some(std::borrow::Cow::Owned(format!("{key}={w}"))),
        _ => Some(std::borrow::Cow::Borrowed(part)),
    }
}
