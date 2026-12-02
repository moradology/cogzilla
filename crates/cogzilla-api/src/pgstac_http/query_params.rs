//! Pure titiler-pgstac query parameter parsing and validation helpers.

use serde_json::{Value, json};

use crate::api::parsing::{QueryErrorKind, QueryParseError};
use super::item_meta::CHECKED_PARAMS;
use super::search_meta::{list_item_links, quote_plus, search_json};
use cogzilla_pgstac::{Lookup, SearchField, SearchLimits, SearchOrder, SearchRecord};

/// Structured parameter validation error (mapped to HTTP 400/404/422 by the HTTP shell).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ParamError {
    #[error("missing required parameter '{0}'")]
    Missing(&'static str),
    #[error("invalid {loc} parameter '{name}': {msg}")]
    Invalid {
        loc: &'static str,
        name: &'static str,
        msg: String,
    },
    #[error("invalid {loc} parameter '{name}': {msg}")]
    Literal {
        loc: &'static str,
        name: &'static str,
        msg: String,
        input: String,
        expected: Option<&'static str>,
    },
    #[error("{0}")]
    BadRequest(String),
    #[error("{0}")]
    Forbidden(String),
    #[error("not found")]
    NotFound,
    #[error("{0}")]
    NotFoundMsg(String),
}

impl ParamError {
    pub fn invalid(loc: &'static str, name: &'static str, msg: impl Into<String>) -> Self {
        Self::Invalid { loc, name, msg: msg.into() }
    }
}

pub fn query_value<'a>(pairs: &'a [(String, String)], key: &str) -> Option<&'a str> {
    pairs.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
}

/// A number as Python reads one from text: space around it and `_` between digits allowed.
pub fn py_number(s: &str) -> Option<f64> {
    let t = s.trim();
    let b = t.as_bytes();
    let between = |i: usize| i > 0 && b[i - 1].is_ascii_digit() && b.get(i + 1).is_some_and(u8::is_ascii_digit);
    if !(0..b.len()).all(|i| b[i] != b'_' || between(i)) {
        return None;
    }
    t.replace('_', "").parse::<f64>().ok()
}

/// A whole number as pydantic reads one from text: [`py_number`]'s spelling, digits only
/// but for a fraction of zeros.
pub fn py_whole(s: &str) -> bool {
    let t = s.trim();
    let digits = t.strip_prefix(['+', '-']).unwrap_or(t);
    let (whole, fraction) = digits.split_once('.').unwrap_or((digits, "0"));
    !whole.is_empty()
        && whole.bytes().all(|c| c.is_ascii_digit() || c == b'_')
        && !fraction.is_empty()
        && fraction.bytes().all(|c| c == b'0')
        && py_number(whole).is_some()
}

/// Strict FastAPI/pydantic boolean spelling.
pub fn parse_bool_strict(s: &str) -> Option<bool> {
    match s.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "t" | "y" | "yes" | "on" => Some(true),
        "false" | "0" | "f" | "n" | "no" | "off" => Some(false),
        _ => None,
    }
}

/// Parse `scan_limit`, `items_limit`, `time_limit`, `exitwhenfull`, and `skipcovered`.
pub fn parse_limits(pairs: &[(String, String)]) -> Result<SearchLimits, ParamError> {
    let mut limits = SearchLimits::default();
    let int = |name: &'static str, max_allowed: i32, slot: &mut i32| -> Result<(), ParamError> {
        if let Some(v) = query_value(pairs, name) {
            let given = v
                .parse::<i32>()
                .ok()
                .filter(|n| *n >= 0)
                .ok_or_else(|| ParamError::invalid("query", name, "Input should be a valid integer"))?;
            if given > max_allowed {
                return Err(ParamError::invalid(
                    "query",
                    name,
                    format!("Input should be less than or equal to {max_allowed}"),
                ));
            }
            if given > 0 {
                *slot = given;
            }
        }
        Ok(())
    };
    int("scan_limit", 100_000, &mut limits.scan_limit)?;
    int("items_limit", 10_000, &mut limits.items_limit)?;
    int("time_limit", 60, &mut limits.time_limit_secs)?;
    let boolean = |name: &'static str, slot: &mut bool| -> Result<(), ParamError> {
        if let Some(v) = query_value(pairs, name) {
            *slot = parse_bool_strict(v)
                .ok_or_else(|| ParamError::invalid("query", name, "Input should be a valid boolean"))?;
        }
        Ok(())
    };
    boolean("exitwhenfull", &mut limits.exitwhenfull)?;
    boolean("skipcovered", &mut limits.skipcovered)?;
    Ok(limits)
}

/// Parse `item_lookup` (`lean` or `geojsonsearch`).
pub fn parse_lookup(pairs: &[(String, String)]) -> Result<Lookup, ParamError> {
    match query_value(pairs, "item_lookup") {
        None => Ok(Lookup::Configured),
        Some("lean") => Ok(Lookup::Lean),
        Some("geojsonsearch") => Ok(Lookup::Reference),
        Some(other) => Err(ParamError::BadRequest(format!(
            "item_lookup '{other}' is not known (use lean or geojsonsearch)"
        ))),
    }
}

/// Parsed raw asset specification: `(name, optional_bidx, optional_expression)`.
pub type RawAssetSpec = (String, Option<Vec<u16>>, Option<String>);

/// Parse only `assets=name|bidx=1,2|expression=...` entries into `(name, indexes, expression)`.
pub fn parse_assets_only_raw(
    pairs: &[(String, String)],
) -> Result<Vec<RawAssetSpec>, ParamError> {
    let bad = |msg: &str| ParamError::invalid("query", "assets", format!("Value error, {msg}"));
    pairs
        .iter()
        .filter(|(k, _)| k == "assets")
        .flat_map(|(_, v)| {
            let whole = v.contains('|');
            v.split(move |c| c == ',' && !whole).filter(|part| !part.is_empty())
        })
        .map(|entry| {
            let (name, options) = entry.split_once('|').map_or((entry, None), |(n, o)| (n, Some(o)));
            if name.is_empty() {
                return Err(ParamError::BadRequest("an asset has no name".into()));
            }
            let mut indexes = None;
            let mut expression = None;
            for option in options.into_iter().flat_map(|o| o.split('|')) {
                let (key, value) = option
                    .split_once('=')
                    .ok_or_else(|| bad("not enough values to unpack (expected 2, got 1)"))?;
                match key {
                    "bidx" => {
                        let parsed: Option<Vec<u16>> =
                            value.split(',').map(|i| i.parse().ok().filter(|b| *b > 0)).collect();
                        indexes = Some(parsed.ok_or_else(|| {
                            bad(&format!("invalid literal for int() with base 10: '{value}'"))
                        })?);
                    }
                    "expression" => expression = Some(value.to_string()),
                    _ => {}
                }
            }
            Ok((name.to_string(), indexes, expression))
        })
        .collect()
}

/// Parse and syntax-validate all `asset_bidx=name|1,2,...` query parameters.
/// Repeated entries for the same asset name have their band lists concatenated in order.
pub fn parse_asset_bidx_entries(
    pairs: &[(String, String)],
) -> Result<Vec<(String, Vec<u16>)>, ParamError> {
    let mut out: Vec<(String, Vec<u16>)> = Vec::new();
    for (_, v) in pairs.iter().filter(|(k, _)| k == "asset_bidx") {
        let Some((raw_name, raw_bands)) = v.split_once('|') else {
            return Err(ParamError::BadRequest(format!(
                "invalid asset_bidx={v}: expected asset_bidx=name|1,2,3"
            )));
        };
        let name = raw_name.trim();
        let mut bands = Vec::new();
        for part in raw_bands.split(',') {
            match part.trim().parse::<u16>() {
                Ok(0) | Err(_) => {
                    return Err(ParamError::BadRequest(format!(
                        "invalid asset_bidx={v}: expected positive integer band indices in asset_bidx"
                    )));
                }
                Ok(b) => bands.push(b),
            }
        }
        if name.is_empty() {
            return Err(ParamError::BadRequest(format!(
                "invalid asset_bidx={v}: an asset has no name"
            )));
        }
        if let Some((_, existing)) = out.iter_mut().find(|(n, _)| n == name) {
            existing.extend(bands);
        } else {
            out.push((name.to_string(), bands));
        }
    }
    Ok(out)
}

/// Parse and syntax-validate top-level `bidx` / `indexes` query parameters.
fn parse_top_bidx(pairs: &[(String, String)]) -> Result<Option<Vec<u16>>, ParamError> {
    let mut out = Vec::new();
    for (k, v) in pairs.iter().filter(|(k, _)| matches!(k.as_str(), "bidx" | "indexes")) {
        for part in v.split(',') {
            match part.trim().parse::<u16>() {
                Ok(0) => {
                    return Err(ParamError::BadRequest(format!(
                        "invalid {k}={v}: band indices are 1-based (>= 1)"
                    )));
                }
                Ok(b) => out.push(b),
                Err(_) => {
                    return Err(ParamError::BadRequest(format!(
                        "invalid {k}={v}: expected positive integer band indices"
                    )));
                }
            }
        }
    }
    Ok((!out.is_empty()).then_some(out))
}

/// Parse `assets=name|bidx=1,2|expression=...` entries into `(name, indexes, expression)`,
/// merging `asset_bidx=name|1,2` and top-level `bidx=1,2` into each asset's band selection
/// (precedence: inline `|bidx=` > `asset_bidx` > `bidx`).
/// Rejects `asset_bidx` entries whose asset name is not among the requested `assets` with HTTP 400.
pub fn parse_assets_raw(
    pairs: &[(String, String)],
) -> Result<Vec<RawAssetSpec>, ParamError> {
    let mut specs = parse_assets_only_raw(pairs)?;
    let by_name = parse_asset_bidx_entries(pairs)?;
    let top_bidx = parse_top_bidx(pairs)?;
    if specs.is_empty() {
        return Ok(specs);
    }
    for (name, _) in &by_name {
        if !specs.iter().any(|(a, _, _)| a == name) {
            return Err(ParamError::BadRequest(format!(
                "asset_bidx references unknown asset '{name}' (not in requested assets)"
            )));
        }
    }
    for (name, indexes, _) in &mut specs {
        if indexes.is_none() {
            if let Some((_, bands)) = by_name.iter().find(|(n, _)| n == name) {
                *indexes = Some(bands.clone());
            } else if let Some(ref bidx) = top_bidx {
                *indexes = Some(bidx.clone());
            }
        }
    }
    Ok(specs)
}

/// The bands each `assets` entry chooses, in `parse_assets_raw`'s order.
pub fn entry_selections(pairs: &[(String, String)]) -> Vec<Option<Vec<u16>>> {
    let by_name: Vec<(String, Vec<u16>)> = pairs
        .iter()
        .filter(|(k, _)| k == "asset_bidx")
        .filter_map(|(_, v)| {
            let (name, bands) = v.split_once('|')?;
            Some((name.trim().to_string(), bands.split(',').filter_map(|b| b.trim().parse().ok()).collect()))
        })
        .collect();
    let top_bidx: Vec<u16> = pairs
        .iter()
        .filter(|(k, _)| matches!(k.as_str(), "bidx" | "indexes"))
        .flat_map(|(_, v)| v.split(','))
        .filter_map(|b| b.trim().parse::<u16>().ok().filter(|n| *n > 0))
        .collect();
    pairs
        .iter()
        .filter(|(k, _)| k == "assets")
        .flat_map(|(_, v)| {
            let whole = v.contains('|');
            v.split(move |c| c == ',' && !whole).filter(|part| !part.is_empty())
        })
        .map(|entry| {
            let mut options = entry.split('|');
            let name = options.next().unwrap_or_default();
            let own = options
                .filter_map(|o| o.strip_prefix("bidx=").or_else(|| o.strip_prefix("indexes=")))
                .next_back()
                .map(|bands| bands.split(',').filter_map(|b| b.trim().parse().ok()).collect::<Vec<u16>>());
            own.or_else(|| {
                let of_it: Vec<u16> = by_name.iter().filter(|(n, _)| n == name).flat_map(|(_, b)| b.clone()).collect();
                (!of_it.is_empty()).then_some(of_it)
            })
            .or_else(|| (!top_bidx.is_empty()).then(|| top_bidx.clone()))
        })
        .collect()
}

/// Extract the parameter name from a typed shared-parser error.
pub fn error_parameter(e: &QueryParseError) -> Option<&str> {
    e.param_name()
}

/// Whether the shared parser's complaint is about something pgSTAC routes read themselves.
pub fn own_error(e: &QueryParseError) -> bool {
    match e.kind {
        QueryErrorKind::UnsupportedPixelSelection
        | QueryErrorKind::EmptyColormap
        | QueryErrorKind::InvalidAssetBidx => true,
        QueryErrorKind::InvalidValue | QueryErrorKind::UnsupportedParam => {
            matches!(
                e.param_name(),
                Some("reproject" | "resampling" | "asset_as_band" | "histogram_bins")
            )
        }
        QueryErrorKind::UnsupportedAlgorithm
        | QueryErrorKind::UnsupportedTms
        | QueryErrorKind::InvalidRange => false,
    }
}

/// Whether the shared parser's complaint is about `width` or `height`.
pub fn own_size_error(e: &QueryParseError) -> bool {
    matches!(e.param_name(), Some("width" | "height"))
}

/// The request's `expression`, under any alias (`expression`, `expr`, `index`).
pub fn request_expression(pairs: &[(String, String)]) -> Option<&str> {
    pairs
        .iter()
        .rev()
        .find(|(k, _)| matches!(k.as_str(), "expression" | "expr" | "index"))
        .map(|(_, v)| v.as_str())
}

/// Parse `{lon},{lat}` after percent-decoding.
pub fn parse_point_coords(decoded: &str) -> Result<(f64, f64), ParamError> {
    let (x, y) = decoded.split_once(',').ok_or(ParamError::NotFound)?;
    match (x.trim().parse::<f64>(), y.trim().parse::<f64>()) {
        (Ok(x), Ok(y)) if x.is_finite() && y.is_finite() => Ok((x, y)),
        _ => Err(ParamError::invalid("path", "lon,lat", "Input should be two numbers, as lon,lat")),
    }
}

/// Parse a GeoJSON Feature or FeatureCollection body into `(features, is_single)`.
pub fn parse_feature_or_fc(body: Option<&[u8]>) -> Result<(Vec<Value>, bool), ParamError> {
    parse_feature_or_fc_capped(body, 0)
}

/// Parse a GeoJSON Feature or FeatureCollection body into `(features, is_single)`, rejecting
/// collections exceeding `max_features` (when `max_features > 0`) before cloning features.
pub fn parse_feature_or_fc_capped(
    body: Option<&[u8]>,
    max_features: usize,
) -> Result<(Vec<Value>, bool), ParamError> {
    let bad = || ParamError::invalid("body", "body", "Input should be a GeoJSON Feature or FeatureCollection");
    let Some(geojson) = body.and_then(|b| serde_json::from_slice::<Value>(b).ok()) else {
        return Err(bad());
    };
    let is_feature = |v: &Value| v.get("type").and_then(Value::as_str) == Some("Feature") && v.get("geometry").is_some();
    match geojson.get("type").and_then(Value::as_str) {
        Some("Feature") if is_feature(&geojson) => Ok((vec![geojson], true)),
        Some("FeatureCollection") => match geojson.get("features").and_then(Value::as_array) {
            Some(list) if max_features > 0 && list.len() > max_features => Err(ParamError::BadRequest(format!(
                "FeatureCollection exceeds max {max_features} features (got {})",
                list.len()
            ))),
            Some(list) if list.iter().all(is_feature) => Ok((list.clone(), false)),
            _ => Err(bad()),
        },
        _ => Err(bad()),
    }
}

/// Extract the original posted geometries from an optional pre-reprojection GeoJSON body.
pub fn extract_posted_geometries(as_posted: Option<&[u8]>) -> Vec<Value> {
    match as_posted.and_then(|b| serde_json::from_slice::<Value>(b).ok()) {
        Some(mut doc) => match doc.get_mut("features").and_then(Value::as_array_mut) {
            Some(list) => list.iter_mut().map(|f| f["geometry"].take()).collect(),
            None => vec![doc["geometry"].take()],
        },
        None => Vec::new(),
    }
}

/// Check if an image format extension is known to titiler-pgstac routes.
pub fn is_known_format(ext: &str) -> bool {
    matches!(ext, "png" | "npy" | "tif" | "tiff" | "jpeg" | "jpg" | "jp2" | "webp" | "pngraw" | "bin" | "raw" | "f32")
}

/// Validate `tilesize`, `padding`, and `buffer` query parameters (> 0, whole for tilesize/padding).
pub fn tile_bounds_error(pairs: &[(String, String)]) -> Option<ParamError> {
    for key in ["tilesize", "padding", "buffer"] {
        let Some((_, value)) = pairs.iter().rev().find(|(k, _)| k == key) else {
            continue;
        };
        let positive = py_number(value).is_some_and(|n| n > 0.0);
        let wrong = match key {
            "tilesize" | "padding" => (!(py_whole(value) && positive)).then_some("Input should be a whole number greater than 0"),
            "buffer" => (!positive).then_some("Input should be a number greater than 0"),
            _ => None,
        };
        if let Some(msg) = wrong {
            return Some(ParamError::invalid("query", key, msg));
        }
    }
    None
}

/// Normalize Python-spelled numbers in `raw_query` and drop zero `width`/`height`/`max_size`.
pub fn plain_numbers(
    raw_query: &str,
    query_key: impl Fn(&str) -> String,
    percent_decode: impl Fn(&str) -> String,
) -> String {
    let plain = |part: &str| -> Option<String> {
        let (key, value) = part.split_once('=')?;
        let key = query_key(key);
        let value = percent_decode(value);
        let written = match key.as_str() {
            "tilesize" | "padding" | "items_limit" | "scan_limit" | "time_limit" | "width" | "height" | "max_size"
                if py_whole(&value) =>
            {
                let n = py_number(&value)?;
                let n = if key == "padding" { n.min(64.0) } else { n };
                (n.abs() < 1e15).then(|| format!("{}", n as i64))?
            }
            "buffer" => py_number(&value).filter(|n| n.is_finite()).map(|n| format!("{n}"))?,
            _ => return None,
        };
        (written != value).then(|| format!("{key}={written}"))
    };
    let unset = |part: &str| {
        part.split_once('=').is_some_and(|(key, value)| {
            let decoded = percent_decode(value);
            matches!(query_key(key).as_str(), "width" | "height" | "max_size")
                && py_whole(&decoded)
                && py_number(&decoded) == Some(0.0)
        })
    };
    raw_query
        .split('&')
        .filter(|part| !unset(part))
        .map(|part| plain(part).unwrap_or_else(|| part.to_string()))
        .collect::<Vec<_>>()
        .join("&")
}

/// Raw part-size fields `(max_size, width, height, exact)` parsed from a path segment.
pub type RawPathPartSize = (Option<u32>, Option<u32>, Option<u32>, bool);

/// Raw part-size query dimensions `(width, height, max_size)`.
pub type RawQueryPartSize = (Option<u32>, Option<u32>, Option<u32>);

/// Parse `{width}x{height}[.{format}]` into `(exact_or_query_dims, ext)`.
/// Returns `(max_size, width, height, exact)` tuple fields to avoid coupling `PartSize`.
pub fn parse_path_size<'a>(
    dims: &'a str,
    pairs: &[(String, String)],
) -> Result<(RawPathPartSize, Option<&'a str>), ParamError> {
    let (sides, ext) = match dims.split_once('.') {
        Some((sides, ext)) => (sides, Some(ext)),
        None => (dims, None),
    };
    let (w, h) = sides.split_once('x').ok_or(ParamError::NotFound)?;
    let (Ok(w), Ok(h)) = (w.parse::<u32>(), h.parse::<u32>()) else {
        return Err(ParamError::invalid("path", "width", "Input should be a valid integer"));
    };
    if w > 4096 || h > 4096 {
        return Err(ParamError::NotFound);
    }
    let size = match (w, h) {
        (0, 0) => {
            let max_size = query_value(pairs, "max_size").and_then(|v| v.parse::<u32>().ok()).filter(|n| *n > 0);
            (max_size, None, None, false)
        }
        (w, 0) => (None, Some(w), None, false),
        (0, h) => (None, None, Some(h), false),
        (w, h) => (None, Some(w), Some(h), true),
    };
    Ok((size, ext))
}

/// Maximum `width` / `height` accepted on pgSTAC part/statistics query parameters (matches `parse_ext.rs`).
pub const MAX_PART_DIMENSION: u32 = 4096;

/// Parse `width`, `height`, and `max_size` from query pairs.
pub fn parse_part_size_from_query(
    pairs: &[(String, String)],
) -> Result<RawQueryPartSize, ParamError> {
    let int = |name: &'static str, max: Option<u32>| -> Result<Option<u32>, ParamError> {
        match query_value(pairs, name) {
            None => Ok(None),
            Some(v) => {
                let n = v
                    .parse::<u32>()
                    .ok()
                    .filter(|n| *n > 0)
                    .ok_or_else(|| ParamError::invalid("query", name, "Input should be a valid integer"))?;
                if let Some(hi) = max
                    && n > hi
                {
                    return Err(ParamError::invalid(
                        "query",
                        name,
                        format!("Input should be less than or equal to {hi}"),
                    ));
                }
                Ok(Some(n))
            }
        }
    };
    let (width, height) = (int("width", Some(MAX_PART_DIMENSION))?, int("height", Some(MAX_PART_DIMENSION))?);
    let max_size = if width.is_some() || height.is_some() { None } else { int("max_size", None)? };
    Ok((max_size, width, height))
}

/// Where a `bbox` or `feature` image samples its box (returns `None` when native resolution is used).
pub fn sample_grid_for_part(
    exact: Option<(u32, u32)>,
    width: Option<u32>,
    height: Option<u32>,
    max_size: Option<u32>,
    bbox: [f64; 4],
) -> Option<cogzilla_pgstac::SampleGrid> {
    let ratio = (bbox[3] - bbox[1]) / (bbox[2] - bbox[0]);
    if !(ratio.is_finite() && ratio > 0.0) {
        return None;
    }
    let scaled = |side: u32, by: f64| (f64::from(side) * by - 1e-6).ceil().clamp(1.0, f64::from(u32::MAX)) as u32;
    let (w, h) = match (exact, width, height, max_size) {
        (Some((w, h)), _, _, _) | (None, Some(w), Some(h), _) => (w, h),
        (None, Some(w), None, _) => (w, scaled(w, ratio)),
        (None, None, Some(h), _) => (scaled(h, 1.0 / ratio), h),
        (None, None, None, Some(m)) if ratio > 1.0 => (scaled(m, 1.0 / ratio), m),
        (None, None, None, Some(m)) => (m, scaled(m, ratio)),
        _ => return None,
    };
    cogzilla_pgstac::SampleGrid::for_image(w, h, false)
}

/// Validate `f` for tileset / tilesets endpoints (`html` or `json`).
pub fn validate_tileset_format(pairs: &[(String, String)]) -> Option<ParamError> {
    let f = query_value(pairs, "f").filter(|f| !matches!(*f, "html" | "json"))?;
    Some(ParamError::Literal {
        loc: "query",
        name: "f",
        msg: "Input should be 'html' or 'json'".into(),
        input: f.to_string(),
        expected: Some("'html' or 'json'"),
    })
}

/// Validate `colormap_name` (lowercase and known).
pub fn validate_colormap_name(
    pairs: &[(String, String)],
    is_known: impl Fn(&str) -> bool,
) -> Option<ParamError> {
    let name = query_value(pairs, "colormap_name")?;
    (!is_known(name) || name.chars().any(char::is_uppercase)).then(|| ParamError::Literal {
        loc: "query",
        name: "colormap_name",
        msg: "Input should be the name of a colour map (see /colorMaps)".into(),
        input: name.to_string(),
        expected: None,
    })
}

/// Validate FastAPI picture query parameters before rendering or describing a mosaic.
pub fn validate_render_query(
    pairs: &[(String, String)],
    is_valid_resample: impl Fn(&str, &str) -> bool,
    is_valid_selection: impl Fn(&str) -> bool,
    is_valid_formula: impl Fn(&str) -> bool,
    is_valid_algorithm: impl Fn(&str) -> bool,
    is_valid_colormap: impl Fn(&str) -> bool,
) -> Option<ParamError> {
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
    if let Some(err) = validate_colormap_name(pairs, is_valid_colormap) {
        return Some(err);
    }
    for (key, value) in pairs {
        let wrong = match key.as_str() {
            "rescale" => {
                let pair = |v: &Value| {
                    v.as_array().is_some_and(|a| a.len() == 2 && a.iter().all(Value::is_number))
                };
                let good = if value.trim_start().starts_with('[') {
                    serde_json::from_str::<Value>(value).is_ok_and(|v| {
                        pair(&v) || v.as_array().is_some_and(|a| !a.is_empty() && a.iter().all(pair))
                    })
                } else {
                    let parts: Vec<&str> = value.split(',').collect();
                    parts.len() == 2 && parts.iter().all(|p| py_number(p).is_some())
                };
                (!good).then_some(("rescale", "Input should be a range, as min,max"))
            }
            "resampling" => (!is_valid_resample("resampling", value))
                .then_some(("resampling", "Input should be a resampling method")),
            "reproject" => (!is_valid_resample("reproject", value))
                .then_some(("reproject", "Input should be a resampling method")),
            "pixel_selection" => (!is_valid_selection(value))
                .then_some(("pixel_selection", "Input should be a pixel selection method")),
            "color_formula" => (value.is_empty()
                || value.starts_with(char::is_whitespace)
                || (!is_valid_formula(value)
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
            "algorithm" => (!is_valid_algorithm(value))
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

/// Map a typed shared-parser complaint to 422 (for FastAPI-checked params) or 400.
pub fn classify_parse_error(e: &QueryParseError) -> ParamError {
    if e.is_invalid_value()
        && let Some(name) = e.param_name()
        && let Some(&static_name) = CHECKED_PARAMS.iter().find(|&&c| c == name)
    {
        let msg = if static_name.ends_with("crs") {
            "Value error, invalid CRS format"
        } else {
            "Input should be a valid value"
        };
        ParamError::invalid("query", static_name, msg)
    } else {
        ParamError::BadRequest(e.message.clone())
    }
}

/// Reject band math expressions referencing asset names (`b1..bn` only).
pub fn check_expression_names(expr_raw: Option<&str>, names: &[String]) -> Result<(), ParamError> {
    if let Some(expression) = expr_raw {
        let words = expression.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'));
        if let Some(name) = words.filter(|w| !w.is_empty()).find(|w| names.iter().any(|n| n == w)) {
            return Err(ParamError::BadRequest(format!("Invalid band/asset name '{name}'")));
        }
    }
    Ok(())
}

/// Parse WebMercator `(z, x, y)` path segments; `Ok(None)` means out-of-grid (204).
pub fn parse_zxy_raw(zs: &str, xs: &str, y: u32) -> Result<Option<(u8, u32, u32)>, ParamError> {
    let bad = |name: &'static str| ParamError::invalid("path", name, "Input should be a valid integer");
    let z = zs.parse::<u32>().map_err(|_| bad("z"))?;
    let x = xs.parse::<u32>().map_err(|_| bad("x"))?;
    if z > 30 || (x as u64) >= (1u64 << z) || (y as u64) >= (1u64 << z) {
        return Ok(None);
    }
    Ok(Some((z as u8, x, y)))
}

/// Validate a path format extension (returns 422 `ParamError` when unknown).
pub fn validate_format_ext(ext: Option<&str>) -> Option<ParamError> {
    ext.filter(|e| !e.is_empty() && !is_known_format(e)).map(|_| {
        ParamError::invalid(
            "path",
            "format",
            "Input should be 'png', 'npy', 'tif', 'tiff', 'jpeg', 'jpg', 'jp2', 'webp' or 'pngraw'",
        )
    })
}

/// Parsed raw statistics query parameters before constructing `cogzilla_zonal::StatsOptions`.
#[derive(Debug, Clone)]
pub struct RawStatsParams {
    pub categorical: bool,
    pub categories: Vec<f64>,
    pub percentiles: Vec<i64>,
    pub histogram_bins_raw: Option<String>,
    pub histogram_range_raw: Option<String>,
    pub cover_scale: usize,
}

/// Parse TiTiler's statistics query parameters (`categorical`, `c`, `p`, `histogram_bins`, `histogram_range`, `cover_scale`).
pub fn parse_raw_stats_params(pairs: &[(String, String)]) -> Result<RawStatsParams, ParamError> {
    let categorical = match query_value(pairs, "categorical") {
        None => false,
        Some(v) => parse_bool_strict(v)
            .ok_or_else(|| ParamError::invalid("query", "categorical", "Input should be a valid boolean"))?,
    };
    let all = |name: &'static str| pairs.iter().filter(move |(k, _)| k == name).map(|(_, v)| v.as_str());
    let mut categories = Vec::new();
    for v in all("c") {
        let c = v
            .parse::<f64>()
            .ok()
            .filter(|c| c.is_finite())
            .ok_or_else(|| ParamError::invalid("query", "c", "Input should be a valid number"))?;
        categories.push(c);
    }
    let percentiles: Result<Vec<i64>, ParamError> = all("p")
        .map(|v| {
            v.parse::<i64>()
                .ok()
                .filter(|p| (0..=100).contains(p))
                .ok_or_else(|| ParamError::invalid("query", "p", "Input should be a valid integer"))
        })
        .collect();
    let percentiles = percentiles?;
    let histogram_bins_raw = if let Some(v) = query_value(pairs, "histogram_bins") {
        if !v.split(',').all(|p| p.parse::<u32>().is_ok()) {
            return Err(ParamError::invalid(
                "query",
                "histogram_bins",
                r"String should match pattern '^\d+(,\d+)*$'",
            ));
        }
        Some(v.to_string())
    } else {
        None
    };
    let histogram_range_raw = query_value(pairs, "histogram_range").map(str::to_string);
    let cover_scale = match query_value(pairs, "cover_scale") {
        None => 10,
        Some(v) => v
            .parse::<usize>()
            .ok()
            .filter(|n| (1..=1000).contains(n))
            .ok_or_else(|| {
                ParamError::invalid("query", "cover_scale", "Input should be an integer from 1 to 1000")
            })?,
    };
    Ok(RawStatsParams {
        categorical,
        categories,
        percentiles,
        histogram_bins_raw,
        histogram_range_raw,
        cover_scale,
    })
}

/// Parsed `GET /searches/list` parameters: `(limit, offset, sortby, metadata_filters)`.
pub type ListSearchesQuery = (i64, i64, Vec<SearchOrder>, Vec<(String, String)>);

/// Parse `GET /searches/list` query parameters (`limit`, `offset`, `sortby`, and metadata filters).
pub fn parse_list_searches_query(
    pairs: &[(String, String)],
) -> Result<ListSearchesQuery, ParamError> {
    let limit = match query_value(pairs, "limit").map(str::parse::<i64>) {
        None => 10,
        Some(Ok(n)) if (1..=1000).contains(&n) => n,
        Some(_) => {
            return Err(ParamError::invalid(
                "query",
                "limit",
                "Input should be between 1 and 1000",
            ));
        }
    };
    let offset = match query_value(pairs, "offset").map(str::parse::<i64>) {
        None => 0,
        Some(Ok(n)) if n >= 0 => n,
        Some(_) => {
            return Err(ParamError::invalid(
                "query",
                "offset",
                "Input should be greater than or equal to 0",
            ));
        }
    };
    let mut order = Vec::new();
    for spec in query_value(pairs, "sortby")
        .unwrap_or("")
        .split(',')
        .map(str::trim_start)
        .filter(|s| !s.is_empty())
    {
        let (descending, field) = match spec.as_bytes()[0] {
            b'-' => (true, &spec[1..]),
            b'+' => (false, &spec[1..]),
            _ => (false, spec),
        };
        let field = match field {
            "lastused" => SearchField::LastUsed,
            "usecount" => SearchField::UseCount,
            other => SearchField::Metadata(other.to_string()),
        };
        order.push(SearchOrder { field, descending });
    }
    if order.len() > 64 {
        return Err(ParamError::invalid(
            "query",
            "sortby",
            "sortby takes at most 64 fields",
        ));
    }
    let mut wanted: Vec<(String, String)> = Vec::new();
    for (k, v) in pairs {
        if matches!(
            k.to_ascii_lowercase().as_str(),
            "limit" | "offset" | "properties" | "sortby"
        ) {
            continue;
        }
        match wanted.iter_mut().find(|(seen, _)| seen == k) {
            Some(slot) => slot.1 = v.clone(),
            None => wanted.push((k.clone(), v.clone())),
        }
    }
    Ok((limit, offset, order, wanted))
}

/// Build the JSON body for `GET /searches/list`.
pub fn build_list_searches_response(
    host: &str,
    pairs: &[(String, String)],
    limit: i64,
    offset: i64,
    searches: &[SearchRecord],
    matched: i64,
) -> Value {
    let page_url = |off: i64| {
        let mut params: Vec<(String, String)> = Vec::with_capacity(pairs.len() + 2);
        for (k, v) in pairs {
            match params.iter_mut().find(|(seen, _)| seen == k) {
                Some(slot) => slot.1 = v.clone(),
                None => params.push((k.clone(), v.clone())),
            }
        }
        for (k, v) in [("limit", limit.to_string()), ("offset", off.to_string())] {
            match params.iter_mut().find(|(seen, _)| seen == k) {
                Some(slot) => slot.1 = v,
                None => params.push((k.to_string(), v)),
            }
        }
        let query: Vec<String> = params
            .iter()
            .map(|(k, v)| format!("{}={}", quote_plus(k), quote_plus(v)))
            .collect();
        format!("{host}/searches/list?{}", query.join("&"))
    };
    let returned = searches.len() as i64;
    let mut links = vec![json!({ "href": page_url(offset), "rel": "self" })];
    if returned < matched {
        links.push(json!({ "href": page_url(offset + returned), "rel": "next" }));
    }
    if offset > 0 {
        links.push(json!({ "href": page_url((offset - limit).max(0)), "rel": "prev" }));
    }
    let entries: Vec<Value> = searches
        .iter()
        .map(|rec| json!({ "search": search_json(rec), "links": list_item_links(host, &rec.hash) }))
        .collect();
    json!({
        "searches": entries,
        "links": links,
        "context": { "returned": searches.len(), "limit": limit, "matched": matched }
    })
}

#[cfg(test)]
mod param_error_tests {
    use super::*;

    #[test]
    fn param_error_implements_std_error_and_display() {
        fn into_boxed(e: ParamError) -> Result<(), Box<dyn std::error::Error>> {
            Err(e)?;
            Ok(())
        }

        let err = into_boxed(ParamError::Missing("assets")).unwrap_err();
        assert!(err.to_string().contains("assets"));

        let err2 = into_boxed(ParamError::invalid("query", "limit", "too large")).unwrap_err();
        assert!(err2.to_string().contains("limit"));
        assert!(err2.to_string().contains("too large"));

        assert_eq!(ParamError::NotFound.to_string(), "not found");
        assert_eq!(cogzilla_pgstac::Lookup::default(), cogzilla_pgstac::Lookup::Configured);
    }

    #[test]
    fn parse_feature_or_fc_capped_rejects_oversized_fc() {
        let feat = json!({"type": "Feature", "geometry": {"type": "Point", "coordinates": [0.0, 0.0]}, "properties": {}});
        let fc = json!({"type": "FeatureCollection", "features": [feat.clone(), feat.clone(), feat]});
        let bytes = serde_json::to_vec(&fc).unwrap();

        let (feats, single) = parse_feature_or_fc_capped(Some(&bytes), 3).unwrap();
        assert_eq!(feats.len(), 3);
        assert!(!single);

        let err = parse_feature_or_fc_capped(Some(&bytes), 2).unwrap_err();
        assert!(matches!(err, ParamError::BadRequest(ref msg) if msg.contains("max 2 features") && msg.contains("got 3")));

        // 0 means unlimited
        assert_eq!(parse_feature_or_fc_capped(Some(&bytes), 0).unwrap().0.len(), 3);
    }

    #[test]
    fn parse_part_size_from_query_rejects_width_height_over_4096() {
        let pairs = |k: &str, v: &str| vec![(k.to_string(), v.to_string())];
        assert_eq!(parse_part_size_from_query(&pairs("width", "4096")).unwrap(), (None, Some(4096), None));
        assert_eq!(parse_part_size_from_query(&pairs("height", "4096")).unwrap(), (None, None, Some(4096)));

        for key in ["width", "height"] {
            let err = parse_part_size_from_query(&pairs(key, "4097")).unwrap_err();
            assert!(
                matches!(err, ParamError::Invalid { loc: "query", name, ref msg } if name == key && msg.contains("4096")),
                "expected 4096 bound error for {key}=4097, got {err:?}"
            );
            let err_big = parse_part_size_from_query(&pairs(key, "100000")).unwrap_err();
            assert!(matches!(err_big, ParamError::Invalid { loc: "query", name, .. } if name == key));
        }
    }

    #[test]
    fn typed_parse_error_classification_is_message_invariant() {
        // Rewording error messages must never change parameter attribution, own-error routing,
        // or 422 vs 400 classification.
        let width_err = QueryParseError::invalid_value("width", "totally reworded width failure");
        let cover_err = QueryParseError::with_kind(
            "cover_scale",
            QueryErrorKind::UnsupportedParam,
            "completely different cover_scale wording",
        );
        let ps_err = QueryParseError::with_kind(
            "pixel_selection",
            QueryErrorKind::UnsupportedPixelSelection,
            "reworded selection complaint",
        );
        let empty_cm = QueryParseError::with_kind(
            "colormap",
            QueryErrorKind::EmptyColormap,
            "reworded empty colormap",
        );
        let bad_cm = QueryParseError::invalid_value("colormap", "reworded bad colormap");
        let asset_bidx = QueryParseError::with_kind(
            "assets",
            QueryErrorKind::InvalidAssetBidx,
            "reworded pipe bidx failure without suffix",
        );
        let asset_other = QueryParseError::invalid_value("assets", "reworded other asset failure");
        let as_band = QueryParseError::invalid_value("asset_as_band", "reworded bool failure");
        let nodata_tricky = QueryParseError::invalid_value(
            "nodata",
            "invalid width=3 histogram_bins in |bidx= unsupported pixel_selection",
        );
        let dst_crs = QueryParseError::invalid_value("dst_crs", "reworded crs failure");
        let unsupported_nodata = QueryParseError::with_kind(
            "nodata",
            QueryErrorKind::UnsupportedParam,
            "reworded unsupported nodata",
        );

        assert_eq!(error_parameter(&width_err), Some("width"));
        assert_eq!(error_parameter(&cover_err), Some("cover_scale"));
        assert_eq!(error_parameter(&ps_err), Some("pixel_selection"));

        assert!(own_error(&ps_err));
        assert!(own_error(&empty_cm));
        assert!(!own_error(&bad_cm));
        assert!(own_error(&as_band));
        assert!(own_error(&asset_bidx));
        assert!(!own_error(&asset_other));
        assert!(!own_error(&nodata_tricky));

        assert!(own_size_error(&width_err));
        assert!(own_size_error(&QueryParseError::invalid_value("height", "reworded")));
        assert!(!own_size_error(&nodata_tricky));

        assert!(matches!(
            classify_parse_error(&dst_crs),
            ParamError::Invalid { loc: "query", name: "dst_crs", ref msg } if msg.contains("CRS")
        ));
        assert!(matches!(
            classify_parse_error(&nodata_tricky),
            ParamError::Invalid { loc: "query", name: "nodata", ref msg } if msg == "Input should be a valid value"
        ));
        assert!(matches!(
            classify_parse_error(&unsupported_nodata),
            ParamError::BadRequest(ref msg) if msg == "reworded unsupported nodata"
        ));
    }
}
