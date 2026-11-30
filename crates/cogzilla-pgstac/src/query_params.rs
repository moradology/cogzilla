//! Pure titiler-pgstac query parameter parsing and validation helpers.

use serde_json::Value;

use crate::{Lookup, SearchLimits};

/// Structured parameter validation error (mapped to HTTP 400/404/422 by the HTTP shell).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParamError {
    Invalid {
        loc: &'static str,
        name: &'static str,
        msg: String,
    },
    BadRequest(String),
    NotFound,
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

/// Parse `assets=name|bidx=1,2|expression=...` entries into `(name, indexes, expression)`.
#[allow(clippy::type_complexity)]
pub fn parse_assets_raw(
    pairs: &[(String, String)],
) -> Result<Vec<(String, Option<Vec<u16>>, Option<String>)>, ParamError> {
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
        })
        .collect()
}

/// Extract the parameter name from a shared-parser error string.
pub fn error_parameter(e: &str) -> Option<&str> {
    if let Some(rest) = e.strip_prefix("invalid ") {
        return rest.split_once('=').map(|(name, _)| name);
    }
    e.strip_prefix("parameter '")?.split_once('\'').map(|(name, _)| name)
}

/// Whether the shared parser's complaint is about something pgSTAC routes read themselves.
pub fn own_error(e: &str) -> bool {
    if e.starts_with("unsupported pixel_selection") || e.starts_with("invalid colormap=:") {
        return true;
    }
    match error_parameter(e) {
        Some("reproject" | "resampling" | "asset_as_band" | "histogram_bins") => true,
        Some("assets") => e.ends_with("in |bidx="),
        _ => false,
    }
}

/// Whether the shared parser's complaint is about `width` or `height`.
pub fn own_size_error(e: &str) -> bool {
    matches!(error_parameter(e), Some("width" | "height"))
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
    let bad = || ParamError::invalid("body", "body", "Input should be a GeoJSON Feature or FeatureCollection");
    let Some(geojson) = body.and_then(|b| serde_json::from_slice::<Value>(b).ok()) else {
        return Err(bad());
    };
    let is_feature = |v: &Value| v.get("type").and_then(Value::as_str) == Some("Feature") && v.get("geometry").is_some();
    match geojson.get("type").and_then(Value::as_str) {
        Some("Feature") if is_feature(&geojson) => Ok((vec![geojson], true)),
        Some("FeatureCollection") => match geojson.get("features").and_then(Value::as_array) {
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

/// Parse `{width}x{height}[.{format}]` into `(exact_or_query_dims, ext)`.
/// Returns `(max_size, width, height, exact)` tuple fields to avoid coupling `PartSize`.
#[allow(clippy::type_complexity)]
pub fn parse_path_size<'a>(
    dims: &'a str,
    pairs: &[(String, String)],
) -> Result<((Option<u32>, Option<u32>, Option<u32>, bool), Option<&'a str>), ParamError> {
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

/// Parse `width`, `height`, and `max_size` from query pairs.
pub fn parse_part_size_from_query(
    pairs: &[(String, String)],
) -> Result<(Option<u32>, Option<u32>, Option<u32>), ParamError> {
    let int = |name: &'static str| -> Result<Option<u32>, ParamError> {
        match query_value(pairs, name) {
            None => Ok(None),
            Some(v) => v
                .parse::<u32>()
                .ok()
                .filter(|n| *n > 0)
                .map(Some)
                .ok_or_else(|| ParamError::invalid("query", name, "Input should be a valid integer")),
        }
    };
    let (width, height) = (int("width")?, int("height")?);
    let max_size = if width.is_some() || height.is_some() { None } else { int("max_size")? };
    Ok((max_size, width, height))
}

/// Where a `bbox` or `feature` image samples its box (returns `None` when native resolution is used).
pub fn sample_grid_for_part(
    exact: Option<(u32, u32)>,
    width: Option<u32>,
    height: Option<u32>,
    max_size: Option<u32>,
    bbox: [f64; 4],
) -> Option<crate::SampleGrid> {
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
    crate::SampleGrid::for_image(w, h, false)
}
