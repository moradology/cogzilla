//! Transport-agnostic query/path/extension/TileJSON parsers and route query validator
//! for `cogzilla-api` HTTP handlers and tile-cache key normalization.

use cogzilla_tiler::Selection;

use cogzilla_tiler::{ResampleMode, TilerError};

/// Called only for a supplied query key. Failed numeric coercion is not omission.
pub(crate) fn tile_buffer(
    value: Option<f64>,
    allow_zero: bool,
) -> Result<cogzilla_tiler::TileBuffer, &'static str> {
    let value = value.ok_or("expected a finite number")?;
    cogzilla_tiler::TileBuffer::parse_f64(Some(value), allow_zero)
}

pub fn percent_decode(input: &str) -> String {
    percent_decode_opts(input, true)
}

/// A query key as Starlette reads it: percent-decoded (`dst%5Fcrs` is `dst_crs`), borrowed
/// when there is nothing to decode.
pub fn query_key(k: &str) -> std::borrow::Cow<'_, str> {
    if k.contains('%') {
        std::borrow::Cow::Owned(percent_decode(k))
    } else {
        std::borrow::Cow::Borrowed(k)
    }
}

pub fn percent_decode_opts(input: &str, plus_as_space: bool) -> String {
    cogzilla_tiler::text::percent_decode_lossy(input, plus_as_space)
}

/// Parse an unsigned integer string, also accepting integer-valued decimal strings such as
/// `"256.0"` or `"12.0"` (matching TiTiler / Pydantic coercion).
pub fn parse_u32_like(s: &str) -> Option<u32> {
    let t = s.trim();
    if let Ok(v) = t.parse::<u32>() {
        return Some(v);
    }
    if t.contains('.')
        && let Ok(f) = t.parse::<f64>()
        && f.is_finite()
        && f >= 0.0
        && f <= u32::MAX as f64
        && f.fract() == 0.0
    {
        return Some(f as u32);
    }
    None
}

pub fn parse_u16_like(s: &str) -> Option<u16> {
    parse_u32_like(s).and_then(|v| u16::try_from(v).ok())
}

pub fn parse_u8_like(s: &str) -> Option<u8> {
    parse_u32_like(s).and_then(|v| u8::try_from(v).ok())
}

/// Parse TiTiler's `{y}[@{scale}x][.{ext}]` segment into `(y, scale_opt, ext_opt)`.
pub fn parse_y_scale_ext(seg: &str) -> Option<(u32, Option<u32>, Option<&str>)> {
    let (left, ext) = if let Some(dot) = seg.rfind('.') {
        let after = &seg[dot + 1..];
        if !after.is_empty()
            && after
                .bytes()
                .all(|b| b.is_ascii_alphabetic() || b == b'3' || b == b'2')
            && !after.bytes().all(|b| b.is_ascii_digit())
        {
            (&seg[..dot], Some(after))
        } else {
            (seg, None)
        }
    } else {
        (seg, None)
    };
    let (y_str, scale) = match left.split_once('@') {
        Some((ys, sc)) => {
            let s_num = parse_u32_like(sc.trim_end_matches('x'))?;
            (ys, Some(s_num))
        }
        None => (left, None),
    };
    let y = parse_u32_like(y_str)?;
    Some((y, scale, ext))
}

/// Error returned by [`parse_wxh_ext`] when a `{w}x{h}[.{ext}]` path segment is invalid.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum DimsParseError {
    #[error("invalid dimensions '{0}', expected {{w}}x{{h}}[.{{ext}}]")]
    InvalidFormat(String),
    #[error("requested dimensions {w}x{h} must be >= 1x1")]
    ZeroDimension { w: u32, h: u32 },
    #[error("requested dimensions {w}x{h} exceed maximum allowed size 4096x4096")]
    ExceedsMaximum { w: u32, h: u32 },
}

pub fn parse_wxh_ext(seg: &str) -> Result<(u32, u32, Option<&str>), DimsParseError> {
    let (dims, ext) = match seg.split_once('.') {
        Some((d, e)) => (d, Some(e)),
        None => (seg, None),
    };
    let Some((ws, hs)) = dims.split_once('x') else {
        return Err(DimsParseError::InvalidFormat(seg.to_string()));
    };
    let (Some(w), Some(h)) = (parse_u32_like(ws), parse_u32_like(hs)) else {
        return Err(DimsParseError::InvalidFormat(seg.to_string()));
    };
    if w == 0 || h == 0 {
        return Err(DimsParseError::ZeroDimension { w, h });
    }
    if w > 4096 || h > 4096 {
        return Err(DimsParseError::ExceedsMaximum { w, h });
    }
    Ok((w, h, ext))
}

pub fn parse_point_coord(coord: &str) -> Option<(f64, f64)> {
    let dec = percent_decode(coord);
    let (lons, lats) = dec.split_once(',')?;
    let x = lons.trim().parse::<f64>().ok()?;
    let y = lats.trim().parse::<f64>().ok()?;
    (x.is_finite() && y.is_finite()).then_some((x, y))
}

pub fn parse_bbox4(seg: &str) -> Option<([f64; 4], Option<&str>)> {
    let (coords_str, ext) = if let Some(dot) = seg.rfind('.') {
        let after = &seg[dot + 1..];
        if matches!(
            after,
            "png"
                | "pngraw"
                | "webp"
                | "avif"
                | "jxl"
                | "f32"
                | "bin"
                | "raw"
                | "npy"
                | "jpg"
                | "jpeg"
                | "tif"
                | "tiff"
        ) {
            (&seg[..dot], Some(after))
        } else {
            (seg, None)
        }
    } else {
        (seg, None)
    };
    let dec = percent_decode(coords_str);
    let parts: Vec<&str> = dec.split(',').collect();
    if parts.len() != 4 {
        return None;
    }
    let b = [
        parts[0].trim().parse::<f64>().ok()?,
        parts[1].trim().parse::<f64>().ok()?,
        parts[2].trim().parse::<f64>().ok()?,
        parts[3].trim().parse::<f64>().ok()?,
    ];
    if !b.iter().all(|v| v.is_finite()) {
        return None;
    }
    Some((b, ext))
}

/// A `pixel_selection` by name: TiTiler's names in any case, and `std` for `stdev`.
///
/// Delegates to the canonical [`Selection`] `FromStr` implementation.
pub fn parse_pixel_selection(name: &str) -> Option<Selection> {
    name.parse::<Selection>().ok()
}

/// Rewrite `/mosaic/{name}/...` (when `{name}` is neither `"tiles"` nor `"register"`) into
/// normalized `["mosaic", ...]` segments so route validation rules apply uniformly with
/// `/mosaicjson/...`.
pub fn normalize_mosaic_segs<'a>(segs: &'a [&'a str]) -> std::borrow::Cow<'a, [&'a str]> {
    match segs {
        ["mosaic", name, rest @ ..] if *name != "tiles" && *name != "register" => {
            let mut out = Vec::with_capacity(1 + rest.len());
            out.push("mosaic");
            out.extend_from_slice(rest);
            std::borrow::Cow::Owned(out)
        }
        _ => std::borrow::Cow::Borrowed(segs),
    }
}

/// Routes that honour `pixel_selection`.
pub fn route_supports_pixel_selection(segs: &[&str]) -> bool {
    let norm = normalize_mosaic_segs(segs);
    match norm.as_ref() {
        ["mosaic" | "mosaicjson", "tiles", .., "assets"] => false,
        ["mosaic" | "mosaicjson", "tiles", ..] => true,
        ["mosaic" | "mosaicjson", "bbox", _] => true,
        ["mosaic" | "mosaicjson", "bbox", _, seg] if *seg != "assets" => true,
        ["mosaic" | "mosaicjson", s] if *s == "feature" || s.starts_with("feature.") => true,
        ["mosaic" | "mosaicjson", "feature", ..] => true,
        ["mosaic" | "mosaicjson", "statistics"] => true,
        ["mosaic" | "mosaicjson", "points"] => true,
        ["mosaic" | "mosaicjson", "profile"] => true,
        ["mosaic" | "mosaicjson", "viewer"] => true,
        [
            "mosaic" | "mosaicjson",
            _,
            "tilejson.json" | "map.html" | "WMTSCapabilities.xml",
        ]
        | [
            "mosaic" | "mosaicjson",
            "tilejson.json" | "map.html" | "WMTSCapabilities.xml",
        ] => true,
        _ => false,
    }
}

/// Whether a route applies `algorithm`.
pub fn route_applies_algorithm(segs: &[&str]) -> bool {
    let norm = normalize_mosaic_segs(segs);
    let segs = norm.as_ref();
    if segs.first() == Some(&"tiles") && segs.len() == 5 {
        return true;
    }
    // A registered dataset's name is its second segment; only its pictures are styled.
    if let ["datasets", _, op, ..] = segs {
        return matches!(*op, "tiles" | "bbox" | "preview")
            || op
                .strip_prefix("preview")
                .is_some_and(|ext| ext.starts_with('.'))
            || segs.last() == Some(&"tilejson.json");
    }
    if !matches!(
        segs.first(),
        Some(&("cog" | "stac" | "mosaicjson" | "mosaic" | "pmtiles"))
    ) {
        return false;
    }
    let named = |route: &str| {
        segs.get(1).is_some_and(|s| {
            *s == route
                || s.strip_prefix(route)
                    .is_some_and(|ext| ext.starts_with('.'))
        })
    };
    matches!(
        segs.last(),
        Some(&("tilejson.json" | "map.html" | "WMTSCapabilities.xml"))
    ) || (segs.get(1) == Some(&"tiles") && segs.len() > 3)
        || [
            "preview",
            "bbox",
            "feature",
            "statistics",
            "map",
            "wms",
            "contours",
        ]
        .iter()
        .any(|r| named(r))
}

/// Classification of a query-parameter parsing or route-validation failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueryErrorKind {
    /// Parameter value failed to parse or fell outside its valid range.
    InvalidValue,
    /// `colormap=` was provided with an empty value (ignored by pgSTAC routes).
    EmptyColormap,
    /// `colormap_name=` did not match any built-in colormap (may still match a custom
    /// colormap registered on `TileEngine`).
    UnknownColormapName,
    /// `assets=...|bidx=...` had invalid band indices (handled separately by pgSTAC routes).
    InvalidAssetBidx,
    /// `pixel_selection` was given an unknown selection method.
    UnsupportedPixelSelection,
    /// Parameter is not supported on the requested route.
    UnsupportedParam,
    /// `algorithm` was given an unknown algorithm name.
    UnsupportedAlgorithm,
    /// TileMatrixSet path segment is not supported.
    UnsupportedTms,
    /// Cross-parameter range constraint violated (e.g. `minzoom > maxzoom`).
    InvalidRange,
}

/// Typed query-parameter parsing or route-validation error.
///
/// Carries the offending parameter name and error kind separately from the
/// human-readable [`message`](Self::message) so HTTP status codes, FastAPI
/// `loc` paths, and route-specific filters never parse error message text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QueryParseError {
    pub param: Option<std::borrow::Cow<'static, str>>,
    pub kind: QueryErrorKind,
    pub message: String,
}

impl QueryParseError {
    pub fn invalid_value(
        param: impl Into<std::borrow::Cow<'static, str>>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            param: Some(param.into()),
            kind: QueryErrorKind::InvalidValue,
            message: message.into(),
        }
    }

    pub fn with_kind(
        param: impl Into<std::borrow::Cow<'static, str>>,
        kind: QueryErrorKind,
        message: impl Into<String>,
    ) -> Self {
        Self {
            param: Some(param.into()),
            kind,
            message: message.into(),
        }
    }

    pub fn unattributed(kind: QueryErrorKind, message: impl Into<String>) -> Self {
        Self {
            param: None,
            kind,
            message: message.into(),
        }
    }

    #[inline]
    pub fn param_name(&self) -> Option<&str> {
        self.param.as_deref()
    }

    #[inline]
    pub fn is_invalid_value(&self) -> bool {
        matches!(
            self.kind,
            QueryErrorKind::InvalidValue
                | QueryErrorKind::EmptyColormap
                | QueryErrorKind::InvalidAssetBidx
        )
    }

    #[inline]
    pub fn is_invalid_param(&self, name: &str) -> bool {
        self.is_invalid_value() && self.param_name() == Some(name)
    }

    #[inline]
    pub fn is_invalid_param_in(&self, names: &[&str]) -> bool {
        self.is_invalid_value() && self.param_name().is_some_and(|p| names.contains(&p))
    }
}

impl std::fmt::Display for QueryParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for QueryParseError {}

/// Borrowed view of query fields needed by [`validate_query`].
#[derive(Debug)]
pub struct ValidateQueryInput<'a> {
    pub errors: &'a [QueryParseError],
    pub algorithm: Option<&'a str>,
    pub keys: &'a [String],
    pub minzoom: Option<u8>,
    pub maxzoom: Option<u8>,
}

pub fn validate_query(segs: &[&str], pq: &ValidateQueryInput<'_>) -> Result<(), QueryParseError> {
    let mut norm = normalize_mosaic_segs(segs);
    // Drop `{name}` so `/datasets/{name}/...` has the same shape as `/cog/...`.
    if let ["datasets", _, ..] = norm.as_ref() {
        norm.to_mut().remove(1);
    }
    let segs = norm.as_ref();
    let family = segs.first().copied().unwrap_or("");
    if !matches!(
        family,
        "cog"
            | "stac"
            | "mosaicjson"
            | "mosaic"
            | "tiles"
            | "colorMaps"
            | "zarr"
            | "pmtiles"
            | "datasets"
    ) {
        return Ok(());
    }
    if let Some(e) = pq.errors.first() {
        return Err(e.clone());
    }
    if let Some(alg) = pq.algorithm
        && !cogzilla_tiler::algorithms::is_supported_algorithm(alg)
    {
        return Err(QueryParseError::with_kind(
            "algorithm",
            QueryErrorKind::UnsupportedAlgorithm,
            format!(
                "algorithm '{alg}' is not supported (supported: {})",
                cogzilla_tiler::algorithms::supported_algorithms_display()
            ),
        ));
    }

    if family != "tiles" && family != "colorMaps" {
        let last = segs.last().copied().unwrap_or("");
        let tms = if matches!(last, "tilejson.json" | "map.html" | "WMTSCapabilities.xml")
            // These viewers resolve the TMS in map_viewer and report an unknown path as 404.
            && !(last == "map.html" && matches!(family, "cog" | "stac" | "mosaic" | "mosaicjson"))
            && segs.len() >= 3
        {
            Some(segs[segs.len() - 2])
        } else {
            match segs.iter().position(|s| *s == "tiles") {
                Some(i) if last == "assets" => {
                    if segs.len() - i == 6 {
                        Some(segs[i + 1])
                    } else {
                        None
                    }
                }
                Some(i) if matches!(segs.len() - i, 2 | 5) => Some(segs[i + 1]),
                _ => None,
            }
        };
        if let Some(tms) = tms
            && cogzilla_tiler::lookup_tms(tms).is_none()
        {
            return Err(QueryParseError::unattributed(
                QueryErrorKind::UnsupportedTms,
                format!("tile matrix set '{tms}' is not supported (see /tileMatrixSets)"),
            ));
        }
        if last == "tilejson.json"
            && let Some(def) = cogzilla_tiler::lookup_tms(tms.unwrap_or("WebMercatorQuad"))
        {
            for (key, zoom) in [("minzoom", pq.minzoom), ("maxzoom", pq.maxzoom)] {
                if let Some(z) = zoom
                    && def.matrix(z).is_none()
                {
                    return Err(QueryParseError::with_kind(
                        key,
                        QueryErrorKind::InvalidRange,
                        format!("{key}={z} is not a tile matrix in {}", def.id),
                    ));
                }
            }
        }
    }

    let unsupported = |k: &str, msg: String| {
        QueryParseError::with_kind(k.to_string(), QueryErrorKind::UnsupportedParam, msg)
    };
    let only_on = |k: &str, routes: &str| {
        unsupported(k, format!("parameter '{k}' is only supported on {routes}"))
    };
    let has = |names: &[&str]| {
        pq.keys
            .iter()
            .find(|k| names.contains(&k.as_str()))
            .map(String::as_str)
    };
    let is_dataset_family = matches!(
        segs[0],
        "cog" | "stac" | "mosaicjson" | "mosaic" | "zarr" | "pmtiles" | "datasets"
    );
    let route = |name: &str| {
        is_dataset_family
            && segs.get(1).is_some_and(|s| {
                *s == name
                    || s.strip_prefix(name)
                        .is_some_and(|rest| rest.starts_with('.'))
            })
    };
    let is_ogc_map = is_dataset_family && segs.get(1) == Some(&"map");
    let is_tileset_meta = is_dataset_family && segs.get(1) == Some(&"tiles") && segs.len() <= 3;
    let registered_tile = matches!(segs, ["tiles", _, _, _, _]);
    let is_vector_tile = (registered_tile || route("tiles"))
        && segs
            .last()
            .is_some_and(|s| s.ends_with(".geojson") || s.ends_with(".mvt") || s.ends_with(".pbf"));
    let is_sized_route = route("preview")
        || route("bbox")
        || route("feature")
        || route("contours")
        || is_ogc_map
        || route("statistics");
    // The `/datasets` handlers read less than their `/cog` namesakes.
    if family == "datasets" {
        let unread: &[&str] = if route("preview") || route("tiles") {
            &["dst_crs"]
        } else if route("info") {
            &["crs"]
        } else {
            &[]
        };
        if let Some(k) = has(unread) {
            return Err(unsupported(
                k,
                format!("parameter '{k}' is not supported on this route"),
            ));
        }
        // Their preview sizes from `width` and `height` only as a pair.
        if route("preview")
            && segs.len() == 2
            && has(&["width"]).is_some() != has(&["height"]).is_some()
        {
            return Err(unsupported(
                if has(&["width"]).is_some() {
                    "width"
                } else {
                    "height"
                },
                "parameters 'width' and 'height' must be given together".into(),
            ));
        }
    }
    if family != "colorMaps"
        && let Some(k) = has(&["orientation"])
    {
        return Err(only_on(k, "/colorMaps routes"));
    }
    if !(is_sized_route || route("wms") || route("viewshed") || family == "colorMaps")
        && let Some(k) = has(&["width", "height"])
    {
        return Err(only_on(
            k,
            "preview, bbox, feature, contours, viewshed, map, wms, statistics, and colorMaps routes",
        ));
    }
    if !(is_sized_route || is_vector_tile)
        && let Some(k) = has(&["dst_crs"])
    {
        return Err(only_on(
            k,
            "preview, bbox, feature, contours, map, and statistics routes",
        ));
    }
    if !(route("bounds")
        || route("info")
        || route("contours")
        || is_ogc_map
        || route("wms")
        || is_tileset_meta)
        && let Some(k) = has(&["crs"])
    {
        return Err(only_on(
            k,
            "bounds, info, contours, tiles, map, and wms routes",
        ));
    }
    if route("statistics") || route("asset_statistics") {
        if let Some(k) = has(&["algorithm"])
            && !(segs[0] == "cog" || (segs[0] == "stac" && route("statistics")))
        {
            return Err(only_on(k, "/cog/statistics and /stac/statistics routes"));
        }
        if !(matches!(segs[0], "cog" | "mosaic" | "mosaicjson" | "zarr")
            || (segs[0] == "stac" && route("statistics")))
            && let Some(k) = has(&["expression", "expr", "index"])
        {
            return Err(only_on(
                k,
                "/cog/statistics, /stac/statistics, and mosaic statistics routes",
            ));
        }
    } else if let Some(k) = has(&["p", "histogram_bins", "histogram_range", "categorical", "c"]) {
        return Err(only_on(k, "statistics routes"));
    }
    if route("point") || route("points") || route("profile") {
        if let Some(k) = has(&["algorithm"]) {
            return Err(unsupported(
                k,
                format!("parameter '{k}' is not supported on point/profile routes"),
            ));
        }
    } else if !(route("bbox")
        || route("feature")
        || route("statistics")
        || route("contours")
        || (segs[0] == "zarr" && route("timeseries"))
        || (matches!(segs[0], "mosaicjson" | "mosaic") && route("assets")))
        && let Some(k) = has(&["coord_crs"])
    {
        return Err(unsupported(
            k,
            format!("parameter '{k}' is not supported on this route"),
        ));
    }
    if ((route("bbox") && segs.len() >= 4)
        || ((route("preview") || route("feature")) && segs.len() >= 3))
        && let Some(k) = has(&["width", "height"])
    {
        return Err(unsupported(
            k,
            format!(
                "parameter '{k}' is not supported when explicit {{w}}x{{h}} dimensions are given"
            ),
        ));
    }
    let last_seg = segs.last().copied().unwrap_or("");
    if !matches!(
        last_seg,
        "tilejson.json" | "map.html" | "WMTSCapabilities.xml" | "layer.json"
    ) && !is_tileset_meta
    {
        if let Some(k) = has(&["minzoom", "maxzoom", "tile_format", "tile_scale"]) {
            return Err(only_on(
                k,
                "tilejson.json, map.html, tiles, WMTSCapabilities.xml, and layer.json routes",
            ));
        }
    } else if let (Some(minz), Some(maxz)) = (pq.minzoom, pq.maxzoom)
        && minz > maxz
    {
        return Err(QueryParseError::unattributed(
            QueryErrorKind::InvalidRange,
            format!("minzoom ({minz}) must be <= maxzoom ({maxz})"),
        ));
    }
    Ok(())
}

/// Parse an untrimmed case-insensitive boolean token (`true`/`1`/`yes`/`on`/`t`/`y`, etc.).
pub(crate) fn parse_bool_token(v: &str) -> Option<bool> {
    match v.to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" | "t" | "y" => Some(true),
        "false" | "0" | "no" | "off" | "f" | "n" => Some(false),
        _ => None,
    }
}

/// Strip TileJSON/WMTS-only query parameters plus `extra_drop`, preserving retained fragments byte-for-byte.
pub(crate) fn filter_tile_query(raw_query: &str, extra_drop: &[&str]) -> String {
    raw_query
        .split('&')
        .filter(|pair| {
            let k = query_key(pair.split('=').next().unwrap_or(""));
            !pair.is_empty()
                // TiTiler drops the TMS selector case-insensitively; it is already in the path.
                && !k.eq_ignore_ascii_case("TileMatrixSetId")
                && !matches!(
                    k.as_ref(),
                    "minzoom" | "maxzoom" | "tile_format" | "tile_scale"
                )
                && !extra_drop.contains(&k.as_ref())
        })
        .collect::<Vec<_>>()
        .join("&")
}

/// Strip TileJSON/WMTS-only query parameters so they are not forwarded into tile URL templates.
pub fn filter_tile_template_query(raw_query: &str) -> String {
    filter_tile_query(raw_query, &["use_epsg", "zooms", "buffer", "crs"])
}

/// Parameters for [`apply_tilejson_overrides`].
#[derive(Debug, Clone, Copy)]
pub struct TileJsonOverrideParams<'a> {
    pub tile_scale: Option<u32>,
    pub tile_format: Option<&'a str>,
    pub minzoom: Option<u8>,
    pub maxzoom: Option<u8>,
    pub host: &'a str,
    pub route_prefix: &'a str,
    pub tms: &'a str,
    pub raw_query: &'a str,
    /// Keep an explicitly authored `center[2]` (e.g., PMTiles `center_zoom`) even when it equals
    /// the original `minzoom` and a lower `minzoom` override is requested; clamp to the resolved
    /// `[minzoom, maxzoom]` range.
    pub preserve_center_zoom: bool,
}

/// Apply TiTiler `minzoom`, `maxzoom`, `tile_format`, and `tile_scale` query overrides to a
/// TileJSON document, stripping those TileJSON-only params from the forwarded tile URL template.
pub fn apply_tilejson_overrides(tj: &mut serde_json::Value, params: &TileJsonOverrideParams<'_>) {
    let TileJsonOverrideParams {
        tile_scale,
        tile_format,
        minzoom,
        maxzoom,
        host,
        route_prefix,
        tms,
        raw_query,
        preserve_center_zoom,
    } = *params;
    let origin = super::normalize_http_origin(host);
    use super::representation::{Template, TileTemplate};
    let tile = TileTemplate::new(
        &origin,
        route_prefix,
        tms,
        Template::TileJson,
        tile_format,
        tile_scale.unwrap_or(1),
        raw_query,
    );
    tj["tiles"] = serde_json::json!([tile.href]);

    let cur_min = tj.get("minzoom").and_then(|v| v.as_u64()).unwrap_or(0) as u8;
    let cur_max = tj.get("maxzoom").and_then(|v| v.as_u64()).unwrap_or(22) as u8;
    let (new_min, new_max) =
        cogzilla_tiler::plan::dims::resolve_zoom_range(cur_min, cur_max, minzoom, maxzoom);
    let base = cogzilla_tiler::lookup_tms(tms)
        .and_then(|def| def.matrix(new_min))
        .map_or(256, |m| m.tile_width);
    if base != 256 || tile_scale.is_some() {
        tj["tileSize"] = serde_json::json!(base.saturating_mul(tile_scale.unwrap_or(1)));
    }
    tj["minzoom"] = serde_json::json!(new_min);
    tj["maxzoom"] = serde_json::json!(new_max);
    if let Some(center) = tj.get_mut("center").and_then(|v| v.as_array_mut())
        && center.len() >= 3
    {
        // A computed default center (on the old minzoom, as in TiTiler) follows the new one.
        // An authored zoom (PMTiles `center_zoom`) is kept even if it equalled `cur_min`,
        // clamped into the ordered `[new_min, max(new_max, new_min)]` range.
        let lo = f64::from(new_min);
        let hi = f64::from(new_max.max(new_min));
        let zoom = center[2]
            .as_f64()
            .filter(|z| z.is_finite())
            .unwrap_or(f64::from(cur_min));
        let next = if !preserve_center_zoom && zoom == f64::from(cur_min) {
            lo
        } else {
            zoom.clamp(lo, hi)
        };
        center[2] = if next.fract() == 0.0 {
            serde_json::json!(next as u8)
        } else {
            serde_json::json!(next)
        };
    }
}

/// Project dataset bounds into `dst_crs` (`dst_epsg`), starting from the dataset's native CRS and
/// native bounds when available so that:
/// - requesting the dataset's own CRS returns the exact native bounds unchanged,
/// - requesting another projected CRS transforms the native footprint directly via
///   [`cogzilla_tiler::CrsModel::transformer_to`] instead of round-tripping through a
///   WGS84 bounding box.
///
/// Falls back to [`cogzilla_tiler::geo::reproject_wgs84_bounds`] when native CRS/bounds are not
/// available or when the dataset is natively WGS84 degrees (preserving global/antimeridian
/// interior-lattice handling).
pub fn project_bounds_to_crs(
    wgs84_bounds: [f64; 4],
    native: Option<(&cogzilla_tiler::CrsModel, Option<u16>, [f64; 4])>,
    dst_crs: &cogzilla_tiler::CrsModel,
    dst_epsg: u16,
) -> Result<[f64; 4], TilerError> {
    if let Some((native_crs, native_epsg, native_bounds)) = native {
        if native_epsg == Some(dst_epsg) || native_crs == dst_crs {
            return Ok(native_bounds);
        }
        if !native_crs.is_wgs84_degrees() {
            if dst_crs.is_wgs84_degrees() {
                return Ok(wgs84_bounds);
            }
            return cogzilla_tiler::transform_extent_direct(
                cogzilla_tiler::Bounds::from_array(native_bounds),
                native_crs,
                dst_crs,
            )
            .map(cogzilla_tiler::Bounds::to_array)
            .ok_or_else(|| {
                TilerError::BadRequest("bounds could not be projected to target CRS".into())
            });
        }
    }
    cogzilla_tiler::geo::reproject_wgs84_bounds(wgs84_bounds, dst_crs)
}

/// Apply an optional `crs=` override to an info JSON object (`bounds` + `crs` URI), starting from
/// the dataset's native CRS and bounds when available.
pub fn apply_info_bounds_crs_with_native(
    info: &mut serde_json::Value,
    wgs84_bounds: [f64; 4],
    native: Option<(&cogzilla_tiler::CrsModel, Option<u16>, [f64; 4])>,
    bounds_crs: Option<&(cogzilla_tiler::CrsModel, u16)>,
) -> Result<(), TilerError> {
    if let Some((dst_crs, dst_epsg)) = bounds_crs {
        let proj_bounds = project_bounds_to_crs(wgs84_bounds, native, dst_crs, *dst_epsg)?;
        info["bounds"] = serde_json::json!(proj_bounds);
        info["crs"] =
            serde_json::json!(format!("http://www.opengis.net/def/crs/EPSG/0/{dst_epsg}"));
    }
    Ok(())
}

/// Set an `info.geojson` Feature's top-level `bbox` and `geometry` to `bounds`, which are already
/// expressed in `crs`. Geographic bounds keep the antimeridian wrapping/splitting of
/// [`cogzilla_tiler::wgs84_bbox_geometry`]; projected bounds become a plain Polygon.
pub fn set_info_geojson_footprint(
    feature: &mut serde_json::Value,
    bounds: [f64; 4],
    crs: &cogzilla_tiler::CrsModel,
) {
    let (bbox, geometry) = if crs.is_geographic() {
        cogzilla_tiler::wgs84_bbox_geometry(bounds)
    } else {
        let [w, s, e, n] = bounds;
        let ring = [[w, s], [e, s], [e, n], [w, n], [w, s]];
        (
            bounds,
            serde_json::json!({ "type": "Polygon", "coordinates": [ring] }),
        )
    };
    feature["bbox"] = serde_json::json!(bbox);
    feature["geometry"] = geometry;
}

/// Move an `info.geojson` Feature's footprint to the `crs=` override, taking the bounds already
/// written to `properties.bounds`.
pub fn set_info_geojson_footprint_from_properties(
    feature: &mut serde_json::Value,
    bounds_crs: Option<&(cogzilla_tiler::CrsModel, u16)>,
) {
    if let Some((crs, _)) = bounds_crs
        && let Ok(bounds) =
            <[f64; 4] as serde::Deserialize>::deserialize(&feature["properties"]["bounds"])
    {
        set_info_geojson_footprint(feature, bounds, crs);
    }
}

pub fn apply_info_bounds_crs(
    info: &mut serde_json::Value,
    wgs84_bounds: [f64; 4],
    bounds_crs: Option<&(cogzilla_tiler::CrsModel, u16)>,
) -> Result<(), TilerError> {
    apply_info_bounds_crs_with_native(info, wgs84_bounds, None, bounds_crs)
}

/// Parse `samples=`, `step_m=`, `mode=`, and default `resampling=bilinear` for `POST /*/profile`.
pub fn parse_profile_params(
    raw_query: &str,
    parsed_resample: ResampleMode,
    resample_explicit: bool,
) -> Result<cogzilla_tiler::profile::ProfileParams, TilerError> {
    let pairs = raw_query
        .split('&')
        .map(|pair| pair.split_once('=').unwrap_or((pair, "")));
    profile_params_from_pairs(pairs, parsed_resample, resample_explicit)
}

pub(crate) fn profile_params_from_pairs<'a>(
    pairs: impl Iterator<Item = (&'a str, &'a str)>,
    parsed_resample: ResampleMode,
    resample_explicit: bool,
) -> Result<cogzilla_tiler::profile::ProfileParams, TilerError> {
    use cogzilla_tiler::profile::{
        DEFAULT_PROFILE_SAMPLES, MAX_PROFILE_SAMPLES_PARAM, MIN_PROFILE_SAMPLES, ProfileParams,
        ProfileSampling,
    };

    let mut samples: Option<usize> = None;
    let mut step_m: Option<f64> = None;
    let mut mode_native = false;

    for (k_raw, v_raw) in pairs {
        let k = query_key(k_raw);
        let v = cogzilla_tiler::text::percent_decode_lossy(v_raw, true);
        match k.as_ref() {
            "samples" => {
                let n: usize = v.trim().parse().map_err(|_| {
                    TilerError::BadRequest(format!(
                        "invalid query parameter 'samples': expected integer {MIN_PROFILE_SAMPLES}..={MAX_PROFILE_SAMPLES_PARAM}"
                    ))
                })?;
                if !(MIN_PROFILE_SAMPLES..=MAX_PROFILE_SAMPLES_PARAM).contains(&n) {
                    return Err(TilerError::BadRequest(format!(
                        "invalid query parameter 'samples': {n} outside {MIN_PROFILE_SAMPLES}..={MAX_PROFILE_SAMPLES_PARAM}"
                    )));
                }
                samples = Some(n);
            }
            "step_m" => {
                let d: f64 = v.trim().parse().map_err(|_| {
                    TilerError::BadRequest(
                        "invalid query parameter 'step_m': expected positive finite number (metres)".into(),
                    )
                })?;
                if !d.is_finite() || d <= 0.0 {
                    return Err(TilerError::BadRequest(format!(
                        "invalid query parameter 'step_m': {d} must be finite and > 0"
                    )));
                }
                step_m = Some(d);
            }
            "mode" => {
                if v.trim().eq_ignore_ascii_case("native") {
                    mode_native = true;
                } else {
                    return Err(TilerError::BadRequest(format!(
                        "unsupported query parameter 'mode': '{v}' (expected 'native')"
                    )));
                }
            }
            _ => {}
        }
    }

    if samples.is_some() && step_m.is_some() {
        return Err(TilerError::BadRequest(
            "specify either 'samples' or 'step_m', not both".into(),
        ));
    }
    if mode_native && (samples.is_some() || step_m.is_some()) {
        return Err(TilerError::BadRequest(
            "mode=native cannot be combined with 'samples' or 'step_m'".into(),
        ));
    }

    let sampling = if mode_native {
        ProfileSampling::NativeGrid
    } else if let Some(d) = step_m {
        ProfileSampling::StepMeters(d)
    } else {
        ProfileSampling::FixedSamples(samples.unwrap_or(DEFAULT_PROFILE_SAMPLES))
    };

    // Profiles default to bilinear for smooth continuous curves unless caller overrides resampling=.
    let resample = if resample_explicit {
        parsed_resample
    } else {
        crate::http::query::spec::DEFAULT_PROFILE_RESAMPLE
    };

    Ok(ProfileParams { sampling, resample })
}

fn extract_line_ring(val: &serde_json::Value, ctx: &str) -> Result<Vec<[f64; 2]>, TilerError> {
    let arr = val
        .as_array()
        .ok_or_else(|| TilerError::BadRequest(format!("{ctx}: expected coordinate array")))?;
    if arr.len() < 2 {
        return Err(TilerError::BadRequest(format!(
            "{ctx}: line geometry must contain at least 2 vertices (got {})",
            arr.len()
        )));
    }
    let mut out = Vec::with_capacity(arr.len());
    for (idx, p) in arr.iter().enumerate() {
        let pair = p.as_array().ok_or_else(|| {
            TilerError::BadRequest(format!("{ctx}[{idx}]: expected [x, y] coordinate"))
        })?;
        if pair.len() < 2 {
            return Err(TilerError::BadRequest(format!(
                "{ctx}[{idx}]: expected at least 2 coordinate numbers"
            )));
        }
        let x = pair[0].as_f64().ok_or_else(|| {
            TilerError::BadRequest(format!("{ctx}[{idx}]: x coordinate must be numeric"))
        })?;
        let y = pair[1].as_f64().ok_or_else(|| {
            TilerError::BadRequest(format!("{ctx}[{idx}]: y coordinate must be numeric"))
        })?;
        out.push([x, y]);
    }
    Ok(out)
}

/// Parsed GeoJSON polyline parts, multi-part flag, and optional CRS from [`parse_profile_body`].
pub type ParsedProfileBody = (Vec<Vec<[f64; 2]>>, bool, Option<cogzilla_tiler::CrsModel>);

/// Parse GeoJSON `LineString`, `MultiLineString`, or `Feature` wrapping one into polyline parts.
pub fn parse_profile_body(body_bytes: &[u8]) -> Result<ParsedProfileBody, TilerError> {
    use cogzilla_tiler::profile::MAX_PROFILE_INPUT_VERTICES;
    use serde_json::Value;

    if body_bytes.is_empty() {
        return Err(TilerError::BadRequest(
            "missing JSON payload: expected GeoJSON LineString, MultiLineString, or Feature".into(),
        ));
    }
    let v: Value = serde_json::from_slice(body_bytes)
        .map_err(|e| TilerError::BadRequest(format!("invalid JSON body: {e}")))?;
    let body_crs = cogzilla_tiler::extract_geojson_crs(&v);
    let geom = match v.get("type").and_then(Value::as_str) {
        Some("Feature") => v
            .get("geometry")
            .ok_or_else(|| TilerError::BadRequest("GeoJSON Feature missing 'geometry'".into()))?,
        Some("LineString" | "MultiLineString") => &v,
        Some(other) => {
            return Err(TilerError::BadRequest(format!(
                "unsupported GeoJSON geometry type '{other}' for /profile (expected LineString, MultiLineString, or Feature)"
            )));
        }
        None => {
            return Err(TilerError::BadRequest(
                "missing GeoJSON 'type' (expected LineString, MultiLineString, or Feature)".into(),
            ));
        }
    };

    let (parts, is_multi) = match geom.get("type").and_then(Value::as_str) {
        Some("LineString") => {
            let coords = geom
                .get("coordinates")
                .ok_or_else(|| TilerError::BadRequest("LineString missing 'coordinates'".into()))?;
            (
                vec![extract_line_ring(coords, "LineString.coordinates")?],
                false,
            )
        }
        Some("MultiLineString") => {
            let lines = geom
                .get("coordinates")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    TilerError::BadRequest("MultiLineString missing 'coordinates' array".into())
                })?;
            if lines.is_empty() {
                return Err(TilerError::BadRequest(
                    "MultiLineString 'coordinates' must contain at least one line".into(),
                ));
            }
            let mut out = Vec::with_capacity(lines.len());
            for (i, line) in lines.iter().enumerate() {
                out.push(extract_line_ring(
                    line,
                    &format!("MultiLineString.coordinates[{i}]"),
                )?);
            }
            (out, true)
        }
        Some(other) => {
            return Err(TilerError::BadRequest(format!(
                "unsupported geometry '{other}' in /profile (expected LineString or MultiLineString)"
            )));
        }
        None => {
            return Err(TilerError::BadRequest(
                "GeoJSON geometry missing 'type'".into(),
            ));
        }
    };

    let total_vertices: usize = parts.iter().map(Vec::len).sum();
    if total_vertices > MAX_PROFILE_INPUT_VERTICES {
        return Err(TilerError::BadRequest(format!(
            "profile input vertex count {total_vertices} exceeds limit ({MAX_PROFILE_INPUT_VERTICES})"
        )));
    }

    Ok((parts, is_multi, body_crs?))
}

/// Parse coordinate array from `POST /*/points` body:
/// - `{"coordinates": [[x, y], ...]}`
/// - GeoJSON `MultiPoint`, `Point`, `Feature`, or `FeatureCollection`
///
/// Also honors legacy GeoJSON `"crs"` member when `?coord_crs=` is omitted.
pub fn parse_points_body(
    body_bytes: &[u8],
    max_batch_points: usize,
) -> Result<(Vec<[f64; 2]>, Option<cogzilla_tiler::CrsModel>), TilerError> {
    if body_bytes.is_empty() {
        return Err(TilerError::BadRequest(
            "expected JSON body with 'coordinates' array or GeoJSON Point/MultiPoint/FeatureCollection"
                .into(),
        ));
    }
    let val: serde_json::Value = serde_json::from_slice(body_bytes)
        .map_err(|e| TilerError::BadRequest(format!("invalid JSON body: {e}")))?;
    let body_crs = cogzilla_tiler::extract_geojson_crs(&val)?;

    let parse_xy = |pair: &serde_json::Value, idx: usize| -> Result<[f64; 2], TilerError> {
        let arr = pair.as_array().ok_or_else(|| {
            TilerError::BadRequest(format!("coordinates[{idx}] must be an [x, y] array"))
        })?;
        if arr.len() < 2 {
            return Err(TilerError::BadRequest(format!(
                "coordinates[{idx}] must have at least 2 numeric elements"
            )));
        }
        let (Some(x), Some(y)) = (arr[0].as_f64(), arr[1].as_f64()) else {
            return Err(TilerError::BadRequest(format!(
                "coordinates[{idx}] elements must be numeric"
            )));
        };
        Ok([x, y])
    };

    let parse_coord_list =
        |arr: &[serde_json::Value], out: &mut Vec<[f64; 2]>| -> Result<(), TilerError> {
            if max_batch_points > 0 && out.len().saturating_add(arr.len()) > max_batch_points {
                return Err(TilerError::BadRequest(format!(
                    "batch point count exceeds maximum limit ({max_batch_points})"
                )));
            }
            for (i, item) in arr.iter().enumerate() {
                out.push(parse_xy(item, out.len() + i)?);
            }
            Ok(())
        };

    let mut coords = Vec::new();
    match val.get("type").and_then(|v| v.as_str()) {
        Some("Point") => {
            let c = val.get("coordinates").ok_or_else(|| {
                TilerError::BadRequest("GeoJSON Point missing 'coordinates'".into())
            })?;
            coords.push(parse_xy(c, 0)?);
        }
        Some("MultiPoint") => {
            let list = val
                .get("coordinates")
                .and_then(|v| v.as_array())
                .ok_or_else(|| {
                    TilerError::BadRequest("GeoJSON MultiPoint missing 'coordinates' array".into())
                })?;
            parse_coord_list(list, &mut coords)?;
        }
        Some("Feature") => {
            let geom = val.get("geometry").ok_or_else(|| {
                TilerError::BadRequest("GeoJSON Feature missing 'geometry'".into())
            })?;
            extract_geom_coords(geom, &parse_xy, &parse_coord_list, &mut coords)?;
        }
        Some("FeatureCollection") => {
            let feats = val
                .get("features")
                .and_then(|v| v.as_array())
                .ok_or_else(|| {
                    TilerError::BadRequest(
                        "GeoJSON FeatureCollection missing 'features' array".into(),
                    )
                })?;
            for feat in feats {
                let geom = feat.get("geometry").unwrap_or(feat);
                extract_geom_coords(geom, &parse_xy, &parse_coord_list, &mut coords)?;
            }
        }
        Some(other) => {
            return Err(TilerError::BadRequest(format!(
                "unsupported geometry type '{other}' for /points (expected Point, MultiPoint, FeatureCollection, or {{\"coordinates\": [...]}})"
            )));
        }
        None => {
            let list = val.get("coordinates").and_then(|v| v.as_array()).ok_or_else(|| {
                TilerError::BadRequest(
                    "body must contain 'coordinates': [[x, y], ...] or GeoJSON Point/MultiPoint/FeatureCollection"
                        .into(),
                )
            })?;
            parse_coord_list(list, &mut coords)?;
        }
    }

    Ok((coords, body_crs))
}

fn extract_geom_coords(
    geom: &serde_json::Value,
    parse_xy: &impl Fn(&serde_json::Value, usize) -> Result<[f64; 2], TilerError>,
    parse_coord_list: &impl Fn(&[serde_json::Value], &mut Vec<[f64; 2]>) -> Result<(), TilerError>,
    out: &mut Vec<[f64; 2]>,
) -> Result<(), TilerError> {
    if geom.is_null() {
        return Err(TilerError::BadRequest(
            "null geometry not allowed in /points input".into(),
        ));
    }
    match geom.get("type").and_then(|v| v.as_str()) {
        Some("Point") => {
            let c = geom.get("coordinates").ok_or_else(|| {
                TilerError::BadRequest("GeoJSON Point missing 'coordinates'".into())
            })?;
            out.push(parse_xy(c, out.len())?);
            Ok(())
        }
        Some("MultiPoint") => {
            let list = geom
                .get("coordinates")
                .and_then(|v| v.as_array())
                .ok_or_else(|| {
                    TilerError::BadRequest("GeoJSON MultiPoint missing 'coordinates' array".into())
                })?;
            parse_coord_list(list, out)
        }
        Some(other) => Err(TilerError::BadRequest(format!(
            "unsupported Feature geometry '{other}' in /points (expected Point or MultiPoint)"
        ))),
        None => Err(TilerError::BadRequest(
            "GeoJSON geometry missing 'type'".into(),
        )),
    }
}

#[cfg(test)]
mod profile_param_tests;
