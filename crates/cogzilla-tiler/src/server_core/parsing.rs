//! Pure query/path/extension/bbox/dims/TileJSON parsers and route query validator
//! shared across HTTP, Lambda, and WASM frontends.

use cogzilla_catalog::pixel_selection::Selection;
use cogzilla_kernel::OutputFormat;

use crate::BandRequest;
use crate::error::TilerError;

pub const GEOTIFF_CONTENT_TYPE: &str = "image/tiff; application=geotiff";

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
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let h1 = (bytes[i + 1] as char).to_digit(16);
            let h2 = (bytes[i + 2] as char).to_digit(16);
            if let (Some(a), Some(b)) = (h1, h2) {
                out.push(((a << 4) | b) as u8);
                i += 3;
                continue;
            }
        } else if plus_as_space && bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub fn parse_ext_format(
    ext: &str,
    webp_quality: Option<f32>,
    jpeg_quality: u8,
) -> Result<(OutputFormat, &'static str), TilerError> {
    match ext {
        "png" | "pngraw" | "" => Ok((OutputFormat::Png, "image/png")),
        "tif" | "tiff" => Ok((OutputFormat::RawRgba, GEOTIFF_CONTENT_TYPE)),
        "webp" => Ok((
            OutputFormat::Webp {
                quality: webp_quality,
            },
            "image/webp",
        )),
        "jpg" | "jpeg" => Ok((OutputFormat::Jpeg { quality: jpeg_quality }, "image/jpeg")),
        "f32" | "bin" | "raw" => Ok((OutputFormat::RawF32, "application/octet-stream")),
        "npy" => Ok((OutputFormat::Npy, "application/x-binary")),
        other => Err(TilerError::BadRequest(format!(
            "unsupported format '.{other}' (use .png, .webp, .jpg, or .f32)"
        ))),
    }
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

pub fn parse_wxh_ext(seg: &str) -> Result<(u32, u32, Option<&str>), String> {
    let (dims, ext) = match seg.split_once('.') {
        Some((d, e)) => (d, Some(e)),
        None => (seg, None),
    };
    let Some((ws, hs)) = dims.split_once('x') else {
        return Err(format!(
            "invalid dimensions '{seg}', expected {{w}}x{{h}}[.{{ext}}]"
        ));
    };
    let (Some(w), Some(h)) = (parse_u32_like(ws), parse_u32_like(hs)) else {
        return Err(format!(
            "invalid dimensions '{seg}', expected {{w}}x{{h}}[.{{ext}}]"
        ));
    };
    if w == 0 || h == 0 {
        return Err(format!("requested dimensions {w}x{h} must be >= 1x1"));
    }
    if w > 4096 || h > 4096 {
        return Err(format!(
            "requested dimensions {w}x{h} exceed maximum allowed size 4096x4096"
        ));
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

/// Validate and normalize a parsed bbox `[minx, miny, maxx, maxy]` against its coordinate CRS.
pub fn resolve_input_bbox(
    mut bbox: [f64; 4],
    coord_crs: Option<&cogzilla_proj::CrsModel>,
) -> Result<[f64; 4], TilerError> {
    if !bbox.iter().all(|v| v.is_finite()) {
        return Err(TilerError::BadRequest(
            "invalid bbox: coordinates must be finite".into(),
        ));
    }
    if bbox[1] >= bbox[3] {
        return Err(TilerError::BadRequest(format!(
            "invalid bbox: miny ({}) must be less than maxy ({})",
            bbox[1], bbox[3]
        )));
    }
    let is_geo = coord_crs.is_none_or(cogzilla_proj::CrsModel::is_geographic);
    if is_geo
        && (bbox[0] < -180.0 || bbox[0] > 180.0)
        && (bbox[2] < -180.0 || bbox[2] > 180.0)
        && let (Some(n0), Some(n2)) = (
            cogzilla_proj::normalize_geographic_lon(bbox[0]),
            cogzilla_proj::normalize_geographic_lon(bbox[2]),
        )
    {
        let shift = n0 - bbox[0];
        if (bbox[2] + shift - n2).abs() < 1e-9 || (bbox[2] - bbox[0]) <= 360.0 {
            bbox[0] += shift;
            bbox[2] += shift;
        }
    }
    if bbox[0] > bbox[2] {
        if is_geo && bbox[0] >= -180.0 && bbox[0] <= 180.0 && bbox[2] >= -180.0 && bbox[2] <= 180.0
        {
            bbox[2] += 360.0;
        } else {
            return Err(TilerError::BadRequest(format!(
                "invalid bbox: minx ({}) must be less than maxx ({})",
                bbox[0], bbox[2]
            )));
        }
    } else if bbox[0] == bbox[2] {
        return Err(TilerError::BadRequest(format!(
            "invalid bbox: minx ({}) must be less than maxx ({})",
            bbox[0], bbox[2]
        )));
    }
    Ok(bbox)
}

/// A `pixel_selection` by name: TiTiler's names in any case, and `std` for `stdev`.
pub fn parse_pixel_selection(name: &str) -> Option<Selection> {
    let name = name.to_ascii_lowercase();
    Selection::parse(if name == "std" { "stdev" } else { &name })
}

/// Whether a request's values are the raster's own whole numbers, which `mean` and `median`
/// are cast back to; only then does the cast lose anything.
pub fn reads_whole_numbers(
    unscale: bool,
    bands: &BandRequest,
    sample_type: cogzilla_raster::SampleType,
) -> bool {
    !unscale
        && matches!(
            bands,
            BandRequest::Single { .. } | BandRequest::Rgb { .. } | BandRequest::MultiBand { .. }
        )
        && !matches!(
            sample_type,
            cogzilla_raster::SampleType::Float16
                | cogzilla_raster::SampleType::Float32
                | cogzilla_raster::SampleType::Float64
                | cogzilla_raster::SampleType::CInt16
                | cogzilla_raster::SampleType::CInt32
                | cogzilla_raster::SampleType::CFloat32
                | cogzilla_raster::SampleType::CFloat64
        )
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
        ["mosaic" | "mosaicjson", _, "tilejson.json" | "map.html" | "WMTSCapabilities.xml"]
        | ["mosaic" | "mosaicjson", "tilejson.json" | "map.html" | "WMTSCapabilities.xml"] => true,
        _ => false,
    }
}

/// Whether a route applies `algorithm`.
pub fn route_applies_algorithm(segs: &[&str]) -> bool {
    let norm = normalize_mosaic_segs(segs);
    let segs = norm.as_ref();
    if !matches!(segs.first(), Some(&("cog" | "stac" | "mosaicjson" | "mosaic"))) {
        return false;
    }
    let named = |route: &str| {
        segs.get(1)
            .is_some_and(|s| *s == route || s.strip_prefix(route).is_some_and(|ext| ext.starts_with('.')))
    };
    matches!(
        segs.last(),
        Some(&("tilejson.json" | "map.html" | "WMTSCapabilities.xml"))
    ) || (segs.get(1) == Some(&"tiles") && segs.len() > 3)
        || ["preview", "bbox", "feature", "statistics"]
            .iter()
            .any(|r| named(r))
}

/// Borrowed view of query fields needed by [`validate_query`].
pub struct ValidateQueryInput<'a> {
    pub errors: &'a [String],
    pub algorithm: Option<&'a str>,
    pub keys: &'a [String],
    pub minzoom: Option<u8>,
    pub maxzoom: Option<u8>,
}

pub fn validate_query(segs: &[&str], pq: &ValidateQueryInput<'_>) -> Result<(), String> {
    let norm = normalize_mosaic_segs(segs);
    let segs = norm.as_ref();
    let family = segs.first().copied().unwrap_or("");
    if !matches!(
        family,
        "cog" | "stac" | "mosaicjson" | "mosaic" | "tiles" | "colorMaps"
    ) {
        return Ok(());
    }
    if let Some(e) = pq.errors.first() {
        return Err(e.clone());
    }
    if let Some(alg) = pq.algorithm
        && !crate::algorithms::is_supported_algorithm(alg)
    {
        return Err(format!(
            "algorithm '{alg}' is not supported (supported: {})",
            crate::algorithms::supported_algorithms_display()
        ));
    }

    if family != "tiles" && family != "colorMaps" {
        let last = segs.last().copied().unwrap_or("");
        let tms = if matches!(last, "tilejson.json" | "map.html" | "WMTSCapabilities.xml")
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
            && cogzilla_tms::lookup_tms(tms).is_none()
        {
            return Err(format!(
                "tile matrix set '{tms}' is not supported (see /tileMatrixSets)"
            ));
        }
    }

    let has = |names: &[&str]| pq.keys.iter().find(|k| names.contains(&k.as_str())).cloned();
    let route = |name: &str| {
        matches!(segs[0], "cog" | "stac" | "mosaicjson" | "mosaic")
            && segs
                .get(1)
                .is_some_and(|s| *s == name || s.starts_with(&format!("{name}.")))
    };
    let is_ogc_map =
        matches!(segs[0], "cog" | "stac" | "mosaicjson" | "mosaic") && segs.get(1) == Some(&"map");
    let is_tileset_meta = matches!(segs[0], "cog" | "stac" | "mosaicjson" | "mosaic")
        && segs.get(1) == Some(&"tiles")
        && segs.len() <= 3;
    let is_vector_tile = route("tiles")
        && segs
            .last()
            .is_some_and(|s| s.ends_with(".geojson") || s.ends_with(".mvt") || s.ends_with(".pbf"));
    if family != "colorMaps"
        && let Some(k) = has(&["orientation"])
    {
        return Err(format!(
            "parameter '{k}' is only supported on /colorMaps routes"
        ));
    }
    if !(route("preview")
        || route("bbox")
        || route("feature")
        || route("contours")
        || is_ogc_map
        || route("wms")
        || route("statistics")
        || family == "colorMaps")
        && let Some(k) = has(&["width", "height"])
    {
        return Err(format!(
            "parameter '{k}' is only supported on preview, bbox, feature, contours, map, wms, statistics, and colorMaps routes"
        ));
    }
    if !(route("preview")
        || route("bbox")
        || route("feature")
        || route("contours")
        || is_vector_tile
        || is_ogc_map
        || route("statistics"))
        && let Some(k) = has(&["dst_crs"])
    {
        return Err(format!(
            "parameter '{k}' is only supported on preview, bbox, feature, contours, map, and statistics routes"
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
        return Err(format!(
            "parameter '{k}' is only supported on bounds, info, contours, tiles, map, and wms routes"
        ));
    }
    if route("statistics") || route("asset_statistics") {
        if let Some(k) = has(&["algorithm"])
            && !(segs[0] == "cog" || (segs[0] == "stac" && route("statistics")))
        {
            return Err(format!(
                "parameter '{k}' is only supported on /cog/statistics and /stac/statistics routes"
            ));
        }
        if !(matches!(segs[0], "cog" | "mosaic" | "mosaicjson")
            || (segs[0] == "stac" && route("statistics")))
            && let Some(k) = has(&["expression", "expr", "index"])
        {
            return Err(format!(
                "parameter '{k}' is only supported on /cog/statistics, /stac/statistics, and mosaic statistics routes"
            ));
        }
    } else if let Some(k) = has(&["p", "histogram_bins", "histogram_range", "categorical", "c"]) {
        return Err(format!(
            "parameter '{k}' is only supported on statistics routes"
        ));
    }
    if route("point") || route("points") || route("profile") {
        if let Some(k) = has(&["algorithm"]) {
            return Err(format!(
                "parameter '{k}' is not supported on point/profile routes"
            ));
        }
    } else if !(route("bbox")
        || route("feature")
        || route("statistics")
        || route("contours")
        || (matches!(segs[0], "mosaicjson" | "mosaic") && route("assets")))
        && let Some(k) = has(&["coord_crs"])
    {
        return Err(format!(
            "parameter '{k}' is not supported on this route"
        ));
    }
    if route("bbox")
        && segs.len() >= 4
        && let Some(k) = has(&["width", "height"])
    {
        return Err(format!(
            "parameter '{k}' is not supported when explicit {{w}}x{{h}} dimensions are given"
        ));
    }
    if (route("preview") || route("feature"))
        && segs.len() >= 3
        && let Some(k) = has(&["width", "height"])
    {
        return Err(format!(
            "parameter '{k}' is not supported when explicit {{w}}x{{h}} dimensions are given"
        ));
    }
    let last_seg = segs.last().copied().unwrap_or("");
    if !matches!(
        last_seg,
        "tilejson.json" | "map.html" | "WMTSCapabilities.xml"
    ) && !is_tileset_meta
    {
        if let Some(k) = has(&["minzoom", "maxzoom", "tile_format", "tile_scale"]) {
            return Err(format!(
                "parameter '{k}' is only supported on tilejson.json, map.html, tiles, and WMTSCapabilities.xml routes"
            ));
        }
    } else if let (Some(minz), Some(maxz)) = (pq.minzoom, pq.maxzoom)
        && minz > maxz
    {
        return Err(format!("minzoom ({minz}) must be <= maxzoom ({maxz})"));
    }
    Ok(())
}

/// Apply optional `?width=` / `?height=` overrides onto aspect-preserving float dimensions,
/// preserving exact unrounded aspect ratio when only one axis is specified (matching `rio-tiler`).
pub fn resolve_query_dims_f64(
    default_w: f64,
    default_h: f64,
    q_w: Option<u32>,
    q_h: Option<u32>,
) -> (u32, u32) {
    match (q_w, q_h) {
        (Some(w), Some(h)) => (w.clamp(1, 4096), h.clamp(1, 4096)),
        (Some(w), None) => {
            let w = w.clamp(1, 4096);
            let h = ((w as f64 * (default_h / default_w.max(1e-9))).round() as u32)
                .clamp(1, 4096);
            (w, h)
        }
        (None, Some(h)) => {
            let h = h.clamp(1, 4096);
            let w = ((h as f64 * (default_w / default_h.max(1e-9))).round() as u32)
                .clamp(1, 4096);
            (w, h)
        }
        (None, None) => (
            default_w.round().clamp(1.0, 4096.0) as u32,
            default_h.round().clamp(1.0, 4096.0) as u32,
        ),
    }
}

/// Apply optional `?width=` / `?height=` overrides onto aspect-preserving default dimensions.
pub fn resolve_query_dims(
    default_w: u32,
    default_h: u32,
    q_w: Option<u32>,
    q_h: Option<u32>,
) -> (u32, u32) {
    resolve_query_dims_f64(default_w as f64, default_h as f64, q_w, q_h)
}

/// Strip TileJSON/WMTS-only query parameters so they are not forwarded into tile URL templates.
pub fn filter_tile_template_query(raw_query: &str) -> String {
    raw_query
        .split('&')
        .filter(|pair| {
            let k = query_key(pair.split('=').next().unwrap_or(""));
            !pair.is_empty()
                && !matches!(
                    k.as_ref(),
                    "minzoom" | "maxzoom" | "tile_format" | "tile_scale" | "use_epsg" | "zooms"
                )
        })
        .collect::<Vec<_>>()
        .join("&")
}

/// Apply TiTiler `minzoom`, `maxzoom`, `tile_format`, and `tile_scale` query overrides to a
/// TileJSON document, stripping those TileJSON-only params from the forwarded tile URL template.
#[allow(clippy::too_many_arguments)]
pub fn apply_tilejson_overrides(
    tj: &mut serde_json::Value,
    tile_scale: Option<u32>,
    tile_format: Option<&str>,
    minzoom: Option<u8>,
    maxzoom: Option<u8>,
    host: &str,
    route_prefix: &str,
    tms: &str,
    raw_query: &str,
) {
    let origin = if host.starts_with("http://") || host.starts_with("https://") {
        host.to_string()
    } else {
        format!("http://{host}")
    };
    let filtered_query: String = raw_query
        .split('&')
        .filter(|pair| {
            let k = query_key(pair.split('=').next().unwrap_or(""));
            !pair.is_empty()
                && !matches!(
                    k.as_ref(),
                    "minzoom" | "maxzoom" | "tile_format" | "tile_scale"
                )
        })
        .collect::<Vec<_>>()
        .join("&");
    let scale_suffix = match tile_scale {
        Some(sc) if sc > 1 => format!("@{sc}x"),
        _ => String::new(),
    };
    let ext_suffix = tile_format
        .map(|f| format!(".{f}"))
        .unwrap_or_default();
    let tile_url = if filtered_query.is_empty() {
        format!("{origin}/{route_prefix}/tiles/{tms}/{{z}}/{{x}}/{{y}}{scale_suffix}{ext_suffix}")
    } else {
        format!(
            "{origin}/{route_prefix}/tiles/{tms}/{{z}}/{{x}}/{{y}}{scale_suffix}{ext_suffix}?{filtered_query}"
        )
    };
    tj["tiles"] = serde_json::json!([tile_url]);
    let cur_min = tj.get("minzoom").and_then(|v| v.as_u64()).unwrap_or(0) as u8;
    let cur_max = tj.get("maxzoom").and_then(|v| v.as_u64()).unwrap_or(22) as u8;
    let (new_min, new_max) = resolve_zoom_range(cur_min, cur_max, minzoom, maxzoom);
    tj["minzoom"] = serde_json::json!(new_min);
    tj["maxzoom"] = serde_json::json!(new_max);
    if let Some(center) = tj.get_mut("center").and_then(|v| v.as_array_mut())
        && center.len() >= 3
    {
        center[2] = serde_json::json!(new_min);
    }
}

pub fn resolve_zoom_range(
    def_min: u8,
    def_max: u8,
    req_min: Option<u8>,
    req_max: Option<u8>,
) -> (u8, u8) {
    match (req_min, req_max) {
        (Some(mn), Some(mx)) => (mn, mx.max(mn)),
        (Some(mn), None) => (mn, def_max.max(mn)),
        (None, Some(mx)) => (def_min.min(mx), mx),
        (None, None) => (def_min, def_max),
    }
}

pub fn apply_info_bounds_crs(
    info: &mut serde_json::Value,
    wgs84_bounds: [f64; 4],
    bounds_crs: Option<&(cogzilla_proj::CrsModel, u16)>,
) -> Result<(), TilerError> {
    if let Some((dst_crs, dst_epsg)) = bounds_crs {
        let proj_bounds = crate::geo::reproject_wgs84_bounds(wgs84_bounds, dst_crs)?;
        info["bounds"] = serde_json::json!(proj_bounds);
        info["crs"] = serde_json::json!(format!(
            "http://www.opengis.net/def/crs/EPSG/0/{dst_epsg}"
        ));
    }
    Ok(())
}
