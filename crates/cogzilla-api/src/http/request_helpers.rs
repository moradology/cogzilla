
use cogzilla_tiler::deps::proj::TileCoord;
use bytes::Bytes;
use cogzilla_tiler::deps::catalog::catalog::MosaicJsonCatalog;
use cogzilla_tiler::deps::kernel::CustomColormap;
use cogzilla_tiler::deps::proj::tile_bounds_3857;
use cogzilla_tiler::RenderStyle;
use crate::engine::{EngineError, TileEngine};
use crate::http::{Resp, RespBody};
use crate::http::query::ParsedQuery;
use crate::stats::PolygonMask;
use http_body_util::{BodyExt, Full};
use hyper::{Response, StatusCode};
use hyper::header::{ACCESS_CONTROL_ALLOW_ORIGIN, CONTENT_TYPE, HeaderValue};
use std::sync::Arc;
pub(super) fn web_mercator_buffered_3857_bbox(z: u8, x: u32, y: u32, buffer: f32, tile_size: u32) -> [f64; 4] {
    let (min_x, min_y, max_x, max_y) = tile_bounds_3857(TileCoord { z, x, y });
    let ratio = buffer as f64 / tile_size as f64;
    let (pad_x, pad_y) = ((max_x - min_x) * ratio, (max_y - min_y) * ratio);
    [min_x - pad_x, min_y - pad_y, max_x + pad_x, max_y + pad_y]
}

/// Resolved tile grid plan for integer-buffered (base `GeoBox` + `buffer_px`) and
/// fractional-buffered (already-expanded `GeoBox` + `buffer_px == 0`) tile requests.
pub(super) struct TileGridPlan {
    pub(super) geobox: cogzilla_tiler::deps::tms::GeoBox,
    pub(super) buffer_px: u32,
    pub(super) out_dim: u32,
    pub(super) out_bbox: [f64; 4],
}

pub(super) fn build_tile_geobox(
    tms_def: &cogzilla_tiler::deps::tms::TmsDef,
    tms_name: &str,
    z: u8,
    x: u32,
    y: u32,
    tile_size: u32,
    buffer: f32,
) -> Result<TileGridPlan, EngineError> {
    let oob = || EngineError::NotFound(format!("Tile {z}/{x}/{y} is outside {tms_name} matrix"));
    if buffer.fract() == 0.0 {
        let geobox = cogzilla_tiler::deps::tms::GeoBox::from_tms_tile(tms_def, z, x, y, Some(tile_size))
            .map_err(|_| oob())?;
        let buffer_px = buffer as u32;
        let (out_dim, out_bbox) = if buffer_px == 0 {
            (tile_size, geobox.bounds())
        } else {
            let padded = geobox.pad_pixels(buffer_px)?;
            (padded.width, padded.bounds())
        };
        Ok(TileGridPlan { geobox, buffer_px, out_dim, out_bbox })
    } else {
        let out_bbox = tms_def.tile_bounds(z, x, y, buffer, tile_size).ok_or_else(oob)?;
        let out_dim = (tile_size as f32 + 2.0 * buffer).round() as u32;
        let geobox = cogzilla_tiler::deps::tms::GeoBox::from_bbox(
            out_bbox,
            tms_def.crs_model()?,
            out_dim,
            out_dim,
        )?
        .try_with_epsg(tms_def.epsg)?;
        Ok(TileGridPlan { geobox, buffer_px: 0, out_dim, out_bbox })
    }
}

pub(super) fn resolve_custom_lut_opt(
    pq: &ParsedQuery,
    cog: Option<&cogzilla_tiler::deps::io::OpenedCog>,
    bands: &RenderStyle,
) -> Result<Option<CustomColormap>, EngineError> {
    if let Some(ref j) = pq.custom_colormap_json {
        return CustomColormap::parse_opt(j, !pq.rescale.is_empty(), pq.colormap_type_linear)
            .map_err(EngineError::BadRequest);
    }
    if let Some(cog) = cog
        && has_embedded_palette(pq, cog, bands)
        && let Some(ref pal) = cog.index.color_map
    {
        return Ok(Some(CustomColormap::from_rgba_palette(pal)));
    }
    Ok(None)
}

pub(super) fn resolve_custom_lut(
    pq: &ParsedQuery,
    cog: &cogzilla_tiler::deps::io::OpenedCog,
    bands: &RenderStyle,
) -> Result<Option<CustomColormap>, EngineError> {
    resolve_custom_lut_opt(pq, Some(cog), bands)
}

pub(super) fn has_embedded_palette(
    pq: &ParsedQuery,
    cog: &cogzilla_tiler::deps::io::OpenedCog,
    bands: &RenderStyle,
) -> bool {
    pq.custom_colormap_json.is_none()
        && !pq.colormap_explicit
        && pq.rescale.is_empty()
        && matches!(bands, RenderStyle::SingleBand { .. })
        && cog.index.color_map.is_some()
}

pub(super) fn plain_full_resp(
    status: StatusCode,
    body: impl Into<Bytes>,
    content_type: &'static str,
) -> Response<Full<Bytes>> {
    let mut resp = Response::new(Full::new(body.into()));
    *resp.status_mut() = status;
    resp.headers_mut().insert(CONTENT_TYPE, HeaderValue::from_static(content_type));
    resp.headers_mut().insert(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
    resp
}

pub(super) fn plain_resp(
    status: StatusCode,
    body: impl Into<Bytes>,
    content_type: &'static str,
) -> Resp {
    plain_full_resp(status, body, content_type).map(RespBody::Full)
}

/// TTL for remote MosaicJSON documents before re-fetching to pick up upstream updates.
const REMOTE_MOSAICJSON_TTL: std::time::Duration = std::time::Duration::from_secs(60);

fn local_file_stamp(uri: &str) -> Option<crate::engine::LocalFileStamp> {
    crate::engine::local_file_stamp(uri)
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

pub(super) async fn load_mosaicjson(
    engine: &TileEngine,
    uri: &str,
) -> Result<Arc<MosaicJsonCatalog>, EngineError> {
    load_mosaicjson_with_hash(engine, uri)
        .await
        .map(|(cat, _)| cat)
}

pub(super) async fn load_mosaicjson_with_hash(
    engine: &TileEngine,
    uri: &str,
) -> Result<(Arc<MosaicJsonCatalog>, u64), EngineError> {
    cogzilla_tiler::deps::io::check_uri_allowed(uri)?;
    if let Some(cached) = engine.mosaicjson_cache.get(uri) {
        let fresh = match cached.validator {
            crate::engine::MosaicJsonValidator::Local(prev) => {
                local_file_stamp(uri).is_some_and(|cur| cur == prev)
            }
            crate::engine::MosaicJsonValidator::Remote { fetched_at } => {
                fetched_at.elapsed() < REMOTE_MOSAICJSON_TTL
            }
        };
        if fresh {
            return Ok((cached.catalog, cached.content_hash));
        }
        engine.mosaicjson_cache.remove(uri);
    }
    let pre_stamp = local_file_stamp(uri);
    let bytes = engine.store.fetch_uri_bytes(uri, MAX_POST_BODY_BYTES).await?;
    let decoded_buf: Vec<u8>;
    let json_bytes: &[u8] = if bytes.len() >= 2 && bytes[0] == 0x1f && bytes[1] == 0x8b {
        decoded_buf = cogzilla_tiler::deps::codec::decompress_gzip_limited(&bytes, MAX_POST_BODY_BYTES)
            .map_err(|e| EngineError::BadRequest(format!("invalid gzipped MosaicJSON: {e}")))?;
        &decoded_buf
    } else {
        &bytes
    };
    let content_hash = fnv1a64(json_bytes);
    let entry_bytes = (json_bytes.len().saturating_add(uri.len()).max(1)) as u64;
    let cat = MosaicJsonCatalog::from_json_str(&String::from_utf8_lossy(json_bytes))?;
    cat.validate_for_parent_uri(uri).map_err(|e| match e {
        cogzilla_tiler::deps::catalog::CatalogError::Io(io) => EngineError::Io(io),
        other => EngineError::BadRequest(other.to_string()),
    })?;
    let cat = Arc::new(cat);
    let validator = match pre_stamp {
        Some(stamp) => crate::engine::MosaicJsonValidator::Local(stamp),
        None => crate::engine::MosaicJsonValidator::Remote {
            fetched_at: std::time::Instant::now(),
        },
    };
    engine.mosaicjson_cache.insert(
        uri.to_string(),
        crate::engine::MosaicJsonCacheEntry {
            catalog: Arc::clone(&cat),
            validator,
            content_hash,
        },
        entry_bytes,
    );
    Ok((cat, content_hash))
}

pub(super) const MAX_POST_BODY_BYTES: usize = 16 * 1024 * 1024;

pub(super) fn max_statistics_features() -> usize {
    crate::config::Config::global().max_statistics_features
}

pub(super) fn body_timeout_secs() -> u64 {
    crate::config::Config::global().body_timeout_secs
}

/// Maximum numeric coordinate scalars per `"coordinates"` geometry field (derived from
/// `cogzilla_zonal::polygon::MAX_POLYGON_VERTICES * 3` for up to 3-D vertices) enforced BEFORE
/// building a `serde_json::Value` (#1690).
const MAX_GEOJSON_VERTICES: usize = cogzilla_tiler::deps::zonal::polygon::MAX_POLYGON_VERTICES;
const MAX_GEOJSON_COORD_NUMBERS_PER_GEOM: usize = MAX_GEOJSON_VERTICES * 3;

/// Zero-allocation linear byte preflight over an inline GeoJSON payload enforcing feature count
/// and per-geometry coordinate count BEFORE `serde_json::from_slice::<serde_json::Value>` expands
/// the JSON tree (#1690).
pub(super) fn preflight_geojson_bytes(
    body_bytes: &[u8],
    max_features: usize,
    max_coord_numbers: usize,
) -> Result<(), EngineError> {
    #[derive(Clone, Copy)]
    enum KeyHint {
        None,
        Features,
        Coordinates,
    }
    enum Frame {
        Obj { expect_key: bool, pending: KeyHint },
        Arr { is_features: bool, count: usize, expect_elem: bool },
    }
    const MAX_JSON_DEPTH: usize = 128;
    let mut stack: Vec<Frame> = Vec::with_capacity(16);
    let mut coords_depth: Option<usize> = None;
    let mut coord_nums = 0usize;
    let mut i = 0usize;
    let n = body_bytes.len();

    while i < n {
        let b = body_bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if matches!(b, b',' | b':') {
            if b == b',' {
                match stack.last_mut() {
                    Some(Frame::Obj { expect_key, pending }) => {
                        *expect_key = true;
                        *pending = KeyHint::None;
                    }
                    Some(Frame::Arr { expect_elem, .. }) => *expect_elem = true,
                    None => {}
                }
            }
            i += 1;
            continue;
        }
        if matches!(b, b'}' | b']') {
            stack.pop();
            if coords_depth.is_some_and(|d| stack.len() < d) {
                coords_depth = None;
                coord_nums = 0;
            }
            i += 1;
            continue;
        }

        // Entering a value in an array: count feature elements at the `"features"` array level.
        if let Some(Frame::Arr { is_features, count, expect_elem }) = stack.last_mut()
            && *expect_elem
        {
            *expect_elem = false;
            if *is_features {
                *count += 1;
                if max_features > 0 && *count > max_features {
                    return Err(EngineError::BadRequest(format!(
                        "FeatureCollection exceeds max {max_features} features"
                    )));
                }
            }
        }

        match b {
            b'"' => {
                let start = i + 1;
                i += 1;
                let mut escaped = false;
                while i < n {
                    let c = body_bytes[i];
                    if escaped {
                        escaped = false;
                    } else if c == b'\\' {
                        escaped = true;
                    } else if c == b'"' {
                        break;
                    }
                    i += 1;
                }
                let raw_key = &body_bytes[start..i.min(n)];
                if i < n {
                    i += 1;
                }
                let depth = stack.len();
                if let Some(Frame::Obj { expect_key, pending }) = stack.last_mut() {
                    if *expect_key {
                        *expect_key = false;
                        // Match `"features"` only at root object depth (1) so nested
                        // `properties.features` arrays never trigger a false 400 (#1690).
                        *pending = if raw_key == b"features" && depth == 1 {
                            KeyHint::Features
                        } else if raw_key == b"coordinates" {
                            KeyHint::Coordinates
                        } else {
                            KeyHint::None
                        };
                    } else {
                        *pending = KeyHint::None;
                    }
                }
            }
            b'{' => {
                if stack.len() >= MAX_JSON_DEPTH {
                    return Err(EngineError::BadRequest(format!(
                        "invalid GeoJSON: nesting depth exceeds limit ({MAX_JSON_DEPTH})"
                    )));
                }
                if let Some(Frame::Obj { pending, .. }) = stack.last_mut() {
                    *pending = KeyHint::None;
                }
                stack.push(Frame::Obj { expect_key: true, pending: KeyHint::None });
                i += 1;
            }
            b'[' => {
                if stack.len() >= MAX_JSON_DEPTH {
                    return Err(EngineError::BadRequest(format!(
                        "invalid GeoJSON: nesting depth exceeds limit ({MAX_JSON_DEPTH})"
                    )));
                }
                let hint = match stack.last_mut() {
                    Some(Frame::Obj { pending, .. }) => {
                        let h = *pending;
                        *pending = KeyHint::None;
                        h
                    }
                    _ => KeyHint::None,
                };
                let is_features = matches!(hint, KeyHint::Features);
                stack.push(Frame::Arr { is_features, count: 0, expect_elem: true });
                if matches!(hint, KeyHint::Coordinates) && coords_depth.is_none() {
                    coords_depth = Some(stack.len());
                    coord_nums = 0;
                }
                i += 1;
            }
            b'-' | b'0'..=b'9' => {
                if coords_depth.is_some() {
                    coord_nums += 1;
                    if coord_nums > max_coord_numbers {
                        return Err(EngineError::BadRequest(format!(
                            "GeoJSON geometry exceeds maximum vertex limit ({})",
                            max_coord_numbers / 3
                        )));
                    }
                }
                if let Some(Frame::Obj { pending, .. }) = stack.last_mut() {
                    *pending = KeyHint::None;
                }
                while i < n
                    && matches!(
                        body_bytes[i],
                        b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E'
                    )
                {
                    i += 1;
                }
            }
            _ => {
                if let Some(Frame::Obj { pending, .. }) = stack.last_mut() {
                    *pending = KeyHint::None;
                }
                while i < n && body_bytes[i].is_ascii_alphabetic() {
                    i += 1;
                }
                if i < n && body_bytes[i] == b {
                    i += 1;
                }
            }
        }
    }
    Ok(())
}

/// Preflight feature/vertex bounds without allocating a JSON tree, then parse into `serde_json::Value` (#1690).
pub(super) fn parse_bounded_geojson(body_bytes: &[u8]) -> Result<serde_json::Value, EngineError> {
    preflight_geojson_bytes(
        body_bytes,
        max_statistics_features(),
        MAX_GEOJSON_COORD_NUMBERS_PER_GEOM,
    )?;
    serde_json::from_slice(body_bytes)
        .map_err(|e| EngineError::BadRequest(format!("invalid GeoJSON: {e}")))
}

pub(super) fn check_feature_collection_len(len: usize) -> Result<(), EngineError> {
    let cap = max_statistics_features();
    if cap > 0 && len > cap {
        return Err(EngineError::BadRequest(format!("FeatureCollection exceeds max {cap} features (got {len})")));
    }
    Ok(())
}

fn is_null_geometry_feature(feat: &serde_json::Value) -> bool {
    feat.get("type").and_then(|v| v.as_str()) == Some("Feature")
        && matches!(feat.get("geometry"), Some(serde_json::Value::Null))
}

pub(super) fn parse_feature_mask_or_null(
    feat: &serde_json::Value,
    coord_crs: Option<&cogzilla_tiler::deps::proj::CrsModel>,
) -> Result<(PolygonMask, [f64; 4]), EngineError> {
    if is_null_geometry_feature(feat) {
        return Ok((PolygonMask::empty(), [0.0; 4]));
    }
    Ok(PolygonMask::from_geojson_in_crs(feat, coord_crs)?)
}

fn wrap_feature_error(idx: usize, feat: &serde_json::Value, err: EngineError) -> EngineError {
    let prefix = match feat.get("id") {
        Some(serde_json::Value::String(s)) => format!("features[{idx}] (id={s:?})"),
        Some(v) if !v.is_null() => format!("features[{idx}] (id={v})"),
        _ => format!("features[{idx}]"),
    };
    match err {
        EngineError::BadRequest(msg) => EngineError::BadRequest(format!("{prefix}: {msg}")),
        other => other,
    }
}

fn insert_feature_stats(feat: &mut serde_json::Value, stats: serde_json::Value) {
    if let Some(props) = feat.get_mut("properties").and_then(|v| v.as_object_mut()) {
        props.insert("statistics".into(), stats);
    } else if let Some(obj) = feat.as_object_mut() {
        obj.insert("properties".into(), serde_json::json!({"statistics": stats}));
    }
}

pub(super) fn fc_worker_count(n: usize) -> usize {
    std::thread::available_parallelism().map(|p| p.get()).unwrap_or(4).clamp(2, 16).min(n)
}

pub(super) async fn run_feature_collection_stats<T, F, Fut>(
    geojson: &mut serde_json::Value,
    fc_crs: Option<&cogzilla_tiler::deps::proj::CrsModel>,
    compute: F,
) -> Result<Vec<T>, EngineError>
where
    T: Send + 'static,
    F: Fn(Arc<PolygonMask>, [f64; 4]) -> Fut + Send + Sync + 'static,
    Fut: std::future::Future<Output = Result<(serde_json::Value, T), EngineError>> + Send + 'static,
{
    let features = geojson
        .get_mut("features")
        .and_then(|v| v.as_array_mut())
        .ok_or_else(|| EngineError::BadRequest("FeatureCollection missing 'features' array".into()))?;
    check_feature_collection_len(features.len())?;
    let n_feats = features.len();
    let parsed: Vec<_> = features
        .iter()
        .enumerate()
        .map(|(idx, feat)| {
            parse_feature_mask_or_null(feat, fc_crs)
                .map(|(m, b)| (Arc::new(m), b))
                .map_err(|e| wrap_feature_error(idx, feat, e))
        })
        .collect::<Result<_, _>>()?;
    let mut extras = Vec::with_capacity(n_feats);
    if n_feats <= 1 {
        for (idx, (mask, bbox)) in parsed.into_iter().enumerate() {
            let (stats, extra) = compute(mask, bbox)
                .await
                .map_err(|e| wrap_feature_error(idx, &features[idx], e))?;
            insert_feature_stats(&mut features[idx], stats);
            extras.push(extra);
        }
    } else {
        const MAX_FC_BUSY_RETRIES_PER_FEATURE: u8 = 2;
        let compute = Arc::new(compute);
        let upstream_tracker = cogzilla_tiler::deps::io::current_upstream_wait_tracker();
        let mut set = tokio::task::JoinSet::new();
        let mut pending: std::collections::VecDeque<(usize, u8)> =
            (0..n_feats).map(|i| (i, 0u8)).collect();
        let mut cur_max_workers = fc_worker_count(n_feats);
        while !pending.is_empty() || !set.is_empty() {
            while set.len() < cur_max_workers
                && let Some((idx, retries)) = pending.pop_front()
            {
                let (mask, bbox) = parsed[idx].clone();
                let compute_c = Arc::clone(&compute);
                let tracker_c = upstream_tracker.clone();
                let was_parallel = cur_max_workers > 1;
                set.spawn(async move {
                    let res = cogzilla_tiler::deps::io::maybe_scope_upstream_wait(
                        tracker_c,
                        compute_c(mask, bbox),
                    )
                    .await;
                    (idx, retries, was_parallel, res)
                });
            }
            let Some(joined) = set.join_next().await else {
                break;
            };
            let (idx, retries, was_parallel, res) = joined
                .map_err(|e| EngineError::BadRequest(format!("statistics worker failed: {e}")))?;
            match res {
                Ok((stats, extra)) => {
                    insert_feature_stats(&mut features[idx], stats);
                    extras.push(extra);
                }
                Err(EngineError::Work(cogzilla_tiler::deps::raster::WorkError::Busy { .. }))
                    if !set.is_empty() && retries < MAX_FC_BUSY_RETRIES_PER_FEATURE =>
                {
                    // Sibling workers of this FeatureCollection are still active; throttle
                    // parallelism and retry (bounded) once an active worker releases its lease (#1755).
                    cur_max_workers = set.len().max(1);
                    pending.push_front((idx, retries + 1));
                }
                Err(EngineError::Work(cogzilla_tiler::deps::raster::WorkError::Busy { .. }))
                    if was_parallel && retries < MAX_FC_BUSY_RETRIES_PER_FEATURE =>
                {
                    // Sibling finished right before this Busy was joined; do one fresh serial
                    // admission attempt before shedding with 503 (#1755).
                    cur_max_workers = 1;
                    pending.push_front((idx, retries + 1));
                }
                Err(e) => return Err(wrap_feature_error(idx, &features[idx], e)),
            }
        }
    }
    Ok(extras)
}

async fn read_limited_body_with_limit_and_timeout<B>(
    body: B,
    max_bytes: usize,
    timeout_secs: u64,
) -> Result<Bytes, EngineError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    use bytes::Buf;
    let read_fut = async move {
        let mut out = bytes::BytesMut::new();
        tokio::pin!(body);
        while let Some(frame_res) = body.frame().await {
            let frame = frame_res.map_err(|e| EngineError::BadRequest(format!("body read error: {e}")))?;
            if let Ok(mut data) = frame.into_data() {
                if out.len().saturating_add(data.remaining()) > max_bytes {
                    let msg = if max_bytes >= 1024 * 1024 && max_bytes.is_multiple_of(1024 * 1024) {
                        format!("request body exceeds {} MiB limit", max_bytes / (1024 * 1024))
                    } else if max_bytes >= 1024 && max_bytes.is_multiple_of(1024) {
                        format!("request body exceeds {} KiB limit", max_bytes / 1024)
                    } else {
                        format!("request body exceeds {max_bytes} byte limit")
                    };
                    return Err(EngineError::PayloadTooLarge(msg));
                }
                while data.has_remaining() {
                    let chunk = data.chunk();
                    out.extend_from_slice(chunk);
                    let n = chunk.len();
                    data.advance(n);
                }
            }
        }
        Ok(out.freeze())
    };
    if timeout_secs == 0 {
        read_fut.await
    } else {
        tokio::time::timeout(std::time::Duration::from_secs(timeout_secs), read_fut)
            .await
            .map_err(|_| EngineError::RequestTimeout(format!("request body read timed out after {timeout_secs}s")))?
    }
}

pub(super) async fn read_limited_body_with_timeout<B>(body: B, timeout_secs: u64) -> Result<Bytes, EngineError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    read_limited_body_with_limit_and_timeout(body, MAX_POST_BODY_BYTES, timeout_secs).await
}

pub(super) async fn read_limited_body<B>(body: B) -> Result<Bytes, EngineError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    read_limited_body_with_timeout(body, body_timeout_secs()).await
}

#[cfg(feature = "pgstac")]
pub(super) async fn read_limited_body_max<B>(body: B, max_bytes: usize) -> Result<Bytes, EngineError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let cap = max_bytes.min(MAX_POST_BODY_BYTES);
    read_limited_body_with_limit_and_timeout(body, cap, body_timeout_secs()).await
}

pub(super) async fn open_first_mosaic_cog(
    engine: &TileEngine,
    urls: &[String],
) -> Result<Arc<cogzilla_tiler::deps::io::OpenedCog>, EngineError> {
    let mut last_err: Option<EngineError> = None;
    for u in urls.iter().take(16) {
        match engine.store.open_uri(u).await {
            Ok(c) => return Ok(c),
            Err(e) if e.is_fatal() => return Err(EngineError::Io(e)),
            Err(e) => last_err = Some(crate::engine::asset_fetch_error(u, e)),
        }
    }
    Err(last_err.unwrap_or_else(|| EngineError::BadGateway("mosaic contains no readable scenes".into())))
}

pub(super) async fn open_query_urls(
    engine: &TileEngine,
    urls: &[String],
    nodata: Option<f64>,
) -> Result<Vec<Arc<cogzilla_tiler::deps::io::OpenedCog>>, EngineError> {
    open_query_urls_exact(engine, urls, nodata, None, None).await
}

pub(super) async fn open_query_urls_exact(
    engine: &TileEngine,
    urls: &[String],
    nodata: Option<f64>,
    nodata_i64: Option<i64>,
    nodata_u64: Option<u64>,
) -> Result<Vec<Arc<cogzilla_tiler::deps::io::OpenedCog>>, EngineError> {
    if urls.is_empty() {
        return Err(EngineError::BadRequest("missing ?url=... query parameter".to_string()));
    }
    if urls.len() > 16 {
        return Err(EngineError::BadRequest(format!("too many ?url= parameters ({}, maximum 16)", urls.len())));
    }
    if urls.len() == 1 {
        let cog = engine.store.open_uri(&urls[0]).await?;
        return Ok(vec![engine.store.with_nodata_exact(&cog, nodata, nodata_i64, nodata_u64)]);
    }
    let mut js = tokio::task::JoinSet::new();
    let tracker = cogzilla_tiler::deps::io::current_upstream_wait_tracker();
    for (idx, u) in urls.iter().enumerate() {
        let (store, url, tracker) = (engine.store.clone(), u.clone(), tracker.clone());
        js.spawn(async move {
            cogzilla_tiler::deps::io::maybe_scope_upstream_wait(tracker, async move {
                Ok::<_, cogzilla_tiler::deps::io::IoError>((idx, store.open_uri(&url).await?))
            })
            .await
        });
    }
    let mut slots: Vec<Option<Arc<cogzilla_tiler::deps::io::OpenedCog>>> = vec![None; urls.len()];
    while let Some(res) = js.join_next().await {
        let (idx, cog) = res.map_err(|e| {
            EngineError::Io(cogzilla_tiler::deps::io::IoError::Fs(std::io::Error::other(format!("open_uri task failed: {e}"))))
        })??;
        slots[idx] = Some(cog);
    }
    slots
        .into_iter()
        .map(|s| {
            let cog = s.ok_or_else(|| {
                EngineError::Io(cogzilla_tiler::deps::io::IoError::Fs(std::io::Error::other("missing opened COG slot")))
            })?;
            Ok(engine.store.with_nodata_exact(&cog, nodata, nodata_i64, nodata_u64))
        })
        .collect()
}

/// Validate freshness of cached source URIs plus any optional `?dem_url=` before a
/// `tile_cache` lookup, and synchronize the tile-cache invalidation epoch.
///
/// Checks `dem_url` even if an earlier URI returned an error so callers that tolerate
/// individual missing assets (e.g. dynamic mosaics) still invalidate a changed DEM.
/// Always calls `engine.sync_tile_cache_epoch()` so stale cached tiles are flushed.
pub(crate) async fn ensure_sources_fresh_for_cache(
    engine: &TileEngine,
    uris: &[String],
    dem_url: Option<&str>,
) -> Result<(), cogzilla_tiler::deps::io::IoError> {
    use cogzilla_tiler::deps::io::UriFreshness;
    let mut first_err = None;
    let mut need_evict = false;

    if !uris.is_empty() {
        match engine.store.ensure_uris_fresh(uris).await {
            Ok(UriFreshness::Fresh) => {}
            Ok(UriFreshness::Changed | UriFreshness::Unknown) => {
                need_evict = true;
            }
            Err(e) => {
                need_evict = true;
                first_err = Some(e);
            }
        }
    }
    if let Some(dem) = dem_url
        && !uris.iter().any(|u| u == dem)
    {
        match engine.store.ensure_uris_fresh(&[dem.to_string()]).await {
            Ok(UriFreshness::Fresh) => {}
            Ok(UriFreshness::Changed | UriFreshness::Unknown) => {
                need_evict = true;
            }
            Err(e) => {
                need_evict = true;
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
        }
    }
    engine.sync_tile_cache_epoch();
    if need_evict {
        let mut all: Vec<&str> = uris.iter().map(String::as_str).collect();
        if let Some(dem) = dem_url
            && !all.contains(&dem)
        {
            all.push(dem);
        }
        engine.tile_cache.evict_uris(&all);
    }
    first_err.map_or(Ok(()), Err)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn load_mosaicjson_revalidates_local_file_on_inplace_modification() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("cogzilla-mj-reval-{}-{nanos}.json", std::process::id()));
        let uri = path.to_str().unwrap();

        let v1 = serde_json::json!({
            "mosaicjson": "0.0.2",
            "version": "1.0.0",
            "minzoom": 0,
            "maxzoom": 4,
            "quadkey_zoom": 0,
            "bounds": [-180.0, -85.0, 180.0, 85.0],
            "tiles": { "0": ["scene_a.tif"] }
        });
        std::fs::write(&path, v1.to_string()).unwrap();

        let engine = TileEngine::new(1024 * 1024);
        let cat1 = load_mosaicjson(&engine, uri).await.unwrap();
        assert_eq!(cat1.maxzoom, 4);
        let hash1 = engine.mosaicjson_source_hash(uri).expect("hash recorded on load");

        // Modify the local MosaicJSON in-place with updated maxzoom and tile list.
        let v2 = serde_json::json!({
            "mosaicjson": "0.0.2",
            "version": "2.0.0-updated",
            "minzoom": 0,
            "maxzoom": 8,
            "quadkey_zoom": 0,
            "bounds": [-180.0, -85.0, 180.0, 85.0],
            "tiles": { "0": ["scene_b_updated.tif", "scene_c_updated.tif"] }
        });
        std::fs::write(&path, v2.to_string()).unwrap();

        // Reload without clearing mosaicjson_cache; revalidation must pick up v2.
        let cat2 = load_mosaicjson(&engine, uri).await.unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(cat2.maxzoom, 8);
        assert_eq!(cat2.doc_version, "2.0.0-updated");
        let hash2 = engine.mosaicjson_source_hash(uri).expect("hash updated on reload");
        assert_ne!(hash1, hash2, "content hash must change when MosaicJSON changes");
    }

    #[test]
    fn web_mercator_buffered_3857_bbox_zero_and_positive_buffer() {
        let (min_x, min_y, max_x, max_y) = tile_bounds_3857(TileCoord { z: 3, x: 2, y: 5 });
        let exact = web_mercator_buffered_3857_bbox(3, 2, 5, 0.0, 256);
        assert_eq!(exact, [min_x, min_y, max_x, max_y]);

        let buffered = web_mercator_buffered_3857_bbox(3, 2, 5, 16.0, 256);
        let pad_x = (max_x - min_x) * (16.0 / 256.0);
        let pad_y = (max_y - min_y) * (16.0 / 256.0);
        assert!((buffered[0] - (min_x - pad_x)).abs() < 1e-6);
        assert!((buffered[1] - (min_y - pad_y)).abs() < 1e-6);
        assert!((buffered[2] - (max_x + pad_x)).abs() < 1e-6);
        assert!((buffered[3] - (max_y + pad_y)).abs() < 1e-6);
    }

    #[test]
    fn build_tile_geobox_handles_integer_fractional_named_tms_and_oob() {
        let wm = cogzilla_tiler::deps::tms::lookup_tms("WebMercatorQuad").unwrap();

        let p0 = build_tile_geobox(wm, "WebMercatorQuad", 2, 1, 1, 256, 0.0).unwrap();
        assert_eq!((p0.buffer_px, p0.out_dim, p0.geobox.width), (0, 256, 256));
        assert_eq!(p0.out_bbox, web_mercator_buffered_3857_bbox(2, 1, 1, 0.0, 256));

        let p_int = build_tile_geobox(wm, "WebMercatorQuad", 2, 1, 1, 256, 8.0).unwrap();
        assert_eq!((p_int.buffer_px, p_int.out_dim, p_int.geobox.width), (8, 272, 256));

        let p_frac = build_tile_geobox(wm, "WebMercatorQuad", 2, 1, 1, 256, 0.5).unwrap();
        assert_eq!((p_frac.buffer_px, p_frac.out_dim, p_frac.geobox.width), (0, 257, 257));
        let expected_frac = web_mercator_buffered_3857_bbox(2, 1, 1, 0.5, 256);
        for i in 0..4 {
            assert!((p_frac.out_bbox[i] - expected_frac[i]).abs() < 1e-5);
        }

        // Named TMS preserves EPSG on fractional buffers and rejects OOB with NotFound.
        let crs84 = cogzilla_tiler::deps::tms::lookup_tms("WorldCRS84Quad").unwrap();
        let p_crs84 = build_tile_geobox(crs84, "WorldCRS84Quad", 0, 0, 0, 256, 0.5).unwrap();
        assert_eq!(p_crs84.geobox.epsg, Some(crs84.epsg));
        let err = build_tile_geobox(crs84, "WorldCRS84Quad", 0, 99, 0, 256, 0.0).err().unwrap();
        assert!(matches!(err, EngineError::NotFound(_)));
        let err_frac = build_tile_geobox(crs84, "WorldCRS84Quad", 0, 99, 0, 256, 0.5).err().unwrap();
        assert!(matches!(err_frac, EngineError::NotFound(_)));
    }

    #[test]
    fn resolve_custom_lut_opt_handles_none_valid_and_invalid_json() {
        let pq_none = crate::http::query::parse_query(None);
        let style = RenderStyle::SingleBand {
            band_1based: 1,
            colormap: cogzilla_tiler::deps::kernel::ColormapName::Grayscale,
            rescale: (0.0, 255.0),
        };
        assert!(resolve_custom_lut_opt(&pq_none, None, &style).unwrap().is_none());

        let pq_valid = crate::http::query::parse_query(Some(
            "colormap=%7B%220%22%3A%5B0%2C0%2C0%2C255%5D%2C%221%22%3A%5B255%2C255%2C255%2C255%5D%7D",
        ));
        assert!(resolve_custom_lut_opt(&pq_valid, None, &style).unwrap().is_some());

        let pq_empty_obj = crate::http::query::parse_query(Some("colormap=%7B%7D"));
        assert!(pq_empty_obj.custom_colormap_json.is_none());
        assert!(resolve_custom_lut_opt(&pq_empty_obj, None, &style).unwrap().is_none());

        let pq_empty_arr = crate::http::query::parse_query(Some("colormap=%5B%5D"));
        assert!(pq_empty_arr.custom_colormap_json.is_none());
        assert!(resolve_custom_lut_opt(&pq_empty_arr, None, &style).unwrap().is_none());

        for empty in ["{}", "[]"] {
            let mut pq_empty_raw = crate::http::query::parse_query(None);
            pq_empty_raw.custom_colormap_json = Some(empty.into());
            assert!(resolve_custom_lut_opt(&pq_empty_raw, None, &style).unwrap().is_none());
        }

        let mut pq_invalid = crate::http::query::parse_query(None);
        pq_invalid.custom_colormap_json = Some("{not-valid-json".into());
        let err = resolve_custom_lut_opt(&pq_invalid, None, &style).unwrap_err();
        assert!(matches!(err, EngineError::BadRequest(_)));
    }

    #[tokio::test]
    async fn plain_full_resp_and_plain_resp_set_status_headers_and_body() {
        let resp = plain_full_resp(StatusCode::CREATED, "hello world", "text/plain; charset=utf-8");
        assert_eq!(resp.status(), StatusCode::CREATED);
        assert_eq!(
            resp.headers().get(CONTENT_TYPE).and_then(|v| v.to_str().ok()),
            Some("text/plain; charset=utf-8")
        );
        assert_eq!(
            resp.headers().get(ACCESS_CONTROL_ALLOW_ORIGIN).and_then(|v| v.to_str().ok()),
            Some("*")
        );
        let collected = resp.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(&collected[..], b"hello world");

        let resp2 = plain_resp(StatusCode::ACCEPTED, b"ok".as_slice(), "application/json");
        assert_eq!(resp2.status(), StatusCode::ACCEPTED);
        assert_eq!(
            resp2.headers().get(CONTENT_TYPE).and_then(|v| v.to_str().ok()),
            Some("application/json")
        );
        let collected2 = resp2.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(&collected2[..], b"ok");
    }

    #[test]
    fn fnv1a64_matches_standard_test_vectors() {
        assert_eq!(fnv1a64(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a64(b"a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(fnv1a64(b"foobar"), 0x8594_4171_f739_67e8);
        assert_ne!(fnv1a64(b"foo"), fnv1a64(b"bar"));
    }

    #[test]
    fn check_feature_collection_len_enforces_configured_cap() {
        let cap = max_statistics_features();
        assert!(check_feature_collection_len(0).is_ok());
        assert!(check_feature_collection_len(cap).is_ok());
        if cap > 0 {
            let err = check_feature_collection_len(cap + 1).unwrap_err();
            match err {
                EngineError::BadRequest(msg) => {
                    assert!(msg.contains(&cap.to_string()), "unexpected msg: {msg}");
                    assert!(msg.contains(&(cap + 1).to_string()), "unexpected msg: {msg}");
                }
                other => panic!("expected BadRequest, got {other:?}"),
            }
        }
    }

    #[test]
    fn parse_feature_mask_or_null_handles_null_valid_and_invalid_geometries() {
        let null_feat = serde_json::json!({
            "type": "Feature",
            "geometry": null,
            "properties": {}
        });
        assert!(is_null_geometry_feature(&null_feat));
        let (mask, bbox) = parse_feature_mask_or_null(&null_feat, None).unwrap();
        assert_eq!(bbox, [0.0; 4]);
        assert!(!mask.contains(0.0, 0.0));

        let non_feat = serde_json::json!({ "type": "FeatureCollection", "features": [] });
        assert!(!is_null_geometry_feature(&non_feat));

        let poly_feat = serde_json::json!({
            "type": "Feature",
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [0.0, 0.0]]]
            },
            "properties": {}
        });
        assert!(!is_null_geometry_feature(&poly_feat));
        let (poly_mask, poly_bbox) = parse_feature_mask_or_null(&poly_feat, None).unwrap();
        assert_eq!(poly_bbox, [0.0, 0.0, 2.0, 2.0]);
        assert!(poly_mask.contains(1.0, 1.0));

        let bad_feat = serde_json::json!({ "type": "Feature", "properties": {} });
        assert!(parse_feature_mask_or_null(&bad_feat, None).is_err());
    }

    #[test]
    fn wrap_feature_error_formats_string_numeric_and_missing_ids() {
        let feat_str = serde_json::json!({ "id": "parcel-7" });
        let err = wrap_feature_error(2, &feat_str, EngineError::BadRequest("bad ring".into()));
        assert!(matches!(err, EngineError::BadRequest(ref s) if s == "features[2] (id=\"parcel-7\"): bad ring"));

        let feat_num = serde_json::json!({ "id": 42 });
        let err = wrap_feature_error(0, &feat_num, EngineError::BadRequest("empty".into()));
        assert!(matches!(err, EngineError::BadRequest(ref s) if s == "features[0] (id=42): empty"));

        let feat_null = serde_json::json!({ "id": null });
        let err = wrap_feature_error(1, &feat_null, EngineError::BadRequest("oops".into()));
        assert!(matches!(err, EngineError::BadRequest(ref s) if s == "features[1]: oops"));

        let feat_none = serde_json::json!({});
        let passthrough = wrap_feature_error(3, &feat_none, EngineError::PayloadTooLarge("big".into()));
        assert!(matches!(passthrough, EngineError::PayloadTooLarge(ref s) if s == "big"));
    }

    #[test]
    fn insert_feature_stats_preserves_existing_properties_or_creates_object() {
        let mut with_props = serde_json::json!({
            "type": "Feature",
            "properties": { "name": "zone-a" }
        });
        insert_feature_stats(&mut with_props, serde_json::json!({ "mean": 12.5 }));
        assert_eq!(with_props["properties"]["name"], "zone-a");
        assert_eq!(with_props["properties"]["statistics"]["mean"], 12.5);

        let mut null_props = serde_json::json!({
            "type": "Feature",
            "properties": null
        });
        insert_feature_stats(&mut null_props, serde_json::json!({ "count": 3 }));
        assert_eq!(null_props["properties"]["statistics"]["count"], 3);

        let mut missing_props = serde_json::json!({ "type": "Feature" });
        insert_feature_stats(&mut missing_props, serde_json::json!({ "count": 1 }));
        assert_eq!(missing_props["properties"]["statistics"]["count"], 1);
    }

    #[test]
    fn fc_worker_count_bounds_by_feature_count() {
        assert_eq!(fc_worker_count(0), 0);
        assert_eq!(fc_worker_count(1), 1);
        assert_eq!(fc_worker_count(2), 2);
        let many = fc_worker_count(1000);
        assert!((2..=16).contains(&many));
    }

    fn unit_square_feature(id: serde_json::Value, x0: f64) -> serde_json::Value {
        serde_json::json!({
            "type": "Feature",
            "id": id,
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[x0, 0.0], [x0 + 1.0, 0.0], [x0 + 1.0, 1.0], [x0, 1.0], [x0, 0.0]]]
            },
            "properties": { "tag": id }
        })
    }

    #[tokio::test]
    async fn run_feature_collection_stats_handles_single_multi_null_and_errors() {
        let mut missing = serde_json::json!({ "type": "FeatureCollection" });
        let err = run_feature_collection_stats(&mut missing, None, |_, _| async {
            Ok((serde_json::json!({}), 0usize))
        })
        .await
        .unwrap_err();
        assert!(matches!(err, EngineError::BadRequest(ref s) if s.contains("missing 'features'")));

        // Single-feature sequential path.
        let mut single = serde_json::json!({
            "type": "FeatureCollection",
            "features": [unit_square_feature(serde_json::json!("f0"), 0.0)]
        });
        let extras = run_feature_collection_stats(&mut single, None, |_mask, bbox| async move {
            Ok((serde_json::json!({ "minx": bbox[0] }), bbox[0] as i32))
        })
        .await
        .unwrap();
        assert_eq!(extras, vec![0]);
        assert_eq!(single["features"][0]["properties"]["statistics"]["minx"], 0.0);

        // Multi-feature parallel path including a null-geometry feature.
        let mut multi = serde_json::json!({
            "type": "FeatureCollection",
            "features": [
                unit_square_feature(serde_json::json!(1), 1.0),
                serde_json::json!({ "type": "Feature", "id": "null-geom", "geometry": null, "properties": null }),
                unit_square_feature(serde_json::json!(3), 3.0),
                unit_square_feature(serde_json::json!(4), 4.0)
            ]
        });
        let mut extras = run_feature_collection_stats(&mut multi, None, |_mask, bbox| async move {
            Ok((serde_json::json!({ "minx": bbox[0] }), bbox[0] as i32))
        })
        .await
        .unwrap();
        extras.sort_unstable();
        assert_eq!(extras, vec![0, 1, 3, 4]);
        assert_eq!(multi["features"][0]["properties"]["statistics"]["minx"], 1.0);
        assert_eq!(multi["features"][1]["properties"]["statistics"]["minx"], 0.0);
        assert_eq!(multi["features"][2]["properties"]["statistics"]["minx"], 3.0);
        assert_eq!(multi["features"][3]["properties"]["statistics"]["minx"], 4.0);

        // Compute error in multi-feature path wraps with feature index and id.
        let mut failing = serde_json::json!({
            "type": "FeatureCollection",
            "features": [
                unit_square_feature(serde_json::json!("ok"), 0.0),
                unit_square_feature(serde_json::json!("boom"), 5.0)
            ]
        });
        let err = run_feature_collection_stats(&mut failing, None, |_mask, bbox| async move {
            if bbox[0] > 2.0 {
                Err(EngineError::BadRequest("bad area".into()))
            } else {
                Ok((serde_json::json!({}), ()))
            }
        })
        .await
        .unwrap_err();
        assert!(matches!(err, EngineError::BadRequest(ref s) if s == "features[1] (id=\"boom\"): bad area"));
    }

    #[tokio::test]
    async fn read_limited_body_enforces_exact_byte_kib_and_mib_limits() {
        let ok_exact = read_limited_body_with_limit_and_timeout(
            Full::new(Bytes::from_static(b"12345")),
            5,
            0,
        )
        .await
        .unwrap();
        assert_eq!(&ok_exact[..], b"12345");

        let err_bytes = read_limited_body_with_limit_and_timeout(
            Full::new(Bytes::from_static(b"123456")),
            5,
            0,
        )
        .await
        .unwrap_err();
        assert!(matches!(err_bytes, EngineError::PayloadTooLarge(ref s) if s.contains("5 byte limit")));

        let err_kib = read_limited_body_with_limit_and_timeout(
            Full::new(Bytes::from(vec![0u8; 2049])),
            2048,
            0,
        )
        .await
        .unwrap_err();
        assert!(matches!(err_kib, EngineError::PayloadTooLarge(ref s) if s.contains("2 KiB limit")));

        let err_mib = read_limited_body_with_limit_and_timeout(
            Full::new(Bytes::from(vec![0u8; 1024 * 1024 + 1])),
            1024 * 1024,
            0,
        )
        .await
        .unwrap_err();
        assert!(matches!(err_mib, EngineError::PayloadTooLarge(ref s) if s.contains("1 MiB limit")));
    }

    #[tokio::test]
    async fn open_query_urls_and_first_mosaic_validate_input_bounds() {
        let engine = TileEngine::new(1024 * 1024);

        let err_empty = open_query_urls(&engine, &[], None).await.unwrap_err();
        assert!(matches!(err_empty, EngineError::BadRequest(ref s) if s.contains("missing ?url=")));

        let too_many: Vec<String> = (0..17).map(|i| format!("file:///tmp/a{i}.tif")).collect();
        let err_many = open_query_urls(&engine, &too_many, None).await.unwrap_err();
        assert!(matches!(err_many, EngineError::BadRequest(ref s) if s.contains("too many ?url=")));

        let err_mosaic = open_first_mosaic_cog(&engine, &[]).await.unwrap_err();
        assert!(matches!(err_mosaic, EngineError::BadGateway(ref s) if s.contains("no readable scenes")));
    }

    #[test]
    fn preflight_geojson_bytes_rejects_excess_features_and_vertices_1690() {
        let fc = br#"{"type":"FeatureCollection","features":[{"type":"Feature","geometry":{"type":"Polygon","coordinates":[[[0,0],[1,0],[1,1],[0,0]]]}},{"type":"Feature","geometry":null},{"type":"Feature","geometry":null}]}"#;
        preflight_geojson_bytes(fc, 3, 16).expect("within limits");
        let err_feat = preflight_geojson_bytes(fc, 2, 16).unwrap_err();
        assert!(matches!(err_feat, EngineError::BadRequest(ref s) if s.contains("exceeds max 2 features")));

        let err_vert = preflight_geojson_bytes(fc, 10, 4).unwrap_err();
        assert!(matches!(err_vert, EngineError::BadRequest(ref s) if s.contains("maximum vertex limit")));
    }

    #[tokio::test]
    async fn feature_collection_adapts_parallelism_on_working_mem_busy_and_sheds_when_saturated_1755() {
        use cogzilla_tiler::deps::raster::{WorkError, WorkingMemoryBudget};
        // Budget allows exactly 1 feature (100 B) in flight at a time.
        let budget = Arc::new(WorkingMemoryBudget::new(100));
        let make_fc = || {
            serde_json::json!({
                "type": "FeatureCollection",
                "features": (0..6).map(|i| serde_json::json!({
                    "type": "Feature",
                    "id": format!("f{i}"),
                    "properties": {},
                    "geometry": null
                })).collect::<Vec<_>>()
            })
        };

        // 1. With 6 features and 1-feature budget, coordinator throttles down and completes 6/6.
        let mut fc = make_fc();
        let b1 = Arc::clone(&budget);
        let extras = run_feature_collection_stats(&mut fc, None, move |_mask, _bbox| {
            let b = Arc::clone(&b1);
            async move {
                let _lease = b.try_acquire(100)?;
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
                Ok((serde_json::json!({"ok": true}), 1usize))
            }
        })
        .await
        .expect("adaptive throttling should complete all 6 features");
        assert_eq!(extras.len(), 6);
        assert_eq!(budget.live_bytes(), 0);

        // 2. When budget is externally saturated (0 active workers for this request), shed with Busy.
        let _external = budget.try_acquire(100).unwrap();
        let mut fc2 = make_fc();
        let b2 = Arc::clone(&budget);
        let err = run_feature_collection_stats(&mut fc2, None, move |_mask, _bbox| {
            let b = Arc::clone(&b2);
            async move {
                let _lease = b.try_acquire(100)?;
                Ok((serde_json::json!({"ok": true}), 1usize))
            }
        })
        .await
        .unwrap_err();
        assert!(matches!(err, EngineError::Work(WorkError::Busy { .. })));
    }
}
