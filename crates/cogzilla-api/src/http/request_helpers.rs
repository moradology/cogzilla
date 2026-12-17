use crate::engine::TileEngine;
use crate::http::query::ParsedQuery;
use crate::http::{Resp, RespBody};
use crate::stats::PolygonMask;
use crate::tile_cache::{CachedTile, RenderedTile, SourceValidator};
use bytes::Bytes;
use cogzilla_tiler::CustomColormapLookup;
use cogzilla_tiler::MosaicJsonCatalog;
use cogzilla_tiler::PolygonMaskCrsExt;
use cogzilla_tiler::RenderStyle;
use cogzilla_tiler::TileCoord;
use cogzilla_tiler::TilerError;
use cogzilla_tiler::hash::fnv1a64;
use cogzilla_tiler::tile_bounds_3857;
use http_body_util::{BodyExt, Full};
use hyper::header::{ACCESS_CONTROL_ALLOW_ORIGIN, CONTENT_TYPE, HeaderValue};
use hyper::{Response, StatusCode};
use std::sync::Arc;
pub(super) fn web_mercator_buffered_3857_bbox(
    z: u8,
    x: u32,
    y: u32,
    buffer: f32,
    tile_size: u32,
) -> [f64; 4] {
    let [min_x, min_y, max_x, max_y] = tile_bounds_3857(TileCoord::new(z, x, y)).to_array();
    let ratio = buffer as f64 / tile_size as f64;
    let (pad_x, pad_y) = ((max_x - min_x) * ratio, (max_y - min_y) * ratio);
    [min_x - pad_x, min_y - pad_y, max_x + pad_x, max_y + pad_y]
}

/// Resolved tile grid plan for integer-buffered (base `GeoBox` + `buffer_px`) and
/// fractional-buffered (already-expanded `GeoBox` + `buffer_px == 0`) tile requests.
pub(super) struct TileGridPlan {
    pub(super) geobox: cogzilla_tiler::GeoBox,
    pub(super) buffer_px: u32,
    pub(super) out_dim: u32,
    pub(super) out_bbox: [f64; 4],
}

pub(super) fn build_tile_geobox(
    tms_def: &cogzilla_tiler::TmsDef,
    tms_name: &str,
    z: u8,
    x: u32,
    y: u32,
    tile_size: u32,
    buffer: f32,
) -> Result<TileGridPlan, TilerError> {
    let margin = cogzilla_tiler::HalfPixels::from_f64(buffer.into())
        .map_err(|msg| TilerError::BadRequest(msg.into()))?;
    build_tile_geobox_with_margin(tms_def, tms_name, z, x, y, tile_size, margin)
}

pub(super) fn build_tile_geobox_with_margin(
    tms_def: &cogzilla_tiler::TmsDef,
    tms_name: &str,
    z: u8,
    x: u32,
    y: u32,
    tile_size: u32,
    margin: cogzilla_tiler::HalfPixels,
) -> Result<TileGridPlan, TilerError> {
    let oob = || TilerError::OutOfBounds(format!("Tile {z}/{x}/{y} is outside {tms_name} matrix"));
    if margin.units().is_multiple_of(2) {
        let geobox = cogzilla_tiler::GeoBox::from_tms_tile(tms_def, z, x, y, Some(tile_size))
            .map_err(|_| oob())?;
        let buffer_px = u32::from(margin.units()) / 2;
        let (out_dim, out_bbox) = if buffer_px == 0 {
            (tile_size, geobox.bounds())
        } else {
            let padded = geobox.pad_pixels(buffer_px)?;
            (padded.width, padded.bounds())
        };
        Ok(TileGridPlan {
            geobox,
            buffer_px,
            out_dim,
            out_bbox,
        })
    } else {
        let out_bbox = tms_def
            .tile_bounds(z, x, y, margin.pixels(), tile_size)
            .ok_or_else(oob)?;
        let out_dim = tile_size
            .checked_add(u32::from(margin.units()))
            .ok_or_else(oob)?;
        let geobox =
            cogzilla_tiler::GeoBox::from_bbox(out_bbox, tms_def.crs_model()?, out_dim, out_dim)?
                .try_with_epsg(tms_def.epsg)?;
        Ok(TileGridPlan {
            geobox,
            buffer_px: 0,
            out_dim,
            out_bbox,
        })
    }
}

pub(super) fn resolve_custom_lut_opt(
    pq: &ParsedQuery,
    cog: Option<&cogzilla_tiler::OpenedCog>,
    bands: &RenderStyle,
) -> Result<Option<CustomColormapLookup>, TilerError> {
    if let Some(ref registered) = pq.registered_colormap {
        return Ok(Some(registered.clone().with_space(pq.colormap_space)));
    }
    let kind =
        cogzilla_tiler::plan::dims::colormap_json_kind(pq.colormap_type_linear, pq.colormap_space);
    cogzilla_tiler::plan::dims::resolve_custom_lut(
        pq.custom_colormap_json.as_deref(),
        !pq.rescale.is_empty(),
        kind,
        pq.colormap_explicit,
        cog,
        bands,
    )
}

pub(super) fn resolve_custom_lut(
    pq: &ParsedQuery,
    cog: &cogzilla_tiler::OpenedCog,
    bands: &RenderStyle,
) -> Result<Option<CustomColormapLookup>, TilerError> {
    resolve_custom_lut_opt(pq, Some(cog), bands)
}

pub(super) fn has_embedded_palette(
    pq: &ParsedQuery,
    cog: &cogzilla_tiler::OpenedCog,
    bands: &RenderStyle,
) -> bool {
    cogzilla_tiler::plan::dims::has_embedded_palette(
        pq.custom_colormap_json.is_some() || pq.registered_colormap.is_some(),
        pq.colormap_explicit,
        !pq.rescale.is_empty(),
        cog,
        bands,
    )
}

pub(super) fn plain_full_resp(
    status: StatusCode,
    body: impl Into<Bytes>,
    content_type: &'static str,
) -> Response<Full<Bytes>> {
    let mut resp = Response::new(Full::new(body.into()));
    *resp.status_mut() = status;
    resp.headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static(content_type));
    resp.headers_mut()
        .insert(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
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

pub(super) async fn load_mosaicjson(
    engine: &TileEngine,
    uri: &str,
) -> Result<Arc<MosaicJsonCatalog>, TilerError> {
    load_mosaicjson_with_hash(engine, uri)
        .await
        .map(|(cat, _)| cat)
}

pub(super) async fn load_mosaicjson_with_hash(
    engine: &TileEngine,
    uri: &str,
) -> Result<(Arc<MosaicJsonCatalog>, u64), TilerError> {
    cogzilla_tiler::check_uri_allowed(uri)?;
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
    let bytes = engine
        .store
        .fetch_uri_bytes(uri, MAX_POST_BODY_BYTES)
        .await?;
    let decoded_buf: Vec<u8>;
    let json_bytes: &[u8] = if bytes.len() >= 2 && bytes[0] == 0x1f && bytes[1] == 0x8b {
        decoded_buf = cogzilla_tiler::decompress_gzip_limited(&bytes, MAX_POST_BODY_BYTES)
            .map_err(|e| TilerError::BadRequest(format!("invalid gzipped MosaicJSON: {e}")))?;
        &decoded_buf
    } else {
        &bytes
    };
    let content_hash = fnv1a64(json_bytes);
    let entry_bytes = (json_bytes.len().saturating_add(uri.len()).max(1)) as u64;
    let cat = MosaicJsonCatalog::from_json_str(&String::from_utf8_lossy(json_bytes))?;
    cat.validate_for_parent_uri(uri).map_err(|e| match e {
        cogzilla_tiler::CatalogError::Io(io) => TilerError::Io(io),
        other => TilerError::BadRequest(other.to_string()),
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
const MAX_GEOJSON_VERTICES: usize = cogzilla_tiler::MAX_POLYGON_VERTICES;
const MAX_GEOJSON_COORD_NUMBERS_PER_GEOM: usize = MAX_GEOJSON_VERTICES * 3;

/// Zero-allocation linear byte preflight over an inline GeoJSON payload enforcing feature count
/// and per-geometry coordinate count BEFORE `serde_json::from_slice::<serde_json::Value>` expands
/// the JSON tree (#1690).
pub(super) fn preflight_geojson_bytes(
    body_bytes: &[u8],
    max_features: usize,
    max_coord_numbers: usize,
) -> Result<(), TilerError> {
    #[derive(Clone, Copy)]
    enum KeyHint {
        None,
        Features,
        Coordinates,
    }
    enum Frame {
        Obj {
            expect_key: bool,
            pending: KeyHint,
        },
        Arr {
            is_features: bool,
            count: usize,
            expect_elem: bool,
        },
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
                    Some(Frame::Obj {
                        expect_key,
                        pending,
                    }) => {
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
        if let Some(Frame::Arr {
            is_features,
            count,
            expect_elem,
        }) = stack.last_mut()
            && *expect_elem
        {
            *expect_elem = false;
            if *is_features {
                *count += 1;
                if max_features > 0 && *count > max_features {
                    return Err(TilerError::BadRequest(format!(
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
                if let Some(Frame::Obj {
                    expect_key,
                    pending,
                }) = stack.last_mut()
                {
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
                    return Err(TilerError::BadRequest(format!(
                        "invalid GeoJSON: nesting depth exceeds limit ({MAX_JSON_DEPTH})"
                    )));
                }
                if let Some(Frame::Obj { pending, .. }) = stack.last_mut() {
                    *pending = KeyHint::None;
                }
                stack.push(Frame::Obj {
                    expect_key: true,
                    pending: KeyHint::None,
                });
                i += 1;
            }
            b'[' => {
                if stack.len() >= MAX_JSON_DEPTH {
                    return Err(TilerError::BadRequest(format!(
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
                stack.push(Frame::Arr {
                    is_features,
                    count: 0,
                    expect_elem: true,
                });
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
                        return Err(TilerError::BadRequest(format!(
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
pub(super) fn parse_bounded_geojson(body_bytes: &[u8]) -> Result<serde_json::Value, TilerError> {
    preflight_geojson_bytes(
        body_bytes,
        max_statistics_features(),
        MAX_GEOJSON_COORD_NUMBERS_PER_GEOM,
    )?;
    serde_json::from_slice(body_bytes)
        .map_err(|e| TilerError::BadRequest(format!("invalid GeoJSON: {e}")))
}

pub(super) fn check_feature_collection_len(len: usize) -> Result<(), TilerError> {
    let cap = max_statistics_features();
    if cap > 0 && len > cap {
        return Err(TilerError::BadRequest(format!(
            "FeatureCollection exceeds max {cap} features (got {len})"
        )));
    }
    Ok(())
}

fn is_null_geometry_feature(feat: &serde_json::Value) -> bool {
    feat.get("type").and_then(|v| v.as_str()) == Some("Feature")
        && matches!(feat.get("geometry"), Some(serde_json::Value::Null))
}

pub(super) fn parse_feature_mask_or_null(
    feat: &serde_json::Value,
    coord_crs: Option<&cogzilla_tiler::CrsModel>,
) -> Result<(PolygonMask, [f64; 4]), TilerError> {
    if is_null_geometry_feature(feat) {
        return Ok((PolygonMask::empty(), [0.0; 4]));
    }
    Ok(PolygonMask::from_geojson_in_crs(feat, coord_crs)?)
}

fn wrap_feature_error(idx: usize, feat: &serde_json::Value, err: TilerError) -> TilerError {
    let prefix = match feat.get("id") {
        Some(serde_json::Value::String(s)) => format!("features[{idx}] (id={s:?})"),
        Some(v) if !v.is_null() => format!("features[{idx}] (id={v})"),
        _ => format!("features[{idx}]"),
    };
    match err {
        TilerError::BadRequest(msg) => TilerError::BadRequest(format!("{prefix}: {msg}")),
        TilerError::Zonal(e)
            if cogzilla_tiler::ZonalErrorExt::error_kind(&e)
                == cogzilla_tiler::ErrorKind::InvalidInput =>
        {
            TilerError::BadRequest(format!("{prefix}: {e}"))
        }
        other => other,
    }
}

fn insert_feature_stats(feat: &mut serde_json::Value, stats: serde_json::Value) {
    if let Some(props) = feat.get_mut("properties").and_then(|v| v.as_object_mut()) {
        props.insert("statistics".into(), stats);
    } else if let Some(obj) = feat.as_object_mut() {
        obj.insert(
            "properties".into(),
            serde_json::json!({"statistics": stats}),
        );
    }
}

pub(super) fn fc_worker_count(n: usize) -> usize {
    std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4)
        .clamp(2, 16)
        .min(n)
}

pub(super) async fn run_feature_collection_stats<T, F, Fut>(
    geojson: &mut serde_json::Value,
    fc_crs: Option<&cogzilla_tiler::CrsModel>,
    compute: F,
) -> Result<Vec<T>, TilerError>
where
    T: Send + 'static,
    F: Fn(Arc<PolygonMask>, [f64; 4]) -> Fut + Send + Sync + 'static,
    Fut: std::future::Future<Output = Result<(serde_json::Value, T), TilerError>> + Send + 'static,
{
    let features = geojson
        .get_mut("features")
        .and_then(|v| v.as_array_mut())
        .ok_or_else(|| {
            TilerError::BadRequest("FeatureCollection missing 'features' array".into())
        })?;
    check_feature_collection_len(features.len())?;
    let probe = cogzilla_tiler::cancellation::current_probe();
    let n_feats = features.len();
    let parsed: Vec<_> = features
        .iter()
        .enumerate()
        .map(|(idx, feat)| {
            probe.check()?;
            parse_feature_mask_or_null(feat, fc_crs)
                .map(|(m, b)| (Arc::new(m), b))
                .map_err(|e| wrap_feature_error(idx, feat, e))
        })
        .collect::<Result<_, _>>()?;
    let tracker = cogzilla_tiler::current_upstream_wait_tracker();
    let results = cogzilla_tiler::run_batch_with_busy_fallback(
        n_feats,
        fc_worker_count(n_feats),
        move |idx| {
            let (mask, bbox) = parsed[idx].clone();
            let (fut, tracker) = (compute(mask, bbox), tracker.clone());
            async move {
                cogzilla_tiler::cancellation::current_probe()
                    .check()
                    .map_err(|e| (Some(idx), TilerError::Work(e)))?;
                cogzilla_tiler::maybe_scope_upstream_wait(tracker, fut)
                    .await
                    .map_err(|e| (Some(idx), e))
            }
        },
        |(_, err)| err.is_work_busy(),
        |msg| {
            (
                None,
                TilerError::BadRequest(format!("statistics worker failed: {msg}")),
            )
        },
    )
    .await
    .map_err(|(idx, err)| {
        if let Some(i) = idx {
            wrap_feature_error(i, &features[i], err)
        } else {
            err
        }
    })?;

    Ok(features
        .iter_mut()
        .zip(results)
        .map(|(feat, (stats, extra))| {
            insert_feature_stats(feat, stats);
            extra
        })
        .collect())
}

async fn read_limited_body_with_limit_and_timeout<B>(
    body: B,
    max_bytes: usize,
    timeout_secs: u64,
) -> Result<Bytes, TilerError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    use bytes::Buf;
    let read_fut = async move {
        let mut out = bytes::BytesMut::new();
        tokio::pin!(body);
        while let Some(frame_res) = body.frame().await {
            let frame =
                frame_res.map_err(|e| TilerError::BadRequest(format!("body read error: {e}")))?;
            if let Ok(mut data) = frame.into_data() {
                if out.len().saturating_add(data.remaining()) > max_bytes {
                    let msg = if max_bytes >= 1024 * 1024 && max_bytes.is_multiple_of(1024 * 1024) {
                        format!(
                            "request body exceeds {} MiB limit",
                            max_bytes / (1024 * 1024)
                        )
                    } else if max_bytes >= 1024 && max_bytes.is_multiple_of(1024) {
                        format!("request body exceeds {} KiB limit", max_bytes / 1024)
                    } else {
                        format!("request body exceeds {max_bytes} byte limit")
                    };
                    return Err(TilerError::LimitExceeded(msg));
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
            .map_err(|_| {
                TilerError::RequestTimeout(format!(
                    "request body read timed out after {timeout_secs}s"
                ))
            })?
    }
}

pub(super) async fn read_limited_body_with_timeout<B>(
    body: B,
    timeout_secs: u64,
) -> Result<Bytes, TilerError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    read_limited_body_with_limit_and_timeout(body, MAX_POST_BODY_BYTES, timeout_secs).await
}

pub(super) async fn read_limited_body<B>(body: B) -> Result<Bytes, TilerError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    read_limited_body_with_timeout(body, body_timeout_secs()).await
}

/// Read a POSTed GeoJSON feature body and rasterize its [`PolygonMask`] + WGS84 bbox.
pub(super) async fn read_feature_polygon_mask<B>(
    body: B,
    coord_crs: Option<&cogzilla_tiler::CrsModel>,
) -> Result<(cogzilla_tiler::PolygonMask, [f64; 4]), TilerError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let body_bytes = read_limited_body(body).await?;
    let geojson: serde_json::Value = serde_json::from_slice(&body_bytes)
        .map_err(|e| TilerError::BadRequest(format!("invalid GeoJSON: {e}")))?;
    Ok(cogzilla_tiler::PolygonMask::from_geojson_in_crs(
        &geojson, coord_crs,
    )?)
}

#[cfg(feature = "pgstac")]
pub(super) async fn read_limited_body_max<B>(body: B, max_bytes: usize) -> Result<Bytes, TilerError>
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
) -> Result<Arc<cogzilla_tiler::OpenedCog>, TilerError> {
    let mut last_err: Option<TilerError> = None;
    for u in urls.iter().take(16) {
        match engine.store.open_uri(u).await {
            Ok(c) => {
                prepare_grids(engine, std::slice::from_ref(&c)).await;
                return Ok(c);
            }
            Err(e) if e.is_fatal() => return Err(TilerError::Io(e)),
            Err(e) => last_err = Some(crate::engine::asset_fetch_error(u, e)),
        }
    }
    Err(last_err
        .unwrap_or_else(|| TilerError::Upstream("mosaic contains no readable scenes".into())))
}

#[derive(Clone, Copy)]
pub(super) enum CogSource<'a> {
    Urls(&'a [String]),
    /// Late-bound registered local COG or scene name: re-resolved inside `tile_cache.get_or_render`
    /// (after the flight `PublishPermit` captures the cache epoch) so a concurrent rebind A->B
    /// before enrollment can never publish A's pixels under B's name (#3358).
    RegisteredName(&'a str),
}

impl CogSource<'_> {
    pub(super) async fn open(
        self,
        engine: &TileEngine,
        nodata: Option<f64>,
        nodata_i64: Option<i64>,
        nodata_u64: Option<u64>,
    ) -> Result<Vec<Arc<cogzilla_tiler::OpenedCog>>, TilerError> {
        match self {
            Self::Urls(urls) => {
                open_query_urls_exact(engine, urls, nodata, nodata_i64, nodata_u64).await
            }
            Self::RegisteredName(ds) => {
                let scene = match engine.get_scene_fresh(ds)? {
                    Some(scene) => scene,
                    None => match engine.store.get_registered_fresh(ds)? {
                        Some(cog) => vec![cog],
                        None => return Err(TilerError::NotFound(ds.to_string())),
                    },
                };
                let cogs: Vec<_> = scene
                    .iter()
                    .map(|cog| {
                        engine
                            .store
                            .with_nodata_exact(cog, nodata, nodata_i64, nodata_u64)
                    })
                    .collect();
                prepare_grids(engine, &cogs).await;
                Ok(cogs)
            }
        }
    }
}

pub(super) async fn open_query_urls(
    engine: &TileEngine,
    urls: &[String],
    nodata: Option<f64>,
) -> Result<Vec<Arc<cogzilla_tiler::OpenedCog>>, TilerError> {
    open_query_urls_exact(engine, urls, nodata, None, None).await
}

pub(super) async fn open_query_urls_exact(
    engine: &TileEngine,
    urls: &[String],
    nodata: Option<f64>,
    nodata_i64: Option<i64>,
    nodata_u64: Option<u64>,
) -> Result<Vec<Arc<cogzilla_tiler::OpenedCog>>, TilerError> {
    if urls.is_empty() {
        return Err(TilerError::BadRequest(
            "missing ?url=... query parameter".to_string(),
        ));
    }
    if urls.len() > 16 {
        return Err(TilerError::BadRequest(format!(
            "too many ?url= parameters ({}, maximum 16)",
            urls.len()
        )));
    }
    if urls.len() == 1 {
        let cog = engine.store.open_uri(&urls[0]).await?;
        let cogs = vec![
            engine
                .store
                .with_nodata_exact(&cog, nodata, nodata_i64, nodata_u64),
        ];
        prepare_grids(engine, &cogs).await;
        return Ok(cogs);
    }
    let mut js = tokio::task::JoinSet::new();
    let tracker = cogzilla_tiler::current_upstream_wait_tracker();
    for (idx, u) in urls.iter().enumerate() {
        let (store, url, tracker) = (engine.store.clone(), u.clone(), tracker.clone());
        js.spawn(async move {
            cogzilla_tiler::maybe_scope_upstream_wait(tracker, async move {
                let (res, captured) = store.capture_cog_reads(store.open_uri(&url)).await;
                (idx, res, captured)
            })
            .await
        });
    }
    let mut slots: Vec<Option<Arc<cogzilla_tiler::OpenedCog>>> = vec![None; urls.len()];
    while let Some(res) = js.join_next().await {
        let (idx, open_res, captured) = res.map_err(|e| {
            engine.store.record_captured_cog_reads(None);
            TilerError::Io(cogzilla_tiler::IoError::Fs(std::io::Error::other(format!(
                "open_uri task failed: {e}"
            ))))
        })?;
        match open_res {
            Ok(cog) => {
                engine.store.record_captured_cog_reads(captured.as_deref());
                slots[idx] = Some(cog);
            }
            Err(e) => {
                engine.store.record_captured_cog_reads(None);
                return Err(TilerError::Io(e));
            }
        }
    }
    let cogs = slots
        .into_iter()
        .map(|s| {
            let cog = s.ok_or_else(|| {
                TilerError::Io(cogzilla_tiler::IoError::Fs(std::io::Error::other(
                    "missing opened COG slot",
                )))
            })?;
            Ok(engine
                .store
                .with_nodata_exact(&cog, nodata, nodata_i64, nodata_u64))
        })
        .collect::<Result<Vec<_>, TilerError>>()?;
    prepare_grids(engine, &cogs).await;
    Ok(cogs)
}

/// Fetch the network datum grid windows `cogs` need before their CRS is built (#789): the
/// HTTP routes open COGs through the store directly, bypassing `TilerContext::open_cog`.
pub(super) async fn prepare_grids(engine: &TileEngine, cogs: &[Arc<cogzilla_tiler::OpenedCog>]) {
    for cog in cogs {
        engine.tiler.prepare_grids(cog).await;
    }
}

/// Validate the COGs actually opened by the render, including fallback scenes and DEMs, returning
/// both the [`CachedTile`] and its request-local [`crate::tile_cache::TileCacheDisposition`].
pub(super) async fn cached_mosaic_tile_with_disposition<F, Fut, Product>(
    engine: &TileEngine,
    key: String,
    track_reads: bool,
    render: F,
) -> Result<(CachedTile, crate::tile_cache::TileCacheDisposition), TilerError>
where
    F: FnOnce() -> Fut,
    Fut: Future<Output = Result<Product, TilerError>>,
    Product: Into<RenderedTile>,
{
    engine.sync_tile_cache_epoch();
    if !track_reads || engine.tile_cache.max_bytes() == 0 {
        return engine
            .tile_cache
            .get_or_render_with_disposition(key, render)
            .await;
    }
    let validate: &SourceValidator<'_> = &|sources| {
        Box::pin(async move {
            let fresh = engine.store.revalidate_cog_sources(&sources).await;
            engine.sync_tile_cache_epoch();
            fresh
        })
    };
    engine
        .tile_cache
        .get_or_render_with_sources_and_disposition(key, validate, || async {
            let (result, sources) = engine.store.capture_cog_reads(render()).await;
            engine.sync_tile_cache_epoch();
            let tile = result?.into();
            let sources = sources.filter(|sources| engine.store.cog_sources_are_current(sources));
            Ok((tile, sources))
        })
        .await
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
) -> Result<(), cogzilla_tiler::IoError> {
    use cogzilla_tiler::UriFreshness;
    let distinct_dem = dem_url.filter(|dem| !uris.iter().any(|uri| uri == dem));
    let dem = distinct_dem.map(str::to_owned);
    let mut any_changed = false;
    let mut any_unknown = false;
    let mut first_err: Option<cogzilla_tiler::IoError> = None;
    for group in [uris, dem.as_slice()] {
        if !group.is_empty() {
            match engine.store.ensure_uris_fresh(group).await {
                Ok(UriFreshness::Fresh) => {}
                Ok(UriFreshness::Changed) => any_changed = true,
                Ok(UriFreshness::Unknown) => any_unknown = true,
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
    }
    engine.sync_tile_cache_epoch();
    if any_changed || first_err.is_some() || any_unknown {
        let all: Vec<&str> = uris
            .iter()
            .map(String::as_str)
            .chain(distinct_dem)
            .collect();
        if any_changed || first_err.is_some() {
            engine.tile_cache.evict_uris(&all);
        } else {
            engine.tile_cache.evict_for_unverified_uris(&all);
        }
    }
    match first_err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests;

/// Base `/point` JSON body `{coordinates, values, band_names, band_descriptions}` shared by the
/// COG, STAC, PMTiles and mosaic point routes; callers add route-specific keys and apply
/// `apply_point_filters`.
pub(super) fn point_result_json<C, V, N, D>(
    coordinates: C,
    values: V,
    band_names: N,
    band_descriptions: D,
) -> serde_json::Value
where
    C: serde::Serialize,
    V: serde::Serialize,
    N: serde::Serialize,
    D: serde::Serialize,
{
    serde_json::json!({
        "coordinates": coordinates,
        "values": values,
        "band_names": band_names,
        "band_descriptions": band_descriptions,
    })
}
