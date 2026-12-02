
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

pub(super) fn resolve_custom_lut_opt(
    pq: &ParsedQuery,
    cog: Option<&cogzilla_tiler::deps::io::OpenedCog>,
    bands: &RenderStyle,
) -> Result<Option<CustomColormap>, EngineError> {
    if let Some(ref j) = pq.custom_colormap_json {
        return CustomColormap::from_json_str_with_type(j, !pq.rescale.is_empty(), pq.colormap_type_linear)
            .map(Some)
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

pub(super) fn mosaicjson_source_hash(uri: &str) -> Option<u64> {
    crate::engine::mosaicjson_source_hash(uri)
}

pub(super) async fn load_mosaicjson(
    engine: &TileEngine,
    uri: &str,
) -> Result<Arc<MosaicJsonCatalog>, EngineError> {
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
            return Ok(cached.catalog);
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
    Ok(cat)
}

pub(super) const MAX_POST_BODY_BYTES: usize = 16 * 1024 * 1024;

pub(super) fn max_statistics_features() -> usize {
    crate::config::Config::global().max_statistics_features
}

pub(super) fn body_timeout_secs() -> u64 {
    crate::config::Config::global().body_timeout_secs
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
        let parsed = Arc::new(parsed);
        let next_idx = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let compute = Arc::new(compute);
        let mut set = tokio::task::JoinSet::new();
        for _ in 0..fc_worker_count(n_feats) {
            let (parsed_c, next_c, compute_c) = (parsed.clone(), next_idx.clone(), compute.clone());
            set.spawn(async move {
                let mut local = Vec::new();
                loop {
                    let idx = next_c.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if idx >= parsed_c.len() { break; }
                    let (ref mask, bbox) = parsed_c[idx];
                    let (stats, extra) = compute_c(mask.clone(), bbox).await.map_err(|e| (idx, e))?;
                    local.push((idx, stats, extra));
                }
                Ok::<_, (usize, EngineError)>(local)
            });
        }
        while let Some(joined) = set.join_next().await {
            let batch = joined
                .map_err(|e| EngineError::BadRequest(format!("statistics worker failed: {e}")))?
                .map_err(|(idx, e)| wrap_feature_error(idx, &features[idx], e))?;
            for (idx, stats, extra) in batch {
                insert_feature_stats(&mut features[idx], stats);
                extras.push(extra);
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
    if urls.is_empty() {
        return Err(EngineError::BadRequest("missing ?url=... query parameter".to_string()));
    }
    if urls.len() > 16 {
        return Err(EngineError::BadRequest(format!("too many ?url= parameters ({}, maximum 16)", urls.len())));
    }
    if urls.len() == 1 {
        let cog = engine.store.open_uri(&urls[0]).await?;
        return Ok(vec![engine.store.with_nodata(&cog, nodata)]);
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
            Ok(engine.store.with_nodata(&cog, nodata))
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
    let mut first_err = if uris.is_empty() {
        None
    } else {
        engine.store.ensure_uris_fresh(uris).await.err()
    };
    if let Some(dem) = dem_url
        && !uris.iter().any(|u| u == dem)
        && let Err(e) = engine.store.ensure_uris_fresh(&[dem.to_string()]).await
        && first_err.is_none()
    {
        first_err = Some(e);
    }
    engine.sync_tile_cache_epoch();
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
        let hash1 = mosaicjson_source_hash(uri).expect("hash recorded on load");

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
        let hash2 = mosaicjson_source_hash(uri).expect("hash updated on reload");
        assert_ne!(hash1, hash2, "content hash must change when MosaicJSON changes");
    }
}
