use super::*;

pub(super) fn web_mercator_buffered_3857_bbox(z: u8, x: u32, y: u32, buffer: f32, tile_size: u32) -> [f64; 4] {
    let (min_x, min_y, max_x, max_y) = tile_bounds_3857(TileCoord { z, x, y });
    let pad_x = (max_x - min_x) * (buffer as f64 / tile_size as f64);
    let pad_y = (max_y - min_y) * (buffer as f64 / tile_size as f64);
    [min_x - pad_x, min_y - pad_y, max_x + pad_x, max_y + pad_y]
}

pub(super) fn resolve_custom_lut_opt(
    pq: &ParsedQuery,
    cog: Option<&cogzilla_io::OpenedCog>,
    bands: &BandRequest,
) -> Result<Option<CustomColormap>, EngineError> {
    if let Some(cog) = cog {
        return resolve_custom_lut(pq, cog, bands);
    }
    if let Some(ref j) = pq.custom_colormap_json {
        return CustomColormap::from_json_str_with_type(
            j,
            !pq.rescale.is_empty(),
            pq.colormap_type_linear,
        )
        .map(Some)
        .map_err(EngineError::BadRequest);
    }
    Ok(None)
}

pub(super) fn resolve_custom_lut(
    pq: &ParsedQuery,
    cog: &cogzilla_io::OpenedCog,
    bands: &BandRequest,
) -> Result<Option<CustomColormap>, EngineError> {
    if let Some(ref j) = pq.custom_colormap_json {
        return CustomColormap::from_json_str_with_type(
            j,
            !pq.rescale.is_empty(),
            pq.colormap_type_linear,
        )
        .map(Some)
        .map_err(EngineError::BadRequest);
    }
    if !pq.colormap_explicit
        && pq.rescale.is_empty()
        && matches!(bands, BandRequest::Single { .. })
        && let Some(ref pal) = cog.index.color_map
    {
        return Ok(Some(CustomColormap::from_rgba_palette(pal)));
    }
    Ok(None)
}

pub(super) fn has_embedded_palette(
    pq: &ParsedQuery,
    cog: &cogzilla_io::OpenedCog,
    bands: &BandRequest,
) -> bool {
    pq.custom_colormap_json.is_none()
        && !pq.colormap_explicit
        && pq.rescale.is_empty()
        && matches!(bands, BandRequest::Single { .. })
        && cog.index.color_map.is_some()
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

pub(super) async fn load_mosaicjson(
    engine: &TileEngine,
    uri: &str,
) -> Result<Arc<MosaicJsonCatalog>, EngineError> {
    cogzilla_io::check_uri_allowed(uri)?;
    if let Some(cached) = engine.mosaicjson_cache.get(uri) {
        return Ok(cached.clone());
    }
    let bytes = engine
        .store
        .fetch_uri_bytes(uri, MAX_POST_BODY_BYTES)
        .await?;
    let decoded_buf: Vec<u8>;
    let json_bytes: &[u8] = if bytes.len() >= 2 && bytes[0] == 0x1f && bytes[1] == 0x8b {
        decoded_buf = cogzilla_codec::decompress_gzip_limited(&bytes, MAX_POST_BODY_BYTES)
            .map_err(|e| EngineError::BadRequest(format!("invalid gzipped MosaicJSON: {e}")))?;
        &decoded_buf
    } else {
        &bytes
    };
    let text = String::from_utf8_lossy(json_bytes);
    let cat = Arc::new(MosaicJsonCatalog::from_json_str(&text).map_err(EngineError::BadRequest)?);
    if engine.mosaicjson_cache.len() >= 256 {
        engine.mosaicjson_cache.clear();
    }
    engine.mosaicjson_cache.insert(uri.to_string(), cat.clone());
    Ok(cat)
}

pub(super) const MAX_POST_BODY_BYTES: usize = 16 * 1024 * 1024;

/// Maximum features accepted in a `POST /*/statistics` `FeatureCollection` (`0` = unlimited,
/// still bounded by `MAX_POST_BODY_BYTES` and per-feature window/block caps).
pub(super) fn max_statistics_features() -> usize {
    crate::config::Config::global().max_statistics_features
}

/// Timeout in seconds for reading a POST request body (`0` disables the timeout).
pub(super) fn body_timeout_secs() -> u64 {
    crate::config::Config::global().body_timeout_secs
}

pub(super) fn check_feature_collection_len(len: usize) -> Result<(), EngineError> {
    let cap = max_statistics_features();
    if cap > 0 && len > cap {
        return Err(EngineError::BadRequest(format!(
            "FeatureCollection exceeds max {cap} features (got {len})"
        )));
    }
    Ok(())
}

pub(super) fn is_null_geometry_feature(feat: &serde_json::Value) -> bool {
    feat.get("type").and_then(|v| v.as_str()) == Some("Feature")
        && matches!(feat.get("geometry"), Some(serde_json::Value::Null))
}

pub(super) fn parse_feature_mask_or_null(
    feat: &serde_json::Value,
    coord_crs: Option<&cogzilla_proj::CrsModel>,
) -> Result<(PolygonMask, [f64; 4]), EngineError> {
    if is_null_geometry_feature(feat) {
        return Ok((PolygonMask::empty(), [0.0; 4]));
    }
    Ok(PolygonMask::from_geojson_in_crs(feat, coord_crs)?)
}

pub(super) fn wrap_feature_error(idx: usize, feat: &serde_json::Value, err: EngineError) -> EngineError {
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

pub(super) fn insert_feature_stats(feat: &mut serde_json::Value, stats: serde_json::Value) {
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

/// Shared worker pool for `POST /*/statistics` on GeoJSON `FeatureCollection` payloads.
/// Parses every feature's polygon mask against `fc_crs`, runs `compute` across bounded
/// tokio workers, inserts each feature's `"statistics"` property, and returns per-feature
/// sidecar outputs `T` (e.g. used asset lists for `X-Assets`).
pub(super) async fn run_feature_collection_stats<T, F, Fut>(
    geojson: &mut serde_json::Value,
    fc_crs: Option<&cogzilla_proj::CrsModel>,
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
    let mut parsed = Vec::with_capacity(n_feats);
    for (idx, feat) in features.iter().enumerate() {
        let (mask, bbox) = parse_feature_mask_or_null(feat, fc_crs)
            .map_err(|e| wrap_feature_error(idx, feat, e))?;
        parsed.push((Arc::new(mask), bbox));
    }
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
        let workers = fc_worker_count(n_feats);
        let compute = Arc::new(compute);
        let mut set = tokio::task::JoinSet::new();
        for _ in 0..workers {
            let parsed_c = parsed.clone();
            let next_c = next_idx.clone();
            let compute_c = compute.clone();
            set.spawn(async move {
                let mut local = Vec::new();
                loop {
                    let idx = next_c.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if idx >= parsed_c.len() {
                        break;
                    }
                    let (ref mask, bbox) = parsed_c[idx];
                    let (stats, extra) = compute_c(mask.clone(), bbox)
                        .await
                        .map_err(|e| (idx, e))?;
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

pub(super) async fn read_limited_body_with_timeout<B>(body: B, timeout_secs: u64) -> Result<Bytes, EngineError>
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
                frame_res.map_err(|e| EngineError::BadRequest(format!("body read error: {e}")))?;
            if let Ok(mut data) = frame.into_data() {
                if out.len().saturating_add(data.remaining()) > MAX_POST_BODY_BYTES {
                    return Err(EngineError::PayloadTooLarge(format!(
                        "request body exceeds {} MiB limit",
                        MAX_POST_BODY_BYTES / (1024 * 1024)
                    )));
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
                EngineError::RequestTimeout(format!(
                    "request body read timed out after {timeout_secs}s"
                ))
            })?
    }
}

pub(super) async fn read_limited_body<B>(body: B) -> Result<Bytes, EngineError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    read_limited_body_with_timeout(body, body_timeout_secs()).await
}

/// Open the first readable scene in a mosaic candidate list so a single missing/corrupt scene at
/// index 0 does not fail the entire mosaic tile when subsequent scenes are valid.
pub(super) async fn open_first_mosaic_cog(
    engine: &TileEngine,
    urls: &[String],
) -> Result<Arc<cogzilla_io::OpenedCog>, EngineError> {
    let mut last_err: Option<EngineError> = None;
    for u in urls.iter().take(16) {
        match engine.store.open_uri(u).await {
            Ok(c) => return Ok(c),
            Err(e) if e.is_fatal() => {
                return Err(EngineError::Io(e));
            }
            Err(e) => last_err = Some(crate::engine::asset_fetch_error(u, e)),
        }
    }
    Err(last_err.unwrap_or_else(|| {
        EngineError::BadGateway("mosaic contains no readable scenes".into())
    }))
}

/// Open the `?url=` rasters; `nodata` (the request's `?nodata=`) replaces each file's own
/// nodata, as GDAL's override does (see [`cogzilla_io::CogStore::with_nodata`]).
pub(super) async fn open_query_urls(
    engine: &TileEngine,
    urls: &[String],
    nodata: Option<f32>,
) -> Result<Vec<Arc<cogzilla_io::OpenedCog>>, EngineError> {
    if urls.is_empty() {
        return Err(EngineError::BadRequest(
            "missing ?url=... query parameter".to_string(),
        ));
    }
    if urls.len() > 16 {
        return Err(EngineError::BadRequest(format!(
            "too many ?url= parameters ({}, maximum 16)",
            urls.len()
        )));
    }
    if urls.len() == 1 {
        let cog = engine.store.open_uri(&urls[0]).await?;
        return Ok(vec![engine.store.with_nodata(&cog, nodata)]);
    }
    let mut js = tokio::task::JoinSet::new();
    for (idx, u) in urls.iter().enumerate() {
        let store = engine.store.clone();
        let url = u.clone();
        js.spawn(async move { Ok::<_, cogzilla_io::IoError>((idx, store.open_uri(&url).await?)) });
    }
    let mut slots: Vec<Option<Arc<cogzilla_io::OpenedCog>>> = vec![None; urls.len()];
    while let Some(res) = js.join_next().await {
        let (idx, cog) = res.map_err(|e| {
            EngineError::Io(cogzilla_io::IoError::Fs(std::io::Error::other(format!(
                "open_uri task failed: {e}"
            ))))
        })??;
        slots[idx] = Some(cog);
    }
    Ok(slots.into_iter().map(|s| engine.store.with_nodata(&s.unwrap(), nodata)).collect())
}

