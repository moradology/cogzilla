use super::*;

/// Convenience entry point for serverless / embedded runtimes (such as AWS Lambda)
/// that already hold the request body in memory as `Bytes`.
pub async fn handle_bytes_request(
    engine: Arc<TileEngine>,
    req: Request<Bytes>,
) -> Response<Bytes> {
    let (parts, body) = req.into_parts();
    let req_full = Request::from_parts(parts, Full::new(body));
    let Ok(resp) = handle_request(engine, req_full).await;
    let (rparts, rbody) = resp.into_parts();
    let bytes = rbody
        .collect()
        .await
        .map(|c| c.to_bytes())
        .unwrap_or_default();
    Response::from_parts(rparts, bytes)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PreferredEncoding {
    None,
    Gzip,
    Brotli,
}

/// Negotiate `Accept-Encoding` across all header lines per RFC 9110 §5.3 & §12.5.3,
/// supporting `br`, `gzip`/`x-gzip`, `identity`, and `*`. Prefers `br` over `gzip` when both
/// have equal explicit positive q-values, and falls back to `gzip` for bare `*`.
pub(super) fn negotiate_encoding<'a>(vals: impl IntoIterator<Item = &'a str>) -> PreferredEncoding {
    let mut br_q: Option<f32> = None;
    let mut gzip_q: Option<f32> = None;
    let mut identity_q: Option<f32> = None;
    let mut star_q: Option<f32> = None;
    for val in vals {
        for part in val.split(',') {
            let mut iter = part.split(';');
            let enc = iter.next().unwrap_or("").trim();
            let is_br = enc.eq_ignore_ascii_case("br");
            let is_gzip = enc.eq_ignore_ascii_case("gzip") || enc.eq_ignore_ascii_case("x-gzip");
            let is_identity = enc.eq_ignore_ascii_case("identity");
            let is_star = enc == "*";
            if !is_br && !is_gzip && !is_identity && !is_star {
                continue;
            }
            let mut q_val = 1.0f32;
            let mut valid = true;
            for param in iter {
                let p = param.trim();
                if let Some(qv) = p.strip_prefix("q=").or_else(|| p.strip_prefix("Q=")) {
                    match qv.trim().parse::<f32>() {
                        Ok(q) if q.is_finite() && (0.0..=1.0).contains(&q) => q_val = q,
                        _ => {
                            valid = false;
                            break;
                        }
                    }
                }
            }
            if !valid {
                continue;
            }
            if is_br {
                br_q = Some(br_q.map_or(q_val, |prev| prev.max(q_val)));
            } else if is_gzip {
                gzip_q = Some(gzip_q.map_or(q_val, |prev| prev.max(q_val)));
            } else if is_identity {
                identity_q = Some(identity_q.map_or(q_val, |prev| prev.max(q_val)));
            } else {
                star_q = Some(star_q.map_or(q_val, |prev| prev.max(q_val)));
            }
        }
    }
    let eff_br = br_q.or(star_q).unwrap_or(0.0);
    let eff_gzip = gzip_q.or(star_q).unwrap_or(0.0);
    let best_compressed = eff_br.max(eff_gzip);
    if best_compressed <= 0.0 || identity_q.is_some_and(|iq| iq > best_compressed) {
        return PreferredEncoding::None;
    }
    if eff_br > eff_gzip {
        PreferredEncoding::Brotli
    } else if eff_gzip > eff_br {
        PreferredEncoding::Gzip
    } else if br_q.is_some() {
        PreferredEncoding::Brotli
    } else {
        PreferredEncoding::Gzip
    }
}

pub(super) fn is_compressible_content_type(ct: &str) -> bool {
    let media = ct.split(';').next().unwrap_or("").trim();
    media.eq_ignore_ascii_case("application/json")
        || media.eq_ignore_ascii_case("application/geo+json")
        || media.eq_ignore_ascii_case("application/vnd.mapbox-vector-tile")
        || media.eq_ignore_ascii_case("application/xml")
        || media.eq_ignore_ascii_case("application/vnd.oai.openapi+json")
        || media.eq_ignore_ascii_case("application/x-binary")
        || media.eq_ignore_ascii_case("application/octet-stream")
        || media.eq_ignore_ascii_case("image/tiff")
        || media.eq_ignore_ascii_case("image/svg+xml")
        || media.starts_with("text/")
}

pub(super) const X_REQUEST_ID: HeaderName = HeaderName::from_static("x-request-id");

/// Extract a valid caller-supplied `X-Request-Id` header (1..=128 printable non-whitespace ASCII
/// bytes) or generate a compact lock-free hex ID (`<8-hex-process-seed>-<12-hex-seq>`).
pub(super) fn resolve_request_id(headers: &hyper::HeaderMap) -> HeaderValue {
    if let Some(hv) = headers.get(&X_REQUEST_ID) {
        let bytes = hv.as_bytes();
        if !bytes.is_empty()
            && bytes.len() <= 128
            && bytes.iter().all(|&b| (0x21..=0x7E).contains(&b))
        {
            return hv.clone();
        }
    }
    static SEED: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let seed = *SEED.get_or_init(|| {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        let pid = std::process::id() as u64;
        (nanos ^ (nanos >> 32) ^ (pid.wrapping_mul(0x9E37_79B9))) as u32
    });
    let seq = SEQ.fetch_add(1, Ordering::Relaxed) & 0x0000_FFFF_FFFF_FFFF;
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut buf = [0u8; 21];
    for i in 0..8 {
        buf[7 - i] = HEX[((seed >> (i * 4)) & 0xF) as usize];
    }
    buf[8] = b'-';
    for i in 0..12 {
        buf[20 - i] = HEX[((seq >> (i * 4)) & 0xF) as usize];
    }
    HeaderValue::from_bytes(&buf).expect("ASCII hex request id")
}

pub async fn handle_request<B>(
    engine: Arc<TileEngine>,
    mut req: Request<B>,
) -> Result<Resp, Infallible>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let t0 = std::time::Instant::now();
    let req_id = resolve_request_id(req.headers());
    let req_method = req.method().clone();
    // O(1) `Bytes`-backed URI clone (zero heap allocation) for structured access logging.
    let req_uri = req.uri().clone();
    let is_head = req_method == Method::HEAD;
    let is_post = req_method == Method::POST;
    let is_get_or_head = matches!(req_method, Method::GET | Method::HEAD);
    let is_health_or_metrics =
        matches!(req_uri.path(), "/healthz" | "/readyz" | "/metrics" | "/stats");
    let is_control_plane = is_health_or_metrics
        || matches!(
            req_uri.path(),
            "/admin/clear-cache" | "/searches" | "/searches/list" | "/searches/register"
        );
    let bypass_aimd = is_control_plane || req_method == Method::OPTIONS;
    let mut aimd_permit = if bypass_aimd {
        None
    } else {
        match engine.aimd.try_acquire() {
            Some(permit) => Some(permit),
            None => {
                let body = if is_head {
                    Bytes::new()
                } else {
                    Bytes::from_static(br#"{"detail":"server overloaded; retry shortly"}"#)
                };
                let mut resp = plain_resp(
                    StatusCode::TOO_MANY_REQUESTS,
                    body,
                    "application/json",
                );
                resp.headers_mut()
                    .insert(hyper::header::RETRY_AFTER, HeaderValue::from_static("1"));
                if let Ok(hv) = HeaderValue::from_str(&engine.aimd.current_limit().to_string()) {
                    resp.headers_mut()
                        .insert(HeaderName::from_static("x-cogzilla-aimd-limit"), hv);
                }
                if tracing::enabled!(tracing::Level::DEBUG) {
                    let dur_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    tracing::debug!(
                        request_id = req_id.to_str().unwrap_or(""),
                        method = %req_method,
                        path = %req_uri.path(),
                        status = 429u16,
                        dur_ms = format_args!("{dur_ms:.2}"),
                        "http request"
                    );
                }
                resp.headers_mut().insert(X_REQUEST_ID, req_id);
                resp.headers_mut().insert(
                    hyper::header::ACCESS_CONTROL_EXPOSE_HEADERS,
                    HeaderValue::from_static("X-Request-Id"),
                );
                return Ok(resp);
            }
        }
    };
    let preferred_enc = negotiate_encoding(
        req.headers()
            .get_all(hyper::header::ACCEPT_ENCODING)
            .iter()
            .filter_map(|v| v.to_str().ok()),
    );
    engine.sync_tile_cache_epoch();
    let retry_head = if is_get_or_head {
        Some((req.method().clone(), req.uri().clone(), req.headers().clone()))
    } else {
        None
    };
    // `f=html` or `Accept: text/html` on a route that describes something: its JSON, written out as a page.
    let offers_page = is_get_or_head && html::offers_html(req.uri().path());
    let accept_hdr = req
        .headers()
        .get(hyper::header::ACCEPT)
        .and_then(|v| v.to_str().ok());
    let raw_q = req.uri().query().unwrap_or("");
    let colormap_prefers_image = {
        let mut parts = req.uri().path().trim_matches('/').split('/').filter(|s| !s.is_empty());
        matches!((parts.next(), parts.next(), parts.next()), (Some("colorMaps"), Some(_), None))
            && html::explicit_format(raw_q).is_none()
            && accept_hdr.and_then(html::negotiate_colormap_accept).is_some()
    };
    let as_page = (offers_page
        && !colormap_prefers_image
        && html::wants_html(raw_q, accept_hdr))
    .then(|| (req.uri().path().to_string(), raw_q.to_string()));
    // Prevent a cached JSON ETag in `If-None-Match` from short-circuiting an HTML page request to 304.
    if as_page.is_some() {
        req.headers_mut().remove(IF_NONE_MATCH);
    }
    let mut resp = Box::pin(handle_request_inner(engine.clone(), req, is_head)).await?;
    if resp.headers_mut().remove("x-cogzilla-retry").is_some()
        && let Some((m, u, h)) = retry_head
    {
        engine.sync_tile_cache_epoch();
        let mut retry_req = Request::new(Full::new(Bytes::new()));
        *retry_req.method_mut() = m;
        *retry_req.uri_mut() = u;
        *retry_req.headers_mut() = h;
        resp = Box::pin(handle_request_inner(engine.clone(), retry_req, is_head)).await?;
        resp.headers_mut().remove("x-cogzilla-retry");
    }
    if let Some(permit) = aimd_permit.as_mut()
        && (resp.status().is_client_error()
            || resp.status().is_server_error()
            || resp.status() == StatusCode::NOT_MODIFIED
            || resp.status() == StatusCode::NO_CONTENT)
    {
        permit.ignore_rtt();
    }
    if !is_head
        && !resp.body().is_full()
        && let Some(mut permit) = aimd_permit.take()
        && let RespBody::Stream(sb) = resp.body_mut()
    {
        if sb.ignore_rtt {
            permit.ignore_rtt();
        }
        sb.attach_permit(permit.into_owned(Arc::clone(&engine)));
    }
    drop(aimd_permit);
    if let Some((path, query)) = as_page
        && resp.body().is_full()
        && resp.status() == StatusCode::OK
        && resp
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|ct| ct.starts_with("application/json"))
    {
        let (mut parts, body) = resp.into_parts();
        let raw = body.collect().await.map(|c| c.to_bytes()).unwrap_or_default();
        resp = match serde_json::from_slice::<serde_json::Value>(&raw) {
            Ok(doc) => {
                let page = html::page(&path, &query, &doc);
                parts.headers.insert(CONTENT_TYPE, HeaderValue::from_static("text/html; charset=utf-8"));
                parts.headers.remove(hyper::header::CONTENT_LENGTH);
                parts.headers.remove(ETAG);
                Response::from_parts(parts, RespBody::Full(Full::new(Bytes::from(page))))
            }
            Err(_) => Response::from_parts(parts, RespBody::Full(Full::new(raw))),
        };
    }
    if offers_page && (resp.status().is_success() || resp.status() == StatusCode::NOT_MODIFIED) {
        html::append_vary_accept(resp.headers_mut());
    }
    let dur_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if let Ok(hv) = HeaderValue::from_str(&format!("total;dur={dur_ms:.2}")) {
        resp.headers_mut().insert(
            hyper::header::HeaderName::from_static("server-timing"),
            hv,
        );
    }
    let status = resp.status();
    if status.is_server_error() {
        tracing::warn!(
            request_id = req_id.to_str().unwrap_or(""),
            method = %req_method,
            path = %req_uri.path(),
            status = status.as_u16(),
            dur_ms = format_args!("{dur_ms:.2}"),
            "http request failed"
        );
    } else if tracing::enabled!(tracing::Level::DEBUG) {
        tracing::debug!(
            request_id = req_id.to_str().unwrap_or(""),
            method = %req_method,
            path = %req_uri.path(),
            status = status.as_u16(),
            dur_ms = format_args!("{dur_ms:.2}"),
            "http request"
        );
    }
    resp.headers_mut().insert(X_REQUEST_ID, req_id);
    if !resp
        .headers()
        .contains_key(hyper::header::ACCESS_CONTROL_EXPOSE_HEADERS)
    {
        resp.headers_mut().insert(
            hyper::header::ACCESS_CONTROL_EXPOSE_HEADERS,
            HeaderValue::from_static("X-Request-Id"),
        );
    }
    if is_post {
        // RFC 9110: POST responses depend on the request body and must not carry public Cache-Control/ETag.
        resp.headers_mut().remove(CACHE_CONTROL);
        resp.headers_mut().remove(ETAG);
    } else if is_get_or_head
        && resp.status() == StatusCode::OK
        && !is_health_or_metrics
        && !resp.headers().contains_key(CACHE_CONTROL)
    {
        resp.headers_mut()
            .insert(CACHE_CONTROL, cache_control_header().clone());
    }

    let compressible = resp.status() == StatusCode::OK
        && resp
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(is_compressible_content_type);
    if compressible {
        let is_tiff = resp
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|ct| {
                ct.split(';')
                    .next()
                    .unwrap_or("")
                    .trim()
                    .eq_ignore_ascii_case("image/tiff")
            });
        if preferred_enc != PreferredEncoding::None
            && !is_head
            && resp.body().is_full()
            && !resp.headers().contains_key(hyper::header::CONTENT_ENCODING)
        {
            let (mut parts, body) = resp.into_parts();
            let raw = body
                .collect()
                .await
                .map(|c| c.to_bytes())
                .unwrap_or_default();
            // Do not double-compress GeoTIFFs already encoded with DEFLATE or ZSTD.
            let already_compressed_tiff = is_tiff && cogzilla_kernel::geotiff::is_geotiff_compressed(&raw);
            let compressed = if !already_compressed_tiff && raw.len() >= 500 {
                match preferred_enc {
                    PreferredEncoding::Brotli => {
                        cogzilla_codec::compress_brotli(&raw).ok().map(|b| (b, "br"))
                    }
                    PreferredEncoding::Gzip => {
                        cogzilla_codec::compress_gzip(&raw).ok().map(|b| (b, "gzip"))
                    }
                    PreferredEncoding::None => None,
                }
            } else {
                None
            };
            if let Some((enc_bytes, enc_name)) = compressed
                && enc_bytes.len() < raw.len()
            {
                if let Some(existing) = parts.headers.get(hyper::header::VARY).and_then(|v| v.to_str().ok()) {
                    if !existing.to_ascii_lowercase().contains("accept-encoding")
                        && let Ok(hv) = HeaderValue::from_str(&format!("{existing}, Accept-Encoding"))
                    {
                        parts.headers.insert(hyper::header::VARY, hv);
                    }
                } else {
                    parts
                        .headers
                        .insert(hyper::header::VARY, HeaderValue::from_static("Accept-Encoding"));
                }
                parts.headers.insert(
                    hyper::header::CONTENT_ENCODING,
                    HeaderValue::from_static(enc_name),
                );
                if let Ok(hv) = HeaderValue::from_str(&enc_bytes.len().to_string()) {
                    parts.headers.insert(hyper::header::CONTENT_LENGTH, hv);
                }
                resp = Response::from_parts(parts, RespBody::Full(Full::new(Bytes::from(enc_bytes))));
            } else {
                if !already_compressed_tiff {
                    if let Some(existing) = parts.headers.get(hyper::header::VARY).and_then(|v| v.to_str().ok()) {
                        if !existing.to_ascii_lowercase().contains("accept-encoding")
                            && let Ok(hv) = HeaderValue::from_str(&format!("{existing}, Accept-Encoding"))
                        {
                            parts.headers.insert(hyper::header::VARY, hv);
                        }
                    } else {
                        parts
                            .headers
                            .insert(hyper::header::VARY, HeaderValue::from_static("Accept-Encoding"));
                    }
                }
                resp = Response::from_parts(parts, RespBody::Full(Full::new(raw)));
            }
        } else if !is_tiff {
            if let Some(existing) = resp.headers().get(hyper::header::VARY).and_then(|v| v.to_str().ok()) {
                if !existing.to_ascii_lowercase().contains("accept-encoding")
                    && let Ok(hv) = HeaderValue::from_str(&format!("{existing}, Accept-Encoding"))
                {
                    resp.headers_mut().insert(hyper::header::VARY, hv);
                }
            } else {
                resp.headers_mut()
                    .insert(hyper::header::VARY, HeaderValue::from_static("Accept-Encoding"));
            }
        }
    }

    if is_head {
        let (mut parts, body) = resp.into_parts();
        if parts.status != StatusCode::NOT_MODIFIED && parts.status != StatusCode::NO_CONTENT
            && let Some(len) = hyper::body::Body::size_hint(&body).exact()
                && let Ok(hv) = HeaderValue::from_str(&len.to_string()) {
                    parts.headers.insert(hyper::header::CONTENT_LENGTH, hv);
                }
        return Ok(Response::from_parts(parts, RespBody::empty()));
    }
    Ok(resp)
}

