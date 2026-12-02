
use crate::http::html;
use bytes::Bytes;
use crate::engine::TileEngine;
use crate::http::{Resp, RespBody};
use crate::http::dispatch::handle_request_inner;
use crate::http::request_helpers::plain_resp;
use crate::http::responses::cache_control_header;
use http_body_util::{BodyExt, Full};
use hyper::{Method, Request, Response, StatusCode};
use hyper::header::{CACHE_CONTROL, CONTENT_TYPE, ETAG, HeaderName, HeaderValue, IF_NONE_MATCH};
use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::Ordering;
pub async fn handle_bytes_request(
    engine: Arc<TileEngine>,
    req: Request<Bytes>,
) -> Response<Bytes> {
    let (parts, body) = req.into_parts();
    let fut: std::pin::Pin<
        Box<dyn std::future::Future<Output = Result<Resp, Infallible>> + Send>,
    > = Box::pin(handle_request(engine, Request::from_parts(parts, Full::new(body))));
    let Ok(resp) = fut.await;
    let (rparts, rbody) = resp.into_parts();
    let bytes = rbody.collect().await.map(|c| c.to_bytes()).unwrap_or_default();
    Response::from_parts(rparts, bytes)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PreferredEncoding {
    None,
    Gzip,
    Brotli,
}

pub(super) fn negotiate_encoding<'a>(vals: impl IntoIterator<Item = &'a str>) -> PreferredEncoding {
    let (mut br_q, mut gzip_q, mut identity_q, mut star_q) = (None, None, None, None);
    let upd = |slot: &mut Option<f32>, q: f32| *slot = Some(slot.map_or(q, |p| p.max(q)));
    for val in vals {
        for part in val.split(',') {
            let mut iter = part.split(';');
            let enc = iter.next().unwrap_or("").trim();
            let slot = if enc.eq_ignore_ascii_case("br") {
                &mut br_q
            } else if enc.eq_ignore_ascii_case("gzip") || enc.eq_ignore_ascii_case("x-gzip") {
                &mut gzip_q
            } else if enc.eq_ignore_ascii_case("identity") {
                &mut identity_q
            } else if enc == "*" {
                &mut star_q
            } else {
                continue;
            };
            let mut q_val = 1.0f32;
            let mut valid = true;
            for param in iter {
                if let Some(qv) = param.trim().strip_prefix("q=").or_else(|| param.trim().strip_prefix("Q=")) {
                    match qv.trim().parse::<f32>() {
                        Ok(q) if q.is_finite() && (0.0..=1.0).contains(&q) => q_val = q,
                        _ => { valid = false; break; }
                    }
                }
            }
            if valid { upd(slot, q_val); }
        }
    }
    let eff_br = br_q.or(star_q).unwrap_or(0.0);
    let eff_gzip = gzip_q.or(star_q).unwrap_or(0.0);
    let best = eff_br.max(eff_gzip);
    if best <= 0.0 || identity_q.is_some_and(|iq| iq > best) {
        PreferredEncoding::None
    } else if eff_br > eff_gzip || (eff_br == eff_gzip && br_q.is_some()) {
        PreferredEncoding::Brotli
    } else {
        PreferredEncoding::Gzip
    }
}

const COMPRESSIBLE_TYPES: &[&str] = &[
    "application/json",
    "application/geo+json",
    "application/vnd.mapbox-vector-tile",
    "application/xml",
    "application/vnd.oai.openapi+json",
    "application/x-binary",
    "application/octet-stream",
    "image/tiff",
    "image/svg+xml",
];

/// Payloads at or above this byte size offload Brotli/gzip compression to Tokio's blocking pool
/// so large JSON/GeoJSON/SVG/HTML/TIFF responses never stall async worker threads.
const BLOCKING_COMPRESS_THRESHOLD: usize = 16 * 1024;

fn compress_body_sync(raw: &[u8], enc: PreferredEncoding) -> Option<(Vec<u8>, &'static str)> {
    match enc {
        PreferredEncoding::Brotli => cogzilla_tiler::deps::codec::compress_brotli(raw).ok().map(|b| (b, "br")),
        PreferredEncoding::Gzip => cogzilla_tiler::deps::codec::compress_gzip(raw).ok().map(|b| (b, "gzip")),
        PreferredEncoding::None => None,
    }
}

async fn compress_body(raw: Bytes, enc: PreferredEncoding) -> Option<(Vec<u8>, &'static str)> {
    if raw.len() >= BLOCKING_COMPRESS_THRESHOLD {
        tokio::task::spawn_blocking(move || compress_body_sync(&raw, enc))
            .await
            .ok()
            .flatten()
    } else {
        compress_body_sync(&raw, enc)
    }
}

fn is_compressible_content_type(ct: &str) -> bool {
    let media = ct.split(';').next().unwrap_or("").trim();
    media.starts_with("text/") || COMPRESSIBLE_TYPES.iter().any(|t| media.eq_ignore_ascii_case(t))
}

pub(super) const X_REQUEST_ID: HeaderName = HeaderName::from_static("x-request-id");

const RETRY_HEADER_NAMES: [HeaderName; 6] = [
    IF_NONE_MATCH,
    hyper::header::ACCEPT,
    hyper::header::HOST,
    HeaderName::from_static("x-forwarded-host"),
    HeaderName::from_static("x-forwarded-proto"),
    HeaderName::from_static("x-forwarded-prefix"),
];

fn resolve_request_id(headers: &hyper::HeaderMap) -> HeaderValue {
    if let Some(hv) = headers.get(&X_REQUEST_ID) {
        let bytes = hv.as_bytes();
        if !bytes.is_empty() && bytes.len() <= 128 && bytes.iter().all(|&b| (0x21..=0x7E).contains(&b)) {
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
        (nanos ^ (nanos >> 32) ^ ((std::process::id() as u64).wrapping_mul(0x9E37_79B9))) as u32
    });
    let seq = SEQ.fetch_add(1, Ordering::Relaxed) & 0x0000_FFFF_FFFF_FFFF;
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut buf = [0u8; 21];
    for i in 0..8 { buf[7 - i] = HEX[((seed >> (i * 4)) & 0xF) as usize]; }
    buf[8] = b'-';
    for i in 0..12 { buf[20 - i] = HEX[((seq >> (i * 4)) & 0xF) as usize]; }
    HeaderValue::from_bytes(&buf).unwrap_or_else(|_| HeaderValue::from_static("00000000-000000000000"))
}

fn append_vary_accept_encoding(headers: &mut hyper::HeaderMap) {
    if let Some(existing) = headers.get(hyper::header::VARY).and_then(|v| v.to_str().ok()) {
        if !existing.to_ascii_lowercase().contains("accept-encoding")
            && let Ok(hv) = HeaderValue::from_str(&format!("{existing}, Accept-Encoding"))
        {
            headers.insert(hyper::header::VARY, hv);
        }
    } else {
        headers.insert(hyper::header::VARY, HeaderValue::from_static("Accept-Encoding"));
    }
}

fn log_request(req_id: &HeaderValue, method: &Method, path: &str, status: StatusCode, dur_ms: f64) {
    if status.is_server_error() {
        tracing::warn!(
            request_id = req_id.to_str().unwrap_or(""),
            method = %method, path = %path, status = status.as_u16(),
            dur_ms = format_args!("{dur_ms:.2}"), "http request failed"
        );
    } else if tracing::enabled!(tracing::Level::DEBUG) {
        tracing::debug!(
            request_id = req_id.to_str().unwrap_or(""),
            method = %method, path = %path, status = status.as_u16(),
            dur_ms = format_args!("{dur_ms:.2}"), "http request"
        );
    }
}

/// Classify routes whose intrinsic CPU/IO cost is orders of magnitude higher than interactive
/// slippy-map tile serving (`POST /*/statistics`, arbitrary-size `/bbox/`/`/crop/`/`/feature`
/// extractions, and multi-scene `/mosaic*`/`/searches/*` composites). Routing these through
/// `engine.heavy_aimd` prevents intrinsically slow work from ratcheting down or starving the
/// interactive tile admission lane (`engine.aimd`).
pub(crate) fn is_heavy_compute_route(method: &Method, path: &str) -> bool {
    if *method == Method::POST
        && (path.ends_with("/statistics")
            || path.ends_with("/feature")
            || path.contains("/feature/"))
    {
        return true;
    }
    path.contains("/bbox/")
        || path.contains("/crop/")
        || path.contains("/part")
        || path.starts_with("/mosaic")
        || path.starts_with("/searches/")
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
    let req_uri = req.uri().clone();
    let (is_head, is_post) = (req_method == Method::HEAD, req_method == Method::POST);
    let is_get_or_head = matches!(req_method, Method::GET | Method::HEAD);
    let is_health_or_metrics = matches!(req_uri.path(), "/healthz" | "/readyz" | "/metrics" | "/stats");
    let is_control_plane = is_health_or_metrics
        || matches!(req_uri.path(), "/admin/clear-cache" | "/searches" | "/searches/list" | "/searches/register");
    let mut aimd_permit = if is_control_plane || req_method == Method::OPTIONS {
        None
    } else {
        let (lane, limiter) = if is_heavy_compute_route(&req_method, req_uri.path()) {
            ("heavy", &engine.heavy_aimd)
        } else {
            ("interactive", &engine.aimd)
        };
        match limiter.try_acquire() {
            Some(permit) => Some(permit),
            None => {
                let body = if is_head { Bytes::new() } else { Bytes::from_static(br#"{"detail":"server overloaded; retry shortly"}"#) };
                let mut resp = plain_resp(StatusCode::TOO_MANY_REQUESTS, body, "application/json");
                resp.headers_mut().insert(hyper::header::RETRY_AFTER, HeaderValue::from_static("1"));
                if let Ok(hv) = HeaderValue::from_str(&limiter.current_limit().to_string()) {
                    resp.headers_mut().insert(HeaderName::from_static("x-cogzilla-aimd-limit"), hv);
                }
                resp.headers_mut().insert(HeaderName::from_static("x-cogzilla-aimd-lane"), HeaderValue::from_static(lane));
                log_request(&req_id, &req_method, req_uri.path(), StatusCode::TOO_MANY_REQUESTS, t0.elapsed().as_secs_f64() * 1000.0);
                resp.headers_mut().insert(X_REQUEST_ID, req_id);
                resp.headers_mut().insert(hyper::header::ACCESS_CONTROL_EXPOSE_HEADERS, HeaderValue::from_static("X-Request-Id"));
                return Ok(resp);
            }
        }
    };
    let upstream_wait = aimd_permit.as_mut().map(|permit| {
        let tracker = Arc::new(cogzilla_tiler::deps::io::UpstreamWaitTracker::new());
        permit.set_upstream_wait_tracker(Arc::clone(&tracker));
        tracker
    });
    let preferred_enc = negotiate_encoding(
        req.headers().get_all(hyper::header::ACCEPT_ENCODING).iter().filter_map(|v| v.to_str().ok()),
    );
    engine.sync_tile_cache_epoch();
    let offers_page = !engine.disable_html_ui() && is_get_or_head && html::offers_html(req.uri().path());
    let as_page = if offers_page {
        let accept_hdr = req.headers().get(hyper::header::ACCEPT).and_then(|v| v.to_str().ok());
        let raw_q = req.uri().query().unwrap_or("");
        let colormap_prefers_image = {
            let mut parts = req.uri().path().trim_matches('/').split('/').filter(|s| !s.is_empty());
            matches!((parts.next(), parts.next(), parts.next()), (Some("colorMaps"), Some(_), None))
                && html::explicit_format(raw_q).is_none()
                && accept_hdr.and_then(html::negotiate_colormap_accept).is_some()
        };
        (!colormap_prefers_image && html::wants_html(raw_q, accept_hdr))
            .then(|| (req.uri().path().to_string(), raw_q.to_string()))
    } else {
        None
    };
    if as_page.is_some() {
        req.headers_mut().remove(IF_NONE_MATCH);
    }
    let retry_headers = (is_get_or_head && !is_control_plane).then(|| {
        let hdrs = req.headers();
        std::array::from_fn::<Option<HeaderValue>, 6, _>(|i| hdrs.get(&RETRY_HEADER_NAMES[i]).cloned())
    });
    let mut resp = match upstream_wait.clone() {
        Some(t) => Box::pin(cogzilla_tiler::deps::io::scope_upstream_wait(
            t,
            handle_request_inner(engine.clone(), req, is_head),
        ))
        .await?,
        None => Box::pin(handle_request_inner(engine.clone(), req, is_head)).await?,
    };
    if resp.headers_mut().remove("x-cogzilla-retry").is_some()
        && let Some(saved_headers) = retry_headers
    {
        engine.sync_tile_cache_epoch();
        let mut retry_req = Request::new(Full::new(Bytes::new()));
        *retry_req.method_mut() = req_method.clone();
        *retry_req.uri_mut() = req_uri.clone();
        for (name, val) in RETRY_HEADER_NAMES.into_iter().zip(saved_headers) {
            if let Some(v) = val {
                retry_req.headers_mut().insert(name, v);
            }
        }
        resp = match upstream_wait {
            Some(t) => Box::pin(cogzilla_tiler::deps::io::scope_upstream_wait(
                t,
                handle_request_inner(engine.clone(), retry_req, is_head),
            ))
            .await?,
            None => Box::pin(handle_request_inner(engine.clone(), retry_req, is_head)).await?,
        };
        resp.headers_mut().remove("x-cogzilla-retry");
    }
    if let Some(permit) = aimd_permit.as_mut()
        && (resp.status().is_client_error()
            || resp.status().is_server_error()
            || matches!(resp.status(), StatusCode::NOT_MODIFIED | StatusCode::NO_CONTENT))
    {
        permit.ignore_rtt();
    }
    if !is_head
        && !resp.body().is_full()
        && let Some(mut permit) = aimd_permit.take()
        && let RespBody::Stream(sb) = resp.body_mut()
    {
        if sb.ignore_rtt { permit.ignore_rtt(); }
        sb.attach_permit(permit.into_owned(Arc::clone(&engine)));
    }
    drop(aimd_permit);
    if let Some((path, query)) = as_page
        && resp.body().is_full()
        && resp.status() == StatusCode::OK
        && resp.headers().get(CONTENT_TYPE).and_then(|v| v.to_str().ok()).is_some_and(|ct| ct.starts_with("application/json"))
    {
        let (mut parts, body) = resp.into_parts();
        let raw = body.collect().await.map(|c| c.to_bytes()).unwrap_or_default();
        resp = match serde_json::from_slice::<serde_json::Value>(&raw) {
            Ok(doc) => {
                parts.headers.insert(CONTENT_TYPE, HeaderValue::from_static("text/html; charset=utf-8"));
                parts.headers.remove(hyper::header::CONTENT_LENGTH);
                parts.headers.remove(ETAG);
                html::apply_security_headers(&mut parts.headers, html::OGC_PAGE_CSP);
                Response::from_parts(parts, RespBody::Full(Full::new(Bytes::from(html::page(&path, &query, &doc)))))
            }
            Err(_) => Response::from_parts(parts, RespBody::Full(Full::new(raw))),
        };
    }
    if offers_page && (resp.status().is_success() || resp.status() == StatusCode::NOT_MODIFIED) {
        html::append_vary_accept(resp.headers_mut());
    }
    let dur_ms = t0.elapsed().as_secs_f64() * 1000.0;
    {
        let mut st_buf = [0u8; 40];
        let mut cur = std::io::Cursor::new(&mut st_buf[..]);
        if std::io::Write::write_fmt(&mut cur, format_args!("total;dur={dur_ms:.2}")).is_ok() {
            let n = cur.position() as usize;
            if let Ok(hv) = HeaderValue::from_bytes(&st_buf[..n]) {
                resp.headers_mut().insert(HeaderName::from_static("server-timing"), hv);
            }
        }
    }
    log_request(&req_id, &req_method, req_uri.path(), resp.status(), dur_ms);
    resp.headers_mut().insert(X_REQUEST_ID, req_id);
    if !resp.headers().contains_key(hyper::header::ACCESS_CONTROL_EXPOSE_HEADERS) {
        resp.headers_mut().insert(hyper::header::ACCESS_CONTROL_EXPOSE_HEADERS, HeaderValue::from_static("X-Request-Id"));
    }
    if is_post {
        resp.headers_mut().remove(CACHE_CONTROL);
        resp.headers_mut().remove(ETAG);
    } else if is_get_or_head
        && resp.status() == StatusCode::OK
        && !is_health_or_metrics
        && !resp.headers().contains_key(CACHE_CONTROL)
    {
        resp.headers_mut().insert(CACHE_CONTROL, cache_control_header().clone());
    }

    let is_html_resp = resp
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| {
            ct.split(';')
                .next()
                .unwrap_or("")
                .trim()
                .eq_ignore_ascii_case("text/html")
        });
    if is_html_resp {
        html::apply_security_headers(resp.headers_mut(), html::MAP_VIEWER_CSP);
    }

    let ct_str = resp.headers().get(CONTENT_TYPE).and_then(|v| v.to_str().ok());
    if resp.status() == StatusCode::OK && ct_str.is_some_and(is_compressible_content_type) {
        let is_tiff = ct_str.is_some_and(|ct| ct.split(';').next().unwrap_or("").trim().eq_ignore_ascii_case("image/tiff"));
        if preferred_enc != PreferredEncoding::None
            && resp.body().is_full()
            && !resp.headers().contains_key(hyper::header::CONTENT_ENCODING)
        {
            let (mut parts, body) = resp.into_parts();
            let raw = body.collect().await.map(|c| c.to_bytes()).unwrap_or_default();
            let already_compressed_tiff = is_tiff && cogzilla_tiler::deps::tiff::geotiff::is_geotiff_compressed(&raw);
            let compressed = if !already_compressed_tiff && raw.len() >= 500 {
                compress_body(raw.clone(), preferred_enc).await
            } else {
                None
            };
            if let Some((enc_bytes, enc_name)) = compressed.filter(|(b, _)| b.len() < raw.len()) {
                append_vary_accept_encoding(&mut parts.headers);
                parts.headers.insert(hyper::header::CONTENT_ENCODING, HeaderValue::from_static(enc_name));
                if let Ok(hv) = HeaderValue::from_str(&enc_bytes.len().to_string()) {
                    parts.headers.insert(hyper::header::CONTENT_LENGTH, hv);
                }
                resp = Response::from_parts(parts, RespBody::Full(Full::new(Bytes::from(enc_bytes))));
            } else {
                if !already_compressed_tiff {
                    append_vary_accept_encoding(&mut parts.headers);
                }
                resp = Response::from_parts(parts, RespBody::Full(Full::new(raw)));
            }
        } else if !is_tiff {
            append_vary_accept_encoding(resp.headers_mut());
        }
    }

    if is_head {
        let (mut parts, body) = resp.into_parts();
        if !matches!(parts.status, StatusCode::NOT_MODIFIED | StatusCode::NO_CONTENT)
            && !parts.headers.contains_key(hyper::header::CONTENT_LENGTH)
            && let Some(len) = hyper::body::Body::size_hint(&body).exact()
            && let Ok(hv) = HeaderValue::from_str(&len.to_string())
        {
            parts.headers.insert(hyper::header::CONTENT_LENGTH, hv);
        }
        return Ok(Response::from_parts(parts, RespBody::empty()));
    }
    Ok(resp)
}

#[cfg(test)]
mod tests {
    use super::*;
    use hyper::header::{ACCEPT_ENCODING, CONTENT_ENCODING, CONTENT_LENGTH, VARY};

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn blocking_compression_and_head_content_length_consistency() {
        let engine = Arc::new(TileEngine::new(1024 * 1024));

        // Uncompressed baseline: /openapi.json is well over BLOCKING_COMPRESS_THRESHOLD (16 KiB).
        let get_raw = handle_bytes_request(
            Arc::clone(&engine),
            Request::builder()
                .method(Method::GET)
                .uri("/openapi.json")
                .body(Bytes::new())
                .unwrap(),
        )
        .await;
        assert_eq!(get_raw.status(), StatusCode::OK);
        assert!(
            get_raw.body().len() >= BLOCKING_COMPRESS_THRESHOLD,
            "expected /openapi.json ({} bytes) >= {BLOCKING_COMPRESS_THRESHOLD} to exercise spawn_blocking",
            get_raw.body().len()
        );
        assert!(get_raw.headers().get(CONTENT_ENCODING).is_none());

        let head_raw = handle_bytes_request(
            Arc::clone(&engine),
            Request::builder()
                .method(Method::HEAD)
                .uri("/openapi.json")
                .body(Bytes::new())
                .unwrap(),
        )
        .await;
        assert_eq!(head_raw.status(), StatusCode::OK);
        assert!(head_raw.body().is_empty());
        assert!(head_raw.headers().get(CONTENT_ENCODING).is_none());
        assert_eq!(
            head_raw.headers().get(CONTENT_LENGTH).unwrap().to_str().unwrap(),
            get_raw.body().len().to_string()
        );

        // Negotiated gzip and br: GET and HEAD must agree on Content-Encoding, Vary, and Content-Length.
        for (accept_enc, expected_ce) in [("gzip", "gzip"), ("br", "br")] {
            let get_enc = handle_bytes_request(
                Arc::clone(&engine),
                Request::builder()
                    .method(Method::GET)
                    .uri("/openapi.json")
                    .header(ACCEPT_ENCODING, accept_enc)
                    .body(Bytes::new())
                    .unwrap(),
            )
            .await;
            assert_eq!(get_enc.status(), StatusCode::OK);
            assert_eq!(get_enc.headers().get(CONTENT_ENCODING).unwrap(), expected_ce);
            assert!(
                get_enc
                    .headers()
                    .get(VARY)
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .to_ascii_lowercase()
                    .contains("accept-encoding")
            );
            let get_cl = get_enc.headers().get(CONTENT_LENGTH).unwrap().to_str().unwrap();
            assert_eq!(get_cl, get_enc.body().len().to_string());
            assert!(get_enc.body().len() < get_raw.body().len());

            let head_enc = handle_bytes_request(
                Arc::clone(&engine),
                Request::builder()
                    .method(Method::HEAD)
                    .uri("/openapi.json")
                    .header(ACCEPT_ENCODING, accept_enc)
                    .body(Bytes::new())
                    .unwrap(),
            )
            .await;
            assert_eq!(head_enc.status(), StatusCode::OK);
            assert!(head_enc.body().is_empty());
            assert_eq!(head_enc.headers().get(CONTENT_ENCODING).unwrap(), expected_ce);
            assert_eq!(
                head_enc.headers().get(CONTENT_LENGTH).unwrap().to_str().unwrap(),
                get_cl,
                "HEAD Content-Length must match GET Content-Length for {expected_ce}"
            );
        }
    }
}
