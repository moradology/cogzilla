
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

/// Payloads at or above this byte size acquire a nonblocking bulk-compression slot so concurrent
/// large-body compressions cannot saturate `heavy_cpu_sem` or blow host RSS.
const LARGE_COMPRESS_THRESHOLD: usize = 1024 * 1024;

/// Maximum uncompressed response body size eligible for in-memory HTTP gzip/Brotli compression.
/// Defaults to 16 MiB (overridable via `COGZILLA_MAX_COMPRESS_BYTES`; `0` disables the cap).
/// Larger binary arrays (e.g. 256 MiB 4096² `.npy` exports) are served identity with `Vary`.
fn max_compress_body_bytes() -> usize {
    static MAX_BYTES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX_BYTES.get_or_init(|| {
        std::env::var("COGZILLA_MAX_COMPRESS_BYTES")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(16 * 1024 * 1024)
    })
}

fn large_compress_sem() -> &'static Arc<tokio::sync::Semaphore> {
    static SEM: std::sync::OnceLock<Arc<tokio::sync::Semaphore>> = std::sync::OnceLock::new();
    SEM.get_or_init(|| {
        let permits = std::env::var("COGZILLA_MAX_BULK_COMPRESS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(2)
            .clamp(1, tokio::sync::Semaphore::MAX_PERMITS);
        Arc::new(tokio::sync::Semaphore::new(permits))
    })
}

fn compress_body_sync(raw: &[u8], enc: PreferredEncoding) -> Option<(Vec<u8>, &'static str)> {
    match enc {
        PreferredEncoding::Brotli => cogzilla_tiler::deps::codec::compress_brotli(raw).ok().map(|b| (b, "br")),
        PreferredEncoding::Gzip => cogzilla_tiler::deps::codec::compress_gzip(raw).ok().map(|b| (b, "gzip")),
        PreferredEncoding::None => None,
    }
}

async fn compress_body(
    store: &cogzilla_tiler::deps::io::CogStore,
    raw: Bytes,
    enc: PreferredEncoding,
    permit: Option<crate::aimd::OwnedAimdPermit>,
    lease: Option<cogzilla_tiler::deps::raster::WorkingMemoryLease>,
    large_comp_permit: Option<tokio::sync::OwnedSemaphorePermit>,
) -> Option<(Bytes, &'static str)> {
    if raw.len() >= BLOCKING_COMPRESS_THRESHOLD {
        // Gate large-body compression through `heavy_cpu_sem` (moving the owned AIMD permit,
        // bulk-compression slot, and working-memory lease into `spawn_blocking`) so cancelled
        // HTTP requests cannot release permits or memory credit while compression is still running.
        store
            .run_heavy_cpu(move || {
                let _permit = permit;
                let _large_comp_permit = large_comp_permit;
                let res = compress_body_sync(&raw, enc);
                res.map(|(buf, name)| {
                    let b = match lease {
                        Some(l) => cogzilla_tiler::attach_lease_to_bytes(Bytes::from(buf), l),
                        None => Bytes::from(buf),
                    };
                    (b, name)
                })
            })
            .await
            .ok()
            .flatten()
    } else {
        let _permit = permit;
        let _large_comp_permit = large_comp_permit;
        compress_body_sync(&raw, enc).map(|(buf, name)| {
            let b = match lease {
                Some(l) => cogzilla_tiler::attach_lease_to_bytes(Bytes::from(buf), l),
                None => Bytes::from(buf),
            };
            (b, name)
        })
    }
}

pub(in crate::http) fn is_compressible_content_type(ct: &str) -> bool {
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

pub(in crate::http) fn append_vary_accept_encoding(headers: &mut hyper::HeaderMap) {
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
        || matches!(req_uri.path(), "/admin/clear-cache" | "/searches" | "/searches/list");
    let workload_class = crate::aimd::WorkloadClass::classify_path(req_uri.path());
    let mut aimd_permit = if is_control_plane || req_method == Method::OPTIONS {
        None
    } else {
        match engine.aimd.try_acquire_class(workload_class) {
            Some(permit) => Some(permit),
            None => {
                let body = if is_head { Bytes::new() } else { Bytes::from_static(br#"{"detail":"server overloaded; retry shortly"}"#) };
                let mut resp = plain_resp(StatusCode::TOO_MANY_REQUESTS, body, "application/json");
                resp.headers_mut().insert(hyper::header::RETRY_AFTER, HeaderValue::from_static("1"));
                if let Ok(hv) = HeaderValue::from_str(&engine.aimd.current_limit_for(workload_class).to_string()) {
                    resp.headers_mut().insert(HeaderName::from_static("x-cogzilla-aimd-limit"), hv);
                }
                resp.headers_mut().insert(
                    HeaderName::from_static("x-cogzilla-aimd-class"),
                    HeaderValue::from_static(workload_class.as_str()),
                );
                log_request(&req_id, &req_method, req_uri.path(), StatusCode::TOO_MANY_REQUESTS, t0.elapsed().as_secs_f64() * 1000.0);
                resp.headers_mut().insert(X_REQUEST_ID, req_id);
                resp.headers_mut().insert(
                    hyper::header::ACCESS_CONTROL_EXPOSE_HEADERS,
                    HeaderValue::from_static("X-Request-Id, X-Cogzilla-Aimd-Limit, X-Cogzilla-Aimd-Class, Retry-After"),
                );
                engine.http_telemetry.observe_handler(
                    workload_class,
                    crate::engine::HttpOutcome::AimdRejected,
                    t0.elapsed(),
                );
                return Ok(resp);
            }
        }
    };
    let upstream_wait = aimd_permit
        .as_mut()
        .map(crate::aimd::AimdPermit::track_upstream_waits);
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
            handle_request_inner(&engine, req, is_head),
        ))
        .await?,
        None => Box::pin(handle_request_inner(&engine, req, is_head)).await?,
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
                handle_request_inner(&engine, retry_req, is_head),
            ))
            .await?,
            None => Box::pin(handle_request_inner(&engine, retry_req, is_head)).await?,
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
        let has_etag = !is_post && resp.headers().contains_key(ETAG);
        let has_retry_after = resp.headers().contains_key(hyper::header::RETRY_AFTER);
        let exposed = match (has_etag, has_retry_after) {
            (true, true) => HeaderValue::from_static("X-Request-Id, ETag, Retry-After"),
            (true, false) => HeaderValue::from_static("X-Request-Id, ETag"),
            (false, true) => HeaderValue::from_static("X-Request-Id, Retry-After"),
            (false, false) => HeaderValue::from_static("X-Request-Id"),
        };
        resp.headers_mut().insert(hyper::header::ACCESS_CONTROL_EXPOSE_HEADERS, exposed);
    }
    if is_post {
        if resp.headers().get(CACHE_CONTROL).and_then(|v| v.to_str().ok()) != Some("no-store") {
            resp.headers_mut().remove(CACHE_CONTROL);
        }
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
        let is_text_like = ct_str.is_some_and(|ct| {
            let media = ct.split(';').next().unwrap_or("").trim();
            media.starts_with("text/")
                || media.eq_ignore_ascii_case("application/json")
                || media.eq_ignore_ascii_case("application/geo+json")
                || media.eq_ignore_ascii_case("application/xml")
                || media.eq_ignore_ascii_case("image/svg+xml")
        });
        if preferred_enc != PreferredEncoding::None
            && resp.body().is_full()
            && !resp.headers().contains_key(hyper::header::CONTENT_ENCODING)
        {
            let (mut parts, body) = resp.into_parts();
            let raw = body.collect().await.map(|c| c.to_bytes()).unwrap_or_default();
            let already_compressed_tiff = is_tiff && cogzilla_tiler::deps::tiff::geotiff::is_geotiff_compressed(&raw);
            let max_comp = max_compress_body_bytes();
            let within_comp_cap = is_text_like || max_comp == 0 || raw.len() <= max_comp;
            let compressed = if !already_compressed_tiff && raw.len() >= 500 && within_comp_cap {
                // Nonblocking bulkhead for >= 1 MiB bodies so large-body compression never
                // saturates `heavy_cpu_sem` or piles up duplicate multi-megabyte buffers.
                let large_comp_permit = if raw.len() >= LARGE_COMPRESS_THRESHOLD {
                    let p = Arc::clone(large_compress_sem()).try_acquire_owned().ok();
                    if p.is_none() {
                        engine
                            .http_telemetry
                            .record_compression_denial(crate::engine::OptionalDenialReason::Busy);
                    }
                    p
                } else {
                    None
                };
                let large_comp_allowed =
                    raw.len() < LARGE_COMPRESS_THRESHOLD || large_comp_permit.is_some();
                // Best-effort transient working-memory reservation for large compression buffers;
                // skips compression gracefully on pressure without inflating 503/413 counters (#1755).
                let comp_lease = if !large_comp_allowed {
                    None
                } else if raw.len() >= BLOCKING_COMPRESS_THRESHOLD {
                    let lease = engine.tiler.working_mem.try_acquire_optional(raw.len() as u64);
                    if lease.is_none() {
                        let reason = if (raw.len() as u64) > engine.tiler.working_mem.limit_bytes() {
                            crate::engine::OptionalDenialReason::TooLarge
                        } else {
                            crate::engine::OptionalDenialReason::Busy
                        };
                        engine.http_telemetry.record_compression_denial(reason);
                    }
                    lease
                } else {
                    Some(cogzilla_tiler::deps::raster::WorkingMemoryLease::inert())
                };
                if let Some(lease) = comp_lease {
                    // Keep the concurrency slot held through blocking compression without polluting
                    // AIMD handler RTT samples with gzip/Brotli compression time (#1691).
                    let owned_permit = aimd_permit.take().map(|mut p| {
                        p.ignore_rtt();
                        p.into_owned(Arc::clone(&engine))
                    });
                    compress_body(
                        &engine.store,
                        raw.clone(),
                        preferred_enc,
                        owned_permit,
                        Some(lease),
                        large_comp_permit,
                    )
                    .await
                } else {
                    None
                }
            } else {
                None
            };
            if let Some((enc_bytes, enc_name)) = compressed.filter(|(b, _)| b.len() < raw.len()) {
                append_vary_accept_encoding(&mut parts.headers);
                parts.headers.insert(hyper::header::CONTENT_ENCODING, HeaderValue::from_static(enc_name));
                if let Ok(hv) = HeaderValue::from_str(&enc_bytes.len().to_string()) {
                    parts.headers.insert(hyper::header::CONTENT_LENGTH, hv);
                }
                resp = Response::from_parts(parts, RespBody::Full(Full::new(enc_bytes)));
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
        resp = Response::from_parts(parts, RespBody::empty());
    }
    if resp.status() == StatusCode::NOT_MODIFIED {
        engine.stats.http_304_not_modified.fetch_add(1, Ordering::Relaxed);
    }
    if matches!(req_uri.path(), "/healthz" | "/readyz") {
        engine.http_telemetry.observe_probe(t0.elapsed());
    } else if !is_control_plane && req_method != Method::OPTIONS {
        engine.http_telemetry.observe_handler(
            workload_class,
            crate::engine::HttpOutcome::from_status(resp.status()),
            t0.elapsed(),
        );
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

    #[test]
    fn negotiate_encoding_preferences_quality_wildcards_and_invalid_q() {
        assert_eq!(negotiate_encoding(std::iter::empty::<&str>()), PreferredEncoding::None);
        assert_eq!(negotiate_encoding(["deflate, zstd"]), PreferredEncoding::None);
        assert_eq!(negotiate_encoding(["br, gzip"]), PreferredEncoding::Brotli);
        assert_eq!(negotiate_encoding(["gzip, br"]), PreferredEncoding::Brotli);
        assert_eq!(negotiate_encoding(["x-gzip"]), PreferredEncoding::Gzip);
        assert_eq!(negotiate_encoding(["BR;Q=0.5, GZIP;q=0.9"]), PreferredEncoding::Gzip);
        assert_eq!(negotiate_encoding(["br;q=0, gzip;q=0.5"]), PreferredEncoding::Gzip);
        assert_eq!(negotiate_encoding(["br;q=0, gzip;q=0, *"]), PreferredEncoding::None);
        assert_eq!(negotiate_encoding(["*"]), PreferredEncoding::Gzip);
        assert_eq!(negotiate_encoding(["br;q=0, *"]), PreferredEncoding::Gzip);
        assert_eq!(negotiate_encoding(["gzip;q=0.5, identity;q=0.8"]), PreferredEncoding::None);
        assert_eq!(negotiate_encoding(["gzip;q=0.5, identity;q=0.5"]), PreferredEncoding::Gzip);
        // Invalid q-values are ignored rather than defaulting to 1.0.
        assert_eq!(negotiate_encoding(["br;q=1.5, gzip;q=0.4"]), PreferredEncoding::Gzip);
        assert_eq!(negotiate_encoding(["br;q=-0.1, br;q=NaN, br;q=abc"]), PreferredEncoding::None);
        // Multiple header values combine using max quality per encoding.
        assert_eq!(negotiate_encoding(["gzip;q=0.6", "br;q=0.2, br;q=0.8"]), PreferredEncoding::Brotli);
    }

    #[test]
    fn is_compressible_content_type_matches_media_types_and_ignores_params() {
        for ct in [
            "text/plain",
            "text/html; charset=utf-8",
            "application/json",
            "APPLICATION/JSON; charset=UTF-8",
            "application/geo+json",
            "application/vnd.mapbox-vector-tile",
            "application/xml",
            "application/vnd.oai.openapi+json",
            "application/x-binary",
            "application/octet-stream",
            "image/tiff; application=geotiff",
            "image/svg+xml",
        ] {
            assert!(is_compressible_content_type(ct), "expected {ct} to be compressible");
        }
        for ct in ["image/png", "image/jpeg", "image/webp", "application/pdf", ""] {
            assert!(!is_compressible_content_type(ct), "expected {ct} not to be compressible");
        }
    }

    #[test]
    fn resolve_request_id_echoes_valid_and_replaces_invalid_or_missing() {
        let mut hdrs = hyper::HeaderMap::new();
        let gen1 = resolve_request_id(&hdrs);
        let gen2 = resolve_request_id(&hdrs);
        let s1 = gen1.to_str().unwrap();
        let s2 = gen2.to_str().unwrap();
        assert_eq!(s1.len(), 21);
        assert_eq!(s1.as_bytes()[8], b'-');
        assert!(s1[..8].bytes().all(|b| b.is_ascii_hexdigit()));
        assert!(s1[9..].bytes().all(|b| b.is_ascii_hexdigit()));
        assert_ne!(s1, s2);

        // Valid printable ASCII up to 128 bytes is echoed verbatim.
        let valid = "req-abc_123.XYZ/42";
        hdrs.insert(X_REQUEST_ID, HeaderValue::from_static(valid));
        assert_eq!(resolve_request_id(&hdrs).to_str().unwrap(), valid);

        let max_len = "a".repeat(128);
        hdrs.insert(X_REQUEST_ID, HeaderValue::from_str(&max_len).unwrap());
        assert_eq!(resolve_request_id(&hdrs).to_str().unwrap(), max_len);

        // Empty, overlong (>128), or whitespace-containing values are replaced.
        for bad in ["", &"a".repeat(129), "bad id with space"] {
            hdrs.insert(X_REQUEST_ID, HeaderValue::from_str(bad).unwrap());
            let resolved = resolve_request_id(&hdrs);
            let rs = resolved.to_str().unwrap();
            assert_ne!(rs, bad);
            assert_eq!(rs.len(), 21);
        }
    }

    #[test]
    fn append_vary_accept_encoding_adds_once_case_insensitively() {
        let mut hdrs = hyper::HeaderMap::new();
        append_vary_accept_encoding(&mut hdrs);
        assert_eq!(hdrs.get(VARY).unwrap(), "Accept-Encoding");

        // Idempotent when already present.
        append_vary_accept_encoding(&mut hdrs);
        assert_eq!(hdrs.get(VARY).unwrap(), "Accept-Encoding");

        // Appends to existing Vary tokens without clobbering.
        hdrs.insert(VARY, HeaderValue::from_static("Accept"));
        append_vary_accept_encoding(&mut hdrs);
        assert_eq!(hdrs.get(VARY).unwrap(), "Accept, Accept-Encoding");

        // Case-insensitive dedup.
        hdrs.insert(VARY, HeaderValue::from_static("Origin, accept-encoding"));
        append_vary_accept_encoding(&mut hdrs);
        assert_eq!(hdrs.get(VARY).unwrap(), "Origin, accept-encoding");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn compress_body_sync_and_async_respect_encoding_and_threshold() {
        let store = cogzilla_tiler::deps::io::CogStore::new(1024 * 1024);
        let small = Bytes::from(vec![b'a'; 1024]);
        assert!(compress_body_sync(&small, PreferredEncoding::None).is_none());
        let (gz, gz_name) = compress_body(&store, small.clone(), PreferredEncoding::Gzip, None, None, None).await.unwrap();
        assert_eq!(gz_name, "gzip");
        assert!(gz.len() < small.len());

        let large = Bytes::from(vec![b'b'; BLOCKING_COMPRESS_THRESHOLD + 256]);
        let (br, br_name) = compress_body(&store, large.clone(), PreferredEncoding::Brotli, None, None, None).await.unwrap();
        assert_eq!(br_name, "br");
        assert!(br.len() < large.len());
    }

    #[tokio::test]
    async fn handle_request_attaches_standard_headers_and_skips_small_compression() {
        let engine = Arc::new(TileEngine::new(1024 * 1024));
        let resp = handle_bytes_request(
            Arc::clone(&engine),
            Request::builder()
                .method(Method::GET)
                .uri("/healthz")
                .header(X_REQUEST_ID, "trace-12345")
                .header(ACCEPT_ENCODING, "gzip")
                .body(Bytes::new())
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers().get(X_REQUEST_ID).unwrap(), "trace-12345");
        assert!(resp.headers().get("server-timing").unwrap().to_str().unwrap().starts_with("total;dur="));
        assert!(resp.headers().get(hyper::header::ACCESS_CONTROL_EXPOSE_HEADERS).is_some());
        // /healthz is a small (<500B) JSON payload: not compressed, but Vary: Accept-Encoding is set.
        assert!(resp.body().len() < 500);
        assert!(resp.headers().get(CONTENT_ENCODING).is_none());
        assert!(resp.headers().get(VARY).unwrap().to_str().unwrap().to_ascii_lowercase().contains("accept-encoding"));
        // /healthz does not get the router's default Cache-Control.
        assert!(resp.headers().get(CACHE_CONTROL).is_none());

        // /openapi.json gets default Cache-Control on GET.
        let spec = handle_bytes_request(
            Arc::clone(&engine),
            Request::builder().method(Method::GET).uri("/openapi.json").body(Bytes::new()).unwrap(),
        )
        .await;
        assert_eq!(spec.status(), StatusCode::OK);
        assert!(spec.headers().get(CACHE_CONTROL).is_some());
    }

    #[tokio::test]
    async fn handle_request_overload_returns_429_with_aimd_headers_and_bypasses_control_plane() {
        use crate::aimd::WorkloadClass;

        let engine = Arc::new(
            TileEngine::new(1024 * 1024).with_aimd(crate::AimdLimiter::new(true, 4, 1, 16, 500)),
        );
        let limit = engine.aimd.current_limit_for(WorkloadClass::Metadata);
        assert!(limit > 0);
        let mut held = Vec::with_capacity(limit);
        for _ in 0..limit {
            if let Some(p) = engine.aimd.try_acquire_class(WorkloadClass::Metadata) {
                held.push(p);
            }
        }
        assert!(engine.aimd.try_acquire_class(WorkloadClass::Metadata).is_none());

        // Normal metadata route sheds with 429 + AIMD headers.
        let get_429 = handle_bytes_request(
            Arc::clone(&engine),
            Request::builder()
                .method(Method::GET)
                .uri("/openapi.json")
                .header(X_REQUEST_ID, "overload-get")
                .body(Bytes::new())
                .unwrap(),
        )
        .await;
        assert_eq!(get_429.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(get_429.headers().get(hyper::header::RETRY_AFTER).unwrap(), "1");
        assert_eq!(get_429.headers().get("x-cogzilla-aimd-limit").unwrap(), &limit.to_string());
        assert_eq!(get_429.headers().get("x-cogzilla-aimd-class").unwrap(), "metadata");
        assert_eq!(get_429.headers().get(X_REQUEST_ID).unwrap(), "overload-get");
        assert!(get_429.headers().get(hyper::header::ACCESS_CONTROL_EXPOSE_HEADERS).unwrap().to_str().unwrap().contains("Retry-After"));
        assert!(!get_429.body().is_empty());

        // HEAD 429 returns an empty body.
        let head_429 = handle_bytes_request(
            Arc::clone(&engine),
            Request::builder()
                .method(Method::HEAD)
                .uri("/openapi.json")
                .body(Bytes::new())
                .unwrap(),
        )
        .await;
        assert_eq!(head_429.status(), StatusCode::TOO_MANY_REQUESTS);
        assert!(head_429.body().is_empty());

        // Control-plane (/healthz) and OPTIONS bypass AIMD admission even while saturated.
        let health = handle_bytes_request(
            Arc::clone(&engine),
            Request::builder().method(Method::GET).uri("/healthz").body(Bytes::new()).unwrap(),
        )
        .await;
        assert_eq!(health.status(), StatusCode::OK);

        let opts = handle_bytes_request(
            Arc::clone(&engine),
            Request::builder().method(Method::OPTIONS).uri("/openapi.json").body(Bytes::new()).unwrap(),
        )
        .await;
        assert_ne!(opts.status(), StatusCode::TOO_MANY_REQUESTS);

        drop(held);
    }

    #[tokio::test]
    async fn handle_request_html_security_headers_and_disable_html_ui_policy() {
        let enabled = Arc::new(TileEngine::new(1024 * 1024));
        let html_resp = handle_bytes_request(
            Arc::clone(&enabled),
            Request::builder()
                .method(Method::GET)
                .uri("/conformance?f=html")
                .body(Bytes::new())
                .unwrap(),
        )
        .await;
        assert_eq!(html_resp.status(), StatusCode::OK);
        assert!(html_resp.headers().get(CONTENT_TYPE).unwrap().to_str().unwrap().starts_with("text/html"));
        assert!(html_resp.headers().get("content-security-policy").is_some());
        assert_eq!(html_resp.headers().get("x-content-type-options").unwrap(), "nosniff");
        assert_eq!(html_resp.headers().get("x-frame-options").unwrap(), "SAMEORIGIN");
        assert!(
            html_resp
                .headers()
                .get(VARY)
                .unwrap()
                .to_str()
                .unwrap()
                .split(',')
                .any(|token| token.trim().eq_ignore_ascii_case("accept"))
        );

        let disabled = Arc::new(TileEngine::new(1024 * 1024).with_disable_html_ui(true));
        let docs_resp = handle_bytes_request(
            Arc::clone(&disabled),
            Request::builder().method(Method::GET).uri("/docs").body(Bytes::new()).unwrap(),
        )
        .await;
        assert_eq!(docs_resp.status(), StatusCode::NOT_FOUND);

        // With HTML UI disabled, ?f=html returns 404 while JSON /conformance remains 200.
        let conf_html_disabled = handle_bytes_request(
            Arc::clone(&disabled),
            Request::builder()
                .method(Method::GET)
                .uri("/conformance?f=html")
                .body(Bytes::new())
                .unwrap(),
        )
        .await;
        assert_eq!(conf_html_disabled.status(), StatusCode::NOT_FOUND);

        let conf_json = handle_bytes_request(
            Arc::clone(&disabled),
            Request::builder()
                .method(Method::GET)
                .uri("/conformance")
                .body(Bytes::new())
                .unwrap(),
        )
        .await;
        assert_eq!(conf_json.status(), StatusCode::OK);
        assert!(conf_json.headers().get(CONTENT_TYPE).unwrap().to_str().unwrap().starts_with("application/json"));
    }

    #[tokio::test]
    async fn search_register_respects_metadata_aimd_while_healthz_stays_exempt_1691() {
        use crate::aimd::{AimdLimiter, WorkloadClass};
        let engine = Arc::new(
            TileEngine::new(1024 * 1024).with_aimd(AimdLimiter::new(true, 1, 1, 1, 150)),
        );
        // Saturate the Metadata lane.
        let _held = engine
            .aimd
            .try_acquire_class(WorkloadClass::Metadata)
            .expect("acquire single metadata permit");

        // `/searches/register` must shed with 429 before reading its body.
        let resp = handle_bytes_request(
            Arc::clone(&engine),
            Request::builder()
                .method(Method::POST)
                .uri("/searches/register")
                .body(Bytes::from_static(b"{}"))
                .unwrap(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);

        // `/healthz` stays exempt.
        let hz = handle_bytes_request(
            Arc::clone(&engine),
            Request::builder()
                .method(Method::GET)
                .uri("/healthz")
                .body(Bytes::new())
                .unwrap(),
        )
        .await;
        assert_eq!(hz.status(), StatusCode::OK);
    }

    #[test]
    fn negotiate_encoding_additional_edge_cases() {
        // Explicit zero quality for everything or wildcard q=0 yields None.
        assert_eq!(negotiate_encoding(["br;q=0, gzip;q=0"]), PreferredEncoding::None);
        assert_eq!(negotiate_encoding(["*;q=0"]), PreferredEncoding::None);
        // Wildcard fallback selects the non-zero encoding when the other is explicitly disabled.
        assert_eq!(negotiate_encoding(["br;q=0.0, *;q=0.5"]), PreferredEncoding::Gzip);
        assert_eq!(negotiate_encoding(["gzip;q=0.0, *;q=0.5"]), PreferredEncoding::Brotli);
        // Non-finite q-values are rejected.
        assert_eq!(negotiate_encoding(["br;q=inf, gzip;q=-inf"]), PreferredEncoding::None);
        // identity;q=0 does not suppress valid compression.
        assert_eq!(negotiate_encoding(["identity;q=0, gzip;q=0.5"]), PreferredEncoding::Gzip);
        // Extra non-q parameters are ignored without invalidating the token.
        assert_eq!(negotiate_encoding(["br;level=4;q=0.7, gzip;q=0.6"]), PreferredEncoding::Brotli);
    }

    #[test]
    fn resolve_request_id_boundary_printable_and_control_bytes() {
        let mut hdrs = hyper::HeaderMap::new();
        // Boundary printable ASCII (0x21 '!' through 0x7E '~') is echoed verbatim.
        let boundary = "!~-09azAZ_./:";
        hdrs.insert(X_REQUEST_ID, HeaderValue::from_static(boundary));
        assert_eq!(resolve_request_id(&hdrs).to_str().unwrap(), boundary);

        // Tab (0x09) and non-ASCII bytes are rejected and replaced with a generated ID.
        for bad in [&b"abc\tdef"[..], &[0x80, b'a', b'b'][..]] {
            hdrs.insert(X_REQUEST_ID, HeaderValue::from_bytes(bad).unwrap());
            let resolved = resolve_request_id(&hdrs);
            let rs = resolved.to_str().unwrap();
            assert_eq!(rs.len(), 21);
            assert_eq!(rs.as_bytes()[8], b'-');
            assert!(rs[..8].bytes().all(|b| b.is_ascii_hexdigit()));
            assert!(rs[9..].bytes().all(|b| b.is_ascii_hexdigit()));
        }
    }

    #[tokio::test]
    async fn handle_request_method_dispatch_405_404_and_options_headers() {
        let engine = Arc::new(TileEngine::new(1024 * 1024));

        // OPTIONS preflight succeeds with standard router headers.
        let opts = handle_bytes_request(
            Arc::clone(&engine),
            Request::builder()
                .method(Method::OPTIONS)
                .uri("/openapi.json")
                .header(X_REQUEST_ID, "opts-1")
                .body(Bytes::new())
                .unwrap(),
        )
        .await;
        assert_eq!(opts.status(), StatusCode::NO_CONTENT);
        assert!(opts.body().is_empty());
        assert_eq!(opts.headers().get(X_REQUEST_ID).unwrap(), "opts-1");
        assert!(opts.headers().get("server-timing").is_some());
        assert!(opts.headers().get(hyper::header::ACCESS_CONTROL_EXPOSE_HEADERS).is_some());

        // Unsupported methods on known routes return 405 Method Not Allowed with Allow header.
        for (method, uri, expected_allow) in [
            (Method::PUT, "/healthz", "GET, HEAD"),
            (Method::DELETE, "/openapi.json", "GET, HEAD"),
            (Method::PATCH, "/conformance", "GET, HEAD"),
            (Method::GET, "/mosaicjson/validate", "POST"),
        ] {
            let resp = handle_bytes_request(
                Arc::clone(&engine),
                Request::builder()
                    .method(method.clone())
                    .uri(uri)
                    .body(Bytes::new())
                    .unwrap(),
            )
            .await;
            assert_eq!(resp.status(), StatusCode::METHOD_NOT_ALLOWED, "{method} {uri}");
            assert_eq!(
                resp.headers().get(hyper::header::ALLOW).unwrap().to_str().unwrap(),
                expected_allow,
                "Allow header mismatch for {method} {uri}"
            );
            assert!(resp.headers().get(CACHE_CONTROL).is_none());
            assert!(resp.headers().get(X_REQUEST_ID).is_some());
        }

        // Unknown path returns 404 for GET and HEAD; HEAD has empty body and matching Content-Length.
        let get_404 = handle_bytes_request(
            Arc::clone(&engine),
            Request::builder()
                .method(Method::GET)
                .uri("/definitely/not/a/route")
                .body(Bytes::new())
                .unwrap(),
        )
        .await;
        assert_eq!(get_404.status(), StatusCode::NOT_FOUND);
        assert!(get_404.headers().get(CACHE_CONTROL).is_none());
        assert!(!get_404.body().is_empty());

        let head_404 = handle_bytes_request(
            Arc::clone(&engine),
            Request::builder()
                .method(Method::HEAD)
                .uri("/definitely/not/a/route")
                .body(Bytes::new())
                .unwrap(),
        )
        .await;
        assert_eq!(head_404.status(), StatusCode::NOT_FOUND);
        assert!(head_404.body().is_empty());
        assert_eq!(
            head_404.headers().get(CONTENT_LENGTH).unwrap().to_str().unwrap(),
            get_404.body().len().to_string()
        );
    }

    #[tokio::test]
    async fn handle_request_post_strips_cache_control_and_etag() {
        let engine = Arc::new(TileEngine::new(1024 * 1024));

        let clear = handle_bytes_request(
            Arc::clone(&engine),
            Request::builder()
                .method(Method::POST)
                .uri("/admin/clear-cache")
                .header(X_REQUEST_ID, "post-clear")
                .body(Bytes::new())
                .unwrap(),
        )
        .await;
        assert_eq!(clear.status(), StatusCode::OK);
        assert_eq!(clear.headers().get(X_REQUEST_ID).unwrap(), "post-clear");
        assert!(clear.headers().get(CACHE_CONTROL).is_none());
        assert!(clear.headers().get(ETAG).is_none());

        let valid_mosaic = serde_json::json!({
            "mosaicjson": "0.0.3",
            "version": "1.0.0",
            "minzoom": 0,
            "maxzoom": 4,
            "quadkey_zoom": 0,
            "bounds": [-180.0, -85.0, 180.0, 85.0],
            "tiles": { "0": ["https://example.com/a.tif"] }
        });
        let validate = handle_bytes_request(
            Arc::clone(&engine),
            Request::builder()
                .method(Method::POST)
                .uri("/mosaicjson/validate")
                .header(CONTENT_TYPE, "application/json")
                .body(Bytes::from(valid_mosaic.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(validate.status(), StatusCode::OK);
        assert!(validate.headers().get(CACHE_CONTROL).is_none());
        assert!(validate.headers().get(ETAG).is_none());
    }

    #[tokio::test]
    async fn handle_request_colormap_negotiation_and_etag_304_semantics() {
        let engine = Arc::new(TileEngine::new(1024 * 1024));

        // 1. Default JSON response on /colorMaps/viridis carries Vary: Accept.
        let json_resp = handle_bytes_request(
            Arc::clone(&engine),
            Request::builder()
                .method(Method::GET)
                .uri("/colorMaps/viridis")
                .body(Bytes::new())
                .unwrap(),
        )
        .await;
        assert_eq!(json_resp.status(), StatusCode::OK);
        assert!(json_resp.headers().get(CONTENT_TYPE).unwrap().to_str().unwrap().starts_with("application/json"));
        assert!(
            json_resp
                .headers()
                .get(VARY)
                .unwrap()
                .to_str()
                .unwrap()
                .to_ascii_lowercase()
                .contains("accept")
        );

        // 2. Accept: image/png on /colorMaps/{id} prefers image over HTML wrapper, skips compression, and sets ETag.
        let png_resp = handle_bytes_request(
            Arc::clone(&engine),
            Request::builder()
                .method(Method::GET)
                .uri("/colorMaps/viridis")
                .header(hyper::header::ACCEPT, "image/png")
                .header(ACCEPT_ENCODING, "gzip")
                .body(Bytes::new())
                .unwrap(),
        )
        .await;
        assert_eq!(png_resp.status(), StatusCode::OK);
        assert_eq!(png_resp.headers().get(CONTENT_TYPE).unwrap(), "image/png");
        assert!(png_resp.headers().get(CONTENT_ENCODING).is_none());
        assert!(png_resp.body().starts_with(b"\x89PNG\r\n\x1a\n"));
        assert_eq!(
            png_resp
                .headers()
                .get(hyper::header::ACCESS_CONTROL_EXPOSE_HEADERS)
                .and_then(|v| v.to_str().ok()),
            Some("X-Request-Id, ETag")
        );
        let etag = png_resp.headers().get(ETAG).expect("binary colormap PNG should have ETag").to_str().unwrap().to_string();

        // 3. Re-requesting with matching If-None-Match yields 304 without body; HEAD 304 omits Content-Length.
        let not_mod = handle_bytes_request(
            Arc::clone(&engine),
            Request::builder()
                .method(Method::GET)
                .uri("/colorMaps/viridis")
                .header(hyper::header::ACCEPT, "image/png")
                .header(IF_NONE_MATCH, &etag)
                .body(Bytes::new())
                .unwrap(),
        )
        .await;
        assert_eq!(not_mod.status(), StatusCode::NOT_MODIFIED);
        assert!(not_mod.body().is_empty());
        assert_eq!(
            not_mod
                .headers()
                .get(hyper::header::ACCESS_CONTROL_EXPOSE_HEADERS)
                .and_then(|v| v.to_str().ok()),
            Some("X-Request-Id, ETag")
        );

        let head_not_mod = handle_bytes_request(
            Arc::clone(&engine),
            Request::builder()
                .method(Method::HEAD)
                .uri("/colorMaps/viridis")
                .header(hyper::header::ACCEPT, "image/png")
                .header(IF_NONE_MATCH, &etag)
                .body(Bytes::new())
                .unwrap(),
        )
        .await;
        assert_eq!(head_not_mod.status(), StatusCode::NOT_MODIFIED);
        assert!(head_not_mod.body().is_empty());
        assert!(head_not_mod.headers().get(CONTENT_LENGTH).is_none());

        // 4. Explicit ?f=html overrides Accept: image/png and strips If-None-Match so HTML is rendered fresh.
        let html_resp = handle_bytes_request(
            Arc::clone(&engine),
            Request::builder()
                .method(Method::GET)
                .uri("/colorMaps/viridis?f=html")
                .header(hyper::header::ACCEPT, "image/png")
                .header(IF_NONE_MATCH, &etag)
                .body(Bytes::new())
                .unwrap(),
        )
        .await;
        assert_eq!(html_resp.status(), StatusCode::OK);
        assert!(html_resp.headers().get(CONTENT_TYPE).unwrap().to_str().unwrap().starts_with("text/html"));
        assert!(html_resp.headers().get(ETAG).is_none());
        assert!(html_resp.headers().get("content-security-policy").is_some());
    }

    #[tokio::test]
    async fn handle_request_control_plane_routes_omit_default_cache_control_and_normalize_trailing_slash() {
        let engine = Arc::new(TileEngine::new(1024 * 1024));

        for path in ["/healthz", "/metrics", "/stats"] {
            let resp = handle_bytes_request(
                Arc::clone(&engine),
                Request::builder().method(Method::GET).uri(path).body(Bytes::new()).unwrap(),
            )
            .await;
            assert_eq!(resp.status(), StatusCode::OK, "expected 200 for {path}");
            assert!(
                resp.headers().get(CACHE_CONTROL).is_none(),
                "control-plane route {path} should not receive default Cache-Control"
            );
        }

        // Trailing slash on /conformance/ matches /conformance.
        let no_slash = handle_bytes_request(
            Arc::clone(&engine),
            Request::builder().method(Method::GET).uri("/conformance").body(Bytes::new()).unwrap(),
        )
        .await;
        let with_slash = handle_bytes_request(
            Arc::clone(&engine),
            Request::builder().method(Method::GET).uri("/conformance/").body(Bytes::new()).unwrap(),
        )
        .await;
        assert_eq!(no_slash.status(), StatusCode::OK);
        assert_eq!(with_slash.status(), StatusCode::OK);
        assert_eq!(no_slash.body(), with_slash.body());
    }
}
