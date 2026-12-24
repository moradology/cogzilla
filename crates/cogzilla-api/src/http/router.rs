use super::finalize::{self, append_vary_accept_encoding};
use crate::engine::TileEngine;
use crate::http::dispatch::handle_request_inner;
use crate::http::html;
use crate::http::request_helpers::plain_resp;
use crate::http::responses::cache_control_header;
use crate::http::{Resp, RespBody};
use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::header::{CACHE_CONTROL, CONTENT_TYPE, ETAG, HeaderName, HeaderValue, IF_NONE_MATCH};
use hyper::{Method, Request, Response, StatusCode};
use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::Ordering;
pub async fn handle_bytes_request(engine: Arc<TileEngine>, req: Request<Bytes>) -> Response<Bytes> {
    let (parts, body) = req.into_parts();
    let fut: std::pin::Pin<Box<dyn std::future::Future<Output = Result<Resp, Infallible>> + Send>> =
        Box::pin(handle_request(
            engine,
            Request::from_parts(parts, Full::new(body)),
        ));
    let Ok(resp) = fut.await;
    collect_response(resp).await
}

async fn collect_response(resp: Resp) -> Response<Bytes> {
    let (rparts, rbody) = resp.into_parts();
    match rbody.collect().await {
        Ok(body) => Response::from_parts(rparts, body.to_bytes()),
        Err(err) => {
            tracing::warn!(%err, "response stream failed");
            let mut response = Response::new(Bytes::from_static(b"response stream failed"));
            *response.status_mut() = StatusCode::INTERNAL_SERVER_ERROR;
            if let Some(id) = rparts.headers.get(&X_REQUEST_ID) {
                response.headers_mut().insert(X_REQUEST_ID, id.clone());
            }
            response
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PreferredEncoding {
    None,
    Gzip,
    Brotli,
    /// Client forbade every supported coding including `identity` (RFC 9110 §12.5.3 -> 406).
    NotAcceptable,
}

#[cfg(test)]
pub(super) fn negotiate_encoding<'a>(vals: impl IntoIterator<Item = &'a str>) -> PreferredEncoding {
    negotiate_encoding_with_identity(vals).0
}

/// Like [`negotiate_encoding`], also returning whether the unencoded (`identity`) representation
/// stays acceptable (`false` for `identity;q=0`, or `*;q=0` without an explicit `identity` entry).
pub(super) fn negotiate_encoding_with_identity<'a>(
    vals: impl IntoIterator<Item = &'a str>,
) -> (PreferredEncoding, bool) {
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
                if let Some(qv) = param
                    .trim()
                    .strip_prefix("q=")
                    .or_else(|| param.trim().strip_prefix("Q="))
                {
                    match qv.trim().parse::<f32>() {
                        Ok(q) if q.is_finite() && (0.0..=1.0).contains(&q) => q_val = q,
                        _ => {
                            valid = false;
                            break;
                        }
                    }
                }
            }
            if valid {
                upd(slot, q_val);
            }
        }
    }
    let eff_br = br_q.or(star_q).unwrap_or(0.0);
    let eff_gzip = gzip_q.or(star_q).unwrap_or(0.0);
    let eff_identity = identity_q.or(star_q).unwrap_or(1.0);
    let best = eff_br.max(eff_gzip);
    let enc = if best <= 0.0 {
        if eff_identity <= 0.0 {
            PreferredEncoding::NotAcceptable
        } else {
            PreferredEncoding::None
        }
    } else if identity_q.is_some_and(|iq| iq > best) {
        PreferredEncoding::None
    } else if eff_br > eff_gzip || (eff_br == eff_gzip && br_q.is_some()) {
        PreferredEncoding::Brotli
    } else {
        PreferredEncoding::Gzip
    };
    (enc, eff_identity > 0.0)
}

/// Finalizes a compressible 200 response that leaves without `Content-Encoding`: always adds
/// `Vary: Accept-Encoding` unless `skip_vary` (representation never varies), and returns `false`
/// when the client forbade `identity` so the caller must answer `406 Not Acceptable` instead.
fn finish_unencoded(
    headers: &mut hyper::HeaderMap,
    identity_allowed: bool,
    skip_vary: bool,
) -> bool {
    if !skip_vary {
        append_vary_accept_encoding(headers);
    }
    identity_allowed
}

fn not_acceptable_encoding_resp(previous: &hyper::HeaderMap) -> Resp {
    let mut r = crate::http::responses::json_error_resp(
        StatusCode::NOT_ACCEPTABLE,
        "no acceptable content-encoding (supported: br, gzip, identity)",
    );
    for value in previous.get_all(hyper::header::VARY) {
        r.headers_mut().append(hyper::header::VARY, value.clone());
    }
    append_vary_accept_encoding(r.headers_mut());
    r
}

const COMPRESSIBLE_TYPES: &[&str] = &[
    "application/json",
    "application/geo+json",
    "application/vnd.mapbox-vector-tile",
    "application/xml",
    "application/vnd.oai.openapi+json",
    crate::api::representation::NPY.media_type,
    crate::api::representation::NPY_ALIAS,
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

fn large_compress_sem() -> &'static Arc<tokio::sync::Semaphore> {
    static SEM: std::sync::OnceLock<Arc<tokio::sync::Semaphore>> = std::sync::OnceLock::new();
    SEM.get_or_init(|| {
        let permits = crate::config::Config::global().max_bulk_compress;
        Arc::new(tokio::sync::Semaphore::new(permits))
    })
}

fn compress_body_sync(raw: &[u8], enc: PreferredEncoding) -> Option<(Vec<u8>, &'static str)> {
    match enc {
        PreferredEncoding::Brotli => cogzilla_tiler::compress_brotli(raw).ok().map(|b| (b, "br")),
        PreferredEncoding::Gzip => cogzilla_tiler::compress_gzip(raw).ok().map(|b| (b, "gzip")),
        PreferredEncoding::None | PreferredEncoding::NotAcceptable => None,
    }
}

/// Compress `raw`, holding `permit` meanwhile and handing it back so the caller can settle it once
/// the response is known.
async fn compress_body(
    store: &cogzilla_tiler::CogStore,
    raw: Bytes,
    enc: PreferredEncoding,
    permit: Option<crate::aimd::OwnedAimdPermit>,
    lease: Option<cogzilla_tiler::WorkingMemoryLease>,
    large_comp_permit: Option<tokio::sync::OwnedSemaphorePermit>,
) -> (
    Option<(Bytes, &'static str)>,
    Option<crate::aimd::OwnedAimdPermit>,
) {
    let on_blocking_pool = raw.len() >= BLOCKING_COMPRESS_THRESHOLD;
    let compress = move || {
        let _large_comp_permit = large_comp_permit;
        compress_body_sync(&raw, enc).map(|(buf, name)| {
            let b = match lease {
                Some(l) => cogzilla_tiler::attach_lease_to_bytes(Bytes::from(buf), l),
                None => Bytes::from(buf),
            };
            (b, name)
        })
    };
    if on_blocking_pool {
        // Gate large-body compression through `heavy_cpu_sem` (moving the owned AIMD permit,
        // bulk-compression slot, and working-memory lease into `spawn_blocking`) so cancelled
        // HTTP requests cannot release permits or memory credit while compression is still running.
        let probe = cogzilla_tiler::cancellation::current_probe();
        store
            .run_heavy_cpu(move || {
                let compressed = probe
                    .check()
                    .ok()
                    .and_then(|()| compress())
                    .filter(|_| probe.check().is_ok());
                (compressed, permit)
            })
            .await
            .unwrap_or_default()
    } else {
        (compress(), permit)
    }
}

pub(in crate::http) fn is_compressible_content_type(ct: &str) -> bool {
    let media = ct.split(';').next().unwrap_or("").trim();
    media.starts_with("text/")
        || COMPRESSIBLE_TYPES
            .iter()
            .any(|t| media.eq_ignore_ascii_case(t))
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
        (nanos ^ (nanos >> 32) ^ ((std::process::id() as u64).wrapping_mul(0x9E37_79B9))) as u32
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
    HeaderValue::from_bytes(&buf)
        .unwrap_or_else(|_| HeaderValue::from_static("00000000-000000000000"))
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

/// RFC 3986 §6.2.2.2: a `%XX` escape of an unreserved character (ALPHA, DIGIT, `-._~`) is
/// equivalent to the character itself. Only those are decoded, so `%2F` never splits a segment,
/// `+` stays literal, and handlers that decode a segment (`%20`, `%2C`, UTF-8) still do it once.
/// Borrows when there is nothing to decode.
fn decode_unreserved(path: &str) -> std::borrow::Cow<'_, str> {
    let bytes = path.as_bytes();
    let hex = |i: usize| bytes.get(i).and_then(|&b| (b as char).to_digit(16));
    let mut out = String::new();
    let mut copied = 0;
    for (i, _) in path.match_indices('%') {
        let (Some(hi), Some(lo)) = (hex(i + 1), hex(i + 2)) else {
            continue;
        };
        let c = char::from((hi * 16 + lo) as u8);
        // After a malformed `%` or `%X`, decoding would assemble a new escape.
        let joins_malformed =
            bytes[..i].ends_with(b"%") || (i >= 2 && bytes[i - 2] == b'%' && hex(i - 1).is_some());
        if joins_malformed || !(c.is_ascii_alphanumeric() || matches!(c, '-' | '.' | '_' | '~')) {
            continue;
        }
        out.push_str(&path[copied..i]);
        out.push(c);
        copied = i + 3;
    }
    if copied == 0 {
        return std::borrow::Cow::Borrowed(path);
    }
    out.push_str(&path[copied..]);
    std::borrow::Cow::Owned(out)
}

/// `uri` with its path normalized by [`decode_unreserved`], or `None` when already normal.
fn normalized_uri(uri: &hyper::Uri) -> Option<hyper::Uri> {
    let std::borrow::Cow::Owned(mut path_and_query) = decode_unreserved(uri.path()) else {
        return None;
    };
    if let Some(query) = uri.query() {
        path_and_query.push('?');
        path_and_query.push_str(query);
    }
    let mut parts = uri.clone().into_parts();
    parts.path_and_query = Some(path_and_query.parse().ok()?);
    hyper::Uri::from_parts(parts).ok()
}

pub async fn handle_request<B>(engine: Arc<TileEngine>, req: Request<B>) -> Result<Resp, Infallible>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let (result, guard) =
        cogzilla_tiler::cancellation::request(handle_admitted_request(engine, req)).await;
    let mut resp = result?;
    let failed = resp.status().is_client_error() || resp.status().is_server_error();
    match resp.body_mut() {
        RespBody::Stream(body) => body.cancel = Some(guard),
        RespBody::Full(_) if failed => drop(guard),
        RespBody::Full(_) => guard.disarm(),
    }
    Ok(resp)
}

async fn handle_admitted_request<B>(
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
    // Once, before anything reads the path: admission, routing, cache keys and links agree.
    if let Some(uri) = normalized_uri(req.uri()) {
        *req.uri_mut() = uri;
    }
    let req_uri = req.uri().clone();
    let (is_head, is_post) = (req_method == Method::HEAD, req_method == Method::POST);
    let is_get_or_head = matches!(req_method, Method::GET | Method::HEAD);
    let is_health_or_metrics = matches!(
        req_uri.path(),
        "/healthz" | "/readyz" | "/metrics" | "/stats"
    );
    let is_control_plane = is_health_or_metrics
        || matches!(
            req_uri.path(),
            "/admin/clear-cache" | "/searches" | "/searches/list"
        );
    let workload_class = crate::aimd::WorkloadClass::classify_path(req_uri.path());
    let mut aimd_permit = if is_control_plane || req_method == Method::OPTIONS {
        None
    } else {
        engine.sync_aimd_gpu_profile();
        match engine.aimd.try_acquire_class_unsettled(workload_class) {
            Some(permit) => Some(permit),
            None => {
                let body = if is_head {
                    Bytes::new()
                } else {
                    Bytes::from_static(br#"{"detail":"server overloaded; retry shortly"}"#)
                };
                let mut resp = plain_resp(StatusCode::TOO_MANY_REQUESTS, body, "application/json");
                resp.headers_mut()
                    .insert(hyper::header::RETRY_AFTER, HeaderValue::from_static("1"));
                if let Ok(hv) = HeaderValue::from_str(
                    &engine.aimd.current_limit_for(workload_class).to_string(),
                ) {
                    resp.headers_mut()
                        .insert(HeaderName::from_static("x-cogzilla-aimd-limit"), hv);
                }
                resp.headers_mut().insert(
                    HeaderName::from_static("x-cogzilla-aimd-class"),
                    HeaderValue::from_static(workload_class.as_str()),
                );
                log_request(
                    &req_id,
                    &req_method,
                    req_uri.path(),
                    StatusCode::TOO_MANY_REQUESTS,
                    t0.elapsed().as_secs_f64() * 1000.0,
                );
                resp.headers_mut().insert(X_REQUEST_ID, req_id);
                resp.headers_mut().insert(
                    hyper::header::ACCESS_CONTROL_EXPOSE_HEADERS,
                    HeaderValue::from_static(
                        "X-Request-Id, X-Cogzilla-Aimd-Limit, X-Cogzilla-Aimd-Class, Retry-After",
                    ),
                );
                finalize::headers_with_diagnostics(
                    &mut resp,
                    t0.elapsed().as_secs_f64() * 1000.0,
                    is_post,
                    engine.diagnostics_headers(),
                    None,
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
    let (preferred_enc, identity_allowed) = negotiate_encoding_with_identity(
        req.headers()
            .get_all(hyper::header::ACCEPT_ENCODING)
            .iter()
            .filter_map(|v| v.to_str().ok()),
    );
    engine.sync_tile_cache_epoch();
    let offers_page =
        !engine.disable_html_ui() && is_get_or_head && html::offers_html(req.uri().path());
    let as_page = if offers_page {
        let accept = super::accept::joined_accept(req.headers());
        let accept_hdr = accept.as_deref();
        let raw_q = req.uri().query().unwrap_or("");
        let colormap_prefers_image = {
            let mut parts = req
                .uri()
                .path()
                .trim_matches('/')
                .split('/')
                .filter(|s| !s.is_empty());
            matches!(
                (parts.next(), parts.next(), parts.next()),
                (Some("colorMaps"), Some(_), None)
            ) && html::explicit_format(raw_q).is_none()
                && accept_hdr
                    .and_then(html::negotiate_colormap_accept)
                    .is_some()
        };
        (!colormap_prefers_image && html::wants_html(raw_q, accept_hdr))
            .then(|| (req.uri().path().to_string(), raw_q.to_string()))
    } else {
        None
    };
    if as_page.is_some() {
        req.headers_mut().remove(IF_NONE_MATCH);
    }
    let retry_trusted_prefix = (is_get_or_head && !is_control_plane)
        .then(|| req.extensions().get::<super::TrustedPathPrefix>().cloned())
        .flatten();
    let retry_headers = (is_get_or_head && !is_control_plane).then(|| {
        let hdrs = req.headers();
        std::array::from_fn::<Vec<HeaderValue>, 6, _>(|i| {
            hdrs.get_all(&RETRY_HEADER_NAMES[i])
                .iter()
                .cloned()
                .collect()
        })
    });
    let mut resp = {
        let mut r = match upstream_wait.clone() {
            Some(t) => {
                Box::pin(cogzilla_tiler::scope_upstream_wait(
                    t,
                    handle_request_inner(&engine, req, is_head),
                ))
                .await?
            }
            None => Box::pin(handle_request_inner(&engine, req, is_head)).await?,
        };
        if r.extensions_mut()
            .remove::<super::responses::RetryOnSourceChanged>()
            .is_some()
            && let Some(saved_headers) = retry_headers
        {
            engine.sync_tile_cache_epoch();
            let mut retry_req = Request::new(Full::new(Bytes::new()));
            *retry_req.method_mut() = req_method.clone();
            *retry_req.uri_mut() = req_uri.clone();
            for (name, vals) in RETRY_HEADER_NAMES.into_iter().zip(saved_headers) {
                for v in vals {
                    retry_req.headers_mut().append(&name, v);
                }
            }
            if let Some(prefix) = retry_trusted_prefix {
                retry_req.extensions_mut().insert(prefix);
            }
            r = match upstream_wait {
                Some(t) => {
                    Box::pin(cogzilla_tiler::scope_upstream_wait(
                        t,
                        handle_request_inner(&engine, retry_req, is_head),
                    ))
                    .await?
                }
                None => Box::pin(handle_request_inner(&engine, retry_req, is_head)).await?,
            };
            r.extensions_mut()
                .remove::<super::responses::RetryOnSourceChanged>();
        }
        r
    };
    let req_diag = resp
        .extensions_mut()
        .remove::<finalize::RequestDiagnostics>();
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
        let RespBody::Full(body) = body else {
            unreachable!("checked full body")
        };
        let Ok(collected) = body.collect().await;
        let raw = collected.to_bytes();
        resp = match serde_json::from_slice::<serde_json::Value>(&raw) {
            Ok(doc) => {
                parts.headers.insert(
                    CONTENT_TYPE,
                    HeaderValue::from_static("text/html; charset=utf-8"),
                );
                parts.headers.remove(hyper::header::CONTENT_LENGTH);
                parts.headers.remove(ETAG);
                html::apply_security_headers(&mut parts.headers, html::OGC_PAGE_CSP);
                Response::from_parts(
                    parts,
                    RespBody::Full(Full::new(Bytes::from(html::page(&path, &query, &doc)))),
                )
            }
            Err(_) => Response::from_parts(parts, RespBody::Full(Full::new(raw))),
        };
    }
    if offers_page && (resp.status().is_success() || resp.status() == StatusCode::NOT_MODIFIED) {
        finalize::append_vary_accept(resp.headers_mut());
    }
    let ct_str = resp
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok());
    if resp.status() == StatusCode::OK && ct_str.is_some_and(is_compressible_content_type) {
        let is_tiff = ct_str.is_some_and(|ct| {
            ct.split(';')
                .next()
                .unwrap_or("")
                .trim()
                .eq_ignore_ascii_case("image/tiff")
        });
        let is_text_like = ct_str.is_some_and(|ct| {
            let media = ct.split(';').next().unwrap_or("").trim();
            media.starts_with("text/")
                || media.eq_ignore_ascii_case("application/json")
                || media.eq_ignore_ascii_case("application/geo+json")
                || media.eq_ignore_ascii_case("application/xml")
                || media.eq_ignore_ascii_case("image/svg+xml")
        });
        if matches!(
            preferred_enc,
            PreferredEncoding::Brotli | PreferredEncoding::Gzip
        ) && resp.body().is_full()
            && !resp.headers().contains_key(hyper::header::CONTENT_ENCODING)
        {
            let (mut parts, body) = resp.into_parts();
            let RespBody::Full(body) = body else {
                unreachable!("checked full body")
            };
            let Ok(collected) = body.collect().await;
            let raw = collected.to_bytes();
            let already_compressed_tiff =
                is_tiff && cogzilla_tiler::geotiff::is_geotiff_compressed(&raw);
            let within_comp_cap = is_text_like
                || crate::config::Config::global().within_binary_compression_cap(raw.len());
            let (compressed, compress_permit) = if !already_compressed_tiff
                && (raw.len() >= 500 || !identity_allowed)
                && within_comp_cap
            {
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
                    let lease = engine
                        .tiler
                        .working_mem
                        .try_acquire_optional(raw.len() as u64);
                    if lease.is_none() {
                        let reason = if (raw.len() as u64) > engine.tiler.working_mem.limit_bytes()
                        {
                            crate::engine::OptionalDenialReason::TooLarge
                        } else {
                            crate::engine::OptionalDenialReason::Busy
                        };
                        engine.http_telemetry.record_compression_denial(reason);
                    }
                    lease
                } else {
                    Some(cogzilla_tiler::WorkingMemoryLease::inert())
                };
                if let Some(lease) = comp_lease {
                    // Keep the concurrency slot held through compression, but report only the
                    // local work done before it (#1691, #3479).
                    let owned_permit = aimd_permit.take().map(|mut p| {
                        p.freeze_local_work();
                        p.record_rtt();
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
                    (None, None)
                }
            } else {
                (None, None)
            };
            if let Some((enc_bytes, enc_name)) =
                compressed.filter(|(b, _)| !identity_allowed || b.len() < raw.len())
            {
                append_vary_accept_encoding(&mut parts.headers);
                parts.headers.insert(
                    hyper::header::CONTENT_ENCODING,
                    HeaderValue::from_static(enc_name),
                );
                if let Ok(hv) = HeaderValue::from_str(&enc_bytes.len().to_string()) {
                    parts.headers.insert(hyper::header::CONTENT_LENGTH, hv);
                }
                resp = Response::from_parts(parts, RespBody::Full(Full::new(enc_bytes)));
            } else if finish_unencoded(
                &mut parts.headers,
                identity_allowed,
                already_compressed_tiff,
            ) {
                resp = Response::from_parts(parts, RespBody::Full(Full::new(raw)));
            } else {
                resp = not_acceptable_encoding_resp(&parts.headers);
            }
            // A 406 drops the permit unfinished: errors give no latency sample.
            if resp.status() == StatusCode::OK
                && let Some(permit) = compress_permit
            {
                permit.finish_stream();
            }
        } else {
            let already_encoded = resp.headers().contains_key(hyper::header::CONTENT_ENCODING);
            if !finish_unencoded(
                resp.headers_mut(),
                identity_allowed || already_encoded,
                false,
            ) {
                resp = not_acceptable_encoding_resp(resp.headers());
            }
        }
    } else if !identity_allowed
        && resp.status().is_success()
        && !matches!(
            resp.status(),
            StatusCode::NO_CONTENT | StatusCode::RESET_CONTENT
        )
        && req_method != Method::OPTIONS
        && !resp.headers().contains_key(hyper::header::CONTENT_ENCODING)
    {
        resp = not_acceptable_encoding_resp(resp.headers());
    }

    let stream_ignores_rtt = matches!(resp.body(), RespBody::Stream(sb) if sb.ignore_rtt);
    if let Some(permit) = aimd_permit.as_mut()
        && !stream_ignores_rtt
        && !(resp.status().is_client_error()
            || resp.status().is_server_error()
            || matches!(
                resp.status(),
                StatusCode::NOT_MODIFIED | StatusCode::NO_CONTENT
            ))
    {
        permit.record_rtt();
    }
    if !is_head
        && let RespBody::Stream(sb) = resp.body_mut()
        && let Some(mut permit) = aimd_permit.take()
    {
        if sb.ignore_rtt {
            permit.ignore_rtt();
        }
        sb.attach_permit(permit.into_owned(Arc::clone(&engine)));
    }
    if is_post {
        if resp
            .headers()
            .get(CACHE_CONTROL)
            .and_then(|v| v.to_str().ok())
            != Some("no-store")
        {
            resp.headers_mut().remove(CACHE_CONTROL);
        }
        resp.headers_mut().remove(ETAG);
    } else if is_get_or_head
        && resp.status() == StatusCode::OK
        && !is_health_or_metrics
        && !resp.headers().contains_key(CACHE_CONTROL)
    {
        resp.headers_mut()
            .insert(CACHE_CONTROL, cache_control_header().clone());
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

    let dur_ms = t0.elapsed().as_secs_f64() * 1000.0;
    log_request(&req_id, &req_method, req_uri.path(), resp.status(), dur_ms);
    resp.headers_mut().insert(X_REQUEST_ID, req_id);
    finalize::headers_with_diagnostics(
        &mut resp,
        dur_ms,
        is_post,
        engine.diagnostics_headers(),
        req_diag,
    );
    if is_head {
        let (mut parts, body) = resp.into_parts();
        if !matches!(
            parts.status,
            StatusCode::NOT_MODIFIED | StatusCode::NO_CONTENT
        ) && !parts.headers.contains_key(hyper::header::CONTENT_LENGTH)
            && let Some(len) = hyper::body::Body::size_hint(&body).exact()
            && let Ok(hv) = HeaderValue::from_str(&len.to_string())
        {
            parts.headers.insert(hyper::header::CONTENT_LENGTH, hv);
        }
        resp = Response::from_parts(parts, RespBody::empty());
    }
    if resp.status() == StatusCode::NOT_MODIFIED {
        engine
            .stats
            .http_304_not_modified
            .fetch_add(1, Ordering::Relaxed);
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
mod tests;
