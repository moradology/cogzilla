//! Response headers common to all route families, after representation selection.
use super::{Resp, RespBody};
use hyper::{
    Response, StatusCode,
    header::{self, ETAG, HeaderValue},
};

/// Ensure `Vary` includes every token in `tokens` without duplicating existing tokens
/// (matched case-insensitively) or clobbering other `Vary` entries.
pub(super) fn append_vary_tokens(headers: &mut hyper::HeaderMap, tokens: &[&str]) {
    let mut parts: Vec<&str> = Vec::new();
    for token in headers
        .get_all(header::VARY)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .chain(tokens.iter().copied())
        .flat_map(|s| s.split(','))
        .map(str::trim)
        .filter(|t| !t.is_empty())
    {
        if token == "*" {
            parts = vec!["*"];
            break;
        }
        if !parts.iter().any(|p| p.eq_ignore_ascii_case(token)) {
            parts.push(token);
        }
    }
    if !parts.is_empty()
        && let Ok(hv) = HeaderValue::from_str(&parts.join(", "))
    {
        headers.insert(header::VARY, hv);
    }
}

/// Ensure `Vary` includes `Accept` without duplicating it or clobbering existing tokens.
pub(super) fn append_vary_accept(headers: &mut hyper::HeaderMap) {
    append_vary_tokens(headers, &["Accept"]);
}

pub(super) fn append_vary_accept_encoding(headers: &mut hyper::HeaderMap) {
    append_vary_tokens(headers, &["Accept-Encoding"]);
}

pub(super) fn preflight_response() -> Resp {
    let mut resp = Response::new(RespBody::empty());
    *resp.status_mut() = StatusCode::NO_CONTENT;
    let headers = resp.headers_mut();
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_METHODS,
        HeaderValue::from_static("GET, POST, DELETE, HEAD, OPTIONS"),
    );
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_HEADERS,
        HeaderValue::from_static(
            "Accept, Content-Type, If-None-Match, Authorization, X-Admin-Token, X-Request-Id",
        ),
    );
    headers.insert(
        header::ACCESS_CONTROL_MAX_AGE,
        HeaderValue::from_static("86400"),
    );
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_ORIGIN,
        HeaderValue::from_static("*"),
    );
    resp
}

/// Private typed response extension carrying request-local cache disposition and leader-only
/// execution receipt for opt-in HTTP diagnostics (`COGZILLA_DIAGNOSTICS_HEADERS=1`).
/// Extracted before any `406 Not Acceptable` replacement and never forwarded on the wire unless
/// diagnostics are explicitly enabled.
#[derive(Clone, Copy, Debug, Default)]
pub(in crate::http) struct RequestDiagnostics {
    pub(in crate::http) cache: Option<crate::tile_cache::TileCacheDisposition>,
    pub(in crate::http) leader_receipt: Option<cogzilla_tiler::ExecutionReceipt>,
}

/// Merge `tokens` into `Access-Control-Expose-Headers` case-insensitively without dropping
/// existing exposed headers.
pub(super) fn merge_expose_headers(headers: &mut hyper::HeaderMap, tokens: &[&str]) {
    let mut existing: Vec<String> = headers
        .get_all(header::ACCESS_CONTROL_EXPOSE_HEADERS)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|s| s.split(','))
        .map(|t| t.trim().to_string())
        .filter(|t| !t.is_empty())
        .collect();
    for &tok in tokens {
        if !existing.iter().any(|e| e.eq_ignore_ascii_case(tok)) {
            existing.push(tok.to_string());
        }
    }
    if let Ok(hv) = HeaderValue::from_str(&existing.join(", ")) {
        headers.insert(header::ACCESS_CONTROL_EXPOSE_HEADERS, hv);
    }
}

/// Apply standard response headers (`Server-Timing`, `Timing-Allow-Origin`, `Vary`, CORS exposure)
/// and, when `diag_enabled` is `true`, opt-in bounded diagnostics (`flight;dur=...`,
/// `X-Cogzilla-Cache`, and leader-only `X-Cogzilla-Render` / `X-Cogzilla-GPU`).
pub(super) fn headers_with_diagnostics(
    resp: &mut Resp,
    dur_ms: f64,
    is_post: bool,
    diag_enabled: bool,
    diag: Option<RequestDiagnostics>,
) {
    if resp.status() == StatusCode::NO_CONTENT {
        resp.headers_mut().remove(header::CONTENT_TYPE);
    }
    let headers = resp.headers_mut();
    if headers.get_all(header::VARY).iter().nth(1).is_some() {
        append_vary_tokens(headers, &[]);
    }
    let mut extra_expose: Vec<&'static str> = Vec::new();
    {
        use std::io::Write;
        let mut st_buf = [0u8; 96];
        let mut cur = std::io::Cursor::new(&mut st_buf[..]);
        let mut ok = write!(&mut cur, "total;dur={dur_ms:.2}").is_ok();
        if ok
            && diag_enabled
            && let Some(d) = diag
            && let Some(cache) = d.cache
            && !cache.flight_wait.is_zero()
        {
            let flight_ms = cache.flight_wait.as_secs_f64() * 1000.0;
            ok = write!(&mut cur, ", flight;dur={flight_ms:.2}").is_ok();
        }
        if ok {
            let n = cur.position() as usize;
            if let Ok(hv) = HeaderValue::from_bytes(&st_buf[..n]) {
                headers.insert("server-timing", hv);
                headers.insert("timing-allow-origin", HeaderValue::from_static("*"));
            }
        }
    }
    if diag_enabled
        && let Some(d) = diag
        && let Some(cache) = d.cache
    {
        headers.insert(
            "x-cogzilla-cache",
            HeaderValue::from_static(cache.claim.as_str()),
        );
        extra_expose.push("X-Cogzilla-Cache");
        // Request-local diagnostics must not be stored and replayed by downstream shared caches.
        headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
        // Leader-only execution diagnostics: never fabricate render/GPU headers on followers or hits.
        if matches!(
            cache.claim,
            crate::tile_cache::CacheClaim::Lead | crate::tile_cache::CacheClaim::Bypass
        ) && let Some(receipt) = d.leader_receipt
        {
            headers.insert(
                "x-cogzilla-render",
                HeaderValue::from_static(receipt.path.as_str()),
            );
            headers.insert(
                "x-cogzilla-gpu",
                HeaderValue::from_static(receipt.gpu.as_str()),
            );
            extra_expose.push("X-Cogzilla-Render");
            extra_expose.push("X-Cogzilla-GPU");
        }
    }
    if !headers.contains_key(header::ACCESS_CONTROL_EXPOSE_HEADERS) {
        let has_etag = !is_post && headers.contains_key(ETAG);
        let has_retry_after = headers.contains_key(header::RETRY_AFTER);
        let exposed = match (has_etag, has_retry_after) {
            (true, true) => HeaderValue::from_static("X-Request-Id, ETag, Retry-After"),
            (true, false) => HeaderValue::from_static("X-Request-Id, ETag"),
            (false, true) => HeaderValue::from_static("X-Request-Id, Retry-After"),
            (false, false) => HeaderValue::from_static("X-Request-Id"),
        };
        headers.insert(header::ACCESS_CONTROL_EXPOSE_HEADERS, exposed);
    }
    if !extra_expose.is_empty() {
        merge_expose_headers(headers, &extra_expose);
    }
}
