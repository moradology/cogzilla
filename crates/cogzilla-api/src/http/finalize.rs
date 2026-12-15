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

/// Apply after compression so a replacement 406 also gets timing and CORS.
pub(super) fn headers(resp: &mut Resp, dur_ms: f64, is_post: bool) {
    if resp.status() == StatusCode::NO_CONTENT {
        resp.headers_mut().remove(header::CONTENT_TYPE);
    }
    let headers = resp.headers_mut();
    if headers.get_all(header::VARY).iter().nth(1).is_some() {
        append_vary_tokens(headers, &[]);
    }
    {
        let mut st_buf = [0u8; 40];
        let mut cur = std::io::Cursor::new(&mut st_buf[..]);
        if std::io::Write::write_fmt(&mut cur, format_args!("total;dur={dur_ms:.2}")).is_ok() {
            let n = cur.position() as usize;
            if let Ok(hv) = HeaderValue::from_bytes(&st_buf[..n]) {
                headers.insert("server-timing", hv);
                headers.insert("timing-allow-origin", HeaderValue::from_static("*"));
            }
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
}
