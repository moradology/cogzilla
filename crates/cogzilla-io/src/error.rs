//! Shared I/O error, metrics, HTTP validator/range types, and URL/header helpers.

use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use bytes::Bytes;
use thiserror::Error;

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum IoError {
    #[error("filesystem error: {0}")]
    Fs(#[from] std::io::Error),
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[error("HTTP error: {}", format_reqwest_error(.0))]
    Http(#[from] reqwest::Error),
    #[error("transport error: {0}")]
    Transport(String),
    #[error("upstream timeout: {0}")]
    UpstreamTimeout(String),
    #[error("HTTP status {status} fetching {url}")]
    HttpStatus { status: u16, url: String },
    #[error("origin does not support HTTP range requests: {url}")]
    RangeNotSupported { url: String },
    #[error("remote source changed while reading: {url}")]
    SourceChanged { url: String },
    #[error("remote response exceeded limit of {limit} bytes")]
    ResponseTooLarge { limit: usize, actual: Option<u64> },
    #[error("TIFF parse error: {0}")]
    Tiff(#[from] cogzilla_tiff::TiffError),
    #[error("codec error: {0}")]
    Codec(#[from] cogzilla_codec::CodecError),
    #[error("invalid URI: {0}")]
    InvalidUri(String),
    #[error("location is not in COGZILLA_ALLOWED_URL_PREFIXES: {0}")]
    Forbidden(String),
    #[error("unsupported: {0}")]
    Unsupported(String),
    #[error("invalid zone source: {0}")]
    InvalidZone(String),
    #[error("{0}")]
    Shared(Arc<IoError>),
}

impl IoError {
    /// Unwrap any [`IoError::Shared`] singleflight wrapper to inspect the underlying cause.
    pub fn root(&self) -> &IoError {
        let mut cur = self;
        while let IoError::Shared(inner) = cur {
            cur = inner;
        }
        cur
    }

    /// An error that must never be absorbed by a per-asset fallback:
    /// allowlist rejection (`COGZILLA_ALLOWED_URL_PREFIXES`), where silence
    /// would hide a security refusal.
    pub fn is_fatal(&self) -> bool {
        matches!(self.root(), IoError::Forbidden(_))
    }
}

#[derive(Debug, Default)]
pub struct IoMetrics {
    pub remote_range_requests: AtomicU64,
    pub remote_bytes_fetched: AtomicU64,
}

/// HTTP cache validators (`ETag` and `Last-Modified`) captured when opening a remote source.
#[derive(Debug, Clone, Default)]
pub struct RemoteValidator {
    pub etag: Option<String>,
    pub last_modified: Option<String>,
}

/// Byte slice returned by a range read together with any HTTP validators present on the response.
#[derive(Debug, Clone)]
pub struct RangeResponse {
    pub bytes: Bytes,
    pub etag: Option<String>,
    pub last_modified: Option<String>,
    /// Total object size in bytes parsed from `Content-Range: bytes start-end/<total>` (on `206`)
    /// or body length (on `200`), when known.
    pub total_size: Option<u64>,
}

/// Format an error together with its `source()` chain, skipping duplicate
/// consecutive messages (for example when `std::io::Error` wraps an inner
/// TLS error with identical `Display` output).
#[cfg(any(test, all(feature = "native-io", not(target_arch = "wasm32"))))]
pub(crate) fn format_error_chain(err: &(dyn std::error::Error + 'static)) -> String {
    let mut out = err.to_string();
    let mut prev = out.clone();
    let mut cur = err.source();
    while let Some(src) = cur {
        let msg = src.to_string();
        if !msg.is_empty() && msg != prev && !prev.contains(&msg) {
            out.push_str(": ");
            out.push_str(&msg);
            prev = msg;
        }
        cur = src.source();
    }
    out
}

/// Format a `reqwest::Error` including its underlying `source()` chain so
/// connection and TLS certificate failures (such as `UnknownIssuer`) are
/// surfaced instead of being hidden behind `"error sending request"`.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub fn format_reqwest_error(err: &reqwest::Error) -> String {
    format_error_chain(err)
}

/// Convert a `reqwest::Error` into `IoError`, surfacing any nested `IoError::Forbidden` thrown
/// by the redirect-allowlist policy hook as top-level `IoError::Forbidden` so every caller maps
/// cross-allowlist redirects to `403 Forbidden`.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub fn io_error_from_reqwest(e: reqwest::Error) -> IoError {
    let mut src: Option<&(dyn std::error::Error + 'static)> = std::error::Error::source(&e);
    while let Some(s) = src {
        if let Some(IoError::Forbidden(u)) = s.downcast_ref::<IoError>() {
            return IoError::Forbidden(u.clone());
        }
        src = s.source();
    }
    IoError::Http(e.without_url())
}

/// Strip `?query`, `#fragment`, and `user:pass@` userinfo from an HTTP(S) URL before surfacing it
/// in `IoError::HttpStatus` so presigned S3 / Azure SAS / basic-auth credentials never leak.
pub fn redact_http_url(url: &str) -> String {
    let no_query = url.split(['?', '#']).next().unwrap_or(url);
    if let Some(scheme_end) = no_query.find("://") {
        let after_scheme = &no_query[scheme_end + 3..];
        let authority_end = after_scheme.find('/').unwrap_or(after_scheme.len());
        let authority = &after_scheme[..authority_end];
        if let Some(at) = authority.rfind('@') {
            return format!(
                "{}{}{}",
                &no_query[..scheme_end + 3],
                &authority[at + 1..],
                &after_scheme[authority_end..]
            );
        }
    }
    no_query.to_string()
}

/// Validate that a `206 Partial Content` response's `Content-Range` (when present) starts at
/// `expected_start` in `bytes` units and is not `multipart/byteranges`. Prevents misconfigured
/// CDNs or proxies from silently serving offset-0 or misaligned bytes into TIFF/tile caches.
pub fn validate_content_range_headers(
    content_type: Option<&str>,
    content_range: Option<&str>,
    expected_start: u64,
) -> bool {
    if content_type
        .is_some_and(|s| s.trim_start().to_ascii_lowercase().starts_with("multipart/byteranges"))
    {
        return false;
    }
    let Some(cr) = content_range else {
        return true;
    };
    let s = cr.trim();
    if !s.get(..6).is_some_and(|p| p.eq_ignore_ascii_case("bytes ")) {
        return false;
    }
    let rest = s[6..].trim_start();
    let Some((start_str, _)) = rest.split_once('-') else {
        return false;
    };
    start_str.trim().parse::<u64>().ok() == Some(expected_start)
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(crate) fn validate_content_range_start(resp: &reqwest::Response, expected_start: u64) -> bool {
    let ct = match resp.headers().get(reqwest::header::CONTENT_TYPE) {
        Some(v) => match v.to_str() {
            Ok(s) => Some(s),
            Err(_) => return false,
        },
        None => None,
    };
    let cr = match resp.headers().get(reqwest::header::CONTENT_RANGE) {
        Some(v) => match v.to_str() {
            Ok(s) => Some(s),
            Err(_) => return false,
        },
        None => None,
    };
    validate_content_range_headers(ct, cr, expected_start)
}

/// Extract the numeric start offset from a `Range: bytes=<start>-<end>` header value.
#[cfg(any(test, all(feature = "native-io", not(target_arch = "wasm32"))))]
pub(crate) fn parse_range_header_start(range_header: &str) -> Option<u64> {
    let rest = range_header.strip_prefix("bytes=")?;
    let (start_str, _) = rest.split_once('-')?;
    start_str.parse::<u64>().ok()
}

/// Extract the total object length from a `Content-Range: bytes <start>-<end>/<total>` string.
/// Returns `None` when malformed or using unknown length `/*`.
pub fn parse_content_range_total_str(content_range: &str) -> Option<u64> {
    let cr = content_range.trim();
    if !cr.get(..6).is_some_and(|p| p.eq_ignore_ascii_case("bytes ")) {
        return None;
    }
    let (_, total_str) = cr.rsplit_once('/')?;
    total_str.trim().parse::<u64>().ok()
}

/// Extract the total object length from `Content-Range: bytes <start>-<end>/<total>`.
/// Returns `None` when the header is missing, malformed, or uses unknown length `/*`.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(crate) fn parse_content_range_total(resp: &reqwest::Response) -> Option<u64> {
    let cr = resp.headers().get(reqwest::header::CONTENT_RANGE)?.to_str().ok()?;
    parse_content_range_total_str(cr)
}
