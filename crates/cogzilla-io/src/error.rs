//! Shared I/O error, metrics, HTTP validator/range types, and URL/header helpers.

use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use bytes::Bytes;
use thiserror::Error;

pub use cogzilla_rt::ErrorKind;

fn format_limit_exceeded(what: &str, limit: u64, actual: u64) -> String {
    const MIB: u64 = 1024 * 1024;
    if limit > 0 && limit.is_multiple_of(MIB) {
        format!(
            "limit exceeded: {actual} > {} MiB ({limit} bytes) {what}",
            limit / MIB
        )
    } else {
        format!("limit exceeded: {actual} > {limit} {what}")
    }
}

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum IoError {
    #[error(transparent)]
    Work(#[from] cogzilla_rt::WorkError),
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
    #[error("{}", format_limit_exceeded(.what, *.limit, *.actual))]
    LimitExceeded {
        what: &'static str,
        limit: u64,
        actual: u64,
    },
    #[error("TIFF parse error: {0}")]
    Tiff(#[from] cogzilla_tiff::TiffError),
    #[error("codec error: {0}")]
    Codec(#[from] cogzilla_codec::CodecError),
    #[error("invalid URI: {0}")]
    InvalidUri(String),
    #[error("location is not permitted by URL allowlist: {0}")]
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

    /// Classify this error into a high-level [`ErrorKind`] cause.
    pub fn kind(&self) -> ErrorKind {
        match self.root() {
            IoError::Fs(e) => match e.kind() {
                std::io::ErrorKind::NotFound => ErrorKind::NotFound,
                std::io::ErrorKind::PermissionDenied => ErrorKind::Forbidden,
                std::io::ErrorKind::TimedOut => ErrorKind::Timeout,
                _ => ErrorKind::Io,
            },
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            IoError::Http(req_err) => {
                if find_forbidden_source(req_err).is_some() {
                    ErrorKind::Forbidden
                } else if req_err.is_timeout() {
                    ErrorKind::Timeout
                } else {
                    ErrorKind::Upstream
                }
            }
            IoError::Work(cogzilla_rt::WorkError::Cancelled) => ErrorKind::Cancelled,
            IoError::Work(_) => ErrorKind::LimitExceeded,
            IoError::Transport(_) | IoError::SourceChanged { .. } => ErrorKind::Upstream,
            IoError::UpstreamTimeout(_) => ErrorKind::Timeout,
            IoError::HttpStatus { status, .. } => match *status {
                401 | 403 => ErrorKind::Forbidden,
                404 => ErrorKind::NotFound,
                408 | 504 => ErrorKind::Timeout,
                _ => ErrorKind::Upstream,
            },
            IoError::RangeNotSupported { .. } | IoError::Unsupported(_) => ErrorKind::Unsupported,
            IoError::ResponseTooLarge { .. } | IoError::LimitExceeded { .. } => {
                ErrorKind::LimitExceeded
            }
            IoError::Tiff(e) => e.kind(),
            IoError::Codec(c) => c.kind(),
            IoError::InvalidUri(_) | IoError::InvalidZone(_) => ErrorKind::InvalidInput,
            IoError::Forbidden(_) => ErrorKind::Forbidden,
            IoError::Shared(_) => ErrorKind::Internal,
        }
    }

    /// An error that must never be absorbed by a per-asset fallback:
    /// allowlist rejection, where silence
    /// would hide a security refusal.
    pub fn is_fatal(&self) -> bool {
        matches!(self.root(), IoError::Forbidden(_) | IoError::Work(_))
    }

    /// Whether a failed freshness check still proves that the cached copy is out of date: the
    /// object changed or is gone (`416` means it is now empty).
    ///
    /// Anything else (5xx, 429, auth, timeouts) says nothing about the bytes, so callers keep the
    /// cached copy and leave its TTL expired for a later retry.
    pub fn retires_cached_source(&self) -> bool {
        match self.root() {
            IoError::SourceChanged { .. } => true,
            IoError::HttpStatus { status, .. } => matches!(status, 404 | 410 | 412 | 416),
            IoError::Fs(e) => e.kind() == std::io::ErrorKind::NotFound,
            _ => false,
        }
    }
}

#[derive(Debug, Default)]
pub struct IoMetrics {
    pub remote_range_requests: AtomicU64,
    pub remote_bytes_fetched: AtomicU64,
    pub invalidations_scoped: AtomicU64,
    pub invalidations_full_clear: AtomicU64,
    pub invalidations_log_overflow: AtomicU64,
}

/// Freshness outcome returned by `CogStore::ensure_uris_fresh` (and `CogBlockStore::ensure_uris_fresh`).
///
/// Distinguishing `Unknown` (a URI was cold or evicted from the metadata cache) from `Fresh`
/// prevents downstream encoded caches from approving stale derivatives when metadata eviction
/// or out-of-band replacement hid a source change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UriFreshness {
    /// Every requested URI was resident in the metadata cache and confirmed fresh.
    Fresh,
    /// At least one requested URI changed and was invalidated.
    Changed,
    /// At least one requested URI was not resident in the metadata cache (cold or evicted),
    /// so freshness of previously cached derivatives cannot be confirmed.
    Unknown,
}

/// HTTP cache validators (`ETag` and `Last-Modified`) captured when opening a remote source.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct RemoteValidator {
    pub etag: Option<String>,
    pub last_modified: Option<String>,
}

impl RemoteValidator {
    /// Returns `true` when at least one validator token (`ETag` or `Last-Modified`) is present.
    #[inline]
    pub fn is_present(&self) -> bool {
        self.etag.is_some() || self.last_modified.is_some()
    }

    /// Extract a [`RemoteValidator`] from a [`RangeResponse`] when at least one validator
    /// token (`ETag` or `Last-Modified`) is present.
    #[inline]
    pub fn from_response(resp: &RangeResponse) -> Option<Self> {
        let v = Self {
            etag: resp.etag.clone(),
            last_modified: resp.last_modified.clone(),
        };
        v.is_present().then_some(v)
    }

    /// Return the pinned `ETag` if it is a single strong entity-tag suitable for HTTP `If-Match`
    /// (RFC 9110 §8.8.3 & §13.1.1: `DQUOTE *etagc DQUOTE` where `etagc` is `%x21 / %x23-7E / obs-text`;
    /// forbids weak `W/` tags, wildcards `*`, unquoted tokens, comma-separated tag lists, and
    /// control/whitespace bytes, while allowing commas inside a single quoted opaque-tag like `"a,b"`, #3357).
    #[inline]
    pub fn strong_etag(&self) -> Option<&str> {
        let s = self.etag.as_deref()?.trim();
        let opaque = s.strip_prefix('"')?.strip_suffix('"')?;
        if !opaque
            .bytes()
            .all(|b| b == 0x21 || (0x23..=0x7e).contains(&b) || b >= 0x80)
        {
            return None;
        }
        Some(s)
    }

    /// Validate response `ETag` / `Last-Modified` headers against this pinned validator.
    ///
    /// When `if_match_sent` is `true` (the request sent a strong `If-Match` header and the origin
    /// returned 200/206 rather than 412), omitting `ETag` on a 206 response does not spuriously
    /// fail; any echoed validator that disagrees still returns [`IoError::SourceChanged`].
    /// When `if_match_sent` is `false` (weak `ETag`, `Last-Modified`-only, or non-conditional
    /// read), missing validators fail closed with [`IoError::SourceChanged`].
    pub fn check_headers(
        &self,
        uri: &str,
        resp_etag: Option<&str>,
        resp_lm: Option<&str>,
        if_match_sent: bool,
    ) -> Result<(), IoError> {
        let etag_bad = match (self.etag.as_deref(), resp_etag) {
            (Some(exp), Some(got)) => exp != got,
            (Some(_), None) => !if_match_sent,
            (None, _) => false,
        };
        let lm_bad = match (self.last_modified.as_deref(), resp_lm) {
            (Some(exp), Some(got)) => exp != got,
            (Some(_), None) => !if_match_sent && self.etag.is_none(),
            (None, _) => false,
        };
        if etag_bad || lm_bad {
            return Err(IoError::SourceChanged {
                url: redact_http_url(uri),
            });
        }
        Ok(())
    }

    /// Validate a [`RangeResponse`] against this pinned validator, accounting for whether the
    /// request sent a conditional `If-Match` header with a strong ETag.
    ///
    /// Empty-body responses (e.g. zero-length range or 416) with no returned validators do not
    /// spuriously fail because no bytes from a mismatched revision were delivered.
    pub fn check_response_with_if_match(
        &self,
        uri: &str,
        resp: &RangeResponse,
        if_match_sent: bool,
    ) -> Result<(), IoError> {
        if resp.bytes.is_empty()
            && resp.total_size.is_none()
            && resp.etag.is_none()
            && resp.last_modified.is_none()
        {
            return Ok(());
        }
        self.check_headers(
            uri,
            resp.etag.as_deref(),
            resp.last_modified.as_deref(),
            if_match_sent,
        )
    }

    /// Validate a [`RangeResponse`] against this pinned validator for a non-conditional read
    /// (`if_match_sent = false`), returning [`IoError::SourceChanged`] if an observed `ETag` or
    /// `Last-Modified` disagrees or if a previously supplied validator disappears on a non-empty
    /// response so revision consistency cannot be confirmed.
    pub fn check_response(&self, uri: &str, resp: &RangeResponse) -> Result<(), IoError> {
        self.check_response_with_if_match(uri, resp, false)
    }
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

/// Walk an error's `source()` chain and return the first nested [`IoError::Forbidden`] (if any),
/// such as an allowlist refusal thrown by the redirect policy hook.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[doc(hidden)]
pub fn find_forbidden_source<'a>(
    err: &'a (dyn std::error::Error + 'static),
) -> Option<&'a IoError> {
    let mut src = err.source();
    while let Some(s) = src {
        if let Some(io_e @ IoError::Forbidden(_)) = s.downcast_ref::<IoError>() {
            return Some(io_e);
        }
        src = s.source();
    }
    None
}

/// Convert a `reqwest::Error` into `IoError`, surfacing any nested `IoError::Forbidden` thrown
/// by the redirect-allowlist policy hook as top-level `IoError::Forbidden` so every caller maps
/// cross-allowlist redirects to `403 Forbidden`.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[doc(hidden)]
pub fn io_error_from_reqwest(e: reqwest::Error) -> IoError {
    if let Some(IoError::Forbidden(u)) = find_forbidden_source(&e) {
        return IoError::Forbidden(u.clone());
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

/// Scrub `?query`, `#fragment`, and `user:pass@` credentials from any URL tokens embedded inside
/// free-form error text.
pub fn redact_urls_in_text(text: &str) -> String {
    if !text.contains("://") {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(scheme_pos) = rest.find("://") {
        let prefix = &rest[..scheme_pos];
        let scheme_start = prefix
            .char_indices()
            .rfind(|&(_, c)| !(c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.')))
            .map_or(0, |(i, c)| i + c.len_utf8());
        out.push_str(&rest[..scheme_start]);
        let url_slice = &rest[scheme_start..];
        let url_end = url_slice
            .find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | ')' | ']' | '>' | ','))
            .unwrap_or(url_slice.len());
        let token = &url_slice[..url_end];
        out.push_str(&redact_http_url(token));
        rest = &url_slice[url_end..];
    }
    out.push_str(rest);
    out
}

/// Validate that a `206 Partial Content` response's `Content-Range` (when present) starts at
/// `expected_start` in `bytes` units and is not `multipart/byteranges`. Prevents misconfigured
/// CDNs or proxies from silently serving offset-0 or misaligned bytes into TIFF/tile caches.
#[doc(hidden)]
pub fn validate_content_range_headers(
    content_type: Option<&str>,
    content_range: Option<&str>,
    expected_start: u64,
) -> bool {
    if content_type.is_some_and(|s| {
        s.split(',').any(|part| {
            part.trim_start()
                .to_ascii_lowercase()
                .starts_with("multipart/byteranges")
        })
    }) {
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
    let Some((start_str, after_dash)) = rest.split_once('-') else {
        return false;
    };
    let Some((end_str, total_str)) = after_dash.split_once('/') else {
        return false;
    };
    let parse_ascii_u64 = |raw: &str| -> Option<u64> {
        let t = raw.trim();
        (!t.is_empty() && t.bytes().all(|b| b.is_ascii_digit()))
            .then(|| t.parse::<u64>().ok())
            .flatten()
    };
    let Some(start) = parse_ascii_u64(start_str) else {
        return false;
    };
    let Some(end) = parse_ascii_u64(end_str) else {
        return false;
    };
    if start != expected_start || end < start {
        return false;
    }
    let total = total_str.trim();
    if total == "*" {
        true
    } else {
        parse_ascii_u64(total).is_some_and(|t| end < t)
    }
}

/// Extract the total object length from a `Content-Range: bytes <start>-<end>/<total>` string.
/// Returns `None` when malformed or using unknown length `/*`.
#[doc(hidden)]
pub fn parse_content_range_total_str(content_range: &str) -> Option<u64> {
    let cr = content_range.trim();
    if !cr
        .get(..6)
        .is_some_and(|p| p.eq_ignore_ascii_case("bytes "))
    {
        return None;
    }
    let (_, total_str) = cr.rsplit_once('/')?;
    let t = total_str.trim();
    if t.is_empty() || !t.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    t.parse::<u64>().ok()
}

#[cfg(test)]
mod tests;
