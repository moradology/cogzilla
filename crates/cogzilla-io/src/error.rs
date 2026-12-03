//! Shared I/O error, metrics, HTTP validator/range types, and URL/header helpers.

use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use bytes::Bytes;
use thiserror::Error;

/// High-level cause classification shared by [`IoError`] and downstream library error types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorKind {
    /// Malformed or invalid caller input (bad URI, invalid parameters, invalid CRS/projection).
    InvalidInput,
    /// Requested dataset, asset, object, or tile matrix set does not exist.
    NotFound,
    /// Query falls outside the dataset's spatial, temporal, or zoom extent (or produced no content).
    OutOfBounds,
    /// Access refused by policy allowlist or upstream authentication/authorization (HTTP 401/403).
    Forbidden,
    /// Feature, compression, sample format, codec, or operation is not supported.
    Unsupported,
    /// Request or payload exceeded a configured policy cap or size limit.
    LimitExceeded,
    /// Remote origin or upstream service failed (HTTP 5xx, transport error, source mutated mid-read).
    Upstream,
    /// Request or upstream operation timed out.
    Timeout,
    /// Input file or compressed stream is structurally corrupt or truncated.
    Corrupt,
    /// Local filesystem or generic I/O failure.
    Io,
    /// Unexpected internal error.
    Internal,
}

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

fn classify_codec_error(err: &cogzilla_codec::CodecError) -> ErrorKind {
    match err {
        cogzilla_codec::CodecError::Unsupported(_) => ErrorKind::Unsupported,
        cogzilla_codec::CodecError::OutputLimitExceeded { .. } => ErrorKind::LimitExceeded,
        _ => ErrorKind::Corrupt,
    }
}

fn classify_tiff_error(err: &cogzilla_tiff::TiffError) -> ErrorKind {
    use cogzilla_tiff::TiffError;
    match err {
        TiffError::UnsupportedSampleFormat { .. }
        | TiffError::UnsupportedCompression(_)
        | TiffError::UnsupportedPredictor(_)
        | TiffError::UnsupportedPredictorForSampleType { .. }
        | TiffError::UnsupportedPhotometric { .. }
        | TiffError::NotTiled
        | TiffError::MissingGeoTransform
        | TiffError::UnsupportedGcpGeoreferencing(_) => ErrorKind::Unsupported,
        TiffError::TileOutOfRange { .. } => ErrorKind::OutOfBounds,
        TiffError::Codec(c) => classify_codec_error(c),
        TiffError::NeedMoreBytes { .. }
        | TiffError::NeedRange { .. }
        | TiffError::InvalidHeader
        | TiffError::Corrupt(_)
        | _ => ErrorKind::Corrupt,
    }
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
                let mut src: Option<&(dyn std::error::Error + 'static)> =
                    std::error::Error::source(req_err);
                while let Some(s) = src {
                    if matches!(s.downcast_ref::<IoError>(), Some(IoError::Forbidden(_))) {
                        return ErrorKind::Forbidden;
                    }
                    src = s.source();
                }
                if req_err.is_timeout() {
                    ErrorKind::Timeout
                } else {
                    ErrorKind::Upstream
                }
            }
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
            IoError::Tiff(e) => classify_tiff_error(e),
            IoError::Codec(c) => classify_codec_error(c),
            IoError::InvalidUri(_) | IoError::InvalidZone(_) => ErrorKind::InvalidInput,
            IoError::Forbidden(_) => ErrorKind::Forbidden,
            IoError::Shared(_) => ErrorKind::Internal,
        }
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

    /// Return the pinned `ETag` if it is a strong entity-tag suitable for HTTP `If-Match`
    /// (RFC 9110 §13.1.1 forbids weak `W/` tags in `If-Match`).
    #[inline]
    pub fn strong_etag(&self) -> Option<&str> {
        self.etag
            .as_deref()
            .filter(|e| !e.trim_start().starts_with("W/"))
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

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_codec::CodecError;
    use cogzilla_tiff::TiffError;

    #[test]
    fn io_error_kind_classifies_every_variant() {
        // Fs variants
        assert_eq!(
            IoError::Fs(std::io::Error::new(std::io::ErrorKind::NotFound, "missing")).kind(),
            ErrorKind::NotFound
        );
        assert_eq!(
            IoError::Fs(std::io::Error::new(std::io::ErrorKind::PermissionDenied, "denied")).kind(),
            ErrorKind::Forbidden
        );
        assert_eq!(
            IoError::Fs(std::io::Error::new(std::io::ErrorKind::TimedOut, "slow")).kind(),
            ErrorKind::Timeout
        );
        assert_eq!(
            IoError::Fs(std::io::Error::other("disk io")).kind(),
            ErrorKind::Io
        );

        // Transport, timeout, HTTP status, range, source changed
        assert_eq!(IoError::Transport("reset".into()).kind(), ErrorKind::Upstream);
        assert_eq!(IoError::UpstreamTimeout("5s".into()).kind(), ErrorKind::Timeout);
        assert_eq!(
            IoError::HttpStatus { status: 401, url: "https://ex".into() }.kind(),
            ErrorKind::Forbidden
        );
        assert_eq!(
            IoError::HttpStatus { status: 403, url: "https://ex".into() }.kind(),
            ErrorKind::Forbidden
        );
        assert_eq!(
            IoError::HttpStatus { status: 404, url: "https://ex".into() }.kind(),
            ErrorKind::NotFound
        );
        assert_eq!(
            IoError::HttpStatus { status: 408, url: "https://ex".into() }.kind(),
            ErrorKind::Timeout
        );
        assert_eq!(
            IoError::HttpStatus { status: 504, url: "https://ex".into() }.kind(),
            ErrorKind::Timeout
        );
        assert_eq!(
            IoError::HttpStatus { status: 502, url: "https://ex".into() }.kind(),
            ErrorKind::Upstream
        );
        assert_eq!(
            IoError::RangeNotSupported { url: "https://ex".into() }.kind(),
            ErrorKind::Unsupported
        );
        assert_eq!(
            IoError::SourceChanged { url: "https://ex".into() }.kind(),
            ErrorKind::Upstream
        );

        // Limits
        assert_eq!(
            IoError::ResponseTooLarge { limit: 1024, actual: Some(2048) }.kind(),
            ErrorKind::LimitExceeded
        );
        let lim = IoError::LimitExceeded {
            what: "source blocks per operation",
            limit: 512,
            actual: 513,
        };
        assert_eq!(lim.kind(), ErrorKind::LimitExceeded);
        assert!(lim.to_string().contains("512 source blocks per operation"));
        assert!(lim.to_string().contains("513"));

        let lim_mib = IoError::LimitExceeded {
            what: "decoded blocks per operation",
            limit: 256 * 1024 * 1024,
            actual: 258 * 1024 * 1024,
        };
        assert_eq!(lim_mib.kind(), ErrorKind::LimitExceeded);
        assert!(lim_mib.to_string().contains("256 MiB"));

        // TIFF variants
        assert_eq!(
            IoError::Tiff(TiffError::Corrupt("bad ifd")).kind(),
            ErrorKind::Corrupt
        );
        assert_eq!(
            IoError::Tiff(TiffError::InvalidHeader).kind(),
            ErrorKind::Corrupt
        );
        assert_eq!(
            IoError::Tiff(TiffError::NeedMoreBytes { required: 100, available: 10 }).kind(),
            ErrorKind::Corrupt
        );
        assert_eq!(
            IoError::Tiff(TiffError::NeedRange { offset: 0, end: 100 }).kind(),
            ErrorKind::Corrupt
        );
        assert_eq!(
            IoError::Tiff(TiffError::UnsupportedCompression(99)).kind(),
            ErrorKind::Unsupported
        );
        assert_eq!(
            IoError::Tiff(TiffError::UnsupportedPredictor(99)).kind(),
            ErrorKind::Unsupported
        );
        assert_eq!(
            IoError::Tiff(TiffError::UnsupportedSampleFormat { format: 4, bits: 32 }).kind(),
            ErrorKind::Unsupported
        );
        assert_eq!(
            IoError::Tiff(TiffError::UnsupportedPhotometric { code: 8, name: "CIELab" }).kind(),
            ErrorKind::Unsupported
        );
        assert_eq!(
            IoError::Tiff(TiffError::NotTiled).kind(),
            ErrorKind::Unsupported
        );
        assert_eq!(
            IoError::Tiff(TiffError::MissingGeoTransform).kind(),
            ErrorKind::Unsupported
        );
        assert_eq!(
            IoError::Tiff(TiffError::UnsupportedGcpGeoreferencing(4)).kind(),
            ErrorKind::Unsupported
        );
        assert_eq!(
            IoError::Tiff(TiffError::TileOutOfRange {
                tx: 10,
                ty: 0,
                band: 0,
                tiles_across: 4,
                tiles_down: 4,
                bands: 1,
            })
            .kind(),
            ErrorKind::OutOfBounds
        );
        assert_eq!(
            IoError::Tiff(TiffError::Codec(CodecError::OutputLimitExceeded { limit: 64 })).kind(),
            ErrorKind::LimitExceeded
        );
        assert_eq!(
            IoError::Tiff(TiffError::Codec(CodecError::Unsupported("j2k".into()))).kind(),
            ErrorKind::Unsupported
        );
        assert_eq!(
            IoError::Tiff(TiffError::Codec(CodecError::Webp)).kind(),
            ErrorKind::Corrupt
        );

        // Codec variants
        assert_eq!(
            IoError::Codec(CodecError::Unsupported("lerc".into())).kind(),
            ErrorKind::Unsupported
        );
        assert_eq!(
            IoError::Codec(CodecError::OutputLimitExceeded { limit: 128 }).kind(),
            ErrorKind::LimitExceeded
        );
        assert_eq!(
            IoError::Codec(CodecError::Deflate("bad stream".into())).kind(),
            ErrorKind::Corrupt
        );

        // Input / Forbidden / Unsupported / Shared
        assert_eq!(IoError::InvalidUri("ftp://x".into()).kind(), ErrorKind::InvalidInput);
        assert_eq!(IoError::InvalidZone("bad".into()).kind(), ErrorKind::InvalidInput);
        assert_eq!(IoError::Forbidden("https://evil".into()).kind(), ErrorKind::Forbidden);
        assert_eq!(IoError::Unsupported("feature".into()).kind(), ErrorKind::Unsupported);
        assert_eq!(
            IoError::Shared(Arc::new(IoError::LimitExceeded {
                what: "compressed tile bytes",
                limit: 64 * 1024 * 1024,
                actual: 65 * 1024 * 1024,
            }))
            .kind(),
            ErrorKind::LimitExceeded
        );
    }

    #[test]
    fn root_and_is_fatal_unwrap_shared_and_distinguish_forbidden() {
        let leaf = IoError::Forbidden("https://denied.example/a.tif".into());
        let wrapped = IoError::Shared(Arc::new(IoError::Shared(Arc::new(leaf))));
        assert!(matches!(wrapped.root(), IoError::Forbidden(_)));
        assert!(wrapped.is_fatal());

        // Upstream 403 / filesystem PermissionDenied have ErrorKind::Forbidden but are NOT fatal
        // allowlist refusals.
        let http_403 = IoError::HttpStatus {
            status: 403,
            url: "https://example.com/private.tif".into(),
        };
        assert_eq!(http_403.kind(), ErrorKind::Forbidden);
        assert!(!http_403.is_fatal());

        let fs_denied = IoError::Fs(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "eacces",
        ));
        assert_eq!(fs_denied.kind(), ErrorKind::Forbidden);
        assert!(!fs_denied.is_fatal());
    }

    #[test]
    fn format_limit_exceeded_handles_zero_and_non_mib_boundaries() {
        let zero = IoError::LimitExceeded {
            what: "items",
            limit: 0,
            actual: 1,
        };
        assert_eq!(zero.to_string(), "limit exceeded: 1 > 0 items");

        let exact_mib = IoError::LimitExceeded {
            what: "bytes",
            limit: 1024 * 1024,
            actual: 2 * 1024 * 1024,
        };
        assert_eq!(
            exact_mib.to_string(),
            "limit exceeded: 2097152 > 1 MiB (1048576 bytes) bytes"
        );

        let non_mib = IoError::LimitExceeded {
            what: "bytes",
            limit: 1024 * 1024 + 1,
            actual: 2 * 1024 * 1024,
        };
        assert_eq!(non_mib.to_string(), "limit exceeded: 2097152 > 1048577 bytes");
    }

    #[test]
    fn format_error_chain_deduplicates_and_skips_empty_sources() {
        #[derive(Debug)]
        struct ChainErr {
            msg: &'static str,
            src: Option<Box<ChainErr>>,
        }
        impl std::fmt::Display for ChainErr {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(self.msg)
            }
        }
        impl std::error::Error for ChainErr {
            fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
                self.src.as_deref().map(|e| e as &(dyn std::error::Error + 'static))
            }
        }

        let err = ChainErr {
            msg: "outer: inner-sub",
            src: Some(Box::new(ChainErr {
                msg: "inner-sub", // already contained in prev -> skipped
                src: Some(Box::new(ChainErr {
                    msg: "", // empty -> skipped
                    src: Some(Box::new(ChainErr {
                        msg: "tls handshake failed",
                        src: Some(Box::new(ChainErr {
                            msg: "tls handshake failed", // exact duplicate -> skipped
                            src: Some(Box::new(ChainErr {
                                msg: "UnknownIssuer",
                                src: None,
                            })),
                        })),
                    })),
                })),
            })),
        };
        assert_eq!(
            format_error_chain(&err),
            "outer: inner-sub: tls handshake failed: UnknownIssuer"
        );
    }

    #[test]
    fn redact_http_url_handles_edge_cases() {
        assert_eq!(
            redact_http_url("https://user:p@ss@host.example.com:8443/a/b?k=v#h"),
            "https://host.example.com:8443/a/b"
        );
        assert_eq!(
            redact_http_url("https://user:pass@host.example.com"),
            "https://host.example.com"
        );
        assert_eq!(
            redact_http_url("https://host.example.com/path#only-frag"),
            "https://host.example.com/path"
        );
        assert_eq!(redact_http_url("/local/path/file.tif"), "/local/path/file.tif");
    }

    #[test]
    fn parse_content_range_total_and_validate_headers_edge_cases() {
        assert_eq!(parse_content_range_total_str("bytes 0-99/1000"), Some(1000));
        assert_eq!(parse_content_range_total_str("  BYTES 10-19/ 20  "), Some(20));
        assert_eq!(parse_content_range_total_str("bytes 0-99/*"), None);
        assert_eq!(parse_content_range_total_str("bytes */1000"), Some(1000));
        assert_eq!(parse_content_range_total_str("items 0-9/10"), None);
        assert_eq!(parse_content_range_total_str("bytes 0-9"), None);
        assert_eq!(parse_content_range_total_str("bytes 0-9/notanumber"), None);
        assert_eq!(parse_content_range_total_str(""), None);

        // validate_content_range_headers edge cases
        assert!(validate_content_range_headers(None, Some("  bytes   128 - 255/1024 "), 128));
        assert!(!validate_content_range_headers(None, Some("bytes */1024"), 0));
        assert!(!validate_content_range_headers(None, Some("bytes abc-255/1024"), 0));
        assert!(!validate_content_range_headers(
            Some("  MULTIPART/BYTERANGES; boundary=xyz"),
            Some("bytes 0-10/100"),
            0
        ));

        // parse_range_header_start edge cases
        assert_eq!(parse_range_header_start("bytes=100-"), Some(100));
        assert_eq!(parse_range_header_start("bytes=-500"), None);
        assert_eq!(parse_range_header_start("bytes=abc-500"), None);
        assert_eq!(parse_range_header_start("bytes=100"), None);
        assert_eq!(parse_range_header_start(""), None);
    }

    #[test]
    fn remote_validator_check_response_fails_closed_when_validator_disappears() {
        let mk_resp = |etag: Option<&str>, lm: Option<&str>| RangeResponse {
            bytes: Bytes::new(),
            etag: etag.map(String::from),
            last_modified: lm.map(String::from),
            total_size: Some(100),
        };

        // ETag pinned -> missing ETag on follow-up fails closed with SourceChanged.
        let v_etag = RemoteValidator {
            etag: Some("\"v1\"".into()),
            last_modified: None,
        };
        assert!(v_etag.check_response("https://ex/a", &mk_resp(Some("\"v1\""), None)).is_ok());
        assert!(matches!(
            v_etag.check_response("https://ex/a", &mk_resp(None, None)),
            Err(IoError::SourceChanged { .. })
        ));
        assert!(matches!(
            v_etag.check_response("https://ex/a", &mk_resp(Some("\"v2\""), None)),
            Err(IoError::SourceChanged { .. })
        ));

        // Last-Modified only pinned -> missing Last-Modified fails closed.
        let v_lm = RemoteValidator {
            etag: None,
            last_modified: Some("Mon, 01 Jan 2025 00:00:00 GMT".into()),
        };
        assert!(
            v_lm.check_response("https://ex/a", &mk_resp(None, Some("Mon, 01 Jan 2025 00:00:00 GMT")))
                .is_ok()
        );
        assert!(matches!(
            v_lm.check_response("https://ex/a", &mk_resp(None, None)),
            Err(IoError::SourceChanged { .. })
        ));

        // Both pinned -> matching ETag still passes even if Last-Modified omitted,
        // but missing ETag fails closed.
        let v_both = RemoteValidator {
            etag: Some("\"v1\"".into()),
            last_modified: Some("Mon, 01 Jan 2025 00:00:00 GMT".into()),
        };
        assert!(v_both.check_response("https://ex/a", &mk_resp(Some("\"v1\""), None)).is_ok());
        assert!(matches!(
            v_both.check_response(
                "https://ex/a",
                &mk_resp(None, Some("Mon, 01 Jan 2025 00:00:00 GMT"))
            ),
            Err(IoError::SourceChanged { .. })
        ));

        // When If-Match was sent (strong ETag) and origin returned 206 without echoing ETag,
        // do not spuriously fail; an echoed mismatching ETag still fails.
        assert!(
            v_etag
                .check_response_with_if_match("https://ex/a", &mk_resp(None, None), true)
                .is_ok()
        );
        assert!(matches!(
            v_etag.check_response_with_if_match("https://ex/a", &mk_resp(Some("\"v2\""), None), true),
            Err(IoError::SourceChanged { .. })
        ));

        // Empty-body / 416 response with no validators and unknown total_size does not fail.
        let empty_416 = RangeResponse {
            bytes: Bytes::new(),
            etag: None,
            last_modified: None,
            total_size: None,
        };
        assert!(v_etag.check_response("https://ex/a", &empty_416).is_ok());
    }
}
