//! Pure, transport-agnostic HTTP range-response classification and revalidation matching.
//!
//! Shared across native HTTP/GCS/Azure (`retry.rs`), native S3 (`s3.rs`), browser `fetch()`
//! (`byte_store.rs`), and the WASM streaming range coalescer (`cogzilla-wasm/src/coalescer.rs`)
//! with zero `reqwest` or `web_sys` dependencies so every transport enforces identical validator,
//! `412`/`416`, `200`-ignored-range, `multipart/byteranges`, and `Content-Range` invariants.

use crate::error::{
    IoError, RemoteValidator, parse_content_range_total_str, validate_content_range_headers,
};

/// Shape of the HTTP GET request being classified.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadShape {
    /// Whole-object `GET` without a `Range` header.
    Whole,
    /// Ranged `GET` starting at a known byte offset (`Range: bytes=<start>-<end>`).
    From(u64),
    /// Suffix `GET` from the end of the object (`Range: bytes=-<N>`).
    Suffix,
    /// A `Range` header was present on the request but could not be parsed as a single
    /// byte range or suffix; fails closed on `200`/`206` with [`IoError::RangeNotSupported`].
    UnsupportedRange,
}

/// Parse an optional HTTP `Range` header into a [`ReadShape`] (case-insensitive `bytes=` unit
/// per RFC 9110 §14.1). A present but unparseable `Range` header maps to
/// [`ReadShape::UnsupportedRange`] rather than [`ReadShape::Whole`].
pub fn parse_range_header_shape(range_header: Option<&str>) -> ReadShape {
    let Some(raw) = range_header else {
        return ReadShape::Whole;
    };
    let trimmed = raw.trim();
    if !trimmed
        .get(..6)
        .is_some_and(|p| p.eq_ignore_ascii_case("bytes="))
    {
        return ReadShape::UnsupportedRange;
    }
    let spec = trimmed[6..].trim();
    if spec.contains(',') {
        return ReadShape::UnsupportedRange;
    }
    if let Some(suffix_str) = spec.strip_prefix('-') {
        let suffix_str = suffix_str.trim();
        if !suffix_str.is_empty() && suffix_str.parse::<u64>().is_ok() {
            return ReadShape::Suffix;
        }
        return ReadShape::UnsupportedRange;
    }
    let Some((start_str, end_str)) = spec.split_once('-') else {
        return ReadShape::UnsupportedRange;
    };
    let start_str = start_str.trim();
    let end_str = end_str.trim();
    let Ok(start) = start_str.parse::<u64>() else {
        return ReadShape::UnsupportedRange;
    };
    if !end_str.is_empty() && end_str.parse::<u64>().is_err() {
        return ReadShape::UnsupportedRange;
    }
    ReadShape::From(start)
}

/// How a pinned [`RemoteValidator`] was (or was not) sent on the wire.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PinPolicy<'a> {
    /// Native transports that send `If-Match: <etag>` whenever the pinned validator carries a
    /// strong `ETag` (RFC 9110 §13.1.1 forbids weak `W/` tags in `If-Match`).
    IfMatchWhenStrong(Option<&'a RemoteValidator>),
    /// Browser `fetch()` transports that omit `If-Match` to avoid CORS preflight cache splits
    /// and verify echoed response `ETag` / `Last-Modified` headers fail-closed.
    VerifyEcho(Option<&'a RemoteValidator>),
}

/// Caller specification for classifying an HTTP GET response head.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReadSpec<'a> {
    /// Already-redacted URL string (via [`crate::redact_http_url`]) used in surfaced errors.
    pub url_redacted: &'a str,
    /// Requested byte-range shape.
    pub shape: ReadShape,
    /// Validator pinning policy.
    pub pin: PinPolicy<'a>,
    /// Maximum acceptable `Content-Length` when an origin ignores `Range` and replies `200 OK`
    /// on a `ReadShape::From(0)` or `ReadShape::Suffix` request. Ignored for `ReadShape::Whole`
    /// (where exceeding the body cap surfaces [`IoError::ResponseTooLarge`]).
    pub max_full_response_len: Option<u64>,
}

/// Echoed HTTP cache validator headers extracted from a response.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ValidatorHeaders<'a> {
    pub etag: Option<&'a str>,
    pub last_modified: Option<&'a str>,
}

/// Transport-independent view of an HTTP response status line and relevant headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResponseHead<'a> {
    pub status: u16,
    pub content_length: Option<u64>,
    pub content_type: Option<&'a str>,
    pub content_range: Option<&'a str>,
    pub validators: ValidatorHeaders<'a>,
}

/// Classification outcome for a response head.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadDecision {
    /// Valid `206 Partial Content` matching the requested range shape and pinned validator.
    Partial { total: Option<u64> },
    /// Valid `200 OK` full-body response matching the requested range shape and pinned validator.
    Full,
    /// `416 Range Not Satisfiable` whose validators (if pinned) did not indicate mutation.
    Unsatisfiable,
    /// Transient HTTP status (`429`, `500`, `502`, `503`, `504`) eligible for retry.
    Retryable,
}

/// Check if an HTTP status code is transient and safe to retry (`429`, `500`, `502`, `503`, `504`).
#[inline]
pub fn is_retryable_status(status: u16) -> bool {
    matches!(status, 429 | 500 | 502 | 503 | 504)
}

#[inline]
fn non_empty_trimmed(s: Option<&str>) -> Option<&str> {
    s.map(str::trim).filter(|v| !v.is_empty())
}

#[inline]
fn parse_ascii_u64(s: &str) -> Option<u64> {
    let s = s.trim();
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse::<u64>().ok()
}

#[inline]
fn is_multipart_byteranges(content_type: Option<&str>) -> bool {
    content_type.is_some_and(|s| {
        s.split(',').any(|part| {
            let p = part.trim_start();
            p.len() >= 20 && p.as_bytes()[..20].eq_ignore_ascii_case(b"multipart/byteranges")
        })
    })
}

/// Validate that a `206` suffix response's `Content-Range` (when present) uses `bytes` units
/// and reaches EOF (`end + 1 == total`) whenever `total` is known.
fn validate_suffix_content_range(content_range: Option<&str>) -> bool {
    let Some(cr) = content_range else {
        return true;
    };
    let s = cr.trim();
    if !s.get(..6).is_some_and(|p| p.eq_ignore_ascii_case("bytes ")) {
        return false;
    }
    let rest = s[6..].trim_start();
    let Some((range_part, total_part)) = rest.rsplit_once('/') else {
        return false;
    };
    let Some((start_str, end_str)) = range_part.trim().split_once('-') else {
        return false;
    };
    let (Some(start), Some(end)) = (parse_ascii_u64(start_str), parse_ascii_u64(end_str)) else {
        return false;
    };
    if start > end {
        return false;
    }
    let total_part = total_part.trim();
    if total_part == "*" {
        return true;
    }
    let Some(total) = parse_ascii_u64(total_part) else {
        return false;
    };
    end.checked_add(1) == Some(total)
}

/// Classify an HTTP GET response head against `spec`.
///
/// Key invariants enforced uniformly across all transports:
/// 1. Transient statuses (`429`, `500`, `502`, `503`, `504`) return [`ReadDecision::Retryable`].
/// 2. `412 Precondition Failed` with a pinned validator returns [`IoError::SourceChanged`].
/// 3. `416 Range Not Satisfiable` with a pinned validator runs [`RemoteValidator::check_headers`]
///    with `if_match_sent`: an echoed differing validator returns [`IoError::SourceChanged`], a
///    bare `416` after sending `If-Match` (e.g. S3 on a truncated object) returns
///    [`ReadDecision::Unsatisfiable`], and a bare `416` under `VerifyEcho` (`if_match_sent == false`)
///    fails closed with [`IoError::SourceChanged`].
/// 4. On `200` and `206`, validator verification runs **before** range/shape checks so a stale
///    validator always surfaces [`IoError::SourceChanged`] rather than [`IoError::RangeNotSupported`].
/// 5. On `206`, `multipart/byteranges` is rejected and `ReadShape::From(start)` validates that
///    `Content-Range` (when present) starts at `start`.
/// 6. On `200`, `ReadShape::From(start > 0)` or `Content-Length > max_full_response_len` on
///    ranged/suffix reads returns [`IoError::RangeNotSupported`].
pub fn classify_read(
    spec: &ReadSpec<'_>,
    head: &ResponseHead<'_>,
) -> Result<ReadDecision, IoError> {
    let (pinned, if_match_sent) = match spec.pin {
        PinPolicy::IfMatchWhenStrong(v) => (v, v.is_some_and(|rv| rv.strong_etag().is_some())),
        PinPolicy::VerifyEcho(v) => (v, false),
    };
    let etag = non_empty_trimmed(head.validators.etag);
    let last_modified = non_empty_trimmed(head.validators.last_modified);

    if is_retryable_status(head.status) {
        return Ok(ReadDecision::Retryable);
    }

    match head.status {
        412 => {
            if pinned.is_some() {
                Err(IoError::SourceChanged {
                    url: spec.url_redacted.to_string(),
                })
            } else {
                Err(IoError::HttpStatus {
                    status: 412,
                    url: spec.url_redacted.to_string(),
                })
            }
        }
        416 => {
            if let Some(v) = pinned {
                v.check_headers(spec.url_redacted, etag, last_modified, if_match_sent)?;
            }
            Ok(ReadDecision::Unsatisfiable)
        }
        200 => {
            if let Some(v) = pinned {
                v.check_headers(spec.url_redacted, etag, last_modified, if_match_sent)?;
            }
            match spec.shape {
                ReadShape::Whole => Ok(ReadDecision::Full),
                ReadShape::UnsupportedRange => Err(IoError::RangeNotSupported {
                    url: spec.url_redacted.to_string(),
                }),
                ReadShape::From(start) => {
                    if start > 0 {
                        return Err(IoError::RangeNotSupported {
                            url: spec.url_redacted.to_string(),
                        });
                    }
                    if let (Some(cl), Some(limit)) =
                        (head.content_length, spec.max_full_response_len)
                        && cl > limit
                    {
                        return Err(IoError::RangeNotSupported {
                            url: spec.url_redacted.to_string(),
                        });
                    }
                    Ok(ReadDecision::Full)
                }
                ReadShape::Suffix => {
                    if let (Some(cl), Some(limit)) =
                        (head.content_length, spec.max_full_response_len)
                        && cl > limit
                    {
                        return Err(IoError::RangeNotSupported {
                            url: spec.url_redacted.to_string(),
                        });
                    }
                    Ok(ReadDecision::Full)
                }
            }
        }
        206 => {
            if let Some(v) = pinned {
                v.check_headers(spec.url_redacted, etag, last_modified, if_match_sent)?;
            }
            match spec.shape {
                ReadShape::From(start) => {
                    if !validate_content_range_headers(head.content_type, head.content_range, start)
                    {
                        return Err(IoError::RangeNotSupported {
                            url: spec.url_redacted.to_string(),
                        });
                    }
                }
                ReadShape::Suffix => {
                    if is_multipart_byteranges(head.content_type)
                        || !validate_suffix_content_range(head.content_range)
                    {
                        return Err(IoError::RangeNotSupported {
                            url: spec.url_redacted.to_string(),
                        });
                    }
                }
                ReadShape::Whole => {
                    if is_multipart_byteranges(head.content_type) {
                        return Err(IoError::RangeNotSupported {
                            url: spec.url_redacted.to_string(),
                        });
                    }
                }
                ReadShape::UnsupportedRange => {
                    return Err(IoError::RangeNotSupported {
                        url: spec.url_redacted.to_string(),
                    });
                }
            }
            let total = head.content_range.and_then(parse_content_range_total_str);
            Ok(ReadDecision::Partial { total })
        }
        other => Err(IoError::HttpStatus {
            status: other,
            url: spec.url_redacted.to_string(),
        }),
    }
}

/// Compare echoed `ETag` / `Last-Modified` headers from a `200`/`206` revalidation probe
/// against a pinned [`RemoteValidator`].
///
/// - When `pin.etag` is present, an exact echoed `ETag` match is required (never falls back to
///   second-resolution `Last-Modified` if `ETag` is omitted).
/// - When `pin.etag` is absent and `pin.last_modified` is present, requires an exact echoed
///   `Last-Modified` match.
/// - Returns `false` when the pin is empty or the required validator cannot be confirmed equal.
pub fn matches_revalidation(pin: &RemoteValidator, echoes: ValidatorHeaders<'_>) -> bool {
    let etag = non_empty_trimmed(echoes.etag);
    let last_modified = non_empty_trimmed(echoes.last_modified);
    if let Some(exp) = pin.etag.as_deref() {
        return etag == Some(exp);
    }
    if let Some(exp) = pin.last_modified.as_deref() {
        return last_modified == Some(exp);
    }
    false
}

#[cfg(test)]
mod tests;
