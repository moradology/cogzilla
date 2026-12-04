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
fn is_multipart_byteranges(content_type: Option<&str>) -> bool {
    content_type
        .is_some_and(|s| s.trim_start().to_ascii_lowercase().starts_with("multipart/byteranges"))
}

/// Classify an HTTP GET response head against `spec`.
///
/// Key invariants enforced uniformly across all transports:
/// 1. Transient statuses (`429`, `500`, `502`, `503`, `504`) return [`ReadDecision::Retryable`].
/// 2. `412 Precondition Failed` with a pinned validator returns [`IoError::SourceChanged`].
/// 3. `416 Range Not Satisfiable` with a pinned validator runs fail-closed
///    [`RemoteValidator::check_headers`] (`if_match_sent = false`) so a shrunk/rotated object
///    surfaces [`IoError::SourceChanged`] instead of silently returning `416` or empty bytes;
///    otherwise returns [`ReadDecision::Unsatisfiable`].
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
                v.check_headers(spec.url_redacted, etag, last_modified, false)?;
            }
            Ok(ReadDecision::Unsatisfiable)
        }
        200 => {
            if let Some(v) = pinned {
                let empty_body = head.content_length == Some(0);
                if !(empty_body && etag.is_none() && last_modified.is_none()) {
                    v.check_headers(spec.url_redacted, etag, last_modified, if_match_sent)?;
                }
            }
            match spec.shape {
                ReadShape::Whole => Ok(ReadDecision::Full),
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
                let empty_body = head.content_length == Some(0);
                if !(empty_body && etag.is_none() && last_modified.is_none()) {
                    v.check_headers(spec.url_redacted, etag, last_modified, if_match_sent)?;
                }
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
                ReadShape::Suffix | ReadShape::Whole => {
                    if is_multipart_byteranges(head.content_type) {
                        return Err(IoError::RangeNotSupported {
                            url: spec.url_redacted.to_string(),
                        });
                    }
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
/// - When both `pin.etag` and `echoes.etag` are present, `ETag` is authoritative (exact match
///   required; a disagreeing `ETag` returns `false` even if `Last-Modified` is unchanged).
/// - Otherwise falls back to an exact `Last-Modified` comparison when both are present.
/// - Returns `false` when the pin is empty or neither token confirms equality.
pub fn matches_revalidation(pin: &RemoteValidator, echoes: ValidatorHeaders<'_>) -> bool {
    let etag = non_empty_trimmed(echoes.etag);
    let last_modified = non_empty_trimmed(echoes.last_modified);
    match (pin.etag.as_deref(), etag) {
        (Some(exp), Some(got)) => exp == got,
        _ => match (pin.last_modified.as_deref(), last_modified) {
            (Some(exp), Some(got)) => exp == got,
            _ => false,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const URL: &str = "https://example.com/scene.tif";

    fn strong_pin() -> RemoteValidator {
        RemoteValidator {
            etag: Some("\"v1\"".to_string()),
            last_modified: Some("Mon, 01 Jan 2024 00:00:00 GMT".to_string()),
        }
    }

    fn weak_pin() -> RemoteValidator {
        RemoteValidator {
            etag: Some("W/\"v1\"".to_string()),
            last_modified: None,
        }
    }

    fn lm_only_pin() -> RemoteValidator {
        RemoteValidator {
            etag: None,
            last_modified: Some("Mon, 01 Jan 2024 00:00:00 GMT".to_string()),
        }
    }

    #[test]
    fn retryable_statuses_return_retryable() {
        for status in [429, 500, 502, 503, 504] {
            let spec = ReadSpec {
                url_redacted: URL,
                shape: ReadShape::From(0),
                pin: PinPolicy::IfMatchWhenStrong(None),
                max_full_response_len: Some(1024),
            };
            let head = ResponseHead {
                status,
                content_length: None,
                content_type: None,
                content_range: None,
                validators: ValidatorHeaders::default(),
            };
            assert_eq!(classify_read(&spec, &head).unwrap(), ReadDecision::Retryable);
        }
    }

    #[test]
    fn status_412_depends_on_pin_presence() {
        let pin = strong_pin();
        let head = ResponseHead {
            status: 412,
            content_length: Some(0),
            content_type: None,
            content_range: None,
            validators: ValidatorHeaders::default(),
        };
        let pinned_spec = ReadSpec {
            url_redacted: URL,
            shape: ReadShape::From(0),
            pin: PinPolicy::IfMatchWhenStrong(Some(&pin)),
            max_full_response_len: None,
        };
        assert!(matches!(
            classify_read(&pinned_spec, &head),
            Err(IoError::SourceChanged { url }) if url == URL
        ));

        let unpinned_spec = ReadSpec {
            pin: PinPolicy::VerifyEcho(None),
            ..pinned_spec
        };
        assert!(matches!(
            classify_read(&unpinned_spec, &head),
            Err(IoError::HttpStatus { status: 412, url }) if url == URL
        ));
    }

    #[test]
    fn status_416_unpinned_and_matching_pin_return_unsatisfiable() {
        let pin = strong_pin();
        let unpinned = ReadSpec {
            url_redacted: URL,
            shape: ReadShape::From(4096),
            pin: PinPolicy::IfMatchWhenStrong(None),
            max_full_response_len: None,
        };
        let bare_416 = ResponseHead {
            status: 416,
            content_length: Some(0),
            content_type: None,
            content_range: Some("bytes */1024"),
            validators: ValidatorHeaders::default(),
        };
        assert_eq!(
            classify_read(&unpinned, &bare_416).unwrap(),
            ReadDecision::Unsatisfiable
        );

        let matching_416 = ResponseHead {
            validators: ValidatorHeaders {
                etag: Some("\"v1\""),
                last_modified: Some("Mon, 01 Jan 2024 00:00:00 GMT"),
            },
            ..bare_416
        };
        for pin_policy in [
            PinPolicy::IfMatchWhenStrong(Some(&pin)),
            PinPolicy::VerifyEcho(Some(&pin)),
        ] {
            let spec = ReadSpec {
                pin: pin_policy,
                ..unpinned
            };
            assert_eq!(
                classify_read(&spec, &matching_416).unwrap(),
                ReadDecision::Unsatisfiable
            );
        }
    }

    #[test]
    fn status_416_with_changed_or_missing_validator_surfaces_source_changed() {
        let pin = strong_pin();
        let changed_416 = ResponseHead {
            status: 416,
            content_length: Some(0),
            content_type: None,
            content_range: Some("bytes */128"),
            validators: ValidatorHeaders {
                etag: Some("\"v2\""),
                last_modified: Some("Mon, 01 Jan 2024 00:00:00 GMT"),
            },
        };
        let missing_416 = ResponseHead {
            validators: ValidatorHeaders::default(),
            ..changed_416
        };
        for pin_policy in [
            PinPolicy::IfMatchWhenStrong(Some(&pin)),
            PinPolicy::VerifyEcho(Some(&pin)),
        ] {
            let spec = ReadSpec {
                url_redacted: URL,
                shape: ReadShape::From(4096),
                pin: pin_policy,
                max_full_response_len: None,
            };
            assert!(matches!(
                classify_read(&spec, &changed_416),
                Err(IoError::SourceChanged { .. })
            ));
            assert!(matches!(
                classify_read(&spec, &missing_416),
                Err(IoError::SourceChanged { .. })
            ));
        }
    }

    #[test]
    fn pin_check_runs_before_shape_check_on_200_and_206() {
        let pin = strong_pin();
        // 200 OK on non-zero start WITH stale ETag -> SourceChanged (not RangeNotSupported).
        let spec = ReadSpec {
            url_redacted: URL,
            shape: ReadShape::From(4096),
            pin: PinPolicy::IfMatchWhenStrong(Some(&pin)),
            max_full_response_len: Some(1024),
        };
        let stale_200 = ResponseHead {
            status: 200,
            content_length: Some(8192),
            content_type: None,
            content_range: None,
            validators: ValidatorHeaders {
                etag: Some("\"v2\""),
                last_modified: None,
            },
        };
        assert!(matches!(
            classify_read(&spec, &stale_200),
            Err(IoError::SourceChanged { .. })
        ));

        // 206 with misaligned Content-Range AND stale ETag -> SourceChanged (not RangeNotSupported).
        let stale_206 = ResponseHead {
            status: 206,
            content_length: Some(1024),
            content_type: Some("multipart/byteranges; boundary=abc"),
            content_range: Some("bytes 0-1023/8192"),
            validators: ValidatorHeaders {
                etag: Some("\"v2\""),
                last_modified: None,
            },
        };
        assert!(matches!(
            classify_read(&spec, &stale_206),
            Err(IoError::SourceChanged { .. })
        ));
    }

    #[test]
    fn pin_policies_handle_missing_echo_on_206_differently() {
        let strong = strong_pin();
        let weak = weak_pin();
        let lm_only = lm_only_pin();
        let no_echo_206 = ResponseHead {
            status: 206,
            content_length: Some(512),
            content_type: Some("image/tiff"),
            content_range: Some("bytes 0-511/4096"),
            validators: ValidatorHeaders::default(),
        };

        // IfMatchWhenStrong + strong ETag: If-Match was sent, so omitted echo is allowed.
        let spec_if_match = ReadSpec {
            url_redacted: URL,
            shape: ReadShape::From(0),
            pin: PinPolicy::IfMatchWhenStrong(Some(&strong)),
            max_full_response_len: None,
        };
        assert_eq!(
            classify_read(&spec_if_match, &no_echo_206).unwrap(),
            ReadDecision::Partial { total: Some(4096) }
        );

        // VerifyEcho + strong ETag: no If-Match sent -> missing echo fails closed.
        let spec_verify_echo = ReadSpec {
            pin: PinPolicy::VerifyEcho(Some(&strong)),
            ..spec_if_match
        };
        assert!(matches!(
            classify_read(&spec_verify_echo, &no_echo_206),
            Err(IoError::SourceChanged { .. })
        ));

        // IfMatchWhenStrong + weak ETag or LM-only: If-Match NOT sent -> missing echo fails closed.
        for pin in [&weak, &lm_only] {
            let spec = ReadSpec {
                pin: PinPolicy::IfMatchWhenStrong(Some(pin)),
                ..spec_if_match
            };
            assert!(matches!(
                classify_read(&spec, &no_echo_206),
                Err(IoError::SourceChanged { .. })
            ));
        }
    }

    #[test]
    fn status_200_shape_and_length_rules() {
        // Whole allows any length (body cap is enforced by caller as ResponseTooLarge).
        let whole_spec = ReadSpec {
            url_redacted: URL,
            shape: ReadShape::Whole,
            pin: PinPolicy::IfMatchWhenStrong(None),
            max_full_response_len: Some(100),
        };
        let big_200 = ResponseHead {
            status: 200,
            content_length: Some(10_000),
            content_type: None,
            content_range: None,
            validators: ValidatorHeaders::default(),
        };
        assert_eq!(
            classify_read(&whole_spec, &big_200).unwrap(),
            ReadDecision::Full
        );

        // From(0) with CL <= limit -> Full; CL > limit -> RangeNotSupported.
        let from0_spec = ReadSpec {
            shape: ReadShape::From(0),
            max_full_response_len: Some(1024),
            ..whole_spec
        };
        let small_200 = ResponseHead {
            content_length: Some(1024),
            ..big_200
        };
        assert_eq!(
            classify_read(&from0_spec, &small_200).unwrap(),
            ReadDecision::Full
        );
        assert!(matches!(
            classify_read(&from0_spec, &big_200),
            Err(IoError::RangeNotSupported { .. })
        ));

        // From(1) -> always RangeNotSupported on 200.
        let from1_spec = ReadSpec {
            shape: ReadShape::From(1),
            ..from0_spec
        };
        assert!(matches!(
            classify_read(&from1_spec, &small_200),
            Err(IoError::RangeNotSupported { .. })
        ));

        // Suffix: CL <= limit -> Full; CL > limit -> RangeNotSupported.
        let suffix_spec = ReadSpec {
            shape: ReadShape::Suffix,
            max_full_response_len: Some(1024),
            ..whole_spec
        };
        assert_eq!(
            classify_read(&suffix_spec, &small_200).unwrap(),
            ReadDecision::Full
        );
        assert!(matches!(
            classify_read(&suffix_spec, &big_200),
            Err(IoError::RangeNotSupported { .. })
        ));
    }

    #[test]
    fn status_206_validates_content_range_and_rejects_multipart() {
        let from_spec = ReadSpec {
            url_redacted: URL,
            shape: ReadShape::From(1024),
            pin: PinPolicy::VerifyEcho(None),
            max_full_response_len: None,
        };
        let ok_206 = ResponseHead {
            status: 206,
            content_length: Some(512),
            content_type: Some("application/octet-stream"),
            content_range: Some("bytes 1024-1535/8192"),
            validators: ValidatorHeaders::default(),
        };
        assert_eq!(
            classify_read(&from_spec, &ok_206).unwrap(),
            ReadDecision::Partial { total: Some(8192) }
        );

        let unknown_total_206 = ResponseHead {
            content_range: Some("bytes 1024-1535/*"),
            ..ok_206
        };
        assert_eq!(
            classify_read(&from_spec, &unknown_total_206).unwrap(),
            ReadDecision::Partial { total: None }
        );

        let wrong_start_206 = ResponseHead {
            content_range: Some("bytes 0-511/8192"),
            ..ok_206
        };
        assert!(matches!(
            classify_read(&from_spec, &wrong_start_206),
            Err(IoError::RangeNotSupported { .. })
        ));

        let multipart_206 = ResponseHead {
            content_type: Some("  MULTIPART/BYTERANGES; boundary=xyz"),
            ..ok_206
        };
        assert!(matches!(
            classify_read(&from_spec, &multipart_206),
            Err(IoError::RangeNotSupported { .. })
        ));

        let suffix_spec = ReadSpec {
            shape: ReadShape::Suffix,
            ..from_spec
        };
        assert_eq!(
            classify_read(&suffix_spec, &ok_206).unwrap(),
            ReadDecision::Partial { total: Some(8192) }
        );
        assert!(matches!(
            classify_read(&suffix_spec, &multipart_206),
            Err(IoError::RangeNotSupported { .. })
        ));
    }

    #[test]
    fn terminal_error_statuses_return_http_status() {
        let spec = ReadSpec {
            url_redacted: URL,
            shape: ReadShape::Whole,
            pin: PinPolicy::IfMatchWhenStrong(None),
            max_full_response_len: None,
        };
        for status in [400, 401, 403, 404, 405, 501] {
            let head = ResponseHead {
                status,
                content_length: None,
                content_type: None,
                content_range: None,
                validators: ValidatorHeaders::default(),
            };
            assert!(matches!(
                classify_read(&spec, &head),
                Err(IoError::HttpStatus { status: s, url }) if s == status && url == URL
            ));
        }
    }

    #[test]
    fn matches_revalidation_matrix() {
        let both = strong_pin();
        let lm_only = lm_only_pin();
        let empty = RemoteValidator::default();

        // Matching ETag wins even if LM differs.
        assert!(matches_revalidation(
            &both,
            ValidatorHeaders {
                etag: Some(" \"v1\" "),
                last_modified: Some("Tue, 02 Jan 2024 00:00:00 GMT"),
            }
        ));
        // Disagreeing ETag fails even if LM matches (1-second LM granularity).
        assert!(!matches_revalidation(
            &both,
            ValidatorHeaders {
                etag: Some("\"v2\""),
                last_modified: Some("Mon, 01 Jan 2024 00:00:00 GMT"),
            }
        ));
        // Missing echoed ETag falls back to matching LM.
        assert!(matches_revalidation(
            &both,
            ValidatorHeaders {
                etag: Some("   "),
                last_modified: Some("Mon, 01 Jan 2024 00:00:00 GMT"),
            }
        ));
        // LM-only matches exact LM, rejects changed/missing LM.
        assert!(matches_revalidation(
            &lm_only,
            ValidatorHeaders {
                etag: Some("\"v9\""),
                last_modified: Some("Mon, 01 Jan 2024 00:00:00 GMT"),
            }
        ));
        assert!(!matches_revalidation(
            &lm_only,
            ValidatorHeaders {
                etag: None,
                last_modified: Some("Tue, 02 Jan 2024 00:00:00 GMT"),
            }
        ));
        assert!(!matches_revalidation(
            &lm_only,
            ValidatorHeaders::default()
        ));
        // Empty pin never matches.
        assert!(!matches_revalidation(
            &empty,
            ValidatorHeaders {
                etag: Some("\"v1\""),
                last_modified: Some("Mon, 01 Jan 2024 00:00:00 GMT"),
            }
        ));
    }
}
