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

/// Checked byte extent of a classified HTTP range response (`#3357`).
///
/// Separates:
/// - `Partial`: `206` with an explicit `Content-Range: bytes start-last/total_or_star`.
///   Even when `total` is `None` (`/*`), the server committed to delivering `end_exclusive - start`
///   bytes, so a shorter clean EOF is a framing/truncation error rather than valid EOF.
/// - `OpaqueProbe`: `206` whose `Content-Range` was omitted (e.g., CORS-hidden in browser `fetch()`).
///   If `content_length` is present it sets an exact expected byte count; otherwise clean EOF
///   up to `limit` bytes is treated as valid EOF.
/// - `BoundedFull`: `200 OK` at offset 0 bounded by `limit` (`max_full_response_len`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpanExtent {
    Partial {
        start: u64,
        end_exclusive: u64,
        total: Option<u64>,
    },
    OpaqueProbe {
        start: u64,
        limit: u64,
        content_length: Option<u64>,
    },
    BoundedFull {
        limit: u64,
        content_length: Option<u64>,
    },
}

impl SpanExtent {
    /// Exact expected body byte length when known from `Content-Range` or `Content-Length`.
    #[inline]
    pub const fn expected_body_len(&self) -> Option<u64> {
        match *self {
            Self::Partial {
                start,
                end_exclusive,
                ..
            } => Some(end_exclusive.saturating_sub(start)),
            Self::OpaqueProbe { content_length, .. } | Self::BoundedFull { content_length, .. } => {
                content_length
            }
        }
    }

    /// Maximum legal body byte length for this response.
    #[inline]
    pub const fn max_body_len(&self) -> u64 {
        match *self {
            Self::Partial {
                start,
                end_exclusive,
                ..
            } => end_exclusive.saturating_sub(start),
            Self::OpaqueProbe {
                limit,
                content_length,
                ..
            } => match content_length {
                Some(cl) => cl,
                None => limit,
            },
            Self::BoundedFull {
                limit,
                content_length,
            } => match content_length {
                Some(cl) if cl < limit => cl,
                _ => limit,
            },
        }
    }

    /// Known total object size from response headers, if any.
    #[inline]
    pub const fn total_size(&self) -> Option<u64> {
        match *self {
            Self::Partial { total, .. } => total,
            Self::OpaqueProbe { .. } => None,
            Self::BoundedFull { content_length, .. } => content_length,
        }
    }

    /// Exclusive byte offset strictly before which a completed subrange may be published
    /// while streaming. Slices touching or exceeding this offset must wait for verified EOF.
    #[inline]
    pub const fn strict_early_publish_end(&self) -> Option<u64> {
        match *self {
            Self::Partial { end_exclusive, .. } => Some(end_exclusive),
            Self::OpaqueProbe {
                start,
                content_length: Some(cl),
                ..
            } => start.checked_add(cl),
            Self::OpaqueProbe {
                content_length: None,
                ..
            } => None,
            Self::BoundedFull {
                content_length: Some(cl),
                ..
            } => Some(cl),
            Self::BoundedFull {
                content_length: None,
                ..
            } => None,
        }
    }
}

/// Resolve a classified [`ReadDecision`] and [`ResponseHead`] into a checked [`SpanExtent`]
/// for a coalesced range `[span_start, span_end)`.
pub fn resolve_span_extent(
    decision: ReadDecision,
    head: &ResponseHead<'_>,
    span_start: u64,
    span_end: u64,
    full_limit: u64,
    url: &str,
) -> Result<SpanExtent, IoError> {
    match decision {
        ReadDecision::Partial { total } => {
            if let Some(cr) = head.content_range {
                // `classify_read` already checked the unit, start, content type, and validator.
                let last = cr
                    .split_once('-')
                    .and_then(|(_, rest)| rest.split_once('/'))
                    .filter(|(_, size)| size.trim() == "*" || size.trim().parse::<u64>().is_ok())
                    .and_then(|(last, _)| last.trim().parse::<u64>().ok())
                    .filter(|&last| {
                        last >= span_start && last < total.unwrap_or(span_end).min(span_end)
                    })
                    .ok_or_else(|| {
                        IoError::Transport(format!("inconsistent 206 range for {url}"))
                    })?;
                let len = last - span_start + 1;
                if head.content_length.is_some_and(|n| n != len) {
                    return Err(IoError::Transport(format!(
                        "inconsistent 206 range for {url}"
                    )));
                }
                Ok(SpanExtent::Partial {
                    start: span_start,
                    end_exclusive: last + 1,
                    total,
                })
            } else {
                let limit = span_end.saturating_sub(span_start);
                if head.content_length.is_some_and(|cl| cl > limit) {
                    return Err(IoError::Transport(format!(
                        "inconsistent 206 range for {url}"
                    )));
                }
                Ok(SpanExtent::OpaqueProbe {
                    start: span_start,
                    limit,
                    content_length: head.content_length,
                })
            }
        }
        ReadDecision::Full => {
            if span_start != 0 {
                return Err(IoError::RangeNotSupported {
                    url: url.to_string(),
                });
            }
            if head.content_length.is_some_and(|cl| cl > full_limit) {
                return Err(IoError::RangeNotSupported {
                    url: url.to_string(),
                });
            }
            Ok(SpanExtent::BoundedFull {
                limit: full_limit,
                content_length: head.content_length,
            })
        }
        ReadDecision::Unsatisfiable => Err(IoError::HttpStatus {
            status: 416,
            url: url.to_string(),
        }),
        ReadDecision::Retryable => Err(IoError::Transport(format!(
            "unexpected retryable response for {url}"
        ))),
    }
}

/// Sticky publication history for a coalesced span flight (`#3357`).
///
/// Never resets across retries so an unpinned retry cannot mix object revisions after a
/// prefix waiter has already received bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PublishHistory {
    Unpublished,
    PrefixDelivered,
}

/// Explicit lifecycle phase of a coalesced span flight (`#3357`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpanPhase {
    Pending,
    Receiving {
        attempt: u32,
        history: PublishHistory,
    },
    Retrying {
        history: PublishHistory,
    },
    Closed,
}

/// Verified framing result produced by [`SpanProtocol::on_eof`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EofOutcome {
    /// Verified exclusive byte offset reached by the response body.
    pub verified_end: u64,
    /// Object total size if known from `Content-Range` or a complete `200` body.
    pub total_size: Option<u64>,
    /// Whether short slices beyond `verified_end` are valid clean EOF (only true for
    /// opaque CORS probes without `Content-Range`/`Content-Length` or complete `200` bodies).
    pub allow_short_eof: bool,
}

/// Transport-independent range-coalescing protocol reducer shared by native and WASM (`#3357`).
///
/// Holds no Tokio primitives, JS values, or byte buffers; callers keep lock/waker/abort
/// mechanics local while delegating framing, early-publish gating, retry eligibility, and
/// EOF verification to this state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpanProtocol {
    span_start: u64,
    phase: SpanPhase,
    extent: Option<SpanExtent>,
    received: u64,
    pinned_strong_etag: bool,
}

impl SpanProtocol {
    /// Create a new protocol reducer in [`SpanPhase::Pending`].
    #[inline]
    pub fn new(span_start: u64, validator: Option<&RemoteValidator>) -> Self {
        Self {
            span_start,
            phase: SpanPhase::Pending,
            extent: None,
            received: 0,
            pinned_strong_etag: validator.and_then(RemoteValidator::strong_etag).is_some(),
        }
    }

    #[inline]
    pub const fn phase(&self) -> SpanPhase {
        self.phase
    }

    #[inline]
    pub const fn extent(&self) -> Option<SpanExtent> {
        self.extent
    }

    #[inline]
    pub const fn received(&self) -> u64 {
        self.received
    }

    #[inline]
    pub const fn history(&self) -> PublishHistory {
        match self.phase {
            SpanPhase::Pending | SpanPhase::Closed => PublishHistory::Unpublished,
            SpanPhase::Receiving { history, .. } | SpanPhase::Retrying { history } => history,
        }
    }

    #[inline]
    pub const fn is_closed(&self) -> bool {
        matches!(self.phase, SpanPhase::Closed)
    }

    /// Record validated response headers and enter [`SpanPhase::Receiving`].
    pub fn on_headers(&mut self, extent: SpanExtent) {
        let (attempt, history) = match self.phase {
            SpanPhase::Pending => (1, PublishHistory::Unpublished),
            SpanPhase::Retrying { history } => (2, history),
            SpanPhase::Receiving { attempt, history } => (attempt, history),
            SpanPhase::Closed => return,
        };
        self.phase = SpanPhase::Receiving { attempt, history };
        self.extent = Some(extent);
        self.received = 0;
    }

    /// Advance the received byte count and reject responses that exceed their checked extent.
    pub fn on_chunk(&mut self, chunk_len: u64, url: &str) -> Result<(), IoError> {
        let Some(extent) = self.extent else {
            return Err(IoError::Transport(format!(
                "received body chunk before headers for {url}"
            )));
        };
        let next = self.received.saturating_add(chunk_len);
        self.received = next;
        match extent {
            SpanExtent::Partial {
                start,
                end_exclusive,
                ..
            } => {
                let expected = end_exclusive.saturating_sub(start);
                if next > expected {
                    return Err(IoError::Transport(format!(
                        "206 body length mismatch for {url}: expected {expected} bytes, received {next}"
                    )));
                }
            }
            SpanExtent::OpaqueProbe {
                limit,
                content_length,
                ..
            } => {
                let max_len = content_length.unwrap_or(limit);
                if next > max_len {
                    return Err(IoError::Transport(format!(
                        "206 body length mismatch for {url}: expected at most {max_len} bytes, received {next}"
                    )));
                }
            }
            SpanExtent::BoundedFull {
                limit,
                content_length,
            } => {
                if next > limit {
                    return Err(IoError::RangeNotSupported {
                        url: url.to_string(),
                    });
                }
                if let Some(cl) = content_length
                    && next > cl
                {
                    return Err(IoError::Transport(format!(
                        "200 body length mismatch for {url}: expected {cl} bytes, received {next}"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Returns `true` if `[offset, offset + len)` has arrived AND lies strictly before the
    /// response's terminal byte so it may be published before EOF verification completes.
    #[inline]
    pub fn can_publish_slice(&self, offset: u64, len: u64) -> bool {
        let Some(extent) = self.extent else {
            return false;
        };
        let Some(strict_end) = extent.strict_early_publish_end() else {
            return false;
        };
        let Some(slice_end) = offset.checked_add(len) else {
            return false;
        };
        let arrived_end = self.span_start.saturating_add(self.received);
        offset >= self.span_start && slice_end <= arrived_end && slice_end < strict_end
    }

    /// Record that at least one waiter received a prefix slice from this flight.
    #[inline]
    pub fn mark_prefix_delivered(&mut self) {
        if let SpanPhase::Receiving { history, .. } = &mut self.phase {
            *history = PublishHistory::PrefixDelivered;
        }
    }

    /// Attempt to reset the stream for a retry. Preserves sticky [`PublishHistory`] and
    /// refuses retry after [`PublishHistory::PrefixDelivered`] unless pinned by a single
    /// strong `ETag`.
    pub fn begin_retry(&mut self) -> bool {
        let history = match self.phase {
            SpanPhase::Pending => PublishHistory::Unpublished,
            SpanPhase::Receiving { history, .. } | SpanPhase::Retrying { history } => history,
            SpanPhase::Closed => return false,
        };
        if history == PublishHistory::PrefixDelivered && !self.pinned_strong_etag {
            return false;
        }
        self.phase = SpanPhase::Retrying { history };
        self.extent = None;
        self.received = 0;
        true
    }

    /// Verify framing on clean stream EOF and transition to [`SpanPhase::Closed`].
    pub fn on_eof(&mut self, url: &str) -> Result<EofOutcome, IoError> {
        let extent = self.extent;
        let received = self.received;
        self.phase = SpanPhase::Closed;
        let Some(extent) = extent else {
            return Err(IoError::Transport(format!(
                "stream ended before headers for {url}"
            )));
        };
        match extent {
            SpanExtent::Partial {
                start,
                end_exclusive,
                total,
            } => {
                let expected = end_exclusive.saturating_sub(start);
                if received != expected {
                    return Err(IoError::Transport(format!(
                        "206 body length mismatch for {url}: expected {expected} bytes, received {received}"
                    )));
                }
                Ok(EofOutcome {
                    verified_end: end_exclusive,
                    total_size: total,
                    allow_short_eof: false,
                })
            }
            SpanExtent::OpaqueProbe {
                start,
                content_length,
                ..
            } => {
                if let Some(cl) = content_length
                    && received != cl
                {
                    return Err(IoError::Transport(format!(
                        "206 body length mismatch for {url}: expected {cl} bytes, received {received}"
                    )));
                }
                // Once `content_length` (if visible) matches `received` exactly, a shorter body
                // than the requested range represents a valid CORS-hidden EOF-clipped response.
                Ok(EofOutcome {
                    verified_end: start.saturating_add(received),
                    total_size: None,
                    allow_short_eof: true,
                })
            }
            SpanExtent::BoundedFull {
                limit,
                content_length,
            } => {
                if received > limit {
                    return Err(IoError::RangeNotSupported {
                        url: url.to_string(),
                    });
                }
                if let Some(cl) = content_length
                    && received != cl
                {
                    return Err(IoError::Transport(format!(
                        "200 body length mismatch for {url}: expected {cl} bytes, received {received}"
                    )));
                }
                Ok(EofOutcome {
                    verified_end: received,
                    total_size: Some(received),
                    allow_short_eof: true,
                })
            }
        }
    }

    /// Mark the flight closed (e.g., on cancellation or fatal error).
    #[inline]
    pub fn close(&mut self) {
        self.phase = SpanPhase::Closed;
    }
}

#[cfg(test)]
mod tests;
