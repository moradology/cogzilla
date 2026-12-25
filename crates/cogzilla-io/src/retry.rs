//! Unified ranged-read & whole-object HTTP retry pipeline for all remote backends (#429).
//!
//! One definition of:
//! - `GDAL_HTTP_MAX_RETRY` parsing ([`RetryPolicy`])
//! - `AimdLimiter` permit acquisition, throttle, and success signaling
//! - `IoMetrics::remote_range_requests` (counted once per upstream attempt, uniformly across
//!   HTTP, S3, GCS, and Azure) and `IoMetrics::remote_bytes_fetched`
//! - Transient transport & `429`/`5xx` retries honoring `Retry-After`
//! - `Range` / `Content-Range` / `If-Match` / ETag / `Last-Modified` validation
//! - Streaming byte-cap body reads via `read_response_capped`

use std::sync::atomic::Ordering;
use std::time::Duration;

use bytes::Bytes;

use crate::error::{IoError, IoMetrics, RangeResponse, RemoteValidator, io_error_from_reqwest};
use crate::limiter::{AimdLimiter, AimdPermit};
use crate::range_classify::{
    PinPolicy, ReadDecision, ReadShape, ReadSpec, ResponseHead, ValidatorHeaders, classify_read,
};

pub use crate::range_classify::is_retryable_status;

/// Extract owned `ETag` and `Last-Modified` header strings (trimmed, non-empty) from a response.
pub(crate) fn extract_reqwest_validators(
    resp: &reqwest::Response,
) -> (Option<String>, Option<String>) {
    let etag = resp
        .headers()
        .get("etag")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let last_modified = resp
        .headers()
        .get("last-modified")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    (etag, last_modified)
}

/// Build a [`ResponseHead`] borrowing from `resp` and pre-extracted validators.
/// Non-UTF-8 `Content-Type` / `Content-Range` headers are mapped to invalid sentinels so `206`
/// classification fails closed with [`IoError::RangeNotSupported`].
pub(crate) fn reqwest_response_head<'a>(
    resp: &'a reqwest::Response,
    etag: Option<&'a str>,
    last_modified: Option<&'a str>,
) -> ResponseHead<'a> {
    let content_type = match resp.headers().get(reqwest::header::CONTENT_TYPE) {
        Some(v) => match v.to_str() {
            Ok(s) => Some(s),
            Err(_) => Some("multipart/byteranges"),
        },
        None => None,
    };
    let content_range = match resp.headers().get(reqwest::header::CONTENT_RANGE) {
        Some(v) => match v.to_str() {
            Ok(s) => Some(s),
            Err(_) => Some(""),
        },
        None => None,
    };
    ResponseHead {
        status: resp.status().as_u16(),
        content_length: resp.content_length(),
        content_type,
        content_range,
        validators: ValidatorHeaders {
            etag,
            last_modified,
        },
    }
}

/// Check whether an HTTP error response indicates explicit upstream rate-limiting / backpressure
/// that should shrink the per-origin AIMD concurrency limit.
///
/// Only explicit throttling signals shrink the concurrency limit:
/// - `429 Too Many Requests`
/// - `503 Service Unavailable` accompanied by a `Retry-After` header
///
/// Generic origin failures (`500`, `502`, `504`, or bare `503` without `Retry-After`) are still
/// retried per [`is_retryable_status`], but release their permit neutrally without throttling.
#[inline]
pub fn is_throttle_response(status: u16, has_retry_after: bool) -> bool {
    status == 429 || (status == 503 && has_retry_after)
}

#[inline]
pub(crate) fn deadline_exceeded_error(deadline: Duration, url: &str) -> IoError {
    IoError::UpstreamTimeout(format!(
        "upstream fetch exceeded total deadline of {:.2}s for {url}",
        deadline.as_secs_f64()
    ))
}

/// Sleep `delay` before a retry attempt if there is still time remaining before `overall_deadline`.
/// Returns `false` immediately (without sleeping) if the backoff would exceed `overall_deadline`.
pub(crate) async fn sleep_before_retry(
    delay: Duration,
    overall_deadline: tokio::time::Instant,
) -> bool {
    let now = tokio::time::Instant::now();
    if now >= overall_deadline || overall_deadline.saturating_duration_since(now) <= delay {
        return false;
    }
    tokio::time::sleep(delay).await;
    true
}

/// Transport-level failures worth retrying for an idempotent (ranged) `GET`: connect/read timeouts,
/// connections dropped before or during the response, and truncated or undecodable bodies.
pub fn is_retryable_transport_error(e: &reqwest::Error) -> bool {
    e.is_timeout() || e.is_connect() || e.is_request() || e.is_body() || e.is_decode()
}

/// Compute exponential backoff delay with deterministic jitter (100ms -> 250ms -> 600ms...).
pub fn retry_backoff_duration(attempt: u32, retry_after_secs: Option<u64>) -> Duration {
    if let Some(secs) = retry_after_secs {
        return Duration::from_secs(secs.min(10));
    }
    let base_ms = 100u64.saturating_mul(1u64 << attempt.min(5));
    // Lightweight jitter from current subsec nanos
    let jitter = (time::OffsetDateTime::now_utc().nanosecond() as u64) % 50;
    Duration::from_millis((base_ms + jitter).min(4000))
}

/// Stream at most `max_bytes` wire bytes. Content decoding depends on the request shape.
#[doc(hidden)]
pub async fn read_response_capped(
    mut resp: reqwest::Response,
    max_bytes: usize,
) -> Result<Bytes, IoError> {
    if let Some(cl) = resp.content_length()
        && cl > max_bytes as u64
    {
        return Err(IoError::ResponseTooLarge {
            limit: max_bytes,
            actual: Some(cl),
        });
    }
    let init = resp
        .content_length()
        .map(|n| (n as usize).min(max_bytes).min(1024 * 1024))
        .unwrap_or(0);
    let mut out = bytes::BytesMut::with_capacity(init);
    while let Some(chunk) = resp
        .chunk()
        .await
        .map_err(|e| IoError::Http(e.without_url()))?
    {
        if out.len().saturating_add(chunk.len()) > max_bytes {
            return Err(IoError::ResponseTooLarge {
                limit: max_bytes,
                actual: None,
            });
        }
        out.extend_from_slice(&chunk);
    }
    Ok(out.freeze())
}

/// Environment variable configuring transient HTTP retry attempts.
pub const GDAL_HTTP_MAX_RETRY_ENV: &str = "GDAL_HTTP_MAX_RETRY";
/// Standard default retry count across HTTP, S3, GCS, and Azure backends.
pub const DEFAULT_MAX_RETRIES: u32 = 3;
/// Hard ceiling on retry attempts.
pub const MAX_RETRIES_CAP: u32 = 10;

/// Retry policy parsed from `GDAL_HTTP_MAX_RETRY` (clamped to `0..=10`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetryPolicy {
    pub max_retries: u32,
}

impl RetryPolicy {
    /// Parse `GDAL_HTTP_MAX_RETRY` (falling back to `fallback_var`, e.g. `AWS_MAX_ATTEMPTS`,
    /// when unset or empty) from an arbitrary lookup function, clamping to [`MAX_RETRIES_CAP`].
    /// Logs a warning on non-empty unparseable values and falls back to `default_retries`.
    pub fn from_lookup_with_fallback(
        get: &dyn Fn(&str) -> Option<String>,
        fallback_var: Option<&'static str>,
        default_retries: u32,
    ) -> Self {
        let primary = get(GDAL_HTTP_MAX_RETRY_ENV)
            .filter(|v| !v.trim().is_empty())
            .map(|v| (GDAL_HTTP_MAX_RETRY_ENV, v));
        let chosen = primary.or_else(|| {
            fallback_var.and_then(|var| get(var).filter(|v| !v.trim().is_empty()).map(|v| (var, v)))
        });
        let max_retries = match chosen {
            Some((var, raw)) => match raw.trim().parse::<u32>() {
                Ok(attempts) if var == "AWS_MAX_ATTEMPTS" => {
                    attempts.checked_sub(1).unwrap_or_else(|| {
                        eprintln!("cogzilla-io: warning: {var}=0 ignored (expected at least one attempt; using default {default_retries})");
                        default_retries
                    })
                }
                Ok(v) => v,
                Err(_) => {
                    eprintln!(
                        "cogzilla-io: warning: {var}={raw:?} ignored (expected non-negative integer; using default {default_retries})"
                    );
                    default_retries
                }
            },
            None => default_retries,
        };
        Self {
            max_retries: max_retries.min(MAX_RETRIES_CAP),
        }
    }

    /// Parse `GDAL_HTTP_MAX_RETRY` with the given fallback default (clamped to `10`).
    pub fn from_env_with_default(default_retries: u32) -> Self {
        Self::from_lookup_with_fallback(&|k| std::env::var(k).ok(), None, default_retries)
    }

    /// Standard default (`3`, matching `GDAL_HTTP_MAX_RETRY`).
    pub fn from_env() -> Self {
        Self::from_env_with_default(DEFAULT_MAX_RETRIES)
    }

    /// S3 retry policy reading `GDAL_HTTP_MAX_RETRY` with fallback to `AWS_MAX_ATTEMPTS`
    /// (total attempts including the initial request). Defaults to 3 retries, capped at 10.
    pub fn from_env_s3() -> Self {
        Self::from_lookup_with_fallback(
            &|k| std::env::var(k).ok(),
            Some("AWS_MAX_ATTEMPTS"),
            DEFAULT_MAX_RETRIES,
        )
    }

    /// Process-wide default retry policy parsed once from `GDAL_HTTP_MAX_RETRY`.
    pub fn global() -> Self {
        static POLICY: std::sync::OnceLock<RetryPolicy> = std::sync::OnceLock::new();
        *POLICY.get_or_init(Self::from_env)
    }
}

/// Options governing a single unified GET execution through [`execute_get_with_retry`].
pub(crate) struct FetchSpec<'a> {
    /// When `Some((start, end))`, validate HTTP 200 vs 206 and `Content-Range` start.
    pub range: Option<(u64, u64)>,
    /// Hard streaming body cap in bytes (if `None` and `range` is `Some`, defaults to
    /// `(end - start).min(64 MiB)`).
    pub max_bytes: Option<usize>,
    /// Optional ETag / Last-Modified freshness validator (used by `RemoteHttp`).
    pub validator: Option<&'a RemoteValidator>,
    /// Retry limit.
    pub max_retries: u32,
}

pub(crate) enum AttemptError {
    Fail(IoError),
    Backoff(Duration, IoError),
}

impl From<IoError> for AttemptError {
    fn from(error: IoError) -> Self {
        Self::Fail(error)
    }
}

impl AttemptError {
    pub(crate) async fn retry(
        self,
        attempt: u32,
        max_retries: u32,
        deadline: tokio::time::Instant,
    ) -> Result<(), IoError> {
        match self {
            Self::Backoff(delay, _)
                if attempt < max_retries && sleep_before_retry(delay, deadline).await =>
            {
                Ok(())
            }
            Self::Fail(error) | Self::Backoff(_, error) => Err(error),
        }
    }
}

fn transport_error(
    e: reqwest::Error,
    permit: Option<AimdPermit<'_>>,
    attempt: u32,
) -> AttemptError {
    if let Some(p) = permit
        && e.is_timeout()
    {
        p.on_throttle();
    }
    let retryable = is_retryable_transport_error(&e);
    let error = io_error_from_reqwest(e);
    if retryable {
        AttemptError::Backoff(retry_backoff_duration(attempt, None), error)
    } else {
        AttemptError::Fail(error)
    }
}

pub(crate) async fn send_with_deadline<'a>(
    req: reqwest::RequestBuilder,
    permit: Option<AimdPermit<'a>>,
    ctx: &AttemptContext<'_>,
) -> Result<(reqwest::Response, Option<AimdPermit<'a>>), AttemptError> {
    match tokio::time::timeout_at(ctx.overall_deadline, req.send()).await {
        Ok(Ok(resp)) => Ok((resp, permit)),
        Ok(Err(e)) => Err(transport_error(e, permit, ctx.attempt)),
        Err(_) => {
            if let Some(p) = permit {
                p.on_throttle();
            }
            Err(deadline_exceeded_error(ctx.fetch_deadline, &ctx.redacted_url).into())
        }
    }
}

fn retryable_status_error(
    resp: reqwest::Response,
    permit: Option<AimdPermit<'_>>,
    ctx: AttemptContext<'_>,
) -> AttemptError {
    let status = resp.status().as_u16();
    let header = resp.headers().get(reqwest::header::RETRY_AFTER);
    let throttle = is_throttle_response(status, header.is_some());
    let retry_after = header
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse().ok());
    // Release the unread response before the origin permit (#1666).
    drop(resp);
    if let Some(p) = permit
        && throttle
    {
        p.on_throttle();
    }
    AttemptError::Backoff(
        retry_backoff_duration(ctx.attempt, retry_after),
        IoError::HttpStatus {
            status,
            url: ctx.redacted_url,
        },
    )
}

/// Drain the tiny 1-byte body on `206 Partial Content` (for `Range: bytes=0-0`) while still
/// holding the origin `AimdPermit` so a stalled body or cancelled caller never overshoots origin
/// concurrency (#1666). Never drains a `200` (origin may have ignored Range on a huge file).
pub(crate) async fn drain_revalidation_206(
    resp: reqwest::Response,
    status: u16,
    overall_deadline: tokio::time::Instant,
    permit: Option<AimdPermit<'_>>,
) {
    let drained_ok = if status == 206 && resp.content_length().is_some_and(|n| n <= 64) {
        matches!(
            tokio::time::timeout_at(overall_deadline, resp.bytes()).await,
            Ok(Ok(_))
        )
    } else {
        drop(resp);
        true
    };
    if let Some(p) = permit {
        if drained_ok {
            p.on_success();
        } else {
            drop(p);
        }
    }
}

/// Per-attempt retry, deadline, URL, and metrics context shared by response-completion helpers.
pub(crate) struct AttemptContext<'a> {
    pub attempt: u32,
    pub fetch_deadline: Duration,
    pub overall_deadline: tokio::time::Instant,
    pub redacted_url: String,
    pub metrics: Option<&'a IoMetrics>,
}

fn has_gzip_encoding(resp: &reqwest::Response) -> bool {
    // Only a single coding is supported. Never partially decode a stack of encodings.
    let mut encodings = resp
        .headers()
        .get_all(reqwest::header::CONTENT_ENCODING)
        .iter();
    let Some(value) = encodings.next() else {
        return false;
    };
    let value = value.as_bytes().trim_ascii();
    encodings.next().is_none()
        && (value.eq_ignore_ascii_case(b"gzip") || value.eq_ignore_ascii_case(b"x-gzip"))
}

async fn read_body_with_deadline(
    resp: reqwest::Response,
    permit: Option<AimdPermit<'_>>,
    body_cap: Option<usize>,
    shape: ReadShape,
    expected: Option<u64>,
    ctx: AttemptContext<'_>,
) -> Result<Bytes, AttemptError> {
    // Even a 200 fallback for an ignored Range must keep the origin's byte offsets.
    let full = resp.status() == reqwest::StatusCode::OK;
    let gzip_cap =
        body_cap.filter(|_| full && shape == ReadShape::Whole && has_gzip_encoding(&resp));
    let body_future = async {
        if let Some(cap) = body_cap {
            read_response_capped(resp, cap).await
        } else {
            resp.bytes().await.map_err(IoError::Http)
        }
    };
    match tokio::time::timeout_at(ctx.overall_deadline, body_future).await {
        Ok(Ok(data)) => {
            if let Some(m) = ctx.metrics {
                m.remote_bytes_fetched
                    .fetch_add(data.len() as u64, Ordering::Relaxed);
            }
            if let Some(expected) = expected
                && data.len() as u64 != expected
            {
                return Err(IoError::Transport(format!(
                    "206 body length mismatch for {}: expected {expected} bytes, received {}",
                    ctx.redacted_url,
                    data.len()
                ))
                .into());
            }
            if let Some(p) = permit {
                p.on_success();
            }
            // Content-Length and transfer metrics describe the encoded body. Bound the
            // decoded object independently and let callers compute its size from the result.
            if let Some(limit) = gzip_cap {
                return cogzilla_codec::decompress_gzip_limited(&data, limit)
                    .map(Bytes::from)
                    .map_err(|error| match error {
                        cogzilla_codec::CodecError::OutputLimitExceeded { .. } => {
                            IoError::ResponseTooLarge {
                                limit,
                                actual: None,
                            }
                            .into()
                        }
                        other => IoError::Codec(other).into(),
                    });
            }
            Ok(data)
        }
        Ok(Err(IoError::ResponseTooLarge { .. })) if full && shape != ReadShape::Whole => {
            Err(IoError::RangeNotSupported {
                url: ctx.redacted_url,
            }
            .into())
        }
        Ok(Err(IoError::Http(e))) => Err(transport_error(e, permit, ctx.attempt)),
        Ok(Err(e)) => Err(e.into()),
        Err(_) => {
            if let Some(p) = permit {
                p.on_throttle();
            }
            Err(deadline_exceeded_error(ctx.fetch_deadline, &ctx.redacted_url).into())
        }
    }
}

/// A validated 206 body can publish complete subranges while the GET is still active.
pub(crate) trait PartialBody: Sync {
    fn append(&self, chunk: &Bytes, expected: u64);
    fn take_bytes(&self) -> Bytes;
    fn reset_for_retry(&self) -> bool;
}

fn partial_body_len(
    head: &ResponseHead<'_>,
    start: u64,
    end: u64,
    total: Option<u64>,
    url: &str,
) -> Result<u64, IoError> {
    match crate::range_classify::resolve_span_extent(
        ReadDecision::Partial { total },
        head,
        start,
        end,
        0,
        url,
    )? {
        crate::range_classify::SpanExtent::Partial {
            start,
            end_exclusive,
            ..
        } => Ok(end_exclusive - start),
        _ => Err(IoError::Transport(format!(
            "inconsistent 206 range for {url}"
        ))),
    }
}

/// Bytes a `Range` header asks for, or `None` when it is absent or open-ended.
pub(crate) fn requested_range_len(range_header: Option<&str>) -> Option<u64> {
    let (start, end) = range_header?.split_once('=')?.1.split_once('-')?;
    let end: u64 = end.trim().parse().ok()?;
    match start.trim() {
        "" => Some(end),
        start => end.checked_sub(start.parse().ok()?)?.checked_add(1),
    }
}

/// Who checks that a buffered `206` covers what was asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RangeCoverage {
    /// The response is returned as is, so it must cover the whole request.
    Complete,
    /// A coalescer flight slices per waiter and rejects uncovered ones, so a ranged read may
    /// accept a shorter `Content-Range`.
    PerWaiter,
}

/// Body length a buffered `206` must deliver, or `None` when its headers cannot fix one.
///
/// `requested` is the number of bytes asked for. A known total clamps it at EOF; an unknown
/// total (`/*`) is no evidence of EOF. A whole-object read needs the whole object.
pub(crate) fn buffered_body_len(
    head: &ResponseHead<'_>,
    shape: ReadShape,
    requested: Option<u64>,
    total: Option<u64>,
    coverage: RangeCoverage,
    url: &str,
) -> Result<Option<u64>, IoError> {
    let mismatch = || IoError::Transport(format!("inconsistent 206 range for {url}"));
    let Some(content_range) = head.content_range else {
        // Without `Content-Range`, only an exact-length ranged body proves nothing was cut off.
        return match shape {
            ReadShape::From(_) => Ok(requested),
            ReadShape::Suffix => Ok(None),
            ReadShape::Whole | ReadShape::UnsupportedRange => Err(mismatch()),
        };
    };
    let content_range = content_range.trim();
    let (first, last, parsed_total) = content_range
        .get(..6)
        .filter(|unit| unit.eq_ignore_ascii_case("bytes "))
        .and_then(|_| content_range[6..].split_once('/'))
        .and_then(|(range, total_str)| {
            let (first, last) = range.split_once('-')?;
            let first: u64 = first.trim().parse().ok()?;
            let last: u64 = last.trim().parse().ok()?;
            let total_str = total_str.trim();
            let parsed_total = if total_str == "*" {
                None
            } else {
                Some(total_str.parse::<u64>().ok()?)
            };
            Some((first, last, parsed_total))
        })
        .ok_or_else(mismatch)?;
    if parsed_total != total || parsed_total.is_some_and(|t| last >= t) {
        return Err(mismatch());
    }
    let len = last
        .checked_sub(first)
        .and_then(|n| n.checked_add(1))
        .ok_or_else(mismatch)?;
    if head.content_length.is_some_and(|n| n != len) {
        return Err(mismatch());
    }
    // Bytes the response must span.
    let want = match (shape, total) {
        (ReadShape::From(start), Some(total)) => {
            let end = requested.map_or(total, |n| start.saturating_add(n).min(total));
            Some(end.saturating_sub(start))
        }
        (ReadShape::From(_), None) => requested,
        (ReadShape::Suffix, Some(total)) => requested.map(|n| n.min(total)),
        (ReadShape::Suffix, None) => None,
        (ReadShape::Whole, Some(total)) if first == 0 => Some(total),
        (ReadShape::Whole | ReadShape::UnsupportedRange, _) => return Err(mismatch()),
    };
    let may_be_short = coverage == RangeCoverage::PerWaiter && matches!(shape, ReadShape::From(_));
    if let Some(want) = want
        && (len > want || (len < want && !may_be_short))
    {
        return Err(IoError::Transport(format!(
            "206 range mismatch for {url}: expected {want} bytes, Content-Range covers {len}"
        )));
    }
    Ok(Some(len))
}

async fn read_partial_body(
    mut resp: reqwest::Response,
    permit: Option<AimdPermit<'_>>,
    expected: u64,
    sink: &dyn PartialBody,
    ctx: AttemptContext<'_>,
) -> Result<Bytes, AttemptError> {
    let mut received = 0;
    loop {
        match tokio::time::timeout_at(ctx.overall_deadline, resp.chunk()).await {
            Ok(Ok(Some(chunk))) => {
                received += chunk.len() as u64;
                if let Some(m) = ctx.metrics {
                    m.remote_bytes_fetched
                        .fetch_add(chunk.len() as u64, Ordering::Relaxed);
                }
                if received > expected {
                    break;
                }
                sink.append(&chunk, expected);
            }
            Ok(Ok(None)) => break,
            // Once bytes have been published, replaying an unpinned GET could mix revisions.
            Ok(Err(e)) if sink.reset_for_retry() => {
                return Err(transport_error(e, permit, ctx.attempt));
            }
            Ok(Err(e)) => return Err(io_error_from_reqwest(e).into()),
            Err(_) => {
                if let Some(p) = permit {
                    p.on_throttle();
                }
                return Err(deadline_exceeded_error(ctx.fetch_deadline, &ctx.redacted_url).into());
            }
        }
    }
    if received != expected {
        return Err(IoError::Transport(format!(
            "206 body length mismatch for {}: expected {expected} bytes, received {received}",
            ctx.redacted_url
        ))
        .into());
    }
    if let Some(p) = permit {
        p.on_success();
    }
    Ok(sink.take_bytes())
}

/// Classify and read a single GET response (ranged, suffix, or whole-object).
#[allow(clippy::too_many_arguments)]
pub(crate) async fn finish_classified_get_response(
    resp: reqwest::Response,
    permit: Option<AimdPermit<'_>>,
    shape: ReadShape,
    validator: Option<&RemoteValidator>,
    max_full_response_len: Option<u64>,
    body_cap: Option<usize>,
    requested_len: Option<u64>,
    coverage: RangeCoverage,
    stream: Option<(&dyn PartialBody, (u64, u64))>,
    ctx: AttemptContext<'_>,
) -> Result<RangeResponse, AttemptError> {
    let (resp_etag, resp_lm) = extract_reqwest_validators(&resp);
    let read_spec = ReadSpec {
        url_redacted: &ctx.redacted_url,
        shape,
        pin: PinPolicy::IfMatchWhenStrong(validator),
        max_full_response_len,
    };
    let head = reqwest_response_head(&resp, resp_etag.as_deref(), resp_lm.as_deref());
    let decision = classify_read(&read_spec, &head)?;

    let content_range_total = match decision {
        ReadDecision::Retryable => {
            return Err(retryable_status_error(resp, permit, ctx));
        }
        ReadDecision::Unsatisfiable => {
            return Err(IoError::HttpStatus {
                status: 416,
                url: ctx.redacted_url,
            }
            .into());
        }
        ReadDecision::Partial { total } => total,
        ReadDecision::Full => None,
    };

    let data = if let (ReadDecision::Partial { total }, Some((flight, (start, end)))) =
        (decision, stream)
    {
        let expected = partial_body_len(&head, start, end, total, &ctx.redacted_url)?;
        if expected > body_cap.unwrap_or(usize::MAX) as u64 {
            return Err(IoError::ResponseTooLarge {
                limit: body_cap.unwrap_or(usize::MAX),
                actual: Some(expected),
            }
            .into());
        }
        read_partial_body(resp, permit, expected, flight, ctx).await?
    } else {
        let expected = match decision {
            ReadDecision::Partial { total } => buffered_body_len(
                &head,
                shape,
                requested_len,
                total,
                coverage,
                &ctx.redacted_url,
            )?,
            _ => None,
        };
        if let (Some(expected), Some(cap)) = (expected, body_cap)
            && expected > cap as u64
        {
            return Err(IoError::ResponseTooLarge {
                limit: cap,
                actual: Some(expected),
            }
            .into());
        }
        read_body_with_deadline(resp, permit, body_cap, shape, expected, ctx).await?
    };

    let total_size = match decision {
        ReadDecision::Partial { .. } => content_range_total,
        _ => Some(data.len() as u64),
    };
    Ok(RangeResponse {
        bytes: data,
        etag: resp_etag,
        last_modified: resp_lm,
        total_size,
    })
}

// If-None-Match uses weak comparison even with a strong request tag. A 304
// therefore needs the same strong ETag confirmation as a 200 or 206.
fn confirms_byte_identity(validator: &RemoteValidator, echoed: Option<&str>) -> bool {
    validator
        .strong_etag()
        .is_some_and(|tag| echoed == Some(tag))
}

/// Complete a single 1-byte conditional revalidation response (`304`, `200`/`206`, or retryable).
pub(crate) async fn finish_revalidation_response(
    resp: reqwest::Response,
    permit: Option<AimdPermit<'_>>,
    validator: &RemoteValidator,
    ctx: AttemptContext<'_>,
) -> Result<bool, AttemptError> {
    let status = resp.status().as_u16();
    if matches!(status, 304 | 200 | 206) {
        let echoed = resp
            .headers()
            .get(reqwest::header::ETAG)
            .and_then(|value| value.to_str().ok())
            .map(str::trim);
        let unchanged = confirms_byte_identity(validator, echoed);
        drain_revalidation_206(resp, status, ctx.overall_deadline, permit).await;
        return Ok(unchanged);
    }
    if is_retryable_status(status) {
        return Err(retryable_status_error(resp, permit, ctx));
    }
    Err(IoError::HttpStatus {
        status,
        url: ctx.redacted_url,
    }
    .into())
}

async fn run_attempts<'a, F, T, Fut>(
    build_req: F,
    max_retries: u32,
    limiter: &'a AimdLimiter,
    metrics: &'a IoMetrics,
    finish: impl Fn(reqwest::Response, Option<AimdPermit<'a>>, AttemptContext<'a>) -> Fut,
) -> Result<T, IoError>
where
    F: FnMut() -> Result<(reqwest::RequestBuilder, String), IoError>,
    Fut: Future<Output = Result<T, AttemptError>>,
{
    let overall_deadline = tokio::time::Instant::now() + limiter.fetch_deadline();
    run_attempts_until(
        build_req,
        max_retries,
        limiter,
        metrics,
        overall_deadline,
        finish,
    )
    .await
}

async fn run_attempts_until<'a, F, T, Fut>(
    mut build_req: F,
    max_retries: u32,
    limiter: &'a AimdLimiter,
    metrics: &'a IoMetrics,
    overall_deadline: tokio::time::Instant,
    finish: impl Fn(reqwest::Response, Option<AimdPermit<'a>>, AttemptContext<'a>) -> Fut,
) -> Result<T, IoError>
where
    F: FnMut() -> Result<(reqwest::RequestBuilder, String), IoError>,
    Fut: Future<Output = Result<T, AttemptError>>,
{
    let fetch_deadline = limiter.fetch_deadline();
    let mut attempt = 0;
    loop {
        // Acquire before signing so queued requests use fresh timestamps.
        let permit = limiter.acquire_until(overall_deadline).await?;
        let (req, redacted_url) = build_req()?;
        metrics
            .remote_range_requests
            .fetch_add(1, Ordering::Relaxed);
        let ctx = AttemptContext {
            attempt,
            fetch_deadline,
            overall_deadline,
            redacted_url,
            metrics: Some(metrics),
        };
        let result = match send_with_deadline(req, Some(permit), &ctx).await {
            Ok((resp, permit)) => finish(resp, permit, ctx).await,
            Err(error) => Err(error),
        };
        match result {
            Ok(value) => return Ok(value),
            Err(error) => error.retry(attempt, max_retries, overall_deadline).await?,
        }
        attempt += 1;
    }
}

/// Execute an HTTP GET (ranged or whole-object) through the single shared retry, AIMD concurrency
/// limiter, `IoMetrics`, range-validation, and byte-cap pipeline.
pub(crate) async fn execute_get_with_retry<F>(
    build_req: F,
    spec: FetchSpec<'_>,
    limiter: &AimdLimiter,
    metrics: &IoMetrics,
) -> Result<RangeResponse, IoError>
where
    F: FnMut() -> Result<(reqwest::RequestBuilder, String), IoError>,
{
    execute_get_with_shape_and_retry(build_req, spec, None, None, limiter, metrics).await
}

/// Like [`execute_get_with_retry`], allowing callers such as suffix reads (`Range: bytes=-N`)
/// to supply an explicit [`ReadShape`] when `spec.range` is `None`.
pub(crate) async fn execute_get_with_shape_and_retry<F>(
    build_req: F,
    spec: FetchSpec<'_>,
    shape_override: Option<ReadShape>,
    flight: Option<&dyn PartialBody>,
    limiter: &AimdLimiter,
    metrics: &IoMetrics,
) -> Result<RangeResponse, IoError>
where
    F: FnMut() -> Result<(reqwest::RequestBuilder, String), IoError>,
{
    let overall_deadline = tokio::time::Instant::now() + limiter.fetch_deadline();
    execute_get_with_shape_and_retry_until(
        build_req,
        spec,
        shape_override,
        flight,
        RangeCoverage::Complete,
        limiter,
        metrics,
        overall_deadline,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn execute_get_with_shape_and_retry_until<F>(
    build_req: F,
    spec: FetchSpec<'_>,
    shape_override: Option<ReadShape>,
    flight: Option<&dyn PartialBody>,
    coverage: RangeCoverage,
    limiter: &AimdLimiter,
    metrics: &IoMetrics,
    overall_deadline: tokio::time::Instant,
) -> Result<RangeResponse, IoError>
where
    F: FnMut() -> Result<(reqwest::RequestBuilder, String), IoError>,
{
    let _upstream_wait = crate::upstream_wait::track_upstream_wait();
    let eff_cap = spec.max_bytes.or_else(|| {
        spec.range
            .map(|(s, e)| e.saturating_sub(s).min(64 * 1024 * 1024) as usize)
    });
    let eff_shape = shape_override.unwrap_or(match spec.range {
        Some((start, _)) => ReadShape::From(start),
        None => ReadShape::Whole,
    });
    let max_full_response_len = match eff_shape {
        ReadShape::Whole => None,
        ReadShape::From(start) => spec
            .range
            .map(|(_, end)| end.saturating_sub(start).min(64 * 1024 * 1024))
            .or_else(|| spec.max_bytes.map(|m| m as u64)),
        ReadShape::Suffix | ReadShape::UnsupportedRange => spec.max_bytes.map(|m| m as u64),
    };

    let requested_len = match eff_shape {
        ReadShape::From(_) => spec.range.map(|(s, e)| e.saturating_sub(s)),
        ReadShape::Suffix => spec.max_bytes.map(|m| m as u64),
        ReadShape::Whole | ReadShape::UnsupportedRange => None,
    };

    run_attempts_until(
        build_req,
        spec.max_retries,
        limiter,
        metrics,
        overall_deadline,
        |resp, permit, ctx| {
            finish_classified_get_response(
                resp,
                permit,
                eff_shape,
                spec.validator,
                max_full_response_len,
                eff_cap,
                requested_len,
                coverage,
                flight.zip(spec.range),
                ctx,
            )
        },
    )
    .await
}

/// Helper for callers that only need the raw `Bytes` from [`execute_get_with_retry`].
pub(crate) async fn execute_get_bytes_with_retry<F>(
    build_req: F,
    spec: FetchSpec<'_>,
    limiter: &AimdLimiter,
    metrics: &IoMetrics,
) -> Result<Bytes, IoError>
where
    F: FnMut() -> Result<(reqwest::RequestBuilder, String), IoError>,
{
    Ok(execute_get_with_retry(build_req, spec, limiter, metrics)
        .await?
        .bytes)
}

/// Execute a conditional whole-object HTTP GET (`If-None-Match` / `If-Modified-Since`) through
/// the shared retry, AIMD concurrency limiter, `IoMetrics`, and streaming byte-cap pipeline.
///
/// Returns `Ok(None)` on `304 Not Modified`, or `Ok(Some(RangeResponse))` on `200 OK` carrying
/// the object bytes and any `ETag` / `Last-Modified` validators returned by the origin.
pub(crate) async fn execute_conditional_get_with_retry<F>(
    build_req: F,
    max_bytes: usize,
    max_retries: u32,
    limiter: &AimdLimiter,
    metrics: &IoMetrics,
) -> Result<Option<RangeResponse>, IoError>
where
    F: FnMut() -> Result<(reqwest::RequestBuilder, String), IoError>,
{
    let _upstream_wait = crate::upstream_wait::track_upstream_wait();
    run_attempts(
        build_req,
        max_retries,
        limiter,
        metrics,
        |resp, permit, ctx| async move {
            let status = resp.status().as_u16();
            if status == 304 {
                if let Some(p) = permit {
                    p.on_success();
                }
                return Ok(None);
            }

            if is_retryable_status(status) {
                return Err(retryable_status_error(resp, permit, ctx));
            }
            if status != 200 {
                return Err(IoError::HttpStatus {
                    status,
                    url: ctx.redacted_url,
                }
                .into());
            }

            let (resp_etag, resp_lm) = extract_reqwest_validators(&resp);
            let data =
                read_body_with_deadline(resp, permit, Some(max_bytes), ReadShape::Whole, None, ctx)
                    .await?;

            let total_size = Some(data.len() as u64);
            Ok(Some(RangeResponse {
                bytes: data,
                etag: resp_etag,
                last_modified: resp_lm,
                total_size,
            }))
        },
    )
    .await
}

/// Execute a 1-byte conditional revalidation GET (`Range: bytes=0-0` + `If-None-Match` or
/// `If-Modified-Since`) through the shared retry, AIMD limiter, and `IoMetrics` pipeline.
///
/// Returns `Ok(true)` only when the origin confirms the same strong ETag,
/// `Ok(false)` otherwise, or `Err` on HTTP/transport
/// failure (e.g. `404` when deleted).
pub(crate) async fn execute_revalidate_with_retry<F>(
    build_req: F,
    validator: &RemoteValidator,
    max_retries: u32,
    limiter: &AimdLimiter,
    metrics: &IoMetrics,
) -> Result<bool, IoError>
where
    F: FnMut() -> Result<(reqwest::RequestBuilder, String), IoError>,
{
    let overall_deadline = tokio::time::Instant::now() + limiter.fetch_deadline();
    execute_revalidate_with_retry_until(
        build_req,
        validator,
        max_retries,
        limiter,
        metrics,
        overall_deadline,
    )
    .await
}

pub(crate) async fn execute_revalidate_with_retry_until<F>(
    build_req: F,
    validator: &RemoteValidator,
    max_retries: u32,
    limiter: &AimdLimiter,
    metrics: &IoMetrics,
    overall_deadline: tokio::time::Instant,
) -> Result<bool, IoError>
where
    F: FnMut() -> Result<(reqwest::RequestBuilder, String), IoError>,
{
    if validator.etag.is_none() && validator.last_modified.is_none() {
        return Ok(false);
    }
    let _upstream_wait = crate::upstream_wait::track_upstream_wait();
    run_attempts_until(
        build_req,
        max_retries,
        limiter,
        metrics,
        overall_deadline,
        |resp, permit, ctx| finish_revalidation_response(resp, permit, validator, ctx),
    )
    .await
}

#[cfg(test)]
mod tests;
