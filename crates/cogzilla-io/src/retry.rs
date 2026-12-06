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

use crate::error::{
    IoError, IoMetrics, RangeResponse, RemoteValidator, io_error_from_reqwest,
};
use crate::limiter::{AimdLimiter, AimdPermit};
use crate::range_classify::{
    PinPolicy, ReadDecision, ReadShape, ReadSpec, ResponseHead, ValidatorHeaders, classify_read,
    matches_revalidation,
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

/// Stream a `reqwest::Response` body up to `max_bytes`, failing cleanly before OOM if exceeded.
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
    while let Some(chunk) = resp.chunk().await.map_err(|e| IoError::Http(e.without_url()))? {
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
    /// (default `3`, clamped to `10`).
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

/// Release an AIMD permit on a transport error and sleep for backoff if retryable.
/// Returns `Ok(())` when the caller should retry, or `Err` when terminal.
pub(crate) async fn handle_transport_error(
    e: reqwest::Error,
    permit: Option<AimdPermit<'_>>,
    attempt: u32,
    max_retries: u32,
    overall_deadline: tokio::time::Instant,
) -> Result<(), IoError> {
    if let Some(p) = permit {
        if e.is_timeout() {
            p.on_throttle();
        } else {
            drop(p);
        }
    }
    if attempt < max_retries
        && is_retryable_transport_error(&e)
        && sleep_before_retry(retry_backoff_duration(attempt, None), overall_deadline).await
    {
        return Ok(());
    }
    Err(io_error_from_reqwest(e))
}

/// Send `req` under `overall_deadline`, handling timeout and retryable transport errors.
/// Returns `Ok(Some((resp, permit)))` on response, `Ok(None)` to retry, or `Err` when terminal.
pub(crate) async fn send_with_deadline<'a>(
    req: reqwest::RequestBuilder,
    permit: Option<AimdPermit<'a>>,
    attempt: u32,
    max_retries: u32,
    fetch_deadline: Duration,
    overall_deadline: tokio::time::Instant,
    redacted_url: &str,
) -> Result<Option<(reqwest::Response, Option<AimdPermit<'a>>)>, IoError> {
    match tokio::time::timeout_at(overall_deadline, req.send()).await {
        Ok(Ok(r)) => Ok(Some((r, permit))),
        Ok(Err(e)) => {
            handle_transport_error(e, permit, attempt, max_retries, overall_deadline).await?;
            Ok(None)
        }
        Err(_) => {
            if let Some(p) = permit {
                p.on_throttle();
            }
            Err(deadline_exceeded_error(fetch_deadline, redacted_url))
        }
    }
}

/// Drop a retryable error response *before* releasing the origin permit (#1666), signal throttle
/// on `429` or `503`+`Retry-After`, and sleep for backoff if retries remain.
/// Returns `true` when the caller should retry.
pub(crate) async fn handle_retryable_status_response(
    resp: reqwest::Response,
    status: u16,
    permit: Option<AimdPermit<'_>>,
    attempt: u32,
    max_retries: u32,
    overall_deadline: tokio::time::Instant,
) -> bool {
    let has_retry_after = resp.headers().contains_key(reqwest::header::RETRY_AFTER);
    let retry_after = resp
        .headers()
        .get(reqwest::header::RETRY_AFTER)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<u64>().ok());
    // Drop the unread error response *before* releasing the origin permit and sleeping
    // so a stalled 429/503 body never holds a connection past permit release (#1666).
    drop(resp);
    if let Some(p) = permit {
        if is_throttle_response(status, has_retry_after) {
            p.on_throttle();
        } else {
            drop(p);
        }
    }
    attempt < max_retries
        && sleep_before_retry(
            retry_backoff_duration(attempt, retry_after),
            overall_deadline,
        )
        .await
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
    pub max_retries: u32,
    pub fetch_deadline: Duration,
    pub overall_deadline: tokio::time::Instant,
    pub redacted_url: String,
    pub metrics: Option<&'a IoMetrics>,
}

async fn read_body_with_deadline(
    resp: reqwest::Response,
    permit: Option<AimdPermit<'_>>,
    body_cap: Option<usize>,
    treat_too_large_as_range_unsupported: bool,
    ctx: AttemptContext<'_>,
) -> Result<Option<Bytes>, IoError> {
    let body_future = async {
        if let Some(cap) = body_cap {
            read_response_capped(resp, cap).await
        } else {
            resp.bytes().await.map_err(IoError::Http)
        }
    };
    match tokio::time::timeout_at(ctx.overall_deadline, body_future).await {
        Ok(Ok(data)) => {
            if let Some(p) = permit {
                p.on_success();
            }
            if let Some(m) = ctx.metrics {
                m.remote_bytes_fetched
                    .fetch_add(data.len() as u64, Ordering::Relaxed);
            }
            Ok(Some(data))
        }
        Ok(Err(IoError::ResponseTooLarge { .. })) if treat_too_large_as_range_unsupported => {
            Err(IoError::RangeNotSupported {
                url: ctx.redacted_url,
            })
        }
        Ok(Err(IoError::Http(e))) => {
            handle_transport_error(
                e,
                permit,
                ctx.attempt,
                ctx.max_retries,
                ctx.overall_deadline,
            )
            .await?;
            Ok(None)
        }
        Ok(Err(e)) => Err(e),
        Err(_) => {
            if let Some(p) = permit {
                p.on_throttle();
            }
            Err(deadline_exceeded_error(
                ctx.fetch_deadline,
                &ctx.redacted_url,
            ))
        }
    }
}

/// Classify and read a single GET response (ranged, suffix, or whole-object).
/// Returns `Ok(Some(RangeResponse))` on success, `Ok(None)` when the caller should retry, or `Err`.
pub(crate) async fn finish_classified_get_response(
    resp: reqwest::Response,
    permit: Option<AimdPermit<'_>>,
    shape: ReadShape,
    validator: Option<&RemoteValidator>,
    max_full_response_len: Option<u64>,
    body_cap: Option<usize>,
    ctx: AttemptContext<'_>,
) -> Result<Option<RangeResponse>, IoError> {
    let status = resp.status().as_u16();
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
            if handle_retryable_status_response(
                resp,
                status,
                permit,
                ctx.attempt,
                ctx.max_retries,
                ctx.overall_deadline,
            )
            .await
            {
                return Ok(None);
            }
            return Err(IoError::HttpStatus {
                status,
                url: ctx.redacted_url,
            });
        }
        ReadDecision::Unsatisfiable => {
            return Err(IoError::HttpStatus {
                status: 416,
                url: ctx.redacted_url,
            });
        }
        ReadDecision::Partial { total } => total,
        ReadDecision::Full => None,
    };

    let Some(data) = read_body_with_deadline(
        resp,
        permit,
        body_cap,
        matches!(decision, ReadDecision::Full) && !matches!(shape, ReadShape::Whole),
        ctx,
    )
    .await?
    else {
        return Ok(None);
    };

    let total_size = match decision {
        ReadDecision::Partial { .. } => content_range_total,
        _ => Some(data.len() as u64),
    };
    Ok(Some(RangeResponse {
        bytes: data,
        etag: resp_etag,
        last_modified: resp_lm,
        total_size,
    }))
}

/// Complete a single 1-byte conditional revalidation response (`304`, `200`/`206`, or retryable).
/// Returns `Ok(Some(unchanged))`, `Ok(None)` to retry, or `Err` on terminal status.
pub(crate) async fn finish_revalidation_response(
    resp: reqwest::Response,
    permit: Option<AimdPermit<'_>>,
    validator: &RemoteValidator,
    ctx: AttemptContext<'_>,
) -> Result<Option<bool>, IoError> {
    let status = resp.status().as_u16();
    if status == 304 {
        if let Some(p) = permit {
            p.on_success();
        }
        return Ok(Some(true));
    }
    if status == 200 || status == 206 {
        let (resp_etag, resp_lm) = extract_reqwest_validators(&resp);
        let unchanged = matches_revalidation(
            validator,
            ValidatorHeaders {
                etag: resp_etag.as_deref(),
                last_modified: resp_lm.as_deref(),
            },
        );
        drain_revalidation_206(resp, status, ctx.overall_deadline, permit).await;
        return Ok(Some(unchanged));
    }
    if is_retryable_status(status)
        && handle_retryable_status_response(
            resp,
            status,
            permit,
            ctx.attempt,
            ctx.max_retries,
            ctx.overall_deadline,
        )
        .await
    {
        return Ok(None);
    }
    Err(IoError::HttpStatus {
        status,
        url: ctx.redacted_url,
    })
}

async fn send_limiter_attempt<'a, F>(
    build_req: &mut F,
    attempt: u32,
    max_retries: u32,
    fetch_deadline: Duration,
    overall_deadline: tokio::time::Instant,
    limiter: &'a AimdLimiter,
    metrics: &'a IoMetrics,
) -> Result<Option<(reqwest::Response, Option<AimdPermit<'a>>, AttemptContext<'a>)>, IoError>
where
    F: FnMut() -> Result<(reqwest::RequestBuilder, String), IoError>,
{
    // Acquire AIMD concurrency permit before building/signing the request so queued tasks
    // do not hold stale SigV4 / SharedKey timestamps under congestion.
    let permit = limiter.acquire_until(overall_deadline).await?;
    let (req, redacted_url) = build_req()?;
    metrics.remote_range_requests.fetch_add(1, Ordering::Relaxed);
    let Some((resp, permit)) = send_with_deadline(
        req,
        Some(permit),
        attempt,
        max_retries,
        fetch_deadline,
        overall_deadline,
        &redacted_url,
    )
    .await?
    else {
        return Ok(None);
    };
    Ok(Some((
        resp,
        permit,
        AttemptContext {
            attempt,
            max_retries,
            fetch_deadline,
            overall_deadline,
            redacted_url,
            metrics: Some(metrics),
        },
    )))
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
    execute_get_with_shape_and_retry(build_req, spec, None, limiter, metrics).await
}

/// Like [`execute_get_with_retry`], allowing callers such as suffix reads (`Range: bytes=-N`)
/// to supply an explicit [`ReadShape`] when `spec.range` is `None`.
pub(crate) async fn execute_get_with_shape_and_retry<F>(
    mut build_req: F,
    spec: FetchSpec<'_>,
    shape_override: Option<ReadShape>,
    limiter: &AimdLimiter,
    metrics: &IoMetrics,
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

    let fetch_deadline = limiter.fetch_deadline();
    let overall_deadline = tokio::time::Instant::now() + fetch_deadline;

    for attempt in 0..=spec.max_retries {
        let Some((resp, permit, ctx)) = send_limiter_attempt(
            &mut build_req,
            attempt,
            spec.max_retries,
            fetch_deadline,
            overall_deadline,
            limiter,
            metrics,
        )
        .await?
        else {
            continue;
        };

        if let Some(rr) = finish_classified_get_response(
            resp,
            permit,
            eff_shape,
            spec.validator,
            max_full_response_len,
            eff_cap,
            ctx,
        )
        .await?
        {
            return Ok(rr);
        }
    }

    Err(IoError::HttpStatus {
        status: 503,
        url: String::new(),
    })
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
    mut build_req: F,
    max_bytes: usize,
    max_retries: u32,
    limiter: &AimdLimiter,
    metrics: &IoMetrics,
) -> Result<Option<RangeResponse>, IoError>
where
    F: FnMut() -> Result<(reqwest::RequestBuilder, String), IoError>,
{
    let _upstream_wait = crate::upstream_wait::track_upstream_wait();
    let fetch_deadline = limiter.fetch_deadline();
    let overall_deadline = tokio::time::Instant::now() + fetch_deadline;

    for attempt in 0..=max_retries {
        let Some((resp, permit, ctx)) = send_limiter_attempt(
            &mut build_req,
            attempt,
            max_retries,
            fetch_deadline,
            overall_deadline,
            limiter,
            metrics,
        )
        .await?
        else {
            continue;
        };

        let status = resp.status().as_u16();
        if status == 304 {
            if let Some(p) = permit {
                p.on_success();
            }
            return Ok(None);
        }

        if is_retryable_status(status) {
            if handle_retryable_status_response(
                resp,
                status,
                permit,
                attempt,
                max_retries,
                overall_deadline,
            )
            .await
            {
                continue;
            }
            return Err(IoError::HttpStatus {
                status,
                url: ctx.redacted_url,
            });
        }

        if status != 200 {
            return Err(IoError::HttpStatus {
                status,
                url: ctx.redacted_url,
            });
        }

        let (resp_etag, resp_lm) = extract_reqwest_validators(&resp);
        let Some(data) = read_body_with_deadline(resp, permit, Some(max_bytes), false, ctx).await?
        else {
            continue;
        };

        let total_size = Some(data.len() as u64);
        return Ok(Some(RangeResponse {
            bytes: data,
            etag: resp_etag,
            last_modified: resp_lm,
            total_size,
        }));
    }

    Err(IoError::HttpStatus {
        status: 503,
        url: String::new(),
    })
}

/// Execute a 1-byte conditional revalidation GET (`Range: bytes=0-0` + `If-None-Match` or
/// `If-Modified-Since`) through the shared retry, AIMD limiter, and `IoMetrics` pipeline.
///
/// Returns `Ok(true)` when the origin reports `304 Not Modified` or returns the same
/// `ETag`/`Last-Modified`, `Ok(false)` when the validator changed, or `Err` on HTTP/transport
/// failure (e.g. `404` when deleted).
pub(crate) async fn execute_revalidate_with_retry<F>(
    mut build_req: F,
    validator: &RemoteValidator,
    max_retries: u32,
    limiter: &AimdLimiter,
    metrics: &IoMetrics,
) -> Result<bool, IoError>
where
    F: FnMut() -> Result<(reqwest::RequestBuilder, String), IoError>,
{
    if validator.etag.is_none() && validator.last_modified.is_none() {
        return Ok(false);
    }
    let _upstream_wait = crate::upstream_wait::track_upstream_wait();
    let fetch_deadline = limiter.fetch_deadline();
    let overall_deadline = tokio::time::Instant::now() + fetch_deadline;

    for attempt in 0..=max_retries {
        let Some((resp, permit, ctx)) = send_limiter_attempt(
            &mut build_req,
            attempt,
            max_retries,
            fetch_deadline,
            overall_deadline,
            limiter,
            metrics,
        )
        .await?
        else {
            continue;
        };

        if let Some(unchanged) =
            finish_revalidation_response(resp, permit, validator, ctx).await?
        {
            return Ok(unchanged);
        }
    }

    Err(IoError::HttpStatus {
        status: 503,
        url: String::new(),
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::net::TcpListener;

    use crate::backend::{CogSource, IoMetrics};
    use crate::cloud::{
        AzureConfig, AzureTarget, GcsConfig, GcsRequestContext, GcsTokenCache, fetch_azure_range,
        fetch_gcs_range,
    };
    use crate::limiter::AimdLimiter;
    use crate::s3::{S3Config, fetch_s3_object_capped};
    use crate::test_http::{MockHttpServer, MockResponse};

    async fn spawn_flaky_server(fail_count: usize, body: &'static [u8]) -> (MockHttpServer, Arc<AtomicUsize>) {
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_srv = Arc::clone(&hits);
        let srv = MockHttpServer::spawn(move |_| {
            let n = hits_srv.fetch_add(1, Ordering::SeqCst);
            if n < fail_count {
                MockResponse::status(503, b"busy").header("Retry-After", "0")
            } else {
                MockResponse::partial(body, 0, body.len() - 1, body.len())
            }
        })
        .await;
        (srv, hits)
    }

    /// Pin that `remote_range_requests` counts upstream attempts identically across
    /// HTTP, S3, GCS, and Azure: 2× 503 + 1× 206 == 3 attempts and exact byte count (#429).
    #[tokio::test]
    async fn remote_range_requests_counts_attempts_uniformly_across_all_backends() {
        let client = reqwest::Client::new();
        let payload = b"01234567";

        // 1. RemoteHttp
        let (srv_http, _) = spawn_flaky_server(2, payload).await;
        let ep_http = srv_http.url();
        let m_http = Arc::new(IoMetrics::default());
        let lim_http = Arc::new(AimdLimiter::new(1, 8));
        let src_http = CogSource::open_remote_limited(
            &format!("{ep_http}/tile.tif"),
            client.clone(),
            None,
            Arc::clone(&m_http),
            Arc::clone(&lim_http),
        )
        .unwrap();
        let b = src_http.fetch_range(0, 8).await.unwrap();
        assert_eq!(&b[..], payload);
        assert_eq!(m_http.remote_range_requests.load(Ordering::Relaxed), 3);
        assert_eq!(m_http.remote_bytes_fetched.load(Ordering::Relaxed), 8);

        // 2. S3
        let (srv_s3, _) = spawn_flaky_server(2, payload).await;
        let ep_s3 = srv_s3.url();
        let m_s3 = Arc::new(IoMetrics::default());
        let lim_s3 = Arc::new(AimdLimiter::new(1, 8));
        let mut s3_cfg = S3Config::from_env_full();
        s3_cfg.endpoint_url = Some(ep_s3);
        s3_cfg.force_path_style = true;
        s3_cfg.no_sign_request = true;
        s3_cfg.max_retries = 3;
        let b = fetch_s3_object_capped(
            &crate::s3::S3RequestContext {
                client: &client,
                cfg: &s3_cfg,
                dynamic_creds: None,
                limiter: Some(&lim_s3),
                metrics: Some(&m_s3),
            },
            "bkt",
            "tile.tif",
            Some("bytes=0-7"),
            8,
        )
        .await
        .unwrap();
        assert_eq!(&b[..], payload);
        assert_eq!(m_s3.remote_range_requests.load(Ordering::Relaxed), 3);
        assert_eq!(m_s3.remote_bytes_fetched.load(Ordering::Relaxed), 8);

        // 3. GCS
        let (srv_gcs, _) = spawn_flaky_server(2, payload).await;
        let ep_gcs = srv_gcs.url();
        let m_gcs = Arc::new(IoMetrics::default());
        let lim_gcs = Arc::new(AimdLimiter::new(1, 8));
        let gcs_cfg = GcsConfig {
            endpoint: ep_gcs,
            no_sign: true,
            bearer_token: None,
            hmac_access_key: None,
            hmac_secret_key: None,
            user_project: None,
            max_retries: 3,
        };
        let tc = GcsTokenCache::default();
        let b = fetch_gcs_range(
            &GcsRequestContext {
                client: &client,
                cfg: &gcs_cfg,
                token_cache: &tc,
                metrics: &m_gcs,
                limiter: &lim_gcs,
            },
            "bkt",
            "tile.tif",
            0,
            8,
        )
        .await
        .unwrap();
        assert_eq!(&b[..], payload);
        assert_eq!(m_gcs.remote_range_requests.load(Ordering::Relaxed), 3);
        assert_eq!(m_gcs.remote_bytes_fetched.load(Ordering::Relaxed), 8);

        // 4. Azure
        let (srv_az, _) = spawn_flaky_server(2, payload).await;
        let ep_az = srv_az.url();
        let m_az = Arc::new(IoMetrics::default());
        let lim_az = Arc::new(AimdLimiter::new(1, 8));
        let az_cfg = AzureConfig {
            endpoint_override: Some(ep_az),
            no_sign: true,
            sas_token: None,
            bearer_token: None,
            access_key: None,
            max_retries: 3,
        };
        let az_target = AzureTarget {
            account: "acct".into(),
            container: "cont".into(),
            blob: "tile.tif".into(),
        };
        let b = fetch_azure_range(&client, &az_target, &az_cfg, 0, 8, &m_az, &lim_az)
            .await
            .unwrap();
        assert_eq!(&b[..], payload);
        assert_eq!(m_az.remote_range_requests.load(Ordering::Relaxed), 3);
        assert_eq!(m_az.remote_bytes_fetched.load(Ordering::Relaxed), 8);
    }

    #[test]
    fn retry_policy_from_lookup_unifies_primary_fallback_cap_and_invalid() {
        use super::{GDAL_HTTP_MAX_RETRY_ENV, MAX_RETRIES_CAP, RetryPolicy};
        assert_eq!(
            RetryPolicy::from_lookup_with_fallback(&|_| None, Some("AWS_MAX_ATTEMPTS"), 3)
                .max_retries,
            3
        );
        assert_eq!(
            RetryPolicy::from_lookup_with_fallback(
                &|k| (k == "AWS_MAX_ATTEMPTS").then(|| " 5 ".into()),
                Some("AWS_MAX_ATTEMPTS"),
                3
            )
            .max_retries,
            5
        );
        assert_eq!(
            RetryPolicy::from_lookup_with_fallback(
                &|k| match k {
                    GDAL_HTTP_MAX_RETRY_ENV => Some("2".into()),
                    "AWS_MAX_ATTEMPTS" => Some("7".into()),
                    _ => None,
                },
                Some("AWS_MAX_ATTEMPTS"),
                3
            )
            .max_retries,
            2
        );
        assert_eq!(
            RetryPolicy::from_lookup_with_fallback(
                &|k| (k == GDAL_HTTP_MAX_RETRY_ENV).then(|| "99".into()),
                None,
                3
            )
            .max_retries,
            MAX_RETRIES_CAP
        );
        assert_eq!(
            RetryPolicy::from_lookup_with_fallback(
                &|k| (k == GDAL_HTTP_MAX_RETRY_ENV).then(|| "not-a-number".into()),
                None,
                3
            )
            .max_retries,
            3
        );
    }

    #[tokio::test]
    async fn cloud_backends_capture_etag_enforce_if_match_and_revalidate() {
        use std::sync::Mutex;

        use crate::cloud::AzureTokenCache;
        use crate::error::{IoError, RemoteValidator};
        use crate::s3::DynamicCredsCache;

        #[derive(Clone)]
        struct ObjState {
            body: Vec<u8>,
            etag: String,
            missing: bool,
        }

        let state = Arc::new(Mutex::new(ObjState {
            body: b"0123456789abcdef".to_vec(),
            etag: "\"v1-cloud\"".into(),
            missing: false,
        }));
        let state_srv = Arc::clone(&state);

        let srv = MockHttpServer::spawn(move |req| {
            let cur = state_srv.lock().unwrap().clone();
            if cur.missing {
                return MockResponse::status(404, "");
            }
            if req.header("if-match").is_some_and(|v| v != cur.etag) {
                return MockResponse::status(412, "").header("ETag", &cur.etag);
            }
            if req.header("if-none-match").is_some_and(|v| v == cur.etag) {
                return MockResponse::status(304, "").header("ETag", &cur.etag);
            }
            let total = cur.body.len();
            let (s, e_inc) = req.range_span(total).unwrap_or((0, total - 1));
            MockResponse::partial(&cur.body[s..=e_inc], s, e_inc, total)
                .header("ETag", &cur.etag)
                .header("Last-Modified", "Wed, 21 Oct 2015 07:28:00 GMT")
        })
        .await;
        let ep = srv.url();
        let client = reqwest::Client::new();

        let s3_src = CogSource::RemoteS3 {
            bucket: "bkt".into(),
            key: "a.pmtiles".into(),
            client: client.clone(),
            s3_cfg: S3Config {
                access_key: String::new(),
                secret_key: String::new(),
                session_token: None,
                region: "us-east-1".into(),
                endpoint_url: Some(ep.clone()),
                no_sign_request: true,
                requester_pays: false,
                force_path_style: true,
                max_retries: 0,
            },
            dynamic_creds: Arc::new(DynamicCredsCache::default()),
            metrics: Arc::new(IoMetrics::default()),
            limiter: Arc::new(AimdLimiter::new(1, 8)),
        };
        let gcs_src = CogSource::RemoteGcs {
            bucket: "bkt".into(),
            key: "a.pmtiles".into(),
            client: client.clone(),
            cfg: GcsConfig {
                endpoint: ep.clone(),
                no_sign: true,
                bearer_token: None,
                hmac_access_key: None,
                hmac_secret_key: None,
                user_project: None,
                max_retries: 0,
            },
            token_cache: Arc::new(GcsTokenCache::default()),
            metrics: Arc::new(IoMetrics::default()),
            limiter: Arc::new(AimdLimiter::new(1, 8)),
        };
        let az_src = CogSource::RemoteAzure {
            target: AzureTarget {
                account: "acct".into(),
                container: "cont".into(),
                blob: "a.pmtiles".into(),
            },
            client: client.clone(),
            cfg: AzureConfig {
                endpoint_override: Some(ep.clone()),
                no_sign: true,
                sas_token: None,
                bearer_token: None,
                access_key: None,
                max_retries: 0,
            },
            token_cache: Arc::new(AzureTokenCache::default()),
            metrics: Arc::new(IoMetrics::default()),
            limiter: Arc::new(AimdLimiter::new(1, 8)),
        };

        for (label, src) in [("s3", &s3_src), ("gcs", &gcs_src), ("azure", &az_src)] {
            {
                let mut g = state.lock().unwrap();
                g.etag = "\"v1-cloud\"".into();
                g.missing = false;
            }
            // 1. Initial range fetch captures ETag, Last-Modified, and total_size.
            let rr = src.fetch_range_with_meta(0, 8, None).await.unwrap();
            assert_eq!(&rr.bytes[..], b"01234567", "{label}");
            assert_eq!(rr.etag.as_deref(), Some("\"v1-cloud\""), "{label}");
            assert_eq!(rr.total_size, Some(16), "{label}");

            let v1 = RemoteValidator {
                etag: rr.etag.clone(),
                last_modified: rr.last_modified.clone(),
            };

            // 2. Revalidate unchanged -> Ok(true) via 304 Not Modified.
            assert!(src.revalidate_remote(&v1).await.unwrap(), "{label} unchanged");

            // 3. Mutate object ETag -> conditional range fetch returns SourceChanged (412),
            //    and revalidate_remote returns Ok(false).
            state.lock().unwrap().etag = "\"v2-cloud\"".into();
            let err = src.fetch_range_with_meta(8, 16, Some(&v1)).await.unwrap_err();
            assert!(
                matches!(err.root(), IoError::SourceChanged { .. }),
                "{label} expected SourceChanged on 412, got {err:?}"
            );
            assert!(!src.revalidate_remote(&v1).await.unwrap(), "{label} changed");

            // 4. Deleted object -> revalidate_remote returns 404 error.
            state.lock().unwrap().missing = true;
            let del_err = src.revalidate_remote(&v1).await.unwrap_err();
            assert!(
                matches!(del_err.root(), IoError::HttpStatus { status: 404, .. }),
                "{label} expected 404 on delete, got {del_err:?}"
            );
        }
    }

    #[tokio::test]
    async fn generic_5xx_retries_without_throttling_while_429_and_503_retry_after_shrink_limit() {
        use super::{FetchSpec, IoError, execute_get_with_retry};

        let srv = MockHttpServer::spawn(|req| match req.path.as_str() {
            "/bare-503" => MockResponse::status(503, "err"),
            "/bare-500" => MockResponse::status(500, "err"),
            "/bare-502" => MockResponse::status(502, "err"),
            "/throttled-503" => MockResponse::status(503, "err").header("Retry-After", "0"),
            "/throttled-429" => MockResponse::status(429, "err"),
            _ => MockResponse::ok("err"),
        })
        .await;
        let addr = srv.addr();

        let client = reqwest::Client::new();
        let metrics = IoMetrics::default();
        let limiter = AimdLimiter::new(4, 32);

        // Generic 503/500/502 without Retry-After must NOT shrink limit or increment throttles.
        for path in ["/bare-503", "/bare-500", "/bare-502"] {
            let url = format!("http://{addr}{path}");
            let err = execute_get_with_retry(
                || Ok((client.get(&url), url.clone())),
                FetchSpec {
                    range: None,
                    max_bytes: Some(1024),
                    validator: None,
                    max_retries: 1,
                },
                &limiter,
                &metrics,
            )
            .await
            .unwrap_err();
            assert!(matches!(err, IoError::HttpStatus { .. }));
        }
        assert_eq!(
            limiter.current_limit(),
            32,
            "generic 5xx without Retry-After must not shrink AIMD limit"
        );
        assert_eq!(limiter.throttle_events(), 0);
        assert_eq!(limiter.in_flight(), 0);

        // 503 with Retry-After and 429 MUST shrink limit and record throttle events.
        for path in ["/throttled-503", "/throttled-429"] {
            let url = format!("http://{addr}{path}");
            let err = execute_get_with_retry(
                || Ok((client.get(&url), url.clone())),
                FetchSpec {
                    range: None,
                    max_bytes: Some(1024),
                    validator: None,
                    max_retries: 0,
                },
                &limiter,
                &metrics,
            )
            .await
            .unwrap_err();
            assert!(matches!(err, IoError::HttpStatus { .. }));
        }
        assert_eq!(limiter.throttle_events(), 2);
        assert!(
            limiter.current_limit() < 32,
            "explicit throttling (429 / 503+Retry-After) must shrink AIMD limit"
        );
        assert_eq!(limiter.in_flight(), 0);
    }

    #[tokio::test]
    async fn trickle_body_is_cut_off_by_total_fetch_deadline_and_releases_permit() {
        use std::time::Duration;
        use super::{FetchSpec, IoError, execute_get_with_retry};
        use tokio::io::AsyncWriteExt;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                tokio::spawn(async move {
                    let mut buf = [0u8; 1024];
                    let _ = tokio::io::AsyncReadExt::read(&mut stream, &mut buf).await;
                    let hdr = "HTTP/1.1 200 OK\r\nContent-Length: 10000\r\n\r\n";
                    if stream.write_all(hdr.as_bytes()).await.is_err() {
                        return;
                    }
                    // Trickle 1 byte every 40ms (well below any per-read timeout).
                    for _ in 0..200 {
                        if stream.write_all(b"x").await.is_err() {
                            break;
                        }
                        tokio::time::sleep(Duration::from_millis(40)).await;
                    }
                });
            }
        });

        let client = reqwest::Client::builder()
            .read_timeout(Duration::from_secs(30))
            .build()
            .unwrap();
        let metrics = IoMetrics::default();
        let limiter = AimdLimiter::with_deadlines(
            2,
            8,
            Duration::from_secs(2),
            Duration::from_millis(220),
        );
        let url = format!("http://{addr}/trickle");

        let start = std::time::Instant::now();
        let err = execute_get_with_retry(
            || Ok((client.get(&url), url.clone())),
            FetchSpec {
                range: None,
                max_bytes: Some(100_000),
                validator: None,
                max_retries: 2,
            },
            &limiter,
            &metrics,
        )
        .await
        .expect_err("trickle response must hit total fetch deadline");
        let elapsed = start.elapsed();

        assert!(
            matches!(err, IoError::UpstreamTimeout(_)),
            "expected UpstreamTimeout, got {err:?}"
        );
        assert!(
            elapsed < Duration::from_secs(2),
            "trickle fetch took too long ({elapsed:?})"
        );
        assert_eq!(limiter.in_flight(), 0, "permit must be released on timeout");
    }

    #[test]
    fn status_classification_and_backoff_duration_bounds() {
        use std::time::Duration;
        use super::{
            RetryPolicy, deadline_exceeded_error, is_retryable_status, is_throttle_response,
            retry_backoff_duration,
        };
        use crate::error::IoError;

        for s in [429, 500, 502, 503, 504] {
            assert!(is_retryable_status(s), "status {s} must be retryable");
        }
        for s in [200, 206, 304, 400, 401, 403, 404, 408, 412, 416, 501, 505] {
            assert!(!is_retryable_status(s), "status {s} must not be retryable");
        }

        // Throttle classification: only 429 or 503+Retry-After
        assert!(is_throttle_response(429, false));
        assert!(is_throttle_response(429, true));
        assert!(is_throttle_response(503, true));
        assert!(!is_throttle_response(503, false));
        for s in [200, 500, 502, 504] {
            assert!(!is_throttle_response(s, false));
            assert!(!is_throttle_response(s, true));
        }

        // Retry-After overrides exponential backoff and caps at 10s
        assert_eq!(retry_backoff_duration(0, Some(0)), Duration::from_secs(0));
        assert_eq!(retry_backoff_duration(3, Some(5)), Duration::from_secs(5));
        assert_eq!(retry_backoff_duration(0, Some(999)), Duration::from_secs(10));

        // Exponential backoff stays within [base, base + 49ms] and caps at 4000ms without overflow
        let d0 = retry_backoff_duration(0, None);
        assert!(d0 >= Duration::from_millis(100) && d0 <= Duration::from_millis(149), "{d0:?}");
        let d1 = retry_backoff_duration(1, None);
        assert!(d1 >= Duration::from_millis(200) && d1 <= Duration::from_millis(249), "{d1:?}");
        let d2 = retry_backoff_duration(2, None);
        assert!(d2 >= Duration::from_millis(400) && d2 <= Duration::from_millis(449), "{d2:?}");
        let d_hi = retry_backoff_duration(100, None);
        assert!(d_hi >= Duration::from_millis(3200) && d_hi <= Duration::from_millis(4000), "{d_hi:?}");

        // Deadline exceeded error format
        let err = deadline_exceeded_error(Duration::from_millis(2500), "https://example.com/a.tif");
        assert!(matches!(err, IoError::UpstreamTimeout(_)));
        assert!(err.to_string().contains("2.50s"));
        assert!(err.to_string().contains("https://example.com/a.tif"));

        // RetryPolicy edge cases: whitespace primary falls back, "0" disables, default clamped
        assert_eq!(
            RetryPolicy::from_lookup_with_fallback(
                &|k| match k {
                    super::GDAL_HTTP_MAX_RETRY_ENV => Some("   ".into()),
                    "AWS_MAX_ATTEMPTS" => Some("0".into()),
                    _ => None,
                },
                Some("AWS_MAX_ATTEMPTS"),
                3
            )
            .max_retries,
            0
        );
        assert_eq!(
            RetryPolicy::from_lookup_with_fallback(&|_| None, None, 999).max_retries,
            super::MAX_RETRIES_CAP
        );
    }

    #[tokio::test]
    async fn sleep_before_retry_returns_false_when_budget_exhausted() {
        use std::time::Duration;
        use super::sleep_before_retry;

        let past = tokio::time::Instant::now() - Duration::from_millis(10);
        assert!(!sleep_before_retry(Duration::from_millis(1), past).await);

        let tight = tokio::time::Instant::now() + Duration::from_millis(5);
        assert!(!sleep_before_retry(Duration::from_secs(1), tight).await);
    }

    #[tokio::test]
    async fn execute_get_conditional_and_revalidate_handle_edge_cases() {
        use super::{
            FetchSpec, IoError, execute_conditional_get_with_retry, execute_get_with_retry,
            execute_revalidate_with_retry,
        };
        use crate::error::RemoteValidator;

        let srv = MockHttpServer::spawn(|req| match req.path.as_str() {
            "/not-found" => MockResponse::status(404, ""),
            "/full-200" => MockResponse::ok("0123456789")
                .header("ETag", "\"e1\"")
                .header("Last-Modified", "Mon, 01 Jan 2026 00:00:00 GMT"),
            "/bad-cr" => MockResponse::partial("0123", 0, 3, 10),
            "/changed-etag" => MockResponse::partial("0123", 0, 3, 10).header("ETag", "\"e2\""),
            "/not-modified" => MockResponse::status(304, ""),
            _ => MockResponse::ok("ok"),
        })
        .await;
        let addr = srv.addr();

        let client = reqwest::Client::new();
        let metrics = IoMetrics::default();
        let limiter = AimdLimiter::new(2, 8);

        // 1. 404 is non-retryable: fails after exactly 1 attempt even with max_retries = 3.
        srv.reset_hits();
        let url_404 = format!("http://{addr}/not-found");
        let err = execute_get_with_retry(
            || Ok((client.get(&url_404), url_404.clone())),
            FetchSpec {
                range: None,
                max_bytes: Some(1024),
                validator: None,
                max_retries: 3,
            },
            &limiter,
            &metrics,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, IoError::HttpStatus { status: 404, .. }));
        assert_eq!(srv.hits(), 1);

        // 2. 200 OK when requesting a non-zero range start -> RangeNotSupported.
        let url_200 = format!("http://{addr}/full-200");
        let err = execute_get_with_retry(
            || Ok((client.get(&url_200), url_200.clone())),
            FetchSpec {
                range: Some((4, 8)),
                max_bytes: Some(1024),
                validator: None,
                max_retries: 0,
            },
            &limiter,
            &metrics,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, IoError::RangeNotSupported { .. }));

        // 3. 206 with mismatched Content-Range start -> RangeNotSupported.
        let url_bad_cr = format!("http://{addr}/bad-cr");
        let err = execute_get_with_retry(
            || Ok((client.get(&url_bad_cr), url_bad_cr.clone())),
            FetchSpec {
                range: Some((4, 8)),
                max_bytes: Some(1024),
                validator: None,
                max_retries: 0,
            },
            &limiter,
            &metrics,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, IoError::RangeNotSupported { .. }));

        // 4. 206 with changed ETag vs validator -> SourceChanged.
        let url_etag = format!("http://{addr}/changed-etag");
        let v1 = RemoteValidator {
            etag: Some("\"e1\"".into()),
            last_modified: None,
        };
        let err = execute_get_with_retry(
            || Ok((client.get(&url_etag), url_etag.clone())),
            FetchSpec {
                range: Some((0, 4)),
                max_bytes: Some(1024),
                validator: Some(&v1),
                max_retries: 0,
            },
            &limiter,
            &metrics,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, IoError::SourceChanged { .. }));

        // 5. Response exceeding max_bytes cap -> ResponseTooLarge with actual Content-Length.
        let err = execute_get_with_retry(
            || Ok((client.get(&url_200), url_200.clone())),
            FetchSpec {
                range: None,
                max_bytes: Some(5),
                validator: None,
                max_retries: 0,
            },
            &limiter,
            &metrics,
        )
        .await
        .unwrap_err();
        assert!(matches!(
            err,
            IoError::ResponseTooLarge {
                limit: 5,
                actual: Some(10)
            }
        ));

        // 6. Conditional GET: 304 -> Ok(None), 200 -> Ok(Some(RangeResponse)), 404 -> Err.
        let url_304 = format!("http://{addr}/not-modified");
        let res_304 = execute_conditional_get_with_retry(
            || Ok((client.get(&url_304), url_304.clone())),
            1024,
            0,
            &limiter,
            &metrics,
        )
        .await
        .unwrap();
        assert!(res_304.is_none());

        let res_200 = execute_conditional_get_with_retry(
            || Ok((client.get(&url_200), url_200.clone())),
            1024,
            0,
            &limiter,
            &metrics,
        )
        .await
        .unwrap()
        .expect("200 should return Some(RangeResponse)");
        assert_eq!(res_200.bytes.as_ref(), b"0123456789");
        assert_eq!(res_200.etag.as_deref(), Some("\"e1\""));
        assert_eq!(res_200.total_size, Some(10));

        // 7. Revalidate with empty validator short-circuits to Ok(false) with 0 network calls.
        srv.reset_hits();
        let empty_v = RemoteValidator::default();
        let reval = execute_revalidate_with_retry(
            || Ok((client.get(&url_200), url_200.clone())),
            &empty_v,
            0,
            &limiter,
            &metrics,
        )
        .await
        .unwrap();
        assert!(!reval);
        assert_eq!(srv.hits(), 0);
    }

    #[tokio::test]
    async fn revalidate_206_holds_origin_permit_across_body_drain_and_drop_1666() {
        use std::time::Duration;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;
        use crate::backend::RemoteValidator;
        use super::execute_revalidate_with_retry;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let headers_sent = Arc::new(tokio::sync::Notify::new());
        let headers_sent_srv = headers_sent.clone();
        let srv = tokio::spawn(async move {
            if let Ok((mut sock, _)) = listener.accept().await {
                let mut buf = [0u8; 1024];
                let _ = sock.read(&mut buf).await;
                let hdr = "HTTP/1.1 206 Partial Content\r\nETag: \"v1\"\r\nContent-Range: bytes 0-0/10\r\nContent-Length: 1\r\n\r\n";
                let _ = sock.write_all(hdr.as_bytes()).await;
                let _ = sock.flush().await;
                headers_sent_srv.notify_one();
                // Intentionally withhold the 1-byte body to stall the drain.
                std::future::pending::<()>().await;
            }
        });

        let client = reqwest::Client::new();
        let url = format!("http://{addr}/trickle.tif");
        let limiter = Arc::new(AimdLimiter::new(1, 1));
        let metrics = Arc::new(IoMetrics::default());
        let validator = RemoteValidator {
            etag: Some("\"v1\"".into()),
            last_modified: None,
        };

        let mut reval_fut = Box::pin(execute_revalidate_with_retry(
            || Ok((client.get(&url).header("Range", "bytes=0-0"), url.clone())),
            &validator,
            0,
            &limiter,
            &metrics,
        ));

        // Drive reval_fut until headers are sent and the 1-byte body drain is stalled.
        tokio::select! {
            _ = &mut reval_fut => panic!("revalidation should remain stalled on 1-byte body"),
            _ = headers_sent.notified() => {}
        }
        // Give reqwest a tick to receive headers and enter `resp.bytes().await`.
        tokio::select! {
            _ = &mut reval_fut => panic!("revalidation should remain stalled on 1-byte body"),
            _ = tokio::time::sleep(Duration::from_millis(30)) => {}
        }
        assert_eq!(
            limiter.in_flight(),
            1,
            "origin AimdPermit must stay held while 206 body drain is stalled"
        );

        // Dropping the cancelled future must release the permit immediately.
        drop(reval_fut);
        assert_eq!(
            limiter.in_flight(),
            0,
            "dropping stalled revalidation must release origin AimdPermit immediately"
        );

        srv.abort();
    }

    #[tokio::test]
    async fn shrunk_validated_object_416_with_changed_etag_returns_source_changed_1901() {
        use super::{FetchSpec, execute_get_with_retry};
        use crate::error::{IoError, IoMetrics, RemoteValidator};
        use crate::limiter::AimdLimiter;

        let srv = MockHttpServer::spawn(|_| {
            MockResponse::status(416, "")
                .header("ETag", "\"v2\"")
                .header("Content-Range", "bytes */64")
        })
        .await;
        let addr = srv.addr();

        let client = reqwest::Client::new();
        let url = format!("http://{addr}/shrunk.tif");
        let limiter = AimdLimiter::new(4, 4);
        let metrics = IoMetrics::default();
        let pinned = RemoteValidator {
            etag: Some("\"v1\"".into()),
            last_modified: None,
        };

        // Pinned read receiving 416 with changed ETag must surface SourceChanged.
        let err = execute_get_with_retry(
            || Ok((client.get(&url).header("Range", "bytes=4096-8191"), url.clone())),
            FetchSpec {
                range: Some((4096, 8192)),
                max_bytes: Some(4096),
                validator: Some(&pinned),
                max_retries: 0,
            },
            &limiter,
            &metrics,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, IoError::SourceChanged { .. }),
            "expected SourceChanged on 416 with changed ETag, got {err:?}"
        );

        // Unpinned read receiving 416 still returns HttpStatus { status: 416 }.
        let err_unpinned = execute_get_with_retry(
            || Ok((client.get(&url).header("Range", "bytes=4096-8191"), url.clone())),
            FetchSpec {
                range: Some((4096, 8192)),
                max_bytes: Some(4096),
                validator: None,
                max_retries: 0,
            },
            &limiter,
            &metrics,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err_unpinned, IoError::HttpStatus { status: 416, .. }),
            "expected HttpStatus 416 on unpinned 416, got {err_unpinned:?}"
        );

        assert_eq!(srv.hits(), 2);
    }

    #[tokio::test]
    async fn chunked_oversized_200_on_ranged_get_returns_range_not_supported_1901() {
        use super::{FetchSpec, execute_get_with_retry};
        use crate::error::{IoError, IoMetrics};
        use crate::limiter::AimdLimiter;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 2048];
            let _ = sock.read(&mut buf).await;
            let payload = vec![b'A'; 64];
            let header = format!(
                "HTTP/1.1 200 OK\r\n\
                 Transfer-Encoding: chunked\r\n\
                 Connection: close\r\n\r\n\
                 {:x}\r\n",
                payload.len()
            );
            let _ = sock.write_all(header.as_bytes()).await;
            let _ = sock.write_all(&payload).await;
            let _ = sock.write_all(b"\r\n0\r\n\r\n").await;
            let _ = sock.flush().await;
        });

        let client = reqwest::Client::new();
        let url = format!("http://{addr}/chunked.tif");
        let limiter = AimdLimiter::new(4, 4);
        let metrics = IoMetrics::default();

        let err = execute_get_with_retry(
            || Ok((client.get(&url).header("Range", "bytes=0-15"), url.clone())),
            FetchSpec {
                range: Some((0, 16)),
                max_bytes: Some(16),
                validator: None,
                max_retries: 0,
            },
            &limiter,
            &metrics,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, IoError::RangeNotSupported { .. }),
            "expected RangeNotSupported on chunked oversized 200, got {err:?}"
        );

        srv.await.unwrap();
    }
}
