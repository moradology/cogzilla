use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use cogzilla_raster::telemetry::{AtomicHistogram, HistogramSnapshot, duration_to_us};
use parking_lot::Mutex;
use tokio::sync::oneshot;

use crate::error::IoError;

/// Inclusive upper bounds (in microseconds) for `cogzilla_upstream_permit_wait_seconds`.
pub const UPSTREAM_PERMIT_WAIT_US_BOUNDS: [u64; 16] = [
    100, 500, 1_000, 5_000, 10_000, 25_000, 50_000, 100_000, 250_000, 500_000, 1_000_000,
    2_500_000, 5_000_000, 10_000_000, 30_000_000, 60_000_000,
];

/// Outcome of a FIFO slow-path upstream concurrency permit wait.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum UpstreamPermitWaitOutcome {
    Acquired = 0,
    Abandoned = 1,
}

impl UpstreamPermitWaitOutcome {
    pub const ALL: [Self; 2] = [Self::Acquired, Self::Abandoned];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Acquired => "acquired",
            Self::Abandoned => "abandoned",
        }
    }
}

/// Phase in which an upstream concurrency permit acquisition timed out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum UpstreamPermitTimeoutPhase {
    Wait = 0,
    NoWait = 1,
    DeadlineBeforeWait = 2,
}

impl UpstreamPermitTimeoutPhase {
    pub const ALL: [Self; 3] = [Self::Wait, Self::NoWait, Self::DeadlineBeforeWait];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Wait => "wait",
            Self::NoWait => "no_wait",
            Self::DeadlineBeforeWait => "deadline_before_wait",
        }
    }
}

struct OriginPermitMetrics {
    wait: [AtomicHistogram<16>; 2],
    waiters: AtomicUsize,
    timeouts: [AtomicU64; 3],
}

impl OriginPermitMetrics {
    fn new() -> Self {
        Self {
            wait: std::array::from_fn(|_| AtomicHistogram::new()),
            waiters: AtomicUsize::new(0),
            timeouts: std::array::from_fn(|_| AtomicU64::new(0)),
        }
    }

    #[inline]
    fn record_timeout(&self, phase: UpstreamPermitTimeoutPhase) {
        self.timeouts[phase.index()].fetch_add(1, Ordering::Relaxed);
    }

    fn snapshot(&self) -> OriginPermitWaitSnapshot {
        OriginPermitWaitSnapshot {
            wait: std::array::from_fn(|i| self.wait[i].snapshot()),
            waiters: self.waiters.load(Ordering::Relaxed),
            timeouts: std::array::from_fn(|i| self.timeouts[i].load(Ordering::Relaxed)),
        }
    }
}

/// Point-in-time snapshot of [`OriginLimiterPool`] FIFO permit wait telemetry.
#[derive(Debug, Clone, Copy)]
pub struct OriginPermitWaitSnapshot {
    pub wait: [HistogramSnapshot<16>; 2],
    pub waiters: usize,
    pub timeouts: [u64; 3],
}

/// Default per-origin maximum concurrent upstream fetches (`COGZILLA_MAX_UPSTREAM_FETCHES`).
pub const DEFAULT_UPSTREAM_MAX_FETCHES: usize = 64;
/// Default per-origin minimum concurrent upstream fetches (AIMD floor).
pub const DEFAULT_UPSTREAM_MIN_FETCHES: usize = 4;
/// Default maximum number of distinct upstream origins tracked in [`OriginLimiterPool`]
/// (`COGZILLA_MAX_UPSTREAM_ORIGINS`).
pub const DEFAULT_UPSTREAM_MAX_ORIGINS: usize = 1024;
/// Default maximum seconds to wait for a per-origin concurrency permit
/// (`COGZILLA_UPSTREAM_PERMIT_TIMEOUT_SECS`).
pub const DEFAULT_UPSTREAM_PERMIT_TIMEOUT_SECS: u64 = 30;
/// Default total wall-clock deadline in seconds for an upstream fetch including retries and body
/// streaming (`COGZILLA_UPSTREAM_FETCH_DEADLINE_SECS`).
pub const DEFAULT_UPSTREAM_FETCH_DEADLINE_SECS: u64 = 60;

fn parse_env_positive_usize(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(default)
}

fn parse_env_positive_u64(key: &str) -> Option<u64> {
    std::env::var(key)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&n| n > 0)
}

pub(crate) fn env_permit_timeout() -> Duration {
    Duration::from_secs(
        parse_env_positive_u64("COGZILLA_UPSTREAM_PERMIT_TIMEOUT_SECS")
            .unwrap_or(DEFAULT_UPSTREAM_PERMIT_TIMEOUT_SECS),
    )
}

pub(crate) fn env_fetch_deadline(read_timeout: Duration) -> Duration {
    if let Some(secs) = parse_env_positive_u64("COGZILLA_UPSTREAM_FETCH_DEADLINE_SECS") {
        return Duration::from_secs(secs);
    }
    Duration::from_secs(DEFAULT_UPSTREAM_FETCH_DEADLINE_SECS).max(read_timeout)
}

struct LimiterState {
    limit: f64,
    in_flight: usize,
    throttles: u64,
    waiters: VecDeque<oneshot::Sender<()>>,
}

/// Throttle-only AIMD (Additive Increase, Multiplicative Decrease) concurrency limiter for
/// a single upstream origin (HTTP host, or S3/GCS/Azure bucket + endpoint).
///
/// - Starts at `max_limit` (no cold-start penalty on healthy upstreams).
/// - **Multiplicative decrease (`× 0.7`, floor `min_limit`)** only on explicit upstream distress
///   (`429`, `503` with `Retry-After`, or request/fetch timeouts) — ignores RTT and generic origin
///   errors (`500`/`502`/`504`/bare `503`) so variable byte-range sizes or broken URLs never cause
///   spurious throttling.
/// - **Additive increase (`+0.25` per clean response, i.e. `+1` every 4 successes)** back up to
///   `max_limit`.
/// - Strictly FIFO waiter queue with direct permit handoff (zero thundering herd, zero spurious
///   wakeups during throttle drain, zero barging starvation).
/// - Bounded permit-wait timeout ([`Self::acquire_timeout`] / [`Self::acquire_until`]) and total
///   fetch deadline ([`Self::fetch_deadline`]) prevent saturated or trickle origins from stalling
///   requests indefinitely.
/// - RAII [`AimdPermit`] and cancellation guard guarantee `in_flight` and queued waiters never leak
///   on task abort or timeout.
pub struct AimdLimiter {
    min_limit: usize,
    max_limit: usize,
    permit_timeout: Duration,
    fetch_deadline: Duration,
    state: Mutex<LimiterState>,
    metrics: Option<Arc<OriginPermitMetrics>>,
}

impl std::fmt::Debug for AimdLimiter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let st = self.state.lock();
        f.debug_struct("AimdLimiter")
            .field("min_limit", &self.min_limit)
            .field("max_limit", &self.max_limit)
            .field("current_limit", &self.effective_limit(st.limit))
            .field("in_flight", &st.in_flight)
            .field("throttles", &st.throttles)
            .field("permit_timeout", &self.permit_timeout)
            .field("fetch_deadline", &self.fetch_deadline)
            .finish_non_exhaustive()
    }
}

impl AimdLimiter {
    pub fn new(min_limit: usize, max_limit: usize) -> Self {
        Self::with_deadlines(
            min_limit,
            max_limit,
            Duration::from_secs(DEFAULT_UPSTREAM_PERMIT_TIMEOUT_SECS),
            Duration::from_secs(DEFAULT_UPSTREAM_FETCH_DEADLINE_SECS),
        )
    }

    pub fn with_deadlines(
        min_limit: usize,
        max_limit: usize,
        permit_timeout: Duration,
        fetch_deadline: Duration,
    ) -> Self {
        let max_limit = max_limit.max(1);
        let min_limit = min_limit.max(1).min(max_limit);
        Self {
            min_limit,
            max_limit,
            permit_timeout,
            fetch_deadline,
            state: Mutex::new(LimiterState {
                limit: max_limit as f64,
                in_flight: 0,
                throttles: 0,
                waiters: VecDeque::new(),
            }),
            metrics: None,
        }
    }

    fn with_deadlines_and_metrics(
        min_limit: usize,
        max_limit: usize,
        permit_timeout: Duration,
        fetch_deadline: Duration,
        metrics: Arc<OriginPermitMetrics>,
    ) -> Self {
        let mut limiter = Self::with_deadlines(min_limit, max_limit, permit_timeout, fetch_deadline);
        limiter.metrics = Some(metrics);
        limiter
    }

    /// Override the maximum time a caller waits for a concurrency permit.
    pub fn with_permit_timeout(mut self, timeout: Duration) -> Self {
        self.permit_timeout = timeout;
        self
    }

    /// Override the total wall-clock fetch deadline enforced across send, retries, and body read.
    pub fn with_fetch_deadline(mut self, deadline: Duration) -> Self {
        self.fetch_deadline = deadline;
        self
    }

    /// Construct from `COGZILLA_MAX_UPSTREAM_FETCHES` (default `64`, floor `4`),
    /// `COGZILLA_UPSTREAM_PERMIT_TIMEOUT_SECS` (default `30`), and
    /// `COGZILLA_UPSTREAM_FETCH_DEADLINE_SECS` (default `60`).
    pub fn from_env() -> Self {
        let max_limit = parse_env_positive_usize(
            "COGZILLA_MAX_UPSTREAM_FETCHES",
            DEFAULT_UPSTREAM_MAX_FETCHES,
        );
        let read_timeout = Duration::from_secs(parse_env_positive_u64("GDAL_HTTP_TIMEOUT").unwrap_or(30));
        Self::with_deadlines(
            DEFAULT_UPSTREAM_MIN_FETCHES.min(max_limit),
            max_limit,
            env_permit_timeout(),
            env_fetch_deadline(read_timeout),
        )
    }

    #[inline]
    pub fn min_limit(&self) -> usize {
        self.min_limit
    }

    #[inline]
    pub fn max_limit(&self) -> usize {
        self.max_limit
    }

    #[inline]
    pub fn permit_timeout(&self) -> Duration {
        self.permit_timeout
    }

    #[inline]
    pub fn fetch_deadline(&self) -> Duration {
        self.fetch_deadline
    }

    #[inline]
    fn effective_limit(&self, raw_limit: f64) -> usize {
        (raw_limit.floor() as usize).clamp(self.min_limit, self.max_limit)
    }

    /// Hand off available capacity directly to queued FIFO waiters, skipping any whose task was
    /// already cancelled. Caller must hold `self.state`.
    fn wake_waiters_locked(&self, st: &mut LimiterState) {
        let eff = self.effective_limit(st.limit);
        while st.in_flight < eff {
            let Some(tx) = st.waiters.pop_front() else {
                break;
            };
            if tx.send(()).is_ok() {
                st.in_flight += 1;
            }
        }
    }

    /// Acquire a concurrency permit, waiting asynchronously in FIFO order if
    /// `in_flight >= current_limit`.
    /// Cancel-safe: dropping the returned future at any point never leaks a permit or waiter.
    pub async fn acquire(&self) -> AimdPermit<'_> {
        let rx = {
            let mut st = self.state.lock();
            if st.waiters.is_empty() && st.in_flight < self.effective_limit(st.limit) {
                st.in_flight += 1;
                return AimdPermit {
                    limiter: self,
                    finished: false,
                };
            }
            let (tx, rx) = oneshot::channel();
            st.waiters.push_back(tx);
            rx
        };

        struct WaiterGuard<'a> {
            limiter: &'a AimdLimiter,
            rx: oneshot::Receiver<()>,
            acquired: bool,
            started_at: Option<Instant>,
        }
        impl Drop for WaiterGuard<'_> {
            fn drop(&mut self) {
                if !self.acquired {
                    self.rx.close();
                    // If a permit was handed to us right as we were cancelled, release it.
                    if self.rx.try_recv().is_ok() {
                        self.limiter.release_neutral();
                    } else {
                        // Prune closed waiters so repeated timeouts on a saturated origin cannot
                        // accumulate unbounded dead senders in `st.waiters`.
                        let mut st = self.limiter.state.lock();
                        st.waiters.retain(|tx| !tx.is_closed());
                    }
                    if let (Some(metrics), Some(started_at)) =
                        (&self.limiter.metrics, self.started_at)
                    {
                        metrics.wait[UpstreamPermitWaitOutcome::Abandoned.index()].observe(
                            &UPSTREAM_PERMIT_WAIT_US_BOUNDS,
                            duration_to_us(started_at.elapsed()),
                        );
                        metrics.waiters.fetch_sub(1, Ordering::Relaxed);
                    }
                }
            }
        }

        let started_at = self.metrics.as_ref().map(|metrics| {
            metrics.waiters.fetch_add(1, Ordering::Relaxed);
            Instant::now()
        });
        let mut guard = WaiterGuard {
            limiter: self,
            rx,
            acquired: false,
            started_at,
        };
        let _ = (&mut guard.rx).await;
        guard.acquired = true;
        if let (Some(metrics), Some(started_at)) = (&self.metrics, guard.started_at) {
            metrics.wait[UpstreamPermitWaitOutcome::Acquired.index()].observe(
                &UPSTREAM_PERMIT_WAIT_US_BOUNDS,
                duration_to_us(started_at.elapsed()),
            );
            metrics.waiters.fetch_sub(1, Ordering::Relaxed);
        }
        AimdPermit {
            limiter: self,
            finished: false,
        }
    }

    /// Acquire a concurrency permit, failing with [`IoError::UpstreamTimeout`] if no permit
    /// becomes available within `timeout`.
    pub async fn acquire_timeout(&self, timeout: Duration) -> Result<AimdPermit<'_>, IoError> {
        if timeout.is_zero() {
            let mut st = self.state.lock();
            if st.waiters.is_empty() && st.in_flight < self.effective_limit(st.limit) {
                st.in_flight += 1;
                return Ok(AimdPermit {
                    limiter: self,
                    finished: false,
                });
            }
            let limit = self.effective_limit(st.limit);
            let in_flight = st.in_flight;
            drop(st);
            if let Some(metrics) = &self.metrics {
                metrics.record_timeout(UpstreamPermitTimeoutPhase::NoWait);
            }
            return Err(IoError::UpstreamTimeout(format!(
                "timed out waiting for upstream concurrency permit (limit={limit}, in_flight={in_flight})"
            )));
        }

        match tokio::time::timeout(timeout, self.acquire()).await {
            Ok(permit) => Ok(permit),
            Err(_) => {
                if let Some(metrics) = &self.metrics {
                    metrics.record_timeout(UpstreamPermitTimeoutPhase::Wait);
                }
                Err(IoError::UpstreamTimeout(format!(
                    "timed out after {:.2}s waiting for upstream concurrency permit (limit={}, in_flight={})",
                    timeout.as_secs_f64(),
                    self.current_limit(),
                    self.in_flight(),
                )))
            }
        }
    }

    /// Acquire a concurrency permit, bounded by both `self.permit_timeout` and `overall_deadline`.
    pub async fn acquire_until(
        &self,
        overall_deadline: tokio::time::Instant,
    ) -> Result<AimdPermit<'_>, IoError> {
        let now = tokio::time::Instant::now();
        if now >= overall_deadline {
            if let Some(metrics) = &self.metrics {
                metrics.record_timeout(UpstreamPermitTimeoutPhase::DeadlineBeforeWait);
            }
            return Err(IoError::UpstreamTimeout(format!(
                "upstream fetch exceeded total deadline of {:.2}s before acquiring permit",
                self.fetch_deadline.as_secs_f64()
            )));
        }
        let remaining = overall_deadline.saturating_duration_since(now);
        let wait = self.permit_timeout.min(remaining);
        self.acquire_timeout(wait).await
    }

    pub fn current_limit(&self) -> usize {
        let st = self.state.lock();
        self.effective_limit(st.limit)
    }

    pub fn in_flight(&self) -> usize {
        self.state.lock().in_flight
    }

    pub fn waiter_count(&self) -> usize {
        self.state
            .lock()
            .waiters
            .iter()
            .filter(|tx| !tx.is_closed())
            .count()
    }

    pub fn throttle_events(&self) -> u64 {
        self.state.lock().throttles
    }

    fn release_success(&self) {
        let mut st = self.state.lock();
        st.in_flight = st.in_flight.saturating_sub(1);
        if st.limit < self.max_limit as f64 {
            st.limit = (st.limit + 0.25).min(self.max_limit as f64);
        }
        self.wake_waiters_locked(&mut st);
    }

    fn release_throttle(&self) {
        let mut st = self.state.lock();
        st.in_flight = st.in_flight.saturating_sub(1);
        st.throttles += 1;
        st.limit = (st.limit * 0.7).max(self.min_limit as f64);
        self.wake_waiters_locked(&mut st);
    }

    fn release_neutral(&self) {
        let mut st = self.state.lock();
        st.in_flight = st.in_flight.saturating_sub(1);
        self.wake_waiters_locked(&mut st);
    }
}

/// RAII concurrency permit for a single upstream HTTP/S3 fetch attempt.
pub struct AimdPermit<'a> {
    limiter: &'a AimdLimiter,
    finished: bool,
}

impl std::fmt::Debug for AimdPermit<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AimdPermit")
            .field("finished", &self.finished)
            .finish_non_exhaustive()
    }
}

impl AimdPermit<'_> {
    /// Mark this attempt as clean (`200`/`206`/`304`), gently recovering the concurrency window.
    pub fn on_success(mut self) {
        self.finished = true;
        self.limiter.release_success();
    }

    /// Mark this attempt as throttled/timed out (`429`, `503` with `Retry-After`, or timeout),
    /// backing off ×0.7 for this origin.
    pub fn on_throttle(mut self) {
        self.finished = true;
        self.limiter.release_throttle();
    }
}

impl Drop for AimdPermit<'_> {
    fn drop(&mut self) {
        if !self.finished {
            self.limiter.release_neutral();
        }
    }
}

struct OriginPoolEntry {
    limiter: Arc<AimdLimiter>,
    last_used: u64,
}

struct OriginPoolState {
    entries: HashMap<String, OriginPoolEntry>,
    /// Weak handles to evicted-but-still-referenced limiters so any live `CogSource` holding
    /// an `Arc<AimdLimiter>` shares the exact same limiter instance (`Arc::ptr_eq`) if the
    /// origin is requested again before all holders drop it (#1631).
    retained: HashMap<String, (std::sync::Weak<AimdLimiter>, u64)>,
    tick: u64,
    evicted_throttles: u64,
}

/// Bounded per-origin pool of [`AimdLimiter`] instances.
///
/// Each distinct upstream origin (HTTP `scheme://host[:port]`, or S3/GCS/Azure bucket + endpoint)
/// gets its own independent [`AimdLimiter`] so failures, throttling, or slow trickle responses on
/// one origin can never reduce concurrency or stall requests to unrelated healthy origins.
///
/// When the number of tracked origins reaches `max_origins`, the least-recently-used idle origin
/// (with `in_flight == 0` and no active waiters) is evicted so unbounded distinct client-chosen hosts
/// cannot leak memory. Evicted origins' throttle counts are folded into a monotonic accumulator so
/// aggregate telemetry never decreases.
pub struct OriginLimiterPool {
    min_limit: usize,
    max_limit: usize,
    max_origins: usize,
    permit_timeout: Duration,
    fetch_deadline: Duration,
    state: Mutex<OriginPoolState>,
    metrics: Arc<OriginPermitMetrics>,
}

impl std::fmt::Debug for OriginLimiterPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let st = self.state.lock();
        let origins = st.entries.len();
        let in_flight: usize = st.entries.values().map(|e| e.limiter.in_flight()).sum();
        let throttles = st.evicted_throttles
            + st
                .entries
                .values()
                .map(|e| e.limiter.throttle_events())
                .sum::<u64>();
        let current_limit = if st.entries.is_empty() {
            self.max_limit
        } else {
            st.entries.values().map(|e| e.limiter.current_limit()).sum()
        };
        f.debug_struct("OriginLimiterPool")
            .field("min_limit", &self.min_limit)
            .field("max_limit", &self.max_limit)
            .field("max_origins", &self.max_origins)
            .field("origins", &origins)
            .field("current_limit", &current_limit)
            .field("in_flight", &in_flight)
            .field("throttles", &throttles)
            .field("permit_timeout", &self.permit_timeout)
            .field("fetch_deadline", &self.fetch_deadline)
            .finish_non_exhaustive()
    }
}

impl OriginLimiterPool {
    pub fn new(min_limit: usize, max_limit: usize) -> Self {
        Self::with_capacity(min_limit, max_limit, DEFAULT_UPSTREAM_MAX_ORIGINS)
    }

    pub fn with_capacity(min_limit: usize, max_limit: usize, max_origins: usize) -> Self {
        let max_limit = max_limit.max(1);
        let min_limit = min_limit.max(1).min(max_limit);
        Self {
            min_limit,
            max_limit,
            max_origins: max_origins.max(1),
            permit_timeout: Duration::from_secs(DEFAULT_UPSTREAM_PERMIT_TIMEOUT_SECS),
            fetch_deadline: Duration::from_secs(DEFAULT_UPSTREAM_FETCH_DEADLINE_SECS),
            state: Mutex::new(OriginPoolState {
                entries: HashMap::new(),
                retained: HashMap::new(),
                tick: 0,
                evicted_throttles: 0,
            }),
            metrics: Arc::new(OriginPermitMetrics::new()),
        }
    }

    /// Lock-free snapshot of FIFO slow-path permit wait durations, live waiters, and timeout phases.
    pub fn permit_wait_snapshot(&self) -> OriginPermitWaitSnapshot {
        self.metrics.snapshot()
    }

    pub fn with_permit_timeout(mut self, timeout: Duration) -> Self {
        self.permit_timeout = timeout;
        self
    }

    pub fn with_fetch_deadline(mut self, deadline: Duration) -> Self {
        self.fetch_deadline = deadline;
        self
    }

    /// Construct from `COGZILLA_MAX_UPSTREAM_FETCHES`, `COGZILLA_MAX_UPSTREAM_ORIGINS`,
    /// `COGZILLA_UPSTREAM_PERMIT_TIMEOUT_SECS`, and `COGZILLA_UPSTREAM_FETCH_DEADLINE_SECS`.
    pub fn from_env() -> Self {
        let max_limit = parse_env_positive_usize(
            "COGZILLA_MAX_UPSTREAM_FETCHES",
            DEFAULT_UPSTREAM_MAX_FETCHES,
        );
        let max_origins = parse_env_positive_usize(
            "COGZILLA_MAX_UPSTREAM_ORIGINS",
            DEFAULT_UPSTREAM_MAX_ORIGINS,
        );
        let read_timeout =
            Duration::from_secs(parse_env_positive_u64("GDAL_HTTP_TIMEOUT").unwrap_or(30));
        Self::with_capacity(
            DEFAULT_UPSTREAM_MIN_FETCHES.min(max_limit),
            max_limit,
            max_origins,
        )
        .with_permit_timeout(env_permit_timeout())
        .with_fetch_deadline(env_fetch_deadline(read_timeout))
    }

    /// Return (or create) the [`AimdLimiter`] dedicated to `origin`.
    pub fn for_origin(&self, origin: &str) -> Arc<AimdLimiter> {
        let mut st = self.state.lock();
        st.tick = st.tick.wrapping_add(1);
        let tick = st.tick;

        if let Some(entry) = st.entries.get_mut(origin) {
            entry.last_used = tick;
            return Arc::clone(&entry.limiter);
        }

        // Evict least-recently-used idle origins when at capacity, preserving a `Weak` handle in
        // `retained` while any external `CogSource` still holds an `Arc<AimdLimiter>` so live
        // origins never split across two limiters (#1631).
        while st.entries.len() >= self.max_origins {
            let victim = st
                .entries
                .iter()
                .filter(|(_, e)| e.limiter.in_flight() == 0 && e.limiter.waiter_count() == 0)
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| k.clone());
            let Some(key) = victim else {
                // Every tracked origin has active in-flight requests; allow temporary overshoot
                // rather than splitting an active origin across two limiters.
                break;
            };
            if let Some(removed) = st.entries.remove(&key) {
                let evicted_count = removed.limiter.throttle_events();
                st.evicted_throttles = st.evicted_throttles.saturating_add(evicted_count);
                if Arc::strong_count(&removed.limiter) > 1 {
                    st.retained
                        .insert(key, (Arc::downgrade(&removed.limiter), evicted_count));
                }
            }
        }
        // Opportunistically prune dead weak handles so `retained` stays bounded.
        if st.retained.len() > self.max_origins.saturating_mul(2) {
            st.retained.retain(|_, (w, _)| w.strong_count() > 0);
        }

        let limiter = if let Some((weak, counted_throttles)) = st.retained.remove(origin)
            && let Some(live) = weak.upgrade()
        {
            st.evicted_throttles = st.evicted_throttles.saturating_sub(counted_throttles);
            live
        } else {
            Arc::new(AimdLimiter::with_deadlines_and_metrics(
                self.min_limit,
                self.max_limit,
                self.permit_timeout,
                self.fetch_deadline,
                Arc::clone(&self.metrics),
            ))
        };
        st.entries.insert(
            origin.to_string(),
            OriginPoolEntry {
                limiter: Arc::clone(&limiter),
                last_used: tick,
            },
        );
        limiter
    }

    /// Look up an already-tracked origin limiter without inserting a new entry.
    pub fn get_origin(&self, origin: &str) -> Option<Arc<AimdLimiter>> {
        let st = self.state.lock();
        st.entries.get(origin).map(|e| Arc::clone(&e.limiter))
    }

    /// Aggregate concurrency limit across tracked origins (or the configured per-origin `max_limit`
    /// when no origins have been accessed yet).
    pub fn current_limit(&self) -> usize {
        let st = self.state.lock();
        if st.entries.is_empty() {
            self.max_limit
        } else {
            st.entries.values().map(|e| e.limiter.current_limit()).sum()
        }
    }

    /// Total in-flight upstream requests across all tracked origins.
    pub fn in_flight(&self) -> usize {
        let st = self.state.lock();
        st.entries.values().map(|e| e.limiter.in_flight()).sum()
    }

    /// Monotonic total throttle events across all tracked and previously evicted origins.
    pub fn throttle_events(&self) -> u64 {
        let st = self.state.lock();
        st.evicted_throttles
            .saturating_add(st.entries.values().map(|e| e.limiter.throttle_events()).sum())
    }

    /// Number of origins currently tracked in the pool.
    pub fn origin_count(&self) -> usize {
        self.state.lock().entries.len()
    }

    #[inline]
    pub fn min_limit(&self) -> usize {
        self.min_limit
    }

    #[inline]
    pub fn max_limit(&self) -> usize {
        self.max_limit
    }

    #[inline]
    pub fn max_origins(&self) -> usize {
        self.max_origins
    }

    #[inline]
    pub fn permit_timeout(&self) -> Duration {
        self.permit_timeout
    }

    #[inline]
    pub fn fetch_deadline(&self) -> Duration {
        self.fetch_deadline
    }
}

fn normalize_endpoint(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    if let Ok(url) = reqwest::Url::parse(trimmed) {
        let origin = url.origin().ascii_serialization();
        if origin != "null" {
            return origin;
        }
    }
    trimmed.to_ascii_lowercase()
}

/// Derive the canonical per-origin limiter key for any remote URI.
///
/// - HTTP(S) (including `/vsicurl/http(s)://...`): normalized `scheme://host[:port]` via RFC 6454
///   origin serialization (default ports 80/443 stripped, host lowercased).
/// - S3 (`s3://`, `/vsis3/`): `s3:<endpoint_or_aws>:<bucket>`.
/// - GCS (`gs://`, `/vsigs/`): `gs:<endpoint_or_default>:<bucket>`.
/// - Azure (`az://`, `abfs://`, `abfss://`, `/vsiaz/`):
///   `az:<endpoint_or_azure>:<account>/<container>`.
pub fn upstream_origin_key(
    uri: &str,
    s3_endpoint: Option<&str>,
    gcs_endpoint: Option<&str>,
    azure_endpoint: Option<&str>,
) -> String {
    if let Some((bucket, _)) = crate::s3::parse_s3_uri(uri) {
        let ep = s3_endpoint
            .filter(|s| !s.trim().is_empty())
            .map(normalize_endpoint)
            .unwrap_or_else(|| "aws".to_string());
        return format!("s3:{ep}:{bucket}");
    }
    if let Some((bucket, _)) = crate::cloud::parse_gcs_uri(uri) {
        let ep = gcs_endpoint
            .filter(|s| !s.trim().is_empty())
            .map(normalize_endpoint)
            .unwrap_or_else(|| "gcs".to_string());
        return format!("gs:{ep}:{bucket}");
    }
    if let Some(target) = crate::cloud::parse_azure_uri(uri, None) {
        let ep = azure_endpoint
            .filter(|s| !s.trim().is_empty())
            .map(normalize_endpoint)
            .unwrap_or_else(|| "azure".to_string());
        return format!("az:{ep}:{}/{}", target.account, target.container);
    }
    let http_uri = uri.strip_prefix("/vsicurl/").unwrap_or(uri);
    if (http_uri.starts_with("http://") || http_uri.starts_with("https://"))
        && let Ok(url) = reqwest::Url::parse(http_uri)
    {
        let origin = url.origin().ascii_serialization();
        if origin != "null" {
            return origin;
        }
    }
    "default".to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn backs_off_on_throttle_and_recovers_additively() {
        let lim = AimdLimiter::new(4, 20);
        assert_eq!(lim.current_limit(), 20);

        // Throttle cuts 20 -> 14 -> 9 -> 6 -> 4 (floor)
        lim.acquire().await.on_throttle();
        assert_eq!(lim.current_limit(), 14);
        lim.acquire().await.on_throttle();
        assert_eq!(lim.current_limit(), 9);
        for _ in 0..10 {
            lim.acquire().await.on_throttle();
        }
        assert_eq!(lim.current_limit(), 4);
        assert_eq!(lim.in_flight(), 0);

        // 4 clean successes bump limit by +1 (4 -> 5)
        for _ in 0..4 {
            lim.acquire().await.on_success();
        }
        assert_eq!(lim.current_limit(), 5);

        // Many clean successes recover back to max_limit (20), never above
        for _ in 0..200 {
            lim.acquire().await.on_success();
        }
        assert_eq!(lim.current_limit(), 20);
        assert_eq!(lim.in_flight(), 0);
    }

    #[tokio::test]
    async fn dropped_permit_never_leaks_and_wakes_waiter() {
        let lim = Arc::new(AimdLimiter::new(1, 1));
        let p = lim.acquire().await;
        assert_eq!(lim.in_flight(), 1);

        let lim2 = lim.clone();
        let waiter = tokio::spawn(async move {
            let p2 = lim2.acquire().await;
            p2.on_success();
        });
        tokio::task::yield_now().await;
        drop(p);
        tokio::time::timeout(Duration::from_secs(1), waiter)
            .await
            .expect("waiter deadlocked after permit drop")
            .unwrap();
        assert_eq!(lim.in_flight(), 0);
    }

    #[tokio::test]
    async fn acquire_timeout_returns_upstream_timeout_and_prunes_waiters() {
        let lim = Arc::new(AimdLimiter::new(1, 1));
        let _held = lim.acquire().await;
        assert_eq!(lim.in_flight(), 1);

        for _ in 0..5 {
            let err = lim
                .acquire_timeout(Duration::from_millis(25))
                .await
                .expect_err("saturated limiter must time out");
            assert!(
                matches!(err, IoError::UpstreamTimeout(_)),
                "expected UpstreamTimeout, got {err:?}"
            );
        }
        assert_eq!(lim.waiter_count(), 0, "timed-out waiters must be pruned");
        assert_eq!(lim.in_flight(), 1);

        drop(_held);
        assert_eq!(lim.in_flight(), 0);
        let p = lim
            .acquire_timeout(Duration::from_millis(50))
            .await
            .expect("permit should succeed after holder drops");
        p.on_success();
        assert_eq!(lim.in_flight(), 0);
    }

    #[tokio::test]
    async fn origin_pool_isolates_origins_and_evicts_lru_idle() {
        let pool = OriginLimiterPool::with_capacity(2, 16, 3);
        let a = pool.for_origin("http://origin-a:8080");
        let b = pool.for_origin("http://origin-b:8080");

        // Throttle origin A all the way down to floor; origin B stays at full 16.
        for _ in 0..10 {
            a.acquire().await.on_throttle();
        }
        assert_eq!(a.current_limit(), 2);
        assert_eq!(b.current_limit(), 16);
        assert_eq!(pool.throttle_events(), 10);

        // Hold a permit on origin A so it is active, touch B, insert C, then insert D:
        // B is older than C and idle, while A is active, so B should be evicted first.
        let _held_a = a.acquire().await;
        let _c = pool.for_origin("http://origin-c:8080");
        assert_eq!(pool.origin_count(), 3);

        let _d = pool.for_origin("http://origin-d:8080");
        assert_eq!(pool.origin_count(), 3);
        assert!(pool.get_origin("http://origin-a:8080").is_some(), "active origin must not be evicted");
        assert!(pool.get_origin("http://origin-b:8080").is_none(), "LRU idle origin must be evicted");

        // Drop A's permit, touch C and D, then insert E -> A is evicted and its 10 throttles
        // remain preserved in pool.throttle_events().
        drop(_held_a);
        let _ = pool.for_origin("http://origin-c:8080");
        let _ = pool.for_origin("http://origin-d:8080");
        let _ = pool.for_origin("http://origin-e:8080");
        assert_eq!(pool.origin_count(), 3);
        assert!(pool.get_origin("http://origin-a:8080").is_none());
        assert_eq!(
            pool.throttle_events(),
            10,
            "evicted throttle count must stay monotonic"
        );
    }

    #[test]
    fn origin_key_partitions_http_s3_gcs_azure() {
        assert_eq!(
            upstream_origin_key("http://Example.COM:80/path/a.tif", None, None, None),
            "http://example.com"
        );
        assert_eq!(
            upstream_origin_key("/vsicurl/https://cdn.example.org:443/x.tif?sig=1", None, None, None),
            "https://cdn.example.org"
        );
        assert_eq!(
            upstream_origin_key("http://127.0.0.1:9001/a.tif", None, None, None),
            "http://127.0.0.1:9001"
        );
        assert_ne!(
            upstream_origin_key("http://127.0.0.1:9001/a.tif", None, None, None),
            upstream_origin_key("http://127.0.0.1:9002/a.tif", None, None, None)
        );
        assert_eq!(
            upstream_origin_key("s3://bucket-a/dir/file.tif", None, None, None),
            "s3:aws:bucket-a"
        );
        assert_eq!(
            upstream_origin_key(
                "s3://bucket-a/dir/file.tif",
                Some("http://127.0.0.1:9000/"),
                None,
                None,
            ),
            "s3:http://127.0.0.1:9000:bucket-a"
        );
        assert_eq!(
            upstream_origin_key("gs://my-gcs-bkt/a.tif", None, Some("https://storage.googleapis.com"), None),
            "gs:https://storage.googleapis.com:my-gcs-bkt"
        );
        assert_eq!(
            upstream_origin_key(
                "az://acct/container/scene.tif",
                None,
                None,
                Some("http://127.0.0.1:10000"),
            ),
            "az:http://127.0.0.1:10000:acct/container"
        );
    }

    #[test]
    fn origin_limiter_pool_preserves_retained_idle_origin_and_reclaims_after_drop_1631() {
        let pool = OriginLimiterPool::with_capacity(2, 16, 1);
        let lim_a1 = pool.for_origin("https://origin-a.example");
        // Even after origin-b evicts origin-a from the active LRU (capacity 1), `lim_a1` is
        // still held by a live caller/CogSource -> requesting origin-a again returns the exact
        // same Arc<AimdLimiter> instance (`Arc::ptr_eq`).
        let lim_b = pool.for_origin("https://origin-b.example");
        let lim_a2 = pool.for_origin("https://origin-a.example");
        assert!(
            Arc::ptr_eq(&lim_a1, &lim_a2),
            "retained idle origin must not split across two limiters"
        );
        // Dropping all external refs to origin A allows reclamation on the next new origin.
        drop(lim_a1);
        drop(lim_a2);
        drop(lim_b);
        let _lim_c = pool.for_origin("https://origin-c.example");
        assert!(
            pool.get_origin("https://origin-a.example").is_none(),
            "unreferenced idle origin must be reclaimed once callers drop it"
        );
    }

    #[tokio::test]
    async fn permit_wait_metrics_track_handoff_abandonment_timeouts_and_evicted_limiters() {
        let pool1 = OriginLimiterPool::with_capacity(1, 1, 1);
        let pool2 = OriginLimiterPool::with_capacity(1, 1, 1);
        let lim = pool1.for_origin("https://origin-a.example");

        // Immediate fast-path acquisition must not record a slow-path wait.
        let p1 = lim.acquire().await;
        assert_eq!(pool1.permit_wait_snapshot().wait[0].total_count(), 0);
        assert_eq!(pool1.permit_wait_snapshot().waiters, 0);

        // 1. Slow-path handoff (Acquired).
        let lim_wait = Arc::clone(&lim);
        let h = tokio::spawn(async move {
            let p2 = lim_wait.acquire().await;
            p2.on_success();
        });
        while pool1.permit_wait_snapshot().waiters == 0 {
            tokio::task::yield_now().await;
        }
        assert_eq!(pool1.permit_wait_snapshot().waiters, 1);
        p1.on_success();
        h.await.unwrap();
        let s = pool1.permit_wait_snapshot();
        assert_eq!(s.waiters, 0);
        assert_eq!(s.wait[UpstreamPermitWaitOutcome::Acquired.index()].total_count(), 1);
        assert_eq!(s.wait[UpstreamPermitWaitOutcome::Abandoned.index()].total_count(), 0);

        // 2. Cancellation before handoff & after handoff (Abandoned) + Wait/NoWait/DeadlineBeforeWait timeouts.
        let p_hold = lim.acquire().await;
        // NoWait timeout
        assert!(lim.acquire_timeout(Duration::ZERO).await.is_err());
        // DeadlineBeforeWait timeout
        assert!(
            lim.acquire_until(tokio::time::Instant::now() - Duration::from_millis(1))
                .await
                .is_err()
        );
        // Wait timeout (also records 1 abandoned slow-path wait)
        assert!(lim.acquire_timeout(Duration::from_millis(10)).await.is_err());

        // Cancel after handoff: poll future once to enqueue, release holder (hands off permit), then drop future without polling.
        let mut fut = Box::pin(lim.acquire());
        let waker = futures_util::task::noop_waker();
        let mut cx = std::task::Context::from_waker(&waker);
        assert!(fut.as_mut().poll(&mut cx).is_pending());
        assert_eq!(pool1.permit_wait_snapshot().waiters, 1);
        p_hold.on_success();
        drop(fut);
        assert_eq!(lim.in_flight(), 0, "dropped handed-off permit must be released");

        // Evict origin-a from pool1 LRU while `lim` is still live, then observe a late timeout.
        let _lim_b = pool1.for_origin("https://origin-b.example");
        let p_late = lim.acquire().await;
        assert!(lim.acquire_timeout(Duration::ZERO).await.is_err());
        p_late.on_success();

        let s = pool1.permit_wait_snapshot();
        assert_eq!(s.waiters, 0);
        assert_eq!(s.wait[UpstreamPermitWaitOutcome::Acquired.index()].total_count(), 1);
        assert_eq!(s.wait[UpstreamPermitWaitOutcome::Abandoned.index()].total_count(), 2);
        assert_eq!(s.timeouts[UpstreamPermitTimeoutPhase::Wait.index()], 1);
        assert_eq!(s.timeouts[UpstreamPermitTimeoutPhase::NoWait.index()], 2);
        assert_eq!(
            s.timeouts[UpstreamPermitTimeoutPhase::DeadlineBeforeWait.index()],
            1
        );
        // Pool isolation: pool2 remains untouched.
        assert_eq!(pool2.permit_wait_snapshot().wait[0].total_count(), 0);
        assert_eq!(pool2.permit_wait_snapshot().timeouts, [0, 0, 0]);
    }
}
