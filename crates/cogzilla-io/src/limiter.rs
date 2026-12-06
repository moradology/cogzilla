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
mod tests;
