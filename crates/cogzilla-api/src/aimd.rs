//! Lock-free AIMD (Additive-Increase / Multiplicative-Decrease) concurrency limiter for
//! `cogzilla-server` HTTP admission control.
//!
//! Automatically adapts concurrency limits to the underlying hardware (CPU-only 4-core containers,
//! Apple Silicon unified-memory GPUs, or discrete Vulkan GPUs) and active workload mix without
//! static `--max-concurrent` tuning:
//! - Feedback is driven by **local server work time** (wall-clock request duration minus
//!   non-overlapping upstream origin I/O waits tracked via `UpstreamWaitTracker`), so slow remote
//!   object-store origins do not falsely trip overload shedding while local CPUs are idle.
//! - When local work time `<= target_ms` under load (`in_flight >= limit / 2`), additively
//!   increases `limit` up to `max_limit`.
//! - When local work time `> target_ms` with concurrent requests in flight (`prev_in_flight > 1`),
//!   multiplicatively decreases `limit` (`× 0.85`, rate-limited by a 100 ms cooldown) down to
//!   `min_limit`.
//! - When the server is idle (`in_flight == 0`) with `limit < initial_limit`, gently recovers
//!   `limit` back toward `initial_limit` over idle windows instead of remaining pinned at the
//!   floor indefinitely.
//! - Excess requests beyond `limit` are immediately shed with HTTP `429 Too Many Requests`
//!   (`Retry-After: 1`) instead of queueing into multi-second latency collapse or Tokio worker
//!   starvation.

use std::sync::Arc;
use std::sync::atomic::{AtomicI64, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use cogzilla_tiler::deps::io::UpstreamWaitTracker;

/// Default idle window between gentle recovery steps toward `initial_limit` when `in_flight == 0`.
const DEFAULT_IDLE_RECOVERY_INTERVAL_MS: i64 = 1_000;

/// Snapshot of AIMD limiter telemetry (exported via `/metrics`).
#[derive(Debug, Clone, Copy)]
pub struct AimdSnapshot {
    pub enabled: bool,
    pub in_flight: usize,
    pub limit: usize,
    pub admitted: u64,
    pub rejected_429: u64,
}

/// Lock-free adaptive AIMD concurrency limiter.
#[derive(Debug)]
pub struct AimdLimiter {
    enabled: bool,
    in_flight: AtomicUsize,
    limit: AtomicUsize,
    initial_limit: usize,
    min_limit: usize,
    max_limit: usize,
    target_us: u64,
    last_inc_ms: AtomicI64,
    last_dec_ms: AtomicI64,
    last_activity_ms: AtomicI64,
    idle_recovery_interval_ms: i64,
    epoch: Instant,
    admitted: AtomicU64,
    rejected_429: AtomicU64,
}

/// RAII permit acquired from [`AimdLimiter::try_acquire`]. Releases the in-flight slot and
/// updates the AIMD window on drop using the observed local server work time (wall-clock RTT
/// minus recorded upstream origin I/O waits).
#[derive(Debug)]
pub struct AimdPermit<'a> {
    limiter: &'a AimdLimiter,
    started: Instant,
    record_rtt: bool,
    released: bool,
    upstream_wait_tracker: Option<Arc<UpstreamWaitTracker>>,
    upstream_wait_extra: Duration,
}

/// `'static` RAII AIMD permit held by a streaming HTTP response body until completion or drop.
pub(crate) struct OwnedAimdPermit {
    engine: Arc<crate::engine::TileEngine>,
    started: Instant,
    record_rtt: bool,
    upstream_wait_tracker: Option<Arc<UpstreamWaitTracker>>,
    upstream_wait_extra: Duration,
}

impl OwnedAimdPermit {
    pub(crate) fn ignore_rtt(&mut self) {
        self.record_rtt = false;
    }
}

impl Drop for OwnedAimdPermit {
    fn drop(&mut self) {
        let rtt = self.started.elapsed();
        let upstream_wait = self.upstream_wait_extra
            + self
                .upstream_wait_tracker
                .as_ref()
                .map_or(Duration::ZERO, |t| t.elapsed());
        let local_work = rtt.saturating_sub(upstream_wait);
        self.engine.aimd.release(local_work, self.record_rtt);
    }
}

impl<'a> AimdPermit<'a> {
    /// Skip RTT-based AIMD feedback on drop (e.g. for `/healthz`, `/metrics`, or `4xx` bad
    /// requests whose sub-millisecond RTT does not reflect rendering capacity).
    pub fn ignore_rtt(&mut self) {
        self.record_rtt = false;
    }

    /// Attach a task-local [`UpstreamWaitTracker`] whose accumulated remote I/O wait time is
    /// subtracted from wall-clock RTT when this permit is dropped.
    pub fn set_upstream_wait_tracker(&mut self, tracker: Arc<UpstreamWaitTracker>) {
        self.upstream_wait_tracker = Some(tracker);
    }

    /// Record an explicit upstream origin wait duration to exclude from local server work time.
    pub fn record_upstream_wait(&mut self, wait: Duration) {
        self.upstream_wait_extra += wait;
    }

    pub(crate) fn into_owned(mut self, engine: Arc<crate::engine::TileEngine>) -> OwnedAimdPermit {
        self.released = true;
        OwnedAimdPermit {
            engine,
            started: self.started,
            record_rtt: self.record_rtt,
            upstream_wait_tracker: self.upstream_wait_tracker.take(),
            upstream_wait_extra: self.upstream_wait_extra,
        }
    }
}

impl Drop for AimdPermit<'_> {
    fn drop(&mut self) {
        if !self.released {
            let rtt = self.started.elapsed();
            let upstream_wait = self.upstream_wait_extra
                + self
                    .upstream_wait_tracker
                    .as_ref()
                    .map_or(Duration::ZERO, |t| t.elapsed());
            let local_work = rtt.saturating_sub(upstream_wait);
            self.limiter.release(local_work, self.record_rtt);
        }
    }
}

impl AimdLimiter {
    /// Compute the default `(initial_limit, min_limit)` pair for a host with `cores` logical CPUs
    /// and optional hardware GPU acceleration.
    ///
    /// - GPU hosts: `initial_limit = 256`, `min_limit = 32`.
    /// - CPU-only hosts: `initial_limit = (cores * 8).clamp(32, 256)`,
    ///   `min_limit = (cores * 4).clamp(16, 64)` (on a 4-vCPU host: initial `32`, floor `16`).
    pub fn default_limits(has_gpu: bool, cores: usize) -> (usize, usize) {
        let cores = cores.max(1);
        if has_gpu {
            (256, 32)
        } else {
            let default_init = (cores.saturating_mul(8)).clamp(32, 256);
            let default_min = (cores.saturating_mul(4)).clamp(16, 64);
            (default_init, default_min)
        }
    }

    /// Construct an `AimdLimiter` calibrated for either GPU-backed or CPU-only execution,
    /// honoring environment overrides:
    /// - `COGZILLA_AIMD=off|0|false` disables admission control.
    /// - `COGZILLA_AIMD_TARGET_MS` sets target local server work time in milliseconds (default `150`).
    /// - `COGZILLA_AIMD_MIN_LIMIT` sets the minimum concurrency floor.
    /// - `COGZILLA_AIMD_MAX_LIMIT` sets the maximum concurrency ceiling (default `4096`).
    pub fn from_env(has_gpu: bool) -> Self {
        let cfg = crate::config::Config::global();
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let (default_init, default_min) = Self::default_limits(has_gpu, cores);
        let min_limit = cfg.aimd_min_limit.unwrap_or(default_min).max(1);
        let max_limit = cfg.aimd_max_limit.max(min_limit);
        Self::new(
            cfg.aimd_enabled,
            default_init,
            min_limit,
            max_limit,
            cfg.aimd_target_ms,
        )
    }

    /// Construct a heavy-compute lane `AimdLimiter` for expensive routes (zonal `statistics`,
    /// `/bbox` crops, `/feature` extractions, `/preview`, `/points`, `/profile`, `/contours`)
    /// so intrinsically slow work self-throttles without ratcheting down or starving interactive
    /// tile admission (`engine.aimd`).
    ///
    /// When `COGZILLA_AIMD_MIN_LIMIT == COGZILLA_AIMD_MAX_LIMIT`, the pinned cap is honored
    /// verbatim for the heavy lane as well (useful for deterministic load testing and hard caps).
    pub fn from_env_heavy(has_gpu: bool) -> Self {
        let cfg = crate::config::Config::global();
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        Self::from_config_heavy(
            has_gpu,
            cores,
            cfg.aimd_enabled,
            cfg.aimd_min_limit,
            cfg.aimd_max_limit,
            cfg.aimd_target_ms,
        )
    }

    pub(crate) fn from_config_heavy(
        has_gpu: bool,
        cores: usize,
        enabled: bool,
        cfg_min_limit: Option<usize>,
        cfg_max_limit: usize,
        cfg_target_ms: u64,
    ) -> Self {
        let pinned_cap = cfg_min_limit.filter(|&m| m == cfg_max_limit);
        let (default_init, default_min, default_max) = if let Some(cap) = pinned_cap {
            (cap, cap, cap)
        } else if has_gpu {
            (cores.clamp(16, 64), (cores / 2).clamp(8, 32), 256)
        } else {
            let init = cores.clamp(8, 64);
            let min = (cores / 2).clamp(4, 24);
            let max = cores.saturating_mul(2).clamp(32, 128);
            (init, min, max)
        };
        let min_limit = cfg_min_limit.unwrap_or(default_min).min(default_max).max(1);
        let max_limit = cfg_max_limit.min(default_max).max(min_limit);
        let target_ms = cfg_target_ms.saturating_mul(2).max(250);
        Self::new(enabled, default_init, min_limit, max_limit, target_ms)
    }

    pub fn new(
        enabled: bool,
        initial_limit: usize,
        min_limit: usize,
        max_limit: usize,
        target_ms: u64,
    ) -> Self {
        let min_limit = min_limit.max(1);
        let max_limit = max_limit.max(min_limit);
        let init = initial_limit.clamp(min_limit, max_limit);
        Self {
            enabled,
            in_flight: AtomicUsize::new(0),
            limit: AtomicUsize::new(init),
            initial_limit: init,
            min_limit,
            max_limit,
            target_us: target_ms.max(1) * 1000,
            last_inc_ms: AtomicI64::new(-1000),
            last_dec_ms: AtomicI64::new(-1000),
            last_activity_ms: AtomicI64::new(0),
            idle_recovery_interval_ms: DEFAULT_IDLE_RECOVERY_INTERVAL_MS,
            epoch: Instant::now(),
            admitted: AtomicU64::new(0),
            rejected_429: AtomicU64::new(0),
        }
    }

    /// Override the idle recovery step interval (default `1 s`).
    pub fn with_idle_recovery_interval(mut self, interval: Duration) -> Self {
        self.idle_recovery_interval_ms = (interval.as_millis() as i64).max(1);
        self
    }

    /// Attempt to admit a request. Returns `Some(AimdPermit)` if admitted, or `None` if the
    /// server is currently at its adaptive concurrency limit (caller should return HTTP `429`).
    #[inline]
    pub fn try_acquire(&self) -> Option<AimdPermit<'_>> {
        if !self.enabled {
            return Some(AimdPermit {
                limiter: self,
                started: Instant::now(),
                record_rtt: false,
                released: false,
                upstream_wait_tracker: None,
                upstream_wait_extra: Duration::ZERO,
            });
        }
        self.maybe_recover_idle();
        let cur = self.in_flight.fetch_add(1, Ordering::AcqRel) + 1;
        if cur > self.limit.load(Ordering::Relaxed) {
            self.in_flight.fetch_sub(1, Ordering::AcqRel);
            self.rejected_429.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let now_ms = self.epoch.elapsed().as_millis() as i64;
        self.last_activity_ms.store(now_ms, Ordering::Release);
        self.admitted.fetch_add(1, Ordering::Relaxed);
        Some(AimdPermit {
            limiter: self,
            started: Instant::now(),
            record_rtt: true,
            released: false,
            upstream_wait_tracker: None,
            upstream_wait_extra: Duration::ZERO,
        })
    }

    /// Manually record an overload signal (e.g. GPU coalescer queue full) to trigger an
    /// immediate multiplicative decrease.
    pub fn record_overload(&self) {
        if !self.enabled {
            return;
        }
        self.decrease_limit();
    }

    fn release(&self, local_work: Duration, record_rtt: bool) {
        if !self.enabled {
            return;
        }
        let now_ms = self.epoch.elapsed().as_millis() as i64;
        self.last_activity_ms.store(now_ms, Ordering::Release);
        let prev_in_flight = self.in_flight.fetch_sub(1, Ordering::AcqRel);
        if !record_rtt {
            return;
        }
        let work_us = local_work.as_micros() as u64;
        if work_us > self.target_us {
            // Only treat elevated local latency as concurrency contention when multiple requests
            // were concurrently in flight. A single uncontended slow request (e.g. a heavy
            // single-tile render) cannot be sped up by shrinking the concurrency limit, and
            // decreasing on `prev_in_flight == 1` would ratchet `limit` down to `min_limit`
            // under sequential traffic.
            if prev_in_flight > 1 {
                self.decrease_limit();
            }
        } else {
            self.increase_limit(prev_in_flight);
        }
    }

    fn maybe_recover_idle(&self) {
        if !self.enabled {
            return;
        }
        if self.limit.load(Ordering::Relaxed) >= self.initial_limit {
            return;
        }
        if self.in_flight.load(Ordering::Acquire) != 0 {
            return;
        }
        let now_ms = self.epoch.elapsed().as_millis() as i64;
        let last_act = self.last_activity_ms.load(Ordering::Acquire);
        let idle_ms = now_ms.saturating_sub(last_act);
        if idle_ms < self.idle_recovery_interval_ms {
            return;
        }
        let steps = (idle_ms / self.idle_recovery_interval_ms) as usize;
        let next_act = last_act.saturating_add((steps as i64).saturating_mul(self.idle_recovery_interval_ms));
        if self.in_flight.load(Ordering::Acquire) != 0 {
            return;
        }
        if self
            .last_activity_ms
            .compare_exchange(last_act, next_act, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            let step_size = (self.initial_limit.saturating_sub(self.min_limit) / 4).max(2);
            let delta = step_size.saturating_mul(steps);
            self.cas_update_limit(|cur| {
                if cur >= self.initial_limit {
                    return None;
                }
                let next = cur.saturating_add(delta).min(self.initial_limit);
                (next != cur).then_some(next)
            });
        }
    }

    fn increase_limit(&self, prev_in_flight: usize) {
        let lim = self.limit.load(Ordering::Relaxed);
        let recovering_baseline = lim < self.initial_limit;
        let probing_under_load = prev_in_flight >= lim / 2 && lim < self.max_limit;
        if recovering_baseline || probing_under_load {
            let now_ms = self.epoch.elapsed().as_millis() as i64;
            // Do not increase immediately after a recent multiplicative decrease.
            let last_dec = self.last_dec_ms.load(Ordering::Relaxed);
            let prev_inc = self.last_inc_ms.load(Ordering::Relaxed);
            if now_ms - last_dec >= 100
                && now_ms - prev_inc >= 50
                && self
                    .last_inc_ms
                    .compare_exchange(prev_inc, now_ms, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
            {
                // True additive increase (+2 per 50 ms window): recovers back up to
                // `initial_limit` once overload subsides, or probes up to `max_limit`
                // under >=50% load.
                self.cas_update_limit(|cur| {
                    let cap = if prev_in_flight >= cur / 2 && cur < self.max_limit {
                        self.max_limit
                    } else if cur < self.initial_limit {
                        self.initial_limit
                    } else {
                        return None;
                    };
                    let next = cur.saturating_add(2).min(cap);
                    (next != cur).then_some(next)
                });
            }
        }
    }

    fn decrease_limit(&self) {
        let now_ms = self.epoch.elapsed().as_millis() as i64;
        self.last_activity_ms.store(now_ms, Ordering::Release);
        let prev = self.last_dec_ms.load(Ordering::Relaxed);
        if now_ms - prev >= 100
            && self
                .last_dec_ms
                .compare_exchange(prev, now_ms, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
        {
            self.cas_update_limit(|cur| {
                let next = ((cur as f64 * 0.85) as usize).max(self.min_limit);
                (next != cur).then_some(next)
            });
        }
    }

    fn cas_update_limit(&self, f: impl Fn(usize) -> Option<usize>) {
        let mut cur = self.limit.load(Ordering::Acquire);
        while let Some(next) = f(cur) {
            match self
                .limit
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
    }

    pub fn current_limit(&self) -> usize {
        self.maybe_recover_idle();
        self.limit.load(Ordering::Relaxed)
    }

    pub fn snapshot(&self) -> AimdSnapshot {
        self.maybe_recover_idle();
        AimdSnapshot {
            enabled: self.enabled,
            in_flight: self.in_flight.load(Ordering::Relaxed),
            limit: self.limit.load(Ordering::Relaxed),
            admitted: self.admitted.load(Ordering::Relaxed),
            rejected_429: self.rejected_429.load(Ordering::Relaxed),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aimd_enforces_limit_and_returns_429_on_overflow() {
        let lim = AimdLimiter::new(true, 4, 2, 16, 100);
        let p1 = lim.try_acquire().unwrap();
        let p2 = lim.try_acquire().unwrap();
        let p3 = lim.try_acquire().unwrap();
        let p4 = lim.try_acquire().unwrap();
        assert!(lim.try_acquire().is_none(), "5th request must be shed");
        assert_eq!(lim.snapshot().rejected_429, 1);
        assert_eq!(lim.snapshot().admitted, 4);
        drop((p1, p2, p3, p4));
        assert_eq!(lim.snapshot().in_flight, 0);
        assert!(lim.try_acquire().is_some());
    }

    #[test]
    fn aimd_additive_increase_and_multiplicative_decrease() {
        let lim = AimdLimiter::new(true, 20, 4, 100, 50);
        // Simulate fast completion under >= 50% load -> additive increase
        let mut guards = Vec::new();
        for _ in 0..12 {
            guards.push(lim.try_acquire().unwrap());
        }
        drop(guards);
        let after_inc = lim.current_limit();
        assert!(after_inc > 20, "expected additive increase, got {after_inc}");

        // Simulate overload -> multiplicative decrease (after 100ms cooldown)
        std::thread::sleep(Duration::from_millis(105));
        lim.record_overload();
        let after_dec = lim.current_limit();
        assert!(
            after_dec < after_inc,
            "expected multiplicative decrease from {after_inc}, got {after_dec}"
        );
        assert!(after_dec >= 4);
    }

    #[test]
    fn aimd_disabled_never_rejects() {
        let lim = AimdLimiter::new(false, 1, 1, 1, 10);
        let permits: Vec<_> = (0..100).filter_map(|_| lim.try_acquire()).collect();
        assert_eq!(permits.len(), 100);
        assert_eq!(lim.snapshot().rejected_429, 0);
    }

    #[test]
    fn aimd_fast_completions_do_not_starve_decrease() {
        let lim = AimdLimiter::new(true, 40, 4, 100, 50);
        // Trigger a fast additive increase (updates last_inc_ms)
        let mut guards = Vec::new();
        for _ in 0..25 {
            guards.push(lim.try_acquire().unwrap());
        }
        drop(guards);
        let after_inc = lim.current_limit();
        assert_eq!(after_inc, 42, "additive increase should add +2");

        // Immediately record overload without waiting for 100ms — separate last_dec_ms must allow it!
        lim.record_overload();
        assert!(
            lim.current_limit() < after_inc,
            "fast increase must not starve multiplicative decrease"
        );
    }

    #[test]
    fn aimd_single_slow_request_does_not_decrease_limit() {
        let lim = AimdLimiter::new(true, 16, 4, 64, 10);
        let p = lim.try_acquire().unwrap();
        std::thread::sleep(Duration::from_millis(20));
        drop(p);
        assert_eq!(
            lim.current_limit(),
            16,
            "a single uncontended slow request must not ratchet down concurrency limit"
        );
    }

    #[test]
    fn aimd_concurrent_slow_requests_decrease_limit() {
        let lim = AimdLimiter::new(true, 16, 4, 64, 10);
        let p1 = lim.try_acquire().unwrap();
        let p2 = lim.try_acquire().unwrap();
        std::thread::sleep(Duration::from_millis(20));
        drop((p1, p2));
        assert!(
            lim.current_limit() < 16,
            "concurrent slow requests must trigger multiplicative decrease"
        );
    }

    #[test]
    fn aimd_recovers_to_initial_limit_after_overload_subsides() {
        let lim = AimdLimiter::new(true, 16, 4, 64, 50);
        lim.record_overload();
        let decreased = lim.current_limit();
        assert!(decreased < 16, "expected decrease below 16, got {decreased}");

        // Wait past the 100ms post-decrease cooldown, then complete fast sequential requests.
        std::thread::sleep(Duration::from_millis(105));
        for _ in 0..4 {
            let p = lim.try_acquire().unwrap();
            drop(p);
            std::thread::sleep(Duration::from_millis(55));
        }
        assert_eq!(
            lim.current_limit(),
            16,
            "fast sequential requests should recover limit back to initial_limit (16) without exceeding it"
        );
    }

    #[test]
    fn aimd_concurrent_increase_and_decrease_cas_safety() {
        use std::sync::{Arc, Barrier};

        let lim = Arc::new(AimdLimiter::new(true, 64, 8, 256, 50));
        let threads = 8;
        let barrier = Arc::new(Barrier::new(threads));

        let handles: Vec<_> = (0..threads)
            .map(|tid| {
                let lim = Arc::clone(&lim);
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    for i in 0..200 {
                        // Reset cooldown timestamps on alternating iterations to force heavy
                        // concurrent CAS contention between `increase_limit` and `decrease_limit`.
                        if i % 4 == 0 {
                            lim.last_inc_ms.store(-1000, Ordering::Relaxed);
                            lim.last_dec_ms.store(-1000, Ordering::Relaxed);
                        }
                        if (tid + i) % 2 == 0 {
                            lim.increase_limit(lim.current_limit());
                        } else {
                            lim.decrease_limit();
                        }
                        let cur = lim.current_limit();
                        assert!(
                            (8..=256).contains(&cur),
                            "limit {cur} escaped bounds [8, 256] under concurrent CAS updates"
                        );
                    }
                })
            })
            .collect();

        for h in handles {
            h.join().unwrap();
        }
        let final_lim = lim.current_limit();
        assert!((8..=256).contains(&final_lim));
        assert_eq!(lim.snapshot().in_flight, 0);
    }

    #[test]
    fn aimd_high_upstream_wait_with_low_cpu_work_does_not_shrink_limit() {
        let lim = AimdLimiter::new(true, 16, 4, 64, 15);
        let mut p1 = lim.try_acquire().unwrap();
        let mut p2 = lim.try_acquire().unwrap();
        // Simulate 40 ms of upstream origin wait with ~0 ms of local CPU work.
        std::thread::sleep(Duration::from_millis(40));
        p1.record_upstream_wait(Duration::from_millis(40));
        p2.record_upstream_wait(Duration::from_millis(40));
        drop((p1, p2));
        assert!(
            lim.current_limit() >= 16,
            "high upstream wait with low local CPU work must not shrink limit, got {}",
            lim.current_limit()
        );
    }

    #[test]
    fn aimd_high_local_cpu_work_shrinks_limit_even_with_upstream_wait() {
        let lim = AimdLimiter::new(true, 16, 4, 64, 15);
        let mut p1 = lim.try_acquire().unwrap();
        let mut p2 = lim.try_acquire().unwrap();
        // Total RTT ~50 ms, of which only 10 ms was upstream wait -> ~40 ms local work > 15 ms target.
        std::thread::sleep(Duration::from_millis(50));
        p1.record_upstream_wait(Duration::from_millis(10));
        p2.record_upstream_wait(Duration::from_millis(10));
        drop((p1, p2));
        assert!(
            lim.current_limit() < 16,
            "high local CPU work (> target) must shrink limit, got {}",
            lim.current_limit()
        );
    }

    #[test]
    fn aimd_recovers_smoothly_over_idle_time() {
        let lim = AimdLimiter::new(true, 16, 4, 64, 50)
            .with_idle_recovery_interval(Duration::from_millis(25));
        // Drive limit down toward floor via repeated overloads.
        for _ in 0..5 {
            lim.record_overload();
            lim.last_dec_ms.store(-1000, Ordering::Relaxed);
        }
        let shrunk = lim.current_limit();
        assert!(shrunk < 12, "expected shrunk limit < 12, got {shrunk}");

        // Wait one idle interval -> partial smooth recovery.
        std::thread::sleep(Duration::from_millis(30));
        let mid = lim.current_limit();
        assert!(
            mid > shrunk && mid <= 16,
            "expected partial idle recovery above {shrunk}, got {mid}"
        );

        // Wait enough idle intervals -> full recovery back to initial_limit (16), never exceeding it.
        std::thread::sleep(Duration::from_millis(150));
        assert_eq!(
            lim.current_limit(),
            16,
            "idle recovery must return limit to initial_limit (16) without exceeding it"
        );
    }

    #[test]
    fn aimd_default_limits_for_cpu_and_gpu() {
        assert_eq!(AimdLimiter::default_limits(true, 4), (256, 32));
        assert_eq!(AimdLimiter::default_limits(true, 64), (256, 32));
        assert_eq!(AimdLimiter::default_limits(false, 4), (32, 16));
        assert_eq!(AimdLimiter::default_limits(false, 8), (64, 32));
        assert_eq!(AimdLimiter::default_limits(false, 16), (128, 64));
        assert_eq!(AimdLimiter::default_limits(false, 64), (256, 64));
    }

    #[test]
    fn aimd_heavy_limits_for_cpu_gpu_and_pinned_cap() {
        // CPU 8 cores: init=8, min=4, max=32, target=max(150*2, 250)=300
        let cpu = AimdLimiter::from_config_heavy(false, 8, true, None, 4096, 150);
        assert_eq!(cpu.current_limit(), 8);
        assert_eq!(cpu.min_limit, 4);
        assert_eq!(cpu.max_limit, 32);
        assert_eq!(cpu.target_us, 300_000);

        // GPU 16 cores: init=16, min=8, max=256, target=max(100*2, 250)=250
        let gpu = AimdLimiter::from_config_heavy(true, 16, true, None, 4096, 100);
        assert_eq!(gpu.current_limit(), 16);
        assert_eq!(gpu.min_limit, 8);
        assert_eq!(gpu.max_limit, 256);
        assert_eq!(gpu.target_us, 250_000);

        // Pinned cap (min == max) is honored verbatim even above default_max.
        let pinned = AimdLimiter::from_config_heavy(false, 4, true, Some(512), 512, 150);
        assert_eq!(pinned.current_limit(), 512);
        assert_eq!(pinned.min_limit, 512);
        assert_eq!(pinned.max_limit, 512);

        // Pinned cap of 0 clamps safely to 1.
        let pinned_zero = AimdLimiter::from_config_heavy(false, 4, true, Some(0), 0, 150);
        assert_eq!(pinned_zero.current_limit(), 1);
        assert_eq!(pinned_zero.min_limit, 1);
        assert_eq!(pinned_zero.max_limit, 1);
    }
}
