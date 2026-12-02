//! Lock-free AIMD (Additive-Increase / Multiplicative-Decrease) concurrency limiter for
//! `cogzilla-server` HTTP admission control.
//!
//! Automatically adapts concurrency limits to the underlying hardware (CPU-only 4-core containers,
//! Apple Silicon unified-memory GPUs, or discrete Vulkan GPUs) and active workload mix without
//! static `--max-concurrent` tuning:
//! - When admitted RTT `<= target_ms` under load (`in_flight >= limit / 2`), additively increases
//!   `limit` up to `max_limit`.
//! - When admitted RTT `> target_ms`, multiplicatively decreases `limit` (`× 0.85`, rate-limited
//!   by a 100 ms cooldown) down to `min_limit`.
//! - Excess requests beyond `limit` are immediately shed with HTTP `429 Too Many Requests`
//!   (`Retry-After: 1`) instead of queueing into multi-second latency collapse or Tokio worker
//!   starvation.

use std::sync::Arc;
use std::sync::atomic::{AtomicI64, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use cogzilla_tiler::deps::io::UpstreamWaitTracker;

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
    epoch: Instant,
    admitted: AtomicU64,
    rejected_429: AtomicU64,
}

/// RAII permit acquired from [`AimdLimiter::try_acquire`]. Releases the in-flight slot and
/// updates the AIMD window on drop using the observed local processing latency (wall-clock RTT
/// minus upstream origin I/O wait time, #1212).
#[derive(Debug)]
pub struct AimdPermit<'a> {
    limiter: &'a AimdLimiter,
    started: Instant,
    upstream_wait: Option<Arc<UpstreamWaitTracker>>,
    record_rtt: bool,
    released: bool,
}

/// `'static` RAII AIMD permit held by a streaming HTTP response body until completion or drop.
pub(crate) struct OwnedAimdPermit {
    engine: std::sync::Arc<crate::engine::TileEngine>,
    started: Instant,
    upstream_wait: Option<Arc<UpstreamWaitTracker>>,
    record_rtt: bool,
}

impl OwnedAimdPermit {
    pub(crate) fn ignore_rtt(&mut self) {
        self.record_rtt = false;
    }
}

impl Drop for OwnedAimdPermit {
    fn drop(&mut self) {
        let rtt = self.started.elapsed();
        let wait = self
            .upstream_wait
            .as_ref()
            .map_or(Duration::ZERO, |t| t.elapsed());
        self.engine
            .aimd
            .release(rtt.saturating_sub(wait), self.record_rtt);
    }
}

impl<'a> AimdPermit<'a> {
    /// Attach a per-request [`UpstreamWaitTracker`] so upstream origin latency is excluded
    /// from local server saturation feedback (#1212).
    pub fn attach_upstream_wait(&mut self, tracker: Arc<UpstreamWaitTracker>) {
        self.upstream_wait = Some(tracker);
    }

    /// Skip RTT-based AIMD feedback on drop (e.g. for `/healthz`, `/metrics`, or `4xx` bad
    /// requests whose sub-millisecond RTT does not reflect rendering capacity).
    pub fn ignore_rtt(&mut self) {
        self.record_rtt = false;
    }

    pub(crate) fn into_owned(mut self, engine: std::sync::Arc<crate::engine::TileEngine>) -> OwnedAimdPermit {
        self.released = true;
        OwnedAimdPermit {
            engine,
            started: self.started,
            upstream_wait: self.upstream_wait.take(),
            record_rtt: self.record_rtt,
        }
    }
}

impl Drop for AimdPermit<'_> {
    fn drop(&mut self) {
        if !self.released {
            let rtt = self.started.elapsed();
            let wait = self
                .upstream_wait
                .as_ref()
                .map_or(Duration::ZERO, |t| t.elapsed());
            self.limiter
                .release(rtt.saturating_sub(wait), self.record_rtt);
        }
    }
}

impl AimdLimiter {
    /// Construct an `AimdLimiter` calibrated for either GPU-backed or CPU-only execution,
    /// honoring environment overrides:
    /// - `COGZILLA_AIMD=off|0|false` disables admission control.
    /// - `COGZILLA_AIMD_TARGET_MS` sets target RTT in milliseconds (default `150`).
    /// - `COGZILLA_AIMD_MIN_LIMIT` sets the minimum concurrency floor.
    /// - `COGZILLA_AIMD_MAX_LIMIT` sets the maximum concurrency ceiling (default `4096`).
    pub fn from_env(has_gpu: bool) -> Self {
        let cfg = crate::config::Config::global();
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let default_min = if has_gpu { 32 } else { cores.clamp(4, 32) };
        let default_init = if has_gpu {
            256
        } else {
            (cores * 4).clamp(16, 128)
        };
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
            epoch: Instant::now(),
            admitted: AtomicU64::new(0),
            rejected_429: AtomicU64::new(0),
        }
    }

    /// Attempt to admit a request. Returns `Some(AimdPermit)` if admitted, or `None` if the
    /// server is currently at its adaptive concurrency limit (caller should return HTTP `429`).
    #[inline]
    pub fn try_acquire(&self) -> Option<AimdPermit<'_>> {
        if !self.enabled {
            return Some(AimdPermit {
                limiter: self,
                started: Instant::now(),
                upstream_wait: None,
                record_rtt: false,
                released: false,
            });
        }
        self.recover_if_idle();
        let cur = self.in_flight.fetch_add(1, Ordering::AcqRel) + 1;
        if cur > self.limit.load(Ordering::Relaxed) {
            self.in_flight.fetch_sub(1, Ordering::AcqRel);
            self.rejected_429.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        self.admitted.fetch_add(1, Ordering::Relaxed);
        Some(AimdPermit {
            limiter: self,
            started: Instant::now(),
            upstream_wait: None,
            record_rtt: true,
            released: false,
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

    fn release(&self, rtt: Duration, record_rtt: bool) {
        if !self.enabled {
            return;
        }
        let prev_in_flight = self.in_flight.fetch_sub(1, Ordering::AcqRel);
        if !record_rtt {
            return;
        }
        let rtt_us = rtt.as_micros() as u64;
        if rtt_us > self.target_us {
            // Only treat elevated latency as concurrency contention when multiple requests
            // were concurrently in flight. A single uncontended slow request (e.g. cold
            // remote I/O or a heavy single-tile render) cannot be sped up by shrinking the
            // concurrency limit, and decreasing on `prev_in_flight == 1` would ratchet
            // `limit` down to `min_limit` under sequential traffic.
            if prev_in_flight > 1 {
                self.decrease_limit();
            }
        } else {
            self.increase_limit(prev_in_flight);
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

    /// Recover `limit` back toward `initial_limit` over idle time when no requests are in flight
    /// (#1212). Single relaxed load on the hot path when `limit >= initial_limit`.
    fn recover_if_idle(&self) {
        if !self.enabled {
            return;
        }
        let lim = self.limit.load(Ordering::Relaxed);
        if lim >= self.initial_limit || self.in_flight.load(Ordering::Acquire) > 0 {
            return;
        }
        let now_ms = self.epoch.elapsed().as_millis() as i64;
        let last_dec = self.last_dec_ms.load(Ordering::Relaxed);
        let prev_inc = self.last_inc_ms.load(Ordering::Relaxed);
        let quiet_since = last_dec.max(prev_inc).max(0);
        let idle_ms = now_ms - quiet_since;
        if idle_ms < 250 {
            return;
        }
        let steps = (idle_ms / 250) as usize;
        let delta = steps.saturating_mul(2);
        if delta > 0
            && self
                .last_inc_ms
                .compare_exchange(prev_inc, now_ms, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
        {
            self.cas_update_limit(|cur| {
                if cur >= self.initial_limit {
                    return None;
                }
                let next = cur.saturating_add(delta).min(self.initial_limit);
                (next != cur).then_some(next)
            });
        }
    }

    pub fn current_limit(&self) -> usize {
        self.recover_if_idle();
        self.limit.load(Ordering::Relaxed)
    }

    pub fn snapshot(&self) -> AimdSnapshot {
        self.recover_if_idle();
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
    fn aimd_excludes_upstream_wait_from_overload_detection_1212() {
        let lim = AimdLimiter::new(true, 16, 4, 64, 40);
        let mut p1 = lim.try_acquire().unwrap();
        let mut p2 = lim.try_acquire().unwrap();
        let t1 = Arc::new(UpstreamWaitTracker::new());
        let t2 = Arc::new(UpstreamWaitTracker::new());
        p1.attach_upstream_wait(Arc::clone(&t1));
        p2.attach_upstream_wait(Arc::clone(&t2));
        let _g1 = t1.enter();
        let _g2 = t2.enter();
        std::thread::sleep(Duration::from_millis(80));
        drop((_g1, _g2));
        drop((p1, p2));
        assert_eq!(
            lim.current_limit(),
            16,
            "upstream I/O waits exceeding target_ms must not shrink AIMD limit"
        );
    }

    #[test]
    fn aimd_still_decreases_when_local_work_exceeds_target_with_upstream_wait_1212() {
        let lim = AimdLimiter::new(true, 16, 4, 64, 40);
        let mut p1 = lim.try_acquire().unwrap();
        let mut p2 = lim.try_acquire().unwrap();
        let t1 = Arc::new(UpstreamWaitTracker::new());
        let t2 = Arc::new(UpstreamWaitTracker::new());
        p1.attach_upstream_wait(Arc::clone(&t1));
        p2.attach_upstream_wait(Arc::clone(&t2));
        // 30ms upstream wait + 65ms local work => local_rtt ~65ms > 40ms target.
        let g1 = t1.enter();
        let g2 = t2.enter();
        std::thread::sleep(Duration::from_millis(30));
        drop((g1, g2));
        std::thread::sleep(Duration::from_millis(65));
        drop((p1, p2));
        assert!(
            lim.current_limit() < 16,
            "local processing time exceeding target_ms must still shrink AIMD limit"
        );
    }

    #[test]
    fn aimd_recovers_toward_initial_limit_over_idle_time_1212() {
        let lim = AimdLimiter::new(true, 16, 4, 64, 50);
        lim.record_overload();
        let lowered = lim.current_limit();
        assert!(lowered < 16, "expected decrease below 16, got {lowered}");
        // Wait idle (zero in-flight requests) for 600ms => >= 2 idle recovery steps (+4).
        std::thread::sleep(Duration::from_millis(600));
        assert_eq!(
            lim.current_limit(),
            16,
            "AIMD limit must recover back to initial_limit over idle time"
        );
    }
}
