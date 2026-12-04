//! Lock-free class-aware AIMD (Additive-Increase / Multiplicative-Decrease) concurrency limiter
//! for `cogzilla-server` HTTP admission control.
//!
//! Isolates requests into three independent [`WorkloadClass`] lanes so a flood of heavy analytics
//! (`/statistics`, `/zonal`, `/bbox`) cannot collapse the concurrency window for interactive map
//! tiles (`/tiles`, `/point`) or fast metadata (`/info`, `/bounds`, `/tilejson.json`):
//! - **`Metadata`**: lightweight metadata/discovery routes (fast local-work target, protected floor).
//! - **`Tile`**: interactive tile/point/map renders (primary local-work target, full burst ceiling).
//! - **`Heavy`**: CPU/memory-intensive statistics/zonal/bbox/preview/crop endpoints (tighter ceiling,
//!   higher local-work tolerance so normal analytics don't self-throttle while floods shed cleanly
//!   with 429).
//!
//! Within each class:
//! - Feedback is driven by **local server work time** (wall-clock request duration minus
//!   non-overlapping upstream origin I/O waits tracked via `UpstreamWaitTracker`), so slow remote
//!   object-store origins do not falsely trip overload shedding while local CPUs are idle.
//! - When local work time `<= target_ms` under load (`in_flight >= limit / 2`), additively
//!   increases `limit` up to `max_limit`.
//! - When local work time `> target_ms` with concurrent requests in flight (`prev_in_flight > 1`),
//!   multiplicatively decreases `limit` (`× 0.85`, rate-limited by a 100 ms cooldown) down to
//!   `min_limit`.
//! - When a class is idle (`in_flight == 0`) with `limit < initial_limit`, gently recovers
//!   `limit` back toward `initial_limit` over idle windows instead of remaining pinned at the
//!   floor indefinitely.
//! - A tile or metadata request that is only waiting on an origin gives its slot up until its data
//!   arrives, so a cold burst is not shed while the CPU is idle. How many may wait is bounded, and
//!   the room for them closes as running requests fill the window ([`ClassWindow::admits`]).
//! - Excess requests beyond `limit` are immediately shed with HTTP `429 Too Many Requests`
//!   (`Retry-After: 1`) instead of queueing into multi-second latency collapse or Tokio worker
//!   starvation.

use std::sync::Arc;
use std::sync::atomic::{AtomicI64, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use cogzilla_tiler::deps::io::{UpstreamWaitObserver, UpstreamWaitTracker};
use cogzilla_tiler::deps::raster::telemetry::{AtomicHistogram, HistogramSnapshot};

/// Shared inclusive upper bounds (in microseconds) for HTTP handler, probe, and AIMD
/// local-work duration histograms.
pub(crate) const HTTP_DURATION_US_BOUNDS: [u64; 20] = [
    100, 250, 500, 1_000, 2_500, 5_000, 10_000, 25_000, 50_000, 100_000, 150_000, 250_000,
    500_000, 600_000, 1_000_000, 2_500_000, 5_000_000, 10_000_000, 30_000_000, 60_000_000,
];

/// Default idle window between gentle recovery steps toward `initial_limit` when `in_flight == 0`.
const DEFAULT_IDLE_RECOVERY_INTERVAL_MS: i64 = 1_000;

/// How many tile or metadata requests may wait on origins beyond the class limit, per idle slot.
/// With the CPU-only default of 8 slots per core, a full set (32 per core) of heavy 20 ms tiles
/// whose data arrives together clears in about 0.6 s, less than the 1 s `Retry-After` of a 429.
const EXTRA_WAITING_PER_IDLE_SLOT: usize = 3;

/// Request workload class for isolated AIMD admission control.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WorkloadClass {
    /// Lightweight metadata/discovery routes (`/info`, `/bounds`, `/tilejson.json`, `/colorMaps`).
    Metadata,
    /// Interactive tile/point/map rendering routes (`/tiles/...`, `/point/...`, `/wms`, `/map`).
    Tile,
    /// Heavy analytics/extraction routes (`/statistics`, `/zonal`, `/bbox`, `/feature`, `/preview`).
    Heavy,
}

impl WorkloadClass {
    /// Zero-allocation segment-based route path classifier for HTTP admission control.
    #[inline]
    pub fn classify_path(path: &str) -> Self {
        let trimmed = path.trim_matches('/');
        if trimmed.is_empty() {
            return Self::Metadata;
        }
        let mut segs = trimmed.split('/');
        let first = segs.next().unwrap_or("");
        let second = segs.next();
        if matches!(
            first,
            "healthz"
                | "readyz"
                | "metrics"
                | "stats"
                | "index.html"
                | "docs"
                | "api.html"
                | "conformance"
                | "api"
                | "openapi.json"
                | "colorMaps"
                | "tileMatrixSets"
                | "algorithms"
                | "admin"
        ) {
            return Self::Metadata;
        }
        let third = segs.next();
        // Registered dataset XYZ tiles: `/tiles/{dataset}/{z}/{x}/{y}[.ext]` (even if dataset is
        // named `statistics` or `zonal`!).
        if first == "tiles" && second.is_some() && third.is_some() {
            return Self::Tile;
        }
        // Suffix-based metadata routes across all families (including `/mosaic/{name}/bbox/.../assets`
        // and `/{prefix}/{tms}/tilejson.json`).
        let last = trimmed.rsplit('/').next().unwrap_or("");
        if matches!(
            last,
            "info"
                | "info.geojson"
                | "bounds"
                | "metadata"
                | "tilejson.json"
                | "WMTSCapabilities.xml"
                | "map.html"
                | "viewer"
                | "assets"
                | "variables"
                | "datasets"
                | "validate"
                | "stac"
                | "renders"
        ) {
            return Self::Metadata;
        }
        // Extract the family operation segment without allocating, accounting for named/scoped
        // prefixes:
        // - `/mosaic/{name}/{op}/...`
        // - `/searches/{search_id}/{op}/...`
        // - `/collections/{collection_id}/{op}/...`
        // - `/collections/{collection_id}/items/{item_id}/{op}/...`
        // - `/{cog|stac|zarr|pmtiles|mosaicjson}/{op}/...`
        let op = match first {
            "mosaic" => match second {
                None | Some("register") => return Self::Metadata,
                Some("tiles") => "tiles",
                Some(_) => match third {
                    Some(op) => op,
                    None => return Self::Metadata,
                },
            },
            "mosaicjson" => match second {
                Some(op) => op,
                None => return Self::Metadata,
            },
            "searches" => match second {
                None | Some("list" | "register") => return Self::Metadata,
                Some(_) => match third {
                    Some(op) => op,
                    None => return Self::Metadata,
                },
            },
            "collections" => match (second, third) {
                (None, _) | (Some(_), None) => return Self::Metadata,
                (Some(_), Some("items")) => {
                    let _item_id = segs.next();
                    match segs.next() {
                        Some(op) => op,
                        None => return Self::Metadata,
                    }
                }
                (Some(_), Some(op)) => op,
            },
            _ => second.unwrap_or(first),
        };
        if matches!(op, "dataset" | "renders") {
            return Self::Metadata;
        }
        if matches!(
            op,
            "statistics"
                | "asset_statistics"
                | "bbox"
                | "feature"
                | "map"
                | "wms"
                | "points"
                | "timeseries"
                | "profile"
                | "contours"
        ) || op.starts_with("preview")
            || op.starts_with("feature.")
        {
            return Self::Heavy;
        }
        Self::Tile
    }

    pub const ALL: [Self; 3] = [Self::Tile, Self::Metadata, Self::Heavy];

    #[inline]
    pub const fn index(self) -> usize {
        match self {
            Self::Tile => 0,
            Self::Metadata => 1,
            Self::Heavy => 2,
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Metadata => "metadata",
            Self::Tile => "tile",
            Self::Heavy => "heavy",
        }
    }
}

/// Snapshot of AIMD limiter telemetry (exported via `/metrics`).
#[derive(Debug, Clone, Copy)]
pub struct AimdSnapshot {
    pub enabled: bool,
    /// All admitted requests, including `waiting`.
    pub in_flight: usize,
    /// Admitted requests that are only waiting on an origin or on another request's fetch.
    pub waiting: usize,
    pub limit: usize,
    pub admitted: u64,
    pub rejected_429: u64,
}

/// Requests of one class: running here, or waiting on an origin. Both counts share one word so
/// admission can check them with a single CAS and a request can move between them atomically.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Slots {
    running: usize,
    waiting: usize,
}

const ONE_RUNNING: u64 = 1;
const ONE_WAITING: u64 = 1 << 32;

impl Slots {
    #[inline]
    fn unpack(word: u64) -> Self {
        Self {
            running: (word & 0xFFFF_FFFF) as usize,
            waiting: (word >> 32) as usize,
        }
    }

    #[inline]
    fn total(self) -> usize {
        self.running + self.waiting
    }
}

/// Cache-line-aligned per-class AIMD state to eliminate cross-class false sharing under load.
#[repr(align(64))]
#[derive(Debug)]
struct ClassWindow {
    slots: AtomicU64,
    limit: AtomicUsize,
    initial_limit: usize,
    min_limit: usize,
    max_limit: usize,
    /// Requests allowed to wait on origins beyond `limit`, per idle slot (see [`Self::admits`]).
    extra_waiting: usize,
    target_us: u64,
    last_inc_ms: AtomicI64,
    last_dec_ms: AtomicI64,
    last_activity_ms: AtomicI64,
    /// Single-atomic packed `(total: u32, slow: u32)` rolling sample window for outlier-resistant
    /// multiplicative decrease. Rolls by sample count (every 20 completions, or on idle > 1 s /
    /// backoff) so sparse multi-second slow completions still accumulate and trigger backoff.
    stats_window: AtomicU64,
    idle_recovery_interval_ms: i64,
    admitted: AtomicU64,
    rejected_429: AtomicU64,
    local_work: AtomicHistogram<20>,
}

impl ClassWindow {
    fn new(initial_limit: usize, min_limit: usize, max_limit: usize, target_ms: u64) -> Self {
        let min_limit = min_limit.max(1);
        let max_limit = max_limit.max(min_limit);
        let init = initial_limit.clamp(min_limit, max_limit);
        Self {
            slots: AtomicU64::new(0),
            limit: AtomicUsize::new(init),
            initial_limit: init,
            min_limit,
            max_limit,
            extra_waiting: EXTRA_WAITING_PER_IDLE_SLOT,
            target_us: target_ms.max(1) * 1000,
            last_inc_ms: AtomicI64::new(-1000),
            last_dec_ms: AtomicI64::new(-1000),
            last_activity_ms: AtomicI64::new(0),
            stats_window: AtomicU64::new(0),
            idle_recovery_interval_ms: DEFAULT_IDLE_RECOVERY_INTERVAL_MS,
            admitted: AtomicU64::new(0),
            rejected_429: AtomicU64::new(0),
            local_work: AtomicHistogram::new(),
        }
    }

    /// Whether one more request fits. At most `limit` requests may run here at once. Requests
    /// waiting on an origin use no CPU now but will when their data arrives, so they get room
    /// beyond `limit` only while little is running: that room is gone once running requests reach
    /// half the limit, and then every request counts, waiting or not.
    #[inline]
    fn admits(&self, slots: Slots, limit: usize) -> bool {
        let idle = limit
            .min(self.initial_limit)
            .saturating_sub(2 * slots.running);
        slots.running < limit && slots.total() < limit + self.extra_waiting * idle
    }

    /// Attempt to reserve a class slot using bounded CAS without committing admission metrics yet.
    #[inline]
    fn try_reserve(&self, epoch: Instant) -> bool {
        self.maybe_recover_idle(epoch);
        let mut cur = self.slots.load(Ordering::Acquire);
        loop {
            let limit = self.limit.load(Ordering::Acquire);
            if !self.admits(Slots::unpack(cur), limit) {
                return false;
            }
            match self.slots.compare_exchange_weak(
                cur,
                cur + ONE_RUNNING,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(actual) => cur = actual,
            }
        }
    }

    #[inline]
    fn commit_admitted(&self, epoch: Instant) {
        let now_ms = epoch.elapsed().as_millis() as i64;
        self.last_activity_ms.store(now_ms, Ordering::Release);
        self.admitted.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    fn abort_reserve(&self) {
        self.slots.fetch_sub(ONE_RUNNING, Ordering::AcqRel);
    }

    fn release(&self, epoch: Instant, local_work: Duration, record_rtt: bool) {
        let now_ms = epoch.elapsed().as_millis() as i64;
        let prev_act_ms = self.last_activity_ms.swap(now_ms, Ordering::AcqRel);
        let prev = Slots::unpack(self.slots.fetch_sub(ONE_RUNNING, Ordering::AcqRel));
        let prev_in_flight = prev.total();
        if !record_rtt {
            return;
        }
        let work_us = local_work.as_micros() as u64;
        let is_slow = work_us > self.target_us;
        // Only treat a gap > idle_recovery_interval_ms as idle when no other requests remain in
        // flight (`prev_in_flight <= 1`); when work is still in flight, preserve accumulated
        // samples so sparse multi-second slow completions still trigger backoff.
        let reset_idle = prev_in_flight <= 1
            && now_ms.saturating_sub(prev_act_ms) > self.idle_recovery_interval_ms;
        // Atomically accumulate `(total: u32, slow: u32)` until the window reaches 100 samples
        // (requiring >= 5 slow completions for >= 5% p95 so isolated 0.3% tail jitter never
        // ratchets the limit down) or triggers an acute >= 50%-slow burst of >= 4 slow samples.
        const WINDOW_SAMPLES: u32 = 100;
        let mut cur = self.stats_window.load(Ordering::Relaxed);
        let (total_cnt, slow_cnt) = loop {
            let (base_total, base_slow) = if reset_idle {
                (0u32, 0u32)
            } else {
                ((cur >> 32) as u32, (cur & 0xFFFF_FFFF) as u32)
            };
            let next_total = base_total.saturating_add(1);
            let next_slow = base_slow.saturating_add(u32::from(is_slow));
            let window_full = next_total >= WINDOW_SAMPLES;
            let acute_burst = next_slow >= 4 && next_slow.saturating_mul(2) >= next_total;
            let stored = if window_full || acute_burst {
                0u64
            } else {
                ((next_total as u64) << 32) | (next_slow as u64)
            };
            match self.stats_window.compare_exchange_weak(
                cur,
                stored,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => break (next_total, next_slow),
                Err(actual) => cur = actual,
            }
        };
        // Shrinking the limit only helps when several requests were competing for this server.
        if prev.running > 1 {
            let high_conc_backoff = (total_cnt >= WINDOW_SAMPLES
                && slow_cnt.saturating_mul(20) >= total_cnt)
                || (slow_cnt >= 4 && slow_cnt.saturating_mul(2) >= total_cnt);
            if (prev_in_flight <= 16 && is_slow) || (prev_in_flight > 16 && high_conc_backoff) {
                self.decrease_limit(epoch);
            } else if !is_slow {
                self.increase_limit(epoch, prev_in_flight);
            }
        } else if !is_slow {
            self.increase_limit(epoch, prev_in_flight);
        }
        self.local_work.observe(&HTTP_DURATION_US_BOUNDS, work_us);
    }

    fn maybe_recover_idle(&self, epoch: Instant) {
        if self.limit.load(Ordering::Relaxed) >= self.initial_limit {
            return;
        }
        if self.slots.load(Ordering::Acquire) != 0 {
            return;
        }
        let now_ms = epoch.elapsed().as_millis() as i64;
        let last_act = self.last_activity_ms.load(Ordering::Acquire);
        let idle_ms = now_ms.saturating_sub(last_act);
        if idle_ms < self.idle_recovery_interval_ms {
            return;
        }
        let steps = (idle_ms / self.idle_recovery_interval_ms) as usize;
        let next_act =
            last_act.saturating_add((steps as i64).saturating_mul(self.idle_recovery_interval_ms));
        if self.slots.load(Ordering::Acquire) != 0 {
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

    fn increase_limit(&self, epoch: Instant, prev_in_flight: usize) {
        let lim = self.limit.load(Ordering::Relaxed);
        let recovering_baseline = lim < self.initial_limit;
        let probing_under_load = prev_in_flight >= lim / 2 && lim < self.max_limit;
        if recovering_baseline || probing_under_load {
            let now_ms = epoch.elapsed().as_millis() as i64;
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

    fn decrease_limit(&self, epoch: Instant) {
        let now_ms = epoch.elapsed().as_millis() as i64;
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

    fn current_limit(&self, enabled: bool, epoch: Instant) -> usize {
        if enabled {
            self.maybe_recover_idle(epoch);
        }
        self.limit.load(Ordering::Relaxed)
    }

    fn snapshot(&self, enabled: bool, epoch: Instant) -> AimdSnapshot {
        if enabled {
            self.maybe_recover_idle(epoch);
        }
        let slots = Slots::unpack(self.slots.load(Ordering::Relaxed));
        AimdSnapshot {
            enabled,
            in_flight: slots.total(),
            waiting: slots.waiting,
            limit: self.limit.load(Ordering::Relaxed),
            admitted: self.admitted.load(Ordering::Relaxed),
            rejected_429: self.rejected_429.load(Ordering::Relaxed),
        }
    }
}

impl UpstreamWaitObserver for ClassWindow {
    fn wait_started(&self) {
        self.slots
            .fetch_add(ONE_WAITING - ONE_RUNNING, Ordering::AcqRel);
    }

    fn wait_ended(&self) {
        self.slots
            .fetch_sub(ONE_WAITING - ONE_RUNNING, Ordering::AcqRel);
    }
}

/// Lock-free class-aware adaptive AIMD concurrency limiter.
#[derive(Debug)]
pub struct AimdLimiter {
    enabled: bool,
    epoch: Instant,
    hard_max_limit: usize,
    total_in_flight: AtomicUsize,
    metadata: Arc<ClassWindow>,
    tile: Arc<ClassWindow>,
    heavy: Arc<ClassWindow>,
}

/// RAII permit acquired from [`AimdLimiter::try_acquire`] or [`AimdLimiter::try_acquire_class`].
/// Releases the in-flight slot and updates that class's AIMD window on drop using the observed
/// local server work time (wall-clock RTT minus recorded upstream origin I/O waits).
#[derive(Debug)]
pub struct AimdPermit<'a> {
    limiter: &'a AimdLimiter,
    class: WorkloadClass,
    started: Instant,
    record_rtt: bool,
    released: bool,
    upstream_wait_tracker: Option<Arc<UpstreamWaitTracker>>,
    upstream_wait_extra: Duration,
}

/// `'static` RAII AIMD permit held by a streaming HTTP response body until completion or drop.
pub(crate) struct OwnedAimdPermit {
    engine: Arc<crate::engine::TileEngine>,
    class: WorkloadClass,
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
        let tracked = self
            .upstream_wait_tracker
            .as_ref()
            .map_or(Duration::ZERO, |t| t.finish());
        let local_work = rtt
            .saturating_sub(self.upstream_wait_extra)
            .saturating_sub(tracked);
        self.engine
            .aimd
            .release(self.class, local_work, self.record_rtt);
    }
}

impl<'a> AimdPermit<'a> {
    /// Skip RTT-based AIMD feedback on drop (e.g. for `/healthz`, `/metrics`, or `4xx` bad
    /// requests whose sub-millisecond RTT does not reflect rendering capacity).
    pub fn ignore_rtt(&mut self) {
        self.record_rtt = false;
    }

    #[inline]
    pub fn class(&self) -> WorkloadClass {
        self.class
    }

    /// Create and attach the [`UpstreamWaitTracker`] of this request. While the tracker has a wait
    /// open, the request does not count against its class's concurrency limit.
    pub fn track_upstream_waits(&mut self) -> Arc<UpstreamWaitTracker> {
        let tracker = Arc::new(if self.limiter.enabled {
            let window: Arc<ClassWindow> = Arc::clone(self.limiter.window(self.class));
            UpstreamWaitTracker::with_observer(window)
        } else {
            UpstreamWaitTracker::new()
        });
        self.upstream_wait_tracker = Some(Arc::clone(&tracker));
        tracker
    }

    /// Attach a task-local [`UpstreamWaitTracker`] whose accumulated remote I/O wait time is
    /// subtracted from wall-clock RTT when this permit is dropped.
    pub fn set_upstream_wait_tracker(&mut self, tracker: Arc<UpstreamWaitTracker>) {
        self.upstream_wait_tracker = Some(tracker);
    }

    /// Record an explicit upstream origin wait duration to exclude from local server work time.
    pub fn record_upstream_wait(&mut self, wait: Duration) {
        self.upstream_wait_extra = self.upstream_wait_extra.saturating_add(wait);
    }

    pub(crate) fn into_owned(mut self, engine: Arc<crate::engine::TileEngine>) -> OwnedAimdPermit {
        self.released = true;
        OwnedAimdPermit {
            engine,
            class: self.class,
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
            let tracked = self
                .upstream_wait_tracker
                .as_ref()
                .map_or(Duration::ZERO, |t| t.finish());
            let local_work = rtt
                .saturating_sub(self.upstream_wait_extra)
                .saturating_sub(tracked);
            self.limiter
                .release(self.class, local_work, self.record_rtt);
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

    pub fn new(
        enabled: bool,
        initial_limit: usize,
        min_limit: usize,
        max_limit: usize,
        target_ms: u64,
    ) -> Self {
        let min_limit = min_limit.max(1);
        let max_limit = max_limit.max(min_limit);
        let tile = ClassWindow::new(initial_limit, min_limit, max_limit, target_ms);

        // Metadata lane keeps the same floor and target_ms as Tile so Postgres/pgSTAC metadata
        // routes (`info`, `tilejson.json`, `.../assets`) over 50 ms do not falsely ratchet down.
        let meta_min = min_limit;
        let meta_init = initial_limit.clamp(meta_min, max_limit);
        let meta_max = max_limit.max(meta_init);
        let metadata = ClassWindow::new(meta_init, meta_min, meta_max, target_ms);

        // Cap Heavy at 50% of `max_limit` (minimum 1) so even under small or pinned caps
        // (`MIN == MAX == 8`), Heavy can never consume 100% of `hard_max_limit` and starve Tiles.
        let heavy_max = (max_limit / 2).max(1);
        let heavy_min = (min_limit / 2).max(1).min(heavy_max);
        let heavy_init = (initial_limit / 2).clamp(heavy_min, heavy_max);
        let heavy_target = target_ms.saturating_mul(4).max(500);
        let mut heavy = ClassWindow::new(heavy_init, heavy_min, heavy_max, heavy_target);
        // A heavy request holds decoded data between fetches, so it keeps its slot while waiting.
        heavy.extra_waiting = 0;

        Self {
            enabled,
            epoch: Instant::now(),
            hard_max_limit: max_limit,
            total_in_flight: AtomicUsize::new(0),
            metadata: Arc::new(metadata),
            tile: Arc::new(tile),
            heavy: Arc::new(heavy),
        }
    }

    /// Override the idle recovery step interval across all workload classes (default `1 s`).
    pub fn with_idle_recovery_interval(mut self, interval: Duration) -> Self {
        let ms = (interval.as_millis() as i64).max(1);
        for window in [&mut self.metadata, &mut self.tile, &mut self.heavy] {
            if let Some(window) = Arc::get_mut(window) {
                window.idle_recovery_interval_ms = ms;
            }
        }
        self
    }

    #[inline]
    fn window(&self, class: WorkloadClass) -> &Arc<ClassWindow> {
        match class {
            WorkloadClass::Metadata => &self.metadata,
            WorkloadClass::Tile => &self.tile,
            WorkloadClass::Heavy => &self.heavy,
        }
    }

    /// Attempt to admit a request in the default [`WorkloadClass::Tile`] lane.
    #[inline]
    pub fn try_acquire(&self) -> Option<AimdPermit<'_>> {
        self.try_acquire_class(WorkloadClass::Tile)
    }

    /// Attempt to admit a request in a specific [`WorkloadClass`] lane. Returns `Some(AimdPermit)`
    /// if admitted, or `None` if that class (or the hard aggregate ceiling) is at its adaptive
    /// concurrency limit (caller should return HTTP `429`).
    #[inline]
    pub fn try_acquire_class(&self, class: WorkloadClass) -> Option<AimdPermit<'_>> {
        if !self.enabled {
            return Some(AimdPermit {
                limiter: self,
                class,
                started: Instant::now(),
                record_rtt: false,
                released: false,
                upstream_wait_tracker: None,
                upstream_wait_extra: Duration::ZERO,
            });
        }
        // Reserve the per-class window first via bounded CAS so a rejected Heavy request never
        // momentarily increments `total_in_flight` and transiently sheds a concurrent Tile (#1625).
        //
        // Intentional trade-off (#1676): a request that takes a class slot and then fails the
        // aggregate cap below holds its class slot for a few nanoseconds until `abort_reserve()`,
        // which can transiently shed a concurrent same-class request if an aggregate permit is
        // freed in that window. Accepting this narrow lock-free window is deliberate rather than
        // adding cross-counter locking or complex packed CAS loops.
        let win = self.window(class);
        if !win.try_reserve(self.epoch) {
            win.rejected_429.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        // Enforce hard aggregate ceiling across all classes via bounded CAS.
        let mut total = self.total_in_flight.load(Ordering::Acquire);
        let reserved_total = loop {
            if total >= self.hard_max_limit {
                break false;
            }
            match self.total_in_flight.compare_exchange_weak(
                total,
                total + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break true,
                Err(actual) => total = actual,
            }
        };
        if !reserved_total {
            win.abort_reserve();
            win.rejected_429.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        win.commit_admitted(self.epoch);
        Some(AimdPermit {
            limiter: self,
            class,
            started: Instant::now(),
            record_rtt: true,
            released: false,
            upstream_wait_tracker: None,
            upstream_wait_extra: Duration::ZERO,
        })
    }

    /// Manually record an overload signal (e.g. GPU coalescer queue full) to trigger an
    /// immediate multiplicative decrease on rendering lanes (`Tile` and `Heavy`).
    pub fn record_overload(&self) {
        if !self.enabled {
            return;
        }
        self.tile.decrease_limit(self.epoch);
        self.heavy.decrease_limit(self.epoch);
    }

    /// Record an overload signal for a specific [`WorkloadClass`].
    pub fn record_overload_class(&self, class: WorkloadClass) {
        if !self.enabled {
            return;
        }
        self.window(class).decrease_limit(self.epoch);
    }

    fn release(&self, class: WorkloadClass, local_work: Duration, record_rtt: bool) {
        if !self.enabled {
            return;
        }
        self.total_in_flight.fetch_sub(1, Ordering::AcqRel);
        self.window(class)
            .release(self.epoch, local_work, record_rtt);
    }

    pub fn current_limit(&self) -> usize {
        self.tile.current_limit(self.enabled, self.epoch)
    }

    pub fn current_limit_for(&self, class: WorkloadClass) -> usize {
        self.window(class).current_limit(self.enabled, self.epoch)
    }

    pub fn snapshot_class(&self, class: WorkloadClass) -> AimdSnapshot {
        self.window(class).snapshot(self.enabled, self.epoch)
    }

    /// Lock-free snapshot of AIMD local-work feedback histogram and target latency (µs) for `class`.
    pub(crate) fn latency_snapshot_class(&self, class: WorkloadClass) -> (HistogramSnapshot<20>, u64) {
        let w = self.window(class);
        (w.local_work.snapshot(), w.target_us)
    }

    /// Aggregate snapshot across all workload classes (reporting primary `Tile` limit for
    /// backward-compatible `/metrics` gauges and summed in-flight/admitted/429 counters).
    pub fn snapshot(&self) -> AimdSnapshot {
        let m = self.metadata.snapshot(self.enabled, self.epoch);
        let t = self.tile.snapshot(self.enabled, self.epoch);
        let h = self.heavy.snapshot(self.enabled, self.epoch);
        AimdSnapshot {
            enabled: self.enabled,
            in_flight: m.in_flight + t.in_flight + h.in_flight,
            waiting: m.waiting + t.waiting + h.waiting,
            limit: t.limit,
            admitted: m.admitted + t.admitted + h.admitted,
            rejected_429: m.rejected_429 + t.rejected_429 + h.rejected_429,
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

    /// Admit requests that immediately start waiting on an origin, until one is shed.
    fn park_until_shed(
        lim: &AimdLimiter,
        class: WorkloadClass,
    ) -> Vec<(AimdPermit<'_>, Arc<UpstreamWaitTracker>)> {
        let mut parked = Vec::new();
        while let Some(mut permit) = lim.try_acquire_class(class) {
            let tracker = permit.track_upstream_waits();
            tracker.enter();
            parked.push((permit, tracker));
        }
        parked
    }

    #[test]
    fn requests_waiting_on_an_origin_give_up_their_slot_within_a_bound() {
        let lim = AimdLimiter::new(true, 16, 4, 4096, 100);
        let mut parked = park_until_shed(&lim, WorkloadClass::Tile);
        assert_eq!(parked.len(), 64, "16 slots plus 3 extra waiting requests per idle slot");
        let snap = lim.snapshot_class(WorkloadClass::Tile);
        assert_eq!((snap.in_flight, snap.waiting), (64, 64));

        // Their data arrives together: they all run now, so nothing new is admitted until most
        // have finished.
        for (_, tracker) in &parked {
            tracker.exit();
        }
        assert_eq!(lim.snapshot_class(WorkloadClass::Tile).waiting, 0);
        assert!(lim.try_acquire().is_none());
        parked.truncate(15);
        assert!(lim.try_acquire().is_some());

        // Dropping a request whose wait is still open frees the slot it holds.
        parked[0].1.enter();
        drop(parked);
        let snap = lim.snapshot_class(WorkloadClass::Tile);
        assert_eq!((snap.in_flight, snap.waiting), (0, 0));
    }

    #[test]
    fn running_requests_close_the_room_for_waiting_ones() {
        let lim = AimdLimiter::new(true, 16, 4, 4096, 100);
        let _running: Vec<_> = (0..8).map(|_| lim.try_acquire().unwrap()).collect();
        let parked = park_until_shed(&lim, WorkloadClass::Tile);
        assert_eq!(parked.len(), 8, "at half the limit, waiting requests count in full");
    }

    #[test]
    fn heavy_requests_keep_their_slot_while_waiting() {
        let lim = AimdLimiter::new(true, 16, 4, 4096, 100);
        let parked = park_until_shed(&lim, WorkloadClass::Heavy);
        assert_eq!(parked.len(), lim.current_limit_for(WorkloadClass::Heavy));
    }

    #[test]
    fn the_aggregate_ceiling_bounds_waiting_requests_too() {
        let lim = AimdLimiter::new(true, 16, 4, 20, 100);
        assert_eq!(park_until_shed(&lim, WorkloadClass::Tile).len(), 20);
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
                            lim.tile.last_inc_ms.store(-1000, Ordering::Relaxed);
                            lim.tile.last_dec_ms.store(-1000, Ordering::Relaxed);
                        }
                        if (tid + i) % 2 == 0 {
                            lim.tile.increase_limit(lim.epoch, lim.current_limit());
                        } else {
                            lim.tile.decrease_limit(lim.epoch);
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
        for class in [WorkloadClass::Metadata, WorkloadClass::Tile, WorkloadClass::Heavy] {
            let initial = lim.current_limit_for(class);
            let mut p1 = lim.try_acquire_class(class).unwrap();
            let mut p2 = lim.try_acquire_class(class).unwrap();
            // Simulate 40 ms of upstream origin wait with ~0 ms of local CPU work.
            std::thread::sleep(Duration::from_millis(40));
            p1.record_upstream_wait(Duration::from_millis(40));
            p2.record_upstream_wait(Duration::from_millis(40));
            drop((p1, p2));
            assert!(
                lim.current_limit_for(class) >= initial,
                "class {class:?}: high upstream wait with low local CPU work must not shrink limit, got {}",
                lim.current_limit_for(class)
            );
        }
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
        // Drive Tile and Heavy limits down toward floor via repeated overloads.
        for _ in 0..5 {
            lim.record_overload();
            lim.tile.last_dec_ms.store(-1000, Ordering::Relaxed);
            lim.heavy.last_dec_ms.store(-1000, Ordering::Relaxed);
        }
        let shrunk_tile = lim.current_limit();
        assert!(
            shrunk_tile < 12,
            "expected shrunk tile limit < 12, got {shrunk_tile}"
        );
        let shrunk_heavy = lim.current_limit_for(WorkloadClass::Heavy);
        assert!(
            shrunk_heavy < 4,
            "expected shrunk heavy limit < 4, got {shrunk_heavy}"
        );

        // Wait one idle interval -> partial smooth recovery.
        std::thread::sleep(Duration::from_millis(30));
        let mid = lim.current_limit();
        assert!(
            mid > shrunk_tile && mid <= 16,
            "expected partial idle recovery above {shrunk_tile}, got {mid}"
        );

        // Wait enough idle intervals -> full recovery back to initial_limit without exceeding it.
        std::thread::sleep(Duration::from_millis(150));
        assert_eq!(
            lim.current_limit(),
            16,
            "idle recovery must return tile limit to initial_limit (16) without exceeding it"
        );
        assert_eq!(
            lim.current_limit_for(WorkloadClass::Heavy),
            8,
            "idle recovery must return heavy limit to initial_limit (8) without exceeding it"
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
    fn workload_class_path_classification() {
        // Control plane / catalog / metadata
        assert_eq!(WorkloadClass::classify_path("/"), WorkloadClass::Metadata);
        assert_eq!(WorkloadClass::classify_path("/healthz"), WorkloadClass::Metadata);
        assert_eq!(WorkloadClass::classify_path("/metrics"), WorkloadClass::Metadata);
        assert_eq!(WorkloadClass::classify_path("/openapi.json"), WorkloadClass::Metadata);
        assert_eq!(WorkloadClass::classify_path("/colorMaps/viridis"), WorkloadClass::Metadata);
        assert_eq!(WorkloadClass::classify_path("/tileMatrixSets/WebMercatorQuad"), WorkloadClass::Metadata);
        assert_eq!(WorkloadClass::classify_path("/algorithms/hillshade"), WorkloadClass::Metadata);
        assert_eq!(WorkloadClass::classify_path("/cog/info"), WorkloadClass::Metadata);
        assert_eq!(WorkloadClass::classify_path("/cog/bounds"), WorkloadClass::Metadata);
        assert_eq!(WorkloadClass::classify_path("/cog/tilejson.json"), WorkloadClass::Metadata);
        assert_eq!(WorkloadClass::classify_path("/cog/WebMercatorQuad/map.html"), WorkloadClass::Metadata);
        assert_eq!(WorkloadClass::classify_path("/cog/WebMercatorQuad/WMTSCapabilities.xml"), WorkloadClass::Metadata);
        assert_eq!(WorkloadClass::classify_path("/stac/assets"), WorkloadClass::Metadata);
        assert_eq!(WorkloadClass::classify_path("/stac/renders/rgb"), WorkloadClass::Metadata);
        assert_eq!(WorkloadClass::classify_path("/zarr/dataset/coordinates/time"), WorkloadClass::Metadata);
        assert_eq!(WorkloadClass::classify_path("/pmtiles/info"), WorkloadClass::Metadata);
        assert_eq!(WorkloadClass::classify_path("/mosaicjson/"), WorkloadClass::Metadata);
        assert_eq!(WorkloadClass::classify_path("/mosaic/register"), WorkloadClass::Metadata);
        assert_eq!(WorkloadClass::classify_path("/mosaic/mycat/info"), WorkloadClass::Metadata);
        assert_eq!(WorkloadClass::classify_path("/mosaic/mycat/bbox/0,0,1,1/assets"), WorkloadClass::Metadata);
        assert_eq!(WorkloadClass::classify_path("/searches/abc123/info"), WorkloadClass::Metadata);
        assert_eq!(WorkloadClass::classify_path("/collections/c1/items/i1/info"), WorkloadClass::Metadata);

        // Tile / point renders
        assert_eq!(WorkloadClass::classify_path("/cog/tiles/WebMercatorQuad/10/512/341.png"), WorkloadClass::Tile);
        assert_eq!(WorkloadClass::classify_path("/cog/point/-122.4,37.8"), WorkloadClass::Tile);
        assert_eq!(WorkloadClass::classify_path("/tiles/statistics/3/1/2.png"), WorkloadClass::Tile);
        assert_eq!(WorkloadClass::classify_path("/zarr/tiles/WebMercatorQuad/5/10/12.png"), WorkloadClass::Tile);
        assert_eq!(WorkloadClass::classify_path("/pmtiles/tiles/WebMercatorQuad/5/10/12.mvt"), WorkloadClass::Tile);
        assert_eq!(WorkloadClass::classify_path("/stac/tiles/WebMercatorQuad/5/10/12.png"), WorkloadClass::Tile);
        assert_eq!(WorkloadClass::classify_path("/mosaic/mycat/tiles/WebMercatorQuad/5/10/12.png"), WorkloadClass::Tile);
        assert_eq!(WorkloadClass::classify_path("/collections/c1/items/i1/tiles/WebMercatorQuad/5/10/12.png"), WorkloadClass::Tile);

        // Heavy analytics / extraction / arbitrary-size renders
        assert_eq!(WorkloadClass::classify_path("/cog/statistics"), WorkloadClass::Heavy);
        assert_eq!(WorkloadClass::classify_path("/cog/preview.png"), WorkloadClass::Heavy);
        assert_eq!(WorkloadClass::classify_path("/cog/preview/512x512.png"), WorkloadClass::Heavy);
        assert_eq!(WorkloadClass::classify_path("/cog/wms"), WorkloadClass::Heavy);
        assert_eq!(WorkloadClass::classify_path("/cog/map"), WorkloadClass::Heavy);
        assert_eq!(WorkloadClass::classify_path("/stac/map"), WorkloadClass::Heavy);
        assert_eq!(WorkloadClass::classify_path("/cog/bbox/-122,37,-121,38.png"), WorkloadClass::Heavy);
        assert_eq!(WorkloadClass::classify_path("/cog/feature"), WorkloadClass::Heavy);
        assert_eq!(WorkloadClass::classify_path("/cog/points"), WorkloadClass::Heavy);
        assert_eq!(WorkloadClass::classify_path("/cog/profile"), WorkloadClass::Heavy);
        assert_eq!(WorkloadClass::classify_path("/cog/contours"), WorkloadClass::Heavy);
        assert_eq!(WorkloadClass::classify_path("/stac/asset_statistics"), WorkloadClass::Heavy);
        assert_eq!(WorkloadClass::classify_path("/zarr/timeseries/-122,37"), WorkloadClass::Heavy);
        assert_eq!(WorkloadClass::classify_path("/mosaic/mycat/statistics"), WorkloadClass::Heavy);
        assert_eq!(WorkloadClass::classify_path("/mosaic/mycat/bbox/-122,37,-121,38.png"), WorkloadClass::Heavy);
        assert_eq!(WorkloadClass::classify_path("/searches/abc123/statistics"), WorkloadClass::Heavy);
        assert_eq!(WorkloadClass::classify_path("/collections/c1/items/i1/bbox/-122,37,-121,38.png"), WorkloadClass::Heavy);
    }

    #[test]
    fn hard_aggregate_ceiling_never_exceeded_across_classes() {
        let lim = AimdLimiter::new(true, 1, 1, 1, 150);
        let p = lim.try_acquire_class(WorkloadClass::Tile).unwrap();
        assert!(lim.try_acquire_class(WorkloadClass::Metadata).is_none());
        assert!(lim.try_acquire_class(WorkloadClass::Heavy).is_none());
        drop(p);
        assert!(lim.try_acquire_class(WorkloadClass::Metadata).is_some());
    }

    #[test]
    fn heavy_saturation_never_sheds_tile_or_metadata() {
        let lim = AimdLimiter::new(true, 16, 4, 64, 100);
        let heavy_cap = lim.current_limit_for(WorkloadClass::Heavy);
        let held: Vec<_> = (0..heavy_cap)
            .map(|_| lim.try_acquire_class(WorkloadClass::Heavy).unwrap())
            .collect();
        // Heavy lane is saturated and sheds excess Heavy requests...
        assert!(lim.try_acquire_class(WorkloadClass::Heavy).is_none());
        // ...while Tile and Metadata lanes remain 100% available!
        assert!(lim.try_acquire_class(WorkloadClass::Tile).is_some());
        assert!(lim.try_acquire_class(WorkloadClass::Metadata).is_some());
        drop(held);
    }

    #[test]
    fn pinned_small_cap_still_isolates_tiles_from_heavy_flood() {
        // With MIN == MAX == 8, Heavy is capped at 4 (50% of hard_max_limit), guaranteeing
        // 4 permits remain isolated for interactive Tiles and Metadata.
        let lim = AimdLimiter::new(true, 8, 8, 8, 150);
        assert_eq!(lim.current_limit_for(WorkloadClass::Heavy), 4);
        let held_heavy: Vec<_> = (0..4)
            .map(|_| lim.try_acquire_class(WorkloadClass::Heavy).unwrap())
            .collect();
        assert!(lim.try_acquire_class(WorkloadClass::Heavy).is_none());
        let held_tiles: Vec<_> = (0..4)
            .map(|_| lim.try_acquire_class(WorkloadClass::Tile).unwrap())
            .collect();
        assert!(lim.try_acquire_class(WorkloadClass::Tile).is_none());
        drop((held_heavy, held_tiles));
    }

    #[test]
    fn heavy_class_rejection_never_transiently_sheds_concurrent_tile() {
        // Aggregate hard_max = 2, Heavy cap = 1 (#1625). Hold the single Heavy slot, hammer
        // rejected Heavy admissions from background threads, and verify a Tile request is
        // admitted 100% of the time without ever observing a transient aggregate bump.
        let lim = Arc::new(AimdLimiter::new(true, 2, 2, 2, 150));
        assert_eq!(lim.current_limit_for(WorkloadClass::Heavy), 1);
        let _held_heavy = lim
            .try_acquire_class(WorkloadClass::Heavy)
            .expect("first Heavy permit");

        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut flooders = Vec::new();
        for _ in 0..4 {
            let l = Arc::clone(&lim);
            let s = Arc::clone(&stop);
            flooders.push(std::thread::spawn(move || {
                while !s.load(Ordering::Relaxed) {
                    assert!(l.try_acquire_class(WorkloadClass::Heavy).is_none());
                }
            }));
        }

        for _ in 0..5_000 {
            let mut tile_permit = lim
                .try_acquire_class(WorkloadClass::Tile)
                .expect("Tile must never be transiently 429'd by rejected Heavy requests");
            tile_permit.ignore_rtt();
        }

        stop.store(true, Ordering::Relaxed);
        for h in flooders {
            h.join().unwrap();
        }
        assert_eq!(lim.snapshot().in_flight, 1);
    }

    #[test]
    fn aimd_permit_drop_saturates_max_upstream_wait_without_panicking_1666() {
        let engine = Arc::new(crate::engine::TileEngine::with_store(Arc::new(
            cogzilla_tiler::deps::io::CogStore::new(1024 * 1024),
        )));
        let tracker = Arc::new(UpstreamWaitTracker::new());
        tracker.enter();
        std::thread::sleep(Duration::from_millis(1));
        tracker.exit();
        assert!(tracker.elapsed() > Duration::ZERO);

        // 1. Borrowed AimdPermit with Duration::MAX + positive tracker must not panic on drop.
        {
            let mut p = engine
                .aimd
                .try_acquire_class(WorkloadClass::Tile)
                .expect("acquire Tile permit");
            p.set_upstream_wait_tracker(Arc::clone(&tracker));
            p.record_upstream_wait(Duration::MAX);
            p.record_upstream_wait(Duration::from_secs(10));
        }
        assert_eq!(engine.aimd.snapshot().in_flight, 0);

        // 2. OwnedAimdPermit with Duration::MAX + positive tracker must not panic on drop.
        {
            let mut p = engine
                .aimd
                .try_acquire_class(WorkloadClass::Tile)
                .expect("re-acquire Tile permit");
            p.set_upstream_wait_tracker(Arc::clone(&tracker));
            p.record_upstream_wait(Duration::MAX);
            let _owned = p.into_owned(Arc::clone(&engine));
        }
        assert_eq!(engine.aimd.snapshot().in_flight, 0);

        // 3. Immediate re-admission succeeds cleanly.
        let _re = engine
            .aimd
            .try_acquire_class(WorkloadClass::Tile)
            .expect("immediate re-admission after saturating drops");
    }

    #[test]
    fn aimd_high_rps_isolated_p997_outlier_does_not_ratchet_limit() {
        // Saturated 20,000 RPS trace with 0.3% isolated slow samples must hold at max limit
        // (256) instead of ratcheting down on single-sample jitter.
        let jitter = ClassWindow::new(256, 32, 256, 150);
        for completion in 0..100_000u64 {
            let now_ms = completion / 20;
            let epoch = Instant::now() - Duration::from_millis(now_ms);
            while Slots::unpack(jitter.slots.load(Ordering::Relaxed)).running
                < jitter.limit.load(Ordering::Relaxed)
            {
                assert!(jitter.try_reserve(epoch));
                jitter.commit_admitted(epoch);
            }
            let is_slow = matches!(completion % 1000, 350 | 550 | 750);
            jitter.release(
                epoch,
                Duration::from_micros(if is_slow { 200_000 } else { 500 }),
                true,
            );
        }
        assert_eq!(
            jitter.limit.load(Ordering::Relaxed),
            256,
            "0.3% isolated tail jitter at 20k RPS must not shrink Tile limit"
        );

        // Reaching >= 5% slow completions in a 100-sample window MUST decrease limit.
        let lim = AimdLimiter::new(true, 128, 32, 256, 150);
        let held: Vec<_> = (0..24)
            .map(|_| lim.try_acquire_class(WorkloadClass::Tile).unwrap())
            .collect();
        let before = lim.current_limit_for(WorkloadClass::Tile);
        for i in 0..100 {
            let dur = if i % 20 == 0 {
                Duration::from_millis(200)
            } else {
                Duration::from_micros(500)
            };
            lim.tile.release(lim.epoch, dur, true);
            lim.tile.slots.fetch_add(ONE_RUNNING, Ordering::AcqRel);
        }
        assert!(
            lim.current_limit_for(WorkloadClass::Tile) < before,
            ">= 5% slow completions in 100-sample window must trigger multiplicative decrease"
        );
        drop(held);
    }

    #[test]
    fn aimd_high_concurrency_sparse_slow_completions_still_back_off() {
        // 8 slow completions spaced 2 seconds apart while 24 requests remain in flight must NOT
        // treat the 2s gap as idle and must back off the limit.
        let sparse = ClassWindow::new(128, 32, 128, 150);
        for _ in 0..32 {
            let epoch = Instant::now();
            assert!(sparse.try_reserve(epoch));
            sparse.commit_admitted(epoch);
        }
        for completion in 1..=8u64 {
            let epoch = Instant::now() - Duration::from_secs(completion * 2);
            sparse.release(epoch, Duration::from_secs(2), true);
        }
        assert!(
            sparse.limit.load(Ordering::Relaxed) < 128,
            "sparse slow completions 2s apart with 24 requests still in flight must back off"
        );
    }
}
