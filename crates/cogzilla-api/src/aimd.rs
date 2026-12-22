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
//!   the room for them closes as running requests fill the window.
//! - Excess requests beyond `limit` are immediately shed with HTTP `429 Too Many Requests`
//!   (`Retry-After: 1`) instead of queueing into multi-second latency collapse or Tokio worker
//!   starvation.

use std::sync::atomic::{AtomicI64, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use cogzilla_tiler::telemetry::{AtomicHistogram, HistogramSnapshot};
use cogzilla_tiler::{UpstreamWaitObserver, UpstreamWaitTracker};

/// Shared inclusive upper bounds (in microseconds) for HTTP handler, probe, and AIMD
/// local-work duration histograms.
pub(crate) const HTTP_DURATION_US_BOUNDS: [u64; 20] = [
    100, 250, 500, 1_000, 2_500, 5_000, 10_000, 25_000, 50_000, 100_000, 150_000, 250_000, 500_000,
    600_000, 1_000_000, 2_500_000, 5_000_000, 10_000_000, 30_000_000, 60_000_000,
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
            "mosaic" => match (second, third) {
                (None, _) | (Some("register"), None) => return Self::Metadata,
                (Some("tiles"), _) => "tiles",
                (Some(_), Some(op)) => op,
                (Some(_), None) => return Self::Metadata,
            },
            "datasets" => match (second, third) {
                (None, _) | (Some("list" | "register"), None) => return Self::Metadata,
                (Some(_), Some(op)) => op,
                (Some(_), None) => return Self::Metadata,
            },
            "mosaicjson" => match second {
                Some(op) => op,
                None => return Self::Metadata,
            },
            "searches" => match (second, third) {
                (None, _) | (Some("list" | "register"), None) => return Self::Metadata,
                (Some(_), Some(op)) => op,
                (Some(_), None) => return Self::Metadata,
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
                | "coverage"
        ) || op.starts_with("preview")
            || op.starts_with("viewshed")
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

#[derive(Debug)]
struct LimitAdjustments {
    last_inc_ms: i64,
    last_dec_ms: i64,
}

/// Cache-line-aligned per-class AIMD state to eliminate cross-class false sharing under load.
#[repr(align(64))]
#[derive(Debug)]
struct ClassWindow {
    slots: AtomicU64,
    limit: AtomicUsize,
    initial_limit: AtomicUsize,
    min_limit: AtomicUsize,
    max_limit: usize,
    /// Requests allowed to wait on origins beyond `limit`, per idle slot (see [`Self::admits`]).
    extra_waiting: usize,
    target_us: u64,
    adjustments: Mutex<LimitAdjustments>,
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
            initial_limit: AtomicUsize::new(init),
            min_limit: AtomicUsize::new(min_limit),
            max_limit,
            extra_waiting: EXTRA_WAITING_PER_IDLE_SLOT,
            target_us: target_ms.max(1) * 1000,
            adjustments: Mutex::new(LimitAdjustments {
                last_inc_ms: -1000,
                last_dec_ms: -1000,
            }),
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
    fn set_profile(&self, new_initial: usize, new_min: usize) {
        let min_limit = new_min.max(1).min(self.max_limit);
        let init = new_initial.clamp(min_limit, self.max_limit);
        let _writer = self.adjustments();
        self.min_limit.store(min_limit, Ordering::Release);
        self.initial_limit.store(init, Ordering::Release);
        let cur = self.limit.load(Ordering::Acquire);
        self.limit
            .store(cur.clamp(min_limit, init), Ordering::Release);
    }

    #[inline]
    fn admits(&self, slots: Slots, limit: usize) -> bool {
        let idle = limit
            .min(self.initial_limit.load(Ordering::Relaxed))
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
        let high_conc_backoff = loop {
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
                Ok(_) => {
                    break acute_burst
                        || (window_full && next_slow.saturating_mul(20) >= next_total);
                }
                Err(actual) => cur = actual,
            }
        };
        // Shrinking the limit only helps when several requests were competing for this server.
        if prev.running > 1
            && ((prev_in_flight <= 16 && is_slow) || (prev_in_flight > 16 && high_conc_backoff))
        {
            self.decrease_limit(epoch);
        } else if !is_slow {
            self.increase_limit(epoch, prev_in_flight);
        }
        self.local_work.observe(&HTTP_DURATION_US_BOUNDS, work_us);
    }

    fn adjustments(&self) -> std::sync::MutexGuard<'_, LimitAdjustments> {
        self.adjustments
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn maybe_recover_idle(&self, epoch: Instant) {
        let initial_limit = self.initial_limit.load(Ordering::Relaxed);
        if self.limit.load(Ordering::Relaxed) >= initial_limit {
            return;
        }
        if self.slots.load(Ordering::Acquire) != 0 {
            return;
        }
        let _writer = self.adjustments();
        let initial_limit = self.initial_limit.load(Ordering::Acquire);
        let min_limit = self.min_limit.load(Ordering::Acquire);
        let cur = self.limit.load(Ordering::Relaxed);
        if cur >= initial_limit {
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
            let step_size = (initial_limit.saturating_sub(min_limit) / 4).max(2);
            let delta = step_size.saturating_mul(steps);
            self.limit.store(
                cur.saturating_add(delta).min(initial_limit),
                Ordering::Relaxed,
            );
        }
    }

    fn increase_limit(&self, epoch: Instant, prev_in_flight: usize) {
        let cur = self.limit.load(Ordering::Relaxed);
        let initial_limit = self.initial_limit.load(Ordering::Relaxed);
        let cap = if prev_in_flight >= cur / 2 {
            self.max_limit
        } else {
            initial_limit
        };
        if cur >= cap {
            return;
        }
        let mut adjustments = self.adjustments();
        let now_ms = epoch.elapsed().as_millis() as i64;
        if now_ms - adjustments.last_dec_ms < 100 || now_ms - adjustments.last_inc_ms < 50 {
            return;
        }
        let cur = self.limit.load(Ordering::Relaxed);
        let initial_limit = self.initial_limit.load(Ordering::Acquire);
        let cap = if prev_in_flight >= cur / 2 {
            self.max_limit
        } else {
            initial_limit
        };
        if cur < cap {
            adjustments.last_inc_ms = now_ms;
            self.limit
                .store(cur.saturating_add(2).min(cap), Ordering::Relaxed);
        }
    }

    fn decrease_limit(&self, epoch: Instant) {
        let mut adjustments = self.adjustments();
        let now_ms = epoch.elapsed().as_millis() as i64;
        self.last_activity_ms.store(now_ms, Ordering::Release);
        if now_ms - adjustments.last_dec_ms >= 100 {
            adjustments.last_dec_ms = now_ms;
            let cur = self.limit.load(Ordering::Relaxed);
            let min_limit = self.min_limit.load(Ordering::Acquire);
            self.limit.store(
                ((cur as f64 * 0.85) as usize).max(min_limit),
                Ordering::Relaxed,
            );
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
    gpu_calibrated_from_env: bool,
    epoch: Instant,
    hard_max_limit: usize,
    total_in_flight: AtomicUsize,
    metadata: Arc<ClassWindow>,
    tile: Arc<ClassWindow>,
    heavy: Arc<ClassWindow>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Feedback {
    None,
    Rtt,
    RttIfEof(bool),
}

#[derive(Debug)]
struct PermitCore {
    class: WorkloadClass,
    started: Instant,
    tracker: Option<Arc<UpstreamWaitTracker>>,
    extra: Duration,
    feedback: Feedback,
}

impl PermitCore {
    fn new(class: WorkloadClass, feedback: Feedback) -> Self {
        Self {
            class,
            started: Instant::now(),
            tracker: None,
            extra: Duration::ZERO,
            feedback,
        }
    }

    fn settle(self, limiter: &AimdLimiter) {
        let rtt = self.started.elapsed();
        let tracked = self.tracker.as_ref().map_or(Duration::ZERO, |t| t.finish());
        let local_work = rtt.saturating_sub(self.extra).saturating_sub(tracked);
        let record_rtt = matches!(self.feedback, Feedback::Rtt | Feedback::RttIfEof(true));
        limiter.release(self.class, local_work, record_rtt);
    }
}

/// RAII permit acquired from [`AimdLimiter::try_acquire`] or [`AimdLimiter::try_acquire_class`].
/// Releases the in-flight slot and updates that class's AIMD window on drop using the observed
/// local server work time (wall-clock RTT minus recorded upstream origin I/O waits).
#[derive(Debug)]
pub struct AimdPermit<'a> {
    limiter: &'a AimdLimiter,
    class: WorkloadClass,
    core: Option<PermitCore>,
}

/// `'static` RAII AIMD permit held by a streaming HTTP response body until completion or drop.
pub(crate) struct OwnedAimdPermit {
    engine: Arc<crate::engine::TileEngine>,
    core: Option<PermitCore>,
}

impl OwnedAimdPermit {
    pub(crate) fn engine(&self) -> &crate::engine::TileEngine {
        &self.engine
    }

    pub(crate) fn finish_stream(mut self) {
        if let Some(core) = &mut self.core
            && let Feedback::RttIfEof(reached_eof) = &mut core.feedback
        {
            *reached_eof = true;
        }
    }
}

impl Drop for OwnedAimdPermit {
    fn drop(&mut self) {
        if let Some(core) = self.core.take() {
            core.settle(&self.engine.aimd);
        }
    }
}

impl<'a> AimdPermit<'a> {
    /// Skip RTT-based AIMD feedback on drop (e.g. for `/healthz`, `/metrics`, or `4xx` bad
    /// requests whose sub-millisecond RTT does not reflect rendering capacity).
    pub fn ignore_rtt(&mut self) {
        if let Some(core) = &mut self.core {
            core.feedback = Feedback::None;
        }
    }

    /// Opt this permit into RTT-based AIMD feedback on completion (used with
    /// [`AimdLimiter::try_acquire_class_unsettled`] so cancelled/aborted requests never pollute
    /// AIMD RTT samples on early drop).
    pub fn record_rtt(&mut self) {
        if self.limiter.enabled
            && let Some(core) = &mut self.core
        {
            core.feedback = Feedback::Rtt;
        }
    }

    #[inline]
    pub fn class(&self) -> WorkloadClass {
        self.class
    }

    /// Create and attach the [`UpstreamWaitTracker`] of this request. While the tracker has a wait
    /// open, the request does not count against its class's concurrency limit.
    pub fn track_upstream_waits(&mut self) -> Arc<UpstreamWaitTracker> {
        if let Some(existing) = self.core.as_ref().and_then(|c| c.tracker.as_ref()) {
            return Arc::clone(existing);
        }
        let tracker = Arc::new(if self.limiter.enabled {
            let window: Arc<ClassWindow> = Arc::clone(self.limiter.window(self.class));
            UpstreamWaitTracker::with_observer(window)
        } else {
            UpstreamWaitTracker::new()
        });
        if let Some(core) = &mut self.core {
            core.tracker = Some(Arc::clone(&tracker));
        }
        tracker
    }

    /// Attach a task-local [`UpstreamWaitTracker`] whose accumulated remote I/O wait time is
    /// subtracted from wall-clock RTT when this permit is dropped.
    pub fn set_upstream_wait_tracker(&mut self, tracker: Arc<UpstreamWaitTracker>) {
        let Some(core) = &mut self.core else {
            return;
        };
        if let Some(existing) = &core.tracker {
            if Arc::ptr_eq(existing, &tracker) {
                return;
            }
            core.extra = core.extra.saturating_add(existing.finish());
        }
        core.tracker = Some(tracker);
    }

    /// Record an explicit upstream origin wait duration to exclude from local server work time.
    pub fn record_upstream_wait(&mut self, wait: Duration) {
        if let Some(core) = &mut self.core {
            core.extra = core.extra.saturating_add(wait);
        }
    }

    pub(crate) fn into_owned(mut self, engine: Arc<crate::engine::TileEngine>) -> OwnedAimdPermit {
        let core = self.core.take().map(|mut core| {
            core.feedback = match core.feedback {
                Feedback::Rtt => Feedback::RttIfEof(false),
                Feedback::RttIfEof(eof) => Feedback::RttIfEof(eof),
                Feedback::None => Feedback::None,
            };
            core
        });
        OwnedAimdPermit { engine, core }
    }
}

impl Drop for AimdPermit<'_> {
    fn drop(&mut self) {
        if let Some(core) = self.core.take() {
            core.settle(self.limiter);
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
        let mut lim = Self::new(
            cfg.aimd_enabled,
            default_init,
            min_limit,
            max_limit,
            cfg.aimd_target_ms,
        );
        lim.gpu_calibrated_from_env = has_gpu;
        lim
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
            gpu_calibrated_from_env: false,
            epoch: Instant::now(),
            hard_max_limit: max_limit,
            total_in_flight: AtomicUsize::new(0),
            metadata: Arc::new(metadata),
            tile: Arc::new(tile),
            heavy: Arc::new(heavy),
        }
    }

    /// Transition an AIMD limiter initially sized by [`Self::from_env`] (`has_gpu = true`) down to
    /// CPU-calibrated defaults once GPU initialization resolves to unavailable (#3356).
    /// Custom limiters constructed via [`Self::new`] are left untouched.
    pub fn transition_to_cpu_defaults(&self) {
        if !self.gpu_calibrated_from_env {
            return;
        }
        let cfg = crate::config::Config::global();
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let (cpu_init, default_cpu_min) = Self::default_limits(false, cores);
        let min_limit = cfg.aimd_min_limit.unwrap_or(default_cpu_min).max(1);
        self.tile.set_profile(cpu_init, min_limit);
        self.metadata.set_profile(cpu_init, min_limit);
        let heavy_min = (min_limit / 2).max(1);
        let heavy_init = (cpu_init / 2).max(heavy_min);
        self.heavy.set_profile(heavy_init, heavy_min);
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

    /// Attempt to admit a request in a specific [`WorkloadClass`] lane with RTT feedback
    /// **disabled by default** until the caller explicitly settles the request via
    /// [`AimdPermit::record_rtt`]. Dropping an unsettled permit (e.g. client disconnect or task
    /// cancellation) releases its concurrency slot cleanly without recording an aborted duration
    /// as a valid RTT sample.
    #[inline]
    pub fn try_acquire_class_unsettled(&self, class: WorkloadClass) -> Option<AimdPermit<'_>> {
        let mut permit = self.try_acquire_class(class)?;
        permit.ignore_rtt();
        Some(permit)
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
                core: Some(PermitCore::new(class, Feedback::None)),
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
            core: Some(PermitCore::new(class, Feedback::Rtt)),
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
    #[deprecated(note = "use `record_overload`, which backs off every class")]
    pub fn record_overload_class(&self, class: WorkloadClass) {
        if self.enabled {
            self.window(class).decrease_limit(self.epoch);
        }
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

    #[cfg(test)]
    pub(crate) fn rtt_sample_count(&self, class: WorkloadClass) -> u32 {
        (self.window(class).stats_window.load(Ordering::Acquire) >> 32) as u32
    }

    /// Lock-free snapshot of AIMD local-work feedback histogram and target latency (µs) for `class`.
    pub(crate) fn latency_snapshot_class(
        &self,
        class: WorkloadClass,
    ) -> (HistogramSnapshot<20>, u64) {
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
mod tests;
