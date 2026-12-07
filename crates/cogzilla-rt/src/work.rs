//! Process-wide transient working-memory budgeting.
//!
//! Kept `std`-only with zero dependencies so every crate in the workspace (`cogzilla-io`,
//! `cogzilla-kernel`, `cogzilla-zonal`, `cogzilla-zarr`, `cogzilla-parquet`, `cogzilla-tiler`,
//! `cogzilla-api`, `cogzilla-wasm`, `cogzilla-py`) can share one vocabulary for bounding transient
//! allocations without depending on an async runtime.
//!
//! - [`WorkingMemoryBudget`] tracks live transient bytes with a lock-free atomic CAS loop and
//!   fail-fast admission (`try_acquire`), returning typed [`WorkError::TooLarge`] (exceeds the
//!   entire budget) or [`WorkError::Busy`] (transient headroom exhausted).
//! - [`WorkingMemoryLease`] is a movable, non-cloneable RAII handle supporting in-place growth
//!   ([`WorkingMemoryLease::try_grow_to`]), shrinking ([`WorkingMemoryLease::shrink_to`]),
//!   zero-atomic credit transfer ([`WorkingMemoryLease::split_off`]), and automatic release on
//!   `Drop`.

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

/// Request owner. The shared flag is allocated only when work asks for a probe.
#[derive(Debug, Default)]
pub struct CancelTrigger(std::sync::OnceLock<Arc<AtomicBool>>);

impl CancelTrigger {
    /// Obtain a read-only handle for a worker.
    pub fn probe(&self) -> CancelProbe {
        CancelProbe(Some(self.0.get_or_init(Default::default).clone()))
    }

    /// End a successfully completed request without signalling its workers.
    pub fn disarm(mut self) {
        self.0.take();
    }
}

impl Drop for CancelTrigger {
    fn drop(&mut self) {
        if let Some(flag) = self.0.get() {
            flag.store(true, Ordering::Release);
        }
    }
}

/// Read-only cancellation checkpoint. The default probe is inert.
#[derive(Clone, Debug, Default)]
pub struct CancelProbe(Option<Arc<AtomicBool>>);

impl CancelProbe {
    /// Return the typed cancellation error if the owner has dropped its armed trigger.
    pub fn check(&self) -> Result<(), WorkError> {
        if self.0.as_ref().is_some_and(|flag| flag.load(Ordering::Acquire)) {
            Err(WorkError::Cancelled)
        } else {
            Ok(())
        }
    }
}

/// Failure during working-memory admission or cooperative execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkError {
    /// The request owning this work ended early.
    Cancelled,
    /// A single operation's estimated working-memory demand exceeds the entire configured budget.
    TooLarge {
        /// Bytes requested by the operation.
        needed: u64,
        /// Total configured working-memory budget in bytes.
        limit: u64,
    },
    /// The operation fits within the total budget in isolation, but insufficient headroom is free.
    Busy {
        /// Bytes requested by the operation.
        needed: u64,
        /// Bytes currently free in the budget at the moment of rejection.
        available: u64,
        /// Total configured working-memory budget in bytes.
        limit: u64,
    },
}

impl fmt::Display for WorkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled => f.write_str("work cancelled"),
            Self::TooLarge { needed, limit } => write!(
                f,
                "working-memory demand ({needed} bytes) exceeds configured limit ({limit} bytes)"
            ),
            Self::Busy {
                needed,
                available,
                limit,
            } => write!(
                f,
                "working-memory budget busy: need {needed} bytes, {available} of {limit} bytes available"
            ),
        }
    }
}

impl std::error::Error for WorkError {}

/// Point-in-time metrics snapshot for a [`WorkingMemoryBudget`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WorkingMemorySnapshot {
    /// Total configured budget in bytes (`u64::MAX` when unlimited).
    pub limit_bytes: u64,
    /// Bytes currently leased by live transient allocations.
    pub live_bytes: u64,
    /// High-water mark of `live_bytes` observed since budget creation.
    pub peak_bytes: u64,
    /// Cumulative number of [`WorkError::Busy`] rejections.
    pub rejected_busy: u64,
    /// Cumulative number of [`WorkError::TooLarge`] rejections.
    pub rejected_too_large: u64,
    /// Completed busy bursts: windows from a first [`WorkError::Busy`] rejection until released
    /// headroom fits the rejected request.
    pub busy_bursts: u64,
    /// Cumulative duration of completed busy bursts in nanoseconds.
    pub busy_burst_total_ns: u64,
    /// Longest completed busy burst in nanoseconds.
    pub busy_burst_max_ns: u64,
    /// Whether a busy burst is open right now (rejected and headroom not yet restored).
    pub busy_active: bool,
}

/// Reservation call-site label for per-site working-memory denial telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum WorkingMemorySite {
    Unspecified = 0,
    BboxRender = 1,
    MultiAssetPlanes = 2,
    MixedGridBbox = 3,
    Pansharpen = 4,
    StatisticsPolygonPlanes = 5,
    StatisticsCoverage = 6,
    StatisticsChunkyBlocks = 7,
    StatisticsPlanarBlocks = 8,
    NativeZonal = 9,
}

impl WorkingMemorySite {
    pub const ALL: [Self; 10] = [
        Self::Unspecified,
        Self::BboxRender,
        Self::MultiAssetPlanes,
        Self::MixedGridBbox,
        Self::Pansharpen,
        Self::StatisticsPolygonPlanes,
        Self::StatisticsCoverage,
        Self::StatisticsChunkyBlocks,
        Self::StatisticsPlanarBlocks,
        Self::NativeZonal,
    ];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unspecified => "unspecified",
            Self::BboxRender => "bbox_render",
            Self::MultiAssetPlanes => "multi_asset_planes",
            Self::MixedGridBbox => "mixed_grid_bbox",
            Self::Pansharpen => "pansharpen",
            Self::StatisticsPolygonPlanes => "statistics_polygon_planes",
            Self::StatisticsCoverage => "statistics_coverage",
            Self::StatisticsChunkyBlocks => "statistics_chunky_blocks",
            Self::StatisticsPlanarBlocks => "statistics_planar_blocks",
            Self::NativeZonal => "native_zonal",
        }
    }
}

#[derive(Debug)]
struct SiteDenials {
    busy: AtomicU64,
    too_large: AtomicU64,
}

impl SiteDenials {
    fn new() -> Self {
        Self {
            busy: AtomicU64::new(0),
            too_large: AtomicU64::new(0),
        }
    }
}

/// Point-in-time denial counts for one [`WorkingMemorySite`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WorkingMemorySiteDenialSnapshot {
    pub busy: u64,
    pub too_large: u64,
}

/// Point-in-time per-site denial breakdown for [`WorkingMemoryBudget`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WorkingMemoryDenialSnapshot {
    pub sites: [WorkingMemorySiteDenialSnapshot; 10],
}

type ReclaimerFn = Arc<dyn Fn() -> usize + Send + Sync>;

struct Reclaimers(std::sync::Mutex<Vec<ReclaimerFn>>);

impl Reclaimers {
    fn new() -> Self {
        Self(std::sync::Mutex::new(Vec::new()))
    }
}

impl std::fmt::Debug for Reclaimers {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let count = self.0.lock().map(|v| v.len()).unwrap_or(0);
        f.debug_struct("Reclaimers").field("count", &count).finish()
    }
}

/// Shared, lock-free transient working-memory budget.
///
/// Construct one budget per host process / engine pool and share the same `Arc<WorkingMemoryBudget>`
/// across `CogStore`, `TilerContext`, and HTTP/Lambda/Python/WASM execution layers so all
/// transient slabs, stitched planes, and large response buffers draw from one allowance.
#[derive(Debug)]
pub struct WorkingMemoryBudget {
    limit_bytes: u64,
    live_bytes: AtomicU64,
    peak_bytes: AtomicU64,
    rejected_busy: AtomicU64,
    rejected_too_large: AtomicU64,
    /// Origin for `busy_since_ns`; only read on a `Busy` rejection or a release in a burst.
    #[cfg(not(target_arch = "wasm32"))]
    epoch: Instant,
    /// Nanos since `epoch` plus one at the first `Busy` rejection of the open burst; 0 when idle.
    busy_since_ns: AtomicU64,
    /// Bytes the rejected reservation that opened the burst needed; the burst closes once
    /// `live + needed <= limit` (0 means any release closes it).
    busy_needed_bytes: AtomicU64,
    busy_bursts: AtomicU64,
    busy_burst_total_ns: AtomicU64,
    busy_burst_max_ns: AtomicU64,
    site_denials: [SiteDenials; 10],
    reclaimers: Reclaimers,
}

impl WorkingMemoryBudget {
    /// Create a budget enforcing a hard ceiling of `limit_bytes`.
    pub fn new(limit_bytes: u64) -> Self {
        Self {
            limit_bytes,
            live_bytes: AtomicU64::new(0),
            peak_bytes: AtomicU64::new(0),
            rejected_busy: AtomicU64::new(0),
            rejected_too_large: AtomicU64::new(0),
            #[cfg(not(target_arch = "wasm32"))]
            epoch: Instant::now(),
            busy_since_ns: AtomicU64::new(0),
            busy_needed_bytes: AtomicU64::new(0),
            busy_bursts: AtomicU64::new(0),
            busy_burst_total_ns: AtomicU64::new(0),
            busy_burst_max_ns: AtomicU64::new(0),
            site_denials: std::array::from_fn(|_| SiteDenials::new()),
            reclaimers: Reclaimers::new(),
        }
    }

    /// Register a best-effort reclaimer invoked before rejecting a required reservation with
    /// [`WorkError::Busy`] (e.g. to drop idle pooled buffers holding optional leases on this
    /// budget). Deduplicated by `Arc::ptr_eq`; never called on the fast path or from
    /// [`Self::try_acquire_optional`].
    pub fn register_reclaimer(&self, reclaimer: Arc<dyn Fn() -> usize + Send + Sync>) {
        if let Ok(mut list) = self.reclaimers.0.lock()
            && !list.iter().any(|existing| Arc::ptr_eq(existing, &reclaimer))
        {
            list.push(reclaimer);
        }
    }

    fn run_reclaimers(&self) -> usize {
        let snapshot = match self.reclaimers.0.lock() {
            Ok(list) if !list.is_empty() => list.clone(),
            _ => return 0,
        };
        let mut freed = 0usize;
        for cb in snapshot {
            freed = freed.saturating_add(cb());
        }
        freed
    }

    /// Create an unbounded budget (`limit_bytes == u64::MAX`) for standalone library callers or
    /// tests that do not configure a host memory ceiling.
    pub fn unlimited() -> Self {
        Self::new(u64::MAX)
    }

    /// Total configured budget in bytes.
    #[inline]
    pub fn limit_bytes(&self) -> u64 {
        self.limit_bytes
    }

    /// Whether this budget is unbounded (`u64::MAX`).
    #[inline]
    pub fn is_unlimited(&self) -> bool {
        self.limit_bytes == u64::MAX
    }

    /// Bytes currently held by live [`WorkingMemoryLease`]s.
    #[inline]
    pub fn live_bytes(&self) -> u64 {
        self.live_bytes.load(Ordering::Relaxed)
    }

    /// Peak concurrent `live_bytes` observed since creation.
    #[inline]
    pub fn peak_bytes(&self) -> u64 {
        self.peak_bytes.load(Ordering::Relaxed)
    }

    /// Approximate free bytes currently available (`limit_bytes.saturating_sub(live_bytes)`).
    #[inline]
    pub fn available_bytes(&self) -> u64 {
        self.limit_bytes.saturating_sub(self.live_bytes())
    }

    /// Capture a point-in-time metrics snapshot for `/metrics` and `/stats`.
    pub fn snapshot(&self) -> WorkingMemorySnapshot {
        let live_bytes = self.live_bytes.load(Ordering::Relaxed);
        let peak_bytes = self.peak_bytes.load(Ordering::Relaxed).max(live_bytes);
        WorkingMemorySnapshot {
            limit_bytes: self.limit_bytes,
            live_bytes,
            peak_bytes,
            rejected_busy: self.rejected_busy.load(Ordering::Relaxed),
            rejected_too_large: self.rejected_too_large.load(Ordering::Relaxed),
            busy_bursts: self.busy_bursts.load(Ordering::Relaxed),
            busy_burst_total_ns: self.busy_burst_total_ns.load(Ordering::Relaxed),
            busy_burst_max_ns: self.busy_burst_max_ns.load(Ordering::Relaxed),
            busy_active: self.busy_since_ns.load(Ordering::Relaxed) != 0,
        }
    }

    /// Capture a lock-free per-site denial breakdown for `/metrics`.
    pub fn denial_snapshot(&self) -> WorkingMemoryDenialSnapshot {
        WorkingMemoryDenialSnapshot {
            sites: std::array::from_fn(|i| WorkingMemorySiteDenialSnapshot {
                busy: self.site_denials[i].busy.load(Ordering::Relaxed),
                too_large: self.site_denials[i].too_large.load(Ordering::Relaxed),
            }),
        }
    }

    /// Best-effort reservation for optional optimizations (e.g. response compression) that can
    /// fall back gracefully without incrementing HTTP rejection counters (#1755).
    pub fn try_acquire_optional(self: &Arc<Self>, bytes: u64) -> Option<WorkingMemoryLease> {
        if bytes != 0 {
            self.reserve_once(bytes).ok()?;
        }
        Some(WorkingMemoryLease {
            budget: Some(Arc::clone(self)),
            bytes,
        })
    }

    /// Fail-fast reservation of `bytes` from this budget.
    ///
    /// - `bytes == 0` returns a zero-byte lease attached to this budget without touching atomics.
    /// - `bytes > limit_bytes` increments `rejected_too_large` and returns [`WorkError::TooLarge`].
    /// - Insufficient free headroom increments `rejected_busy` and returns [`WorkError::Busy`].
    pub fn try_acquire(self: &Arc<Self>, bytes: u64) -> Result<WorkingMemoryLease, WorkError> {
        self.try_acquire_at(WorkingMemorySite::Unspecified, bytes)
    }

    /// Fail-fast reservation of `bytes` attributed to `site` for per-site denial telemetry.
    pub fn try_acquire_at(
        self: &Arc<Self>,
        site: WorkingMemorySite,
        bytes: u64,
    ) -> Result<WorkingMemoryLease, WorkError> {
        if bytes == 0 {
            return Ok(WorkingMemoryLease {
                budget: Some(Arc::clone(self)),
                bytes: 0,
            });
        }
        self.try_reserve_delta(site, bytes, bytes)?;
        Ok(WorkingMemoryLease {
            budget: Some(Arc::clone(self)),
            bytes,
        })
    }

    /// Record a [`WorkError::TooLarge`] rejection (e.g. when a checked byte calculation overflows
    /// `u64`) so `rejected_too_large` stays accurate even without calling `try_acquire` (#1759).
    #[inline]
    pub fn reject_too_large(&self, needed: u64) -> WorkError {
        self.reject_too_large_at(WorkingMemorySite::Unspecified, needed)
    }

    /// Record a [`WorkError::TooLarge`] rejection attributed to `site`.
    #[inline]
    pub fn reject_too_large_at(&self, site: WorkingMemorySite, needed: u64) -> WorkError {
        self.rejected_too_large.fetch_add(1, Ordering::Relaxed);
        self.site_denials[site.index()]
            .too_large
            .fetch_add(1, Ordering::Relaxed);
        WorkError::TooLarge {
            needed,
            limit: self.limit_bytes,
        }
    }

    fn try_reserve_delta(
        &self,
        site: WorkingMemorySite,
        delta: u64,
        total_needed: u64,
    ) -> Result<(), WorkError> {
        if total_needed > self.limit_bytes {
            return Err(self.reject_too_large_at(site, total_needed));
        }
        if self.reserve_once(delta).is_ok() {
            self.close_burst_if_open();
            return Ok(());
        }
        self.run_reclaimers();
        // Retry even if another caller drained the reclaimers first.
        match self.reserve_once(delta) {
            Ok(()) => {
                self.close_burst_if_open();
                Ok(())
            }
            Err(live) => {
                self.rejected_busy.fetch_add(1, Ordering::Relaxed);
                self.site_denials[site.index()]
                    .busy
                    .fetch_add(1, Ordering::Relaxed);
                self.open_busy_burst(delta);
                Err(WorkError::Busy {
                    needed: total_needed,
                    available: self.limit_bytes.saturating_sub(live),
                    limit: self.limit_bytes,
                })
            }
        }
    }

    /// A required reservation succeeded: any open burst is over. One load on the hot path.
    #[inline]
    fn close_burst_if_open(&self) {
        if self.busy_since_ns.load(Ordering::SeqCst) != 0 {
            self.close_busy_burst();
        }
    }

    #[inline]
    fn elapsed_ns_plus_one(&self) -> u64 {
        #[cfg(not(target_arch = "wasm32"))]
        {
            (self.epoch.elapsed().as_nanos().min(u64::MAX as u128 - 1) as u64) + 1
        }
        #[cfg(target_arch = "wasm32")]
        {
            1
        }
    }

    /// Open a busy burst on the first rejection; later rejections in the same burst are a load.
    #[cold]
    fn open_busy_burst(&self, delta: u64) {
        if self.busy_since_ns.load(Ordering::Relaxed) == 0 {
            let now = self.elapsed_ns_plus_one();
            // Publish `needed` before the burst becomes visible to `release`.
            self.busy_needed_bytes.store(delta, Ordering::SeqCst);
            if self
                .busy_since_ns
                .compare_exchange(0, now, Ordering::SeqCst, Ordering::Relaxed)
                .is_ok()
                && self
                    .live_bytes
                    .load(Ordering::SeqCst)
                    .saturating_add(delta)
                    <= self.limit_bytes
            {
                // Headroom was restored between the failed reserve and storing `now`; close
                // immediately so `busy_active` cannot stay stuck at 1 while idle.
                self.close_busy_burst();
            }
        }
    }

    /// Close the open busy burst (if any) now that a release freed headroom.
    #[cold]
    fn close_busy_burst(&self) {
        // Sample `now` before clearing the marker so a deschedule after clearing cannot
        // inflate duration or overlap with a subsequent burst, and a stale release cannot
        // close a newer burst opened strictly after `now`.
        let now = self.elapsed_ns_plus_one();
        let since = self.busy_since_ns.load(Ordering::Acquire);
        if since == 0 || since > now {
            return;
        }
        if self
            .busy_since_ns
            .compare_exchange(since, 0, Ordering::AcqRel, Ordering::Relaxed)
            .is_err()
        {
            return;
        }
        let dur = now.saturating_sub(since);
        self.busy_bursts.fetch_add(1, Ordering::Relaxed);
        self.busy_burst_total_ns.fetch_add(dur, Ordering::Relaxed);
        self.busy_burst_max_ns.fetch_max(dur, Ordering::Relaxed);
    }

    fn reserve_once(&self, delta: u64) -> Result<(), u64> {
        let mut cur = self.live_bytes.load(Ordering::Acquire);
        loop {
            let next = match cur.checked_add(delta) {
                Some(n) if n <= self.limit_bytes => n,
                _ => return Err(cur),
            };
            match self.live_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    self.peak_bytes.fetch_max(next, Ordering::Relaxed);
                    return Ok(());
                }
                Err(observed) => cur = observed,
            }
        }
    }

    #[inline]
    fn release(&self, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let prev = self.live_bytes.fetch_sub(bytes, Ordering::SeqCst);
        debug_assert!(
            prev >= bytes,
            "WorkingMemoryBudget underflow: prev={prev}, release={bytes}"
        );
        // Hot path cost: one load; the cold close runs only while a burst is open, and only
        // once the release restored enough headroom for the reservation that was rejected.
        if self.busy_since_ns.load(Ordering::SeqCst) != 0 {
            let needed = self.busy_needed_bytes.load(Ordering::SeqCst);
            if (prev - bytes.min(prev)).saturating_add(needed) <= self.limit_bytes {
                self.close_busy_burst();
            }
        }
    }
}

/// Movable, non-cloneable RAII lease over bytes reserved from a [`WorkingMemoryBudget`].
///
/// Dropping a lease automatically returns its remaining bytes to the parent budget.
#[derive(Debug)]
pub struct WorkingMemoryLease {
    budget: Option<Arc<WorkingMemoryBudget>>,
    bytes: u64,
}

impl WorkingMemoryLease {
    /// Inert zero-byte lease with no backing budget (for standalone/untracked callers).
    #[inline]
    pub const fn inert() -> Self {
        Self {
            budget: None,
            bytes: 0,
        }
    }

    /// Number of bytes currently held by this lease.
    #[inline]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Grow this lease to `target_bytes` by reserving only the delta (`target_bytes - self.bytes`).
    ///
    /// If `target_bytes <= self.bytes`, this is a no-op. On failure, the existing lease remains
    /// intact with its original byte count.
    pub fn try_grow_to(&mut self, target_bytes: u64) -> Result<(), WorkError> {
        if target_bytes <= self.bytes {
            return Ok(());
        }
        let delta = target_bytes - self.bytes;
        if let Some(budget) = &self.budget {
            budget.try_reserve_delta(WorkingMemorySite::Unspecified, delta, target_bytes)?;
        }
        self.bytes = target_bytes;
        Ok(())
    }

    /// Shrink this lease to `target_bytes`, immediately returning freed capacity to the budget.
    ///
    /// Call only *after* dropping or shrinking the corresponding backing allocation.
    pub fn shrink_to(&mut self, target_bytes: u64) {
        if target_bytes >= self.bytes {
            return;
        }
        let released = self.bytes - target_bytes;
        self.bytes = target_bytes;
        if let Some(budget) = &self.budget {
            budget.release(released);
        }
    }

    /// Transfer up to `bytes` of already-reserved credit into a new child lease without touching
    /// global budget atomics.
    pub fn split_off(&mut self, bytes: u64) -> Self {
        let taken = bytes.min(self.bytes);
        self.bytes -= taken;
        Self {
            budget: self.budget.as_ref().map(Arc::clone),
            bytes: taken,
        }
    }

    /// Explicitly release all bytes held by this lease (equivalent to `drop(self)`).
    #[inline]
    pub fn release(self) {
        drop(self);
    }
}

impl Drop for WorkingMemoryLease {
    fn drop(&mut self) {
        if self.bytes > 0
            && let Some(budget) = &self.budget
        {
            budget.release(self.bytes);
            self.bytes = 0;
        }
    }
}

/// Multiply a list of `usize` dimension/element factors in `u64` with overflow protection.
#[inline]
pub fn checked_working_bytes(factors: &[usize]) -> Option<u64> {
    let mut acc: u64 = 1;
    for &f in factors {
        acc = acc.checked_mul(f as u64)?;
    }
    Some(acc)
}

#[cfg(test)]
mod tests;
