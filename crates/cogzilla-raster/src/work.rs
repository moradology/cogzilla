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
use std::sync::atomic::{AtomicU64, Ordering};

/// Typed failure returned by [`WorkingMemoryBudget`] admission.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkError {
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
        if bytes == 0 {
            return Some(WorkingMemoryLease {
                budget: Some(Arc::clone(self)),
                bytes: 0,
            });
        }
        if bytes > self.limit_bytes {
            return None;
        }
        let mut cur = self.live_bytes.load(Ordering::Relaxed);
        loop {
            let next = cur.checked_add(bytes)?;
            if next > self.limit_bytes {
                return None;
            }
            match self.live_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    self.peak_bytes.fetch_max(next, Ordering::Relaxed);
                    return Some(WorkingMemoryLease {
                        budget: Some(Arc::clone(self)),
                        bytes,
                    });
                }
                Err(observed) => cur = observed,
            }
        }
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
        let mut reclaimed = false;
        let mut cur = self.live_bytes.load(Ordering::Relaxed);
        loop {
            let next = match cur.checked_add(delta) {
                Some(n) if n <= self.limit_bytes => n,
                _ => {
                    if !reclaimed {
                        reclaimed = true;
                        let _ = self.run_reclaimers();
                        // Always reload `live_bytes` after reclamation even if our own call
                        // freed 0 bytes: a concurrent caller may have already drained the pool.
                        cur = self.live_bytes.load(Ordering::Acquire);
                        continue;
                    }
                    self.rejected_busy.fetch_add(1, Ordering::Relaxed);
                    self.site_denials[site.index()]
                        .busy
                        .fetch_add(1, Ordering::Relaxed);
                    return Err(WorkError::Busy {
                        needed: total_needed,
                        available: self.limit_bytes.saturating_sub(cur),
                        limit: self.limit_bytes,
                    });
                }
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
        let prev = self.live_bytes.fetch_sub(bytes, Ordering::AcqRel);
        debug_assert!(
            prev >= bytes,
            "WorkingMemoryBudget underflow: prev={prev}, release={bytes}"
        );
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
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn budget_acquire_grow_shrink_split_and_drop_invariants() {
        let budget = Arc::new(WorkingMemoryBudget::new(1000));
        assert_eq!(budget.limit_bytes(), 1000);
        assert_eq!(budget.live_bytes(), 0);
        assert_eq!(budget.available_bytes(), 1000);

        // Zero-byte lease does not touch live_bytes, but can still grow against the budget.
        let mut lease = budget.try_acquire(0).unwrap();
        assert_eq!(lease.bytes(), 0);
        assert_eq!(budget.live_bytes(), 0);

        lease.try_grow_to(400).unwrap();
        assert_eq!(lease.bytes(), 400);
        assert_eq!(budget.live_bytes(), 400);
        assert_eq!(budget.peak_bytes(), 400);

        // Growing beyond total limit returns TooLarge and preserves existing 400 B lease.
        let err = lease.try_grow_to(1001).unwrap_err();
        assert_eq!(
            err,
            WorkError::TooLarge {
                needed: 1001,
                limit: 1000
            }
        );
        assert_eq!(lease.bytes(), 400);
        assert_eq!(budget.live_bytes(), 400);

        // Second lease consumes remaining 600 B.
        let lease2 = budget.try_acquire(600).unwrap();
        assert_eq!(budget.live_bytes(), 1000);
        assert_eq!(budget.peak_bytes(), 1000);

        // Further reservation returns Busy with available == 0.
        let busy = budget.try_acquire(1).unwrap_err();
        assert_eq!(
            busy,
            WorkError::Busy {
                needed: 1,
                available: 0,
                limit: 1000
            }
        );

        // Split off transfers credit without changing live_bytes.
        let child = lease.split_off(150);
        assert_eq!(lease.bytes(), 250);
        assert_eq!(child.bytes(), 150);
        assert_eq!(budget.live_bytes(), 1000);

        // Shrink returns freed bytes immediately.
        lease.shrink_to(100);
        assert_eq!(lease.bytes(), 100);
        assert_eq!(budget.live_bytes(), 850);

        drop(child);
        assert_eq!(budget.live_bytes(), 700);
        drop(lease);
        assert_eq!(budget.live_bytes(), 600);
        drop(lease2);
        assert_eq!(budget.live_bytes(), 0);

        let snap = budget.snapshot();
        assert_eq!(snap.limit_bytes, 1000);
        assert_eq!(snap.live_bytes, 0);
        assert_eq!(snap.peak_bytes, 1000);
        assert_eq!(snap.rejected_busy, 1);
        assert_eq!(snap.rejected_too_large, 1);
    }

    #[test]
    fn budget_concurrent_reservations_never_exceed_limit_or_leak() {
        let budget = Arc::new(WorkingMemoryBudget::new(1024));
        let mut handles = Vec::new();
        for _ in 0..8 {
            let b = Arc::clone(&budget);
            handles.push(thread::spawn(move || {
                for _ in 0..2000 {
                    if let Ok(mut lease) = b.try_acquire(128) {
                        assert!(b.live_bytes() <= 1024);
                        let _ = lease.try_grow_to(256);
                        assert!(b.live_bytes() <= 1024);
                        let part = lease.split_off(64);
                        lease.shrink_to(32);
                        drop(part);
                    }
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(budget.live_bytes(), 0);
        assert!(budget.peak_bytes() <= 1024);
    }

    #[test]
    fn reject_too_large_bumps_counter() {
        let budget = WorkingMemoryBudget::new(1024);
        assert_eq!(budget.snapshot().rejected_too_large, 0);
        let err = budget.reject_too_large(u64::MAX);
        assert_eq!(
            err,
            WorkError::TooLarge {
                needed: u64::MAX,
                limit: 1024,
            }
        );
        assert_eq!(budget.snapshot().rejected_too_large, 1);
    }

    #[test]
    fn checked_working_bytes_handles_normal_and_overflow() {
        assert_eq!(checked_working_bytes(&[4096, 4096, 4]), Some(67_108_864));
        assert_eq!(checked_working_bytes(&[usize::MAX, 2]), None);
    }

    #[test]
    fn per_site_denials_track_busy_too_large_growth_and_match_aggregates() {
        let budget = Arc::new(WorkingMemoryBudget::new(1024));

        // Zero-byte and successful reservations must not increment denials.
        let _z = budget.try_acquire_at(WorkingMemorySite::BboxRender, 0).unwrap();
        let mut lease = budget
            .try_acquire_at(WorkingMemorySite::BboxRender, 700)
            .unwrap();
        assert_eq!(budget.denial_snapshot(), WorkingMemoryDenialSnapshot::default());

        // Busy denial on tagged site.
        assert!(matches!(
            budget.try_acquire_at(WorkingMemorySite::NativeZonal, 500),
            Err(WorkError::Busy { .. })
        ));
        // TooLarge denial on tagged site (direct + overflow helper).
        assert!(matches!(
            budget.try_acquire_at(WorkingMemorySite::Pansharpen, 2048),
            Err(WorkError::TooLarge { .. })
        ));
        let _ = budget.reject_too_large_at(WorkingMemorySite::MixedGridBbox, u64::MAX);
        // Failed lease growth uses Unspecified.
        assert!(matches!(lease.try_grow_to(2048), Err(WorkError::TooLarge { .. })));

        let snap = budget.snapshot();
        let denials = budget.denial_snapshot();
        assert_eq!(denials.sites[WorkingMemorySite::NativeZonal.index()].busy, 1);
        assert_eq!(denials.sites[WorkingMemorySite::Pansharpen.index()].too_large, 1);
        assert_eq!(denials.sites[WorkingMemorySite::MixedGridBbox.index()].too_large, 1);
        assert_eq!(denials.sites[WorkingMemorySite::Unspecified.index()].too_large, 1);

        let sum_busy: u64 = denials.sites.iter().map(|s| s.busy).sum();
        let sum_too_large: u64 = denials.sites.iter().map(|s| s.too_large).sum();
        assert_eq!(sum_busy, snap.rejected_busy);
        assert_eq!(sum_too_large, snap.rejected_too_large);
        drop(lease);
        assert_eq!(budget.live_bytes(), 0);
    }

    #[test]
    fn reclaimer_evicts_idle_leases_before_returning_busy() {
        let budget = Arc::new(WorkingMemoryBudget::new(1024));
        let idle = Arc::new(std::sync::Mutex::new(vec![
            budget.try_acquire_optional(192).unwrap(),
            budget.try_acquire_optional(192).unwrap(),
        ]));
        let idle_for_cb = Arc::clone(&idle);
        let reclaimer: Arc<dyn Fn() -> usize + Send + Sync> = Arc::new(move || {
            let mut g = idle_for_cb.lock().unwrap();
            let freed: usize = g.iter().map(|l| l.bytes() as usize).sum();
            g.clear();
            freed
        });
        budget.register_reclaimer(Arc::clone(&reclaimer));
        // Duplicate registration must be a no-op.
        budget.register_reclaimer(reclaimer);

        // 768 + 384 > 1024, so NativeZonal must trigger the reclaimer and succeed with 0 busy denials.
        let zonal = budget
            .try_acquire_at(WorkingMemorySite::NativeZonal, 768)
            .expect("reclaimer should free idle optional leases before Busy");
        assert_eq!(budget.snapshot().rejected_busy, 0);
        assert_eq!(budget.live_bytes(), 768);
        assert!(idle.lock().unwrap().is_empty());
        drop(zonal);
        assert_eq!(budget.live_bytes(), 0);
    }
}
