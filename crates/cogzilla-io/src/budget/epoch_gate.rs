//! Shared clear-epoch publication-race gate for singleflighting caches.
//!
//! A cache that singleflights misses must not let a miss that started before `clear()` publish
//! its (now stale) result afterwards. [`EpochGate`] bundles the three pieces every such cache
//! needs, so the invariants live in one place:
//!
//! * `epoch`: bumped by every [`clear_with`](EpochGate::clear_with);
//! * `publish_lock`: miss-path publication / enrolment take the **read** side, `clear` takes the
//!   **write** side, so a publish either completes before the clear (and is wiped by it) or
//!   observes the bumped epoch and is dropped. The warm hit path never touches it;
//! * `inflight`: the per-key singleflight registry, detached by `clear`.
//!
//! The map itself stays with the owning cache (its type and eviction differ), and is only ever
//! mutated inside the closures passed to the `publish_*` / `clear_with` methods.
//!
//! Lock order: `publish_lock (read/write) -> stripe mutex -> map shard`. Closures must be
//! synchronous, must never re-enter the gate, and nothing may `.await` under `publish_lock`.
//! [`EpochGate::epoch`] is a lock-free load and never takes `publish_lock`.

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, PoisonError, RwLock, Weak};

use super::{FlightLockGuard, FlightLockRegistry};

/// Singleflight guard stamped with the epoch observed at enrolment.
pub struct EpochFlight<'a, K: Eq + Hash + Clone> {
    epoch: u64,
    _guard: FlightLockGuard<'a, K>,
}

impl<K: Eq + Hash + Clone> std::fmt::Debug for EpochFlight<'_, K> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EpochFlight")
            .field("epoch", &self.epoch)
            .finish_non_exhaustive()
    }
}

impl<K: Eq + Hash + Clone> EpochFlight<'_, K> {
    #[inline(always)]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }
}

pub struct EpochGate<K: Eq + Hash + Clone> {
    inflight: FlightLockRegistry<K>,
    epoch: AtomicU64,
    publish_lock: RwLock<()>,
}

impl<K: Eq + Hash + Clone> std::fmt::Debug for EpochGate<K> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EpochGate")
            .field("epoch", &self.epoch())
            .field("inflight", &self.inflight.len())
            .finish_non_exhaustive()
    }
}

impl<K: Eq + Hash + Clone> Default for EpochGate<K> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Eq + Hash + Clone> EpochGate<K> {
    pub fn new() -> Self {
        Self {
            inflight: FlightLockRegistry::new(),
            epoch: AtomicU64::new(0),
            publish_lock: RwLock::new(()),
        }
    }

    /// Current epoch (lock-free; never takes `publish_lock`).
    #[inline(always)]
    pub fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    #[inline(always)]
    pub fn inflight_len(&self) -> usize {
        self.inflight.len()
    }

    /// Enrols `key` in the singleflight registry, atomically with reading the epoch (no `clear`
    /// can interleave between the two).
    fn enroll(&self, key: K) -> (u64, FlightLockGuard<'_, K>) {
        let _g = self
            .publish_lock
            .read()
            .unwrap_or_else(PoisonError::into_inner);
        let epoch = self.epoch();
        (epoch, self.inflight.enroll(key))
    }

    /// Enrols and acquires the singleflight lock for `key`, retrying if a `clear` raced it. The
    /// returned flight's [`epoch`](EpochFlight::epoch) is the epoch the caller must publish
    /// under; callers re-check their map after this returns.
    pub async fn lock_flight(&self, key: &K) -> EpochFlight<'_, K> {
        loop {
            let (epoch, mut guard) = self.enroll(key.clone());
            guard.acquire().await;
            if self.epoch() == epoch {
                return EpochFlight {
                    epoch,
                    _guard: guard,
                };
            }
        }
    }

    /// Detach selected flights. The caller fences their publications separately.
    pub(super) fn detach_matching(&self, matches: impl Fn(&K) -> bool) {
        self.inflight.map.retain(|key, _| !matches(key));
    }

    /// Runs `publish` under the shared publish lock iff the epoch still equals `expected`.
    pub fn publish_if<R>(&self, expected: u64, publish: impl FnOnce() -> R) -> Option<R> {
        let _g = self
            .publish_lock
            .read()
            .unwrap_or_else(PoisonError::into_inner);
        (self.epoch() == expected).then(publish)
    }

    /// Like [`publish_if`](Self::publish_if) but excludes concurrent publishers too (write
    /// side), for check-then-insert sequences that must be atomic.
    pub fn publish_exclusive_if<R>(&self, expected: u64, publish: impl FnOnce() -> R) -> Option<R> {
        let _g = self
            .publish_lock
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        (self.epoch() == expected).then(publish)
    }

    /// Bumps the epoch, runs `wipe` (which must empty the owner's maps), and detaches all
    /// in-flight locks, all under the exclusive publish lock.
    pub fn clear_with(&self, wipe: impl FnOnce()) {
        let _g = self
            .publish_lock
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        self.epoch.fetch_add(1, Ordering::AcqRel);
        wipe();
        self.inflight.clear();
    }
}

#[derive(Default)]
struct SourceEpochCell {
    /// Minimum fetch epoch allowed to publish for this source after an explicit invalidation.
    invalidated_epoch: AtomicU64,
    /// Highest fetch epoch that has observed or published a generation for this source.
    published_epoch: AtomicU64,
}

static NEXT_SOURCE_GATE_ID: AtomicU64 = AtomicU64::new(1);

/// Generation-bound publication handle for an in-flight fetch of a single source key.
///
/// Decouples cache residency from publication authority: evicting resident bytes from a cache
/// never drops this handle's epoch cell, so a retired in-flight fetch can never publish over a
/// newer generation even after unbounded cache churn. When the last handle for a source drops,
/// its tracking cell is reclaimed automatically with no fixed-size tombstone table.
#[derive(Clone)]
pub struct SourceFetchHandle<K: Eq + Hash + Clone> {
    gate_id: u64,
    key: K,
    fetch_epoch: u64,
    cell: Arc<SourceEpochCell>,
}

impl<K: Eq + Hash + Clone + std::fmt::Debug> std::fmt::Debug for SourceFetchHandle<K> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SourceFetchHandle")
            .field("key", &self.key)
            .field("fetch_epoch", &self.fetch_epoch)
            .finish_non_exhaustive()
    }
}

impl<K: Eq + Hash + Clone> SourceFetchHandle<K> {
    #[inline(always)]
    pub fn key(&self) -> &K {
        &self.key
    }

    #[inline(always)]
    pub fn epoch(&self) -> u64 {
        self.fetch_epoch
    }
}

/// Per-source generation gate decoupling cache residency from publication authority.
///
/// Tracks only [`Weak`] references to active in-flight [`SourceFetchHandle`] cells, so memory
/// stays O(active in-flight sources) and capacity eviction can never restore a retired
/// generation's authority to publish.
pub struct SourceEpochGate<K: Eq + Hash + Clone> {
    gate_id: u64,
    clear_epoch: u64,
    next_epoch: u64,
    sources: HashMap<K, Weak<SourceEpochCell>>,
    prune_at: usize,
}

impl<K: Eq + Hash + Clone> std::fmt::Debug for SourceEpochGate<K> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SourceEpochGate")
            .field("gate_id", &self.gate_id)
            .field("clear_epoch", &self.clear_epoch)
            .field("next_epoch", &self.next_epoch)
            .field("tracked_sources", &self.sources.len())
            .finish_non_exhaustive()
    }
}

impl<K: Eq + Hash + Clone> Default for SourceEpochGate<K> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Eq + Hash + Clone> SourceEpochGate<K> {
    pub fn new() -> Self {
        Self {
            gate_id: NEXT_SOURCE_GATE_ID.fetch_add(1, Ordering::Relaxed),
            clear_epoch: 0,
            next_epoch: 1,
            sources: HashMap::new(),
            prune_at: 64,
        }
    }

    #[inline]
    fn alloc_epoch(&mut self) -> u64 {
        let ep = self.next_epoch;
        self.next_epoch = self.next_epoch.saturating_add(1);
        ep
    }

    /// Issue a generation-bound [`SourceFetchHandle`] for `key`.
    pub fn begin_fetch(&mut self, key: K) -> SourceFetchHandle<K> {
        let fetch_epoch = self.alloc_epoch();
        let cell = if let Some(existing) = self.sources.get(&key).and_then(Weak::upgrade) {
            existing
        } else {
            if self.sources.len() >= self.prune_at {
                self.sources.retain(|_, weak| weak.strong_count() > 0);
                self.prune_at = self.sources.len().saturating_mul(2).max(64);
            }
            let created = Arc::<SourceEpochCell>::default();
            self.sources.insert(key.clone(), Arc::downgrade(&created));
            created
        };
        SourceFetchHandle {
            gate_id: self.gate_id,
            key,
            fetch_epoch,
            cell,
        }
    }

    /// Retire all currently in-flight fetches for `key` without affecting unrelated keys.
    pub fn invalidate(&mut self, key: &K) -> u64 {
        let barrier = self.alloc_epoch();
        if let Some(weak) = self.sources.get(key) {
            if let Some(cell) = weak.upgrade() {
                cell.invalidated_epoch.fetch_max(barrier, Ordering::AcqRel);
            } else {
                self.sources.remove(key);
            }
        }
        barrier
    }

    /// Retire all currently in-flight fetches across every source.
    pub fn clear(&mut self) -> u64 {
        let barrier = self.alloc_epoch();
        self.clear_epoch = barrier;
        self.sources.clear();
        self.prune_at = 64;
        barrier
    }

    /// Returns `true` iff `handle` belongs to this gate and has not been retired by `clear()` or
    /// `invalidate(key)`.
    #[inline]
    pub fn is_valid(&self, handle: &SourceFetchHandle<K>) -> bool {
        handle.gate_id == self.gate_id
            && handle.fetch_epoch >= self.clear_epoch
            && handle.fetch_epoch >= handle.cell.invalidated_epoch.load(Ordering::Acquire)
    }

    /// Returns `true` iff `handle` is still valid and no newer fetch for the same source has
    /// already confirmed/published a generation.
    #[inline]
    pub fn is_latest_or_equal(&self, handle: &SourceFetchHandle<K>) -> bool {
        self.is_valid(handle)
            && handle.fetch_epoch >= handle.cell.published_epoch.load(Ordering::Acquire)
    }

    /// Record that `handle` has observed or published a generation for its source.
    #[inline]
    pub fn record_publish(&self, handle: &SourceFetchHandle<K>) {
        handle
            .cell
            .published_epoch
            .fetch_max(handle.fetch_epoch, Ordering::AcqRel);
    }

    /// Number of tracked sources, including finished ones that are not pruned yet.
    #[cfg(test)]
    pub(crate) fn tracked_sources(&self) -> usize {
        self.sources.len()
    }

    /// Number of sources with at least one live in-flight [`SourceFetchHandle`].
    pub fn active_sources(&self) -> usize {
        self.sources
            .values()
            .filter(|weak| weak.strong_count() > 0)
            .count()
    }
}
