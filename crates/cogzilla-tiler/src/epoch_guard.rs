//! Shared clear-epoch publication-race guard for the Zarr and PMTiles caches.
//!
//! A cache that singleflights misses must not let a miss that started before `clear()` publish
//! its (now stale) result afterwards. [`EpochGuard`] bundles the three pieces every such cache
//! needs, so the invariants live in one place:
//!
//! * `epoch`: bumped by every [`clear_with`](EpochGuard::clear_with);
//! * `publish_lock`: miss-path publication / enrolment take the **read** side, `clear` takes the
//!   **write** side, so a publish either completes before the clear (and is wiped by it) or
//!   observes the bumped epoch and is dropped. The warm hit path never touches it;
//! * `inflight`: the per-key singleflight registry, detached by `clear`.
//!
//! The map itself stays with the owning cache (its type and eviction differ), and is only ever
//! mutated inside the closures passed to the `*_if_epoch` / `clear_with` methods.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

use cogzilla_io::{FlightLockGuard, FlightLockRegistry};

/// Singleflight guard stamped with the epoch observed at enrolment.
pub(crate) struct EpochFlight<'a, K: Eq + std::hash::Hash + Clone> {
    epoch: u64,
    _guard: FlightLockGuard<'a, K>,
}

impl<K: Eq + std::hash::Hash + Clone> EpochFlight<'_, K> {
    #[inline(always)]
    pub(crate) fn epoch(&self) -> u64 {
        self.epoch
    }
}

pub(crate) struct EpochGuard<K: Eq + std::hash::Hash + Clone> {
    pub(crate) inflight: FlightLockRegistry<K>,
    epoch: AtomicU64,
    publish_lock: RwLock<()>,
}

fn read(lock: &RwLock<()>) -> RwLockReadGuard<'_, ()> {
    lock.read().unwrap_or_else(|e| e.into_inner())
}

fn write(lock: &RwLock<()>) -> RwLockWriteGuard<'_, ()> {
    lock.write().unwrap_or_else(|e| e.into_inner())
}

impl<K: Eq + std::hash::Hash + Clone> EpochGuard<K> {
    pub(crate) fn new() -> Self {
        Self {
            inflight: FlightLockRegistry::new(),
            epoch: AtomicU64::new(0),
            publish_lock: RwLock::new(()),
        }
    }

    #[inline(always)]
    pub(crate) fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    #[inline(always)]
    pub(crate) fn inflight_len(&self) -> usize {
        self.inflight.len()
    }

    /// Enrols `key` in the singleflight registry, atomically with reading the epoch (no `clear`
    /// can interleave between the two). The caller must `acquire().await` the returned guard and
    /// re-check [`epoch`](Self::epoch) against the returned value.
    pub(crate) fn enroll(&self, key: K) -> (u64, FlightLockGuard<'_, K>) {
        let _g = read(&self.publish_lock);
        let epoch = self.epoch.load(Ordering::Acquire);
        (epoch, self.inflight.enroll(key))
    }

    /// Enrols and acquires the singleflight lock for `key`, retrying if a `clear` raced it.
    pub(crate) async fn lock_inflight(&self, key: &K) -> EpochFlight<'_, K> {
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

    /// Runs `publish` under the shared publish lock iff the epoch still equals `expected`.
    pub(crate) fn publish_if_epoch<R>(
        &self,
        expected: u64,
        publish: impl FnOnce() -> R,
    ) -> Option<R> {
        let _g = read(&self.publish_lock);
        (self.epoch.load(Ordering::Acquire) == expected).then(publish)
    }

    /// Like [`publish_if_epoch`](Self::publish_if_epoch) but excludes concurrent publishers too
    /// (write side), for check-then-insert sequences that must be atomic.
    pub(crate) fn publish_exclusive_if_epoch<R>(
        &self,
        expected: u64,
        publish: impl FnOnce() -> R,
    ) -> Option<R> {
        let _g = write(&self.publish_lock);
        (self.epoch.load(Ordering::Acquire) == expected).then(publish)
    }

    /// Bumps the epoch, runs `clear_maps` (which must empty the owner's maps), and detaches all
    /// in-flight locks, all under the exclusive publish lock.
    pub(crate) fn clear_with(&self, clear_maps: impl FnOnce()) {
        let _g = write(&self.publish_lock);
        self.epoch.fetch_add(1, Ordering::AcqRel);
        clear_maps();
        self.inflight.clear();
    }
}
