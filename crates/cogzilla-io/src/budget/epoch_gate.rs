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

use std::hash::Hash;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{PoisonError, RwLock};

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
        let epoch = self.epoch.load(Ordering::Acquire);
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

    /// Runs `publish` under the shared publish lock iff the epoch still equals `expected`.
    pub fn publish_if<R>(&self, expected: u64, publish: impl FnOnce() -> R) -> Option<R> {
        let _g = self
            .publish_lock
            .read()
            .unwrap_or_else(PoisonError::into_inner);
        (self.epoch.load(Ordering::Acquire) == expected).then(publish)
    }

    /// Like [`publish_if`](Self::publish_if) but excludes concurrent publishers too (write
    /// side), for check-then-insert sequences that must be atomic.
    pub fn publish_exclusive_if<R>(&self, expected: u64, publish: impl FnOnce() -> R) -> Option<R> {
        let _g = self
            .publish_lock
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        (self.epoch.load(Ordering::Acquire) == expected).then(publish)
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
