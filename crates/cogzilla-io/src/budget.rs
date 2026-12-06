#![forbid(unsafe_code)]
//! Shared lock-free LRU eviction policy used by [`crate::SingleflightBlockCache`],
//! `DiskBlockCache`, `CogStore`'s URI cache, and downstream byte- or entry-bounded caches.
//!
//! All caches share:
//! - atomic usage accounting (`add` / batched saturating `sub`) or live target-reported count
//!   (`EvictTarget::current_usage`),
//! - a shared logical recency clock (`touch` / zero-write `touch_hit`),
//! - a single-evictor guard with explicit idle, running and rerun-requested transitions so
//!   concurrent writers stay lock-free,
//! - rotating shard-sampled candidate collection (`EvictTarget::sample_candidates`): the window
//!   is sized by candidate count (64 to 256 per pass), not by a fixed number of shards, and each
//!   pass drops the oldest 1/8 (small entries) to 1/64 (large entries) of the window's share of
//!   the budget, so cost per eviction and occupancy do not depend on the host's shard count. A
//!   window that yields zero evictions escalates to a full sweep. Targets that do not implement
//!   shard sampling fall back to full sweeps with 25% (`limit / 4`) hysteresis, and
//! - a two-pass eviction loop: Pass 1 drops cold entries whose recency stamp has not advanced;
//!   Pass 2 drops the oldest skipped entries unconditionally if concurrent reads touched every
//!   candidate and the cache is still over budget (keeping memory/count strictly bounded under
//!   thundering herds).

use std::future::Future;
use std::hash::Hash;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};

use crate::sync_map::SyncMap;

/// Fewest candidates a sampled pass sorts; a sparser window is widened (doubled) and the wider
/// window is remembered for later passes.
const MIN_SAMPLE_CANDIDATES: usize = 64;
/// A window that returns more candidates than this is halved for the next eviction call.
const MAX_SAMPLE_CANDIDATES: usize = 256;
/// A pass drops the oldest `1 / divisor` of its window's share of the budget. The divisor is
/// the window's mean entry size in units of [`DROP_DIVISOR_UNIT`], clamped to this range: a
/// larger divisor keeps the cache fuller but scans more candidates per eviction, which is worth
/// it only when an entry is large and so costly to refetch. Count-bounded caches (unit size 1)
/// and caches of small entries use the minimum.
const MIN_DROP_DIVISOR: u64 = 8;
const MAX_DROP_DIVISOR: u64 = 64;
const DROP_DIVISOR_UNIT: u64 = 4096;

/// `(candidates, total_shards)` returned by [`EvictTarget::sample_candidates`].
pub type SampledCandidates<K> = (Vec<(u64, K)>, usize);

/// Operations a cache exposes to [`ByteBudget::evict_to_budget`].
pub trait EvictTarget {
    type Key;

    /// Optional live usage (e.g. `DashMap::len() as u64` for count-bounded caches).
    /// When `None` (default), [`ByteBudget`] tracks usage via its own atomic counter.
    /// The accounting mode must remain the same throughout a drain.
    fn current_usage(&self) -> Option<u64> {
        None
    }

    /// Snapshot `(last_used_stamp, key)` for every currently evictable entry.
    fn candidates(&self) -> Vec<(u64, Self::Key)>;

    /// Optional O(1) shard-sampled candidate snapshot for sharded maps (`SyncMap`).
    ///
    /// Visits `shard_count` consecutive shards starting at `start_shard` and returns
    /// `Some((candidates, total_shards))`. Returning `None` (default) falls back to
    /// [`Self::candidates`].
    fn sample_candidates(
        &self,
        _start_shard: usize,
        _shard_count: usize,
    ) -> Option<SampledCandidates<Self::Key>> {
        None
    }

    /// Pass 1: remove `key` only if its recency stamp is still `expected_stamp`,
    /// returning the freed units (bytes or entries) if removed.
    fn remove_if_cold(&self, key: &Self::Key, expected_stamp: u64) -> Option<u64>;

    /// Pass 2: unconditionally remove `key` if still present and evictable, returning the
    /// freed units. Invoked only when Pass 1 could not bring the cache under budget
    /// because concurrent readers advanced every candidate's stamp.
    fn remove_now(&self, key: &Self::Key) -> Option<u64>;
}

/// Lock-free byte budget, logical recency clock, and single-evictor controller.
#[derive(Debug)]
pub struct ByteBudget {
    current: AtomicU64,
    policy: EntryBudget,
}

/// LRU policy for caches whose map owns the live entry count.
#[derive(Debug)]
pub struct EntryBudget {
    max: AtomicU64,
    evicting: AtomicU8,
    requested_limit: AtomicU64,
    clock: AtomicU64,
    shard_cursor: AtomicUsize,
    /// Shards per sampled pass, adapted to hold [`MIN_SAMPLE_CANDIDATES`]..=[`MAX_SAMPLE_CANDIDATES`].
    sample_window: AtomicUsize,
}

// A publisher that encounters an active evictor requests another pass. Both
// ownership transfer and notification use the same atomic modification order.
const IDLE: u8 = 0;
const RUNNING: u8 = 1;
const REQUESTED: u8 = 2;

struct Evicting<'a>(&'a AtomicU8);

impl<'a> Evicting<'a> {
    fn request(state: &'a AtomicU8) -> Option<Self> {
        let mut observed = IDLE;
        loop {
            let next = if observed == IDLE { RUNNING } else { REQUESTED };
            match state.compare_exchange_weak(observed, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(IDLE) => return Some(Self(state)),
                Ok(_) => return None,
                Err(current) => observed = current,
            }
        }
    }
}

impl Drop for Evicting<'_> {
    fn drop(&mut self) {
        self.0.store(IDLE, Ordering::Release);
    }
}

/// Charge held before publication. Dropping an unpublished charge refunds it.
#[derive(Debug)]
#[must_use]
pub struct Reservation<'a> {
    budget: &'a ByteBudget,
    bytes: u64,
    stamp: u64,
}

impl Reservation<'_> {
    /// Recency of this publication, retained across every eviction pass it triggers.
    pub fn stamp(&self) -> u64 {
        self.stamp
    }

    /// Transfer the charge to the published entry and retire its predecessor.
    pub fn commit(mut self, replaced: u64) -> u64 {
        self.bytes = 0;
        if replaced == 0 {
            self.budget.current_bytes_acquire()
        } else {
            self.budget.sub(replaced)
        }
    }
}

impl Drop for Reservation<'_> {
    fn drop(&mut self) {
        if self.bytes != 0 {
            self.budget.sub(self.bytes);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Scope {
    Window,
    Full,
}

struct Sample<K> {
    candidates: Vec<(u64, K)>,
    scope: Scope,
    window: usize,
    shards: usize,
}

impl<K> Sample<K> {
    fn target_drop(&self, excess: u64, limit: u64, sampled: bool) -> u64 {
        // Drop a fraction of the window's share of the budget; see `MIN_DROP_DIVISOR`.
        // Unsampled targets always pay for a full-cache scan, so they keep the
        // coarser 25% (`limit / 4`) hysteresis to avoid frequent full sweeps.
        let hysteresis = if sampled {
            let share = (u128::from(limit) * self.window as u128 / self.shards as u128) as u64;
            let mean_entry = share / self.candidates.len().max(1) as u64;
            let divisor =
                (mean_entry / DROP_DIVISOR_UNIT).clamp(MIN_DROP_DIVISOR, MAX_DROP_DIVISOR);
            share / divisor
        } else {
            limit / 4
        };
        excess.max(hysteresis).max(1)
    }

    fn evict(
        mut self,
        target: &impl EvictTarget<Key = K>,
        protected_stamp: u64,
        target_drop: u64,
        limit: u64,
        usage: impl Fn() -> u64,
        charged: Option<&ByteBudget>,
    ) -> u64 {
        // Sort the full candidate sample so eviction recency is strictly oldest-first
        // however much of the sample `target_drop` takes.
        self.candidates.sort_unstable_by_key(|(stamp, _)| *stamp);

        let mut dropped = 0u64;
        let mut skipped: Vec<K> = Vec::new();

        // Protect the triggering insert. Other publishers may keep adding entries while
        // we own the guard. Each removal rechecks the sampled stamp under its shard lock.
        for (stamp, key) in self.candidates {
            if dropped >= target_drop {
                break;
            }
            if stamp == protected_stamp {
                skipped.push(key);
                continue;
            }
            if let Some(freed) = target.remove_if_cold(&key, stamp) {
                dropped = dropped.saturating_add(freed);
            } else {
                skipped.push(key);
            }
        }

        // Batch atomic subtraction once after Pass 1 (1 CAS instead of N CAS loops).
        if let Some(budget) = charged
            && dropped > 0
        {
            budget.sub(dropped);
        }

        // Pass 2: only on a full sweep — if concurrent reads touched every candidate
        // and we are still over cap, evict the oldest entries regardless of recent hits
        // so memory stays strictly bounded. On a partial shard sample, skip Pass 2 and
        // widen/escalate the sample instead so a just-inserted large entry is never
        // self-evicted while cold entries exist in other shards.
        let mut pass2_dropped = 0u64;
        if self.scope == Scope::Full && dropped < target_drop && usage() > limit {
            for key in skipped {
                let est = if charged.is_some() {
                    usage().saturating_sub(pass2_dropped)
                } else {
                    usage()
                };
                if est <= limit {
                    break;
                }
                if let Some(freed) = target.remove_now(&key) {
                    pass2_dropped = pass2_dropped.saturating_add(freed);
                }
            }
            if let Some(budget) = charged
                && pass2_dropped > 0
            {
                budget.sub(pass2_dropped);
            }
        }

        dropped.saturating_add(pass2_dropped)
    }
}

struct Sampler {
    window: usize,
    shards: usize,
    sampled: bool,
}

impl Sampler {
    fn new(budget: &EntryBudget) -> Self {
        Self {
            window: budget.sample_window.load(Ordering::Relaxed).max(1),
            shards: 1,
            sampled: true,
        }
    }

    fn widen(&mut self) {
        self.window = self.window.saturating_mul(2).min(self.shards);
    }

    fn collect<T: EvictTarget>(
        &mut self,
        budget: &EntryBudget,
        target: &T,
        scope: Scope,
    ) -> Sample<T::Key> {
        while self.sampled && scope == Scope::Window {
            let window = self.window;
            let start = budget.shard_cursor.fetch_add(window, Ordering::Relaxed);
            let Some((candidates, shards)) = target.sample_candidates(start, window) else {
                self.sampled = false;
                break;
            };
            self.shards = shards.max(1);
            let full = window >= self.shards;
            if !full && candidates.len() < MIN_SAMPLE_CANDIDATES {
                self.widen();
                continue;
            }
            if candidates.len() > MAX_SAMPLE_CANDIDATES {
                self.window = (window / 2).max(1);
            }
            return Sample {
                candidates,
                // Only candidates() is authoritative for forced removal and exhaustion.
                // An empty or pinned shard snapshot always escalates, even at maximum width.
                scope: Scope::Window,
                window: window.min(self.shards),
                shards: self.shards,
            };
        }
        Sample {
            candidates: target.candidates(),
            scope: Scope::Full,
            window: self.shards,
            shards: self.shards,
        }
    }
}

impl EntryBudget {
    pub const fn new(limit: u64) -> Self {
        Self {
            max: AtomicU64::new(limit),
            evicting: AtomicU8::new(IDLE),
            requested_limit: AtomicU64::new(u64::MAX),
            clock: AtomicU64::new(0),
            shard_cursor: AtomicUsize::new(0),
            sample_window: AtomicUsize::new(1),
        }
    }

    #[inline(always)]
    pub fn limit(&self) -> u64 {
        self.max.load(Ordering::Acquire)
    }

    /// Atomically update the budget ceiling in place. Callers should invoke
    /// [`Self::evict_after_insert`] afterward to shed excess `Ready` entries.
    #[inline(always)]
    pub fn set_limit(&self, limit: u64) {
        self.max.store(limit, Ordering::Release);
    }

    /// Advance and return a monotonically increasing recency stamp (used on inserts/misses).
    ///
    /// Advances `clock` by 2 and returns `old + 1` (`new - 1`) so that:
    /// - any prior [`Self::touch_hit`] (which reads `<= old`) is strictly older than this insert,
    /// - any subsequent [`Self::touch_hit`] (which reads `new = old + 2`) is strictly newer than
    ///   this insert, preserving LRU order between a hit and the preceding insert without tying
    ///   with the next insert.
    #[inline(always)]
    pub fn touch(&self) -> u64 {
        self.clock.fetch_add(2, Ordering::Relaxed) + 1
    }

    /// Zero-write hot-hit stamp update: only writes to `entry_stamp` if the global clock has
    /// advanced since the entry was last stamped (i.e. after a new insert or eviction). Under
    /// steady-state warm hits across 10-48 cores, this performs zero atomic RMWs and zero
    /// cache-line invalidations.
    #[inline(always)]
    pub fn touch_hit(&self, entry_stamp: &AtomicU64) {
        let cur = self.clock.load(Ordering::Relaxed);
        if entry_stamp.load(Ordering::Relaxed) < cur {
            entry_stamp.fetch_max(cur, Ordering::Relaxed);
        }
    }

    /// Drain the map against the configured entry ceiling using its live count.
    pub fn evict_after_insert<T: EvictTarget>(
        &self,
        target: &T,
        count: impl Fn() -> u64,
        stamp: u64,
    ) {
        self.drain(target, || self.limit(), stamp, count, None);
    }
}

impl ByteBudget {
    pub const fn new(max_bytes: u64) -> Self {
        Self {
            current: AtomicU64::new(0),
            policy: EntryBudget::new(max_bytes),
        }
    }

    pub fn max_bytes(&self) -> u64 {
        self.policy.limit()
    }
    pub fn set_max_bytes(&self, max_bytes: u64) {
        self.policy.set_limit(max_bytes);
    }
    pub fn touch(&self) -> u64 {
        self.policy.touch()
    }
    pub fn touch_hit(&self, stamp: &AtomicU64) {
        self.policy.touch_hit(stamp);
    }

    #[inline(always)]
    pub fn current_bytes(&self) -> u64 {
        self.current.load(Ordering::Relaxed)
    }

    #[inline(always)]
    pub fn current_bytes_acquire(&self) -> u64 {
        self.current.load(Ordering::Acquire)
    }

    /// Charge before publishing an evictable entry. The ledger includes pending
    /// reservations until rollback or transfer to the map. Writers request eviction
    /// after publication so an active evictor can see every committed charge.
    pub fn reserve(&self, bytes: u64) -> Reservation<'_> {
        self.add(bytes);
        Reservation {
            budget: self,
            bytes,
            stamp: self.touch(),
        }
    }

    /// Reserve `bytes` in the budget and return the updated total.
    #[inline(always)]
    pub fn add(&self, bytes: u64) -> u64 {
        let mut current = self.current.load(Ordering::Relaxed);
        loop {
            assert!(bytes <= u64::MAX - current, "cache charge exceeds u64");
            let next = current + bytes;
            match self.current.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return next,
                Err(observed) => current = observed,
            }
        }
    }

    /// Saturating atomic subtract of `bytes`, returning the updated total.
    #[inline]
    pub fn sub(&self, bytes: u64) -> u64 {
        let mut cur = self.current.load(Ordering::Acquire);
        loop {
            let next = cur.saturating_sub(bytes);
            match self
                .current
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => return next,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Remove entries from `map` where `removed_units(k, v)` returns `Some(units)` and
    /// subtract the accumulated total from the budget once.
    pub(crate) fn remove_where<K: Eq + std::hash::Hash, E>(
        &self,
        map: &SyncMap<K, E>,
        mut removed_units: impl FnMut(&K, &E) -> Option<u64>,
    ) {
        let mut removed = 0u64;
        map.retain(|k, entry| match removed_units(k, entry) {
            Some(units) => {
                removed = removed.saturating_add(units);
                false
            }
            None => true,
        });
        if removed > 0 {
            self.sub(removed);
        }
    }

    /// Run the single-evictor loop with two-pass cold-first eviction until
    /// usage `<= max_bytes` or no evictable entries remain. Re-reads `self.max` on every check
    /// so an in-progress evictor honors concurrent [`Self::set_max_bytes`] shrinks.
    pub fn evict_to_budget<T: EvictTarget>(&self, target: &T) {
        self.evict_with_limit(target, || self.max_bytes());
    }

    /// Drain to a per-call ceiling without changing the configured maximum.
    pub fn evict_to_limit<T: EvictTarget>(&self, target: &T, limit: u64) {
        if target
            .current_usage()
            .unwrap_or_else(|| self.current_bytes_acquire())
            > limit
        {
            self.policy
                .requested_limit
                .fetch_min(limit, Ordering::AcqRel);
            self.evict_to_budget(target);
        }
    }

    /// Drain against a live ceiling, including on passes requested by concurrent writers.
    pub fn evict_with_limit<T: EvictTarget>(&self, target: &T, limit_fn: impl Fn() -> u64) {
        // A maintenance pass has no triggering insert to protect.
        let protect = u64::MAX;
        // Legacy targets can report a live count. Select the ledger once for this drain.
        if target.current_usage().is_some() {
            self.policy.drain(
                target,
                limit_fn,
                protect,
                || target.current_usage().unwrap_or(0),
                None,
            );
        } else {
            self.evict_after_insert(target, limit_fn, protect);
        }
    }

    /// Drain against the live limit, protecting the triggering insert during the cold pass.
    pub fn evict_after_insert<T: EvictTarget>(
        &self,
        target: &T,
        limit_fn: impl Fn() -> u64,
        protected_stamp: u64,
    ) {
        self.policy.drain(
            target,
            limit_fn,
            protected_stamp,
            || self.current_bytes_acquire(),
            Some(self),
        );
    }
}

impl EntryBudget {
    fn drain<T: EvictTarget>(
        &self,
        target: &T,
        limit_fn: impl Fn() -> u64,
        protected_stamp: u64,
        usage: impl Fn() -> u64,
        charged: Option<&ByteBudget>,
    ) {
        if self.requested_limit.load(Ordering::Acquire) == u64::MAX && usage() <= limit_fn() {
            return;
        }
        let Some(guard) = Evicting::request(&self.evicting) else {
            return;
        };
        let mut sampler = Sampler::new(self);
        loop {
            // Drain until within cap with rotating shard samples; see the module docs.
            let requested_limit = if self.requested_limit.load(Ordering::Acquire) == u64::MAX {
                u64::MAX
            } else {
                self.requested_limit.swap(u64::MAX, Ordering::AcqRel)
            };
            let mut scope = Scope::Window;
            loop {
                let limit = limit_fn().min(requested_limit);
                let cur = usage();
                if cur <= limit {
                    break;
                }
                let excess = cur - limit;
                let sample = sampler.collect(self, target, scope);
                let visited = sample.scope;
                let target_drop = sample.target_drop(excess, limit, sampler.sampled);
                self.clock.fetch_add(2, Ordering::Relaxed);
                let total_dropped =
                    sample.evict(target, protected_stamp, target_drop, limit, &usage, charged);
                scope = match (visited, total_dropped) {
                    (Scope::Full, 0) => break,
                    (Scope::Window, 0) => Scope::Full,
                    (Scope::Window, n) if n < target_drop => {
                        sampler.widen();
                        Scope::Window
                    }
                    _ => Scope::Window,
                };
            }
            self.sample_window.store(sampler.window, Ordering::Relaxed);
            // A racing publication either requests this pass or takes ownership after release.
            if self
                .evicting
                .compare_exchange(RUNNING, IDLE, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                std::mem::forget(guard);
                return;
            }
            self.evicting.swap(RUNNING, Ordering::AcqRel);
        }
    }
}

struct FlightSlot {
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    mutex: Arc<tokio::sync::Mutex<()>>,
    /// Number of active [`FlightLockGuard`] participants for this registered slot.
    /// Incremented under the `SyncMap` shard write lock on admission and decremented under the
    /// same shard write lock in `remove_if` on drop, so simultaneous departures and admissions
    /// are strictly serialized and can never leak an idle entry (#1661).
    participants: AtomicUsize,
}

impl FlightSlot {
    fn new() -> Self {
        Self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            mutex: Arc::new(tokio::sync::Mutex::new(())),
            participants: AtomicUsize::new(1),
        }
    }
}

/// Drop-safe per-key singleflight lock registry (#1661).
///
/// Enrolls a participant and arms its [`FlightLockGuard`] *before* awaiting the per-key mutex,
/// so cancelling either a leader or an unpolled queued follower always prunes the registry once
/// the last participant drops.
pub struct FlightLockRegistry<K: Eq + Hash + Clone> {
    map: SyncMap<K, Arc<FlightSlot>>,
}

impl<K: Eq + Hash + Clone> Default for FlightLockRegistry<K> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Eq + Hash + Clone> std::fmt::Debug for FlightLockRegistry<K> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FlightLockRegistry")
            .field("inflight", &self.map.len())
            .finish_non_exhaustive()
    }
}

impl<K: Eq + Hash + Clone> FlightLockRegistry<K> {
    pub fn new() -> Self {
        Self { map: SyncMap::new() }
    }

    /// Synchronously enroll `key` in the registry and return an unacquired [`FlightLockGuard`]
    /// (with participant count already incremented). Call [`FlightLockGuard::acquire`] to await
    /// the per-key mutex.
    ///
    /// Splitting enrollment from `.await` lets callers bind `clear_epoch` capture and flight
    /// enrollment atomically under a synchronous `publish_lock.read()` guard before dropping the
    /// read guard and awaiting the per-key mutex.
    pub fn enroll(&self, key: K) -> FlightLockGuard<'_, K> {
        let slot = self.map.acquire_or_insert(
            key.clone(),
            |existing| {
                existing.participants.fetch_add(1, Ordering::Relaxed);
                Arc::clone(existing)
            },
            || {
                let s = Arc::new(FlightSlot::new());
                (Arc::clone(&s), s)
            },
        );
        FlightLockGuard {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            mutex_guard: None,
            registry: self,
            key,
            slot,
        }
    }

    /// Enroll `key` with an RAII [`FlightLockGuard`] *before* awaiting the per-key mutex.
    pub async fn lock(&self, key: K) -> FlightLockGuard<'_, K> {
        let mut guard = self.enroll(key);
        guard.acquire().await;
        guard
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    #[inline(always)]
    pub fn clear(&self) {
        self.map.clear();
    }
}

/// RAII guard for a singleflight key in [`FlightLockRegistry`].
///
/// Unlocks the per-key mutex first on drop and then decrements the slot's participant count
/// under the shard write lock, removing the entry when the last participant departs.
pub struct FlightLockGuard<'a, K: Eq + Hash + Clone> {
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    mutex_guard: Option<tokio::sync::OwnedMutexGuard<()>>,
    registry: &'a FlightLockRegistry<K>,
    key: K,
    slot: Arc<FlightSlot>,
}

impl<K: Eq + Hash + Clone + std::fmt::Debug> std::fmt::Debug for FlightLockGuard<'_, K> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FlightLockGuard")
            .field("key", &self.key)
            .finish_non_exhaustive()
    }
}

impl<K: Eq + Hash + Clone> FlightLockGuard<'_, K> {
    /// Acquire the per-key async mutex for this enrolled guard (idempotent if already acquired).
    pub async fn acquire(&mut self) {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        if self.mutex_guard.is_none() {
            let mutex = &self.slot.mutex;
            self.mutex_guard = Some(match Arc::clone(mutex).try_lock_owned() {
                Ok(guard) => guard,
                Err(_) => {
                    let _upstream_wait = crate::upstream_wait::track_upstream_wait();
                    Arc::clone(mutex).lock_owned().await
                }
            });
        }
    }
}

impl<K: Eq + Hash + Clone> Drop for FlightLockGuard<'_, K> {
    fn drop(&mut self) {
        // Release the mutex guard first so queued followers can proceed immediately.
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        let _ = self.mutex_guard.take();
        self.registry.map.remove_if(&self.key, |_, v| {
            Arc::ptr_eq(v, &self.slot) && v.participants.fetch_sub(1, Ordering::AcqRel) == 1
        });
    }
}

struct LruEntry<V> {
    value: V,
    bytes: u64,
    last_used: AtomicU64,
}

/// Generic byte-budgeted LRU cache with per-key async singleflight deduplication.
///
/// Backed by [`SyncMap`] and [`ByteBudget`]: hits stay lock-free (zero atomic RMWs under steady
/// state via [`ByteBudget::touch_hit`]), concurrent misses on the same key serialize behind a
/// per-key [`FlightLockRegistry`], and memory stays strictly bounded via two-pass LRU eviction.
pub struct SingleflightLruCache<V> {
    map: SyncMap<Arc<str>, LruEntry<V>>,
    inflight: FlightLockRegistry<Arc<str>>,
    budget: ByteBudget,
    max_entry_bytes: u64,
    clear_epoch: AtomicU64,
    publish_lock: std::sync::RwLock<()>,
}

impl<V> std::fmt::Debug for SingleflightLruCache<V> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SingleflightLruCache")
            .field("entries", &self.map.len())
            .field("current_bytes", &self.budget.current_bytes())
            .field("max_bytes", &self.budget.max_bytes())
            .field("max_entry_bytes", &self.max_entry_bytes)
            .finish_non_exhaustive()
    }
}

impl<V> SingleflightLruCache<V> {
    pub fn new(max_bytes: u64) -> Self {
        Self::with_max_entry_bytes(max_bytes, u64::MAX)
    }

    pub fn with_max_entry_bytes(max_bytes: u64, max_entry_bytes: u64) -> Self {
        Self {
            map: SyncMap::new(),
            inflight: FlightLockRegistry::new(),
            budget: ByteBudget::new(max_bytes),
            max_entry_bytes,
            clear_epoch: AtomicU64::new(0),
            publish_lock: std::sync::RwLock::new(()),
        }
    }

    /// Current clear epoch, incremented atomically on every [`Self::clear`] or [`Self::clear_with`].
    #[inline(always)]
    pub fn clear_epoch(&self) -> u64 {
        self.clear_epoch.load(Ordering::Acquire)
    }

    /// Insert `value` only if `self.clear_epoch()` still matches `expected_epoch`, synchronized
    /// against concurrent [`Self::clear`] calls so pre-clear writers cannot repopulate post-clear
    /// state.
    pub fn put_if_epoch(&self, key: Arc<str>, value: V, bytes: u64, expected_epoch: u64) {
        let _publish_guard = self
            .publish_lock
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if self.clear_epoch.load(Ordering::Acquire) == expected_epoch {
            self.put(key, value, bytes);
        }
    }

    #[inline(always)]
    pub fn get(&self, key: &str) -> Option<V>
    where
        V: Clone,
    {
        self.map.with_value(key, |entry| {
            self.budget.touch_hit(&entry.last_used);
            entry.value.clone()
        })
    }

    pub fn put(&self, key: Arc<str>, value: V, bytes: u64) {
        if bytes == 0 || bytes > self.max_entry_bytes || bytes > self.budget.max_bytes() {
            return;
        }
        let reservation = self.budget.reserve(bytes);
        let stamp = reservation.stamp();
        let replaced = self.map.insert(
            key,
            LruEntry {
                value,
                bytes,
                last_used: AtomicU64::new(stamp),
            },
        );
        if reservation.commit(replaced.map_or(0, |entry| entry.bytes)) > self.budget.max_bytes() {
            self.budget
                .evict_after_insert(self, || self.budget.max_bytes(), stamp);
        }
    }

    fn enroll_with_epoch(&self, key: Arc<str>) -> (u64, FlightLockGuard<'_, Arc<str>>) {
        let _publish_guard = self
            .publish_lock
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let epoch = self.clear_epoch.load(Ordering::Acquire);
        let guard = self.inflight.enroll(key);
        (epoch, guard)
    }

    /// Return the cached value for `key`, or run `fetch` under a per-key singleflight lock and
    /// cache every `Ok(value)` result.
    pub async fn get_or_try_fetch<E, F, Fut>(
        &self,
        key: &str,
        size_of: impl FnOnce(&Arc<str>, &V) -> u64,
        fetch: F,
    ) -> Result<V, E>
    where
        V: Clone,
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<V, E>>,
    {
        self.get_or_try_fetch_opt(key, size_of, || async move { fetch().await.map(Some) })
            .await
            .map(|opt| match opt {
                Some(v) => v,
                None => unreachable!("get_or_try_fetch always wraps Ok values in Some"),
            })
    }

    /// Return the cached value for `key`, or run `fetch` under a per-key singleflight lock and
    /// cache `Ok(Some(value))` results (leaving `Ok(None)` uncached).
    pub async fn get_or_try_fetch_opt<E, F, Fut>(
        &self,
        key: &str,
        size_of: impl FnOnce(&Arc<str>, &V) -> u64,
        fetch: F,
    ) -> Result<Option<V>, E>
    where
        V: Clone,
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<Option<V>, E>>,
    {
        self.get_or_try_refresh(key, size_of, |_| true, |_| fetch())
            .await
    }

    /// Like [`Self::get_or_try_fetch_opt`], but a cached value that `is_fresh` rejects is handed to
    /// `refresh`, which may return it again (e.g. after the origin answered `304 Not Modified`).
    pub async fn get_or_try_refresh<E, F, Fut>(
        &self,
        key: &str,
        size_of: impl FnOnce(&Arc<str>, &V) -> u64,
        is_fresh: impl Fn(&V) -> bool,
        refresh: F,
    ) -> Result<Option<V>, E>
    where
        V: Clone,
        F: FnOnce(Option<V>) -> Fut,
        Fut: Future<Output = Result<Option<V>, E>>,
    {
        if let Some(hit) = self.get(key).filter(&is_fresh) {
            return Ok(Some(hit));
        }
        // Bind `start_epoch` capture and flight-slot enrollment atomically under
        // `publish_lock.read()`, then drop the read guard BEFORE awaiting the per-key mutex.
        // Re-enroll if `clear()` detached our slot while we were queued so post-clear followers
        // coalesce in the new epoch.
        let arc_key: Arc<str> = Arc::from(key);
        let (start_epoch, _guard, stale) = loop {
            let (epoch, mut guard) = self.enroll_with_epoch(Arc::clone(&arc_key));
            guard.acquire().await;
            let cached = self.get(key);
            if cached.as_ref().is_some_and(&is_fresh) {
                return Ok(cached);
            }
            if self.clear_epoch() == epoch {
                break (epoch, guard, cached);
            }
        };
        let res = refresh(stale).await;
        if let Ok(Some(ref val)) = res {
            let bytes = size_of(&arc_key, val);
            self.put_if_epoch(arc_key, val.clone(), bytes, start_epoch);
        }
        res
    }

    pub fn remove(&self, key: &str) -> bool {
        if let Some((_, entry)) = self.map.remove(key) {
            if entry.bytes > 0 {
                self.budget.sub(entry.bytes);
            }
            true
        } else {
            false
        }
    }

    pub fn retain_keys(&self, mut keep: impl FnMut(&str) -> bool) {
        self.budget.remove_where(&self.map, |k, entry| {
            (!keep(k)).then_some(entry.bytes)
        });
    }

    /// Clear the cache, bumping `clear_epoch` and invoking `detach` while holding
    /// `publish_lock.write()` so external flight registries (such as `StripedFlights` on native
    /// targets) are detached atomically with the epoch advance and map wipe.
    pub fn clear_with(&self, detach: impl FnOnce()) {
        let _publish_guard = self
            .publish_lock
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.clear_epoch.fetch_add(1, Ordering::AcqRel);
        detach();
        self.inflight.clear();
        self.retain_keys(|_| false);
    }

    pub fn clear(&self) {
        self.clear_with(|| {});
    }

    #[inline(always)]
    pub fn current_bytes(&self) -> u64 {
        self.budget.current_bytes_acquire()
    }

    #[inline(always)]
    pub fn max_bytes(&self) -> u64 {
        self.budget.max_bytes()
    }

    /// Resize the cache budget in place, evicting excess `Ready` entries while preserving
    /// in-flight singleflight locks.
    pub fn set_max_bytes(&self, max_bytes: u64) {
        self.budget.set_max_bytes(max_bytes);
        if max_bytes == 0 {
            self.clear();
        } else {
            self.budget.evict_to_budget(self);
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    #[inline(always)]
    pub fn inflight_len(&self) -> usize {
        self.inflight.len()
    }
}

/// Reusable [`EvictTarget`] adapter over a [`SyncMap<K, E>`] whose entries carry an [`AtomicU64`]
/// recency stamp, supporting both count-bounded (`count_bounded`) and byte/weight-bounded
/// (`byte_bounded`) caches with rotating shard sampling.
pub struct StampedMapEvictTarget<'a, K, E> {
    map: &'a SyncMap<K, E>,
    stamp: fn(&E) -> &AtomicU64,
    units: Option<fn(&E) -> u64>,
}

impl<'a, K, E> StampedMapEvictTarget<'a, K, E> {
    /// Count-bounded eviction target (`current_usage() == Some(map.len() as u64)`, 1 unit per entry).
    #[inline]
    pub fn count_bounded(map: &'a SyncMap<K, E>, stamp: fn(&E) -> &AtomicU64) -> Self {
        Self {
            map,
            stamp,
            units: None,
        }
    }

    /// Byte- or weight-bounded eviction target (`current_usage() == None`, `units(entry)` freed per entry).
    #[inline]
    pub fn byte_bounded(
        map: &'a SyncMap<K, E>,
        stamp: fn(&E) -> &AtomicU64,
        units: fn(&E) -> u64,
    ) -> Self {
        Self {
            map,
            stamp,
            units: Some(units),
        }
    }
}

impl<K: Eq + Hash, E> std::fmt::Debug for StampedMapEvictTarget<'_, K, E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StampedMapEvictTarget")
            .field("len", &self.map.len())
            .field("count_bounded", &self.units.is_none())
            .finish_non_exhaustive()
    }
}

impl<K: Eq + Hash + Clone, E> EvictTarget for StampedMapEvictTarget<'_, K, E> {
    type Key = K;

    fn current_usage(&self) -> Option<u64> {
        self.units.is_none().then(|| self.map.len() as u64)
    }

    fn candidates(&self) -> Vec<(u64, K)> {
        let stamp = self.stamp;
        self.map
            .collect_candidates(|k, v| (stamp(v).load(Ordering::Relaxed), k.clone()))
    }

    fn sample_candidates(
        &self,
        start_shard: usize,
        shard_count: usize,
    ) -> Option<SampledCandidates<K>> {
        if self.map.shard_count() <= 1 {
            return None;
        }
        let stamp = self.stamp;
        Some(
            self.map
                .collect_candidates_in_shards(start_shard, shard_count, |k, v| {
                    (stamp(v).load(Ordering::Relaxed), k.clone())
                }),
        )
    }

    fn remove_if_cold(&self, key: &K, expected_stamp: u64) -> Option<u64> {
        let stamp = self.stamp;
        self.map
            .remove_if(key, |_, v| stamp(v).load(Ordering::Relaxed) == expected_stamp)
            .map(|(_, v)| self.units.map_or(1, |u| u(&v)))
    }

    fn remove_now(&self, key: &K) -> Option<u64> {
        self.map
            .remove(key)
            .map(|(_, v)| self.units.map_or(1, |u| u(&v)))
    }
}

impl<V> EvictTarget for SingleflightLruCache<V> {
    type Key = Arc<str>;

    fn candidates(&self) -> Vec<(u64, Arc<str>)> {
        StampedMapEvictTarget::byte_bounded(&self.map, |e| &e.last_used, |e| e.bytes).candidates()
    }

    fn sample_candidates(
        &self,
        start_shard: usize,
        shard_count: usize,
    ) -> Option<SampledCandidates<Arc<str>>> {
        StampedMapEvictTarget::byte_bounded(&self.map, |e| &e.last_used, |e| e.bytes)
            .sample_candidates(start_shard, shard_count)
    }

    fn remove_if_cold(&self, key: &Arc<str>, expected_stamp: u64) -> Option<u64> {
        StampedMapEvictTarget::byte_bounded(&self.map, |e| &e.last_used, |e| e.bytes)
            .remove_if_cold(key, expected_stamp)
    }

    fn remove_now(&self, key: &Arc<str>) -> Option<u64> {
        StampedMapEvictTarget::byte_bounded(&self.map, |e| &e.last_used, |e| e.bytes)
            .remove_now(key)
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
const STRIPED_FLIGHT_STRIPES: usize = 64;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
struct StripedFlight<Out> {
    tx: tokio::sync::watch::Sender<Option<Out>>,
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
type FlightStripe<Out> =
    std::sync::Mutex<std::collections::HashMap<Arc<str>, Arc<StripedFlight<Out>>>>;

/// Result of claiming a key in [`StripedFlights`]: a ready-cache hit (from `probe`), an active
/// [`StripedFlightOwner`] responsible for fetching and calling [`StripedFlightOwner::finish`],
/// or a `watch::Receiver` following an existing leader.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub enum FlightClaim<'a, H, Out> {
    Hit(H),
    Owner(StripedFlightOwner<'a, Out>),
    Follower(tokio::sync::watch::Receiver<Option<Out>>),
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl<H: std::fmt::Debug, Out> std::fmt::Debug for FlightClaim<'_, H, Out> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Hit(h) => f.debug_tuple("Hit").field(h).finish(),
            Self::Owner(o) => f.debug_tuple("Owner").field(o).finish(),
            Self::Follower(_) => f.debug_tuple("Follower").finish_non_exhaustive(),
        }
    }
}

/// Result of [`StripedFlights::claim_one_unprobed`]: either a newly registered owner or a
/// follower subscribed to an active in-flight fetch.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub enum UnprobedFlightClaim<'a, Out> {
    Owner(StripedFlightOwner<'a, Out>),
    Follower(tokio::sync::watch::Receiver<Option<Out>>),
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl<Out> std::fmt::Debug for UnprobedFlightClaim<'_, Out> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Owner(o) => f.debug_tuple("Owner").field(o).finish(),
            Self::Follower(_) => f.debug_tuple("Follower").finish_non_exhaustive(),
        }
    }
}

/// Active flight owner returned by [`StripedFlights::claim_one_unprobed`] or
/// [`StripedFlights::claim_many`].
///
/// Automatically detaches itself from its stripe on [`Drop`] if [`Self::finish`] was not called.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub struct StripedFlightOwner<'a, Out> {
    stripe: &'a FlightStripe<Out>,
    inflight: &'a AtomicUsize,
    key: Arc<str>,
    flight: Arc<StripedFlight<Out>>,
    start_epoch: u64,
    finished: bool,
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl<Out> std::fmt::Debug for StripedFlightOwner<'_, Out> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StripedFlightOwner")
            .field("key", &self.key)
            .field("start_epoch", &self.start_epoch)
            .field("finished", &self.finished)
            .finish_non_exhaustive()
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl<Out> StripedFlightOwner<'_, Out> {
    #[inline(always)]
    pub fn key(&self) -> &Arc<str> {
        &self.key
    }

    #[inline(always)]
    pub fn start_epoch(&self) -> u64 {
        self.start_epoch
    }

    fn remove_from_stripe(&self) {
        let mut guard = self
            .stripe
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(cur) = guard.get(&self.key)
            && Arc::ptr_eq(cur, &self.flight)
            && guard.remove(&self.key).is_some()
        {
            self.inflight.fetch_sub(1, Ordering::Relaxed);
        }
    }

    /// Insert `(key, value)` into `cache` while holding `cache`'s `publish_lock.read()` and this
    /// flight's stripe lock, ONLY if `cache.clear_epoch() == self.start_epoch` AND this owner is
    /// still the active flight (`Arc::ptr_eq`) in its stripe.
    ///
    /// Lock order: `cache.publish_lock.read() -> stripe.lock() -> ready map`, matching
    /// [`SingleflightLruCache::clear_with`] (`publish_lock.write() -> stripe.lock() -> ready map`).
    /// Returns `true` if the entry was published.
    pub fn put_if_current<V>(
        &self,
        cache: &SingleflightLruCache<V>,
        key: Arc<str>,
        value: V,
        bytes: u64,
    ) -> bool {
        let _publish_guard = cache
            .publish_lock
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if cache.clear_epoch.load(Ordering::Acquire) != self.start_epoch {
            return false;
        }
        let guard = self
            .stripe
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let is_active = guard
            .get(&self.key)
            .is_some_and(|cur| Arc::ptr_eq(cur, &self.flight));
        if is_active {
            cache.put(key, value, bytes);
            true
        } else {
            false
        }
    }

    /// Detach this flight from its stripe (if still active) and broadcast `Some(out)` to all
    /// followers (even if detached by a concurrent [`StripedFlights::clear_all`]).
    pub fn finish(mut self, out: Out) {
        self.remove_from_stripe();
        let _ = self.flight.tx.send(Some(out));
        self.finished = true;
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl<Out> Drop for StripedFlightOwner<'_, Out> {
    fn drop(&mut self) {
        if !self.finished {
            self.remove_from_stripe();
        }
    }
}

/// 64-stripe `tokio::sync::watch` singleflight coalescer for single-key (`claim_one_unprobed`)
/// and per-group batched (`claim_many`) async fetches.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub struct StripedFlights<Out> {
    stripes: Box<[FlightStripe<Out>]>,
    inflight: AtomicUsize,
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl<Out> Default for StripedFlights<Out> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl<Out> std::fmt::Debug for StripedFlights<Out> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StripedFlights")
            .field("stripes", &self.stripes.len())
            .field("inflight", &self.inflight.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl<Out> StripedFlights<Out> {
    pub fn new() -> Self {
        Self {
            stripes: (0..STRIPED_FLIGHT_STRIPES)
                .map(|_| std::sync::Mutex::new(std::collections::HashMap::new()))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            inflight: AtomicUsize::new(0),
        }
    }

    #[inline]
    fn stripe_for(&self, group: &str) -> &FlightStripe<Out> {
        use std::hash::Hasher;
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        group.hash(&mut hasher);
        let idx = (hasher.finish() as usize) % self.stripes.len();
        &self.stripes[idx]
    }

    #[inline(always)]
    pub fn inflight_len(&self) -> usize {
        self.inflight.load(Ordering::Relaxed)
    }

    #[inline]
    fn enroll_in_stripe<'a>(
        &'a self,
        stripe: &'a FlightStripe<Out>,
        guard: &mut std::collections::HashMap<Arc<str>, Arc<StripedFlight<Out>>>,
        key: &Arc<str>,
        start_epoch: u64,
    ) -> UnprobedFlightClaim<'a, Out> {
        if let Some(existing) = guard.get(key) {
            UnprobedFlightClaim::Follower(existing.tx.subscribe())
        } else {
            let (tx, _rx) = tokio::sync::watch::channel(None);
            let flight = Arc::new(StripedFlight { tx });
            guard.insert(Arc::clone(key), Arc::clone(&flight));
            self.inflight.fetch_add(1, Ordering::Relaxed);
            UnprobedFlightClaim::Owner(StripedFlightOwner {
                stripe,
                inflight: &self.inflight,
                key: Arc::clone(key),
                flight,
                start_epoch,
                finished: false,
            })
        }
    }

    /// Atomically classify a single key under its stripe lock as a follower of an existing
    /// in-flight fetch or a newly owned miss, capturing `epoch_fn()` inside the stripe lock.
    pub fn claim_one_unprobed(
        &self,
        key: &Arc<str>,
        epoch_fn: impl FnOnce() -> u64,
    ) -> UnprobedFlightClaim<'_, Out> {
        let stripe = self.stripe_for(key);
        let mut guard = stripe
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let start_epoch = epoch_fn();
        self.enroll_in_stripe(stripe, &mut guard, key, start_epoch)
    }

    /// Atomically classify an ordered batch of keys belonging to `group` under a single stripe
    /// lock so concurrent overlapping multi-range misses coalesce cleanly without fragmenting
    /// across leaders, capturing `epoch_fn()` inside the stripe lock and mapping each claim
    /// directly into `Vec<R>` in a single allocation.
    pub fn claim_many<'a, H, R>(
        &'a self,
        group: &str,
        keys: &[Arc<str>],
        epoch_fn: impl FnOnce() -> u64,
        mut probe: impl FnMut(&Arc<str>) -> Option<H>,
        mut map_claim: impl FnMut(FlightClaim<'a, H, Out>) -> R,
    ) -> Vec<R> {
        let stripe = self.stripe_for(group);
        // Declare `claims` BEFORE locking `stripe` so if `probe` or `map_claim` panics mid-batch,
        // `guard` drops before `claims` unwinds and `StripedFlightOwner::drop` can re-acquire the
        // stripe mutex without self-deadlocking.
        let mut claims = Vec::with_capacity(keys.len());
        let mut guard = stripe
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let start_epoch = epoch_fn();
        for key in keys {
            let claim = if let Some(hit) = probe(key) {
                FlightClaim::Hit(hit)
            } else {
                match self.enroll_in_stripe(stripe, &mut guard, key, start_epoch) {
                    UnprobedFlightClaim::Owner(o) => FlightClaim::Owner(o),
                    UnprobedFlightClaim::Follower(rx) => FlightClaim::Follower(rx),
                }
            };
            claims.push(map_claim(claim));
        }
        claims
    }

    /// Detach all active flights across all 64 stripes. Intended to be called inside
    /// [`SingleflightLruCache::clear_with`].
    pub fn clear_all(&self) {
        for stripe in self.stripes.iter() {
            let mut guard = stripe
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let detached = guard.len();
            guard.clear();
            if detached > 0 {
                self.inflight.fetch_sub(detached, Ordering::Relaxed);
            }
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
