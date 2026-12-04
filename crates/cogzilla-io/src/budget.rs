#![forbid(unsafe_code)]
//! Shared lock-free LRU eviction policy used by [`crate::SingleflightBlockCache`],
//! `DiskBlockCache`, `CogStore`'s URI cache, and downstream byte- or entry-bounded caches.
//!
//! All caches share:
//! - atomic usage accounting (`add` / batched saturating `sub`) or live target-reported count
//!   (`EvictTarget::current_usage`),
//! - a shared logical recency clock (`touch` / zero-write `touch_hit`),
//! - a single-evictor CAS guard with an RAII reset and Dekker `SeqCst` handoff fences so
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
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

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
    max: AtomicU64,
    evicting: AtomicBool,
    clock: AtomicU64,
    shard_cursor: AtomicUsize,
    /// Shards per sampled pass, adapted to hold [`MIN_SAMPLE_CANDIDATES`]..=[`MAX_SAMPLE_CANDIDATES`].
    sample_window: AtomicUsize,
}

impl ByteBudget {
    pub const fn new(max_bytes: u64) -> Self {
        Self {
            current: AtomicU64::new(0),
            max: AtomicU64::new(max_bytes),
            evicting: AtomicBool::new(false),
            clock: AtomicU64::new(0),
            shard_cursor: AtomicUsize::new(0),
            sample_window: AtomicUsize::new(1),
        }
    }

    #[inline(always)]
    pub fn max_bytes(&self) -> u64 {
        self.max.load(Ordering::Acquire)
    }

    /// Atomically update the budget ceiling in place. Callers should invoke
    /// [`Self::evict_to_budget`] afterward to shed excess `Ready` entries.
    #[inline(always)]
    pub fn set_max_bytes(&self, max_bytes: u64) {
        self.max.store(max_bytes, Ordering::Release);
    }

    #[inline(always)]
    pub fn current_bytes(&self) -> u64 {
        self.current.load(Ordering::Relaxed)
    }

    #[inline(always)]
    pub fn current_bytes_acquire(&self) -> u64 {
        self.current.load(Ordering::Acquire)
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
        if entry_stamp.load(Ordering::Relaxed) != cur {
            entry_stamp.store(cur, Ordering::Relaxed);
        }
    }

    /// Reserve `bytes` in the budget and return the updated total.
    #[inline(always)]
    pub fn add(&self, bytes: u64) -> u64 {
        self.current.fetch_add(bytes, Ordering::AcqRel) + bytes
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

    /// Run the single-evictor loop with two-pass cold-first eviction until
    /// usage `<= max_bytes` or no evictable entries remain. Re-reads `self.max` on every check
    /// so an in-progress evictor honors concurrent [`Self::set_max_bytes`] shrinks.
    pub fn evict_to_budget<T: EvictTarget>(&self, target: &T) {
        self.evict_with_limit(target, || self.max.load(Ordering::Acquire));
    }

    /// Same as [`Self::evict_to_budget`], but using an explicit per-call `limit` (used by
    /// count-bounded caches whose cap is supplied per store, e.g. `io.max_open_uris()`).
    pub fn evict_to_limit<T: EvictTarget>(&self, target: &T, limit: u64) {
        self.evict_with_limit(target, || limit);
    }

    /// Same as [`Self::evict_to_budget`], re-evaluating `limit_fn` on every check (including
    /// after releasing the single-evictor guard) so concurrent budget shrinks are never missed.
    pub fn evict_with_limit<T: EvictTarget>(&self, target: &T, limit_fn: impl Fn() -> u64) {
        let usage = || {
            target
                .current_usage()
                .unwrap_or_else(|| self.current.load(Ordering::Acquire))
        };
        let track_atomic = target.current_usage().is_none();

        let mut exhausted_passes = 0u8;
        // The insert that triggered this call took the newest stamp, `clock - 1` (strictly newer
        // than any prior `touch_hit`, which took at most `clock - 2`). Pass 1 never removes an
        // entry stamped at or after `protect_from`, across both inner passes and outer
        // Dekker-handoff retries (each pass advances the clock, so recomputing it per pass or
        // retry would expose the triggering entry).
        let mut protect_from = self.clock.load(Ordering::Relaxed).saturating_sub(1);

        loop {
            let limit = limit_fn();
            if usage() <= limit {
                return;
            }
            // Dekker fence pair (writer side): ensure our prior insert / `add()` is globally
            // visible before we observe `evicting` in the CAS below, matching the post-release
            // fence after `Reset::drop` so a racing writer and exiting evictor cannot both miss
            // each other.
            std::sync::atomic::fence(Ordering::SeqCst);
            // Non-blocking guard: at most 1 worker evicts while all other workers stay lock-free.
            if self
                .evicting
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
            {
                return;
            }

            let mut exhausted = false;
            {
                struct Reset<'a>(&'a AtomicBool);
                impl Drop for Reset<'_> {
                    fn drop(&mut self) {
                        self.0.store(false, Ordering::Release);
                    }
                }
                let _reset = Reset(&self.evicting);

                // Drain until within cap with rotating shard samples; see the module docs.
                let mut sample_shards = self.sample_window.load(Ordering::Relaxed).max(1);
                let mut total_shards_hint = 1usize;
                let mut force_full_sweep = false;
                let mut supports_sampling = true;
                loop {
                    let limit = limit_fn();
                    let cur = usage();
                    if cur <= limit {
                        break;
                    }
                    let excess = cur - limit;

                    let (mut candidates, used_full_sweep) =
                        if force_full_sweep || !supports_sampling {
                            (target.candidates(), true)
                        } else {
                            let start_shard = self
                                .shard_cursor
                                .fetch_add(sample_shards, Ordering::Relaxed);
                            match target.sample_candidates(start_shard, sample_shards) {
                                Some((cands, total_shards)) => {
                                    total_shards_hint = total_shards.max(1);
                                    let full = sample_shards >= total_shards_hint;
                                    if !full && cands.len() < MIN_SAMPLE_CANDIDATES {
                                        sample_shards = (sample_shards * 2).min(total_shards_hint);
                                        self.sample_window.store(sample_shards, Ordering::Relaxed);
                                        continue;
                                    }
                                    if cands.len() > MAX_SAMPLE_CANDIDATES && sample_shards > 1 {
                                        self.sample_window
                                            .fetch_min(sample_shards / 2, Ordering::Relaxed);
                                    }
                                    (cands, full)
                                }
                                None => {
                                    supports_sampling = false;
                                    (target.candidates(), true)
                                }
                            }
                        };

                    // Drop a fraction of the window's share of the budget; see `MIN_DROP_DIVISOR`.
                    // Unsampled targets always pay for a full-cache scan, so they keep the
                    // coarser 25% (`limit / 4`) hysteresis to avoid frequent full sweeps.
                    let hysteresis = if supports_sampling {
                        let window_shards = if used_full_sweep {
                            total_shards_hint
                        } else {
                            sample_shards
                        };
                        let share = (u128::from(limit) * window_shards as u128
                            / total_shards_hint as u128) as u64;
                        let mean_entry = share / candidates.len().max(1) as u64;
                        let divisor = (mean_entry / DROP_DIVISOR_UNIT)
                            .clamp(MIN_DROP_DIVISOR, MAX_DROP_DIVISOR);
                        share / divisor
                    } else {
                        limit / 4
                    };
                    let target_drop = excess.max(hysteresis).max(1);

                    if candidates.is_empty() {
                        exhausted = true;
                        break;
                    }
                    // Advance the clock by 2 so a hit during this pass restamps its entry (making
                    // `remove_if_cold` refuse it) and so refreshing `protect_from` to `clock - 1`
                    // after a Pass-2 full sweep places all pre-pass entries below `protect_from`.
                    self.clock.fetch_add(2, Ordering::Relaxed);
                    // Sort the full candidate sample so eviction recency is strictly oldest-first
                    // however much of the sample `target_drop` takes.
                    candidates.sort_unstable_by_key(|(stamp, _)| *stamp);

                    let mut dropped = 0u64;
                    let mut skipped: Vec<T::Key> = Vec::new();

                    // Pass 1: drop genuinely cold entries whose recency stamp hasn't advanced
                    // and that were not just inserted or hit (`stamp < protect_from`).
                    for (stamp, key) in candidates {
                        if dropped >= target_drop {
                            break;
                        }
                        if stamp >= protect_from {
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
                    if track_atomic && dropped > 0 {
                        self.sub(dropped);
                    }

                    // Pass 2: only on a full sweep — if concurrent reads touched every candidate
                    // and we are still over cap, evict the oldest entries regardless of recent hits
                    // so memory stays strictly bounded. On a partial shard sample, skip Pass 2 and
                    // widen/escalate the sample instead so a just-inserted large entry is never
                    // self-evicted while cold entries exist in other shards.
                    let mut pass2_dropped = 0u64;
                    if used_full_sweep && dropped < target_drop && usage() > limit {
                        for key in skipped {
                            let est = if track_atomic {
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
                        if track_atomic && pass2_dropped > 0 {
                            self.sub(pass2_dropped);
                        }
                    }

                    let total_dropped = dropped.saturating_add(pass2_dropped);
                    if total_dropped == 0 {
                        if used_full_sweep {
                            exhausted = true;
                            break;
                        }
                        // Partial shard sample yielded 0 evictions (e.g. pinned entries in sampled
                        // shards); escalate directly to an exact full sweep before giving up.
                        force_full_sweep = true;
                    } else if used_full_sweep {
                        // A full sweep made progress; return to sampled windows for any remaining
                        // passes instead of staying stuck in full-sweep mode.
                        force_full_sweep = false;
                        if pass2_dropped > 0 {
                            // Pass 2 ran on a full sweep, proving no evictable entries
                            // `< protect_from` remain. Refresh `protect_from` so later passes
                            // under sustained concurrent writes don't repeatedly stall on Pass 1.
                            protect_from = self.clock.load(Ordering::Relaxed).saturating_sub(1);
                        }
                    } else if total_dropped < target_drop {
                        // Gently widen sample if one shard window wasn't enough to satisfy `target_drop`.
                        sample_shards = (sample_shards * 2).min(total_shards_hint);
                    }
                }
            }

            // Dekker fence pair (evictor side): ensure `evicting = false` is globally visible
            // before re-reading `usage()` to close the lost-wakeup race where another thread
            // inserted while we were exiting `evict_to_limit`.
            std::sync::atomic::fence(Ordering::SeqCst);
            if usage() <= limit_fn() {
                return;
            }
            if exhausted {
                // Allow one retry in case a concurrent writer had reserved bytes via `add()`
                // before finishing its map insert and bounced off `evicting == true`; stop on
                // the second consecutive exhausted pass so pinned/unremovable caches never spin.
                if exhausted_passes >= 1 {
                    return;
                }
                exhausted_passes += 1;
            } else {
                exhausted_passes = 0;
            }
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
        let mut now = self.budget.add(bytes);
        let stamp = self.budget.touch();
        if let Some(old) = self.map.insert(
            key,
            LruEntry {
                value,
                bytes,
                last_used: AtomicU64::new(stamp),
            },
        ) {
            now = self.budget.sub(old.bytes);
        }
        if now > self.budget.max_bytes() {
            self.budget.evict_to_budget(self);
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
        if let Some(hit) = self.get(key) {
            return Ok(hit);
        }
        // Bind `start_epoch` capture and flight-slot enrollment atomically under
        // `publish_lock.read()`, then drop the read guard BEFORE awaiting the per-key mutex.
        // If `clear()` detached our flight slot while we were queued behind an earlier leader,
        // re-enroll in the current epoch so post-clear followers coalesce into one fetch and
        // publish into the new epoch instead of refetching serially under the stale epoch.
        let arc_key: Arc<str> = Arc::from(key);
        let (start_epoch, _guard) = loop {
            let (epoch, mut guard) = self.enroll_with_epoch(Arc::clone(&arc_key));
            guard.acquire().await;
            if let Some(hit) = self.get(key) {
                return Ok(hit);
            }
            if self.clear_epoch() == epoch {
                break (epoch, guard);
            }
        };
        let res = fetch().await;
        if let Ok(ref val) = res {
            let bytes = size_of(&arc_key, val);
            self.put_if_epoch(arc_key, val.clone(), bytes, start_epoch);
        }
        res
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
        let mut removed = 0u64;
        self.map.retain(|k, entry| {
            if keep(k) {
                true
            } else {
                removed = removed.saturating_add(entry.bytes);
                false
            }
        });
        if removed > 0 {
            self.budget.sub(removed);
        }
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
        let mut removed = 0u64;
        self.map.retain(|_, entry| {
            removed = removed.saturating_add(entry.bytes);
            false
        });
        if removed > 0 {
            self.budget.sub(removed);
        }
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
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize};
    use std::sync::{Barrier, Condvar, Mutex};
    use std::thread;

    struct TestEntry {
        bytes: u64,
        last_used: AtomicU64,
    }

    struct InstrumentedTarget {
        map: SyncMap<u64, TestEntry>,
        budget: ByteBudget,
        use_live_count: bool,
        active_evictors: AtomicUsize,
        max_concurrent_evictors: AtomicUsize,
        /// Optional hook invoked inside `candidates()` (after the evictor has entered the guard
        /// and observed `cur > limit`).
        on_candidates: Mutex<Option<Box<dyn Fn() + Send + Sync>>>,
        /// Optional hook invoked inside `current_usage()` when `use_live_count` is true, or
        /// after `remove_if_cold` returns, to deterministically widen the evictor-exit race.
        on_after_remove: Mutex<Option<Box<dyn Fn() + Send + Sync>>>,
        pinned: AtomicBool,
    }

    impl InstrumentedTarget {
        fn new(max_bytes: u64) -> Self {
            Self {
                map: SyncMap::new(),
                budget: ByteBudget::new(max_bytes),
                use_live_count: false,
                active_evictors: AtomicUsize::new(0),
                max_concurrent_evictors: AtomicUsize::new(0),
                on_candidates: Mutex::new(None),
                on_after_remove: Mutex::new(None),
                pinned: AtomicBool::new(false),
            }
        }

        fn new_count_bounded(max_entries: u64) -> Self {
            let mut t = Self::new(max_entries);
            t.use_live_count = true;
            t
        }

        fn insert(&self, key: u64, bytes: u64) {
            let stamp = self.budget.touch();
            if self.use_live_count {
                self.map.insert(
                    key,
                    TestEntry {
                        bytes: 1,
                        last_used: AtomicU64::new(stamp),
                    },
                );
                if (self.map.len() as u64) > self.budget.max_bytes() {
                    self.budget.evict_to_budget(self);
                }
            } else {
                let mut now = self.budget.add(bytes);
                if let Some(old) = self.map.insert(
                    key,
                    TestEntry {
                        bytes,
                        last_used: AtomicU64::new(stamp),
                    },
                ) {
                    now = self.budget.sub(old.bytes);
                }
                if now > self.budget.max_bytes() {
                    self.budget.evict_to_budget(self);
                }
            }
        }

        fn touch_key(&self, key: u64) {
            self.map.with_value(&key, |entry| {
                self.budget.touch_hit(&entry.last_used);
            });
        }

        fn actual_bytes(&self) -> u64 {
            let mut total = 0u64;
            let entries = self.map.collect_candidates(|_, v| v.bytes);
            for b in entries {
                total += b;
            }
            total
        }

        fn record_evictor_enter(&self) {
            let cur = self.active_evictors.fetch_add(1, Ordering::SeqCst) + 1;
            self.max_concurrent_evictors.fetch_max(cur, Ordering::SeqCst);
        }

        fn record_evictor_exit(&self) {
            self.active_evictors.fetch_sub(1, Ordering::SeqCst);
        }
    }

    impl EvictTarget for InstrumentedTarget {
        type Key = u64;

        fn current_usage(&self) -> Option<u64> {
            self.use_live_count.then(|| self.map.len() as u64)
        }

        fn candidates(&self) -> Vec<(u64, u64)> {
            self.record_evictor_enter();
            let hook = self.on_candidates.lock().unwrap().take();
            if let Some(f) = hook {
                f();
            }
            let out = self
                .map
                .collect_candidates(|k, v| (v.last_used.load(Ordering::Relaxed), *k));
            self.record_evictor_exit();
            out
        }

        fn remove_if_cold(&self, key: &u64, expected_stamp: u64) -> Option<u64> {
            self.record_evictor_enter();
            let removed = if self.pinned.load(Ordering::Acquire) {
                None
            } else {
                self.map
                    .remove_if(key, |_, v| {
                        v.last_used.load(Ordering::Relaxed) == expected_stamp
                    })
                    .map(|(_, v)| v.bytes)
            };
            self.record_evictor_exit();
            if removed.is_some() {
                let hook = self.on_after_remove.lock().unwrap().take();
                if let Some(f) = hook {
                    f();
                }
            }
            removed
        }

        fn remove_now(&self, key: &u64) -> Option<u64> {
            self.record_evictor_enter();
            let removed = if self.pinned.load(Ordering::Acquire) {
                None
            } else {
                self.map.remove(key).map(|(_, v)| v.bytes)
            };
            self.record_evictor_exit();
            removed
        }
    }

    #[test]
    fn byte_budget_handoff_when_writer_races_evictor_exit() {
        // Deterministically force the exact race from #1022:
        // 1. Writer 1 trips budget (limit=40) and becomes the sole evictor.
        // 2. Right after Writer 1 removes an entry and brings usage <= limit (still holding
        //    `evicting == true`), it pauses and wakes Writer 2.
        // 3. Writer 2 inserts entries pushing usage > limit and calls `evict_to_budget`, which
        //    bounces off `evicting == true` and returns immediately.
        // 4. Writer 1 resumes, releases `evicting`, and MUST re-check and evict Writer 2's excess
        //    so the settled cache respects the budget and accounting matches remaining entries.
        let target = Arc::new(InstrumentedTarget::new(40));
        target.insert(1, 20);
        target.insert(2, 20);
        assert_eq!(target.budget.current_bytes(), 40);

        let gate = Arc::new((Mutex::new(0u8), Condvar::new()));
        let gate_evictor = Arc::clone(&gate);
        *target.on_after_remove.lock().unwrap() = Some(Box::new(move || {
            let (lock, cv) = &*gate_evictor;
            let mut state = lock.lock().unwrap();
            *state = 1; // tell Writer 2: evictor has dropped usage <= limit, still holds guard
            cv.notify_all();
            while *state < 2 {
                state = cv.wait(state).unwrap();
            }
        }));

        let t1 = Arc::clone(&target);
        let h1 = thread::spawn(move || {
            t1.insert(3, 20); // trips 60 > 40, enters evictor
        });

        // Wait until Writer 1 is paused inside eviction while holding `evicting == true`.
        {
            let (lock, cv) = &*gate;
            let mut state = lock.lock().unwrap();
            while *state < 1 {
                state = cv.wait(state).unwrap();
            }
        }

        // Writer 2 inserts 40 bytes while `evicting == true`; its `evict_to_budget` sees the
        // guard held and returns without evicting.
        target.insert(4, 20);
        target.insert(5, 20);
        assert!(
            target.budget.current_bytes() > target.budget.max_bytes(),
            "writer 2 should have pushed usage above budget while writer 1 held evicting"
        );

        // Release Writer 1 so it exits the inner loop, drops `evicting`, and performs the
        // post-release Dekker re-check.
        {
            let (lock, cv) = &*gate;
            let mut state = lock.lock().unwrap();
            *state = 2;
            cv.notify_all();
        }

        h1.join().unwrap();

        assert_eq!(
            target.max_concurrent_evictors.load(Ordering::SeqCst),
            1,
            "at most one worker may own eviction at any time"
        );
        assert!(
            target.budget.current_bytes() <= target.budget.max_bytes(),
            "settled usage {} must be <= budget {}",
            target.budget.current_bytes(),
            target.budget.max_bytes()
        );
        assert_eq!(
            target.budget.current_bytes(),
            target.actual_bytes(),
            "atomic accounting must exactly match remaining entries"
        );
    }

    #[test]
    fn byte_budget_handoff_when_writer_races_empty_candidates_evictor_exit() {
        // Simulates a writer reserving bytes via `budget.add()` before inserting into the map,
        // while another evictor observes `candidates().is_empty()` and then exits after the
        // writer finishes `map.insert()` and bounces off `evicting == true`.
        let target = Arc::new(InstrumentedTarget::new(20));

        // Pre-reserve 30 bytes with no map entry yet so Thread 1 enters `evict_to_budget` and
        // hits `candidates()`.
        target.budget.add(30);

        let gate = Arc::new((Mutex::new(0u8), Condvar::new()));
        let gate_evictor = Arc::clone(&gate);
        *target.on_candidates.lock().unwrap() = Some(Box::new(move || {
            let (lock, cv) = &*gate_evictor;
            let mut state = lock.lock().unwrap();
            *state = 1;
            cv.notify_all();
            while *state < 2 {
                state = cv.wait(state).unwrap();
            }
        }));

        let t1 = Arc::clone(&target);
        let h1 = thread::spawn(move || {
            t1.budget.evict_to_budget(&*t1);
        });

        // Wait until Thread 1 is inside `candidates()` (about to observe an empty map).
        {
            let (lock, cv) = &*gate;
            let mut state = lock.lock().unwrap();
            while *state < 1 {
                state = cv.wait(state).unwrap();
            }
        }

        // Release Thread 1 to finish `candidates()` (returning empty), then immediately insert
        // the map entry matching the pre-reserved 30 bytes and call `evict_to_budget`.
        // Even if Thread 2 bounces off `evicting == true`, Thread 1's single exhausted retry
        // must pick up the entry and bring usage <= 20.
        let stamp = target.budget.touch();
        target.map.insert(
            99,
            TestEntry {
                bytes: 30,
                last_used: AtomicU64::new(stamp),
            },
        );
        {
            let (lock, cv) = &*gate;
            let mut state = lock.lock().unwrap();
            *state = 2;
            cv.notify_all();
        }
        target.budget.evict_to_budget(&*target);
        h1.join().unwrap();

        assert_eq!(target.max_concurrent_evictors.load(Ordering::SeqCst), 1);
        assert!(
            target.budget.current_bytes() <= target.budget.max_bytes(),
            "settled usage {} must be <= budget {}",
            target.budget.current_bytes(),
            target.budget.max_bytes()
        );
        assert_eq!(target.budget.current_bytes(), target.actual_bytes());
    }

    #[test]
    fn byte_budget_pinned_entries_terminate_without_spinning() {
        let target = InstrumentedTarget::new(20);
        target.pinned.store(true, Ordering::Release);
        target.insert(1, 15);
        target.insert(2, 15); // over budget, but all entries are pinned/unremovable
        assert_eq!(target.budget.current_bytes(), 30);
        assert_eq!(target.actual_bytes(), 30);
        assert_eq!(target.max_concurrent_evictors.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn byte_budget_concurrent_writers_and_readers_invariants() {
        // Multi-threaded stress test with concurrent writers and readers (triggering both Pass 1
        // and Pass 2 eviction) verifying:
        // - at most one evictor active at any instant,
        // - exact atomic accounting == sum of remaining entry bytes, and
        // - budget respected once all workers settle.
        for use_count in [false, true] {
            let target = Arc::new(if use_count {
                InstrumentedTarget::new_count_bounded(32)
            } else {
                InstrumentedTarget::new(320)
            });
            let n_writers = 4;
            let n_readers = 2;
            let barrier = Arc::new(Barrier::new(n_writers + n_readers));
            let done = Arc::new(AtomicBool::new(false));
            let mut handles = Vec::new();

            for w in 0..n_writers {
                let t = Arc::clone(&target);
                let b = Arc::clone(&barrier);
                handles.push(thread::spawn(move || {
                    b.wait();
                    for i in 0..400u64 {
                        let key = (w as u64) * 10_000 + (i % 128);
                        let sz = if use_count { 1 } else { ((i % 4) + 1) * 10 };
                        t.insert(key, sz);
                    }
                }));
            }

            for r in 0..n_readers {
                let t = Arc::clone(&target);
                let b = Arc::clone(&barrier);
                let d = Arc::clone(&done);
                handles.push(thread::spawn(move || {
                    b.wait();
                    let mut i = r as u64;
                    while !d.load(Ordering::Relaxed) {
                        t.touch_key((i % 4) * 10_000 + ((i * 7) % 128));
                        i = i.wrapping_add(1);
                    }
                }));
            }

            // Join writers first, then stop readers.
            for h in handles.drain(..n_writers) {
                h.join().unwrap();
            }
            done.store(true, Ordering::Relaxed);
            for h in handles {
                h.join().unwrap();
            }

            assert_eq!(
                target.max_concurrent_evictors.load(Ordering::SeqCst),
                1,
                "use_count={use_count}: at most one evictor may be active"
            );
            if use_count {
                assert!(
                    (target.map.len() as u64) <= target.budget.max_bytes(),
                    "count-bounded settled len {} must be <= cap {}",
                    target.map.len(),
                    target.budget.max_bytes()
                );
            } else {
                assert!(
                    target.budget.current_bytes() <= target.budget.max_bytes(),
                    "settled bytes {} must be <= budget {}",
                    target.budget.current_bytes(),
                    target.budget.max_bytes()
                );
                assert_eq!(
                    target.budget.current_bytes(),
                    target.actual_bytes(),
                    "atomic accounting must exactly match remaining entries"
                );
            }
        }
    }

    #[test]
    fn byte_budget_accounting_clock_and_large_partition_eviction() {
        let budget = ByteBudget::new(100);
        assert_eq!(budget.max_bytes(), 100);
        assert_eq!(budget.current_bytes(), 0);
        assert_eq!(budget.current_bytes_acquire(), 0);

        assert_eq!(budget.add(40), 40);
        assert_eq!(budget.add(35), 75);
        assert_eq!(budget.sub(25), 50);
        // Saturating subtract never underflows below 0.
        assert_eq!(budget.sub(999), 0);
        assert_eq!(budget.current_bytes(), 0);

        // touch() is monotonic; touch_hit() updates stamp to current clock without advancing clock.
        let t1 = budget.touch();
        let t2 = budget.touch();
        assert!(t2 > t1);
        let stamp = AtomicU64::new(t1);
        budget.touch_hit(&stamp);
        assert_eq!(stamp.load(Ordering::Relaxed), t2 + 1);

        // Exercise >256 candidates partition path (`select_nth_unstable_by_key`) in evict_to_limit.
        let target = InstrumentedTarget::new(200);
        for k in 0..300u64 {
            target.insert(k, 1);
        }
        assert!(target.budget.current_bytes() <= 200);
        assert_eq!(target.budget.current_bytes(), target.actual_bytes());
        // Most recent entries survived; oldest entries were evicted.
        assert!(target.map.contains_key(&299));
        assert!(!target.map.contains_key(&0));
    }

    #[test]
    fn singleflight_lru_cache_put_overwrite_lru_and_clear() {
        let cache: SingleflightLruCache<u32> = SingleflightLruCache::with_max_entry_bytes(100, 60);
        assert!(cache.is_empty());
        assert_eq!(cache.max_bytes(), 100);

        // Ignored sizes: 0, > max_entry_bytes, > max_bytes.
        cache.put(Arc::from("zero"), 1, 0);
        cache.put(Arc::from("too-big-entry"), 2, 61);
        cache.put(Arc::from("too-big-budget"), 3, 200);
        assert!(cache.is_empty());
        assert_eq!(cache.current_bytes(), 0);

        // Insert two 40-byte entries, touch "a" so "b" is colder, then insert "c" (40 bytes)
        // which exceeds 100 -> evicts cold "b" while keeping hot "a".
        cache.put(Arc::from("a"), 10, 40);
        cache.put(Arc::from("b"), 20, 40);
        assert_eq!(cache.current_bytes(), 80);
        assert_eq!(cache.get("a"), Some(10));
        cache.put(Arc::from("c"), 30, 40);
        assert!(cache.current_bytes() <= 100);
        assert_eq!(cache.get("a"), Some(10));
        assert_eq!(cache.get("c"), Some(30));
        assert_eq!(cache.get("b"), None);

        // Overwriting an existing key adjusts current_bytes accurately (shrink & grow).
        let before = cache.current_bytes();
        cache.put(Arc::from("a"), 11, 15);
        assert_eq!(cache.current_bytes(), before - 40 + 15);
        assert_eq!(cache.get("a"), Some(11));

        cache.put(Arc::from("a"), 12, 50);
        assert_eq!(cache.current_bytes(), before - 40 + 50);
        assert_eq!(cache.get("a"), Some(12));

        let dbg = format!("{cache:?}");
        assert!(dbg.contains("SingleflightLruCache"));

        cache.clear();
        assert!(cache.is_empty());
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.current_bytes(), 0);
    }

    #[cfg(feature = "native-io")]
    #[tokio::test]
    async fn singleflight_lru_cache_fetch_and_fetch_opt_error_and_none_handling() {
        let cache: SingleflightLruCache<String> = SingleflightLruCache::new(1024);
        let calls = AtomicUsize::new(0);

        // Err is not cached and cleans up inflight lock.
        let err: Result<String, &str> = cache
            .get_or_try_fetch(
                "k1",
                |_, v| v.len() as u64,
                || async {
                    calls.fetch_add(1, Ordering::Relaxed);
                    Err("boom")
                },
            )
            .await;
        assert_eq!(err, Err("boom"));
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.inflight_len(), 0);

        // Ok is cached; second call hits cache without invoking fetch.
        let ok1: Result<String, &str> = cache
            .get_or_try_fetch(
                "k1",
                |_, v| v.len() as u64,
                || async {
                    calls.fetch_add(1, Ordering::Relaxed);
                    Ok("hello".to_string())
                },
            )
            .await;
        assert_eq!(ok1.as_deref(), Ok("hello"));
        let ok2: Result<String, &str> = cache
            .get_or_try_fetch(
                "k1",
                |_, v| v.len() as u64,
                || async {
                    calls.fetch_add(1, Ordering::Relaxed);
                    Ok("should-not-run".to_string())
                },
            )
            .await;
        assert_eq!(ok2.as_deref(), Ok("hello"));
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        assert_eq!(cache.current_bytes(), 5);
        assert_eq!(cache.inflight_len(), 0);

        // get_or_try_fetch_opt: Ok(None) is NOT cached; Ok(Some) IS cached.
        let opt_none: Result<Option<String>, &str> = cache
            .get_or_try_fetch_opt("k2", |_, v| v.len() as u64, || async { Ok(None) })
            .await;
        assert_eq!(opt_none, Ok(None));
        assert_eq!(cache.get("k2"), None);
        assert_eq!(cache.inflight_len(), 0);

        let opt_some: Result<Option<String>, &str> = cache
            .get_or_try_fetch_opt("k2", |_, v| v.len() as u64, || async {
                Ok(Some("world".to_string()))
            })
            .await;
        assert_eq!(opt_some, Ok(Some("world".to_string())));
        assert_eq!(cache.get("k2").as_deref(), Some("world"));
        assert_eq!(cache.inflight_len(), 0);
    }

    #[test]
    fn shard_sampled_eviction_keeps_lru_cache_strictly_bounded() {
        // 2048-entry cap (128 KiB / 64 B): sampled passes must keep the cache near full on any
        // host, whatever shard count its core count selects.
        let cache: SingleflightLruCache<Vec<u8>> = SingleflightLruCache::new(2048 * 64);
        for i in 0..4000u32 {
            let key: Arc<str> = Arc::from(format!("tile/{i}"));
            cache.put(key, vec![0u8; 64], 64);
        }
        assert!(
            cache.current_bytes() <= cache.max_bytes(),
            "cache exceeded budget: {} > {}",
            cache.current_bytes(),
            cache.max_bytes()
        );
        // Should retain ~95-100% of budget (no 25% cliff).
        assert!(
            cache.current_bytes() >= (cache.max_bytes() * 95) / 100,
            "excessive eviction cliff: {} vs max {}",
            cache.current_bytes(),
            cache.max_bytes()
        );
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[test]
    fn shard_sampled_eviction_falls_back_to_full_sweep_when_sample_pinned() {
        // Construct a sharded target where every entry in the first quarter of the shards is
        // unremovable (returning None from remove_if_cold / remove_now), while other shards have
        // evictable entries. The sampled windows start at shard 0 and stay inside that quarter,
        // so they yield 0 dropped entries and MUST escalate to a full sweep instead of giving up.
        struct PartiallyPinnedTarget {
            map: SyncMap<u64, TestEntry>,
            budget: ByteBudget,
            pinned_keys: std::collections::HashSet<u64>,
            full_sweeps: AtomicUsize,
        }

        impl EvictTarget for PartiallyPinnedTarget {
            type Key = u64;

            fn candidates(&self) -> Vec<(u64, u64)> {
                self.full_sweeps.fetch_add(1, Ordering::Relaxed);
                self.map
                    .collect_candidates(|k, v| (v.last_used.load(Ordering::Relaxed), *k))
            }

            fn sample_candidates(
                &self,
                start_shard: usize,
                shard_count: usize,
            ) -> Option<SampledCandidates<u64>> {
                if self.map.shard_count() <= 1 {
                    return None;
                }
                Some(
                    self.map
                        .collect_candidates_in_shards(start_shard, shard_count, |k, v| {
                            (v.last_used.load(Ordering::Relaxed), *k)
                        }),
                )
            }

            fn remove_if_cold(&self, key: &u64, expected_stamp: u64) -> Option<u64> {
                if self.pinned_keys.contains(key) {
                    return None;
                }
                self.map
                    .remove_if(key, |_, v| {
                        v.last_used.load(Ordering::Relaxed) == expected_stamp
                    })
                    .map(|(_, v)| v.bytes)
            }

            fn remove_now(&self, key: &u64) -> Option<u64> {
                if self.pinned_keys.contains(key) {
                    return None;
                }
                self.map.remove(key).map(|(_, v)| v.bytes)
            }
        }

        let map = SyncMap::new();
        let budget = ByteBudget::new(1024 * 64);
        // Insert 2048 entries; the window doubles from 1 shard until it holds 64 candidates,
        // which needs about 1/32 of the shards and ends before 1/8 of them.
        for k in 0..2048u64 {
            let stamp = budget.touch();
            budget.add(64);
            map.insert(
                k,
                TestEntry {
                    bytes: 64,
                    last_used: AtomicU64::new(stamp),
                },
            );
        }
        // Pin every key in the first quarter of the shards.
        let mut pinned_keys = std::collections::HashSet::new();
        map.for_each_in_shards(0, map.shard_count() / 4, |k, _| {
            pinned_keys.insert(*k);
        });
        assert!(
            pinned_keys.len() >= 64,
            "expected >= 64 keys in the first quarter of the shards, got {}",
            pinned_keys.len()
        );

        let target = PartiallyPinnedTarget {
            map,
            budget,
            pinned_keys,
            full_sweeps: AtomicUsize::new(0),
        };
        target.budget.evict_to_budget(&target);

        assert!(
            target.full_sweeps.load(Ordering::Relaxed) >= 1,
            "expected escalation to full sweep after pinned samples yielded 0 drops"
        );
        assert!(
            target.budget.current_bytes() <= target.budget.max_bytes(),
            "settled usage {} must be <= budget {}",
            target.budget.current_bytes(),
            target.budget.max_bytes()
        );
    }

    /// Minimal byte-bounded target over a map with a chosen shard count.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    struct ShardedTarget {
        map: SyncMap<u64, TestEntry>,
        budget: ByteBudget,
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    impl ShardedTarget {
        fn new(shards: usize, max_bytes: u64) -> Self {
            Self {
                map: SyncMap::with_shard_count(shards, 0),
                budget: ByteBudget::new(max_bytes),
            }
        }

        fn insert(&self, key: u64, bytes: u64) {
            let now = self.budget.add(bytes);
            let stamp = self.budget.touch();
            self.map.insert(
                key,
                TestEntry {
                    bytes,
                    last_used: AtomicU64::new(stamp),
                },
            );
            if now > self.budget.max_bytes() {
                self.budget.evict_to_budget(self);
            }
        }
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    impl EvictTarget for ShardedTarget {
        type Key = u64;

        fn candidates(&self) -> Vec<(u64, u64)> {
            self.map
                .collect_candidates(|k, v| (v.last_used.load(Ordering::Relaxed), *k))
        }

        fn sample_candidates(
            &self,
            start_shard: usize,
            shard_count: usize,
        ) -> Option<SampledCandidates<u64>> {
            Some(
                self.map
                    .collect_candidates_in_shards(start_shard, shard_count, |k, v| {
                        (v.last_used.load(Ordering::Relaxed), *k)
                    }),
            )
        }

        fn remove_if_cold(&self, key: &u64, expected_stamp: u64) -> Option<u64> {
            self.map
                .remove_if(key, |_, v| {
                    v.last_used.load(Ordering::Relaxed) == expected_stamp
                })
                .map(|(_, v)| v.bytes)
        }

        fn remove_now(&self, key: &u64) -> Option<u64> {
            self.map.remove(key).map(|(_, v)| v.bytes)
        }
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[test]
    fn sampled_eviction_keeps_the_cache_full_at_every_shard_count() {
        // The lowest occupancy seen over a long run of inserts must not depend on how many
        // shards the host's core count selects, from caches with a few entries per shard down
        // to ones with far fewer entries than shards.
        // (entries that fit, entry bytes, lowest occupancy allowed in percent): large entries
        // are costly to refetch, so their caches are kept fuller.
        const MIB: u64 = 1024 * 1024;
        for shards in [64usize, 256, 512] {
            for (cap, bytes, floor) in [
                (256u64, 64u64, 93u64),
                (2048, 64, 93),
                (32_768, 64, 93),
                (128, MIB, 97),
            ] {
                let t = ShardedTarget::new(shards, cap * bytes);
                let mut lowest = u64::MAX;
                for k in 0..cap * 4 {
                    t.insert(k, bytes);
                    let cur = t.budget.current_bytes();
                    assert!(cur <= t.budget.max_bytes(), "over budget at {shards} shards");
                    if k >= cap * 2 {
                        lowest = lowest.min(cur);
                    }
                }
                assert!(
                    lowest >= t.budget.max_bytes() * floor / 100,
                    "{shards} shards, {cap} entries of {bytes} bytes: occupancy fell to {lowest} of {}",
                    t.budget.max_bytes()
                );
            }
        }
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[test]
    fn insert_that_triggers_eviction_survives_it() {
        // One entry of 1/8 of the budget among small ones: making room for it takes several
        // passes, and none of them may remove the entry that was just inserted.
        const MIB: u64 = 1024 * 1024;
        for shards in [64usize, 256, 512] {
            for small in [4 * 1024u64, 64 * 1024] {
                let t = ShardedTarget::new(shards, 128 * MIB);
                let mut key = 0u64;
                for trial in 0..200 {
                    for _ in 0..(20 * MIB / small) {
                        key += 1;
                        t.insert(key, small);
                    }
                    key += 1;
                    t.insert(key, 16 * MIB);
                    assert!(
                        t.map.contains_key(&key),
                        "{shards} shards, {small}-byte entries, trial {trial}: the large entry was evicted by its own insert"
                    );
                    assert!(t.budget.current_bytes() <= t.budget.max_bytes());
                }
            }
        }
    }

    #[test]
    fn touch_hit_before_insert_does_not_tie_or_escalate_to_pass2() {
        // After a 100% hit-rate burst where every existing entry is stamped via `touch_hit`,
        // the next insert's `touch()` stamp must be strictly newer than all prior hits so
        // Pass 1 evicts the prior entries and protects the new insert without escalating to Pass 2.
        struct PassCountingTarget {
            map: SyncMap<u64, TestEntry>,
            budget: ByteBudget,
            pass1_removals: AtomicUsize,
            pass2_removals: AtomicUsize,
        }

        impl EvictTarget for PassCountingTarget {
            type Key = u64;

            fn candidates(&self) -> Vec<(u64, u64)> {
                self.map
                    .collect_candidates(|k, v| (v.last_used.load(Ordering::Relaxed), *k))
            }

            fn remove_if_cold(&self, key: &u64, expected_stamp: u64) -> Option<u64> {
                let freed = self
                    .map
                    .remove_if(key, |_, v| {
                        v.last_used.load(Ordering::Relaxed) == expected_stamp
                    })
                    .map(|(_, v)| v.bytes);
                if freed.is_some() {
                    self.pass1_removals.fetch_add(1, Ordering::Relaxed);
                }
                freed
            }

            fn remove_now(&self, key: &u64) -> Option<u64> {
                let freed = self.map.remove(key).map(|(_, v)| v.bytes);
                if freed.is_some() {
                    self.pass2_removals.fetch_add(1, Ordering::Relaxed);
                }
                freed
            }
        }

        let target = PassCountingTarget {
            map: SyncMap::new(),
            budget: ByteBudget::new(100),
            pass1_removals: AtomicUsize::new(0),
            pass2_removals: AtomicUsize::new(0),
        };

        for k in 0..10u64 {
            let stamp = target.budget.touch();
            target.budget.add(10);
            target.map.insert(
                k,
                TestEntry {
                    bytes: 10,
                    last_used: AtomicU64::new(stamp),
                },
            );
        }
        // Hit every existing entry right before the triggering insert.
        let mut max_hit_stamp = 0u64;
        for k in 0..10u64 {
            target.map.with_value(&k, |e| {
                target.budget.touch_hit(&e.last_used);
                max_hit_stamp = max_hit_stamp.max(e.last_used.load(Ordering::Relaxed));
            });
        }

        // Insert a new entry that trips the budget.
        let new_stamp = target.budget.touch();
        assert!(
            new_stamp > max_hit_stamp,
            "new insert stamp ({new_stamp}) must be strictly greater than prior touch_hit stamp ({max_hit_stamp})"
        );
        target.budget.add(10);
        target.map.insert(
            999,
            TestEntry {
                bytes: 10,
                last_used: AtomicU64::new(new_stamp),
            },
        );
        target.budget.evict_to_budget(&target);

        assert!(
            target.map.contains_key(&999),
            "triggering insert must survive eviction"
        );
        assert!(target.budget.current_bytes() <= target.budget.max_bytes());
        assert!(
            target.pass1_removals.load(Ordering::Relaxed) >= 1,
            "expected Pass 1 to evict prior-hit entries"
        );
        assert_eq!(
            target.pass2_removals.load(Ordering::Relaxed),
            0,
            "must not escalate to Pass 2 when prior entries were only hit before the insert"
        );
    }

    #[test]
    fn unsampled_large_entry_target_keeps_quarter_budget_hysteresis() {
        // Targets that do not implement `sample_candidates` (returning `None`) always pay for a
        // full sweep, so they keep 25% (`limit / 4`) hysteresis even for large entries.
        const MIB: u64 = 1024 * 1024;
        let limit = 64 * MIB;
        let target = InstrumentedTarget::new(limit);
        for k in 0..64u64 {
            target.insert(k, MIB);
        }
        assert_eq!(target.budget.current_bytes(), limit);

        // One more 1 MiB insert pushes usage to 65 MiB; `limit / 4` hysteresis = 16 MiB, so
        // eviction must drop at least 16 MiB (leaving <= 49 MiB, not 64 MiB - 1 MiB).
        target.insert(64, MIB);
        assert!(
            target.budget.current_bytes() <= limit - (limit / 4) + MIB,
            "expected 25% hysteresis drop for unsampled target, got {} of {}",
            target.budget.current_bytes(),
            limit
        );
        assert_eq!(target.budget.current_bytes(), target.actual_bytes());
        assert!(target.map.contains_key(&64));
    }

    #[test]
    fn window_halving_never_persists_wider_window() {
        // When `sample_shards` temporarily doubles locally within an eviction call (because a
        // pass dropped < target_drop) and a later pass sees > MAX_SAMPLE_CANDIDATES, halving
        // must use `fetch_min` so it never persists a window wider than `sample_window`.
        struct HalvingTarget {
            budget: ByteBudget,
            calls: AtomicUsize,
        }

        impl EvictTarget for HalvingTarget {
            type Key = u64;

            fn candidates(&self) -> Vec<(u64, u64)> {
                Vec::new()
            }

            fn sample_candidates(
                &self,
                _start_shard: usize,
                shard_count: usize,
            ) -> Option<SampledCandidates<u64>> {
                let call = self.calls.fetch_add(1, Ordering::Relaxed);
                let count = if call < 2 {
                    // Return MIN_SAMPLE_CANDIDATES so it doesn't widen-and-continue,
                    // then remove_if_cold will only drop 1 byte (< target_drop), causing
                    // local `sample_shards` to double: 2 -> 4 -> 8.
                    assert_eq!(shard_count, 2usize << call);
                    MIN_SAMPLE_CANDIDATES
                } else {
                    // Local `sample_shards` is now 8 (> persisted 2). Returning > MAX_SAMPLE_CANDIDATES
                    // triggers halving to `8 / 2 = 4`, which must NOT overwrite persisted `2`.
                    assert_eq!(shard_count, 8);
                    MAX_SAMPLE_CANDIDATES + 10
                };
                let cands = (0..count as u64).map(|k| (1u64, k)).collect();
                Some((cands, 64))
            }

            fn remove_if_cold(&self, key: &u64, _expected_stamp: u64) -> Option<u64> {
                let call = self.calls.load(Ordering::Relaxed);
                if call <= 2 {
                    // Drop only 1 byte on the first key so `0 < total_dropped < target_drop`.
                    (*key == 0).then_some(1)
                } else {
                    // On call 3, drop enough to finish eviction.
                    Some(1000)
                }
            }

            fn remove_now(&self, _key: &u64) -> Option<u64> {
                None
            }
        }

        let target = HalvingTarget {
            budget: ByteBudget::new(100),
            calls: AtomicUsize::new(0),
        };
        target.budget.sample_window.store(2, Ordering::Relaxed);
        // Advance clock so candidate stamp 1 < protect_from.
        target.budget.touch();
        target.budget.touch();
        target.budget.add(500);

        target.budget.evict_to_budget(&target);
        assert_eq!(target.calls.load(Ordering::Relaxed), 3);
        assert_eq!(
            target.budget.sample_window.load(Ordering::Relaxed),
            2,
            "halving a locally widened window must not persist a wider sample_window"
        );

        // Conversely, when `sample_window` is genuinely larger than `sample_shards / 2`,
        // `fetch_min` must still shrink it.
        struct ShrinkTarget {
            budget: ByteBudget,
        }
        impl EvictTarget for ShrinkTarget {
            type Key = u64;
            fn candidates(&self) -> Vec<(u64, u64)> {
                Vec::new()
            }
            fn sample_candidates(
                &self,
                _start_shard: usize,
                shard_count: usize,
            ) -> Option<SampledCandidates<u64>> {
                assert_eq!(shard_count, 8);
                let cands = (0..(MAX_SAMPLE_CANDIDATES + 10) as u64)
                    .map(|k| (1u64, k))
                    .collect();
                Some((cands, 64))
            }
            fn remove_if_cold(&self, _key: &u64, _expected_stamp: u64) -> Option<u64> {
                Some(1000)
            }
            fn remove_now(&self, _key: &u64) -> Option<u64> {
                None
            }
        }
        let shrink = ShrinkTarget {
            budget: ByteBudget::new(100),
        };
        shrink.budget.sample_window.store(8, Ordering::Relaxed);
        shrink.budget.touch();
        shrink.budget.touch();
        shrink.budget.add(500);
        shrink.budget.evict_to_budget(&shrink);
        assert_eq!(
            shrink.budget.sample_window.load(Ordering::Relaxed),
            4,
            "sample_window should shrink from 8 to 4 when > MAX_SAMPLE_CANDIDATES are returned"
        );
    }

    #[test]
    fn full_sweep_progress_clears_sticky_flag_and_refreshes_protect_from_after_pass2() {
        // Verify both parts of recovery after a full-sweep escalation:
        // 1. Once a full sweep makes progress, `force_full_sweep` clears back to false so the
        //    next iteration returns to `sample_candidates`.
        // 2. When Pass 2 runs on that full sweep, `protect_from` refreshes so the next sampled
        //    pass can evict via Pass 1 (`remove_if_cold`) instead of stalling again.
        struct RecoveryTarget {
            budget: ByteBudget,
            sample_calls: AtomicUsize,
            full_calls: AtomicUsize,
            pass1_after_recovery: AtomicUsize,
            protected_stamp: u64,
        }

        impl EvictTarget for RecoveryTarget {
            type Key = u64;

            fn candidates(&self) -> Vec<(u64, u64)> {
                self.full_calls.fetch_add(1, Ordering::Relaxed);
                // All entries are at `protected_stamp` (>= initial `protect_from`), so Pass 1
                // skips them all and Pass 2 (`remove_now`) drops them.
                (0..64u64).map(|k| (self.protected_stamp, k)).collect()
            }

            fn sample_candidates(
                &self,
                _start_shard: usize,
                _shard_count: usize,
            ) -> Option<SampledCandidates<u64>> {
                let call = self.sample_calls.fetch_add(1, Ordering::Relaxed);
                // Both sampled calls return entries at `protected_stamp`:
                // - Call 0: `protected_stamp >= protect_from` -> 0 drops -> escalates to full sweep.
                // - Call 1 (after full sweep Pass 2): `protect_from` was refreshed above
                //   `protected_stamp`, so Pass 1 (`remove_if_cold`) succeeds!
                let _ = call;
                let cands = (0..MIN_SAMPLE_CANDIDATES as u64)
                    .map(|k| (self.protected_stamp, k))
                    .collect();
                Some((cands, 64))
            }

            fn remove_if_cold(&self, _key: &u64, _expected_stamp: u64) -> Option<u64> {
                self.pass1_after_recovery.fetch_add(1, Ordering::Relaxed);
                Some(200)
            }

            fn remove_now(&self, key: &u64) -> Option<u64> {
                // On the full sweep, drop one entry (100 bytes) while simulating a concurrent
                // write that keeps usage above budget so the inner loop must run another pass.
                if *key == 0 {
                    // Simulate concurrent insert adding 50 bytes, leaving usage still > limit.
                    self.budget.add(50);
                    Some(100)
                } else {
                    None
                }
            }
        }

        let budget = ByteBudget::new(100);
        // Triggering insert stamp == initial `protect_from`.
        let protected_stamp = budget.touch();
        budget.add(250);

        let target = RecoveryTarget {
            budget,
            sample_calls: AtomicUsize::new(0),
            full_calls: AtomicUsize::new(0),
            pass1_after_recovery: AtomicUsize::new(0),
            protected_stamp,
        };

        target.budget.evict_to_budget(&target);

        assert_eq!(
            target.full_calls.load(Ordering::Relaxed),
            1,
            "should run exactly one full sweep and then return to sampled windows"
        );
        assert_eq!(
            target.sample_calls.load(Ordering::Relaxed),
            2,
            "should call sample_candidates before escalation and again after full-sweep progress"
        );
        assert!(
            target.pass1_after_recovery.load(Ordering::Relaxed) >= 1,
            "Pass 1 should succeed on the sampled pass after Pass 2 refreshed protect_from"
        );
        assert!(target.budget.current_bytes() <= target.budget.max_bytes());
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[tokio::test]
    async fn singleflight_lru_leader_drop_then_unpolled_follower_prunes_inflight_1661() {
        use std::task::{Context, Poll, Waker};

        let cache: SingleflightLruCache<Vec<u8>> = SingleflightLruCache::new(1024);
        let gate = Arc::new(tokio::sync::Notify::new());
        let mut cx = Context::from_waker(Waker::noop());

        // 1. Leader parks inside fetch().await; Follower parks at lock_owned().await.
        let g1 = gate.clone();
        let mut leader = Box::pin(cache.get_or_try_fetch(
            "k1",
            |_, v| v.len() as u64,
            move || async move {
                g1.notified().await;
                Ok::<_, ()>(vec![1u8; 16])
            },
        ));
        let mut follower = Box::pin(cache.get_or_try_fetch(
            "k1",
            |_, v| v.len() as u64,
            || async { Ok::<_, ()>(vec![2u8; 16]) },
        ));

        assert!(matches!(leader.as_mut().poll(&mut cx), Poll::Pending));
        assert!(matches!(follower.as_mut().poll(&mut cx), Poll::Pending));
        assert_eq!(cache.inflight_len(), 1);

        // Drop leader first (unlocks mutex, follower still holds participant ref),
        // then drop follower WITHOUT polling it again.
        drop(leader);
        assert_eq!(cache.inflight_len(), 1);
        drop(follower);
        assert_eq!(
            cache.inflight_len(),
            0,
            "inflight entry must be pruned when unpolled follower drops"
        );
        assert_eq!(cache.current_bytes(), 0);

        // 2. Surviving follower takes over cleanly when leader drops mid-fetch.
        let g2 = gate.clone();
        let mut leader2 = Box::pin(cache.get_or_try_fetch(
            "k2",
            |_, v| v.len() as u64,
            move || async move {
                g2.notified().await;
                Ok::<_, ()>(vec![3u8; 16])
            },
        ));
        let mut follower2 = Box::pin(cache.get_or_try_fetch(
            "k2",
            |_, v| v.len() as u64,
            || async { Ok::<_, ()>(vec![4u8; 32]) },
        ));
        assert!(matches!(leader2.as_mut().poll(&mut cx), Poll::Pending));
        assert!(matches!(follower2.as_mut().poll(&mut cx), Poll::Pending));
        drop(leader2);

        let val = tokio::time::timeout(std::time::Duration::from_millis(200), follower2)
            .await
            .expect("surviving follower must take over after leader drop")
            .unwrap();
        assert_eq!(val, vec![4u8; 32]);
        assert_eq!(cache.inflight_len(), 0);
        assert_eq!(cache.current_bytes(), 32);
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn flight_lock_registry_simultaneous_departures_never_leak_1661() {
        let reg = Arc::new(FlightLockRegistry::<String>::new());
        let barrier = Arc::new(tokio::sync::Barrier::new(4));
        let mut handles = Vec::new();
        for _ in 0..4 {
            let r = reg.clone();
            let b = barrier.clone();
            handles.push(tokio::spawn(async move {
                for iter in 0..200 {
                    let key = format!("k-{}", iter % 4);
                    b.wait().await;
                    let guard = r.lock(key).await;
                    drop(guard);
                }
            }));
        }
        for h in handles {
            h.await.unwrap();
        }
        assert_eq!(reg.len(), 0);
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[tokio::test]
    async fn singleflight_lru_queued_follower_after_clear_cannot_publish_into_new_epoch() {
        use std::task::{Context, Poll, Waker};

        // Deterministically exercise both pre-clear leader fencing and queued-follower re-enrollment:
        // 1. Leader L1 (epoch 0) parks inside fetch().await.
        // 2. Follower F1 (epoch 0) misses cache and parks on L1's FlightLockRegistry mutex.
        // 3. `clear()` advances epoch to 1 and detaches L1/F1's FlightSlot.
        // 4. L1 finishes with "stale_l1": because L1 started in epoch 0, its stale value MUST NOT
        //    populate the post-clear cache.
        // 5. F1 wakes on the detached mutex, sees `clear_epoch() != 0`, re-enrolls in epoch 1,
        //    runs its fetch ("fresh_f1"), and publishes into epoch 1.
        let cache: SingleflightLruCache<String> = SingleflightLruCache::new(1024);
        let gate = Arc::new(tokio::sync::Notify::new());
        let mut cx = Context::from_waker(Waker::noop());

        let g1 = gate.clone();
        let mut leader1 = Box::pin(cache.get_or_try_fetch(
            "k1",
            |_, v| v.len() as u64,
            move || async move {
                g1.notified().await;
                Ok::<_, ()>("stale_l1".to_string())
            },
        ));
        let mut follower1 = Box::pin(cache.get_or_try_fetch(
            "k1",
            |_, v| v.len() as u64,
            || async { Ok::<_, ()>("fresh_f1".to_string()) },
        ));

        assert!(matches!(leader1.as_mut().poll(&mut cx), Poll::Pending));
        assert!(matches!(follower1.as_mut().poll(&mut cx), Poll::Pending));
        assert_eq!(cache.inflight_len(), 1);

        // Clear detaches L1/F1's slot and bumps epoch 0 -> 1.
        cache.clear();
        assert_eq!(cache.clear_epoch(), 1);
        assert_eq!(cache.inflight_len(), 0);

        // Release L1: it returns "stale_l1" to its caller, but MUST NOT populate epoch 1.
        gate.notify_one();
        let l1_val = leader1.await.unwrap();
        assert_eq!(l1_val, "stale_l1");
        assert_eq!(
            cache.get("k1"),
            None,
            "pre-clear leader must not populate post-clear cache"
        );

        // F1 wakes, sees epoch changed, re-enrolls in epoch 1, fetches and caches "fresh_f1".
        let f1_val = follower1.await.unwrap();
        assert_eq!(f1_val, "fresh_f1");
        assert_eq!(
            cache.get("k1").as_deref(),
            Some("fresh_f1"),
            "post-clear re-enrolled follower must publish into the new epoch"
        );

        // Same check for `get_or_try_fetch_opt` when a post-clear replacement leader publishes
        // "fresh_v2" before F2 wakes: F2 must hit "fresh_v2" without invoking its own fetch.
        let g2 = gate.clone();
        let f2_fetch_calls = Arc::new(AtomicUsize::new(0));
        let f2_calls_inner = Arc::clone(&f2_fetch_calls);
        let mut leader2 = Box::pin(cache.get_or_try_fetch_opt(
            "k2",
            |_, v| v.len() as u64,
            move || async move {
                g2.notified().await;
                Ok::<_, ()>(Some("stale_l2".to_string()))
            },
        ));
        let mut follower2 = Box::pin(cache.get_or_try_fetch_opt(
            "k2",
            |_, v| v.len() as u64,
            move || async move {
                f2_calls_inner.fetch_add(1, Ordering::Relaxed);
                Ok::<_, ()>(Some("should_not_run".to_string()))
            },
        ));
        assert!(matches!(leader2.as_mut().poll(&mut cx), Poll::Pending));
        assert!(matches!(follower2.as_mut().poll(&mut cx), Poll::Pending));

        // Clear detaches L2/F2's slot, then post-clear replacement leader publishes fresh_v2.
        cache.clear();
        let fresh = cache
            .get_or_try_fetch_opt("k2", |_, v| v.len() as u64, || async {
                Ok::<_, ()>(Some("fresh_v2".to_string()))
            })
            .await
            .unwrap();
        assert_eq!(fresh.as_deref(), Some("fresh_v2"));

        // Release L2: it returns stale_l2 to its caller, MUST NOT overwrite fresh_v2, and wakes F2.
        gate.notify_one();
        assert_eq!(leader2.await.unwrap().as_deref(), Some("stale_l2"));
        assert_eq!(cache.get("k2").as_deref(), Some("fresh_v2"));

        // F2 wakes, observes cached fresh_v2 without refetching, and returns fresh_v2.
        let f2_val = follower2.await.unwrap();
        assert_eq!(f2_val.as_deref(), Some("fresh_v2"));
        assert_eq!(
            f2_fetch_calls.load(Ordering::Relaxed),
            0,
            "queued follower must hit post-clear cached value instead of refetching"
        );
        assert_eq!(cache.get("k2").as_deref(), Some("fresh_v2"));
        assert_eq!(cache.inflight_len(), 0);
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn singleflight_lru_post_clear_queued_followers_coalesce_in_new_epoch() {
        // 20 concurrent callers (1 leader + 19 queued followers) hit the same key before `clear()`.
        // After `clear()` detaches their epoch-0 slot and the leader finishes, all 19 queued
        // followers must re-enroll into epoch 1 and coalesce onto ONE post-clear fetch:
        // total fetches == 2 (not 20!) and the post-clear value IS cached.
        const TOTAL_CALLERS: usize = 20;

        // 1. `get_or_try_fetch`
        {
            let cache = Arc::new(SingleflightLruCache::<String>::new(1024));
            let fetch_count = Arc::new(AtomicUsize::new(0));
            let leader_entered = Arc::new(tokio::sync::Notify::new());
            let release_leader = Arc::new(tokio::sync::Notify::new());

            let c0 = Arc::clone(&cache);
            let fc0 = Arc::clone(&fetch_count);
            let entered0 = Arc::clone(&leader_entered);
            let release0 = Arc::clone(&release_leader);
            let leader = tokio::spawn(async move {
                c0.get_or_try_fetch(
                    "hot",
                    |_, v| v.len() as u64,
                    move || async move {
                        let n = fc0.fetch_add(1, Ordering::SeqCst);
                        entered0.notify_one();
                        release0.notified().await;
                        Ok::<_, ()>(format!("val_{n}"))
                    },
                )
                .await
                .unwrap()
            });

            leader_entered.notified().await;
            assert_eq!(cache.inflight_len(), 1);

            // Spawn 19 followers that all queue on the epoch-0 flight lock.
            let mut followers = Vec::with_capacity(TOTAL_CALLERS - 1);
            for _ in 1..TOTAL_CALLERS {
                let c = Arc::clone(&cache);
                let fc = Arc::clone(&fetch_count);
                followers.push(tokio::spawn(async move {
                    c.get_or_try_fetch(
                        "hot",
                        |_, v| v.len() as u64,
                        move || async move {
                            let n = fc.fetch_add(1, Ordering::SeqCst);
                            // Yield briefly so peers re-enrolling in epoch 1 queue behind us.
                            tokio::time::sleep(std::time::Duration::from_millis(15)).await;
                            Ok::<_, ()>(format!("val_{n}"))
                        },
                    )
                    .await
                    .unwrap()
                }));
            }

            // Wait until all 19 followers have enrolled and parked on the epoch-0 mutex.
            tokio::time::sleep(std::time::Duration::from_millis(30)).await;
            assert_eq!(fetch_count.load(Ordering::SeqCst), 1);

            // Clear bumps epoch 0 -> 1 and detaches the epoch-0 flight slot.
            cache.clear();
            assert_eq!(cache.clear_epoch(), 1);

            // Release the pre-clear leader; its stale "val_0" must not be cached, and the 19
            // followers must re-enroll and coalesce into a single epoch-1 fetch ("val_1").
            release_leader.notify_one();
            assert_eq!(leader.await.unwrap(), "val_0");
            for h in followers {
                assert_eq!(h.await.unwrap(), "val_1");
            }
            assert_eq!(
                fetch_count.load(Ordering::SeqCst),
                2,
                "19 post-clear queued followers must coalesce into 1 new-epoch fetch (2 total)"
            );
            assert_eq!(cache.get("hot").as_deref(), Some("val_1"));
            assert_eq!(cache.inflight_len(), 0);
        }

        // 2. `get_or_try_fetch_opt`
        {
            let cache = Arc::new(SingleflightLruCache::<String>::new(1024));
            let fetch_count = Arc::new(AtomicUsize::new(0));
            let leader_entered = Arc::new(tokio::sync::Notify::new());
            let release_leader = Arc::new(tokio::sync::Notify::new());

            let c0 = Arc::clone(&cache);
            let fc0 = Arc::clone(&fetch_count);
            let entered0 = Arc::clone(&leader_entered);
            let release0 = Arc::clone(&release_leader);
            let leader = tokio::spawn(async move {
                c0.get_or_try_fetch_opt(
                    "hot_opt",
                    |_, v| v.len() as u64,
                    move || async move {
                        let n = fc0.fetch_add(1, Ordering::SeqCst);
                        entered0.notify_one();
                        release0.notified().await;
                        Ok::<_, ()>(Some(format!("opt_{n}")))
                    },
                )
                .await
                .unwrap()
            });

            leader_entered.notified().await;
            let mut followers = Vec::with_capacity(TOTAL_CALLERS - 1);
            for _ in 1..TOTAL_CALLERS {
                let c = Arc::clone(&cache);
                let fc = Arc::clone(&fetch_count);
                followers.push(tokio::spawn(async move {
                    c.get_or_try_fetch_opt(
                        "hot_opt",
                        |_, v| v.len() as u64,
                        move || async move {
                            let n = fc.fetch_add(1, Ordering::SeqCst);
                            tokio::time::sleep(std::time::Duration::from_millis(15)).await;
                            Ok::<_, ()>(Some(format!("opt_{n}")))
                        },
                    )
                    .await
                    .unwrap()
                }));
            }

            tokio::time::sleep(std::time::Duration::from_millis(30)).await;
            assert_eq!(fetch_count.load(Ordering::SeqCst), 1);

            cache.clear();
            release_leader.notify_one();
            assert_eq!(leader.await.unwrap().as_deref(), Some("opt_0"));
            for h in followers {
                assert_eq!(h.await.unwrap().as_deref(), Some("opt_1"));
            }
            assert_eq!(
                fetch_count.load(Ordering::SeqCst),
                2,
                "19 post-clear queued followers in get_or_try_fetch_opt must coalesce into 1 new-epoch fetch (2 total)"
            );
            assert_eq!(cache.get("hot_opt").as_deref(), Some("opt_1"));
            assert_eq!(cache.inflight_len(), 0);
        }
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[tokio::test]
    async fn striped_flights_claim_publish_detach_and_broadcast() {
        let cache: SingleflightLruCache<String> = SingleflightLruCache::new(1024);
        let flights: StripedFlights<String> = StripedFlights::new();
        let k1: Arc<str> = Arc::from("obj#0");
        let k2: Arc<str> = Arc::from("obj#1");

        // claim_many classifies hits, owners, and followers under one stripe lock.
        cache.put(Arc::clone(&k1), "cached_0".to_string(), 8);
        let epoch0 = cache.clear_epoch();
        let mut claims = flights.claim_many(
            "obj",
            &[Arc::clone(&k1), Arc::clone(&k2)],
            || cache.clear_epoch(),
            |k| cache.get(k),
            |c| c,
        );
        assert_eq!(claims.len(), 2);
        let owner_k2 = match claims.pop().unwrap() {
            FlightClaim::Owner(o) => o,
            other => panic!("expected Owner for k2, got {other:?}"),
        };
        assert_eq!(owner_k2.start_epoch(), epoch0);
        match claims.pop().unwrap() {
            FlightClaim::Hit(v) => assert_eq!(v, "cached_0"),
            other => panic!("expected Hit for k1, got {other:?}"),
        }
        assert_eq!(flights.inflight_len(), 1);

        // Second caller on k2 in the same group becomes a Follower.
        let mut claims2 = flights.claim_many(
            "obj",
            std::slice::from_ref(&k2),
            || cache.clear_epoch(),
            |k| cache.get(k),
            |c| c,
        );
        let mut rx = match claims2.pop().unwrap() {
            FlightClaim::Follower(rx) => rx,
            other => panic!("expected Follower for k2, got {other:?}"),
        };

        // Also test `claim_one_unprobed` with its own key (owner + follower + drop cleanup).
        let single_key: Arc<str> = Arc::from("single_obj");
        let single_owner = match flights.claim_one_unprobed(&single_key, || cache.clear_epoch()) {
            UnprobedFlightClaim::Owner(o) => o,
            other => panic!("expected Owner for single_key, got {other:?}"),
        };
        assert_eq!(flights.inflight_len(), 2);
        let _single_rx = match flights.claim_one_unprobed(&single_key, || cache.clear_epoch()) {
            UnprobedFlightClaim::Follower(rx) => rx,
            other => panic!("expected Follower for single_key, got {other:?}"),
        };
        drop(single_owner);
        assert_eq!(flights.inflight_len(), 1);

        // clear_with detaches flights atomically with epoch advance.
        cache.clear_with(|| flights.clear_all());
        assert_eq!(flights.inflight_len(), 0);
        assert_eq!(cache.clear_epoch(), epoch0 + 1);

        // Detached owner_k2 cannot publish into ready cache, but finish() still wakes followers.
        assert!(!owner_k2.put_if_current(&cache, Arc::clone(&k2), "stale".to_string(), 5));
        assert_eq!(cache.get("obj#1"), None);

        owner_k2.finish("done_detached".to_string());
        rx.changed().await.unwrap();
        assert_eq!(rx.borrow().as_deref(), Some("done_detached"));
        assert_eq!(flights.inflight_len(), 0);
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[test]
    fn striped_flights_claim_many_probe_panic_unwinds_without_deadlock() {
        let flights: StripedFlights<String> = StripedFlights::new();
        let k1: Arc<str> = Arc::from("grp#0");
        let k2: Arc<str> = Arc::from("grp#1");

        // 1st key enrolls an owner; 2nd key's probe panics. Must unwind cleanly without
        // self-deadlocking in `StripedFlightOwner::drop`, and prune the 1st enrolled owner.
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut calls = 0usize;
            let _claims: Vec<FlightClaim<'_, (), String>> = flights.claim_many(
                "grp",
                &[Arc::clone(&k1), Arc::clone(&k2)],
                || 0,
                |_| {
                    calls += 1;
                    if calls == 2 {
                        panic!("simulated probe panic on 2nd key");
                    }
                    None
                },
                |c| c,
            );
        }));
        assert!(res.is_err(), "expected probe panic to propagate");
        assert_eq!(
            flights.inflight_len(),
            0,
            "already-enrolled owner must be cleaned up on unwind without deadlocking"
        );
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn singleflight_lru_enrollment_during_clear_with_cannot_overwrite_post_clear_v2() {
        // Deterministically exercise the enrollment-during-`clear_with` race:
        // 1. Thread 1 enters `clear_with` (holds `publish_lock.write()`, bumps epoch 0 -> 1,
        //    then pauses inside `detach()` BEFORE `self.inflight.clear()`).
        // 2. While `clear_with` is paused inside `detach()`, Task A calls `get_or_try_fetch("k")`
        //    which must block on `publish_lock.read()` instead of enrolling with epoch 1 and
        //    getting wiped by `self.inflight.clear()`.
        // 3. `clear_with` completes; Task A enrolls cleanly as the sole leader in epoch 1 (or if
        //    Task B races with Task A, they serialize properly behind the SAME flight slot).
        let cache = Arc::new(SingleflightLruCache::<String>::new(1024));
        let in_detach = Arc::new(Barrier::new(2));
        let release_detach = Arc::new((Mutex::new(false), Condvar::new()));

        let c_clear = Arc::clone(&cache);
        let b_clear = Arc::clone(&in_detach);
        let rel_clear = Arc::clone(&release_detach);
        let clear_thread = thread::spawn(move || {
            c_clear.clear_with(|| {
                b_clear.wait();
                let (lock, cv) = &*rel_clear;
                let mut ready = lock.lock().unwrap();
                while !*ready {
                    ready = cv.wait(ready).unwrap();
                }
            });
        });

        // Wait until `clear_with` has bumped `clear_epoch` to 1 and is paused inside `detach()`.
        in_detach.wait();
        assert_eq!(cache.clear_epoch(), 1);

        // Start Task A on a separate thread while `clear_with` is paused inside `detach()`.
        // Because `enroll_with_epoch` takes `publish_lock.read()`, Task A cannot enroll until
        // `clear_with` finishes `self.inflight.clear()` and releases `publish_lock.write()`.
        let c_a = Arc::clone(&cache);
        let a_started_fetch = Arc::new(tokio::sync::Notify::new());
        let a_release_fetch = Arc::new(tokio::sync::Notify::new());
        let a_started_inner = Arc::clone(&a_started_fetch);
        let a_release_inner = Arc::clone(&a_release_fetch);
        let handle_a = tokio::spawn(async move {
            c_a.get_or_try_fetch(
                "k",
                |_, v| v.len() as u64,
                move || async move {
                    a_started_inner.notify_one();
                    a_release_inner.notified().await;
                    Ok::<_, ()>("v1_from_a".to_string())
                },
            )
            .await
            .unwrap()
        });

        // Give Task A a moment to hit `publish_lock.read()` while `clear_with` is still paused.
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
        assert_eq!(
            cache.inflight_len(),
            0,
            "Task A must not enroll into inflight while clear_with holds publish_lock.write()"
        );

        // Release `clear_with` so it finishes `self.inflight.clear()` and drops `publish_lock.write()`.
        {
            let (lock, cv) = &*release_detach;
            *lock.lock().unwrap() = true;
            cv.notify_all();
        }
        clear_thread.join().unwrap();

        // Task A now enrolls cleanly after `clear_with` and enters its fetch.
        a_started_fetch.notified().await;
        assert_eq!(cache.inflight_len(), 1);

        // Task B arrives for the same key: because Task A's slot was NOT wiped by `clear_with`,
        // Task B MUST coalesce onto Task A's slot (not run a duplicate fetch!).
        let b_fetch_calls = Arc::new(AtomicUsize::new(0));
        let b_calls_inner = Arc::clone(&b_fetch_calls);
        let c_b = Arc::clone(&cache);
        let handle_b = tokio::spawn(async move {
            c_b.get_or_try_fetch(
                "k",
                |_, v| v.len() as u64,
                move || async move {
                    b_calls_inner.fetch_add(1, Ordering::Relaxed);
                    Ok::<_, ()>("v2_from_b".to_string())
                },
            )
            .await
            .unwrap()
        });

        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        a_release_fetch.notify_one();

        let va = handle_a.await.unwrap();
        let vb = handle_b.await.unwrap();
        assert_eq!(va, "v1_from_a");
        assert_eq!(vb, "v1_from_a");
        assert_eq!(
            b_fetch_calls.load(Ordering::Relaxed),
            0,
            "Task B must coalesce onto Task A's post-clear slot instead of running concurrently"
        );
        assert_eq!(cache.get("k").as_deref(), Some("v1_from_a"));
        assert_eq!(cache.inflight_len(), 0);
    }

    #[test]
    fn stamped_map_evict_target_count_bounded_evicts_coldest() {
        let map: SyncMap<u64, TestEntry> = SyncMap::new();
        let budget = ByteBudget::new(3);
        for k in 0..3u64 {
            let s = budget.touch();
            map.insert(
                k,
                TestEntry {
                    bytes: 1,
                    last_used: AtomicU64::new(s),
                },
            );
        }
        // Touch key 0 so key 1 is coldest.
        map.with_value(&0, |e| budget.touch_hit(&e.last_used));
        let s = budget.touch();
        map.insert(
            3,
            TestEntry {
                bytes: 1,
                last_used: AtomicU64::new(s),
            },
        );
        let target = StampedMapEvictTarget::count_bounded(&map, |e| &e.last_used);
        budget.evict_to_budget(&target);
        assert!(map.len() <= 3);
        assert!(!map.contains_key(&1));
        assert!(map.contains_key(&0));
        assert!(map.contains_key(&3));
    }
}
