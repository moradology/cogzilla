#![forbid(unsafe_code)]
//! Shared lock-free LRU eviction policy used by `SingleflightBlockCache`, `DiskBlockCache`,
//! `TileCache`, `CogStore`'s URI cache, `/zarr`'s caches, and `/pmtiles`'s caches.
//!
//! All caches share:
//! - atomic usage accounting (`add` / saturating `sub`) or live target-reported count
//!   (`EvictTarget::current_usage`),
//! - a shared logical recency clock (`touch`),
//! - a single-evictor CAS guard with an RAII reset so concurrent writers stay lock-free,
//! - 25% hysteresis (`excess.max(limit / 4).max(1)`) so an insert that trips the cap does not
//!   re-trigger eviction on every subsequent insert, and
//! - a two-pass eviction loop: Pass 1 drops cold entries whose recency stamp has not advanced;
//!   Pass 2 drops the oldest skipped entries unconditionally if concurrent reads touched every
//!   candidate and the cache is still over budget (keeping memory/count strictly bounded under
//!   thundering herds).

use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::sync_map::SyncMap;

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
    max: u64,
    evicting: AtomicBool,
    clock: AtomicU64,
}

impl ByteBudget {
    pub const fn new(max_bytes: u64) -> Self {
        Self {
            current: AtomicU64::new(0),
            max: max_bytes,
            evicting: AtomicBool::new(false),
            clock: AtomicU64::new(1),
        }
    }

    #[inline(always)]
    pub const fn max_bytes(&self) -> u64 {
        self.max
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
    #[inline(always)]
    pub fn touch(&self) -> u64 {
        self.clock.fetch_add(1, Ordering::Relaxed)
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

    /// Run the single-evictor loop with 25% hysteresis and two-pass cold-first eviction until
    /// usage `<= max_bytes` or no evictable entries remain.
    pub fn evict_to_budget<T: EvictTarget>(&self, target: &T) {
        self.evict_to_limit(target, self.max);
    }

    /// Same as [`Self::evict_to_budget`], but using an explicit per-call `limit` (used by
    /// count-bounded caches whose cap is supplied per store, e.g. `io.max_open_uris()`).
    pub fn evict_to_limit<T: EvictTarget>(&self, target: &T, limit: u64) {
        let usage = || {
            target
                .current_usage()
                .unwrap_or_else(|| self.current.load(Ordering::Acquire))
        };
        let track_atomic = target.current_usage().is_none();

        loop {
            if usage() <= limit {
                return;
            }
            // Non-blocking guard: at most 1 worker evicts while all other workers stay lock-free.
            if self
                .evicting
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
            {
                return;
            }

            let mut removed_any = false;
            {
                struct Reset<'a>(&'a AtomicBool);
                impl Drop for Reset<'_> {
                    fn drop(&mut self) {
                        self.0.store(false, Ordering::Release);
                    }
                }
                let _reset = Reset(&self.evicting);

                // Drain until within cap (aiming to free excess + 25% of limit so we don't
                // re-trigger on every subsequent insert).
                loop {
                    let cur = usage();
                    if cur <= limit {
                        break;
                    }
                    let excess = cur - limit;
                    let target_drop = excess.max(limit / 4).max(1);

                    let mut candidates = target.candidates();
                    if candidates.is_empty() {
                        break;
                    }
                    // Advance clock before sweeping so any concurrent hit during eviction stamps
                    // a strictly newer value than the snapshot and survives Pass 1.
                    self.clock.fetch_add(1, Ordering::Relaxed);
                    // For large caches (>256 entries), partition the oldest quarter in O(N)
                    // instead of sorting the entire map in O(N log N).
                    if candidates.len() > 256 {
                        let k = (candidates.len() / 4).max(64).min(candidates.len() - 1);
                        candidates.select_nth_unstable_by_key(k, |(stamp, _)| *stamp);
                        candidates[..=k].sort_unstable_by_key(|(stamp, _)| *stamp);
                    } else {
                        candidates.sort_unstable_by_key(|(stamp, _)| *stamp);
                    }

                    let mut dropped = 0u64;
                    let mut skipped: Vec<T::Key> = Vec::new();

                    // Pass 1: drop genuinely cold entries whose recency stamp hasn't advanced.
                    for (stamp, key) in candidates {
                        if dropped >= target_drop {
                            break;
                        }
                        if let Some(freed) = target.remove_if_cold(&key, stamp) {
                            dropped = dropped.saturating_add(freed);
                            removed_any = true;
                            if track_atomic {
                                self.sub(freed);
                            }
                        } else {
                            skipped.push(key);
                        }
                    }

                    // Pass 2: if concurrent reads touched every candidate and we are still over cap,
                    // evict the oldest entries from the snapshot regardless of recent hits so
                    // memory/disk/URI count stays strictly bounded under thundering herds.
                    if dropped < target_drop && usage() > limit {
                        for key in skipped {
                            if usage() <= limit {
                                break;
                            }
                            if let Some(freed) = target.remove_now(&key) {
                                dropped = dropped.saturating_add(freed);
                                removed_any = true;
                                if track_atomic {
                                    self.sub(freed);
                                }
                            }
                        }
                    }

                    if dropped == 0 {
                        break;
                    }
                }
            }

            // Re-check after releasing `evicting` to close the lost-wakeup race where another
            // thread inserted while we were exiting `evict_to_limit`.
            if !removed_any || usage() <= limit {
                return;
            }
        }
    }
}

/// Target-agnostic singleflight async lock (`tokio::sync::Mutex` on `native-io`, no-op on `wasm32`).
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub type FlightLock = Arc<tokio::sync::Mutex<()>>;
#[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
pub type FlightLock = Arc<()>;

#[inline]
pub fn new_flight_lock() -> FlightLock {
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    {
        Arc::new(tokio::sync::Mutex::new(()))
    }
    #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
    {
        Arc::new(())
    }
}

struct FlightLockGuard<'a> {
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    mutex_guard: Option<tokio::sync::OwnedMutexGuard<()>>,
    inflight: &'a SyncMap<Arc<str>, FlightLock>,
    key: Arc<str>,
    lock: FlightLock,
}

impl Drop for FlightLockGuard<'_> {
    fn drop(&mut self) {
        // Release the mutex guard first so `Arc::strong_count` excludes the guard's Arc clone.
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        let _ = self.mutex_guard.take();
        self.inflight.remove_if(&self.key, |_, v| {
            Arc::ptr_eq(v, &self.lock) && Arc::strong_count(v) <= 2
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
/// per-key [`FlightLock`], and memory stays strictly bounded via two-pass LRU eviction.
pub struct SingleflightLruCache<V> {
    map: SyncMap<Arc<str>, LruEntry<V>>,
    inflight: SyncMap<Arc<str>, FlightLock>,
    budget: ByteBudget,
    max_entry_bytes: u64,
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
            inflight: SyncMap::new(),
            budget: ByteBudget::new(max_bytes),
            max_entry_bytes,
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

    pub fn acquire_lock(&self, key: &Arc<str>) -> FlightLock {
        self.inflight
            .get_or_insert_with(Arc::clone(key), new_flight_lock)
    }

    pub fn release_lock(&self, key: &Arc<str>, lock: &FlightLock) {
        self.inflight
            .remove_if(key, |_, v| Arc::ptr_eq(v, lock) && Arc::strong_count(v) <= 2);
    }

    async fn lock_key(&self, key: Arc<str>) -> FlightLockGuard<'_> {
        let lock = self.acquire_lock(&key);
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        let mutex_guard = Some(Arc::clone(&lock).lock_owned().await);
        FlightLockGuard {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            mutex_guard,
            inflight: &self.inflight,
            key,
            lock,
        }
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
        let arc_key: Arc<str> = Arc::from(key);
        let _guard = self.lock_key(Arc::clone(&arc_key)).await;
        if let Some(hit) = self.get(key) {
            return Ok(hit);
        }
        let res = fetch().await;
        if let Ok(ref val) = res {
            let bytes = size_of(&arc_key, val);
            self.put(arc_key, val.clone(), bytes);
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
        if let Some(hit) = self.get(key) {
            return Ok(Some(hit));
        }
        let arc_key: Arc<str> = Arc::from(key);
        let _guard = self.lock_key(Arc::clone(&arc_key)).await;
        if let Some(hit) = self.get(key) {
            return Ok(Some(hit));
        }
        let res = fetch().await;
        if let Ok(Some(ref val)) = res {
            let bytes = size_of(&arc_key, val);
            self.put(arc_key, val.clone(), bytes);
        }
        res
    }

    pub fn clear(&self) {
        let mut removed = 0u64;
        self.map.retain(|_, entry| {
            removed = removed.saturating_add(entry.bytes);
            false
        });
        if removed > 0 {
            self.budget.sub(removed);
        }
    }

    #[inline(always)]
    pub fn current_bytes(&self) -> u64 {
        self.budget.current_bytes_acquire()
    }

    #[inline(always)]
    pub fn max_bytes(&self) -> u64 {
        self.budget.max_bytes()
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

impl<V> EvictTarget for SingleflightLruCache<V> {
    type Key = Arc<str>;

    fn candidates(&self) -> Vec<(u64, Arc<str>)> {
        self.map
            .collect_candidates(|k, v| (v.last_used.load(Ordering::Relaxed), Arc::clone(k)))
    }

    fn remove_if_cold(&self, key: &Arc<str>, expected_stamp: u64) -> Option<u64> {
        self.map
            .remove_if(key, |_, v| {
                v.last_used.load(Ordering::Relaxed) == expected_stamp
            })
            .map(|(_, v)| v.bytes)
    }

    fn remove_now(&self, key: &Arc<str>) -> Option<u64> {
        self.map.remove(key).map(|(_, v)| v.bytes)
    }
}
