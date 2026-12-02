#![forbid(unsafe_code)]
//! Shared lock-free LRU eviction policy used by [`crate::SingleflightBlockCache`],
//! `DiskBlockCache`, `CogStore`'s URI cache, and downstream byte- or entry-bounded caches.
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

        let mut exhausted_passes = 0u8;

        loop {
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
                        exhausted = true;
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
                                if track_atomic {
                                    self.sub(freed);
                                }
                            }
                        }
                    }

                    if dropped == 0 {
                        exhausted = true;
                        break;
                    }
                }
            }

            // Dekker fence pair (evictor side): ensure `evicting = false` is globally visible
            // before re-reading `usage()` to close the lost-wakeup race where another thread
            // inserted while we were exiting `evict_to_limit`.
            std::sync::atomic::fence(Ordering::SeqCst);
            if usage() <= limit {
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
}
