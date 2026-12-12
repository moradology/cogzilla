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
            let charge = self.budget.reserve(bytes);
            let old = self.map.insert(
                key,
                TestEntry {
                    bytes,
                    last_used: AtomicU64::new(stamp),
                },
            );
            if charge.commit(old.map_or(0, |entry| entry.bytes)) > self.budget.max_bytes() {
                self.budget
                    .evict_after_insert(self, || self.budget.max_bytes(), stamp);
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
        self.max_concurrent_evictors
            .fetch_max(cur, Ordering::SeqCst);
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
    // requested follow-up pass.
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
    // If Thread 2 requests eviction while Thread 1 is still active, its next pass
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
        .get_or_try_fetch_opt(
            "k2",
            |_, v| v.len() as u64,
            || async { Ok(Some("world".to_string())) },
        )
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
            self.budget
                .evict_after_insert(self, || self.budget.max_bytes(), stamp);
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
                assert!(
                    cur <= t.budget.max_bytes(),
                    "over budget at {shards} shards"
                );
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
    target
        .budget
        .evict_after_insert(&target, || target.budget.max_bytes(), new_stamp);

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
fn sampler_persists_the_final_adapted_window() {
    // Two underfilled eviction passes widen the window before a dense sample halves it.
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
                // The dense sample halves the learned window from eight shards to four.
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
    target
        .budget
        .policy
        .sample_window
        .store(2, Ordering::Relaxed);
    // Advance clock so candidate stamp 1 < protect_from.
    target.budget.touch();
    target.budget.touch();
    target.budget.add(500);

    target.budget.evict_to_budget(&target);
    assert_eq!(target.calls.load(Ordering::Relaxed), 3);
    assert_eq!(
        target.budget.policy.sample_window.load(Ordering::Relaxed),
        4,
        "two widenings followed by one halving must persist the final width"
    );

    // A dense first pass also halves the learned width.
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
    shrink
        .budget
        .policy
        .sample_window
        .store(8, Ordering::Relaxed);
    shrink.budget.touch();
    shrink.budget.touch();
    shrink.budget.add(500);
    shrink.budget.evict_to_budget(&shrink);
    assert_eq!(
        shrink.budget.policy.sample_window.load(Ordering::Relaxed),
        4,
        "sample_window should shrink from 8 to 4 when > MAX_SAMPLE_CANDIDATES are returned"
    );
}

#[test]
fn full_sweep_progress_returns_to_sampling_with_original_protection() {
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
            // All entries are at `protected_stamp`, so Pass 1
            // skips them all and Pass 2 (`remove_now`) drops them.
            (0..64u64).map(|k| (self.protected_stamp, k)).collect()
        }

        fn sample_candidates(
            &self,
            _start_shard: usize,
            _shard_count: usize,
        ) -> Option<SampledCandidates<u64>> {
            let call = self.sample_calls.fetch_add(1, Ordering::Relaxed);
            // First sample contains only protected entries. The next contains unrelated later inserts.
            let stamp = if call == 0 {
                self.protected_stamp
            } else {
                self.protected_stamp + 2
            };
            let cands = (0..MIN_SAMPLE_CANDIDATES as u64)
                .map(|k| (stamp, k))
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
    // Keep this insert protected through the full sweep and subsequent sample.
    let protected_stamp = budget.touch();
    budget.add(250);

    let target = RecoveryTarget {
        budget,
        sample_calls: AtomicUsize::new(0),
        full_calls: AtomicUsize::new(0),
        pass1_after_recovery: AtomicUsize::new(0),
        protected_stamp,
    };

    target
        .budget
        .evict_after_insert(&target, || target.budget.max_bytes(), protected_stamp);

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
        "Pass 1 should succeed on the sampled pass on unrelated inserts after Pass 2"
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
        .get_or_try_fetch_opt(
            "k2",
            |_, v| v.len() as u64,
            || async { Ok::<_, ()>(Some("fresh_v2".to_string())) },
        )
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

#[test]
fn concurrent_reservations_refund_only_unpublished_bytes() {
    let budget = ByteBudget::new(120);
    let barrier = std::sync::Barrier::new(8);
    std::thread::scope(|scope| {
        for i in 0..8 {
            let (budget, barrier) = (&budget, &barrier);
            scope.spawn(move || {
                let charge = budget.reserve(15);
                barrier.wait();
                assert_eq!(budget.current_bytes(), 120);
                barrier.wait();
                if i % 2 == 0 {
                    charge.commit(0);
                }
            });
        }
    });
    assert_eq!(budget.current_bytes(), 60);
    assert_eq!(budget.reserve(5).commit(15), 50);
}

#[test]
fn shrink_to_zero_while_reservation_is_pending() {
    let target = InstrumentedTarget::new(100);
    target.insert(1, 40);
    let pending = target.budget.reserve(30);
    target.budget.evict_to_limit(&target, 0);
    assert_eq!(target.actual_bytes(), 0);
    assert_eq!(target.budget.current_bytes(), 30);
    drop(pending);
    assert_eq!(target.budget.current_bytes(), 0);
}

#[test]
fn tighter_per_call_limit_is_handed_to_the_active_evictor() {
    let target = Arc::new(InstrumentedTarget::new(100));
    for key in 0..5 {
        target.insert(key, 20);
    }
    let entered = Arc::new(std::sync::Barrier::new(2));
    let resume = Arc::new(std::sync::Barrier::new(2));
    let (start, end) = (entered.clone(), resume.clone());
    *target.on_candidates.lock().unwrap() = Some(Box::new(move || {
        start.wait();
        end.wait();
    }));
    thread::scope(|scope| {
        scope.spawn(|| target.budget.evict_to_limit(&*target, 80));
        entered.wait();
        target.budget.evict_to_limit(&*target, 0);
        resume.wait();
    });
    assert_eq!(target.actual_bytes(), 0);
    assert_eq!(target.budget.current_bytes(), 0);
    assert_eq!(target.budget.max_bytes(), 100);
}

#[test]
fn exhausted_all_shard_sample_checks_authoritative_candidates() {
    struct Target(AtomicBool);
    impl EvictTarget for Target {
        type Key = ();
        fn sample_candidates(&self, _: usize, _: usize) -> Option<SampledCandidates<()>> {
            Some((Vec::new(), 1))
        }
        fn candidates(&self) -> Vec<(u64, ())> {
            vec![(1, ())]
        }
        fn remove_if_cold(&self, key: &(), _: u64) -> Option<u64> {
            self.remove_now(key)
        }
        fn remove_now(&self, _: &()) -> Option<u64> {
            self.0.swap(false, Ordering::Relaxed).then_some(1)
        }
    }
    let budget = ByteBudget::new(0);
    let target = Target(AtomicBool::new(true));
    budget.reserve(1).commit(0);
    budget.evict_to_budget(&target);
    assert_eq!(budget.current_bytes(), 0);
    assert!(!target.0.load(Ordering::Relaxed));
}

#[tokio::test]
async fn zero_budget_bypasses_singleflight_and_does_not_retain() {
    let cache: SingleflightLruCache<u32> = SingleflightLruCache::new(0);
    let barrier = Arc::new(tokio::sync::Barrier::new(2));
    let fetch = |val| {
        let b = Arc::clone(&barrier);
        cache.get_or_try_fetch(
            "k",
            |_, _| 16,
            move || async move {
                b.wait().await;
                Ok::<_, ()>(val)
            },
        )
    };
    let (a, b) = tokio::time::timeout(std::time::Duration::from_secs(2), async {
        tokio::join!(fetch(1), fetch(2))
    })
    .await
    .expect("zero-budget callers must not serialize on the per-key flight lock");
    assert_eq!((a, b), (Ok(1), Ok(2)));
    assert_eq!(cache.get("k"), None);
    assert_eq!(cache.current_bytes(), 0);
}
