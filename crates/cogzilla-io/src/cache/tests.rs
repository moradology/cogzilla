use super::*;
use cogzilla_codec::{AlignedF32Slab, BlockStats, DecodedBand};

const BLOCK_FLOATS: usize = 1024;
const BLOCK_BYTES: usize = BLOCK_FLOATS * 4;

fn key(i: u32) -> BlockKey {
    BlockKey {
        dataset_id: 1,
        ifd_idx: 0,
        tile_idx: i,
    }
}

#[test]
fn masked_and_unmasked_keys_keep_the_full_ifd_index() {
    let base = key(0);
    let mut keys = std::collections::HashSet::new();
    for ifd_idx in [0, 1 << 15, 1 << 16, (1 << 16) + 1] {
        let masked = BlockKey { ifd_idx, ..base };
        assert!(keys.insert(masked));
        assert!(keys.insert(masked.unmasked()));
    }
}

#[test]
fn raw_block_cache_caches_compressed_and_skips_incompressible() {
    let rc = RawBlockCache::new(1024);
    let k_comp = key(1);
    let k_raw = key(2);
    // 100 bytes compressed vs 1000 bytes decoded (10x ratio) -> cached
    rc.put(k_comp, Bytes::from(vec![7u8; 100]), 1000);
    assert_eq!(rc.get(&k_comp).map(|b| b.len()), Some(100));
    // 600 bytes vs 1000 bytes decoded (<2x ratio) -> skipped
    rc.put(k_raw, Bytes::from(vec![9u8; 600]), 1000);
    assert!(rc.get(&k_raw).is_none());
    assert_eq!(rc.current_bytes(), 100);
}

fn block_with_value(val: f32) -> Arc<DecodedTile> {
    Arc::new(DecodedTile {
        bands: vec![DecodedBand {
            data: AlignedF32Slab::filled(BLOCK_FLOATS, val).into(),
            width: 32,
            height: 32,
            stats: BlockStats {
                all_nodata: false,
                no_nodata: true,
                min: val,
                max: val,
            },
        }],
    })
}

fn block() -> Arc<DecodedTile> {
    block_with_value(1.0)
}

fn key_for_dataset(dataset_id: u64, tile_idx: u32) -> BlockKey {
    BlockKey {
        dataset_id,
        ifd_idx: 0,
        tile_idx,
    }
}

fn first_sample(tile: &DecodedTile) -> f32 {
    tile.bands[0].stats.min
}

fn insert(cache: &SingleflightBlockCache, i: u32) {
    cache.insert_ready(key(i), block());
}

fn contains(cache: &SingleflightBlockCache, i: u32) -> bool {
    cache.ready.contains_key(&key(i))
}

#[test]
fn evicts_oldest_inserted_blocks_first() {
    let cache = SingleflightBlockCache::new(16 * BLOCK_BYTES);
    for i in 0..16 {
        insert(&cache, i);
    }
    assert_eq!(cache.current_bytes(), 16 * BLOCK_BYTES);

    // The 17th block pushes the cache over its cap: sharded caches drop the oldest eighth
    // (2 blocks); single-shard builds fall back to a full sweep and drop a quarter (4 blocks).
    let evicted: u32 = if cfg!(all(feature = "native-io", not(target_arch = "wasm32"))) {
        2
    } else {
        4
    };
    insert(&cache, 16);
    for i in 0..evicted {
        assert!(!contains(&cache, i), "block {i} should have been evicted");
    }
    for i in evicted..=16 {
        assert!(contains(&cache, i), "block {i} should have been kept");
    }
    assert_eq!(cache.current_bytes(), (17 - evicted as usize) * BLOCK_BYTES);
}

#[test]
fn recently_read_blocks_survive_eviction() {
    let cache = SingleflightBlockCache::new(16 * BLOCK_BYTES);
    for i in 0..16 {
        insert(&cache, i);
    }
    // Blocks 0 and 2 are the oldest by insertion but the most recently read, through each
    // of the hit paths.
    assert!(cache.try_get_fast(&key(0)).is_some());
    assert!(matches!(cache.acquire(key(2)), LookupResult::Hit(_)));
    assert!(matches!(cache.peek_state(&key(3)), Some(Ok(_))));

    insert(&cache, 16);
    for i in [0, 2, 3] {
        assert!(contains(&cache, i), "recently read block {i} was evicted");
    }
    // Coldest blocks after touching 0, 2, 3 are 1, 4, 5, 6, ...
    // Sharded caches drop the oldest eighth (2 blocks: 1, 4); single-shard builds drop a
    // quarter (4 blocks: 1, 4, 5, 6).
    let (evicted, kept): (&[u32], &[u32]) =
        if cfg!(all(feature = "native-io", not(target_arch = "wasm32"))) {
            (&[1, 4], &[5, 6])
        } else {
            (&[1, 4, 5, 6], &[7, 8])
        };
    for &i in evicted {
        assert!(
            !contains(&cache, i),
            "cold block {i} should have been evicted"
        );
    }
    for &i in kept {
        assert!(contains(&cache, i), "block {i} should have been kept");
    }
    assert_eq!(cache.current_bytes(), (17 - evicted.len()) * BLOCK_BYTES);
}

#[test]
fn a_hot_block_outlives_many_rounds_of_churn() {
    let cache = SingleflightBlockCache::new(16 * BLOCK_BYTES);
    insert(&cache, 0);
    for i in 1..2000 {
        insert(&cache, i);
        assert!(
            cache.try_get_fast(&key(0)).is_some(),
            "hot block evicted after {i} inserts"
        );
    }
    assert!(cache.current_bytes() <= 16 * BLOCK_BYTES);
}

#[test]
fn in_flight_entries_are_never_evicted() {
    let cache = SingleflightBlockCache::new(4 * BLOCK_BYTES);
    assert!(matches!(cache.acquire(key(999)), LookupResult::Owner(_)));
    for i in 0..64 {
        insert(&cache, i);
    }
    assert!(matches!(cache.acquire(key(999)), LookupResult::Wait(_)));
}

#[test]
fn clear_detaches_in_flight_entries_and_zeros_ready_bytes() {
    let cache = SingleflightBlockCache::new(8 * BLOCK_BYTES);
    insert(&cache, 1);
    insert(&cache, 2);
    assert_eq!(cache.current_bytes(), 2 * BLOCK_BYTES);
    let epoch_before = cache.clear_epoch();
    assert!(matches!(cache.acquire(key(99)), LookupResult::Owner(_)));
    cache.clear();
    assert_eq!(cache.clear_epoch(), epoch_before + 1);
    assert_eq!(cache.current_bytes(), 0);
    assert_eq!(cache.in_flight_count(), 0);
    assert!(!contains(&cache, 1));
    assert!(!contains(&cache, 99));
    assert!(
        matches!(cache.acquire(key(99)), LookupResult::Owner(_)),
        "post-clear acquire must elect a fresh leader instead of joining a pre-clear flight"
    );
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[tokio::test]
async fn clear_blocks_stale_in_flight_leader_publish_and_wakes_waiter() {
    let cache = Arc::new(SingleflightBlockCache::new(8 * BLOCK_BYTES));
    let k1 = key(42);
    let LookupResult::Owner(f1) = cache.acquire(k1) else {
        panic!("expected Owner");
    };
    let guard1 = cache.guard(k1, f1);
    let LookupResult::Wait(waiter_f1) = cache.acquire(k1) else {
        panic!("expected Wait");
    };

    let notified_on_clear = waiter_f1.notified();
    tokio::pin!(notified_on_clear);
    notified_on_clear.as_mut().enable();

    // Clear while leader 1 is in-flight: must detach f1 and wake parked waiters.
    cache.clear();
    tokio::time::timeout(std::time::Duration::from_millis(200), notified_on_clear)
        .await
        .expect("clear() must wake waiters parked on detached flights");
    assert!(cache.peek_state(&k1).is_none());
    assert_eq!(cache.in_flight_count(), 0);

    // Even if a follower re-parks on the old flight handle before leader 1 finishes,
    // leader 1's completion must still wake it and deliver the outcome without caching stale data.
    let notified_on_complete = waiter_f1.notified();
    tokio::pin!(notified_on_complete);
    notified_on_complete.as_mut().enable();

    guard1.complete(block_with_value(1.0));
    tokio::time::timeout(std::time::Duration::from_millis(200), notified_on_complete)
        .await
        .expect("detached leader completion must still wake followers");
    match waiter_f1.take_outcome() {
        Some(Ok(tile)) => assert_eq!(first_sample(&tile), 1.0),
        other => panic!("expected Ok(stale tile) on detached flight outcome, got {other:?}"),
    }
    assert!(
        cache.try_get_fast(&k1).is_none(),
        "pre-clear leader must not publish stale tile into cache"
    );
    assert_eq!(cache.current_bytes(), 0);
    assert_eq!(cache.exact_ready_bytes(), 0);

    // Replacement-leader race: post-clear leader publishes fresh tile; late pre-clear leader
    // must not overwrite it or corrupt byte accounting.
    let k2 = key(43);
    let LookupResult::Owner(stale_f) = cache.acquire(k2) else {
        panic!("expected Owner");
    };
    let stale_guard = cache.guard(k2, stale_f);
    cache.clear();

    let LookupResult::Owner(fresh_f) = cache.acquire(k2) else {
        panic!("expected fresh post-clear Owner");
    };
    let fresh_guard = cache.guard(k2, fresh_f);
    fresh_guard.complete(block_with_value(2.0));
    stale_guard.complete(block_with_value(99.0));

    let cached = cache
        .try_get_fast(&k2)
        .expect("fresh post-clear tile must remain cached");
    assert_eq!(first_sample(&cached), 2.0);
    assert_eq!(cache.current_bytes(), BLOCK_BYTES);
    assert_eq!(cache.exact_ready_bytes(), BLOCK_BYTES);
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[tokio::test]
async fn evict_dataset_blocks_stale_in_flight_leader_publish_and_preserves_other_datasets() {
    let cache = Arc::new(SingleflightBlockCache::new(8 * BLOCK_BYTES));
    let ds1_ready = key_for_dataset(1, 1);
    let ds1_inflight = key_for_dataset(1, 2);
    let ds2_ready = key_for_dataset(2, 1);
    let ds2_inflight = key_for_dataset(2, 2);

    // Seed ready tiles in both datasets.
    let LookupResult::Owner(f_ds1) = cache.acquire(ds1_ready) else {
        panic!("expected Owner");
    };
    cache
        .guard(ds1_ready, f_ds1)
        .complete(block_with_value(1.0));
    let LookupResult::Owner(f_ds2) = cache.acquire(ds2_ready) else {
        panic!("expected Owner");
    };
    cache
        .guard(ds2_ready, f_ds2)
        .complete(block_with_value(2.0));
    assert_eq!(cache.current_bytes(), 2 * BLOCK_BYTES);

    // Start in-flight leaders in both datasets, plus a waiter on dataset 1.
    let LookupResult::Owner(f1) = cache.acquire(ds1_inflight) else {
        panic!("expected Owner for ds1");
    };
    let guard1 = cache.guard(ds1_inflight, f1);
    let LookupResult::Wait(waiter_f1) = cache.acquire(ds1_inflight) else {
        panic!("expected Wait for ds1");
    };
    let LookupResult::Owner(f2) = cache.acquire(ds2_inflight) else {
        panic!("expected Owner for ds2");
    };
    let f2_cell = Arc::clone(f2.flight());
    let guard2 = cache.guard(ds2_inflight, f2);

    let notified_on_evict = waiter_f1.notified();
    tokio::pin!(notified_on_evict);
    notified_on_evict.as_mut().enable();

    // Evict dataset 1: must remove ds1 ready + detach ds1 inflight and wake ds1 waiter,
    // while leaving dataset 2's ready and in-flight entries intact.
    cache.evict_dataset(1);
    tokio::time::timeout(std::time::Duration::from_millis(200), notified_on_evict)
        .await
        .expect("evict_dataset() must wake waiters on detached flights");
    assert!(cache.try_get_fast(&ds1_ready).is_none());
    assert!(cache.peek_state(&ds1_inflight).is_none());
    assert!(cache.try_get_fast(&ds2_ready).is_some());
    match cache.peek_state(&ds2_inflight) {
        Some(Err(live)) => assert!(Arc::ptr_eq(&live, &f2_cell), "ds2 flight must stay live"),
        other => panic!("expected live ds2 flight, got {other:?}"),
    }
    assert_eq!(cache.current_bytes(), BLOCK_BYTES);

    // Pre-evict dataset 1 leader completes: must not publish stale tile into cache,
    // while still delivering its outcome to its own waiter.
    let notified_on_complete = waiter_f1.notified();
    tokio::pin!(notified_on_complete);
    notified_on_complete.as_mut().enable();

    guard1.complete(block_with_value(10.0));
    tokio::time::timeout(std::time::Duration::from_millis(200), notified_on_complete)
        .await
        .expect("detached ds1 leader completion must still wake followers");
    match waiter_f1.take_outcome() {
        Some(Ok(tile)) => assert_eq!(first_sample(&tile), 10.0),
        other => panic!("expected Ok(stale tile) on detached ds1 flight, got {other:?}"),
    }
    assert!(
        cache.try_get_fast(&ds1_inflight).is_none(),
        "pre-evict leader must not publish stale tile into cache"
    );
    assert_eq!(cache.current_bytes(), BLOCK_BYTES);
    assert_eq!(cache.exact_ready_bytes(), BLOCK_BYTES);

    // Untouched dataset 2 leader completes normally and publishes its tile.
    guard2.complete(block_with_value(20.0));
    let cached_ds2 = cache
        .try_get_fast(&ds2_inflight)
        .expect("untouched ds2 leader must publish normally");
    assert_eq!(first_sample(&cached_ds2), 20.0);
    assert_eq!(cache.current_bytes(), 2 * BLOCK_BYTES);
    assert_eq!(cache.exact_ready_bytes(), 2 * BLOCK_BYTES);

    // Replacement-leader race on dataset 1 after evict_dataset(1).
    let ds1_race = key_for_dataset(1, 3);
    let LookupResult::Owner(stale_f) = cache.acquire(ds1_race) else {
        panic!("expected Owner");
    };
    let stale_guard = cache.guard(ds1_race, stale_f);
    cache.evict_dataset(1);

    let LookupResult::Owner(fresh_f) = cache.acquire(ds1_race) else {
        panic!("expected fresh post-evict Owner");
    };
    let fresh_guard = cache.guard(ds1_race, fresh_f);
    fresh_guard.complete(block_with_value(30.0));
    stale_guard.complete(block_with_value(99.0));

    let cached_fresh = cache
        .try_get_fast(&ds1_race)
        .expect("fresh post-evict tile must remain cached");
    assert_eq!(first_sample(&cached_fresh), 30.0);
    assert_eq!(cache.current_bytes(), 3 * BLOCK_BYTES);
    assert_eq!(cache.exact_ready_bytes(), 3 * BLOCK_BYTES);
}

#[test]
fn singleflight_fail_broadcasts_error_while_drop_signals_cancellation() {
    let cache = Arc::new(SingleflightBlockCache::new(8 * BLOCK_BYTES));
    // 1. Explicit fail() delivers Err(Arc<IoError>) directly to parked waiters.
    let LookupResult::Owner(f1) = cache.acquire(key(1)) else {
        panic!("expected Owner");
    };
    let guard = cache.guard(key(1), f1);
    let LookupResult::Wait(flight) = cache.acquire(key(1)) else {
        panic!("expected Wait");
    };
    guard.fail(Arc::new(IoError::HttpStatus {
        status: 503,
        url: "https://example.com/a.tif".into(),
    }));
    match flight.take_outcome() {
        Some(Err(err)) => assert!(matches!(
            err.root(),
            IoError::HttpStatus { status: 503, .. }
        )),
        _ => panic!("expected shared 503 error"),
    }
    assert!(cache.peek_state(&key(1)).is_none());

    // 2. Dropping guard (cancellation) leaves outcome == None so waiters take over.
    let LookupResult::Owner(f2) = cache.acquire(key(2)) else {
        panic!("expected Owner");
    };
    let guard2 = cache.guard(key(2), f2);
    let LookupResult::Wait(flight2) = cache.acquire(key(2)) else {
        panic!("expected Wait");
    };
    drop(guard2);
    assert!(flight2.take_outcome().is_none());
    assert!(cache.peek_state(&key(2)).is_none());
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[tokio::test]
async fn detached_inflight_guard_drop_wakes_old_waiter_and_preserves_new_leader_1662() {
    let cache = Arc::new(SingleflightBlockCache::new(8 * BLOCK_BYTES));
    let LookupResult::Owner(f1) = cache.acquire(key(10)) else {
        panic!("expected Owner");
    };
    let guard1 = cache.guard(key(10), f1);
    let LookupResult::Wait(waiter_f1) = cache.acquire(key(10)) else {
        panic!("expected Wait");
    };

    let notified = waiter_f1.notified();
    tokio::pin!(notified);
    notified.as_mut().enable();

    // Detach f1 directly from the map WITHOUT notifying waiters, then install a second leader.
    cache.flights.replace(&key(10), false, || {});
    let LookupResult::Owner(f2) = cache.acquire(key(10)) else {
        panic!("expected second Owner");
    };
    let f2_cell = Arc::clone(f2.flight());
    let _guard2 = cache.guard(key(10), f2);

    // Dropping stale guard1 must wake f1's waiters AND must NOT evict f2's live slot.
    drop(guard1);
    tokio::time::timeout(std::time::Duration::from_millis(200), notified)
        .await
        .expect("detached guard1 drop must wake f1 waiters");
    match cache.peek_state(&key(10)) {
        Some(Err(live)) => assert!(
            Arc::ptr_eq(&live, &f2_cell),
            "f2 must remain the live flight"
        ),
        other => panic!("expected live f2, got {other:?}"),
    }
    assert_eq!(cache.current_bytes(), 0);
}

#[test]
fn portable_notify_unregisters_cancelled_and_repolled_wakers_1662() {
    use std::sync::atomic::AtomicUsize;
    use std::task::{Wake, Waker};

    struct CountingWake(AtomicUsize);
    impl Wake for CountingWake {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let notify = PortableNotify::new();
    let wake_dropped = Arc::new(CountingWake(AtomicUsize::new(0)));
    let wake_live = Arc::new(CountingWake(AtomicUsize::new(0)));

    let w1 = Waker::from(wake_dropped.clone());
    let w2 = Waker::from(wake_live.clone());
    let mut cx1 = Context::from_waker(&w1);
    let mut cx2 = Context::from_waker(&w2);

    let mut f_dropped = Box::pin(notify.notified());
    let mut f_live = Box::pin(notify.notified());

    // Repeated polls of the same waiter must not duplicate waker references.
    for _ in 0..5 {
        assert!(matches!(f_dropped.as_mut().poll(&mut cx1), Poll::Pending));
    }
    assert_eq!(Arc::strong_count(&wake_dropped), 3); // local + w1 + 1 stored slot

    assert!(matches!(f_live.as_mut().poll(&mut cx2), Poll::Pending));

    // Dropping the cancelled waiter must release its waker BEFORE notify_waiters fires.
    drop(f_dropped);
    drop(w1);
    assert_eq!(
        Arc::strong_count(&wake_dropped),
        1,
        "dropped PortableNotified must unregister its waker immediately"
    );

    // Surviving waiter must still be woken cleanly.
    notify.notify_waiters();
    assert_eq!(wake_live.0.load(Ordering::SeqCst), 1);
    assert!(matches!(f_live.as_mut().poll(&mut cx2), Poll::Ready(())));
    assert_eq!(wake_dropped.0.load(Ordering::SeqCst), 0);
}

#[test]
fn take_outcome_recheck_across_complete_fail_cancel_and_replacement_1662() {
    let cache = Arc::new(SingleflightBlockCache::new(8 * BLOCK_BYTES));

    // 1. Complete + clear (peek_state == None): waiter's take_outcome() still returns its
    //    exact tile, and a newer flight on the same key starts clean without leaking stale
    //    outcomes in either direction.
    let tile1 = block();
    let tile2 = block();
    let LookupResult::Owner(f1) = cache.acquire(key(20)) else {
        panic!("expected Owner for f1");
    };
    let guard1 = cache.guard(key(20), f1);
    let LookupResult::Wait(w1) = cache.acquire(key(20)) else {
        panic!("expected Wait for w1");
    };
    assert!(w1.take_outcome().is_none());

    guard1.complete(tile1.clone());
    cache.clear();
    assert!(cache.peek_state(&key(20)).is_none());
    match w1.take_outcome() {
        Some(Ok(got)) => assert!(Arc::ptr_eq(&got, &tile1)),
        other => panic!("expected Ok(tile1) after clear, got {other:?}"),
    }

    // Start a replacement flight on the same key and complete it with tile2.
    let LookupResult::Owner(f2) = cache.acquire(key(20)) else {
        panic!("expected Owner for f2");
    };
    let guard2 = cache.guard(key(20), f2);
    let LookupResult::Wait(w2) = cache.acquire(key(20)) else {
        panic!("expected Wait for w2");
    };
    assert!(
        w2.take_outcome().is_none(),
        "new flight must not inherit f1 outcome"
    );
    guard2.complete(tile2.clone());
    match w2.take_outcome() {
        Some(Ok(got)) => assert!(Arc::ptr_eq(&got, &tile2)),
        other => panic!("expected Ok(tile2), got {other:?}"),
    }
    match w1.take_outcome() {
        Some(Ok(got)) => assert!(
            Arc::ptr_eq(&got, &tile1),
            "w1 must retain tile1 and never observe f2's outcome"
        ),
        other => panic!("expected Ok(tile1), got {other:?}"),
    }

    // 2. Detached complete & detached fail: when a stale flight has been replaced in the map
    //    by a live flight, completing or failing the stale guard populates only the stale
    //    flight's take_outcome(), leaves the live flight untouched with outcome == None, and
    //    does not charge cache bytes for a detached completion.
    cache.clear();
    let LookupResult::Owner(stale_ok) = cache.acquire(key(21)) else {
        panic!("expected Owner");
    };
    let stale_ok_guard = cache.guard(key(21), stale_ok);
    let LookupResult::Wait(stale_ok_waiter) = cache.acquire(key(21)) else {
        panic!("expected Wait");
    };
    cache.flights.replace(&key(21), false, || {});
    let LookupResult::Owner(live_flight) = cache.acquire(key(21)) else {
        panic!("expected Owner for live replacement");
    };
    let live_cell = Arc::clone(live_flight.flight());
    let live_guard = cache.guard(key(21), live_flight);

    let detached_tile = block();
    stale_ok_guard.complete(detached_tile.clone());
    match stale_ok_waiter.take_outcome() {
        Some(Ok(got)) => assert!(Arc::ptr_eq(&got, &detached_tile)),
        other => panic!("expected Ok(detached_tile), got {other:?}"),
    }
    assert!(live_cell.take_outcome().is_none());
    assert_eq!(
        cache.current_bytes(),
        0,
        "detached complete must not charge budget"
    );
    match cache.peek_state(&key(21)) {
        Some(Err(cur)) => assert!(Arc::ptr_eq(&cur, &live_cell)),
        other => panic!("expected live_flight still active, got {other:?}"),
    }
    drop(live_guard);
    assert!(live_cell.take_outcome().is_none());
    assert!(cache.peek_state(&key(21)).is_none());

    // 3. Detached fail with live replacement.
    let LookupResult::Owner(stale_err) = cache.acquire(key(22)) else {
        panic!("expected Owner");
    };
    let stale_err_guard = cache.guard(key(22), stale_err);
    let LookupResult::Wait(stale_err_waiter) = cache.acquire(key(22)) else {
        panic!("expected Wait");
    };
    cache.flights.replace(&key(22), false, || {});
    let LookupResult::Owner(live_flight2) = cache.acquire(key(22)) else {
        panic!("expected Owner for live replacement");
    };
    let live_cell2 = Arc::clone(live_flight2.flight());
    let live_guard2 = cache.guard(key(22), live_flight2);

    stale_err_guard.fail(Arc::new(IoError::HttpStatus {
        status: 502,
        url: "https://example.com/detached.tif".into(),
    }));
    match stale_err_waiter.take_outcome() {
        Some(Err(err)) => assert!(matches!(
            err.root(),
            IoError::HttpStatus { status: 502, .. }
        )),
        other => panic!("expected Err(502) on detached flight, got {other:?}"),
    }
    assert!(live_cell2.take_outcome().is_none());
    match cache.peek_state(&key(22)) {
        Some(Err(cur)) => assert!(Arc::ptr_eq(&cur, &live_cell2)),
        other => panic!("expected live_flight2 still active, got {other:?}"),
    }
    live_guard2.complete(tile2.clone());
    match live_cell2.take_outcome() {
        Some(Ok(got)) => assert!(Arc::ptr_eq(&got, &tile2)),
        other => panic!("expected Ok(tile2) on live_flight2, got {other:?}"),
    }
    // Stale waiter still sees its own 502 error, not live_flight2's tile.
    match stale_err_waiter.take_outcome() {
        Some(Err(err)) => assert!(matches!(
            err.root(),
            IoError::HttpStatus { status: 502, .. }
        )),
        other => panic!("expected stale waiter to keep Err(502), got {other:?}"),
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn broadcast_flight_clear_detach_where_and_follower_cancel() {
    let flights: Arc<BroadcastFlight<u32, u32, &'static str>> = Arc::new(BroadcastFlight::new());
    let BroadcastClaim::Owner(c1) = flights.claim(1, || None) else {
        panic!("expected Owner")
    };
    let g1 = flights.guard(1, c1.clone());
    let BroadcastClaim::Wait(w_cancel) = flights.claim(1, || None) else {
        panic!("expected Wait")
    };
    let BroadcastClaim::Wait(w_keep) = flights.claim(1, || None) else {
        panic!("expected Wait")
    };

    // Cancel one follower mid-wait while keeping a second follower parked.
    let cancelled = tokio::spawn({
        let f = Arc::clone(&flights);
        async move { f.wait(&1, &w_cancel, || ()).await }
    });
    let waiter = tokio::spawn({
        let f = Arc::clone(&flights);
        async move { f.wait(&1, &w_keep, || ()).await }
    });
    tokio::task::yield_now().await;
    cancelled.abort();
    let _ = cancelled.await;

    // `clear(true, ...)` bumps epoch, detaches active flights, and wakes surviving followers.
    flights.clear(true, || {});
    assert_eq!(flights.epoch(), 1);
    assert!(flights.is_empty());
    assert!(waiter.await.unwrap().is_none());

    // Replacement leader in the new epoch is unaffected when detached leader `g1` finishes.
    let BroadcastClaim::Owner(c2) = flights.claim(1, || None) else {
        panic!("expected Owner")
    };
    let g2 = flights.guard(1, c2.clone());
    let mut published_stale = false;
    assert!(
        g1.finish(Ok(Arc::new(11)), |_| {
            published_stale = true;
        })
        .is_none()
    );
    assert!(!published_stale);
    assert!(matches!(c1.take_outcome(), Some(Ok(v)) if *v == 11));
    assert!(matches!(flights.peek(&1, || None), Some(Err(cur)) if Arc::ptr_eq(&cur, &c2)));

    // `detach_where` detaches only matching keys without bumping epoch.
    let BroadcastClaim::Owner(c3) = flights.claim(2, || None) else {
        panic!("expected Owner")
    };
    let g3 = flights.guard(2, c3);
    flights.detach_where(true, |k| *k == 1, || {});
    assert_eq!(flights.epoch(), 1);
    assert!(g2.finish(Ok(Arc::new(22)), |_| ()).is_none());
    assert!(g3.finish(Ok(Arc::new(33)), |_| ()).is_some());
    assert!(flights.is_empty());
}

#[test]
fn raw_only_publication_trims_linked_decoded_cache() {
    let (decoded, raw) = SingleflightBlockCache::linked_pair(BLOCK_BYTES * 2);
    insert(&decoded, 1);
    insert(&decoded, 2);
    assert_eq!(decoded.current_bytes(), BLOCK_BYTES * 2);
    raw.put(key(3), Bytes::from_static(b"compressed"), 100);
    assert!(raw.get(&key(3)).is_some());
    assert!(decoded.current_bytes() + raw.current_bytes() <= BLOCK_BYTES * 2);
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[test]
fn source_eviction_removes_ready_and_pending_view_blocks() {
    let cache = Arc::new(SingleflightBlockCache::new(BLOCK_BYTES * 4));
    let source = 5;
    let publish = |id| {
        let key = key_for_dataset(id, 0);
        let LookupResult::Owner(flight) = cache.acquire_for_source(key, source) else {
            panic!("expected miss")
        };
        cache.guard_for_source(key, source, flight)
    };
    publish(6).complete(block());
    let stale = publish(7);
    cache.insert_ready(key_for_dataset(8, 0), block());
    cache.evict_source(source);
    stale.complete(block());
    assert_eq!(cache.in_flight_count(), 0);
    assert!(cache.try_get_fast(&key_for_dataset(6, 0)).is_none());
    assert!(cache.try_get_fast(&key_for_dataset(7, 0)).is_none());
    assert!(cache.try_get_fast(&key_for_dataset(8, 0)).is_some());
    assert_eq!(cache.current_bytes(), BLOCK_BYTES);
}

/// Issue #3480: raw-cache fences are per dataset, and tracking them costs nothing once the
/// fetches are gone.
#[test]
fn raw_cache_fences_fetches_per_dataset_without_tracking_retired_ones_3480() {
    let rc = RawBlockCache::new(1024 * 1024);
    let publishes = |fetch: &SourceFetchHandle<u64>, dataset_id| {
        let key = key_for_dataset(dataset_id, 0);
        rc.put_if_current(fetch, key, Bytes::from_static(&[7; 16]), 1024);
        rc.get(&key).is_some()
    };

    let (a, b) = (rc.begin_fetch(1), rc.begin_fetch(2));
    rc.evict_dataset(2);
    assert!(publishes(&a, 1), "evicting B must not fence A");
    assert!(!publishes(&b, 2), "evicting B must fence B");
    assert!(!publishes(&a, 2), "a fetch of A must not publish for B");
    assert!(
        publishes(&rc.begin_fetch(2), 2),
        "a later fetch of B publishes"
    );

    // `clear` fences every dataset, and later evictions or churn never lift that.
    rc.clear();
    rc.evict_dataset(1);
    for id in 3..5_000 {
        drop(rc.begin_fetch(id));
        rc.evict_dataset(id);
    }
    assert!(!publishes(&a, 1), "clear must fence A for good");
    drop((a, b));
    let gate = rc.generations.read().unwrap();
    assert_eq!(gate.active_sources(), 0);
}

/// Issue #3480: fetches of sources that are never evicted do not accumulate, and pruning them
/// keeps the fence of a fetch that is still live.
#[test]
fn raw_cache_prunes_finished_fetches_without_losing_live_ones_3480() {
    let rc = RawBlockCache::new(1024 * 1024);
    let live = rc.begin_fetch(0);
    for id in 1..5_000 {
        drop(rc.begin_fetch(id));
        assert!(rc.generations.read().unwrap().tracked_sources() <= 64);
    }

    let key = key_for_dataset(0, 0);
    rc.put_if_current(&live, key, Bytes::from_static(&[7; 16]), 1024);
    assert!(rc.get(&key).is_some());
    rc.evict_dataset(0);
    rc.put_if_current(&live, key, Bytes::from_static(&[7; 16]), 1024);
    assert!(rc.get(&key).is_none());
}
