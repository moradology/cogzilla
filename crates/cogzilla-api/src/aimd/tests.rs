use super::*;

#[test]
fn aimd_enforces_limit_and_returns_429_on_overflow() {
    let lim = AimdLimiter::new(true, 4, 2, 16, 100);
    let p1 = lim.try_acquire().unwrap();
    let p2 = lim.try_acquire().unwrap();
    let p3 = lim.try_acquire().unwrap();
    let p4 = lim.try_acquire().unwrap();
    assert!(lim.try_acquire().is_none(), "5th request must be shed");
    assert_eq!(lim.snapshot().rejected_429, 1);
    assert_eq!(lim.snapshot().admitted, 4);
    drop((p1, p2, p3, p4));
    assert_eq!(lim.snapshot().in_flight, 0);
    assert!(lim.try_acquire().is_some());
}

#[test]
fn requests_waiting_on_an_origin_free_their_slot_within_a_bound() {
    let lim = AimdLimiter::new(true, 16, 4, 4096, 100);
    let mut parked = Vec::new();
    while let Some(mut permit) = lim.try_acquire() {
        let tracker = permit.track_upstream_waits();
        tracker.enter();
        parked.push((permit, tracker));
    }
    assert_eq!(parked.len(), 64);

    // Their data arrives together: they all need the CPU now, so nothing new gets in.
    parked.iter().for_each(|(_, tracker)| tracker.exit());
    assert!(lim.try_acquire().is_none());

    // A request cancelled mid-wait leaves no slot behind.
    parked[0].1.enter();
    drop(parked);
    assert_eq!(lim.snapshot().in_flight, 0);
}

#[test]
fn aimd_additive_increase_and_multiplicative_decrease() {
    // Generous target_ms avoids scheduler-stall false slow samples under parallel test load.
    let lim = AimdLimiter::new(true, 20, 4, 100, 5_000);
    // Simulate fast completion under >= 50% load -> additive increase
    let mut guards = Vec::new();
    for _ in 0..12 {
        guards.push(lim.try_acquire().unwrap());
    }
    drop(guards);
    let after_inc = lim.current_limit();
    assert!(
        after_inc > 20,
        "expected additive increase, got {after_inc}"
    );

    // Simulate overload -> multiplicative decrease (after 100ms cooldown)
    std::thread::sleep(Duration::from_millis(105));
    lim.record_overload();
    let after_dec = lim.current_limit();
    assert!(
        after_dec < after_inc,
        "expected multiplicative decrease from {after_inc}, got {after_dec}"
    );
    assert!(after_dec >= 4);
}

#[test]
fn aimd_disabled_never_rejects() {
    let lim = AimdLimiter::new(false, 1, 1, 1, 10);
    let permits: Vec<_> = (0..100).filter_map(|_| lim.try_acquire()).collect();
    assert_eq!(permits.len(), 100);
    assert_eq!(lim.snapshot().rejected_429, 0);
}

#[test]
fn aimd_fast_completions_do_not_starve_decrease() {
    // Generous target_ms avoids scheduler-stall false slow samples under parallel test load.
    let lim = AimdLimiter::new(true, 40, 4, 100, 5_000);
    // Trigger a fast additive increase (updates last_inc_ms)
    let mut guards = Vec::new();
    for _ in 0..25 {
        guards.push(lim.try_acquire().unwrap());
    }
    drop(guards);
    let after_inc = lim.current_limit();
    assert_eq!(after_inc, 42, "additive increase should add +2");

    // Immediately record overload without waiting for 100ms — separate last_dec_ms must allow it!
    lim.record_overload();
    assert!(
        lim.current_limit() < after_inc,
        "fast increase must not starve multiplicative decrease"
    );
}

#[test]
fn aimd_single_slow_request_does_not_decrease_limit() {
    let lim = AimdLimiter::new(true, 16, 4, 64, 10);
    let p = lim.try_acquire().unwrap();
    std::thread::sleep(Duration::from_millis(20));
    drop(p);
    assert_eq!(
        lim.current_limit(),
        16,
        "a single uncontended slow request must not ratchet down concurrency limit"
    );
}

#[test]
fn aimd_concurrent_slow_requests_decrease_limit() {
    let lim = AimdLimiter::new(true, 16, 4, 64, 10);
    let p1 = lim.try_acquire().unwrap();
    let p2 = lim.try_acquire().unwrap();
    std::thread::sleep(Duration::from_millis(20));
    drop((p1, p2));
    assert!(
        lim.current_limit() < 16,
        "concurrent slow requests must trigger multiplicative decrease"
    );
}

#[test]
fn aimd_recovers_to_initial_limit_after_overload_subsides() {
    // Generous target_ms avoids scheduler-stall false slow samples under parallel test load.
    let lim = AimdLimiter::new(true, 16, 4, 64, 5_000);
    lim.record_overload();
    let decreased = lim.current_limit();
    assert!(
        decreased < 16,
        "expected decrease below 16, got {decreased}"
    );

    // Wait past the 100ms post-decrease cooldown, then complete fast sequential requests.
    std::thread::sleep(Duration::from_millis(105));
    for _ in 0..4 {
        let p = lim.try_acquire().unwrap();
        drop(p);
        std::thread::sleep(Duration::from_millis(55));
    }
    assert_eq!(
        lim.current_limit(),
        16,
        "fast sequential requests should recover limit back to initial_limit (16) without exceeding it"
    );
}

#[test]
fn aimd_concurrent_increase_and_decrease_stay_in_bounds() {
    use std::sync::{Arc, Barrier};

    let lim = Arc::new(AimdLimiter::new(true, 64, 8, 256, 50));
    let threads = 8;
    let barrier = Arc::new(Barrier::new(threads));

    let handles: Vec<_> = (0..threads)
        .map(|tid| {
            let lim = Arc::clone(&lim);
            let barrier = Arc::clone(&barrier);
            std::thread::spawn(move || {
                barrier.wait();
                for i in 0..200 {
                    // Reset cooldown timestamps on alternating iterations to force heavy
                    // contention between `increase_limit` and `decrease_limit`.
                    if i % 4 == 0 {
                        let mut adjustments = lim.tile.adjustments();
                        adjustments.last_inc_ms = -1000;
                        adjustments.last_dec_ms = -1000;
                    }
                    if (tid + i) % 2 == 0 {
                        lim.tile.increase_limit(lim.epoch, lim.current_limit());
                    } else {
                        lim.tile.decrease_limit(lim.epoch);
                    }
                    let cur = lim.current_limit();
                    assert!(
                        (8..=256).contains(&cur),
                        "limit {cur} escaped bounds [8, 256] under concurrent updates"
                    );
                }
            })
        })
        .collect();

    for h in handles {
        h.join().unwrap();
    }
    let final_lim = lim.current_limit();
    assert!((8..=256).contains(&final_lim));
    assert_eq!(lim.snapshot().in_flight, 0);
}

#[test]
fn aimd_high_upstream_wait_with_low_cpu_work_does_not_shrink_limit() {
    let lim = AimdLimiter::new(true, 16, 4, 64, 15);
    for class in [
        WorkloadClass::Metadata,
        WorkloadClass::Tile,
        WorkloadClass::Heavy,
    ] {
        let initial = lim.current_limit_for(class);
        let mut p1 = lim.try_acquire_class(class).unwrap();
        let mut p2 = lim.try_acquire_class(class).unwrap();
        // Simulate 40 ms of upstream origin wait with ~0 ms of local CPU work.
        let trackers = [p1.track_upstream_waits(), p2.track_upstream_waits()];
        trackers.iter().for_each(|t| t.enter());
        std::thread::sleep(Duration::from_millis(40));
        trackers.iter().for_each(|t| t.exit());
        drop((p1, p2));
        assert!(
            lim.current_limit_for(class) >= initial,
            "class {class:?}: high upstream wait with low local CPU work must not shrink limit, got {}",
            lim.current_limit_for(class)
        );
    }
}

#[test]
fn aimd_high_local_cpu_work_shrinks_limit_even_with_upstream_wait() {
    let lim = AimdLimiter::new(true, 16, 4, 64, 15);
    let mut p1 = lim.try_acquire().unwrap();
    let mut p2 = lim.try_acquire().unwrap();
    // Total RTT ~50 ms, of which only 10 ms was upstream wait -> ~40 ms local work > 15 ms target.
    let trackers = [p1.track_upstream_waits(), p2.track_upstream_waits()];
    trackers.iter().for_each(|t| t.enter());
    std::thread::sleep(Duration::from_millis(10));
    trackers.iter().for_each(|t| t.exit());
    std::thread::sleep(Duration::from_millis(40));
    drop((p1, p2));
    assert!(
        lim.current_limit() < 16,
        "high local CPU work (> target) must shrink limit, got {}",
        lim.current_limit()
    );
}

#[test]
fn aimd_recovers_smoothly_over_idle_time() {
    let lim = AimdLimiter::new(true, 16, 4, 64, 50)
        .with_idle_recovery_interval(Duration::from_millis(25));
    // Drive Tile and Heavy limits down toward floor via repeated overloads.
    for _ in 0..5 {
        lim.record_overload();
        lim.tile.adjustments().last_dec_ms = -1000;
        lim.heavy.adjustments().last_dec_ms = -1000;
    }
    let shrunk_tile = lim.current_limit();
    assert!(
        shrunk_tile < 12,
        "expected shrunk tile limit < 12, got {shrunk_tile}"
    );
    let shrunk_heavy = lim.current_limit_for(WorkloadClass::Heavy);
    assert!(
        shrunk_heavy < 4,
        "expected shrunk heavy limit < 4, got {shrunk_heavy}"
    );

    // Wait one idle interval -> partial smooth recovery.
    std::thread::sleep(Duration::from_millis(30));
    let mid = lim.current_limit();
    assert!(
        mid > shrunk_tile && mid <= 16,
        "expected partial idle recovery above {shrunk_tile}, got {mid}"
    );

    // Wait enough idle intervals -> full recovery back to initial_limit without exceeding it.
    std::thread::sleep(Duration::from_millis(150));
    assert_eq!(
        lim.current_limit(),
        16,
        "idle recovery must return tile limit to initial_limit (16) without exceeding it"
    );
    assert_eq!(
        lim.current_limit_for(WorkloadClass::Heavy),
        8,
        "idle recovery must return heavy limit to initial_limit (8) without exceeding it"
    );
}

#[test]
fn aimd_default_limits_for_cpu_and_gpu() {
    assert_eq!(AimdLimiter::default_limits(true, 4), (256, 32));
    assert_eq!(AimdLimiter::default_limits(true, 64), (256, 32));
    assert_eq!(AimdLimiter::default_limits(false, 4), (32, 16));
    assert_eq!(AimdLimiter::default_limits(false, 8), (64, 32));
    assert_eq!(AimdLimiter::default_limits(false, 16), (128, 64));
    assert_eq!(AimdLimiter::default_limits(false, 64), (256, 64));
}

#[test]
fn workload_class_path_classification() {
    use WorkloadClass::{Heavy, Metadata, Tile};
    // Named dataset routes take the op from the 3rd segment; coverage is heavy.
    for (path, want) in [
        ("/datasets/foo/statistics", Heavy),
        ("/datasets/foo/bbox/0,0,1,1/64x64.png", Heavy),
        ("/datasets/foo/preview.png", Heavy),
        ("/cog/coverage", Heavy),
        ("/datasets", Metadata),
        ("/datasets/foo", Metadata),
        ("/datasets/foo/info", Metadata),
        // Control plane / catalog / metadata
        ("/", Metadata),
        ("/healthz", Metadata),
        ("/metrics", Metadata),
        ("/openapi.json", Metadata),
        ("/colorMaps/viridis", Metadata),
        ("/tileMatrixSets/WebMercatorQuad", Metadata),
        ("/algorithms/hillshade", Metadata),
        ("/cog/info", Metadata),
        ("/cog/bounds", Metadata),
        ("/cog/tilejson.json", Metadata),
        ("/cog/WebMercatorQuad/map.html", Metadata),
        ("/cog/WebMercatorQuad/WMTSCapabilities.xml", Metadata),
        ("/stac/assets", Metadata),
        ("/stac/renders/rgb", Metadata),
        ("/zarr/dataset/coordinates/time", Metadata),
        ("/pmtiles/info", Metadata),
        ("/mosaicjson/", Metadata),
        ("/mosaic/register", Metadata),
        ("/mosaic/mycat/info", Metadata),
        ("/mosaic/mycat/bbox/0,0,1,1/assets", Metadata),
        ("/searches/abc123/info", Metadata),
        ("/collections/c1/items/i1/info", Metadata),
        // Tile / point renders
        ("/cog/tiles/WebMercatorQuad/10/512/341.png", Tile),
        ("/cog/point/-122.4,37.8", Tile),
        ("/tiles/statistics/3/1/2.png", Tile),
        ("/zarr/tiles/WebMercatorQuad/5/10/12.png", Tile),
        ("/pmtiles/tiles/WebMercatorQuad/5/10/12.mvt", Tile),
        ("/stac/tiles/WebMercatorQuad/5/10/12.png", Tile),
        ("/mosaic/mycat/tiles/WebMercatorQuad/5/10/12.png", Tile),
        (
            "/collections/c1/items/i1/tiles/WebMercatorQuad/5/10/12.png",
            Tile,
        ),
        // Heavy analytics / extraction / arbitrary-size renders
        ("/cog/statistics", Heavy),
        ("/cog/preview.png", Heavy),
        ("/cog/preview/512x512.png", Heavy),
        ("/cog/wms", Heavy),
        ("/cog/map", Heavy),
        ("/stac/map", Heavy),
        ("/cog/bbox/-122,37,-121,38.png", Heavy),
        ("/cog/feature", Heavy),
        ("/cog/points", Heavy),
        ("/cog/profile", Heavy),
        ("/cog/contours", Heavy),
        ("/stac/asset_statistics", Heavy),
        ("/zarr/timeseries/-122,37", Heavy),
        ("/mosaic/mycat/statistics", Heavy),
        ("/mosaic/mycat/bbox/-122,37,-121,38.png", Heavy),
        ("/searches/abc123/statistics", Heavy),
        ("/collections/c1/items/i1/bbox/-122,37,-121,38.png", Heavy),
        // Custom dataset/search/mosaic named `list` or `register` running a heavy op (#3355).
        ("/datasets/list", Metadata),
        ("/datasets/list/statistics", Heavy),
        ("/datasets/register/bbox/0,0,1,1.png", Heavy),
        ("/searches/list/statistics", Heavy),
        ("/mosaic/register/statistics", Heavy),
    ] {
        assert_eq!(WorkloadClass::classify_path(path), want, "{path}");
    }
}

#[test]
fn hard_aggregate_ceiling_never_exceeded_across_classes() {
    let lim = AimdLimiter::new(true, 1, 1, 1, 150);
    let p = lim.try_acquire_class(WorkloadClass::Tile).unwrap();
    assert!(lim.try_acquire_class(WorkloadClass::Metadata).is_none());
    assert!(lim.try_acquire_class(WorkloadClass::Heavy).is_none());
    drop(p);
    assert!(lim.try_acquire_class(WorkloadClass::Metadata).is_some());
}

#[test]
fn heavy_saturation_never_sheds_tile_or_metadata() {
    let lim = AimdLimiter::new(true, 16, 4, 64, 100);
    let heavy_cap = lim.current_limit_for(WorkloadClass::Heavy);
    let held: Vec<_> = (0..heavy_cap)
        .map(|_| lim.try_acquire_class(WorkloadClass::Heavy).unwrap())
        .collect();
    // Heavy lane is saturated and sheds excess Heavy requests...
    assert!(lim.try_acquire_class(WorkloadClass::Heavy).is_none());
    // ...while Tile and Metadata lanes remain 100% available!
    assert!(lim.try_acquire_class(WorkloadClass::Tile).is_some());
    assert!(lim.try_acquire_class(WorkloadClass::Metadata).is_some());
    drop(held);
}

#[test]
fn pinned_small_cap_still_isolates_tiles_from_heavy_flood() {
    // With MIN == MAX == 8, Heavy is capped at 4 (50% of hard_max_limit), guaranteeing
    // 4 permits remain isolated for interactive Tiles and Metadata.
    let lim = AimdLimiter::new(true, 8, 8, 8, 150);
    assert_eq!(lim.current_limit_for(WorkloadClass::Heavy), 4);
    let held_heavy: Vec<_> = (0..4)
        .map(|_| lim.try_acquire_class(WorkloadClass::Heavy).unwrap())
        .collect();
    assert!(lim.try_acquire_class(WorkloadClass::Heavy).is_none());
    let held_tiles: Vec<_> = (0..4)
        .map(|_| lim.try_acquire_class(WorkloadClass::Tile).unwrap())
        .collect();
    assert!(lim.try_acquire_class(WorkloadClass::Tile).is_none());
    drop((held_heavy, held_tiles));
}

#[test]
fn heavy_class_rejection_never_transiently_sheds_concurrent_tile() {
    // Aggregate hard_max = 2, Heavy cap = 1 (#1625). Hold the single Heavy slot, hammer
    // rejected Heavy admissions from background threads, and verify a Tile request is
    // admitted 100% of the time without ever observing a transient aggregate bump.
    let lim = Arc::new(AimdLimiter::new(true, 2, 2, 2, 150));
    assert_eq!(lim.current_limit_for(WorkloadClass::Heavy), 1);
    let _held_heavy = lim
        .try_acquire_class(WorkloadClass::Heavy)
        .expect("first Heavy permit");

    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut flooders = Vec::new();
    for _ in 0..4 {
        let l = Arc::clone(&lim);
        let s = Arc::clone(&stop);
        flooders.push(std::thread::spawn(move || {
            while !s.load(Ordering::Relaxed) {
                assert!(l.try_acquire_class(WorkloadClass::Heavy).is_none());
            }
        }));
    }

    for _ in 0..5_000 {
        let mut tile_permit = lim
            .try_acquire_class(WorkloadClass::Tile)
            .expect("Tile must never be transiently 429'd by rejected Heavy requests");
        tile_permit.ignore_rtt();
    }

    stop.store(true, Ordering::Relaxed);
    for h in flooders {
        h.join().unwrap();
    }
    assert_eq!(lim.snapshot().in_flight, 1);
}

#[test]
fn aimd_permit_drop_saturates_upstream_wait_longer_than_rtt_1666() {
    let engine = Arc::new(crate::engine::TileEngine::with_store(Arc::new(
        cogzilla_tiler::CogStore::new(1024 * 1024),
    )));
    // The tracker ran before either permit existed, so its wait is longer than their RTT.
    let tracker = Arc::new(UpstreamWaitTracker::new());
    tracker.enter();
    std::thread::sleep(Duration::from_millis(1));
    tracker.exit();
    assert!(tracker.elapsed() > Duration::ZERO);

    // 1. A borrowed AimdPermit must not panic on drop.
    {
        let mut p = engine
            .aimd
            .try_acquire_class(WorkloadClass::Tile)
            .expect("acquire Tile permit");
        p.core.as_mut().unwrap().tracker = Some(Arc::clone(&tracker));
    }
    assert_eq!(engine.aimd.snapshot().in_flight, 0);

    // 2. An OwnedAimdPermit must not panic on drop.
    {
        let mut p = engine
            .aimd
            .try_acquire_class(WorkloadClass::Tile)
            .expect("re-acquire Tile permit");
        p.core.as_mut().unwrap().tracker = Some(Arc::clone(&tracker));
        let _owned = p.into_owned(Arc::clone(&engine));
    }
    assert_eq!(engine.aimd.snapshot().in_flight, 0);

    // 3. Immediate re-admission succeeds cleanly.
    let _re = engine
        .aimd
        .try_acquire_class(WorkloadClass::Tile)
        .expect("immediate re-admission after saturating drops");
}

#[test]
fn aimd_high_rps_isolated_p997_outlier_does_not_ratchet_limit() {
    // Saturated 20,000 RPS trace with 0.3% isolated slow samples must hold at max limit
    // (256) instead of ratcheting down on single-sample jitter.
    let jitter = ClassWindow::new(256, 32, 256, 150);
    for completion in 0..100_000u64 {
        let now_ms = completion / 20;
        let epoch = Instant::now() - Duration::from_millis(now_ms);
        while Slots::unpack(jitter.slots.load(Ordering::Relaxed)).running
            < jitter.limit.load(Ordering::Relaxed)
        {
            assert!(jitter.try_reserve(epoch));
            jitter.commit_admitted(epoch);
        }
        let is_slow = matches!(completion % 1000, 350 | 550 | 750);
        jitter.release(
            epoch,
            Duration::from_micros(if is_slow { 200_000 } else { 500 }),
            true,
        );
    }
    assert_eq!(
        jitter.limit.load(Ordering::Relaxed),
        256,
        "0.3% isolated tail jitter at 20k RPS must not shrink Tile limit"
    );

    // Reaching >= 5% slow completions in a 100-sample window MUST decrease limit.
    let lim = AimdLimiter::new(true, 128, 32, 256, 150);
    let held: Vec<_> = (0..24)
        .map(|_| lim.try_acquire_class(WorkloadClass::Tile).unwrap())
        .collect();
    let before = lim.current_limit_for(WorkloadClass::Tile);
    for i in 0..100 {
        let dur = if i % 20 == 0 {
            Duration::from_millis(200)
        } else {
            Duration::from_micros(500)
        };
        lim.tile.release(lim.epoch, dur, true);
        lim.tile.slots.fetch_add(ONE_RUNNING, Ordering::AcqRel);
    }
    assert!(
        lim.current_limit_for(WorkloadClass::Tile) < before,
        ">= 5% slow completions in 100-sample window must trigger multiplicative decrease"
    );
    drop(held);
}

#[test]
fn aimd_high_concurrency_sparse_slow_completions_still_back_off() {
    // 8 slow completions spaced 2 seconds apart while 24 requests remain in flight must NOT
    // treat the 2s gap as idle and must back off the limit.
    let sparse = ClassWindow::new(128, 32, 128, 150);
    for _ in 0..32 {
        let epoch = Instant::now();
        assert!(sparse.try_reserve(epoch));
        sparse.commit_admitted(epoch);
    }
    for completion in 1..=8u64 {
        let epoch = Instant::now() - Duration::from_secs(completion * 2);
        sparse.release(epoch, Duration::from_secs(2), true);
    }
    assert!(
        sparse.limit.load(Ordering::Relaxed) < 128,
        "sparse slow completions 2s apart with 24 requests still in flight must back off"
    );
}

#[test]
fn aimd_permit_linear_settlement_and_feedback_sequences() {
    // Exercise every ownership/feedback transition on AimdPermit -> OwnedAimdPermit:
    // 1) Borrowed drop with RTT feedback (1 sample)
    // 2) Borrowed drop with ignore_rtt (0 samples)
    // 3) Borrowed with overlapping upstream waits + transfer -> finish_stream (1 sample)
    // 4) Transfer -> drop before EOF with an outstanding wait + late exit (0 samples, no leak)
    // 5) freeze_local_work -> transfer -> finish_stream (compressed response: 1 sample of the
    //    frozen local work)
    // 6) freeze_local_work -> transfer -> drop (cancelled or 406 while compressing: 0 samples)
    let mut engine_val = crate::engine::TileEngine::new(16 * 1024 * 1024);
    engine_val.aimd = AimdLimiter::new(true, 16, 4, 32, 150);
    let engine = Arc::new(engine_val);
    let sample_count = || {
        let snap = engine.aimd.latency_snapshot_class(WorkloadClass::Tile).0;
        snap.bins.iter().sum::<u64>() + snap.overflow
    };
    let total_in_flight = || engine.aimd.total_in_flight.load(Ordering::Acquire);

    assert_eq!(sample_count(), 0);
    assert_eq!(total_in_flight(), 0);

    // 1. Borrowed drop -> records 1 RTT sample, releases 1 slot.
    {
        let _p = engine
            .aimd
            .try_acquire_class(WorkloadClass::Tile)
            .expect("admit 1");
        assert_eq!(engine.aimd.snapshot().in_flight, 1);
        assert_eq!(total_in_flight(), 1);
    }
    assert_eq!(engine.aimd.snapshot().in_flight, 0);
    assert_eq!(total_in_flight(), 0);
    assert_eq!(sample_count(), 1);

    // 2. Borrowed ignore_rtt -> records 0 samples, releases 1 slot.
    {
        let mut p = engine
            .aimd
            .try_acquire_class(WorkloadClass::Tile)
            .expect("admit 2");
        p.ignore_rtt();
    }
    assert_eq!(engine.aimd.snapshot().in_flight, 0);
    assert_eq!(total_in_flight(), 0);
    assert_eq!(sample_count(), 1);

    // 3. Overlapping upstream waits + transfer -> finish_stream -> records 1 sample, releases 1 slot.
    {
        let mut p = engine
            .aimd
            .try_acquire_class(WorkloadClass::Tile)
            .expect("admit 3");
        let tracker = p.track_upstream_waits();
        tracker.enter();
        tracker.enter();
        assert_eq!(engine.aimd.snapshot_class(WorkloadClass::Tile).waiting, 1);
        tracker.exit();
        assert_eq!(engine.aimd.snapshot_class(WorkloadClass::Tile).waiting, 1);
        tracker.exit();
        assert_eq!(engine.aimd.snapshot_class(WorkloadClass::Tile).waiting, 0);
        let owned = p.into_owned(Arc::clone(&engine));
        // Transfer must NOT release the slot prematurely.
        assert_eq!(engine.aimd.snapshot().in_flight, 1);
        assert_eq!(total_in_flight(), 1);
        assert_eq!(sample_count(), 1);
        owned.finish_stream();
    }
    assert_eq!(engine.aimd.snapshot().in_flight, 0);
    assert_eq!(total_in_flight(), 0);
    assert_eq!(engine.aimd.snapshot().waiting, 0);
    assert_eq!(sample_count(), 2);

    // 4. Transfer -> drop before EOF while an upstream wait is still open, followed by late exit.
    {
        let mut p = engine
            .aimd
            .try_acquire_class(WorkloadClass::Tile)
            .expect("admit 4");
        let tracker = p.track_upstream_waits();
        tracker.enter();
        assert_eq!(engine.aimd.snapshot_class(WorkloadClass::Tile).waiting, 1);
        let owned = p.into_owned(Arc::clone(&engine));
        assert_eq!(total_in_flight(), 1);
        drop(owned);
        assert_eq!(engine.aimd.snapshot().in_flight, 0);
        assert_eq!(total_in_flight(), 0);
        assert_eq!(engine.aimd.snapshot().waiting, 0);
        // Late exit after permit settlement must be a safe no-op.
        tracker.exit();
    }
    assert_eq!(engine.aimd.snapshot().in_flight, 0);
    assert_eq!(total_in_flight(), 0);
    assert_eq!(engine.aimd.snapshot().waiting, 0);
    assert_eq!(sample_count(), 2);

    // 5. freeze_local_work -> transfer -> finish_stream (compressed response) -> 1 sample of the
    // local work before compression; upstream waits before it stay excluded.
    // 6. The same permit dropped unfinished (cancelled or 406 while compressing) -> 0 samples.
    for finished in [true, false] {
        let sum_us = || {
            engine
                .aimd
                .latency_snapshot_class(WorkloadClass::Tile)
                .0
                .sum
        };
        let (samples, sum_before) = (sample_count(), sum_us());
        let mut p = engine
            .aimd
            .try_acquire_class(WorkloadClass::Tile)
            .expect("admit 5 and 6");
        let tracker = p.track_upstream_waits();
        tracker.enter();
        std::thread::sleep(Duration::from_millis(20));
        tracker.exit();
        p.freeze_local_work();
        let core = p.core.as_ref().unwrap();
        let frozen = core.frozen.unwrap();
        assert!(frozen + tracker.elapsed() <= core.started.elapsed());
        let owned = p.into_owned(Arc::clone(&engine));
        // The slot stays held while the body is compressed.
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(total_in_flight(), 1);
        assert_eq!(sample_count(), samples);
        let expected_us = if finished {
            owned.finish_stream();
            frozen.as_micros() as u64
        } else {
            drop(owned);
            0
        };
        assert_eq!(engine.aimd.snapshot().in_flight, 0);
        assert_eq!(total_in_flight(), 0);
        assert_eq!(engine.aimd.snapshot().waiting, 0);
        assert_eq!(sample_count() - samples, u64::from(finished));
        assert_eq!(sum_us() - sum_before, expected_us);
    }
    assert_eq!(engine.aimd.snapshot_class(WorkloadClass::Tile).admitted, 6);
}

#[test]
fn freezing_local_work_closes_an_open_upstream_wait_3479() {
    let lim = AimdLimiter::new(true, 16, 4, 32, 150);
    let counts = || {
        let snap = lim.snapshot_class(WorkloadClass::Tile);
        (snap.in_flight, snap.waiting)
    };
    let mut permit = lim.try_acquire_class(WorkloadClass::Tile).unwrap();
    let tracker = permit.track_upstream_waits();
    // A fetch task the request left behind still has its wait open.
    tracker.enter();
    let waiting_since = Instant::now();
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(counts(), (1, 1));
    let waited = waiting_since.elapsed();

    permit.freeze_local_work();
    assert_eq!(counts(), (1, 0), "compressing is running, not waiting");
    let core = permit.core.as_ref().unwrap();
    let frozen = core.frozen.unwrap();
    assert!(frozen + waited <= core.started.elapsed());

    // Neither the task's later waits nor the time spent compressing change anything.
    tracker.exit();
    tracker.enter();
    assert_eq!(counts(), (1, 0));
    std::thread::sleep(Duration::from_millis(5));
    drop(permit);
    tracker.exit();
    assert_eq!(counts(), (0, 0));
    let hist = lim.latency_snapshot_class(WorkloadClass::Tile).0;
    assert_eq!(hist.bins.iter().sum::<u64>() + hist.overflow, 1);
    assert_eq!(hist.sum, frozen.as_micros() as u64);
}

#[test]
fn aimd_transitions_from_gpu_profile_to_cpu_defaults_on_failed_init_3356() {
    assert_eq!(AimdLimiter::default_limits(true, 4), (256, 32));
    assert_eq!(AimdLimiter::default_limits(false, 4), (32, 16));
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let (gpu_init, _) = AimdLimiter::default_limits(true, cores);
    let (cpu_init, cpu_min) = AimdLimiter::default_limits(false, cores);
    let lim = AimdLimiter::from_env(true);
    assert_eq!(lim.current_limit_for(WorkloadClass::Tile), gpu_init);

    lim.transition_to_cpu_defaults();
    assert_eq!(lim.current_limit_for(WorkloadClass::Tile), cpu_init);
    assert_eq!(lim.current_limit_for(WorkloadClass::Metadata), cpu_init);
    assert_eq!(
        lim.current_limit_for(WorkloadClass::Heavy),
        (cpu_init / 2).max((cpu_min / 2).max(1))
    );
}
