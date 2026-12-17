use super::*;

#[tokio::test]
async fn backs_off_on_throttle_and_recovers_additively() {
    let lim = AimdLimiter::new(4, 20);
    assert_eq!(lim.current_limit(), 20);

    // Throttle cuts 20 -> 14 -> 9 -> 6 -> 4 (floor)
    lim.acquire().await.on_throttle();
    assert_eq!(lim.current_limit(), 14);
    lim.acquire().await.on_throttle();
    assert_eq!(lim.current_limit(), 9);
    for _ in 0..10 {
        lim.acquire().await.on_throttle();
    }
    assert_eq!(lim.current_limit(), 4);
    assert_eq!(lim.in_flight(), 0);

    // 4 clean successes bump limit by +1 (4 -> 5)
    for _ in 0..4 {
        lim.acquire().await.on_success();
    }
    assert_eq!(lim.current_limit(), 5);

    // Many clean successes recover back to max_limit (20), never above
    for _ in 0..200 {
        lim.acquire().await.on_success();
    }
    assert_eq!(lim.current_limit(), 20);
    assert_eq!(lim.in_flight(), 0);
}

#[tokio::test]
async fn dropped_permit_never_leaks_and_wakes_waiter() {
    let lim = Arc::new(AimdLimiter::new(1, 1));
    let p = lim.acquire().await;
    assert_eq!(lim.in_flight(), 1);

    let lim2 = lim.clone();
    let waiter = tokio::spawn(async move {
        let p2 = lim2.acquire().await;
        p2.on_success();
    });
    tokio::task::yield_now().await;
    drop(p);
    tokio::time::timeout(Duration::from_secs(1), waiter)
        .await
        .expect("waiter deadlocked after permit drop")
        .unwrap();
    assert_eq!(lim.in_flight(), 0);
}

#[tokio::test]
async fn acquire_timeout_returns_upstream_timeout_and_prunes_waiters() {
    let lim = Arc::new(AimdLimiter::new(1, 1));
    let _held = lim.acquire().await;
    assert_eq!(lim.in_flight(), 1);

    for _ in 0..5 {
        let err = lim
            .acquire_timeout(Duration::from_millis(25))
            .await
            .expect_err("saturated limiter must time out");
        assert!(
            matches!(err, IoError::UpstreamTimeout(_)),
            "expected UpstreamTimeout, got {err:?}"
        );
    }
    assert_eq!(lim.waiter_count(), 0, "timed-out waiters must be pruned");
    assert_eq!(lim.in_flight(), 1);

    drop(_held);
    assert_eq!(lim.in_flight(), 0);
    let p = lim
        .acquire_timeout(Duration::from_millis(50))
        .await
        .expect("permit should succeed after holder drops");
    p.on_success();
    assert_eq!(lim.in_flight(), 0);
}

#[tokio::test]
async fn origin_pool_isolates_origins_and_evicts_lru_idle() {
    let pool = OriginLimiterPool::with_capacity(2, 16, 3);
    let a = pool.for_origin("http://origin-a:8080");
    let b = pool.for_origin("http://origin-b:8080");

    // Throttle origin A all the way down to floor; origin B stays at full 16.
    for _ in 0..10 {
        a.acquire().await.on_throttle();
    }
    assert_eq!(a.current_limit(), 2);
    assert_eq!(b.current_limit(), 16);
    assert_eq!(pool.throttle_events(), 10);

    // Hold a permit on origin A so it is active, touch B, insert C, then insert D:
    // B is older than C and idle, while A is active, so B should be evicted first.
    let _held_a = a.acquire().await;
    let _c = pool.for_origin("http://origin-c:8080");
    assert_eq!(pool.origin_count(), 3);

    let _d = pool.for_origin("http://origin-d:8080");
    assert_eq!(pool.origin_count(), 3);
    assert!(
        pool.get_origin("http://origin-a:8080").is_some(),
        "active origin must not be evicted"
    );
    assert!(
        pool.get_origin("http://origin-b:8080").is_none(),
        "LRU idle origin must be evicted"
    );

    // Drop A's permit, touch C and D, then insert E -> A is evicted and its 10 throttles
    // remain preserved in pool.throttle_events().
    drop(_held_a);
    let _ = pool.for_origin("http://origin-c:8080");
    let _ = pool.for_origin("http://origin-d:8080");
    let _ = pool.for_origin("http://origin-e:8080");
    assert_eq!(pool.origin_count(), 3);
    assert!(pool.get_origin("http://origin-a:8080").is_none());
    assert_eq!(
        pool.throttle_events(),
        10,
        "evicted throttle count must stay monotonic"
    );
}

#[test]
fn origin_key_partitions_http_s3_gcs_azure() {
    assert_eq!(
        upstream_origin_key("http://Example.COM:80/path/a.tif", None, None, None),
        "http://example.com"
    );
    assert_eq!(
        upstream_origin_key(
            "/vsicurl/https://cdn.example.org:443/x.tif?sig=1",
            None,
            None,
            None
        ),
        "https://cdn.example.org"
    );
    assert_eq!(
        upstream_origin_key("http://127.0.0.1:9001/a.tif", None, None, None),
        "http://127.0.0.1:9001"
    );
    assert_ne!(
        upstream_origin_key("http://127.0.0.1:9001/a.tif", None, None, None),
        upstream_origin_key("http://127.0.0.1:9002/a.tif", None, None, None)
    );
    assert_eq!(
        upstream_origin_key("s3://bucket-a/dir/file.tif", None, None, None),
        "s3:aws:bucket-a"
    );
    assert_eq!(
        upstream_origin_key(
            "s3://bucket-a/dir/file.tif",
            Some("http://127.0.0.1:9000/"),
            None,
            None,
        ),
        "s3:http://127.0.0.1:9000:bucket-a"
    );
    assert_eq!(
        upstream_origin_key(
            "gs://my-gcs-bkt/a.tif",
            None,
            Some("https://storage.googleapis.com"),
            None
        ),
        "gs:https://storage.googleapis.com:my-gcs-bkt"
    );
    assert_eq!(
        upstream_origin_key(
            "az://acct/container/scene.tif",
            None,
            None,
            Some("http://127.0.0.1:10000"),
        ),
        "az:http://127.0.0.1:10000:acct/container"
    );
}

#[test]
fn origin_limiter_pool_preserves_retained_idle_origin_and_reclaims_after_drop_1631() {
    let pool = OriginLimiterPool::with_capacity(2, 16, 1);
    let lim_a1 = pool.for_origin("https://origin-a.example");
    // Even after origin-b evicts origin-a from the active LRU (capacity 1), `lim_a1` is
    // still held by a live caller/CogSource -> requesting origin-a again returns the exact
    // same Arc<AimdLimiter> instance (`Arc::ptr_eq`).
    let lim_b = pool.for_origin("https://origin-b.example");
    let lim_a2 = pool.for_origin("https://origin-a.example");
    assert!(
        Arc::ptr_eq(&lim_a1, &lim_a2),
        "retained idle origin must not split across two limiters"
    );
    // Dropping all external refs to origin A allows reclamation on the next new origin.
    drop(lim_a1);
    drop(lim_a2);
    drop(lim_b);
    let _lim_c = pool.for_origin("https://origin-c.example");
    assert!(
        pool.get_origin("https://origin-a.example").is_none(),
        "unreferenced idle origin must be reclaimed once callers drop it"
    );
}

#[tokio::test]
async fn permit_wait_metrics_track_handoff_abandonment_timeouts_and_evicted_limiters() {
    let pool1 = OriginLimiterPool::with_capacity(1, 1, 1);
    let pool2 = OriginLimiterPool::with_capacity(1, 1, 1);
    let lim = pool1.for_origin("https://origin-a.example");

    // Immediate fast-path acquisition must not record a slow-path wait.
    let p1 = lim.acquire().await;
    assert_eq!(pool1.permit_wait_snapshot().wait[0].total_count(), 0);
    assert_eq!(pool1.permit_wait_snapshot().waiters, 0);

    // 1. Slow-path handoff (Acquired).
    let lim_wait = Arc::clone(&lim);
    let h = tokio::spawn(async move {
        let p2 = lim_wait.acquire().await;
        p2.on_success();
    });
    while pool1.permit_wait_snapshot().waiters == 0 {
        tokio::task::yield_now().await;
    }
    assert_eq!(pool1.permit_wait_snapshot().waiters, 1);
    p1.on_success();
    h.await.unwrap();
    let s = pool1.permit_wait_snapshot();
    assert_eq!(s.waiters, 0);
    assert_eq!(
        s.wait[UpstreamPermitWaitOutcome::Acquired.index()].total_count(),
        1
    );
    assert_eq!(
        s.wait[UpstreamPermitWaitOutcome::Abandoned.index()].total_count(),
        0
    );

    // 2. Cancellation before handoff & after handoff (Abandoned) + Wait/NoWait/DeadlineBeforeWait timeouts.
    let p_hold = lim.acquire().await;
    // NoWait timeout
    assert!(lim.acquire_timeout(Duration::ZERO).await.is_err());
    // DeadlineBeforeWait timeout
    assert!(
        lim.acquire_until(tokio::time::Instant::now() - Duration::from_millis(1))
            .await
            .is_err()
    );
    // Wait timeout (also records 1 abandoned slow-path wait)
    assert!(
        lim.acquire_timeout(Duration::from_millis(10))
            .await
            .is_err()
    );

    // Cancel after handoff: poll future once to enqueue, release holder (hands off permit), then drop future without polling.
    let mut fut = Box::pin(lim.acquire());
    let waker = futures_util::task::noop_waker();
    let mut cx = std::task::Context::from_waker(&waker);
    assert!(fut.as_mut().poll(&mut cx).is_pending());
    assert_eq!(pool1.permit_wait_snapshot().waiters, 1);
    p_hold.on_success();
    drop(fut);
    assert_eq!(
        lim.in_flight(),
        0,
        "dropped handed-off permit must be released"
    );

    // Evict origin-a from pool1 LRU while `lim` is still live, then observe late in-flight,
    // timeout, and throttle after eviction — and verify throttle retention after dropping `lim`.
    let _lim_b = pool1.for_origin("https://origin-b.example");
    let p_late = lim.acquire().await;
    assert_eq!(
        pool1.in_flight(),
        1,
        "evicted-but-retained limiter must still contribute to pool in_flight gauge"
    );
    assert!(lim.acquire_timeout(Duration::ZERO).await.is_err());
    p_late.on_throttle();
    drop(lim);
    assert_eq!(pool1.in_flight(), 0);
    assert_eq!(
        pool1.throttle_events(),
        1,
        "throttle on evicted-then-dropped limiter must be permanently retained by pool"
    );

    let s = pool1.permit_wait_snapshot();
    assert_eq!(s.waiters, 0);
    assert_eq!(
        s.wait[UpstreamPermitWaitOutcome::Acquired.index()].total_count(),
        1
    );
    assert_eq!(
        s.wait[UpstreamPermitWaitOutcome::Abandoned.index()].total_count(),
        2
    );
    assert_eq!(s.timeouts[UpstreamPermitTimeoutPhase::Wait.index()], 1);
    assert_eq!(s.timeouts[UpstreamPermitTimeoutPhase::NoWait.index()], 2);
    assert_eq!(
        s.timeouts[UpstreamPermitTimeoutPhase::DeadlineBeforeWait.index()],
        1
    );
    // Pool isolation: pool2 remains untouched.
    assert_eq!(pool2.permit_wait_snapshot().wait[0].total_count(), 0);
    assert_eq!(pool2.permit_wait_snapshot().timeouts, [0, 0, 0]);
}
