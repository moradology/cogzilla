use super::*;

#[tokio::test]
async fn overlapping_waits_count_union_not_sum() {
    let tracker = Arc::new(UpstreamWaitTracker::new());
    scope_upstream_wait(Arc::clone(&tracker), async {
        let f1 = async {
            let _g = track_upstream_wait();
            tokio::time::sleep(Duration::from_millis(60)).await;
        };
        let f2 = async {
            let _g = track_upstream_wait();
            tokio::time::sleep(Duration::from_millis(60)).await;
        };
        let f3 = async {
            let _g = track_upstream_wait();
            tokio::time::sleep(Duration::from_millis(60)).await;
        };
        tokio::join!(f1, f2, f3);
    })
    .await;
    let waited = tracker.elapsed();
    assert!(
        waited >= Duration::from_millis(45) && waited < Duration::from_millis(130),
        "expected union ~60ms (not 180ms), got {waited:?}"
    );
}

#[tokio::test]
async fn sequential_waits_accumulate_and_exclude_non_wait_gaps() {
    let tracker = Arc::new(UpstreamWaitTracker::new());
    scope_upstream_wait(Arc::clone(&tracker), async {
        {
            let _g = track_upstream_wait();
            tokio::time::sleep(Duration::from_millis(30)).await;
        }
        // Local work gap (not tracked)
        tokio::time::sleep(Duration::from_millis(40)).await;
        {
            let _g = track_upstream_wait();
            tokio::time::sleep(Duration::from_millis(30)).await;
        }
    })
    .await;
    let waited = tracker.elapsed();
    assert!(
        waited >= Duration::from_millis(45) && waited < Duration::from_millis(95),
        "expected ~60ms (excluding 40ms gap), got {waited:?}"
    );
}

#[test]
fn guard_outside_scope_is_inert() {
    let _g = track_upstream_wait();
    assert!(current_upstream_wait_tracker().is_none());
}

#[test]
fn unbalanced_exit_saturates_and_nested_enter_exit_tracks_correctly() {
    let tracker = UpstreamWaitTracker::new();
    assert_eq!(tracker.elapsed(), Duration::ZERO);

    // Exiting without entering must saturate cleanly without panicking.
    tracker.exit();
    tracker.exit();
    assert_eq!(tracker.elapsed(), Duration::ZERO);

    // Nested enter/exit keeps interval open until depth returns to 0.
    tracker.enter();
    tracker.enter();
    let live = tracker.elapsed();
    tracker.exit();
    let still_open = tracker.elapsed();
    assert!(still_open >= live);
    tracker.exit();
    let closed = tracker.elapsed();
    assert!(closed >= still_open);
    // After closing, repeated elapsed() calls stay constant.
    assert_eq!(tracker.elapsed(), closed);
}

#[tokio::test]
async fn maybe_scope_and_nested_scopes_isolate_trackers() {
    let none_res = maybe_scope_upstream_wait(None, async {
        assert!(current_upstream_wait_tracker().is_none());
        let _g = track_upstream_wait();
        42
    })
    .await;
    assert_eq!(none_res, 42);

    let outer = Arc::new(UpstreamWaitTracker::new());
    let inner = Arc::new(UpstreamWaitTracker::new());
    maybe_scope_upstream_wait(Some(Arc::clone(&outer)), async {
        assert!(Arc::ptr_eq(
            &current_upstream_wait_tracker().unwrap(),
            &outer
        ));
        scope_upstream_wait(Arc::clone(&inner), async {
            assert!(Arc::ptr_eq(
                &current_upstream_wait_tracker().unwrap(),
                &inner
            ));
            let _g = track_upstream_wait();
        })
        .await;
        // Outer tracker is restored after inner scope exits.
        assert!(Arc::ptr_eq(
            &current_upstream_wait_tracker().unwrap(),
            &outer
        ));
    })
    .await;
    assert_eq!(outer.elapsed(), Duration::ZERO);
}
