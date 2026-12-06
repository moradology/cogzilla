use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

#[tokio::test]
async fn cancelled_leader_releases_waiting_sampler() {
    use futures_util::FutureExt;

    let cache = AutoRescaleCache::new();
    let release = tokio::sync::Notify::new();
    let leader = cache.get_or_sample("shared".into(), || async {
        release.notified().await;
        Err(TilerError::Work(cogzilla_raster::WorkError::Cancelled))
    });
    let follower = cache.get_or_sample("shared".into(), || async { Ok(vec![42.0]) });
    tokio::pin!(leader, follower);
    assert!(leader.as_mut().now_or_never().is_none());
    assert!(follower.as_mut().now_or_never().is_none());

    release.notify_one();
    assert!(matches!(leader.await, Err(TilerError::Work(cogzilla_raster::WorkError::Cancelled))));
    assert_eq!(follower.await.unwrap().as_slice(), &[42.0]);
}

#[tokio::test]
async fn singleflight_waiters_preserve_leader_error_class_not_bad_gateway() {
    let cache = Arc::new(AutoRescaleCache::new());
    let calls = Arc::new(AtomicUsize::new(0));
    let mut handles = Vec::new();
    for _ in 0..8 {
        let c = Arc::clone(&cache);
        let n = Arc::clone(&calls);
        handles.push(tokio::spawn(async move {
            c.get_or_sample("bad_band_key".into(), || async move {
                n.fetch_add(1, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(25)).await;
                Err(TilerError::BadRequest("band index out of range".into()))
            })
            .await
        }));
    }

    for h in handles {
        let err = h.await.unwrap().expect_err("expected BadRequest error");
        match err {
            TilerError::Shared(inner) => match inner.as_ref() {
                TilerError::BadRequest(msg) => assert_eq!(msg, "band index out of range"),
                other => panic!("expected BadRequest inside Shared, got {other:?}"),
            },
            other => panic!("expected Shared(BadRequest), got {other:?}"),
        }
    }
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn clear_during_inflight_sample_does_not_poison_cache() {
    let cache = Arc::new(AutoRescaleCache::new());
    let started = Arc::new(tokio::sync::Notify::new());
    let proceed = Arc::new(tokio::sync::Notify::new());

    let c1 = Arc::clone(&cache);
    let s1 = Arc::clone(&started);
    let p1 = Arc::clone(&proceed);
    let h1 = tokio::spawn(async move {
        c1.get_or_sample("epoch_key".into(), || async move {
            s1.notify_one();
            p1.notified().await;
            Ok(vec![1.0, 2.0, 3.0])
        })
        .await
        .unwrap()
    });

    started.notified().await;
    cache.clear();
    proceed.notify_one();

    let v1 = h1.await.unwrap();
    assert_eq!(v1.as_slice(), &[1.0, 2.0, 3.0]);

    // Subsequent call must NOT observe the pre-clear stale sketch.
    let v2 = cache
        .get_or_sample("epoch_key".into(), || async move {
            Ok(vec![10.0, 20.0, 30.0])
        })
        .await
        .unwrap();
    assert_eq!(v2.as_slice(), &[10.0, 20.0, 30.0]);
}

#[tokio::test]
async fn pre_clear_v1_cannot_overwrite_post_clear_v2_1663() {
    let cache = Arc::new(AutoRescaleCache::new());
    let started_v1 = Arc::new(tokio::sync::Notify::new());
    let release_v1 = Arc::new(tokio::sync::Notify::new());

    let c1 = Arc::clone(&cache);
    let s1 = Arc::clone(&started_v1);
    let r1 = Arc::clone(&release_v1);
    let h1 = tokio::spawn(async move {
        c1.get_or_sample("race_key".into(), || async move {
            s1.notify_one();
            r1.notified().await;
            Ok(vec![1.0, 2.0])
        })
        .await
        .unwrap()
    });

    started_v1.notified().await;
    // Clear, admit and publish v2 BEFORE releasing v1.
    cache.clear();
    let v2 = cache
        .get_or_sample("race_key".into(), || async move { Ok(vec![20.0, 30.0]) })
        .await
        .unwrap();
    assert_eq!(v2.as_slice(), &[20.0, 30.0]);

    // Release v1 last: v1 returns its own result, but must NOT overwrite v2.
    release_v1.notify_one();
    assert_eq!(h1.await.unwrap().as_slice(), &[1.0, 2.0]);
    assert_eq!(
        cache.get_cached("race_key").unwrap().as_slice(),
        &[20.0, 30.0]
    );
}

#[tokio::test]
async fn evict_sources_during_inflight_sample_does_not_reinsert_orphan() {
    let cache = Arc::new(AutoRescaleCache::new());
    let started = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());

    let c1 = Arc::clone(&cache);
    let s1 = Arc::clone(&started);
    let r1 = Arc::clone(&release);
    let h1 = tokio::spawn(async move {
        c1.get_or_sample_from("src_42_key".into(), &[42], || async move {
            s1.notify_one();
            r1.notified().await;
            Ok(vec![1.0, 2.0, 3.0])
        })
        .await
        .unwrap()
    });

    started.notified().await;
    cache.evict_sources(&[42]);
    release.notify_one();

    let v1 = h1.await.unwrap();
    assert_eq!(v1.as_slice(), &[1.0, 2.0, 3.0]);
    assert!(
        cache.get_cached("src_42_key").is_none(),
        "in-flight sample for evicted source must not be published into the cache"
    );
    assert!(cache.is_empty());

    let v2 = cache
        .get_or_sample_from("src_43_key".into(), &[43], || async move {
            Ok(vec![10.0, 20.0])
        })
        .await
        .unwrap();
    assert_eq!(v2.as_slice(), &[10.0, 20.0]);
    assert_eq!(cache.len(), 1);
}

#[test]
fn byte_budget_evicts_cold_sketches_and_preserves_hot_sketches() {
    let cache = AutoRescaleCache::with_capacity(4);
    for name in ["s_a", "s_b", "s_c", "s_d"] {
        let stamp = cache
            .insert_checked_locked(name.into(), Arc::new(vec![1.0, 2.0]), &[])
            .unwrap();
        cache.evict_if_over_budget(stamp);
    }
    assert_eq!(cache.len(), 4);

    // Touch s_a so s_b becomes the coldest sketch.
    assert!(cache.get_cached("s_a").is_some());

    // Inserting s_e past capacity evicts cold s_b while preserving hot s_a and new s_e.
    let stamp = cache
        .insert_checked_locked("s_e".into(), Arc::new(vec![3.0, 4.0]), &[])
        .unwrap();
    cache.evict_if_over_budget(stamp);
    assert!(cache.len() <= 4);
    assert!(cache.get_cached("s_b").is_none());
    assert!(cache.get_cached("s_a").is_some());
    assert!(cache.get_cached("s_e").is_some());
}

#[cfg(all(feature = "zarr", feature = "server-compat"))]
#[test]
fn tiler_err_to_zarr_preserves_work_error() {
    use cogzilla_raster::work::WorkError;
    use cogzilla_zarr::ZarrError;

    let cancelled = tiler_err_to_zarr(&TilerError::Work(WorkError::Cancelled));
    assert!(
        matches!(cancelled, ZarrError::Work(WorkError::Cancelled)),
        "expected ZarrError::Work(Cancelled), got {cancelled:?}"
    );

    let shared = tiler_err_to_zarr(&TilerError::Shared(Arc::new(TilerError::Work(
        WorkError::Cancelled,
    ))));
    assert!(
        matches!(shared, ZarrError::Work(WorkError::Cancelled)),
        "expected shared ZarrError::Work(Cancelled), got {shared:?}"
    );
}
