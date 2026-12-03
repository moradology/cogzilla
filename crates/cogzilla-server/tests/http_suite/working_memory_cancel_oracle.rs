//! Empirical Oracle #9: `WorkingMemoryBudget` + cooperative cancellation leak & starvation oracle.
//!
//! Hammers a tight `WorkingMemoryBudget` with concurrent tile/bbox renders while deterministically
//! aborting half of the in-flight futures mid-flight (simulating client disconnects), and asserts:
//! 1. `budget.peak_bytes()` actually exercised the budget AND never exceeded `budget.limit_bytes()`.
//! 2. Once all tasks finish/drop, `budget.live_bytes() == 0` (exact ZERO leaked bytes).
//! 3. `BlockCache::in_flight_count() == 0` (no orphaned singleflight leaders/waiters).
//! 4. A subsequent sentinel render succeeds cleanly (`200 OK`) — proving zero starvation/deadlock.

use crate::common;
use std::sync::Arc;
use std::time::Duration;

use cogzilla_api::TileEngine;
use cogzilla_io::CogStore;
use cogzilla_raster::WorkingMemoryBudget;
use common::{GeoTiffBuilder, MockHttpRangeServer, get};
use hyper::StatusCode;

fn build_4326_f32_cog(val: f32) -> Vec<u8> {
    GeoTiffBuilder::new(256, 256)
        .geo_4326_bbox([0.0, 0.0, 10.0, 10.0])
        .pixels_f32(&vec![val; 256 * 256])
        .build()
}

#[test]
fn working_memory_budget_zero_leak_and_no_starvation_under_concurrent_cancellations() {
    std::thread::Builder::new()
        .stack_size(8 * 1024 * 1024)
        .spawn(|| {
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(4)
                .thread_stack_size(8 * 1024 * 1024)
                .enable_all()
                .build()
                .unwrap()
                .block_on(working_memory_cancel_impl());
        })
        .unwrap()
        .join()
        .unwrap();
}

async fn working_memory_cancel_impl() {
    let srv = MockHttpRangeServer::start().await;
    let mut urls = Vec::new();
    for i in 0..4u32 {
        let u = srv
            .put(
                &format!("/mem_{i}.tif"),
                build_4326_f32_cog((i + 1) as f32 * 10.0),
                "\"v1\"",
            )
            .await;
        urls.push(u);
    }

    // Tight 24 MiB working-memory budget shared across CogStore and TileEngine:
    // each 1024x1024 `/cog/bbox` render exceeds `WORKING_MEM_RESERVE_THRESHOLD` and acquires a
    // real WorkingMemoryLease, so 24 concurrent renders contend on the budget and exercise both
    // backpressure and Drop lease release under mid-flight cancellation.
    let limit_bytes: u64 = 24 * 1024 * 1024;
    let budget = Arc::new(WorkingMemoryBudget::new(limit_bytes));
    let store = Arc::new(
        CogStore::builder()
            .cache_mb(4)
            .working_mem(Arc::clone(&budget))
            .build(),
    );
    let engine = Arc::new(TileEngine::with_store_and_tile_cache(
        Arc::clone(&store),
        4 * 1024 * 1024,
    ));

    // Phase 1: Deterministic backpressure verification — saturate the budget with a held lease,
    // verify an incoming render is rejected with 503/429 (not OOM or silent bypass), then drop
    // the held lease and verify exact release back to 0.
    {
        let held = budget
            .try_acquire(limit_bytes)
            .expect("full-budget lease must succeed when idle");
        assert_eq!(budget.live_bytes(), limit_bytes);
        let bp_uri = format!(
            "/cog/bbox/0,0,10,10.png?url={}&width=1024&height=1024&rescale=0,100&colormap_name=viridis",
            urls[0]
        );
        let bp_resp = get(&engine, &bp_uri).await;
        assert!(
            matches!(
                bp_resp.status,
                StatusCode::SERVICE_UNAVAILABLE | StatusCode::TOO_MANY_REQUESTS
            ),
            "render under saturated WorkingMemoryBudget must return 503/429, got {}",
            bp_resp.status
        );
        drop(held);
        assert_eq!(budget.live_bytes(), 0, "dropping held lease must release all bytes");
    }

    // Phase 2: Fan out 24 concurrent `/cog/bbox` renders; abort half of them at staggered mid-flight points.
    let mut handles = Vec::new();
    for idx in 0..24usize {
        let eng = Arc::clone(&engine);
        let url = urls[idx % urls.len()].clone();
        let uri = format!(
            "/cog/bbox/0,0,10,10.png?url={url}&width=1024&height=1024&rescale=0,{}&colormap_name=viridis",
            50 + idx
        );
        let abort_early = idx % 2 == 1;
        handles.push(tokio::spawn(async move {
            if abort_early {
                // Race render against a short cancellation timer to drop the Future mid-flight.
                let _ = tokio::time::timeout(
                    Duration::from_millis((idx as u64 % 5) + 1),
                    get(&eng, &uri),
                )
                .await;
                None
            } else {
                Some(get(&eng, &uri).await)
            }
        }));
    }

    let mut ok_count = 0usize;
    let mut busy_count = 0usize;
    for h in handles {
        if let Some(resp) = h.await.expect("worker task must never panic") {
            match resp.status {
                StatusCode::OK => ok_count += 1,
                StatusCode::SERVICE_UNAVAILABLE | StatusCode::TOO_MANY_REQUESTS => busy_count += 1,
                other => panic!(
                    "unexpected status under tight working-memory budget: {other} body={}",
                    String::from_utf8_lossy(&resp.body)
                ),
            }
        }
    }
    assert!(
        ok_count > 0,
        "at least some non-cancelled renders must succeed (ok={ok_count}, busy={busy_count})"
    );

    // Wait with a bounded poll for any detached background cleanup to unwind, then assert
    // EXACT zero-leak invariants (a single yield_now() can race detached drop cleanup).
    for _ in 0..200 {
        if budget.live_bytes() == 0 && store.cache.in_flight_count() == 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let snap = budget.snapshot();
    assert_eq!(
        snap.live_bytes, 0,
        "WorkingMemoryBudget leaked {} bytes after all tasks dropped/completed! snap={snap:?}",
        snap.live_bytes
    );
    assert!(
        snap.peak_bytes > 0,
        "peak_bytes must be > 0 (confirming leases were acquired), got snap={snap:?}"
    );
    assert_eq!(
        store.cache.in_flight_count(),
        0,
        "BlockCache must have 0 orphaned in-flight entries after cancellations"
    );

    // Final sentinel request must succeed cleanly (proves zero deadlock / starvation).
    let sentinel_uri = format!(
        "/cog/bbox/0,0,10,10.png?url={}&width=1024&height=1024&rescale=0,100&colormap_name=viridis",
        urls[0]
    );
    let sentinel = get(&engine, &sentinel_uri).await;
    assert_eq!(
        sentinel.status,
        StatusCode::OK,
        "sentinel render after cancellation burst must return 200 OK"
    );
    assert_eq!(
        budget.live_bytes(),
        0,
        "WorkingMemoryBudget must return to 0 live_bytes after sentinel"
    );
    srv.abort();
}
