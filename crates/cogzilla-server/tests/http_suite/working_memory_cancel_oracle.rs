//! Empirical Oracle #9: `WorkingMemoryBudget` + cooperative cancellation leak & starvation oracle.
//!
//! 1. **Deterministic mid-lease cancellation witness**: Serves a 1 MiB 16-block tiled COG behind a
//!    channel barrier, warms the header, then starts a `1024x1024` `/cog/bbox` render (which
//!    acquires its `WorkingMemoryLease` *before* bulk block I/O). While paused at the data-block
//!    barrier, asserts `budget.live_bytes() > 0` (proving the lease is actively held!), cancels
//!    and joins the task, and asserts `budget.live_bytes() == 0` (exact Drop release).
//! 2. **Concurrent contention + abort burst**: Fans out 24 concurrent `1024x1024` `/cog/bbox`
//!    renders against a tight 24 MiB budget while aborting half mid-flight, asserting
//!    `0 < peak_bytes <= limit_bytes`, `live_bytes == 0`, `BlockCache::in_flight_count() == 0`,
//!    and a clean `200 OK` sentinel render against one of the **cancelled** URLs!

use crate::common;
use std::sync::Arc;
use std::time::Duration;

use cogzilla_api::TileEngine;
use cogzilla_io::CogStore;
use cogzilla_raster::WorkingMemoryBudget;
use common::{GeoTiffBuilder, MockHttpRangeServer, get};
use hyper::StatusCode;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::{Mutex, Notify};

fn build_4326_f32_cog(val: f32) -> Vec<u8> {
    GeoTiffBuilder::new(256, 256)
        .geo_4326_bbox([0.0, 0.0, 10.0, 10.0])
        .pixels_f32(&vec![val; 256 * 256])
        .build()
}

fn build_4326_tiled_1mb_u8_cog(val: u8) -> Vec<u8> {
    let blocks = vec![vec![val; 256 * 256]; 16];
    GeoTiffBuilder::new(1024, 1024)
        .geo_4326_bbox([0.0, 0.0, 10.0, 10.0])
        .tiled(256, 256)
        .compression(1)
        .tiles_bytes(blocks)
        .build()
}

struct MidLeaseBarrierServer {
    url: String,
    armed: Arc<Mutex<bool>>,
    entered: Arc<Notify>,
    release: Arc<Notify>,
    handle: tokio::task::JoinHandle<()>,
}

impl MidLeaseBarrierServer {
    async fn start(data: Vec<u8>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let data = Arc::new(data);
        let armed = Arc::new(Mutex::new(false));
        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());

        let data_c = Arc::clone(&data);
        let armed_c = Arc::clone(&armed);
        let entered_c = Arc::clone(&entered);
        let release_c = Arc::clone(&release);

        let handle = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let d = Arc::clone(&data_c);
                let arm = Arc::clone(&armed_c);
                let ent = Arc::clone(&entered_c);
                let rel = Arc::clone(&release_c);
                tokio::spawn(async move {
                    let mut buf = Vec::with_capacity(1024);
                    let mut tmp = [0u8; 1024];
                    loop {
                        let Ok(n) = sock.read(&mut tmp).await else { return };
                        if n == 0 { return; }
                        buf.extend_from_slice(&tmp[..n]);
                        if buf.windows(4).any(|w| w == b"\r\n\r\n") || buf.len() >= 16_384 {
                            break;
                        }
                    }
                    let req = String::from_utf8_lossy(&buf);
                    let mut range: Option<(u64, u64)> = None;
                    for line in req.lines().skip(1) {
                        if let Some((k, v)) = line.split_once(':')
                            && k.trim().eq_ignore_ascii_case("range")
                            && let Some(spec) = v.trim().strip_prefix("bytes=")
                            && let Some((s, e)) = spec.split_once('-')
                            && let (Ok(sv), Ok(ev)) = (s.parse::<u64>(), e.parse::<u64>())
                        {
                            range = Some((sv, ev));
                        }
                    }
                    if range.is_some() {
                        let should_pause = {
                            let mut g = arm.lock().await;
                            if *g { *g = false; true } else { false }
                        };
                        if should_pause {
                            ent.notify_one();
                            rel.notified().await;
                        }
                    }
                    let total = d.len() as u64;
                    if let Some((s, e)) = range {
                        let end = e.min(total.saturating_sub(1));
                        let slice = &d[s as usize..=end as usize];
                        let hdr = format!(
                            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {s}-{end}/{total}\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\nETag: \"m1\"\r\nConnection: close\r\n\r\n",
                            slice.len()
                        );
                        let _ = sock.write_all(hdr.as_bytes()).await;
                        let _ = sock.write_all(slice).await;
                    } else {
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {total}\r\nAccept-Ranges: bytes\r\nETag: \"m1\"\r\nConnection: close\r\n\r\n"
                        );
                        let _ = sock.write_all(hdr.as_bytes()).await;
                        let _ = sock.write_all(&d).await;
                    }
                });
            }
        });

        Self {
            url: format!("http://{addr}/mid_lease.tif"),
            armed,
            entered,
            release,
            handle,
        }
    }

    fn abort(&self) {
        self.handle.abort();
    }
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

    // -------------------------------------------------------------------------
    // Phase 1: Deterministic mid-lease cancellation witness.
    // Warm header via `/cog/info`, arm barrier on data-block Range read, start a 1024x1024
    // `/cog/bbox` render, observe `budget.live_bytes() > 0` while paused, abort the task, and
    // assert `budget.live_bytes() == 0` after the cancelled task drops its lease!
    // -------------------------------------------------------------------------
    let barrier_srv = MidLeaseBarrierServer::start(build_4326_tiled_1mb_u8_cog(77)).await;
    let info_resp = get(&engine, &format!("/cog/info?url={}", barrier_srv.url)).await;
    assert_eq!(info_resp.status, StatusCode::OK);
    store.cache.clear();
    store.raw_cache.clear();
    assert_eq!(budget.live_bytes(), 0);

    *barrier_srv.armed.lock().await = true;
    let eng_p1 = Arc::clone(&engine);
    let p1_uri = format!(
        "/cog/bbox/0,0,10,10.png?url={}&width=1024&height=1024&rescale=0,255",
        barrier_srv.url
    );
    let p1_task = tokio::spawn(async move { get(&eng_p1, &p1_uri).await });

    tokio::time::timeout(Duration::from_secs(5), barrier_srv.entered.notified())
        .await
        .expect("mid-lease bbox render must enter data-block barrier");
    let held_live = budget.live_bytes();
    assert!(
        held_live > 0,
        "WorkingMemoryLease must be actively held during mid-render block I/O (got live_bytes={held_live})"
    );

    // Abort while holding the lease, await cancellation, then release the server socket.
    p1_task.abort();
    let _ = tokio::time::timeout(Duration::from_secs(5), p1_task).await;
    barrier_srv.release.notify_one();

    // Poll briefly (bounded) for Drop cleanup, then require EXACT zero live bytes and zero in-flight!
    for _ in 0..50 {
        if budget.live_bytes() == 0 && store.cache.in_flight_count() == 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(
        budget.live_bytes(),
        0,
        "mid-lease cancelled task must release 100% of WorkingMemoryBudget bytes"
    );
    assert_eq!(
        store.cache.in_flight_count(),
        0,
        "mid-lease cancelled task must not orphan BlockCache in-flight entries"
    );
    // Same-source sentinel on the cancelled barrier URL must succeed cleanly!
    let p1_sentinel = tokio::time::timeout(
        Duration::from_secs(5),
        get(
            &engine,
            &format!(
                "/cog/bbox/0,0,10,10.png?url={}&width=256&height=256&rescale=0,255",
                barrier_srv.url
            ),
        ),
    )
    .await
    .expect("same-source sentinel after mid-lease cancel must not hang");
    assert_eq!(p1_sentinel.status, StatusCode::OK);
    barrier_srv.abort();

    // -------------------------------------------------------------------------
    // Phase 2: 24-way concurrent contention + staggered abort burst.
    // -------------------------------------------------------------------------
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
        let res = tokio::time::timeout(Duration::from_secs(15), h)
            .await
            .expect("worker task timed out")
            .expect("worker task must never panic");
        if let Some(resp) = res {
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
    assert_eq!(
        ok_count + busy_count,
        12,
        "every non-cancelled render must either succeed (200) or return clean backpressure (503/429) (ok={ok_count}, busy={busy_count})"
    );

    for _ in 0..50 {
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
        snap.peak_bytes > 0 && snap.peak_bytes <= limit_bytes,
        "peak_bytes must be > 0 and <= limit_bytes ({limit_bytes}), got snap={snap:?}"
    );
    assert_eq!(
        store.cache.in_flight_count(),
        0,
        "BlockCache must have 0 orphaned in-flight entries after cancellations"
    );

    // Final sentinel request against `urls[1]` (one of the cancelled URLs!) must succeed cleanly.
    let sentinel_uri = format!(
        "/cog/bbox/0,0,10,10.png?url={}&width=1024&height=1024&rescale=0,100&colormap_name=viridis",
        urls[1]
    );
    let sentinel = tokio::time::timeout(Duration::from_secs(5), get(&engine, &sentinel_uri))
        .await
        .expect("same-source sentinel timed out");
    assert_eq!(
        sentinel.status,
        StatusCode::OK,
        "sentinel render on cancelled URL must return 200 OK"
    );
    assert_eq!(
        budget.live_bytes(),
        0,
        "WorkingMemoryBudget must return to 0 live_bytes after sentinel"
    );
    srv.abort();
}
