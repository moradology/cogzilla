use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use crate::test_http::{MockHttpServer, MockResponse};

#[tokio::test]
async fn coalesces_concurrent_adjacent_ranges_and_prunes_pending_slot() {
    let payload: Vec<u8> = (0..65_536u32).map(|i| (i & 0xff) as u8).collect();
    let gets = Arc::new(AtomicUsize::new(0));
    let payload_srv = Arc::new(payload.clone());
    let gets_srv = gets.clone();
    let srv = MockHttpServer::spawn(move |req| {
        let (start, end) = req.range_span(payload_srv.len()).unwrap_or((0, payload_srv.len() - 1));
        gets_srv.fetch_add(1, Ordering::SeqCst);
        MockResponse::partial(&payload_srv[start..=end], start, end, payload_srv.len())
    })
    .await;
    let addr = srv.addr();

    let client = reqwest::Client::new();
    let metrics = Arc::new(crate::backend::IoMetrics::default());
    let src = CogSource::open_remote(
        &format!("http://{addr}/test.tif"),
        client,
        None,
        metrics,
    )
    .unwrap();

    let coalescer = Arc::new(RemoteRangeCoalescer::new(
        Duration::from_millis(5),
        64 * 1024,
        4 * 1024 * 1024,
    ));

    let c1 = coalescer.clone();
    let s1 = src.clone();
    let t1 = tokio::spawn(async move {
        c1.fetch_ranges(42, s1, None, &[(100, 500)], None).await
    });
    let c2 = coalescer.clone();
    let s2 = src.clone();
    let t2 = tokio::spawn(async move {
        c2.fetch_ranges(42, s2, None, &[(700, 400)], None).await
    });

    let r1 = t1.await.unwrap();
    let r2 = t2.await.unwrap();
    assert_eq!(r1[0].as_ref().unwrap().as_ref(), &payload[100..600]);
    assert_eq!(r2[0].as_ref().unwrap().as_ref(), &payload[700..1100]);
    assert_eq!(gets.load(Ordering::SeqCst), 1, "two concurrent adjacent ranges must coalesce into 1 GET");
    assert_eq!(coalescer.pending_len(), 0, "idle dataset slot must be pruned after batch");

    // #1997: URI reads clamp at EOF using RangeResponse.total_size; indexed TIFF blocks still require exact length.
    let eof_uri = coalescer
        .fetch_uri_ranges(src.clone(), None, &[(65_500, 100)], None)
        .await;
    assert_eq!(eof_uri[0].as_ref().unwrap().as_ref(), &payload[65_500..]);
    let eof_tiff = coalescer
        .fetch_ranges(44, src.clone(), None, &[(65_500, 100)], None)
        .await;
    assert!(matches!(
        eof_tiff[0].as_ref().unwrap_err().as_ref(),
        IoError::Tiff(cogzilla_tiff::TiffError::NeedMoreBytes { .. })
    ));
    srv.abort();
}

#[tokio::test]
async fn cancelled_callers_are_pruned_before_dispatch_1393() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let payload: Arc<Vec<u8>> = Arc::new((0..8192u32).map(|i| (i & 0xFF) as u8).collect());
    let gets = Arc::new(AtomicUsize::new(0));
    let last_range: Arc<std::sync::Mutex<Option<(usize, usize)>>> =
        Arc::new(std::sync::Mutex::new(None));
    let p_srv = payload.clone();
    let g_srv = gets.clone();
    let r_srv = last_range.clone();
    let srv = MockHttpServer::spawn(move |req| {
        let (start, end) = req.range_span(p_srv.len()).unwrap_or((0, p_srv.len() - 1));
        g_srv.fetch_add(1, Ordering::SeqCst);
        *r_srv.lock().unwrap() = Some((start, end));
        MockResponse::partial(&p_srv[start..=end], start, end, p_srv.len())
    })
    .await;
    let addr = srv.addr();

    let client = reqwest::Client::new();
    let metrics = Arc::new(crate::backend::IoMetrics::default());
    let src = CogSource::open_remote(
        &format!("http://{addr}/test.tif"),
        client,
        None,
        metrics,
    )
    .unwrap();

    let coalescer = Arc::new(RemoteRangeCoalescer::new(
        Duration::from_millis(25),
        64 * 1024,
        4 * 1024 * 1024,
    ));

    // 1. All callers cancel before the window flushes -> 0 upstream GETs.
    {
        let c1 = coalescer.clone();
        let s1 = src.clone();
        let h1 = tokio::spawn(async move {
            c1.fetch_ranges(100, s1, None, &[(100, 200)], None).await
        });
        tokio::time::sleep(Duration::from_millis(5)).await;
        h1.abort();
        let _ = h1.await;
        tokio::time::sleep(Duration::from_millis(45)).await;
        assert_eq!(
            gets.load(Ordering::SeqCst),
            0,
            "fully cancelled batch must issue 0 upstream GETs"
        );
    }

    // 2. One of two callers cancels before flush -> only the live caller's range is fetched.
    {
        let c1 = coalescer.clone();
        let s1 = src.clone();
        let h_cancel = tokio::spawn(async move {
            c1.fetch_ranges(101, s1, None, &[(100, 200)], None).await
        });
        let c2 = coalescer.clone();
        let s2 = src.clone();
        let h_live = tokio::spawn(async move {
            c2.fetch_ranges(101, s2, None, &[(1000, 300)], None).await
        });
        tokio::time::sleep(Duration::from_millis(5)).await;
        h_cancel.abort();
        let _ = h_cancel.await;
        let res = h_live.await.unwrap();
        assert_eq!(res[0].as_ref().unwrap().as_ref(), &payload[1000..1300]);
        assert_eq!(gets.load(Ordering::SeqCst), 1);
        assert_eq!(
            *last_range.lock().unwrap(),
            Some((1000, 1299)),
            "cancelled range (100..300) must be pruned before dispatch"
        );
    }

    srv.abort();
}

#[test]
fn accessors_and_stash_gap_blocks_behavior() {
    let off = RemoteRangeCoalescer::new(Duration::ZERO, 1024, 65536);
    assert!(!off.is_enabled());
    assert_eq!(off.gap_threshold(), 1024);
    assert_eq!(off.max_span_bytes(), 65536);
    assert!(format!("{off:?}").contains("RemoteRangeCoalescer"));

    let on = RemoteRangeCoalescer::new(Duration::from_millis(2), 1024, 65536);
    assert!(on.is_enabled());

    // stash_gap_blocks populates only unrequested, non-empty intermediate blocks inside span.
    let raw_cache = Arc::new(RawBlockCache::new(64 * 1024));
    let tile_offsets = [100u64, 200, 300, 400, 500];
    let tile_byte_counts = [50u32, 0, 50, 50, 50];
    let phys_index = PhysicalBlockIndex::build(&tile_offsets, &tile_byte_counts);
    let gs = GapStashContext {
        raw_cache: &raw_cache,
        dataset_id: 7,
        ifd_idx: 0,
        decoded_block_bytes: 256,
        tile_offsets: &tile_offsets,
        tile_byte_counts: &tile_byte_counts,
        phys_index: &phys_index,
    };
    let span = crate::backend::CoalescedSpan {
        start: 100,
        end: 450,
        items: vec![
            TileByteReq { slot: 0, offset: 100, len: 50 },
            TileByteReq { slot: 1, offset: 400, len: 50 },
        ],
    };
    let data = Bytes::from((0..350u32).map(|i| (i & 0xff) as u8).collect::<Vec<u8>>());
    stash_gap_blocks_indexed(&gs, &span, &data);

    // Tile 0 & 3 were requested -> not stashed; tile 1 has len=0 -> skipped;
    // tile 4 is outside span -> skipped; ONLY tile 2 (offset 300, len 50) is stashed!
    use crate::BlockKey;
    assert!(raw_cache.get(&BlockKey { dataset_id: 7, ifd_idx: 0, tile_idx: 0 }).is_none());
    assert!(raw_cache.get(&BlockKey { dataset_id: 7, ifd_idx: 0, tile_idx: 1 }).is_none());
    assert!(raw_cache.get(&BlockKey { dataset_id: 7, ifd_idx: 0, tile_idx: 3 }).is_none());
    assert!(raw_cache.get(&BlockKey { dataset_id: 7, ifd_idx: 0, tile_idx: 4 }).is_none());
    let stashed = raw_cache
        .get(&BlockKey { dataset_id: 7, ifd_idx: 0, tile_idx: 2 })
        .expect("gap block tile 2 should be stashed");
    assert_eq!(stashed.as_ref(), &data[200..250]);
}

#[tokio::test]
async fn empty_ranges_multi_span_order_and_error_fanout() {
    let payload: Arc<Vec<u8>> = Arc::new((0..4096u32).map(|i| (i & 0xff) as u8).collect());
    let p_srv = Arc::clone(&payload);
    let srv = MockHttpServer::spawn(move |req| {
        if req.path == "/missing.tif" {
            return MockResponse::status(404, "");
        }
        let (start, end) = req.range_span(p_srv.len()).unwrap_or((0, p_srv.len() - 1));
        MockResponse::partial(&p_srv[start..=end], start, end, p_srv.len())
    })
    .await;
    let addr = srv.addr();

    let client = reqwest::Client::new();
    let metrics = Arc::new(crate::backend::IoMetrics::default());
    let ok_src = CogSource::open_remote(
        &format!("http://{addr}/ok.tif"),
        client.clone(),
        None,
        Arc::clone(&metrics),
    )
    .unwrap();
    let bad_src = CogSource::open_remote(
        &format!("http://{addr}/missing.tif"),
        client,
        None,
        metrics,
    )
    .unwrap();

    // Small gap_threshold (64) forces two separate spans dispatched in parallel.
    let coalescer = RemoteRangeCoalescer::new(Duration::ZERO, 64, 4096);

    // 1. Empty input returns empty Vec immediately without creating a pending slot.
    assert!(coalescer.fetch_ranges(1, ok_src.clone(), None, &[], None).await.is_empty());
    assert_eq!(coalescer.pending_len(), 0);

    // 2. Multi-span batch preserves exact input order even when second range is earlier.
    let res = coalescer
        .fetch_ranges(2, ok_src, None, &[(2000, 100), (100, 50)], None)
        .await;
    assert_eq!(res.len(), 2);
    assert_eq!(res[0].as_ref().unwrap().as_ref(), &payload[2000..2100]);
    assert_eq!(res[1].as_ref().unwrap().as_ref(), &payload[100..150]);
    assert_eq!(coalescer.pending_len(), 0);

    // 3. Error fan-out delivers the 404 to every coalesced item in the span.
    let errs = coalescer
        .fetch_ranges(3, bad_src, None, &[(0, 16), (16, 16)], None)
        .await;
    assert_eq!(errs.len(), 2);
    for item in errs {
        let e = item.unwrap_err();
        assert!(matches!(e.root(), IoError::HttpStatus { status: 404, .. }));
    }
    assert_eq!(coalescer.pending_len(), 0);

    srv.abort();
}

#[tokio::test]
async fn coalescer_aborts_inflight_range_get_when_all_callers_cancel() {
    use std::io::Write as _;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let aborts = Arc::new(AtomicUsize::new(0));
    let started = Arc::new(tokio::sync::Notify::new());
    let payload = Arc::new(vec![0x5Au8; 64 * 1024]);

    let aborts_srv = aborts.clone();
    let started_srv = started.clone();
    let payload_srv = payload.clone();
    let srv = tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let ab = aborts_srv.clone();
            let st = started_srv.clone();
            let p = payload_srv.clone();
            tokio::spawn(async move {
                let mut buf = [0u8; 2048];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let (mut start, mut end) = (0usize, p.len() - 1);
                for line in req.lines() {
                    if let Some(rest) = line
                        .strip_prefix("range: bytes=")
                        .or_else(|| line.strip_prefix("Range: bytes="))
                        && let Some((s, e)) = rest.split_once('-')
                    {
                        start = s.parse().unwrap();
                        end = e.parse::<usize>().unwrap().min(p.len() - 1);
                    }
                }
                let body = &p[start..=end];
                let mut hdr = Vec::new();
                write!(
                    hdr,
                    "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{end}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    p.len(),
                    body.len()
                )
                .unwrap();
                if sock.write_all(&hdr).await.is_err() {
                    ab.fetch_add(1, Ordering::SeqCst);
                    return;
                }
                st.notify_waiters();
                // Trickle 1 KiB every 15ms so caller cancellation occurs mid-flight.
                for chunk in body.chunks(1024) {
                    tokio::time::sleep(Duration::from_millis(15)).await;
                    if sock.write_all(chunk).await.is_err() {
                        ab.fetch_add(1, Ordering::SeqCst);
                        return;
                    }
                }
            });
        }
    });

    let client = reqwest::Client::new();
    let metrics = Arc::new(crate::backend::IoMetrics::default());
    let src = CogSource::open_remote(
        &format!("http://{addr}/trickle.tif"),
        client,
        None,
        metrics,
    )
    .unwrap();

    let coalescer = Arc::new(RemoteRangeCoalescer::new(
        Duration::from_millis(2),
        64 * 1024,
        4 * 1024 * 1024,
    ));

    // 1. All callers cancel mid-flight -> upstream socket must be aborted promptly.
    let c1 = coalescer.clone();
    let s1 = src.clone();
    let h1 = tokio::spawn(async move {
        c1.fetch_ranges(200, s1, None, &[(0, 32 * 1024)], None).await
    });
    started.notified().await;
    h1.abort();
    let _ = h1.await;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while aborts.load(Ordering::SeqCst) < 1 && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(
        aborts.load(Ordering::SeqCst),
        1,
        "mid-flight range GET must abort when all callers cancel"
    );

    // 2. One of two coalesced callers cancels mid-flight -> survivor still gets full bytes.
    let c_a = coalescer.clone();
    let s_a = src.clone();
    let h_cancel = tokio::spawn(async move {
        c_a.fetch_ranges(201, s_a, None, &[(0, 2048)], None).await
    });
    let c_b = coalescer.clone();
    let s_b = src.clone();
    let h_live = tokio::spawn(async move {
        c_b.fetch_ranges(201, s_b, None, &[(2048, 2048)], None).await
    });
    started.notified().await;
    h_cancel.abort();
    let _ = h_cancel.await;
    let res = h_live.await.unwrap();
    assert_eq!(res[0].as_ref().unwrap().len(), 2048);
    assert_eq!(
        aborts.load(Ordering::SeqCst),
        1,
        "surviving caller must keep the in-flight range GET alive"
    );

    srv.abort();
}

#[test]
fn flusher_drop_before_dispatch_detaches_batch_and_wakes_waiters_1660() {
    use std::future::Future;
    use std::task::{Context, Poll, Waker};

    let dir = std::env::temp_dir().join(format!(
        "cogzilla-coalescer-1660-flusher-{}",
        std::process::id()
    ));
    let _ = std::fs::create_dir_all(&dir);
    let file_path = dir.join("dummy.bin");
    std::fs::write(&file_path, b"0123456789abcdef").unwrap();
    let src = CogSource::open_local(&file_path).unwrap();

    // Exercise both (1) runtime teardown before the spawned flusher is ever polled, and
    // (2) runtime teardown after the flusher has entered its timer wait.
    for poll_flusher_once in [false, true] {
        let coalescer = Arc::new(RemoteRangeCoalescer::new(
            Duration::from_millis(20),
            64 * 1024,
            4 * 1024 * 1024,
        ));

        let rt_a = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        let mut fut1 = Box::pin(coalescer.fetch_ranges(99, src.clone(), None, &[(0, 4)], None));
        let mut fut2 = Box::pin(coalescer.fetch_ranges(99, src.clone(), None, &[(4, 4)], None));
        let mut cx = Context::from_waker(Waker::noop());

        {
            let _enter = rt_a.enter();
            assert!(matches!(fut1.as_mut().poll(&mut cx), Poll::Pending));
            assert!(matches!(fut2.as_mut().poll(&mut cx), Poll::Pending));
        }
        assert_eq!(coalescer.pending_len(), 1);

        if poll_flusher_once {
            rt_a.block_on(tokio::task::yield_now());
        }

        // Shut down runtime A before the 60s coalesce window expires.
        rt_a.shutdown_background();

        // Dropping the flusher task must detach the batch, prune the pending slot, and wake
        // both surviving receivers with an error instead of stranding them.
        assert_eq!(
            coalescer.pending_len(),
            0,
            "pending map must be empty after flusher drop (poll_flusher_once={poll_flusher_once})"
        );

        let rt_b = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let (r1, r2) = rt_b.block_on(async {
            tokio::time::timeout(Duration::from_millis(200), async { (fut1.await, fut2.await) })
                .await
                .expect("surviving waiters must not hang after flusher drop")
        });
        assert!(r1[0].is_err());
        assert!(r2[0].is_err());

        // Reusing the *original* coalescer on runtime B must elect a new flusher and succeed cleanly.
        let ok = rt_b.block_on(async {
            tokio::time::timeout(
                Duration::from_millis(500),
                coalescer.fetch_ranges(99, src.clone(), None, &[(0, 4)], None),
            )
            .await
            .expect("reused coalescer must elect a new flusher after teardown")
        });
        assert_eq!(ok[0].as_ref().unwrap().as_ref(), b"0123");
        assert_eq!(coalescer.pending_len(), 0);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn local_file_atomic_replacement_never_coalesces_stale_fd_1660() {
    use std::future::Future;
    use std::task::{Context, Waker};

    let dir = std::env::temp_dir().join(format!(
        "cogzilla-coalescer-1660-local-{}",
        std::process::id()
    ));
    let _ = std::fs::create_dir_all(&dir);
    let target = dir.join("tile.bin");
    let replacement = dir.join("tile.bin.new");
    let uri = target.to_string_lossy().to_string();

    let store =
        crate::CogStore::new(1024 * 1024).with_range_coalesce_window(Duration::from_secs(10));

    // 1. fetch_uri_range path: start A, drop A, atomically replace with same-length B, fetch B.
    std::fs::write(&target, b"AAAAAAAA").unwrap();
    {
        let mut fut_a = Box::pin(store.fetch_uri_range(&uri, 0, 8));
        let mut cx = Context::from_waker(Waker::noop());
        let _ = fut_a.as_mut().poll(&mut cx);
        drop(fut_a);
    }
    std::fs::write(&replacement, b"BBBBBBBB").unwrap();
    std::fs::rename(&replacement, &target).unwrap();
    let got = tokio::time::timeout(Duration::from_millis(500), store.fetch_uri_range(&uri, 0, 8))
        .await
        .expect("local fetch_uri_range must bypass 10s remote coalesce window")
        .unwrap();
    assert_eq!(got.as_ref(), b"BBBBBBBB");

    // 2. single-range fetch_uri_ranges path: same atomic replacement sequence.
    std::fs::write(&replacement, b"CCCCCCCC").unwrap();
    std::fs::rename(&replacement, &target).unwrap();
    let got_multi = tokio::time::timeout(
        Duration::from_millis(500),
        store.fetch_uri_ranges(&uri, &[(0, 8)]),
    )
    .await
    .expect("local fetch_uri_ranges must bypass 10s remote coalesce window")
    .unwrap();
    assert_eq!(got_multi.len(), 1);
    assert_eq!(got_multi[0].as_ref(), b"CCCCCCCC");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn concurrent_ranges_from_distinct_objects_keep_their_own_bytes() {
    let dir = std::env::temp_dir();
    let first = dir.join(format!("cogzilla-1692-a-{}", std::process::id()));
    let second = dir.join(format!("cogzilla-1692-b-{}", std::process::id()));
    std::fs::write(&first, b"aaaa").unwrap();
    std::fs::write(&second, b"bbbb").unwrap();
    let coalescer = RemoteRangeCoalescer::new(Duration::from_millis(2), 16, 64);
    let (a, b) = tokio::join!(
        coalescer.fetch_ranges(
            1,
            CogSource::open_local(&first).unwrap(),
            None,
            &[(0, 4)],
            None
        ),
        coalescer.fetch_ranges(
            1,
            CogSource::open_local(&second).unwrap(),
            None,
            &[(0, 4)],
            None
        ),
    );
    std::fs::remove_file(first).unwrap();
    std::fs::remove_file(second).unwrap();
    assert_eq!(a[0].as_ref().unwrap().as_ref(), b"aaaa");
    assert_eq!(b[0].as_ref().unwrap().as_ref(), b"bbbb");
}

#[test]
fn span_tracker_and_adaptive_defaults() {
    let lib_default = RemoteRangeCoalescer::from_lookup(&|_| None, 32 * 1024, 4 * 1024 * 1024);
    assert!(!lib_default.is_enabled(), "library default must stay 0ms (off)");
    assert!(!lib_default.is_adaptive());

    let off = RemoteRangeCoalescer::new_adaptive(
        Duration::ZERO,
        Duration::from_millis(10),
        32 * 1024,
        4 * 1024 * 1024,
    );
    assert!(!off.is_enabled());

    let srv = RemoteRangeCoalescer::new_adaptive(
        Duration::from_millis(3),
        Duration::from_millis(10),
        32 * 1024,
        4 * 1024 * 1024,
    );
    assert!(srv.is_enabled());
    assert!(srv.is_adaptive());
    assert_eq!(srv.window(), Duration::from_millis(3));
    assert_eq!(srv.max_window(), Duration::from_millis(10));

    let mut st = SpanTracker::default();
    assert!(!st.insert(0, 100, 64, 1024));
    assert!(st.insert(150, 100, 64, 1024)); // gap 50 <= 64 -> merges
    assert_eq!(st.len(), 1);
    assert!(!st.insert(500, 100, 64, 1024)); // gap 250 > 64 -> new span
    assert_eq!(st.len(), 2);
    assert!(st.insert(260, 200, 64, 1024)); // bridges both spans -> 1 span
    assert_eq!(st.len(), 1);
}

#[tokio::test]
async fn adaptive_bypasses_sparse_idle_and_coalesces_staggered_bursts() {
    let payload: Arc<Vec<u8>> = Arc::new((0..16_384u32).map(|i| (i & 0xff) as u8).collect());
    let gets = Arc::new(AtomicUsize::new(0));
    let p_srv = Arc::clone(&payload);
    let g_srv = Arc::clone(&gets);
    let srv = MockHttpServer::spawn(move |req| {
        let (start, end) = req.range_span(p_srv.len()).unwrap_or((0, p_srv.len() - 1));
        g_srv.fetch_add(1, Ordering::SeqCst);
        MockResponse::partial(&p_srv[start..=end], start, end, p_srv.len())
    })
    .await;
    let src = CogSource::open_remote(
        &format!("http://{}/adapt.tif", srv.addr()),
        reqwest::Client::new(),
        None,
        Arc::new(crate::backend::IoMetrics::default()),
    )
    .unwrap();

    // Large window (40ms) makes bypass vs wait unmistakable in wall-clock time.
    let coalescer = Arc::new(RemoteRangeCoalescer::new_adaptive(
        Duration::from_millis(40),
        Duration::from_millis(80),
        64 * 1024,
        4 * 1024 * 1024,
    ));

    // 1. First solo request probes and sets solo_streak >= 1 (and low RTT on loopback).
    let r0 = coalescer.fetch_ranges(1, src.clone(), None, &[(0, 256)], None).await;
    assert_eq!(r0[0].as_ref().unwrap().as_ref(), &payload[0..256]);
    assert_eq!(gets.load(Ordering::SeqCst), 1);

    // 2. Subsequent idle sparse request (> 20ms later) bypasses the 40ms window immediately.
    tokio::time::sleep(Duration::from_millis(25)).await;
    let t0 = Instant::now();
    let r1 = coalescer.fetch_ranges(1, src.clone(), None, &[(512, 256)], None).await;
    assert_eq!(r1[0].as_ref().unwrap().as_ref(), &payload[512..768]);
    assert!(
        t0.elapsed() < Duration::from_millis(25),
        "idle sparse request must bypass 40ms window, took {:?}",
        t0.elapsed()
    );
    assert_eq!(gets.load(Ordering::SeqCst), 2);

    // 3. Concurrent burst re-engages coalescing and merges adjacent ranges.
    let c_a = coalescer.clone();
    let s_a = src.clone();
    let h_a = tokio::spawn(async move {
        c_a.fetch_ranges(2, s_a, None, &[(1024, 256)], None).await
    });
    tokio::time::sleep(Duration::from_millis(1)).await;
    let c_b = coalescer.clone();
    let s_b = src.clone();
    let h_b = tokio::spawn(async move {
        c_b.fetch_ranges(2, s_b, None, &[(1280, 256)], None).await
    });
    tokio::time::sleep(Duration::from_millis(1)).await;
    let c_c = coalescer.clone();
    let s_c = src.clone();
    let h_c = tokio::spawn(async move {
        c_c.fetch_ranges(2, s_c, None, &[(1536, 256)], None).await
    });
    let (ra, rb, rc) = tokio::join!(h_a, h_b, h_c);
    assert_eq!(ra.unwrap()[0].as_ref().unwrap().as_ref(), &payload[1024..1280]);
    assert_eq!(rb.unwrap()[0].as_ref().unwrap().as_ref(), &payload[1280..1536]);
    assert_eq!(rc.unwrap()[0].as_ref().unwrap().as_ref(), &payload[1536..1792]);
    // At most 2 GETs (1 for bypass on cold-idle task a if gap >= 20ms, 1 merged GET for b+c).
    assert!(gets.load(Ordering::SeqCst) <= 4);
    assert_eq!(coalescer.pending_len(), 0);
    srv.abort();
}
