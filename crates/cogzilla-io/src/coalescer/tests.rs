use super::flight::{PendingItem, SpanFlight};
use super::*;
use crate::TileByteReq;
use crate::byte_store::ByteStore;
use crate::test_http::{MockHttpServer, MockResponse};
use crate::test_store::tile_reqs;
use std::sync::atomic::{AtomicUsize, Ordering};

#[tokio::test]
async fn coalesces_concurrent_adjacent_ranges_and_prunes_pending_slot() {
    let payload: Vec<u8> = (0..65_536u32).map(|i| (i & 0xff) as u8).collect();
    let gets = Arc::new(AtomicUsize::new(0));
    let payload_srv = Arc::new(payload.clone());
    let gets_srv = gets.clone();
    let srv = MockHttpServer::spawn(move |req| {
        let (start, end) = req
            .range_span(payload_srv.len())
            .unwrap_or((0, payload_srv.len() - 1));
        gets_srv.fetch_add(1, Ordering::SeqCst);
        MockResponse::partial(&payload_srv[start..=end], start, end, payload_srv.len())
    })
    .await;
    let addr = srv.addr();

    let client = reqwest::Client::new();
    let metrics = Arc::new(crate::backend::IoMetrics::default());
    let src =
        CogSource::open_remote(&format!("http://{addr}/test.tif"), client, None, metrics).unwrap();

    let coalescer = Arc::new(RemoteRangeCoalescer::new(
        Duration::from_millis(5),
        64 * 1024,
        4 * 1024 * 1024,
    ));

    let c1 = coalescer.clone();
    let s1 = src.clone();
    let t1 = tokio::spawn(async move { c1.fetch_ranges(42, s1, None, &[(100, 500)], None).await });
    let c2 = coalescer.clone();
    let s2 = src.clone();
    let t2 = tokio::spawn(async move { c2.fetch_ranges(42, s2, None, &[(700, 400)], None).await });

    let r1 = t1.await.unwrap();
    let r2 = t2.await.unwrap();
    assert_eq!(r1[0].as_ref().unwrap().as_ref(), &payload[100..600]);
    assert_eq!(r2[0].as_ref().unwrap().as_ref(), &payload[700..1100]);
    assert_eq!(
        gets.load(Ordering::SeqCst),
        1,
        "two concurrent adjacent ranges must coalesce into 1 GET"
    );
    assert_eq!(
        coalescer.pending_len(),
        0,
        "idle dataset slot must be pruned after batch"
    );

    // #1997: URI reads clamp at EOF using RangeResponse.total_size; indexed TIFF blocks still require exact length.
    let eof_uri = coalescer
        .fetch_uri_ranges(src.clone(), None, &[(65_500, 100)], None, None)
        .await;
    assert_eq!(eof_uri.unwrap()[0].as_ref(), &payload[65_500..]);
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
    let src =
        CogSource::open_remote(&format!("http://{addr}/test.tif"), client, None, metrics).unwrap();

    let coalescer = Arc::new(RemoteRangeCoalescer::new(
        Duration::from_millis(25),
        64 * 1024,
        4 * 1024 * 1024,
    ));

    // 1. All callers cancel before the window flushes -> 0 upstream GETs.
    {
        let c1 = coalescer.clone();
        let s1 = src.clone();
        let h1 =
            tokio::spawn(async move { c1.fetch_ranges(100, s1, None, &[(100, 200)], None).await });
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
        let h_cancel =
            tokio::spawn(async move { c1.fetch_ranges(101, s1, None, &[(100, 200)], None).await });
        let c2 = coalescer.clone();
        let s2 = src.clone();
        let h_live =
            tokio::spawn(async move { c2.fetch_ranges(101, s2, None, &[(1000, 300)], None).await });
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
        raw_fetch: &raw_cache.begin_fetch(7),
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
            TileByteReq {
                slot: 0,
                offset: 100,
                len: 50,
            },
            TileByteReq {
                slot: 1,
                offset: 400,
                len: 50,
            },
        ],
    };
    let data = Bytes::from((0..350u32).map(|i| (i & 0xff) as u8).collect::<Vec<u8>>());
    stash_gap_blocks_indexed(&gs, &span, &data);

    // Tile 0 & 3 were requested -> not stashed; tile 1 has len=0 -> skipped;
    // tile 4 is outside span -> skipped; ONLY tile 2 (offset 300, len 50) is stashed!
    use crate::BlockKey;
    assert!(
        raw_cache
            .get(&BlockKey {
                dataset_id: 7,
                ifd_idx: 0,
                tile_idx: 0
            })
            .is_none()
    );
    assert!(
        raw_cache
            .get(&BlockKey {
                dataset_id: 7,
                ifd_idx: 0,
                tile_idx: 1
            })
            .is_none()
    );
    assert!(
        raw_cache
            .get(&BlockKey {
                dataset_id: 7,
                ifd_idx: 0,
                tile_idx: 3
            })
            .is_none()
    );
    assert!(
        raw_cache
            .get(&BlockKey {
                dataset_id: 7,
                ifd_idx: 0,
                tile_idx: 4
            })
            .is_none()
    );
    let stashed = raw_cache
        .get(&BlockKey {
            dataset_id: 7,
            ifd_idx: 0,
            tile_idx: 2,
        })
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
    let bad_src =
        CogSource::open_remote(&format!("http://{addr}/missing.tif"), client, None, metrics)
            .unwrap();

    // Small gap_threshold (64) forces two separate spans dispatched in parallel.
    let coalescer = RemoteRangeCoalescer::new(Duration::ZERO, 64, 4096);

    // 1. Empty input returns empty Vec immediately without creating a pending slot.
    assert!(
        coalescer
            .fetch_ranges(1, ok_src.clone(), None, &[], None)
            .await
            .is_empty()
    );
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
    let src = CogSource::open_remote(&format!("http://{addr}/trickle.tif"), client, None, metrics)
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
        c1.fetch_ranges(200, s1, None, &[(0, 32 * 1024)], None)
            .await
    });
    started.notified().await;
    let late =
        coalescer.fetch_ranges_streaming(200, src.clone(), None, &[(1024, 8192)], None, None);
    assert_eq!(coalescer.pending_len(), 0);
    h1.abort();
    let _ = h1.await;
    drop(late);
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
    let h_cancel =
        tokio::spawn(async move { c_a.fetch_ranges(201, s_a, None, &[(0, 2048)], None).await });
    let c_b = coalescer.clone();
    let s_b = src.clone();
    let h_live = tokio::spawn(async move {
        c_b.fetch_ranges(201, s_b, None, &[(2048, 2048)], None)
            .await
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
            tokio::time::timeout(Duration::from_millis(200), async {
                (fut1.await, fut2.await)
            })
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

    // Start A, drop A, atomically replace with same-length B, fetch B.
    let reqs = tile_reqs(&[(0, 8)]);
    std::fs::write(&target, b"AAAAAAAA").unwrap();
    {
        let mut fut_a = Box::pin(store.get_ranges(&uri, &reqs, 8));
        let mut cx = Context::from_waker(Waker::noop());
        let _ = fut_a.as_mut().poll(&mut cx);
        drop(fut_a);
    }
    std::fs::write(&replacement, b"BBBBBBBB").unwrap();
    std::fs::rename(&replacement, &target).unwrap();
    let got = tokio::time::timeout(Duration::from_millis(500), store.get_ranges(&uri, &reqs, 8))
        .await
        .expect("local get_ranges must bypass 10s remote coalesce window")
        .unwrap();
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].as_ref(), b"BBBBBBBB");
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
fn adaptive_defaults_and_disable() {
    let lib_default = RemoteRangeCoalescer::from_lookup(&|_| None, 32 * 1024, 4 * 1024 * 1024);
    assert!(
        !lib_default.is_enabled(),
        "library default must stay 0ms (off)"
    );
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
    let clamped = RemoteRangeCoalescer::new_adaptive(
        Duration::MAX,
        Duration::MAX,
        32 * 1024,
        4 * 1024 * 1024,
    );
    assert_eq!(clamped.batcher.window, MAX_BUILDER_WINDOW);
    assert_eq!(clamped.batcher.max_window, MAX_BUILDER_WINDOW);
}

#[tokio::test]
async fn adaptive_bypasses_sparse_idle_and_coalesces_staggered_bursts() {
    let payload: Arc<Vec<u8>> = Arc::new((0..16_384u32).map(|i| (i & 0xff) as u8).collect());
    let gets = Arc::new(AtomicUsize::new(0));
    let (p_srv, g_srv) = (Arc::clone(&payload), Arc::clone(&gets));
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
    let coalescer = Arc::new(RemoteRangeCoalescer::new_adaptive(
        Duration::from_millis(20),
        Duration::from_millis(50),
        64 * 1024,
        4 * 1024 * 1024,
    ));

    assert!(
        coalescer
            .try_bypass_sparse(&src, None, std::iter::once((0, 256)))
            .is_err()
    );
    let r0 = coalescer
        .fetch_ranges(1, src.clone(), None, &[(0, 256)], None)
        .await;
    assert_eq!(r0[0].as_ref().unwrap().as_ref(), &payload[0..256]);
    assert_eq!(gets.load(Ordering::SeqCst), 1);

    tokio::time::sleep(Duration::from_millis(25)).await;
    coalescer
        .try_bypass_sparse(&src, None, std::iter::once((0, 256)))
        .ok()
        .expect("idle sparse request must bypass")
        .finish_ok();
    assert!(
        coalescer
            .try_bypass_sparse(&src, None, std::iter::once((0, 256)))
            .is_err()
    );

    let (c_a, s_a, c_b, s_b) = (
        coalescer.clone(),
        src.clone(),
        coalescer.clone(),
        src.clone(),
    );
    let h_a =
        tokio::spawn(async move { c_a.fetch_ranges(2, s_a, None, &[(1024, 256)], None).await });
    tokio::time::sleep(Duration::from_millis(2)).await;
    let h_b =
        tokio::spawn(async move { c_b.fetch_ranges(2, s_b, None, &[(1280, 256)], None).await });
    let (ra, rb) = tokio::join!(h_a, h_b);
    assert_eq!(
        ra.unwrap()[0].as_ref().unwrap().as_ref(),
        &payload[1024..1280]
    );
    assert_eq!(
        rb.unwrap()[0].as_ref().unwrap().as_ref(),
        &payload[1280..1536]
    );
    assert_eq!(
        gets.load(Ordering::SeqCst),
        2,
        "burst ranges must coalesce into 1 GET"
    );
    assert_eq!(coalescer.pending_len(), 0);
    srv.abort();
}

#[tokio::test(start_paused = true)]
async fn adaptive_window_extends_on_near_deadline_arrival_and_caps_at_max_window() {
    let path = std::env::temp_dir().join(format!("cogzilla-adaptive-win-{}", std::process::id()));
    let payload: Vec<u8> = (0..4096u32).map(|i| (i & 0xff) as u8).collect();
    std::fs::write(&path, &payload).unwrap();
    let src = CogSource::open_local(&path).unwrap();

    // window=10ms, burst_idle=5ms, max_window=25ms.
    let coalescer = RemoteRangeCoalescer::new_adaptive(
        Duration::from_millis(10),
        Duration::from_millis(25),
        64 * 1024,
        4 * 1024 * 1024,
    );

    // 1) Arrival at 8ms extends idle deadline to 13ms (past fixed 10ms) to admit a 3rd range at 11ms.
    let mut rxs = coalescer.fetch_ranges_streaming(1, src.clone(), None, &[(0, 64)], None, None);
    tokio::time::advance(Duration::from_millis(8)).await;
    rxs.extend(coalescer.fetch_ranges_streaming(1, src.clone(), None, &[(64, 64)], None, None));
    tokio::time::advance(Duration::from_millis(3)).await; // t=11ms > 10ms fixed window
    assert_eq!(
        coalescer.pending_len(),
        1,
        "adaptive window must extend past initial 10ms"
    );
    rxs.extend(coalescer.fetch_ranges_streaming(1, src.clone(), None, &[(128, 64)], None, None));
    tokio::time::advance(Duration::from_millis(6)).await; // t=17ms > 16ms extended deadline
    tokio::task::yield_now().await;
    assert_eq!(
        coalescer.pending_len(),
        0,
        "batch must flush after extended idle deadline"
    );
    for (i, rx) in rxs.into_iter().enumerate() {
        assert_eq!(
            recv_coalesced(rx.await).unwrap().as_ref(),
            &payload[i * 64..(i + 1) * 64]
        );
    }

    // 2) Sustained arrivals every 4ms must still flush at hard max_window (25ms).
    let mut cap_rxs =
        coalescer.fetch_ranges_streaming(2, src.clone(), None, &[(0, 32)], None, None);
    for step in 1..=6u64 {
        tokio::time::advance(Duration::from_millis(4)).await;
        cap_rxs.extend(coalescer.fetch_ranges_streaming(
            2,
            src.clone(),
            None,
            &[(step * 32, 32)],
            None,
            None,
        ));
    }
    assert_eq!(
        coalescer.pending_len(),
        1,
        "still within 25ms hard cap at t=24ms"
    );
    tokio::time::advance(Duration::from_millis(2)).await; // t=26ms > 25ms max_window
    tokio::task::yield_now().await;
    assert_eq!(
        coalescer.pending_len(),
        0,
        "sustained arrivals must flush at max_window"
    );
    for (i, rx) in cap_rxs.into_iter().enumerate() {
        assert_eq!(
            recv_coalesced(rx.await).unwrap().as_ref(),
            &payload[i * 32..(i + 1) * 32]
        );
    }
    let _ = std::fs::remove_file(path);
}

#[tokio::test]
async fn uri_coalescer_tracks_upstream_wait_on_delayed_get() {
    let payload: Arc<Vec<u8>> = Arc::new(vec![0x5a; 4096]);
    let p_srv = Arc::clone(&payload);
    let srv = MockHttpServer::spawn_async(move |req| {
        let p = Arc::clone(&p_srv);
        async move {
            tokio::time::sleep(Duration::from_millis(40)).await;
            let (start, end) = req.range_span(p.len()).unwrap_or((0, p.len() - 1));
            MockResponse::partial(&p[start..=end], start, end, p.len())
        }
    })
    .await;
    let src = CogSource::open_remote(
        &format!("http://{}/slow.bin", srv.addr()),
        reqwest::Client::new(),
        None,
        Arc::new(crate::backend::IoMetrics::default()),
    )
    .unwrap();
    let coalescer = RemoteRangeCoalescer::new_adaptive(
        Duration::from_millis(2),
        Duration::from_millis(10),
        64 * 1024,
        4 * 1024 * 1024,
    );
    let tracker = Arc::new(crate::upstream_wait::UpstreamWaitTracker::new());
    let res = crate::upstream_wait::scope_upstream_wait(
        Arc::clone(&tracker),
        coalescer.fetch_uri_ranges(src, None, &[(0, 256)], None, None),
    )
    .await;
    assert_eq!(res.unwrap()[0].as_ref(), &payload[..256]);
    assert!(
        tracker.elapsed() >= Duration::from_millis(30),
        "URI coalescer must charge delayed GET to upstream wait, got {:?}",
        tracker.elapsed()
    );
    srv.abort();
}

#[tokio::test]
async fn streamed_prefix_and_late_join_do_not_wait_for_chunked_tail() {
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

    for truncate in [false, true] {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (release, tail) = oneshot::channel();
        let origin = tokio::spawn(async move {
            let (socket, _) = listener.accept().await.unwrap();
            let mut socket = BufReader::new(socket);
            let mut line = String::new();
            loop {
                line.clear();
                assert_ne!(socket.read_line(&mut line).await.unwrap(), 0);
                if line == "\r\n" {
                    break;
                }
            }
            let socket = socket.get_mut();
            socket.write_all(b"HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-7/*\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n4\r\nabcd\r\n").await.unwrap();
            tail.await.unwrap();
            if !truncate {
                socket.write_all(b"4\r\nefgh\r\n").await.unwrap();
            }
            socket.write_all(b"0\r\n\r\n").await.unwrap();
        });
        let metrics = Arc::new(crate::backend::IoMetrics::default());
        let source = CogSource::open_remote(
            &format!("http://{addr}/chunked"),
            reqwest::Client::new(),
            None,
            metrics.clone(),
        )
        .unwrap();
        let coalescer = RemoteRangeCoalescer::new(Duration::from_millis(5), 8, 8);
        let mut original = coalescer
            .fetch_ranges_streaming(1, source.clone(), None, &[(0, 4), (4, 4)], None, None)
            .into_iter();
        let prefix = tokio::time::timeout(Duration::from_secs(2), original.next().unwrap())
            .await
            .unwrap();
        assert_eq!(&recv_coalesced(prefix).unwrap()[..], b"abcd");
        let mut late =
            coalescer.fetch_ranges_streaming(1, source, None, &[(1, 2), (5, 3)], None, None);
        assert_eq!(coalescer.pending_len(), 0);
        assert_eq!(&late[0].try_recv().unwrap().unwrap()[..], b"bc");
        drop(original);
        release.send(()).unwrap();
        let result = recv_coalesced(late.pop().unwrap().await);
        if truncate {
            assert!(matches!(result.unwrap_err().root(), IoError::Transport(_)));
        } else {
            assert_eq!(&result.unwrap()[..], b"fgh");
        }
        origin.await.unwrap();
        assert_eq!(metrics.remote_range_requests.load(Ordering::Relaxed), 1);
    }
}

#[tokio::test]
async fn active_prefix_requires_matching_generation_validator_and_live_waiters() {
    use crate::retry::PartialBody;
    use futures_util::FutureExt;
    let store = crate::CogStore::new(0).with_range_coalesce_window(Duration::from_secs(60));
    let coalescer = store.coalescer_for_test();
    let source = CogSource::open_remote(
        "http://localhost/flight",
        reqwest::Client::new(),
        None,
        Default::default(),
    )
    .unwrap();
    let validator = Some(RemoteValidator {
        etag: Some("\"v1\"".into()),
        last_modified: None,
    });
    let object = coalescer.object_flights(&source);
    let (tx, original) = oneshot::channel();
    let flight = Arc::new(SpanFlight::new(
        100,
        108,
        validator.clone(),
        vec![PendingItem {
            kind: BatchKind::Indexed(1),
            offset: 100,
            len: 8,
            tx,
        }],
    ));
    object.spans.lock().push(Arc::downgrade(&flight));
    flight.append(&Bytes::from_static(b"abcd"), 8);
    let mut late = with_batching_budget(BatchingBudget::already_batched(), async {
        coalescer.fetch_ranges_streaming(
            7,
            source.clone(),
            validator.clone(),
            &[(101, 2), (105, 2)],
            None,
            None,
        )
    })
    .await;
    assert_eq!(&late[0].try_recv().unwrap().unwrap()[..], b"bc");
    assert_eq!(coalescer.pending_len(), 0);

    let mut cancelled = std::pin::pin!(std::future::poll_fn(|cx| flight.poll_cancelled(cx)));
    drop(original);
    assert!(cancelled.as_mut().now_or_never().is_none());
    let other_pin =
        coalescer.fetch_ranges_streaming(7, source.clone(), None, &[(101, 2)], None, None);
    assert_eq!(coalescer.pending_len(), 1);
    store
        .clone()
        .without_range_coalescing()
        .invalidate_uri("/vsicurl/http://localhost/flight", None);
    let new_generation =
        coalescer.fetch_ranges_streaming(7, source, validator, &[(101, 2)], None, None);
    assert_eq!(coalescer.pending_len(), 2);
    drop(late);
    assert!(cancelled.as_mut().now_or_never().is_some());
    drop((other_pin, new_generation));
}

/// Exercise the real reqwest body reader with deterministic transport frames,
/// including invalid heads that must fail before a single prefix is published.
#[tokio::test]
async fn classified_partial_body_validates_before_publishing_and_checks_tail() {
    use crate::range_classify::ReadShape;
    use crate::retry::{AttemptContext, AttemptError, finish_classified_get_response};
    use futures_util::{FutureExt, StreamExt, stream};
    use hyper::body::Frame;

    for (range, tag, tail, expected_error) in [
        ("bytes 10-17/100", "\"v1\"", "efgh", None),
        ("bytes 10-15/16", "\"v1\"", "ef", None),
        ("bytes 10-17/*", "\"v1\"", "ef", Some("body")),
        ("bytes 10-17/100", "\"v1\"", "ef", Some("body")),
        ("bytes 10-15/100", "\"v1\"", "ef", None),
        ("bytes 10-17/100", "\"v1\"", "", Some("retry")),
        ("bytes 10-17/100", "\"v1\"", "", Some("unpinned")),
        ("bytes 10-18/100", "\"v1\"", "ef", Some("head")),
        ("bytes 10-17/100", "\"v2\"", "efgh", Some("validator")),
        ("bytes 11-18/100", "\"v1\"", "efgh", Some("start")),
    ] {
        let (tx, mut prefix) = oneshot::channel();
        let (tail_tx, tail_waiter) = oneshot::channel();
        let pin = (expected_error != Some("unpinned")).then(|| RemoteValidator {
            etag: Some("\"v1\"".into()),
            last_modified: None,
        });
        let flight = SpanFlight::new(
            10,
            18,
            pin.clone(),
            vec![
                PendingItem {
                    kind: BatchKind::Uri,
                    offset: 11,
                    len: 2,
                    tx,
                },
                PendingItem {
                    kind: BatchKind::Uri,
                    offset: 15,
                    len: 3,
                    tx: tail_tx,
                },
            ],
        );
        let (release, gate) = oneshot::channel::<()>();
        let frames = stream::once(async { Bytes::from_static(b"abcd") })
            .chain(stream::once(async move {
                gate.await.unwrap();
                Bytes::from_static(tail.as_bytes())
            }))
            .map(|b| {
                if b.is_empty() {
                    Err(std::io::Error::from(std::io::ErrorKind::ConnectionReset))
                } else {
                    Ok(Frame::data(b))
                }
            });
        let body = reqwest::Body::wrap(http_body_util::StreamBody::new(frames));
        let response = hyper::Response::builder()
            .status(206)
            .header("Content-Range", range)
            .header("ETag", tag)
            .body(body)
            .unwrap()
            .into();
        let context = AttemptContext {
            attempt: 0,
            overall_deadline: Instant::now() + Duration::from_secs(5),
            fetch_deadline: Duration::from_secs(5),
            redacted_url: "test".into(),
            metrics: None,
        };
        let mut read = std::pin::pin!(finish_classified_get_response(
            response,
            None,
            ReadShape::From(10),
            pin.as_ref(),
            Some(8),
            Some(8),
            Some(8),
            crate::retry::RangeCoverage::Complete,
            Some((&flight, (10, 18))),
            context,
        ));
        if matches!(expected_error, Some("head" | "validator" | "start")) {
            let Err(AttemptError::Fail(error)) = read.await else {
                panic!("accepted invalid 206")
            };
            assert!(matches!(
                (expected_error, error),
                (Some("validator"), IoError::SourceChanged { .. })
                    | (Some("head"), IoError::Transport(_))
                    | (Some("start"), IoError::RangeNotSupported { .. })
            ));
            assert!(matches!(
                prefix.try_recv(),
                Err(oneshot::error::TryRecvError::Empty)
            ));
        } else {
            assert!(read.as_mut().now_or_never().is_none());
            assert_eq!(&prefix.try_recv().unwrap().unwrap()[..], b"bc");
            release.send(()).unwrap();
            match (expected_error, read.await) {
                (None, Ok(resp)) => {
                    assert_eq!(&resp.bytes[..], format!("abcd{tail}").as_bytes());
                    if range.ends_with("/16") {
                        assert_eq!(resp.total_size, Some(16));
                    }
                    let source = CogSource::open_remote(
                        "http://localhost/extent",
                        reqwest::Client::new(),
                        None,
                        Default::default(),
                    )
                    .unwrap();
                    flight.finish(&source, Ok(resp));
                    let result = recv_coalesced(tail_waiter.await);
                    match range {
                        "bytes 10-15/100" => {
                            assert!(matches!(result.unwrap_err().root(), IoError::Transport(_)))
                        }
                        "bytes 10-15/16" => assert_eq!(&result.unwrap()[..], b"f"),
                        _ => assert_eq!(&result.unwrap()[..], b"fgh"),
                    }
                }
                (Some("retry"), Err(AttemptError::Backoff(_, _))) => (),
                (Some("unpinned"), Err(AttemptError::Fail(_))) => (),
                (Some("body"), Err(AttemptError::Fail(IoError::Transport(_)))) => (),
                _ => panic!("unexpected tail result for {range}"),
            }
        }
    }
}

#[tokio::test]
async fn masked_block_is_decoded_while_siblings_alpha_bytes_are_outstanding() {
    use crate::retry::PartialBody;
    use cogzilla_tiff::fixture::RawTiffBuilder;
    use futures_util::FutureExt;

    let bytes = Bytes::from(
        RawTiffBuilder::new(32, 16)
            .tiled(16, 16)
            .bands(2)
            .sample_format(1)
            .planar(2)
            .extra_samples(2)
            .tiles_bytes(vec![
                vec![7; 256],
                vec![8; 256],
                vec![255; 256],
                vec![0; 256],
            ])
            .build(),
    );
    let uri = "http://localhost/planar.tif";
    let cog = crate::OpenedCog::from_index(17, uri, cogzilla_tiff::parse_cog(&bytes).unwrap());
    let tail_start = cog.index.ifds[0].tile_offsets[3] as usize;
    let store = crate::CogStore::new(1 << 20).with_range_coalesce_window(Duration::from_secs(10));
    let source = store.open_source(uri).unwrap();
    let object = store.coalescer_for_test().object_flights(&source);
    let end = bytes.len() as u64;
    let flight = Arc::new(SpanFlight::new(0, end, None, Vec::new()));
    object.spans.lock().push(Arc::downgrade(&flight));
    flight.append(&bytes.slice(..tail_start), end);

    let mut both = std::pin::pin!(store.get_blocks(&cog, 0, &[Some(1), Some(0)]));
    assert!(both.as_mut().now_or_never().is_none());
    // The second caller waits on the first caller's decoded block cache guard.
    // Poll both while withholding the last alpha plane, independently of HTTP timing.
    let first = tokio::time::timeout(Duration::from_secs(2), async {
        tokio::select! {
            result = &mut both => panic!("completed before the final alpha block: {result:?}"),
            left = store.get_blocks(&cog, 0, &[Some(0)]) => left.unwrap(),
        }
    })
    .await
    .unwrap();
    assert_eq!(first[0].as_ref().unwrap().bands[0].data.get_f32(0), 7.);
    let prefix = store
        .get_ranges(uri, &tile_reqs(&[(4, 2), (0, 2)]), 8)
        .now_or_never()
        .unwrap()
        .unwrap();
    assert_eq!(prefix, [bytes.slice(4..6), bytes.slice(..2)]);
    flight.finish(
        &source,
        Ok(crate::RangeResponse {
            bytes,
            total_size: Some(end),
            etag: None,
            last_modified: None,
        }),
    );
    let tiles = both.await.unwrap();
    assert!(tiles[0].as_ref().unwrap().bands[0].data.get_f32(0).is_nan());
    assert!(Arc::ptr_eq(
        tiles[1].as_ref().unwrap(),
        first[0].as_ref().unwrap()
    ));
}

#[tokio::test]
async fn uri_range_error_drops_stalled_receivers_and_preserves_shared_flight() {
    use futures_util::FutureExt;
    let store = crate::CogStore::new(0).with_range_coalesce_window(Duration::from_secs(60));
    let uri = "http://localhost/fail-fast";
    let source = store.open_source(uri).unwrap();
    let object = store.coalescer_for_test().object_flights(&source);
    let exclusive = Arc::new(SpanFlight::new(0, 4, None, vec![]));
    let shared = Arc::new(SpanFlight::new(8, 12, None, vec![]));
    let failing = Arc::new(SpanFlight::new(16, 20, None, vec![]));
    object
        .spans
        .lock()
        .extend([&exclusive, &shared, &failing].map(Arc::downgrade));

    let neighbour_reqs = tile_reqs(&[(8, 4)]);
    let mut neighbour = Box::pin(store.get_ranges(uri, &neighbour_reqs, 8));
    assert!(neighbour.as_mut().now_or_never().is_none());
    let multi_reqs = tile_reqs(&[(0, 4), (8, 4), (16, 4)]);
    let mut multi = Box::pin(store.get_ranges(uri, &multi_reqs, 8));
    assert!(multi.as_mut().now_or_never().is_none());
    failing.finish(
        &source,
        Err(IoError::HttpStatus {
            status: 412,
            url: uri.into(),
        }),
    );
    let err = multi
        .now_or_never()
        .expect("stalled first range blocked the 412")
        .unwrap_err();
    assert!(matches!(
        err.root(),
        IoError::HttpStatus { status: 412, .. }
    ));
    assert!(
        std::future::poll_fn(|cx| exclusive.poll_cancelled(cx))
            .now_or_never()
            .is_some()
    );
    assert!(
        std::future::poll_fn(|cx| shared.poll_cancelled(cx))
            .now_or_never()
            .is_none()
    );
    shared.finish(
        &source,
        Ok(crate::RangeResponse {
            bytes: Bytes::from_static(b"live"),
            total_size: Some(20),
            etag: None,
            last_modified: None,
        }),
    );
    assert_eq!(neighbour.await.unwrap(), [Bytes::from_static(b"live")]);
}

#[tokio::test]
async fn mid_body_disconnect_replays_only_with_strong_if_match() {
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    for pinned in [false, true] {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (disconnect, first_delivered) = oneshot::channel();
        let server = tokio::spawn(async move {
            let mut first_delivered = Some(first_delivered);
            for attempt in 0..=usize::from(pinned) {
                let (socket, _) = listener.accept().await.unwrap();
                let mut socket = BufReader::new(socket);
                let mut headers = String::new();
                loop {
                    let n = socket.read_line(&mut headers).await.unwrap();
                    assert_ne!(n, 0);
                    if headers.ends_with("\r\n\r\n") {
                        break;
                    }
                }
                let headers = headers.to_ascii_lowercase();
                assert!(headers.contains("\r\nrange: bytes=0-7\r\n"));
                assert_eq!(headers.contains("\r\nif-match: \"v1\"\r\n"), pinned);
                let socket = socket.get_mut();
                socket.write_all(b"HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-7/20\r\nContent-Length: 8\r\nETag: \"v1\"\r\nConnection: close\r\n\r\nabcd").await.unwrap();
                if attempt == 0 {
                    first_delivered.take().unwrap().await.unwrap();
                } else {
                    socket.write_all(b"efgh").await.unwrap();
                }
            }
        });
        let metrics = Arc::new(crate::backend::IoMetrics::default());
        let mut src = CogSource::open_remote(
            &format!("http://{addr}/body"),
            reqwest::Client::new(),
            None,
            metrics.clone(),
        )
        .unwrap();
        if let CogSource::RemoteHttp { max_retries, .. } = &mut src {
            *max_retries = 1;
        }
        let validator = pinned.then(|| RemoteValidator {
            etag: Some("\"v1\"".into()),
            last_modified: None,
        });
        let c = RemoteRangeCoalescer::new(Duration::ZERO, 0, 8);
        let mut slices = c
            .fetch_ranges_streaming(1, src, validator, &[(0, 4), (4, 4)], None, None)
            .into_iter();
        tokio::time::timeout(Duration::from_secs(5), async {
            assert_eq!(
                &recv_coalesced(slices.next().unwrap().await).unwrap()[..],
                b"abcd"
            );
            disconnect.send(()).unwrap();
            let tail = recv_coalesced(slices.next().unwrap().await);
            if pinned {
                assert_eq!(&tail.unwrap()[..], b"efgh");
            } else {
                assert!(tail.is_err());
            }
            server.await.unwrap();
        })
        .await
        .unwrap();
        assert_eq!(
            metrics.remote_range_requests.load(Ordering::Relaxed),
            if pinned { 2 } else { 1 }
        );
    }
}

#[tokio::test(start_paused = true)]
async fn promotion_joins_new_coverage_and_sparse_bypass_checks_the_requested_range() {
    use crate::retry::PartialBody;
    let coalescer = RemoteRangeCoalescer::new_adaptive(
        Duration::from_millis(10),
        Duration::from_millis(10),
        0,
        16,
    );
    let limiter = Arc::new(crate::limiter::AimdLimiter::new(1, 1));
    let _hold_permit = limiter.acquire().await;
    let source = CogSource::open_remote_with_configs(
        "http://localhost/promotion",
        reqwest::Client::new(),
        None,
        None,
        Default::default(),
        limiter.clone(),
        Default::default(),
    )
    .unwrap();
    let object = coalescer.object_flights(&source);
    let origin = coalescer
        .batcher
        .adaptive
        .origin_state(|| origin_fingerprint(&source))
        .unwrap();
    let mut waiters = coalescer.fetch_ranges_streaming(
        1,
        source.clone(),
        None,
        &[(12, 2), (1, 2), (1, 2)],
        None,
        None,
    );
    assert_eq!(origin.pending_batches.load(Ordering::Acquire), 1);
    let flight = Arc::new(SpanFlight::new(0, 8, None, vec![]));
    object.spans.lock().push(Arc::downgrade(&flight));
    flight.append(&Bytes::from_static(b"abcd"), 8);
    let first = recv_coalesced(waiters.pop().unwrap().await).unwrap();
    let second = recv_coalesced(waiters.pop().unwrap().await).unwrap();
    assert_eq!(&first[..], b"bc");
    assert_eq!(first.as_ptr(), second.as_ptr());
    assert_eq!(limiter.waiter_count(), 1);
    assert_eq!(origin.pending_batches.load(Ordering::Acquire), 0);

    origin.record_rtt(Duration::from_millis(1));
    tokio::time::advance(Duration::from_millis(30)).await;
    assert!(
        coalescer
            .try_bypass_sparse(&source, None, [(1, 2)].into_iter())
            .is_err()
    );
    tokio::time::advance(Duration::from_millis(30)).await;
    assert!(
        coalescer
            .try_bypass_sparse(&source, None, [(8, 2)].into_iter())
            .is_ok()
    );
}

#[tokio::test(start_paused = true)]
async fn batching_budget_caps_initial_and_live_adaptive_deadlines() {
    let source = CogSource::open_local(std::path::Path::new("Cargo.toml")).unwrap();
    let ms = Duration::from_millis;
    for late_budget in [false, true] {
        let coalescer = RemoteRangeCoalescer::new_adaptive(ms(50), ms(100), 0, 1024);
        let enqueue = |offset| {
            coalescer.fetch_ranges_streaming(1, source.clone(), None, &[(offset, 1)], None, None)
        };
        let deadline = Instant::now() + ms(10);
        let budget = BatchingBudget::deadline(deadline);
        let _first = if late_budget {
            enqueue(0)
        } else {
            with_batching_budget(budget, async { enqueue(0) }).await
        };
        tokio::time::advance(ms(8)).await;
        let _second = if late_budget {
            with_batching_budget(budget, async { enqueue(1) }).await
        } else {
            enqueue(1)
        };
        tokio::task::yield_now().await;
        assert_eq!(coalescer.pending_len(), 1);
        tokio::time::advance(ms(2)).await;
        tokio::task::yield_now().await;
        assert_eq!(coalescer.pending_len(), 0);
    }
}

#[tokio::test(start_paused = true)]
async fn already_batched_dispatches_without_advancing_time() {
    let source = CogSource::open_local(std::path::Path::new("Cargo.toml")).unwrap();
    let coalescer = RemoteRangeCoalescer::new(Duration::from_secs(30), 0, 1024);
    for budget in [
        BatchingBudget::already_batched(),
        BatchingBudget::deadline(Instant::now() - Duration::from_secs(1)),
    ] {
        let start = Instant::now();
        let _rx = with_batching_budget(budget, async {
            coalescer.fetch_ranges_streaming(1, source.clone(), None, &[(0, 1)], None, None)
        })
        .await;
        tokio::task::yield_now().await;
        assert_eq!(coalescer.pending_len(), 0);
        assert_eq!(Instant::now(), start);
    }
}

#[tokio::test(start_paused = true)]
async fn adaptive_disjoint_arrivals_do_not_extend_and_full_span_flushes() {
    let source = CogSource::open_local("Cargo.toml").unwrap();
    let ms = Duration::from_millis;
    let coalescer = RemoteRangeCoalescer::new_adaptive(ms(10), ms(30), 2, 16);
    let enqueue = |offset, len| {
        coalescer.fetch_ranges_streaming(1, source.clone(), None, &[(offset, len)], None, None)
    };
    let _a = enqueue(0, 4);
    tokio::time::advance(ms(8)).await;
    let _b = enqueue(25, 4);
    tokio::time::advance(ms(2)).await;
    tokio::task::yield_now().await;
    assert_eq!(coalescer.pending_len(), 0);
    let _c = enqueue(50, 6);
    let _d = enqueue(58, 8);
    tokio::task::yield_now().await;
    assert_eq!(coalescer.pending_len(), 0);
}

#[test]
fn builder_coalescing_sets_both_window_limits_and_last_setter_wins() {
    let builder = crate::CogStore::builder();
    let windows = |builder: crate::CogStoreBuilder| {
        let store = builder.build();
        let c = store.coalescer_for_test();
        (
            c.batcher.window.as_millis(),
            c.batcher.max_window.as_millis(),
        )
    };
    assert_eq!(windows(builder.clone().range_coalescing(true)), (3, 10));
    assert_eq!(
        windows(
            builder
                .clone()
                .range_coalescing(false)
                .range_coalescing_ms(7)
        ),
        (7, 7)
    );
    assert_eq!(
        windows(
            builder
                .clone()
                .range_coalescing(true)
                .range_coalescing_ms(0)
        ),
        (0, 0)
    );
    assert_eq!(
        windows(builder.range_coalescing_ms(7).range_coalescing(false)),
        (0, 0)
    );
}

/// Issue #3480: blocks stashed from the gaps of a coalesced read obey the fence of their source.
#[test]
fn gap_stash_is_fenced_only_by_its_own_source_3480() {
    let (offsets, byte_counts) = ([0u64, 50, 100], [50u32; 3]);
    let phys_index = PhysicalBlockIndex::build(&offsets, &byte_counts);
    let span = crate::backend::CoalescedSpan {
        start: 0,
        end: 150,
        items: vec![
            TileByteReq {
                slot: 0,
                offset: 0,
                len: 50,
            },
            TileByteReq {
                slot: 1,
                offset: 100,
                len: 50,
            },
        ],
    };
    for (evicted, stashed) in [(8, true), (7, false)] {
        let raw_cache = Arc::new(RawBlockCache::new(64 * 1024));
        let raw_fetch = raw_cache.begin_fetch(7);
        raw_cache.evict_dataset(evicted);
        let gs = GapStashContext {
            raw_cache: &raw_cache,
            raw_fetch: &raw_fetch,
            dataset_id: 7,
            ifd_idx: 0,
            decoded_block_bytes: 256,
            tile_offsets: &offsets,
            tile_byte_counts: &byte_counts,
            phys_index: &phys_index,
        };
        stash_gap_blocks_indexed(&gs, &span, &Bytes::from(vec![7; 150]));
        let gap = crate::BlockKey {
            dataset_id: 7,
            ifd_idx: 0,
            tile_idx: 1,
        };
        assert_eq!(raw_cache.get(&gap).is_some(), stashed, "evicted {evicted}");
    }
}
