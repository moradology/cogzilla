//! Regression tests for GitHub issue #1210:
//! - Upstream concurrency limiting is partitioned per origin (host, or cloud bucket + endpoint),
//!   so failures and throttling on Origin A never reduce Origin B's concurrency or limit.
//! - Generic server errors (bare 503 without `Retry-After`) do not shrink the AIMD limit, while
//!   explicit throttling (`429` or `503` with `Retry-After`) shrinks only that origin's limit.
//! - Slow trickle responses (1 byte every few ms, well below per-read timeout) are cut off cleanly
//!   within the total fetch deadline (`504 Gateway Timeout`), release their permits, and never
//!   stall unrelated healthy origins.
//! - Waiting for a saturated origin's permit times out cleanly within the permit-wait deadline
//!   (`504 Gateway Timeout`) instead of hanging forever.

use crate::common;
use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use bytes::Bytes;
use cogzilla_api::{AimdLimiter, TileEngine};
use cogzilla_io::{CogStore, OriginLimiterPool, upstream_origin_key};
use common::{GeoTiffBuilder, get, get_ok_json};
use http_body_util::Full;
use hyper::body::Incoming;
use hyper::header::{ACCEPT_RANGES, CONTENT_LENGTH, CONTENT_RANGE, HeaderValue, RETRY_AFTER};
use hyper::service::service_fn;
use hyper::{Request, Response, StatusCode};
use hyper_util::rt::{TokioExecutor, TokioIo};
use hyper_util::server::conn::auto::Builder as ServerBuilder;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

fn minimal_cog_bytes() -> Arc<Vec<u8>> {
    // 64x64 single-band u8 GeoTIFF in EPSG:3857, valid for `/cog/info`.
    let pixels = vec![42u8; 64 * 64];
    let bytes = GeoTiffBuilder::new(64, 64)
        .geo_projected(3857, 0.0, 64_000.0, 1000.0)
        .pixels_u8(&pixels)
        .build();
    Arc::new(bytes)
}

/// Healthy range-capable HTTP origin that sleeps `delay` per request and tracks peak concurrency.
async fn spawn_healthy_origin(
    data: Arc<Vec<u8>>,
    delay: Duration,
) -> (SocketAddr, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let active = Arc::new(AtomicUsize::new(0));
    let max_active = Arc::new(AtomicUsize::new(0));
    let max_ret = max_active.clone();

    tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let io = TokioIo::new(stream);
            let data = data.clone();
            let active = active.clone();
            let max_active = max_active.clone();
            tokio::spawn(async move {
                let svc = service_fn(move |req: Request<Incoming>| {
                    let data = data.clone();
                    let active = active.clone();
                    let max_active = max_active.clone();
                    async move {
                        let cur = active.fetch_add(1, Ordering::SeqCst) + 1;
                        max_active.fetch_max(cur, Ordering::SeqCst);
                        struct Guard(Arc<AtomicUsize>);
                        impl Drop for Guard {
                            fn drop(&mut self) {
                                self.0.fetch_sub(1, Ordering::SeqCst);
                            }
                        }
                        let _g = Guard(active);

                        if !delay.is_zero() {
                            tokio::time::sleep(delay).await;
                        }

                        let total = data.len();
                        let range = req
                            .headers()
                            .get("range")
                            .and_then(|v| v.to_str().ok())
                            .and_then(|s| s.strip_prefix("bytes="));
                        if let Some(r) = range
                            && let Some((a, b)) = r.split_once('-')
                        {
                            let start: usize = a.parse().unwrap_or(0);
                            let end_incl: usize = b.parse().unwrap_or(total - 1).min(total - 1);
                            let slice = &data[start..=end_incl];
                            let mut resp =
                                Response::new(Full::new(Bytes::copy_from_slice(slice)));
                            *resp.status_mut() = StatusCode::PARTIAL_CONTENT;
                            resp.headers_mut()
                                .insert(ACCEPT_RANGES, HeaderValue::from_static("bytes"));
                            resp.headers_mut().insert(
                                CONTENT_RANGE,
                                HeaderValue::from_str(&format!("bytes {start}-{end_incl}/{total}"))
                                    .unwrap(),
                            );
                            resp.headers_mut().insert(
                                CONTENT_LENGTH,
                                HeaderValue::from_str(&slice.len().to_string()).unwrap(),
                            );
                            return Ok::<_, Infallible>(resp);
                        }
                        Ok::<_, Infallible>(Response::new(Full::new(Bytes::copy_from_slice(&data))))
                    }
                });
                let _ = ServerBuilder::new(TokioExecutor::new())
                    .serve_connection(io, svc)
                    .await;
            });
        }
    });

    (addr, max_ret)
}

/// Failing HTTP origin:
/// - `/bare503...` returns `503 Service Unavailable` without `Retry-After`
/// - `/throttled503...` returns `503 Service Unavailable` with `Retry-After: 0`
/// - `/429...` returns `429 Too Many Requests`
async fn spawn_failing_origin() -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let io = TokioIo::new(stream);
            tokio::spawn(async move {
                let svc = service_fn(|req: Request<Incoming>| async move {
                    let path = req.uri().path();
                    let mut resp = Response::new(Full::new(Bytes::from_static(b"unavailable")));
                    if path.starts_with("/throttled503") {
                        *resp.status_mut() = StatusCode::SERVICE_UNAVAILABLE;
                        resp.headers_mut()
                            .insert(RETRY_AFTER, HeaderValue::from_static("0"));
                    } else if path.starts_with("/429") {
                        *resp.status_mut() = StatusCode::TOO_MANY_REQUESTS;
                    } else {
                        *resp.status_mut() = StatusCode::SERVICE_UNAVAILABLE;
                    }
                    Ok::<_, Infallible>(resp)
                });
                let _ = ServerBuilder::new(TokioExecutor::new())
                    .serve_connection(io, svc)
                    .await;
            });
        }
    });

    addr
}

/// Trickle TCP origin that immediately sends `206 Partial Content` headers and then writes
/// 1 byte every 35 ms (far below the 30s per-read timeout) so only a total fetch deadline cuts it.
async fn spawn_trickle_origin() -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            tokio::spawn(async move {
                let mut req_buf = [0u8; 2048];
                let _ = stream.read(&mut req_buf).await;
                let hdr = "HTTP/1.1 206 Partial Content\r\n\
                           Accept-Ranges: bytes\r\n\
                           Content-Range: bytes 0-131071/131072\r\n\
                           Content-Length: 131072\r\n\r\n";
                if stream.write_all(hdr.as_bytes()).await.is_err() {
                    return;
                }
                for _ in 0..500 {
                    if stream.write_all(b"a").await.is_err() {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(35)).await;
                }
            });
        }
    });

    addr
}

fn engine_with_pool(pool: Arc<OriginLimiterPool>) -> Arc<TileEngine> {
    let store = CogStore::builder()
        .cache_mb(16)
        .range_coalescing(false)
        .upstream_limiter(pool)
        .build();
    Arc::new(
        TileEngine::with_store_and_tile_cache(Arc::new(store), 16 * 1024 * 1024)
            .with_aimd(AimdLimiter::new(false, 64, 4, 256, 150)),
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn failing_origin_does_not_throttle_healthy_origin_and_stats_stay_valid() {
    let cog = minimal_cog_bytes();
    let failing_addr = spawn_failing_origin().await;
    let (healthy_addr, healthy_max_active) =
        spawn_healthy_origin(cog, Duration::from_millis(35)).await;

    let pool = Arc::new(
        OriginLimiterPool::new(2, 16)
            .with_permit_timeout(Duration::from_secs(2))
            .with_fetch_deadline(Duration::from_secs(4)),
    );
    let engine = engine_with_pool(pool.clone());

    let failing_origin = upstream_origin_key(&format!("http://{failing_addr}/x"), None, None, None);
    let healthy_origin = upstream_origin_key(&format!("http://{healthy_addr}/x"), None, None, None);

    // 1. Bare 503s (no Retry-After) on Origin A must fail with 502 and must NOT shrink Origin A's
    //    limit or record throttle events.
    for i in 0..2 {
        let r = get(
            &engine,
            &format!("/cog/info?url=http://{failing_addr}/bare503-{i}.tif"),
        )
        .await;
        assert_eq!(r.status, StatusCode::BAD_GATEWAY);
    }
    let failing_lim = pool
        .get_origin(&failing_origin)
        .expect("origin A should be tracked");
    assert_eq!(
        failing_lim.current_limit(),
        16,
        "bare 503 without Retry-After must not shrink AIMD limit"
    );
    assert_eq!(failing_lim.throttle_events(), 0);

    // 2. Explicit throttling (503 + Retry-After and 429) on Origin A shrinks Origin A's limit,
    //    leaving Origin B completely untouched at full concurrency (16).
    for path in ["/throttled503-a.tif", "/throttled503-b.tif", "/429-c.tif"] {
        let r = get(&engine, &format!("/cog/info?url=http://{failing_addr}{path}")).await;
        assert_eq!(r.status, StatusCode::BAD_GATEWAY);
    }
    assert!(
        failing_lim.current_limit() < 16,
        "explicit throttling on Origin A should shrink Origin A's limit"
    );
    assert!(failing_lim.throttle_events() > 0);

    // 3. Blast 12 concurrent cold `/cog/info` requests to Healthy Origin B.
    let mut handles = Vec::new();
    for i in 0..12 {
        let eng = engine.clone();
        handles.push(tokio::spawn(async move {
            get(
                &eng,
                &format!("/cog/info?url=http://{healthy_addr}/scene-{i}.tif"),
            )
            .await
        }));
    }
    for h in handles {
        let r = h.await.unwrap();
        assert_eq!(r.status, StatusCode::OK, "healthy origin request failed");
    }

    let healthy_lim = pool
        .get_origin(&healthy_origin)
        .expect("origin B should be tracked");
    assert_eq!(
        healthy_lim.current_limit(),
        16,
        "Origin B's limit must remain at full 16 despite Origin A throttling"
    );
    assert_eq!(healthy_lim.throttle_events(), 0);
    assert!(
        healthy_max_active.load(Ordering::SeqCst) > 2,
        "Origin B should run at full concurrency (> 2), observed max={}",
        healthy_max_active.load(Ordering::SeqCst)
    );

    // 4. `/stats` schema stays intact with meaningful aggregate metrics.
    let stats = get_ok_json(&engine, "/stats").await;
    assert_eq!(stats["upstream_in_flight"].as_u64(), Some(0));
    assert!(stats["upstream_limit"].as_u64().unwrap_or(0) >= 16);
    assert!(stats["upstream_throttles"].as_u64().unwrap_or(0) > 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn trickle_origin_hits_total_fetch_deadline_without_stalling_healthy_origin() {
    let cog = minimal_cog_bytes();
    let trickle_addr = spawn_trickle_origin().await;
    let (healthy_addr, _) = spawn_healthy_origin(cog, Duration::from_millis(5)).await;

    let pool = Arc::new(
        OriginLimiterPool::new(2, 4)
            .with_permit_timeout(Duration::from_millis(300))
            .with_fetch_deadline(Duration::from_millis(320)),
    );
    let engine = engine_with_pool(pool.clone());

    let start = Instant::now();
    // Launch 4 concurrent requests to Trickle Origin A (enough to fill its 4 permits).
    let mut trickle_handles = Vec::new();
    for i in 0..4 {
        let eng = engine.clone();
        trickle_handles.push(tokio::spawn(async move {
            get(
                &eng,
                &format!("/cog/info?url=http://{trickle_addr}/slow-{i}.tif"),
            )
            .await
        }));
    }

    // Give the trickle requests a moment to occupy Origin A's permits, then query Healthy Origin B.
    tokio::time::sleep(Duration::from_millis(50)).await;
    let healthy_start = Instant::now();
    let healthy_resp = get(
        &engine,
        &format!("/cog/info?url=http://{healthy_addr}/fast.tif"),
    )
    .await;
    let healthy_elapsed = healthy_start.elapsed();
    assert_eq!(healthy_resp.status, StatusCode::OK);
    assert!(
        healthy_elapsed < Duration::from_millis(500),
        "healthy origin was stalled by trickle origin ({healthy_elapsed:?})"
    );

    // All 4 trickle requests must terminate cleanly with 504 Gateway Timeout within the deadline.
    for h in trickle_handles {
        let resp = tokio::time::timeout(Duration::from_secs(3), h)
            .await
            .expect("trickle request hung past total fetch deadline")
            .unwrap();
        assert_eq!(
            resp.status,
            StatusCode::GATEWAY_TIMEOUT,
            "expected 504 Gateway Timeout for trickle origin, got {}",
            resp.status
        );
    }
    assert!(
        start.elapsed() < Duration::from_secs(3),
        "trickle suite took too long ({:?})",
        start.elapsed()
    );
    assert_eq!(pool.in_flight(), 0, "all permits must be released after timeout");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn saturated_origin_permit_wait_times_out_with_504_while_other_origin_succeeds() {
    let cog = minimal_cog_bytes();
    let (slow_addr, _) = spawn_healthy_origin(cog.clone(), Duration::from_millis(700)).await;
    let (fast_addr, _) = spawn_healthy_origin(cog, Duration::from_millis(5)).await;

    // Per-origin cap of 2, short permit-wait timeout (160ms), longer fetch deadline (3s) so
    // the 2 in-flight requests succeed while the 3rd queued request hits the permit-wait timeout.
    let pool = Arc::new(
        OriginLimiterPool::new(2, 2)
            .with_permit_timeout(Duration::from_millis(160))
            .with_fetch_deadline(Duration::from_secs(3)),
    );
    let engine = engine_with_pool(pool.clone());

    let h1 = {
        let eng = engine.clone();
        tokio::spawn(async move {
            get(&eng, &format!("/cog/info?url=http://{slow_addr}/hold-1.tif")).await
        })
    };
    let h2 = {
        let eng = engine.clone();
        tokio::spawn(async move {
            get(&eng, &format!("/cog/info?url=http://{slow_addr}/hold-2.tif")).await
        })
    };

    // Wait deterministically until both permits on slow_addr are held.
    let sat_deadline = Instant::now() + Duration::from_secs(2);
    while pool.in_flight() < 2 {
        assert!(
            Instant::now() < sat_deadline,
            "timed out waiting for both slow_addr permits to be acquired (in_flight={})",
            pool.in_flight()
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    // 3rd request to the same saturated origin must fail cleanly with 504 after ~160ms.
    let wait_start = Instant::now();
    let third = get(
        &engine,
        &format!("/cog/info?url=http://{slow_addr}/queued-3.tif"),
    )
    .await;
    let wait_elapsed = wait_start.elapsed();
    assert_eq!(
        third.status,
        StatusCode::GATEWAY_TIMEOUT,
        "saturated origin waiter must return 504 Gateway Timeout, got {}",
        third.status
    );
    assert!(
        wait_elapsed < Duration::from_millis(600),
        "permit wait did not respect permit_timeout ({wait_elapsed:?})"
    );

    // Unrelated fast origin must succeed immediately even while slow_addr is saturated.
    let fast_resp = get(
        &engine,
        &format!("/cog/info?url=http://{fast_addr}/independent.tif"),
    )
    .await;
    assert_eq!(fast_resp.status, StatusCode::OK);

    // Original 2 holders finish cleanly and release all permits.
    assert_eq!(h1.await.unwrap().status, StatusCode::OK);
    assert_eq!(h2.await.unwrap().status, StatusCode::OK);
    assert_eq!(pool.in_flight(), 0);
}
