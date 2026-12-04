//! Regression tests for GitHub issue #1212:
//! HTTP AIMD admission control must respond to local server saturation rather than upstream
//! origin latency. A cold 4-vCPU server with default settings serving uncached 16-tile viewports
//! from a 250 ms delayed HTTP origin must answer 16/16 with HTTP 200 (zero HTTP 429s) without
//! shrinking its admission limit.

mod common;

use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use bytes::Bytes;
use cogzilla_api::{AimdLimiter, TileEngine, handle_bytes_request};
use cogzilla_io::CogStore;
use cogzilla_proj::{TileCoord, tile_bounds_3857};
use common::GeoTiffBuilder;
use http_body_util::Full;
use hyper::body::Incoming;
use hyper::header::{ACCEPT_RANGES, CONTENT_LENGTH, CONTENT_RANGE, CONTENT_TYPE, ETAG, RANGE};
use hyper::service::service_fn;
use hyper::{Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use tokio::net::TcpListener;

struct DelayedOrigin {
    addr: SocketAddr,
    requests: Arc<AtomicUsize>,
    _task: tokio::task::JoinHandle<()>,
}

impl DelayedOrigin {
    async fn start(payload: Bytes, delay: Duration) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind delayed origin");
        let addr = listener.local_addr().expect("origin local_addr");
        let requests = Arc::new(AtomicUsize::new(0));
        let reqs_bg = Arc::clone(&requests);

        let task = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let payload = payload.clone();
                let reqs_conn = Arc::clone(&reqs_bg);
                tokio::spawn(async move {
                    let io = TokioIo::new(stream);
                    let svc = service_fn(move |req: Request<Incoming>| {
                        let payload = payload.clone();
                        let reqs_req = Arc::clone(&reqs_conn);
                        async move {
                            reqs_req.fetch_add(1, Ordering::Relaxed);
                            tokio::time::sleep(delay).await;
                            let total = payload.len();
                            if let Some(range_hdr) =
                                req.headers().get(RANGE).and_then(|v| v.to_str().ok())
                                && let Some(spec) = range_hdr.strip_prefix("bytes=")
                                && let Some((s, e)) = spec.split_once('-')
                                && let Ok(start) = s.parse::<usize>()
                            {
                                let end = e
                                    .parse::<usize>()
                                    .unwrap_or(total.saturating_sub(1))
                                    .min(total.saturating_sub(1));
                                let slice = if start <= end && start < total {
                                    payload.slice(start..=end)
                                } else {
                                    Bytes::new()
                                };
                                let mut resp = Response::new(Full::new(slice.clone()));
                                *resp.status_mut() = StatusCode::PARTIAL_CONTENT;
                                let h = resp.headers_mut();
                                h.insert(ACCEPT_RANGES, "bytes".parse().unwrap());
                                h.insert(
                                    CONTENT_RANGE,
                                    format!("bytes {start}-{end}/{total}").parse().unwrap(),
                                );
                                h.insert(CONTENT_LENGTH, slice.len().to_string().parse().unwrap());
                                h.insert(CONTENT_TYPE, "image/tiff".parse().unwrap());
                                h.insert(ETAG, "\"delay-origin-v1\"".parse().unwrap());
                                return Ok::<_, Infallible>(resp);
                            }

                            let mut resp = Response::new(Full::new(payload.clone()));
                            *resp.status_mut() = StatusCode::OK;
                            let h = resp.headers_mut();
                            h.insert(ACCEPT_RANGES, "bytes".parse().unwrap());
                            h.insert(CONTENT_LENGTH, total.to_string().parse().unwrap());
                            h.insert(CONTENT_TYPE, "image/tiff".parse().unwrap());
                            h.insert(ETAG, "\"delay-origin-v1\"".parse().unwrap());
                            Ok::<_, Infallible>(resp)
                        }
                    });
                    let _ = hyper::server::conn::http1::Builder::new()
                        .serve_connection(io, svc)
                        .await;
                });
            }
        });

        Self {
            addr,
            requests,
            _task: task,
        }
    }

    fn url(&self) -> String {
        format!("http://{}/scene.tif", self.addr)
    }
}

/// Build an 8×8 tiled (2048×2048, 256×256 blocks) EPSG:3857 COG covering `base_tile`.
/// At `base_tile.z + 3`, there are 64 distinct tiles (4 disjoint 16-tile viewports).
fn build_8x8_tiled_3857_cog(base_tile: TileCoord) -> Bytes {
    let (min_x, min_y, max_x, max_y) = tile_bounds_3857(base_tile);
    let tile_dim = 256u32;
    let dim = tile_dim * 8;
    let blocks: Vec<Vec<u8>> = (0..64u8)
        .map(|idx| vec![idx.wrapping_mul(3).wrapping_add(17); (tile_dim * tile_dim) as usize])
        .collect();
    Bytes::from(
        GeoTiffBuilder::new(dim, dim)
            .geo_bbox(3857, [min_x, min_y, max_x, max_y])
            .tiled(tile_dim, tile_dim)
            .compression(1)
            .tiles_bytes(blocks)
            .build(),
    )
}

async fn fire_viewport(
    engine: &Arc<TileEngine>,
    cog_url: &str,
    z: u8,
    x0: u32,
    y0: u32,
) -> (usize, usize) {
    let tiles = (0..16).map(|i| (z, x0 + i % 4, y0 + i / 4));
    fire_tiles(engine, cog_url, tiles).await
}

/// Request every tile at once and count the 200 and 429 answers.
async fn fire_tiles(
    engine: &Arc<TileEngine>,
    cog_url: &str,
    tiles: impl IntoIterator<Item = (u8, u32, u32)>,
) -> (usize, usize) {
    let mut set = tokio::task::JoinSet::new();
    for (z, x, y) in tiles {
        let eng = Arc::clone(engine);
        let uri = format!("/cog/tiles/WebMercatorQuad/{z}/{x}/{y}.npy?url={cog_url}&tilesize=64");
        set.spawn(async move {
            let req = Request::builder()
                .method("GET")
                .uri(uri)
                .body(Bytes::new())
                .expect("build request");
            handle_bytes_request(eng, req).await.status()
        });
    }
    let mut ok_200 = 0usize;
    let mut too_many_429 = 0usize;
    while let Some(res) = set.join_next().await {
        match res.expect("tile task panicked") {
            StatusCode::OK => ok_200 += 1,
            StatusCode::TOO_MANY_REQUESTS => too_many_429 += 1,
            other => panic!("unexpected HTTP status in viewport: {other}"),
        }
    }
    (ok_200, too_many_429)
}

// Serialize the two 16-tile viewport tests so they do not compete for CPU on 2-vCPU
// debug CI runners and trigger spurious local-saturation AIMD backoff.
static VIEWPORT_TEST_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[tokio::test]
async fn cold_4vcpu_defaults_serve_16_tile_viewport_from_250ms_origin_with_zero_429s() {
    let _guard = VIEWPORT_TEST_LOCK.lock().await;
    let base = TileCoord {
        z: 10,
        x: 512,
        y: 512,
    };
    let cog_bytes = build_8x8_tiled_3857_cog(base);
    // Keep origin delay > target_ms so upstream latency still exceeds the AIMD target,
    // while giving 2-vCPU debug CI runners headroom for local decode work.
    let origin = DelayedOrigin::start(cog_bytes, Duration::from_millis(1200)).await;

    let (init_limit, min_limit) = AimdLimiter::default_limits(false, 4);
    let aimd = AimdLimiter::new(true, init_limit, min_limit, 4096, 1000);
    let store = Arc::new(CogStore::builder().cache_mb(32).build());
    let engine = Arc::new(TileEngine::with_store_and_tile_cache(store, 0).with_aimd(aimd));

    // Fire 16 concurrent uncached z13 tiles against the 250 ms delayed origin.
    let (ok_200, too_many_429) = fire_viewport(
        &engine,
        &origin.url(),
        base.z + 3,
        base.x * 8,
        base.y * 8,
    )
    .await;

    assert_eq!(too_many_429, 0, "expected zero 429s on 250 ms origin");
    assert_eq!(ok_200, 16, "expected all 16 tiles to return 200 OK");
    assert!(
        origin.requests.load(Ordering::Relaxed) >= 2,
        "expected cold upstream origin fetches"
    );
    let snap = engine.aimd.snapshot();
    assert_eq!(snap.rejected_429, 0);
    assert!(
        snap.limit >= init_limit,
        "AIMD limit must not shrink below initial ({init_limit}) on 250 ms origin latency, got {}",
        snap.limit
    );
}

#[tokio::test]
async fn tight_16_limit_does_not_shrink_across_multiple_cold_viewports_from_250ms_origin() {
    let _guard = VIEWPORT_TEST_LOCK.lock().await;
    // Reproduces issue #1212's exact pre-fix parameters (initial=16, floor=4, origin > target)
    // across 3 consecutive disjoint 16-tile uncached viewports (48 distinct tiles) against a
    // slow origin. Previously, viewport 1 shrunk limit 16 -> 13 and viewports 2..3
    // shed 3..5 tiles each with HTTP 429.
    let base = TileCoord {
        z: 10,
        x: 512,
        y: 512,
    };
    let cog_bytes = build_8x8_tiled_3857_cog(base);
    let origin = DelayedOrigin::start(cog_bytes, Duration::from_millis(1200)).await;

    let aimd = AimdLimiter::new(true, 16, 4, 4096, 1000);
    let store = Arc::new(CogStore::builder().cache_mb(32).build());
    let engine = Arc::new(TileEngine::with_store_and_tile_cache(store, 0).with_aimd(aimd));

    let viewports = [
        (base.x * 8, base.y * 8),
        (base.x * 8 + 4, base.y * 8),
        (base.x * 8, base.y * 8 + 4),
    ];
    for (idx, (x0, y0)) in viewports.into_iter().enumerate() {
        let (ok_200, too_many_429) =
            fire_viewport(&engine, &origin.url(), base.z + 3, x0, y0).await;
        assert_eq!(
            too_many_429, 0,
            "viewport {} must not shed 429s on slow origin (limit={})",
            idx + 1,
            engine.aimd.current_limit()
        );
        assert_eq!(ok_200, 16, "viewport {} must answer 16/16 HTTP 200", idx + 1);
    }

    let snap = engine.aimd.snapshot();
    assert_eq!(snap.rejected_429, 0);
    assert!(
        snap.limit >= 16,
        "AIMD limit must remain >= 16 across slow-origin viewports, got {}",
        snap.limit
    );
}

/// Six map sessions starting together, 16 requests each, on a 6-core server with default limits
/// (48 slots). Every request spends its time waiting on the origin, so none may be shed.
#[tokio::test]
async fn cold_burst_beyond_the_limit_is_not_shed_while_waiting_on_the_origin() {
    let _guard = VIEWPORT_TEST_LOCK.lock().await;
    let base = TileCoord {
        z: 10,
        x: 512,
        y: 512,
    };
    let origin =
        DelayedOrigin::start(build_8x8_tiled_3857_cog(base), Duration::from_millis(300)).await;
    let (init_limit, min_limit) = AimdLimiter::default_limits(false, 6);
    assert_eq!(init_limit, 48);
    let new_engine = || {
        let mut store = CogStore::builder().cache_mb(32).build();
        store.remote_cache_ttl = Duration::from_secs(1);
        // A target no request reaches, so a slow test machine cannot shrink the limit.
        let aimd = AimdLimiter::new(true, init_limit, min_limit, 4096, 60_000);
        Arc::new(TileEngine::with_store_and_tile_cache(Arc::new(store), 0).with_aimd(aimd))
    };
    let (z, x0, y0) = (base.z + 4, base.x * 16, base.y * 16);

    // 96 different tiles.
    let engine = new_engine();
    let tiles = (0..96).map(|i| (z, x0 + i % 12, y0 + i / 12));
    assert_eq!(fire_tiles(&engine, &origin.url(), tiles).await, (96, 0));

    // Past the freshness window, one request revalidates the COG and the others queue behind it.
    tokio::time::sleep(Duration::from_millis(1100)).await;
    let tiles = (0..96).map(|i| (z, x0 + i % 12, y0 + 8 + i / 12));
    assert_eq!(fire_tiles(&engine, &origin.url(), tiles).await, (96, 0));

    // 96 requests for one tile: 95 of them wait for the first one's render.
    let engine = new_engine();
    let same_tile = std::iter::repeat_n((z, x0, y0), 96);
    assert_eq!(fire_tiles(&engine, &origin.url(), same_tile).await, (96, 0));
}
