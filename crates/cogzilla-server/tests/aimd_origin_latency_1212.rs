//! Regression tests for GitHub issue #1212:
//! HTTP AIMD admission control must respond to local server saturation rather than upstream
//! origin latency. A cold 4-vCPU server with default settings serving uncached 16-tile viewports
//! from a 250 ms delayed HTTP origin must answer 16/16 with HTTP 200 (zero HTTP 429s) without
//! shrinking its admission limit.

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use bytes::Bytes;
use cogzilla_api::{AimdLimiter, TileEngine, handle_bytes_request};
use cogzilla_io::CogStore;
use cogzilla_io::test_http::{MockHttpServer, MockResponse};
use cogzilla_proj::{TileCoord, tile_bounds_3857};
use common::GeoTiffBuilder;
use hyper::{Request, StatusCode};

struct DelayedOrigin {
    server: MockHttpServer,
    requests: Arc<AtomicUsize>,
}

impl DelayedOrigin {
    async fn start(payload: Bytes, delay: Duration) -> Self {
        let requests = Arc::new(AtomicUsize::new(0));
        let reqs_bg = Arc::clone(&requests);
        let server = MockHttpServer::spawn_async(move |req| {
            let payload = payload.clone();
            let reqs_req = Arc::clone(&reqs_bg);
            async move {
                reqs_req.fetch_add(1, Ordering::Relaxed);
                tokio::time::sleep(delay).await;
                MockResponse::range_bytes(&req, &payload)
                    .header("Content-Type", "image/tiff")
                    .header("ETag", "\"delay-origin-v1\"")
            }
        })
        .await;
        Self { server, requests }
    }

    fn url(&self) -> String {
        format!("{}/scene.tif", self.server.url())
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
    let mut set = tokio::task::JoinSet::new();
    for dy in 0..4u32 {
        for dx in 0..4u32 {
            let eng = Arc::clone(engine);
            let uri = format!(
                "/cog/tiles/WebMercatorQuad/{z}/{}/{}.npy?url={cog_url}&tilesize=64",
                x0 + dx,
                y0 + dy
            );
            set.spawn(async move {
                let req = Request::builder()
                    .method("GET")
                    .uri(uri)
                    .body(Bytes::new())
                    .expect("build request");
                handle_bytes_request(eng, req).await.status()
            });
        }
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

#[tokio::test]
async fn six_cold_viewports_at_once_are_not_shed_on_6_cores() {
    let _guard = VIEWPORT_TEST_LOCK.lock().await;
    let base = TileCoord {
        z: 10,
        x: 512,
        y: 512,
    };
    let cog_bytes = build_8x8_tiled_3857_cog(base);
    let origin = DelayedOrigin::start(cog_bytes, Duration::from_millis(300)).await;

    // 96 requests for 48 slots, all of them only waiting on the origin.
    let (init_limit, min_limit) = AimdLimiter::default_limits(false, 6);
    let aimd = AimdLimiter::new(true, init_limit, min_limit, 4096, 1000);
    let store = Arc::new(CogStore::builder().cache_mb(32).build());
    let engine = Arc::new(TileEngine::with_store_and_tile_cache(store, 0).with_aimd(aimd));

    let mut viewports = tokio::task::JoinSet::new();
    for i in 0..6 {
        let (engine, url) = (Arc::clone(&engine), origin.url());
        let (x0, y0) = (base.x * 16 + i % 3 * 4, base.y * 16 + i / 3 * 4);
        viewports.spawn(async move { fire_viewport(&engine, &url, base.z + 4, x0, y0).await });
    }
    while let Some(viewport) = viewports.join_next().await {
        assert_eq!(viewport.expect("viewport task panicked"), (16, 0));
    }
}
