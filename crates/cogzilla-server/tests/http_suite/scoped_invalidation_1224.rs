//! Regression tests for GitHub issue #1224:
//! Invalidating one URI must evict only that URI's cached tiles, handle, CRS model,
//! auto-rescale stats, GPU slabs, and decoded/raw blocks — never flushing unrelated
//! URIs from the tile cache or leaking orphaned blocks in the block cache.

use crate::common;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::time::Duration;

use cogzilla_api::TileEngine;
use cogzilla_io::CogStore;
use cogzilla_io::test_http::{MockHttpServer, MockResponse};
use cogzilla_proj::{TileCoord, tile_bounds_3857};
use common::{GeoTiffBuilder, MockHttpRangeServer, get, parse_u8_npy_band0};
use hyper::StatusCode;
use tokio::sync::Semaphore;

fn build_tiled_3857_cog(base_tile: TileCoord, dim: u32, tile_dim: u32, val: u8) -> Vec<u8> {
    let [min_x, min_y, max_x, max_y] = tile_bounds_3857(base_tile).to_array();
    let n_tiles = ((dim / tile_dim) * (dim / tile_dim)) as usize;
    let tile_px = (tile_dim * tile_dim) as usize;
    let blocks = vec![vec![val; tile_px]; n_tiles];
    GeoTiffBuilder::new(dim, dim)
        .geo_bbox(3857, [min_x, min_y, max_x, max_y])
        .tiled(tile_dim, tile_dim)
        .compression(1)
        .tiles_bytes(blocks)
        .build()
}

/// Issue #1224:
/// - COG A is served over HTTP without ETag/Last-Modified (validator-less) with a short TTL.
/// - COG B and COG C are served over HTTP with strong ETags.
/// - Repeated TTL expirations on COG A must NOT evict COG B's or COG C's cached tiles,
///   and must NOT leak orphaned COG A blocks in `BlockCache`.
/// - Overwriting COG B must still invalidate COG B's cached tiles without evicting COG C.
#[tokio::test]
async fn validatorless_uri_invalidation_preserves_unrelated_tiles_and_bounds_block_cache_1224() {
    let srv = MockHttpRangeServer::start().await;
    let base = TileCoord::new(10, 163, 395);

    // 2x2 grid of 256x256 uncompressed tiles (256 KiB total decoded blocks per COG).
    let cog_a = build_tiled_3857_cog(base, 512, 256, 42);
    let cog_b_v1 = build_tiled_3857_cog(base, 512, 256, 111);
    let cog_b_v2 = build_tiled_3857_cog(base, 512, 256, 222);
    let cog_c = build_tiled_3857_cog(base, 512, 256, 77);

    // Empty etag => MockHttpRangeServer omits ETag (validator-less HTTP source).
    let url_a = srv.put("/a.tif", cog_a, "").await;
    let url_b = srv.put("/b.tif", cog_b_v1, "\"b-v1\"").await;
    let url_c = srv.put("/c.tif", cog_c, "\"c-v1\"").await;

    let mut store = CogStore::builder().cache_mb(32).build();
    store.remote_cache_ttl = Duration::from_millis(250);
    let engine = Arc::new(TileEngine::with_store_and_tile_cache(
        Arc::new(store),
        32 * 1024 * 1024,
    ));

    let tile_a = format!("/cog/tiles/WebMercatorQuad/11/326/790.npy?url={url_a}");
    let tile_b = format!("/cog/tiles/WebMercatorQuad/11/326/790.npy?url={url_b}");
    let tile_b_other = format!("/cog/tiles/WebMercatorQuad/11/327/791.npy?url={url_b}");
    let tile_c = format!("/cog/tiles/WebMercatorQuad/11/326/790.npy?url={url_c}");

    // Warm A, B, and C.
    let ra = get(&engine, &tile_a).await;
    assert_eq!(ra.status, StatusCode::OK);
    assert!(parse_u8_npy_band0(&ra.body).iter().all(|&p| p == 42));

    let rb = get(&engine, &tile_b).await;
    assert_eq!(rb.status, StatusCode::OK);
    assert!(parse_u8_npy_band0(&rb.body).iter().all(|&p| p == 111));

    let rc = get(&engine, &tile_c).await;
    assert_eq!(rc.status, StatusCode::OK);
    assert!(parse_u8_npy_band0(&rc.body).iter().all(|&p| p == 77));

    let baseline_block_bytes = engine.store.cache.current_bytes();
    assert!(
        baseline_block_bytes > 0,
        "expected warmed blocks in BlockCache"
    );

    // Clear upstream request log and expire validator-less COG A 5 times in a row.
    srv.stats.reset();
    for round in 0..5 {
        tokio::time::sleep(Duration::from_millis(300)).await;

        // Re-requesting COG A triggers TTL expiry -> validator-less invalidation -> reopen.
        let ra_i = get(&engine, &tile_a).await;
        assert_eq!(ra_i.status, StatusCode::OK);
        assert!(parse_u8_npy_band0(&ra_i.body).iter().all(|&p| p == 42));

        // COG B must remain a 100% TileCache hit (hits +1, misses +0, zero range GETs).
        let hits_before = engine
            .tile_cache
            .hits
            .load(std::sync::atomic::Ordering::Relaxed);
        let misses_before = engine
            .tile_cache
            .misses
            .load(std::sync::atomic::Ordering::Relaxed);
        let rb_i = get(&engine, &tile_b).await;
        assert_eq!(rb_i.status, StatusCode::OK);
        assert!(parse_u8_npy_band0(&rb_i.body).iter().all(|&p| p == 111));
        assert_eq!(
            engine
                .tile_cache
                .hits
                .load(std::sync::atomic::Ordering::Relaxed),
            hits_before + 1,
            "round {round}: validator-less invalidation of /a.tif must not evict /b.tif from TileCache"
        );
        assert_eq!(
            engine
                .tile_cache
                .misses
                .load(std::sync::atomic::Ordering::Relaxed),
            misses_before,
            "round {round}: /b.tif must not suffer a TileCache miss"
        );
    }

    // BlockCache must NOT accumulate orphaned blocks from the 5 old dataset_ids of COG A.
    let after_block_bytes = engine.store.cache.current_bytes();
    assert!(
        after_block_bytes <= baseline_block_bytes,
        "BlockCache leaked orphaned blocks across validator-less invalidations: before={baseline_block_bytes}, after={after_block_bytes}"
    );

    // Overwrite COG B with v2. Request an uncached tile of B after TTL to trigger
    // revalidation of B, then verify B's previously cached tile serves v2 while C stays cached.
    srv.stats.reset();
    srv.put("/b.tif", cog_b_v2, "\"b-v2\"").await;
    tokio::time::sleep(Duration::from_millis(300)).await;

    let rb_other = get(&engine, &tile_b_other).await;
    assert_eq!(rb_other.status, StatusCode::OK);
    assert!(
        parse_u8_npy_band0(&rb_other.body).iter().all(|&p| p == 222),
        "new tile of overwritten /b.tif must serve v2"
    );

    let rb_seen = get(&engine, &tile_b).await;
    assert_eq!(rb_seen.status, StatusCode::OK);
    assert!(
        parse_u8_npy_band0(&rb_seen.body).iter().all(|&p| p == 222),
        "previously cached tile of overwritten /b.tif must be evicted and serve v2"
    );

    // COG C must still be a TileCache hit (hits +1, misses +0).
    let c_hits_before = engine
        .tile_cache
        .hits
        .load(std::sync::atomic::Ordering::Relaxed);
    let c_misses_before = engine
        .tile_cache
        .misses
        .load(std::sync::atomic::Ordering::Relaxed);
    let rc2 = get(&engine, &tile_c).await;
    assert_eq!(rc2.status, StatusCode::OK);
    assert!(parse_u8_npy_band0(&rc2.body).iter().all(|&p| p == 77));
    assert_eq!(
        engine
            .tile_cache
            .hits
            .load(std::sync::atomic::Ordering::Relaxed),
        c_hits_before + 1,
        "invalidation of /b.tif must not evict unrelated /c.tif from TileCache"
    );
    assert_eq!(
        engine
            .tile_cache
            .misses
            .load(std::sync::atomic::Ordering::Relaxed),
        c_misses_before,
        "/c.tif must not suffer a TileCache miss when /b.tif is invalidated"
    );

    srv.abort();
}

/// Scoped invalidation must drop the auto-rescale sketches of the invalidated source. A
/// validator-less source is reopened under a new id at every TTL expiry, so without this each
/// expiry leaves one more sketch (up to 512 KiB) behind.
#[tokio::test]
async fn scoped_invalidation_drops_auto_rescale_sketches_of_the_source() {
    let srv = MockHttpRangeServer::start().await;
    let base = TileCoord::new(10, 163, 395);
    // Empty etag => validator-less HTTP source.
    let url_a = srv
        .put("/a.tif", build_tiled_3857_cog(base, 512, 256, 42), "")
        .await;
    let mut store = CogStore::builder().cache_mb(32).build();
    store.remote_cache_ttl = Duration::from_millis(250);
    let engine = Arc::new(TileEngine::with_store_and_tile_cache(
        Arc::new(store),
        32 * 1024 * 1024,
    ));
    let tile = format!("/cog/tiles/WebMercatorQuad/11/326/790.png?url={url_a}&rescale=auto");

    let mut counts = Vec::new();
    let mut epochs = Vec::new();
    for round in 0..6 {
        if round > 0 {
            tokio::time::sleep(Duration::from_millis(300)).await;
        }
        let r = get(&engine, &tile).await;
        assert_eq!(r.status, StatusCode::OK);
        counts.push(engine.auto_rescale_cache.len());
        epochs.push(
            engine
                .store
                .invalidation_epoch
                .load(std::sync::atomic::Ordering::Acquire),
        );
    }
    assert_eq!(
        counts,
        vec![1; 6],
        "auto-rescale sketches accumulate across TTL expiries"
    );
    for w in epochs.windows(2) {
        assert!(
            w[1] > w[0],
            "expected store invalidation_epoch to advance on each TTL expiry, got {epochs:?}"
        );
    }
    srv.abort();
}

/// A cached tile whose request spelled a query key with a percent-escape (`%75rl=` is `url=`)
/// must still be evicted when its source is overwritten.
#[tokio::test]
async fn overwritten_source_evicts_tile_requested_with_escaped_key() {
    let srv = MockHttpRangeServer::start().await;
    let base = TileCoord::new(10, 163, 395);
    let url_b = srv
        .put(
            "/b.tif",
            build_tiled_3857_cog(base, 512, 256, 111),
            "\"b-v1\"",
        )
        .await;

    let mut store = CogStore::builder().cache_mb(32).build();
    store.remote_cache_ttl = Duration::from_millis(250);
    let engine = Arc::new(TileEngine::with_store_and_tile_cache(
        Arc::new(store),
        32 * 1024 * 1024,
    ));

    // `foo_url` is ignored by the request parser but looks like a source parameter to the
    // tile cache's key scan, which is what used to hide the escaped `url` key from it.
    let tile = format!("/cog/tiles/WebMercatorQuad/11/326/790.npy?%75rl={url_b}&foo_url=x");
    let other = format!("/cog/tiles/WebMercatorQuad/11/327/791.npy?url={url_b}");

    let r1 = get(&engine, &tile).await;
    assert_eq!(r1.status, StatusCode::OK);
    assert!(parse_u8_npy_band0(&r1.body).iter().all(|&p| p == 111));

    srv.put(
        "/b.tif",
        build_tiled_3857_cog(base, 512, 256, 222),
        "\"b-v2\"",
    )
    .await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    // A request for the source after the TTL notices the change and invalidates it.
    let r_other = get(&engine, &other).await;
    assert!(parse_u8_npy_band0(&r_other.body).iter().all(|&p| p == 222));

    let r2 = get(&engine, &tile).await;
    assert_eq!(r2.status, StatusCode::OK);
    assert!(
        parse_u8_npy_band0(&r2.body).iter().all(|&p| p == 222),
        "stale tile served after the source was overwritten"
    );
    srv.abort();
}

/// Issue #2773: the `/datasets/{id}/tiles/...` route resolves the dataset (which may advance
/// the store epoch on a replaced local COG) after the router's pre-dispatch epoch sync, so it
/// must re-sync before the encoded-cache lookup. Otherwise the first request after
/// replacement serves stale pixels or a false `304`.
#[tokio::test]
async fn scoped_invalidation_datasets_route_first_request_after_local_replace_2773() {
    use std::time::SystemTime;

    let dir = common::TempDir::new("datasets_replace_2773");
    let tile = TileCoord::new(10, 163, 395);
    let path = dir.join("d.tif");
    std::fs::write(&path, build_tiled_3857_cog(tile, 256, 256, 11)).unwrap();

    let store = Arc::new(CogStore::new(16 * 1024 * 1024));
    let engine = Arc::new(TileEngine::with_store_and_tile_cache(
        store,
        4 * 1024 * 1024,
    ));
    engine.store.register_local("d", &path).unwrap();
    let uri = format!(
        "/datasets/d/tiles/WebMercatorQuad/{}/{}/{}.png",
        tile.z, tile.x, tile.y
    );
    let px_all = |r: &common::TestResp, v: u8| {
        let (_, _, rgba) = common::decode_png_rgba(&r.body);
        rgba.chunks_exact(4).all(|px| px[0] == v && px[3] == 255)
    };
    let etag = |r: &common::TestResp| r.headers["etag"].to_str().unwrap().to_string();
    let replace = |val: u8, ahead: u64| {
        std::fs::write(&path, build_tiled_3857_cog(tile, 256, 256, val)).unwrap();
        std::fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(SystemTime::now() + Duration::from_secs(ahead))
            .unwrap();
    };

    let r1 = get(&engine, &uri).await;
    assert_eq!(r1.status, StatusCode::OK);
    assert!(px_all(&r1, 11));
    let etag1 = etag(&r1);
    let r1_warm = common::get_hdrs(&engine, &uri, &[("if-none-match", &etag1)]).await;
    assert_eq!(
        r1_warm.status,
        StatusCode::NOT_MODIFIED,
        "tile should be warm in TileCache before replacement"
    );

    // Conditional request with the old ETag is the very first request after replacement.
    replace(22, 2);
    let r2 = common::get_hdrs(&engine, &uri, &[("if-none-match", &etag1)]).await;
    assert_eq!(
        r2.status,
        StatusCode::OK,
        "false 304 after local COG replacement"
    );
    assert!(px_all(&r2, 22));
    assert_ne!(etag(&r2), etag1);

    // Unconditional first request after another replacement serves new pixels; the new
    // ETag then revalidates.
    replace(33, 4);
    let r3 = get(&engine, &uri).await;
    assert_eq!(r3.status, StatusCode::OK);
    assert!(px_all(&r3, 33), "stale pixels after local COG replacement");
    let etag3 = etag(&r3);
    let r4 = common::get_hdrs(&engine, &uri, &[("if-none-match", &etag3)]).await;
    assert_eq!(r4.status, StatusCode::NOT_MODIFIED);
}

/// Origin for issue #3480: serves fixed files and can hold the next block read of `/a.tif`.
struct GatedOrigin {
    server: MockHttpServer,
    /// `/a.tif` holds 42 in generation 1 and 99 in generation 2.
    generation: Arc<AtomicU8>,
    armed: Arc<AtomicBool>,
    entered: Arc<Semaphore>,
    release: Arc<Semaphore>,
}

impl GatedOrigin {
    /// `/a.tif` has a strong ETag; `/b.tif` has no validator, so it expires on every check when
    /// the TTL is zero; `/item.json` is a STAC item whose only asset is `/a.tif`.
    async fn start(base: TileCoord) -> Self {
        let armed = Arc::new(AtomicBool::new(false));
        let (entered, release) = (Arc::new(Semaphore::new(0)), Arc::new(Semaphore::new(0)));
        let generation = Arc::new(AtomicU8::new(1));
        let cogs_a = Arc::new([42, 99].map(|val| build_tiled_3857_cog(base, 512, 256, val)));
        let cog_b = Arc::new(build_tiled_3857_cog(base, 512, 256, 77));
        let item = serde_json::json!({
            "type": "Feature",
            "stac_version": "1.0.0",
            "id": "item",
            "geometry": null,
            "bbox": [-180.0, -85.0, 180.0, 85.0],
            "properties": { "datetime": "2025-01-01T00:00:00Z" },
            "assets": {
                "visual": { "href": "./a.tif", "type": "image/tiff; application=geotiff" }
            }
        })
        .to_string();
        let server = MockHttpServer::spawn_async({
            let (armed, entered, release) = (armed.clone(), entered.clone(), release.clone());
            let generation = generation.clone();
            move |req| {
                let (armed, entered, release) = (armed.clone(), entered.clone(), release.clone());
                let (cogs_a, cog_b, item) = (cogs_a.clone(), cog_b.clone(), item.clone());
                // Read before the gate, so a held response keeps its original bytes.
                let generation = generation.load(Ordering::SeqCst);
                async move {
                    match req.path.as_str() {
                        "/a.tif" => {
                            let cog_a = &cogs_a[usize::from(generation) - 1];
                            let etag = format!("\"a-v{generation}\"");
                            if req.header("if-none-match") == Some(etag.as_str()) {
                                return MockResponse::status(304, []).header("ETag", etag);
                            }
                            let is_block = req
                                .range_span(cog_a.len())
                                .is_some_and(|(start, _)| start > 0);
                            if is_block && armed.swap(false, Ordering::SeqCst) {
                                entered.add_permits(1);
                                release.acquire().await.unwrap().forget();
                            }
                            MockResponse::range_bytes(&req, cog_a).header("ETag", etag)
                        }
                        "/b.tif" => MockResponse::range_bytes(&req, &cog_b),
                        "/item.json" => MockResponse::ok(item),
                        _ => MockResponse::status(404, []),
                    }
                }
            }
        })
        .await;
        Self {
            server,
            generation,
            armed,
            entered,
            release,
        }
    }

    fn url(&self, path: &str) -> String {
        format!("{}{path}", self.server.url())
    }
}

fn zero_ttl_engine() -> Arc<TileEngine> {
    let mut store = CogStore::builder().cache_mb(32).build();
    store.remote_cache_ttl = Duration::ZERO;
    Arc::new(TileEngine::with_store_and_tile_cache(
        Arc::new(store),
        32 * 1024 * 1024,
    ))
}

async fn get_42(engine: &Arc<TileEngine>, tile: &str) {
    let r = get(engine, tile).await;
    assert_eq!(r.status, StatusCode::OK, "{tile}");
    assert!(parse_u8_npy_band0(&r.body).iter().all(|&p| p == 42));
}

/// Issue #3480: a tile cached by a route other than `/cog/` survives invalidation of a COG it
/// never read, and is still evicted with its manifest or with any of its assets.
#[tokio::test]
async fn scoped_invalidation_keeps_multi_source_tiles_that_never_read_the_uri_3480() {
    let origin = GatedOrigin::start(TileCoord::new(10, 163, 395)).await;
    let (url_a, url_b, item) = (
        origin.url("/a.tif"),
        origin.url("/b.tif"),
        origin.url("/item.json"),
    );
    let engine = zero_ttl_engine();
    let hits = || engine.tile_cache.hits.load(Ordering::Relaxed);
    let zxy = "WebMercatorQuad/11/326/790.npy";
    let tile_b = format!("/cog/tiles/{zxy}?url={url_b}");

    for (tile, sources) in [
        (
            format!("/stac/tiles/{zxy}?url={item}&assets=visual"),
            vec![&item, &url_a],
        ),
        (format!("/mosaic/tiles/{zxy}?url={url_a}"), vec![&url_a]),
    ] {
        get_42(&engine, &tile).await;

        // Each request for B finds it expired and, for want of a validator, invalidates it.
        for _ in 0..2 {
            assert_eq!(get(&engine, &tile_b).await.status, StatusCode::OK);
        }
        let before = hits();
        get_42(&engine, &tile).await;
        assert_eq!(hits(), before + 1, "expiry of /b.tif evicted {tile}");

        for source in sources {
            engine.store.invalidate_uri(source, None);
            let before = hits();
            get_42(&engine, &tile).await;
            assert_eq!(hits(), before, "{tile} outlived its source {source}");
            get_42(&engine, &tile).await;
            assert_eq!(hits(), before + 1, "{tile} is cached again");
        }
    }
}

/// Issue #3480: the same scoping applies to a STAC render that is still in flight.
#[tokio::test]
async fn scoped_invalidation_only_detaches_stac_renders_that_read_the_uri_3480() {
    let origin = GatedOrigin::start(TileCoord::new(10, 163, 395)).await;
    let (url_a, url_b, item) = (
        origin.url("/a.tif"),
        origin.url("/b.tif"),
        origin.url("/item.json"),
    );
    let tile = format!("/stac/tiles/WebMercatorQuad/11/326/790.npy?url={item}&assets=visual");

    for (invalidated, retained) in [(&url_b, true), (&item, false), (&url_a, false)] {
        // One coalesced read caches all of `/a.tif`, so only a cold engine reaches the gate.
        let engine = zero_ttl_engine();
        origin.armed.store(true, Ordering::SeqCst);
        let render = tokio::spawn({
            let (engine, tile) = (engine.clone(), tile.clone());
            async move { get_42(&engine, &tile).await }
        });
        tokio::time::timeout(Duration::from_secs(5), origin.entered.acquire())
            .await
            .expect("render reached the origin")
            .unwrap()
            .forget();

        engine.store.invalidate_uri(invalidated, None);
        engine.sync_tile_cache_epoch();
        origin.release.add_permits(1);
        render.await.unwrap();

        let before = engine.tile_cache.hits.load(Ordering::Relaxed);
        get_42(&engine, &tile).await;
        assert_eq!(
            engine.tile_cache.hits.load(Ordering::Relaxed) - before,
            u64::from(retained),
            "in-flight STAC render after invalidating {invalidated}"
        );
    }
}

/// Issue #3480: a STAC render of generation A that finishes after generation B was cached must
/// not replace it, nor revive generation A's ETag.
#[tokio::test]
async fn scoped_invalidation_late_stac_render_cannot_replace_newer_tile_3480() {
    let origin = GatedOrigin::start(TileCoord::new(10, 163, 395)).await;
    let (url_a, item) = (origin.url("/a.tif"), origin.url("/item.json"));
    let engine = zero_ttl_engine();
    let tile = format!("/stac/tiles/WebMercatorQuad/11/326/790.npy?url={item}&assets=visual");
    let holds = |body: &[u8], val| parse_u8_npy_band0(body).iter().all(|&p| p == val);

    origin.armed.store(true, Ordering::SeqCst);
    let stale = tokio::spawn({
        let (engine, tile) = (engine.clone(), tile.clone());
        async move { get(&engine, &tile).await }
    });
    tokio::time::timeout(Duration::from_secs(5), origin.entered.acquire())
        .await
        .expect("render reached the origin")
        .unwrap()
        .forget();

    origin.generation.store(2, Ordering::SeqCst);
    engine.store.invalidate_uri(&url_a, None);
    let newer = get(&engine, &tile).await;
    assert_eq!(newer.status, StatusCode::OK);
    assert!(holds(&newer.body, 99));

    origin.release.add_permits(1);
    let stale = stale.await.unwrap();
    assert_eq!(stale.status, StatusCode::OK);
    assert!(holds(&stale.body, 42), "the held render reads generation A");
    let (etag_a, etag_b) = (
        stale.headers["etag"].to_str().unwrap(),
        newer.headers["etag"].to_str().unwrap(),
    );
    assert_ne!(etag_a, etag_b);

    let hits = engine.tile_cache.hits.load(Ordering::Relaxed);
    let current = common::get_hdrs(&engine, &tile, &[("if-none-match", etag_a)]).await;
    assert_eq!(current.status, StatusCode::OK);
    assert!(holds(&current.body, 99));
    let unchanged = common::get_hdrs(&engine, &tile, &[("if-none-match", etag_b)]).await;
    assert_eq!(unchanged.status, StatusCode::NOT_MODIFIED);
    assert_eq!(engine.tile_cache.hits.load(Ordering::Relaxed), hits + 2);
}
