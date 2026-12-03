//! Empirical Oracle #3: End-to-end cache/generation linearizability under in-flight mutation.
//!
//! Traces real bytes from a versioned HTTP/1.1 range server through `CogStore` -> `BlockCache` ->
//! `TileCache` -> conditional `If-None-Match` GETs under deterministic channel barriers (zero
//! sleeps or TTL races):
//! 1. Schedule A (Mid-range-read origin swap -> `412 Precondition Failed`):
//!    Pauses a range GET for Generation A at a barrier, swaps the origin to Generation B, releases
//!    the barrier so the origin returns `412`, and verifies the server revalidates cleanly and
//!    returns 100% Generation B pixels (never a torn A+B mix).
//! 2. Schedule B (Detached in-flight tile render vs scoped invalidation + `If-None-Match`):
//!    Pauses a cold render of Generation A mid-flight, swaps origin to Generation B, triggers
//!    scoped invalidation (`store.invalidate_uri` + `tile_cache.evict_uris`), renders Generation B,
//!    then releases Generation A's stale render. Asserts A never clobbers B, `If-None-Match: A`
//!    returns `200 OK` with Generation B pixels, and `If-None-Match: B` returns `304 Not Modified`
//!    from a genuine warm `TileCache` hit.

use crate::common;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use cogzilla_api::TileEngine;
use cogzilla_io::CogStore;
use cogzilla_proj::{TileCoord, tile_bounds_3857};
use common::{GeoTiffBuilder, get, get_hdrs};
use hyper::StatusCode;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::{Mutex, Notify, RwLock};

fn build_gen_cog(base_tile: TileCoord, gen_base: u8, tile_dim: u32) -> Vec<u8> {
    let (min_x, min_y, max_x, max_y) = tile_bounds_3857(base_tile);
    let tiles_per_side = 1024 / tile_dim;
    let total_tiles = (tiles_per_side * tiles_per_side) as usize;
    let tile_px = (tile_dim * tile_dim) as usize;
    // Different tile_dim (256 vs 512) gives Gen A and Gen B distinct TIFF layouts and byte
    // offsets, so a torn header-A / data-B read can never accidentally match a clean Gen B read.
    // Assign the bottom-right tile `gen_base + 15` regardless of layout so `(12, 655, 1583)` has
    // deterministic expected value `25` (Gen A) vs `55` (Gen B).
    let blocks: Vec<Vec<u8>> = (0..total_tiles)
        .map(|i| {
            let v = if i + 1 == total_tiles {
                gen_base + 15
            } else {
                gen_base + (i as u8)
            };
            vec![v; tile_px]
        })
        .collect();
    GeoTiffBuilder::new(1024, 1024)
        .geo_bbox(3857, [min_x, min_y, max_x, max_y])
        .tiled(tile_dim, tile_dim)
        .compression(1)
        .tiles_bytes(blocks)
        .build()
}

fn parse_u8_npy_band0(npy: &[u8]) -> Vec<u8> {
    assert!(npy.len() >= 10 && &npy[..6] == b"\x93NUMPY", "invalid .npy magic");
    let hdr_len = usize::from(u16::from_le_bytes([npy[8], npy[9]]));
    let body = &npy[10 + hdr_len..];
    assert_eq!(body.len() % 2, 0, "expected (2, H, W) band+mask body");
    body[..body.len() / 2].to_vec()
}

struct BarrierGate {
    /// Only pause Range requests matching this byte offset threshold (skips header reads).
    min_range_start: u64,
    /// When `true`, snapshot origin bytes *before* pausing so a released stale reader actually
    /// receives Generation A bytes after origin swaps to Generation B (Schedule 2).
    snapshot_before_pause: bool,
    armed: Mutex<bool>,
    entered: Notify,
    release: Notify,
}

impl BarrierGate {
    fn new(min_range_start: u64, snapshot_before_pause: bool) -> Arc<Self> {
        Arc::new(Self {
            min_range_start,
            snapshot_before_pause,
            armed: Mutex::new(false),
            entered: Notify::new(),
            release: Notify::new(),
        })
    }

    async fn arm(&self) {
        *self.armed.lock().await = true;
    }

    async fn wait_entered(&self) {
        tokio::time::timeout(std::time::Duration::from_secs(5), self.entered.notified())
            .await
            .expect("timed out waiting for BarrierRangeServer gate to be entered");
    }

    fn release_one(&self) {
        self.release.notify_one();
    }
}

struct VersionedOrigin {
    data: Vec<u8>,
    etag: String,
}

struct BarrierRangeServer {
    url: String,
    origin: Arc<RwLock<VersionedOrigin>>,
    gate: Arc<BarrierGate>,
    status_412_count: Arc<AtomicU64>,
    handle: tokio::task::JoinHandle<()>,
}

impl BarrierRangeServer {
    async fn start(
        initial_data: Vec<u8>,
        initial_etag: &str,
        min_range_start: u64,
        snapshot_before_pause: bool,
    ) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let origin = Arc::new(RwLock::new(VersionedOrigin {
            data: initial_data,
            etag: initial_etag.to_string(),
        }));
        let gate = BarrierGate::new(min_range_start, snapshot_before_pause);
        let status_412_count = Arc::new(AtomicU64::new(0));

        let origin_c = Arc::clone(&origin);
        let gate_c = Arc::clone(&gate);
        let c412 = Arc::clone(&status_412_count);

        let handle = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let origin_s = Arc::clone(&origin_c);
                let gate_s = Arc::clone(&gate_c);
                let c412_s = Arc::clone(&c412);
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 8192];
                    let Ok(n) = sock.read(&mut buf).await else {
                        return;
                    };
                    if n == 0 {
                        return;
                    }
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let mut method = "GET";
                    let mut range: Option<(u64, u64)> = None;
                    let mut if_match: Option<String> = None;
                    for (idx, line) in req.lines().enumerate() {
                        if idx == 0 {
                            if let Some(m) = line.split_whitespace().next() {
                                method = m;
                            }
                        } else if let Some((k, v)) = line.split_once(':') {
                            let kl = k.trim().to_ascii_lowercase();
                            let vv = v.trim();
                            if kl == "range"
                                && let Some(spec) = vv.strip_prefix("bytes=")
                                && let Some((s, e)) = spec.split_once('-')
                                && let (Ok(sv), Ok(ev)) = (s.parse::<u64>(), e.parse::<u64>())
                            {
                                range = Some((sv, ev));
                            } else if kl == "if-match" {
                                if_match = Some(vv.to_string());
                            }
                        }
                    }

                    // Optionally snapshot origin bytes before pausing (Schedule 2: stale reader
                    // holds Gen A bytes in flight while origin swaps to Gen B).
                    let pre_snap = if gate_s.snapshot_before_pause {
                        let g = origin_s.read().await;
                        Some((g.data.clone(), g.etag.clone()))
                    } else {
                        None
                    };

                    // Pause deterministically if armed and this is a data-block Range read.
                    if let Some((start, _)) = range
                        && start >= gate_s.min_range_start
                    {
                        let should_pause = {
                            let mut armed = gate_s.armed.lock().await;
                            if *armed {
                                *armed = false;
                                true
                            } else {
                                false
                            }
                        };
                        if should_pause {
                            gate_s.entered.notify_one();
                            gate_s.release.notified().await;
                        }
                    }

                    let (data_owned, etag) = if let Some(snap) = pre_snap {
                        snap
                    } else {
                        let guard = origin_s.read().await;
                        (guard.data.clone(), guard.etag.clone())
                    };
                    let total = data_owned.len() as u64;

                    // Enforce strong `If-Match` precondition -> 412 on generation mismatch!
                    if let Some(im) = if_match.as_deref()
                        && im != "*"
                        && im != etag
                    {
                        c412_s.fetch_add(1, Ordering::Relaxed);
                        let resp = format!(
                            "HTTP/1.1 412 Precondition Failed\r\nETag: {etag}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        );
                        let _ = sock.write_all(resp.as_bytes()).await;
                        return;
                    }

                    if method == "HEAD" {
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {total}\r\nAccept-Ranges: bytes\r\nETag: {etag}\r\nConnection: close\r\n\r\n"
                        );
                        let _ = sock.write_all(resp.as_bytes()).await;
                        return;
                    }

                    if let Some((s, e)) = range {
                        let end = e.min(total.saturating_sub(1));
                        let slice = &data_owned[s as usize..=end as usize];
                        let hdr = format!(
                            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {s}-{end}/{total}\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\nETag: {etag}\r\nConnection: close\r\n\r\n",
                            slice.len()
                        );
                        let _ = sock.write_all(hdr.as_bytes()).await;
                        let _ = sock.write_all(slice).await;
                    } else {
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {total}\r\nAccept-Ranges: bytes\r\nETag: {etag}\r\nConnection: close\r\n\r\n"
                        );
                        let _ = sock.write_all(hdr.as_bytes()).await;
                        let _ = sock.write_all(&data_owned).await;
                    }
                });
            }
        });

        Self {
            url: format!("http://{addr}/gen.tif"),
            origin,
            gate,
            status_412_count,
            handle,
        }
    }

    async fn swap(&self, new_data: Vec<u8>, new_etag: &str) {
        let mut g = self.origin.write().await;
        g.data = new_data;
        g.etag = new_etag.to_string();
    }

    fn abort(&self) {
        self.handle.abort();
    }
}

#[test]
fn cache_generation_linearizability_412_range_and_inflight_invalidation() {
    std::thread::Builder::new()
        .stack_size(8 * 1024 * 1024)
        .spawn(|| {
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .thread_stack_size(8 * 1024 * 1024)
                .enable_all()
                .build()
                .unwrap()
                .block_on(cache_generation_linearizability_impl());
        })
        .unwrap()
        .join()
        .unwrap();
}

async fn cache_generation_linearizability_impl() {
    let base = TileCoord { z: 10, x: 163, y: 395 };
    // Distinct TIFF layouts (256x256 16-tile vs 512x512 4-tile) so a torn header-A/data-B read
    // can never accidentally produce clean Gen B pixels.
    let cog_a = build_gen_cog(base, 10, 256); // block 0 = 10, bottom-right block 15 = 25
    let cog_b = build_gen_cog(base, 40, 512); // block 0 = 40, bottom-right block 3  = 55
    assert_ne!(cog_a.len(), cog_b.len(), "Gen A and Gen B must have distinct layouts/sizes");

    // -------------------------------------------------------------------------
    // Schedule 1: Pause a validated data-block Range read (offset >= 64 KiB) mid-flight ->
    // swap origin to B -> origin returns 412 Precondition Failed -> server recovers cleanly
    // with 100% B pixels.
    // -------------------------------------------------------------------------
    let srv1 = BarrierRangeServer::start(cog_a.clone(), "\"gen-a\"", 65536, false).await;
    let store1 = Arc::new(CogStore::builder().cache_mb(32).build());
    let engine1 = Arc::new(TileEngine::with_store_and_tile_cache(
        Arc::clone(&store1),
        32 * 1024 * 1024,
    ));

    // Warm generation A on top-left z=12 child tile (block 0 -> pixel value 10).
    // base=(10, 163, 395) -> z=12 top-left = (12, 652, 1580), bottom-right = (12, 655, 1583).
    let uri_t1 = format!("/cog/tiles/WebMercatorQuad/12/652/1580.npy?url={}", srv1.url);
    let r_a1 = get(&engine1, &uri_t1).await;
    assert_eq!(r_a1.status, StatusCode::OK);
    let px_a1 = parse_u8_npy_band0(&r_a1.body);
    assert!(px_a1.iter().all(|&v| v == 10), "expected Gen A block 0 (10)");

    // Arm barrier for bottom-right z=12 child tile (block 15 -> Gen A = 25, Gen B = 55).
    srv1.gate.arm().await;
    let uri_t2 = format!("/cog/tiles/WebMercatorQuad/12/655/1583.npy?url={}", srv1.url);
    let eng_c = Arc::clone(&engine1);
    let uri_t2_c = uri_t2.clone();
    let inflight_t2 = tokio::spawn(async move { get(&eng_c, &uri_t2_c).await });

    // Wait until tile 2's Range read is paused inside the mock server.
    srv1.gate.wait_entered().await;
    // Swap origin to Generation B while tile 2 holds Generation A's strong ETag!
    srv1.swap(cog_b.clone(), "\"gen-b\"").await;
    // Release the paused Range read -> origin sees If-Match: "gen-a" != "gen-b" -> 412!
    srv1.gate.release_one();

    let r_t2 = inflight_t2.await.unwrap();
    assert_eq!(r_t2.status, StatusCode::OK, "server must recover from 412 cleanly");
    let px_t2 = parse_u8_npy_band0(&r_t2.body);
    assert!(
        px_t2.iter().all(|&v| v == 55),
        "Schedule 1: tile 2 must contain 100% Gen B block 15 (55), never torn A/B"
    );
    assert!(
        srv1.status_412_count.load(Ordering::Relaxed) >= 1,
        "Schedule 1 must have actually observed a 412 Precondition Failed"
    );
    srv1.abort();

    // -------------------------------------------------------------------------
    // Schedule 2: Detached in-flight cold render of A (holding real Gen A bytes via
    // snapshot_before_pause=true) vs scoped invalidation + B render + conditional GET
    // (`If-None-Match: A` -> 200 B, `If-None-Match: B` -> 304 warm hit).
    // -------------------------------------------------------------------------
    let srv2 = BarrierRangeServer::start(cog_a.clone(), "\"gen-a\"", 65536, true).await;
    let store2 = Arc::new(CogStore::builder().cache_mb(32).build());
    let engine2 = Arc::new(TileEngine::with_store_and_tile_cache(
        Arc::clone(&store2),
        32 * 1024 * 1024,
    ));

    // Use bottom-right tile (block 15: Gen A = 25, Gen B = 55) so clearing BlockCache forces
    // a real HTTP Range GET (not served from initial header prefetch).
    let uri_s2 = format!("/cog/tiles/WebMercatorQuad/12/655/1583.npy?url={}", srv2.url);
    let r_warm_a = get(&engine2, &uri_s2).await;
    assert_eq!(r_warm_a.status, StatusCode::OK);
    let etag_a = r_warm_a
        .header("etag")
        .expect("tile response must carry ETag")
        .to_string();
    assert!(parse_u8_npy_band0(&r_warm_a.body).iter().all(|&v| v == 25));
    engine2.tile_cache.clear();
    store2.cache.clear();
    store2.raw_cache.clear();

    // Arm barrier and start a cold render of A that pauses inside the data-block read.
    srv2.gate.arm().await;
    let eng2_c = Arc::clone(&engine2);
    let uri_s2_c = uri_s2.clone();
    let slow_a = tokio::spawn(async move { get(&eng2_c, &uri_s2_c).await });
    srv2.gate.wait_entered().await;

    // While A is paused mid-flight: swap origin to B, run scoped invalidation, render B!
    srv2.swap(cog_b.clone(), "\"gen-b\"").await;
    store2.invalidate_uri(&srv2.url, None);
    engine2.tile_cache.evict_uris(&[srv2.url.as_str()]);

    let r_b = get(&engine2, &uri_s2).await;
    assert_eq!(r_b.status, StatusCode::OK);
    let etag_b = r_b.header("etag").expect("Gen B ETag").to_string();
    assert_ne!(etag_a, etag_b, "Gen A and Gen B tile ETags must differ");
    assert!(
        parse_u8_npy_band0(&r_b.body).iter().all(|&v| v == 55),
        "Gen B render must return 100% Gen B block 15 (55)"
    );

    // Release slow A -> it actually finishes with Gen A bytes (25), yet its stale completion
    // MUST NEVER clobber B in TileCache!
    srv2.gate.release_one();
    let r_slow_a = slow_a.await.unwrap();
    assert_eq!(r_slow_a.status, StatusCode::OK, "slow A must complete cleanly");
    assert!(
        parse_u8_npy_band0(&r_slow_a.body).iter().all(|&v| v == 25),
        "slow A must have actually carried Gen A bytes (25) across the barrier"
    );

    // Conditional GET with stale `If-None-Match: etag_a` must return 200 OK with Gen B pixels!
    let r_stale_inm = get_hdrs(&engine2, &uri_s2, &[("if-none-match", &etag_a)]).await;
    assert_eq!(
        r_stale_inm.status,
        StatusCode::OK,
        "If-None-Match: A after invalidation must return 200 OK (not 304)"
    );
    assert!(
        parse_u8_npy_band0(&r_stale_inm.body).iter().all(|&v| v == 55),
        "If-None-Match: A must return 100% Gen B pixels (55)"
    );

    // Conditional GET with fresh `If-None-Match: etag_b` must return 304 from a genuine warm hit!
    let hits_before = engine2.tile_cache.hits.load(Ordering::Relaxed);
    let misses_before = engine2.tile_cache.misses.load(Ordering::Relaxed);
    let r_fresh_inm = get_hdrs(&engine2, &uri_s2, &[("if-none-match", &etag_b)]).await;
    assert_eq!(
        r_fresh_inm.status,
        StatusCode::NOT_MODIFIED,
        "If-None-Match: B must return 304 Not Modified"
    );
    assert_eq!(
        engine2.tile_cache.hits.load(Ordering::Relaxed),
        hits_before + 1,
        "304 must be served from a genuine warm TileCache hit"
    );
    assert_eq!(
        engine2.tile_cache.misses.load(Ordering::Relaxed),
        misses_before,
        "304 must not trigger a TileCache miss"
    );
    srv2.abort();
}
