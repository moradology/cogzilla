//! Empirical Oracle #3: End-to-end cache/generation linearizability under in-flight mutation.
//!
//! Traces real bytes from a versioned HTTP/1.1 range server through `CogStore` -> `BlockCache` ->
//! `TileCache` -> conditional `If-None-Match` GETs under deterministic channel barriers (zero
//! sleeps or TTL races):
//! 1. Schedule 1 (Cross-block tear check + `412 Precondition Failed`):
//!    Warms block 0 of Generation A, then requests the full `z=10` tile spanning BOTH cached
//!    block 0 and uncached blocks 1..15. Pauses a data-block Range read at a barrier, swaps origin
//!    to Generation B so the origin returns `412`, and verifies EVERY pixel in the single response
//!    belongs to Generation B (`40..=55`, zero Gen A `10..=25` pixels -> zero cross-block tear).
//! 2. Schedule 2 (Genuine successful late-A completion vs scoped invalidation + `If-None-Match`):
//!    Captures Generation A's validated `206` bytes *before* pausing at the barrier, swaps origin
//!    to Generation B, runs scoped invalidation, renders Generation B (bounded by a 5s diagnostic
//!    timeout), then releases Generation A's already-fetched bytes so A completes with `200 OK`
//!    carrying Gen A's pixels. Asserts A never clobbers B in `TileCache`, and snapshots `hits`/
//!    `misses` *before* the first post-release GET (`If-None-Match: A` -> `200 OK` Gen B from a
//!    warm hit; `If-None-Match: B` -> `304 Not Modified` from a warm hit).

use crate::common;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use cogzilla_api::TileEngine;
use cogzilla_io::CogStore;
use cogzilla_proj::{TileCoord, tile_bounds_3857};
use common::{GeoTiffBuilder, get, get_hdrs};
use hyper::StatusCode;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::{Mutex, Notify, RwLock};

fn build_gen_cog(base_tile: TileCoord, tile_dim: u32, gen_base: u8) -> Vec<u8> {
    let (min_x, min_y, max_x, max_y) = tile_bounds_3857(base_tile);
    let tiles_per_side = 1024 / tile_dim;
    let n_blocks = (tiles_per_side * tiles_per_side) as u8;
    let tile_px = (tile_dim * tile_dim) as usize;
    // 1024x1024 uncompressed (1 MiB total, well above the initial header prefetch) so non-leading
    // blocks always issue fresh HTTP Range GETs. Distinct tile sizes (256 vs 512) between Gen A
    // and Gen B ensure a header-A + data-B tear cannot masquerade as a clean B read.
    let blocks: Vec<Vec<u8>> = (0..n_blocks).map(|i| vec![gen_base + i; tile_px]).collect();
    GeoTiffBuilder::new(1024, 1024)
        .geo_bbox(3857, [min_x, min_y, max_x, max_y])
        .tiled(tile_dim, tile_dim)
        .compression(1)
        .tiles_bytes(blocks)
        .build()
}

/// Strict NPY decoder: validates magic, `(2, H, W)` shape, `|u1` dtype, exact payload length,
/// and non-empty valid mask before returning band 0.
fn parse_u8_npy_band0(npy: &[u8], expected_h: usize, expected_w: usize) -> Vec<u8> {
    assert!(npy.len() >= 10 && &npy[..6] == b"\x93NUMPY", "invalid .npy magic");
    let hdr_len = usize::from(u16::from_le_bytes([npy[8], npy[9]]));
    let hdr = std::str::from_utf8(&npy[10..10 + hdr_len]).expect("UTF-8 NPY header");
    let expected_shape = format!("(2, {expected_h}, {expected_w})");
    assert!(
        hdr.contains(&expected_shape) && hdr.contains("|u1"),
        "unexpected NPY header: {hdr}"
    );
    let plane_len = expected_h * expected_w;
    let body = &npy[10 + hdr_len..];
    assert_eq!(
        body.len(),
        2 * plane_len,
        "NPY payload length mismatch: got {}, expected {}",
        body.len(),
        2 * plane_len
    );
    let mask = &body[plane_len..];
    assert!(
        mask.iter().all(|&m| m > 0),
        "expected all pixels valid in mask plane"
    );
    body[..plane_len].to_vec()
}

struct BarrierArm {
    min_range_start: u64,
    /// When `true`, snapshot the origin's validated bytes BEFORE pausing at the barrier so the
    /// paused request finishes with a genuine `206` from the old generation after release.
    snapshot_before_wait: bool,
}

struct BarrierGate {
    armed: Mutex<Option<BarrierArm>>,
    entered: Notify,
    release: Notify,
}

impl BarrierGate {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            armed: Mutex::new(None),
            entered: Notify::new(),
            release: Notify::new(),
        })
    }

    async fn arm(&self, min_range_start: u64, snapshot_before_wait: bool) {
        *self.armed.lock().await = Some(BarrierArm {
            min_range_start,
            snapshot_before_wait,
        });
    }

    async fn wait_entered(&self) {
        tokio::time::timeout(Duration::from_secs(5), self.entered.notified())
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

/// Read a complete HTTP/1.1 request header block through `\r\n\r\n` (bounded at 16 KiB).
async fn read_http_headers(sock: &mut tokio::net::TcpStream) -> Option<String> {
    let mut buf = Vec::with_capacity(1024);
    let mut tmp = [0u8; 1024];
    loop {
        let n = sock.read(&mut tmp).await.ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&tmp[..n]);
        if buf.windows(4).any(|w| w == b"\r\n\r\n") || buf.len() >= 16_384 {
            return Some(String::from_utf8_lossy(&buf).into_owned());
        }
    }
}

impl BarrierRangeServer {
    async fn start(initial_data: Vec<u8>, initial_etag: &str) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let origin = Arc::new(RwLock::new(VersionedOrigin {
            data: initial_data,
            etag: initial_etag.to_string(),
        }));
        let gate = BarrierGate::new();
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
                    let Some(req) = read_http_headers(&mut sock).await else {
                        return;
                    };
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

                    // Check if this Range read trips the armed barrier.
                    let matched_arm = if let Some((start, _)) = range {
                        let mut armed = gate_s.armed.lock().await;
                        if let Some(arm) = armed.as_ref()
                            && start >= arm.min_range_start
                        {
                            armed.take()
                        } else {
                            None
                        }
                    } else {
                        None
                    };

                    // Snapshot BEFORE waiting when Schedule 2 wants a genuine late-A `206` response.
                    let pre_snap = if let Some(ref arm) = matched_arm
                        && arm.snapshot_before_wait
                    {
                        let g = origin_s.read().await;
                        Some((g.data.clone(), g.etag.clone()))
                    } else {
                        None
                    };

                    if matched_arm.is_some() {
                        gate_s.entered.notify_one();
                        gate_s.release.notified().await;
                    }

                    let (data, etag) = if let Some(snap) = pre_snap {
                        snap
                    } else {
                        let g = origin_s.read().await;
                        (g.data.clone(), g.etag.clone())
                    };
                    let total = data.len() as u64;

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
                        let slice = &data[s as usize..=end as usize];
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
                        let _ = sock.write_all(&data).await;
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
    let cog_a = build_gen_cog(base, 256, 10); // 4x4 = 16 blocks of 256x256 (10..=25)
    let cog_b = build_gen_cog(base, 512, 40); // 2x2 = 4 blocks of 512x512 (40..=43)
    assert_ne!(
        cog_a.len(),
        cog_b.len(),
        "distinct tile layouts (256 vs 512) prevent header-A + data-B tears from passing as clean B"
    );

    // -------------------------------------------------------------------------
    // Schedule 1: Warm block 0 of Gen A, then request the full z=10 parent tile spanning BOTH
    // cached block 0 and uncached blocks 1..15. Trigger `412 Precondition Failed` mid-read and
    // verify EVERY pixel in the single response belongs to Gen B (40..=55) — zero cross-block tear!
    // -------------------------------------------------------------------------
    let srv1 = BarrierRangeServer::start(cog_a.clone(), "\"gen-a\"").await;
    let store1 = Arc::new(CogStore::builder().cache_mb(32).build());
    let engine1 = Arc::new(TileEngine::with_store_and_tile_cache(
        Arc::clone(&store1),
        32 * 1024 * 1024,
    ));

    // Warm Gen A block 0 (z=12 top-left child tile -> pixel value 10).
    let uri_blk0 = format!("/cog/tiles/WebMercatorQuad/12/652/1580.npy?url={}", srv1.url);
    let r_a0 = get(&engine1, &uri_blk0).await;
    assert_eq!(r_a0.status, StatusCode::OK);
    assert!(parse_u8_npy_band0(&r_a0.body, 256, 256).iter().all(|&v| v == 10));

    // Arm barrier for a non-leading data block (offset >= 65536) on the z=10 tile that spans
    // ALL 16 blocks (including cached block 0 + uncached block 15), evaluating If-Match AFTER swap!
    srv1.gate.arm(65_536, false).await;
    let uri_full = format!(
        "/cog/tiles/WebMercatorQuad/10/163/395.npy?url={}&resampling=nearest",
        srv1.url
    );
    let eng_c = Arc::clone(&engine1);
    let uri_full_c = uri_full.clone();
    let inflight_full = tokio::spawn(async move { get(&eng_c, &uri_full_c).await });

    srv1.gate.wait_entered().await;
    srv1.swap(cog_b.clone(), "\"gen-b\"").await;
    srv1.gate.release_one();

    let r_full = inflight_full.await.unwrap();
    assert_eq!(r_full.status, StatusCode::OK, "server must recover from 412 cleanly");
    let px_full = parse_u8_npy_band0(&r_full.body, 256, 256);
    assert!(
        px_full.iter().all(|&v| (40..=43).contains(&v)),
        "Schedule 1: full tile spanning cached block 0 and bottom-right must contain 100% Gen B (40..=43), never a torn A+B mix!"
    );
    // Confirm both top-left (block 0 = 40) and bottom-right (block 3 = 43) are present from Gen B.
    assert_eq!(px_full[10 * 256 + 10], 40, "top-left corner must be refreshed Gen B block 0 (40)");
    assert_eq!(px_full[245 * 256 + 245], 43, "bottom-right corner must be Gen B block 3 (43)");
    assert!(
        srv1.status_412_count.load(Ordering::Relaxed) >= 1,
        "Schedule 1 must have actually observed a 412 Precondition Failed"
    );
    srv1.abort();

    // -------------------------------------------------------------------------
    // Schedule 2: Genuine successful late-A completion vs scoped invalidation + B render +
    // conditional GET (`If-None-Match: A` -> 200 B warm hit, `If-None-Match: B` -> 304 warm hit).
    // -------------------------------------------------------------------------
    let srv2 = BarrierRangeServer::start(cog_a.clone(), "\"gen-a\"").await;
    let store2 = Arc::new(CogStore::builder().cache_mb(32).build());
    let engine2 = Arc::new(TileEngine::with_store_and_tile_cache(
        Arc::clone(&store2),
        32 * 1024 * 1024,
    ));

    let uri_s2 = format!("/cog/tiles/WebMercatorQuad/12/655/1583.npy?url={}", srv2.url);
    let r_warm_a = get(&engine2, &uri_s2).await;
    assert_eq!(r_warm_a.status, StatusCode::OK);
    let etag_a = r_warm_a
        .header("etag")
        .expect("tile response must carry ETag")
        .to_string();
    assert!(parse_u8_npy_band0(&r_warm_a.body, 256, 256).iter().all(|&v| v == 25));
    engine2.tile_cache.clear();
    store2.cache.clear();
    store2.raw_cache.clear();

    // Arm barrier with `snapshot_before_wait = true` so `slow_a` gets a genuine `206` with Gen A's
    // bytes after release and tries to publish a successful stale-A tile into `TileCache`!
    srv2.gate.arm(65_536, true).await;
    let eng2_c = Arc::clone(&engine2);
    let uri_s2_c = uri_s2.clone();
    let slow_a = tokio::spawn(async move { get(&eng2_c, &uri_s2_c).await });
    srv2.gate.wait_entered().await;

    // While A is paused mid-flight: swap origin to B, run scoped invalidation, render B (with
    // diagnostic 5s timeout so a bug leaving B joined to A fails cleanly instead of hanging!).
    srv2.swap(cog_b.clone(), "\"gen-b\"").await;
    store2.invalidate_uri(&srv2.url, None);
    engine2.tile_cache.evict_uris(&[srv2.url.as_str()]);

    let r_b = tokio::time::timeout(Duration::from_secs(5), get(&engine2, &uri_s2))
        .await
        .expect("Gen B render must not block on detached Gen A flight");
    assert_eq!(r_b.status, StatusCode::OK);
    let etag_b = r_b.header("etag").expect("Gen B ETag").to_string();
    assert_ne!(etag_a, etag_b, "Gen A and Gen B tile ETags must differ");
    assert!(parse_u8_npy_band0(&r_b.body, 256, 256).iter().all(|&v| v == 43));

    // Release slow A -> assert A actually succeeded with Gen A's pixels (25), proving a genuine
    // successful late-A completion attempted to publish without clobbering B in `TileCache`!
    srv2.gate.release_one();
    let r_slow_a = tokio::time::timeout(Duration::from_secs(5), slow_a)
        .await
        .expect("slow_a join timeout")
        .unwrap();
    assert_eq!(r_slow_a.status, StatusCode::OK, "detached slow_a must finish cleanly");
    assert!(
        parse_u8_npy_band0(&r_slow_a.body, 256, 256).iter().all(|&v| v == 25),
        "detached slow_a must have completed with genuine Gen A pixels (25)"
    );

    // Snapshot hit/miss counters BEFORE the FIRST post-release GET so an evicted B entry cannot
    // be silently repaired before the 304 check!
    let hits_before = engine2.tile_cache.hits.load(Ordering::Relaxed);
    let misses_before = engine2.tile_cache.misses.load(Ordering::Relaxed);

    let r_stale_inm = get_hdrs(&engine2, &uri_s2, &[("if-none-match", &etag_a)]).await;
    assert_eq!(
        r_stale_inm.status,
        StatusCode::OK,
        "If-None-Match: A after invalidation must return 200 OK (not 304)"
    );
    assert!(
        parse_u8_npy_band0(&r_stale_inm.body, 256, 256).iter().all(|&v| v == 43),
        "If-None-Match: A must return 100% Gen B pixels (43), never clobbered by late A"
    );
    assert_eq!(
        engine2.tile_cache.hits.load(Ordering::Relaxed),
        hits_before + 1,
        "first post-release GET must be a warm TileCache hit on B"
    );
    assert_eq!(
        engine2.tile_cache.misses.load(Ordering::Relaxed),
        misses_before,
        "first post-release GET must not suffer a TileCache miss"
    );

    let r_fresh_inm = get_hdrs(&engine2, &uri_s2, &[("if-none-match", &etag_b)]).await;
    assert_eq!(
        r_fresh_inm.status,
        StatusCode::NOT_MODIFIED,
        "If-None-Match: B must return 304 Not Modified"
    );
    assert_eq!(
        engine2.tile_cache.hits.load(Ordering::Relaxed),
        hits_before + 2,
        "304 must also be served from a genuine warm TileCache hit"
    );
    assert_eq!(
        engine2.tile_cache.misses.load(Ordering::Relaxed),
        misses_before,
        "304 must not trigger a TileCache miss"
    );
    srv2.abort();
}
