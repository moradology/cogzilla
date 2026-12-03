//! Regression tests for GitHub issue #1221:
//! `s3://` (and `gs://` / `az://`) COGs must capture their `ETag`/`Last-Modified` validator on
//! open, send `If-Match` on range reads, revalidate after `COGZILLA_CACHE_TTL_SECS` (including
//! `= 0`), bump the tile-cache epoch on change, and scope tier-2 `DiskBlockCache` keys by
//! validator so overwritten cloud COGs never serve stale, corrupt, or mixed-version tiles.

use crate::common;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use cogzilla_api::TileEngine;
use cogzilla_io::{CogStore, DiskBlockCache, S3Config};
use cogzilla_proj::{TileCoord, tile_bounds_3857};
use common::{GeoTiffBuilder, MockHttpRangeServer, TempDir, get, get_ok_json};
use hyper::StatusCode;
use serde_json::json;

fn s3_engine(
    endpoint_url: &str,
    ttl: Duration,
    disk_cache_dir: Option<&Path>,
) -> Arc<TileEngine> {
    let mut builder = CogStore::builder().cache_mb(32);
    if let Some(dir) = disk_cache_dir {
        builder = builder.disk_cache(
            DiskBlockCache::open(dir, 16 * 1024 * 1024).expect("open DiskBlockCache"),
        );
    }
    let mut store = builder.build();
    store.remote_cache_ttl = ttl;
    store.s3_cfg = Some(S3Config {
        access_key: String::new(),
        secret_key: String::new(),
        session_token: None,
        region: "us-east-1".into(),
        endpoint_url: Some(endpoint_url.to_string()),
        no_sign_request: true,
        requester_pays: false,
        force_path_style: true,
        max_retries: 0,
    });
    Arc::new(TileEngine::with_store_and_tile_cache(
        Arc::new(store),
        32 * 1024 * 1024,
    ))
}

fn zlib_compress_tile(raw: &[u8]) -> Vec<u8> {
    let mut comp = libdeflater::Compressor::new(libdeflater::CompressionLvl::default());
    let max_len = comp.zlib_compress_bound(raw.len());
    let mut out = vec![0u8; max_len];
    let n = comp.zlib_compress(raw, &mut out).expect("zlib compress");
    out.truncate(n);
    out
}

fn mercator_to_wgs84(x: f64, y: f64) -> (f64, f64) {
    let lon = (x / 20_037_508.342_789_244) * 180.0;
    let lat = (2.0 * (y / 6_378_137.0).exp().atan() - std::f64::consts::FRAC_PI_2).to_degrees();
    (lon, lat)
}

/// Build a 2x2-tiled (or NxN-tiled) EPSG:3857 COG covering `tile_bounds_3857(base_tile)` with
/// constant per-tile values. When `deflate` is true, each tile is zlib-compressed (TIFF
/// compression = 8); otherwise uncompressed (compression = 1) with deterministic offsets.
fn build_tiled_3857_cog(
    base_tile: TileCoord,
    dim: u32,
    tile_dim: u32,
    deflate: bool,
    tile_values: &[u8],
) -> Vec<u8> {
    let (min_x, min_y, max_x, max_y) = tile_bounds_3857(base_tile);
    let tiles_across = dim / tile_dim;
    let tiles_down = dim / tile_dim;
    let n_tiles = (tiles_across * tiles_down) as usize;
    assert_eq!(tile_values.len(), n_tiles);

    let tile_px = (tile_dim * tile_dim) as usize;
    let blocks: Vec<Vec<u8>> = tile_values
        .iter()
        .enumerate()
        .map(|(i, &val)| {
            // For Deflate, add a tiny deterministic per-tile pattern so v1 and v2 have different
            // compressed sizes/offsets (reproducing real Deflate overwrites where stale offsets
            // decode as corrupt zlib streams if not revalidated).
            let mut raw = vec![val; tile_px];
            if deflate {
                for (px_idx, slot) in raw.iter_mut().enumerate().take(64) {
                    *slot = val.wrapping_add(((px_idx + i) as u8) & 1);
                }
                zlib_compress_tile(&raw)
            } else {
                raw
            }
        })
        .collect();

    GeoTiffBuilder::new(dim, dim)
        .geo_bbox(3857, [min_x, min_y, max_x, max_y])
        .tiled(tile_dim, tile_dim)
        .compression(if deflate { 8 } else { 1 })
        .tiles_bytes(blocks)
        .build()
}

/// Parse band-0 pixels of a 1-band `u8` `.npy` tile response (`shape = (2, H, W)` with mask band).
fn parse_u8_npy_band0(npy: &[u8]) -> Vec<u8> {
    assert!(npy.len() >= 10 && &npy[..6] == b"\x93NUMPY", "invalid .npy magic");
    let hdr_len = usize::from(u16::from_le_bytes([npy[8], npy[9]]));
    let hdr_str = std::str::from_utf8(&npy[10..10 + hdr_len]).expect("utf8 npy header");
    assert!(
        hdr_str.contains("'|u1'"),
        "expected |u1 .npy response, got header: {hdr_str}"
    );
    let body = &npy[10 + hdr_len..];
    assert_eq!(body.len() % 2, 0, "expected (2, H, W) band+mask body");
    body[..body.len() / 2].to_vec()
}

/// Case 1 (TTL=0 and mid-TTL 412): Overwriting a Deflate COG with different pixels (same layout)
/// updates previously seen tiles/points AND unread blocks with 200 (never stale or 502 BadData).
#[tokio::test]
async fn s3_deflate_cog_overwrite_updates_seen_and_unseen_tiles_ttl0_and_mid_ttl() {
    let srv = MockHttpRangeServer::start().await;
    let base = TileCoord { z: 10, x: 163, y: 395 };
    let (min_x, min_y, max_x, max_y) = tile_bounds_3857(base);
    let (lon_left, lat_top) = mercator_to_wgs84(
        min_x + (max_x - min_x) * 0.125,
        max_y - (max_y - min_y) * 0.125,
    );

    // 4x4 grid of 256x256 tiles (1024x1024): z=12 tile (652, 1580) covers top-left tile (0,0),
    // while z=12 tile (655, 1583) covers bottom-right tile (3,3) — guaranteed unread even with
    // resampling halos.
    let v1 = build_tiled_3857_cog(base, 1024, 256, true, &[10; 16]);
    let v2 = build_tiled_3857_cog(base, 1024, 256, true, &[200; 16]);

    // --- Sub-case A: TTL = 0 (revalidates on every request) ---
    srv.put("/bucket/deflate_ttl0.tif", v1.clone(), "\"deflate-v1\"").await;
    let engine_ttl0 = s3_engine(&srv.base_url, Duration::ZERO, None);
    let url_ttl0 = "s3://bucket/deflate_ttl0.tif";

    let t1_seen = get(
        &engine_ttl0,
        &format!("/cog/tiles/WebMercatorQuad/12/652/1580.npy?url={url_ttl0}"),
    )
    .await;
    assert_eq!(t1_seen.status, StatusCode::OK);
    let etag1 = t1_seen.etag().expect("ETag on v1 tile").to_string();
    let px1 = parse_u8_npy_band0(&t1_seen.body);
    assert!(px1.iter().all(|&p| p == 10 || p == 11), "expected v1 pixels (10/11)");

    let pt1 = get_ok_json(
        &engine_ttl0,
        &format!("/cog/point/{lon_left},{lat_top}?url={url_ttl0}"),
    )
    .await;
    let p1_val = pt1["values"][0].as_f64().unwrap();
    assert!((p1_val - 10.0).abs() <= 1.0, "expected v1 point ~10, got {p1_val}");

    // Overwrite in place on S3 with v2.
    srv.stats.reset();
    srv.put("/bucket/deflate_ttl0.tif", v2.clone(), "\"deflate-v2\"").await;

    // Previously seen tile must return v2 pixels and a new ETag (TileCache invalidated).
    let t2_seen = get(
        &engine_ttl0,
        &format!("/cog/tiles/WebMercatorQuad/12/652/1580.npy?url={url_ttl0}"),
    )
    .await;
    assert_eq!(t2_seen.status, StatusCode::OK);
    let px2_seen = parse_u8_npy_band0(&t2_seen.body);
    assert!(
        px2_seen.iter().all(|&p| p == 200 || p == 201),
        "expected v2 pixels (200/201) on seen tile"
    );
    assert_ne!(
        t2_seen.etag().unwrap(),
        etag1.as_str(),
        "ETag must change after S3 COG overwrite"
    );

    // Previously unseen tile (bottom-right block (3,3)) must return 200 with v2 pixels (no 502 BadData).
    let t2_unseen = get(
        &engine_ttl0,
        &format!("/cog/tiles/WebMercatorQuad/12/655/1583.npy?url={url_ttl0}"),
    )
    .await;
    assert_eq!(t2_unseen.status, StatusCode::OK);
    let px2_unseen = parse_u8_npy_band0(&t2_unseen.body);
    assert!(
        px2_unseen.iter().all(|&p| p == 200 || p == 201),
        "expected v2 pixels (200/201) on unseen tile"
    );

    // Point query must also return v2.
    let pt2 = get_ok_json(
        &engine_ttl0,
        &format!("/cog/point/{lon_left},{lat_top}?url={url_ttl0}"),
    )
    .await;
    let p2_val = pt2["values"][0].as_f64().unwrap();
    assert!((p2_val - 200.0).abs() <= 1.0, "expected v2 point ~200, got {p2_val}");

    {
        let reqs = srv.stats.request_log.lock().unwrap();
        assert!(
            reqs.iter().any(|(m, _, r)| m == "GET" && *r == Some((0, 0))),
            "TTL=0 S3 revalidation must issue Range: bytes=0-0 GET, got {reqs:?}"
        );
    }

    // --- Sub-case B: Mid-TTL (TTL = 300s) via If-Match 412 -> SourceChanged -> reopen ---
    srv.put("/bucket/deflate_mid.tif", v1, "\"mid-v1\"").await;
    let engine_mid = s3_engine(&srv.base_url, Duration::from_secs(300), None);
    let url_mid = "s3://bucket/deflate_mid.tif";

    let m1 = get(
        &engine_mid,
        &format!("/cog/tiles/WebMercatorQuad/12/652/1580.npy?url={url_mid}"),
    )
    .await;
    assert_eq!(m1.status, StatusCode::OK);
    assert!(parse_u8_npy_band0(&m1.body).iter().all(|&p| p == 10 || p == 11));

    // Overwrite BEFORE the 300s TTL expires.
    srv.put("/bucket/deflate_mid.tif", v2, "\"mid-v2\"").await;

    // Request an unread block (bottom-right (3,3)): triggers If-Match -> 412 -> SourceChanged -> retry -> 200 v2.
    let m2_unseen = get(
        &engine_mid,
        &format!("/cog/tiles/WebMercatorQuad/12/655/1583.npy?url={url_mid}"),
    )
    .await;
    assert_eq!(m2_unseen.status, StatusCode::OK);
    assert!(
        parse_u8_npy_band0(&m2_unseen.body)
            .iter()
            .all(|&p| p == 200 || p == 201),
        "mid-TTL unread block must reopen cleanly and serve v2"
    );

    // Previously seen tile must now also serve v2 (TileCache flushed on invalidation_epoch bump).
    let m2_seen = get(
        &engine_mid,
        &format!("/cog/tiles/WebMercatorQuad/12/652/1580.npy?url={url_mid}"),
    )
    .await;
    assert_eq!(m2_seen.status, StatusCode::OK);
    assert!(
        parse_u8_npy_band0(&m2_seen.body)
            .iter()
            .all(|&p| p == 200 || p == 201),
        "previously seen tile must serve v2 after mid-TTL invalidation"
    );

    srv.abort();
}

/// Case 2: Overwriting an S3 COG with a smaller COG (512x512 -> 256x256):
/// `/cog/info` updates width and height cleanly without 416/502.
#[tokio::test]
async fn s3_cog_overwrite_with_smaller_dimensions_updates_info_without_416_or_502() {
    let srv = MockHttpRangeServer::start().await;
    let base = TileCoord { z: 10, x: 163, y: 395 };

    let big = build_tiled_3857_cog(base, 512, 256, true, &[10, 10, 10, 10]);
    let small = build_tiled_3857_cog(base, 256, 256, true, &[180]);
    assert!(small.len() < big.len());

    srv.put("/bucket/shrink.tif", big, "\"shrink-v1\"").await;
    let engine = s3_engine(&srv.base_url, Duration::ZERO, None);
    let url = "s3://bucket/shrink.tif";

    let info1 = get_ok_json(&engine, &format!("/cog/info?url={url}")).await;
    assert_eq!((&info1["width"], &info1["height"]), (&json!(512), &json!(512)));

    // Warm one tile from the 512x512 COG.
    let r1 = get(
        &engine,
        &format!("/cog/tiles/WebMercatorQuad/10/163/395.npy?url={url}"),
    )
    .await;
    assert_eq!(r1.status, StatusCode::OK);

    // Overwrite with the smaller 256x256 COG.
    srv.put("/bucket/shrink.tif", small, "\"shrink-v2\"").await;

    let info2 = get_ok_json(&engine, &format!("/cog/info?url={url}")).await;
    assert_eq!((&info2["width"], &info2["height"]), (&json!(256), &json!(256)));

    let r2 = get(
        &engine,
        &format!("/cog/tiles/WebMercatorQuad/10/163/395.npy?url={url}"),
    )
    .await;
    assert_eq!(r2.status, StatusCode::OK);
    assert!(
        parse_u8_npy_band0(&r2.body)
            .iter()
            .all(|&p| p == 180 || p == 181),
        "tile from smaller overwritten COG must serve new pixels"
    );

    srv.abort();
}

/// Case 3: Overwriting an uncompressed S3 COG with identical tile offsets & byte counts:
/// a tile spanning both a previously cached block and an uncached block must NEVER mix v1 and v2.
#[tokio::test]
async fn s3_uncompressed_cog_overwrite_same_offsets_never_mixes_old_and_new_blocks() {
    let srv = MockHttpRangeServer::start().await;
    let base = TileCoord { z: 10, x: 163, y: 395 };

    // 4x4 grid of 256x256 uncompressed tiles (1024x1024 = 1 MiB pixel data).
    let v1 = build_tiled_3857_cog(base, 1024, 256, false, &[10; 16]);
    let v2 = build_tiled_3857_cog(base, 1024, 256, false, &[200; 16]);
    assert_eq!(
        v1.len(),
        v2.len(),
        "uncompressed v1 and v2 must have identical size and tile offsets"
    );

    srv.put("/bucket/uncompressed.tif", v1, "\"raw-v1\"").await;
    // Long TTL so the overwrite is detected via `If-Match` 412 rather than TTL expiry.
    let engine = s3_engine(&srv.base_url, Duration::from_secs(300), None);
    let url = "s3://bucket/uncompressed.tif";

    // Warm ONLY top-left corner via child tile 12/652/1580, leaving right/bottom tiles uncached.
    let warm = get(
        &engine,
        &format!("/cog/tiles/WebMercatorQuad/12/652/1580.npy?url={url}"),
    )
    .await;
    assert_eq!(warm.status, StatusCode::OK);
    assert!(parse_u8_npy_band0(&warm.body).iter().all(|&p| p == 10));

    // Overwrite mid-TTL with identical-offset v2 (all pixels = 200).
    srv.put("/bucket/uncompressed.tif", v2, "\"raw-v2\"").await;

    // Request parent tile 10/163/395 which spans cached top-left tile(s) AND uncached tiles.
    // Without If-Match, this would return a mixed tile containing both 10 and 200!
    let parent = get(
        &engine,
        &format!("/cog/tiles/WebMercatorQuad/10/163/395.npy?url={url}"),
    )
    .await;
    assert_eq!(parent.status, StatusCode::OK);
    let px = parse_u8_npy_band0(&parent.body);
    assert!(
        px.iter().all(|&p| p == 200),
        "parent tile must contain ONLY v2 pixels (200), never mixed v1/v2; found min={} max={}",
        px.iter().copied().min().unwrap_or(0),
        px.iter().copied().max().unwrap_or(0),
    );

    srv.abort();
}

/// Case 4: Persistent `DiskBlockCache` (`COGZILLA_DISK_CACHE_MB`) includes the S3 object validator
/// in the disk-cache key so a restarted server or RAM-evicted block never serves stale disk bytes.
#[tokio::test]
async fn s3_cog_disk_cache_key_includes_validator_and_never_serves_stale_blocks() {
    let srv = MockHttpRangeServer::start().await;
    let tmp = TempDir::new("s3_cog_disk_cache_1221");
    let dc_dir = tmp.path().join("disk_cache");
    let base = TileCoord { z: 10, x: 163, y: 395 };
    let (min_x, min_y, max_x, max_y) = tile_bounds_3857(base);
    let (lon, lat) = mercator_to_wgs84((min_x + max_x) * 0.5, (min_y + max_y) * 0.5);

    let v1 = build_tiled_3857_cog(base, 512, 256, false, &[11, 11, 11, 11]);
    let v2 = build_tiled_3857_cog(base, 512, 256, false, &[201, 201, 201, 201]);

    srv.put("/bucket/disk_cached.tif", v1, "\"dc-v1\"").await;
    let url = "s3://bucket/disk_cached.tif";

    {
        let engine1 = s3_engine(&srv.base_url, Duration::ZERO, Some(&dc_dir));
        let pt1 = get_ok_json(&engine1, &format!("/cog/point/{lon},{lat}?url={url}")).await;
        assert_eq!(pt1["values"][0].as_f64().unwrap(), 11.0);
        if let Some(dc) = &engine1.store.disk_cache {
            dc.flush();
        }
    }

    // Overwrite on S3 with v2, then start a brand-new TileEngine pointing at the same disk cache
    // directory (simulating a server restart with COGZILLA_DISK_CACHE_MB enabled).
    srv.put("/bucket/disk_cached.tif", v2, "\"dc-v2\"").await;
    let engine2 = s3_engine(&srv.base_url, Duration::ZERO, Some(&dc_dir));
    let pt2 = get_ok_json(&engine2, &format!("/cog/point/{lon},{lat}?url={url}")).await;
    assert_eq!(
        pt2["values"][0].as_f64().unwrap(),
        201.0,
        "restarted server with shared DiskBlockCache must not serve stale v1 (11.0) from disk"
    );

    srv.abort();
}
