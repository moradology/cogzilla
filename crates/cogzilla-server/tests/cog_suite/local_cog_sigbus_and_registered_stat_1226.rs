//! Regression tests for GitHub issue #1226:
//! 1. Truncating a registered local COG in place must return an HTTP error (never SIGBUS) and
//!    leave `/healthz` and other datasets working.
//! 2. Same-size in-place rewrite of a registered local COG (with `--tile-cache-mb` enabled) must
//!    immediately serve the new pixels with a new ETag and never mix old and new blocks.

use crate::common;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use cogzilla_api::TileEngine;
use cogzilla_io::CogStore;
use cogzilla_proj::{TileCoord, tile_bounds_3857};
use common::{StrippedGeoTiffSpec, TempDir, decode_png_rgba, get, write_stripped_geotiff};
use hyper::StatusCode;

/// Write a 2x1 tiled (2 tiles across, 1 down) uncompressed uint8 EPSG:3857 GeoTIFF where
/// every pixel has value `fill`, so tile 0 and tile 1 occupy separate blocks and total file
/// size is > 8 KiB when `tile_size >= 64`.
fn write_two_tile_geotiff_u8(path: &Path, tile_size: u32, bbox: [f64; 4], fill: u8) -> Vec<u8> {
    let width = tile_size * 2;
    let height = tile_size;
    let tile_bytes = (tile_size as usize) * (tile_size as usize);

    let push_tag = |buf: &mut Vec<u8>, tag: u16, typ: u16, cnt: u32, val: u32| {
        buf.extend_from_slice(&tag.to_le_bytes());
        buf.extend_from_slice(&typ.to_le_bytes());
        buf.extend_from_slice(&cnt.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    };

    let mut buf = Vec::with_capacity(512 + tile_bytes * 2);
    buf.extend_from_slice(b"II");
    buf.extend_from_slice(&42u16.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());

    let n_entries: u16 = 14;
    let ifd_end = 8u32 + 2 + u32::from(n_entries) * 12 + 4;
    let offsets_off = ifd_end;
    let counts_off = offsets_off + 8;
    let scale_off = counts_off + 8;
    let tie_off = scale_off + 24;
    let geokey_off = tie_off + 48;
    let tile0_off = geokey_off + 32;
    let tile1_off = tile0_off + tile_bytes as u32;

    buf.extend_from_slice(&n_entries.to_le_bytes());
    push_tag(&mut buf, 256, 4, 1, width);
    push_tag(&mut buf, 257, 4, 1, height);
    push_tag(&mut buf, 258, 3, 1, 8);
    push_tag(&mut buf, 259, 3, 1, 1); // Uncompressed
    push_tag(&mut buf, 262, 3, 1, 1); // MinIsBlack
    push_tag(&mut buf, 277, 3, 1, 1); // SamplesPerPixel = 1
    push_tag(&mut buf, 284, 3, 1, 1); // Chunky
    push_tag(&mut buf, 322, 4, 1, tile_size); // TileWidth
    push_tag(&mut buf, 323, 4, 1, tile_size); // TileLength
    push_tag(&mut buf, 324, 4, 2, offsets_off); // TileOffsets
    push_tag(&mut buf, 325, 4, 2, counts_off); // TileByteCounts
    push_tag(&mut buf, 33550, 12, 3, scale_off); // ModelPixelScale
    push_tag(&mut buf, 33922, 12, 6, tie_off); // ModelTiepoint
    push_tag(&mut buf, 34735, 3, 16, geokey_off); // GeoKeyDirectory
    buf.extend_from_slice(&0u32.to_le_bytes()); // next IFD = 0

    // TileOffsets (2 x u32)
    buf.extend_from_slice(&tile0_off.to_le_bytes());
    buf.extend_from_slice(&tile1_off.to_le_bytes());
    // TileByteCounts (2 x u32)
    buf.extend_from_slice(&(tile_bytes as u32).to_le_bytes());
    buf.extend_from_slice(&(tile_bytes as u32).to_le_bytes());

    let [minx, miny, maxx, maxy] = bbox;
    let sx = (maxx - minx) / f64::from(width);
    let sy = (maxy - miny) / f64::from(height);
    for v in [sx, sy, 0.0f64] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    for v in [0.0f64, 0.0, 0.0, minx, maxy, 0.0] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    let geokeys: [u16; 16] = [
        1, 1, 0, 3, // header: 3 keys
        1024, 0, 1, 1, // GTModelTypeGeoKey = Projected
        1025, 0, 1, 1, // GTRasterTypeGeoKey = PixelIsArea
        3072, 0, 1, 3857, // ProjectedCSTypeGeoKey = EPSG:3857
    ];
    for k in geokeys {
        buf.extend_from_slice(&k.to_le_bytes());
    }

    assert_eq!(buf.len(), tile0_off as usize);
    buf.resize(buf.len() + tile_bytes * 2, fill);
    std::fs::write(path, &buf).unwrap();
    buf
}

fn engine_with_tile_cache() -> Arc<TileEngine> {
    let store = Arc::new(CogStore::new(16 * 1024 * 1024));
    Arc::new(TileEngine::with_store_and_tile_cache(store, 4 * 1024 * 1024))
}

#[tokio::test]
async fn registered_dataset_truncate_in_place_returns_error_and_server_keeps_running() {
    let dir = TempDir::new("reg_truncate_1226");
    let tile = TileCoord { z: 10, x: 163, y: 395 };
    let (minx, miny, maxx, maxy) = tile_bounds_3857(tile);
    let bbox = [minx, miny, maxx, maxy];

    let reg_path = dir.join("reg.tif");
    let other_path = dir.join("other.tif");
    let v1 = write_two_tile_geotiff_u8(&reg_path, 64, bbox, 42);
    assert!(v1.len() > 8192);
    write_stripped_geotiff(&other_path, &StrippedGeoTiffSpec { width: 16, height: 16, bbox, epsg: 3857, bits_per_sample: 8, sample_format: 1 }, &vec![99u8; 16 * 16]);

    let engine = engine_with_tile_cache();
    engine.store.register_local("d", &reg_path).unwrap();
    engine.store.register_local("other", &other_path).unwrap();

    // 1. Initial request succeeds and populates both block cache and TileCache.
    let tile_uri = format!("/tiles/d/{}/{}/{}.png", tile.z, tile.x, tile.y);
    let r1 = get(&engine, &tile_uri).await;
    assert_eq!(r1.status, StatusCode::OK, "initial registered tile failed");

    // 2. Truncate reg.tif in place to 4096 bytes (reproducing issue #1226).
    {
        let f = OpenOptions::new().write(true).open(&reg_path).unwrap();
        f.set_len(4096).unwrap();
        f.sync_data().unwrap();
    }

    // 3. Next request must return an HTTP error (NOT SIGBUS) and never serve stale cached tile.
    let r2 = get(&engine, &tile_uri).await;
    assert!(
        r2.status.is_client_error() || r2.status.is_server_error(),
        "expected HTTP error after in-place truncate, got {}",
        r2.status
    );

    // 4. Server stays alive: /healthz and other registered datasets keep working.
    let health = get(&engine, "/healthz").await;
    assert_eq!(health.status, StatusCode::OK);
    let other_uri = format!("/tiles/other/{}/{}/{}.png", tile.z, tile.x, tile.y);
    let r_other = get(&engine, &other_uri).await;
    assert_eq!(r_other.status, StatusCode::OK);

    // 5. Restoring reg.tif recovers cleanly without restarting the server.
    let v2 = write_two_tile_geotiff_u8(&reg_path, 64, bbox, 180);
    assert!(v2.len() > 8192);
    let r3 = get(&engine, &tile_uri).await;
    assert_eq!(r3.status, StatusCode::OK, "restored registered dataset should recover");
    let (_, _, rgba) = decode_png_rgba(&r3.body);
    assert!(
        rgba.chunks_exact(4).all(|px| px[0] == 180 && px[3] == 255),
        "restored dataset should render v2 pixels"
    );
}

#[tokio::test]
async fn registered_dataset_same_size_inplace_rewrite_updates_pixels_and_etag_with_tile_cache() {
    let dir = TempDir::new("reg_rewrite_1226");
    let tile = TileCoord { z: 10, x: 163, y: 395 };
    let (minx, miny, maxx, maxy) = tile_bounds_3857(tile);
    let bbox = [minx, miny, maxx, maxy];

    let reg_path = dir.join("reg.tif");
    let v1 = write_two_tile_geotiff_u8(&reg_path, 64, bbox, 10);

    // Prepare v2 bytes of identical length in a temp file, then overwrite reg.tif in place.
    let scratch_v2 = dir.join("v2.tif");
    let v2 = write_two_tile_geotiff_u8(&scratch_v2, 64, bbox, 200);
    assert_eq!(v1.len(), v2.len(), "test requires same-size in-place rewrite");

    let engine = engine_with_tile_cache();
    engine.store.register_local("d", &reg_path).unwrap();

    let tile_uri = format!("/tiles/d/{}/{}/{}.png", tile.z, tile.x, tile.y);
    let r1 = get(&engine, &tile_uri).await;
    assert_eq!(r1.status, StatusCode::OK);
    let etag1 = r1
        .headers
        .get("etag")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let (_, _, rgba1) = decode_png_rgba(&r1.body);
    assert!(
        rgba1.chunks_exact(4).all(|px| px[0] == 10 && px[3] == 255),
        "expected v1 pixels == 10"
    );

    // Overwrite reg.tif in place without rename (dd conv=notrunc equivalent) and bump mtime.
    {
        let mut f = OpenOptions::new().write(true).open(&reg_path).unwrap();
        f.write_all(&v2).unwrap();
        f.sync_data().unwrap();
        f.set_modified(SystemTime::now() + Duration::from_secs(2))
            .unwrap();
    }

    // Next request must bust TileCache, return new ETag, and serve ONLY v2 pixels (no mix).
    let r2 = get(&engine, &tile_uri).await;
    assert_eq!(r2.status, StatusCode::OK);
    let etag2 = r2
        .headers
        .get("etag")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    assert_ne!(etag1, etag2, "ETag must change after in-place rewrite");
    let (_, _, rgba2) = decode_png_rgba(&r2.body);
    assert!(
        rgba2.chunks_exact(4).all(|px| px[0] == 200 && px[3] == 255),
        "expected all v2 pixels == 200 with no stale or mixed blocks"
    );
}
