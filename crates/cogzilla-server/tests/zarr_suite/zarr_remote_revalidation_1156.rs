//! Regression tests for GitHub issue #1156:
//! Remote Zarr stores must not return stale cached pixels paired with a new ETag after
//! detecting a root metadata validator change.
//!
//! Covers:
//! 1. Consolidated remote HTTP Zarr v3 store with content-derived ETags, `remote_cache_ttl = 0`,
//!    and `tile_cache = 0`:
//!    - Initial `/zarr/preview/4x4.npy` returns `21` with `ETag1`.
//!    - Overwrite chunk to `99` + mutate root `zarr.json` (new origin ETag) -> next request
//!      returns `99` with `ETag2` (never `21` with `ETag2`!) and increments origin GET counts
//!      for both `zarr.json` and the data chunk.
//!    - Subsequent unchanged request returns cached `99` with `ETag2` without re-fetching
//!      the data chunk.
//!    - Chunk-only overwrite without changing root `zarr.json` ETag continues serving cached
//!      `99` (immutable chunks within a root metadata generation), until root metadata changes.
//! 2. With tile caching enabled, `/zarr/tiles/...` also busts cached tiles and updates both
//!    response ETag and rendered pixels on root metadata change.

use crate::common;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::time::Duration;

use cogzilla_server::engine::TileEngine;
use common::{MockHttpRangeServer, RangeMockStats, decode_npy_f32, decode_png_rgba, get};
use hyper::StatusCode;
use serde_json::json;

fn f64_le(vals: &[f64]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f32_le(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn content_etag(bytes: &[u8]) -> String {
    let mut h = DefaultHasher::new();
    bytes.hash(&mut h);
    format!("\"{:016x}\"", h.finish())
}

fn count_get_requests(stats: &RangeMockStats, path: &str) -> u64 {
    stats
        .request_log
        .lock()
        .unwrap()
        .iter()
        .filter(|(method, p, _)| method == "GET" && p == path)
        .count() as u64
}

fn build_v3_consolidated_root_json(revision: u32) -> Vec<u8> {
    let root = json!({
        "zarr_format": 3,
        "node_type": "group",
        "attributes": {
            "revision": revision
        },
        "consolidated_metadata": {
            "kind": "inline",
            "must_understand": false,
            "metadata": {
                "lat": {
                    "zarr_format": 3,
                    "node_type": "array",
                    "shape": [4],
                    "data_type": "float64",
                    "chunk_grid": {
                        "name": "regular",
                        "configuration": { "chunk_shape": [4] }
                    },
                    "chunk_key_encoding": {
                        "name": "default",
                        "configuration": { "separator": "/" }
                    },
                    "fill_value": "NaN",
                    "codecs": [
                        { "name": "bytes", "configuration": { "endian": "little" } }
                    ],
                    "dimension_names": ["lat"],
                    "attributes": {
                        "standard_name": "latitude",
                        "units": "degrees_north"
                    }
                },
                "lon": {
                    "zarr_format": 3,
                    "node_type": "array",
                    "shape": [4],
                    "data_type": "float64",
                    "chunk_grid": {
                        "name": "regular",
                        "configuration": { "chunk_shape": [4] }
                    },
                    "chunk_key_encoding": {
                        "name": "default",
                        "configuration": { "separator": "/" }
                    },
                    "fill_value": "NaN",
                    "codecs": [
                        { "name": "bytes", "configuration": { "endian": "little" } }
                    ],
                    "dimension_names": ["lon"],
                    "attributes": {
                        "standard_name": "longitude",
                        "units": "degrees_east"
                    }
                },
                "data": {
                    "zarr_format": 3,
                    "node_type": "array",
                    "shape": [4, 4],
                    "data_type": "float32",
                    "chunk_grid": {
                        "name": "regular",
                        "configuration": { "chunk_shape": [4, 4] }
                    },
                    "chunk_key_encoding": {
                        "name": "default",
                        "configuration": { "separator": "/" }
                    },
                    "fill_value": "NaN",
                    "codecs": [
                        { "name": "bytes", "configuration": { "endian": "little" } }
                    ],
                    "dimension_names": ["lat", "lon"],
                    "attributes": {}
                }
            }
        }
    });
    serde_json::to_vec(&root).expect("serialize zarr.json")
}

async fn put_with_content_etag(srv: &MockHttpRangeServer, path: &str, bytes: Vec<u8>) {
    let etag = content_etag(&bytes);
    srv.put(path, bytes, &etag).await;
}

#[tokio::test]
async fn remote_zarr_v3_revalidation_refetches_metadata_and_chunks_on_root_etag_change() {
    let srv = MockHttpRangeServer::start().await;

    let lats: Vec<f64> = (0..4).map(|i| 67.5 - (i as f64) * 45.0).collect();
    let lons: Vec<f64> = (0..4).map(|i| -135.0 + (i as f64) * 90.0).collect();

    put_with_content_etag(&srv, "/store.zarr/zarr.json", build_v3_consolidated_root_json(1)).await;
    put_with_content_etag(&srv, "/store.zarr/lat/c/0", f64_le(&lats)).await;
    put_with_content_etag(&srv, "/store.zarr/lon/c/0", f64_le(&lons)).await;
    put_with_content_etag(&srv, "/store.zarr/data/c/0/0", f32_le(&[21.0; 16])).await;

    let mut store = cogzilla_io::CogStore::new(64 * 1024 * 1024);
    store.remote_cache_ttl = Duration::ZERO;
    let engine = Arc::new(TileEngine::with_store_and_tile_cache(Arc::new(store), 0));

    let store_url = format!("{}/store.zarr", srv.base_url);
    let preview_uri =
        format!("/zarr/preview/4x4.npy?url={store_url}&variable=data&resampling=nearest");

    // 1. Initial request returns 21.0 with ETag1 (first 16 floats are data, next 16 are mask).
    let r1 = get(&engine, &preview_uri).await;
    assert_eq!(r1.status, StatusCode::OK);
    let etag1 = r1.etag().expect("initial response must include ETag");
    let vals1 = decode_npy_f32(&r1.body);
    assert_eq!(vals1.len(), 32);
    assert!(
        vals1[..16].iter().all(|&v| (v - 21.0).abs() < 1e-4),
        "expected all pixels to be 21.0, got {:?}",
        &vals1[..16]
    );
    let meta_gets_1 = count_get_requests(&srv.stats, "/store.zarr/zarr.json");
    let chunk_gets_1 = count_get_requests(&srv.stats, "/store.zarr/data/c/0/0");
    assert_eq!(meta_gets_1, 1, "expected 1 initial GET for zarr.json");
    assert_eq!(chunk_gets_1, 1, "expected 1 initial GET for data/c/0/0");

    // 2. Overwrite chunk to 99.0 and mutate root zarr.json (new content-derived origin ETag).
    put_with_content_etag(&srv, "/store.zarr/data/c/0/0", f32_le(&[99.0; 16])).await;
    put_with_content_etag(&srv, "/store.zarr/zarr.json", build_v3_consolidated_root_json(2)).await;

    let r2 = get(&engine, &preview_uri).await;
    assert_eq!(r2.status, StatusCode::OK);
    let etag2 = r2.etag().expect("updated response must include ETag");
    assert_ne!(
        etag2, etag1,
        "response ETag must change after root metadata ETag changes"
    );
    let vals2 = decode_npy_f32(&r2.body);
    assert_eq!(vals2.len(), 32);
    assert!(
        vals2[..16].iter().all(|&v| (v - 99.0).abs() < 1e-4),
        "must never pair new ETag ({etag2}) with stale pixels 21.0; got {:?}",
        &vals2[..16]
    );
    let meta_gets_2 = count_get_requests(&srv.stats, "/store.zarr/zarr.json");
    let chunk_gets_2 = count_get_requests(&srv.stats, "/store.zarr/data/c/0/0");
    assert_eq!(
        meta_gets_2,
        meta_gets_1 + 1,
        "root metadata change must re-fetch zarr.json from origin"
    );
    assert_eq!(
        chunk_gets_2,
        chunk_gets_1 + 1,
        "root metadata change must re-fetch data/c/0/0 from origin"
    );

    // 3. Subsequent unchanged request returns 99.0 with the same response ETag2 without
    //    re-fetching zarr.json (hierarchy is reused on HEAD ETag match).
    let r3 = get(&engine, &preview_uri).await;
    assert_eq!(r3.status, StatusCode::OK);
    assert_eq!(
        r3.etag(),
        Some(etag2),
        "unchanged store must keep the same response ETag"
    );
    let vals3 = decode_npy_f32(&r3.body);
    assert!(
        vals3[..16].iter().all(|&v| (v - 99.0).abs() < 1e-4),
        "expected pixels 99.0, got {:?}",
        &vals3[..16]
    );
    assert_eq!(
        count_get_requests(&srv.stats, "/store.zarr/zarr.json"),
        meta_gets_2,
        "unchanged root ETag must not re-GET zarr.json"
    );

    // 4. Contract check (#1703): on an ordinary mutable Zarr store whose TTL has expired
    //    (remote_cache_ttl = 0), a chunk-only overwrite without changing root metadata MUST
    //    be observed on the next request (fresh data generation) and produce a new response ETag.
    put_with_content_etag(&srv, "/store.zarr/data/c/0/0", f32_le(&[123.0; 16])).await;
    let r4 = get(&engine, &preview_uri).await;
    assert_eq!(r4.status, StatusCode::OK);
    assert_ne!(
        r4.etag(),
        Some(etag2),
        "chunk-only overwrite after TTL expiry must update response ETag"
    );
    let vals4 = decode_npy_f32(&r4.body);
    assert!(
        vals4[..16].iter().all(|&v| (v - 123.0).abs() < 1e-4),
        "chunk-only overwrite after TTL expiry must observe updated pixels 123.0, got {:?}",
        &vals4[..16]
    );
    assert_eq!(
        count_get_requests(&srv.stats, "/store.zarr/zarr.json"),
        meta_gets_2,
        "chunk-only overwrite with unchanged root ETag still reuses parsed hierarchy"
    );
    let chunk_gets_4 = count_get_requests(&srv.stats, "/store.zarr/data/c/0/0");

    // Updating root metadata publishes the new generation and re-fetches metadata + chunks.
    put_with_content_etag(&srv, "/store.zarr/zarr.json", build_v3_consolidated_root_json(3)).await;
    let r5 = get(&engine, &preview_uri).await;
    assert_eq!(r5.status, StatusCode::OK);
    let etag5 = r5.etag().expect("third generation response must include ETag");
    assert_ne!(etag5, etag2);
    let vals5 = decode_npy_f32(&r5.body);
    assert!(
        vals5[..16].iter().all(|&v| (v - 123.0).abs() < 1e-4),
        "expected 123.0 after root metadata update, got {:?}",
        &vals5[..16]
    );
    assert_eq!(
        count_get_requests(&srv.stats, "/store.zarr/zarr.json"),
        meta_gets_2 + 1
    );
    assert_eq!(
        count_get_requests(&srv.stats, "/store.zarr/data/c/0/0"),
        chunk_gets_4 + 1
    );

    srv.abort();
}

#[tokio::test]
async fn remote_zarr_v3_revalidation_busts_tile_cache_and_updates_pixels() {
    let srv = MockHttpRangeServer::start().await;

    let lats: Vec<f64> = (0..4).map(|i| 67.5 - (i as f64) * 45.0).collect();
    let lons: Vec<f64> = (0..4).map(|i| -135.0 + (i as f64) * 90.0).collect();

    put_with_content_etag(&srv, "/store.zarr/zarr.json", build_v3_consolidated_root_json(1)).await;
    put_with_content_etag(&srv, "/store.zarr/lat/c/0", f64_le(&lats)).await;
    put_with_content_etag(&srv, "/store.zarr/lon/c/0", f64_le(&lons)).await;
    put_with_content_etag(&srv, "/store.zarr/data/c/0/0", f32_le(&[10.0; 16])).await;

    let mut store = cogzilla_io::CogStore::new(64 * 1024 * 1024);
    store.remote_cache_ttl = Duration::ZERO;
    let engine = Arc::new(TileEngine::with_store_and_tile_cache(
        Arc::new(store),
        32 * 1024 * 1024,
    ));

    let store_url = format!("{}/store.zarr", srv.base_url);
    let tile_uri = format!(
        "/zarr/tiles/WebMercatorQuad/0/0/0.png?url={store_url}&variable=data&rescale=0,250"
    );

    let t1 = get(&engine, &tile_uri).await;
    assert_eq!(t1.status, StatusCode::OK);
    let (w, h, rgba1) = decode_png_rgba(&t1.body);
    let center = ((h as usize / 2) * (w as usize) + (w as usize / 2)) * 4;
    assert!(
        rgba1[center] < 30,
        "expected dark pixel for value 10, got {}",
        rgba1[center]
    );

    // Overwrite chunk to 220.0 + mutate root zarr.json.
    put_with_content_etag(&srv, "/store.zarr/data/c/0/0", f32_le(&[220.0; 16])).await;
    put_with_content_etag(&srv, "/store.zarr/zarr.json", build_v3_consolidated_root_json(2)).await;

    let t2 = get(&engine, &tile_uri).await;
    assert_eq!(t2.status, StatusCode::OK);
    assert_ne!(t1.etag(), t2.etag(), "tile ETag must change");
    assert_ne!(t1.body, t2.body, "tile pixels must not be stale");
    let (_, _, rgba2) = decode_png_rgba(&t2.body);
    assert!(
        rgba2[center] > 200,
        "expected bright pixel for value 220, got {}",
        rgba2[center]
    );

    srv.abort();
}
