//! Regression tests for GitHub issue #1301:
//! Kerchunk Parquet reference stores must revalidate replaced `refs.<N>.parq` files both
//! locally (stat `mtime`/`len`/`ino`) and remotely over HTTP (ETag after `remote_cache_ttl`),
//! dropping cached Parquet footers & decoded row groups and busting `TileCache` entries even
//! when `.zmetadata` is untouched.

use crate::common;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use cogzilla_catalog::parquet_fixture::writer::{
    ParquetWriterOptions, WriteColumn, WriteColumnData, write_parquet,
};
use cogzilla_io::test_http::{MockHttpServer, MockResponse};
use cogzilla_server::engine::TileEngine;
use common::{MockHttpRangeServer, TempDir, decode_png_rgba, get, get_hdrs, get_ok_json};
use hyper::StatusCode;
use parqour::CompressionCodec;
use serde_json::json;

fn f64_le(vals: &[f64]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f32_le(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn build_refs_parquet(rows: &[(&str, i64, i64, Option<&[u8]>)]) -> Vec<u8> {
    let cols = vec![
        WriteColumn::optional(
            "path",
            WriteColumnData::Utf8(
                rows.iter()
                    .map(|r| (!r.0.is_empty()).then(|| r.0.to_string()))
                    .collect(),
            ),
        ),
        WriteColumn::required(
            "offset",
            WriteColumnData::Int64(rows.iter().map(|r| Some(r.1)).collect()),
        ),
        WriteColumn::required(
            "size",
            WriteColumnData::Int64(rows.iter().map(|r| Some(r.2)).collect()),
        ),
        WriteColumn::optional(
            "raw",
            WriteColumnData::Binary(rows.iter().map(|r| r.3.map(|b| b.to_vec())).collect()),
        ),
    ];
    let opts = ParquetWriterOptions {
        compression: CompressionCodec::Zstd,
        row_group_size: 4,
        ..Default::default()
    };
    write_parquet(&cols, &opts).expect("write refs parquet")
}

type KerchunkParquetFixture = (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>);

/// Build `.zmetadata`, `lat/refs.0.parq`, `lon/refs.0.parq`, and two 4x4 chunk payloads
/// (constant 10.0 and constant 200.0) for a global EPSG:4326 Kerchunk Parquet store.
fn build_kerchunk_parquet_fixture() -> KerchunkParquetFixture {
    let lats: Vec<f64> = (0..4).map(|i| 67.5 - (i as f64) * 45.0).collect();
    let lons: Vec<f64> = (0..4).map(|i| -135.0 + (i as f64) * 90.0).collect();
    let lat_bytes = f64_le(&lats);
    let lon_bytes = f64_le(&lons);

    let chunk_10 = f32_le(&[10.0; 16]);
    let chunk_200 = f32_le(&[200.0; 16]);

    let zmeta = json!({
        "zarr_consolidated_format": 1,
        "record_size": 4,
        "metadata": {
            ".zgroup": { "zarr_format": 2 },
            ".zattrs": {},
            "lat/.zarray": {
                "zarr_format": 2,
                "shape": [4],
                "chunks": [4],
                "dtype": "<f8",
                "fill_value": "NaN",
                "order": "C",
                "dimension_separator": ".",
                "filters": null,
                "compressor": null
            },
            "lat/.zattrs": {
                "_ARRAY_DIMENSIONS": ["lat"],
                "standard_name": "latitude",
                "units": "degrees_north"
            },
            "lon/.zarray": {
                "zarr_format": 2,
                "shape": [4],
                "chunks": [4],
                "dtype": "<f8",
                "fill_value": "NaN",
                "order": "C",
                "dimension_separator": ".",
                "filters": null,
                "compressor": null
            },
            "lon/.zattrs": {
                "_ARRAY_DIMENSIONS": ["lon"],
                "standard_name": "longitude",
                "units": "degrees_east"
            },
            "v/.zarray": {
                "zarr_format": 2,
                "shape": [4, 4],
                "chunks": [4, 4],
                "dtype": "<f4",
                "fill_value": "NaN",
                "order": "C",
                "dimension_separator": ".",
                "filters": null,
                "compressor": null
            },
            "v/.zattrs": {
                "_ARRAY_DIMENSIONS": ["lat", "lon"]
            }
        }
    });
    let zmeta_bytes = serde_json::to_vec(&zmeta).expect("serialize .zmetadata");
    let lat_parq = build_refs_parquet(&[("", 0, 0, Some(&lat_bytes))]);
    let lon_parq = build_refs_parquet(&[("", 0, 0, Some(&lon_bytes))]);

    (zmeta_bytes, lat_parq, lon_parq, chunk_10, chunk_200)
}

async fn get_ok_point(engine: &Arc<TileEngine>, uri: &str) -> f64 {
    get_ok_json(engine, uri).await["values"][0]
        .as_f64()
        .expect("point response value")
}

fn center_pixel_red(png: &[u8]) -> u8 {
    let (w, h, rgba) = decode_png_rgba(png);
    let off = ((h as usize / 2) * (w as usize) + (w as usize / 2)) * 4;
    rgba[off]
}

#[tokio::test]
async fn local_kerchunk_parquet_revalidates_replaced_refs_without_touching_zmetadata() {
    let dir = TempDir::new("kerchunk_parquet_local_1301");
    let store_dir = dir.path().join("store.parq");
    std::fs::create_dir_all(store_dir.join("lat")).unwrap();
    std::fs::create_dir_all(store_dir.join("lon")).unwrap();
    std::fs::create_dir_all(store_dir.join("v")).unwrap();

    let (zmeta_bytes, lat_parq, lon_parq, chunk_10, chunk_200) = build_kerchunk_parquet_fixture();
    let data_10_path = dir.path().join("data_10.bin");
    let data_200_path = dir.path().join("data_200.bin");
    std::fs::write(&data_10_path, &chunk_10).unwrap();
    std::fs::write(&data_200_path, &chunk_200).unwrap();

    std::fs::write(store_dir.join(".zmetadata"), &zmeta_bytes).unwrap();
    std::fs::write(store_dir.join("lat/refs.0.parq"), &lat_parq).unwrap();
    std::fs::write(store_dir.join("lon/refs.0.parq"), &lon_parq).unwrap();

    let refs_v1 = build_refs_parquet(&[(
        data_10_path.to_str().unwrap(),
        0,
        chunk_10.len() as i64,
        None,
    )]);
    let refs_v2 = build_refs_parquet(&[(
        data_200_path.to_str().unwrap(),
        0,
        chunk_200.len() as i64,
        None,
    )]);
    let v_refs_path = store_dir.join("v/refs.0.parq");
    std::fs::write(&v_refs_path, &refs_v1).unwrap();

    let store = Arc::new(cogzilla_io::CogStore::new(64 * 1024 * 1024));
    let engine = Arc::new(TileEngine::with_store_and_tile_cache(
        store,
        32 * 1024 * 1024,
    ));

    let url = store_dir.to_str().unwrap();
    let pt_uri = format!("/zarr/point/0.0,0.0?url={url}&variable=v");
    let tile_uri =
        format!("/zarr/tiles/WebMercatorQuad/0/0/0.png?url={url}&variable=v&rescale=0,250");
    let tile_unseen_uri =
        format!("/zarr/tiles/WebMercatorQuad/1/0/0.png?url={url}&variable=v&rescale=0,250");

    assert!((get_ok_point(&engine, &pt_uri).await - 10.0).abs() < 1e-3);
    let t1 = get(&engine, &tile_uri).await;
    assert_eq!(t1.status, StatusCode::OK);
    let r1 = center_pixel_red(&t1.body);
    assert!(r1 < 30, "expected low intensity for value 10, got {r1}");

    // Replace v/refs.0.parq in place via atomic rename without touching .zmetadata.
    let tmp_parq = store_dir.join("v/refs.0.parq.tmp");
    std::fs::write(&tmp_parq, &refs_v2).unwrap();
    std::fs::rename(&tmp_parq, &v_refs_path).unwrap();

    // Immediately (no sleep, .zmetadata untouched): point, cached tile, and never-requested tile
    // must all reflect 200!
    assert!(
        (get_ok_point(&engine, &pt_uri).await - 200.0).abs() < 1e-3,
        "local Kerchunk Parquet point must immediately serve 200 after replacing v/refs.0.parq"
    );

    let t2 = get(&engine, &tile_uri).await;
    assert_eq!(t2.status, StatusCode::OK);
    assert_ne!(
        t1.body, t2.body,
        "cached tile must be busted after replacing local v/refs.0.parq"
    );
    assert_ne!(
        t1.etag(),
        t2.etag(),
        "tile ETag must update after replacing local v/refs.0.parq"
    );
    let r2 = center_pixel_red(&t2.body);
    assert!(r2 > 180, "expected high intensity for value 200, got {r2}");

    let t_unseen = get(&engine, &tile_unseen_uri).await;
    assert_eq!(t_unseen.status, StatusCode::OK);
    let r_unseen = center_pixel_red(&t_unseen.body);
    assert!(
        r_unseen > 180,
        "never-requested tile must also reflect 200, got {r_unseen}"
    );
}

#[tokio::test]
async fn http_kerchunk_parquet_revalidates_replaced_refs_after_ttl_without_touching_zmetadata() {
    let srv = MockHttpRangeServer::start().await;
    let ttl = Duration::from_millis(80);

    let (zmeta_bytes, lat_parq, lon_parq, chunk_10, chunk_200) = build_kerchunk_parquet_fixture();
    let data_10_url = srv.put("/data_10.bin", chunk_10.clone(), "\"d10\"").await;
    let data_200_url = srv
        .put("/data_200.bin", chunk_200.clone(), "\"d200\"")
        .await;

    srv.put("/store.parq/.zmetadata", zmeta_bytes.clone(), "\"meta-v1\"")
        .await;
    srv.put("/store.parq/lat/refs.0.parq", lat_parq, "\"lat-v1\"")
        .await;
    srv.put("/store.parq/lon/refs.0.parq", lon_parq, "\"lon-v1\"")
        .await;

    let refs_v1 = build_refs_parquet(&[(&data_10_url, 0, chunk_10.len() as i64, None)]);
    let refs_v2 = build_refs_parquet(&[(&data_200_url, 0, chunk_200.len() as i64, None)]);
    srv.put("/store.parq/v/refs.0.parq", refs_v1.clone(), "\"refs-v1\"")
        .await;

    let mut store = cogzilla_io::CogStore::new(64 * 1024 * 1024);
    store.remote_cache_ttl = ttl;
    let engine = Arc::new(TileEngine::with_store_and_tile_cache(
        Arc::new(store),
        32 * 1024 * 1024,
    ));

    let store_url = format!("{}/store.parq", srv.base_url);
    let pt_uri = format!("/zarr/point/0.0,0.0?url={store_url}&variable=v");
    let tile_uri =
        format!("/zarr/tiles/WebMercatorQuad/0/0/0.png?url={store_url}&variable=v&rescale=0,250");

    assert!((get_ok_point(&engine, &pt_uri).await - 10.0).abs() < 1e-3);
    let t1 = get(&engine, &tile_uri).await;
    assert_eq!(t1.status, StatusCode::OK);
    let r1 = center_pixel_red(&t1.body);
    assert!(r1 < 30, "expected low intensity for value 10, got {r1}");

    // Replace v/refs.0.parq with new ETag pointing to 200 without touching .zmetadata.
    srv.put("/store.parq/v/refs.0.parq", refs_v2, "\"refs-v2\"")
        .await;

    // Wait past remote_cache_ttl so store revalidation runs.
    tokio::time::sleep(ttl + Duration::from_millis(40)).await;

    assert!(
        (get_ok_point(&engine, &pt_uri).await - 200.0).abs() < 1e-3,
        "HTTP Kerchunk Parquet point must serve 200 after TTL expiry without touching .zmetadata"
    );

    let t2 = get(&engine, &tile_uri).await;
    assert_eq!(t2.status, StatusCode::OK);
    assert_ne!(
        t1.body, t2.body,
        "cached HTTP tile must be busted after v/refs.0.parq ETag changes"
    );
    assert_ne!(
        t1.etag(),
        t2.etag(),
        "HTTP tile ETag must update after v/refs.0.parq ETag changes"
    );
    let r2 = center_pixel_red(&t2.body);
    assert!(r2 > 180, "expected high intensity for value 200, got {r2}");

    // Also verify that touching .zmetadata AND replacing v/refs.0.parq never hits stale
    // URL-keyed remote_chunks / shard_indexes entries.
    srv.put("/store.parq/.zmetadata", zmeta_bytes, "\"meta-v2\"")
        .await;
    srv.put("/store.parq/v/refs.0.parq", refs_v1, "\"refs-v3\"")
        .await;
    tokio::time::sleep(ttl + Duration::from_millis(40)).await;

    assert!(
        (get_ok_point(&engine, &pt_uri).await - 10.0).abs() < 1e-3,
        "HTTP Kerchunk Parquet must serve fresh v/refs.0.parq after .zmetadata ETag changes"
    );
}

/// #3471: TTL revalidation of an unchanged store must keep the tile `ETag` and every cached
/// footer, row group and chunk, whichever validator headers the origin sends.
#[tokio::test]
async fn unchanged_http_zarr_kerchunk_parquet_keeps_etag_and_caches_across_ttl() {
    const LM: &str = "Tue, 22 Dec 2026 00:00:00 GMT";
    let ttl = Duration::from_millis(80);

    for (send_etag, send_lm) in [(true, false), (true, true), (false, true)] {
        let files = Arc::new(Mutex::new(HashMap::<String, Vec<u8>>::new()));
        let log = Arc::new(Mutex::new(Vec::<(String, String, Option<String>)>::new()));
        let (served, seen) = (Arc::clone(&files), Arc::clone(&log));
        let srv = MockHttpServer::spawn(move |req| {
            let range = req.header("range").map(str::to_string);
            seen.lock()
                .unwrap()
                .push((req.method.clone(), req.path.clone(), range));
            let files = served.lock().unwrap();
            let Some(data) = files.get(&req.path) else {
                return MockResponse::status(404, []);
            };
            let mut resp = if req.method == "HEAD" {
                MockResponse::ok([]).header("content-length", data.len().to_string())
            } else {
                MockResponse::range_bytes(&req, data)
            };
            if send_etag {
                resp = resp.header("etag", format!("\"{}\"", req.path));
            }
            if send_lm {
                resp = resp.header("last-modified", LM);
            }
            resp
        })
        .await;

        let (zmeta, lat_parq, lon_parq, chunk_10, _) = build_kerchunk_parquet_fixture();
        let target = format!("{}/data.bin", srv.url());
        let refs = build_refs_parquet(&[(&target, 0, chunk_10.len() as i64, None)]);
        files.lock().unwrap().extend([
            ("/data.bin".to_string(), chunk_10),
            ("/store.parq/.zmetadata".to_string(), zmeta),
            ("/store.parq/lat/refs.0.parq".to_string(), lat_parq),
            ("/store.parq/lon/refs.0.parq".to_string(), lon_parq),
            ("/store.parq/v/refs.0.parq".to_string(), refs),
        ]);

        let mut store = cogzilla_io::CogStore::new(64 * 1024 * 1024);
        store.remote_cache_ttl = ttl;
        // No tile cache: every request renders, so a dropped cache shows up as a refetch.
        let engine = Arc::new(TileEngine::with_store_and_tile_cache(Arc::new(store), 0));
        let uri = format!(
            "/zarr/tiles/WebMercatorQuad/0/0/0.png?url={}/store.parq&variable=v&rescale=0,250",
            srv.url()
        );
        let case = format!("etag={send_etag} last_modified={send_lm}");

        let first = get(&engine, &uri).await;
        assert_eq!(first.status, StatusCode::OK, "{case}");
        let etag = first.etag().expect("tile ETag").to_string();
        log.lock().unwrap().clear();

        for round in 2..=4 {
            tokio::time::sleep(ttl + Duration::from_millis(40)).await;
            let again = get(&engine, &uri).await;
            assert_eq!(again.etag(), Some(etag.as_str()), "{case} request {round}");
        }
        tokio::time::sleep(ttl + Duration::from_millis(40)).await;
        let cond = get_hdrs(&engine, &uri, &[("if-none-match", &etag)]).await;
        assert_eq!(cond.status, StatusCode::NOT_MODIFIED, "{case}");

        // Revalidation is `HEAD`s and 1-byte probes; anything else is a dropped cache.
        let log = log.lock().unwrap();
        let refetched: Vec<_> = log
            .iter()
            .filter(|(method, _, range)| method == "GET" && range.as_deref() != Some("bytes=0-0"))
            .collect();
        assert!(refetched.is_empty(), "{case}: {refetched:?}");
        assert!(
            log.iter().any(|(_, p, _)| p.ends_with("v/refs.0.parq")),
            "{case}: partitions were not revalidated"
        );
    }
}
