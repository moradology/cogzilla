//! Regression tests for GitHub issue #1268:
//! Startup `--mosaic` / `COGZILLA_MOSAIC` catalogs (both local JSON/STAC/MosaicJSON and
//! local GeoParquet, plus remote HTTP JSON catalogs) must revalidate on source change even
//! when `TileCache` is enabled (`--tile-cache-mb 64`).

use crate::common;
use std::sync::Arc;
use std::time::Duration;

use cogzilla_catalog::geoparquet::test_fixtures::build_custom_stac_geoparquet;
use common::{MockHttpRangeServer, get, get_ok_json, send};
use hyper::StatusCode;
use serde_json::json;

fn mk_single_band_tif(bbox: [f64; 4], w: u32, h: u32, val: f32) -> Vec<u8> {
    common::GeoTiffBuilder::new(w, h)
        .geo_4326_bbox(bbox)
        .pixels_f32(&vec![val; (w as usize) * (h as usize)])
        .build()
}

fn center_f32_pixel(body: &[u8]) -> f32 {
    assert!(
        body.len() >= 256 * 256 * 4,
        "expected at least 256x256 f32 pixels, got {} bytes",
        body.len()
    );
    let idx = (128 * 256 + 128) * 4;
    f32::from_le_bytes([body[idx], body[idx + 1], body[idx + 2], body[idx + 3]])
}

fn first_point_value(v: &serde_json::Value) -> f64 {
    v["assets"][0]["values"][0]
        .as_f64()
        .unwrap_or_else(|| panic!("expected numeric point value in response: {v}"))
}

fn run_on_large_stack<F, Fut>(f: F)
where
    F: FnOnce() -> Fut + Send + 'static,
    Fut: std::future::Future<Output = ()>,
{
    let handle = std::thread::Builder::new()
        .stack_size(8 * 1024 * 1024)
        .spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            rt.block_on(f());
        })
        .unwrap();
    handle.join().unwrap();
}

fn temp_test_dir(tag: &str) -> std::path::PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "cogzilla-startup-mosaic-1268-{tag}-{}-{nanos}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn boot_cfg_64mb() -> cogzilla_api::EngineBootConfig {
    cogzilla_api::EngineBootConfig {
        cache_mb: 16,
        tile_cache_mb: 64,
        zarr_cache_mb: 144,
        pmtiles_cache_mb: 80,
        disk_cache_mb: 0,
        disk_cache_dir: None,
        max_working_mem_mb: None,
        trust_proxy_headers: false,
        public_url: None,
        disable_html_ui: false,
        accept_negotiation: false,
        range_coalesce_ms: 0,
        range_coalesce_max_ms: 0,
        proj_data_dir: None,
        datum_grids: Vec::new(),
        proj_network: false,
        proj_network_url: None,
        proj_strict_grids: false,
    }
}

#[test]
fn startup_local_json_catalog_revalidates_on_atomic_rename_with_tile_cache() {
    run_on_large_stack(startup_local_json_catalog_revalidates_impl);
}

async fn startup_local_json_catalog_revalidates_impl() {
    let root = temp_test_dir("json");
    let cog_1000 = root.join("scene_1000.tif");
    let cog_3000 = root.join("scene_3000.tif");
    std::fs::write(
        &cog_1000,
        mk_single_band_tif([0.0, 0.0, 45.0, 45.0], 64, 64, 1000.0),
    )
    .unwrap();
    std::fs::write(
        &cog_3000,
        mk_single_band_tif([0.0, 0.0, 45.0, 45.0], 64, 64, 3000.0),
    )
    .unwrap();

    let json_path = root.join("sm_doc.json");
    let v1_doc = json!([
        { "url": cog_1000.to_str().unwrap(), "bbox": [0.0, 0.0, 45.0, 45.0] }
    ])
    .to_string();
    std::fs::write(&json_path, &v1_doc).unwrap();

    let spec = format!("sm_doc={}", json_path.display());
    let engine = cogzilla_api::boot_engine(Some(boot_cfg_64mb()), &[spec], true)
        .await
        .expect("boot_engine should register startup JSON mosaic");

    let point_uri = "/mosaic/sm_doc/point/22.5,22.5";
    let tile_uri = "/mosaic/sm_doc/tiles/WebMercatorQuad/3/4/3.f32?return_mask=false";

    // 1. Before replacement: read point and tile twice (second tile hits 64 MiB TileCache).
    let p1 = Box::pin(get_ok_json(&engine, point_uri)).await;
    assert!(
        (first_point_value(&p1) - 1000.0).abs() < 1e-3,
        "expected 1000, got {p1}"
    );

    let t1 = Box::pin(get(&engine, tile_uri)).await;
    assert_eq!(t1.status, StatusCode::OK);
    assert!((center_f32_pixel(&t1.body) - 1000.0).abs() < 1e-3);
    let etag_v1 = t1.header("etag").map(str::to_string);

    let t1_cached = Box::pin(get(&engine, tile_uri)).await;
    assert_eq!(t1_cached.status, StatusCode::OK);
    assert!((center_f32_pixel(&t1_cached.body) - 1000.0).abs() < 1e-3);

    // 2. Atomically replace sm_doc.json via rename to point at scene_3000.tif.
    let v2_doc = json!([
        { "url": cog_3000.to_str().unwrap(), "bbox": [0.0, 0.0, 45.0, 45.0] }
    ])
    .to_string();
    let tmp_path = root.join("sm_doc.json.tmp");
    std::fs::write(&tmp_path, &v2_doc).unwrap();
    std::fs::rename(&tmp_path, &json_path).unwrap();

    // 3. Immediately after rename: both point and tile must return 3000.
    let p2 = Box::pin(get_ok_json(&engine, point_uri)).await;
    assert!(
        (first_point_value(&p2) - 3000.0).abs() < 1e-3,
        "point must return 3000 immediately after JSON catalog rename, got {p2}"
    );

    let t2 = Box::pin(get(&engine, tile_uri)).await;
    assert_eq!(t2.status, StatusCode::OK);
    assert!(
        (center_f32_pixel(&t2.body) - 3000.0).abs() < 1e-3,
        "tile must return 3000 immediately after JSON catalog rename, got {}",
        center_f32_pixel(&t2.body)
    );
    assert_ne!(
        etag_v1.as_deref(),
        t2.header("etag"),
        "tile ETag must change after JSON catalog replacement"
    );

    // 4. Startup catalog remains protected against DELETE /mosaic/{name} (#1209).
    let del = Box::pin(send(&engine, "DELETE", "/mosaic/sm_doc", &[], None)).await;
    assert_eq!(del.status, StatusCode::FORBIDDEN);

    // 5. POST /admin/clear-cache succeeds and subsequent requests continue to work.
    let clear = Box::pin(send(&engine, "POST", "/admin/clear-cache", &[], None)).await;
    assert_eq!(clear.status, StatusCode::OK);
    let t3 = Box::pin(get(&engine, tile_uri)).await;
    assert_eq!(t3.status, StatusCode::OK);
    assert!((center_f32_pixel(&t3.body) - 3000.0).abs() < 1e-3);

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn startup_local_geoparquet_catalog_revalidates_on_atomic_rename_with_tile_cache() {
    run_on_large_stack(startup_local_geoparquet_catalog_revalidates_impl);
}

async fn startup_local_geoparquet_catalog_revalidates_impl() {
    let root = temp_test_dir("parquet");
    let cog_1000 = root.join("scene_1000.tif");
    let cog_3000 = root.join("scene_3000.tif");
    std::fs::write(
        &cog_1000,
        mk_single_band_tif([0.0, 0.0, 45.0, 45.0], 64, 64, 1000.0),
    )
    .unwrap();
    std::fs::write(
        &cog_3000,
        mk_single_band_tif([0.0, 0.0, 45.0, 45.0], 64, 64, 3000.0),
    )
    .unwrap();

    let parquet_path = root.join("sp_doc.parquet");
    let (p_v1, _) =
        build_custom_stac_geoparquet(&[([0.0, 0.0, 45.0, 45.0], cog_1000.to_str().unwrap())]);
    std::fs::write(&parquet_path, p_v1).unwrap();

    let spec = format!("sp_doc={}", parquet_path.display());
    let engine = cogzilla_api::boot_engine(Some(boot_cfg_64mb()), &[spec], true)
        .await
        .expect("boot_engine should register startup GeoParquet mosaic");

    let point_uri = "/mosaic/sp_doc/point/22.5,22.5?assets=visual";
    let tile_uri = "/mosaic/sp_doc/tiles/WebMercatorQuad/3/4/3.f32?assets=visual&return_mask=false";

    // 1. Before replacement: read point and tile twice (warming 64 MiB TileCache).
    let p1 = Box::pin(get_ok_json(&engine, point_uri)).await;
    assert!(
        (first_point_value(&p1) - 1000.0).abs() < 1e-3,
        "expected 1000, got {p1}"
    );

    let t1 = Box::pin(get(&engine, tile_uri)).await;
    assert_eq!(t1.status, StatusCode::OK);
    assert!((center_f32_pixel(&t1.body) - 1000.0).abs() < 1e-3);
    let etag_v1 = t1.header("etag").map(str::to_string);

    let t1_cached = Box::pin(get(&engine, tile_uri)).await;
    assert_eq!(t1_cached.status, StatusCode::OK);
    assert!((center_f32_pixel(&t1_cached.body) - 1000.0).abs() < 1e-3);

    // 2. Atomically replace sp_doc.parquet via rename to point at scene_3000.tif.
    let (p_v2, _) =
        build_custom_stac_geoparquet(&[([0.0, 0.0, 45.0, 45.0], cog_3000.to_str().unwrap())]);
    let tmp_path = root.join("sp_doc.parquet.tmp");
    std::fs::write(&tmp_path, p_v2).unwrap();
    std::fs::rename(&tmp_path, &parquet_path).unwrap();

    // 3. Immediately after rename: both point and tile must return 3000.
    let p2 = Box::pin(get_ok_json(&engine, point_uri)).await;
    assert!(
        (first_point_value(&p2) - 3000.0).abs() < 1e-3,
        "point must return 3000 immediately after GeoParquet rename, got {p2}"
    );

    let t2 = Box::pin(get(&engine, tile_uri)).await;
    assert_eq!(t2.status, StatusCode::OK);
    assert!(
        (center_f32_pixel(&t2.body) - 3000.0).abs() < 1e-3,
        "tile must return 3000 immediately after GeoParquet rename, got {}",
        center_f32_pixel(&t2.body)
    );
    assert_ne!(
        etag_v1.as_deref(),
        t2.header("etag"),
        "tile ETag must change after GeoParquet replacement"
    );

    // 4. Startup catalog remains protected against DELETE /mosaic/{name} (#1209).
    let del = Box::pin(send(&engine, "DELETE", "/mosaic/sp_doc", &[], None)).await;
    assert_eq!(del.status, StatusCode::FORBIDDEN);

    // 5. POST /admin/clear-cache clears geoparquet_cache and tile_cache.
    assert!(!engine.geoparquet_cache.is_empty());
    let clear = Box::pin(send(&engine, "POST", "/admin/clear-cache", &[], None)).await;
    assert_eq!(clear.status, StatusCode::OK);
    assert!(engine.geoparquet_cache.is_empty());
    assert_eq!(engine.tile_cache.current_bytes(), 0);

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn startup_remote_http_json_catalog_revalidates_after_ttl_with_etag() {
    run_on_large_stack(startup_remote_http_json_catalog_revalidates_impl);
}

async fn startup_remote_http_json_catalog_revalidates_impl() {
    let srv = MockHttpRangeServer::start().await;
    let u1000 = srv
        .put(
            "/scene_1000.tif",
            mk_single_band_tif([0.0, 0.0, 45.0, 45.0], 64, 64, 1000.0),
            "\"cog-1000\"",
        )
        .await;
    let u3000 = srv
        .put(
            "/scene_3000.tif",
            mk_single_band_tif([0.0, 0.0, 45.0, 45.0], 64, 64, 3000.0),
            "\"cog-3000\"",
        )
        .await;

    let v1_doc = json!([{ "url": u1000, "bbox": [0.0, 0.0, 45.0, 45.0] }]).to_string();
    let v2_doc = json!([{ "url": u3000, "bbox": [0.0, 0.0, 45.0, 45.0] }]).to_string();
    let cat_url = srv
        .put("/catalog.json", v1_doc.clone().into_bytes(), "\"cat-v1\"")
        .await;

    let mut store = cogzilla_io::CogStore::new(16 * 1024 * 1024);
    store.remote_cache_ttl = Duration::from_millis(500);
    let engine = Arc::new(cogzilla_server::TileEngine::with_store_and_tile_cache(
        Arc::new(store),
        64 * 1024 * 1024,
    ));

    engine
        .register_startup_json_catalog("remote_doc", cat_url)
        .await
        .expect("startup remote JSON catalog should load");
    assert_eq!(srv.stats.count_path_hits("/catalog.json"), 1);

    let point_uri = "/mosaic/remote_doc/point/22.5,22.5";
    let tile_uri = "/mosaic/remote_doc/tiles/WebMercatorQuad/3/4/3.f32?return_mask=false";

    // 1. Within TTL: serves 1000 with zero additional requests to /catalog.json.
    let p1 = Box::pin(get_ok_json(&engine, point_uri)).await;
    assert!((first_point_value(&p1) - 1000.0).abs() < 1e-3);
    let t1 = Box::pin(get(&engine, tile_uri)).await;
    assert_eq!(t1.status, StatusCode::OK);
    assert!((center_f32_pixel(&t1.body) - 1000.0).abs() < 1e-3);
    assert_eq!(
        srv.stats.count_path_hits("/catalog.json"),
        1,
        "within remote_cache_ttl, /catalog.json must not be re-fetched"
    );

    // 2. After TTL with unchanged ETag: conditional GET receives 304 Not Modified and keeps serving 1000.
    tokio::time::sleep(Duration::from_millis(600)).await;
    let t1_reval = Box::pin(get(&engine, tile_uri)).await;
    assert_eq!(t1_reval.status, StatusCode::OK);
    assert!((center_f32_pixel(&t1_reval.body) - 1000.0).abs() < 1e-3);
    assert_eq!(
        srv.stats.count_path_hits("/catalog.json"),
        2,
        "after remote_cache_ttl, conditional revalidation GET must be issued"
    );

    // 3. Update remote /catalog.json with a new ETag and wait past TTL -> must serve 3000.
    srv.put("/catalog.json", v2_doc.into_bytes(), "\"cat-v2\"")
        .await;
    tokio::time::sleep(Duration::from_millis(600)).await;

    let p2 = Box::pin(get_ok_json(&engine, point_uri)).await;
    assert!(
        (first_point_value(&p2) - 3000.0).abs() < 1e-3,
        "point must serve 3000 after remote ETag change + TTL expiry, got {p2}"
    );
    let t2 = Box::pin(get(&engine, tile_uri)).await;
    assert_eq!(t2.status, StatusCode::OK);
    assert!(
        (center_f32_pixel(&t2.body) - 3000.0).abs() < 1e-3,
        "tile must serve 3000 after remote ETag change + TTL expiry, got {}",
        center_f32_pixel(&t2.body)
    );
    assert_eq!(srv.stats.count_path_hits("/catalog.json"), 3);

    // 4. POST /admin/clear-cache forces immediate reload without waiting for remote_cache_ttl.
    srv.put("/catalog.json", v1_doc.into_bytes(), "\"cat-v3\"")
        .await;
    let clear = Box::pin(send(&engine, "POST", "/admin/clear-cache", &[], None)).await;
    assert_eq!(clear.status, StatusCode::OK);

    let p3 = Box::pin(get_ok_json(&engine, point_uri)).await;
    assert!(
        (first_point_value(&p3) - 1000.0).abs() < 1e-3,
        "POST /admin/clear-cache must force immediate reload of remote startup JSON catalog, got {p3}"
    );

    // 5. Startup remote catalog remains protected against DELETE /mosaic/{name}.
    let del = Box::pin(send(&engine, "DELETE", "/mosaic/remote_doc", &[], None)).await;
    assert_eq!(del.status, StatusCode::FORBIDDEN);

    srv.abort();
}
