//! Integration tests for `/zarr/*` HTTP metadata routes (#372), error status table (#388),
//! and pre-fetch safety caps (#386).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use bytes::Bytes;
use cogzilla_server::engine::TileEngine;
use cogzilla_server::http::handle_request;
use http_body_util::{BodyExt, Full};
use hyper::{Request, StatusCode};
use serde_json::{Value, json};

fn zarr_fixtures_dir() -> Option<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../benches/fixtures/zarr");
    dir.is_dir().then_some(dir)
}

fn test_engine() -> Arc<TileEngine> {
    Arc::new(TileEngine::new(64 * 1024 * 1024))
}

async fn get_json(engine: &Arc<TileEngine>, uri: &str) -> (StatusCode, Value) {
    let req = Request::builder()
        .method("GET")
        .uri(uri)
        .body(Full::new(Bytes::new()))
        .unwrap();
    let resp = handle_request(Arc::clone(engine), req).await.unwrap();
    let status = resp.status();
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    let val: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    (status, val)
}

#[tokio::test]
async fn zarr_metadata_routes_answer_for_v2_v3_sharded_and_3d_time() {
    let Some(dir) = zarr_fixtures_dir() else {
        eprintln!("skipping: benches/fixtures/zarr not generated");
        return;
    };

    let engine = test_engine();

    // Test v2 consolidated, v3 consolidated, and v3 sharded stores
    for (store_name, var_name, expected_ver, expected_sharded) in [
        ("v2_consolidated.zarr", "temp", 2, false),
        ("v3_consolidated.zarr", "temp", 3, false),
        ("v3_sharded.zarr", "data", 3, true),
    ] {
        let url = dir.join(store_name).to_string_lossy().to_string();

        // 1. /zarr/info
        let (st, info) = get_json(&engine, &format!("/zarr/info?url={url}")).await;
        assert_eq!(st, StatusCode::OK, "info failed for {store_name}: {info}");
        assert_eq!(info["variable"], var_name);
        assert_eq!(info["width"], 128);
        assert_eq!(info["height"], 128);
        assert_eq!(info["dtype"], "float32");

        // 2. /zarr/info.geojson
        let (st, gj) = get_json(&engine, &format!("/zarr/info.geojson?url={url}")).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(gj["type"], "Feature");
        assert_eq!(gj["geometry"]["type"], "Polygon");
        assert_eq!(gj["properties"]["variable"], var_name);

        // 3. /zarr/bounds
        let (st, b) = get_json(&engine, &format!("/zarr/bounds?url={url}")).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(b["bounds"].as_array().unwrap().len(), 4);

        // 4. /zarr/validate
        let (st, val) = get_json(&engine, &format!("/zarr/validate?url={url}")).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(val["valid"], true);
        assert_eq!(val["version"], expected_ver);
        assert_eq!(val["consolidated"], true);
        assert_eq!(val["sharded"], expected_sharded);
        assert_eq!(val["regular_grid"], true);

        // 5. /zarr/dataset/ & /zarr/dataset/keys
        let (st, keys) = get_json(&engine, &format!("/zarr/dataset/keys?url={url}")).await;
        assert_eq!(st, StatusCode::OK);
        assert!(keys.as_array().unwrap().contains(&Value::String(var_name.into())));

        // 6. /zarr/dataset/dimensions
        let (st, dims) = get_json(&engine, &format!("/zarr/dataset/dimensions?url={url}")).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(dims["x"], 128);
        assert_eq!(dims["y"], 128);

        // 7. /zarr/dataset/dict
        let (st, dict) = get_json(&engine, &format!("/zarr/dataset/dict?url={url}")).await;
        assert_eq!(st, StatusCode::OK);
        assert!(dict["data_vars"].get(var_name).is_some());
    }

    // 8. /zarr/dataset/coordinates/time & show_times=true on 3D noleap store
    let t_url = dir.join("time_3d_noleap.zarr").to_string_lossy().to_string();
    let (st, t_coord) = get_json(
        &engine,
        &format!("/zarr/dataset/coordinates/time?url={t_url}&decode_times=true"),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let times = t_coord["data"].as_array().unwrap();
    assert_eq!(times[0], "2000-01-01T00:00:00");
    assert_eq!(times[2], "2000-03-01T00:00:00");

    let (st, t_raw) = get_json(
        &engine,
        &format!("/zarr/dataset/coordinates/time?url={t_url}&decode_times=false"),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(t_raw["data"][2], 59.0);

    // 9. Monotonic non-uniform 1D fixture validates as rectilinear
    let irr_url = dir.join("irregular_coords.zarr").to_string_lossy().to_string();
    let (st, val) = get_json(&engine, &format!("/zarr/validate?url={irr_url}")).await;
    assert_eq!(st, StatusCode::OK, "validate failed: {val}");
    assert_eq!(val["valid"], true);
    assert_eq!(val["regular_grid"], false);
    assert_eq!(val["grid_type"], "rectilinear");

    // 10. Non-existent store returns 404
    let (st, _) = get_json(&engine, "/zarr/info?url=/nonexistent/store.zarr").await;
    assert_eq!(st, StatusCode::NOT_FOUND);
}

async fn get_bytes(
    engine: &Arc<TileEngine>,
    uri: &str,
    if_none_match: Option<&str>,
) -> (StatusCode, Option<String>, Bytes) {
    let mut b = Request::builder().method("GET").uri(uri);
    if let Some(inm) = if_none_match {
        b = b.header("If-None-Match", inm);
    }
    let req = b.body(Full::new(Bytes::new())).unwrap();
    let resp = handle_request(Arc::clone(engine), req).await.unwrap();
    let status = resp.status();
    let etag = resp
        .headers()
        .get("etag")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    (status, etag, body)
}

#[tokio::test]
async fn zarr_raster_routes_and_geotiff_twin_http_tile_parity() {
    let Some(dir) = zarr_fixtures_dir() else {
        eprintln!("skipping: benches/fixtures/zarr not generated");
        return;
    };

    let engine = test_engine();
    let zarr_url = dir.join("geotiff_twin.zarr").to_string_lossy().to_string();
    let tif_url = dir.join("geotiff_twin.tif").to_string_lossy().to_string();

    // 1. TileJSON, Map HTML, WMTS, and OGC Tilesets
    let (st, tj) = get_json(
        &engine,
        &format!("/zarr/WebMercatorQuad/tilejson.json?url={zarr_url}"),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "tilejson failed: {tj}");
    assert_eq!(tj["tilejson"], "3.0.0");
    assert!(tj["tiles"][0].as_str().unwrap().contains("/zarr/tiles/WebMercatorQuad/"));

    let (st, _, html_body) = get_bytes(
        &engine,
        &format!("/zarr/WebMercatorQuad/map.html?url={zarr_url}"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(std::str::from_utf8(&html_body).unwrap().contains("tilejson.json"));

    let (st, _, wmts_body) = get_bytes(
        &engine,
        &format!("/zarr/WebMercatorQuad/WMTSCapabilities.xml?url={zarr_url}"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(std::str::from_utf8(&wmts_body).unwrap().contains("Capabilities"));

    let (st, tlist) = get_json(&engine, &format!("/zarr/tiles?url={zarr_url}")).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(tlist["tilesets"].as_array().unwrap().len(), 13);

    // 2. HTTP tile parity: /zarr/tiles/WebMercatorQuad/10/163/395.png vs /cog/tiles/...
    let zarr_tile_uri = format!(
        "/zarr/tiles/WebMercatorQuad/10/163/395.png?url={zarr_url}&rescale=100,900&colormap_name=viridis&resampling=bilinear"
    );
    let cog_tile_uri = format!(
        "/cog/tiles/WebMercatorQuad/10/163/395.png?url={tif_url}&rescale=100,900&colormap_name=viridis&resampling=bilinear"
    );
    let (z_st, z_etag, z_png) = get_bytes(&engine, &zarr_tile_uri, None).await;
    let (c_st, _, c_png) = get_bytes(&engine, &cog_tile_uri, None).await;
    assert_eq!(z_st, StatusCode::OK);
    assert_eq!(c_st, StatusCode::OK);
    assert_eq!(z_png, c_png, "HTTP /zarr/tiles PNG must be byte-identical to /cog/tiles PNG");

    // 3. ETag + If-None-Match -> 304 Not Modified
    let etag = z_etag.expect("expected ETag header on /zarr/tiles");
    let (st304, _, body304) = get_bytes(&engine, &zarr_tile_uri, Some(&etag)).await;
    assert_eq!(st304, StatusCode::NOT_MODIFIED);
    assert!(body304.is_empty());

    // 4. Out-of-bounds tile returns 404
    let (st404, _, _) = get_bytes(
        &engine,
        &format!("/zarr/tiles/WebMercatorQuad/10/0/0.png?url={zarr_url}"),
        None,
    )
    .await;
    assert_eq!(st404, StatusCode::NOT_FOUND);

    // 5. Foreign TMS (WorldCRS84Quad) works too
    let (st_crs84, _, body_crs84) = get_bytes(
        &engine,
        &format!("/zarr/tiles/WorldCRS84Quad/8/81/74.png?url={zarr_url}&rescale=100,900"),
        None,
    )
    .await;
    assert_eq!(st_crs84, StatusCode::OK);
    assert!(!body_crs84.is_empty());

    // 6. /zarr/point/{lon},{lat} matches /cog/point/{lon},{lat}
    let (zp_st, zp) = get_json(&engine, &format!("/zarr/point/-122.2,37.8?url={zarr_url}")).await;
    let (cp_st, cp) = get_json(&engine, &format!("/cog/point/-122.2,37.8?url={tif_url}")).await;
    assert_eq!(zp_st, StatusCode::OK);
    assert_eq!(cp_st, StatusCode::OK);
    let zv = zp["values"][0].as_f64().unwrap();
    let cv = cp["values"][0].as_f64().unwrap();
    assert!((zv - cv).abs() < 1e-4, "point mismatch: zarr={zv} cog={cv}");

    // 7. /zarr/preview and /zarr/bbox
    let (st_prev, _, prev_png) = get_bytes(
        &engine,
        &format!("/zarr/preview/128x128.png?url={zarr_url}&rescale=100,900"),
        None,
    )
    .await;
    assert_eq!(st_prev, StatusCode::OK);
    assert_eq!(&prev_png[0..4], b"\x89PNG");

    let (st_bbox, _, bbox_png) = get_bytes(
        &engine,
        &format!("/zarr/bbox/-122.5,37.5,-122.0,38.0/64x64.png?url={zarr_url}&rescale=100,900"),
        None,
    )
    .await;
    assert_eq!(st_bbox, StatusCode::OK);
    assert_eq!(&bbox_png[0..4], b"\x89PNG");

    // 7b. /zarr/tiles?algorithm=curvature, tri, roughness, tpi returns 200 PNG and Float32 NPY
    for qs in [
        "algorithm=curvature&algorithm_params=%7B%22kind%22%3A%22profile%22%7D",
        "algorithm=tri",
        "algorithm=roughness",
        "algorithm=tpi&algorithm_params=%7B%22radius%22%3A8%7D",
    ] {
        for ext in ["png", "npy"] {
            let (st_c, _, body_c) = get_bytes(
                &engine,
                &format!("/zarr/tiles/WebMercatorQuad/10/163/395.{ext}?url={zarr_url}&{qs}"),
                None,
            )
            .await;
            assert_eq!(st_c, StatusCode::OK, "zarr {qs} .{ext} failed");
            assert!(!body_c.is_empty());
        }
    }

    // 8. GET /zarr/statistics matches GET /cog/statistics
    let (zs_st, zstats) = get_json(&engine, &format!("/zarr/statistics?url={zarr_url}")).await;
    let (cs_st, cstats) = get_json(&engine, &format!("/cog/statistics?url={tif_url}&max_size=0")).await;
    assert_eq!(zs_st, StatusCode::OK);
    assert_eq!(cs_st, StatusCode::OK);
    assert_eq!(zstats["b1"]["count"], cstats["b1"]["count"]);
    assert!((zstats["b1"]["mean"].as_f64().unwrap() - cstats["b1"]["mean"].as_f64().unwrap()).abs() < 1e-4);

    // 9. POST /zarr/statistics matches POST /cog/statistics on the exact same polygon (#374)
    let poly = serde_json::json!({
        "type": "Feature",
        "geometry": {
            "type": "Polygon",
            "coordinates": [[
                [-122.4, 37.6],
                [-122.0, 37.6],
                [-122.0, 37.9],
                [-122.4, 37.9],
                [-122.4, 37.6]
            ]]
        },
        "properties": {}
    });
    let poly_bytes = Bytes::from(serde_json::to_vec(&poly).unwrap());

    let post_json = |uri: String, body: Bytes| {
        let eng = Arc::clone(&engine);
        async move {
            let req = Request::builder()
                .method("POST")
                .uri(&uri)
                .header("Content-Type", "application/json")
                .body(Full::new(body))
                .unwrap();
            let resp = handle_request(eng, req).await.unwrap();
            let st = resp.status();
            let b = resp.into_body().collect().await.unwrap().to_bytes();
            let v: Value = serde_json::from_slice(&b).unwrap_or(Value::Null);
            (st, v)
        }
    };

    let (zps_st, zps) = post_json(format!("/zarr/statistics?url={zarr_url}"), poly_bytes.clone()).await;
    let (cps_st, cps) = post_json(format!("/cog/statistics?url={tif_url}&max_size=0"), poly_bytes.clone()).await;
    assert_eq!(zps_st, StatusCode::OK, "POST /zarr/statistics failed: {zps}");
    assert_eq!(cps_st, StatusCode::OK);
    let zb1 = &zps["properties"]["statistics"]["b1"];
    let cb1 = &cps["properties"]["statistics"]["b1"];
    assert!((zb1["count"].as_f64().unwrap() - cb1["count"].as_f64().unwrap()).abs() < 1e-6);
    assert!((zb1["mean"].as_f64().unwrap() - cb1["mean"].as_f64().unwrap()).abs() < 1e-4);
    assert!((zb1["area"].as_f64().unwrap() - cb1["area"].as_f64().unwrap()).abs() < 1e-2);

    // 10. POST /zarr/feature/64x64.png returns a valid PNG
    let feat_req = Request::builder()
        .method("POST")
        .uri(format!("/zarr/feature/64x64.png?url={zarr_url}&rescale=100,900"))
        .header("Content-Type", "application/json")
        .body(Full::new(poly_bytes))
        .unwrap();
    let feat_resp = handle_request(Arc::clone(&engine), feat_req).await.unwrap();
    assert_eq!(feat_resp.status(), StatusCode::OK);
    let feat_png = feat_resp.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(&feat_png[0..4], b"\x89PNG");

    // 11. /metrics exposes Zarr counters (#386)
    let (mst, _, mbody) = get_bytes(&engine, "/metrics", None).await;
    assert_eq!(mst, StatusCode::OK);
    let mtxt = std::str::from_utf8(&mbody).unwrap();
    assert!(mtxt.contains("cogzilla_zarr_chunks_fetched_total"));
    assert!(mtxt.contains("cogzilla_zarr_chunk_holes_total"));
    assert!(mtxt.contains("cogzilla_zarr_bytes_decoded_total"));
    assert!(mtxt.contains("cogzilla_zarr_cap_refusals_total"));

    // 12. GeoZarr / OME-Zarr multiscales fixture serves low-zoom & high-zoom tiles (#375)
    let ms_url = dir.join("multiscale.zarr").to_string_lossy().to_string();
    let (st_lo, _, body_lo) = get_bytes(
        &engine,
        &format!("/zarr/tiles/WebMercatorQuad/9/81/197.png?url={ms_url}&rescale=100,900"),
        None,
    )
    .await;
    assert_eq!(st_lo, StatusCode::OK);
    assert_eq!(&body_lo[0..4], b"\x89PNG");

    let (st_hi, _, body_hi) = get_bytes(
        &engine,
        &format!("/zarr/tiles/WebMercatorQuad/11/327/791.png?url={ms_url}&rescale=100,900"),
        None,
    )
    .await;
    assert_eq!(st_hi, StatusCode::OK);
    assert_eq!(&body_hi[0..4], b"\x89PNG");

    // 13. Freshness & validator ETag (#387): mutating a local store invalidates ETag (200 not 304)
    let tmp_dir = std::env::temp_dir().join(format!("cogzilla_zarr_freshness_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    copy_dir_all(&dir.join("v3_consolidated.zarr"), &tmp_dir);
    let tmp_url = tmp_dir.to_string_lossy().to_string();
    let tile_uri = format!(
        "/zarr/tiles/WebMercatorQuad/9/81/197.png?url={tmp_url}&rescale=100,900"
    );
    let (st1, etag1, _) = get_bytes(&engine, &tile_uri, None).await;
    assert_eq!(st1, StatusCode::OK);
    let etag1 = etag1.expect("expected ETag");
    // Revalidate before mutation -> 304
    let (st304, _, _) = get_bytes(&engine, &tile_uri, Some(&etag1)).await;
    assert_eq!(st304, StatusCode::NOT_MODIFIED);

    // Mutate root zarr.json (simulating a store append / attribute update)
    let zjson_path = tmp_dir.join("zarr.json");
    let mut zjson = std::fs::read_to_string(&zjson_path).unwrap();
    zjson.push('\n'); // changes file length + mtime
    std::fs::write(&zjson_path, zjson).unwrap();

    // Revalidate with old ETag after mutation -> 200 OK with new ETag (NOT 304!)
    let (st2, etag2, body2) = get_bytes(&engine, &tile_uri, Some(&etag1)).await;
    assert_eq!(st2, StatusCode::OK, "mutated store must return 200, not stale 304");
    assert_ne!(etag2.as_deref(), Some(etag1.as_str()));
    assert_eq!(&body2[0..4], b"\x89PNG");

    // 14. HEAD /zarr/tiles returns 200 + ETag + Content-Length > 0 with empty body
    let head_req = Request::builder()
        .method(hyper::Method::HEAD)
        .uri(&tile_uri)
        .body(Full::new(Bytes::new()))
        .unwrap();
    let head_resp = handle_request(Arc::clone(&engine), head_req).await.unwrap();
    assert_eq!(head_resp.status(), StatusCode::OK);
    assert!(head_resp.headers().contains_key(hyper::header::ETAG));
    let cl: usize = head_resp
        .headers()
        .get(hyper::header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    assert!(cl > 0, "HEAD must advertise non-zero Content-Length");
    let head_body = head_resp.into_body().collect().await.unwrap().to_bytes();
    assert!(head_body.is_empty(), "HEAD body must be empty");

    // 15. Percent-encoded query key (%75%72%6C = "url") works (#408) & tiles_served incremented
    let pct_uri = format!("/zarr/bounds?%75%72%6C={tmp_url}");
    let (st_pct, v_pct) = get_json(&engine, &pct_uri).await;
    assert_eq!(st_pct, StatusCode::OK);
    assert!(v_pct["bounds"].is_array());
    assert!(
        engine.stats.tiles_served.load(std::sync::atomic::Ordering::Relaxed) > 0,
        "Zarr tile requests must increment engine.stats.tiles_served"
    );

    // 16. Unified TileCache seam (#542): format query/extension never collide in cache
    // and ETag uses the server-wide weak W/"cgz-..." format.
    assert!(
        etag1.starts_with("W/\"cgz-"),
        "expected unified weak ETag format, got {etag1}"
    );
    let png_fmt_uri = format!("/zarr/tiles/WebMercatorQuad/9/81/197?url={tmp_url}&rescale=100,900&format=png");
    let webp_fmt_uri = format!("/zarr/tiles/WebMercatorQuad/9/81/197?url={tmp_url}&rescale=100,900&format=webp");
    let (st_p, _, b_p) = get_bytes(&engine, &png_fmt_uri, None).await;
    let (st_w, _, b_w) = get_bytes(&engine, &webp_fmt_uri, None).await;
    assert_eq!(st_p, StatusCode::OK);
    assert_eq!(st_w, StatusCode::OK);
    assert_eq!(&b_p[0..4], b"\x89PNG");
    assert_eq!(&b_w[0..4], b"RIFF");
    assert!(
        engine.tile_cache.misses.load(std::sync::atomic::Ordering::Relaxed) > 0,
        "Zarr tile requests must go through TileCache::get_or_render (misses > 0)"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn zarr_tile_cache_coalesces_concurrent_requests() {
    let Some(dir) = zarr_fixtures_dir() else {
        return;
    };
    // Disable AIMD admission shedding so all 32 barrier-synchronized requests reach
    // `TileCache::get_or_render` even on low-vCPU CI runners where the default AIMD limit is <32.
    let engine = Arc::new(
        TileEngine::new(64 * 1024 * 1024)
            .with_aimd(cogzilla_server::aimd::AimdLimiter::new(false, 64, 1, 64, 1000)),
    );
    let zarr_url = dir.join("geotiff_twin.zarr").to_string_lossy().to_string();
    let uri = format!(
        "/zarr/tiles/WebMercatorQuad/10/163/395.png?url={zarr_url}&rescale=100,900&colormap_name=viridis&resampling=bilinear"
    );

    // Clear caches and launch 32 concurrent requests behind a barrier so they race into
    // `TileCache::get_or_render` on multiple OS threads.
    let barrier = Arc::new(tokio::sync::Barrier::new(32));
    let mut handles = Vec::with_capacity(32);
    for _ in 0..32 {
        let eng = Arc::clone(&engine);
        let u = uri.clone();
        let b = Arc::clone(&barrier);
        handles.push(tokio::spawn(async move {
            b.wait().await;
            get_bytes(&eng, &u, None).await
        }));
    }
    let mut first_body: Option<Bytes> = None;
    for h in handles {
        let (st, etag, body) = h.await.unwrap();
        assert_eq!(st, StatusCode::OK);
        assert!(etag.as_deref().unwrap_or("").starts_with("W/\"cgz-"));
        assert_eq!(&body[0..4], b"\x89PNG");
        if let Some(ref fb) = first_body {
            assert_eq!(&body, fb);
        } else {
            first_body = Some(body);
        }
    }
    let misses = engine.tile_cache.misses.load(std::sync::atomic::Ordering::Relaxed);
    let coalesced = engine.tile_cache.coalesced.load(std::sync::atomic::Ordering::Relaxed);
    assert!(
        coalesced > 0 && misses < 32,
        "expected concurrent /zarr/tiles burst to coalesce via get_or_render (misses={misses}, coalesced={coalesced})"
    );
    // #724: SAR speckle filters (lee, gamma_map) compose cleanly on /zarr/* routes too.
    let lee_uri = format!(
        "/zarr/tiles/WebMercatorQuad/10/163/395.png?url={zarr_url}&algorithm=lee&algorithm_params=%7B%22window%22%3A5%2C%22looks%22%3A4%7D&rescale=100,900&colormap_name=viridis"
    );
    let (st_lee, _, body_lee) = get_bytes(&engine, &lee_uri, None).await;
    assert_eq!(st_lee, StatusCode::OK);
    assert_eq!(&body_lee[0..4], b"\x89PNG");

    let gm_uri = format!(
        "/zarr/tiles/WebMercatorQuad/10/163/395.png?url={zarr_url}&algorithm=gamma_map&expression=db&algorithm_params=%7B%22window%22%3A5%2C%22looks%22%3A4%7D"
    );
    let (st_gm, _, body_gm) = get_bytes(&engine, &gm_uri, None).await;
    assert_eq!(st_gm, StatusCode::OK);
    assert_eq!(&body_gm[0..4], b"\x89PNG");

    let (st_db, _, b_db) = get_bytes(
        &engine,
        &format!("/zarr/preview.png?url={zarr_url}&expression=db&max_size=32"),
        None,
    )
    .await;
    assert_eq!(st_db, StatusCode::OK);
    assert_eq!(&b_db[0..4], b"\x89PNG");
}

fn copy_dir_all(src: &Path, dst: &Path) {
    std::fs::create_dir_all(dst).unwrap();
    for entry in std::fs::read_dir(src).unwrap() {
        let entry = entry.unwrap();
        let ty = entry.file_type().unwrap();
        if ty.is_dir() {
            copy_dir_all(&entry.path(), &dst.join(entry.file_name()));
        } else {
            std::fs::copy(entry.path(), dst.join(entry.file_name())).unwrap();
        }
    }
}

fn write_temporal_zarr_v3_store(
    root: &Path,
    n_steps: usize,
    chunk_t: usize,
    write_data_chunks: bool,
) {
    let w = 16usize;
    let h = 16usize;
    std::fs::create_dir_all(root).unwrap();
    let root_meta = serde_json::json!({
        "zarr_format": 3,
        "node_type": "group",
        "attributes": { "Conventions": "CF-1.8" }
    });
    std::fs::write(root.join("zarr.json"), root_meta.to_string()).unwrap();

    let write_1d = |name: &str, vals: &[f64], attrs: serde_json::Value| {
        let dir = root.join(name);
        std::fs::create_dir_all(dir.join("c")).unwrap();
        let meta = serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [vals.len()],
            "data_type": "float64",
            "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [vals.len()] } },
            "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
            "fill_value": "NaN",
            "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
            "attributes": attrs
        });
        std::fs::write(dir.join("zarr.json"), meta.to_string()).unwrap();
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(dir.join("c/0"), bytes).unwrap();
    };

    // Regular EPSG:4326 grid covering [0..16, 0..16] (centers 0.5..15.5, y descending N->S).
    let xs: Vec<f64> = (0..w).map(|c| c as f64 + 0.5).collect();
    let ys: Vec<f64> = (0..h).map(|r| (h - 1 - r) as f64 + 0.5).collect();
    let times: Vec<f64> = (0..n_steps).map(|m| (m as f64) * 30.0).collect();

    write_1d(
        "x",
        &xs,
        serde_json::json!({ "standard_name": "longitude", "units": "degrees_east" }),
    );
    write_1d(
        "y",
        &ys,
        serde_json::json!({ "standard_name": "latitude", "units": "degrees_north" }),
    );
    write_1d(
        "time",
        &times,
        serde_json::json!({
            "standard_name": "time",
            "units": "days since 2020-01-01",
            "calendar": "360_day"
        }),
    );

    let tas_dir = root.join("tas");
    std::fs::create_dir_all(&tas_dir).unwrap();
    let tas_meta = serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [n_steps, h, w],
        "data_type": "float64",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [chunk_t, h, w] } },
        "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
        "fill_value": if write_data_chunks { serde_json::json!("NaN") } else { serde_json::Value::Null },
        "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
        "dimension_names": ["time", "y", "x"],
        "attributes": { "units": "degC" }
    });
    std::fs::write(tas_dir.join("zarr.json"), tas_meta.to_string()).unwrap();

    if !write_data_chunks {
        return;
    }

    let n_tz = n_steps.div_ceil(chunk_t);
    for tz in 0..n_tz {
        let mut chunk = Vec::with_capacity(chunk_t * h * w);
        for lz in 0..chunk_t {
            let m = tz * chunk_t + lz;
            let t_yr = (m as f64) / 12.0;
            for _r in 0..h {
                for c in 0..w {
                    if m >= n_steps {
                        chunk.push(f64::NAN);
                        continue;
                    }
                    // Pixel columns 0..4: pure linear +0.25/yr with winter NaN gaps (months 0,1,11).
                    // Pixel columns 4..8: linear +0.25/yr + seasonal harmonic 1.0*sin(2pi*m/12).
                    // Pixel columns 8..16: pure linear 10.0 + 0.25 * t_yr (easy point/zscore check).
                    let val = if c < 4 {
                        if matches!(m % 12, 0 | 1 | 11) {
                            f64::NAN
                        } else {
                            10.0 + 0.25 * t_yr
                        }
                    } else if c < 8 {
                        10.0 + 0.25 * t_yr + (2.0 * std::f64::consts::PI * (m as f64) / 12.0).sin()
                    } else {
                        10.0 + 0.25 * t_yr
                    };
                    chunk.push(val);
                }
            }
        }
        let c_dir = tas_dir.join(format!("c/{tz}/0"));
        std::fs::create_dir_all(&c_dir).unwrap();
        let bytes: Vec<u8> = chunk.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(c_dir.join("0"), bytes).unwrap();
    }
}

fn decode_npy_f32_plane(bytes: &[u8]) -> Vec<f32> {
    assert_eq!(&bytes[..6], b"\x93NUMPY");
    let hlen = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    let header = std::str::from_utf8(&bytes[10..10 + hlen]).unwrap();
    assert!(header.contains("<f4"), "expected float32 .npy, got {header}");
    bytes[10 + hlen..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Issue #729: single-pass Welford temporal `trend_slope`, `anomaly`, `zscore`, `mean`, `std`,
/// range `sel=time=start..end`, colormapped tiles, `POST /zarr/statistics`, and `ZarrCaps` 400.
#[tokio::test]
async fn issue_729_zarr_temporal_welford_trend_anomaly_and_caps() {
    let tmp = std::env::temp_dir().join(format!("cogzilla_729_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let cube_dir = tmp.join("cube36.zarr");
    write_temporal_zarr_v3_store(&cube_dir, 36, 12, true);
    let url = cube_dir.to_string_lossy().to_string();

    // Also build a 300-chunk metadata-only store (> DEFAULT_MAX_CHUNKS_PER_REQUEST=256) with NO
    // data chunks on disk to verify upfront `ZarrCaps` refusal returns 400 before reading chunks.
    let cap_dir = tmp.join("cap300.zarr");
    write_temporal_zarr_v3_store(&cap_dir, 300, 1, false);
    let cap_url = cap_dir.to_string_lossy().to_string();

    let engine = test_engine();
    let sel_range = "sel=time=2020-01-01..2022-12-01";

    // 1. Tile .npy & colormapped rdbu_r .png via /zarr/tiles (WorldCRS84Quad/3/8/3 covers [0..22.5, 0..22.5]).
    let (st_png, _, png_bytes) = get_bytes(
        &engine,
        &format!("/zarr/tiles/WorldCRS84Quad/3/8/3.png?url={url}&variable=tas&{sel_range}&temporal_op=trend_slope&trend_unit=year&rescale=-0.5,0.5&colormap_name=rdbu_r"),
        None,
    )
    .await;
    assert_eq!(st_png, StatusCode::OK, "tile error: {}", String::from_utf8_lossy(&png_bytes));
    assert_eq!(&png_bytes[..4], b"\x89PNG");

    // /zarr/bbox covering [0..16, 0..16] at exact native 16x16 recovers +0.25/yr on pure & gap columns.
    let (st_npy, _, npy_bytes) = get_bytes(
        &engine,
        &format!("/zarr/bbox/0,0,16,16/16x16.npy?url={url}&variable=tas&{sel_range}&temporal_op=trend_slope&return_mask=false"),
        None,
    )
    .await;
    assert_eq!(st_npy, StatusCode::OK);
    let slopes = decode_npy_f32_plane(&npy_bytes);
    assert_eq!(slopes.len(), 256);
    // Col 12 (pure linear +0.25/yr) and Col 2 (winter NaN gaps +0.25/yr) both recover 0.25 < 1e-5!
    let slope_clean = slopes[8 * 16 + 12];
    let slope_gap = slopes[8 * 16 + 2];
    assert!(
        (slope_clean - 0.25).abs() < 1e-5,
        "clean slope expected 0.25, got {slope_clean}"
    );
    assert!(
        (slope_gap - 0.25).abs() < 1e-5,
        "gap-masked slope expected 0.25, got {slope_gap}"
    );

    // 2. POST /zarr/statistics over clean region [8..15, 2..14] recovers mean slope 0.25 < 1e-5.
    let poly = serde_json::json!({
        "type": "Feature",
        "properties": {},
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[8.0, 2.0], [15.0, 2.0], [15.0, 14.0], [8.0, 14.0], [8.0, 2.0]]]
        }
    });
    let stat_req = Request::builder()
        .method("POST")
        .uri(format!("/zarr/statistics?url={url}&variable=tas&{sel_range}&temporal_op=trend_slope"))
        .header("content-type", "application/json")
        .body(Full::new(Bytes::from(poly.to_string())))
        .unwrap();
    let stat_resp = handle_request(Arc::clone(&engine), stat_req).await.unwrap();
    assert_eq!(stat_resp.status(), StatusCode::OK);
    let stat_body = stat_resp.into_body().collect().await.unwrap().to_bytes();
    let stat_json: Value = serde_json::from_slice(&stat_body).unwrap();
    let stats_mean = stat_json["properties"]["statistics"]["b1"]["mean"].as_f64().unwrap();
    assert!((stats_mean - 0.25).abs() < 1e-5, "zarr stats slope={stats_mean}");

    // 3. Point checks: zscore, anomaly, mean, std, trend_unit=day, trend_unit=step at (12.5, 8.5) (pure linear).
    let (st_z, pt_z) = get_json(
        &engine,
        &format!("/zarr/point/12.5,8.5?url={url}&variable=tas&{sel_range}&temporal_op=zscore"),
    )
    .await;
    assert_eq!(st_z, StatusCode::OK);
    let z_val = pt_z["values"][0].as_f64().unwrap();
    // Exact z-score of last element of 0..35: sqrt(3) * (35 / sqrt(36^2 - 1)) = 1.68524001...
    let exp_z = 35.0 / ((35.0_f64 * 37.0) / 3.0).sqrt();
    // Mean=10+0.25*(35/24), std=sqrt(sum((m-17.5)^2)/36)*0.25/12, last=10+0.25*(35/12)
    let exp_z_exact = 17.5 / ((0..36).map(|m| ((m as f64) - 17.5).powi(2)).sum::<f64>() / 36.0).sqrt();
    assert!((z_val - exp_z_exact).abs() < 1e-10, "zscore {z_val} vs {exp_z_exact} ({exp_z})");

    let (st_a, pt_a) = get_json(
        &engine,
        &format!("/zarr/point/12.5,8.5?url={url}&variable=tas&{sel_range}&temporal_op=anomaly"),
    )
    .await;
    assert_eq!(st_a, StatusCode::OK);
    let anom_val = pt_a["values"][0].as_f64().unwrap();
    // last - mean = 0.25 * (35/12 - 35/24) = 0.25 * 35/24 = 0.364583333...
    assert!((anom_val - 0.25 * 35.0 / 24.0).abs() < 1e-10);

    let (st_day, pt_day) = get_json(
        &engine,
        &format!("/zarr/point/12.5,8.5?url={url}&variable=tas&{sel_range}&temporal_op=trend_slope&trend_unit=day"),
    )
    .await;
    assert_eq!(st_day, StatusCode::OK);
    let day_val = pt_day["values"][0].as_f64().unwrap();
    assert!((day_val - 0.25 / 360.0).abs() < 1e-12);

    // 4. Error handling: sel range without temporal_op -> 400; exceeding 256 chunks -> 400 before fetching!
    let (st_no_op, _) = get_json(
        &engine,
        &format!("/zarr/point/12.5,8.5?url={url}&variable=tas&{sel_range}"),
    )
    .await;
    assert_eq!(st_no_op, StatusCode::BAD_REQUEST);

    let (st_cap, cap_body) = get_json(
        &engine,
        &format!("/zarr/bbox/0,0,16,16/16x16.npy?url={cap_url}&variable=tas&temporal_op=trend_slope"),
    )
    .await;
    assert_eq!(st_cap, StatusCode::BAD_REQUEST, "expected 400 cap error, got {cap_body}");
    assert!(cap_body.to_string().contains("exceeds configured cap"), "{cap_body}");

    println!(
        "[#729 demo] 36-month Zarr v3 cube (360_day) -> slope_clean={slope_clean:.6}/yr, slope_gap={slope_gap:.6}/yr, stats_mean={stats_mean:.6}/yr, anomaly={anom_val:.6}, zscore={z_val:.6}, slope_per_day={day_val:.8}"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn zarr_nd_and_string_coords_http_end_to_end() {
    let engine = test_engine();
    let tmp_dir = std::env::temp_dir().join(format!("cogzilla_nd_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);

    // Build a consolidated v2 5-D cube [member=2 (|S8), time=2 (CF), level=2 (numeric), y=32, x=32]
    // with non-unit chunks [1, 2, 2, 16, 16] (time and level share chunk 0!).
    let store_dir = tmp_dir.join("cube5d.zarr");
    let nc_dir = tmp_dir.join("noncanon4d.zarr");
    std::fs::create_dir_all(store_dir.join("member")).unwrap();
    std::fs::create_dir_all(store_dir.join("time")).unwrap();
    std::fs::create_dir_all(store_dir.join("level")).unwrap();
    std::fs::create_dir_all(store_dir.join("y")).unwrap();
    std::fs::create_dir_all(store_dir.join("x")).unwrap();
    std::fs::create_dir_all(store_dir.join("tas")).unwrap();

    // Global EPSG:4326 covers [-125, 45, -121, 49] -> 0.125 deg step over 32x32
    let ys: Vec<f64> = (0..32).map(|r| 48.9375 - (r as f64) * 0.125).collect();
    let xs: Vec<f64> = (0..32).map(|c| -124.9375 + (c as f64) * 0.125).collect();
    let times: Vec<i64> = vec![0, 31]; // days since 2024-01-01
    let levels: Vec<f64> = vec![500.0, 850.0];

    let mut m_bytes = Vec::new();
    m_bytes.extend_from_slice(b"ctrl\0\0\0\0");
    m_bytes.extend_from_slice(b"pert1\0\0\0");
    std::fs::write(store_dir.join("member/0"), m_bytes).unwrap();
    let t_bytes: Vec<u8> = times.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(store_dir.join("time/0"), t_bytes).unwrap();
    let l_bytes: Vec<u8> = levels.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(store_dir.join("level/0"), l_bytes).unwrap();
    let y_bytes: Vec<u8> = ys.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(store_dir.join("y/0"), y_bytes).unwrap();
    let x_bytes: Vec<u8> = xs.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(store_dir.join("x/0"), x_bytes).unwrap();

    for m in 0..2u64 {
        for cy in 0..2u64 {
            for cx in 0..2u64 {
                let mut cbuf = Vec::with_capacity(2 * 2 * 16 * 16 * 4);
                for t in 0..2u64 {
                    for l in 0..2u64 {
                        for ly in 0..16u64 {
                            let gy = cy * 16 + ly;
                            for lx in 0..16u64 {
                                let gx = cx * 16 + lx;
                                let val = (m * 1000 + t * 100 + l * 10) as f32
                                    + (gy as f32) * 0.1
                                    + (gx as f32) * 0.01;
                                cbuf.extend_from_slice(&val.to_le_bytes());
                            }
                        }
                    }
                }
                std::fs::write(store_dir.join(format!("tas/{m}.0.0.{cy}.{cx}")), cbuf).unwrap();
            }
        }
    }

    let zmeta = serde_json::json!({
        "zarr_consolidated_format": 1,
        "metadata": {
            ".zgroup": {"zarr_format": 2},
            ".zattrs": {"Conventions": "CF-1.8"},
            "member/.zarray": {"zarr_format": 2, "shape": [2], "chunks": [2], "dtype": "|S8", "compressor": null, "filters": null, "fill_value": null},
            "member/.zattrs": {"_ARRAY_DIMENSIONS": ["member"]},
            "time/.zarray": {"zarr_format": 2, "shape": [2], "chunks": [2], "dtype": "<i8", "compressor": null, "filters": null, "fill_value": null},
            "time/.zattrs": {"_ARRAY_DIMENSIONS": ["time"], "units": "days since 2024-01-01", "calendar": "standard"},
            "level/.zarray": {"zarr_format": 2, "shape": [2], "chunks": [2], "dtype": "<f8", "compressor": null, "filters": null, "fill_value": null},
            "level/.zattrs": {"_ARRAY_DIMENSIONS": ["level"]},
            "y/.zarray": {"zarr_format": 2, "shape": [32], "chunks": [32], "dtype": "<f8", "compressor": null, "filters": null, "fill_value": null},
            "y/.zattrs": {"_ARRAY_DIMENSIONS": ["y"], "standard_name": "latitude", "axis": "Y"},
            "x/.zarray": {"zarr_format": 2, "shape": [32], "chunks": [32], "dtype": "<f8", "compressor": null, "filters": null, "fill_value": null},
            "x/.zattrs": {"_ARRAY_DIMENSIONS": ["x"], "standard_name": "longitude", "axis": "X"},
            "tas/.zarray": {"zarr_format": 2, "shape": [2, 2, 2, 32, 32], "chunks": [1, 2, 2, 16, 16], "dtype": "<f4", "compressor": null, "filters": null, "fill_value": "NaN"},
            "tas/.zattrs": {"_ARRAY_DIMENSIONS": ["member", "time", "level", "y", "x"], "grid_mapping": "spatial_ref"},
            "spatial_ref/.zarray": {"zarr_format": 2, "shape": [], "chunks": [], "dtype": "<i8", "compressor": null, "filters": null, "fill_value": 0},
            "spatial_ref/.zattrs": {"grid_mapping_name": "latitude_longitude"}
        }
    });
    std::fs::write(store_dir.join(".zmetadata"), serde_json::to_vec(&zmeta).unwrap()).unwrap();

    let url = store_dir.to_string_lossy().to_string();

    // 1. Metadata routes succeed WITHOUT ?sel= on 5-D store + expose string coordinate labels
    let (st, info) = get_json(&engine, &format!("/zarr/info?url={url}&show_times=true")).await;
    assert_eq!(st, StatusCode::OK, "5D info failed: {info}");
    assert_eq!(info["width"], 32);
    assert_eq!(info["height"], 32);
    assert_eq!(info["non_spatial_dimensions"].as_array().unwrap().len(), 3);
    assert_eq!(info["times"], serde_json::json!(["2024-01-01T00:00:00", "2024-02-01T00:00:00"]));

    let (st, mcoord) = get_json(&engine, &format!("/zarr/dataset/coordinates/member?url={url}")).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(mcoord["dtype"], "|S8");
    assert_eq!(mcoord["data"], serde_json::json!(["ctrl", "pert1"]));

    // 2. Unpinned raster request -> 400 naming all three missing dimensions & ranges
    let (st, err_unpinned) = get_json(&engine, &format!("/zarr/point/-123.5,47.5?url={url}")).await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    let msg = err_unpinned["detail"].as_str().unwrap();
    assert!(msg.contains("member") && msg.contains("time") && msg.contains("level"), "{msg}");

    // 3. Partial pinning -> 400 naming only missing dimensions (`member` and `level`)
    let (st, err_partial) = get_json(
        &engine,
        &format!("/zarr/point/-123.5,47.5?url={url}&sel=time=2024-01-01"),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    let msg_p = err_partial["detail"].as_str().unwrap();
    assert!(msg_p.contains("member") && msg_p.contains("level") && !msg_p.contains("time ["), "{msg_p}");

    // 4. Nearest on string dimension refused, unknown dim refused, multi-value sel refused
    let (st, _) = get_json(
        &engine,
        &format!("/zarr/point/-123.5,47.5?url={url}&sel=member=nearest::ctrl&sel=time=2024-01-01&sel=level=500"),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    let (st, _) = get_json(
        &engine,
        &format!("/zarr/point/-123.5,47.5?url={url}&sel=bogus=1"),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    let (st, multi_err) = get_json(
        &engine,
        &format!("/zarr/tiles/WebMercatorQuad/7/20/45.png?url={url}&sel=member=ctrl&sel=time=2024-01-01&sel=level=500&sel=level=850"),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert!(multi_err["detail"].as_str().unwrap().contains("level"));

    // 5. Pinned 5-D point, tile, preview, and statistics select distinct slices cleanly
    let (st, pt_a) = get_json(
        &engine,
        &format!("/zarr/point/{},{}?url={url}&sel=member=ctrl&sel=time=2024-01-01&sel=level=500", xs[4], ys[3]),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "pt_a failed: {pt_a}");
    let va = pt_a["values"][0].as_f64().unwrap();
    assert!((va - 0.34).abs() < 1e-4, "got {va}");

    let (st, pt_b) = get_json(
        &engine,
        &format!("/zarr/point/{},{}?url={url}&sel=member=pert1&sel=time=nearest::2024-01-28&sel=level=850", xs[4], ys[3]),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "pt_b failed: {pt_b}");
    let vb = pt_b["values"][0].as_f64().unwrap();
    // pert1=1 -> +1000, 2024-02-01=1 -> +100, level=850 -> +10, y=3 -> +0.3, x=4 -> +0.04 => 1110.34
    assert!((vb - 1110.34).abs() < 1e-3, "got {vb}");

    let (st_t1, et1, b_t1) = get_bytes(
        &engine,
        &format!("/zarr/tiles/WebMercatorQuad/7/20/45.png?url={url}&sel=member=ctrl&sel=time=2024-01-01&sel=level=500&rescale=0,1200"),
        None,
    )
    .await;
    assert_eq!(st_t1, StatusCode::OK);
    assert_eq!(&b_t1[0..4], b"\x89PNG");
    let (st_t2, et2, b_t2) = get_bytes(
        &engine,
        &format!("/zarr/tiles/WebMercatorQuad/7/20/45.png?url={url}&sel=member=pert1&sel=time=2024-02-01&sel=level=850&rescale=0,1200"),
        None,
    )
    .await;
    assert_eq!(st_t2, StatusCode::OK);
    assert_ne!(et1, et2);
    assert_ne!(b_t1, b_t2);

    let (st_stats, stats_json) = get_json(
        &engine,
        &format!("/zarr/statistics?url={url}&sel=member=pert1&sel=time=2024-02-01&sel=level=850"),
    )
    .await;
    assert_eq!(st_stats, StatusCode::OK, "5D statistics failed: {stats_json}");
    let min_v = stats_json["b1"]["min"].as_f64().unwrap();
    assert!((min_v - 1110.0).abs() < 1e-3, "got min {min_v}");

    // 6. Non-canonical 4-D [time, y, x, level] works via general strided extraction
    std::fs::create_dir_all(nc_dir.join("time")).unwrap();
    std::fs::create_dir_all(nc_dir.join("level")).unwrap();
    std::fs::create_dir_all(nc_dir.join("y")).unwrap();
    std::fs::create_dir_all(nc_dir.join("x")).unwrap();
    std::fs::create_dir_all(nc_dir.join("var")).unwrap();
    std::fs::write(nc_dir.join("time/0"), [0i64, 1i64].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).unwrap();
    std::fs::write(nc_dir.join("level/0"), [100.0f64, 200.0f64].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).unwrap();
    std::fs::write(nc_dir.join("y/0"), ys[..8].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).unwrap();
    std::fs::write(nc_dir.join("x/0"), xs[..8].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).unwrap();
    let mut ncb = Vec::new();
    for t in 0..2u32 {
        for r in 0..8u32 {
            for c in 0..8u32 {
                for l in 0..2u32 {
                    let v = (t * 1000 + l * 100 + r * 10 + c) as f32;
                    ncb.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
    }
    std::fs::write(nc_dir.join("var/0.0.0.0"), ncb).unwrap();
    let nc_meta = serde_json::json!({
        "zarr_consolidated_format": 1,
        "metadata": {
            ".zgroup": {"zarr_format": 2},
            ".zattrs": {"Conventions": "CF-1.8"},
            "time/.zarray": {"zarr_format": 2, "shape": [2], "chunks": [2], "dtype": "<i8", "compressor": null, "filters": null, "fill_value": null},
            "level/.zarray": {"zarr_format": 2, "shape": [2], "chunks": [2], "dtype": "<f8", "compressor": null, "filters": null, "fill_value": null},
            "y/.zarray": {"zarr_format": 2, "shape": [8], "chunks": [8], "dtype": "<f8", "compressor": null, "filters": null, "fill_value": null},
            "x/.zarray": {"zarr_format": 2, "shape": [8], "chunks": [8], "dtype": "<f8", "compressor": null, "filters": null, "fill_value": null},
            "var/.zarray": {"zarr_format": 2, "shape": [2, 8, 8, 2], "chunks": [2, 8, 8, 2], "dtype": "<f4", "compressor": null, "filters": null, "fill_value": "NaN"},
            "var/.zattrs": {"_ARRAY_DIMENSIONS": ["time", "y", "x", "level"], "grid_mapping": "spatial_ref"},
            "spatial_ref/.zarray": {"zarr_format": 2, "shape": [], "chunks": [], "dtype": "<i8", "compressor": null, "filters": null, "fill_value": 0},
            "spatial_ref/.zattrs": {"grid_mapping_name": "latitude_longitude"}
        }
    });
    std::fs::write(nc_dir.join(".zmetadata"), serde_json::to_vec(&nc_meta).unwrap()).unwrap();
    let nc_url = nc_dir.to_string_lossy().to_string();
    let (st_nc, pt_nc) = get_json(
        &engine,
        &format!("/zarr/point/{},{}?url={nc_url}&sel=time=1&sel=level=200", xs[5], ys[2]),
    )
    .await;
    assert_eq!(st_nc, StatusCode::OK, "non-canonical 4D point failed: {pt_nc}");
    let v_nc = pt_nc["values"][0].as_f64().unwrap();
    assert!((v_nc - 1125.0).abs() < 1e-4, "expected 1125.0, got {v_nc}");

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

async fn post_json_body(
    engine: &Arc<TileEngine>,
    uri: &str,
    payload: &Value,
) -> (StatusCode, Value) {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Full::new(Bytes::from(payload.to_string())))
        .unwrap();
    let resp = handle_request(Arc::clone(engine), req).await.unwrap();
    let status = resp.status();
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    let val = serde_json::from_slice(&body).unwrap_or(Value::Null);
    (status, val)
}

fn write_v3_array_f64(dir: &std::path::Path, name: &str, shape: &[usize], dims: &[&str], attrs: Value, vals: &[f64]) {
    let var_dir = dir.join(name);
    let zeros: Vec<String> = vec!["0".to_string(); shape.len()];
    let cpath = var_dir.join(format!("c/{}", zeros.join("/")));
    std::fs::create_dir_all(cpath.parent().unwrap()).unwrap();
    let meta = json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": shape,
        "data_type": "float64",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": shape } },
        "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
        "fill_value": "NaN",
        "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
        "dimension_names": dims,
        "attributes": attrs,
    });
    std::fs::write(var_dir.join("zarr.json"), serde_json::to_vec_pretty(&meta).unwrap()).unwrap();
    let mut raw = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(cpath, raw).unwrap();
}

fn write_v3_array_f32(dir: &std::path::Path, name: &str, shape: &[usize], dims: &[&str], attrs: Value, vals: &[f32]) {
    let var_dir = dir.join(name);
    let zeros: Vec<String> = vec!["0".to_string(); shape.len()];
    let cpath = var_dir.join(format!("c/{}", zeros.join("/")));
    std::fs::create_dir_all(cpath.parent().unwrap()).unwrap();
    let meta = json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": shape,
        "data_type": "float32",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": shape } },
        "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
        "fill_value": "NaN",
        "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
        "dimension_names": dims,
        "attributes": attrs,
    });
    std::fs::write(var_dir.join("zarr.json"), serde_json::to_vec_pretty(&meta).unwrap()).unwrap();
    let mut raw = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(cpath, raw).unwrap();
}

#[tokio::test]
async fn zarr_rectilinear_1d_and_non_monotonic_refusal_end_to_end() {
    let tmp_dir = std::env::temp_dir().join(format!("cogzilla_rectilinear_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);

    // 1. Genuinely non-monotonic 1D axis must fail with 400 IrregularGrid naming dimension & index
    let bad_dir = tmp_dir.join("non_monotonic.zarr");
    std::fs::create_dir_all(&bad_dir).unwrap();
    std::fs::write(bad_dir.join("zarr.json"), r#"{"zarr_format":3,"node_type":"group","attributes":{}}"#).unwrap();
    write_v3_array_f64(&bad_dir, "lat", &[4], &["lat"], json!({}), &[40.0, 39.0, 38.0, 37.0]);
    write_v3_array_f64(&bad_dir, "lon", &[4], &["lon"], json!({}), &[10.0, 11.0, 10.5, 13.0]);
    write_v3_array_f32(&bad_dir, "tas", &[4, 4], &["lat", "lon"], json!({}), &[1.0; 16]);

    let engine = test_engine();
    let bad_url = bad_dir.to_string_lossy().to_string();
    let (st_bad, err_bad) = get_json(&engine, &format!("/zarr/info?url={bad_url}")).await;
    assert_eq!(st_bad, StatusCode::BAD_REQUEST, "{err_bad}");
    let detail = err_bad["detail"].as_str().unwrap();
    assert!(detail.contains("\"lon\"") && detail.contains("index 2"), "{detail}");

    // 2. Descending + ascending Gaussian-like monotonic non-uniform 1D rectilinear store across routes
    let rect_dir = tmp_dir.join("gaussian_1d.zarr");
    std::fs::create_dir_all(&rect_dir).unwrap();
    std::fs::write(rect_dir.join("zarr.json"), r#"{"zarr_format":3,"node_type":"group","attributes":{"Conventions":"CF-1.8"}}"#).unwrap();
    let h = 32usize;
    let w = 32usize;
    // Descending stretched Gaussian latitudes roughly covering 20N..52N
    let lats: Vec<f64> = (0..h)
        .map(|i| {
            let t = i as f64 / (h - 1) as f64;
            52.0 - 32.0 * (0.4 * t + 0.6 * t * t)
        })
        .collect();
    // Monotonically ascending stretched longitudes covering -125..-95
    let lons: Vec<f64> = (0..w)
        .map(|i| {
            let t = i as f64 / (w - 1) as f64;
            -125.0 + 30.0 * (0.5 * t + 0.5 * t * t)
        })
        .collect();
    // Exact linear field f(lon, lat) = lon + 2 * lat so bilinear interpolation recovers query point!
    let mut vals = Vec::with_capacity(w * h);
    for &lat in &lats {
        for &lon in &lons {
            vals.push((lon + 2.0 * lat) as f32);
        }
    }
    write_v3_array_f64(&rect_dir, "lat", &[h], &["lat"], json!({"units": "degrees_north"}), &lats);
    write_v3_array_f64(&rect_dir, "lon", &[w], &["lon"], json!({"units": "degrees_east"}), &lons);
    write_v3_array_f32(&rect_dir, "tas", &[h, w], &["lat", "lon"], json!({"_ARRAY_DIMENSIONS": ["lat", "lon"]}), &vals);

    let url = rect_dir.to_string_lossy().to_string();
    let (st, val_json) = get_json(&engine, &format!("/zarr/validate?url={url}")).await;
    assert_eq!(st, StatusCode::OK, "{val_json}");
    assert_eq!(val_json["valid"], true);
    assert_eq!(val_json["regular_grid"], false);
    assert_eq!(val_json["grid_type"], "rectilinear");

    let (st, info) = get_json(&engine, &format!("/zarr/info?url={url}")).await;
    assert_eq!(st, StatusCode::OK, "{info}");
    assert_eq!(info["width"], w);

    let (st, bounds) = get_json(&engine, &format!("/zarr/bounds?url={url}")).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(bounds["bounds"].as_array().unwrap().len(), 4);

    // /zarr/point at exact interior cell center (col=11, row=9)
    let qlon = lons[11];
    let qlat = lats[9];
    let (st, pt) = get_json(&engine, &format!("/zarr/point/{qlon},{qlat}?url={url}")).await;
    assert_eq!(st, StatusCode::OK, "{pt}");
    let got = pt["values"][0].as_f64().unwrap();
    let expected = qlon + 2.0 * qlat;
    assert!((got - expected).abs() < 1e-3, "got {got} expected {expected}");

    // POST /zarr/points with bilinear interpolation on exact linear field f(lon, lat) = lon + 2*lat
    let qlon2 = 0.3 * lons[15] + 0.7 * lons[16];
    let qlat2 = 0.4 * lats[18] + 0.6 * lats[19];
    let pts_body = json!({"coordinates": [[qlon2, qlat2]]});
    let (st, pts_res) = post_json_body(&engine, &format!("/zarr/points?url={url}&resampling=bilinear"), &pts_body).await;
    assert_eq!(st, StatusCode::OK, "{pts_res}");
    let pv = pts_res["values"][0][0].as_f64().unwrap();
    assert!((pv - (qlon2 + 2.0 * qlat2)).abs() < 1e-2, "rectilinear bilinear pv={pv} expected {}", qlon2 + 2.0 * qlat2);

    // POST /zarr/profile
    let prof_body = json!({"type": "LineString", "coordinates": [[-120.0, 32.0], [-102.0, 44.0]]});
    let (st, prof_res) = post_json_body(&engine, &format!("/zarr/profile?url={url}&samples=5"), &prof_body).await;
    assert_eq!(st, StatusCode::OK, "{prof_res}");
    assert_eq!(prof_res["values"].as_array().unwrap().len(), 5);

    // /zarr/tiles, /zarr/bbox, /zarr/preview, /zarr/contours, /zarr/statistics
    let (st, _, png_tile) = get_bytes(&engine, &format!("/zarr/tiles/WebMercatorQuad/4/3/6.png?url={url}&rescale=-60,20"), None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(&png_tile[0..4], b"\x89PNG");

    let (st, _, png_bbox) = get_bytes(&engine, &format!("/zarr/bbox/-120,25,-100,45/32x32.png?url={url}&rescale=-60,20"), None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(&png_bbox[0..4], b"\x89PNG");

    let (st, _, png_prev) = get_bytes(&engine, &format!("/zarr/preview/32x32.png?url={url}&rescale=-60,20"), None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(&png_prev[0..4], b"\x89PNG");

    let (st, contours) = get_json(&engine, &format!("/zarr/contours?url={url}&bbox=-120,25,-100,45&increment=5")).await;
    assert_eq!(st, StatusCode::OK, "{contours}");
    assert_eq!(contours["type"], "FeatureCollection");

    let poly = json!({
        "type": "Feature",
        "properties": {},
        "geometry": {"type": "Polygon", "coordinates": [[[-118.0, 30.0], [-105.0, 30.0], [-105.0, 42.0], [-118.0, 42.0], [-118.0, 30.0]]]}
    });
    let (st, stats_aw) = post_json_body(&engine, &format!("/zarr/statistics?url={url}&area_weighted=true"), &poly).await;
    assert_eq!(st, StatusCode::OK, "{stats_aw}");
    assert!(stats_aw["properties"]["statistics"]["b1"]["count"].as_f64().unwrap() > 1.0);
    assert!(stats_aw["properties"]["statistics"]["b1"]["area"].as_f64().unwrap() > 1e10);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[tokio::test]
async fn zarr_curvilinear_2d_swath_antimeridian_nan_and_all_routes() {
    let tmp_dir = std::env::temp_dir().join(format!("cogzilla_curv2d_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);

    // 1. Rotated & curved 2D swath store (CF attributes["coordinates"] + NaN corners)
    let swath_dir = tmp_dir.join("rotated_swath.zarr");
    std::fs::create_dir_all(&swath_dir).unwrap();
    std::fs::write(swath_dir.join("zarr.json"), r#"{"zarr_format":3,"node_type":"group","attributes":{"Conventions":"CF-1.8"}}"#).unwrap();
    let w = 28usize;
    let h = 24usize;
    let th = 28.0f64.to_radians();
    let (st_a, ct_a) = th.sin_cos();
    let mut lon2d = Vec::with_capacity(w * h);
    let mut lat2d = Vec::with_capacity(w * h);
    let mut sst = Vec::with_capacity(w * h);
    for r in 0..h {
        for c in 0..w {
            let u = c as f64;
            let v = r as f64;
            if r == 0 && c == 0 {
                // Masked swath corner
                lon2d.push(f64::NAN);
                lat2d.push(f64::NAN);
                sst.push(f32::NAN);
                continue;
            }
            let lx = u * 0.14 + 0.01 * (v * 0.2).sin();
            let ly = v * 0.11 + 0.01 * (u * 0.15).cos();
            let lon = -121.0 + lx * ct_a - ly * st_a;
            let lat = 35.0 + lx * st_a + ly * ct_a;
            lon2d.push(lon);
            lat2d.push(lat);
            sst.push((lon + 2.0 * lat) as f32);
        }
    }
    write_v3_array_f64(&swath_dir, "nav_lon", &[h, w], &["y", "x"], json!({"units": "degrees_east"}), &lon2d);
    write_v3_array_f64(&swath_dir, "nav_lat", &[h, w], &["y", "x"], json!({"units": "degrees_north"}), &lat2d);
    write_v3_array_f32(&swath_dir, "sst", &[h, w], &["y", "x"], json!({"coordinates": "nav_lat nav_lon"}), &sst);

    let url = swath_dir.to_string_lossy().to_string();
    let engine = test_engine();

    // Validate reports curvilinear and dataset/keys excludes nav_lat/nav_lon
    let (st, val_json) = get_json(&engine, &format!("/zarr/validate?url={url}")).await;
    assert_eq!(st, StatusCode::OK, "{val_json}");
    assert_eq!(val_json["valid"], true);
    assert_eq!(val_json["regular_grid"], false);
    assert_eq!(val_json["grid_type"], "curvilinear");

    let (st, keys) = get_json(&engine, &format!("/zarr/dataset/keys?url={url}")).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(keys, json!(["sst"]));

    // 2D coordinate introspection route returns 2D rows
    let (st, c2d) = get_json(&engine, &format!("/zarr/dataset/coordinates/nav_lon?url={url}")).await;
    assert_eq!(st, StatusCode::OK, "{c2d}");
    assert_eq!(c2d["data"].as_array().unwrap().len(), h);
    assert_eq!(c2d["data"][0].as_array().unwrap().len(), w);

    let (st, info) = get_json(&engine, &format!("/zarr/info?url={url}")).await;
    assert_eq!(st, StatusCode::OK, "{info}");
    assert_eq!(info["variable"], "sst");
    let (st, bounds) = get_json(&engine, &format!("/zarr/bounds?url={url}")).await;
    assert_eq!(st, StatusCode::OK, "{bounds}");

    // Point query at known cell (c=12, r=10)
    let qlon = lon2d[10 * w + 12];
    let qlat = lat2d[10 * w + 12];
    let (st, pt) = get_json(&engine, &format!("/zarr/point/{qlon},{qlat}?url={url}")).await;
    assert_eq!(st, StatusCode::OK, "{pt}");
    let got = pt["values"][0].as_f64().unwrap();
    assert!((got - (qlon + 2.0 * qlat)).abs() < 1e-3, "got {got}");

    // Batch POST /zarr/points with bilinear interpolation
    let mid_lon = 0.5 * (lon2d[14 * w + 14] + lon2d[14 * w + 15]);
    let mid_lat = 0.5 * (lat2d[14 * w + 14] + lat2d[14 * w + 15]);
    let (st, pts) = post_json_body(
        &engine,
        &format!("/zarr/points?url={url}&resampling=bilinear"),
        &json!({"coordinates": [[mid_lon, mid_lat]]}),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{pts}");
    let bval = pts["values"][0][0].as_f64().unwrap();
    assert!((bval - (mid_lon + 2.0 * mid_lat)).abs() < 1e-2, "curvilinear bilinear={bval}");

    // POST /zarr/profile across swath interior
    let p0 = (lon2d[4 * w + 4], lat2d[4 * w + 4]);
    let p1 = (lon2d[18 * w + 22], lat2d[18 * w + 22]);
    let (st, prof) = post_json_body(
        &engine,
        &format!("/zarr/profile?url={url}&samples=6"),
        &json!({"type": "LineString", "coordinates": [[p0.0, p0.1], [p1.0, p1.1]]}),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{prof}");
    assert_eq!(prof["values"].as_array().unwrap().len(), 6);

    // /zarr/tiles (WebMercatorQuad z=7 covering California coast swath), /zarr/bbox, /zarr/preview (PNG & GeoTIFF), /zarr/contours
    let tile_z = 7u32;
    let tx = (((qlon + 180.0) / 360.0) * (1u32 << tile_z) as f64).floor() as u32;
    let lat_r = qlat.to_radians();
    let ty = (((1.0 - (lat_r.tan() + 1.0 / lat_r.cos()).ln() / std::f64::consts::PI) / 2.0) * (1u32 << tile_z) as f64).floor() as u32;
    let (st, _, png_tile) = get_bytes(
        &engine,
        &format!("/zarr/tiles/WebMercatorQuad/{tile_z}/{tx}/{ty}.png?url={url}&rescale=-60,10"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(&png_tile[0..4], b"\x89PNG");

    let wb = bounds["bounds"].as_array().unwrap();
    let bstr = format!("{},{},{},{}", wb[0].as_f64().unwrap(), wb[1].as_f64().unwrap(), wb[2].as_f64().unwrap(), wb[3].as_f64().unwrap());
    let (st, _, png_bbox) = get_bytes(&engine, &format!("/zarr/bbox/{bstr}/32x32.png?url={url}&rescale=-60,10"), None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(&png_bbox[0..4], b"\x89PNG");

    let (st, _, png_prev) = get_bytes(&engine, &format!("/zarr/preview/32x32.png?url={url}&rescale=-60,10"), None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(&png_prev[0..4], b"\x89PNG");

    let (st, _, tif_prev) = get_bytes(&engine, &format!("/zarr/preview/32x32.tif?url={url}"), None).await;
    assert_eq!(st, StatusCode::OK);
    assert!(tif_prev.starts_with(b"II*\0") || tif_prev.starts_with(b"MM\0*"));

    let (st, contours) = get_json(&engine, &format!("/zarr/contours?url={url}&bbox={bstr}&increment=4")).await;
    assert_eq!(st, StatusCode::OK, "{contours}");
    assert_eq!(contours["type"], "FeatureCollection");

    // /zarr/statistics weighted vs unweighted on swath polygon
    let poly = json!({
        "type": "Feature",
        "properties": {},
        "geometry": {
            "type": "Polygon",
            "coordinates": [[
                [lon2d[5 * w + 5], lat2d[5 * w + 5]],
                [lon2d[5 * w + 18], lat2d[5 * w + 18]],
                [lon2d[16 * w + 18], lat2d[16 * w + 18]],
                [lon2d[16 * w + 5], lat2d[16 * w + 5]],
                [lon2d[5 * w + 5], lat2d[5 * w + 5]]
            ]]
        }
    });
    let (st, st_aw) = post_json_body(&engine, &format!("/zarr/statistics?url={url}&area_weighted=true"), &poly).await;
    assert_eq!(st, StatusCode::OK, "{st_aw}");
    assert!(st_aw["properties"]["statistics"]["b1"]["area"].as_f64().unwrap() > 1e8);

    // 2. Antimeridian-crossing (+/-180 deg) 2D curvilinear swath store
    let anti_dir = tmp_dir.join("antimeridian_swath.zarr");
    std::fs::create_dir_all(&anti_dir).unwrap();
    std::fs::write(anti_dir.join("zarr.json"), r#"{"zarr_format":3,"node_type":"group","attributes":{"Conventions":"CF-1.8"}}"#).unwrap();
    let aw = 16usize;
    let ah = 12usize;
    let mut alon = Vec::with_capacity(aw * ah);
    let mut alat = Vec::with_capacity(aw * ah);
    let mut aval = Vec::with_capacity(aw * ah);
    for r in 0..ah {
        for c in 0..aw {
            let raw_lon = 178.0 + (c as f64) * 0.35 + 0.05 * (r as f64);
            let wrapped = ((raw_lon + 180.0).rem_euclid(360.0)) - 180.0;
            let lat = -10.0 + (r as f64) * 0.3 + 0.04 * (c as f64);
            alon.push(wrapped);
            alat.push(lat);
            aval.push((100.0 + c as f64 * 10.0 + r as f64) as f32);
        }
    }
    write_v3_array_f64(&anti_dir, "lon", &[ah, aw], &["y", "x"], json!({"axis": "X"}), &alon);
    write_v3_array_f64(&anti_dir, "lat", &[ah, aw], &["y", "x"], json!({"axis": "Y"}), &alat);
    write_v3_array_f32(&anti_dir, "band", &[ah, aw], &["y", "x"], json!({"coordinates": "lat lon"}), &aval);

    let aurl = anti_dir.to_string_lossy().to_string();
    // Test points on both West (+179.x E) and East (-178.x W) sides of dateline
    let (st_w, pt_w) = get_json(&engine, &format!("/zarr/point/{},{}?url={aurl}", alon[2 * aw + 2], alat[2 * aw + 2])).await;
    assert_eq!(st_w, StatusCode::OK, "{pt_w}");
    assert!((pt_w["values"][0].as_f64().unwrap() - 122.0).abs() < 1e-3);

    let (st_e, pt_e) = get_json(&engine, &format!("/zarr/point/{},{}?url={aurl}", alon[8 * aw + 12], alat[8 * aw + 12])).await;
    assert_eq!(st_e, StatusCode::OK, "{pt_e}");
    assert!((pt_e["values"][0].as_f64().unwrap() - 228.0).abs() < 1e-3);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
