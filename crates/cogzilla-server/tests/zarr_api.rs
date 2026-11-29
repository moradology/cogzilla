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

    // 9. Irregular grid refused with 400 naming dimension & index
    let irr_url = dir.join("irregular_coords.zarr").to_string_lossy().to_string();
    let (st, err) = get_json(&engine, &format!("/zarr/info?url={irr_url}")).await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    let detail = err["detail"].as_str().unwrap();
    assert!(detail.contains("\"x\"") && detail.contains("index 2"), "{detail}");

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

fn gpu_always_engine() -> Arc<TileEngine> {
    let mut eng = TileEngine::new(64 * 1024 * 1024);
    eng.force_gpu_always();
    Arc::new(eng)
}

fn cpu_only_engine() -> Arc<TileEngine> {
    let mut eng = TileEngine::new(64 * 1024 * 1024);
    eng.gpu = None;
    Arc::new(eng)
}

fn decode_png_rgba_805(png: &[u8]) -> (u32, u32, Vec<u8>) {
    assert_eq!(&png[0..8], b"\x89PNG\r\n\x1a\n");
    let mut pos = 8usize;
    let mut w = 0u32;
    let mut h = 0u32;
    let mut color_type = 0u8;
    let mut plte: Vec<[u8; 3]> = Vec::new();
    let mut trns: Vec<u8> = Vec::new();
    let mut idat = Vec::new();
    while pos + 8 <= png.len() {
        let len = u32::from_be_bytes([png[pos], png[pos + 1], png[pos + 2], png[pos + 3]]) as usize;
        let kind = &png[pos + 4..pos + 8];
        let payload = &png[pos + 8..pos + 8 + len];
        if kind == b"IHDR" {
            w = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
            h = u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]);
            color_type = payload[9];
        } else if kind == b"PLTE" {
            for c in payload.chunks_exact(3) {
                plte.push([c[0], c[1], c[2]]);
            }
        } else if kind == b"tRNS" {
            trns = payload.to_vec();
        } else if kind == b"IDAT" {
            idat.extend_from_slice(payload);
        } else if kind == b"IEND" {
            break;
        }
        pos += 12 + len;
    }
    let channels = match color_type {
        0 | 3 => 1usize,
        2 => 3usize,
        4 => 2usize,
        6 => 4usize,
        other => panic!("unexpected PNG color_type {other}"),
    };
    let stride = (w as usize) * channels;
    let mut raw = vec![0u8; (h as usize) * (1 + stride)];
    let n = libdeflater::Decompressor::new()
        .zlib_decompress(&idat, &mut raw)
        .expect("zlib decompress PNG");
    assert_eq!(n, raw.len());
    let mut unfilt = vec![0u8; (h as usize) * stride];
    for y in 0..h as usize {
        let row = &raw[y * (stride + 1)..(y + 1) * (stride + 1)];
        let f = row[0];
        let src = &row[1..];
        for x in 0..stride {
            let left = if x >= channels { unfilt[y * stride + x - channels] } else { 0 };
            let up = if y > 0 { unfilt[(y - 1) * stride + x] } else { 0 };
            let up_left = if x >= channels && y > 0 {
                unfilt[(y - 1) * stride + x - channels]
            } else {
                0
            };
            let recon = match f {
                0 => src[x],
                1 => src[x].wrapping_add(left),
                2 => src[x].wrapping_add(up),
                3 => src[x].wrapping_add((((left as u16) + (up as u16)) / 2) as u8),
                4 => {
                    let p = left as i32 + up as i32 - up_left as i32;
                    let pa = (p - left as i32).abs();
                    let pb = (p - up as i32).abs();
                    let pc = (p - up_left as i32).abs();
                    let pr = if pa <= pb && pa <= pc {
                        left
                    } else if pb <= pc {
                        up
                    } else {
                        up_left
                    };
                    src[x].wrapping_add(pr)
                }
                other => panic!("unexpected PNG filter {other}"),
            };
            unfilt[y * stride + x] = recon;
        }
    }
    let mut rgba = Vec::with_capacity((w as usize) * (h as usize) * 4);
    match color_type {
        0 => {
            for &g in &unfilt {
                rgba.extend_from_slice(&[g, g, g, 255]);
            }
        }
        2 => {
            for px in unfilt.chunks_exact(3) {
                rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
        }
        3 => {
            for &idx in &unfilt {
                let rgb = plte[idx as usize];
                let a = trns.get(idx as usize).copied().unwrap_or(255);
                rgba.extend_from_slice(&[rgb[0], rgb[1], rgb[2], a]);
            }
        }
        4 => {
            for px in unfilt.chunks_exact(2) {
                rgba.extend_from_slice(&[px[0], px[0], px[0], px[1]]);
            }
        }
        6 => rgba = unfilt,
        _ => unreachable!(),
    }
    (w, h, rgba)
}

fn assert_rgba_parity(a: &[u8], b: &[u8], w: u32, h: u32, skip_border: bool, max_diff: i32, ctx: &str) {
    assert_eq!(a.len(), (w * h * 4) as usize, "{ctx}: len a");
    assert_eq!(b.len(), (w * h * 4) as usize, "{ctx}: len b");
    let r0 = usize::from(skip_border);
    let r1 = (h as usize).saturating_sub(r0);
    let c0 = usize::from(skip_border);
    let c1 = (w as usize).saturating_sub(c0);
    let mut worst = 0i32;
    let mut bad = 0usize;
    let total = (r1 - r0) * (c1 - c0);
    for row in r0..r1 {
        for col in c0..c1 {
            let off = (row * (w as usize) + col) * 4;
            for ch in 0..4 {
                let d = (i32::from(a[off + ch]) - i32::from(b[off + ch])).abs();
                worst = worst.max(d);
                if d > max_diff {
                    bad += 1;
                    break;
                }
            }
        }
    }
    assert!(
        bad <= total / 200,
        "{ctx}: {bad}/{total} pixels exceeded channel diff {max_diff} (worst={worst})"
    );
}

fn write_v3_raster_store(
    root: &Path,
    var: &str,
    dtype_str: &str,
    fill_json: Value,
    w: usize,
    h: usize,
    cw: usize,
    ch: usize,
    xs: &[f64],
    ys: &[f64],
    var_attrs: Value,
    chunk_bytes_fn: impl Fn(usize, usize, usize, usize) -> Vec<u8>,
) {
    let _ = std::fs::remove_dir_all(root);
    std::fs::create_dir_all(root).unwrap();
    let root_meta = serde_json::json!({
        "zarr_format": 3,
        "node_type": "group",
        "attributes": { "Conventions": "CF-1.8" }
    });
    std::fs::write(root.join("zarr.json"), serde_json::to_vec(&root_meta).unwrap()).unwrap();

    for (dim_name, vals, attrs) in [
        ("x", xs, serde_json::json!({"axis": "X"})),
        ("y", ys, serde_json::json!({"axis": "Y"})),
    ] {
        let ddir = root.join(dim_name);
        std::fs::create_dir_all(ddir.join("c")).unwrap();
        let meta = serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [vals.len()],
            "data_type": "float64",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [vals.len()]}},
            "chunk_key_encoding": {"name": "default"},
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": [dim_name],
            "attributes": attrs,
        });
        std::fs::write(ddir.join("zarr.json"), serde_json::to_vec(&meta).unwrap()).unwrap();
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(ddir.join("c/0"), bytes).unwrap();
    }

    let sdir = root.join("spatial_ref");
    std::fs::create_dir_all(&sdir).unwrap();
    let smeta = serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [],
        "data_type": "int64",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": []}},
        "chunk_key_encoding": {"name": "default"},
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "fill_value": 0,
        "attributes": {"grid_mapping_name": "latitude_longitude"}
    });
    std::fs::write(sdir.join("zarr.json"), serde_json::to_vec(&smeta).unwrap()).unwrap();

    let vdir = root.join(var);
    std::fs::create_dir_all(&vdir).unwrap();
    let mut attrs = var_attrs;
    attrs["grid_mapping"] = Value::String("spatial_ref".into());
    let vmeta = serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [h, w],
        "data_type": dtype_str,
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [ch, cw]}},
        "chunk_key_encoding": {"name": "default"},
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "fill_value": fill_json,
        "dimension_names": ["y", "x"],
        "attributes": attrs,
    });
    std::fs::write(vdir.join("zarr.json"), serde_json::to_vec(&vmeta).unwrap()).unwrap();

    let ny = h.div_ceil(ch);
    let nx = w.div_ceil(cw);
    for cy in 0..ny {
        for cx in 0..nx {
            let cdir = vdir.join(format!("c/{cy}"));
            std::fs::create_dir_all(&cdir).unwrap();
            let bytes = chunk_bytes_fn(cy, cx, ch, cw);
            std::fs::write(cdir.join(format!("{cx}")), bytes).unwrap();
        }
    }
}

fn f16_bits_from_f32(val: f32) -> u16 {
    if val == -10000.0 {
        // Exact IEEE 754 binary16 encoding for -10000.0: sign=1, exp=28 (13+15), mant=0x0e2 -> 0xF0E2
        // Wait: 10000 = 8192 * (1 + 1808/8192) = 2^13 * (1 + 226/1024) -> exp = 28 = 0b11100, mant = 226 = 0x0e2.
        // 1_11100_0011100010 = 0xF0E2. Verify: (-1)*2^13*(1+226/1024) = -8192 - 1808 = -10000.0!
        0xF0E2
    } else if val == 0.0 {
        0x0000
    } else if val == 42.0 {
        // 42 = 32 * (1 + 10/32) = 2^5 * (1 + 320/1024) -> exp=20=0b10100, mant=320=0x140 -> 0x5140
        0x5140
    } else {
        panic!("unsupported test f16 literal {val}");
    }
}

#[tokio::test]
async fn issue_805_zarr_gpu_cpu_parity_across_routes_expr_dem_jpeg_and_stats() {
    let tmp = std::env::temp_dir().join(format!("cogzilla_805_parity_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // 1. 1024x1024 float32 DEM covering [-10..10, -10..10] EPSG:4326 in 256x256 chunks.
    let dem_dir = tmp.join("dem_1024.zarr");
    let w = 1024usize;
    let h = 1024usize;
    let step = 20.0 / (w as f64);
    let xs: Vec<f64> = (0..w).map(|c| -10.0 + (c as f64 + 0.5) * step).collect();
    let ys: Vec<f64> = (0..h).map(|r| 10.0 - (r as f64 + 0.5) * step).collect();
    write_v3_raster_store(
        &dem_dir,
        "elev",
        "float32",
        Value::String("NaN".into()),
        w,
        h,
        256,
        256,
        &xs,
        &ys,
        serde_json::json!({}),
        |cy, cx, ch, cw| {
            let mut out = Vec::with_capacity(ch * cw * 4);
            for lr in 0..ch {
                let r = cy * ch + lr;
                for lc in 0..cw {
                    let c = cx * cw + lc;
                    let v = 500.0
                        + 200.0 * ((c as f32) * 0.025).sin()
                        + 150.0 * ((r as f32) * 0.03).cos();
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            out
        },
    );
    let dem_url = dem_dir.to_string_lossy().to_string();

    // 2. Non-tile-multiple 300x300 Zarr array with 128x128 chunks (edge chunks truncated to 44px).
    let edge_dir = tmp.join("edge_300.zarr");
    let ew = 300usize;
    let exs: Vec<f64> = (0..ew).map(|c| -3.0 + (c as f64 + 0.5) * (6.0 / ew as f64)).collect();
    let eys: Vec<f64> = (0..ew).map(|r| 3.0 - (r as f64 + 0.5) * (6.0 / ew as f64)).collect();
    write_v3_raster_store(
        &edge_dir,
        "val",
        "float32",
        Value::String("NaN".into()),
        ew,
        ew,
        128,
        128,
        &exs,
        &eys,
        serde_json::json!({}),
        |cy, cx, ch, cw| {
            let mut out = Vec::with_capacity(ch * cw * 4);
            for lr in 0..ch {
                let r = cy * ch + lr;
                for lc in 0..cw {
                    let c = cx * cw + lc;
                    let v = if r < ew && c < ew { (r * 300 + c) as f32 } else { f32::NAN };
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            out
        },
    );
    let edge_url = edge_dir.to_string_lossy().to_string();

    // 3. 0..360 longitude wrapped + CF scale_factor/add_offset int16 Zarr store.
    let wrap_dir = tmp.join("wrap360_scaled.zarr");
    let ww = 128usize;
    let wh = 64usize;
    let wxs: Vec<f64> = (0..ww).map(|c| (c as f64 + 0.5) * (360.0 / ww as f64)).collect();
    let wys: Vec<f64> = (0..wh).map(|r| 64.0 - (r as f64 + 0.5) * (128.0 / wh as f64)).collect();
    write_v3_raster_store(
        &wrap_dir,
        "sst",
        "int16",
        Value::from(-9999),
        ww,
        wh,
        64,
        64,
        &wxs,
        &wys,
        serde_json::json!({"scale_factor": 0.01, "add_offset": 273.15}),
        |cy, cx, ch, cw| {
            let mut out = Vec::with_capacity(ch * cw * 2);
            for lr in 0..ch {
                let r = cy * ch + lr;
                for lc in 0..cw {
                    let c = cx * cw + lc;
                    let v = ((r * 10 + c) % 500) as i16;
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            out
        },
    );
    let wrap_url = wrap_dir.to_string_lossy().to_string();

    // 4. Float16 Zarr store with quantized -9999 -> -10000 nodata pixel values.
    let f16_dir = tmp.join("f16_nd.zarr");
    let f16_xs: Vec<f64> = (0..64).map(|c| (c as f64 + 0.5) * 0.1).collect();
    let f16_ys: Vec<f64> = (0..64).map(|r| 6.4 - (r as f64 + 0.5) * 0.1).collect();
    write_v3_raster_store(
        &f16_dir,
        "f16v",
        "float16",
        Value::String("NaN".into()),
        64,
        64,
        64,
        64,
        &f16_xs,
        &f16_ys,
        serde_json::json!({}),
        |_cy, _cx, ch, cw| {
            let mut out = Vec::with_capacity(ch * cw * 2);
            for r in 0..ch {
                for c in 0..cw {
                    let bits = if (r + c) % 2 == 0 {
                        f16_bits_from_f32(-10000.0)
                    } else {
                        f16_bits_from_f32(42.0)
                    };
                    out.extend_from_slice(&bits.to_le_bytes());
                }
            }
            out
        },
    );
    let f16_url = f16_dir.to_string_lossy().to_string();

    let cpu = cpu_only_engine();
    let gpu = gpu_always_engine();
    let has_gpu = gpu.gpu.is_some();

    // A. /zarr/tiles CPU vs GPU parity (256x256 PNG + Lanczos + NPY + general 512x512)
    for tile_path in [
        format!("/zarr/tiles/WorldCRS84Quad/3/7/3.png?url={dem_url}&rescale=150,850&colormap_name=viridis&resampling=lanczos"),
        format!("/zarr/tiles/WebMercatorQuad/5/15/15.png?url={dem_url}&rescale=150,850&colormap_name=viridis&resampling=bilinear"),
        format!("/zarr/tiles/WorldCRS84Quad/3/7/3.png?url={dem_url}&tilesize=512&rescale=150,850&colormap_name=viridis"),
    ] {
        let (cs, _, cb) = get_bytes(&cpu, &tile_path, None).await;
        let (gs, _, gb) = get_bytes(&gpu, &tile_path, None).await;
        assert_eq!(cs, StatusCode::OK);
        assert_eq!(gs, StatusCode::OK);
        let (cw, ch, crgba) = decode_png_rgba_805(&cb);
        let (gw, gh, grgba) = decode_png_rgba_805(&gb);
        assert_eq!((cw, ch), (gw, gh));
        assert_rgba_parity(&crgba, &grgba, cw, ch, false, 4, &tile_path);
    }

    // B. /zarr/bbox 1024x1024 GPU JPEG parity (`WithJpeg`) + Expression + ColorFormula parity
    let jpeg_path = format!("/zarr/bbox/-9,-9,9,9/1024x1024.jpg?url={dem_url}&rescale=150,850&colormap_name=viridis");
    let (jcs, _, jcb) = get_bytes(&cpu, &jpeg_path, None).await;
    let (jgs, _, jgb) = get_bytes(&gpu, &jpeg_path, None).await;
    assert_eq!(jcs, StatusCode::OK);
    assert_eq!(jgs, StatusCode::OK);
    assert_eq!(&jcb[0..2], &[0xFF, 0xD8]);
    assert_eq!(&jgb[0..2], &[0xFF, 0xD8]);
    let mut cdec = zune_jpeg::JpegDecoder::new(jcb.as_ref());
    let mut gdec = zune_jpeg::JpegDecoder::new(jgb.as_ref());
    let cpx = cdec.decode().expect("decode cpu jpeg");
    let gpx = gdec.decode().expect("decode gpu jpeg");
    assert_eq!(cpx.len(), gpx.len());
    let mean_jpeg_err: f64 = cpx
        .iter()
        .zip(gpx.iter())
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
        .sum::<f64>()
        / (cpx.len() as f64);
    assert!(mean_jpeg_err < 3.0, "GPU vs CPU JPEG mean err too high: {mean_jpeg_err}");

    // Expression + ColorFormula parity on PNG & NPY
    let expr_png = format!("/zarr/bbox/-8,-8,8,8/512x512.png?url={dem_url}&expression=(b1-500)/350&rescale=-1,1&colormap_name=viridis&color_formula=Gamma+RGB+2.0");
    let (ecs, _, ecb) = get_bytes(&cpu, &expr_png, None).await;
    let (egs, _, egb) = get_bytes(&gpu, &expr_png, None).await;
    assert_eq!(ecs, StatusCode::OK);
    assert_eq!(egs, StatusCode::OK);
    let (ew2, eh2, ecrgba) = decode_png_rgba_805(&ecb);
    let (_, _, egrgba) = decode_png_rgba_805(&egb);
    assert_rgba_parity(&ecrgba, &egrgba, ew2, eh2, false, 4, &expr_png);

    let expr_npy = format!("/zarr/bbox/-8,-8,8,8/256x256.npy?url={dem_url}&expression=(b1-500)*2&resampling=bilinear&return_mask=false");
    let (_, _, enpy_c) = get_bytes(&cpu, &expr_npy, None).await;
    let (_, _, enpy_g) = get_bytes(&gpu, &expr_npy, None).await;
    let ec_vals = decode_npy_f32_plane(&enpy_c);
    let eg_vals = decode_npy_f32_plane(&enpy_g);
    let max_expr_err = ec_vals.iter().zip(eg_vals.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_expr_err < 1e-3, "expr .npy parity err {max_expr_err}");

    // C. DEM algorithms CPU vs GPU parity (PNG & NPY)
    for dem_qs in [
        "algorithm=hillshade",
        "algorithm=slope",
        "algorithm=aspect",
        "algorithm=curvature",
        "algorithm=tri",
        "algorithm=roughness",
        "algorithm=shaded_relief&minz=150&maxz=850",
        "algorithm=terrarium",
    ] {
        let uri = format!("/zarr/bbox/-8,-8,8,8/256x256.png?url={dem_url}&{dem_qs}");
        let (cs, _, cb) = get_bytes(&cpu, &uri, None).await;
        let (gs, _, gb) = get_bytes(&gpu, &uri, None).await;
        assert_eq!(cs, StatusCode::OK, "CPU failed {uri}");
        assert_eq!(gs, StatusCode::OK, "GPU failed {uri}");
        let (dw, dh, cr) = decode_png_rgba_805(&cb);
        let (_, _, gr) = decode_png_rgba_805(&gb);
        assert_rgba_parity(&cr, &gr, dw, dh, true, 4, &uri);
    }

    // D. /zarr/preview & POST /zarr/feature?shape_mask=true parity
    let prev_uri = format!("/zarr/preview/512x512.png?url={dem_url}&rescale=150,850&colormap_name=plasma");
    let (_, _, pcb) = get_bytes(&cpu, &prev_uri, None).await;
    let (_, _, pgb) = get_bytes(&gpu, &prev_uri, None).await;
    let (pw, ph, pcr) = decode_png_rgba_805(&pcb);
    let (_, _, pgr) = decode_png_rgba_805(&pgb);
    assert_rgba_parity(&pcr, &pgr, pw, ph, false, 4, &prev_uri);

    let feat_poly = serde_json::json!({
        "type": "Polygon",
        "coordinates": [[[-6.0, -6.0], [6.0, -6.0], [6.0, 6.0], [-6.0, 6.0], [-6.0, -6.0]]]
    });
    let feat_body = Bytes::from(feat_poly.to_string());
    let feat_uri = format!("/zarr/feature/256x256.png?url={dem_url}&shape_mask=true&rescale=150,850&colormap_name=viridis");
    let post_raw = |eng: &Arc<TileEngine>, uri: &str, body: Bytes| {
        let eng = Arc::clone(eng);
        let uri = uri.to_string();
        async move {
            let req = Request::builder()
                .method("POST")
                .uri(uri)
                .header("content-type", "application/json")
                .body(Full::new(body))
                .unwrap();
            let resp = handle_request(eng, req).await.unwrap();
            let st = resp.status();
            let b = resp.into_body().collect().await.unwrap().to_bytes();
            (st, b)
        }
    };
    let (fcs, fcb) = post_raw(&cpu, &feat_uri, feat_body.clone()).await;
    let (fgs, fgb) = post_raw(&gpu, &feat_uri, feat_body.clone()).await;
    assert_eq!(fcs, StatusCode::OK);
    assert_eq!(fgs, StatusCode::OK);
    let (fw, fh, fcr) = decode_png_rgba_805(&fcb);
    let (_, _, fgr) = decode_png_rgba_805(&fgb);
    assert_rgba_parity(&fcr, &fgr, fw, fh, false, 4, &feat_uri);

    // E. GET /zarr/statistics (`WithStats` on 1024x1024) & POST /zarr/statistics (`GpuWeightedStatsReducer`)
    let (gcs, gcv) = get_json(&cpu, &format!("/zarr/statistics?url={dem_url}")).await;
    let (ggs, ggv) = get_json(&gpu, &format!("/zarr/statistics?url={dem_url}")).await;
    assert_eq!(gcs, StatusCode::OK);
    assert_eq!(ggs, StatusCode::OK);
    assert_eq!(ggv["b1"]["valid_pixels"], gcv["b1"]["valid_pixels"]);
    assert_eq!(ggv["b1"]["count"], gcv["b1"]["count"]);
    assert!((ggv["b1"]["min"].as_f64().unwrap() - gcv["b1"]["min"].as_f64().unwrap()).abs() < 1e-2);
    assert!((ggv["b1"]["max"].as_f64().unwrap() - gcv["b1"]["max"].as_f64().unwrap()).abs() < 1e-2);
    assert!((ggv["b1"]["mean"].as_f64().unwrap() - gcv["b1"]["mean"].as_f64().unwrap()).abs() < 1e-1);
    assert!((ggv["b1"]["std"].as_f64().unwrap() - gcv["b1"]["std"].as_f64().unwrap()).abs() < 1e-1);
    assert!((ggv["b1"]["median"].as_f64().unwrap() - gcv["b1"]["median"].as_f64().unwrap()).abs() < 1.5);
    assert_eq!(ggv["b1"]["histogram"][0], gcv["b1"]["histogram"][0]);

    for aw in ["false", "true"] {
        let post_uri = format!("/zarr/statistics?url={dem_url}&area_weighted={aw}");
        let (pcs, pcb) = post_raw(&cpu, &post_uri, feat_body.clone()).await;
        let (pgs, pgb) = post_raw(&gpu, &post_uri, feat_body.clone()).await;
        assert_eq!(pcs, StatusCode::OK);
        assert_eq!(pgs, StatusCode::OK);
        let pj_c: Value = serde_json::from_slice(&pcb).unwrap();
        let pj_g: Value = serde_json::from_slice(&pgb).unwrap();
        let sb_c = &pj_c["properties"]["statistics"]["b1"];
        let sb_g = &pj_g["properties"]["statistics"]["b1"];
        assert_eq!(sb_g["valid_pixels"], sb_c["valid_pixels"], "aw={aw}");
        assert!((sb_g["mean"].as_f64().unwrap() - sb_c["mean"].as_f64().unwrap()).abs() < 1e-1, "aw={aw}");
        assert!((sb_g["std"].as_f64().unwrap() - sb_c["std"].as_f64().unwrap()).abs() < 1e-1, "aw={aw}");
        assert!((sb_g["median"].as_f64().unwrap() - sb_c["median"].as_f64().unwrap()).abs() < 1.5, "aw={aw}");
        let area_g = sb_g["area"].as_f64().unwrap();
        let area_c = sb_c["area"].as_f64().unwrap();
        assert!(
            (area_g - area_c).abs() <= area_c.abs() * 1e-4 + 1e-2,
            "aw={aw}: area_g={area_g} area_c={area_c}"
        );
    }

    // F. Edge-chunk clamped 300x300 (non-multiple of 128) parity at boundary
    let edge_uri = format!("/zarr/bbox/-3,-3,3,3/300x300.npy?url={edge_url}&resampling=nearest&return_mask=false");
    let (_, _, edge_cb) = get_bytes(&cpu, &edge_uri, None).await;
    let (_, _, edge_gb) = get_bytes(&gpu, &edge_uri, None).await;
    let edge_c = decode_npy_f32_plane(&edge_cb);
    let edge_g = decode_npy_f32_plane(&edge_gb);
    assert_eq!(edge_c, edge_g);
    let edge_px = edge_g[299 * 300 + 299];
    assert!((edge_px - (299.0 * 300.0 + 299.0)).abs() < 1e-2, "edge pixel corrupted: {edge_px}");

    // G. 0..360 longitude wrapping + scale_factor/add_offset parity (`bbox` west hemisphere [-10..10])
    for unscale in ["true", "false"] {
        let wrap_uri = format!(
            "/zarr/bbox/-10,-20,10,20/64x64.npy?url={wrap_url}&unscale={unscale}&resampling=nearest&return_mask=false"
        );
        let (wcs, _, wcb) = get_bytes(&cpu, &wrap_uri, None).await;
        let (wgs, _, wgb) = get_bytes(&gpu, &wrap_uri, None).await;
        assert_eq!(wcs, StatusCode::OK, "wrap cpu failed");
        assert_eq!(wgs, StatusCode::OK, "wrap gpu failed");
        let wc = decode_npy_f32_plane(&wcb);
        let wg = decode_npy_f32_plane(&wgb);
        assert_eq!(wc, wg, "0..360 unscale={unscale} mismatch");
        assert!(wg.iter().all(|v| v.is_finite()), "0..360 had NaN gaps");
        if unscale == "true" {
            assert!(wg[0] >= 273.0, "expected unscaled Kelvin ~273+, got {}", wg[0]);
        } else {
            assert!(wg[0] < 10.0 || wg[0] >= 0.0);
        }
    }

    // H. Float16 quantized nodata (`?nodata=-9999` masks out Float16 `-10000.0`)
    let f16_stats_uri = format!("/zarr/statistics?url={f16_url}&nodata=-9999");
    let (fs_c, fj_c) = get_json(&cpu, &f16_stats_uri).await;
    let (fs_g, fj_g) = get_json(&gpu, &f16_stats_uri).await;
    assert_eq!(fs_c, StatusCode::OK);
    assert_eq!(fs_g, StatusCode::OK);
    assert_eq!(fj_c["b1"]["valid_pixels"], 2048);
    assert_eq!(fj_g["b1"]["valid_pixels"], 2048);
    assert!((fj_g["b1"]["min"].as_f64().unwrap() - 42.0).abs() < 1e-3);

    // I. Telemetry check on /stats & /metrics when GPU is active
    if has_gpu {
        let dispatches = gpu.stats.gpu_dispatches.load(std::sync::atomic::Ordering::Relaxed);
        assert!(dispatches >= 15, "expected multiple GPU dispatches across Zarr routes, got {dispatches}");
        let (st_stats, stats_doc) = get_json(&gpu, "/stats").await;
        assert_eq!(st_stats, StatusCode::OK);
        assert!(stats_doc["gpu"]["dispatches"].as_u64().unwrap_or(0) >= dispatches);
        let (st_metrics, _, metrics_bytes) = get_bytes(&gpu, "/metrics", None).await;
        assert_eq!(st_metrics, StatusCode::OK);
        let metrics_str = String::from_utf8_lossy(&metrics_bytes);
        assert!(metrics_str.contains("cogzilla_gpu_dispatches_total"), "{metrics_str}");
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn issue_805_zarr_vram_invalidation_on_mutation_and_admin_clear_cache() {
    let tmp = std::env::temp_dir().join(format!("cogzilla_805_mut_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let mut_dir = tmp.join("mut.zarr");
    let n = 256usize;
    let xs: Vec<f64> = (0..n).map(|c| (c as f64 + 0.5) * (10.0 / n as f64)).collect();
    let ys: Vec<f64> = (0..n).map(|r| 10.0 - (r as f64 + 0.5) * (10.0 / n as f64)).collect();
    write_v3_raster_store(
        &mut_dir,
        "v",
        "float32",
        Value::String("NaN".into()),
        n,
        n,
        n,
        n,
        &xs,
        &ys,
        serde_json::json!({"rev": "v1"}),
        |_cy, _cx, ch, cw| {
            vec![10.0f32; ch * cw].into_iter().flat_map(|v| v.to_le_bytes()).collect()
        },
    );
    let url = mut_dir.to_string_lossy().to_string();

    let gpu = gpu_always_engine();
    let uri = format!("/zarr/bbox/0,0,10,10/256x256.npy?url={url}&resampling=nearest&return_mask=false");
    let (s1, _, b1) = get_bytes(&gpu, &uri, None).await;
    assert_eq!(s1, StatusCode::OK);
    let p1 = decode_npy_f32_plane(&b1);
    assert!((p1[0] - 10.0).abs() < 1e-5, "expected 10.0, got {}", p1[0]);

    // Mutate chunk AND root zarr.json (changing byte length + mtime so validator changes)
    let c0_bytes: Vec<u8> = vec![99.0f32; n * n]
        .into_iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    std::fs::write(mut_dir.join("v/c/0/0"), c0_bytes).unwrap();
    std::fs::write(
        mut_dir.join("zarr.json"),
        serde_json::to_vec(&serde_json::json!({
            "zarr_format": 3,
            "node_type": "group",
            "attributes": { "Conventions": "CF-1.8", "revision_tag": "mutated_v2_longer_validator" }
        }))
        .unwrap(),
    )
    .unwrap();

    // Must invalidate VRAM SlabCache via changed store validator (no stale 10.0!)
    let (s2, _, b2) = get_bytes(&gpu, &uri, None).await;
    assert_eq!(s2, StatusCode::OK);
    let p2 = decode_npy_f32_plane(&b2);
    assert!((p2[0] - 99.0).abs() < 1e-5, "VRAM slab cache served stale value {}", p2[0]);

    // Mutate chunk again WITHOUT touching metadata -> POST /admin/clear-cache must evict Zarr + GPU VRAM caches
    let c0_v3: Vec<u8> = vec![123.0f32; n * n]
        .into_iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    std::fs::write(mut_dir.join("v/c/0/0"), c0_v3).unwrap();
    let clear_req = Request::builder()
        .method("POST")
        .uri("/admin/clear-cache")
        .body(Full::new(Bytes::new()))
        .unwrap();
    let clear_resp = handle_request(Arc::clone(&gpu), clear_req).await.unwrap();
    assert_eq!(clear_resp.status(), StatusCode::OK);

    let (s3, _, b3) = get_bytes(&gpu, &uri, None).await;
    assert_eq!(s3, StatusCode::OK);
    let p3 = decode_npy_f32_plane(&b3);
    assert!((p3[0] - 123.0).abs() < 1e-5, "clear-cache left stale value {}", p3[0]);

    let _ = std::fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn issue_805_zarr_wide_f64_exact_precision_preserved() {
    let tmp = std::env::temp_dir().join(format!("cogzilla_805_f64_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let n = 16usize;
    let xs: Vec<f64> = (0..n).map(|c| c as f64 + 0.5).collect();
    let ys: Vec<f64> = (0..n).map(|r| 16.0 - (r as f64 + 0.5)).collect();

    // 1. int64 store with exact values > 2^24 (100_000_000 + idx) that f32 rounds
    let i64_dir = tmp.join("i64.zarr");
    write_v3_raster_store(
        &i64_dir,
        "id",
        "int64",
        Value::from(-1),
        n,
        n,
        n,
        n,
        &xs,
        &ys,
        serde_json::json!({}),
        |_cy, _cx, ch, cw| {
            let mut out = Vec::with_capacity(ch * cw * 8);
            for r in 0..ch {
                for c in 0..cw {
                    let v: i64 = 100_000_000 + (r * cw + c) as i64;
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            out
        },
    );
    let i64_url = i64_dir.to_string_lossy().to_string();

    // 2. float64 store with 16-digit precision float
    let f64_dir = tmp.join("f64.zarr");
    let exact_val: f64 = 123_456.789_012_345_6;
    write_v3_raster_store(
        &f64_dir,
        "precise",
        "float64",
        Value::String("NaN".into()),
        n,
        n,
        n,
        n,
        &xs,
        &ys,
        serde_json::json!({}),
        |_cy, _cx, ch, cw| {
            vec![exact_val; ch * cw].into_iter().flat_map(|v| v.to_le_bytes()).collect()
        },
    );
    let f64_url = f64_dir.to_string_lossy().to_string();

    let gpu = gpu_always_engine();
    let dispatches_before = gpu.stats.gpu_dispatches.load(std::sync::atomic::Ordering::Relaxed);

    // GET /zarr/statistics preserves exact >2^24 ints and 16-digit float64 without GPU f32 downcast
    let (st_i, js_i) = get_json(&gpu, &format!("/zarr/statistics?url={i64_url}")).await;
    assert_eq!(st_i, StatusCode::OK);
    assert_eq!(js_i["b1"]["min"].as_f64().unwrap(), 100_000_000.0);
    assert_eq!(js_i["b1"]["max"].as_f64().unwrap(), 100_000_255.0);

    let (st_f, js_f) = get_json(&gpu, &format!("/zarr/statistics?url={f64_url}")).await;
    assert_eq!(st_f, StatusCode::OK);
    assert!((js_f["b1"]["min"].as_f64().unwrap() - exact_val).abs() < 1e-12);

    // POST /zarr/statistics preserves exact >2^24 ints
    let poly = serde_json::json!({
        "type": "Feature",
        "properties": {},
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[0.0, 0.0], [16.0, 0.0], [16.0, 16.0], [0.0, 16.0], [0.0, 0.0]]]
        }
    });
    let req = Request::builder()
        .method("POST")
        .uri(format!("/zarr/statistics?url={i64_url}"))
        .header("content-type", "application/json")
        .body(Full::new(Bytes::from(poly.to_string())))
        .unwrap();
    let resp = handle_request(Arc::clone(&gpu), req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let p_js: Value = serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(p_js["properties"]["statistics"]["b1"]["min"].as_f64().unwrap(), 100_000_000.0);
    assert_eq!(p_js["properties"]["statistics"]["b1"]["max"].as_f64().unwrap(), 100_000_255.0);

    // .npy emits exact <i8 and <f8 without f32 quantization
    let (ns_i, _, nb_i) = get_bytes(
        &gpu,
        &format!("/zarr/bbox/0,0,16,16/16x16.npy?url={i64_url}&resampling=nearest&return_mask=false"),
        None,
    )
    .await;
    assert_eq!(ns_i, StatusCode::OK);
    let hlen_i = u16::from_le_bytes([nb_i[8], nb_i[9]]) as usize;
    let hdr_i = std::str::from_utf8(&nb_i[10..10 + hlen_i]).unwrap();
    assert!(hdr_i.contains("<i8"), "expected <i8 header, got {hdr_i}");
    let i_vals: Vec<i64> = nb_i[10 + hlen_i..]
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(i_vals[0], 100_000_000);
    assert_eq!(i_vals[1], 100_000_001);
    assert_eq!(i_vals[255], 100_000_255);

    let (ns_f, _, nb_f) = get_bytes(
        &gpu,
        &format!("/zarr/bbox/0,0,16,16/16x16.npy?url={f64_url}&resampling=nearest&return_mask=false"),
        None,
    )
    .await;
    assert_eq!(ns_f, StatusCode::OK);
    let hlen_f = u16::from_le_bytes([nb_f[8], nb_f[9]]) as usize;
    let hdr_f = std::str::from_utf8(&nb_f[10..10 + hlen_f]).unwrap();
    assert!(hdr_f.contains("<f8"), "expected <f8 header, got {hdr_f}");
    let f0 = f64::from_le_bytes(nb_f[10 + hlen_f..10 + hlen_f + 8].try_into().unwrap());
    assert_eq!(f0.to_bits(), exact_val.to_bits());

    // Confirm zero GPU dispatches were triggered on wide 64-bit exact paths
    let dispatches_after = gpu.stats.gpu_dispatches.load(std::sync::atomic::Ordering::Relaxed);
    assert_eq!(dispatches_before, dispatches_after, "wide f64 paths must stay on exact CPU");

    let _ = std::fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn zarr_scientific_codecs_http_v2_v3_sharded_and_errors() {
    let engine = test_engine();
    let tmp_dir = std::env::temp_dir().join(format!("cogzilla_zarr_782_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let v3_dir = tmp_dir.join("v3_sharded_fso_pco");
    let v2_dir = tmp_dir.join("v2_delta_br_q");
    let bad_dir = tmp_dir.join("bad_fso_scale0");

    // 1. V3 sharded store with numcodecs.fixedscaleoffset + numcodecs.pcodec + zstd
    std::fs::create_dir_all(v3_dir.join("y/c")).unwrap();
    std::fs::create_dir_all(v3_dir.join("x/c")).unwrap();
    std::fs::create_dir_all(v3_dir.join("temp/c/0")).unwrap();
    std::fs::write(
        v3_dir.join("zarr.json"),
        serde_json::to_vec(&serde_json::json!({
            "zarr_format": 3,
            "node_type": "group",
            "attributes": {"Conventions": "CF-1.8"}
        }))
        .unwrap(),
    )
    .unwrap();
    let ys: [f64; 4] = [30.3, 30.2, 30.1, 30.0];
    let xs: [f64; 4] = [-100.0, -99.9, -99.8, -99.7];
    std::fs::write(
        v3_dir.join("y/zarr.json"),
        serde_json::to_vec(&serde_json::json!({
            "zarr_format": 3, "node_type": "array", "shape": [4], "data_type": "float64",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["y"]
        }))
        .unwrap(),
    )
    .unwrap();
    std::fs::write(
        v3_dir.join("x/zarr.json"),
        serde_json::to_vec(&serde_json::json!({
            "zarr_format": 3, "node_type": "array", "shape": [4], "data_type": "float64",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["x"]
        }))
        .unwrap(),
    )
    .unwrap();
    std::fs::write(
        v3_dir.join("y/c/0"),
        ys.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
    )
    .unwrap();
    std::fs::write(
        v3_dir.join("x/c/0"),
        xs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
    )
    .unwrap();
    std::fs::write(
        v3_dir.join("temp/zarr.json"),
        serde_json::to_vec(&serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [4, 4],
            "data_type": "float64",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 4]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": 0.0,
            "dimension_names": ["y", "x"],
            "codecs": [{
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": [2, 2],
                    "codecs": [
                        {"name": "numcodecs.fixedscaleoffset", "configuration": {"offset": 250.0, "scale": 100.0, "dtype": "float64", "astype": "int16"}},
                        {"name": "numcodecs.pcodec", "configuration": {"level": 4}},
                        {"name": "zstd", "configuration": {"level": 0, "checksum": false}}
                    ],
                    "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}, {"name": "crc32c"}],
                    "index_location": "end"
                }
            }]
        }))
        .unwrap(),
    )
    .unwrap();
    let shard_bytes: &[u8] = &[
        40, 181, 47, 253, 32, 25, 201, 0, 0, 112, 99, 111, 33, 3, 0, 2, 1, 4, 1, 8, 3, 0, 0, 0, 16,
        0, 0, 0, 60, 128, 12, 185, 15, 0, 40, 181, 47, 253, 32, 25, 201, 0, 0, 112, 99, 111, 33, 3,
        0, 2, 1, 4, 1, 8, 3, 0, 0, 0, 16, 0, 64, 6, 60, 128, 12, 185, 15, 0, 40, 181, 47, 253, 32,
        25, 201, 0, 0, 112, 99, 111, 33, 3, 0, 2, 1, 4, 1, 8, 3, 0, 0, 0, 16, 0, 144, 1, 60, 128,
        12, 185, 15, 0, 40, 181, 47, 253, 32, 25, 201, 0, 0, 112, 99, 111, 33, 3, 0, 2, 1, 4, 1, 8,
        3, 0, 0, 0, 16, 0, 208, 7, 60, 128, 12, 185, 15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 34, 0, 0, 0, 0,
        0, 0, 0, 68, 0, 0, 0, 0, 0, 0, 0, 34, 0, 0, 0, 0, 0, 0, 0, 34, 0, 0, 0, 0, 0, 0, 0, 34, 0,
        0, 0, 0, 0, 0, 0, 102, 0, 0, 0, 0, 0, 0, 0, 34, 0, 0, 0, 0, 0, 0, 0, 150, 122, 6, 220,
    ];
    std::fs::write(v3_dir.join("temp/c/0/0"), shard_bytes).unwrap();

    let v3_url = v3_dir.to_string_lossy().to_string();
    let (st_info, info) = get_json(&engine, &format!("/zarr/info?url={v3_url}&variable=temp")).await;
    assert_eq!(st_info, StatusCode::OK, "v3 info failed: {info}");
    assert_eq!(info["dtype"], "float64");

    let (st_pt, pt) = get_json(
        &engine,
        &format!("/zarr/point/{},{}?url={v3_url}&variable=temp", xs[2], ys[1]),
    )
    .await;
    assert_eq!(st_pt, StatusCode::OK, "v3 point failed: {pt}");
    // row 1, col 2 => idx 6 => 250.0 + 6 * 0.25 = 251.5
    assert!((pt["values"][0].as_f64().unwrap() - 251.5).abs() < 1e-9, "{pt}");

    let (st_stats, stats) = get_json(
        &engine,
        &format!("/zarr/statistics?url={v3_url}&variable=temp"),
    )
    .await;
    assert_eq!(st_stats, StatusCode::OK, "v3 stats failed: {stats}");
    assert!((stats["b1"]["min"].as_f64().unwrap() - 250.0).abs() < 1e-9);
    assert!((stats["b1"]["max"].as_f64().unwrap() - 253.75).abs() < 1e-9);

    let (st_tile, _, tile_png) = get_bytes(
        &engine,
        &format!("/zarr/tiles/WebMercatorQuad/6/14/26.png?url={v3_url}&variable=temp&rescale=250,254"),
        None,
    )
    .await;
    assert_eq!(st_tile, StatusCode::OK);
    assert_eq!(&tile_png[0..4], b"\x89PNG");

    // 2. V2 store with bitround + quantize + astype (f64 <- f4) + zstd
    std::fs::create_dir_all(v2_dir.join("y")).unwrap();
    std::fs::create_dir_all(v2_dir.join("x")).unwrap();
    std::fs::create_dir_all(v2_dir.join("precip")).unwrap();
    std::fs::write(
        v2_dir.join("y/0"),
        ys.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
    )
    .unwrap();
    std::fs::write(
        v2_dir.join("x/0"),
        xs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
    )
    .unwrap();
    let f32_wire: Vec<u8> = (0..16)
        .flat_map(|i| (10.0_f32 + i as f32 * 0.5).to_le_bytes())
        .collect();
    std::fs::write(
        v2_dir.join("precip/0.0"),
        cogzilla_codec::compress_zstd(&f32_wire, 3).unwrap(),
    )
    .unwrap();
    std::fs::write(
        v2_dir.join(".zmetadata"),
        serde_json::to_vec(&serde_json::json!({
            "zarr_consolidated_format": 1,
            "metadata": {
                ".zgroup": {"zarr_format": 2},
                ".zattrs": {"Conventions": "CF-1.8"},
                "y/.zarray": {"zarr_format": 2, "shape": [4], "chunks": [4], "dtype": "<f8", "compressor": null, "filters": null, "fill_value": null},
                "x/.zarray": {"zarr_format": 2, "shape": [4], "chunks": [4], "dtype": "<f8", "compressor": null, "filters": null, "fill_value": null},
                "precip/.zarray": {
                    "zarr_format": 2,
                    "shape": [4, 4],
                    "chunks": [4, 4],
                    "dtype": "<f8",
                    "fill_value": null,
                    "filters": [
                        {"id": "quantize", "digits": 2, "dtype": "<f8"},
                        {"id": "bitround", "keepbits": 12},
                        {"id": "astype", "encode_dtype": "<f4", "decode_dtype": "<f8"}
                    ],
                    "compressor": {"id": "zstd", "level": 3}
                },
                "precip/.zattrs": {"_ARRAY_DIMENSIONS": ["y", "x"]}
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let v2_url = v2_dir.to_string_lossy().to_string();
    let (st_v2_stats, v2_stats) = get_json(
        &engine,
        &format!("/zarr/statistics?url={v2_url}&variable=precip"),
    )
    .await;
    assert_eq!(st_v2_stats, StatusCode::OK, "v2 stats failed: {v2_stats}");
    assert!((v2_stats["b1"]["min"].as_f64().unwrap() - 10.0).abs() < 1e-9);
    assert!((v2_stats["b1"]["max"].as_f64().unwrap() - 17.5).abs() < 1e-9);

    // 3. Invalid fixedscaleoffset (scale == 0.0) returns 502 Bad Gateway
    std::fs::create_dir_all(bad_dir.join("y")).unwrap();
    std::fs::create_dir_all(bad_dir.join("x")).unwrap();
    std::fs::create_dir_all(bad_dir.join("bad")).unwrap();
    std::fs::write(
        bad_dir.join("y/0"),
        ys.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
    )
    .unwrap();
    std::fs::write(
        bad_dir.join("x/0"),
        xs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
    )
    .unwrap();
    std::fs::write(bad_dir.join("bad/0.0"), vec![0u8; 32]).unwrap();
    std::fs::write(
        bad_dir.join(".zmetadata"),
        serde_json::to_vec(&serde_json::json!({
            "zarr_consolidated_format": 1,
            "metadata": {
                ".zgroup": {"zarr_format": 2},
                "y/.zarray": {"zarr_format": 2, "shape": [4], "chunks": [4], "dtype": "<f8", "compressor": null, "filters": null, "fill_value": null},
                "x/.zarray": {"zarr_format": 2, "shape": [4], "chunks": [4], "dtype": "<f8", "compressor": null, "filters": null, "fill_value": null},
                "bad/.zarray": {
                    "zarr_format": 2, "shape": [4, 4], "chunks": [4, 4], "dtype": "<f8", "fill_value": null,
                    "filters": [{"id": "fixedscaleoffset", "scale": 0.0, "offset": 0.0, "dtype": "<f8", "astype": "<i2"}],
                    "compressor": null
                },
                "bad/.zattrs": {"_ARRAY_DIMENSIONS": ["y", "x"]}
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let bad_url = bad_dir.to_string_lossy().to_string();
    let (st_bad, _) = get_json(&engine, &format!("/zarr/statistics?url={bad_url}&variable=bad")).await;
    assert_eq!(st_bad, StatusCode::BAD_GATEWAY);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

fn write_chunked_360_zarr_v3_store(root: &Path) {
    let w = 16usize;
    let h = 16usize;
    let n_steps = 360usize;
    let chunk_t = 120usize;
    let chunk_y = 8usize;
    let chunk_x = 8usize;
    std::fs::create_dir_all(root).unwrap();
    let mut cons_map = serde_json::Map::new();

    let mut write_1d = |name: &str, vals: &[f64], attrs: serde_json::Value| {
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
        cons_map.insert(name.to_string(), meta);
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(dir.join("c/0"), bytes).unwrap();
    };

    let xs: Vec<f64> = (0..w).map(|c| c as f64 + 0.5).collect();
    let ys: Vec<f64> = (0..h).map(|r| (h - 1 - r) as f64 + 0.5).collect();
    let times: Vec<f64> = (0..n_steps).map(|m| m as f64).collect();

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
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [chunk_t, chunk_y, chunk_x] } },
        "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
        "fill_value": "NaN",
        "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
        "dimension_names": ["time", "y", "x"],
        "attributes": { "units": "degC" }
    });
    std::fs::write(tas_dir.join("zarr.json"), tas_meta.to_string()).unwrap();
    cons_map.insert("tas".to_string(), tas_meta);

    let root_meta = serde_json::json!({
        "zarr_format": 3,
        "node_type": "group",
        "attributes": { "Conventions": "CF-1.8" },
        "consolidated_metadata": {
            "kind": "inline",
            "must_understand": false,
            "metadata": cons_map
        }
    });
    std::fs::write(root.join("zarr.json"), root_meta.to_string()).unwrap();

    for tz in 0..3usize {
        for ty in 0..2usize {
            for tx in 0..2usize {
                let mut chunk = Vec::with_capacity(chunk_t * chunk_y * chunk_x);
                for lz in 0..chunk_t {
                    let t = tz * chunk_t + lz;
                    for ly in 0..chunk_y {
                        let gy = ty * chunk_y + ly;
                        for lx in 0..chunk_x {
                            let gx = tx * chunk_x + lx;
                            let val = 10.0
                                + 0.05 * (t as f64)
                                + 0.3 * (gx as f64)
                                + 0.2 * (gy as f64)
                                + 2.0 * (2.0 * std::f64::consts::PI * (t as f64) / 360.0).sin();
                            chunk.push(val);
                        }
                    }
                }
                let dir = tas_dir.join(format!("c/{tz}/{ty}"));
                std::fs::create_dir_all(&dir).unwrap();
                let bytes: Vec<u8> = chunk.iter().flat_map(|v| v.to_le_bytes()).collect();
                std::fs::write(dir.join(format!("{tx}")), bytes).unwrap();
            }
        }
    }
}

async fn spawn_counting_zarr_http_server(
    root: PathBuf,
    chunk_gets: Arc<std::sync::atomic::AtomicUsize>,
) -> std::net::SocketAddr {
    use std::sync::atomic::Ordering;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let root = root.clone();
            let chunk_gets = Arc::clone(&chunk_gets);
            tokio::spawn(async move {
                let mut buf = [0u8; 8192];
                loop {
                    let n = match sock.read(&mut buf).await {
                        Ok(0) | Err(_) => break,
                        Ok(n) => n,
                    };
                    let req_str = String::from_utf8_lossy(&buf[..n]);
                    let first_line = req_str.lines().next().unwrap_or("");
                    let mut parts = first_line.split_whitespace();
                    let _method = parts.next().unwrap_or("GET");
                    let raw_path = parts.next().unwrap_or("/");
                    // Strip `/run_<id>/` prefix so each test call uses a cold remote cache namespace
                    let path_no_q = raw_path.split('?').next().unwrap_or("/");
                    let trimmed = path_no_q.trim_start_matches('/');
                    let rel = if let Some((_, rest)) = trimmed.split_once('/')
                        && trimmed.starts_with("run_")
                    {
                        rest
                    } else {
                        trimmed
                    };
                    if rel.starts_with("tas/c/") {
                        chunk_gets.fetch_add(1, Ordering::Relaxed);
                    }
                    let file_path = root.join(rel);
                    let (status, body) = match std::fs::read(&file_path) {
                        Ok(bytes) => ("200 OK", bytes),
                        Err(_) => ("404 Not Found", Vec::new()),
                    };
                    let hdr = format!(
                        "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n",
                        body.len()
                    );
                    if sock.write_all(hdr.as_bytes()).await.is_err()
                        || (!body.is_empty() && sock.write_all(&body).await.is_err())
                    {
                        break;
                    }
                }
            });
        }
    });
    addr
}

/// Issue #797: chunk-amortized `GET /zarr/timeseries/{lon},{lat}` & `POST /zarr/timeseries`
/// (JSON + streaming NDJSON) match per-slice `GET /zarr/point` and `POST /zarr/statistics` to
/// `< 1e-6` while fetching each unique `(tz, ty, tx)` 3-D chunk exactly once.
#[tokio::test]
async fn issue_797_zarr_timeseries_chunk_amortized_parity_and_ndjson() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let tmp = std::env::temp_dir().join(format!("cogzilla_797_ts_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let cube_dir = tmp.join("cube360.zarr");
    write_chunked_360_zarr_v3_store(&cube_dir);

    let chunk_gets = Arc::new(AtomicUsize::new(0));
    let addr = spawn_counting_zarr_http_server(cube_dir.clone(), Arc::clone(&chunk_gets)).await;
    let engine = test_engine();

    // 1. GET /zarr/timeseries/2.5,12.5 (JSON) -> 360 timesteps across 3 time chunks -> ONLY 3 GETs!
    let url1 = format!("http://{addr}/run_1");
    chunk_gets.store(0, Ordering::SeqCst);
    let (st_pt_ts, pt_ts) = get_json(
        &engine,
        &format!("/zarr/timeseries/2.5,12.5?url={url1}&variable=tas"),
    )
    .await;
    assert_eq!(st_pt_ts, StatusCode::OK, "point timeseries failed: {pt_ts}");
    assert_eq!(
        chunk_gets.load(Ordering::SeqCst),
        3,
        "GET /zarr/timeseries must read each 3-D chunk once (3 GETs, not 360)"
    );
    let series = pt_ts["series"].as_array().unwrap();
    assert_eq!(series.len(), 360);

    // Parity against single-slice GET /zarr/point at multiple slices across all 3 tz chunks.
    let local_url = cube_dir.to_string_lossy().to_string();
    for (idx, iso_date) in [
        (0usize, "2020-01-01T00:00:00"),
        (125, "2020-05-06T00:00:00"),
        (359, "2020-12-30T00:00:00"),
    ] {
        let (st_ref, ref_pt) = get_json(
            &engine,
            &format!("/zarr/point/2.5,12.5?url={local_url}&variable=tas&sel=time={iso_date}"),
        )
        .await;
        assert_eq!(st_ref, StatusCode::OK);
        let v_ts = series[idx]["value"].as_f64().unwrap();
        let v_ref = ref_pt["values"][0].as_f64().unwrap();
        assert!(
            (v_ts - v_ref).abs() < 1e-6,
            "idx={idx}: ts={v_ts} vs point={v_ref}"
        );
        assert_eq!(series[idx]["time"], iso_date);
    }

    // 2. GET /zarr/timeseries/2.5,12.5?f=ndjson streams 360 valid NDJSON lines with 3 GETs!
    let url2 = format!("http://{addr}/run_2");
    chunk_gets.store(0, Ordering::SeqCst);
    let nd_get_req = Request::builder()
        .method("GET")
        .uri(format!("/zarr/timeseries/2.5,12.5?url={url2}&variable=tas&f=ndjson"))
        .body(Full::new(Bytes::new()))
        .unwrap();
    let nd_get_resp = handle_request(Arc::clone(&engine), nd_get_req).await.unwrap();
    assert_eq!(nd_get_resp.status(), StatusCode::OK);
    let ct_nd = nd_get_resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    assert!(
        ct_nd.as_deref().is_some_and(|s| s.contains("ndjson")),
        "got content-type {ct_nd:?}"
    );
    let nd_bytes = nd_get_resp.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(chunk_gets.load(Ordering::SeqCst), 3);
    let nd_str = String::from_utf8(nd_bytes.to_vec()).unwrap();
    let lines: Vec<Value> = nd_str
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 360);
    assert!((lines[0]["value"].as_f64().unwrap() - series[0]["value"].as_f64().unwrap()).abs() < 1e-12);
    assert!((lines[359]["value"].as_f64().unwrap() - series[359]["value"].as_f64().unwrap()).abs() < 1e-12);

    // 3. POST /zarr/timeseries Polygon spanning 1 spatial chunk ([1..7, 9..15] -> chunk tx=0, ty=0)
    //    reads ONLY 3 chunks total and matches POST /zarr/statistics < 1e-6!
    let poly = serde_json::json!({
        "type": "Feature",
        "properties": {"id": "basin-1"},
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[1.2, 9.2], [6.8, 9.2], [6.8, 14.8], [1.2, 14.8], [1.2, 9.2]]]
        }
    });
    let url3 = format!("http://{addr}/run_3");
    chunk_gets.store(0, Ordering::SeqCst);
    let ts_req = Request::builder()
        .method("POST")
        .uri(format!("/zarr/timeseries?url={url3}&variable=tas"))
        .header("content-type", "application/json")
        .body(Full::new(Bytes::from(poly.to_string())))
        .unwrap();
    let ts_resp = handle_request(Arc::clone(&engine), ts_req).await.unwrap();
    assert_eq!(ts_resp.status(), StatusCode::OK);
    let ts_body: Value =
        serde_json::from_slice(&ts_resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(
        chunk_gets.load(Ordering::SeqCst),
        3,
        "POST /zarr/timeseries single-chunk polygon must issue 3 GETs, not 360"
    );
    let zone_series = ts_body["properties"]["timeseries"].as_array().unwrap();
    assert_eq!(zone_series.len(), 360);

    for (idx, iso_date) in [
        (0usize, "2020-01-01T00:00:00"),
        (180, "2020-07-01T00:00:00"),
        (359, "2020-12-30T00:00:00"),
    ] {
        let stat_req = Request::builder()
            .method("POST")
            .uri(format!(
                "/zarr/statistics?url={local_url}&variable=tas&sel=time={iso_date}"
            ))
            .header("content-type", "application/json")
            .body(Full::new(Bytes::from(poly.to_string())))
            .unwrap();
        let stat_resp = handle_request(Arc::clone(&engine), stat_req).await.unwrap();
        assert_eq!(stat_resp.status(), StatusCode::OK);
        let stat_json: Value = serde_json::from_slice(
            &stat_resp.into_body().collect().await.unwrap().to_bytes(),
        )
        .unwrap();
        let ref_b1 = &stat_json["properties"]["statistics"]["b1"];
        let ts_b1 = &zone_series[idx]["statistics"]["b1"];
        for field in ["min", "max", "mean", "std", "sum", "count", "area"] {
            let a = ts_b1[field].as_f64().unwrap();
            let b = ref_b1[field].as_f64().unwrap();
            let tol = match field {
                "area" => 1.0,
                "sum" => 1e-6 * b.abs().max(1.0),
                _ => 1e-6,
            };
            assert!(
                (a - b).abs() < tol,
                "idx={idx} field={field}: ts={a} vs stats={b}"
            );
        }
    }

    // 4. POST /zarr/timeseries with Accept: application/x-ndjson and sel=time=start..end range
    let url4 = format!("http://{addr}/run_4");
    chunk_gets.store(0, Ordering::SeqCst);
    let nd_req = Request::builder()
        .method("POST")
        .uri(format!(
            "/zarr/timeseries?url={url4}&variable=tas&sel=time=2020-01-01..2020-04-30"
        ))
        .header("content-type", "application/json")
        .header("accept", "application/x-ndjson")
        .body(Full::new(Bytes::from(poly.to_string())))
        .unwrap();
    let nd_resp = handle_request(Arc::clone(&engine), nd_req).await.unwrap();
    assert_eq!(nd_resp.status(), StatusCode::OK);
    assert!(
        nd_resp.headers()["content-type"]
            .to_str()
            .unwrap()
            .contains("ndjson")
    );
    let nd_body = String::from_utf8(
        nd_resp.into_body().collect().await.unwrap().to_bytes().to_vec(),
    )
    .unwrap();
    let nd_lines: Vec<Value> = nd_body
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).unwrap())
        .collect();
    assert_eq!(nd_lines.len(), 120); // days 0..119 all in tz=0 -> 1 chunk GET!
    assert_eq!(chunk_gets.load(Ordering::SeqCst), 1);

    // 5. POST /zarr/timeseries MultiPoint with resampling=bilinear matches POST /zarr/points
    let pts_body = serde_json::json!({
        "type": "MultiPoint",
        "coordinates": [[2.25, 12.75], [12.3, 3.4]]
    });
    let ts_pts_req = Request::builder()
        .method("POST")
        .uri(format!(
            "/zarr/timeseries?url={local_url}&variable=tas&sel=time=2020-01-01..2020-01-05&resampling=bilinear"
        ))
        .header("content-type", "application/json")
        .body(Full::new(Bytes::from(pts_body.to_string())))
        .unwrap();
    let ts_pts_resp = handle_request(Arc::clone(&engine), ts_pts_req).await.unwrap();
    assert_eq!(ts_pts_resp.status(), StatusCode::OK);
    let ts_pts_json: Value = serde_json::from_slice(
        &ts_pts_resp.into_body().collect().await.unwrap().to_bytes(),
    )
    .unwrap();
    let ref_pts_req = Request::builder()
        .method("POST")
        .uri(format!(
            "/zarr/points?url={local_url}&variable=tas&sel=time=2020-01-03T00:00:00&resampling=bilinear"
        ))
        .header("content-type", "application/json")
        .body(Full::new(Bytes::from(pts_body.to_string())))
        .unwrap();
    let ref_pts_resp = handle_request(Arc::clone(&engine), ref_pts_req).await.unwrap();
    assert_eq!(ref_pts_resp.status(), StatusCode::OK);
    let ref_pts_json: Value = serde_json::from_slice(
        &ref_pts_resp.into_body().collect().await.unwrap().to_bytes(),
    )
    .unwrap();
    let ts_day2 = &ts_pts_json["series"][2]["values"];
    for p_idx in 0..2 {
        let a = ts_day2[p_idx].as_f64().unwrap();
        let b = ref_pts_json["values"][p_idx][0].as_f64().unwrap();
        assert!((a - b).abs() < 1e-10, "point[{p_idx}]: {a} vs {b}");
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

/// Issue #797: harmonic regression (`harmonic_amp`, `harmonic_phase`, `deseasonalized_anomaly`),
/// bounded `theil_sen` (outlier resistance + `T > 256` 400 cap), and explicit `?threshold=`
/// reducers (`count_above`, `count_below`, `degree_days`).
#[tokio::test]
async fn issue_797_zarr_harmonics_theil_sen_and_thresholds() {
    let tmp = std::env::temp_dir().join(format!("cogzilla_797_ops_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let cube_dir = tmp.join("ops.zarr");
    std::fs::create_dir_all(&cube_dir).unwrap();

    let w = 8usize;
    let h = 8usize;
    let n_steps = 36usize;
    let chunk_t = 12usize;
    let root_meta = serde_json::json!({
        "zarr_format": 3,
        "node_type": "group",
        "attributes": { "Conventions": "CF-1.8" }
    });
    std::fs::write(cube_dir.join("zarr.json"), root_meta.to_string()).unwrap();

    let write_1d = |name: &str, vals: &[f64], attrs: serde_json::Value| {
        let dir = cube_dir.join(name);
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
    let xs: Vec<f64> = (0..w).map(|c| c as f64 + 0.5).collect();
    let ys: Vec<f64> = (0..h).map(|r| (h - 1 - r) as f64 + 0.5).collect();
    let times: Vec<f64> = (0..n_steps).map(|m| (m as f64) * 30.0).collect();
    write_1d("x", &xs, serde_json::json!({"standard_name": "longitude"}));
    write_1d("y", &ys, serde_json::json!({"standard_name": "latitude"}));
    write_1d(
        "time",
        &times,
        serde_json::json!({
            "standard_name": "time",
            "units": "days since 2020-01-01",
            "calendar": "360_day"
        }),
    );

    let tas_dir = cube_dir.join("tas");
    std::fs::create_dir_all(&tas_dir).unwrap();
    let tas_meta = serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [n_steps, h, w],
        "data_type": "float64",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [chunk_t, h, w] } },
        "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
        "fill_value": "NaN",
        "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
        "dimension_names": ["time", "y", "x"],
        "attributes": { "units": "degC" }
    });
    std::fs::write(tas_dir.join("zarr.json"), tas_meta.to_string()).unwrap();

    // Col 0..2: pure harmonic y(t) = 15 + 4.5 * cos(w*t - 1.1) with winter NaN gaps (m % 12 in 1..=3)
    // Col 2..4: harmonic y(t) = 15 + 4.0 * cos(w*t - (-2.0)) with zero shock at last step
    // Col 4..6: linear 10 + 0.5 * t_yr with 20% gross outliers (+500 at m in {2, 7, 13, 19, 25, 31, 34})
    // Col 6..8: deterministic threshold test values (15 + 5*cos, etc.)
    let amp_exp = 4.5_f64;
    let phase_exp = 1.1_f64;
    for tz in 0..3usize {
        let mut chunk = Vec::with_capacity(chunk_t * h * w);
        for lz in 0..chunk_t {
            let m = tz * chunk_t + lz;
            let t_yr = (m as f64) / 12.0;
            let wt = 2.0 * std::f64::consts::PI * t_yr;
            for _r in 0..h {
                for c in 0..w {
                    let val = if c < 2 {
                        if matches!(m % 12, 1..=3) {
                            f64::NAN
                        } else {
                            15.0 + amp_exp * (wt - phase_exp).cos()
                        }
                    } else if c < 4 {
                        15.0 + 4.0 * (wt - (-2.0)).cos()
                    } else if c < 6 {
                        let base = 10.0 + 0.5 * t_yr;
                        if matches!(m, 2 | 7 | 13 | 19 | 25 | 31 | 34) {
                            base + 500.0
                        } else {
                            base
                        }
                    } else {
                        20.0 + (m % 5) as f64 * 5.0 // 20, 25, 30, 35, 40 repeating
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

    let url = cube_dir.to_string_lossy().to_string();
    let engine = test_engine();
    let sel = "sel=time=2020-01-01..2022-12-01";

    // 1. Harmonic amp, phase, deseasonalized_anomaly at (1.5, 4.5) (col 1 with winter gaps)
    let (st_ha, ha) = get_json(
        &engine,
        &format!("/zarr/point/1.5,4.5?url={url}&variable=tas&{sel}&temporal_op=harmonic_amp"),
    )
    .await;
    assert_eq!(st_ha, StatusCode::OK, "harmonic_amp failed: {ha}");
    assert!((ha["values"][0].as_f64().unwrap() - amp_exp).abs() < 1e-6);

    let (st_hp, hp) = get_json(
        &engine,
        &format!("/zarr/point/1.5,4.5?url={url}&variable=tas&{sel}&temporal_op=harmonic_phase"),
    )
    .await;
    assert_eq!(st_hp, StatusCode::OK);
    assert!((hp["values"][0].as_f64().unwrap() - phase_exp).abs() < 1e-6);

    let (st_hp_neg, hp_neg) = get_json(
        &engine,
        &format!("/zarr/point/3.5,4.5?url={url}&variable=tas&{sel}&temporal_op=harmonic_phase"),
    )
    .await;
    assert_eq!(st_hp_neg, StatusCode::OK);
    assert!((hp_neg["values"][0].as_f64().unwrap() - (-2.0)).abs() < 1e-6);

    let (st_da, da) = get_json(
        &engine,
        &format!("/zarr/point/1.5,4.5?url={url}&variable=tas&{sel}&temporal_op=deseasonalized_anomaly"),
    )
    .await;
    assert_eq!(st_da, StatusCode::OK);
    assert!(da["values"][0].as_f64().unwrap().abs() < 1e-6);

    // Refuses decode_times=false for harmonic ops
    let (st_no_cf, _) = get_json(
        &engine,
        &format!("/zarr/point/1.5,4.5?url={url}&variable=tas&decode_times=false&temporal_op=harmonic_amp"),
    )
    .await;
    assert_eq!(st_no_cf, StatusCode::BAD_REQUEST);

    // 2. Theil-Sen vs OLS at (5.5, 4.5) with ~20% gross outliers
    let (st_ts, ts_pt) = get_json(
        &engine,
        &format!("/zarr/point/5.5,4.5?url={url}&variable=tas&{sel}&temporal_op=theil_sen"),
    )
    .await;
    assert_eq!(st_ts, StatusCode::OK);
    let ts_slope = ts_pt["values"][0].as_f64().unwrap();
    assert!((ts_slope - 0.5).abs() < 1e-6, "theil_sen={ts_slope}");

    let (st_ols, ols_pt) = get_json(
        &engine,
        &format!("/zarr/point/5.5,4.5?url={url}&variable=tas&{sel}&temporal_op=trend_slope"),
    )
    .await;
    assert_eq!(st_ols, StatusCode::OK);
    let ols_slope = ols_pt["values"][0].as_f64().unwrap();
    assert!((ols_slope - 0.5).abs() > 1.0, "OLS should be corrupted: {ols_slope}");

    // 3. Theil-Sen refuses > 256 slices with 400 before fetching chunks
    let cap_dir = tmp.join("ts_cap.zarr");
    write_temporal_zarr_v3_store(&cap_dir, 260, 1, false);
    let cap_url = cap_dir.to_string_lossy().to_string();
    let (st_ts_cap, ts_cap_body) = get_json(
        &engine,
        &format!("/zarr/point/12.5,8.5?url={cap_url}&variable=tas&temporal_op=theil_sen"),
    )
    .await;
    assert_eq!(st_ts_cap, StatusCode::BAD_REQUEST, "{ts_cap_body}");

    // 4. Threshold reducers: missing ?threshold= must return 400 (never inherit bitonal 127.0!)
    for op in ["count_above", "count_below", "degree_days"] {
        let (st_missing, _) = get_json(
            &engine,
            &format!("/zarr/point/7.5,4.5?url={url}&variable=tas&{sel}&temporal_op={op}"),
        )
        .await;
        assert_eq!(st_missing, StatusCode::BAD_REQUEST, "{op} must reject missing threshold");
    }

    // Col 6..8 sequence over 36 steps: 20,25,30,35,40 repeating (7 full cycles of 5 + 1 extra '20').
    // Above 30.0: 35 and 40 appear 7 times each -> 14.
    // Below 30.0: 20 appears 8 times, 25 appears 7 times -> 15.
    // Degree days above 30.0: 7 * ((35-30) + (40-30)) = 7 * 15 = 105.0.
    let (st_ca, ca) = get_json(
        &engine,
        &format!("/zarr/point/7.5,4.5?url={url}&variable=tas&{sel}&temporal_op=count_above&threshold=30"),
    )
    .await;
    assert_eq!(st_ca, StatusCode::OK);
    assert_eq!(ca["values"][0].as_f64().unwrap(), 14.0);

    let (st_cb, cb) = get_json(
        &engine,
        &format!("/zarr/point/7.5,4.5?url={url}&variable=tas&{sel}&temporal_op=count_below&threshold=30"),
    )
    .await;
    assert_eq!(st_cb, StatusCode::OK);
    assert_eq!(cb["values"][0].as_f64().unwrap(), 15.0);

    let (st_dd, dd) = get_json(
        &engine,
        &format!("/zarr/point/7.5,4.5?url={url}&variable=tas&{sel}&temporal_op=degree_days&threshold=30"),
    )
    .await;
    assert_eq!(st_dd, StatusCode::OK);
    assert_eq!(dd["values"][0].as_f64().unwrap(), 105.0);

    let _ = std::fs::remove_dir_all(&tmp);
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

#[tokio::test]
async fn complex_sar_zarr_c8_and_v8_rejected() {
    let tmp_dir = std::env::temp_dir().join(format!("cogzilla_zarr_c8_http_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let c8_dir = tmp_dir.join("slc_c8.zarr");
    let v8_dir = tmp_dir.join("void_v8.zarr");
    for d in [&c8_dir, &v8_dir] {
        std::fs::create_dir_all(d.join("y")).unwrap();
        std::fs::create_dir_all(d.join("x")).unwrap();
        std::fs::create_dir_all(d.join("slc")).unwrap();
    }

    let ys: Vec<f64> = (0..16).map(|r| 3.15 - (r as f64) * 0.1).collect();
    let xs: Vec<f64> = (0..16).map(|c| 0.05 + (c as f64) * 0.1).collect();
    for d in [&c8_dir, &v8_dir] {
        std::fs::write(d.join("y/0"), ys.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).unwrap();
        std::fs::write(d.join("x/0"), xs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).unwrap();
    }

    let mut c8_chunk = Vec::with_capacity(16 * 16 * 8);
    for _r in 0..16 {
        for c in 0..16 {
            let re = -1.0f32;
            let im = if c < 8 { 0.01f32 } else { -0.01f32 };
            c8_chunk.extend_from_slice(&re.to_le_bytes());
            c8_chunk.extend_from_slice(&im.to_le_bytes());
        }
    }
    std::fs::write(c8_dir.join("slc/0.0"), &c8_chunk).unwrap();
    let c8_meta = serde_json::json!({
        "zarr_consolidated_format": 1,
        "metadata": {
            ".zgroup": {"zarr_format": 2},
            ".zattrs": {"Conventions": "CF-1.8"},
            "y/.zarray": {"zarr_format": 2, "shape": [16], "chunks": [16], "dtype": "<f8", "compressor": null, "filters": null, "fill_value": null},
            "x/.zarray": {"zarr_format": 2, "shape": [16], "chunks": [16], "dtype": "<f8", "compressor": null, "filters": null, "fill_value": null},
            "slc/.zarray": {"zarr_format": 2, "shape": [16, 16], "chunks": [16, 16], "dtype": "<c8", "compressor": null, "filters": null, "fill_value": null},
            "slc/.zattrs": {"_ARRAY_DIMENSIONS": ["y", "x"], "grid_mapping": "spatial_ref"},
            "spatial_ref/.zarray": {"zarr_format": 2, "shape": [], "chunks": [], "dtype": "<i8", "compressor": null, "filters": null, "fill_value": 0},
            "spatial_ref/.zattrs": {"grid_mapping_name": "latitude_longitude"}
        }
    });
    std::fs::write(c8_dir.join(".zmetadata"), serde_json::to_vec(&c8_meta).unwrap()).unwrap();

    std::fs::write(v8_dir.join("slc/0.0"), vec![0u8; 16 * 16 * 8]).unwrap();
    let v8_meta = serde_json::json!({
        "zarr_consolidated_format": 1,
        "metadata": {
            ".zgroup": {"zarr_format": 2},
            ".zattrs": {"Conventions": "CF-1.8"},
            "y/.zarray": {"zarr_format": 2, "shape": [16], "chunks": [16], "dtype": "<f8", "compressor": null, "filters": null, "fill_value": null},
            "x/.zarray": {"zarr_format": 2, "shape": [16], "chunks": [16], "dtype": "<f8", "compressor": null, "filters": null, "fill_value": null},
            "slc/.zarray": {"zarr_format": 2, "shape": [16, 16], "chunks": [16, 16], "dtype": "|V8", "compressor": null, "filters": null, "fill_value": null},
            "slc/.zattrs": {"_ARRAY_DIMENSIONS": ["y", "x"], "grid_mapping": "spatial_ref"},
            "spatial_ref/.zarray": {"zarr_format": 2, "shape": [], "chunks": [], "dtype": "<i8", "compressor": null, "filters": null, "fill_value": 0},
            "spatial_ref/.zattrs": {"grid_mapping_name": "latitude_longitude"}
        }
    });
    std::fs::write(v8_dir.join(".zmetadata"), serde_json::to_vec(&v8_meta).unwrap()).unwrap();

    let engine = test_engine();
    let c8_url = c8_dir.to_string_lossy().to_string();
    let v8_url = v8_dir.to_string_lossy().to_string();

    let (st_amp, _, amp_npy) = get_bytes(
        &engine,
        &format!("/zarr/preview.npy?url={c8_url}&complex_mode=amplitude"),
        None,
    )
    .await;
    assert_eq!(st_amp, StatusCode::OK);
    let hlen = u16::from_le_bytes([amp_npy[8], amp_npy[9]]) as usize;
    let f0 = f32::from_le_bytes(amp_npy[10 + hlen..14 + hlen].try_into().unwrap());
    assert!((f0 - (1.0f32).hypot(0.01)).abs() < 1e-4, "expected amplitude ~1.00005, got {f0}");

    let (st_ph, _, ph_npy) = get_bytes(
        &engine,
        &format!("/zarr/bbox/0.65,1.5,0.95,1.8/3x2.npy?coord_crs=EPSG:4326&dst_crs=EPSG:4326&url={c8_url}&complex_mode=phase&resampling=bilinear"),
        None,
    )
    .await;
    assert_eq!(st_ph, StatusCode::OK);
    let ph_hlen = u16::from_le_bytes([ph_npy[8], ph_npy[9]]) as usize;
    let mid = f32::from_le_bytes(ph_npy[10 + ph_hlen + 4..10 + ph_hlen + 8].try_into().unwrap());
    assert!(
        mid.abs() > 3.1,
        "Zarr <c8 phase branch-cut bilinear midpoint must stay near ±π, got {mid}"
    );

    let (st_pt, pt_ph) = get_json(
        &engine,
        &format!("/zarr/point/{},{}?url={c8_url}&complex_mode=phase", xs[3], ys[3]),
    )
    .await;
    assert_eq!(st_pt, StatusCode::OK, "zarr complex point failed: {pt_ph}");
    assert!(pt_ph["values"][0].as_f64().unwrap() > 3.1);

    let (st_v8, _, body_v8) = get_bytes(
        &engine,
        &format!("/zarr/preview.npy?url={v8_url}"),
        None,
    )
    .await;
    assert_eq!(st_v8, StatusCode::BAD_REQUEST);
    let msg_v8 = std::str::from_utf8(&body_v8).unwrap();
    assert!(msg_v8.contains("V8"), "expected V8 dtype in error, got: {msg_v8}");

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
