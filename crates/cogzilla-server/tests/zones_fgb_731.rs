//! Integration tests for cloud-native FlatGeobuf (`zones_url=`) streaming,
//! packed Hilbert R-tree HTTP Range pruning, `return_geometry=false`, `Accept: application/x-ndjson`,
//! AIMD permit retention on streaming responses, and GeoParquet `501` (#731).

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use bytes::Bytes;
use cogzilla_io::zones::{ColumnType, ZoneValue, test_fgb_builder::build_polygon_fgb};
use cogzilla_server::TileEngine;
use cogzilla_server::http::{handle_request, serve_listener_with_shutdown};
use http_body_util::{BodyExt, Full};
use hyper::header::CONTENT_LENGTH;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use hyper_util::server::conn::auto::Builder as ConnBuilder;
use serde_json::{Value, json};
use tokio::net::TcpListener;

fn fixture(name: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../benches/fixtures")
        .join(name)
        .to_string_lossy()
        .to_string()
}

struct RangeStats {
    requests: AtomicUsize,
    bytes_sent: AtomicU64,
    fail_after_nth_range: AtomicUsize,
    return_403: AtomicBool,
    slow_delay_ms: AtomicU64,
}

impl RangeStats {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            requests: AtomicUsize::new(0),
            bytes_sent: AtomicU64::new(0),
            fail_after_nth_range: AtomicUsize::new(0),
            return_403: AtomicBool::new(false),
            slow_delay_ms: AtomicU64::new(0),
        })
    }
}

async fn spawn_range_fgb_server(data: Vec<u8>) -> (String, Arc<RangeStats>) {
    let stats = RangeStats::new();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let data = Arc::new(data);
    let stats_c = Arc::clone(&stats);

    tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let data = Arc::clone(&data);
            let stats = Arc::clone(&stats_c);
            tokio::spawn(async move {
                let svc = service_fn(move |req: Request<hyper::body::Incoming>| {
                    let data = Arc::clone(&data);
                    let stats = Arc::clone(&stats);
                    async move {
                        if stats.return_403.load(Ordering::Relaxed) {
                            return Ok::<_, std::convert::Infallible>(
                                Response::builder()
                                    .status(StatusCode::FORBIDDEN)
                                    .body(Full::new(Bytes::from_static(b"forbidden")))
                                    .unwrap(),
                            );
                        }
                        let req_n = stats.requests.fetch_add(1, Ordering::Relaxed) + 1;
                        let fail_after = stats.fail_after_nth_range.load(Ordering::Relaxed);
                        if fail_after > 0 && req_n > fail_after {
                            return Ok(Response::builder()
                                .status(StatusCode::INTERNAL_SERVER_ERROR)
                                .body(Full::new(Bytes::from_static(b"injected range failure")))
                                .unwrap());
                        }
                        let delay = stats.slow_delay_ms.load(Ordering::Relaxed);
                        if delay > 0 && req_n > 2 {
                            tokio::time::sleep(std::time::Duration::from_millis(delay)).await;
                        }
                        let total = data.len();
                        if req.method() == Method::HEAD {
                            return Ok(Response::builder()
                                .status(StatusCode::OK)
                                .header(CONTENT_LENGTH, total.to_string())
                                .header("accept-ranges", "bytes")
                                .header("etag", "\"fgb-test-v1\"")
                                .body(Full::new(Bytes::new()))
                                .unwrap());
                        }
                        if let Some(rng) = req.headers().get("range").and_then(|v| v.to_str().ok())
                            && let Some(spec) = rng.strip_prefix("bytes=")
                            && let Some((s, e)) = spec.split_once('-')
                        {
                            let start = s.parse::<usize>().unwrap_or(0);
                            let end_inc = e
                                .parse::<usize>()
                                .ok()
                                .unwrap_or_else(|| total.saturating_sub(1))
                                .min(total.saturating_sub(1));
                            if start <= end_inc && start < total {
                                let slice = Bytes::copy_from_slice(&data[start..=end_inc]);
                                stats
                                    .bytes_sent
                                    .fetch_add(slice.len() as u64, Ordering::Relaxed);
                                return Ok(Response::builder()
                                    .status(StatusCode::PARTIAL_CONTENT)
                                    .header(
                                        "content-range",
                                        format!("bytes {start}-{end_inc}/{total}"),
                                    )
                                    .header(CONTENT_LENGTH, slice.len().to_string())
                                    .header("etag", "\"fgb-test-v1\"")
                                    .body(Full::new(slice))
                                    .unwrap());
                            }
                        }
                        let all = Bytes::copy_from_slice(&data);
                        stats
                            .bytes_sent
                            .fetch_add(all.len() as u64, Ordering::Relaxed);
                        Ok(Response::builder()
                            .status(StatusCode::OK)
                            .header(CONTENT_LENGTH, all.len().to_string())
                            .header("etag", "\"fgb-test-v1\"")
                            .body(Full::new(all))
                            .unwrap())
                    }
                });
                let _ = ConnBuilder::new(hyper_util::rt::TokioExecutor::new())
                    .serve_connection(TokioIo::new(stream), svc)
                    .await;
            });
        }
    });

    (format!("http://{addr}"), stats)
}

async fn get_json(engine: &Arc<TileEngine>, uri: &str) -> (StatusCode, Value) {
    let req = Request::builder()
        .method("GET")
        .uri(uri)
        .body(Full::new(Bytes::new()))
        .unwrap();
    let resp = handle_request(Arc::clone(engine), req).await.unwrap();
    let st = resp.status();
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    (st, serde_json::from_slice(&body).unwrap_or(Value::Null))
}

#[tokio::test]
async fn fgb_rtree_prunes_10k_zones_matches_post_stats_and_streams_ndjson() {
    let b4 = fixture("landsat_c2_B4.tif");
    if !Path::new(&b4).exists() {
        eprintln!("skipping: landsat_c2_B4.tif missing");
        return;
    }

    let engine = Arc::new(TileEngine::new(64 * 1024 * 1024));
    let (bst, bjson) = get_json(&engine, &format!("/cog/bounds?url={b4}")).await;
    assert_eq!(bst, StatusCode::OK);
    let b = bjson["bounds"].as_array().unwrap();
    let (lon0, lat0, lon1, lat1) = (
        b[0].as_f64().unwrap(),
        b[1].as_f64().unwrap(),
        b[2].as_f64().unwrap(),
        b[3].as_f64().unwrap(),
    );
    let cx = 0.5 * (lon0 + lon1);
    let cy = 0.5 * (lat0 + lat1);
    let span_x = (lon1 - lon0) * 0.25;
    let span_y = (lat1 - lat0) * 0.25;

    // Build 10,000-feature R-tree indexed FlatGeobuf:
    // - 9,950 features outside raster in Africa/Eurasia [10..60, -20..30]
    // - 50 features directly over the Landsat raster center!
    let mut fgb_feats = Vec::with_capacity(10_000);
    let mut matching_geojson = Vec::with_capacity(50);
    for i in 0..9_950usize {
        let fx = 10.0 + ((i % 100) as f64) * 0.4;
        let fy = -20.0 + ((i / 100) as f64) * 0.4;
        let bbox = [fx, fy, fx + 0.2, fy + 0.2];
        let ring = vec![
            [bbox[0], bbox[1]],
            [bbox[2], bbox[1]],
            [bbox[2], bbox[3]],
            [bbox[0], bbox[3]],
            [bbox[0], bbox[1]],
        ];
        let mut props = BTreeMap::new();
        props.insert("parcel_id".into(), ZoneValue::String(format!("OUT-{i:05}")));
        props.insert("block_id".into(), ZoneValue::Int(i as i64));
        fgb_feats.push((bbox, vec![ring], props));
    }
    for j in 0..50usize {
        let gx = cx - span_x + ((j % 10) as f64) * (2.0 * span_x / 10.0);
        let gy = cy - span_y + ((j / 10) as f64) * (2.0 * span_y / 5.0);
        let dx = 2.0 * span_x / 12.0;
        let dy = 2.0 * span_y / 7.0;
        let bbox = [gx, gy, gx + dx, gy + dy];
        let ring = vec![
            [bbox[0], bbox[1]],
            [bbox[2], bbox[1]],
            [bbox[2], bbox[3]],
            [bbox[0], bbox[3]],
            [bbox[0], bbox[1]],
        ];
        let pid = format!("IN-{j:03}");
        let mut props = BTreeMap::new();
        props.insert("parcel_id".into(), ZoneValue::String(pid.clone()));
        props.insert("block_id".into(), ZoneValue::Int(10_000 + j as i64));
        fgb_feats.push((bbox, vec![ring.clone()], props));
        matching_geojson.push(json!({
            "type": "Feature",
            "id": pid,
            "geometry": { "type": "Polygon", "coordinates": [ring] },
            "properties": { "parcel_id": pid, "block_id": 10_000 + j as i64 }
        }));
    }

    let fgb_bytes = build_polygon_fgb(
        &fgb_feats,
        &[
            ("parcel_id", ColumnType::String),
            ("block_id", ColumnType::Int),
        ],
        Some(4326),
        None,
        16,
    );
    let fgb_total = fgb_bytes.len() as u64;
    let (base_url, rstats) = spawn_range_fgb_server(fgb_bytes).await;
    let zones_url = format!("{base_url}/parcels_10k.fgb");

    // 1. GET /cog/statistics?zones_url=...&id_field=parcel_id
    let (st, fgb_fc) = get_json(
        &engine,
        &format!("/cog/statistics?url={b4}&zones_url={zones_url}&id_field=parcel_id"),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "zones_url failed: {fgb_fc}");
    let bytes_fetched = rstats.bytes_sent.load(Ordering::Relaxed);
    eprintln!(
        "#731 R-tree 10k-feature pruning: fetched {} / {} bytes ({:.1}%)",
        bytes_fetched,
        fgb_total,
        100.0 * (bytes_fetched as f64) / (fgb_total as f64)
    );
    assert!(
        bytes_fetched < fgb_total / 5,
        "expected R-tree range pruning (< 20% bytes read), got {bytes_fetched} / {fgb_total}"
    );
    let got_feats = fgb_fc["features"].as_array().unwrap();
    assert_eq!(got_feats.len(), 50);

    // Verify exact parity against inline POST /cog/statistics FeatureCollection!
    let post_fc = json!({ "type": "FeatureCollection", "features": matching_geojson });
    let post_req = Request::builder()
        .method("POST")
        .uri(format!("/cog/statistics?url={b4}"))
        .header("content-type", "application/json")
        .body(Full::new(Bytes::from(post_fc.to_string())))
        .unwrap();
    let post_resp = handle_request(Arc::clone(&engine), post_req).await.unwrap();
    assert_eq!(post_resp.status(), StatusCode::OK);
    let post_json: Value =
        serde_json::from_slice(&post_resp.into_body().collect().await.unwrap().to_bytes())
            .unwrap();
    let post_feats = post_json["features"].as_array().unwrap();

    for (gf, pf) in got_feats.iter().zip(post_feats.iter()) {
        assert_eq!(gf["id"], pf["id"]);
        assert!(gf["geometry"].is_object());
        let gs = &gf["properties"]["statistics"]["b1"];
        let ps = &pf["properties"]["statistics"]["b1"];
        assert!(
            (gs["count"].as_f64().unwrap() - ps["count"].as_f64().unwrap()).abs() < 1e-6,
            "count mismatch: {gs} vs {ps}"
        );
        assert!(
            (gs["mean"].as_f64().unwrap() - ps["mean"].as_f64().unwrap()).abs() < 1e-6,
            "mean mismatch: {gs} vs {ps}"
        );
    }

    // 2. return_geometry=false emits null geometries cleanly on GeoJSON FeatureCollection
    let (st_nogeom, fc_nogeom) = get_json(
        &engine,
        &format!("/cog/statistics?url={b4}&zones_url={zones_url}&id_field=parcel_id&return_geometry=false"),
    )
    .await;
    assert_eq!(st_nogeom, StatusCode::OK);
    assert_eq!(fc_nogeom["features"].as_array().unwrap().len(), 50);
    assert!(fc_nogeom["features"][0]["geometry"].is_null());
    assert!(fc_nogeom["features"][0]["properties"]["statistics"]["b1"]["mean"].is_number());

    // Also on normal POST /cog/statistics?return_geometry=false
    let post_ng_req = Request::builder()
        .method("POST")
        .uri(format!("/cog/statistics?url={b4}&return_geometry=false"))
        .header("content-type", "application/json")
        .body(Full::new(Bytes::from(post_fc.to_string())))
        .unwrap();
    let post_ng = handle_request(Arc::clone(&engine), post_ng_req).await.unwrap();
    assert_eq!(post_ng.status(), StatusCode::OK);
    let post_ng_val: Value =
        serde_json::from_slice(&post_ng.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert!(post_ng_val["features"][0]["geometry"].is_null());

    // 3. Real TCP chunked HTTP/1.1 streaming Accept: application/x-ndjson + AIMD permit retention!
    let tcp_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let srv_addr = tcp_listener.local_addr().unwrap();
    let (tx_shut, rx_shut) = tokio::sync::oneshot::channel::<()>();
    let srv_engine = Arc::clone(&engine);
    tokio::spawn(async move {
        let _ = serve_listener_with_shutdown(srv_engine, tcp_listener, async {
            let _ = rx_shut.await;
        })
        .await;
    });

    // Inject small 25ms delay on leaf reads during TCP streaming to verify incremental chunked
    // delivery & AIMD in_flight permit tracking!
    rstats.requests.store(0, Ordering::Relaxed);
    rstats.slow_delay_ms.store(25, Ordering::Relaxed);
    let client = reqwest::Client::new();
    let mut nd_resp = client
        .get(format!(
            "http://{srv_addr}/cog/statistics?url={b4}&zones_url={zones_url}&id_field=parcel_id&return_geometry=false"
        ))
        .header("accept", "application/x-ndjson")
        .send()
        .await
        .unwrap();
    assert_eq!(nd_resp.status(), reqwest::StatusCode::OK);
    assert_eq!(
        nd_resp
            .headers()
            .get("content-type")
            .unwrap()
            .to_str()
            .unwrap(),
        "application/x-ndjson"
    );
    let mut body_acc = Vec::new();
    while let Some(chunk) = nd_resp.chunk().await.unwrap() {
        body_acc.extend_from_slice(&chunk);
    }
    rstats.slow_delay_ms.store(0, Ordering::Relaxed);
    // Allow AIMD drop on hyper task to settle cleanly
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    assert_eq!(engine.aimd.snapshot().in_flight, 0);

    let nd_text = String::from_utf8(body_acc).unwrap();
    let nd_lines: Vec<Value> = nd_text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(nd_lines.len(), 50);
    assert!(nd_lines[0].get("geometry").is_none());
    assert_eq!(nd_lines[0]["id"], "IN-000");
    assert_eq!(nd_lines[0]["properties"]["parcel_id"], "IN-000");
    assert!(nd_lines[0]["statistics"]["b1"]["mean"].is_number());
    let _ = tx_shut.send(());

    // 4. Cross-route parity: POST /cog/statistics?zones_url= (empty body), STAC, MosaicJSON, Zarr
    let post_z_req = Request::builder()
        .method("POST")
        .uri(format!("/cog/statistics?url={b4}&zones_url={zones_url}&id_field=parcel_id&return_geometry=false"))
        .body(Full::new(Bytes::new()))
        .unwrap();
    let post_z_resp = handle_request(Arc::clone(&engine), post_z_req).await.unwrap();
    assert_eq!(post_z_resp.status(), StatusCode::OK);

    let stac_item = fixture("landsat_c2_stac.json");
    if Path::new(&stac_item).exists() {
        let (sst, sjson) = get_json(
            &engine,
            &format!("/stac/statistics?url={stac_item}&assets=red&zones_url={zones_url}&id_field=parcel_id&return_geometry=false"),
        )
        .await;
        assert_eq!(sst, StatusCode::OK, "STAC zones_url failed: {sjson}");
        assert_eq!(sjson["features"].as_array().unwrap().len(), 50);
    }

    let mj_path = std::env::temp_dir().join(format!("mj_zones_731_{}.json", std::process::id()));
    let qz = 8u8;
    let n_tiles = (1u32 << qz) as f64;
    let x_at = |lon: f64| ((lon + 180.0) / 360.0 * n_tiles).floor().clamp(0.0, n_tiles - 1.0) as u32;
    let y_at = |lat: f64| {
        let sin = lat.to_radians().sin().clamp(-0.9999, 0.9999);
        let y = 0.5 - ((1.0 + sin) / (1.0 - sin)).ln() / (4.0 * std::f64::consts::PI);
        (y * n_tiles).floor().clamp(0.0, n_tiles - 1.0) as u32
    };
    let mut mj_tiles = serde_json::Map::new();
    for tx in x_at(lon0)..=x_at(lon1) {
        for ty in y_at(lat1)..=y_at(lat0) {
            mj_tiles.insert(cogzilla_server::tile_to_quadkey(qz, tx, ty), json!([b4]));
        }
    }
    let mj_doc = json!({
        "mosaicjson": "0.0.3",
        "minzoom": 8,
        "maxzoom": 14,
        "quadkey_zoom": 8,
        "bounds": [lon0, lat0, lon1, lat1],
        "tiles": mj_tiles
    });
    std::fs::write(&mj_path, mj_doc.to_string()).unwrap();
    let (mst, mjson) = get_json(
        &engine,
        &format!("/mosaicjson/statistics?url={}&zones_url={zones_url}&id_field=parcel_id&return_geometry=false", mj_path.display()),
    )
    .await;
    let _ = std::fs::remove_file(&mj_path);
    assert_eq!(mst, StatusCode::OK, "MosaicJSON zones_url failed: {mjson}");
    assert!(!mjson["features"].as_array().unwrap().is_empty());

    // 5. Semantic error contract checks:
    // 5a. Body + zones_url= both sent -> 400
    let both_req = Request::builder()
        .method("POST")
        .uri(format!("/cog/statistics?url={b4}&zones_url={zones_url}"))
        .header("content-type", "application/json")
        .body(Full::new(Bytes::from("{}")))
        .unwrap();
    assert_eq!(
        handle_request(Arc::clone(&engine), both_req).await.unwrap().status(),
        StatusCode::BAD_REQUEST
    );

    // 5b. Missing id_field in schema -> 400
    let (id_st, id_err) = get_json(
        &engine,
        &format!("/cog/statistics?url={b4}&zones_url={zones_url}&id_field=nonexistent_col"),
    )
    .await;
    assert_eq!(id_st, StatusCode::BAD_REQUEST, "{id_err}");

    // 5c. Native GeoArrow-encoded .parquet -> 501 Not Implemented (WKB GeoParquet is tested in zones_geoparquet_784.rs)
    let (ga_bytes, _) = cogzilla_io::zones_parquet::test_parquet_builder::build_geoparquet(
        &[vec![cogzilla_io::zones_parquet::test_parquet_builder::RowSpec {
            wkb: vec![],
            bbox: None,
            props: BTreeMap::new(),
        }]],
        &[],
        &cogzilla_io::zones_parquet::test_parquet_builder::GeoParquetBuildConfig {
            geom_col: "geometry",
            geo_json: Some(
                r#"{"version":"1.1.0","primary_column":"geometry","columns":{"geometry":{"encoding":"geoarrow.polygon","geometry_types":["Polygon"]}}}"#
                    .to_string(),
            ),
            include_bbox_cols: false,
            codec: cogzilla_parquet::CompressionCodec::Uncompressed,
            use_dict_v2_for_geom: false,
            pad_between_row_groups: 0,
        },
    );
    let ga_tmp = std::env::temp_dir().join(format!("geoarrow_731_{}.parquet", std::process::id()));
    std::fs::write(&ga_tmp, &ga_bytes).unwrap();
    let (pq_st, pq_err) = get_json(
        &engine,
        &format!("/cog/statistics?url={b4}&zones_url={}", ga_tmp.display()),
    )
    .await;
    let _ = std::fs::remove_file(&ga_tmp);
    assert_eq!(pq_st, StatusCode::NOT_IMPLEMENTED, "{pq_err}");

    // 5d. Upstream 403 -> 403 Forbidden
    rstats.return_403.store(true, Ordering::Relaxed);
    let (f_st, _) = get_json(
        &engine,
        &format!("/cog/statistics?url={b4}&zones_url={base_url}/denied.fgb"),
    )
    .await;
    assert_eq!(f_st, StatusCode::FORBIDDEN);
    rstats.return_403.store(false, Ordering::Relaxed);
}

#[tokio::test]
async fn fgb_projected_crs_zarr_and_max_features_cap() {
    let zarr_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../benches/fixtures/zarr/v2_consolidated.zarr");
    if zarr_dir.is_dir() {
        let zurl = zarr_dir.to_string_lossy().to_string();
        let engine = Arc::new(TileEngine::new(64 * 1024 * 1024));
        let (bst, bjson) = get_json(&engine, &format!("/zarr/bounds?url={zurl}")).await;
        assert_eq!(bst, StatusCode::OK, "{bjson}");
        let b = bjson["bounds"].as_array().unwrap();
        let (x0, y0, x1, y1) = (
            b[0].as_f64().unwrap(),
            b[1].as_f64().unwrap(),
            b[2].as_f64().unwrap(),
            b[3].as_f64().unwrap(),
        );
        let cx = 0.5 * (x0 + x1);
        let cy = 0.5 * (y0 + y1);
        let dx = (x1 - x0) * 0.2;
        let dy = (y1 - y0) * 0.2;
        let bbox = [cx - dx, cy - dy, cx + dx, cy + dy];
        let ring = vec![
            [bbox[0], bbox[1]],
            [bbox[2], bbox[1]],
            [bbox[2], bbox[3]],
            [bbox[0], bbox[3]],
            [bbox[0], bbox[1]],
        ];
        let mut props = BTreeMap::new();
        props.insert("zone_id".into(), ZoneValue::String("Z-01".into()));
        let fgb_bytes = build_polygon_fgb(
            &[(bbox, vec![ring], props)],
            &[("zone_id", ColumnType::String)],
            Some(4326),
            None,
            16,
        );
        let z_tmp = std::env::temp_dir().join(format!("zarr_zones_731_{}.fgb", std::process::id()));
        std::fs::write(&z_tmp, &fgb_bytes).unwrap();
        let (st, zfc) = get_json(
            &engine,
            &format!("/zarr/statistics?url={zurl}&zones_url={}&id_field=zone_id&return_geometry=false", z_tmp.display()),
        )
        .await;
        let _ = std::fs::remove_file(&z_tmp);
        assert_eq!(st, StatusCode::OK, "Zarr zones_url failed: {zfc}");
        assert_eq!(zfc["features"].as_array().unwrap().len(), 1);
        assert_eq!(zfc["features"][0]["id"], "Z-01");
        assert!(zfc["features"][0]["properties"]["statistics"]["b1"]["mean"].is_number());
    }

    // Projected UTM 10N EPSG:32610 FlatGeobuf auto-detected from header CRS without ?coord_crs=!
    let utm_tif = fixture("utm10n_2k_lzw_p3.tif");
    if Path::new(&utm_tif).exists() {
        let engine = Arc::new(TileEngine::new(64 * 1024 * 1024));
        let (ist, info) = get_json(&engine, &format!("/cog/bounds?url={utm_tif}")).await;
        assert_eq!(ist, StatusCode::OK);
        let wgs_b = info["bounds"].as_array().unwrap();
        let lon = 0.5 * (wgs_b[0].as_f64().unwrap() + wgs_b[2].as_f64().unwrap());
        let lat = 0.5 * (wgs_b[1].as_f64().unwrap() + wgs_b[3].as_f64().unwrap());
        let crs32610 = cogzilla_proj::CrsModel::from_epsg(32610).unwrap();
        let (ux, uy) = crs32610.from_lonlat_deg(lon, lat);
        let utm_bbox = [ux - 500.0, uy - 500.0, ux + 500.0, uy + 500.0];
        let utm_ring = vec![
            [utm_bbox[0], utm_bbox[1]],
            [utm_bbox[2], utm_bbox[1]],
            [utm_bbox[2], utm_bbox[3]],
            [utm_bbox[0], utm_bbox[3]],
            [utm_bbox[0], utm_bbox[1]],
        ];
        let mut props = BTreeMap::new();
        props.insert("utm_id".into(), ZoneValue::Int(42));
        let utm_fgb = build_polygon_fgb(
            &[(utm_bbox, vec![utm_ring], props)],
            &[("utm_id", ColumnType::Int)],
            Some(32610),
            None,
            16,
        );
        let utm_tmp = std::env::temp_dir().join(format!("utm_zones_731_{}.fgb", std::process::id()));
        std::fs::write(&utm_tmp, &utm_fgb).unwrap();
        let (ust, ufc) = get_json(
            &engine,
            &format!("/cog/statistics?url={utm_tif}&zones_url={}&id_field=utm_id", utm_tmp.display()),
        )
        .await;
        let _ = std::fs::remove_file(&utm_tmp);
        assert_eq!(ust, StatusCode::OK, "UTM zones_url failed: {ufc}");
        assert_eq!(ufc["features"][0]["id"], 42, "UTM response was: {ufc} (wgs_b={wgs_b:?})");
        assert!(ufc["features"][0]["properties"]["statistics"]["b1"]["count"].as_f64().unwrap() > 0.0);
    }

    // Matching features > default COGZILLA_MAX_STATISTICS_FEATURES (10,000) -> 400 Bad Request
    let b4 = fixture("landsat_c2_B4.tif");
    if Path::new(&b4).exists() {
        let engine = Arc::new(TileEngine::new(64 * 1024 * 1024));
        let (_st, bjson) = get_json(&engine, &format!("/cog/bounds?url={b4}")).await;
        let b = bjson["bounds"].as_array().unwrap();
        let cx = 0.5 * (b[0].as_f64().unwrap() + b[2].as_f64().unwrap());
        let cy = 0.5 * (b[1].as_f64().unwrap() + b[3].as_f64().unwrap());
        let tiny_box = [cx - 0.001, cy - 0.001, cx + 0.001, cy + 0.001];
        let ring = vec![
            [tiny_box[0], tiny_box[1]],
            [tiny_box[2], tiny_box[1]],
            [tiny_box[2], tiny_box[3]],
            [tiny_box[0], tiny_box[3]],
            [tiny_box[0], tiny_box[1]],
        ];
        let mut too_many = Vec::with_capacity(10_005);
        for _ in 0..10_005 {
            too_many.push((tiny_box, vec![ring.clone()], BTreeMap::new()));
        }
        let big_fgb = build_polygon_fgb(&too_many, &[], Some(4326), None, 16);
        let big_tmp = std::env::temp_dir().join(format!("too_many_731_{}.fgb", std::process::id()));
        std::fs::write(&big_tmp, &big_fgb).unwrap();
        let (st, err) = get_json(
            &engine,
            &format!("/cog/statistics?url={b4}&zones_url={}", big_tmp.display()),
        )
        .await;
        let _ = std::fs::remove_file(&big_tmp);
        assert_eq!(st, StatusCode::BAD_REQUEST, "{err}");

        // 6. Mid-stream upstream Range failure during batch 2 (>64 KiB file so batch 2 hits HTTP!)
        // aborts chunked NDJSON cleanly & frees AIMD permit.
        let mut multi_batch = Vec::with_capacity(400);
        let pad = "P".repeat(400);
        for k in 0..400usize {
            let pid = format!("M-{k:03}-{pad}");
            let mut props = BTreeMap::new();
            props.insert("parcel_id".into(), ZoneValue::String(pid));
            multi_batch.push((tiny_box, vec![ring.clone()], props));
        }
        let mb_fgb = build_polygon_fgb(
            &multi_batch,
            &[("parcel_id", ColumnType::String)],
            Some(4326),
            None,
            16,
        );
        let (mb_base, mb_stats) = spawn_range_fgb_server(mb_fgb).await;
        // req 1: initial 64 KiB prefix (header + R-tree), req 2: feature batch 1 -> returns 200 OK;
        // req 3+: feature batch 2 -> fails HTTP 500 mid-stream!
        mb_stats.fail_after_nth_range.store(2, Ordering::Relaxed);
        let req = Request::builder()
            .method("GET")
            .uri(format!(
                "/cog/statistics?url={b4}&zones_url={mb_base}/mb.fgb&id_field=parcel_id&return_geometry=false"
            ))
            .header("accept", "application/x-ndjson")
            .body(Full::new(Bytes::new()))
            .unwrap();
        let resp = handle_request(Arc::clone(&engine), req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "batch 1 should succeed before batch 2 fails");
        let collected = resp.into_body().collect().await;
        assert!(collected.is_err(), "expected mid-stream HTTP error to abort stream cleanly");
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        assert_eq!(engine.aimd.snapshot().in_flight, 0);
    }
}
