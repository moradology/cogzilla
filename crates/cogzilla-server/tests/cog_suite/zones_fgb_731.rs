//! Integration tests for cloud-native FlatGeobuf (`zones_url=`) streaming,
//! packed Hilbert R-tree HTTP Range pruning, `return_geometry=false`, `Accept: application/x-ndjson`,
//! AIMD permit retention on streaming responses, and GeoParquet `501` (#731).

use crate::common;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use bytes::Bytes;
use cogzilla_catalog::zones::{ColumnType, ZoneValue, test_fgb_builder::build_polygon_fgb};
use cogzilla_server::http::{handle_request, serve_listener_with_shutdown};
use common::{
    GeoTiffBuilder, Grid4326, TempDir, get_json, get_ok_json, post_json, send, spawn_range_server,
    test_engine, write_stac_item_json, write_tiled_f32_cog, write_zarr_v3_f32_4326,
};
use http_body_util::{BodyExt, Full};
use hyper::{Request, StatusCode};
use serde_json::{Value, json};
use tokio::net::TcpListener;

fn rect_ring(b: [f64; 4]) -> Vec<[f64; 2]> {
    vec![
        [b[0], b[1]],
        [b[2], b[1]],
        [b[2], b[3]],
        [b[0], b[3]],
        [b[0], b[1]],
    ]
}

#[tokio::test]
async fn fgb_rtree_prunes_10k_zones_matches_post_stats_and_streams_ndjson() {
    let tmp = TempDir::new("731_fgb");
    let b4_path = tmp.join("synth_b4.tif");
    write_tiled_f32_cog(
        &b4_path,
        Grid4326 {
            width: 128,
            height: 128,
            origin_lon: -122.8,
            origin_lat: 37.9,
            px_w: 0.4 / 128.0,
            px_h: 0.4 / 128.0,
        },
        (32, 32),
        |x, y| 7000.0 + (x as f32) * 30.0 + (y as f32) * 20.0,
        None,
    );
    let b4 = b4_path.to_string_lossy().to_string();

    let engine = test_engine();
    let bjson = get_ok_json(&engine, &format!("/cog/bounds?url={b4}")).await;
    let b = bjson["bounds"].as_array().unwrap();
    let (lon0, lat0, lon1, lat1) = (
        b[0].as_f64().unwrap(),
        b[1].as_f64().unwrap(),
        b[2].as_f64().unwrap(),
        b[3].as_f64().unwrap(),
    );
    let (cx, cy, span_x, span_y) = (
        0.5 * (lon0 + lon1),
        0.5 * (lat0 + lat1),
        (lon1 - lon0) * 0.25,
        (lat1 - lat0) * 0.25,
    );

    // Build 10,000-feature R-tree indexed FlatGeobuf: 9,950 outside + 50 directly over Landsat center
    let mut fgb_feats = Vec::with_capacity(10_000);
    let mut matching_geojson = Vec::with_capacity(50);
    for i in 0..9_950usize {
        let (fx, fy) = (
            10.0 + ((i % 100) as f64) * 0.4,
            -20.0 + ((i / 100) as f64) * 0.4,
        );
        let bbox = [fx, fy, fx + 0.2, fy + 0.2];
        let props = BTreeMap::from([
            ("parcel_id".into(), ZoneValue::String(format!("OUT-{i:05}"))),
            ("block_id".into(), ZoneValue::Int(i as i64)),
        ]);
        fgb_feats.push((bbox, vec![rect_ring(bbox)], props));
    }
    for j in 0..50usize {
        let gx = cx - span_x + ((j % 10) as f64) * (2.0 * span_x / 10.0);
        let gy = cy - span_y + ((j / 10) as f64) * (2.0 * span_y / 5.0);
        let bbox = [gx, gy, gx + 2.0 * span_x / 12.0, gy + 2.0 * span_y / 7.0];
        let ring = rect_ring(bbox);
        let pid = format!("IN-{j:03}");
        let props = BTreeMap::from([
            ("parcel_id".into(), ZoneValue::String(pid.clone())),
            ("block_id".into(), ZoneValue::Int(10_000 + j as i64)),
        ]);
        fgb_feats.push((bbox, vec![ring.clone()], props));
        matching_geojson.push(json!({
            "type": "Feature", "id": pid,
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
    let (base_url, rstats) = spawn_range_server(fgb_bytes, "\"fgb-test-v1\"").await;
    let zones_url = format!("{base_url}/parcels_10k.fgb");

    // 1. GET /cog/statistics?zones_url=...&id_field=parcel_id
    let fgb_fc = get_ok_json(
        &engine,
        &format!("/cog/statistics?url={b4}&zones_url={zones_url}&id_field=parcel_id"),
    )
    .await;
    let bytes_fetched = rstats.bytes_sent.load(Ordering::Relaxed);
    assert!(
        bytes_fetched < fgb_total / 5,
        "expected R-tree range pruning (< 20% bytes read), got {bytes_fetched} / {fgb_total}"
    );
    let got_feats = fgb_fc["features"].as_array().unwrap();
    assert_eq!(got_feats.len(), 50);

    // Verify exact parity against inline POST /cog/statistics FeatureCollection!
    let post_fc = json!({ "type": "FeatureCollection", "features": matching_geojson });
    let (pst, post_val) = post_json(&engine, &format!("/cog/statistics?url={b4}"), &post_fc).await;
    assert_eq!(pst, StatusCode::OK);
    for (gf, pf) in got_feats
        .iter()
        .zip(post_val["features"].as_array().unwrap().iter())
    {
        assert_eq!(gf["id"], pf["id"]);
        assert!(gf["geometry"].is_object());
        let (gs, ps) = (
            &gf["properties"]["statistics"]["b1"],
            &pf["properties"]["statistics"]["b1"],
        );
        assert!((gs["count"].as_f64().unwrap() - ps["count"].as_f64().unwrap()).abs() < 1e-6);
        assert!((gs["mean"].as_f64().unwrap() - ps["mean"].as_f64().unwrap()).abs() < 1e-6);
    }

    // 2. return_geometry=false emits null geometries cleanly on GeoJSON FeatureCollection & POST
    let fc_nogeom = get_ok_json(&engine, &format!("/cog/statistics?url={b4}&zones_url={zones_url}&id_field=parcel_id&return_geometry=false")).await;
    assert_eq!(fc_nogeom["features"].as_array().unwrap().len(), 50);
    assert!(fc_nogeom["features"][0]["geometry"].is_null());
    assert!(fc_nogeom["features"][0]["properties"]["statistics"]["b1"]["mean"].is_number());

    let (st_ng, post_ng_val) = post_json(
        &engine,
        &format!("/cog/statistics?url={b4}&return_geometry=false"),
        &post_fc,
    )
    .await;
    assert_eq!(st_ng, StatusCode::OK);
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

    rstats.requests.store(0, Ordering::Relaxed);
    rstats.slow_delay_ms.store(25, Ordering::Relaxed);
    let mut nd_resp = reqwest::Client::new()
        .get(format!("http://{srv_addr}/cog/statistics?url={b4}&zones_url={zones_url}&id_field=parcel_id&return_geometry=false"))
        .header("accept", "application/x-ndjson")
        .send().await.unwrap();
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
    assert_eq!(
        (&nd_lines[0]["id"], &nd_lines[0]["properties"]["parcel_id"]),
        (&json!("IN-000"), &json!("IN-000"))
    );
    assert!(nd_lines[0]["statistics"]["b1"]["mean"].is_number());
    let _ = tx_shut.send(());

    // 4. Cross-route parity: POST /cog/statistics?zones_url= (empty body), STAC, MosaicJSON
    assert_eq!(send(&engine, "POST", &format!("/cog/statistics?url={b4}&zones_url={zones_url}&id_field=parcel_id&return_geometry=false"), &[], None).await.status, StatusCode::OK);

    let stac_path = tmp.join("synth_stac.json");
    write_stac_item_json(
        &stac_path,
        "synth-731",
        [lon0, lat0, lon1, lat1],
        &[("red", &b4_path)],
    );
    let stac_item = stac_path.to_string_lossy().to_string();
    let sjson = get_ok_json(&engine, &format!("/stac/statistics?url={stac_item}&assets=red&zones_url={zones_url}&id_field=parcel_id&return_geometry=false")).await;
    assert_eq!(sjson["features"].as_array().unwrap().len(), 50);

    let mj_path = tmp.join("mj_zones.json");
    let n_tiles = 256.0f64;
    let x_at = |lon: f64| {
        ((lon + 180.0) / 360.0 * n_tiles)
            .floor()
            .clamp(0.0, n_tiles - 1.0) as u32
    };
    let y_at = |lat: f64| {
        let sin = lat.to_radians().sin().clamp(-0.9999, 0.9999);
        ((0.5 - ((1.0 + sin) / (1.0 - sin)).ln() / (4.0 * std::f64::consts::PI)) * n_tiles)
            .floor()
            .clamp(0.0, n_tiles - 1.0) as u32
    };
    let mut mj_tiles = serde_json::Map::new();
    for tx in x_at(lon0)..=x_at(lon1) {
        for ty in y_at(lat1)..=y_at(lat0) {
            mj_tiles.insert(cogzilla_server::tile_to_quadkey(8, tx, ty), json!([b4]));
        }
    }
    std::fs::write(
        &mj_path,
        json!({
            "mosaicjson": "0.0.3", "minzoom": 8, "maxzoom": 14, "quadkey_zoom": 8,
            "bounds": [lon0, lat0, lon1, lat1], "tiles": mj_tiles
        })
        .to_string(),
    )
    .unwrap();
    let mjson = get_ok_json(&engine, &format!("/mosaicjson/statistics?url={}&zones_url={zones_url}&id_field=parcel_id&return_geometry=false", mj_path.display())).await;
    assert!(!mjson["features"].as_array().unwrap().is_empty());

    // 5. Semantic error contract checks:
    assert_eq!(
        post_json(
            &engine,
            &format!("/cog/statistics?url={b4}&zones_url={zones_url}"),
            &json!({})
        )
        .await
        .0,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        get_json(
            &engine,
            &format!("/cog/statistics?url={b4}&zones_url={zones_url}&id_field=nonexistent_col")
        )
        .await
        .0,
        StatusCode::BAD_REQUEST
    );

    // 5c. Native GeoArrow-encoded .parquet -> 501 Not Implemented
    let (ga_bytes, _) = cogzilla_catalog::zones_parquet::test_parquet_builder::build_geoparquet(
        &[vec![cogzilla_catalog::zones_parquet::test_parquet_builder::RowSpec { wkb: vec![], bbox: None, props: BTreeMap::new() }]],
        &[],
        &cogzilla_catalog::zones_parquet::test_parquet_builder::GeoParquetBuildConfig {
            geom_col: "geometry",
            geo_json: Some(r#"{"version":"1.1.0","primary_column":"geometry","columns":{"geometry":{"encoding":"geoarrow.polygon","geometry_types":["Polygon"]}}}"#.to_string()),
            include_bbox_cols: false, codec: parqour::CompressionCodec::Uncompressed,
            use_dict_v2_for_geom: false, pad_between_row_groups: 0,
        },
    );
    let ga_tmp = tmp.join("geoarrow.parquet");
    std::fs::write(&ga_tmp, &ga_bytes).unwrap();
    assert_eq!(
        get_json(
            &engine,
            &format!("/cog/statistics?url={b4}&zones_url={}", ga_tmp.display())
        )
        .await
        .0,
        StatusCode::NOT_IMPLEMENTED
    );

    // 5d. Upstream 403 -> 403 Forbidden
    rstats.return_403.store(true, Ordering::Relaxed);
    assert_eq!(
        get_json(
            &engine,
            &format!("/cog/statistics?url={b4}&zones_url={base_url}/denied.fgb")
        )
        .await
        .0,
        StatusCode::FORBIDDEN
    );
    rstats.return_403.store(false, Ordering::Relaxed);
}

#[tokio::test]
async fn fgb_projected_crs_zarr_and_max_features_cap() {
    let tmp = TempDir::new("731_proj_cap");
    let engine = test_engine();

    let zarr_dir = tmp.join("synth_zarr");
    write_zarr_v3_f32_4326(
        &zarr_dir,
        "temp",
        Grid4326 {
            width: 64,
            height: 64,
            origin_lon: -122.5,
            origin_lat: 38.0,
            px_w: 0.01,
            px_h: 0.01,
        },
        (32, 32),
        |x, y| 200.0 + (x + y) as f32,
    );
    let zurl = zarr_dir.to_string_lossy().to_string();
    let bjson = get_ok_json(&engine, &format!("/zarr/bounds?url={zurl}")).await;
    let b = bjson["bounds"].as_array().unwrap();
    let (x0, y0, x1, y1) = (
        b[0].as_f64().unwrap(),
        b[1].as_f64().unwrap(),
        b[2].as_f64().unwrap(),
        b[3].as_f64().unwrap(),
    );
    let (cx, cy, dx, dy) = (
        0.5 * (x0 + x1),
        0.5 * (y0 + y1),
        (x1 - x0) * 0.2,
        (y1 - y0) * 0.2,
    );
    let bbox = [cx - dx, cy - dy, cx + dx, cy + dy];
    let props = BTreeMap::from([("zone_id".into(), ZoneValue::String("Z-01".into()))]);
    let z_tmp = tmp.join("zarr_zones.fgb");
    std::fs::write(
        &z_tmp,
        build_polygon_fgb(
            &[(bbox, vec![rect_ring(bbox)], props)],
            &[("zone_id", ColumnType::String)],
            Some(4326),
            None,
            16,
        ),
    )
    .unwrap();
    let zfc = get_ok_json(
        &engine,
        &format!(
            "/zarr/statistics?url={zurl}&zones_url={}&id_field=zone_id&return_geometry=false",
            z_tmp.display()
        ),
    )
    .await;
    assert_eq!(zfc["features"].as_array().unwrap().len(), 1);
    assert_eq!(zfc["features"][0]["id"], "Z-01");
    assert!(zfc["features"][0]["properties"]["statistics"]["b1"]["mean"].is_number());

    // Projected UTM 10N EPSG:32610 FlatGeobuf auto-detected from header CRS without ?coord_crs=!
    let utm_path = tmp.join("synth_utm10n.tif");
    let utm_px: Vec<f32> = (0..128 * 128).map(|i| 100.0 + (i % 128) as f32).collect();
    GeoTiffBuilder::new(128, 128)
        .geo_projected(32610, 500_000.0, 4_200_000.0, 30.0)
        .pixels_f32(&utm_px)
        .write(&utm_path);
    let utm_tif = utm_path.to_string_lossy().to_string();
    let info = get_ok_json(&engine, &format!("/cog/bounds?url={utm_tif}")).await;
    let wgs_b = info["bounds"].as_array().unwrap();
    let lon = 0.5 * (wgs_b[0].as_f64().unwrap() + wgs_b[2].as_f64().unwrap());
    let lat = 0.5 * (wgs_b[1].as_f64().unwrap() + wgs_b[3].as_f64().unwrap());
    let (ux, uy) = cogzilla_proj::CrsModel::from_epsg(32610)
        .unwrap()
        .from_lonlat_deg_raw(lon, lat);
    let utm_bbox = [ux - 500.0, uy - 500.0, ux + 500.0, uy + 500.0];
    let props = BTreeMap::from([("utm_id".into(), ZoneValue::Int(42))]);
    let utm_tmp = tmp.join("utm_zones.fgb");
    std::fs::write(
        &utm_tmp,
        build_polygon_fgb(
            &[(utm_bbox, vec![rect_ring(utm_bbox)], props)],
            &[("utm_id", ColumnType::Int)],
            Some(32610),
            None,
            16,
        ),
    )
    .unwrap();
    let ufc = get_ok_json(
        &engine,
        &format!(
            "/cog/statistics?url={utm_tif}&zones_url={}&id_field=utm_id",
            utm_tmp.display()
        ),
    )
    .await;
    assert_eq!(ufc["features"][0]["id"], 42);
    assert!(
        ufc["features"][0]["properties"]["statistics"]["b1"]["count"]
            .as_f64()
            .unwrap()
            > 0.0
    );

    // Matching features > default COGZILLA_MAX_STATISTICS_FEATURES (10,000) -> 400 Bad Request
    let b4_path = tmp.join("synth_b4_cap.tif");
    write_tiled_f32_cog(
        &b4_path,
        Grid4326 {
            width: 64,
            height: 64,
            origin_lon: -122.5,
            origin_lat: 38.0,
            px_w: 0.005,
            px_h: 0.005,
        },
        (32, 32),
        |x, y| 100.0 + (x + y) as f32,
        None,
    );
    let b4 = b4_path.to_string_lossy().to_string();
    let bjson = get_ok_json(&engine, &format!("/cog/bounds?url={b4}")).await;
    let b = bjson["bounds"].as_array().unwrap();
    let (cx, cy) = (
        0.5 * (b[0].as_f64().unwrap() + b[2].as_f64().unwrap()),
        0.5 * (b[1].as_f64().unwrap() + b[3].as_f64().unwrap()),
    );
    let tiny_box = [cx - 0.001, cy - 0.001, cx + 0.001, cy + 0.001];
    let ring = rect_ring(tiny_box);
    let too_many: Vec<_> = (0..10_005)
        .map(|_| (tiny_box, vec![ring.clone()], BTreeMap::new()))
        .collect();
    let big_tmp = tmp.join("too_many.fgb");
    std::fs::write(
        &big_tmp,
        build_polygon_fgb(&too_many, &[], Some(4326), None, 16),
    )
    .unwrap();
    assert_eq!(
        get_json(
            &engine,
            &format!("/cog/statistics?url={b4}&zones_url={}", big_tmp.display())
        )
        .await
        .0,
        StatusCode::BAD_REQUEST
    );

    // 6. Mid-stream upstream Range failure during batch 2 aborts chunked NDJSON cleanly & frees AIMD permit.
    let pad = "P".repeat(400);
    let multi_batch: Vec<_> = (0..400usize)
        .map(|k| {
            let props = BTreeMap::from([(
                "parcel_id".into(),
                ZoneValue::String(format!("M-{k:03}-{pad}")),
            )]);
            (tiny_box, vec![ring.clone()], props)
        })
        .collect();
    let mb_fgb = build_polygon_fgb(
        &multi_batch,
        &[("parcel_id", ColumnType::String)],
        Some(4326),
        None,
        16,
    );
    let (mb_base, mb_stats) = spawn_range_server(mb_fgb, "\"fgb-test-v1\"").await;
    mb_stats.fail_after_nth_range.store(2, Ordering::Relaxed);
    let req = Request::builder()
        .method("GET")
        .uri(format!("/cog/statistics?url={b4}&zones_url={mb_base}/mb.fgb&id_field=parcel_id&return_geometry=false"))
        .header("accept", "application/x-ndjson")
        .body(Full::new(Bytes::new()))
        .unwrap();
    let resp = handle_request(Arc::clone(&engine), req).await.unwrap();
    assert_eq!(
        resp.status(),
        StatusCode::OK,
        "batch 1 should succeed before batch 2 fails"
    );
    assert!(
        resp.into_body().collect().await.is_err(),
        "expected mid-stream HTTP error to abort stream cleanly"
    );
    tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    assert_eq!(engine.aimd.snapshot().in_flight, 0);
}
