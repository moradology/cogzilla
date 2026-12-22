//! Integration tests for serverless GeoParquet (`.parquet` / `.geoparquet`) `zones_url=`
//! streaming across `/cog`, `/stac`, `/mosaicjson`, and `/zarr` `/*/statistics` (#784).

use crate::common;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use bytes::Bytes;
use cogzilla_catalog::zones::{
    ColumnType, ZoneGeometry, ZoneValue, test_fgb_builder::build_polygon_fgb,
};
use cogzilla_catalog::zones_parquet::test_parquet_builder::{
    GeoParquetBuildConfig, RowSpec, TestColKind, build_geoparquet, encode_wkb, encode_wkb_opts,
};
use cogzilla_server::http::{handle_request, serve_listener_with_shutdown};
use common::{
    Grid4326, TempDir, get_json, get_ok_json, post_json, spawn_range_server, test_engine,
    write_stripped_f32_geotiff, write_zarr_v3_f32_4326,
};
use http_body_util::{BodyExt, Full};
use hyper::{Request, StatusCode};
use parqour::CompressionCodec;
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
async fn geoparquet_bit_exact_parity_zero_byte_rowgroup_pruning_and_all_routes() {
    let tmp = TempDir::new("784_geoparquet");
    let tif_path = tmp.join("wgs84.tif");
    let (w, h) = (32u32, 32u32);
    let pixels: Vec<f32> = (0..(w * h))
        .map(|i| 100.0 + ((i % w) as f32) * 1.5 + ((i / w) as f32) * 2.5)
        .collect();
    write_stripped_f32_geotiff(&tif_path, w, h, [-122.5, 47.0, -122.0, 47.5], 4326, &pixels);
    let b4 = tif_path.to_string_lossy().to_string();

    let engine = test_engine();
    let bjson = get_ok_json(&engine, &format!("/cog/bounds?url={b4}")).await;
    let b = bjson["bounds"].as_array().unwrap();
    let (lon0, lat0, lon1, lat1) = (
        b[0].as_f64().unwrap(),
        b[1].as_f64().unwrap(),
        b[2].as_f64().unwrap(),
        b[3].as_f64().unwrap(),
    );
    let (cx, cy, dx, dy) = (
        0.5 * (lon0 + lon1),
        0.5 * (lat0 + lat1),
        (lon1 - lon0) * 0.125,
        (lat1 - lat0) * 0.125,
    );

    // Diverse geometries over raster center: Polygon, MultiPolygon, LineString, Point, GeometryCollection
    let poly_ring = rect_ring([cx - dx, cy - dy, cx + dx, cy + dy]);
    let mpoly_ring = rect_ring([cx - 0.5 * dx, cy - 0.5 * dy, cx + 0.5 * dx, cy + 0.5 * dy]);
    let poly_geom = ZoneGeometry::Polygon(vec![poly_ring.clone()]);
    let mpoly_geom = ZoneGeometry::MultiPolygon(vec![vec![mpoly_ring.clone()]]);
    let line_geom = ZoneGeometry::LineString(vec![[cx - dx, cy], [cx + dx, cy]]);
    let point_geom = ZoneGeometry::Point([cx, cy]);
    let gc_geom = ZoneGeometry::GeometryCollection(vec![
        ZoneGeometry::Polygon(vec![mpoly_ring.clone()]),
        ZoneGeometry::Point([cx, cy]),
    ]);

    let (mut matching_geojson, mut in_rows) = (Vec::new(), Vec::new());
    let shapes = [
        (
            "Z-POLY",
            &poly_geom,
            [cx - dx, cy - dy, cx + dx, cy + dy],
            false,
        ),
        (
            "Z-MPOLY-ZM",
            &mpoly_geom,
            [cx - 0.5 * dx, cy - 0.5 * dy, cx + 0.5 * dx, cy + 0.5 * dy],
            true,
        ),
        ("Z-LINE", &line_geom, [cx - dx, cy, cx + dx, cy], false),
        ("Z-POINT", &point_geom, [cx, cy, cx, cy], false),
        (
            "Z-GC",
            &gc_geom,
            [cx - 0.5 * dx, cy - 0.5 * dy, cx + 0.5 * dx, cy + 0.5 * dy],
            false,
        ),
    ];
    for (idx, (pid, geom, bb, use_zm)) in shapes.iter().enumerate() {
        let wkb = if *use_zm {
            encode_wkb_opts(geom, true, true, true, None, true)
        } else {
            encode_wkb(geom, true, None)
        };
        in_rows.push(RowSpec {
            wkb,
            bbox: Some(*bb),
            props: BTreeMap::from([
                ("parcel_id".into(), ZoneValue::String((*pid).to_string())),
                ("block_id".into(), ZoneValue::UInt(100 + idx as u64)),
                ("extra_tag".into(), ZoneValue::String("keep-or-drop".into())),
            ]),
        });
        let gj_geom = match geom {
            ZoneGeometry::Polygon(r) => json!({"type": "Polygon", "coordinates": r}),
            ZoneGeometry::MultiPolygon(p) => json!({"type": "MultiPolygon", "coordinates": p}),
            ZoneGeometry::LineString(l) => json!({"type": "LineString", "coordinates": l}),
            ZoneGeometry::Point(p) => json!({"type": "Point", "coordinates": p}),
            ZoneGeometry::GeometryCollection(_) => {
                json!({"type": "GeometryCollection", "geometries": [
                    {"type": "Polygon", "coordinates": vec![mpoly_ring.clone()]}, {"type": "Point", "coordinates": [cx, cy]}
                ]})
            }
            _ => unreachable!(),
        };
        matching_geojson.push(json!({
            "type": "Feature", "id": pid, "geometry": gj_geom,
            "properties": { "parcel_id": pid, "block_id": 100 + idx, "extra_tag": "keep-or-drop" }
        }));
    }

    let far_poly = ZoneGeometry::Polygon(vec![rect_ring([10.0, 10.0, 11.0, 11.0])]);
    let far_row = |id_s: &str| RowSpec {
        wkb: encode_wkb(&far_poly, true, None),
        bbox: Some([10.0, 10.0, 11.0, 11.0]),
        props: BTreeMap::from([
            ("parcel_id".into(), ZoneValue::String(id_s.into())),
            ("block_id".into(), ZoneValue::UInt(1)),
            ("extra_tag".into(), ZoneValue::String("far".into())),
        ]),
    };

    let custom_geo = json!({
        "version": "1.1.0", "primary_column": "geometry",
        "columns": { "geometry": {
            "encoding": "WKB",
            "geometry_types": ["Polygon", "MultiPolygon", "LineString", "Point", "GeometryCollection"],
            "covering": { "bbox": { "xmin": ["bbox", "xmin"], "ymin": ["bbox", "ymin"], "xmax": ["bbox", "xmax"], "ymax": ["bbox", "ymax"] } }
        }}
    }).to_string();

    let (pq_bytes, rg_spans) = build_geoparquet(
        &[vec![far_row("FAR-0")], in_rows, vec![far_row("FAR-2")]],
        &[
            ("parcel_id", TestColKind::String),
            ("block_id", TestColKind::Int64 { signed: false }),
            ("extra_tag", TestColKind::String),
        ],
        &GeoParquetBuildConfig {
            geom_col: "geometry",
            geo_json: Some(custom_geo),
            include_bbox_cols: true,
            codec: CompressionCodec::Zstd,
            use_dict_v2_for_geom: true,
            pad_between_row_groups: 80 * 1024,
        },
    );

    let (base_url, tracker) = spawn_range_server(pq_bytes, "\"pq-test-v1\"").await;
    let zones_url = format!("{base_url}/parcels_multi_rg.parquet");

    // 1. GeoParquet /cog/statistics + 0 bytes read from pruned RowGroup 0
    let pq_fc = get_ok_json(
        &engine,
        &format!("/cog/statistics?url={b4}&zones_url={zones_url}&id_field=parcel_id"),
    )
    .await;
    let pq_feats = pq_fc["features"].as_array().unwrap();
    assert_eq!(pq_feats.len(), 5);
    for (i, id) in ["Z-POLY", "Z-MPOLY-ZM", "Z-LINE", "Z-POINT", "Z-GC"]
        .iter()
        .enumerate()
    {
        assert_eq!(pq_feats[i]["id"], *id);
    }
    assert_eq!(
        tracker.bytes_overlapping(rg_spans[0]),
        0,
        "pruned RowGroup 0 should have 0 bytes read!"
    );
    assert!(
        tracker.bytes_overlapping(rg_spans[1]) > 0,
        "matching RowGroup 1 should be read"
    );

    // 2. Compare bit-exact parity against inline POST /cog/statistics
    let (pst, post_fc) = post_json(
        &engine,
        &format!("/cog/statistics?url={b4}"),
        &json!({ "type": "FeatureCollection", "features": matching_geojson }),
    )
    .await;
    assert_eq!(pst, StatusCode::OK);
    for i in 0..5 {
        assert_eq!(
            pq_feats[i]["properties"]["statistics"],
            post_fc["features"][i]["properties"]["statistics"],
            "feature {i} parity mismatch"
        );
    }

    // 3. Compare Polygon & MultiPolygon parity against FlatGeobuf (.fgb)
    let fgb_bytes = build_polygon_fgb(
        &[(
            [cx - dx, cy - dy, cx + dx, cy + dy],
            vec![poly_ring],
            BTreeMap::from([("parcel_id".into(), ZoneValue::String("Z-POLY".into()))]),
        )],
        &[("parcel_id", ColumnType::String)],
        Some(4326),
        None,
        16,
    );
    let fgb_tmp = tmp.join("parity.fgb");
    std::fs::write(&fgb_tmp, &fgb_bytes).unwrap();
    let fgb_fc = get_ok_json(
        &engine,
        &format!(
            "/cog/statistics?url={b4}&zones_url={}&id_field=parcel_id",
            fgb_tmp.display()
        ),
    )
    .await;
    assert_eq!(
        pq_feats[0]["properties"]["statistics"],
        fgb_fc["features"][0]["properties"]["statistics"]
    );

    // 4. ?columns= selective projection + ?bbox= sub-windowing + disjoint bbox
    let col_fc = get_ok_json(&engine, &format!("/cog/statistics?url={b4}&zones_url={zones_url}&id_field=parcel_id&columns=block_id&return_geometry=false&bbox={},{},{},{}", cx - 0.25 * dx, cy - 0.25 * dy, cx + 0.25 * dx, cy + 0.25 * dy)).await;
    let col_feats = col_fc["features"].as_array().unwrap();
    assert_eq!(col_feats.len(), 5);
    assert!(
        col_feats[0]["properties"].get("block_id").is_some()
            && col_feats[0]["properties"].get("extra_tag").is_none()
            && col_feats[0]["geometry"].is_null()
    );
    assert_eq!(
        get_ok_json(
            &engine,
            &format!("/cog/statistics?url={b4}&zones_url={zones_url}&bbox=-10,-10,-9,-9")
        )
        .await["features"]
            .as_array()
            .unwrap()
            .len(),
        0
    );

    // 5. Cross-route parity: /stac, /mosaicjson, /zarr + ?f=ndjson
    let stac_path = tmp.join("stac.json");
    std::fs::write(&stac_path, json!({
        "type": "Feature", "stac_version": "1.0.0", "id": "zones-784-item", "bbox": [lon0, lat0, lon1, lat1],
        "geometry": { "type": "Polygon", "coordinates": [rect_ring([lon0, lat0, lon1, lat1])] },
        "properties": { "datetime": "2024-01-01T00:00:00Z" }, "assets": { "red": { "href": b4 } }
    }).to_string()).unwrap();
    let sjson = get_ok_json(&engine, &format!("/stac/statistics?url={}&assets=red&zones_url={zones_url}&id_field=parcel_id&return_geometry=false", stac_path.display())).await;
    assert_eq!(sjson["features"].as_array().unwrap().len(), 5);
    assert_eq!(
        sjson["features"][0]["properties"]["statistics"]["b1"]["description"],
        "red_b1"
    );
    assert_eq!(
        sjson["features"][0]["properties"]["statistics"]["b1"]["mean"],
        pq_feats[0]["properties"]["statistics"]["b1"]["mean"]
    );
    assert_eq!(
        sjson["features"][0]["properties"]["statistics"]["b1"]["sum"],
        pq_feats[0]["properties"]["statistics"]["b1"]["sum"]
    );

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
    let mj_path = tmp.join("mj.json");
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
    assert_eq!(mjson["features"].as_array().unwrap().len(), 5);
    assert_eq!(
        mjson["features"][0]["properties"]["statistics"],
        pq_feats[0]["properties"]["statistics"]
    );

    let zarr_dir = tmp.join("zarr_784.zarr");
    write_zarr_v3_f32_4326(
        &zarr_dir,
        "temp",
        Grid4326 {
            width: 32,
            height: 32,
            origin_lon: -122.6,
            origin_lat: 47.4,
            px_w: 0.4 / 32.0,
            px_h: 0.4 / 32.0,
        },
        (16, 16),
        |gx, gy| 10.0 + (gy as f32) * 2.0 + (gx as f32),
    );
    let zurl = zarr_dir.to_string_lossy().to_string();
    let zbjson = get_ok_json(&engine, &format!("/zarr/bounds?url={zurl}&variable=temp")).await;
    let zb = zbjson["bounds"].as_array().unwrap();
    let (zcx, zcy) = (
        0.5 * (zb[0].as_f64().unwrap() + zb[2].as_f64().unwrap()),
        0.5 * (zb[1].as_f64().unwrap() + zb[3].as_f64().unwrap()),
    );
    let (zdx, zdy) = (
        (zb[2].as_f64().unwrap() - zb[0].as_f64().unwrap()) * 0.2,
        (zb[3].as_f64().unwrap() - zb[1].as_f64().unwrap()) * 0.2,
    );
    let zbb = [zcx - zdx, zcy - zdy, zcx + zdx, zcy + zdy];
    let zpoly = ZoneGeometry::Polygon(vec![rect_ring(zbb)]);
    let (zpq_bytes, _) = build_geoparquet(
        &[vec![RowSpec {
            wkb: encode_wkb(&zpoly, true, None),
            bbox: Some(zbb),
            props: BTreeMap::from([(
                "zone_uuid".into(),
                ZoneValue::String("11111111-2222-3333-4444-555555555555".into()),
            )]),
        }]],
        &[("zone_uuid", TestColKind::Uuid16)],
        &GeoParquetBuildConfig {
            geom_col: "geometry",
            geo_json: None,
            include_bbox_cols: true,
            codec: CompressionCodec::Snappy,
            use_dict_v2_for_geom: false,
            pad_between_row_groups: 0,
        },
    );
    let zpq_tmp = tmp.join("zarr_zones.geoparquet");
    std::fs::write(&zpq_tmp, &zpq_bytes).unwrap();
    let zfc = get_ok_json(&engine, &format!("/zarr/statistics?url={zurl}&variable=temp&zones_url={}&id_field=zone_uuid&return_geometry=false", zpq_tmp.display())).await;
    assert_eq!(
        zfc["features"][0]["id"],
        "11111111-2222-3333-4444-555555555555"
    );
    assert!(zfc["features"][0]["properties"]["statistics"]["b1"]["mean"].is_number());

    // 6. ?f=ndjson streaming over live TCP server + mid-stream failure releases AimdPermit
    let srv_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let srv_addr = srv_listener.local_addr().unwrap();
    let (_shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
    let srv_engine = Arc::clone(&engine);
    tokio::spawn(async move {
        let _ = serve_listener_with_shutdown(srv_engine, srv_listener, async {
            let _ = shutdown_rx.await;
        })
        .await;
    });
    let nd_resp = reqwest::Client::new()
        .get(format!("http://{srv_addr}/cog/statistics?url={b4}&zones_url={zones_url}&id_field=parcel_id&return_geometry=false&f=ndjson"))
        .send().await.unwrap();
    assert_eq!(nd_resp.status(), StatusCode::OK);
    assert_eq!(
        nd_resp
            .headers()
            .get("content-type")
            .unwrap()
            .to_str()
            .unwrap(),
        "application/x-ndjson"
    );
    let nd_text = nd_resp.text().await.unwrap();
    let lines: Vec<&str> = nd_text.lines().collect();
    assert_eq!(lines.len(), 5);
    for (i, line) in lines.iter().enumerate() {
        let parsed: Value = serde_json::from_str(line).unwrap();
        assert_eq!(
            parsed["statistics"],
            pq_feats[i]["properties"]["statistics"]
        );
    }

    // Mid-stream Range failure on batch 2 aborts NDJSON cleanly and frees AIMD permit
    let make_rows = |start: usize, end: usize| -> Vec<RowSpec> {
        (start..end)
            .map(|k| RowSpec {
                wkb: encode_wkb(&poly_geom, true, None),
                bbox: Some([cx - dx, cy - dy, cx + dx, cy + dy]),
                props: BTreeMap::from([(
                    "parcel_id".into(),
                    ZoneValue::String(format!("MB-{k:03}")),
                )]),
            })
            .collect()
    };
    let (mb_bytes, _) = build_geoparquet(
        &[make_rows(0, 100), make_rows(100, 200), make_rows(200, 210)],
        &[("parcel_id", TestColKind::String)],
        &GeoParquetBuildConfig {
            geom_col: "geometry",
            geo_json: None,
            include_bbox_cols: true,
            codec: CompressionCodec::Uncompressed,
            use_dict_v2_for_geom: false,
            pad_between_row_groups: 80 * 1024,
        },
    );
    let (mb_base, mb_tracker) = spawn_range_server(mb_bytes, "\"pq-test-v1\"").await;
    mb_tracker.fail_after_nth_range.store(3, Ordering::Relaxed);
    let mb_req = Request::builder().method("GET")
        .uri(format!("/cog/statistics?url={b4}&zones_url={mb_base}/mb.parquet&id_field=parcel_id&return_geometry=false&f=ndjson"))
        .body(Full::new(Bytes::new())).unwrap();
    let mb_resp = handle_request(Arc::clone(&engine), mb_req).await.unwrap();
    assert_eq!(mb_resp.status(), StatusCode::OK);
    assert!(
        mb_resp.into_body().collect().await.is_err(),
        "expected mid-stream HTTP failure to abort stream"
    );
    tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    assert_eq!(engine.aimd.snapshot().in_flight, 0);

    // Upstream 403 -> 403 Forbidden
    tracker.return_403.store(true, Ordering::Relaxed);
    assert_eq!(
        get_json(
            &engine,
            &format!("/cog/statistics?url={b4}&zones_url={base_url}/denied.parquet")
        )
        .await
        .0,
        StatusCode::FORBIDDEN
    );
}

#[tokio::test]
async fn geoparquet_projected_crs_auto_resolve_and_v1_file_bbox_pruning() {
    let tmp = TempDir::new("784_utm");
    let utm_path = tmp.join("utm.tif");
    let (w, h) = (32u32, 32u32);
    let pixels: Vec<f32> = (0..(w * h)).map(|i| 50.0 + (i as f32)).collect();
    write_stripped_f32_geotiff(
        &utm_path,
        w,
        h,
        [500_000.0, 4_190_000.0, 502_000.0, 4_192_000.0],
        32610,
        &pixels,
    );
    let utm_tif = utm_path.to_string_lossy().to_string();

    let engine = test_engine();
    let info = get_ok_json(&engine, &format!("/cog/bounds?url={utm_tif}")).await;
    let wgs_b = info["bounds"].as_array().unwrap();
    let lon = 0.5 * (wgs_b[0].as_f64().unwrap() + wgs_b[2].as_f64().unwrap());
    let lat = 0.5 * (wgs_b[1].as_f64().unwrap() + wgs_b[3].as_f64().unwrap());
    let (ux, uy) = cogzilla_proj::CrsModel::from_epsg(32610)
        .unwrap()
        .from_lonlat_deg_raw(lon, lat);
    let utm_bbox = [ux - 400.0, uy - 400.0, ux + 400.0, uy + 400.0];
    let utm_poly = ZoneGeometry::Polygon(vec![rect_ring(utm_bbox)]);

    // GeoParquet 1.0 (no bbox struct columns, projected CRS EPSG:32610 in "geo" PROJJSON)
    let geo_v1_utm = json!({
        "version": "1.0.0", "primary_column": "geometry",
        "columns": { "geometry": {
            "encoding": "WKB", "geometry_types": ["Polygon"],
            "crs": { "type": "ProjectedCRS", "name": "WGS 84 / UTM zone 10N", "id": { "authority": "EPSG", "code": 32610 } },
            "bbox": utm_bbox
        }}
    }).to_string();

    let (utm_pq, _) = build_geoparquet(
        &[vec![RowSpec {
            wkb: encode_wkb(&utm_poly, true, None),
            bbox: None,
            props: BTreeMap::from([("utm_id".into(), ZoneValue::Int(42))]),
        }]],
        &[("utm_id", TestColKind::Int32 { signed: true })],
        &GeoParquetBuildConfig {
            geom_col: "geometry",
            geo_json: Some(geo_v1_utm),
            include_bbox_cols: false,
            codec: CompressionCodec::Snappy,
            use_dict_v2_for_geom: false,
            pad_between_row_groups: 0,
        },
    );
    let utm_tmp = tmp.join("utm.parquet");
    std::fs::write(&utm_tmp, &utm_pq).unwrap();

    // Auto-resolves EPSG:32610 without ?coord_crs=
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

    // GeoParquet 1.0 file-level bbox pruning with disjoint ?bbox= returns 0 features
    let dfc = get_ok_json(
        &engine,
        &format!(
            "/cog/statistics?url={utm_tif}&zones_url={}&bbox=0,0,1,1",
            utm_tmp.display()
        ),
    )
    .await;
    assert_eq!(dfc["features"].as_array().unwrap().len(), 0);
}
