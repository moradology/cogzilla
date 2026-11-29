//! Integration tests for serverless GeoParquet (`.parquet` / `.geoparquet`) `zones_url=`
//! streaming across `/cog`, `/stac`, `/mosaicjson`, and `/zarr` `/*/statistics` (#784).

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use bytes::Bytes;
use cogzilla_io::zones::{ColumnType, ZoneGeometry, ZoneValue, test_fgb_builder::build_polygon_fgb};
use cogzilla_io::zones_parquet::test_parquet_builder::{
    GeoParquetBuildConfig, RowSpec, TestColKind, build_geoparquet, encode_wkb, encode_wkb_opts,
};
use cogzilla_parquet::CompressionCodec;
use cogzilla_server::TileEngine;
use cogzilla_server::http::{handle_request, serve_listener_with_shutdown};
use http_body_util::{BodyExt, Full};
use hyper::header::CONTENT_LENGTH;
use hyper::service::service_fn;
use hyper::{Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use hyper_util::server::conn::auto::Builder as ConnBuilder;
use serde_json::{Value, json};
use tokio::net::TcpListener;

fn write_f32_geotiff(path: &Path, w: u32, h: u32, bbox: [f64; 4], epsg: u16, pixels: &[f32]) {
    assert_eq!(pixels.len(), (w as usize) * (h as usize));
    let dx = (bbox[2] - bbox[0]) / f64::from(w);
    let dy = (bbox[3] - bbox[1]) / f64::from(h);

    let mut buf = Vec::new();
    buf.extend_from_slice(b"II");
    buf.extend_from_slice(&42u16.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());

    let n_entries: u16 = 13;
    let ifd_end: u32 = 8 + 2 + u32::from(n_entries) * 12 + 4;
    let scale_off = ifd_end;
    let tie_off = scale_off + 24;
    let gkd_off = tie_off + 48;
    let px_off = gkd_off + 32;

    buf.extend_from_slice(&n_entries.to_le_bytes());
    let push_entry = |b: &mut Vec<u8>, tag: u16, ty: u16, count: u32, val: u32| {
        b.extend_from_slice(&tag.to_le_bytes());
        b.extend_from_slice(&ty.to_le_bytes());
        b.extend_from_slice(&count.to_le_bytes());
        b.extend_from_slice(&val.to_le_bytes());
    };
    push_entry(&mut buf, 256, 4, 1, w);
    push_entry(&mut buf, 257, 4, 1, h);
    push_entry(&mut buf, 258, 3, 1, 32);
    push_entry(&mut buf, 259, 3, 1, 1);
    push_entry(&mut buf, 262, 3, 1, 1);
    push_entry(&mut buf, 273, 4, 1, px_off);
    push_entry(&mut buf, 277, 3, 1, 1);
    push_entry(&mut buf, 278, 4, 1, h);
    push_entry(&mut buf, 279, 4, 1, w * h * 4);
    push_entry(&mut buf, 339, 3, 1, 3);
    push_entry(&mut buf, 33550, 12, 3, scale_off);
    push_entry(&mut buf, 33922, 12, 6, tie_off);
    push_entry(&mut buf, 34735, 3, 16, gkd_off);
    buf.extend_from_slice(&0u32.to_le_bytes());

    for d in [dx, dy, 0.0f64] {
        buf.extend_from_slice(&d.to_le_bytes());
    }
    for d in [0.0f64, 0.0, 0.0, bbox[0], bbox[3], 0.0] {
        buf.extend_from_slice(&d.to_le_bytes());
    }
    let gkd: [u16; 16] = if epsg == 4326 {
        [1, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, 4326]
    } else {
        [1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, epsg]
    };
    for s in gkd {
        buf.extend_from_slice(&s.to_le_bytes());
    }
    for &p in pixels {
        buf.extend_from_slice(&p.to_le_bytes());
    }
    std::fs::write(path, buf).unwrap();
}

fn write_synthetic_zarr_v3(
    dir: &Path,
    width: u32,
    height: u32,
    origin_lon: f64,
    origin_lat: f64,
    px_deg: f64,
) {
    let arr_dir = dir.join("temp");
    std::fs::create_dir_all(&arr_dir).unwrap();
    let root_meta = json!({
        "zarr_format": 3,
        "node_type": "group",
        "attributes": { "title": "zones_geoparquet_784" }
    });
    std::fs::write(
        dir.join("zarr.json"),
        serde_json::to_vec_pretty(&root_meta).unwrap(),
    )
    .unwrap();

    let chunk_w = 16u32;
    let chunk_h = 16u32;
    let transform = [px_deg, 0.0, origin_lon, 0.0, -px_deg, origin_lat];
    let arr_meta = json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [height, width],
        "data_type": "float32",
        "chunk_grid": {
            "name": "regular",
            "configuration": { "chunk_shape": [chunk_h, chunk_w] }
        },
        "chunk_key_encoding": { "name": "default" },
        "fill_value": "NaN",
        "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
        "attributes": {
            "_ARRAY_DIMENSIONS": ["y", "x"],
            "crs": "EPSG:4326",
            "transform": transform
        }
    });
    std::fs::write(
        arr_dir.join("zarr.json"),
        serde_json::to_vec_pretty(&arr_meta).unwrap(),
    )
    .unwrap();

    for (axis_name, len, start, step, unit) in [
        ("x", width, origin_lon + 0.5 * px_deg, px_deg, "degrees_east"),
        ("y", height, origin_lat - 0.5 * px_deg, -px_deg, "degrees_north"),
    ] {
        let ax_dir = dir.join(axis_name);
        std::fs::create_dir_all(ax_dir.join("c")).unwrap();
        let ax_meta = json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [len],
            "data_type": "float64",
            "chunk_grid": {
                "name": "regular",
                "configuration": { "chunk_shape": [len] }
            },
            "chunk_key_encoding": { "name": "default" },
            "fill_value": "NaN",
            "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
            "attributes": {
                "_ARRAY_DIMENSIONS": [axis_name],
                "units": unit
            }
        });
        std::fs::write(
            ax_dir.join("zarr.json"),
            serde_json::to_vec_pretty(&ax_meta).unwrap(),
        )
        .unwrap();
        let mut raw = Vec::with_capacity((len as usize) * 8);
        for i in 0..len {
            let coord = start + (i as f64) * step;
            raw.extend_from_slice(&coord.to_le_bytes());
        }
        std::fs::write(ax_dir.join("c").join("0"), raw).unwrap();
    }

    let ntx = width.div_ceil(chunk_w);
    let nty = height.div_ceil(chunk_h);
    for ty in 0..nty {
        for tx in 0..ntx {
            let chunk_path = arr_dir.join("c").join(ty.to_string()).join(tx.to_string());
            std::fs::create_dir_all(chunk_path.parent().unwrap()).unwrap();
            let mut raw = Vec::with_capacity((chunk_w * chunk_h * 4) as usize);
            for py in 0..chunk_h {
                for px in 0..chunk_w {
                    let gx = tx * chunk_w + px;
                    let gy = ty * chunk_h + py;
                    let val = if gx < width && gy < height {
                        10.0 + (gy as f32) * 2.0 + (gx as f32)
                    } else {
                        f32::NAN
                    };
                    raw.extend_from_slice(&val.to_le_bytes());
                }
            }
            std::fs::write(chunk_path, raw).unwrap();
        }
    }
}

struct RangeTracker {
    requests: AtomicUsize,
    fail_after_nth_range: AtomicUsize,
    return_403: AtomicBool,
    ranges_requested: Mutex<Vec<(usize, usize)>>,
}

impl RangeTracker {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            requests: AtomicUsize::new(0),
            fail_after_nth_range: AtomicUsize::new(0),
            return_403: AtomicBool::new(false),
            ranges_requested: Mutex::new(Vec::new()),
        })
    }

    fn bytes_overlapping(&self, span: (u64, u64)) -> u64 {
        let mut total = 0u64;
        for &(s, e_inc) in self.ranges_requested.lock().unwrap().iter() {
            let rs = s as u64;
            let re = (e_inc as u64) + 1;
            let ov_s = rs.max(span.0);
            let ov_e = re.min(span.1);
            if ov_e > ov_s {
                total += ov_e - ov_s;
            }
        }
        total
    }
}

async fn spawn_range_parquet_server(data: Vec<u8>) -> (String, Arc<RangeTracker>) {
    let tracker = RangeTracker::new();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let data = Arc::new(data);
    let tracker_c = Arc::clone(&tracker);

    tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let data = Arc::clone(&data);
            let tracker = Arc::clone(&tracker_c);
            tokio::spawn(async move {
                let svc = service_fn(move |req: Request<hyper::body::Incoming>| {
                    let data = Arc::clone(&data);
                    let tracker = Arc::clone(&tracker);
                    async move {
                        if tracker.return_403.load(Ordering::Relaxed) {
                            return Ok::<_, std::convert::Infallible>(
                                Response::builder()
                                    .status(StatusCode::FORBIDDEN)
                                    .body(Full::new(Bytes::from_static(b"forbidden")))
                                    .unwrap(),
                            );
                        }
                        let req_n = tracker.requests.fetch_add(1, Ordering::Relaxed) + 1;
                        let fail_after = tracker.fail_after_nth_range.load(Ordering::Relaxed);
                        if fail_after > 0 && req_n > fail_after {
                            return Ok(Response::builder()
                                .status(StatusCode::INTERNAL_SERVER_ERROR)
                                .body(Full::new(Bytes::from_static(b"injected range failure")))
                                .unwrap());
                        }
                        let total = data.len();
                        if let Some(rng) = req.headers().get("range").and_then(|v| v.to_str().ok())
                            && let Some(spec) = rng.strip_prefix("bytes=")
                        {
                            if let Some(suffix_s) = spec.strip_prefix('-') {
                                let slen = suffix_s.parse::<usize>().unwrap_or(0).min(total);
                                let start = total.saturating_sub(slen);
                                let end_inc = total.saturating_sub(1);
                                tracker
                                    .ranges_requested
                                    .lock()
                                    .unwrap()
                                    .push((start, end_inc));
                                let slice = Bytes::copy_from_slice(&data[start..total]);
                                return Ok(Response::builder()
                                    .status(StatusCode::PARTIAL_CONTENT)
                                    .header(
                                        "content-range",
                                        format!("bytes {start}-{end_inc}/{total}"),
                                    )
                                    .header(CONTENT_LENGTH, slice.len().to_string())
                                    .header("etag", "\"pq-test-v1\"")
                                    .body(Full::new(slice))
                                    .unwrap());
                            }
                            if let Some((s, e)) = spec.split_once('-') {
                                let start = s.parse::<usize>().unwrap_or(0);
                                let end_inc = e
                                    .parse::<usize>()
                                    .ok()
                                    .unwrap_or_else(|| total.saturating_sub(1))
                                    .min(total.saturating_sub(1));
                                if start <= end_inc && start < total {
                                    tracker
                                        .ranges_requested
                                        .lock()
                                        .unwrap()
                                        .push((start, end_inc));
                                    let slice = Bytes::copy_from_slice(&data[start..=end_inc]);
                                    return Ok(Response::builder()
                                        .status(StatusCode::PARTIAL_CONTENT)
                                        .header(
                                            "content-range",
                                            format!("bytes {start}-{end_inc}/{total}"),
                                        )
                                        .header(CONTENT_LENGTH, slice.len().to_string())
                                        .header("etag", "\"pq-test-v1\"")
                                        .body(Full::new(slice))
                                        .unwrap());
                                }
                            }
                        }
                        let all = Bytes::copy_from_slice(&data);
                        Ok(Response::builder()
                            .status(StatusCode::OK)
                            .header(CONTENT_LENGTH, all.len().to_string())
                            .header("etag", "\"pq-test-v1\"")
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

    (format!("http://{addr}"), tracker)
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
async fn geoparquet_bit_exact_parity_zero_byte_rowgroup_pruning_and_all_routes() {
    let pid = std::process::id();
    let tif_path = std::env::temp_dir().join(format!("zones_784_wgs84_{pid}.tif"));
    let (w, h) = (32u32, 32u32);
    let pixels: Vec<f32> = (0..(w * h))
        .map(|i| 100.0 + ((i % w) as f32) * 1.5 + ((i / w) as f32) * 2.5)
        .collect();
    write_f32_geotiff(&tif_path, w, h, [-122.5, 47.0, -122.0, 47.5], 4326, &pixels);
    let b4 = tif_path.to_string_lossy().to_string();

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
    let dx = (lon1 - lon0) * 0.125;
    let dy = (lat1 - lat0) * 0.125;

    // Diverse geometries over Landsat center: Polygon, MultiPolygon, LineString, Point, GeometryCollection
    let poly_ring = vec![
        [cx - dx, cy - dy],
        [cx + dx, cy - dy],
        [cx + dx, cy + dy],
        [cx - dx, cy + dy],
        [cx - dx, cy - dy],
    ];
    let poly_geom = ZoneGeometry::Polygon(vec![poly_ring.clone()]);
    let mpoly_ring = vec![
        [cx - 0.5 * dx, cy - 0.5 * dy],
        [cx + 0.5 * dx, cy - 0.5 * dy],
        [cx + 0.5 * dx, cy + 0.5 * dy],
        [cx - 0.5 * dx, cy + 0.5 * dy],
        [cx - 0.5 * dx, cy - 0.5 * dy],
    ];
    let mpoly_geom = ZoneGeometry::MultiPolygon(vec![vec![mpoly_ring.clone()]]);
    let line_geom = ZoneGeometry::LineString(vec![[cx - dx, cy], [cx + dx, cy]]);
    let point_geom = ZoneGeometry::Point([cx, cy]);
    let gc_geom = ZoneGeometry::GeometryCollection(vec![
        ZoneGeometry::Polygon(vec![mpoly_ring.clone()]),
        ZoneGeometry::Point([cx, cy]),
    ]);

    let mut matching_geojson = Vec::new();
    let mut in_rows = Vec::new();
    let shapes = [
        ("Z-POLY", &poly_geom, [cx - dx, cy - dy, cx + dx, cy + dy], false),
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
            ZoneGeometry::GeometryCollection(_) => json!({
                "type": "GeometryCollection",
                "geometries": [
                    {"type": "Polygon", "coordinates": vec![mpoly_ring.clone()]},
                    {"type": "Point", "coordinates": [cx, cy]}
                ]
            }),
            _ => unreachable!(),
        };
        matching_geojson.push(json!({
            "type": "Feature",
            "id": pid,
            "geometry": gj_geom,
            "properties": {
                "parcel_id": pid,
                "block_id": 100 + idx,
                "extra_tag": "keep-or-drop"
            }
        }));
    }

    // Put 2 far-away RowGroups (RG0 & RG2) well outside the Landsat footprint, with >70 KiB
    // padding so the 64 KiB speculative suffix tail cannot touch RG0 or RG1!
    let far_poly = ZoneGeometry::Polygon(vec![vec![
        [10.0, 10.0],
        [11.0, 10.0],
        [11.0, 11.0],
        [10.0, 11.0],
        [10.0, 10.0],
    ]]);
    let far_row = |id_s: &str| RowSpec {
        wkb: encode_wkb(&far_poly, true, None),
        bbox: Some([10.0, 10.0, 11.0, 11.0]),
        props: BTreeMap::from([
            ("parcel_id".into(), ZoneValue::String(id_s.into())),
            ("block_id".into(), ZoneValue::UInt(1)),
            ("extra_tag".into(), ZoneValue::String("far".into())),
        ]),
    };

    let custom_geo = serde_json::json!({
        "version": "1.1.0",
        "primary_column": "geometry",
        "columns": {
            "geometry": {
                "encoding": "WKB",
                "geometry_types": ["Polygon", "MultiPolygon", "LineString", "Point", "GeometryCollection"],
                "covering": {
                    "bbox": {
                        "xmin": ["bbox", "xmin"],
                        "ymin": ["bbox", "ymin"],
                        "xmax": ["bbox", "xmax"],
                        "ymax": ["bbox", "ymax"]
                    }
                }
            }
        }
    })
    .to_string();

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

    let (base_url, tracker) = spawn_range_parquet_server(pq_bytes).await;
    let zones_url = format!("{base_url}/parcels_multi_rg.parquet");

    // 1. GeoParquet /cog/statistics
    let (st, pq_fc) = get_json(
        &engine,
        &format!("/cog/statistics?url={b4}&zones_url={zones_url}&id_field=parcel_id"),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "GeoParquet zones_url failed: {pq_fc}");
    let pq_feats = pq_fc["features"].as_array().unwrap();
    assert_eq!(pq_feats.len(), 5);
    assert_eq!(pq_feats[0]["id"], "Z-POLY");
    assert_eq!(pq_feats[1]["id"], "Z-MPOLY-ZM");
    assert_eq!(pq_feats[2]["id"], "Z-LINE");
    assert_eq!(pq_feats[3]["id"], "Z-POINT");
    assert_eq!(pq_feats[4]["id"], "Z-GC");

    // Verify 0 bytes read from pruned RowGroup 0! (RG2 sits right before footer so tail may cover it; RG0 is >160 KiB before EOF!)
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
    let post_req = Request::builder()
        .method("POST")
        .uri(format!("/cog/statistics?url={b4}"))
        .header("content-type", "application/json")
        .body(Full::new(Bytes::from(
            json!({ "type": "FeatureCollection", "features": matching_geojson }).to_string(),
        )))
        .unwrap();
    let post_resp = handle_request(Arc::clone(&engine), post_req).await.unwrap();
    assert_eq!(post_resp.status(), StatusCode::OK);
    let post_fc: Value =
        serde_json::from_slice(&post_resp.into_body().collect().await.unwrap().to_bytes())
            .unwrap();
    for i in 0..5 {
        assert_eq!(
            pq_feats[i]["properties"]["statistics"],
            post_fc["features"][i]["properties"]["statistics"],
            "feature {i} GeoParquet vs GeoJSON POST parity mismatch"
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
    let fgb_tmp = std::env::temp_dir().join(format!("parity_784_{}.fgb", std::process::id()));
    std::fs::write(&fgb_tmp, &fgb_bytes).unwrap();
    let (fst, fgb_fc) = get_json(
        &engine,
        &format!(
            "/cog/statistics?url={b4}&zones_url={}&id_field=parcel_id",
            fgb_tmp.display()
        ),
    )
    .await;
    let _ = std::fs::remove_file(&fgb_tmp);
    assert_eq!(fst, StatusCode::OK);
    assert_eq!(
        pq_feats[0]["properties"]["statistics"],
        fgb_fc["features"][0]["properties"]["statistics"],
        "GeoParquet vs FlatGeobuf parity mismatch"
    );

    // 4. ?columns= selective projection + ?bbox= sub-windowing
    let (cst, col_fc) = get_json(
        &engine,
        &format!(
            "/cog/statistics?url={b4}&zones_url={zones_url}&id_field=parcel_id&columns=block_id&return_geometry=false&bbox={},{},{},{}",
            cx - 0.25 * dx,
            cy - 0.25 * dy,
            cx + 0.25 * dx,
            cy + 0.25 * dy
        ),
    )
    .await;
    assert_eq!(cst, StatusCode::OK, "{col_fc}");
    let col_feats = col_fc["features"].as_array().unwrap();
    assert_eq!(col_feats.len(), 5);
    assert!(col_feats[0]["properties"].get("block_id").is_some());
    assert!(col_feats[0]["properties"].get("extra_tag").is_none());
    assert!(col_feats[0]["geometry"].is_null());

    // Disjoint ?bbox= prunes everything cleanly -> 0 features
    let (dst, dis_fc) = get_json(
        &engine,
        &format!("/cog/statistics?url={b4}&zones_url={zones_url}&bbox=-10,-10,-9,-9"),
    )
    .await;
    assert_eq!(dst, StatusCode::OK, "{dis_fc}");
    assert_eq!(dis_fc["features"].as_array().unwrap().len(), 0);

    // 5. Cross-route parity: POST /cog, /stac, /mosaicjson, /zarr + ?f=ndjson
    let stac_path = std::env::temp_dir().join(format!("stac_784_{pid}.json"));
    let stac_doc = json!({
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": "zones-784-item",
        "bbox": [lon0, lat0, lon1, lat1],
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[lon0, lat0], [lon1, lat0], [lon1, lat1], [lon0, lat1], [lon0, lat0]]]
        },
        "properties": { "datetime": "2024-01-01T00:00:00Z" },
        "assets": { "red": { "href": b4 } }
    });
    std::fs::write(&stac_path, stac_doc.to_string()).unwrap();
    let (sst, sjson) = get_json(
        &engine,
        &format!(
            "/stac/statistics?url={}&assets=red&zones_url={zones_url}&id_field=parcel_id&return_geometry=false",
            stac_path.display()
        ),
    )
    .await;
    let _ = std::fs::remove_file(&stac_path);
    assert_eq!(sst, StatusCode::OK, "STAC GeoParquet failed: {sjson}");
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
    let mj = json!({
        "mosaicjson": "0.0.3",
        "minzoom": 8,
        "maxzoom": 14,
        "quadkey_zoom": 8,
        "bounds": [lon0, lat0, lon1, lat1],
        "tiles": mj_tiles
    });
    let mj_path = std::env::temp_dir().join(format!("mj_784_{pid}.json"));
    std::fs::write(&mj_path, mj.to_string()).unwrap();
    let (mst, mjson) = get_json(
        &engine,
        &format!(
            "/mosaicjson/statistics?url={}&zones_url={zones_url}&id_field=parcel_id&return_geometry=false",
            mj_path.display()
        ),
    )
    .await;
    let _ = std::fs::remove_file(&mj_path);
    assert_eq!(mst, StatusCode::OK, "MosaicJSON GeoParquet failed: {mjson}");
    assert_eq!(mjson["features"].as_array().unwrap().len(), 5);
    assert_eq!(
        mjson["features"][0]["properties"]["statistics"],
        pq_feats[0]["properties"]["statistics"]
    );

    let zarr_dir = std::env::temp_dir().join(format!("zarr_784_{pid}.zarr"));
    let _ = std::fs::remove_dir_all(&zarr_dir);
    write_synthetic_zarr_v3(&zarr_dir, 32, 32, -122.6, 47.4, 0.4 / 32.0);
    let zurl = zarr_dir.to_string_lossy().to_string();
    let (zbst, zbjson) = get_json(&engine, &format!("/zarr/bounds?url={zurl}&variable=temp")).await;
    assert_eq!(zbst, StatusCode::OK, "Zarr bounds failed: {zbjson}");
    let zb = zbjson["bounds"].as_array().unwrap();
    let zcx = 0.5 * (zb[0].as_f64().unwrap() + zb[2].as_f64().unwrap());
    let zcy = 0.5 * (zb[1].as_f64().unwrap() + zb[3].as_f64().unwrap());
    let zdx = (zb[2].as_f64().unwrap() - zb[0].as_f64().unwrap()) * 0.2;
    let zdy = (zb[3].as_f64().unwrap() - zb[1].as_f64().unwrap()) * 0.2;
    let zpoly = ZoneGeometry::Polygon(vec![vec![
        [zcx - zdx, zcy - zdy],
        [zcx + zdx, zcy - zdy],
        [zcx + zdx, zcy + zdy],
        [zcx - zdx, zcy + zdy],
        [zcx - zdx, zcy - zdy],
    ]]);
    let (zpq_bytes, _) = build_geoparquet(
        &[vec![RowSpec {
            wkb: encode_wkb(&zpoly, true, None),
            bbox: Some([zcx - zdx, zcy - zdy, zcx + zdx, zcy + zdy]),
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
    let zpq_tmp = std::env::temp_dir().join(format!("zarr_zones_784_{pid}.geoparquet"));
    std::fs::write(&zpq_tmp, &zpq_bytes).unwrap();
    let (zst, zfc) = get_json(
        &engine,
        &format!(
            "/zarr/statistics?url={zurl}&variable=temp&zones_url={}&id_field=zone_uuid&return_geometry=false",
            zpq_tmp.display()
        ),
    )
    .await;
    let _ = std::fs::remove_file(&zpq_tmp);
    let _ = std::fs::remove_dir_all(&zarr_dir);
    assert_eq!(zst, StatusCode::OK, "Zarr GeoParquet failed: {zfc}");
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
    let client = reqwest::Client::new();
    let nd_resp = client
        .get(format!(
            "http://{srv_addr}/cog/statistics?url={b4}&zones_url={zones_url}&id_field=parcel_id&return_geometry=false&f=ndjson"
        ))
        .send()
        .await
        .unwrap();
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
        assert_eq!(parsed["statistics"], pq_feats[i]["properties"]["statistics"]);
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
    let (mb_base, mb_tracker) = spawn_range_parquet_server(mb_bytes).await;
    // req 1: suffix tail, req 2: RG0 phase-1 bbox, req 3: RG0 phase-2 geom+props (yields batch 1 -> 200 OK), req 4: RG1 fails!
    mb_tracker.fail_after_nth_range.store(3, Ordering::Relaxed);
    let mb_req = Request::builder()
        .method("GET")
        .uri(format!(
            "/cog/statistics?url={b4}&zones_url={mb_base}/mb.parquet&id_field=parcel_id&return_geometry=false&f=ndjson"
        ))
        .body(Full::new(Bytes::new()))
        .unwrap();
    let mb_resp = handle_request(Arc::clone(&engine), mb_req).await.unwrap();
    assert_eq!(mb_resp.status(), StatusCode::OK);
    let collected = mb_resp.into_body().collect().await;
    assert!(collected.is_err(), "expected mid-stream HTTP failure to abort stream");
    tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    assert_eq!(engine.aimd.snapshot().in_flight, 0);

    // Upstream 403 -> 403 Forbidden
    tracker.return_403.store(true, Ordering::Relaxed);
    let (fst_403, _) = get_json(
        &engine,
        &format!("/cog/statistics?url={b4}&zones_url={base_url}/denied.parquet"),
    )
    .await;
    assert_eq!(fst_403, StatusCode::FORBIDDEN);
    let _ = std::fs::remove_file(&tif_path);
}

#[tokio::test]
async fn geoparquet_projected_crs_auto_resolve_and_v1_file_bbox_pruning() {
    let pid = std::process::id();
    let utm_path = std::env::temp_dir().join(format!("zones_784_utm_{pid}.tif"));
    let (w, h) = (32u32, 32u32);
    let pixels: Vec<f32> = (0..(w * h)).map(|i| 50.0 + (i as f32)).collect();
    write_f32_geotiff(
        &utm_path,
        w,
        h,
        [500_000.0, 4_190_000.0, 502_000.0, 4_192_000.0],
        32610,
        &pixels,
    );
    let utm_tif = utm_path.to_string_lossy().to_string();

    let engine = Arc::new(TileEngine::new(64 * 1024 * 1024));
    let (ist, info) = get_json(&engine, &format!("/cog/bounds?url={utm_tif}")).await;
    assert_eq!(ist, StatusCode::OK);
    let wgs_b = info["bounds"].as_array().unwrap();
    let lon = 0.5 * (wgs_b[0].as_f64().unwrap() + wgs_b[2].as_f64().unwrap());
    let lat = 0.5 * (wgs_b[1].as_f64().unwrap() + wgs_b[3].as_f64().unwrap());
    let crs32610 = cogzilla_proj::CrsModel::from_epsg(32610).unwrap();
    let (ux, uy) = crs32610.from_lonlat_deg(lon, lat);
    let utm_bbox = [ux - 400.0, uy - 400.0, ux + 400.0, uy + 400.0];
    let utm_poly = ZoneGeometry::Polygon(vec![vec![
        [utm_bbox[0], utm_bbox[1]],
        [utm_bbox[2], utm_bbox[1]],
        [utm_bbox[2], utm_bbox[3]],
        [utm_bbox[0], utm_bbox[3]],
        [utm_bbox[0], utm_bbox[1]],
    ]]);

    // GeoParquet 1.0 (no bbox struct columns, projected CRS EPSG:32610 in "geo" PROJJSON)
    let geo_v1_utm = serde_json::json!({
        "version": "1.0.0",
        "primary_column": "geometry",
        "columns": {
            "geometry": {
                "encoding": "WKB",
                "geometry_types": ["Polygon"],
                "crs": {
                    "type": "ProjectedCRS",
                    "name": "WGS 84 / UTM zone 10N",
                    "id": { "authority": "EPSG", "code": 32610 }
                },
                "bbox": utm_bbox
            }
        }
    })
    .to_string();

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
    let utm_tmp = std::env::temp_dir().join(format!("utm_784_{}.parquet", std::process::id()));
    std::fs::write(&utm_tmp, &utm_pq).unwrap();

    // Auto-resolves EPSG:32610 without ?coord_crs=
    let (ust, ufc) = get_json(
        &engine,
        &format!(
            "/cog/statistics?url={utm_tif}&zones_url={}&id_field=utm_id",
            utm_tmp.display()
        ),
    )
    .await;
    assert_eq!(ust, StatusCode::OK, "UTM GeoParquet failed: {ufc}");
    assert_eq!(ufc["features"][0]["id"], 42);
    assert!(ufc["features"][0]["properties"]["statistics"]["b1"]["count"].as_f64().unwrap() > 0.0);

    // GeoParquet 1.0 file-level bbox pruning with disjoint ?bbox= returns 0 features
    let (dst, dfc) = get_json(
        &engine,
        &format!(
            "/cog/statistics?url={utm_tif}&zones_url={}&bbox=0,0,1,1",
            utm_tmp.display()
        ),
    )
    .await;
    let _ = std::fs::remove_file(&utm_tmp);
    let _ = std::fs::remove_file(&utm_path);
    assert_eq!(dst, StatusCode::OK, "{dfc}");
    assert_eq!(dfc["features"].as_array().unwrap().len(), 0);
}
