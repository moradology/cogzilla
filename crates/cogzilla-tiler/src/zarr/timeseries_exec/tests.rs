use super::*;
use crate::context::TilerContext;
use crate::zarr::ZarrOpenOpts;
use cogzilla_io::MemoryByteStore;
use cogzilla_zarr::TemporalSlice;

fn f32_le_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Build a 3D `(time=4, y=4, x=4)` Zarr v2 store with 2 temporal chunks (`chunks=[2,4,4]`).
/// Cell value at `(t, r, c)` is `10 * (t + 1) + c` so left columns (`c in 0..2`) and
/// right columns (`c in 2..4`) have distinct values and means at every timestep.
fn insert_v2_3d_store(mem: &MemoryByteStore, base: &str) {
    let mut b = cogzilla_zarr::fixture::ZarrFixtureBuilder::v2()
        .consolidated(true)
        .coord_f64(
            "time",
            &[0.0, 1.0, 2.0, 3.0],
            json!({"units": "days since 2024-01-01"}),
        )
        .lat_lon_f64(&[3.5, 2.5, 1.5, 0.5], &[0.5, 1.5, 2.5, 3.5])
        .array_meta(
            "temp",
            &[4, 4, 4],
            &[2, 4, 4],
            "<f4",
            &["time", "y", "x"],
            json!("NaN"),
            json!({}),
        );
    for chunk_t in 0..2usize {
        let mut vals = Vec::with_capacity(32);
        for lt in 0..2usize {
            let t = chunk_t * 2 + lt;
            for _r in 0..4usize {
                for c in 0..4usize {
                    vals.push(10.0 * ((t + 1) as f32) + (c as f32));
                }
            }
        }
        b = b.chunk("temp", &[chunk_t, 0, 0], f32_le_bytes(&vals));
    }
    for (k, v) in b.build_files() {
        mem.insert(format!("{base}/{k}"), v);
    }
}

async fn collect_ndjson(out: TimeseriesOutput) -> Vec<Value> {
    let TimeseriesOutput::Ndjson(mut stream) = out else {
        panic!("expected TimeseriesOutput::Ndjson");
    };
    let mut raw = String::new();
    while let Some(chunk) = stream.next().await {
        let bytes = chunk.expect("ndjson chunk");
        raw.push_str(std::str::from_utf8(&bytes).expect("utf8"));
    }
    raw.lines()
        .filter(|l| !l.is_empty())
        .map(|l| serde_json::from_str::<Value>(l).expect("valid json line"))
        .collect()
}

fn build_plan(asset: &crate::zarr::OpenedZarrAsset<MemoryByteStore>) -> Arc<TemporalChunkPlan> {
    let slices: Vec<TemporalSlice> = (0..4)
        .map(|i| TemporalSlice {
            slice_idx: i,
            t_val: i as f64,
            duration_days: 1.0,
            is_last: i == 3,
        })
        .collect();
    Arc::new(
        TemporalChunkPlan::new(&asset.meta, &asset.dims, 0, &[], &slices, None, false)
            .expect("temporal plan"),
    )
}

fn time_labels_partial() -> HashMap<usize, Value> {
    let mut labels = HashMap::new();
    labels.insert(0, json!("2024-01-01T00:00:00Z"));
    labels.insert(1, json!("2024-01-02T00:00:00Z"));
    labels.insert(2, json!("2024-01-03T00:00:00Z"));
    // Intentionally omit index 3 to verify numeric fallback in slice_time_label.
    labels
}

#[test]
fn timeseries_output_debug_and_attach_feature_timeseries() {
    let dbg_json = format!(
        "{:?}",
        TimeseriesOutput::Json {
            body: json!({}),
            content_type: "application/json",
        }
    );
    assert!(dbg_json.contains("application/json"));

    let empty_stream: TimeseriesNdjsonStream = Box::pin(futures_util::stream::empty());
    let dbg_ndjson = format!("{:?}", TimeseriesOutput::Ndjson(empty_stream));
    assert!(dbg_ndjson.contains("Ndjson"));

    #[cfg(feature = "zonal")]
    {
        // return_geometry=false nulls geometry and creates properties when non-object.
        let mut feat = json!({
            "type": "Feature",
            "geometry": { "type": "Point", "coordinates": [0.0, 0.0] },
            "properties": null,
        });
        attach_feature_timeseries(
            feat.as_object_mut().unwrap(),
            "temp",
            "time",
            vec![json!({"index": 0})],
            false,
        );
        assert_eq!(feat["geometry"], Value::Null);
        assert_eq!(feat["properties"]["variable"], json!("temp"));
        assert_eq!(feat["properties"]["dimension"], json!("time"));
        assert_eq!(
            feat["properties"]["timeseries"].as_array().unwrap().len(),
            1
        );

        // return_geometry=true preserves geometry and existing properties.
        let mut feat2 = json!({
            "type": "Feature",
            "geometry": { "type": "Point", "coordinates": [1.0, 2.0] },
            "properties": { "name": "zone-a" },
        });
        attach_feature_timeseries(feat2.as_object_mut().unwrap(), "temp", "time", vec![], true);
        assert_eq!(feat2["geometry"]["type"], json!("Point"));
        assert_eq!(feat2["properties"]["name"], json!("zone-a"));
        assert_eq!(feat2["properties"]["variable"], json!("temp"));
    }
}

async fn open_test_reader(url: &str) -> Arc<crate::zarr::ZarrReader<MemoryByteStore>> {
    let mem = MemoryByteStore::new();
    insert_v2_3d_store(&mem, url);
    let ctx = TilerContext::new(mem, 8 * 1024 * 1024);
    ctx.open_zarr(url, Some("temp"), None, &ZarrOpenOpts::default_pinned())
        .await
        .unwrap()
}

#[tokio::test]
async fn run_point_and_batch_timeseries_json_and_ndjson() {
    let reader = open_test_reader("mem://ts_exec_pts.zarr").await;
    let asset = &reader.asset;
    let sel_var = asset.selected_variable();
    let store: Arc<dyn ZarrStore> = Arc::new(asset.store.clone());
    let plan = build_plan(asset);

    // 1. Single point JSON at (x=0.5 -> c=0, y=3.5 -> r=0): values [10, 20, 30, 40]
    let out = run_point_timeseries(
        Arc::clone(&asset.caches),
        Arc::clone(&store),
        &sel_var,
        &asset.geo,
        Arc::clone(&plan),
        "time".into(),
        time_labels_partial(),
        4,
        0.5,
        3.5,
        None,
        PointResample::Nearest,
        false,
    )
    .await
    .unwrap();
    let TimeseriesOutput::Json { body, content_type } = out else {
        panic!("expected Json");
    };
    assert_eq!(content_type, "application/json");
    assert_eq!(body["variable"], json!("temp"));
    assert_eq!(body["dimension"], json!("time"));
    assert_eq!(body["band_names"], json!(["b1"]));
    assert_eq!(body["coordinates"], json!([0.5, 3.5]));
    let series = body["series"].as_array().unwrap();
    assert_eq!(series.len(), 4);
    assert_eq!(series[0]["time"], json!("2024-01-01T00:00:00Z"));
    assert_eq!(series[3]["time"], json!(3));
    let vals: Vec<f64> = series
        .iter()
        .map(|s| s["value"].as_f64().unwrap())
        .collect();
    assert_eq!(vals, vec![10.0, 20.0, 30.0, 40.0]);

    // 2. Single point NDJSON at (x=3.5 -> c=3, y=0.5 -> r=3): values [13, 23, 33, 43]
    let nd_out = run_point_timeseries(
        Arc::clone(&asset.caches),
        Arc::clone(&store),
        &sel_var,
        &asset.geo,
        Arc::clone(&plan),
        "time".into(),
        time_labels_partial(),
        4,
        3.5,
        0.5,
        None,
        PointResample::Nearest,
        true,
    )
    .await
    .unwrap();
    let mut lines = collect_ndjson(nd_out).await;
    lines.sort_by_key(|v| v["index"].as_u64().unwrap());
    assert_eq!(lines.len(), 4);
    assert_eq!(lines[0]["coordinates"], json!([3.5, 0.5]));
    let nd_vals: Vec<f64> = lines.iter().map(|s| s["value"].as_f64().unwrap()).collect();
    assert_eq!(nd_vals, vec![13.0, 23.0, 33.0, 43.0]);

    // 3. Batch points JSON (two in-bounds + one out-of-bounds)
    let batch_out = run_batch_points_timeseries(
        Arc::clone(&asset.caches),
        Arc::clone(&store),
        &sel_var,
        &asset.geo,
        Arc::clone(&plan),
        "time".into(),
        time_labels_partial(),
        4,
        vec![[0.5, 3.5], [2.5, 1.5], [50.0, 50.0]],
        &[(0.5, 3.5), (2.5, 1.5), (50.0, 50.0)],
        PointResample::Nearest,
        false,
    )
    .await
    .unwrap();
    let TimeseriesOutput::Json { body, content_type } = batch_out else {
        panic!("expected Json");
    };
    assert_eq!(content_type, "application/json");
    let bseries = body["series"].as_array().unwrap();
    assert_eq!(bseries.len(), 4);
    assert_eq!(bseries[0]["values"], json!([10.0, 12.0, Value::Null]));
    assert_eq!(bseries[3]["values"], json!([40.0, 42.0, Value::Null]));

    // 4. Batch points NDJSON
    let batch_nd = run_batch_points_timeseries(
        Arc::clone(&asset.caches),
        Arc::clone(&store),
        &sel_var,
        &asset.geo,
        Arc::clone(&plan),
        "time".into(),
        time_labels_partial(),
        4,
        vec![[0.5, 3.5], [2.5, 1.5]],
        &[(0.5, 3.5), (2.5, 1.5)],
        PointResample::Nearest,
        true,
    )
    .await
    .unwrap();
    let mut blines = collect_ndjson(batch_nd).await;
    blines.sort_by_key(|v| v["index"].as_u64().unwrap());
    assert_eq!(blines.len(), 4);
    assert_eq!(blines[1]["values"], json!([20.0, 22.0]));
}

#[tokio::test]
#[cfg(feature = "zonal")]
async fn run_zones_timeseries_handles_polygon_feature_and_feature_collection_in_json_and_ndjson() {
    let reader = open_test_reader("mem://ts_exec_zones.zarr").await;
    let asset = &reader.asset;
    let sel_var = asset.selected_variable();
    let store: Arc<dyn ZarrStore> = Arc::new(asset.store.clone());
    let plan = build_plan(asset);

    // Left half [0, 2] x [0, 4] covers c in {0, 1} -> mean at t=0 is 10.5
    // Right half [2, 4] x [0, 4] covers c in {2, 3} -> mean at t=0 is 12.5
    let left_poly = json!({
        "type": "Polygon",
        "coordinates": [[[0.0, 0.0], [2.0, 0.0], [2.0, 4.0], [0.0, 4.0], [0.0, 0.0]]]
    });
    let right_poly = json!({
        "type": "Polygon",
        "coordinates": [[[2.0, 0.0], [4.0, 0.0], [4.0, 4.0], [2.0, 4.0], [2.0, 0.0]]]
    });

    // 1. Raw Polygon GeoJSON with return_geometry=false
    let poly_out = run_zones_timeseries(
        Arc::clone(&asset.caches),
        Arc::clone(&store),
        &sel_var,
        &asset.geo,
        None,
        Arc::clone(&plan),
        "time".into(),
        time_labels_partial(),
        4,
        left_poly.clone(),
        false,
        false,
        false,
    )
    .await
    .unwrap();
    let TimeseriesOutput::Json { body, content_type } = poly_out else {
        panic!("expected GeoJSON");
    };
    assert_eq!(content_type, "application/geo+json");
    assert_eq!(body["type"], json!("Feature"));
    assert_eq!(body["geometry"], Value::Null);
    let ts = body["properties"]["timeseries"].as_array().unwrap();
    assert_eq!(ts.len(), 4);
    assert!((ts[0]["statistics"]["b1"]["mean"].as_f64().unwrap() - 10.5).abs() < 1e-6);
    assert!((ts[3]["statistics"]["b1"]["mean"].as_f64().unwrap() - 40.5).abs() < 1e-6);

    // 2. Single Feature GeoJSON with return_geometry=true
    let feature = json!({
        "type": "Feature",
        "geometry": right_poly.clone(),
        "properties": { "zone": "east" }
    });
    let feat_out = run_zones_timeseries(
        Arc::clone(&asset.caches),
        Arc::clone(&store),
        &sel_var,
        &asset.geo,
        None,
        Arc::clone(&plan),
        "time".into(),
        time_labels_partial(),
        4,
        feature,
        false,
        true,
        false,
    )
    .await
    .unwrap();
    let TimeseriesOutput::Json { body, .. } = feat_out else {
        panic!("expected GeoJSON");
    };
    assert_eq!(body["geometry"]["type"], json!("Polygon"));
    assert_eq!(body["properties"]["zone"], json!("east"));
    let ts = body["properties"]["timeseries"].as_array().unwrap();
    assert!((ts[0]["statistics"]["b1"]["mean"].as_f64().unwrap() - 12.5).abs() < 1e-6);

    // 3. Single geometry NDJSON
    let poly_nd = run_zones_timeseries(
        Arc::clone(&asset.caches),
        Arc::clone(&store),
        &sel_var,
        &asset.geo,
        None,
        Arc::clone(&plan),
        "time".into(),
        time_labels_partial(),
        4,
        left_poly.clone(),
        false,
        false,
        true,
    )
    .await
    .unwrap();
    let mut plines = collect_ndjson(poly_nd).await;
    plines.sort_by_key(|v| v["index"].as_u64().unwrap());
    assert_eq!(plines.len(), 4);
    assert!((plines[0]["statistics"]["b1"]["mean"].as_f64().unwrap() - 10.5).abs() < 1e-6);

    // 4. FeatureCollection GeoJSON
    let fc = json!({
        "type": "FeatureCollection",
        "features": [
            { "type": "Feature", "id": "west-1", "geometry": left_poly, "properties": { "side": "W" } },
            { "type": "Feature", "geometry": right_poly, "properties": { "side": "E" } }
        ]
    });
    let fc_out = run_zones_timeseries(
        Arc::clone(&asset.caches),
        Arc::clone(&store),
        &sel_var,
        &asset.geo,
        None,
        Arc::clone(&plan),
        "time".into(),
        time_labels_partial(),
        4,
        fc.clone(),
        false,
        true,
        false,
    )
    .await
    .unwrap();
    let TimeseriesOutput::Json { body, content_type } = fc_out else {
        panic!("expected GeoJSON");
    };
    assert_eq!(content_type, "application/geo+json");
    let feats = body["features"].as_array().unwrap();
    assert_eq!(feats.len(), 2);
    assert_eq!(feats[0]["properties"]["side"], json!("W"));
    assert!(
        (feats[0]["properties"]["timeseries"][0]["statistics"]["b1"]["mean"]
            .as_f64()
            .unwrap()
            - 10.5)
            .abs()
            < 1e-6
    );
    assert!(
        (feats[1]["properties"]["timeseries"][0]["statistics"]["b1"]["mean"]
            .as_f64()
            .unwrap()
            - 12.5)
            .abs()
            < 1e-6
    );

    // 5. FeatureCollection NDJSON (4 slices * 2 features = 8 lines)
    let fc_nd = run_zones_timeseries(
        Arc::clone(&asset.caches),
        Arc::clone(&store),
        &sel_var,
        &asset.geo,
        None,
        Arc::clone(&plan),
        "time".into(),
        time_labels_partial(),
        4,
        fc,
        false,
        false,
        true,
    )
    .await
    .unwrap();
    let flines = collect_ndjson(fc_nd).await;
    assert_eq!(flines.len(), 8);
    let f0_t0 = flines
        .iter()
        .find(|l| l["index"] == json!(0) && l["feature_index"] == json!(0))
        .unwrap();
    assert_eq!(f0_t0["id"], json!("west-1"));
    assert_eq!(f0_t0["properties"]["side"], json!("W"));
    assert!((f0_t0["statistics"]["b1"]["mean"].as_f64().unwrap() - 10.5).abs() < 1e-6);

    let f1_t0 = flines
        .iter()
        .find(|l| l["index"] == json!(0) && l["feature_index"] == json!(1))
        .unwrap();
    assert!(f1_t0.get("id").is_none());
    assert_eq!(f1_t0["properties"]["side"], json!("E"));
    assert!((f1_t0["statistics"]["b1"]["mean"].as_f64().unwrap() - 12.5).abs() < 1e-6);
}

#[tokio::test]
async fn ndjson_json_parity_empty_chunks_and_working_mem_lease() {
    use std::sync::atomic::Ordering;

    let reader = open_test_reader("mem://ts_exec_invariants.zarr").await;
    let asset = &reader.asset;
    let sel_var = asset.selected_variable();
    let store: Arc<dyn ZarrStore> = Arc::new(asset.store.clone());
    let plan = build_plan(asset);

    // 1. JSON vs NDJSON parity + slab metrics on identical batch points (with OOB point).
    let json_caches = Arc::new(ZarrCaches::new());
    let nd_caches = Arc::new(ZarrCaches::new());
    let pts = [(0.5, 3.5), (2.5, 1.5), (50.0, 50.0)];
    let raw_pts = vec![[0.5, 3.5], [2.5, 1.5], [50.0, 50.0]];
    let run_parity = |caches: &Arc<ZarrCaches>, ndjson: bool| {
        run_batch_points_timeseries(
            Arc::clone(caches),
            Arc::clone(&store),
            &sel_var,
            &asset.geo,
            Arc::clone(&plan),
            "time".into(),
            time_labels_partial(),
            4,
            raw_pts.clone(),
            &pts,
            PointResample::Nearest,
            ndjson,
        )
    };
    let TimeseriesOutput::Json { body: j_body, .. } =
        run_parity(&json_caches, false).await.unwrap()
    else {
        panic!("expected Json");
    };
    let nd_out = run_parity(&nd_caches, true).await.unwrap();
    let nd_lines = collect_ndjson(nd_out).await;
    let j_rows = j_body["series"].as_array().unwrap();
    assert_eq!(nd_lines.len(), j_rows.len());
    for (j_row, nd_row) in j_rows.iter().zip(nd_lines.iter()) {
        assert_eq!(nd_row["index"], j_row["index"]);
        assert_eq!(nd_row["time"], j_row["time"]);
        assert_eq!(nd_row["coordinates"], j_body["coordinates"]);
        assert_eq!(nd_row["values"], j_row["values"]);
    }
    // 2 temporal chunks * (2 * 4 * 4 * 4 bytes/f32) = 256 decoded bytes, 0 holes.
    for c in [&json_caches, &nd_caches] {
        assert_eq!(c.metrics.chunks_fetched.load(Ordering::Relaxed), 2);
        assert_eq!(c.metrics.chunk_holes.load(Ordering::Relaxed), 0);
        assert_eq!(c.metrics.bytes_decoded.load(Ordering::Relaxed), 256);
    }

    // 2. Empty active_chunks: all-outside batch points, nonempty all-outside FeatureCollection,
    //    and empty FeatureCollection produce exact rows with zero chunk fetches.
    let empty_caches = Arc::new(ZarrCaches::new());
    let oob_nd = run_batch_points_timeseries(
        Arc::clone(&empty_caches),
        Arc::clone(&store),
        &sel_var,
        &asset.geo,
        Arc::clone(&plan),
        "time".into(),
        time_labels_partial(),
        4,
        vec![[50.0, 50.0], [-50.0, -50.0]],
        &[(50.0, 50.0), (-50.0, -50.0)],
        PointResample::Nearest,
        true,
    )
    .await
    .unwrap();
    let oob_lines = collect_ndjson(oob_nd).await;
    assert_eq!(oob_lines.len(), 4);
    assert!(
        oob_lines
            .iter()
            .all(|l| l["values"] == json!([Value::Null, Value::Null]))
    );
    #[cfg(feature = "zonal")]
    {
        let outside_poly = json!({
            "type": "Polygon",
            "coordinates": [[[50.0, 50.0], [51.0, 50.0], [51.0, 51.0], [50.0, 51.0], [50.0, 50.0]]]
        });
        let outside_fc = json!({
            "type": "FeatureCollection",
            "features": [
                { "type": "Feature", "id": "oob-0", "geometry": outside_poly.clone(), "properties": {} },
                { "type": "Feature", "id": "oob-1", "geometry": outside_poly, "properties": {} }
            ]
        });
        let run_empty_zones = |fc: Value| {
            run_zones_timeseries(
                Arc::clone(&empty_caches),
                Arc::clone(&store),
                &sel_var,
                &asset.geo,
                None,
                Arc::clone(&plan),
                "time".into(),
                time_labels_partial(),
                4,
                fc,
                false,
                false,
                true,
            )
        };
        let outside_fc_nd = run_empty_zones(outside_fc).await.unwrap();
        let outside_fc_lines = collect_ndjson(outside_fc_nd).await;
        assert_eq!(outside_fc_lines.len(), 8);
        assert!(
            outside_fc_lines
                .iter()
                .all(|l| l["statistics"]["b1"]["count"].as_u64() == Some(0))
        );
        let empty_fc = json!({ "type": "FeatureCollection", "features": [] });
        let empty_fc_nd = run_empty_zones(empty_fc).await.unwrap();
        assert!(collect_ndjson(empty_fc_nd).await.is_empty());
        assert_eq!(
            empty_caches.metrics.chunks_fetched.load(Ordering::Relaxed),
            0
        );
        assert_eq!(
            empty_caches.metrics.bytes_decoded.load(Ordering::Relaxed),
            0
        );

        // 3. Working-memory lease is held across NDJSON stream until dropped (early or unpolled).
        //    Use a 512x512 grid (> 8 MiB WORKING_MEM_RESERVE_THRESHOLD) backed by an empty store.
        let (w, h) = (512usize, 512usize);
        let big_meta = cogzilla_zarr::ArrayMeta::from_v2_value(
            &json!({
                "zarr_format": 2, "shape": [2, h, w], "chunks": [1, 256, 256],
                "dtype": "<f4", "compressor": null, "fill_value": "NaN", "order": "C", "filters": null
            }),
            Some(&json!({ "_ARRAY_DIMENSIONS": ["time", "y", "x"] })),
        )
        .unwrap();
        let big_dims = cogzilla_zarr::ArrangedDims {
            rank: 3,
            x_axis: 2,
            y_axis: 1,
            x_name: Some("x".into()),
            y_name: Some("y".into()),
            non_spatial: vec![cogzilla_zarr::NonSpatialAxis {
                axis: 0,
                name: Some("time".into()),
                len: 2,
            }],
        };
        let big_geo = ZarrGeo {
            crs: cogzilla_zarr::ZarrCrs {
                model: CrsModel::WGS84,
                epsg: Some(4326),
                description: "EPSG:4326".into(),
            },
            grid: cogzilla_zarr::ZarrGrid::Regular(cogzilla_raster::Affine2D {
                a: 1.0 / (w as f64),
                b: 0.0,
                c: 0.0,
                d: 0.0,
                e: -1.0 / (h as f64),
                f: 1.0,
            }),
            width: w as u32,
            height: h as u32,
            bounds: [0.0, 0.0, 1.0, 1.0],
            x_dim: "x".into(),
            y_dim: "y".into(),
            lon_0_360: false,
            lon_wrap_shift: 0,
        };
        let big_sel = SelectedVariable {
            name: "temp".into(),
            store_prefix: "temp".into(),
            meta: &big_meta,
            dims: big_dims.clone(),
            valid_min: None,
            valid_max: None,
        };
        let big_slices = vec![
            TemporalSlice {
                slice_idx: 0,
                t_val: 0.0,
                duration_days: 1.0,
                is_last: false,
            },
            TemporalSlice {
                slice_idx: 1,
                t_val: 1.0,
                duration_days: 1.0,
                is_last: true,
            },
        ];
        let big_plan = Arc::new(
            TemporalChunkPlan::new(&big_meta, &big_dims, 0, &[], &big_slices, None, false).unwrap(),
        );
        let empty_store: Arc<dyn ZarrStore> = Arc::new(cogzilla_zarr::MemoryStore::new());
        let budget = Arc::new(cogzilla_rt::WorkingMemoryBudget::new(32 * 1024 * 1024));
        let lease_caches = Arc::new(ZarrCaches::new().with_working_mem(Arc::clone(&budget)));
        let unit_poly = json!({
            "type": "Polygon",
            "coordinates": [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]]
        });
        let run_lease_stream = || {
            run_zones_timeseries(
                Arc::clone(&lease_caches),
                Arc::clone(&empty_store),
                &big_sel,
                &big_geo,
                None,
                Arc::clone(&big_plan),
                "time".into(),
                HashMap::new(),
                2,
                unit_poly.clone(),
                false,
                false,
                true,
            )
        };
        let TimeseriesOutput::Ndjson(mut stream) = run_lease_stream().await.unwrap() else {
            panic!("expected Ndjson");
        };
        let held_before_poll = budget.snapshot().live_bytes;
        assert!(
            held_before_poll > 0,
            "NDJSON stream must hold working_mem lease before first poll"
        );
        assert!(stream.next().await.expect("first slab").is_ok());
        assert_eq!(
            budget.snapshot().live_bytes,
            held_before_poll,
            "NDJSON stream must retain working_mem lease across slabs"
        );
        drop(stream);
        assert_eq!(budget.snapshot().live_bytes, 0);

        // Unpolled NDJSON stream also releases lease cleanly on drop.
        let unpolled = run_lease_stream().await.unwrap();
        assert_eq!(budget.snapshot().live_bytes, held_before_poll);
        drop(unpolled);
        assert_eq!(budget.snapshot().live_bytes, 0);
    }
}

#[test]
fn buffered_timeseries_cell_cap_rejects_oversize_and_allows_boundary() {
    assert!(check_timeseries_cells(8_760, 100_000).is_err());
    assert!(matches!(
        check_timeseries_cells(usize::MAX, 2),
        Err(TilerError::LimitExceeded(_))
    ));
    assert!(check_timeseries_cells(MAX_TIMESERIES_CELLS, 1).is_ok());
    assert!(check_timeseries_cells(MAX_TIMESERIES_CELLS + 1, 1).is_err());
    assert!(check_timeseries_cells(100, 0).is_ok());
}
