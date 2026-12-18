use super::*;
use cogzilla_zarr::{
    MemoryStore, TemporalSlabSlice, ZarrHierarchy, fixture::ZarrFixtureBuilder, resolve_geo,
    select_variable,
};

/// Build a 3D `(time=3, y=4, x=4)` Zarr v3 store with chunk shape `(2, 2, 2)`,
/// covering WGS84 lon `[0.0, 4.0]` (x centers 0.5..3.5) and lat `[0.0, 4.0]` (y centers 3.5..0.5).
/// Pixel `(t, row, col)` has value `(t + 1) * 100 + row * 10 + col` as `f32`, except
/// `(t=1, row=0, col=0)` which is `-9999.0` (the `_FillValue` nodata).
fn build_3d_zarr_v3_store() -> MemoryStore {
    let mut b = ZarrFixtureBuilder::v3()
        .array_meta(
            "temp",
            &[3, 4, 4],
            &[2, 2, 2],
            "float32",
            &["time", "y", "x"],
            json!(-9999.0),
            json!({"_FillValue": -9999.0}),
        )
        .coord_f64("time", &[0.0, 1.0, 2.0], json!({}))
        .lat_lon_f64(&[3.5, 2.5, 1.5, 0.5], &[0.5, 1.5, 2.5, 3.5]);

    // Write all 2 * 2 * 2 = 8 chunks (tz in 0..2, ty in 0..2, tx in 0..2).
    for tz in 0usize..2 {
        for ty in 0usize..2 {
            for tx in 0usize..2 {
                let buf = f32_chunk_2x2x2(|lt, ly, lx| {
                    let (t, row, col) = (tz * 2 + lt, ty * 2 + ly, tx * 2 + lx);
                    if t >= 3 || (t == 1 && row == 0 && col == 0) {
                        -9999.0
                    } else {
                        ((t + 1) * 100 + row * 10 + col) as f32
                    }
                });
                b = b.chunk("temp", &[tz, ty, tx], buf);
            }
        }
    }
    b.build_memory()
}

fn f32_chunk_2x2x2(mut f: impl FnMut(usize, usize, usize) -> f32) -> Vec<u8> {
    let mut buf = Vec::with_capacity(2 * 2 * 2 * 4);
    for lt in 0..2 {
        for ly in 0..2 {
            for lx in 0..2 {
                buf.extend_from_slice(&f(lt, ly, lx).to_le_bytes());
            }
        }
    }
    buf
}

fn make_resolved_temporal_axis() -> ResolvedTemporalAxis {
    let mut time_labels = HashMap::new();
    time_labels.insert(0, json!("2024-01-01T00:00:00Z"));
    time_labels.insert(1, json!("2024-01-02T00:00:00Z"));
    // Intentionally omit index 2 to exercise numeric slice_idx fallback.
    ResolvedTemporalAxis {
        time_axis: 0,
        time_dim_name: "time".to_string(),
        pinned: Vec::new(),
        raw_slices: vec![(0, 0.0), (1, 1.0), (2, 2.0)],
        time_labels,
        cf_time: None,
    }
}

fn poly_geojson(minx: f64, miny: f64, maxx: f64, maxy: f64) -> Value {
    json!({
        "type": "Polygon",
        "coordinates": [[
            [minx, miny],
            [maxx, miny],
            [maxx, maxy],
            [minx, maxy],
            [minx, miny]
        ]]
    })
}

#[test]
fn slice_time_label_and_f64_to_json_handle_present_missing_and_non_finite() {
    let mut labels = HashMap::new();
    labels.insert(0, json!("2024-01-01"));
    labels.insert(3, json!(1704067200));
    assert_eq!(slice_time_label(&labels, 0), json!("2024-01-01"));
    assert_eq!(slice_time_label(&labels, 3), json!(1704067200));
    assert_eq!(slice_time_label(&labels, 7), json!(7));

    assert_eq!(f64_to_json(0.0), json!(0.0));
    assert_eq!(f64_to_json(-42.5), json!(-42.5));
    assert_eq!(f64_to_json(f64::NAN), Value::Null);
    assert_eq!(f64_to_json(f64::INFINITY), Value::Null);
    assert_eq!(f64_to_json(f64::NEG_INFINITY), Value::Null);
}

#[test]
fn is_points_geojson_classifies_all_geojson_variants() {
    // Bare coordinates object without "type"
    assert!(is_points_geojson(&json!({"coordinates": [1.0, 2.0]})));
    // Point & MultiPoint
    assert!(is_points_geojson(
        &json!({"type": "Point", "coordinates": [1.0, 2.0]})
    ));
    assert!(is_points_geojson(
        &json!({"type": "MultiPoint", "coordinates": [[1.0, 2.0], [3.0, 4.0]]})
    ));
    // Feature wrapping Point / MultiPoint vs Polygon / missing geometry
    assert!(is_points_geojson(&json!({
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [0.0, 0.0]}
    })));
    assert!(is_points_geojson(&json!({
        "type": "Feature",
        "geometry": {"type": "MultiPoint", "coordinates": [[0.0, 0.0]]}
    })));
    assert!(!is_points_geojson(&json!({
        "type": "Feature",
        "geometry": poly_geojson(0.0, 0.0, 1.0, 1.0)
    })));
    assert!(!is_points_geojson(&json!({"type": "Feature"})));

    // FeatureCollection: all points (Feature-wrapped and bare) -> true
    assert!(is_points_geojson(&json!({
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [0.0, 0.0]}},
            {"type": "MultiPoint", "coordinates": [[1.0, 1.0]]}
        ]
    })));
    // FeatureCollection: empty or mixed with Polygon -> false
    assert!(!is_points_geojson(&json!({
        "type": "FeatureCollection",
        "features": []
    })));
    assert!(!is_points_geojson(&json!({
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [0.0, 0.0]}},
            {"type": "Feature", "geometry": poly_geojson(0.0, 0.0, 1.0, 1.0)}
        ]
    })));

    // Non-point geometries and arbitrary values
    assert!(!is_points_geojson(&poly_geojson(0.0, 0.0, 1.0, 1.0)));
    assert!(!is_points_geojson(
        &json!({"type": "LineString", "coordinates": [[0.0, 0.0], [1.0, 1.0]]})
    ));
    assert!(!is_points_geojson(&json!({})));
    assert!(!is_points_geojson(&Value::Null));
}

#[tokio::test]
async fn build_timeseries_plan_succeeds_and_rejects_empty_slices() {
    let store = build_3d_zarr_v3_store();
    let hier = ZarrHierarchy::open(&store).await.unwrap();
    let sel_var = select_variable(&hier, None, Some("temp")).unwrap();
    let resolved = make_resolved_temporal_axis();

    let plan = build_timeseries_plan(sel_var.meta, &sel_var.dims, &resolved, Some(-8888.0), false)
        .expect("valid plan");
    assert_eq!(plan.time_axis, 0);
    assert_eq!(plan.effective_chunk_shape, vec![2, 2, 2]);
    let chunk = f32_chunk_2x2x2(|_, y, x| [[-9999.0, 42.0], [-8888.0, 43.0]][y][x]);
    assert!(plan.decode_sample(&chunk, 0, 0, 0).is_nan());
    assert!(plan.decode_sample(&chunk, 0, 1, 0).is_nan());
    assert_eq!(plan.decode_sample(&chunk, 0, 0, 1), 42.0);

    // Empty raw_slices must fail normalization
    let mut empty_resolved = resolved.clone();
    empty_resolved.raw_slices.clear();
    assert!(
        build_timeseries_plan(sel_var.meta, &sel_var.dims, &empty_resolved, None, false).is_err()
    );
}

#[cfg(feature = "zonal")]
#[tokio::test]
async fn prepare_slots_and_eval_zone_slice_stats_dedup_chunks_and_handle_empty_or_missing() {
    let store = build_3d_zarr_v3_store();
    let hier = ZarrHierarchy::open(&store).await.unwrap();
    let group = hier.group(None).unwrap();
    let sel_var = select_variable(&hier, None, Some("temp")).unwrap();
    let geo = resolve_geo(&store, &group, sel_var.meta).await.unwrap();
    let resolved = make_resolved_temporal_axis();
    let plan = build_timeseries_plan(sel_var.meta, &sel_var.dims, &resolved, Some(-9999.0), false)
        .unwrap();

    let mut active_map = BTreeMap::new();
    let mut active_chunks = Vec::new();

    // Two polygons both inside chunk (0, 0) covering [0..2, 2..4]
    let f1 = prepare_feature_slots(
        &ZarrFeatureSlotParams {
            meta: sel_var.meta,
            sel_var: &sel_var,
            geo: &geo,
            geojson: &poly_geojson(0.0, 2.0, 2.0, 4.0),
            coord_crs_model: None,
            area_weighted: false,
            empty_if_outside: false,
            tile_w: 2,
            tile_h: 2,
        },
        &mut active_map,
        &mut active_chunks,
    )
    .unwrap();
    assert!(!f1.is_empty);
    assert_eq!(active_chunks, vec![(0, 0)]);

    let f2 = prepare_feature_slots(
        &ZarrFeatureSlotParams {
            meta: sel_var.meta,
            sel_var: &sel_var,
            geo: &geo,
            geojson: &poly_geojson(0.0, 3.0, 1.0, 4.0),
            coord_crs_model: None,
            area_weighted: false,
            empty_if_outside: false,
            tile_w: 2,
            tile_h: 2,
        },
        &mut active_map,
        &mut active_chunks,
    )
    .unwrap();
    assert!(!f2.is_empty);
    // Chunk (0, 0) was reused without duplicating!
    assert_eq!(active_chunks, vec![(0, 0)]);
    assert_eq!(f2.slots[0].0, 0);

    // Outside polygon with empty_if_outside = true -> is_empty: true
    let outside_ok = prepare_feature_slots(
        &ZarrFeatureSlotParams {
            meta: sel_var.meta,
            sel_var: &sel_var,
            geo: &geo,
            geojson: &poly_geojson(50.0, 50.0, 51.0, 51.0),
            coord_crs_model: None,
            area_weighted: false,
            empty_if_outside: true,
            tile_w: 2,
            tile_h: 2,
        },
        &mut active_map,
        &mut active_chunks,
    )
    .unwrap();
    assert!(outside_ok.is_empty);
    assert!(outside_ok.slots.is_empty());

    // Outside polygon with empty_if_outside = false -> NotFound
    let outside_err = prepare_feature_slots(
        &ZarrFeatureSlotParams {
            meta: sel_var.meta,
            sel_var: &sel_var,
            geo: &geo,
            geojson: &poly_geojson(50.0, 50.0, 51.0, 51.0),
            coord_crs_model: None,
            area_weighted: false,
            empty_if_outside: false,
            tile_w: 2,
            tile_h: 2,
        },
        &mut active_map,
        &mut active_chunks,
    );
    assert!(matches!(outside_err, Err(TilerError::OutOfBounds(_))));

    // Invalid GeoJSON -> BadRequest
    let bad_gj = prepare_feature_slots(
        &ZarrFeatureSlotParams {
            meta: sel_var.meta,
            sel_var: &sel_var,
            geo: &geo,
            geojson: &json!({"type": "NotAGeometry"}),
            coord_crs_model: None,
            area_weighted: false,
            empty_if_outside: true,
            tile_w: 2,
            tile_h: 2,
        },
        &mut active_map,
        &mut active_chunks,
    );
    assert!(matches!(bad_gj, Err(TilerError::BadRequest(_))));

    // Evaluate stats against a synthetic slab with missing chunk (None) vs populated chunk
    let mut acc = StreamingZonalAcc::new(cogzilla_zonal::GeomKind::Polygon);
    let empty_slab = TimeseriesTzSlab {
        tz_pos: 0,
        tz: 0,
        slices: vec![TemporalSlabSlice {
            slice_idx: 0,
            lz: 0,
            t_val: 0.0,
            duration_days: 1.0,
            is_last: true,
        }],
        chunks: vec![None],
    };
    let empty_feat_stats =
        eval_zone_slice_stats(&outside_ok, &empty_slab, &plan, 0, "temp", &mut acc);
    assert_eq!(empty_feat_stats["count"].as_u64(), Some(0));

    let missing_chunk_stats = eval_zone_slice_stats(&f1, &empty_slab, &plan, 0, "temp", &mut acc);
    assert_eq!(missing_chunk_stats["count"].as_u64(), Some(0));

    // Populate chunk (0, 0) at tz=0 with [100, 101, 110, 111] at lz=0
    let chunk_bytes = store.get("temp/c/0/0/0").await.unwrap().unwrap().to_vec();
    let pop_slab = TimeseriesTzSlab {
        tz_pos: 0,
        tz: 0,
        slices: vec![TemporalSlabSlice {
            slice_idx: 0,
            lz: 0,
            t_val: 0.0,
            duration_days: 1.0,
            is_last: true,
        }],
        chunks: vec![Some(chunk_bytes)],
    };
    let pop_stats = eval_zone_slice_stats(&f1, &pop_slab, &plan, 0, "temp", &mut acc);
    assert_eq!(pop_stats["count"].as_f64(), Some(4.0));
    assert_eq!(pop_stats["min"].as_f64(), Some(100.0));
    assert_eq!(pop_stats["max"].as_f64(), Some(111.0));
    assert_eq!(pop_stats["sum"].as_f64(), Some(422.0));
}

#[tokio::test]
async fn prepared_point_timeseries_handles_single_batch_crs_errors_and_eval() {
    let store = build_3d_zarr_v3_store();
    let hier = ZarrHierarchy::open(&store).await.unwrap();
    let group = hier.group(None).unwrap();
    let sel_var = select_variable(&hier, None, Some("temp")).unwrap();
    let geo = resolve_geo(&store, &group, sel_var.meta).await.unwrap();
    let resolved = make_resolved_temporal_axis();
    let plan = build_timeseries_plan(sel_var.meta, &sel_var.dims, &resolved, Some(-9999.0), false)
        .unwrap();

    // Single point at pixel center (col=0, row=0) -> lon=0.5, lat=3.5
    let single = PreparedPointTimeseries::prepare_single(
        sel_var.meta,
        &sel_var.dims,
        &geo,
        0.5,
        3.5,
        None,
        PointResample::Nearest,
    )
    .unwrap();
    assert_eq!(single.active_chunks, vec![(0, 0)]);
    assert_eq!(single.chunk_to_slot.get(&(0, 0)), Some(&0));

    // Single point via EPSG:3857 reprojection
    let (mx, my) = CrsModel::WEB_MERCATOR.from_lonlat_deg_raw(0.5, 3.5);
    let single_3857 = PreparedPointTimeseries::prepare_single(
        sel_var.meta,
        &sel_var.dims,
        &geo,
        mx,
        my,
        Some(3857),
        PointResample::Nearest,
    )
    .unwrap();
    assert_eq!(single_3857.active_chunks, vec![(0, 0)]);

    // Invalid EPSG -> BadRequest
    assert!(matches!(
        PreparedPointTimeseries::prepare_single(
            sel_var.meta,
            &sel_var.dims,
            &geo,
            0.5,
            3.5,
            Some(65534),
            PointResample::Nearest,
        ),
        Err(TilerError::BadRequest(_))
    ));

    // Out-of-bounds point & non-finite longitude -> NotFound
    assert!(matches!(
        PreparedPointTimeseries::prepare_single(
            sel_var.meta,
            &sel_var.dims,
            &geo,
            50.0,
            50.0,
            None,
            PointResample::Nearest,
        ),
        Err(TilerError::OutOfBounds(_))
    ));
    assert!(matches!(
        PreparedPointTimeseries::prepare_single(
            sel_var.meta,
            &sel_var.dims,
            &geo,
            f64::NAN,
            3.5,
            None,
            PointResample::Nearest,
        ),
        Err(TilerError::OutOfBounds(_))
    ));

    // Batch with in-bounds + out-of-bounds + bilinear midpoint
    let batch = PreparedPointTimeseries::prepare_batch(
        sel_var.meta,
        &sel_var.dims,
        &geo,
        &[(0.5, 3.5), (1.0, 3.0), (99.0, 99.0)],
        PointResample::Bilinear,
    )
    .unwrap();
    assert!(batch.pixel_coords[0].is_some());
    assert!(batch.pixel_coords[1].is_some());
    assert!(batch.pixel_coords[2].is_none());

    let chunk_00 = store.get("temp/c/0/0/0").await.unwrap().unwrap().to_vec();
    let slab = TimeseriesTzSlab {
        tz_pos: 0,
        tz: 0,
        slices: vec![TemporalSlabSlice {
            slice_idx: 0,
            lz: 0,
            t_val: 0.0,
            duration_days: 1.0,
            is_last: false,
        }],
        chunks: vec![Some(chunk_00)],
    };
    assert_eq!(single.eval_single_json(&slab, &plan, 0), json!(100.0));
    // At lz=1, pixel (0,0) is nodata (-9999.0) -> null
    assert_eq!(single.eval_single_json(&slab, &plan, 1), Value::Null);

    let batch_vals = batch.eval_batch_json(&slab, &plan, 0);
    assert_eq!(batch_vals.len(), 3);
    assert_eq!(batch_vals[0], json!(100.0));
    // Midpoint of (100, 101, 110, 111) = 105.5
    assert!((batch_vals[1].as_f64().unwrap() - 105.5).abs() < 1e-6);
    assert_eq!(batch_vals[2], Value::Null);

    // Missing chunk yields null
    let missing_slab = TimeseriesTzSlab {
        tz_pos: 0,
        tz: 0,
        slices: Vec::new(),
        chunks: vec![None],
    };
    assert_eq!(
        single.eval_single_json(&missing_slab, &plan, 0),
        Value::Null
    );
}

#[cfg(feature = "zonal")]
#[tokio::test]
async fn prepared_zones_timeseries_handles_single_feature_and_feature_collection() {
    let store = build_3d_zarr_v3_store();
    let hier = ZarrHierarchy::open(&store).await.unwrap();
    let group = hier.group(None).unwrap();
    let sel_var = select_variable(&hier, None, Some("temp")).unwrap();
    let geo = resolve_geo(&store, &group, sel_var.meta).await.unwrap();
    let resolved = make_resolved_temporal_axis();
    let plan = build_timeseries_plan(sel_var.meta, &sel_var.dims, &resolved, Some(-9999.0), false)
        .unwrap();

    // Single polygon (not FeatureCollection)
    let single = PreparedZonesTimeseries::prepare(
        &sel_var,
        &geo,
        &plan,
        &poly_geojson(0.0, 2.0, 2.0, 4.0),
        None,
        false,
        None,
    )
    .unwrap();
    assert!(!single.is_fc);
    assert_eq!(single.features_slots.len(), 1);
    assert!(single.fc_meta.is_empty());
    assert_eq!(single.active_chunks, vec![(0, 0)]);

    // FeatureCollection with 2 in-bounds (one sharing chunk) + 1 outside feature
    let fc = json!({
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "id": "z1",
                "properties": {"name": "top-left"},
                "geometry": poly_geojson(0.0, 2.0, 2.0, 4.0)
            },
            {
                "type": "Feature",
                "geometry": poly_geojson(2.0, 0.0, 4.0, 2.0)
            },
            {
                "type": "Feature",
                "id": 99,
                "properties": {"name": "outside"},
                "geometry": poly_geojson(50.0, 50.0, 51.0, 51.0)
            }
        ]
    });
    let prep_fc =
        PreparedZonesTimeseries::prepare(&sel_var, &geo, &plan, &fc, None, false, None).unwrap();
    assert!(prep_fc.is_fc);
    assert_eq!(prep_fc.features_slots.len(), 3);
    assert!(!prep_fc.features_slots[0].is_empty);
    assert!(!prep_fc.features_slots[1].is_empty);
    assert!(prep_fc.features_slots[2].is_empty);
    assert_eq!(prep_fc.active_chunks, vec![(0, 0), (1, 1)]);
    assert_eq!(
        prep_fc.fc_meta[0],
        (Some(json!("z1")), json!({"name": "top-left"}))
    );
    assert_eq!(prep_fc.fc_meta[1], (None, json!({})));
    assert_eq!(
        prep_fc.fc_meta[2],
        (Some(json!(99)), json!({"name": "outside"}))
    );

    // FeatureCollection missing 'features' -> BadRequest
    let bad_fc = json!({"type": "FeatureCollection"});
    assert!(matches!(
        PreparedZonesTimeseries::prepare(&sel_var, &geo, &plan, &bad_fc, None, false, None),
        Err(TilerError::BadRequest(_))
    ));
}

#[cfg(feature = "zonal")]
#[test]
fn prepared_zones_timeseries_enforces_working_mem_and_holds_lease_1904() {
    use cogzilla_raster::Affine2D;
    use cogzilla_rt::{WorkError, WorkingMemoryBudget};
    use cogzilla_zarr::{ZarrCrs, ZarrGrid};

    let (w, h) = (512usize, 512usize);
    let meta = ArrayMeta::from_v2_value(
        &json!({
            "zarr_format": 2,
            "shape": [2, h, w],
            "chunks": [1, 256, 256],
            "dtype": "<f4",
            "compressor": null,
            "fill_value": "NaN",
            "order": "C",
            "filters": null
        }),
        Some(&json!({ "_ARRAY_DIMENSIONS": ["time", "y", "x"] })),
    )
    .unwrap();
    let dims = ArrangedDims {
        rank: 3,
        x_axis: 2,
        y_axis: 1,
        x_name: Some("x".to_string()),
        y_name: Some("y".to_string()),
        non_spatial: vec![cogzilla_zarr::NonSpatialAxis {
            axis: 0,
            name: Some("time".to_string()),
            len: 2,
        }],
    };
    let geo = ZarrGeo {
        crs: ZarrCrs {
            model: CrsModel::WGS84,
            epsg: Some(4326),
            description: "EPSG:4326".to_string(),
        },
        grid: ZarrGrid::Regular(Affine2D {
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
        x_dim: "x".to_string(),
        y_dim: "y".to_string(),
        lon_0_360: false,
        lon_wrap_shift: 0,
    };
    let sel_var = SelectedVariable {
        name: "temp".to_string(),
        store_prefix: "temp".to_string(),
        meta: &meta,
        dims: dims.clone(),
        valid_min: None,
        valid_max: None,
    };
    let resolved = ResolvedTemporalAxis {
        time_axis: 0,
        time_dim_name: "time".to_string(),
        pinned: Vec::new(),
        raw_slices: vec![(0, 0.0), (1, 1.0)],
        time_labels: HashMap::new(),
        cf_time: None,
    };
    let plan = build_timeseries_plan(&meta, &dims, &resolved, None, false).unwrap();
    let poly = poly_geojson(0.0, 0.0, 1.0, 1.0);

    let expected_retained =
        (w * h * std::mem::size_of::<crate::zarr::zonal::ZoneChunkPixel>()) as u64;
    assert!(expected_retained >= 12 * 1024 * 1024);

    // 1. Over-budget (10 MiB fits 6 MiB rasterization but NOT the ~14 MiB retained ZoneChunkPixel list) -> TooLarge.
    let tight = Arc::new(WorkingMemoryBudget::new(10 * 1024 * 1024));
    let err =
        PreparedZonesTimeseries::prepare(&sel_var, &geo, &plan, &poly, None, false, Some(&tight))
            .unwrap_err();
    assert!(
        matches!(err, TilerError::Work(WorkError::TooLarge { .. })),
        "expected WorkError::TooLarge, got {err:?}"
    );
    assert_eq!(tight.snapshot().live_bytes, 0);

    // 2. Generous budget succeeds and holds the retained ZoneChunkPixel lease until dropped.
    let generous = Arc::new(WorkingMemoryBudget::new(32 * 1024 * 1024));
    let prepared = PreparedZonesTimeseries::prepare(
        &sel_var,
        &geo,
        &plan,
        &poly,
        None,
        false,
        Some(&generous),
    )
    .unwrap();
    assert_eq!(
        generous.snapshot().live_bytes,
        expected_retained,
        "PreparedZonesTimeseries must retain the ZoneChunkPixel lease while alive"
    );
    drop(prepared);
    assert_eq!(generous.snapshot().live_bytes, 0);

    // 3. Multi-feature FeatureCollection where each feature fits singly (~16 MiB peak <= 24 MiB)
    //    but 2 features cumulatively exceed the 24 MiB budget (~30 MiB) -> TooLarge (413), not Busy (503).
    let fc_two = json!({
        "type": "FeatureCollection",
        "features": [
            { "type": "Feature", "id": 1, "properties": {}, "geometry": poly.clone() },
            { "type": "Feature", "id": 2, "properties": {}, "geometry": poly }
        ]
    });
    let mid_budget = Arc::new(WorkingMemoryBudget::new(24 * 1024 * 1024));
    let err_fc = PreparedZonesTimeseries::prepare(
        &sel_var,
        &geo,
        &plan,
        &fc_two,
        None,
        false,
        Some(&mid_budget),
    )
    .unwrap_err();
    assert!(
        matches!(err_fc, TilerError::Work(WorkError::TooLarge { .. })),
        "expected WorkError::TooLarge (not Busy) for oversized multi-feature collection, got {err_fc:?}"
    );
    assert_eq!(mid_budget.snapshot().live_bytes, 0);

    // 4. PreparedZonesTimeseries::prepare_masks enforces identical TooLarge + lease retention.
    let (mask, _) =
        PolygonMask::from_geojson_in_crs(&poly_geojson(0.0, 0.0, 1.0, 1.0), None).unwrap();
    let err_mask = PreparedZonesTimeseries::prepare_masks(
        &meta,
        &dims,
        &geo,
        &plan,
        std::slice::from_ref(&mask),
        false,
        Some(&tight),
    )
    .unwrap_err();
    assert!(matches!(
        err_mask,
        TilerError::Work(WorkError::TooLarge { .. })
    ));
    assert_eq!(tight.snapshot().live_bytes, 0);
    let prep_mask = PreparedZonesTimeseries::prepare_masks(
        &meta,
        &dims,
        &geo,
        &plan,
        &[mask],
        false,
        Some(&generous),
    )
    .unwrap();
    assert_eq!(generous.snapshot().live_bytes, expected_retained);
    drop(prep_mask);
    assert_eq!(generous.snapshot().live_bytes, 0);
}

#[tokio::test]
async fn morton_chunk_ordering_and_point_order_preserved() {
    // 4x2 chunk grid (shape=[2, 4, 8], chunks=[2, 2, 2], lon=[0,8], lat=[0,4]):
    // Morton order [(0,0)=0, (0,1)=2, (1,1)=3, (2,0)=4] differs from both
    // input order [(2,0), (1,1), (0,1), (0,0), (2,0)] and row-major [(0,0), (2,0), (0,1), (1,1)].
    let mut b = cogzilla_zarr::fixture::ZarrFixtureBuilder::v3()
        .consolidated(false)
        .coord_f64("time", &[0.0, 1.0], serde_json::json!({}))
        .lat_lon_f64(
            &[3.5, 2.5, 1.5, 0.5],
            &[0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5],
        )
        .array_meta(
            "temp",
            &[2, 4, 8],
            &[2, 2, 2],
            "float32",
            &["time", "y", "x"],
            serde_json::json!("NaN"),
            serde_json::json!({}),
        );
    for ty in 0usize..2 {
        for tx in 0usize..4 {
            let buf = f32_chunk_2x2x2(|t, ly, lx| {
                ((t + 1) * 100 + (ty * 2 + ly) * 10 + (tx * 2 + lx)) as f32
            });
            b = b.chunk("temp", &[0, ty, tx], buf);
        }
    }
    let store = b.build_memory();

    let store = Arc::new(store);
    let hier = ZarrHierarchy::open(store.as_ref()).await.unwrap();
    let group = hier.group(None).unwrap();
    let sel_var = select_variable(&hier, None, Some("temp")).unwrap();
    let geo = resolve_geo(store.as_ref(), &group, sel_var.meta)
        .await
        .unwrap();

    // Points touching chunks (2,0), (1,1), (0,1), (1,0), (0,0), and duplicate (2,0).
    // Morton order [(0,0)=0, (1,0)=1, (0,1)=2, (1,1)=3, (2,0)=4] differs from input order,
    // row-major (ty,tx) [(0,0),(1,0),(2,0),(0,1),(1,1)], and tuple sort (tx,ty) [(0,0),(0,1),(1,0),(1,1),(2,0)].
    let pts = [
        (4.5, 3.5),
        (2.5, 1.5),
        (0.5, 1.5),
        (2.5, 3.5),
        (0.5, 3.5),
        (4.5, 3.5),
    ];
    let prep = PreparedPointTimeseries::prepare_batch(
        sel_var.meta,
        &sel_var.dims,
        &geo,
        &pts,
        PointResample::Nearest,
    )
    .unwrap();
    assert_eq!(
        prep.active_chunks,
        vec![(0, 0), (1, 0), (0, 1), (1, 1), (2, 0)]
    );
    for (slot, &coord) in prep.active_chunks.iter().enumerate() {
        assert_eq!(prep.chunk_to_slot.get(&coord), Some(&slot));
    }

    let resolved = ResolvedTemporalAxis {
        time_axis: 0,
        time_dim_name: "time".into(),
        pinned: Vec::new(),
        raw_slices: vec![(0, 0.0), (1, 1.0)],
        time_labels: HashMap::new(),
        cf_time: None,
    };
    let caches = ZarrCaches::new();
    let out = timeseries_at_points(ZarrPointsTimeseriesParams {
        store: Arc::clone(&store) as Arc<dyn ZarrStore>,
        caches: &caches,
        store_prefix: sel_var.store_prefix.clone(),
        var_name: "temp",
        meta: Arc::new(sel_var.meta.clone()),
        dims: &sel_var.dims,
        geo: &geo,
        resolved: &resolved,
        points_lonlat: &pts,
        nodata: None,
        unscale: false,
    })
    .await
    .unwrap();
    // Values match original input point order: (0,4)=104, (2,2)=122, (2,0)=120, (0,2)=102, (0,0)=100, (0,4)=104
    let t0: Vec<Option<f64>> = out.series.iter().map(|s| s.values[0]).collect();
    let t1: Vec<Option<f64>> = out.series.iter().map(|s| s.values[1]).collect();
    assert_eq!(
        t0,
        vec![
            Some(104.0),
            Some(122.0),
            Some(120.0),
            Some(102.0),
            Some(100.0),
            Some(104.0)
        ]
    );
    assert_eq!(
        t1,
        vec![
            Some(204.0),
            Some(222.0),
            Some(220.0),
            Some(202.0),
            Some(200.0),
            Some(204.0)
        ]
    );
}

#[tokio::test]
async fn timeseries_at_points_extracts_exact_values_and_handles_all_outside() {
    let store = Arc::new(build_3d_zarr_v3_store());
    let hier = ZarrHierarchy::open(store.as_ref()).await.unwrap();
    let group = hier.group(None).unwrap();
    let sel_var = select_variable(&hier, None, Some("temp")).unwrap();
    let geo = resolve_geo(store.as_ref(), &group, sel_var.meta)
        .await
        .unwrap();
    let resolved = make_resolved_temporal_axis();
    let caches = ZarrCaches::new();

    // Points: (0.5, 3.5) -> row=0, col=0 (nodata at t=1);
    //         (3.5, 0.5) -> row=3, col=3;
    //         (80.0, 80.0) -> outside bounds.
    let out = timeseries_at_points(ZarrPointsTimeseriesParams {
        store: Arc::clone(&store) as Arc<dyn ZarrStore>,
        caches: &caches,
        store_prefix: sel_var.store_prefix.clone(),
        var_name: "temp",
        meta: Arc::new(sel_var.meta.clone()),
        dims: &sel_var.dims,
        geo: &geo,
        resolved: &resolved,
        points_lonlat: &[(0.5, 3.5), (3.5, 0.5), (80.0, 80.0)],
        nodata: Some(-9999.0),
        unscale: false,
    })
    .await
    .unwrap();

    assert_eq!(out.variable, "temp");
    assert_eq!(out.time_dimension, "time");
    assert_eq!(
        out.times,
        vec![
            json!("2024-01-01T00:00:00Z"),
            json!("2024-01-02T00:00:00Z"),
            json!(2),
        ]
    );
    assert_eq!(out.series.len(), 3);
    assert_eq!(out.series[0].coordinates, [0.5, 3.5]);
    assert_eq!(out.series[0].values, vec![Some(100.0), None, Some(300.0)]);
    assert_eq!(
        out.series[1].values,
        vec![Some(133.0), Some(233.0), Some(333.0)]
    );
    assert_eq!(out.series[2].values, vec![None, None, None]);

    // All points outside -> fast path with all None values
    let all_out = timeseries_at_points(ZarrPointsTimeseriesParams {
        store: Arc::clone(&store) as Arc<dyn ZarrStore>,
        caches: &caches,
        store_prefix: sel_var.store_prefix.clone(),
        var_name: "temp",
        meta: Arc::new(sel_var.meta.clone()),
        dims: &sel_var.dims,
        geo: &geo,
        resolved: &resolved,
        points_lonlat: &[(80.0, 80.0), (-50.0, -50.0)],
        nodata: Some(-9999.0),
        unscale: false,
    })
    .await
    .unwrap();
    assert_eq!(all_out.times.len(), 3);
    assert_eq!(all_out.series[0].values, vec![None, None, None]);
    assert_eq!(all_out.series[1].values, vec![None, None, None]);
}

#[cfg(feature = "zonal")]
#[tokio::test]
async fn timeseries_over_zones_extracts_exact_zonal_stats_and_handles_all_outside() {
    let store = Arc::new(build_3d_zarr_v3_store());
    let hier = ZarrHierarchy::open(store.as_ref()).await.unwrap();
    let group = hier.group(None).unwrap();
    let sel_var = select_variable(&hier, None, Some("temp")).unwrap();
    let geo = resolve_geo(store.as_ref(), &group, sel_var.meta)
        .await
        .unwrap();
    let resolved = make_resolved_temporal_axis();
    let caches = ZarrCaches::new();

    let (z_tl, _) =
        PolygonMask::from_geojson_in_crs(&poly_geojson(0.0, 2.0, 2.0, 4.0), None).unwrap();
    let (z_br, _) =
        PolygonMask::from_geojson_in_crs(&poly_geojson(2.0, 0.0, 4.0, 2.0), None).unwrap();
    let (z_out, _) =
        PolygonMask::from_geojson_in_crs(&poly_geojson(50.0, 50.0, 51.0, 51.0), None).unwrap();
    let stats_opts = StatsOptions::default();

    let out = timeseries_over_zones(ZarrZonesTimeseriesParams {
        store: Arc::clone(&store) as Arc<dyn ZarrStore>,
        caches: &caches,
        store_prefix: sel_var.store_prefix.clone(),
        var_name: "temp",
        meta: Arc::new(sel_var.meta.clone()),
        dims: &sel_var.dims,
        geo: &geo,
        resolved: &resolved,
        zones: &[z_tl, z_br, z_out.clone()],
        area_weighted: false,
        nodata: Some(-9999.0),
        unscale: false,
        stats_opts: &stats_opts,
    })
    .await
    .unwrap();

    assert_eq!(out.variable, "temp");
    assert_eq!(out.time_dimension, "time");
    assert_eq!(out.times.len(), 3);
    assert_eq!(out.zones.len(), 3);

    // Top-left zone (rows 0..2, cols 0..2):
    // t=0: [100, 101, 110, 111] -> count 4, sum 422
    assert_eq!(out.zones[0][0]["count"].as_f64(), Some(4.0));
    assert_eq!(out.zones[0][0]["sum"].as_f64(), Some(422.0));
    // t=1: (0,0) is nodata -> [201, 210, 211] -> count 3, min 201, max 211
    assert_eq!(out.zones[0][1]["count"].as_f64(), Some(3.0));
    assert_eq!(out.zones[0][1]["min"].as_f64(), Some(201.0));
    assert_eq!(out.zones[0][1]["max"].as_f64(), Some(211.0));
    // t=2: [300, 301, 310, 311] -> count 4, min 300, max 311
    assert_eq!(out.zones[0][2]["count"].as_f64(), Some(4.0));
    assert_eq!(out.zones[0][2]["min"].as_f64(), Some(300.0));

    // Bottom-right zone (rows 2..4, cols 2..4) at t=0: [122, 123, 132, 133] -> count 4, sum 510
    assert_eq!(out.zones[1][0]["count"].as_f64(), Some(4.0));
    assert_eq!(out.zones[1][0]["sum"].as_f64(), Some(510.0));

    // Outside zone has count 0 at every slice
    for s in 0..3 {
        assert_eq!(out.zones[2][s]["count"].as_u64(), Some(0));
    }

    // All zones outside -> fast path
    let all_out = timeseries_over_zones(ZarrZonesTimeseriesParams {
        store: Arc::clone(&store) as Arc<dyn ZarrStore>,
        caches: &caches,
        store_prefix: sel_var.store_prefix.clone(),
        var_name: "temp",
        meta: Arc::new(sel_var.meta.clone()),
        dims: &sel_var.dims,
        geo: &geo,
        resolved: &resolved,
        zones: &[z_out],
        area_weighted: true,
        nodata: Some(-9999.0),
        unscale: false,
        stats_opts: &stats_opts,
    })
    .await
    .unwrap();
    assert_eq!(all_out.times.len(), 3);
    assert_eq!(all_out.zones[0].len(), 3);
    assert_eq!(all_out.zones[0][0]["count"].as_u64(), Some(0));
}
