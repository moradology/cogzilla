use super::*;
use crate::zonal_ext::dataset::{
    compute_dataset_polygon_stats, estimate_dataset_zonal_working_bytes,
};
use cogzilla_catalog::zones::{ZoneGeometry, ZoneValue};
use cogzilla_io::MemoryByteStore;
use cogzilla_tiff::fixture::GeoTiffBuilder;
use std::collections::BTreeMap;

use crate::cog::TilerContext;
use crate::cog_reader::CogReader;

fn square_poly(x0: f64, y0: f64, x1: f64, y1: f64) -> ZoneGeometry {
    ZoneGeometry::Polygon(vec![vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]])
}

#[test]
fn zone_stats_record_geojson_and_ndjson_formatting() {
    let mut props = serde_json::Map::new();
    props.insert("name".into(), serde_json::json!("parcel-1"));
    let rec = ZoneStatsRecord {
        id: serde_json::json!(42),
        properties: props,
        geometry: Some(serde_json::json!({"type": "Point", "coordinates": [0.0, 0.0]})),
        statistics: serde_json::json!({"b1": {"mean": 12.5}}),
    };

    let mut ndjson = String::new();
    rec.append_ndjson_line(&mut ndjson, false);
    let parsed_nd: serde_json::Value = serde_json::from_str(ndjson.trim()).unwrap();
    assert_eq!(parsed_nd["id"], 42);
    assert!(parsed_nd.get("geometry").is_none());
    assert_eq!(parsed_nd["statistics"]["b1"]["mean"], 12.5);

    let feat_with_geom = rec.clone().into_geojson_feature(true);
    assert_eq!(feat_with_geom["type"], "Feature");
    assert_eq!(feat_with_geom["id"], 42);
    assert_eq!(feat_with_geom["geometry"]["type"], "Point");
    assert_eq!(
        feat_with_geom["properties"]["statistics"]["b1"]["mean"],
        12.5
    );

    let feat_no_geom = rec.into_geojson_feature(false);
    assert!(feat_no_geom["geometry"].is_null());
}

#[test]
fn parse_crs_identifier_and_intersect_wgs84_bounds() {
    assert!(
        parse_crs_identifier("EPSG:4326")
            .unwrap()
            .is_wgs84_degrees()
    );
    assert!(
        !parse_crs_identifier("EPSG:3857")
            .unwrap()
            .is_wgs84_degrees()
    );
    assert!(!parse_crs_identifier("3857").unwrap().is_wgs84_degrees());
    assert!(matches!(
        parse_crs_identifier("NOT_A_CRS"),
        Err(TilerError::BadRequest(_))
    ));

    assert_eq!(
        intersect_wgs84_bounds(None, None),
        SpatialFilter::Unrestricted
    );
    assert_eq!(
        intersect_wgs84_bounds(Some([-10.0, 40.0, -9.0, 41.0]), None),
        SpatialFilter::Bounds([-10.0, 40.0, -9.0, 41.0])
    );
    assert_eq!(
        intersect_wgs84_bounds(None, Some([-9.5, 40.2, -8.5, 40.8])),
        SpatialFilter::Bounds([-9.5, 40.2, -8.5, 40.8])
    );
    assert_eq!(
        intersect_wgs84_bounds(
            Some([-10.0, 40.0, -9.0, 41.0]),
            Some([-9.5, 40.2, -8.5, 40.8])
        ),
        SpatialFilter::Bounds([-9.5, 40.2, -9.0, 40.8])
    );
    assert_eq!(
        intersect_wgs84_bounds(
            Some([-10.0, 40.0, -9.0, 41.0]),
            Some([5.0, 40.0, 6.0, 41.0])
        ),
        SpatialFilter::Empty
    );
}

#[test]
fn wrapped_geobox_does_not_prune_zones_west_of_dateline() {
    let bounds = [178.0, -2.0, 182.0, 2.0];
    let file = [-180.0, -1.0, -178.5, 1.0];
    let (_, filter) =
        resolve_zone_crs_and_bbox(None, None, SpatialFilter::Bounds(bounds), Some(file)).unwrap();
    assert_eq!(filter, SpatialFilter::Unrestricted);
}

#[test]
fn polar_zone_filter_includes_central_meridian_between_grid_samples() {
    let crs = CrsModel::from_epsg(3413).unwrap();
    let bounds = SpatialFilter::Bounds([-135.0, 70.0, 105.0, 80.0]);
    let (_, filter) = resolve_zone_crs_and_bbox(Some(&crs), None, bounds, None).unwrap();
    let SpatialFilter::Bounds([west, south, east, north]) = filter else {
        panic!("expected polar bounds, got {filter:?}");
    };
    let (x, y) = crs.from_lonlat_deg_raw(-45.0, 71.0);
    assert!((west..=east).contains(&x) && (south..=north).contains(&y));
}

#[test]
fn resolve_zone_crs_and_bbox_covers_fgb_meta_and_edge_bboxes() {
    let bounds = SpatialFilter::Bounds([-10.0, 40.0, -9.0, 41.0]);

    // OGC CRS84 FGB metadata -> None (WGS84)
    let crs84 = ZoneCrsInfo::Fgb(ZoneCrsMeta {
        org: Some("OGC".into()),
        code: 84,
        name: Some("WGS 84 (CRS84)".into()),
        code_string: None,
        wkt: None,
    });
    let (c, qb) = resolve_zone_crs_and_bbox(None, Some(&crs84), bounds, None).unwrap();
    assert!(c.is_none());
    assert!(matches!(qb, SpatialFilter::Bounds(_)));

    // Projected EPSG:3857 FGB metadata -> projected CrsModel + projected query bbox
    let epsg3857 = ZoneCrsInfo::Fgb(ZoneCrsMeta {
        org: Some("EPSG".into()),
        code: 3857,
        name: None,
        code_string: None,
        wkt: None,
    });
    let (c2, qb2) = resolve_zone_crs_and_bbox(None, Some(&epsg3857), bounds, None).unwrap();
    assert!(c2.is_some());
    let SpatialFilter::Bounds(qb2) = qb2 else {
        panic!("expected projected SpatialFilter::Bounds, got {qb2:?}");
    };
    assert!(qb2[0] < -1_000_000.0 && qb2[2] > qb2[0]);

    // Inverted or already-empty filter yields SpatialFilter::Empty
    let (_, inv) = resolve_zone_crs_and_bbox(
        None,
        None,
        SpatialFilter::Bounds([10.0, 40.0, 5.0, 41.0]),
        None,
    )
    .unwrap();
    assert_eq!(inv, SpatialFilter::Empty);
    let (_, emp) = resolve_zone_crs_and_bbox(None, None, SpatialFilter::Empty, None).unwrap();
    assert_eq!(emp, SpatialFilter::Empty);

    // Global-width bbox (>= 359 deg) skips spatial pruning
    let (_, wide) = resolve_zone_crs_and_bbox(
        None,
        None,
        SpatialFilter::Bounds([-180.0, -80.0, 180.0, 80.0]),
        None,
    )
    .unwrap();
    assert_eq!(wide, SpatialFilter::Unrestricted);

    // Projected file bbox with no CRS metadata skips pruning
    let (_, proj_fb) = resolve_zone_crs_and_bbox(
        None,
        None,
        bounds,
        Some([-1_200_000.0, 4_800_000.0, -1_000_000.0, 5_000_000.0]),
    )
    .unwrap();
    assert_eq!(proj_fb, SpatialFilter::Unrestricted);
}

#[tokio::test]
async fn process_zone_batch_evaluates_multiple_features_and_rejects_bad_srid() {
    let mut props = BTreeMap::new();
    props.insert("zone".into(), ZoneValue::String("A".into()));
    let batch = vec![
        ZoneFeature {
            id: Some(ZoneValue::Int(1)),
            properties: props.clone(),
            geometry: square_poly(-9.8, 40.2, -9.2, 40.8),
            srid: Some(3857),
        },
        ZoneFeature {
            id: Some(ZoneValue::Int(2)),
            properties: props,
            geometry: square_poly(-9.6, 40.4, -9.4, 40.6),
            srid: None,
        },
    ];
    let compute = Arc::new(|_pm: Arc<PolygonMask>, bbox: [f64; 4]| async move {
        Ok::<_, TilerError>((
            serde_json::json!({"width": bbox[2] - bbox[0]}),
            vec!["mem://a.tif".to_string()],
        ))
    });
    let wgs84 = CrsModel::from_epsg(4326).unwrap();
    let (effective_crs, _) =
        resolve_zone_crs_and_bbox(Some(&wgs84), None, SpatialFilter::Unrestricted, None).unwrap();
    let (records, assets) =
        process_zone_batch(batch.clone(), effective_crs.as_ref(), true, 2, &compute)
            .await
            .unwrap();
    assert!((records[0].statistics["width"].as_f64().unwrap() - 0.6).abs() < 1e-9);
    assert_eq!(records.len(), 2);
    assert_eq!(records[0].id, serde_json::json!(1));
    assert_eq!(records[1].id, serde_json::json!(2));
    assert!(records[0].geometry.is_some());
    assert_eq!(assets, vec!["mem://a.tif".to_string()]);

    let mut invalid = batch;
    invalid[1].geometry = ZoneGeometry::Point([f64::NAN, 0.0]);
    let err = process_zone_batch(invalid, None, false, 1, &compute)
        .await
        .unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(msg) if msg.starts_with("zone feature[1]: ")));

    // Unsupported EWKB SRID > u16::MAX returns BadRequest
    let bad = vec![ZoneFeature {
        id: None,
        properties: BTreeMap::new(),
        geometry: square_poly(0.0, 0.0, 1.0, 1.0),
        srid: Some(999_999),
    }];
    let err = process_zone_batch(bad, None, false, 1, &compute)
        .await
        .unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(msg) if msg.contains("SRID")));
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[tokio::test]
async fn process_zone_batch_retries_busy_zones_sequentially_preserving_order_1904() {
    use cogzilla_rt::WorkingMemoryBudget;
    use std::sync::atomic::{AtomicUsize, Ordering};

    // 4 zones that each need 12 MiB on a 16 MiB budget: each fits singly, but never 2 concurrently.
    let batch: Vec<ZoneFeature> = (0..4)
        .map(|i| ZoneFeature {
            id: Some(ZoneValue::Int(i + 1)),
            properties: BTreeMap::new(),
            geometry: square_poly(i as f64, 0.0, (i + 1) as f64, 1.0),
            srid: None,
        })
        .collect();

    let budget = Arc::new(WorkingMemoryBudget::new(16 * 1024 * 1024));
    let saw_busy = Arc::new(AtomicUsize::new(0));
    let busy_notify = Arc::new(tokio::sync::Notify::new());

    let compute = Arc::new({
        let budget = Arc::clone(&budget);
        let saw_busy = Arc::clone(&saw_busy);
        let busy_notify = Arc::clone(&busy_notify);
        move |_mask: Arc<PolygonMask>, bbox: [f64; 4]| {
            let budget = Arc::clone(&budget);
            let saw_busy = Arc::clone(&saw_busy);
            let busy_notify = Arc::clone(&busy_notify);
            async move {
                let _lease = match budget.try_acquire(12 * 1024 * 1024) {
                    Ok(l) => l,
                    Err(e) => {
                        saw_busy.fetch_add(1, Ordering::Relaxed);
                        busy_notify.notify_waiters();
                        return Err(TilerError::Work(e));
                    }
                };
                // Hold the lease briefly until a sibling worker hits WorkError::Busy so
                // intra-request contention is deterministically exercised.
                if saw_busy.load(Ordering::Relaxed) == 0 {
                    let _ = tokio::time::timeout(
                        std::time::Duration::from_millis(50),
                        busy_notify.notified(),
                    )
                    .await;
                }
                Ok((
                    serde_json::json!({ "x0": bbox[0] }),
                    vec!["mem://z.tif".to_string()],
                ))
            }
        }
    });

    let (records, assets) = process_zone_batch(batch, None, false, 4, &compute)
        .await
        .expect("busy sibling zones should be retried sequentially and succeed");
    assert!(
        saw_busy.load(Ordering::Relaxed) >= 1,
        "expected at least one WorkError::Busy during parallel batch"
    );
    assert_eq!(records.len(), 4);
    for (i, rec) in records.iter().enumerate() {
        assert_eq!(rec.id, serde_json::json!(i + 1));
        assert_eq!(rec.statistics["x0"], serde_json::json!(i as f64));
    }
    assert_eq!(assets, vec!["mem://z.tif".to_string()]);
    assert_eq!(budget.snapshot().live_bytes, 0);
}

#[tokio::test]
async fn compute_dataset_polygon_stats_covers_continuous_nodata_empty_and_categorical() {
    // 16x16 raster on [-10, 40, -9, 41]: left half = 1.0, right half = 2.0, row 0 = NaN (nodata)
    let (w, h) = (16u32, 16u32);
    let tif = GeoTiffBuilder::new(w, h)
        .bounds([-10.0, 40.0, -9.0, 41.0])
        .build_f32_fn(1, |_, x, y| {
            if y == 0 {
                f32::NAN
            } else if x < w / 2 {
                1.0
            } else {
                2.0
            }
        });
    let store = MemoryByteStore::new();
    store.insert("mem://z.tif", tif);
    let ctx = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
    let reader = CogReader::open(ctx, "mem://z.tif").await.unwrap();

    // Continuous stats over full raster footprint (excludes NaN row)
    let (pm_full, bbox_full) =
        PolygonMask::from_zone_geometry_in_crs(&square_poly(-10.0, 40.0, -9.0, 41.0), None)
            .unwrap();
    let cont = compute_dataset_polygon_stats(
        &reader,
        &pm_full,
        bbox_full,
        16,
        &ReadOpts::default(),
        &StatsOptions::default(),
    )
    .await
    .unwrap();
    let mean = cont["b1"]["mean"].as_f64().unwrap();
    assert!((mean - 1.5).abs() < 0.05, "expected mean ~1.5, got {mean}");
    assert!(cont["b1"]["valid_percent"].as_f64().unwrap() < 99.0);

    // Categorical stats count distinct classes 1 and 2
    let cat_opts = StatsOptions {
        categorical: true,
        ..StatsOptions::default()
    };
    let cat = compute_dataset_polygon_stats(
        &reader,
        &pm_full,
        bbox_full,
        16,
        &ReadOpts::default(),
        &cat_opts,
    )
    .await
    .unwrap();
    let cats = cat["b1"]["categories"].as_object().unwrap();
    assert!(cats.contains_key("1") && cats.contains_key("2"));

    // A disjoint zone contributes an empty record instead of aborting the batch.
    let (pm_out, bbox_out) =
        PolygonMask::from_zone_geometry_in_crs(&square_poly(10.0, 10.0, 11.0, 11.0), None).unwrap();
    let empty = compute_dataset_polygon_stats(
        &reader,
        &pm_out,
        bbox_out,
        16,
        &ReadOpts::default(),
        &StatsOptions::default(),
    )
    .await
    .unwrap();
    assert_eq!(empty["b1"]["count"].as_f64(), Some(0.));
    assert_eq!(empty["b1"]["sum"].as_f64(), Some(0.));
    assert_eq!(empty["b1"]["area"].as_f64(), Some(0.));
    assert!(empty["b1"]["mean"].is_null());
}

#[tokio::test]
async fn compute_dataset_polygon_stats_enforces_working_mem_too_large_and_busy_1904() {
    use cogzilla_rt::{WorkError, WorkingMemoryBudget};

    let tif = GeoTiffBuilder::new(1024, 1024)
        .bounds([-10.0, 40.0, -9.0, 41.0])
        .build_f32_const(&[5.0]);
    let (pm, bbox) =
        PolygonMask::from_zone_geometry_in_crs(&square_poly(-10.0, 40.0, -9.0, 41.0), None)
            .unwrap();

    // 1024x1024 1-band f32 post-read peak: max(4 + 1 + 4 = 9 MiB, 4 + 48 = 52 MiB).
    assert_eq!(
        estimate_dataset_zonal_working_bytes(1024, 1024, 1, 4, 4, false),
        Some(52 * 1024 * 1024)
    );
    // The same raster in f64 planes: max(8 + 1 + 8, 8 + 48).
    assert_eq!(
        estimate_dataset_zonal_working_bytes(1024, 1024, 1, 8, 8, false),
        Some(56 * 1024 * 1024)
    );
    assert_eq!(
        estimate_dataset_zonal_working_bytes(1024, 1024, 1, 4, 4, true),
        Some(68 * 1024 * 1024)
    );

    // 1. Oversized (16 MiB budget < 68 MiB peak) -> WorkError::TooLarge.
    let store1 = MemoryByteStore::new();
    store1.insert("mem://ds_wm.tif", tif.clone());
    let tight = Arc::new(WorkingMemoryBudget::new(16 * 1024 * 1024));
    let ctx1 =
        Arc::new(TilerContext::new(store1, 4 * 1024 * 1024).with_working_mem(Arc::clone(&tight)));
    let reader1 = CogReader::open(ctx1, "mem://ds_wm.tif").await.unwrap();
    let err = compute_dataset_polygon_stats(
        &reader1,
        &pm,
        bbox,
        1024,
        &ReadOpts::default(),
        &StatsOptions::default(),
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err, TilerError::Work(WorkError::TooLarge { .. })),
        "expected WorkError::TooLarge, got {err:?}"
    );
    assert_eq!(tight.snapshot().live_bytes, 0);

    // 2. Contended (80 MiB budget with 32 MiB held -> 48 MiB free < 68 MiB) -> WorkError::Busy.
    let store2 = MemoryByteStore::new();
    store2.insert("mem://ds_wm.tif", tif);
    let shared = Arc::new(WorkingMemoryBudget::new(80 * 1024 * 1024));
    let ctx2 =
        Arc::new(TilerContext::new(store2, 4 * 1024 * 1024).with_working_mem(Arc::clone(&shared)));
    let reader2 = CogReader::open(ctx2, "mem://ds_wm.tif").await.unwrap();
    let held = shared.try_acquire(32 * 1024 * 1024).unwrap();
    let err_busy = compute_dataset_polygon_stats(
        &reader2,
        &pm,
        bbox,
        1024,
        &ReadOpts::default(),
        &StatsOptions::default(),
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err_busy, TilerError::Work(WorkError::Busy { .. })),
        "expected WorkError::Busy, got {err_busy:?}"
    );

    assert_eq!(shared.snapshot().live_bytes, held.bytes());

    // 3. Idle 80 MiB budget succeeds on a 1024x1024 1-band COG read (no nested Busy with reader.read).
    drop(held);
    let ok = compute_dataset_polygon_stats(
        &reader2,
        &pm,
        bbox,
        1024,
        &ReadOpts::default(),
        &StatsOptions::default(),
    )
    .await
    .unwrap();
    assert!((ok["b1"]["mean"].as_f64().unwrap() - 5.0).abs() < 1e-4);
    assert_eq!(shared.snapshot().live_bytes, 0);
}
