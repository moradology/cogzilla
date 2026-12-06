use super::*;
use cogzilla_io::MemoryByteStore;

#[test]
fn intersect_dataset_and_query_bbox_handles_wgs84_projected_and_none() {
    let ds = Some([-10.0, 40.0, -9.0, 41.0]);
    assert_eq!(
        intersect_dataset_and_query_bbox(ds, None, None).unwrap(),
        SpatialFilter::Bounds([-10.0, 40.0, -9.0, 41.0])
    );
    assert_eq!(
        intersect_dataset_and_query_bbox(None, None, None).unwrap(),
        SpatialFilter::Unrestricted
    );

    let wgs =
        intersect_dataset_and_query_bbox(ds, Some([-9.5, 40.2, -8.5, 40.8]), None).unwrap();
    assert_eq!(wgs, SpatialFilter::Bounds([-9.5, 40.2, -9.0, 40.8]));
    assert_eq!(
        intersect_dataset_and_query_bbox(ds, Some([5.0, 40.0, 6.0, 41.0]), None).unwrap(),
        SpatialFilter::Empty
    );

    // Projected EPSG:3857 query bbox reprojects to WGS84 and intersects
    let (x0, y0) = cogzilla_proj::mercator::lonlat_deg_to_mercator(-9.8, 40.1);
    let (x1, y1) = cogzilla_proj::mercator::lonlat_deg_to_mercator(-9.2, 40.9);
    let SpatialFilter::Bounds(proj) = intersect_dataset_and_query_bbox(
        ds,
        Some([x0, y0, x1, y1]),
        Some(&CrsModel::Epsg3857),
    )
    .unwrap() else {
        panic!("expected intersecting SpatialFilter::Bounds");
    };
    assert!((proj[0] - (-9.8)).abs() < 1e-3);
    assert!((proj[2] - (-9.2)).abs() < 1e-3);
}

#[tokio::test]
async fn execute_zones_statistics_core_rejects_non_fgb_parquet_and_formats_debug() {
    let store = MemoryByteStore::new();
    store.insert("mem://not_zones.bin", b"not-fgb-or-parquet".to_vec());
    let opts = ZoneStreamOptions::default();
    let compute = Arc::new(|_pm: Arc<PolygonMask>, _bbox: [f64; 4]| async move {
        Ok::<_, TilerError>((serde_json::json!({"b1": {"mean": 7.0}}), vec![]))
    });

    let err = execute_zones_statistics_core(store, "mem://not_zones.bin", &opts, false, compute)
        .await
        .unwrap_err();
    assert!(format!("{err:?}").contains("FlatGeobuf") || format!("{err:?}").contains("GeoParquet"));

    let geo = ZonesStatsOutput::GeoJson {
        body: Bytes::from_static(b"{}"),
        x_assets: vec!["mem://r.tif".into()],
    };
    let dbg_geo = format!("{geo:?}");
    assert!(dbg_geo.contains("GeoJson") && dbg_geo.contains("body_len: 2"));

    let nd = ZonesStatsOutput::NdjsonStream {
        stream: Box::pin(stream::empty()),
        x_assets: vec!["mem://r.tif".into()],
    };
    let dbg_nd = format!("{nd:?}");
    assert!(dbg_nd.contains("NdjsonStream") && dbg_nd.contains("mem://r.tif"));
}
