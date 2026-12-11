use super::test_fgb_builder::build_polygon_fgb;
use super::*;

#[tokio::test]
async fn indexed_fgb_prunes_non_intersecting_subtrees_out_of_10000_features() {
    let mut feats = Vec::with_capacity(10_000);
    for i in 0..10_000usize {
        let gx = (i % 100) as f64;
        let gy = (i / 100) as f64;
        let bbox = [gx, gy, gx + 0.8, gy + 0.8];
        let ring = vec![
            [bbox[0], bbox[1]],
            [bbox[2], bbox[1]],
            [bbox[2], bbox[3]],
            [bbox[0], bbox[3]],
            [bbox[0], bbox[1]],
        ];
        let mut props = BTreeMap::new();
        props.insert("parcel_id".into(), ZoneValue::String(format!("P-{i:05}")));
        props.insert("area_ha".into(), ZoneValue::Float((i as f64) * 0.5));
        feats.push((bbox, vec![ring], props));
    }
    let fgb_bytes = build_polygon_fgb(
        &feats,
        &[
            ("parcel_id", ColumnType::String),
            ("area_ha", ColumnType::Double),
        ],
        Some(4326),
        None,
        16,
    );

    let tmp = std::env::temp_dir().join(format!("fgb_rtree_10k_{}.fgb", std::process::id()));
    std::fs::write(&tmp, &fgb_bytes).unwrap();
    let src = CogSource::open_local(&tmp).unwrap();
    let reader = FgbZoneSource::open(src, &tmp.to_string_lossy(), 128 * 1024 * 1024)
        .await
        .unwrap();
    assert_eq!(reader.header().features_count, 10_000);
    assert_eq!(reader.header().index_node_size, 16);

    // Missing id_field must fail immediately before reading features.
    let src_err = CogSource::open_local(&tmp).unwrap();
    let reader_err = FgbZoneSource::open(src_err, &tmp.to_string_lossy(), 128 * 1024 * 1024)
        .await
        .unwrap();
    assert!(
        reader_err
            .prepare_query(Some([0.0, 0.0, 2.0, 2.0]), Some("no_such_col"), 0)
            .await
            .is_err()
    );

    // Query small corner [0.1..1.5, 0.1..1.5] -> only 4 cells intersect!
    let mut stream = reader
        .prepare_query(Some([0.1, 0.1, 1.5, 1.5]), Some("parcel_id"), 100)
        .await
        .unwrap();
    assert_eq!(stream.matched_count_hint(), Some(4));
    let mut matched = Vec::new();
    while let Some(batch) = stream.next_batch().await.unwrap() {
        matched.extend(batch);
    }
    assert_eq!(matched.len(), 4);
    assert!(matches!(matched[0].id, Some(ZoneValue::String(_))));
    // Bytes read must be a small fraction of total file size!
    assert!(
        stream.metrics().bytes_read < (fgb_bytes.len() as u64) / 4,
        "expected R-tree pruning, read {} / {} bytes",
        stream.metrics().bytes_read,
        fgb_bytes.len()
    );

    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn packed_rtree_level_bounds_matches_fgb_spec() {
    assert_eq!(packed_rtree_level_bounds(0, 16).unwrap(), vec![]);
    assert_eq!(packed_rtree_level_bounds(1, 0).unwrap(), vec![]);
    // Single-feature tree still has a root level and a leaf level (2 nodes = 80 bytes).
    assert_eq!(
        packed_rtree_level_bounds(1, 16).unwrap(),
        vec![(0, 1), (1, 2)]
    );
    assert_eq!(
        packed_rtree_level_bounds(2, 16).unwrap(),
        vec![(0, 1), (1, 3)]
    );
    assert_eq!(
        packed_rtree_level_bounds(16, 16).unwrap(),
        vec![(0, 1), (1, 17)]
    );
    assert_eq!(
        packed_rtree_level_bounds(17, 16).unwrap(),
        vec![(0, 1), (1, 3), (3, 20)]
    );
    assert_eq!(
        packed_rtree_level_bounds(256, 16).unwrap(),
        vec![(0, 1), (1, 17), (17, 273)]
    );
    assert_eq!(
        packed_rtree_level_bounds(257, 16).unwrap(),
        vec![(0, 1), (1, 3), (3, 20), (20, 277)]
    );
    assert!(packed_rtree_level_bounds(u64::MAX, 16).is_err());
}

#[tokio::test]
async fn single_feature_indexed_unindexed_and_two_feature_indexed_fgb() {
    let ring0 = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]];
    let ring1 = vec![[2.0, 2.0], [3.0, 2.0], [3.0, 3.0], [2.0, 3.0], [2.0, 2.0]];
    let mut props0 = BTreeMap::new();
    props0.insert("zone_id".into(), ZoneValue::Int(42));
    let mut props1 = BTreeMap::new();
    props1.insert("zone_id".into(), ZoneValue::Int(99));

    // 1. 1-feature indexed FGB (default index_node_size = 16)
    let fgb_1_idx = build_polygon_fgb(
        &[([0.0, 0.0, 1.0, 1.0], vec![ring0.clone()], props0.clone())],
        &[("zone_id", ColumnType::Int)],
        Some(4326),
        None,
        16,
    );
    let tmp_1_idx = std::env::temp_dir().join(format!("fgb_1_indexed_{}.fgb", std::process::id()));
    std::fs::write(&tmp_1_idx, &fgb_1_idx).unwrap();
    let src = CogSource::open_local(&tmp_1_idx).unwrap();
    let reader = FgbZoneSource::open(src, &tmp_1_idx.to_string_lossy(), 1024 * 1024)
        .await
        .unwrap();
    assert_eq!(reader.header().features_count, 1);
    assert_eq!(reader.header().index_node_size, 16);
    assert_eq!(
        reader.header().features_offset,
        reader.header().index_offset + 2 * (NODE_BYTES as u64)
    );
    let mut stream = reader
        .prepare_query(None, Some("zone_id"), 10)
        .await
        .unwrap();
    assert_eq!(stream.matched_count_hint(), Some(1));
    let batch = stream.next_batch().await.unwrap().unwrap();
    assert_eq!(batch.len(), 1);
    assert_eq!(batch[0].id, Some(ZoneValue::Int(42)));
    assert!(stream.next_batch().await.unwrap().is_none());

    // Non-intersecting bbox on 1-feature indexed FGB returns empty stream.
    let src_miss = CogSource::open_local(&tmp_1_idx).unwrap();
    let reader_miss = FgbZoneSource::open(src_miss, &tmp_1_idx.to_string_lossy(), 1024 * 1024)
        .await
        .unwrap();
    let mut miss_stream = reader_miss
        .prepare_query(Some([10.0, 10.0, 11.0, 11.0]), Some("zone_id"), 10)
        .await
        .unwrap();
    assert_eq!(miss_stream.matched_count_hint(), Some(0));
    assert!(miss_stream.next_batch().await.unwrap().is_none());
    let _ = std::fs::remove_file(&tmp_1_idx);

    // 2. 1-feature unindexed FGB (SPATIAL_INDEX=NO)
    let fgb_1_noidx = build_polygon_fgb(
        &[([0.0, 0.0, 1.0, 1.0], vec![ring0.clone()], props0.clone())],
        &[("zone_id", ColumnType::Int)],
        Some(4326),
        None,
        0,
    );
    let tmp_1_noidx =
        std::env::temp_dir().join(format!("fgb_1_unindexed_{}.fgb", std::process::id()));
    std::fs::write(&tmp_1_noidx, &fgb_1_noidx).unwrap();
    let src = CogSource::open_local(&tmp_1_noidx).unwrap();
    let reader = FgbZoneSource::open(src, &tmp_1_noidx.to_string_lossy(), 1024 * 1024)
        .await
        .unwrap();
    assert_eq!(
        reader.header().features_offset,
        reader.header().index_offset
    );
    let mut stream = reader
        .prepare_query(None, Some("zone_id"), 10)
        .await
        .unwrap();
    let batch = stream.next_batch().await.unwrap().unwrap();
    assert_eq!(batch.len(), 1);
    assert_eq!(batch[0].id, Some(ZoneValue::Int(42)));
    let _ = std::fs::remove_file(&tmp_1_noidx);

    // 3. 2-feature indexed FGB
    let fgb_2_idx = build_polygon_fgb(
        &[
            ([0.0, 0.0, 1.0, 1.0], vec![ring0], props0),
            ([2.0, 2.0, 3.0, 3.0], vec![ring1], props1),
        ],
        &[("zone_id", ColumnType::Int)],
        Some(4326),
        None,
        16,
    );
    let tmp_2_idx = std::env::temp_dir().join(format!("fgb_2_indexed_{}.fgb", std::process::id()));
    std::fs::write(&tmp_2_idx, &fgb_2_idx).unwrap();
    let src = CogSource::open_local(&tmp_2_idx).unwrap();
    let reader = FgbZoneSource::open(src, &tmp_2_idx.to_string_lossy(), 1024 * 1024)
        .await
        .unwrap();
    assert_eq!(reader.header().features_count, 2);
    assert_eq!(
        reader.header().features_offset,
        reader.header().index_offset + 3 * (NODE_BYTES as u64)
    );
    let mut stream = reader
        .prepare_query(Some([2.1, 2.1, 2.9, 2.9]), Some("zone_id"), 10)
        .await
        .unwrap();
    let batch = stream.next_batch().await.unwrap().unwrap();
    assert_eq!(batch.len(), 1);
    assert_eq!(batch[0].id, Some(ZoneValue::Int(99)));
    let _ = std::fs::remove_file(&tmp_2_idx);

    // 4. Real GDAL/pyogrio-generated 1-feature indexed FGB (SPATIAL_INDEX=YES, box(0,0,1,1), zone_id=42)
    const GDAL_ONE_FEATURE_INDEXED_FGB: &[u8] = &[
        0x66, 0x67, 0x62, 0x03, 0x66, 0x67, 0x62, 0x01, 0xa4, 0x00, 0x00, 0x00, 0x20, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x16, 0x00, 0x20, 0x00, 0x08, 0x00, 0x0c, 0x00,
        0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x14, 0x00, 0x16,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0x48, 0x00, 0x00, 0x00, 0x1c, 0x00, 0x00, 0x00,
        0x10, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x01, 0x00, 0x00, 0x00, 0x44, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0xf0, 0x3f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xf0, 0x3f,
        0x00, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x6f, 0x6e, 0x65, 0x00, 0x00, 0x00, 0x0e,
        0x00, 0x10, 0x00, 0x08, 0x00, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0c, 0x00, 0x0e, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x05, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x07,
        0x00, 0x00, 0x00, 0x7a, 0x6f, 0x6e, 0x65, 0x5f, 0x69, 0x64, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0xf0, 0x3f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xf0, 0x3f, 0x01, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xf0, 0x3f,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xf0, 0x3f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x8c, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00,
        0x0c, 0x00, 0x04, 0x00, 0x08, 0x00, 0x08, 0x00, 0x00, 0x00, 0x1c, 0x00, 0x00, 0x00, 0x04,
        0x00, 0x00, 0x00, 0x06, 0x00, 0x00, 0x00, 0x00, 0x00, 0x2a, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x08, 0x00, 0x08, 0x00, 0x00, 0x00, 0x04, 0x00, 0x08, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00,
        0x00, 0x0a, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xf0, 0x3f, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xf0, 0x3f, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0xf0, 0x3f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xf0, 0x3f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0xf0, 0x3f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    ];
    let tmp_gdal =
        std::env::temp_dir().join(format!("fgb_1_gdal_indexed_{}.fgb", std::process::id()));
    std::fs::write(&tmp_gdal, GDAL_ONE_FEATURE_INDEXED_FGB).unwrap();
    let src = CogSource::open_local(&tmp_gdal).unwrap();
    let reader = FgbZoneSource::open(src, &tmp_gdal.to_string_lossy(), 1024 * 1024)
        .await
        .unwrap();
    assert_eq!(reader.header().features_count, 1);
    assert_eq!(reader.header().index_node_size, 16);
    assert_eq!(reader.header().index_offset, 176);
    assert_eq!(reader.header().features_offset, 256);
    let mut stream = reader
        .prepare_query(Some([0.25, 0.25, 0.75, 0.75]), Some("zone_id"), 10)
        .await
        .unwrap();
    assert_eq!(stream.matched_count_hint(), Some(1));
    let batch = stream.next_batch().await.unwrap().unwrap();
    assert_eq!(batch.len(), 1);
    assert_eq!(batch[0].id, Some(ZoneValue::Int(42)));
    assert_eq!(batch[0].geometry.bbox(), Some([0.0, 0.0, 1.0, 1.0]));
    assert!(stream.next_batch().await.unwrap().is_none());
    let _ = std::fs::remove_file(&tmp_gdal);
}

#[tokio::test]
async fn unindexed_fgb_and_parquet_501() {
    let ring = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]];
    let mut props = BTreeMap::new();
    props.insert("fid".into(), ZoneValue::Int(7));
    let fgb_bytes = build_polygon_fgb(
        &[([0.0, 0.0, 1.0, 1.0], vec![ring], props)],
        &[("fid", ColumnType::Int)],
        Some(32610),
        None,
        0, // unindexed!
    );
    let tmp = std::env::temp_dir().join(format!("fgb_unindexed_{}.fgb", std::process::id()));
    std::fs::write(&tmp, &fgb_bytes).unwrap();
    let src = CogSource::open_local(&tmp).unwrap();
    let reader = FgbZoneSource::open(src, &tmp.to_string_lossy(), 1024 * 1024)
        .await
        .unwrap();
    assert_eq!(reader.header().crs.as_ref().unwrap().code, 32610);
    let mut stream = reader.prepare_query(None, Some("fid"), 10).await.unwrap();
    let b = stream.next_batch().await.unwrap().unwrap();
    assert_eq!(b.len(), 1);
    assert_eq!(b[0].id, Some(ZoneValue::Int(7)));
    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn geoparquet_wkb_all_types_id_coercion_pruning_and_geoarrow_501() {
    use crate::zones_parquet::test_parquet_builder::{
        GeoParquetBuildConfig, RowSpec, TestColKind, build_geoparquet, encode_wkb, encode_wkb_opts,
    };
    use crate::zones_parquet::wkb_to_zone_geometry;
    use parqour::CompressionCodec;

    // 1. WKB decoder coverage: all 7 OGC types + ISO Z/M/ZM + EWKB + XDR + NaN/empty -> Null
    let pt = ZoneGeometry::Point([10.5, -45.25]);
    let mp = ZoneGeometry::MultiPoint(vec![[1.0, 2.0], [3.0, 4.0]]);
    let ls = ZoneGeometry::LineString(vec![[0.0, 0.0], [2.0, 2.0]]);
    let mls = ZoneGeometry::MultiLineString(vec![
        vec![[0.0, 0.0], [1.0, 1.0]],
        vec![[2.0, 2.0], [3.0, 3.0]],
    ]);
    let poly = ZoneGeometry::Polygon(vec![vec![
        [0.0, 0.0],
        [4.0, 0.0],
        [4.0, 4.0],
        [0.0, 4.0],
        [0.0, 0.0],
    ]]);
    let mpoly = ZoneGeometry::MultiPolygon(vec![vec![vec![
        [5.0, 5.0],
        [6.0, 5.0],
        [6.0, 6.0],
        [5.0, 6.0],
        [5.0, 5.0],
    ]]]);
    let gc = ZoneGeometry::GeometryCollection(vec![pt.clone(), ls.clone(), poly.clone()]);

    for g in [&pt, &mp, &ls, &mls, &poly, &mpoly, &gc] {
        for &little in &[true, false] {
            for &iso in &[false, true] {
                let wkb = encode_wkb_opts(g, little, true, true, Some(32610), iso);
                let (dec, srid) = wkb_to_zone_geometry(&wkb).unwrap();
                assert_eq!(&dec, g);
                assert_eq!(srid, Some(32610));
            }
        }
    }
    // NaN POINT EMPTY & empty ring-less polygon -> ZoneGeometry::Null
    let nan_pt = encode_wkb(&ZoneGeometry::Null, true, None);
    assert_eq!(wkb_to_zone_geometry(&nan_pt).unwrap().0, ZoneGeometry::Null);
    let empty_poly = encode_wkb(&ZoneGeometry::Polygon(vec![]), true, None);
    assert_eq!(
        wkb_to_zone_geometry(&empty_poly).unwrap().0,
        ZoneGeometry::Null
    );
    // Bounds-check guard against malicious huge vertex count in truncated WKB
    let mut bad_wkb = vec![1u8];
    bad_wkb.extend_from_slice(&2u32.to_le_bytes()); // LineString
    bad_wkb.extend_from_slice(&1_000_000u32.to_le_bytes());
    assert!(wkb_to_zone_geometry(&bad_wkb).is_err());

    // 2. Multi-RowGroup GeoParquet with ZSTD RLE_DICTIONARY DataPageV2, UUID/UInt id_field, & RowGroup pruning
    let geo_json = r#"{"version":"1.1.0","primary_column":"geometry","columns":{"geometry":{"encoding":"WKB","geometry_types":["Polygon"],"covering":{"bbox":{"xmin":["bbox","xmin"],"ymin":["bbox","ymin"],"xmax":["bbox","xmax"],"ymax":["bbox","ymax"]}}}}}"#.to_string();

    let uuid_str = "550e8400-e29b-41d4-a716-446655440000";
    let rg0 = vec![RowSpec {
        wkb: encode_wkb(&poly, true, None),
        bbox: Some([0.0, 0.0, 4.0, 4.0]),
        props: BTreeMap::from([
            ("uid".into(), ZoneValue::UInt(42)),
            ("uuid".into(), ZoneValue::String(uuid_str.into())),
            ("meta".into(), ZoneValue::Json(r#"{"k":1}"#.into())),
        ]),
    }];
    let rg1 = vec![RowSpec {
        wkb: encode_wkb(&mpoly, true, None),
        bbox: Some([50.0, 50.0, 60.0, 60.0]),
        props: BTreeMap::from([
            ("uid".into(), ZoneValue::UInt(99)),
            (
                "uuid".into(),
                ZoneValue::String("00000000-0000-0000-0000-000000000001".into()),
            ),
            ("meta".into(), ZoneValue::Json(r#"{"k":2}"#.into())),
        ]),
    }];

    let (pq_bytes, _spans) = build_geoparquet(
        &[rg0, rg1],
        &[
            ("uid", TestColKind::Int64 { signed: false }),
            ("uuid", TestColKind::Uuid16),
            ("meta", TestColKind::Json),
        ],
        &GeoParquetBuildConfig {
            geom_col: "geometry",
            geo_json: Some(geo_json),
            include_bbox_cols: true,
            codec: CompressionCodec::Zstd,
            use_dict_v2_for_geom: true,
            pad_between_row_groups: 0,
        },
    );
    let pq_tmp = std::env::temp_dir().join(format!("zones_test_{}.parquet", std::process::id()));
    std::fs::write(&pq_tmp, &pq_bytes).unwrap();
    let src = CogSource::open_local(&pq_tmp).unwrap();
    let zsrc = ZoneSource::open(src, &pq_tmp.to_string_lossy(), 128 * 1024 * 1024)
        .await
        .unwrap();
    let mut stream = zsrc
        .prepare_query(
            Some([0.5, 0.5, 1.5, 1.5]),
            Some("uuid"),
            Some(&["uid".to_string()]),
            100,
        )
        .await
        .unwrap();
    let batch = stream.next_batch().await.unwrap().unwrap();
    assert_eq!(batch.len(), 1);
    assert_eq!(batch[0].id, Some(ZoneValue::String(uuid_str.into())));
    assert_eq!(batch[0].properties.get("uid"), Some(&ZoneValue::UInt(42)));
    assert!(!batch[0].properties.contains_key("meta"));
    assert!(stream.next_batch().await.unwrap().is_none());
    let _ = std::fs::remove_file(&pq_tmp);

    // 3. Native GeoArrow encoding returns IoError::Unsupported -> HTTP 501
    let geoarrow_json = r#"{"version":"1.1.0","primary_column":"geometry","columns":{"geometry":{"encoding":"geoarrow.polygon","geometry_types":["Polygon"]}}}"#.to_string();
    let (ga_bytes, _) = build_geoparquet(
        &[vec![RowSpec {
            wkb: vec![],
            bbox: None,
            props: BTreeMap::new(),
        }]],
        &[],
        &GeoParquetBuildConfig {
            geom_col: "geometry",
            geo_json: Some(geoarrow_json),
            include_bbox_cols: false,
            codec: CompressionCodec::Uncompressed,
            use_dict_v2_for_geom: false,
            pad_between_row_groups: 0,
        },
    );
    let ga_tmp = std::env::temp_dir().join(format!("zones_ga_{}.parquet", std::process::id()));
    std::fs::write(&ga_tmp, &ga_bytes).unwrap();
    let ga_src = CogSource::open_local(&ga_tmp).unwrap();
    let err = ZoneSource::open(ga_src, &ga_tmp.to_string_lossy(), 1024 * 1024)
        .await
        .err()
        .unwrap();
    let _ = std::fs::remove_file(&ga_tmp);
    assert!(matches!(err, IoError::Unsupported(_)), "got {err:?}");

    // 4. Extensionless PAR1 magic sniff, SNAPPY + Plain, COGZILLA_MAX_ZONES_BYTES & max_features
    let (snappy_bytes, _) = build_geoparquet(
        &[vec![
            RowSpec {
                wkb: encode_wkb(&poly, true, None),
                bbox: None,
                props: BTreeMap::from([
                    ("i32".into(), ZoneValue::Int(-7)),
                    ("flag".into(), ZoneValue::Bool(true)),
                    ("area".into(), ZoneValue::Float(12.5)),
                ]),
            },
            RowSpec {
                wkb: encode_wkb(&pt, true, None),
                bbox: None,
                props: BTreeMap::from([
                    ("i32".into(), ZoneValue::Int(8)),
                    ("flag".into(), ZoneValue::Bool(false)),
                    ("area".into(), ZoneValue::Float(1.25)),
                ]),
            },
        ]],
        &[
            ("i32", TestColKind::Int32 { signed: true }),
            ("flag", TestColKind::Bool),
            ("area", TestColKind::Double),
        ],
        &GeoParquetBuildConfig {
            geom_col: "geometry",
            geo_json: None,
            include_bbox_cols: false,
            codec: CompressionCodec::Snappy,
            use_dict_v2_for_geom: false,
            pad_between_row_groups: 0,
        },
    );
    let extless_tmp = std::env::temp_dir().join(format!("zones_extless_{}", std::process::id()));
    std::fs::write(&extless_tmp, &snappy_bytes).unwrap();
    // Tiny max_zones_bytes triggers InvalidZone
    let tiny_src = CogSource::open_local(&extless_tmp).unwrap();
    assert!(matches!(
        ZoneSource::open(tiny_src, &extless_tmp.to_string_lossy(), 32)
            .await
            .err()
            .unwrap(),
        IoError::InvalidZone(_)
    ));
    let ok_src = CogSource::open_local(&extless_tmp).unwrap();
    let z2 = ZoneSource::open(ok_src, &extless_tmp.to_string_lossy(), 1024 * 1024)
        .await
        .unwrap();
    let mut s2 = z2.prepare_query(None, Some("i32"), None, 1).await.unwrap();
    // 2 rows > max_features=1 -> InvalidZone
    assert!(matches!(
        s2.next_batch().await,
        Err(IoError::InvalidZone(_))
    ));
    let ok_src2 = CogSource::open_local(&extless_tmp).unwrap();
    let z3 = ZoneSource::open(ok_src2, &extless_tmp.to_string_lossy(), 1024 * 1024)
        .await
        .unwrap();
    let mut s3 = z3.prepare_query(None, Some("i32"), None, 10).await.unwrap();
    let b3 = s3.next_batch().await.unwrap().unwrap();
    assert_eq!(b3.len(), 2);
    assert_eq!(b3[0].id, Some(ZoneValue::Int(-7)));
    assert_eq!(b3[0].properties.get("flag"), Some(&ZoneValue::Bool(true)));
    assert_eq!(b3[1].properties.get("area"), Some(&ZoneValue::Float(1.25)));
    let _ = std::fs::remove_file(&extless_tmp);
}

#[tokio::test]
async fn memory_byte_store_reads_fgb_and_geoparquet_zones() {
    use crate::zones_parquet::test_parquet_builder::{
        GeoParquetBuildConfig, RowSpec, TestColKind, build_geoparquet, encode_wkb,
    };
    use cogzilla_io::MemoryByteStore;
    use parqour::CompressionCodec;

    let store = MemoryByteStore::new();

    // 1. FlatGeobuf via ZoneSource::<MemoryByteStore>::open_with_store
    let mut feats = Vec::new();
    for i in 0..8usize {
        let x0 = (i as f64) * 1.0;
        let ring = vec![
            [x0, 0.0],
            [x0 + 0.8, 0.0],
            [x0 + 0.8, 0.8],
            [x0, 0.8],
            [x0, 0.0],
        ];
        let mut props = BTreeMap::new();
        props.insert("zone_id".into(), ZoneValue::String(format!("Z-{i}")));
        feats.push(([x0, 0.0, x0 + 0.8, 0.8], vec![ring], props));
    }
    let fgb_bytes = build_polygon_fgb(
        &feats,
        &[("zone_id", ColumnType::String)],
        Some(4326),
        None,
        4,
    );
    store.insert("mem://zones/test.fgb", fgb_bytes);
    let z_fgb = ZoneSource::<MemoryByteStore>::open_with_store(
        store.clone(),
        "mem://zones/test.fgb",
        1024 * 1024,
    )
    .await
    .unwrap();
    let mut s_fgb = z_fgb
        .prepare_query(Some([0.0, 0.0, 2.5, 2.5]), Some("zone_id"), None, 100)
        .await
        .unwrap();
    let mut fgb_ids = Vec::new();
    while let Some(batch) = s_fgb.next_batch().await.unwrap() {
        for f in batch {
            fgb_ids.push(f.id);
        }
    }
    assert_eq!(
        fgb_ids.len(),
        3,
        "expected 3 FGB features intersecting [0..2.5]"
    );
    assert!(store.requests() >= 1);

    // 2. GeoParquet via ZoneSource::<MemoryByteStore>::open_with_store (exercises 1-RTT get_suffix)
    store.reset_counters();
    let poly = ZoneGeometry::Polygon(vec![vec![
        [0.0, 0.0],
        [2.0, 0.0],
        [2.0, 2.0],
        [0.0, 2.0],
        [0.0, 0.0],
    ]]);
    let (pq_bytes, _) = build_geoparquet(
        &[vec![RowSpec {
            wkb: encode_wkb(&poly, true, None),
            bbox: Some([0.0, 0.0, 2.0, 2.0]),
            props: BTreeMap::from([("id".into(), ZoneValue::Int(42))]),
        }]],
        &[("id", TestColKind::Int32 { signed: true })],
        &GeoParquetBuildConfig {
            geom_col: "geometry",
            geo_json: None,
            include_bbox_cols: true,
            codec: CompressionCodec::Uncompressed,
            use_dict_v2_for_geom: false,
            pad_between_row_groups: 0,
        },
    );
    store.insert("mem://zones/test.parquet", pq_bytes);
    let z_pq = ZoneSource::<MemoryByteStore>::open_with_store(
        store.clone(),
        "mem://zones/test.parquet",
        1024 * 1024,
    )
    .await
    .unwrap();
    // Single 1-RTT suffix read opens small GeoParquet footer!
    assert_eq!(store.requests(), 1);
    let mut s_pq = z_pq
        .prepare_query(Some([0.5, 0.5, 1.5, 1.5]), Some("id"), None, 10)
        .await
        .unwrap();
    let batch = s_pq.next_batch().await.unwrap().unwrap();
    assert_eq!(batch.len(), 1);
    assert_eq!(batch[0].id, Some(ZoneValue::Int(42)));
}
