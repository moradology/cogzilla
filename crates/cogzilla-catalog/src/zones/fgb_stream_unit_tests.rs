use cogzilla_io::MemoryByteStore;

use super::test_fgb_builder::{PolygonFgbFeature, build_polygon_fgb};
use super::*;

fn unit_square_feature(x0: f64, y0: f64, id: i64, label: &str) -> PolygonFgbFeature {
    let bbox = [x0, y0, x0 + 1.0, y0 + 1.0];
    let ring = vec![
        [x0, y0],
        [x0 + 1.0, y0],
        [x0 + 1.0, y0 + 1.0],
        [x0, y0 + 1.0],
        [x0, y0],
    ];
    let mut props = BTreeMap::new();
    props.insert("id".into(), ZoneValue::Int(id));
    props.insert("label".into(), ZoneValue::String(label.into()));
    (bbox, vec![ring], props)
}

fn default_cols() -> &'static [(&'static str, ColumnType)] {
    &[("id", ColumnType::Int), ("label", ColumnType::String)]
}

#[tokio::test]
async fn fgb_source_rejects_bad_magic_bytes() {
    let store = MemoryByteStore::new();
    store.insert("mem://bad.fgb", b"NOT_A_FLATGEOBUF_FILE".to_vec());
    let err = FgbZoneSource::open_with_store(store, "mem://bad.fgb", 1024 * 1024)
        .await
        .unwrap_err();
    assert!(matches!(err, IoError::InvalidZone(_)));
}

#[tokio::test]
async fn fgb_source_rejects_parquet_uri() {
    let store = MemoryByteStore::new();
    store.insert("mem://zones.parquet", b"PAR1xxxxPAR1".to_vec());
    let err = FgbZoneSource::open_with_store(store, "mem://zones.parquet", 1024 * 1024)
        .await
        .unwrap_err();
    assert!(matches!(err, IoError::InvalidZone(_)));
}

#[tokio::test]
async fn fgb_source_rejects_par1_magic_bytes() {
    let store = MemoryByteStore::new();
    store.insert("mem://disguised.fgb", b"PAR1xxxxxxxxxxxx".to_vec());
    let err = FgbZoneSource::open_with_store(store, "mem://disguised.fgb", 1024 * 1024)
        .await
        .unwrap_err();
    assert!(matches!(err, IoError::InvalidZone(_)));
}

#[tokio::test]
async fn fgb_source_rejects_max_zones_bytes_below_12() {
    let fgb = build_polygon_fgb(
        &[unit_square_feature(0.0, 0.0, 1, "a")],
        default_cols(),
        Some(4326),
        None,
        16,
    );
    let store = MemoryByteStore::new();
    store.insert("mem://small_cap.fgb", fgb);
    let err = FgbZoneSource::open_with_store(store, "mem://small_cap.fgb", 11)
        .await
        .unwrap_err();
    assert!(matches!(err, IoError::InvalidZone(_)));
}

#[tokio::test]
async fn fgb_source_rejects_invalid_header_size_below_4() {
    let mut raw = Vec::new();
    raw.extend_from_slice(MAGIC_FGB_V3);
    raw.push(0x01);
    raw.extend_from_slice(&2u32.to_le_bytes()); // header_size = 2 < 4
    raw.extend_from_slice(&[0u8; 16]);
    let store = MemoryByteStore::new();
    store.insert("mem://bad_hdr_sz.fgb", raw);
    let err = FgbZoneSource::open_with_store(store, "mem://bad_hdr_sz.fgb", 1024 * 1024)
        .await
        .unwrap_err();
    assert!(matches!(err, IoError::InvalidZone(_)));
}

#[tokio::test]
async fn fgb_source_rejects_header_exceeding_max_zones_bytes() {
    let fgb = build_polygon_fgb(
        &[unit_square_feature(0.0, 0.0, 1, "a")],
        default_cols(),
        Some(4326),
        None,
        16,
    );
    let store = MemoryByteStore::new();
    store.insert("mem://hdr_cap.fgb", fgb);
    // Cap is >= 12 so initial sniff runs, but smaller than 12 + header_size.
    let err = FgbZoneSource::open_with_store(store, "mem://hdr_cap.fgb", 20)
        .await
        .unwrap_err();
    assert!(matches!(err, IoError::InvalidZone(_)));
}

#[tokio::test]
async fn fgb_source_column_projection_retains_only_requested_columns() {
    let fgb = build_polygon_fgb(
        &[unit_square_feature(0.0, 0.0, 7, "forest")],
        default_cols(),
        Some(4326),
        None,
        16,
    );
    let store = MemoryByteStore::new();
    store.insert("mem://proj.fgb", fgb);
    let src = FgbZoneSource::open_with_store(store, "mem://proj.fgb", 1024 * 1024)
        .await
        .unwrap();
    let mut stream = src
        .prepare_query_with_columns(None, Some("id"), Some(&["label".to_string()]), 10)
        .await
        .unwrap();
    let batch = stream.next_batch().await.unwrap().unwrap();
    assert_eq!(batch.len(), 1);
    assert_eq!(batch[0].id, Some(ZoneValue::Int(7)));
    assert_eq!(
        batch[0].properties.get("label"),
        Some(&ZoneValue::String("forest".into()))
    );
    assert!(!batch[0].properties.contains_key("id"));
}

#[tokio::test]
async fn fgb_source_rejects_unknown_column_in_projection() {
    let fgb = build_polygon_fgb(
        &[unit_square_feature(0.0, 0.0, 1, "a")],
        default_cols(),
        Some(4326),
        None,
        16,
    );
    let store = MemoryByteStore::new();
    store.insert("mem://bad_col.fgb", fgb);
    let src = FgbZoneSource::open_with_store(store, "mem://bad_col.fgb", 1024 * 1024)
        .await
        .unwrap();
    let err = src
        .prepare_query_with_columns(None, None, Some(&["nonexistent".to_string()]), 10)
        .await
        .unwrap_err();
    assert!(matches!(err, IoError::InvalidZone(_)));
}

#[tokio::test]
async fn fgb_source_disjoint_envelope_returns_empty_immediately() {
    let fgb = build_polygon_fgb(
        &[unit_square_feature(0.0, 0.0, 1, "a")],
        default_cols(),
        Some(4326),
        None,
        16,
    );
    let store = MemoryByteStore::new();
    store.insert("mem://disjoint.fgb", fgb);
    let src = FgbZoneSource::open_with_store(store.clone(), "mem://disjoint.fgb", 1024 * 1024)
        .await
        .unwrap();
    let reqs_after_open = store.requests();
    let mut stream = src
        .prepare_query(Some([50.0, 50.0, 60.0, 60.0]), Some("id"), 10)
        .await
        .unwrap();
    assert_eq!(stream.matched_count_hint(), Some(0));
    assert_eq!(store.requests(), reqs_after_open);
    assert!(stream.next_batch().await.unwrap().is_none());
}

#[tokio::test]
async fn fgb_source_boundary_touching_bbox_keeps_feature() {
    let fgb = build_polygon_fgb(
        &[
            unit_square_feature(0.0, 0.0, 1, "touch"),
            unit_square_feature(5.0, 5.0, 2, "far"),
        ],
        default_cols(),
        Some(4326),
        None,
        16,
    );
    let store = MemoryByteStore::new();
    store.insert("mem://touch.fgb", fgb);
    let src = FgbZoneSource::open_with_store(store, "mem://touch.fgb", 1024 * 1024)
        .await
        .unwrap();
    // Shares exact corner (1.0, 1.0) with feature 1.
    let mut stream = src
        .prepare_query(Some([1.0, 1.0, 2.0, 2.0]), Some("id"), 10)
        .await
        .unwrap();
    let batch = stream.next_batch().await.unwrap().unwrap();
    assert_eq!(batch.len(), 1);
    assert_eq!(batch[0].id, Some(ZoneValue::Int(1)));
}

#[tokio::test]
async fn fgb_source_indexed_max_features_exceeded_returns_invalid_zone() {
    let feats = [
        unit_square_feature(0.0, 0.0, 1, "a"),
        unit_square_feature(2.0, 0.0, 2, "b"),
        unit_square_feature(4.0, 0.0, 3, "c"),
    ];
    let fgb = build_polygon_fgb(&feats, default_cols(), Some(4326), None, 16);
    let store = MemoryByteStore::new();
    store.insert("mem://max_feats.fgb", fgb);
    let src = FgbZoneSource::open_with_store(store, "mem://max_feats.fgb", 1024 * 1024)
        .await
        .unwrap();
    let err = src.prepare_query(None, Some("id"), 2).await.unwrap_err();
    assert!(matches!(err, IoError::InvalidZone(_)));
}

#[tokio::test]
async fn fgb_source_indexed_max_features_exact_match_succeeds() {
    let feats = [
        unit_square_feature(0.0, 0.0, 1, "a"),
        unit_square_feature(2.0, 0.0, 2, "b"),
    ];
    let fgb = build_polygon_fgb(&feats, default_cols(), Some(4326), None, 16);
    let store = MemoryByteStore::new();
    store.insert("mem://exact_max.fgb", fgb);
    let src = FgbZoneSource::open_with_store(store, "mem://exact_max.fgb", 1024 * 1024)
        .await
        .unwrap();
    let mut stream = src.prepare_query(None, Some("id"), 2).await.unwrap();
    let batch = stream.next_batch().await.unwrap().unwrap();
    assert_eq!(batch.len(), 2);
}

#[tokio::test]
async fn fgb_source_empty_file_yields_none() {
    let fgb = build_polygon_fgb(&[], default_cols(), Some(4326), None, 16);
    let store = MemoryByteStore::new();
    store.insert("mem://empty.fgb", fgb);
    let src = FgbZoneSource::open_with_store(store, "mem://empty.fgb", 1024 * 1024)
        .await
        .unwrap();
    assert_eq!(src.header().features_count, 0);
    let mut stream = src.prepare_query(None, Some("id"), 10).await.unwrap();
    assert!(stream.next_batch().await.unwrap().is_none());
}

#[tokio::test]
async fn fgb_source_indexed_streams_multiple_batches_above_64_features() {
    let feats: Vec<_> = (0..70)
        .map(|i| unit_square_feature((i as f64) * 2.0, 0.0, i as i64, "cell"))
        .collect();
    let fgb = build_polygon_fgb(&feats, default_cols(), Some(4326), None, 16);
    let store = MemoryByteStore::new();
    store.insert("mem://batch70.fgb", fgb);
    let src = FgbZoneSource::open_with_store(store, "mem://batch70.fgb", 1024 * 1024)
        .await
        .unwrap();
    let mut stream = src.prepare_query(None, Some("id"), 0).await.unwrap();
    assert_eq!(stream.matched_count_hint(), Some(70));
    let b1 = stream.next_batch().await.unwrap().unwrap();
    let b2 = stream.next_batch().await.unwrap().unwrap();
    assert_eq!(b1.len(), 64);
    assert_eq!(b2.len(), 6);
    assert!(stream.next_batch().await.unwrap().is_none());
}

#[tokio::test]
async fn fgb_source_unindexed_bbox_filter_skips_disjoint_features() {
    let feats = [
        unit_square_feature(0.0, 0.0, 10, "hit"),
        unit_square_feature(10.0, 10.0, 20, "miss"),
        unit_square_feature(1.0, 0.0, 30, "touch"),
    ];
    let fgb = build_polygon_fgb(&feats, default_cols(), Some(4326), None, 0);
    let store = MemoryByteStore::new();
    store.insert("mem://unindexed_bbox.fgb", fgb);
    let src = FgbZoneSource::open_with_store(store, "mem://unindexed_bbox.fgb", 1024 * 1024)
        .await
        .unwrap();
    let mut stream = src
        .prepare_query(Some([0.5, 0.5, 1.0, 1.0]), Some("id"), 10)
        .await
        .unwrap();
    assert_eq!(stream.matched_count_hint(), None);
    let batch = stream.next_batch().await.unwrap().unwrap();
    let ids: Vec<_> = batch.iter().map(|f| f.id.clone()).collect();
    assert_eq!(
        ids,
        vec![Some(ZoneValue::Int(10)), Some(ZoneValue::Int(30))]
    );
    assert!(stream.next_batch().await.unwrap().is_none());
}

#[tokio::test]
async fn fgb_source_unindexed_filtered_oversized_feature_keeps_streaming() {
    // ~1.1 MB of ring coordinates: larger than the 1 MiB sequential read window, outside the bbox.
    let (bbox, mut rings, props) = unit_square_feature(100.0, 0.0, 1, "big");
    rings[0].splice(
        1..1,
        (1..70_000).map(|k| [100.0 + f64::from(k) / 70_000.0, 0.0]),
    );
    let feats = [
        (bbox, rings, props),
        unit_square_feature(0.0, 0.0, 2, "a"),
        unit_square_feature(0.0, 0.0, 3, "b"),
    ];
    let fgb = build_polygon_fgb(&feats, default_cols(), Some(4326), None, 0);
    let store = MemoryByteStore::new();
    store.insert("mem://oversized.fgb", fgb);
    let src = FgbZoneSource::open_with_store(store, "mem://oversized.fgb", 4 << 20)
        .await
        .unwrap();
    let mut stream = src
        .prepare_query(Some([-1.0, -1.0, 2.0, 2.0]), Some("id"), 0)
        .await
        .unwrap();
    let batch = stream.next_batch().await.unwrap().unwrap();
    let ids: Vec<_> = batch.iter().map(|f| f.id.clone()).collect();
    assert_eq!(ids, vec![Some(ZoneValue::Int(2)), Some(ZoneValue::Int(3))]);
    assert!(stream.next_batch().await.unwrap().is_none());
}

#[tokio::test]
async fn fgb_source_unindexed_max_features_exceeded_returns_invalid_zone() {
    let feats = [
        unit_square_feature(0.0, 0.0, 1, "a"),
        unit_square_feature(2.0, 0.0, 2, "b"),
    ];
    let fgb = build_polygon_fgb(&feats, default_cols(), Some(4326), None, 0);
    let store = MemoryByteStore::new();
    store.insert("mem://unindexed_max.fgb", fgb);
    let src = FgbZoneSource::open_with_store(store, "mem://unindexed_max.fgb", 1024 * 1024)
        .await
        .unwrap();
    let mut stream = src.prepare_query(None, Some("id"), 1).await.unwrap();
    assert!(matches!(
        stream.next_batch().await,
        Err(IoError::InvalidZone(_))
    ));
}

#[tokio::test]
async fn fgb_source_polygon_with_hole_roundtrips_through_stream() {
    let exterior = vec![
        [0.0, 0.0],
        [10.0, 0.0],
        [10.0, 10.0],
        [0.0, 10.0],
        [0.0, 0.0],
    ];
    let hole = vec![[3.0, 3.0], [7.0, 3.0], [7.0, 7.0], [3.0, 7.0], [3.0, 3.0]];
    let mut props = BTreeMap::new();
    props.insert("id".into(), ZoneValue::Int(5));
    let fgb = build_polygon_fgb(
        &[(
            [0.0, 0.0, 10.0, 10.0],
            vec![exterior.clone(), hole.clone()],
            props,
        )],
        &[("id", ColumnType::Int)],
        Some(4326),
        None,
        16,
    );
    let store = MemoryByteStore::new();
    store.insert("mem://hole.fgb", fgb);
    let src = FgbZoneSource::open_with_store(store, "mem://hole.fgb", 1024 * 1024)
        .await
        .unwrap();
    let mut stream = src.prepare_query(None, Some("id"), 10).await.unwrap();
    let batch = stream.next_batch().await.unwrap().unwrap();
    assert_eq!(
        batch[0].geometry,
        ZoneGeometry::Polygon(vec![exterior, hole])
    );
}

#[tokio::test]
async fn zone_source_extensionless_sniffs_fgb_magic_bytes() {
    let fgb = build_polygon_fgb(
        &[unit_square_feature(0.0, 0.0, 42, "sniffed")],
        default_cols(),
        Some(3857),
        Some("PROJCS[\"WebMercator\"]"),
        16,
    );
    let store = MemoryByteStore::new();
    store.insert("mem://presigned/object_without_ext", fgb);
    let zsrc =
        ZoneSource::open_with_store(store, "mem://presigned/object_without_ext", 1024 * 1024)
            .await
            .unwrap();
    assert_eq!(zsrc.file_bbox(), Some([0.0, 0.0, 1.0, 1.0]));
    match zsrc.crs_info() {
        Some(ZoneCrsInfo::Fgb(meta)) => {
            assert_eq!(meta.code, 3857);
            assert_eq!(meta.wkt.as_deref(), Some("PROJCS[\"WebMercator\"]"));
        }
        other => panic!("expected FGB CRS info, got {other:?}"),
    }
    let mut stream = zsrc
        .prepare_query(None, Some("id"), None, 10)
        .await
        .unwrap();
    let batch = stream.next_batch().await.unwrap().unwrap();
    assert_eq!(batch.len(), 1);
    assert_eq!(batch[0].id, Some(ZoneValue::Int(42)));
}

#[tokio::test]
async fn zone_source_extensionless_rejects_unknown_magic_bytes() {
    let store = MemoryByteStore::new();
    store.insert(
        "mem://presigned/unknown",
        b"RANDOM_GARBAGE_BYTES_1234".to_vec(),
    );
    let err = ZoneSource::open_with_store(store, "mem://presigned/unknown", 1024 * 1024)
        .await
        .unwrap_err();
    assert!(matches!(err, IoError::InvalidZone(_)));
}

#[tokio::test]
async fn zone_source_extensionless_rejects_max_zones_bytes_below_12() {
    let fgb = build_polygon_fgb(
        &[unit_square_feature(0.0, 0.0, 1, "a")],
        default_cols(),
        Some(4326),
        None,
        16,
    );
    let store = MemoryByteStore::new();
    store.insert("mem://presigned/tiny_cap", fgb);
    let err = ZoneSource::open_with_store(store, "mem://presigned/tiny_cap", 8)
        .await
        .unwrap_err();
    assert!(matches!(err, IoError::InvalidZone(_)));
}
