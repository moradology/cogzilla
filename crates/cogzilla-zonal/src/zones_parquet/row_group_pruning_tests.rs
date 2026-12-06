use super::test_parquet_builder::{
    GeoParquetBuildConfig, RowSpec, TestColKind, build_geoparquet, encode_wkb,
};
use super::*;
use cogzilla_io::MemoryByteStore;
use cogzilla_parquet::CompressionCodec;

fn rect_row(id: i64, bb: [f64; 4]) -> RowSpec {
    let [x0, y0, x1, y1] = bb;
    let poly = ZoneGeometry::Polygon(vec![vec![
        [x0, y0],
        [x1, y0],
        [x1, y1],
        [x0, y1],
        [x0, y0],
    ]]);
    let mut props = BTreeMap::new();
    props.insert("id".to_string(), ZoneValue::Int(id));
    RowSpec {
        wkb: encode_wkb(&poly, true, None),
        bbox: Some(bb),
        props,
    }
}

fn three_rg_geoparquet() -> Vec<u8> {
    let cfg = GeoParquetBuildConfig {
        geom_col: "geometry",
        geo_json: Some(
            serde_json::json!({
                "version": "1.1.0",
                "primary_column": "geometry",
                "columns": {
                    "geometry": {
                        "encoding": "WKB",
                        "geometry_types": ["Polygon"]
                    }
                }
            })
            .to_string(),
        ),
        include_bbox_cols: true,
        codec: CompressionCodec::Uncompressed,
        use_dict_v2_for_geom: false,
        pad_between_row_groups: 0,
    };
    let rgs = vec![
        vec![rect_row(1, [0.0, 0.0, 10.0, 10.0])],
        vec![rect_row(2, [20.0, 20.0, 30.0, 30.0])],
        vec![rect_row(3, [40.0, 40.0, 50.0, 50.0])],
    ];
    build_geoparquet(&rgs, &[("id", TestColKind::Int64 { signed: true })], &cfg).0
}

async fn collect_int_ids(mut stream: GeoparquetFeatureStream<MemoryByteStore>) -> Vec<i64> {
    let mut ids = Vec::new();
    while let Some(batch) = stream.next_batch().await.unwrap() {
        for f in batch {
            if let Some(ZoneValue::Int(id)) = f.id {
                ids.push(id);
            }
        }
    }
    ids
}

#[tokio::test]
async fn row_group_pruning_skips_disjoint_row_groups() {
    let store = MemoryByteStore::new();
    store.insert("mem://three_rg.parquet", three_rg_geoparquet());
    let src = GeoparquetZoneSource::open_with_store(store, "mem://three_rg.parquet", 0)
        .await
        .unwrap();

    let stream = src
        .prepare_query(Some([22.0, 22.0, 28.0, 28.0]), Some("id"), None, 100)
        .await
        .unwrap();
    assert_eq!(stream.surviving_rgs, vec![1]);
    assert_eq!(collect_int_ids(stream).await, vec![2]);
}

#[tokio::test]
async fn row_group_pruning_all_disjoint_sets_zero_matched_count_hint() {
    let store = MemoryByteStore::new();
    store.insert("mem://three_rg.parquet", three_rg_geoparquet());
    let src = GeoparquetZoneSource::open_with_store(store, "mem://three_rg.parquet", 0)
        .await
        .unwrap();

    let mut stream = src
        .prepare_query(Some([100.0, 100.0, 110.0, 110.0]), Some("id"), None, 100)
        .await
        .unwrap();
    assert_eq!(stream.matched_count_hint(), Some(0));
    assert!(stream.next_batch().await.unwrap().is_none());
}

#[tokio::test]
async fn row_group_pruning_keeps_all_intersecting_row_groups() {
    let store = MemoryByteStore::new();
    store.insert("mem://three_rg.parquet", three_rg_geoparquet());
    let src = GeoparquetZoneSource::open_with_store(store, "mem://three_rg.parquet", 0)
        .await
        .unwrap();

    let stream = src
        .prepare_query(Some([5.0, 5.0, 25.0, 25.0]), Some("id"), None, 100)
        .await
        .unwrap();
    assert_eq!(stream.surviving_rgs, vec![0, 1]);
    assert_eq!(collect_int_ids(stream).await, vec![1, 2]);
}

#[tokio::test]
async fn row_group_pruning_keeps_boundary_touching_bbox() {
    let store = MemoryByteStore::new();
    store.insert("mem://three_rg.parquet", three_rg_geoparquet());
    let src = GeoparquetZoneSource::open_with_store(store, "mem://three_rg.parquet", 0)
        .await
        .unwrap();

    // Touches RG 0 at x=10, y=10 without interior overlap.
    let stream = src
        .prepare_query(Some([10.0, 10.0, 15.0, 15.0]), Some("id"), None, 100)
        .await
        .unwrap();
    assert_eq!(stream.surviving_rgs, vec![0]);
    assert_eq!(collect_int_ids(stream).await, vec![1]);
}

#[tokio::test]
async fn row_group_pruning_conservatively_keeps_row_group_without_bbox_cols() {
    let cfg = GeoParquetBuildConfig {
        geom_col: "geometry",
        geo_json: None,
        include_bbox_cols: false,
        codec: CompressionCodec::Uncompressed,
        use_dict_v2_for_geom: false,
        pad_between_row_groups: 0,
    };
    let (bytes, _) = build_geoparquet(
        &[vec![rect_row(42, [0.0, 0.0, 10.0, 10.0])]],
        &[("id", TestColKind::Int64 { signed: true })],
        &cfg,
    );
    let store = MemoryByteStore::new();
    store.insert("mem://no_bbox_col.parquet", bytes);
    let src = GeoparquetZoneSource::open_with_store(store, "mem://no_bbox_col.parquet", 0)
        .await
        .unwrap();

    let stream = src
        .prepare_query(Some([50.0, 50.0, 60.0, 60.0]), Some("id"), None, 100)
        .await
        .unwrap();
    // Row group is conservatively kept for Phase 2 geometry check, then row is filtered out.
    assert_eq!(stream.surviving_rgs, vec![0]);
    assert_eq!(collect_int_ids(stream).await, Vec::<i64>::new());
}
