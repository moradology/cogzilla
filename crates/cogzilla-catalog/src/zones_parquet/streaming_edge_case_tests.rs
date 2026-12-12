use super::test_parquet_builder::{
    GeoParquetBuildConfig, RowSpec, TestColKind, build_geoparquet, encode_wkb,
};
use super::*;
use crate::parquet_fixture::writer::{
    GeoParquetSpec, ParquetWriterOptions, WriteColumn, WriteColumnData, encode_wkb_point,
    write_geoparquet,
};
use cogzilla_io::MemoryByteStore;
use parqour::CompressionCodec;

#[tokio::test]
async fn streaming_splits_more_than_64_features_into_bounded_batches() {
    let rows: Vec<RowSpec> = (0..130i64)
        .map(|i| {
            let mut props = BTreeMap::new();
            props.insert("id".to_string(), ZoneValue::Int(i));
            RowSpec {
                wkb: encode_wkb(&ZoneGeometry::Point([i as f64, 0.0]), true, None),
                bbox: None,
                props,
            }
        })
        .collect();
    let cfg = GeoParquetBuildConfig {
        geom_col: "geometry",
        geo_json: None,
        include_bbox_cols: false,
        codec: CompressionCodec::Uncompressed,
        use_dict_v2_for_geom: false,
        pad_between_row_groups: 0,
    };
    let (bytes, _) = build_geoparquet(
        &[rows],
        &[("id", TestColKind::Int64 { signed: true })],
        &cfg,
    );
    let store = MemoryByteStore::new();
    store.insert("mem://many.parquet", bytes);

    let src = GeoparquetZoneSource::open_with_store(store, "mem://many.parquet", 0)
        .await
        .unwrap();
    let mut stream = src
        .prepare_query(None, Some("id"), None, 200)
        .await
        .unwrap();
    let first = stream.next_batch().await.unwrap().unwrap();
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    {
        let trigger = cogzilla_rt::work::CancelTrigger::default();
        let probe = trigger.probe();
        drop(trigger);
        let result = cogzilla_io::cancellation::worker(probe, stream.next_batch()).await;
        assert!(matches!(
            result,
            Err(IoError::Work(cogzilla_rt::WorkError::Cancelled))
        ));
    }
    let mut batch_lens = vec![first.len()];
    while let Some(batch) = stream.next_batch().await.unwrap() {
        batch_lens.push(batch.len());
    }
    assert_eq!(batch_lens, vec![64, 64, 2]);
}

#[tokio::test]
async fn streaming_enforces_max_features_limit() {
    let rows: Vec<RowSpec> = (0..5i64)
        .map(|i| RowSpec {
            wkb: encode_wkb(&ZoneGeometry::Point([i as f64, 0.0]), true, None),
            bbox: None,
            props: BTreeMap::new(),
        })
        .collect();
    let cfg = GeoParquetBuildConfig {
        geom_col: "geometry",
        geo_json: None,
        include_bbox_cols: false,
        codec: CompressionCodec::Uncompressed,
        use_dict_v2_for_geom: false,
        pad_between_row_groups: 0,
    };
    let (bytes, _) = build_geoparquet(&[rows], &[], &cfg);
    let store = MemoryByteStore::new();
    store.insert("mem://limit.parquet", bytes);

    let src = GeoparquetZoneSource::open_with_store(store, "mem://limit.parquet", 0)
        .await
        .unwrap();
    let mut stream = src.prepare_query(None, None, None, 3).await.unwrap();
    let err = stream.next_batch().await.unwrap_err();
    assert!(
        matches!(err, IoError::InvalidZone(ref m) if m.contains("max_features")),
        "unexpected error: {err:?}"
    );
    assert!(matches!(
        stream.next_batch().await,
        Err(IoError::InvalidZone(m)) if m.contains("max_features")
    ));
}

#[tokio::test]
async fn open_enforces_max_zones_bytes_too_small_for_footer() {
    let store = MemoryByteStore::new();
    store.insert("mem://tiny_cap.parquet", vec![0u8; 64]);

    let err = GeoparquetZoneSource::open_with_store(store, "mem://tiny_cap.parquet", 8)
        .await
        .unwrap_err();
    assert!(
        matches!(err, IoError::InvalidZone(ref m) if m.contains("max_zones_bytes")),
        "unexpected error: {err:?}"
    );
}

#[tokio::test]
async fn streaming_reads_dictionary_v2_encoded_geometry() {
    let rows = vec![
        RowSpec {
            wkb: encode_wkb(&ZoneGeometry::Point([1.0, 2.0]), true, None),
            bbox: None,
            props: BTreeMap::new(),
        },
        RowSpec {
            wkb: encode_wkb(&ZoneGeometry::Point([3.0, 4.0]), true, None),
            bbox: None,
            props: BTreeMap::new(),
        },
    ];
    let cfg = GeoParquetBuildConfig {
        geom_col: "geometry",
        geo_json: None,
        include_bbox_cols: false,
        codec: CompressionCodec::Uncompressed,
        use_dict_v2_for_geom: true,
        pad_between_row_groups: 0,
    };
    let (bytes, _) = build_geoparquet(&[rows], &[], &cfg);
    let store = MemoryByteStore::new();
    store.insert("mem://dict_v2.parquet", bytes);

    let src = GeoparquetZoneSource::open_with_store(store, "mem://dict_v2.parquet", 0)
        .await
        .unwrap();
    let mut stream = src.prepare_query(None, None, None, 10).await.unwrap();
    let batch = stream.next_batch().await.unwrap().unwrap();
    assert_eq!(batch.len(), 2);
    assert_eq!(batch[0].geometry, ZoneGeometry::Point([1.0, 2.0]));
    assert_eq!(batch[1].geometry, ZoneGeometry::Point([3.0, 4.0]));
}

fn null_wkb_geoparquet() -> MemoryByteStore {
    let cols = [
        WriteColumn::required("id", WriteColumnData::Int32(vec![Some(1), Some(2)])),
        WriteColumn::optional(
            "geometry",
            WriteColumnData::Binary(vec![None, Some(encode_wkb_point(5.0, 6.0))]),
        ),
    ];
    let geo = GeoParquetSpec::default()
        .with_geometry_types(["Point"])
        .without_bbox_column();
    let bytes = write_geoparquet(&cols, &geo, ParquetWriterOptions::default()).unwrap();
    let store = MemoryByteStore::new();
    store.insert("mem://null_geom.parquet", bytes);
    store
}

#[tokio::test]
async fn streaming_yields_null_wkb_geometry_when_unfiltered() {
    let store = null_wkb_geoparquet();
    let src = GeoparquetZoneSource::open_with_store(store, "mem://null_geom.parquet", 0)
        .await
        .unwrap();
    let mut stream = src.prepare_query(None, Some("id"), None, 10).await.unwrap();
    let batch = stream.next_batch().await.unwrap().unwrap();
    assert_eq!(batch.len(), 2);
    assert_eq!(batch[0].geometry, ZoneGeometry::Null);
    assert_eq!(batch[1].geometry, ZoneGeometry::Point([5.0, 6.0]));
}

#[tokio::test]
async fn streaming_excludes_null_wkb_geometry_when_bbox_filtered() {
    let store = null_wkb_geoparquet();
    let src = GeoparquetZoneSource::open_with_store(store, "mem://null_geom.parquet", 0)
        .await
        .unwrap();
    let mut stream = src
        .prepare_query(Some([0.0, 0.0, 10.0, 10.0]), Some("id"), None, 10)
        .await
        .unwrap();
    let filtered = stream.next_batch().await.unwrap().unwrap();
    assert_eq!(filtered.len(), 1);
    assert_eq!(filtered[0].id, Some(ZoneValue::Int(2)));
}

#[tokio::test]
async fn flat_property_columns_excludes_primary_geometry_and_nested_bbox() {
    let cfg = GeoParquetBuildConfig {
        geom_col: "geometry",
        geo_json: None,
        include_bbox_cols: true,
        codec: CompressionCodec::Uncompressed,
        use_dict_v2_for_geom: false,
        pad_between_row_groups: 0,
    };
    let row = RowSpec {
        wkb: encode_wkb(&ZoneGeometry::Point([0.0, 0.0]), true, None),
        bbox: Some([0.0, 0.0, 0.0, 0.0]),
        props: BTreeMap::new(),
    };
    let (bytes, _) = build_geoparquet(
        &[vec![row]],
        &[
            ("id", TestColKind::Int32 { signed: true }),
            ("label", TestColKind::String),
        ],
        &cfg,
    );
    let store = MemoryByteStore::new();
    store.insert("mem://flat_cols.parquet", bytes);

    let src = GeoparquetZoneSource::open_with_store(store, "mem://flat_cols.parquet", 0)
        .await
        .unwrap();
    assert_eq!(src.flat_property_columns(), vec!["id", "label"]);
}
