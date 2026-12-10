use super::test_parquet_builder::{
    GeoParquetBuildConfig, RowSpec, TestColKind, build_geoparquet, encode_wkb,
};
use super::*;
use cogzilla_io::MemoryByteStore;
use mini_parquet::CompressionCodec;
use crate::parquet_fixture::writer::{
    GeoParquetV11Spec, ParquetWriterOptions, WriteColumn, WriteColumnData, encode_wkb_point,
    write_geoparquet,
};

fn point_row(x: f64, y: f64) -> RowSpec {
    RowSpec {
        wkb: encode_wkb(&ZoneGeometry::Point([x, y]), true, None),
        bbox: Some([x, y, x, y]),
        props: BTreeMap::new(),
    }
}

#[tokio::test]
async fn geoparquet_parses_custom_primary_column_name() {
    let geo = serde_json::json!({
        "version": "1.1.0",
        "primary_column": "geom",
        "columns": {
            "geom": {
                "encoding": "WKB",
                "geometry_types": ["Point"]
            }
        }
    });
    let cfg = GeoParquetBuildConfig {
        geom_col: "geom",
        geo_json: Some(geo.to_string()),
        include_bbox_cols: false,
        codec: CompressionCodec::Uncompressed,
        use_dict_v2_for_geom: false,
        pad_between_row_groups: 0,
    };
    let (bytes, _) = build_geoparquet(&[vec![point_row(3.0, 4.0)]], &[], &cfg);
    let store = MemoryByteStore::new();
    store.insert("mem://custom_primary.parquet", bytes);

    let src =
        GeoparquetZoneSource::open_with_store(store, "mem://custom_primary.parquet", 0)
            .await
            .unwrap();
    assert_eq!(src.geo_metadata().unwrap().primary_column(), "geom");
    let mut stream = src.prepare_query(None, None, None, 10).await.unwrap();
    let batch = stream.next_batch().await.unwrap().unwrap();
    assert_eq!(batch.len(), 1);
    assert_eq!(batch[0].geometry, ZoneGeometry::Point([3.0, 4.0]));
}

#[tokio::test]
async fn geoparquet_extracts_file_level_bbox_from_geo_metadata() {
    let geo = serde_json::json!({
        "version": "1.1.0",
        "primary_column": "geometry",
        "columns": {
            "geometry": {
                "encoding": "WKB",
                "geometry_types": ["Point"],
                "bbox": [-10.0, -5.0, 20.0, 15.0]
            }
        }
    });
    let cfg = GeoParquetBuildConfig {
        geom_col: "geometry",
        geo_json: Some(geo.to_string()),
        include_bbox_cols: false,
        codec: CompressionCodec::Uncompressed,
        use_dict_v2_for_geom: false,
        pad_between_row_groups: 0,
    };
    let (bytes, _) = build_geoparquet(&[vec![point_row(1.0, 2.0)]], &[], &cfg);
    let store = MemoryByteStore::new();
    store.insert("mem://file_bbox.parquet", bytes);

    let src = GeoparquetZoneSource::open_with_store(store, "mem://file_bbox.parquet", 0)
        .await
        .unwrap();
    assert_eq!(src.file_bbox(), Some([-10.0, -5.0, 20.0, 15.0]));
    assert_eq!(
        src.file_bounds_evidence(),
        SpatialBoundEvidence::KnownOuterBound([-10.0, -5.0, 20.0, 15.0])
    );
}

#[tokio::test]
async fn geoparquet_extracts_declared_epsg_crs() {
    let cols = [WriteColumn::required(
        "geometry",
        WriteColumnData::Binary(vec![Some(encode_wkb_point(500_000.0, 4_500_000.0))]),
    )];
    let geo = GeoParquetV11Spec {
        geometry_types: vec!["Point".into()],
        bbox_column: None,
        crs: mini_parquet::geoparquet::GeoCrsState::Declared(
            mini_parquet::geoparquet::GeoCrs::from_json(&serde_json::json!({
                "type": "ProjectedCRS",
                "name": "WGS 84 / UTM zone 33N",
                "id": { "authority": "EPSG", "code": 32633
        ..Default::default()
    }
            }))
            .unwrap(),
        ),
        ..GeoParquetV11Spec::default()
    };
    let bytes = write_geoparquet(&cols, &geo, ParquetWriterOptions::default()).unwrap();
    let store = MemoryByteStore::new();
    store.insert("mem://epsg32633.parquet", bytes);

    let src = GeoparquetZoneSource::open_with_store(store, "mem://epsg32633.parquet", 0)
        .await
        .unwrap();
    let crs = src.geo_crs().expect("declared CRS should be extracted");
    assert_eq!(crs.code(), Some(32633));
    assert!(!crs.is_wgs84());
}

#[tokio::test]
async fn geoparquet_extracts_covering_bbox_columns() {
    let geo = serde_json::json!({
        "version": "1.1.0",
        "primary_column": "geometry",
        "columns": {
            "geometry": {
                "encoding": "WKB",
                "geometry_types": ["Point"],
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
    });
    let cfg = GeoParquetBuildConfig {
        geom_col: "geometry",
        geo_json: Some(geo.to_string()),
        include_bbox_cols: true,
        codec: CompressionCodec::Uncompressed,
        use_dict_v2_for_geom: false,
        pad_between_row_groups: 0,
    };
    let (bytes, _) = build_geoparquet(&[vec![point_row(2.0, 3.0)]], &[], &cfg);
    let store = MemoryByteStore::new();
    store.insert("mem://covering.parquet", bytes);

    let src = GeoparquetZoneSource::open_with_store(store, "mem://covering.parquet", 0)
        .await
        .unwrap();
    // No file-level bbox in geo JSON, so file_bbox is aggregated from RG covering bbox stats.
    assert_eq!(src.file_bbox(), Some([2.0, 3.0, 2.0, 3.0]));
}

#[tokio::test]
async fn geoparquet_opens_plain_parquet_without_geo_metadata() {
    let cfg = GeoParquetBuildConfig {
        geom_col: "geometry",
        geo_json: None,
        include_bbox_cols: false,
        codec: CompressionCodec::Uncompressed,
        use_dict_v2_for_geom: false,
        pad_between_row_groups: 0,
    };
    let (bytes, _) = build_geoparquet(&[vec![point_row(7.0, 8.0)]], &[], &cfg);
    let store = MemoryByteStore::new();
    store.insert("mem://plain.parquet", bytes);

    let src = GeoparquetZoneSource::open_with_store(store, "mem://plain.parquet", 0)
        .await
        .unwrap();
    assert!(src.geo_metadata().is_none());
    assert!(src.geo_crs_state().is_none());
    assert!(src.geo_crs().is_none());
    assert_eq!(src.file_bbox(), None);
}

#[tokio::test]
async fn geoparquet_rejects_malformed_geo_json() {
    let cfg = GeoParquetBuildConfig {
        geom_col: "geometry",
        geo_json: Some("{not-valid-json".to_string()),
        include_bbox_cols: false,
        codec: CompressionCodec::Uncompressed,
        use_dict_v2_for_geom: false,
        pad_between_row_groups: 0,
    };
    let (bytes, _) = build_geoparquet(&[vec![point_row(0.0, 0.0)]], &[], &cfg);
    let store = MemoryByteStore::new();
    store.insert("mem://bad_geo.parquet", bytes);

    let err = GeoparquetZoneSource::open_with_store(store, "mem://bad_geo.parquet", 0)
        .await
        .unwrap_err();
    assert!(matches!(err, IoError::InvalidZone(_)));
}

#[tokio::test]
async fn geoparquet_rejects_non_wkb_geometry_encoding() {
    let geo = serde_json::json!({
        "version": "1.1.0",
        "primary_column": "geometry",
        "columns": {
            "geometry": {
                "encoding": "point",
                "geometry_types": ["Point"]
            }
        }
    });
    let cfg = GeoParquetBuildConfig {
        geom_col: "geometry",
        geo_json: Some(geo.to_string()),
        include_bbox_cols: false,
        codec: CompressionCodec::Uncompressed,
        use_dict_v2_for_geom: false,
        pad_between_row_groups: 0,
    };
    let (bytes, _) = build_geoparquet(&[vec![point_row(0.0, 0.0)]], &[], &cfg);
    let store = MemoryByteStore::new();
    store.insert("mem://native_enc.parquet", bytes);

    let err = GeoparquetZoneSource::open_with_store(store, "mem://native_enc.parquet", 0)
        .await
        .unwrap_err();
    assert!(matches!(err, IoError::Unsupported(_)));
}

#[tokio::test]
async fn geoparquet_rejects_missing_geometry_column() {
    let geo = serde_json::json!({
        "version": "1.1.0",
        "primary_column": "missing_geom",
        "columns": {
            "missing_geom": {
                "encoding": "WKB",
                "geometry_types": ["Point"]
            }
        }
    });
    let cfg = GeoParquetBuildConfig {
        geom_col: "geometry",
        geo_json: Some(geo.to_string()),
        include_bbox_cols: false,
        codec: CompressionCodec::Uncompressed,
        use_dict_v2_for_geom: false,
        pad_between_row_groups: 0,
    };
    let (bytes, _) = build_geoparquet(
        &[vec![point_row(0.0, 0.0)]],
        &[("id", TestColKind::Int32 { signed: true })],
        &cfg,
    );
    let store = MemoryByteStore::new();
    store.insert("mem://missing_geom.parquet", bytes);

    let err = GeoparquetZoneSource::open_with_store(store, "mem://missing_geom.parquet", 0)
        .await
        .unwrap_err();
    assert!(matches!(err, IoError::InvalidZone(_)));
}

#[tokio::test]
async fn geoparquet_rejects_missing_parquet_magic() {
    let store = MemoryByteStore::new();
    store.insert("mem://not_parquet.parquet", vec![0u8; 64]);

    let err = GeoparquetZoneSource::open_with_store(store, "mem://not_parquet.parquet", 0)
        .await
        .unwrap_err();
    assert!(
        matches!(err, IoError::InvalidZone(ref m) if m.contains("PAR1")),
        "unexpected error: {err:?}"
    );
}
