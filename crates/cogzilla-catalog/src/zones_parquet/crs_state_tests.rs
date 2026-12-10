#[tokio::test]
async fn zone_source_preserves_default_unknown_and_declared_geoparquet_crs_states() {
    use cogzilla_io::{IoError, MemoryByteStore};
    use mini_parquet::geoparquet::GeoCrsState;
    use crate::parquet_fixture::writer::{
        GeoParquetV11Spec, ParquetWriterOptions, WriteColumn, WriteColumnData, encode_wkb_point,
        write_geoparquet_with_raw_crs,
    };
    use crate::zones::{ZoneCrsInfo, ZoneSource};

    let make_file = |crs: Option<serde_json::Value>| {
        let cols = [WriteColumn::required(
            "geometry",
            WriteColumnData::Binary(vec![Some(encode_wkb_point(1.0, 2.0))]),
        )];
        let geo = GeoParquetV11Spec {
            geometry_types: vec!["Point".into()],
            bbox_column: None,
            ..GeoParquetV11Spec::default()
        };
        write_geoparquet_with_raw_crs(&cols, &geo, crs, ParquetWriterOptions::default()).unwrap()
    };

    let store = MemoryByteStore::new();
    store.insert("mem://default.parquet", make_file(None));
    store.insert(
        "mem://unknown.parquet",
        make_file(Some(serde_json::Value::Null)),
    );
    store.insert(
        "mem://crs84.parquet",
        make_file(Some(serde_json::json!({
            "type": "GeographicCRS",
            "name": "WGS 84 (CRS84)",
            "id": { "authority": "OGC", "code": "CRS84" }
        }))),
    );
    store.insert(
        "mem://utm10n.parquet",
        make_file(Some(serde_json::json!({
            "type": "ProjectedCRS",
            "name": "WGS 84 / UTM zone 10N",
            "id": { "authority": "EPSG", "code": 32610 }
        }))),
    );
    store.insert(
        "mem://invalid.parquet",
        make_file(Some(serde_json::json!(4326))),
    );

    let src_default = ZoneSource::open_with_store(store.clone(), "mem://default.parquet", 0)
        .await
        .unwrap();
    assert!(matches!(
        src_default.crs_info(),
        Some(ZoneCrsInfo::GeoParquet(GeoCrsState::DefaultCrs84))
    ));

    let src_unknown = ZoneSource::open_with_store(store.clone(), "mem://unknown.parquet", 0)
        .await
        .unwrap();
    assert!(matches!(
        src_unknown.crs_info(),
        Some(ZoneCrsInfo::GeoParquet(GeoCrsState::Unknown))
    ));

    let src_crs84 = ZoneSource::open_with_store(store.clone(), "mem://crs84.parquet", 0)
        .await
        .unwrap();
    assert!(matches!(
        src_crs84.crs_info(),
        Some(ZoneCrsInfo::GeoParquet(GeoCrsState::Declared(ref crs))) if crs.is_wgs84()
    ));

    let src_utm = ZoneSource::open_with_store(store.clone(), "mem://utm10n.parquet", 0)
        .await
        .unwrap();
    assert!(matches!(
        src_utm.crs_info(),
        Some(ZoneCrsInfo::GeoParquet(GeoCrsState::Declared(ref crs)))
            if !crs.is_wgs84() && crs.code() == Some(32610)
    ));

    let err_invalid = ZoneSource::open_with_store(store, "mem://invalid.parquet", 0)
        .await
        .expect_err("invalid numeric GeoParquet crs must fail on open");
    assert!(
        matches!(err_invalid, IoError::InvalidZone(_)),
        "expected InvalidZone, got {err_invalid:?}"
    );
}
