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

fn single_row_geoparquet(col_name: &str, col_kind: TestColKind, val: ZoneValue) -> MemoryByteStore {
    let mut props = BTreeMap::new();
    props.insert(col_name.to_string(), val);
    let row = RowSpec {
        wkb: encode_wkb(&ZoneGeometry::Point([1.0, 2.0]), true, None),
        bbox: None,
        props,
    };
    let cfg = GeoParquetBuildConfig {
        geom_col: "geometry",
        geo_json: None,
        include_bbox_cols: false,
        codec: CompressionCodec::Uncompressed,
        use_dict_v2_for_geom: false,
        pad_between_row_groups: 0,
    };
    let (bytes, _) = build_geoparquet(&[vec![row]], &[(col_name, col_kind)], &cfg);
    let store = MemoryByteStore::new();
    store.insert("mem://attr.parquet", bytes);
    store
}

#[tokio::test]
async fn extracts_signed_int32_id() {
    let store = single_row_geoparquet(
        "zid",
        TestColKind::Int32 { signed: true },
        ZoneValue::Int(-42),
    );
    let src = GeoparquetZoneSource::open_with_store(store, "mem://attr.parquet", 0)
        .await
        .unwrap();
    let mut stream = src
        .prepare_query(None, Some("zid"), None, 10)
        .await
        .unwrap();
    let feat = stream.next_batch().await.unwrap().unwrap().remove(0);
    assert_eq!(feat.id, Some(ZoneValue::Int(-42)));
    assert_eq!(feat.properties.get("zid"), Some(&ZoneValue::Int(-42)));
}

#[tokio::test]
async fn extracts_unsigned_int32_property() {
    let val = u64::from(u32::MAX);
    let store = single_row_geoparquet(
        "u32_col",
        TestColKind::Int32 { signed: false },
        ZoneValue::UInt(val),
    );
    let src = GeoparquetZoneSource::open_with_store(store, "mem://attr.parquet", 0)
        .await
        .unwrap();
    let mut stream = src.prepare_query(None, None, None, 10).await.unwrap();
    let feat = stream.next_batch().await.unwrap().unwrap().remove(0);
    assert_eq!(feat.properties.get("u32_col"), Some(&ZoneValue::UInt(val)));
}

#[tokio::test]
async fn extracts_signed_int64_id() {
    let val = -9_000_000_000i64;
    let store = single_row_geoparquet(
        "zid64",
        TestColKind::Int64 { signed: true },
        ZoneValue::Int(val),
    );
    let src = GeoparquetZoneSource::open_with_store(store, "mem://attr.parquet", 0)
        .await
        .unwrap();
    let mut stream = src
        .prepare_query(None, Some("zid64"), None, 10)
        .await
        .unwrap();
    let feat = stream.next_batch().await.unwrap().unwrap().remove(0);
    assert_eq!(feat.id, Some(ZoneValue::Int(val)));
}

#[tokio::test]
async fn extracts_unsigned_int64_property() {
    let val = u64::MAX - 7;
    let store = single_row_geoparquet(
        "u64_col",
        TestColKind::Int64 { signed: false },
        ZoneValue::UInt(val),
    );
    let src = GeoparquetZoneSource::open_with_store(store, "mem://attr.parquet", 0)
        .await
        .unwrap();
    let mut stream = src.prepare_query(None, None, None, 10).await.unwrap();
    let feat = stream.next_batch().await.unwrap().unwrap().remove(0);
    assert_eq!(feat.properties.get("u64_col"), Some(&ZoneValue::UInt(val)));
}

#[tokio::test]
async fn extracts_utf8_id() {
    let store = single_row_geoparquet(
        "name",
        TestColKind::String,
        ZoneValue::String("zone-alpha".into()),
    );
    let src = GeoparquetZoneSource::open_with_store(store, "mem://attr.parquet", 0)
        .await
        .unwrap();
    let mut stream = src
        .prepare_query(None, Some("name"), None, 10)
        .await
        .unwrap();
    let feat = stream.next_batch().await.unwrap().unwrap().remove(0);
    assert_eq!(feat.id, Some(ZoneValue::String("zone-alpha".into())));
}

#[tokio::test]
async fn extracts_float64_property() {
    let store = single_row_geoparquet("weight", TestColKind::Double, ZoneValue::Float(3.25));
    let src = GeoparquetZoneSource::open_with_store(store, "mem://attr.parquet", 0)
        .await
        .unwrap();
    let mut stream = src.prepare_query(None, None, None, 10).await.unwrap();
    let feat = stream.next_batch().await.unwrap().unwrap().remove(0);
    assert_eq!(feat.properties.get("weight"), Some(&ZoneValue::Float(3.25)));
}

#[tokio::test]
async fn extracts_bool_property() {
    let store = single_row_geoparquet("active", TestColKind::Bool, ZoneValue::Bool(true));
    let src = GeoparquetZoneSource::open_with_store(store, "mem://attr.parquet", 0)
        .await
        .unwrap();
    let mut stream = src.prepare_query(None, None, None, 10).await.unwrap();
    let feat = stream.next_batch().await.unwrap().unwrap().remove(0);
    assert_eq!(feat.properties.get("active"), Some(&ZoneValue::Bool(true)));
}

#[tokio::test]
async fn extracts_json_property() {
    let raw_json = r#"{"k":1,"tags":["a","b"]}"#;
    let store = single_row_geoparquet("meta", TestColKind::Json, ZoneValue::Json(raw_json.into()));
    let src = GeoparquetZoneSource::open_with_store(store, "mem://attr.parquet", 0)
        .await
        .unwrap();
    let mut stream = src.prepare_query(None, None, None, 10).await.unwrap();
    let feat = stream.next_batch().await.unwrap().unwrap().remove(0);
    assert_eq!(
        feat.properties.get("meta"),
        Some(&ZoneValue::Json(raw_json.into()))
    );
}

#[tokio::test]
async fn extracts_uuid16_property() {
    let uuid = "550e8400-e29b-41d4-a716-446655440000";
    let store = single_row_geoparquet("uid", TestColKind::Uuid16, ZoneValue::String(uuid.into()));
    let src = GeoparquetZoneSource::open_with_store(store, "mem://attr.parquet", 0)
        .await
        .unwrap();
    let mut stream = src.prepare_query(None, None, None, 10).await.unwrap();
    let feat = stream.next_batch().await.unwrap().unwrap().remove(0);
    assert_eq!(
        feat.properties.get("uid"),
        Some(&ZoneValue::String(uuid.into()))
    );
}

#[tokio::test]
async fn extracts_null_values_in_optional_columns() {
    let cols = [
        WriteColumn::optional("id", WriteColumnData::Int32(vec![Some(10), None])),
        WriteColumn::optional("label", WriteColumnData::Utf8(vec![None, Some("b".into())])),
        WriteColumn::optional("score", WriteColumnData::Float64(vec![Some(1.5), None])),
        WriteColumn::required(
            "geometry",
            WriteColumnData::Binary(vec![
                Some(encode_wkb_point(0.0, 0.0)),
                Some(encode_wkb_point(1.0, 1.0)),
            ]),
        ),
    ];
    let geo = GeoParquetSpec::default()
        .with_geometry_types(["Point"])
        .without_bbox_column();
    let bytes = write_geoparquet(&cols, &geo, ParquetWriterOptions::default()).unwrap();
    let store = MemoryByteStore::new();
    store.insert("mem://nulls.parquet", bytes);

    let src = GeoparquetZoneSource::open_with_store(store, "mem://nulls.parquet", 0)
        .await
        .unwrap();
    let mut stream = src.prepare_query(None, Some("id"), None, 10).await.unwrap();
    let batch = stream.next_batch().await.unwrap().unwrap();
    assert_eq!(batch.len(), 2);
    assert_eq!(batch[0].id, Some(ZoneValue::Int(10)));
    assert_eq!(batch[0].properties.get("label"), Some(&ZoneValue::Null));
    assert_eq!(
        batch[0].properties.get("score"),
        Some(&ZoneValue::Float(1.5))
    );
    assert_eq!(batch[1].id, Some(ZoneValue::Null));
    assert_eq!(
        batch[1].properties.get("label"),
        Some(&ZoneValue::String("b".into()))
    );
    assert_eq!(batch[1].properties.get("score"), Some(&ZoneValue::Null));
}

#[tokio::test]
async fn prepare_query_rejects_missing_id_field() {
    let store = single_row_geoparquet("id", TestColKind::Int32 { signed: true }, ZoneValue::Int(1));
    let src = GeoparquetZoneSource::open_with_store(store, "mem://attr.parquet", 0)
        .await
        .unwrap();
    let err = src
        .prepare_query(None, Some("does_not_exist"), None, 10)
        .await
        .unwrap_err();
    assert!(
        matches!(err, IoError::InvalidZone(ref m) if m.contains("does_not_exist")),
        "unexpected error: {err:?}"
    );
}

#[tokio::test]
async fn prepare_query_rejects_missing_projected_column() {
    let store = single_row_geoparquet("id", TestColKind::Int32 { signed: true }, ZoneValue::Int(1));
    let src = GeoparquetZoneSource::open_with_store(store, "mem://attr.parquet", 0)
        .await
        .unwrap();
    let err = src
        .prepare_query(None, None, Some(&["no_such_col".to_string()]), 10)
        .await
        .unwrap_err();
    assert!(
        matches!(err, IoError::InvalidZone(ref m) if m.contains("no_such_col")),
        "unexpected error: {err:?}"
    );
}

#[tokio::test]
async fn prepare_query_projection_keeps_id_out_of_properties_when_unrequested() {
    let mut props = BTreeMap::new();
    props.insert("id".to_string(), ZoneValue::Int(7));
    props.insert("name".to_string(), ZoneValue::String("alpha".into()));
    props.insert("extra".to_string(), ZoneValue::Float(9.5));
    let row = RowSpec {
        wkb: encode_wkb(&ZoneGeometry::Point([0.0, 0.0]), true, None),
        bbox: None,
        props,
    };
    let cfg = GeoParquetBuildConfig {
        geom_col: "geometry",
        geo_json: None,
        include_bbox_cols: false,
        codec: CompressionCodec::Uncompressed,
        use_dict_v2_for_geom: false,
        pad_between_row_groups: 0,
    };
    let (bytes, _) = build_geoparquet(
        &[vec![row]],
        &[
            ("id", TestColKind::Int64 { signed: true }),
            ("name", TestColKind::String),
            ("extra", TestColKind::Double),
        ],
        &cfg,
    );
    let store = MemoryByteStore::new();
    store.insert("mem://proj.parquet", bytes);

    let src = GeoparquetZoneSource::open_with_store(store, "mem://proj.parquet", 0)
        .await
        .unwrap();
    let mut stream = src
        .prepare_query(None, Some("id"), Some(&["name".to_string()]), 10)
        .await
        .unwrap();
    let feat = stream.next_batch().await.unwrap().unwrap().remove(0);
    assert_eq!(feat.id, Some(ZoneValue::Int(7)));
    assert_eq!(feat.properties.len(), 1);
    assert_eq!(
        feat.properties.get("name"),
        Some(&ZoneValue::String("alpha".into()))
    );
    assert!(!feat.properties.contains_key("id"));
    assert!(!feat.properties.contains_key("extra"));
}

#[test]
fn encode_json_str_array_escapes_special_chars() {
    let items = vec![
        Some("a\"b\\c\n\r\t\x01".to_string()),
        None,
        Some("plain".to_string()),
    ];
    assert_eq!(
        encode_json_str_array(&items),
        r#"["a\"b\\c\n\r\t\u0001",null,"plain"]"#
    );
}

#[test]
fn format_uuid_bytes_formats_rfc4122_lowercase_hex() {
    let raw: [u8; 16] = [
        0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32,
        0x10,
    ];
    assert_eq!(
        format_uuid_bytes(&raw),
        "01234567-89ab-cdef-fedc-ba9876543210"
    );
}
