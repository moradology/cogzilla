use super::*;
use serde_json::json;

#[test]
fn json_to_zone_geometry_parses_all_seven_types() {
    assert_eq!(
        json_to_zone_geometry(&json!({"type": "Point", "coordinates": [1.0, 2.0, 3.0]})),
        ZoneGeometry::Point([1.0, 2.0])
    );
    assert_eq!(
        json_to_zone_geometry(&json!({
            "type": "MultiPoint",
            "coordinates": [[1.0, 2.0], [3.0, 4.0]]
        })),
        ZoneGeometry::MultiPoint(vec![[1.0, 2.0], [3.0, 4.0]])
    );
    assert_eq!(
        json_to_zone_geometry(&json!({
            "type": "LineString",
            "coordinates": [[0.0, 0.0], [5.0, 5.0]]
        })),
        ZoneGeometry::LineString(vec![[0.0, 0.0], [5.0, 5.0]])
    );
    assert_eq!(
        json_to_zone_geometry(&json!({
            "type": "MultiLineString",
            "coordinates": [[[0.0, 0.0], [1.0, 1.0]], [[2.0, 2.0], [3.0, 3.0]]]
        })),
        ZoneGeometry::MultiLineString(vec![
            vec![[0.0, 0.0], [1.0, 1.0]],
            vec![[2.0, 2.0], [3.0, 3.0]],
        ])
    );
    assert_eq!(
        json_to_zone_geometry(&json!({
            "type": "Polygon",
            "coordinates": [[[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 0.0]]]
        })),
        ZoneGeometry::Polygon(vec![vec![[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 0.0]]])
    );
    assert_eq!(
        json_to_zone_geometry(&json!({
            "type": "MultiPolygon",
            "coordinates": [
                [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]]],
                [[[2.0, 2.0], [3.0, 2.0], [3.0, 3.0], [2.0, 2.0]]]
            ]
        })),
        ZoneGeometry::MultiPolygon(vec![
            vec![vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]]],
            vec![vec![[2.0, 2.0], [3.0, 2.0], [3.0, 3.0], [2.0, 2.0]]],
        ])
    );
    assert_eq!(
        json_to_zone_geometry(&json!({
            "type": "GeometryCollection",
            "geometries": [
                {"type": "Point", "coordinates": [1.0, 2.0]},
                {"type": "LineString", "coordinates": [[0.0, 0.0], [1.0, 1.0]]}
            ]
        })),
        ZoneGeometry::GeometryCollection(vec![
            ZoneGeometry::Point([1.0, 2.0]),
            ZoneGeometry::LineString(vec![[0.0, 0.0], [1.0, 1.0]]),
        ])
    );
    assert_eq!(json_to_zone_geometry(&json!(null)), ZoneGeometry::Null);
    assert_eq!(
        json_to_zone_geometry(&json!({"type": "Unknown", "coordinates": [0.0, 0.0]})),
        ZoneGeometry::Null
    );
    assert_eq!(
        json_to_zone_geometry(&json!({"type": "Point", "coordinates": [1.0]})),
        ZoneGeometry::Null
    );
}

#[test]
fn json_to_zone_value_handles_all_scalars_and_non_finite() {
    assert_eq!(json_to_zone_value(&json!(null)), ZoneValue::Null);
    assert_eq!(json_to_zone_value(&json!(true)), ZoneValue::Bool(true));
    assert_eq!(json_to_zone_value(&json!(-42)), ZoneValue::Int(-42));
    assert_eq!(
        json_to_zone_value(&json!(u64::MAX)),
        ZoneValue::UInt(u64::MAX)
    );
    assert_eq!(json_to_zone_value(&json!(3.25)), ZoneValue::Float(3.25));
    assert_eq!(
        json_to_zone_value(&json!("forest")),
        ZoneValue::String("forest".into())
    );
    assert_eq!(
        json_to_zone_value(&json!([1, 2])),
        ZoneValue::String("[1,2]".into())
    );
    // Non-finite floats cannot be constructed as valid JSON numbers in serde_json;
    // verify our guard maps null/non-finite placeholders to Null rather than 0.0.
    assert!(serde_json::Number::from_f64(f64::NAN).is_none());
    assert!(serde_json::Number::from_f64(f64::INFINITY).is_none());
    assert_eq!(
        json_to_zone_value(&serde_json::Value::from(f64::NAN)),
        ZoneValue::Null
    );
    assert_eq!(
        json_to_zone_value(&serde_json::Value::from(f64::INFINITY)),
        ZoneValue::Null
    );
}

#[test]
fn geojson_value_and_seq_parsing_and_bbox_filter() {
    let fc = json!({
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "id": "a",
                "properties": {"class": 1},
                "geometry": {"type": "Point", "coordinates": [0.5, 0.5]}
            },
            {
                "type": "Feature",
                "properties": {"class": 2},
                "geometry": {"type": "Point", "coordinates": [10.0, 10.0]}
            }
        ]
    });
    let feats = geojson_value_to_zone_features(&fc).unwrap();
    assert_eq!(feats.len(), 2);
    assert_eq!(feats[0].id, Some(ZoneValue::String("a".into())));
    assert_eq!(feats[1].id, Some(ZoneValue::UInt(1)));

    // GeoJSONSeq (RFC 8142 with RS \u{001e}) + query_bbox filter
    let seq = "\u{001e}{\"type\":\"Feature\",\"id\":1,\"properties\":{},\"geometry\":{\"type\":\"Point\",\"coordinates\":[0.5,0.5]}}\n\
                   \u{001e}{\"type\":\"Feature\",\"id\":2,\"properties\":{},\"geometry\":{\"type\":\"Point\",\"coordinates\":[20.0,20.0]}}\n";
    let filtered = geojson_str_to_zone_features(seq, Some([0.0, 0.0, 1.0, 1.0])).unwrap();
    assert_eq!(filtered.len(), 1);
    assert_eq!(filtered[0].id, Some(ZoneValue::Int(1)));

    // Malformed GeoJSON returns InvalidZone
    assert!(matches!(
        geojson_value_to_zone_features(&json!({})),
        Err(IoError::InvalidZone(_))
    ));
    assert!(matches!(
        geojson_value_to_zone_features(&json!({"type": "FeatureCollection"})),
        Err(IoError::InvalidZone(_))
    ));
}

#[tokio::test]
async fn geoparquet_zones_rejects_20000_deep_schema_with_invalid_zone_and_stays_alive() {
    use cogzilla_io::MemoryByteStore;
    use crate::parquet_fixture::thrift::{CompactType, CompactWriter};
    use crate::parquet_fixture::PARQUET_MAGIC;
    use mini_parquet::{CompressionCodec, PhysicalType, Repetition};

    use crate::zones_parquet::test_parquet_builder::{
        GeoParquetBuildConfig, RowSpec, TestColKind, build_geoparquet, encode_wkb,
    };

    // Issue #1181: build a ~60 KB Parquet footer with a 20,000-element deeply nested schema chain.
    let chain_len = 20_000usize;
    let mut fmd = CompactWriter::new();
    let mut fl = 0i16;
    fmd.write_i32_field(&mut fl, 1, 2);
    fmd.write_field_hdr(&mut fl, 2, CompactType::List);
    fmd.write_list_header(CompactType::Struct, chain_len + 1);
    for _ in 0..chain_len {
        let mut sl = 0i16;
        fmd.write_i32_field(&mut sl, 5, 1);
        fmd.write_stop();
    }
    let mut sl = 0i16;
    fmd.write_i32_field(&mut sl, 1, i32::from(PhysicalType::ByteArray));
    fmd.write_i32_field(&mut sl, 3, Repetition::Optional as i32);
    fmd.write_str_field(&mut sl, 4, "geometry");
    fmd.write_stop();
    fmd.write_i64_field(&mut fl, 3, 0);
    fmd.write_stop();

    let meta_bytes = fmd.buf;
    let mut deep_pq = Vec::with_capacity(12 + meta_bytes.len());
    deep_pq.extend_from_slice(PARQUET_MAGIC);
    deep_pq.extend_from_slice(&meta_bytes);
    deep_pq.extend_from_slice(&(meta_bytes.len() as u32).to_le_bytes());
    deep_pq.extend_from_slice(PARQUET_MAGIC);

    let store = MemoryByteStore::new();
    store.insert("mem://zones/deep_schema.parquet", deep_pq);

    let err = ZoneSource::<MemoryByteStore>::open_with_store(
        store.clone(),
        "mem://zones/deep_schema.parquet",
        1024 * 1024,
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err, IoError::InvalidZone(_)),
        "expected IoError::InvalidZone (HTTP 400), got {err:?}"
    );

    // Verify a valid GeoParquet zone file still opens cleanly afterward.
    let poly = ZoneGeometry::Polygon(vec![vec![
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
        [0.0, 0.0],
    ]]);
    let (ok_pq, _) = build_geoparquet(
        &[vec![RowSpec {
            wkb: encode_wkb(&poly, true, None),
            bbox: Some([0.0, 0.0, 1.0, 1.0]),
            props: BTreeMap::from([("id".into(), ZoneValue::Int(1))]),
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
    store.insert("mem://zones/ok.parquet", ok_pq);
    let src = ZoneSource::<MemoryByteStore>::open_with_store(
        store,
        "mem://zones/ok.parquet",
        1024 * 1024,
    )
    .await
    .unwrap();
    let mut stream = src.prepare_query(None, Some("id"), None, 10).await.unwrap();
    let batch = stream.next_batch().await.unwrap().unwrap();
    assert_eq!(batch.len(), 1);
}
