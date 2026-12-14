use super::*;
use cogzilla_raster::flatbuffers::{FbBuilder, FbField};
use serde_json::json;

fn make_single_table_fb(slots: &[(usize, &[u8])]) -> Vec<u8> {
    let num_slots = slots.iter().map(|(s, _)| *s + 1).max().unwrap_or(0);
    let fields: Vec<(usize, FbField<'_>)> = slots
        .iter()
        .map(|&(s, b)| (s, FbField::Inline(b)))
        .collect();
    let mut fb = FbBuilder::new();
    let root = fb.push_table(num_slots, &fields);
    fb.finish(root)
}

// ------------------------------------------------------------------------
// GeoJSON / GeoJSONSeq parsing, ID resolution, bbox filtering, errors
// ------------------------------------------------------------------------

#[test]
fn geojson_feature_collection_empty_returns_empty_vec() {
    let fc = json!({"type": "FeatureCollection", "features": []});
    let feats = geojson_value_to_zone_features(&fc).unwrap();
    assert!(feats.is_empty());
}

#[test]
fn geojson_feature_with_explicit_string_id_preserves_id() {
    let feat = json!({
        "type": "Feature",
        "id": "parcel-42",
        "properties": {"crop": "wheat", "acres": 12.5},
        "geometry": {"type": "Point", "coordinates": [1.0, 2.0]}
    });
    let feats = geojson_value_to_zone_features(&feat).unwrap();
    assert_eq!(feats.len(), 1);
    assert_eq!(feats[0].id, Some(ZoneValue::String("parcel-42".into())));
    assert_eq!(
        feats[0].properties.get("crop"),
        Some(&ZoneValue::String("wheat".into()))
    );
    assert_eq!(
        feats[0].properties.get("acres"),
        Some(&ZoneValue::Float(12.5))
    );
}

#[test]
fn geojson_standalone_feature_without_id_has_none_id() {
    let feat = json!({
        "type": "Feature",
        "properties": {"name": "alpha"},
        "geometry": {"type": "Point", "coordinates": [0.0, 0.0]}
    });
    let feats = geojson_value_to_zone_features(&feat).unwrap();
    assert_eq!(feats.len(), 1);
    assert_eq!(feats[0].id, None);
}

#[test]
fn geojson_feature_collection_omitted_id_falls_back_to_index() {
    let fc = json!({
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": {}, "geometry": {"type": "Point", "coordinates": [0.0, 0.0]}},
            {"type": "Feature", "properties": {}, "geometry": {"type": "Point", "coordinates": [1.0, 1.0]}},
            {"type": "Feature", "properties": {}, "geometry": {"type": "Point", "coordinates": [2.0, 2.0]}}
        ]
    });
    let feats = geojson_value_to_zone_features(&fc).unwrap();
    assert_eq!(feats[0].id, Some(ZoneValue::UInt(0)));
    assert_eq!(feats[1].id, Some(ZoneValue::UInt(1)));
    assert_eq!(feats[2].id, Some(ZoneValue::UInt(2)));
}

#[test]
fn geojson_feature_collection_explicit_null_id_yields_zone_value_null() {
    let fc = json!({
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "id": null, "properties": {}, "geometry": {"type": "Point", "coordinates": [0.0, 0.0]}}
        ]
    });
    let feats = geojson_value_to_zone_features(&fc).unwrap();
    assert_eq!(feats[0].id, Some(ZoneValue::Null));
}

#[test]
fn geojson_feature_collection_integer_id_yields_int() {
    let fc = json!({
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "id": -7, "properties": {}, "geometry": {"type": "Point", "coordinates": [0.0, 0.0]}}
        ]
    });
    let feats = geojson_value_to_zone_features(&fc).unwrap();
    assert_eq!(feats[0].id, Some(ZoneValue::Int(-7)));
}

#[test]
fn geojson_feature_null_or_missing_properties_yields_empty_map() {
    let f_null = json!({"type": "Feature", "properties": null, "geometry": null});
    let f_missing = json!({"type": "Feature", "geometry": null});
    assert!(
        geojson_value_to_zone_features(&f_null).unwrap()[0]
            .properties
            .is_empty()
    );
    assert!(
        geojson_value_to_zone_features(&f_missing).unwrap()[0]
            .properties
            .is_empty()
    );
}

#[test]
fn geojson_feature_missing_geometry_yields_null_geometry() {
    let feat = json!({"type": "Feature", "properties": {"a": 1}});
    let feats = geojson_value_to_zone_features(&feat).unwrap();
    assert_eq!(feats[0].geometry, ZoneGeometry::Null);
}

#[test]
fn geojson_bare_polygon_geometry_wraps_as_single_feature() {
    let geom = json!({
        "type": "Polygon",
        "coordinates": [[[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [0.0, 0.0]]]
    });
    let feats = geojson_value_to_zone_features(&geom).unwrap();
    assert_eq!(feats.len(), 1);
    assert_eq!(feats[0].id, None);
    assert!(feats[0].properties.is_empty());
    assert_eq!(feats[0].geometry.bbox(), Some([0.0, 0.0, 2.0, 2.0]));
}

#[test]
fn geojson_value_rejects_non_array_features_field() {
    let bad = json!({"type": "FeatureCollection", "features": {"not": "an array"}});
    assert!(matches!(
        geojson_value_to_zone_features(&bad),
        Err(IoError::InvalidZone(_))
    ));
}

#[test]
fn geojson_str_empty_or_whitespace_returns_empty_vec() {
    assert!(geojson_str_to_zone_features("", None).unwrap().is_empty());
    assert!(
        geojson_str_to_zone_features("   \n\t  \n", None)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn geojson_str_parses_plain_ndjson_without_record_separators() {
    let ndjson = "{\"type\":\"Feature\",\"id\":\"f1\",\"properties\":{},\"geometry\":{\"type\":\"Point\",\"coordinates\":[1.0,2.0]}}\n\
                      \n\
                      {\"type\":\"Feature\",\"id\":\"f2\",\"properties\":{},\"geometry\":{\"type\":\"Point\",\"coordinates\":[3.0,4.0]}}\n";
    let feats = geojson_str_to_zone_features(ndjson, None).unwrap();
    assert_eq!(feats.len(), 2);
    assert_eq!(feats[0].id, Some(ZoneValue::String("f1".into())));
    assert_eq!(feats[1].id, Some(ZoneValue::String("f2".into())));
}

#[test]
fn geojson_str_bbox_filter_keeps_boundary_touching_feature() {
    let fc = r#"{
            "type": "FeatureCollection",
            "features": [
                {"type": "Feature", "id": "touching_edge", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [[[1.0, 0.0], [2.0, 0.0], [2.0, 1.0], [1.0, 1.0], [1.0, 0.0]]]}},
                {"type": "Feature", "id": "disjoint", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [[[1.001, 0.0], [2.0, 0.0], [2.0, 1.0], [1.001, 1.0], [1.001, 0.0]]]}}
            ]
        }"#;
    let kept = geojson_str_to_zone_features(fc, Some([0.0, 0.0, 1.0, 1.0])).unwrap();
    assert_eq!(kept.len(), 1);
    assert_eq!(kept[0].id, Some(ZoneValue::String("touching_edge".into())));
}

#[test]
fn geojson_str_bbox_filter_excludes_null_geometry() {
    let fc = r#"{
            "type": "FeatureCollection",
            "features": [
                {"type": "Feature", "id": "null_geom", "properties": {}, "geometry": null},
                {"type": "Feature", "id": "valid", "properties": {}, "geometry": {"type": "Point", "coordinates": [0.5, 0.5]}}
            ]
        }"#;
    let kept = geojson_str_to_zone_features(fc, Some([0.0, 0.0, 1.0, 1.0])).unwrap();
    assert_eq!(kept.len(), 1);
    assert_eq!(kept[0].id, Some(ZoneValue::String("valid".into())));
}

#[test]
fn geojson_str_rejects_corrupt_json() {
    assert!(matches!(
        geojson_str_to_zone_features("{not valid json", None),
        Err(IoError::InvalidZone(_))
    ));
}

#[test]
fn geojson_str_rejects_corrupt_ndjson_line() {
    let bad_seq = "{\"type\":\"Feature\",\"properties\":{},\"geometry\":{\"type\":\"Point\",\"coordinates\":[0,0]}}\n{bad}\n";
    assert!(matches!(
        geojson_str_to_zone_features(bad_seq, None),
        Err(IoError::InvalidZone(_))
    ));
}

#[test]
fn geojson_str_parses_multiline_rfc8142_and_rejects_corrupt_record() {
    let rfc8142 = "\u{001e}{\n  \"type\": \"Feature\",\n  \"id\": \"a\",\n  \"properties\": {},\n  \"geometry\": {\n    \"type\": \"Point\",\n    \"coordinates\": [1.0, 2.0]\n  }\n}\n\u{001e}{\n  \"type\": \"Feature\",\n  \"id\": \"b\",\n  \"properties\": {},\n  \"geometry\": {\n    \"type\": \"Point\",\n    \"coordinates\": [3.0, 4.0]\n  }\n}\n";
    let feats = geojson_str_to_zone_features(rfc8142, None).unwrap();
    assert_eq!(feats.len(), 2);
    assert_eq!(feats[0].id, Some(ZoneValue::String("a".into())));
    assert_eq!(feats[1].id, Some(ZoneValue::String("b".into())));

    let bad_rfc8142 =
        "\u{001e}{\n  \"type\": \"Point\",\n  \"coordinates\": [1.0, 2.0]\n}\n\u{001e}{not json}\n";
    assert!(matches!(
        geojson_str_to_zone_features(bad_rfc8142, None),
        Err(IoError::InvalidZone(_))
    ));
}

#[test]
fn geojson_geometry_polygon_preserves_exterior_and_hole_rings() {
    let poly = json!({
        "type": "Polygon",
        "coordinates": [
            [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]],
            [[2.0, 2.0], [8.0, 2.0], [8.0, 8.0], [2.0, 8.0], [2.0, 2.0]]
        ]
    });
    match json_to_zone_geometry(&poly) {
        ZoneGeometry::Polygon(rings) => {
            assert_eq!(rings.len(), 2);
            assert_eq!(rings[0].len(), 5);
            assert_eq!(rings[1].len(), 5);
            assert_eq!(rings[1][0], [2.0, 2.0]);
        }
        other => panic!("expected Polygon, got {other:?}"),
    }
}

#[test]
fn geojson_geometry_collection_respects_max_nesting_depth() {
    // Depth 8 leaf Point succeeds; depth 9 leaf Point truncates to Null.
    let mut at_8 = json!({"type": "Point", "coordinates": [1.0, 2.0]});
    for _ in 0..8 {
        at_8 = json!({"type": "GeometryCollection", "geometries": [at_8]});
    }
    let mut cur = json_to_zone_geometry(&at_8);
    for _ in 0..8 {
        cur = match cur {
            ZoneGeometry::GeometryCollection(mut v) => v.remove(0),
            other => panic!("expected GeometryCollection, got {other:?}"),
        };
    }
    assert_eq!(cur, ZoneGeometry::Point([1.0, 2.0]));

    let at_9 = json!({"type": "GeometryCollection", "geometries": [at_8]});
    let mut cur9 = json_to_zone_geometry(&at_9);
    for _ in 0..9 {
        cur9 = match cur9 {
            ZoneGeometry::GeometryCollection(mut v) => v.remove(0),
            other => panic!("expected GeometryCollection, got {other:?}"),
        };
    }
    assert_eq!(cur9, ZoneGeometry::Null);
}

#[test]
fn geojson_geometry_missing_coordinates_returns_null() {
    assert_eq!(
        json_to_zone_geometry(&json!({"type": "Polygon"})),
        ZoneGeometry::Null
    );
    assert_eq!(
        json_to_zone_geometry(&json!({"type": "MultiPolygon"})),
        ZoneGeometry::Null
    );
    assert_eq!(
        json_to_zone_geometry(&json!({"type": "GeometryCollection"})),
        ZoneGeometry::Null
    );
}

#[test]
fn geojson_geometry_non_numeric_coordinates_are_filtered_out() {
    let ls = json!({
        "type": "LineString",
        "coordinates": [[1.0, 2.0], ["bad", 3.0], [4.0], [5.0, 6.0]]
    });
    assert_eq!(
        json_to_zone_geometry(&ls),
        ZoneGeometry::LineString(vec![[1.0, 2.0], [5.0, 6.0]])
    );
}

#[test]
fn geojson_geometry_malformed_containers_preserve_lenient_shapes() {
    assert_eq!(
        json_to_zone_geometry(&json!({"type": "Polygon", "coordinates": "bad"})),
        ZoneGeometry::Polygon(vec![])
    );
    assert_eq!(
        json_to_zone_geometry(&json!({"type": "MultiPolygon", "coordinates": "bad"})),
        ZoneGeometry::Null
    );
    assert_eq!(
        json_to_zone_geometry(&json!({"type": "MultiPolygon", "coordinates": ["bad"]})),
        ZoneGeometry::MultiPolygon(vec![vec![]])
    );
}

#[test]
fn json_to_zone_value_serializes_nested_object_to_string() {
    let obj = json!({"a": 1});
    assert_eq!(
        json_to_zone_value(&obj),
        ZoneValue::String("{\"a\":1}".into())
    );
}

// ------------------------------------------------------------------------
// URI detection & enum conversions
// ------------------------------------------------------------------------

#[test]
fn is_fgb_uri_matches_case_insensitive_with_query_and_fragment() {
    assert!(is_fgb_uri("https://example.com/zones.fgb"));
    assert!(is_fgb_uri("s3://bucket/ZONES.FGB?X-Amz-Signature=abc#frag"));
    assert!(!is_fgb_uri("https://example.com/zones.parquet"));
    assert!(!is_fgb_uri("https://example.com/zones.fgb.gz"));
}

#[test]
fn is_geoparquet_uri_matches_supported_extensions() {
    assert!(is_geoparquet_uri("s3://bucket/zones.parquet"));
    assert!(is_geoparquet_uri(
        "https://example.com/zones.GEOPARQUET?sig=1"
    ));
    assert!(is_geoparquet_uri("/tmp/zones.parq"));
    assert!(!is_geoparquet_uri("/tmp/zones.fgb"));
}

#[test]
fn column_type_from_u8_maps_all_15_variants() {
    let expected = [
        (0, ColumnType::Byte),
        (1, ColumnType::UByte),
        (2, ColumnType::Bool),
        (3, ColumnType::Short),
        (4, ColumnType::UShort),
        (5, ColumnType::Int),
        (6, ColumnType::UInt),
        (7, ColumnType::Long),
        (8, ColumnType::ULong),
        (9, ColumnType::Float),
        (10, ColumnType::Double),
        (11, ColumnType::String),
        (12, ColumnType::Json),
        (13, ColumnType::DateTime),
        (14, ColumnType::Binary),
    ];
    for (code, variant) in expected {
        assert_eq!(ColumnType::from_u8(code), Some(variant));
    }
    assert_eq!(ColumnType::from_u8(15), None);
    assert_eq!(ColumnType::from_u8(255), None);
}

#[test]
fn packed_rtree_level_bounds_clamps_node_size_one_to_two() {
    // With node_size=1 clamped to b=2: 4 leaves -> 2 parents -> 1 root => 7 nodes total.
    assert_eq!(
        packed_rtree_level_bounds(4, 1).unwrap(),
        vec![(0, 1), (1, 3), (3, 7)]
    );
}

// ------------------------------------------------------------------------
// FbTable bounds-checking & error paths
// ------------------------------------------------------------------------

#[test]
fn fb_table_root_rejects_buffer_shorter_than_8_bytes() {
    assert!(FbTable::root(&[0u8; 7]).is_err());
}

#[test]
fn fb_table_at_rejects_out_of_bounds_offset() {
    let buf = [0u8; 16];
    assert!(FbTable::at(&buf, 14).is_err());
}

#[test]
fn fb_table_at_rejects_vtable_before_buffer_start() {
    // table at pos=4 with soffset=+100 => vtable_isize = -96 < 0
    let mut buf = vec![0u8; 12];
    buf[0..4].copy_from_slice(&4u32.to_le_bytes());
    buf[4..8].copy_from_slice(&100i32.to_le_bytes());
    assert!(FbTable::root(&buf).is_err());
}

#[test]
fn fb_table_at_rejects_vtable_length_below_4() {
    // vtable at pos=4 with vtable_len=2 (< 4), table at pos=8 with soffset=4
    let mut buf = vec![0u8; 16];
    buf[0..4].copy_from_slice(&8u32.to_le_bytes());
    buf[4..6].copy_from_slice(&2u16.to_le_bytes());
    buf[8..12].copy_from_slice(&4i32.to_le_bytes());
    assert!(FbTable::root(&buf).is_err());
}

#[test]
fn fb_table_at_rejects_vtable_extending_past_buffer_end() {
    let mut buf = vec![0u8; 16];
    buf[0..4].copy_from_slice(&8u32.to_le_bytes());
    buf[4..6].copy_from_slice(&64u16.to_le_bytes()); // 4 + 64 > 16
    buf[8..12].copy_from_slice(&4i32.to_le_bytes());
    assert!(FbTable::root(&buf).is_err());
}

#[test]
fn fb_table_get_str_rejects_invalid_utf8() {
    let mut fb = FbBuilder::new();
    let bad = fb.push_str_raw(&[0xff, 0xfe]);
    let root = fb.push_table(1, &[(0, FbField::Offset(bad))]);
    let bytes = fb.finish(root);
    let tbl = FbTable::root(&bytes).unwrap();
    assert!(tbl.get_str(0).is_err());
}

#[test]
fn fb_table_missing_slot_returns_default_value() {
    let bytes = make_single_table_fb(&[(0, &[7u8])]);
    let tbl = FbTable::root(&bytes).unwrap();
    assert_eq!(tbl.get_u8(0, 0).unwrap(), 7);
    assert_eq!(tbl.get_u8(1, 99).unwrap(), 99);
    assert_eq!(tbl.get_u16(2, 16).unwrap(), 16);
    assert_eq!(tbl.get_i32(3, -5).unwrap(), -5);
    assert_eq!(tbl.get_u64(4, 123).unwrap(), 123);
    assert!(!tbl.get_bool(5, false).unwrap());
}

// ------------------------------------------------------------------------
// FlatGeobuf binary property decoding (all 15 ColumnTypes + errors)
// ------------------------------------------------------------------------

fn col(name: &str, ty: ColumnType) -> ZoneColumn {
    ZoneColumn {
        name: name.into(),
        col_type: ty as u8,
    }
}

#[test]
fn parse_properties_decodes_signed_integers() {
    let cols = [
        col("b", ColumnType::Byte),
        col("s", ColumnType::Short),
        col("i", ColumnType::Int),
        col("l", ColumnType::Long),
    ];
    let mut raw = Vec::new();
    raw.extend_from_slice(&0u16.to_le_bytes());
    raw.push((-12i8) as u8);
    raw.extend_from_slice(&1u16.to_le_bytes());
    raw.extend_from_slice(&(-1234i16).to_le_bytes());
    raw.extend_from_slice(&2u16.to_le_bytes());
    raw.extend_from_slice(&(-100_000i32).to_le_bytes());
    raw.extend_from_slice(&3u16.to_le_bytes());
    raw.extend_from_slice(&(-9_000_000_000i64).to_le_bytes());

    let props = parse_properties(&raw, &cols).unwrap();
    assert_eq!(props.get("b"), Some(&ZoneValue::Int(-12)));
    assert_eq!(props.get("s"), Some(&ZoneValue::Int(-1234)));
    assert_eq!(props.get("i"), Some(&ZoneValue::Int(-100_000)));
    assert_eq!(props.get("l"), Some(&ZoneValue::Int(-9_000_000_000)));
}

#[test]
fn parse_properties_decodes_unsigned_integers() {
    let cols = [
        col("ub", ColumnType::UByte),
        col("us", ColumnType::UShort),
        col("ui", ColumnType::UInt),
        col("ul", ColumnType::ULong),
    ];
    let mut raw = Vec::new();
    raw.extend_from_slice(&0u16.to_le_bytes());
    raw.push(250u8);
    raw.extend_from_slice(&1u16.to_le_bytes());
    raw.extend_from_slice(&65_000u16.to_le_bytes());
    raw.extend_from_slice(&2u16.to_le_bytes());
    raw.extend_from_slice(&4_000_000_000u32.to_le_bytes());
    raw.extend_from_slice(&3u16.to_le_bytes());
    raw.extend_from_slice(&u64::MAX.to_le_bytes());

    let props = parse_properties(&raw, &cols).unwrap();
    assert_eq!(props.get("ub"), Some(&ZoneValue::UInt(250)));
    assert_eq!(props.get("us"), Some(&ZoneValue::UInt(65_000)));
    assert_eq!(props.get("ui"), Some(&ZoneValue::UInt(4_000_000_000)));
    assert_eq!(props.get("ul"), Some(&ZoneValue::UInt(u64::MAX)));
}

#[test]
fn parse_properties_decodes_bool_zero_and_nonzero() {
    let cols = [col("f", ColumnType::Bool), col("t", ColumnType::Bool)];
    let mut raw = Vec::new();
    raw.extend_from_slice(&0u16.to_le_bytes());
    raw.push(0);
    raw.extend_from_slice(&1u16.to_le_bytes());
    raw.push(42);
    let props = parse_properties(&raw, &cols).unwrap();
    assert_eq!(props.get("f"), Some(&ZoneValue::Bool(false)));
    assert_eq!(props.get("t"), Some(&ZoneValue::Bool(true)));
}

#[test]
fn parse_properties_decodes_float_and_double() {
    let cols = [
        col("f32", ColumnType::Float),
        col("f64", ColumnType::Double),
    ];
    let mut raw = Vec::new();
    raw.extend_from_slice(&0u16.to_le_bytes());
    raw.extend_from_slice(&1.5f32.to_le_bytes());
    raw.extend_from_slice(&1u16.to_le_bytes());
    raw.extend_from_slice(&(-2.25f64).to_le_bytes());
    let props = parse_properties(&raw, &cols).unwrap();
    assert_eq!(props.get("f32"), Some(&ZoneValue::Float(1.5)));
    assert_eq!(props.get("f64"), Some(&ZoneValue::Float(-2.25)));
}

#[test]
fn parse_properties_decodes_string_datetime_and_json() {
    let cols = [
        col("name", ColumnType::String),
        col("ts", ColumnType::DateTime),
        col("meta", ColumnType::Json),
    ];
    let mut raw = Vec::new();
    raw.extend_from_slice(&0u16.to_le_bytes());
    raw.extend_from_slice(&5u32.to_le_bytes());
    raw.extend_from_slice(b"north");
    raw.extend_from_slice(&1u16.to_le_bytes());
    raw.extend_from_slice(&10u32.to_le_bytes());
    raw.extend_from_slice(b"2026-01-01");
    raw.extend_from_slice(&2u16.to_le_bytes());
    raw.extend_from_slice(&7u32.to_le_bytes());
    raw.extend_from_slice(b"{\"k\":1}");

    let props = parse_properties(&raw, &cols).unwrap();
    assert_eq!(props.get("name"), Some(&ZoneValue::String("north".into())));
    assert_eq!(
        props.get("ts"),
        Some(&ZoneValue::String("2026-01-01".into()))
    );
    assert_eq!(
        props.get("meta"),
        Some(&ZoneValue::Json("{\"k\":1}".into()))
    );
}

#[test]
fn parse_properties_decodes_binary_as_null_and_advances_cursor() {
    let cols = [
        col("blob", ColumnType::Binary),
        col("after", ColumnType::Int),
    ];
    let mut raw = Vec::new();
    raw.extend_from_slice(&0u16.to_le_bytes());
    raw.extend_from_slice(&3u32.to_le_bytes());
    raw.extend_from_slice(&[0xde, 0xad, 0xbe]);
    raw.extend_from_slice(&1u16.to_le_bytes());
    raw.extend_from_slice(&77i32.to_le_bytes());

    let props = parse_properties(&raw, &cols).unwrap();
    assert_eq!(props.get("blob"), Some(&ZoneValue::Null));
    assert_eq!(props.get("after"), Some(&ZoneValue::Int(77)));
}

#[test]
fn parse_properties_rejects_out_of_bounds_column_index() {
    let cols = [col("only", ColumnType::Int)];
    let raw = 5u16.to_le_bytes();
    assert!(matches!(
        parse_properties(&raw, &cols),
        Err(IoError::InvalidZone(_))
    ));
}

#[test]
fn parse_properties_rejects_unknown_column_type() {
    let cols = [ZoneColumn {
        name: "mystery".into(),
        col_type: 99,
    }];
    let raw = 0u16.to_le_bytes();
    assert!(matches!(
        parse_properties(&raw, &cols),
        Err(IoError::InvalidZone(_))
    ));
}

#[test]
fn parse_properties_rejects_truncated_fixed_width_payload() {
    let cols = [col("big", ColumnType::Double)];
    let mut raw = Vec::new();
    raw.extend_from_slice(&0u16.to_le_bytes());
    raw.extend_from_slice(&[0u8; 4]); // needs 8 bytes
    assert!(matches!(
        parse_properties(&raw, &cols),
        Err(IoError::InvalidZone(_))
    ));
}

#[test]
fn parse_properties_rejects_non_utf8_string_property() {
    let cols = [col("bad_str", ColumnType::String)];
    let mut raw = Vec::new();
    raw.extend_from_slice(&0u16.to_le_bytes());
    raw.extend_from_slice(&2u32.to_le_bytes());
    raw.extend_from_slice(&[0xff, 0xfe]);
    assert!(matches!(
        parse_properties(&raw, &cols),
        Err(IoError::InvalidZone(_))
    ));
}

#[test]
fn parse_properties_rejects_truncated_binary_payload() {
    let cols = [col("blob", ColumnType::Binary)];
    let mut raw = Vec::new();
    raw.extend_from_slice(&0u16.to_le_bytes());
    raw.extend_from_slice(&10u32.to_le_bytes());
    raw.extend_from_slice(&[1, 2, 3]);
    assert!(matches!(
        parse_properties(&raw, &cols),
        Err(IoError::InvalidZone(_))
    ));
}

// ------------------------------------------------------------------------
// FlatGeobuf geometry decoding (split_xy_pairs, split_rings, parse_geometry)
// ------------------------------------------------------------------------

#[test]
fn split_xy_pairs_requires_complete_pairs() {
    assert_eq!(
        split_xy_pairs(&[1.0, 2.0, 3.0, 4.0]).unwrap(),
        vec![[1.0, 2.0], [3.0, 4.0]]
    );
    assert!(split_xy_pairs(&[1., 2., 3., 4., 5.]).is_err());
}

#[test]
fn split_rings_empty_ends_wraps_all_points_into_single_ring() {
    let rings = split_rings(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]], &[]).unwrap();
    assert_eq!(rings, vec![vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]]);
    assert!(split_rings(&[], &[]).unwrap().is_empty());
}

#[test]
fn split_rings_splits_multiple_rings_by_cumulative_ends() {
    let xy = [0.0, 0.0, 4.0, 0.0, 4.0, 4.0, 1.0, 1.0, 2.0, 1.0, 2.0, 2.0];
    let rings = split_rings(split_xy_pairs(&xy).unwrap(), &[3, 6]).unwrap();
    assert_eq!(rings.len(), 2);
    assert_eq!(rings[0], vec![[0.0, 0.0], [4.0, 0.0], [4.0, 4.0]]);
    assert_eq!(rings[1], vec![[1.0, 1.0], [2.0, 1.0], [2.0, 2.0]]);
}

#[test]
fn split_rings_rejects_decreasing_ring_end() {
    let xy = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0];
    assert!(matches!(
        split_rings(split_xy_pairs(&xy).unwrap(), &[3, 2]),
        Err(IoError::InvalidZone(_))
    ));
}

#[test]
fn split_rings_rejects_ring_end_past_point_count() {
    let xy = [0.0, 0.0, 1.0, 0.0];
    assert!(matches!(
        split_rings(split_xy_pairs(&xy).unwrap(), &[3]),
        Err(IoError::InvalidZone(_))
    ));
}

fn build_geom_fb(gtype: u8, xy: &[f64], ends: &[u32]) -> Vec<u8> {
    let mut fb = FbBuilder::new();
    let mut fields = Vec::new();
    if !ends.is_empty() {
        fields.push((0, FbField::Offset(fb.push_u32_vec(ends))));
    }
    if !xy.is_empty() {
        fields.push((1, FbField::Offset(fb.push_f64_vec(xy))));
    }
    if gtype != 0 {
        fields.push((6, FbField::U8(gtype)));
    }
    let root = fb.push_table(8, &fields);
    fb.finish(root)
}

#[test]
fn parse_geometry_decodes_point_and_empty_point_as_null() {
    let pt_buf = build_geom_fb(GeometryType::Point as u8, &[12.5, -3.25], &[]);
    let pt = parse_geometry(
        FbTable::root(&pt_buf).unwrap(),
        GeometryType::Unknown,
        0,
        &mut test_budget(),
    )
    .unwrap();
    assert_eq!(pt, ZoneGeometry::Point([12.5, -3.25]));

    let empty_buf = build_geom_fb(GeometryType::Point as u8, &[], &[]);
    let empty = parse_geometry(
        FbTable::root(&empty_buf).unwrap(),
        GeometryType::Unknown,
        0,
        &mut test_budget(),
    )
    .unwrap();
    assert_eq!(empty, ZoneGeometry::Null);
}

#[test]
fn parse_geometry_decodes_multipoint_and_linestring() {
    let mp_buf = build_geom_fb(GeometryType::MultiPoint as u8, &[1.0, 2.0, 3.0, 4.0], &[]);
    assert_eq!(
        parse_geometry(
            FbTable::root(&mp_buf).unwrap(),
            GeometryType::Unknown,
            0,
            &mut test_budget()
        )
        .unwrap(),
        ZoneGeometry::MultiPoint(vec![[1.0, 2.0], [3.0, 4.0]])
    );

    let ls_buf = build_geom_fb(GeometryType::LineString as u8, &[0.0, 0.0, 5.0, 5.0], &[]);
    assert_eq!(
        parse_geometry(
            FbTable::root(&ls_buf).unwrap(),
            GeometryType::Unknown,
            0,
            &mut test_budget()
        )
        .unwrap(),
        ZoneGeometry::LineString(vec![[0.0, 0.0], [5.0, 5.0]])
    );
}

#[test]
fn parse_geometry_decodes_multilinestring() {
    let mls_buf = build_geom_fb(
        GeometryType::MultiLineString as u8,
        &[0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0],
        &[2, 4],
    );
    assert_eq!(
        parse_geometry(
            FbTable::root(&mls_buf).unwrap(),
            GeometryType::Unknown,
            0,
            &mut test_budget()
        )
        .unwrap(),
        ZoneGeometry::MultiLineString(vec![
            vec![[0.0, 0.0], [1.0, 1.0]],
            vec![[2.0, 2.0], [3.0, 3.0]],
        ])
    );
}

#[test]
fn parse_geometry_decodes_multipolygon_from_parts() {
    let mut fb = FbBuilder::new();
    let xy0 = fb.push_f64_vec(&[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0]);
    let p0 = fb.push_table(
        8,
        &[
            (1, FbField::Offset(xy0)),
            (6, FbField::U8(GeometryType::Polygon as u8)),
        ],
    );
    let xy1 = fb.push_f64_vec(&[2.0, 2.0, 3.0, 2.0, 3.0, 3.0, 2.0, 2.0]);
    let p1 = fb.push_table(
        8,
        &[
            (1, FbField::Offset(xy1)),
            (6, FbField::U8(GeometryType::Polygon as u8)),
        ],
    );
    let parts_vec = fb.push_offset_vec(&[p0, p1]);
    let root = fb.push_table(
        8,
        &[
            (6, FbField::U8(GeometryType::MultiPolygon as u8)),
            (7, FbField::Offset(parts_vec)),
        ],
    );
    let bytes = fb.finish(root);
    let geom = parse_geometry(
        FbTable::root(&bytes).unwrap(),
        GeometryType::Unknown,
        0,
        &mut test_budget(),
    )
    .unwrap();
    match geom {
        ZoneGeometry::MultiPolygon(polys) => {
            assert_eq!(polys.len(), 2);
            assert_eq!(polys[0][0][0], [0.0, 0.0]);
            assert_eq!(polys[1][0][0], [2.0, 2.0]);
        }
        other => panic!("expected MultiPolygon, got {other:?}"),
    }
}

#[test]
fn parse_geometry_rejects_non_polygon_part_inside_multipolygon() {
    let mut fb = FbBuilder::new();
    let xy = fb.push_f64_vec(&[1.0, 2.0]);
    let pt = fb.push_table(
        8,
        &[
            (1, FbField::Offset(xy)),
            (6, FbField::U8(GeometryType::Point as u8)),
        ],
    );
    let parts_vec = fb.push_offset_vec(&[pt]);
    let root = fb.push_table(
        8,
        &[
            (6, FbField::U8(GeometryType::MultiPolygon as u8)),
            (7, FbField::Offset(parts_vec)),
        ],
    );
    let bytes = fb.finish(root);
    assert!(matches!(
        parse_geometry(
            FbTable::root(&bytes).unwrap(),
            GeometryType::Unknown,
            0,
            &mut test_budget()
        ),
        Err(IoError::InvalidZone(_))
    ));
}

#[test]
fn parse_geometry_decodes_multipolygon_from_flat_xy_and_empty() {
    let flat = build_geom_fb(
        GeometryType::MultiPolygon as u8,
        &[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0],
        &[],
    );
    assert_eq!(
        parse_geometry(
            FbTable::root(&flat).unwrap(),
            GeometryType::Unknown,
            0,
            &mut test_budget()
        )
        .unwrap(),
        ZoneGeometry::MultiPolygon(vec![vec![vec![
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 0.0],
        ]]])
    );

    let empty = build_geom_fb(GeometryType::MultiPolygon as u8, &[], &[]);
    assert_eq!(
        parse_geometry(
            FbTable::root(&empty).unwrap(),
            GeometryType::Unknown,
            0,
            &mut test_budget()
        )
        .unwrap(),
        ZoneGeometry::MultiPolygon(Vec::new())
    );
}

#[test]
fn parse_geometry_inherits_header_default_type_when_raw_type_is_zero() {
    let buf = build_geom_fb(0, &[3.0, 4.0], &[]);
    let geom = parse_geometry(
        FbTable::root(&buf).unwrap(),
        GeometryType::Point,
        0,
        &mut test_budget(),
    )
    .unwrap();
    assert_eq!(geom, ZoneGeometry::Point([3.0, 4.0]));
}

#[test]
fn parse_geometry_unknown_type_infers_geometry_from_xy_count() {
    let pt_buf = build_geom_fb(0, &[1.0, 2.0], &[]);
    assert_eq!(
        parse_geometry(
            FbTable::root(&pt_buf).unwrap(),
            GeometryType::Unknown,
            0,
            &mut test_budget()
        )
        .unwrap(),
        ZoneGeometry::Point([1.0, 2.0])
    );

    let poly_buf = build_geom_fb(0, &[0.0, 0.0, 1.0, 0.0, 1.0, 1.0], &[]);
    assert_eq!(
        parse_geometry(
            FbTable::root(&poly_buf).unwrap(),
            GeometryType::Unknown,
            0,
            &mut test_budget()
        )
        .unwrap(),
        ZoneGeometry::Polygon(vec![vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]])
    );

    let empty_buf = build_geom_fb(0, &[], &[]);
    assert_eq!(
        parse_geometry(
            FbTable::root(&empty_buf).unwrap(),
            GeometryType::Unknown,
            0,
            &mut test_budget()
        )
        .unwrap(),
        ZoneGeometry::Null
    );
}

#[test]
fn parse_geometry_rejects_depth_exceeding_8() {
    let pt_buf = build_geom_fb(GeometryType::Point as u8, &[0.0, 0.0], &[]);
    assert!(matches!(
        parse_geometry(
            FbTable::root(&pt_buf).unwrap(),
            GeometryType::Unknown,
            9,
            &mut test_budget()
        ),
        Err(IoError::InvalidZone(_))
    ));
}

// ------------------------------------------------------------------------
// FlatGeobuf header & feature parsing
// ------------------------------------------------------------------------

#[test]
fn fgb_omitted_byte_type_preserves_following_int() {
    let mut fb = FbBuilder::new();
    let first = fb.push_str("delta");
    let second = fb.push_str("count");
    // header.fbs: Byte is the zero default, so its vtable ends after name.
    let byte = fb.push_table(1, &[(0, FbField::Offset(first))]);
    let int = fb.push_table(2, &[(0, FbField::Offset(second)), (1, FbField::U8(5))]);
    let columns = fb.push_offset_vec(&[byte, int]);
    let root = fb.push_table(8, &[(7, FbField::Offset(columns))]);
    let header = parse_header_bytes(&fb.finish(root), 0, None).unwrap();
    assert_eq!(header.geometry_type, GeometryType::Unknown);
    assert_eq!(header.features_count, 0);
    assert_eq!(header.index_node_size, 16);

    let mut fb = FbBuilder::new();
    // Little-endian u16 indices, signed byte -42, then i32 0x12345678.
    let props = fb.push_bytes(&[0, 0, 0xd6, 1, 0, 0x78, 0x56, 0x34, 0x12]);
    let root = fb.push_table(2, &[(1, FbField::Offset(props))]);
    let feature = parse_feature_bytes(&fb.finish(root), &header, None).unwrap();
    assert_eq!(
        feature.properties,
        BTreeMap::from([
            ("delta".into(), ZoneValue::Int(-42)),
            ("count".into(), ZoneValue::Int(0x12345678)),
        ])
    );
}

#[test]
fn fgb_geometry_codes_in_header_feature_and_collection() {
    fn decode(header: Option<u8>, code: Option<u8>, nested: bool) -> Result<ZoneGeometry, IoError> {
        let bytes = match header {
            Some(h) => make_single_table_fb(&[(2, &[h])]),
            None => make_single_table_fb(&[]),
        };
        let header = parse_header_bytes(&bytes, 0, None)?;
        let mut fb = FbBuilder::new();
        let xy = fb.push_f64_vec(&[1., 2., 3., 4., 5., 2.]);
        let mut fields = vec![(1, FbField::Offset(xy))];
        if let Some(c) = code {
            fields.push((6, FbField::U8(c)));
        }
        let mut geom = fb.push_table(8, &fields);
        if nested {
            let parts = fb.push_offset_vec(&[geom]);
            geom = fb.push_table(8, &[(6, FbField::U8(7)), (7, FbField::Offset(parts))]);
        }
        let root = fb.push_table(1, &[(0, FbField::Offset(geom))]);
        Ok(parse_feature_bytes(&fb.finish(root), &header, None)?.geometry)
    }

    // Wire order from FlatGeobuf header.fbs, independent of GeometryType.
    // Unknown infers a polygon from three points when no type is inherited.
    let pts = vec![[1., 2.], [3., 4.], [5., 2.]];
    let expected = [
        ZoneGeometry::Polygon(vec![pts.clone()]),
        ZoneGeometry::Point(pts[0]),
        ZoneGeometry::LineString(pts.clone()),
        ZoneGeometry::Polygon(vec![pts.clone()]),
        ZoneGeometry::MultiPoint(pts.clone()),
        ZoneGeometry::MultiLineString(vec![pts.clone()]),
        ZoneGeometry::MultiPolygon(vec![vec![pts]]),
        ZoneGeometry::GeometryCollection(vec![]),
    ];
    assert_eq!(decode(Some(2), Some(0), false).unwrap(), expected[2]);
    for code in 0..=u8::MAX {
        for (path, result) in [
            ("header", decode(Some(code), None, false)),
            ("feature", decode(None, Some(code), false)),
            ("collection", decode(None, Some(code), true)),
        ] {
            match expected.get(usize::from(code)) {
                Some(g) => {
                    let want = if path == "collection" {
                        ZoneGeometry::GeometryCollection(vec![g.clone()])
                    } else {
                        g.clone()
                    };
                    assert_eq!(result.unwrap(), want, "{path} code {code}");
                }
                None => assert!(
                    matches!(result, Err(IoError::InvalidZone(_))),
                    "{path} code {code}: {result:?}"
                ),
            }
        }
    }
}

#[test]
fn parse_header_bytes_extracts_crs_metadata_and_envelope() {
    let mut fb = FbBuilder::new();
    let org = fb.push_str("EPSG");
    let crs_name = fb.push_str("WGS 84 / UTM zone 10N");
    let wkt = fb.push_str("PROJCS[\"UTM10N\"]");
    let code_str = fb.push_str("EPSG:32610");
    let crs = fb.push_table(
        6,
        &[
            (0, FbField::Offset(org)),
            (1, FbField::I32(32610)),
            (2, FbField::Offset(crs_name)),
            (4, FbField::Offset(wkt)),
            (5, FbField::Offset(code_str)),
        ],
    );
    let name = fb.push_str("parcels");
    let env = fb.push_f64_vec(&[-10.0, 20.0, 30.0, 40.0]);
    let root = fb.push_table(
        11,
        &[
            (0, FbField::Offset(name)),
            (1, FbField::Offset(env)),
            (2, FbField::U8(GeometryType::Polygon as u8)),
            (8, FbField::U64(4)),
            (9, FbField::U16(16)),
            (10, FbField::Offset(crs)),
        ],
    );
    let hdr_bytes = fb.finish(root);
    let hdr = parse_header_bytes(&hdr_bytes, 100, Some(500)).unwrap();
    assert_eq!(hdr.name.as_deref(), Some("parcels"));
    assert_eq!(hdr.envelope, Some([-10.0, 20.0, 30.0, 40.0]));
    assert_eq!(hdr.geometry_type, GeometryType::Polygon);
    assert_eq!(hdr.features_count, 4);
    assert_eq!(hdr.index_node_size, 16);
    assert_eq!(hdr.index_offset, 100);
    // 4 features with node_size=16 => 1 root + 4 leaves = 5 nodes * 40 bytes = 200 bytes.
    assert_eq!(hdr.features_offset, 300);
    let crs = hdr.crs.expect("CRS metadata should be parsed");
    assert_eq!(crs.org.as_deref(), Some("EPSG"));
    assert_eq!(crs.code, 32610);
    assert_eq!(crs.name.as_deref(), Some("WGS 84 / UTM zone 10N"));
    assert_eq!(crs.wkt.as_deref(), Some("PROJCS[\"UTM10N\"]"));
    assert_eq!(crs.code_string.as_deref(), Some("EPSG:32610"));
}

#[test]
fn parse_feature_bytes_missing_geometry_yields_null_geometry() {
    let feat_bytes = make_single_table_fb(&[]);
    let header = ZoneHeader {
        name: None,
        envelope: None,
        geometry_type: GeometryType::Polygon,
        columns: vec![],
        features_count: 1,
        index_node_size: 0,
        crs: None,
        index_offset: 0,
        features_offset: 0,
        total_size: None,
    };
    let feat = parse_feature_bytes(&feat_bytes, &header, None).unwrap();
    assert_eq!(feat.geometry, ZoneGeometry::Null);
    assert_eq!(feat.id, None);
    assert!(feat.properties.is_empty());
}

#[test]
fn parse_feature_bytes_per_feature_columns_override_header_columns() {
    let mut raw_props = Vec::new();
    raw_props.extend_from_slice(&0u16.to_le_bytes());
    raw_props.extend_from_slice(&99i32.to_le_bytes());

    let mut fb = FbBuilder::new();
    let props_vec = fb.push_bytes(&raw_props);
    let col_name = fb.push_str("local_id");
    let c0 = fb.push_table(
        2,
        &[
            (0, FbField::Offset(col_name)),
            (1, FbField::U8(ColumnType::Int as u8)),
        ],
    );
    let cols_vec = fb.push_offset_vec(&[c0]);
    let root = fb.push_table(
        3,
        &[
            (1, FbField::Offset(props_vec)),
            (2, FbField::Offset(cols_vec)),
        ],
    );
    let feat_bytes = fb.finish(root);

    let header = ZoneHeader {
        name: None,
        envelope: None,
        geometry_type: GeometryType::Point,
        columns: vec![col("header_col", ColumnType::String)],
        features_count: 1,
        index_node_size: 0,
        crs: None,
        index_offset: 0,
        features_offset: 0,
        total_size: None,
    };
    let feat = parse_feature_bytes(&feat_bytes, &header, Some("local_id")).unwrap();
    assert_eq!(feat.id, Some(ZoneValue::Int(99)));
    assert_eq!(feat.properties.get("local_id"), Some(&ZoneValue::Int(99)));
    assert!(!feat.properties.contains_key("header_col"));
}

#[test]
fn malformed_geometry_rejects_odd_xy() {
    for ty in [
        GeometryType::Polygon,
        GeometryType::MultiPoint,
        GeometryType::LineString,
        GeometryType::Point,
    ] {
        let buf = build_geom_fb(ty as u8, &[0., 0., 1., 1., 2.], &[]);
        assert!(
            matches!(
                parse_geometry(
                    FbTable::root(&buf).unwrap(),
                    GeometryType::Unknown,
                    0,
                    &mut test_budget()
                ),
                Err(IoError::InvalidZone(_))
            ),
            "{ty:?}"
        );
    }
}

#[test]
fn malformed_geometry_requires_complete_increasing_ends() {
    let xy = [0., 0., 1., 0., 1., 1., 0., 1., 0., 0., 2., 2.];
    for ends in [&[5][..], &[4, 3, 6], &[3, 3, 6], &[7]] {
        let buf = build_geom_fb(GeometryType::Polygon as u8, &xy, ends);
        assert!(
            matches!(
                parse_geometry(
                    FbTable::root(&buf).unwrap(),
                    GeometryType::Unknown,
                    0,
                    &mut test_budget()
                ),
                Err(IoError::InvalidZone(_))
            ),
            "{ends:?}"
        );
    }
}

fn test_budget() -> usize {
    MAX_GEOMETRY_NODES
}
