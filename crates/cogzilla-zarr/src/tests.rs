use super::*;

const V2: &[u8] = br#"{
        "zarr_format": 2,
        "shape": [12, 1800, 3600],
        "chunks": [1, 600, 600],
        "dtype": "<f4",
        "fill_value": "NaN",
        "order": "C",
        "dimension_separator": "/",
        "filters": [{"id": "shuffle", "elementsize": 4}],
        "compressor": {"id": "blosc", "cname": "zstd", "clevel": 5, "shuffle": 1}
    }"#;

const V2_ATTRS: &[u8] = br#"{"_ARRAY_DIMENSIONS": ["time", "lat", "lon"], "units": "K"}"#;

const V3: &[u8] = br#"{
        "zarr_format": 3,
        "node_type": "array",
        "shape": [1800, 3600],
        "data_type": "uint16",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [512, 512]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": 0,
        "codecs": [
            {"name": "bytes", "configuration": {"endian": "big"}},
            {"name": "blosc", "configuration": {"cname": "lz4", "clevel": 5}}
        ],
        "dimension_names": ["y", "x"],
        "attributes": {"grid_mapping": "spatial_ref"}
    }"#;

#[test]
fn v2_metadata_is_strict() {
    use serde_json::json;

    for (field, rejected, accepted, offending) in [
        ("zarr_format", json!(2.0), json!(2), "2.0"),
        ("order", json!("f"), json!("F"), "\"f\""),
        (
            "dimension_separator",
            json!("/rest"),
            json!("/"),
            "\"/rest\"",
        ),
        (
            "filters",
            json!({"id": "shuffle"}),
            json!([{"id": "shuffle"}]),
            "{\"id\":\"shuffle\"}",
        ),
        ("dtype", json!("=f4"), json!("<f4"), "\"=f4\""),
        (
            "compressor",
            json!({"id": "pco"}),
            json!({"id": "pcodec"}),
            "\"pco\"",
        ),
        (
            "filters",
            json!([{"id": "shuffle"}, {"id": "bitround", "keepbits": 10}]),
            json!([{"id": "bitround", "keepbits": 10}, {"id": "shuffle"}]),
            "\"bitround\"",
        ),
    ] {
        let mut meta = json!({"shape": [2, 3], "chunks": [2, 3], "dtype": "<f4"});
        meta[field] = rejected;
        let error = ArrayMeta::from_v2_value(&meta, None).unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains(field) && message.contains(offending),
            "{error}"
        );
        meta[field] = accepted;
        ArrayMeta::from_v2_value(&meta, None).unwrap();
    }
}

#[test]
fn v2_chain_has_the_v3_shape() {
    let v2 = ArrayMeta::from_v2(
        br#"{"dtype":">f4","order":"F","shape":[4,6],"chunks":[4,6],"filters":[{"id":"shuffle","elementsize":4}],"compressor":{"id":"zstd","level":3}}"#,
        None,
    )
    .unwrap();
    let equivalent = serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [4, 6],
        "data_type": "float32",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 6]}},
        "chunk_key_encoding": {"name": "v2"},
        "fill_value": null,
        "codecs": [
            {"name": "transpose", "configuration": {"order": [1, 0]}},
            {"name": "bytes", "configuration": {"endian": "big"}},
            {"name": "shuffle", "configuration": {"elementsize": 4}},
            {"name": "zstd", "configuration": {"level": 3}},
        ],
    });
    assert_eq!(
        v2.codecs
            .iter()
            .map(|c| c.name.as_str())
            .collect::<Vec<_>>(),
        ["transpose", "bytes", "shuffle", "zstd"]
    );
    let v3 = ArrayMeta::from_v3_value(&equivalent).unwrap();
    assert_eq!(v2.codecs, v3.codecs);
}

#[test]
fn v2_bytes_codec_takes_its_byte_order_from_the_last_array_codec() {
    // A big-endian array whose filter encodes to a little-endian wire dtype.
    let meta = ArrayMeta::from_v2(
        br#"{"zarr_format":2,"shape":[6],"chunks":[6],"dtype":">f8","fill_value":0.0,"order":"C","filters":[{"id":"fixedscaleoffset","scale":4.0,"offset":0.0,"dtype":">f8","astype":"<i2"}],"compressor":null}"#,
        None,
    )
    .unwrap();
    let names: Vec<_> = meta.codecs.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names, ["fixedscaleoffset", "bytes"]);
    assert_eq!(meta.codecs[1].configuration["endian"], "little");

    // With no declared wire byte order the array dtype decides.
    let meta = ArrayMeta::from_v2(
        br#"{"zarr_format":2,"shape":[6],"chunks":[6],"dtype":">f8","fill_value":0.0,"order":"C","filters":[{"id":"bitround","keepbits":8}],"compressor":null}"#,
        None,
    )
    .unwrap();
    assert_eq!(meta.codecs[1].configuration["endian"], "big");
}

#[test]
fn v2_array_is_read_including_xarray_dimension_names() {
    let m = ArrayMeta::from_v2(V2, Some(V2_ATTRS)).unwrap();
    assert_eq!(m.version, ZarrVersion::V2);
    assert_eq!(m.shape, vec![12, 1800, 3600]);
    assert_eq!(m.chunk_shape, vec![1, 600, 600]);
    assert_eq!(m.dtype, SampleType::Float32);
    assert_eq!(m.endianness, Endianness::Little);
    assert!(m.fill_value.unwrap().is_nan());
    assert_eq!(
        m.codecs.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(),
        ["bytes", "shuffle", "blosc"]
    );
    assert_eq!(
        m.dimension_names,
        Some(vec![
            Some("time".to_string()),
            Some("lat".to_string()),
            Some("lon".to_string())
        ])
    );
    assert_eq!(m.rank(), 3);
    m.require_renderable_rank().unwrap();
}

#[test]
fn v2_chunk_grid_rounds_up_and_keys_use_the_declared_separator() {
    let m = ArrayMeta::from_v2(V2, None).unwrap();
    assert_eq!(m.chunks_per_dim(), vec![12, 3, 6]);
    assert_eq!(m.chunk_count(), 12 * 3 * 6);
    assert_eq!(m.chunk_key(&[0, 1, 2]), "0/1/2");
}

#[test]
fn v2_default_separator_is_a_dot() {
    let src = br#"{"zarr_format":2,"shape":[4,4],"chunks":[2,2],"dtype":"|u1","fill_value":0}"#;
    let m = ArrayMeta::from_v2(src, None).unwrap();
    assert_eq!(m.chunk_key(&[1, 0]), "1.0");
    assert_eq!(m.dtype, SampleType::Uint8);
    assert_eq!(m.fill_value, Some(0.0));
    assert_eq!(
        m.codecs,
        [CodecSpec {
            name: "bytes".into(),
            configuration: Value::Null,
        }]
    );
}

#[test]
fn v3_array_is_read_with_endianness_from_the_bytes_codec() {
    let m = ArrayMeta::from_v3(V3).unwrap();
    assert_eq!(m.version, ZarrVersion::V3);
    assert_eq!(m.shape, vec![1800, 3600]);
    assert_eq!(m.chunk_shape, vec![512, 512]);
    assert_eq!(m.dtype, SampleType::Uint16);
    assert_eq!(m.endianness, Endianness::Big);
    assert_eq!(m.fill_value, Some(0.0));
    assert_eq!(m.chunks_per_dim(), vec![4, 8]);
    assert_eq!(m.chunk_key(&[3, 7]), "c/3/7");
    assert_eq!(
        m.attributes.get("grid_mapping").and_then(Value::as_str),
        Some("spatial_ref")
    );
}

#[test]
fn v3_v2_chunk_key_encoding_is_honoured() {
    let src = br#"{
            "zarr_format": 3, "node_type": "array", "shape": [8, 8], "data_type": "float64",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 4]}},
            "chunk_key_encoding": {"name": "v2"},
            "fill_value": "-Infinity", "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}]
        }"#;
    let m = ArrayMeta::from_v3(src).unwrap();
    assert_eq!(m.chunk_key(&[1, 1]), "1.1");
    assert_eq!(m.fill_value, Some(f64::NEG_INFINITY));
    assert_eq!(m.codecs[0].name, "bytes");
    assert!(m.dtype.needs_f64());
}

#[test]
fn v3_falls_back_to_array_dimensions_attribute_when_dimension_names_omitted() {
    // Omitted `dimension_names` falls back to `_ARRAY_DIMENSIONS`.
    let src = br#"{
            "zarr_format": 3, "node_type": "array", "shape": [2, 4, 8, 8], "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 2, 4, 4]}},
            "fill_value": "NaN",
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "attributes": {"_ARRAY_DIMENSIONS": ["member", "time", "latitude", "longitude"]}
        }"#;
    let m = ArrayMeta::from_v3(src).unwrap();
    assert_eq!(
        m.dimension_names,
        Some(vec![
            Some("member".into()),
            Some("time".into()),
            Some("latitude".into()),
            Some("longitude".into()),
        ])
    );

    // Top-level `"dimension_names": null` also enters the fallback.
    let src_null = br#"{
            "zarr_format": 3, "node_type": "array", "shape": [2, 8, 8], "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 4, 4]}},
            "fill_value": "NaN",
            "dimension_names": null,
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "attributes": {"_ARRAY_DIMENSIONS": ["time", "y", "x"]}
        }"#;
    let m_null = ArrayMeta::from_v3(src_null).unwrap();
    assert_eq!(
        m_null.dimension_names,
        Some(vec![
            Some("time".into()),
            Some("y".into()),
            Some("x".into())
        ])
    );

    // Explicit top-level `dimension_names` (including all-null `[null, null]`) wins in full.
    let src_explicit = br#"{
            "zarr_format": 3, "node_type": "array", "shape": [8, 8], "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 4]}},
            "fill_value": "NaN",
            "dimension_names": ["y", "x"],
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "attributes": {"_ARRAY_DIMENSIONS": ["lat", "lon"]}
        }"#;
    let m2 = ArrayMeta::from_v3(src_explicit).unwrap();
    assert_eq!(
        m2.dimension_names,
        Some(vec![Some("y".into()), Some("x".into())])
    );

    let src_all_null = br#"{
            "zarr_format": 3, "node_type": "array", "shape": [4, 8, 8], "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 4, 4]}},
            "fill_value": "NaN",
            "dimension_names": [null, null, null],
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "attributes": {"_ARRAY_DIMENSIONS": ["time", "y", "x"]}
        }"#;
    let m_all_null = ArrayMeta::from_v3(src_all_null).unwrap();
    assert_eq!(m_all_null.dimension_names, Some(vec![None, None, None]));

    // Malformed legacy `_ARRAY_DIMENSIONS` hints (non-string, duplicate, empty string, wrong rank)
    // are ignored in full so they cannot silently re-bind or transpose axes.
    for bad_attr in [
        r#"["x", "y", 17]"#,
        r#"["time", "time", "x"]"#,
        r#"["time", "", "x"]"#,
        r#"["y", "x"]"#,
        r#""not-an-array""#,
    ] {
        let src_bad = format!(
            r#"{{
                    "zarr_format": 3, "node_type": "array", "shape": [4, 3, 4], "data_type": "float32",
                    "chunk_grid": {{"name": "regular", "configuration": {{"chunk_shape": [2, 3, 4]}}}},
                    "fill_value": "NaN",
                    "codecs": [{{"name": "bytes", "configuration": {{"endian": "little"}}}}],
                    "attributes": {{"_ARRAY_DIMENSIONS": {bad_attr}}}
                }}"#
        );
        let mb = ArrayMeta::from_v3(src_bad.as_bytes()).unwrap();
        assert_eq!(
            mb.dimension_names, None,
            "bad _ARRAY_DIMENSIONS {bad_attr} must be ignored"
        );
    }
}

#[test]
fn a_rank_below_two_is_refused_while_nd_arrays_are_accepted() {
    let src1 = br#"{
            "zarr_format": 3, "node_type": "array", "shape": [4], "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4]}},
            "fill_value": null, "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}]
        }"#;
    let m1 = ArrayMeta::from_v3(src1).unwrap();
    let err1 = m1.require_renderable_rank().unwrap_err();
    assert!(matches!(err1, ZarrError::UnsupportedRank(1)), "{err1}");

    let src4 = br#"{
            "zarr_format": 3, "node_type": "array", "shape": [2, 3, 4, 5], "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 1, 2, 2]}},
            "fill_value": null, "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}]
        }"#;
    let m4 = ArrayMeta::from_v3(src4).unwrap();
    assert_eq!(m4.fill_value, None);
    m4.require_renderable_rank().unwrap();
}

#[test]
fn parses_string_coordinate_dtypes_and_refuses_bare_object() {
    for (native, little) in [("=S8", "|S8"), ("=U12", "<U12")] {
        let parsed = dtype::parse_v2_string_dtype(native, &[]).unwrap();
        assert!(parsed.is_some());
        assert_eq!(parsed, dtype::parse_v2_string_dtype(little, &[]).unwrap());
    }
    let s_meta = ArrayMeta::from_v2(
        br#"{"zarr_format":2,"shape":[3],"chunks":[3],"dtype":"|S8"}"#,
        None,
    )
    .unwrap();
    assert_eq!(s_meta.string_dtype, Some(StringDtype::FixedBytes(8)));
    assert_eq!(s_meta.dtype_label(), "|S8");
    assert!(s_meta.numeric_dtype().is_err());

    let u_meta = ArrayMeta::from_v2(
        br#"{"zarr_format":2,"shape":[3],"chunks":[3],"dtype":"<U12"}"#,
        None,
    )
    .unwrap();
    assert_eq!(
        u_meta.string_dtype,
        Some(StringDtype::FixedUtf32 {
            len: 12,
            endianness: Endianness::Little
        })
    );

    let vlen_meta = ArrayMeta::from_v2(
        br#"{"zarr_format":2,"shape":[3],"chunks":[3],"dtype":"|O","filters":[{"id":"vlen-utf8"}]}"#,
        None,
    )
    .unwrap();
    assert_eq!(vlen_meta.string_dtype, Some(StringDtype::VlenUtf8));

    let bad_obj = ArrayMeta::from_v2(
        br#"{"zarr_format":2,"shape":[3],"chunks":[3],"dtype":"|O"}"#,
        None,
    )
    .unwrap_err();
    assert!(
        matches!(bad_obj, ZarrError::UnsupportedSampleType(_)),
        "{bad_obj}"
    );

    let v3_str = ArrayMeta::from_v3(
        br#"{"zarr_format":3,"node_type":"array","shape":[3],"data_type":"string","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[3]}},"fill_value":"","codecs":[{"name":"vlen-utf8"}]}"#,
    )
    .unwrap();
    assert_eq!(v3_str.string_dtype, Some(StringDtype::VlenUtf8));
}

#[test]
fn an_unreadable_dtype_is_refused_by_name() {
    assert!(matches!(
        parse_codec_dtype(">M8[ns]"),
        Err(ZarrError::UnsupportedSampleType(name)) if name == ">M8[ns]"
    ));
    for (raw, want_dt, want_endian) in [
        (
            r#"{"zarr_format":2,"shape":[2,2],"chunks":[1,1],"dtype":"<c8"}"#,
            SampleType::CFloat32,
            Endianness::Little,
        ),
        (
            r#"{"zarr_format":2,"shape":[2,2],"chunks":[1,1],"dtype":">c8"}"#,
            SampleType::CFloat32,
            Endianness::Big,
        ),
        (
            r#"{"zarr_format":2,"shape":[2,2],"chunks":[1,1],"dtype":"<c16"}"#,
            SampleType::CFloat64,
            Endianness::Little,
        ),
        (
            r#"{"zarr_format":2,"shape":[2,2],"chunks":[1,1],"dtype":">c16"}"#,
            SampleType::CFloat64,
            Endianness::Big,
        ),
    ] {
        let m = ArrayMeta::from_v2(raw.as_bytes(), None).unwrap();
        assert_eq!(m.dtype, want_dt);
        assert_eq!(m.endianness, want_endian);
    }
    let v3_c64 = ArrayMeta::from_v3(
        br#"{"zarr_format":3,"node_type":"array","shape":[2,2],"data_type":"complex64","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,2]}},"fill_value":[0.0,0.0],"codecs":[]}"#,
    )
    .unwrap();
    assert_eq!(v3_c64.dtype, SampleType::CFloat32);
    let v3_c128 = ArrayMeta::from_v3(
        br#"{"zarr_format":3,"node_type":"array","shape":[2,2],"data_type":"complex128","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,2]}},"fill_value":[0.0,0.0],"codecs":[]}"#,
    )
    .unwrap();
    assert_eq!(v3_c128.dtype, SampleType::CFloat64);

    let src_void = br#"{"zarr_format":2,"shape":[2,2],"chunks":[1,1],"dtype":"|V8"}"#;
    let err = ArrayMeta::from_v2(src_void, None).unwrap_err();
    assert!(
        matches!(&err, ZarrError::UnsupportedSampleType(d) if d == "|V8"),
        "{err}"
    );
    let src_f16 = br#"{"zarr_format":2,"shape":[2,2],"chunks":[1,1],"dtype":"<f16"}"#;
    let err_f16 = ArrayMeta::from_v2(src_f16, None).unwrap_err();
    assert!(
        matches!(&err_f16, ZarrError::UnsupportedSampleType(d) if d == "<f16"),
        "{err_f16}"
    );
}

#[test]
fn zero_dimensional_arrays_use_the_specified_single_key() {
    assert_eq!(ChunkKeyEncoding::V2 { separator: '.' }.key(&[]), "0");
    assert_eq!(ChunkKeyEncoding::Default { separator: '/' }.key(&[]), "c");
}

#[test]
fn wide_dtypes_are_flagged_so_the_data_paths_keep_them_exact() {
    for dt in [
        SampleType::Int32,
        SampleType::Uint32,
        SampleType::Int64,
        SampleType::Uint64,
        SampleType::Float64,
        SampleType::CInt32,
        SampleType::CFloat64,
    ] {
        assert!(dt.needs_f64(), "{dt:?}");
    }
    for dt in [
        SampleType::Uint8,
        SampleType::Int16,
        SampleType::Float32,
        SampleType::CInt16,
        SampleType::CFloat32,
    ] {
        assert!(!dt.needs_f64(), "{dt:?}");
    }
}

#[test]
fn v2_one_byte_array_widened_by_big_endian_astype_preserves_wire_endianness() {
    let zarray = br#"{
            "zarr_format": 2,
            "shape": [4, 4],
            "chunks": [4, 4],
            "dtype": "|u1",
            "fill_value": 0,
            "order": "C",
            "filters": [{"id": "astype", "decode_dtype": "|u1", "encode_dtype": ">i2"}],
            "compressor": null
        }"#;
    let meta = ArrayMeta::from_v2(zarray, None).expect("parse v2 widened astype");
    let bytes = meta
        .codecs
        .iter()
        .find(|c| c.name == "bytes")
        .expect("bytes codec inserted");
    assert_eq!(bytes.configuration["endian"], "big");
}

#[test]
fn cf_unsigned_reinterprets_signed_integer_dtypes_and_sentinels() {
    for (v2_dtype, v3_dtype, want_dt, want_stored, neg_fill, want_fill, neg_miss, want_miss) in [
        (
            "|i1",
            "int8",
            SampleType::Uint8,
            SampleType::Int8,
            -1_i64,
            255.0,
            -128_i64,
            128.0,
        ),
        (
            "<i2",
            "int16",
            SampleType::Uint16,
            SampleType::Int16,
            -1,
            65535.0,
            -32768,
            32768.0,
        ),
        (
            "<i4",
            "int32",
            SampleType::Uint32,
            SampleType::Int32,
            -1,
            4_294_967_295.0,
            i64::from(i32::MIN),
            2_147_483_648.0,
        ),
        (
            "<i8",
            "int64",
            SampleType::Uint64,
            SampleType::Int64,
            -1,
            (u64::MAX) as f64,
            i64::MIN,
            9_223_372_036_854_775_808.0,
        ),
    ] {
        let zarray = serde_json::json!({
            "zarr_format": 2,
            "shape": [4, 4],
            "chunks": [4, 4],
            "dtype": v2_dtype,
            "fill_value": neg_fill,
            "order": "C"
        });
        let zattrs = serde_json::json!({
            "_Unsigned": "true",
            "_FillValue": neg_fill,
            "missing_value": neg_miss
        });
        let m2 = ArrayMeta::from_v2_value(&zarray, Some(&zattrs)).unwrap();
        assert_eq!(m2.dtype, want_dt);
        assert!(m2.cf_unsigned);
        assert_eq!(m2.stored_dtype().unwrap(), want_stored);
        assert_eq!(m2.fill_value, Some(want_fill));
        assert_eq!(m2.effective_nodata(), Some(want_fill));
        assert_eq!(m2.nodata_values(), vec![want_fill, want_miss]);

        let v3 = serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [4, 4],
            "data_type": v3_dtype,
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 4]}},
            "fill_value": neg_fill,
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "attributes": { "_Unsigned": true, "_FillValue": neg_fill }
        });
        let m3 = ArrayMeta::from_v3_value(&v3).unwrap();
        assert_eq!(m3.dtype, want_dt);
        assert!(m3.cf_unsigned);
        assert_eq!(m3.stored_dtype().unwrap(), want_stored);
        assert_eq!(m3.effective_nodata(), Some(want_fill));
    }

    // Case-insensitive "TRUE" and "false" / false handling.
    let upper = ArrayMeta::from_v2(
        br#"{"zarr_format":2,"shape":[2,2],"chunks":[2,2],"dtype":"<i2","fill_value":-32768}"#,
        Some(br#"{"_Unsigned":"TRUE"}"#),
    )
    .unwrap();
    assert_eq!(upper.dtype, SampleType::Uint16);
    assert_eq!(upper.effective_nodata(), Some(32768.0));

    let false_on_f32 = ArrayMeta::from_v2(
        br#"{"zarr_format":2,"shape":[2,2],"chunks":[2,2],"dtype":"<f4","fill_value":"NaN"}"#,
        Some(br#"{"_Unsigned":"false"}"#),
    )
    .unwrap();
    assert_eq!(false_on_f32.dtype, SampleType::Float32);
    assert!(!false_on_f32.cf_unsigned);

    // Invalid _Unsigned values or nonsensical dtypes fail with BadField("_Unsigned").
    let bad_f32 = ArrayMeta::from_v2(
        br#"{"zarr_format":2,"shape":[2,2],"chunks":[2,2],"dtype":"<f4","fill_value":0}"#,
        Some(br#"{"_Unsigned":"true"}"#),
    )
    .unwrap_err();
    assert!(
        matches!(
            bad_f32,
            ZarrError::BadField {
                field: "_Unsigned",
                ..
            }
        ),
        "{bad_f32}"
    );

    let bad_val = ArrayMeta::from_v2(
        br#"{"zarr_format":2,"shape":[2,2],"chunks":[2,2],"dtype":"<i2","fill_value":0}"#,
        Some(br#"{"_Unsigned":"maybe"}"#),
    )
    .unwrap_err();
    assert!(
        matches!(
            bad_val,
            ZarrError::BadField {
                field: "_Unsigned",
                ..
            }
        ),
        "{bad_val}"
    );
}

#[test]
fn nodata_values_includes_both_fill_value_and_missing_value() {
    // Explicit _FillValue + scalar missing_value
    let m = ArrayMeta::from_v2(
        br#"{"zarr_format":2,"shape":[4,4],"chunks":[4,4],"dtype":"<f4","fill_value":0}"#,
        Some(br#"{"_FillValue":-9999,"missing_value":-999}"#),
    )
    .unwrap();
    assert_eq!(m.effective_nodata(), Some(-9999.0));
    assert_eq!(m.nodata_values(), vec![-9999.0, -999.0]);

    // Zarr fill_value (no _FillValue attr) + array missing_value
    let m2 = ArrayMeta::from_v2(
        br#"{"zarr_format":2,"shape":[4,4],"chunks":[4,4],"dtype":"<f4","fill_value":-9999}"#,
        Some(br#"{"missing_value":[-999, -888, -9999]}"#),
    )
    .unwrap();
    assert_eq!(m2.nodata_values(), vec![-9999.0, -999.0, -888.0]);
}

#[test]
fn zarr_v3_storage_fill_value_is_not_nodata_without_cf_attribute() {
    let make_v3 = |dtype: &str, fill: serde_json::Value, attrs: serde_json::Value| {
        ArrayMeta::from_v3_value(&serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [4, 4],
            "data_type": dtype,
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 4]}},
            "fill_value": fill,
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "attributes": attrs,
        }))
        .unwrap()
    };

    // 1) Zarr v3 uint8 with storage fill_value = 0 and no CF attributes -> NOT nodata (#1276)
    let v3_no_cf = make_v3("uint8", serde_json::json!(0), serde_json::json!({}));
    assert_eq!(v3_no_cf.fill_value, Some(0.0));
    assert_eq!(v3_no_cf.effective_nodata(), None);
    assert!(v3_no_cf.nodata_values().is_empty());

    // 2) Zarr v3 uint8 with storage fill_value = 0 AND CF _FillValue = 0 -> 0 IS nodata
    let v3_cf_fill = make_v3(
        "uint8",
        serde_json::json!(0),
        serde_json::json!({"_FillValue": 0}),
    );
    assert_eq!(v3_cf_fill.effective_nodata(), Some(0.0));
    assert_eq!(v3_cf_fill.nodata_values(), vec![0.0]);

    // 3) Zarr v3 uint8 with storage fill_value = 0 AND CF missing_value = 255 -> 255 only, not 0
    let v3_cf_miss = make_v3(
        "uint8",
        serde_json::json!(0),
        serde_json::json!({"missing_value": 255}),
    );
    assert_eq!(v3_cf_miss.effective_nodata(), Some(255.0));
    assert_eq!(v3_cf_miss.nodata_values(), vec![255.0]);

    // 4) Zarr v3 float32 with storage fill_value = "NaN" and no CF attributes
    let v3_f32_nan = make_v3("float32", serde_json::json!("NaN"), serde_json::json!({}));
    assert!(v3_f32_nan.fill_value.unwrap().is_nan());
    assert_eq!(v3_f32_nan.effective_nodata(), None);
    assert!(v3_f32_nan.nodata_values().is_empty());

    // 5) Zarr v2 control: .zarray fill_value = 0 IS nodata; fill_value = null is None
    let v2_zero = ArrayMeta::from_v2(
        br#"{"zarr_format":2,"shape":[4,4],"chunks":[4,4],"dtype":"|u1","fill_value":0}"#,
        None,
    )
    .unwrap();
    assert_eq!(v2_zero.effective_nodata(), Some(0.0));
    assert_eq!(v2_zero.nodata_values(), vec![0.0]);

    let v2_null = ArrayMeta::from_v2(
        br#"{"zarr_format":2,"shape":[4,4],"chunks":[4,4],"dtype":"|u1","fill_value":null}"#,
        None,
    )
    .unwrap();
    assert_eq!(v2_null.effective_nodata(), None);
    assert!(v2_null.nodata_values().is_empty());
}

#[test]
fn v3_extension_and_v2_structured_dtypes_report_unsupported_data_type() {
    // v3 fixed_length_utf32 (xarray string coordinate)
    let v3_utf32 = serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [3],
        "data_type": {"name": "fixed_length_utf32", "configuration": {"length_bytes": 16}},
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [3]}},
        "fill_value": "",
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "dimension_names": ["labels"],
        "attributes": {}
    });
    let err = ArrayMeta::from_v3_value(&v3_utf32).unwrap_err();
    assert!(
        matches!(&err, ZarrError::UnsupportedSampleType(name) if name == "fixed_length_utf32"),
        "{err}"
    );
    assert_eq!(err.to_string(), "unsupported data type fixed_length_utf32");
    let listed = ArrayMeta::from_v3_value_listed(&v3_utf32).unwrap();
    assert!(listed.unreadable.is_some());
    assert_eq!(listed.dtype_label(), "fixed_length_utf32");
    assert_eq!(
        listed.require_readable().unwrap_err().to_string(),
        err.to_string()
    );

    // v3 numpy.datetime64
    let v3_dt64 = serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [4],
        "data_type": {"name": "numpy.datetime64", "configuration": {"unit": "ns", "scale_factor": 1}},
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4]}},
        "fill_value": 0,
        "codecs": ["bytes"],
        "attributes": {}
    });
    let err_dt = ArrayMeta::from_v3_value(&v3_dt64).unwrap_err();
    assert_eq!(err_dt.to_string(), "unsupported data type numpy.datetime64");
    let listed_dt = ArrayMeta::from_v3_value_listed(&v3_dt64).unwrap();
    assert_eq!(listed_dt.dtype_label(), "numpy.datetime64");

    // v2 datetime64[ns]
    let v2_dt64 = serde_json::json!({
        "zarr_format": 2,
        "shape": [4, 4],
        "chunks": [4, 4],
        "dtype": "<M8[ns]",
        "fill_value": null,
        "order": "C"
    });
    let err_v2_dt = ArrayMeta::from_v2_value(&v2_dt64, None).unwrap_err();
    assert!(
        matches!(&err_v2_dt, ZarrError::UnsupportedSampleType(d) if d == "<M8[ns]"),
        "{err_v2_dt}"
    );
    let listed_v2_dt = ArrayMeta::from_v2_value_listed(&v2_dt64, None).unwrap();
    assert_eq!(
        listed_v2_dt.require_readable().unwrap_err().to_string(),
        err_v2_dt.to_string()
    );

    // v2 structured dtype
    let v2_struct = serde_json::json!({
        "zarr_format": 2,
        "shape": [4, 4],
        "chunks": [4, 4],
        "dtype": [["a", "<i4"], ["b", "<f4"]],
        "fill_value": null,
        "order": "C"
    });
    let err_v2_struct = ArrayMeta::from_v2_value(&v2_struct, None).unwrap_err();
    assert!(
        matches!(&err_v2_struct, ZarrError::UnsupportedSampleType(d) if d.contains("<i4")),
        "{err_v2_struct}"
    );
    let listed_v2_struct = ArrayMeta::from_v2_value_listed(&v2_struct, None).unwrap();
    assert_eq!(
        listed_v2_struct.require_readable().unwrap_err().to_string(),
        err_v2_struct.to_string()
    );
}

#[test]
fn base64_and_hex_float_fill_and_missing_values_decode_and_reject_garbage() {
    let make_v3 = |dtype: &str, endian: &str, attrs: Value| {
        serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [4, 4],
            "data_type": dtype,
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 4]}},
            "fill_value": "NaN",
            "codecs": [{"name": "bytes", "configuration": {"endian": endian}}],
            "attributes": attrs,
        })
    };

    // 1) xarray v3 float32 with 8-byte LE f64 base64 _FillValue ("AAAAAICHw8A=" == -9999.0)
    for endian in ["little", "big"] {
        let m_xarray = ArrayMeta::from_v3_value(&make_v3(
            "float32",
            endian,
            serde_json::json!({"_FillValue": "AAAAAICHw8A="}),
        ))
        .unwrap();
        assert_eq!(m_xarray.effective_nodata(), Some(-9999.0));
        assert_eq!(m_xarray.nodata_values(), vec![-9999.0]);
    }

    // 2) xarray v3 default NaN base64 ("AAAAAAAA+H8=")
    let m_nan = ArrayMeta::from_v3_value(&make_v3(
        "float32",
        "little",
        serde_json::json!({"_FillValue": "AAAAAAAA+H8="}),
    ))
    .unwrap();
    assert!(m_nan.effective_nodata().unwrap().is_nan());

    // 3) 4-byte LE f32 base64 and 4-byte BE f32 base64
    let f32_le_b64 = base64::engine::general_purpose::STANDARD.encode((-9999.0_f32).to_le_bytes());
    let f32_be_b64 = base64::engine::general_purpose::STANDARD.encode((-9999.0_f32).to_be_bytes());
    let m_f32_le = ArrayMeta::from_v3_value(&make_v3(
        "float32",
        "little",
        serde_json::json!({"_FillValue": f32_le_b64}),
    ))
    .unwrap();
    assert_eq!(m_f32_le.effective_nodata(), Some(-9999.0));
    let m_f32_be = ArrayMeta::from_v3_value(&make_v3(
        "float32",
        "big",
        serde_json::json!({"_FillValue": f32_be_b64}),
    ))
    .unwrap();
    assert_eq!(m_f32_be.effective_nodata(), Some(-9999.0));

    // 4) 2-byte LE f16 base64
    let f16_val = half::f16::from_f32(-999.0);
    let f16_b64 = base64::engine::general_purpose::STANDARD.encode(f16_val.to_le_bytes());
    let m_f16 = ArrayMeta::from_v3_value(&make_v3(
        "float16",
        "little",
        serde_json::json!({"_FillValue": f16_b64}),
    ))
    .unwrap();
    assert_eq!(m_f16.effective_nodata(), Some(f64::from(f16_val.to_f32())));

    // 5) 0x hex strings (f32 and f64)
    let m_hex = ArrayMeta::from_v3_value(&make_v3(
        "float32",
        "little",
        serde_json::json!({
            "_FillValue": "0xc61c3c00",
            "missing_value": ["0xc0c3878000000000", "0xc45e0000"]
        }),
    ))
    .unwrap();
    assert_eq!(m_hex.effective_nodata(), Some(-9999.0));
    assert_eq!(m_hex.nodata_values(), vec![-9999.0, -888.0]);

    // 6) Vector missing_value with base64 elements
    let m888_b64 = base64::engine::general_purpose::STANDARD.encode((-888.0_f32).to_le_bytes());
    let m_vec = ArrayMeta::from_v3_value(&make_v3(
        "float32",
        "little",
        serde_json::json!({"missing_value": ["AAAAAICHw8A=", m888_b64]}),
    ))
    .unwrap();
    assert_eq!(m_vec.effective_nodata(), Some(-9999.0));
    assert_eq!(m_vec.nodata_values(), vec![-9999.0, -888.0]);

    // 7) Undecodable _FillValue or missing_value is reported, not silently ignored
    for bad_val in ["not-a-float!", "AAAA", ""] {
        let err = ArrayMeta::from_v3_value(&make_v3(
            "float32",
            "little",
            serde_json::json!({"_FillValue": bad_val}),
        ))
        .unwrap_err();
        assert!(
            matches!(
                err,
                ZarrError::BadField {
                    field: "_FillValue",
                    ..
                }
            ),
            "expected BadField(_FillValue) for {bad_val:?}, got {err:?}"
        );
    }
    let err_mv = ArrayMeta::from_v3_value(&make_v3(
        "float32",
        "little",
        serde_json::json!({"missing_value": ["AAAAAICHw8A=", "bogus!"]}),
    ))
    .unwrap_err();
    assert!(
        matches!(
            err_mv,
            ZarrError::BadField {
                field: "missing_value",
                ..
            }
        ),
        "{err_mv:?}"
    );
}

#[test]
fn zarr_error_kind_classifies_every_variant() {
    let json_err = serde_json::from_str::<serde_json::Value>("{").unwrap_err();
    let cases: Vec<(ZarrError, ZarrErrorKind)> = vec![
        (ZarrError::Json(json_err), ZarrErrorKind::Corrupt),
        (
            ZarrError::MissingField { field: "shape" },
            ZarrErrorKind::Corrupt,
        ),
        (
            ZarrError::BadField {
                field: "chunks",
                detail: "must be positive".into(),
            },
            ZarrErrorKind::Corrupt,
        ),
        (ZarrError::UnsupportedVersion(4), ZarrErrorKind::Unsupported),
        (
            ZarrError::UnsupportedSampleType("V8".into()),
            ZarrErrorKind::Unsupported,
        ),
        (ZarrError::UnsupportedRank(1), ZarrErrorKind::Unsupported),
        (
            ZarrError::NotAZarrStore {
                searched: "zarr.json",
            },
            ZarrErrorKind::InvalidInput,
        ),
        (
            ZarrError::GroupNotFound { path: "sub".into() },
            ZarrErrorKind::NotFound,
        ),
        (
            ZarrError::Io {
                key: "k".into(),
                message: "disk error".into(),
            },
            ZarrErrorKind::Io,
        ),
        (
            ZarrError::UnsupportedCodec {
                codec: "mystery".into(),
                chunk_key: "0.0".into(),
                supported: "gzip",
            },
            ZarrErrorKind::Unsupported,
        ),
        (
            ZarrError::Codec {
                codec: "zstd".into(),
                chunk_key: "0.0".into(),
                detail: "corrupt frame".into(),
            },
            ZarrErrorKind::Corrupt,
        ),
        (
            ZarrError::ChunkTooLarge {
                chunk_key: "0.0".into(),
                bytes: 1024,
                cap: 512,
            },
            ZarrErrorKind::LimitExceeded,
        ),
        (
            ZarrError::MissingChunk {
                chunk_key: "0.0".into(),
            },
            ZarrErrorKind::NotFound,
        ),
        (
            ZarrError::InvalidSelection {
                detail: "bad band".into(),
            },
            ZarrErrorKind::InvalidInput,
        ),
        (
            ZarrError::UnsupportedCrs {
                crs: "EPSG:99999".into(),
                detail: "unknown".into(),
            },
            ZarrErrorKind::Unsupported,
        ),
        (
            ZarrError::IrregularGrid {
                dim: "x".into(),
                index: 2,
                detail: "non-uniform".into(),
            },
            ZarrErrorKind::Unsupported,
        ),
        (
            ZarrError::VariableNotFound {
                requested: "t2m".into(),
                available: vec!["sst".into()],
            },
            ZarrErrorKind::NotFound,
        ),
        (
            ZarrError::AmbiguousVariable {
                available: vec!["a".into(), "b".into()],
            },
            ZarrErrorKind::InvalidInput,
        ),
        (
            ZarrError::InvalidSel {
                detail: "bad syntax".into(),
            },
            ZarrErrorKind::InvalidInput,
        ),
        (
            ZarrError::SelOutOfRange {
                dim: "time".into(),
                requested: "2099".into(),
                min: "2000".into(),
                max: "2020".into(),
            },
            ZarrErrorKind::OutOfBounds,
        ),
        (
            ZarrError::UnsupportedCalendar {
                calendar: "360_day".into(),
                detail: "unsupported".into(),
            },
            ZarrErrorKind::Unsupported,
        ),
        (
            ZarrError::NotFound {
                key: "s3://b/k".into(),
            },
            ZarrErrorKind::NotFound,
        ),
        (
            ZarrError::OutOfBounds {
                detail: "outside extent".into(),
            },
            ZarrErrorKind::OutOfBounds,
        ),
        (
            ZarrError::UnsupportedOperation {
                detail: "write".into(),
            },
            ZarrErrorKind::Unsupported,
        ),
        (
            ZarrError::Forbidden("s3://blocked/store".into()),
            ZarrErrorKind::Forbidden,
        ),
        (
            ZarrError::UpstreamRefused {
                key: "s3://private/store".into(),
                status: 403,
            },
            ZarrErrorKind::Forbidden,
        ),
        (
            ZarrError::UpstreamTimeout {
                key: "https://ex/c".into(),
                detail: "5s".into(),
            },
            ZarrErrorKind::Timeout,
        ),
        (
            ZarrError::UpstreamError {
                key: "https://ex/c".into(),
                detail: "502".into(),
            },
            ZarrErrorKind::Upstream,
        ),
        (
            ZarrError::CapExceeded {
                kind: "chunks",
                computed: 512,
                cap: 256,
            },
            ZarrErrorKind::LimitExceeded,
        ),
    ];
    for (err, expected) in cases {
        assert_eq!(err.kind(), expected, "wrong kind for {err:?}");
    }
}
