use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow_array::types::ArrowDictionaryKeyType;
use arrow_array::{
    BinaryViewArray, DictionaryArray, Int8Array, Int16Array, Int32Array, LargeBinaryArray,
    LargeStringArray, NullArray, PrimitiveArray, StringViewArray, UInt8Array, UInt16Array,
    UInt32Array, UInt64Array,
};
use arrow_schema::ArrowError;

fn read_capsule_batches(capsule: &Bound<'_, PyAny>) -> (Arc<Schema>, Vec<RecordBatch>) {
    let stream = capsule
        .cast::<PyCapsule>()
        .unwrap()
        .pointer_checked(Some(c"arrow_array_stream"))
        .unwrap();
    // SAFETY: The capsule owns a live stream from our exporter.
    let reader = unsafe { RecordBatchStreamReader::from_raw(stream.cast().as_ptr()) }.unwrap();
    let schema = reader.schema();
    let batches = reader.collect::<Result<Vec<_>, _>>().unwrap();
    (schema, batches)
}

#[test]
fn export_column_values() {
    let table = ArrowTable::new(
        3,
        [
            (
                "text",
                ArrowColumnData::Utf8(vec![Some("café".into()), None, Some(String::new())]),
            ),
            (
                "integer",
                ArrowColumnData::Int64(vec![Some(-2), None, Some(0)]),
            ),
            (
                "unsigned",
                ArrowColumnData::UInt64(vec![Some(u64::MAX), None, Some((1 << 63) + 1)]),
            ),
            (
                "float",
                ArrowColumnData::Float64(vec![Some(1.5), None, Some(0.0)]),
            ),
            (
                "bo\0ol",
                ArrowColumnData::Bool(vec![Some(true), None, Some(false)]),
            ),
            (
                "geometry",
                ArrowColumnData::Binary(vec![Some(vec![0, 255]), None, Some(vec![])]),
            ),
        ]
        .into_iter()
        .map(|(name, data)| ArrowColumn {
            name: name.into(),
            data,
        })
        .collect(),
    );
    let columns: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from(vec![Some("café"), None, Some("")])),
        Arc::new(Int64Array::from(vec![Some(-2), None, Some(0)])),
        Arc::new(UInt64Array::from(vec![
            Some(u64::MAX),
            None,
            Some((1 << 63) + 1),
        ])),
        Arc::new(Float64Array::from(vec![Some(1.5), None, Some(0.0)])),
        Arc::new(BooleanArray::from(vec![Some(true), None, Some(false)])),
        Arc::new(BinaryArray::from(vec![
            Some(b"\x00\xff".as_slice()),
            None,
            Some(b"".as_slice()),
        ])),
    ];
    let schema = Arc::new(Schema::new(vec![
        Field::new("text", DataType::Utf8, true),
        Field::new("integer", DataType::Int64, true),
        Field::new("unsigned", DataType::UInt64, true),
        Field::new("float", DataType::Float64, true),
        Field::new("bool", DataType::Boolean, true),
        Field::new("geometry", DataType::Binary, true),
    ]));
    let expected = RecordBatch::try_new(Arc::clone(&schema), columns).unwrap();

    Python::initialize();
    Python::attach(|py| {
        let capsule = arrow_table_to_c_stream_capsule(py, Arc::new(table)).unwrap();
        let (actual_schema, batches) = read_capsule_batches(capsule.bind(py));
        assert_eq!(actual_schema, schema);
        assert_eq!(batches, [expected]);

        // The C Data Interface sees format "L", 8-byte aligned values and a validity bitmap.
        let unsigned = batches[0].column(2).to_data();
        let (array, schema) = arrow_array::ffi::to_ffi(&unsigned).unwrap();
        assert_eq!(schema.format(), "L");
        assert_eq!(array.null_count(), 1);
        let validity = array.buffer(0).cast::<u8>();
        let values = array.buffer(1).cast::<u64>();
        assert!(values.is_aligned());
        // SAFETY: Both buffers belong to the live three-row array exported above.
        unsafe {
            assert_eq!(*validity & 0b111, 0b101);
            assert_eq!(*values, u64::MAX);
            assert_eq!(*values.add(2), (1 << 63) + 1);
        }
    });
}

#[test]
fn export_zero_rows_and_zero_columns() {
    let zero_rows = ArrowTable::new(
        0,
        vec![ArrowColumn {
            name: "text".into(),
            data: ArrowColumnData::Utf8(vec![]),
        }],
    );
    let text_schema = Arc::new(Schema::new(vec![Field::new("text", DataType::Utf8, true)]));
    let empty_text = Arc::new(StringArray::from(Vec::<&str>::new()));
    let empty_batch = RecordBatch::try_new(Arc::clone(&text_schema), vec![empty_text]).unwrap();
    let zero_columns = ArrowTable::new(3, vec![]);
    let empty_schema = Arc::new(Schema::empty());
    let no_columns_batch = RecordBatch::try_new_with_options(
        Arc::clone(&empty_schema),
        vec![],
        &RecordBatchOptions::new().with_row_count(Some(3)),
    )
    .unwrap();

    Python::initialize();
    Python::attach(|py| {
        for (table, schema, expected) in [
            (zero_rows, text_schema, empty_batch),
            (zero_columns, empty_schema, no_columns_batch),
        ] {
            let capsule = arrow_table_to_c_stream_capsule(py, Arc::new(table)).unwrap();
            let (actual_schema, batches) = read_capsule_batches(capsule.bind(py));
            assert_eq!(actual_schema, schema);
            assert_eq!(batches, [expected]);
        }
    });
}

#[test]
fn export_rejects_mismatched_child_length() {
    let table = ArrowTable::new(
        2,
        vec![ArrowColumn {
            name: "integer".into(),
            data: ArrowColumnData::Int64(vec![Some(1)]),
        }],
    );
    Python::initialize();
    Python::attach(|py| {
        let err = arrow_table_to_c_stream_capsule(py, Arc::new(table)).unwrap_err();
        assert!(err.is_instance_of::<PyValueError>(py));
    });
}

fn import_reader_crs(
    reader: impl RecordBatchReader + Send + 'static,
    attribute: Option<&str>,
    has_explicit_crs: bool,
) -> Result<(Vec<ArrowWkbRow>, Option<CrsModel>), String> {
    let stream = FFI_ArrowArrayStream::new(Box::new(reader));
    let reader = RecordBatchStreamReader::try_new(stream).map_err(|err| err.to_string())?;
    read_arrow_stream_wkb(reader, attribute, has_explicit_crs)
}

fn import_reader(
    reader: impl RecordBatchReader + Send + 'static,
    attribute: Option<&str>,
) -> Result<Vec<ArrowWkbRow>, String> {
    import_reader_crs(reader, attribute, false).map(|(rows, _)| rows)
}

fn import_batches(
    batches: Vec<RecordBatch>,
    attribute: Option<&str>,
) -> Result<Vec<ArrowWkbRow>, String> {
    let schema = batches[0].schema();
    import_reader(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        attribute,
    )
}

fn row(wkb: Option<&[u8]>, integer: Option<i64>, text: Option<&str>) -> ArrowWkbRow {
    ArrowWkbRow {
        wkb: wkb.map(<[u8]>::to_vec),
        attr_i64: integer,
        attr_str: text.map(str::to_owned),
    }
}

fn geometry_and_attribute(attribute: ArrayRef) -> RecordBatch {
    let geometry: ArrayRef = Arc::new(BinaryArray::from(vec![
        Some(b"first".as_slice()),
        None,
        Some(b"".as_slice()),
        Some(b"last".as_slice()),
    ]));
    RecordBatch::try_from_iter([("geometry", geometry), ("attr", attribute)]).unwrap()
}

fn import_attribute(attribute: ArrayRef) -> Result<Vec<ArrowWkbRow>, String> {
    import_batches(vec![geometry_and_attribute(attribute)], Some("attr"))
}

fn dictionary<K: ArrowDictionaryKeyType>(keys: PrimitiveArray<K>, values: ArrayRef) -> ArrayRef {
    Arc::new(DictionaryArray::try_new(keys, values).unwrap())
}

#[test]
fn import_integer_attributes() {
    macro_rules! check_integer_attribute {
        ($array:ty, $first:expr, $last:expr, $expected_first:expr, $expected_last:expr) => {{
            let values: ArrayRef = Arc::new(<$array>::from(vec![
                Some($first),
                None,
                Some(0),
                Some($last),
            ]));
            assert_eq!(
                import_attribute(Arc::clone(&values)).unwrap(),
                [
                    row(Some(b"first"), Some($expected_first), None),
                    row(None, None, None),
                    row(Some(b""), Some(0), None),
                    row(Some(b"last"), Some($expected_last), None),
                ],
                "{}",
                stringify!($array),
            );
            let keys = <$array>::from(vec![Some(3), None, Some(1), Some(2)]);
            assert_eq!(
                import_attribute(dictionary(keys, values)).unwrap(),
                [
                    row(Some(b"first"), Some($expected_last), None),
                    row(None, None, None),
                    row(Some(b""), None, None),
                    row(Some(b"last"), Some(0), None),
                ],
                "dictionary with {} keys and values",
                stringify!($array),
            );
        }};
    }
    check_integer_attribute!(Int8Array, -1, i8::MIN, -1, -128);
    check_integer_attribute!(UInt8Array, 1, u8::MAX, 1, 255);
    check_integer_attribute!(Int16Array, -1, i16::MIN, -1, -32_768);
    check_integer_attribute!(UInt16Array, 1, u16::MAX, 1, 65_535);
    check_integer_attribute!(Int32Array, -1, i32::MIN, -1, -2_147_483_648);
    check_integer_attribute!(UInt32Array, 1, u32::MAX, 1, 4_294_967_295);
    check_integer_attribute!(Int64Array, -1, i64::MIN, -1, i64::MIN);
    check_integer_attribute!(UInt64Array, 1, i64::MAX as u64, 1, i64::MAX);
}

#[test]
fn import_attribute_schema_matches_oracle() {
    use DataType::*;
    let expected_supported_datatype = [
        (Int8, true),
        (Int16, true),
        (Int32, true),
        (Int64, true),
        (UInt8, true),
        (UInt16, true),
        (UInt32, true),
        (UInt64, true),
        (Utf8, true),
        (LargeUtf8, true),
        (Utf8View, true),
        (Null, true),
        (Float32, false),
        (Float64, false),
        (Boolean, false),
        (Binary, false),
        (LargeBinary, false),
        (FixedSizeBinary(4), false),
        (Date32, false),
        (List(Arc::new(Field::new("item", Int32, true))), false),
        (Struct(vec![Field::new("x", Int32, true)].into()), false),
    ];
    for (value_type, supported) in expected_supported_datatype {
        let encoded = Dictionary(Box::new(Int32), Box::new(value_type.clone()));
        for (dt, expect_ok) in [
            (&value_type, supported),
            // Dictionary-encoded Null values remain rejected (matching test_arrow_stream.py).
            (&encoded, supported && value_type != Null),
        ] {
            // No batches: rejection must happen during schema validation.
            let schema = Arc::new(Schema::new(vec![
                Field::new("geometry", Binary, true),
                Field::new("zone_id", dt.clone(), true),
            ]));
            let reader = RecordBatchIterator::new(std::iter::empty(), schema);
            let result = import_reader(reader, Some("zone_id"));
            assert_eq!(result.is_ok(), expect_ok, "{dt}: {result:?}");
            if let Err(err) = result {
                assert!(
                    err.contains("zone_id") && err.contains(&value_type.to_string()),
                    "{err}"
                );
            }
        }
    }
}

#[test]
fn import_uint64_boundaries() {
    let max = i64::MAX as u64;
    let direct = Arc::new(UInt64Array::from(vec![Some(0), None, None, Some(max)]));
    // The null key and the key referencing a null value both produce null.
    // The out-of-range value at index zero is never selected.
    let encoded = dictionary(
        Int32Array::from(vec![Some(3), None, Some(1), Some(2)]),
        Arc::new(UInt64Array::from(vec![
            Some(u64::MAX),
            None,
            Some(max),
            Some(0),
        ])),
    );
    for values in [encoded, direct] {
        assert_eq!(
            import_attribute(values).unwrap(),
            [
                row(Some(b"first"), Some(0), None),
                row(None, None, None),
                row(Some(b""), None, None),
                row(Some(b"last"), Some(i64::MAX), None),
            ]
        );
    }
}

#[test]
fn import_rejects_uint64_overflow() {
    for overflow in [1 << 63, u64::MAX] {
        let values: ArrayRef = Arc::new(UInt64Array::from(vec![
            Some(0),
            None,
            Some(overflow),
            Some(1),
        ]));
        let encoded = dictionary(
            Int32Array::from(vec![Some(0), None, Some(1), Some(2)]),
            Arc::clone(&values),
        );
        for attr in [values, encoded] {
            let err = import_attribute(attr).unwrap_err();
            assert!(
                err.contains(&overflow.to_string()) && err.contains("i64"),
                "{err}"
            );
        }
    }
}

#[test]
fn import_string_and_null_attributes() {
    let strings = vec![Some("café"), None, Some(""), Some("last")];
    let utf8: ArrayRef = Arc::new(StringArray::from(strings.clone()));
    let large_utf8: ArrayRef = Arc::new(LargeStringArray::from(strings));
    for values in [utf8, large_utf8] {
        assert_eq!(
            import_attribute(Arc::clone(&values)).unwrap(),
            [
                row(Some(b"first"), None, Some("café")),
                row(None, None, None),
                row(Some(b""), None, Some("")),
                row(Some(b"last"), None, Some("last")),
            ],
        );
        let keys = Int8Array::from(vec![Some(3), None, Some(1), Some(2)]);
        assert_eq!(
            import_attribute(dictionary(keys, values)).unwrap(),
            [
                row(Some(b"first"), None, Some("last")),
                row(None, None, None),
                row(Some(b""), None, None),
                row(Some(b"last"), None, Some("")),
            ],
        );
    }
    let expected = [
        row(Some(b"first"), None, None),
        row(None, None, None),
        row(Some(b""), None, None),
        row(Some(b"last"), None, None),
    ];
    let keys = Int32Array::from(vec![Some(0), None, Some(0), Some(0)]);
    let err = import_attribute(dictionary(keys, Arc::new(NullArray::new(1)))).unwrap_err();
    assert!(err.contains("unsupported value type"), "{err}");
    let batch = geometry_and_attribute(Arc::new(NullArray::new(4)));
    for attribute in [Some("attr"), None] {
        assert_eq!(
            import_batches(vec![batch.clone()], attribute).unwrap(),
            expected
        );
    }
}

#[test]
fn import_two_batches_with_offset_and_zero_rows() {
    let batch = geometry_and_attribute(Arc::new(StringArray::from(vec![
        Some("café"),
        None,
        Some(""),
        Some("last"),
    ])));
    let sliced = batch.slice(1, 2);
    assert_eq!(sliced.column(0).nulls().unwrap().offset(), 1);
    assert_eq!(sliced.column(1).nulls().unwrap().offset(), 1);
    let empty = batch.slice(0, 0);
    assert_eq!(
        import_batches(vec![batch, sliced], Some("attr")).unwrap(),
        [
            row(Some(b"first"), None, Some("café")),
            row(None, None, None),
            row(Some(b""), None, Some("")),
            row(Some(b"last"), None, Some("last")),
            row(None, None, None),
            row(Some(b""), None, Some("")),
        ],
    );
    assert_eq!(import_batches(vec![empty], Some("attr")).unwrap(), []);

    let batch = geometry_and_attribute(Arc::new(BooleanArray::from(vec![
        Some(true),
        None,
        Some(false),
        Some(true),
    ])));
    let sliced = batch.slice(1, 2);
    assert_eq!(sliced.column(1).offset(), 1);
    let err = import_batches(vec![sliced.clone()], Some("attr")).unwrap_err();
    assert!(err.contains("Boolean"), "{err}");
    assert_eq!(
        import_batches(vec![sliced], None).unwrap(),
        [row(None, None, None), row(Some(b""), None, None)],
    );
}

#[test]
fn import_selects_last_named_binary_column_or_first_binary_column() {
    let binary: ArrayRef = Arc::new(BinaryArray::from(vec![Some(b"binary".as_slice()), None]));
    let large: ArrayRef = Arc::new(LargeBinaryArray::from(vec![
        Some(b"large binary".as_slice()),
        Some(b"".as_slice()),
    ]));
    for (columns, expected) in [
        (
            [
                ("geometry", Arc::clone(&binary)),
                ("wkb_geometry", Arc::clone(&large)),
            ],
            [
                row(Some(b"large binary"), None, None),
                row(Some(b""), None, None),
            ],
        ),
        (
            [
                ("wkb_geometry", Arc::clone(&large)),
                ("geometry", Arc::clone(&binary)),
            ],
            [row(Some(b"binary"), None, None), row(None, None, None)],
        ),
        (
            [("other", binary), ("also_other", large)],
            [row(Some(b"binary"), None, None), row(None, None, None)],
        ),
    ] {
        let batch = RecordBatch::try_from_iter(columns).unwrap();
        assert_eq!(import_batches(vec![batch], None).unwrap(), expected);
    }
}

#[test]
fn import_rejects_invalid_utf8_in_selected_attribute() {
    let bytes: ArrayRef = Arc::new(BinaryArray::from(vec![b"\xff".as_slice(); 4]));
    let batch = geometry_and_attribute(bytes);
    // Advertise the binary buffers as UTF-8 on the wire. The layouts match, but
    // the payload is invalid and the importer must reject it before reading a string.
    let schema = Arc::new(Schema::new(vec![
        batch.schema().field(0).clone(),
        Field::new("attr", DataType::Utf8, false),
    ]));
    let reader = RecordBatchIterator::new(std::iter::once(Ok(batch)), schema);
    let err = import_reader(reader, Some("attr")).unwrap_err();
    assert!(err.to_lowercase().contains("utf-8"), "{err}");
}

#[test]
fn import_binary_view_and_utf8_view() {
    let geometry: ArrayRef = Arc::new(BinaryViewArray::from(vec![
        Some(b"geometry stored out of line".as_slice()),
        None,
        Some(b"".as_slice()),
    ]));
    let values: ArrayRef = Arc::new(StringViewArray::from(vec![
        Some("café stored out of line"),
        None,
        Some(""),
    ]));
    let batch = RecordBatch::try_from_iter([
        ("payload", Arc::clone(&geometry)),
        ("attr", Arc::clone(&values)),
    ])
    .unwrap();
    assert_eq!(
        import_batches(vec![batch], Some("attr")).unwrap(),
        [
            row(
                Some(b"geometry stored out of line"),
                None,
                Some("café stored out of line"),
            ),
            row(None, None, None),
            row(Some(b""), None, Some("")),
        ],
    );

    let keys = UInt16Array::from(vec![Some(2), None, Some(0)]);
    let batch =
        RecordBatch::try_from_iter([("geometry", geometry), ("attr", dictionary(keys, values))])
            .unwrap();
    assert_eq!(
        import_batches(vec![batch], Some("attr")).unwrap(),
        [
            row(Some(b"geometry stored out of line"), None, Some("")),
            row(None, None, None),
            row(Some(b""), None, Some("café stored out of line")),
        ],
    );
}

#[test]
fn import_rejects_unsupported_dictionary_value_type() {
    let keys = Int8Array::from(vec![Some(0), None, Some(0), Some(0)]);
    let values = Arc::new(Float64Array::from(vec![1.0]));
    let err = import_attribute(dictionary(keys, values)).unwrap_err();
    assert!(err.contains("unsupported value type"), "{err}");
}

#[test]
fn import_returns_second_batch_error_and_drops_reader() {
    let geometry: ArrayRef = Arc::new(BinaryArray::from(vec![b"first".as_slice()]));
    let batch = RecordBatch::try_from_iter([("geometry", geometry)]).unwrap();
    let schema = batch.schema();
    let next_calls = Arc::new(AtomicUsize::new(0));
    let reader_calls = Arc::clone(&next_calls);
    let batches = [
        Ok(batch),
        Err(ArrowError::InvalidArgumentError(
            "second batch failed".into(),
        )),
    ]
    .into_iter()
    .inspect(move |_| {
        reader_calls.fetch_add(1, Ordering::Relaxed);
    });
    let reader = RecordBatchIterator::new(batches, schema);
    assert_eq!(Arc::strong_count(&next_calls), 2);

    let err = import_reader(reader, None).unwrap_err();
    assert!(err.contains("second batch failed"), "{err}");
    assert_eq!(next_calls.load(Ordering::Relaxed), 2);
    assert_eq!(Arc::strong_count(&next_calls), 1);
}

fn batch_with_extension_metadata(meta: Option<&str>) -> RecordBatch {
    let geometry: ArrayRef = Arc::new(BinaryArray::from(vec![Some(b"g".as_slice())]));
    let mut field = Field::new("geometry", DataType::Binary, true);
    if let Some(meta) = meta {
        field.set_metadata([("ARROW:extension:metadata".to_string(), meta.to_string())]);
    }
    RecordBatch::try_new(Arc::new(Schema::new(vec![field])), vec![geometry]).unwrap()
}

fn import_crs(meta: Option<&str>, has_explicit_crs: bool) -> Result<Option<CrsModel>, String> {
    let batch = batch_with_extension_metadata(meta);
    let schema = batch.schema();
    import_reader_crs(
        RecordBatchIterator::new([Ok(batch)], schema),
        None,
        has_explicit_crs,
    )
    .map(|(_, crs)| crs)
}

#[test]
fn import_prefers_declared_wkb_and_its_crs_and_rejects_ambiguity() {
    let declared = |name: &str, extension: &str| {
        let mut field = Field::new(name, DataType::Binary, true);
        field.set_metadata([
            ("ARROW:extension:name".to_string(), extension.to_string()),
            (
                "ARROW:extension:metadata".to_string(),
                r#"{"crs":"EPSG:3857"}"#.to_string(),
            ),
        ]);
        field
    };
    let batch = |first: Field, second: Field| {
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![first, second])),
            vec![
                Arc::new(BinaryArray::from(vec![b"blob".as_slice()])),
                Arc::new(BinaryArray::from(vec![b"shape".as_slice()])),
            ],
        )
        .unwrap()
    };
    for extension in ["geoarrow.wkb", "ogc.wkb"] {
        let input = batch(
            Field::new("geometry", DataType::Binary, true),
            declared("shape", extension),
        );
        let schema = input.schema();
        let (rows, crs) =
            import_reader_crs(RecordBatchIterator::new([Ok(input)], schema), None, false).unwrap();
        assert_eq!(rows, [row(Some(b"shape"), None, None)]);
        assert_eq!(crs, Some(CrsModel::from_epsg(3857).unwrap()));
    }

    let ambiguous = batch(
        declared("geometry", "geoarrow.wkb"),
        declared("shape", "ogc.wkb"),
    );
    let err = import_batches(vec![ambiguous], None).unwrap_err();
    assert!(err.contains("multiple WKB geometry fields"), "{err}");
}

#[test]
fn import_detects_geoarrow_crs() {
    assert_eq!(import_crs(None, false).unwrap(), None);
    assert_eq!(import_crs(Some("{}"), false).unwrap(), None);
    assert_eq!(import_crs(Some(r#"{"crs":null}"#), false).unwrap(), None);
    let web_mercator = Some(CrsModel::from_epsg(3857).unwrap());
    assert_eq!(
        import_crs(Some(r#"{"crs":"EPSG:3857"}"#), false).unwrap(),
        web_mercator
    );
    let projjson = r#"{"crs":{"type":"ProjectedCRS","id":{"authority":"EPSG","code":3857}}}"#;
    assert_eq!(import_crs(Some(projjson), false).unwrap(), web_mercator);
}

#[test]
fn import_rejects_unparseable_geoarrow_crs_unless_explicit() {
    for meta in [
        r#"{"crs":{"type":"ProjectedCRS"}}"#,
        r#"{"crs":"not a crs"}"#,
        r#"{"crs":42}"#,
        "not json",
    ] {
        let err = import_crs(Some(meta), false).unwrap_err();
        assert!(err.contains("geometry"), "{err}");
        assert_eq!(import_crs(Some(meta), true).unwrap(), None);
    }
}

#[test]
fn import_rejects_missing_attribute_column() {
    let batch = geometry_and_attribute(Arc::new(Int32Array::from(vec![1, 2, 3, 4])));
    let err = import_batches(vec![batch], Some("attrr")).unwrap_err();
    assert!(err.contains("'attrr' not found"), "{err}");
}
