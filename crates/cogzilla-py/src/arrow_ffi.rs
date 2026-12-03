//! Arrow C Stream import and export through `arrow-array` and Python capsules.
//!
//! Exports Cogzilla tables and imports WKB geometry with optional attributes for `burn_zones`.

use std::{ptr::NonNull, sync::Arc};

use arrow_array::cast::AsArray;
use arrow_array::ffi_stream::{FFI_ArrowArrayStream, RecordBatchStreamReader};
use arrow_array::types::{
    Int8Type, Int16Type, Int32Type, Int64Type, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
};
use arrow_array::{
    Array, ArrayAccessor, ArrayRef, BinaryArray, BooleanArray, Float64Array, Int64Array,
    RecordBatch, RecordBatchIterator, RecordBatchOptions, RecordBatchReader, StringArray,
    downcast_dictionary_array,
};
use arrow_schema::{DataType, Field, Schema};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyCapsule;

/// Pure-Rust column values exported through the Arrow C Stream interface.
#[derive(Debug, Clone)]
pub enum ArrowColumnData {
    Utf8(Vec<Option<String>>),
    Int64(Vec<Option<i64>>),
    Float64(Vec<Option<f64>>),
    Bool(Vec<Option<bool>>),
    Binary(Vec<Option<Vec<u8>>>),
}

impl ArrowColumnData {
    pub fn len(&self) -> usize {
        match self {
            Self::Utf8(v) => v.len(),
            Self::Int64(v) => v.len(),
            Self::Float64(v) => v.len(),
            Self::Bool(v) => v.len(),
            Self::Binary(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[derive(Debug, Clone)]
pub struct ArrowColumn {
    pub name: String,
    pub data: ArrowColumnData,
}

/// Pure-Rust columnar table exported via `__arrow_c_stream__`.
#[derive(Debug, Clone)]
pub struct ArrowTable {
    pub num_rows: usize,
    pub columns: Vec<ArrowColumn>,
}

impl ArrowTable {
    pub fn new(num_rows: usize, columns: Vec<ArrowColumn>) -> Self {
        Self { num_rows, columns }
    }
}

/// Extracted row from an incoming Arrow C Stream (`geometry` WKB bytes + optional attribute value).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArrowWkbRow {
    pub wkb: Option<Vec<u8>>,
    pub attr_i64: Option<i64>,
    pub attr_str: Option<String>,
}

/// Export a table as a single record batch in an `arrow_array_stream` capsule.
pub fn arrow_table_to_c_stream_capsule(
    py: Python<'_>,
    table: Arc<ArrowTable>,
) -> PyResult<Py<PyAny>> {
    // Utf8 and Binary columns use 32-bit offsets. Report a column that cannot be addressed
    // with them instead of letting the array builder panic.
    for ArrowColumn { name, data } in &table.columns {
        let bytes: usize = match data {
            ArrowColumnData::Utf8(values) => values.iter().flatten().map(String::len).sum(),
            ArrowColumnData::Binary(values) => values.iter().flatten().map(Vec::len).sum(),
            _ => 0,
        };
        if bytes > i32::MAX as usize {
            return Err(PyValueError::new_err(format!(
                "column '{name}' holds {bytes} bytes, more than a 32-bit Arrow offset can address"
            )));
        }
    }

    let (fields, columns) = table
        .columns
        .iter()
        .map(|ArrowColumn { name, data }| {
            let array: ArrayRef = match data {
                ArrowColumnData::Utf8(values) => {
                    Arc::new(StringArray::from_iter(values.iter().map(Option::as_deref)))
                }
                ArrowColumnData::Int64(values) => Arc::new(Int64Array::from_iter(values.iter())),
                ArrowColumnData::Float64(values) => {
                    Arc::new(Float64Array::from_iter(values.iter()))
                }
                ArrowColumnData::Bool(values) => Arc::new(BooleanArray::from_iter(values.iter())),
                ArrowColumnData::Binary(values) => {
                    Arc::new(BinaryArray::from_iter(values.iter().map(Option::as_deref)))
                }
            };
            let field = Field::new(name.replace('\0', ""), array.data_type().clone(), true);
            (field, array)
        })
        .unzip::<_, _, Vec<_>, Vec<_>>();

    let schema = Arc::new(Schema::new(fields));
    let options = RecordBatchOptions::new().with_row_count(Some(table.num_rows));
    let batch = RecordBatch::try_new_with_options(Arc::clone(&schema), columns, &options)
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    let reader = RecordBatchIterator::new(std::iter::once(Ok(batch)), schema);
    let stream = FFI_ArrowArrayStream::new(Box::new(reader));
    let stream = NonNull::new(Box::into_raw(Box::new(stream))).expect("boxed stream is non-null");
    // SAFETY: The pointer addresses an owned C-ABI stream. The capsule destructor
    // drops the box and Arrow releases the stream if it still owns the reader.
    let capsule = unsafe {
        PyCapsule::new_with_pointer_and_destructor(
            py,
            stream.cast(),
            c"arrow_array_stream",
            Some(drop_stream_capsule),
        )
    };
    match capsule {
        Ok(capsule) => Ok(capsule.into_any().unbind()),
        Err(err) => {
            // SAFETY: Capsule creation failed, so this function still owns the box.
            unsafe { drop(Box::from_raw(stream.as_ptr())) };
            Err(err)
        }
    }
}

unsafe extern "C" fn drop_stream_capsule(capsule: *mut pyo3::ffi::PyObject) {
    // SAFETY: CPython passes the capsule constructed above. Its pointer is the same
    // boxed stream even if a consumer moved the stream and renamed the capsule.
    unsafe {
        let name = pyo3::ffi::PyCapsule_GetName(capsule);
        let stream = pyo3::ffi::PyCapsule_GetPointer(capsule, name).cast::<FFI_ArrowArrayStream>();
        drop(Box::from_raw(stream));
    }
}

/// Acquire ownership of a Python object's `FFI_ArrowArrayStream` while holding the GIL,
/// marking the source capsule's stream struct as released per the Arrow PyCapsule Interface.
fn take_arrow_c_stream(obj: &Bound<'_, PyAny>) -> PyResult<FFI_ArrowArrayStream> {
    let capsule = obj.call_method0("__arrow_c_stream__")?;
    let invalid_capsule = || {
        PyValueError::new_err(
            "__arrow_c_stream__ did not return a valid 'arrow_array_stream' PyCapsule",
        )
    };
    let stream_ptr = capsule
        .cast::<PyCapsule>()
        .map_err(|_| invalid_capsule())?
        .pointer_checked(Some(c"arrow_array_stream"))
        .map_err(|_| invalid_capsule())?;
    // SAFETY: A conforming `__arrow_c_stream__` producer supplies a valid, properly aligned
    // `FFI_ArrowArrayStream` in the capsule. Replacing it with `FFI_ArrowArrayStream::empty()`
    // moves ownership into Rust and marks the capsule's struct as released so its destructor
    // will not double-release it.
    let owned = unsafe {
        std::ptr::replace(
            stream_ptr.cast::<FFI_ArrowArrayStream>().as_ptr(),
            FFI_ArrowArrayStream::empty(),
        )
    };
    Ok(owned)
}

/// Consume a Python object's `__arrow_c_stream__` and extract WKB geometry and an optional
/// integer, string, dictionary or null attribute. Geometry comes from the last field named
/// `geometry` or `wkb_geometry` with type Binary, LargeBinary or BinaryView, or the first
/// field with one of those types if neither name matches. String attributes can be Utf8,
/// LargeUtf8 or Utf8View. Selected columns are validated with `validate_full()` before use.
///
/// Releases the Python GIL via `py.detach` before reading the stream schema, iterating batches
/// (`get_next`), and releasing the stream so Python-backed or multi-threaded Arrow producers can
/// acquire the GIL without deadlocking.
pub fn read_arrow_c_stream_wkb(
    obj: &Bound<'_, PyAny>,
    attribute: Option<&str>,
) -> PyResult<Vec<ArrowWkbRow>> {
    let py = obj.py();
    let owned_stream = take_arrow_c_stream(obj)?;
    let attr_owned = attribute.map(str::to_owned);
    py.detach(move || {
        let reader = RecordBatchStreamReader::try_new(owned_stream)
            .map_err(|err| format!("Could not read Arrow stream struct schema: {err}"))?;
        read_arrow_stream_wkb(reader, attr_owned.as_deref())
    })
    .map_err(PyValueError::new_err)
}

fn read_arrow_stream_wkb(
    reader: RecordBatchStreamReader,
    attribute: Option<&str>,
) -> Result<Vec<ArrowWkbRow>, String> {
    let schema = reader.schema();
    let mut geom_idx = None;
    let mut attr_idx = None;
    for (idx, field) in schema.fields().iter().enumerate() {
        let name = field.name().as_str();
        if matches!(
            field.data_type(),
            DataType::Binary | DataType::LargeBinary | DataType::BinaryView
        ) && (matches!(name, "geometry" | "wkb_geometry") || geom_idx.is_none())
        {
            geom_idx = Some(idx);
        }
        if Some(name) == attribute {
            if let DataType::Dictionary(keys, values) = field.data_type() {
                if !keys.is_integer() {
                    return Err(format!(
                        "Arrow dictionary attribute '{name}' has unsupported index type '{keys}'"
                    ));
                }
                if !values.is_integer()
                    && !matches!(
                        values.as_ref(),
                        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
                    )
                {
                    return Err(format!(
                        "Arrow dictionary attribute '{name}' has unsupported value type '{values}'"
                    ));
                }
            }
            attr_idx = Some(idx);
        }
    }
    let geom_idx = geom_idx.ok_or_else(|| {
        "Arrow stream does not contain a WKB binary geometry column (Binary, LargeBinary or BinaryView)"
            .to_string()
    })?;

    let mut rows = Vec::new();
    for batch in reader {
        let batch = batch.map_err(|err| err.to_string())?;
        let geometry = batch.column(geom_idx).as_ref();
        let attribute = attr_idx.map(|idx| batch.column(idx).as_ref());
        geometry
            .to_data()
            .validate_full()
            .map_err(|err| err.to_string())?;
        if let Some(array) = attribute {
            // Full validation also checks the dictionary keys and recursively validates its values.
            array
                .to_data()
                .validate_full()
                .map_err(|err| err.to_string())?;
        }

        let start = rows.len();
        match geometry.data_type() {
            DataType::Binary => append_wkb_rows(geometry.as_binary::<i32>().iter(), &mut rows),
            DataType::LargeBinary => append_wkb_rows(geometry.as_binary::<i64>().iter(), &mut rows),
            DataType::BinaryView => append_wkb_rows(geometry.as_binary_view().iter(), &mut rows),
            _ => unreachable!("geometry type was checked in the schema"),
        }
        if let Some(array) = attribute {
            let rows = &mut rows[start..];
            downcast_dictionary_array! {
                array => read_attribute_values(array.values().as_ref(), array.keys_iter(), rows),
                _ => read_attribute_values(array, (0..rows.len()).map(Some), rows),
            }
        }
    }
    Ok(rows)
}

fn append_wkb_rows<'a>(
    values: impl Iterator<Item = Option<&'a [u8]>>,
    rows: &mut Vec<ArrowWkbRow>,
) {
    rows.extend(values.map(|value| ArrowWkbRow {
        wkb: value.map(<[u8]>::to_vec),
        attr_i64: None,
        attr_str: None,
    }));
}

fn read_attribute_values(
    values: &dyn Array,
    indices: impl Iterator<Item = Option<usize>>,
    rows: &mut [ArrowWkbRow],
) {
    macro_rules! read_integers {
        ($type:ty, $convert:expr) => {
            set_attribute_values(
                values.as_primitive::<$type>(),
                indices,
                rows,
                |row, value| {
                    row.attr_i64 = Some($convert(value));
                },
            )
        };
    }
    match values.data_type() {
        DataType::Int8 => read_integers!(Int8Type, i64::from),
        DataType::UInt8 => read_integers!(UInt8Type, i64::from),
        DataType::Int16 => read_integers!(Int16Type, i64::from),
        DataType::UInt16 => read_integers!(UInt16Type, i64::from),
        DataType::Int32 => read_integers!(Int32Type, i64::from),
        DataType::UInt32 => read_integers!(UInt32Type, i64::from),
        DataType::Int64 => read_integers!(Int64Type, std::convert::identity),
        DataType::UInt64 => read_integers!(UInt64Type, |value| value as i64),
        DataType::Utf8 => {
            set_attribute_values(values.as_string::<i32>(), indices, rows, |row, value| {
                row.attr_str = Some(value.to_owned());
            });
        }
        DataType::LargeUtf8 => {
            set_attribute_values(values.as_string::<i64>(), indices, rows, |row, value| {
                row.attr_str = Some(value.to_owned());
            });
        }
        DataType::Utf8View => {
            set_attribute_values(values.as_string_view(), indices, rows, |row, value| {
                row.attr_str = Some(value.to_owned());
            });
        }
        _ => {}
    }
}

fn set_attribute_values<A: ArrayAccessor>(
    values: A,
    indices: impl Iterator<Item = Option<usize>>,
    rows: &mut [ArrowWkbRow],
    set: impl Fn(&mut ArrowWkbRow, A::Item),
) {
    for (row, index) in rows.iter_mut().zip(indices) {
        if let Some(index) = index
            && values.is_valid(index)
        {
            set(row, values.value(index));
        }
    }
}

#[cfg(test)]
mod tests {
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

    fn import_reader(
        reader: impl RecordBatchReader + Send + 'static,
        attribute: Option<&str>,
    ) -> Result<Vec<ArrowWkbRow>, String> {
        let stream = FFI_ArrowArrayStream::new(Box::new(reader));
        let reader = RecordBatchStreamReader::try_new(stream).map_err(|err| err.to_string())?;
        read_arrow_stream_wkb(reader, attribute)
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

    fn dictionary<K: ArrowDictionaryKeyType>(
        keys: PrimitiveArray<K>,
        values: ArrayRef,
    ) -> ArrayRef {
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
        check_integer_attribute!(UInt64Array, 1, u64::MAX, 1, -1);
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
        let batch = geometry_and_attribute(Arc::new(NullArray::new(4)));
        for attribute in [Some("attr"), None, Some("missing")] {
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
        assert_eq!(
            import_batches(vec![sliced], Some("attr")).unwrap(),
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
        let batch = RecordBatch::try_from_iter([
            ("geometry", geometry),
            ("attr", dictionary(keys, values)),
        ])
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
}
