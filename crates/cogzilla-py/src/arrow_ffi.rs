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
    UInt64Array, downcast_dictionary_array,
};
use arrow_schema::{DataType, Field, Schema};
use cogzilla_tiler::ffi_abi::{select_wkb_geometry_field, validate_arrow_32bit_offset_bytes};
use cogzilla_tiler::{CrsModel, parse_crs_identifier};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyCapsule;

/// Pure-Rust column values exported through the Arrow C Stream interface.
#[derive(Debug, Clone)]
pub enum ArrowColumnData {
    Utf8(Vec<Option<String>>),
    Int64(Vec<Option<i64>>),
    UInt64(Vec<Option<u64>>),
    Float64(Vec<Option<f64>>),
    Bool(Vec<Option<bool>>),
    Binary(Vec<Option<Vec<u8>>>),
}

impl ArrowColumnData {
    pub fn len(&self) -> usize {
        match self {
            Self::Utf8(v) => v.len(),
            Self::Int64(v) => v.len(),
            Self::UInt64(v) => v.len(),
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
        validate_arrow_32bit_offset_bytes(name, bytes).map_err(PyValueError::new_err)?;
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
                ArrowColumnData::UInt64(values) => Arc::new(UInt64Array::from_iter(values.iter())),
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
/// The CRS is read from the geometry field's `ARROW:extension:metadata` JSON (`"crs"` as an
/// authority string or PROJJSON with an `id`). It is `None` when absent (GeoArrow default
/// OGC:CRS84). An unparseable CRS is an error unless `has_explicit_crs` is set.
///
/// Releases the Python GIL via `py.detach` before reading the stream schema, iterating batches
/// (`get_next`), and releasing the stream so Python-backed or multi-threaded Arrow producers can
/// acquire the GIL without deadlocking.
pub fn read_arrow_c_stream_wkb(
    obj: &Bound<'_, PyAny>,
    attribute: Option<&str>,
    has_explicit_crs: bool,
) -> PyResult<(Vec<ArrowWkbRow>, Option<CrsModel>)> {
    let py = obj.py();
    let owned_stream = take_arrow_c_stream(obj)?;
    let attr_owned = attribute.map(str::to_owned);
    py.detach(move || {
        let reader = RecordBatchStreamReader::try_new(owned_stream)
            .map_err(|err| format!("Could not read Arrow stream struct schema: {err}"))?;
        read_arrow_stream_wkb(reader, attr_owned.as_deref(), has_explicit_crs)
    })
    .map_err(PyValueError::new_err)
}

fn validate_attribute_data_type(dt: &DataType) -> Result<(), String> {
    match dt {
        DataType::Dictionary(keys, values) => {
            if !keys.is_integer() {
                return Err(format!("unsupported index type '{keys}'"));
            }
            if values.is_integer() || values.is_string() {
                Ok(())
            } else {
                Err(format!("unsupported value type '{values}'"))
            }
        }
        other if other.is_integer() || other.is_string() || *other == DataType::Null => Ok(()),
        other => Err(format!("unsupported value type '{other}'")),
    }
}

/// Extract the CRS from a GeoArrow field's `ARROW:extension:metadata` JSON, if any.
fn geoarrow_field_crs(field: &Field) -> Result<Option<CrsModel>, String> {
    let Some(meta) = field.metadata().get("ARROW:extension:metadata") else {
        return Ok(None);
    };
    let name = field.name();
    let value: serde_json::Value = serde_json::from_str(meta).map_err(|err| {
        format!("Arrow geometry field '{name}' has invalid ARROW:extension:metadata JSON: {err}")
    })?;
    let crs = match value.get("crs") {
        None | Some(serde_json::Value::Null) => return Ok(None),
        Some(crs) => crs,
    };
    let unsupported = || {
        format!(
            "Arrow geometry field '{name}' has an unsupported CRS in its GeoArrow metadata: {crs}"
        )
    };
    let ident = match crs {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Object(obj) => {
            let id = obj.get("id").ok_or_else(unsupported)?;
            let authority = id.get("authority").and_then(|v| v.as_str());
            let code = id.get("code").map(|c| match c {
                serde_json::Value::String(s) => s.clone(),
                other => other.to_string(),
            });
            match (authority, code) {
                (Some(a), Some(c)) => format!("{a}:{c}"),
                _ => return Err(unsupported()),
            }
        }
        _ => return Err(unsupported()),
    };
    parse_crs_identifier(&ident)
        .map(Some)
        .map_err(|err| format!("{}: {err}", unsupported()))
}

fn wkb_geometry_index(schema: &Schema) -> Result<usize, String> {
    let is_binary = |field: &Field| {
        matches!(
            field.data_type(),
            DataType::Binary | DataType::LargeBinary | DataType::BinaryView
        )
    };
    let mut declared = schema.fields().iter().enumerate().filter(|(_, field)| {
        matches!(
            field
                .metadata()
                .get("ARROW:extension:name")
                .map(String::as_str),
            Some("geoarrow.wkb" | "ogc.wkb")
        )
    });
    if let Some((idx, field)) = declared.next() {
        if declared.next().is_some() {
            return Err("Arrow stream declares multiple WKB geometry fields".into());
        }
        if !is_binary(field) {
            return Err(format!(
                "Arrow WKB geometry field '{}' must be binary",
                field.name()
            ));
        }
        return Ok(idx);
    }
    select_wkb_geometry_field(schema.fields().iter().map(|field| {
        (field.name().as_str(), is_binary(field))
    })).ok_or_else(|| {
        "Arrow stream does not contain a WKB binary geometry column (Binary, LargeBinary or BinaryView)"
            .to_string()
    })
}

fn read_arrow_stream_wkb(
    reader: RecordBatchStreamReader,
    attribute: Option<&str>,
    has_explicit_crs: bool,
) -> Result<(Vec<ArrowWkbRow>, Option<CrsModel>), String> {
    let schema = reader.schema();
    let mut attr_idx = None;
    for (idx, field) in schema.fields().iter().enumerate() {
        let name = field.name().as_str();
        if Some(name) == attribute {
            validate_attribute_data_type(field.data_type())
                .map_err(|err| format!("Arrow attribute '{name}' has {err}"))?;
            attr_idx = Some(idx);
        }
    }
    if let Some(name) = attribute
        && attr_idx.is_none()
    {
        return Err(format!(
            "Arrow attribute column '{name}' not found in the zone stream"
        ));
    }
    let geom_idx = wkb_geometry_index(&schema)?;
    let detected_crs = match geoarrow_field_crs(schema.field(geom_idx)) {
        Ok(crs) => crs,
        Err(_) if has_explicit_crs => None,
        Err(err) => return Err(err),
    };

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
            }?;
        }
    }
    Ok((rows, detected_crs))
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
) -> Result<(), String> {
    macro_rules! read_integers {
        ($type:ty) => {
            set_attribute_values(
                values.as_primitive::<$type>(),
                indices,
                rows,
                |row, value| {
                    row.attr_i64 = Some(i64::from(value));
                    Ok(())
                },
            )
        };
    }
    let set_string = |row: &mut ArrowWkbRow, value: &str| {
        row.attr_str = Some(value.to_owned());
        Ok(())
    };
    match values.data_type() {
        DataType::Int8 => read_integers!(Int8Type),
        DataType::UInt8 => read_integers!(UInt8Type),
        DataType::Int16 => read_integers!(Int16Type),
        DataType::UInt16 => read_integers!(UInt16Type),
        DataType::Int32 => read_integers!(Int32Type),
        DataType::UInt32 => read_integers!(UInt32Type),
        DataType::Int64 => read_integers!(Int64Type),
        DataType::UInt64 => set_attribute_values(
            values.as_primitive::<UInt64Type>(),
            indices,
            rows,
            |row, value| {
                row.attr_i64 = Some(
                    i64::try_from(value)
                        .map_err(|_| format!("UInt64 attribute value {value} exceeds i64::MAX"))?,
                );
                Ok(())
            },
        ),
        DataType::Utf8 => {
            set_attribute_values(values.as_string::<i32>(), indices, rows, set_string)
        }
        DataType::LargeUtf8 => {
            set_attribute_values(values.as_string::<i64>(), indices, rows, set_string)
        }
        DataType::Utf8View => {
            set_attribute_values(values.as_string_view(), indices, rows, set_string)
        }
        DataType::Null => Ok(()),
        dt => Err(format!("unsupported value type '{dt}'")),
    }
}

fn set_attribute_values<A: ArrayAccessor>(
    values: A,
    indices: impl Iterator<Item = Option<usize>>,
    rows: &mut [ArrowWkbRow],
    set: impl Fn(&mut ArrowWkbRow, A::Item) -> Result<(), String>,
) -> Result<(), String> {
    for (row, index) in rows.iter_mut().zip(indices) {
        if let Some(index) = index
            && values.is_valid(index)
        {
            set(row, values.value(index))?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
