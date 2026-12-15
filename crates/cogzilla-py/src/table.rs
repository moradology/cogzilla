//! JSON-to-Python conversion helpers and Arrow C Stream [`PyTable`] (zero `unsafe`).

use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::arrow_ffi::{ArrowColumn, ArrowColumnData, ArrowTable, arrow_table_to_c_stream_capsule};

/// Convert a [`serde_json::Value`] into a native Python object (`None`, `bool`, `int`, `float`,
/// `str`, `list`, `dict`).
pub fn json_to_py(py: Python<'_>, val: &serde_json::Value) -> PyResult<Py<PyAny>> {
    match val {
        serde_json::Value::Null => Ok(py.None()),
        serde_json::Value::Bool(b) => Ok(b.into_pyobject(py)?.to_owned().into_any().unbind()),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(i.into_pyobject(py)?.into_any().unbind())
            } else if let Some(u) = n.as_u64() {
                Ok(u.into_pyobject(py)?.into_any().unbind())
            } else if let Some(f) = n.as_f64() {
                Ok(f.into_pyobject(py)?.into_any().unbind())
            } else {
                Ok(py.None())
            }
        }
        serde_json::Value::String(s) => Ok(s.into_pyobject(py)?.into_any().unbind()),
        serde_json::Value::Array(arr) => {
            let list = PyList::empty(py);
            for item in arr {
                list.append(json_to_py(py, item)?)?;
            }
            Ok(list.into_any().unbind())
        }
        serde_json::Value::Object(map) => {
            let dict = PyDict::new(py);
            for (k, v) in map {
                dict.set_item(k, json_to_py(py, v)?)?;
            }
            Ok(dict.into_any().unbind())
        }
    }
}

/// Convert a Python object (e.g. `dict` / `list` / scalar) to [`serde_json::Value`] via Python's
/// `json.dumps`.
pub fn py_to_json(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<serde_json::Value> {
    let json_mod = py.import("json")?;
    let dumped: String = json_mod.call_method1("dumps", (obj,))?.extract()?;
    py.detach(|| serde_json::from_str(&dumped)).map_err(|e| {
        PyValueError::new_err(format!("failed to serialize Python object as JSON: {e}"))
    })
}

/// Tabular output from `zonal_stats` and `Catalog.search` implementing the Arrow PyCapsule
/// Interface (`__arrow_c_stream__`) and `.to_dicts()`.
///
/// Materializes typed Arrow column buffers from JSON row records and retains both so
/// `__arrow_c_stream__` and `.to_dicts()` can be called repeatedly.
#[pyclass(module = "cogzilla", name = "Table")]
#[derive(Clone)]
pub struct PyTable {
    pub arrow: Arc<ArrowTable>,
    pub rows: Vec<serde_json::Map<String, serde_json::Value>>,
}

impl PyTable {
    /// Build a [`PyTable`] from a list of JSON row objects, inferring typed Arrow columns
    /// (`Int64`, `UInt64`, `Float64`, `Bool`, or `Utf8` fallback).
    pub fn from_json_rows(rows: Vec<serde_json::Map<String, serde_json::Value>>) -> Self {
        let num_rows = rows.len();
        let mut col_names: Vec<String> = Vec::new();
        for row in &rows {
            for k in row.keys() {
                if !col_names.contains(k) {
                    col_names.push(k.clone());
                }
            }
        }

        let mut columns = Vec::with_capacity(col_names.len());
        for name in col_names {
            let kind = infer_col_kind(rows.iter().filter_map(|r| r.get(&name)));
            let data = match kind {
                ColKind::Bool => ArrowColumnData::Bool(
                    rows.iter()
                        .map(|r| r.get(&name).and_then(|v| v.as_bool()))
                        .collect(),
                ),
                ColKind::Int64 => ArrowColumnData::Int64(
                    rows.iter()
                        .map(|r| r.get(&name).and_then(|v| v.as_i64()))
                        .collect(),
                ),
                ColKind::UInt64 => ArrowColumnData::UInt64(
                    rows.iter()
                        .map(|r| r.get(&name).and_then(|v| v.as_u64()))
                        .collect(),
                ),
                ColKind::Float64 => ArrowColumnData::Float64(
                    rows.iter()
                        .map(|r| r.get(&name).and_then(|v| v.as_f64()))
                        .collect(),
                ),
                ColKind::Unknown | ColKind::Utf8 => ArrowColumnData::Utf8(
                    rows.iter()
                        .map(|r| match r.get(&name) {
                            None | Some(serde_json::Value::Null) => None,
                            Some(serde_json::Value::String(s)) => Some(s.clone()),
                            Some(other) => Some(other.to_string()),
                        })
                        .collect(),
                ),
            };
            columns.push(ArrowColumn { name, data });
        }

        Self {
            arrow: Arc::new(ArrowTable::new(num_rows, columns)),
            rows,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ColKind {
    Unknown,
    Bool,
    Int64,
    UInt64,
    Float64,
    Utf8,
}

/// Infer the narrowest lossless Arrow type for a column's non-missing JSON values.
///
/// Integers stay `Int64` unless a value exceeds `i64::MAX`, which makes the column `UInt64`
/// when every other integer is non-negative, or `Utf8` when it also holds a negative value
/// (no 64-bit integer type covers both). Any non-integer number promotes to `Float64` when
/// every integer in the column is exactly representable in `f64`, or falls back to `Utf8`
/// otherwise so no integer is silently rounded. Mixing numbers, bools, strings, arrays or
/// objects falls back to `Utf8`.
fn infer_col_kind<'a>(values: impl Iterator<Item = &'a serde_json::Value>) -> ColKind {
    let (mut bool_, mut number, mut other) = (false, false, false);
    let (mut negative, mut above_i64, mut float, mut inexact_f64) = (false, false, false, false);
    for val in values {
        match val {
            serde_json::Value::Null => {}
            serde_json::Value::Bool(_) => bool_ = true,
            serde_json::Value::Number(n) => {
                number = true;
                if let Some(i) = n.as_i64() {
                    negative |= i < 0;
                    inexact_f64 |= ((i as f64) as i128) != i128::from(i);
                } else if let Some(u) = n.as_u64() {
                    above_i64 = true;
                    inexact_f64 |= ((u as f64) as u128) != u128::from(u);
                } else {
                    float = true;
                }
            }
            _ => other = true,
        }
    }
    match (bool_, number, other) {
        (false, false, false) => ColKind::Unknown,
        (true, false, false) => ColKind::Bool,
        (false, true, false) if float && !inexact_f64 => ColKind::Float64,
        (false, true, false) if float => ColKind::Utf8,
        (false, true, false) if above_i64 && negative => ColKind::Utf8,
        (false, true, false) if above_i64 => ColKind::UInt64,
        (false, true, false) => ColKind::Int64,
        _ => ColKind::Utf8,
    }
}

#[pymethods]
impl PyTable {
    /// Arrow PyCapsule Interface: returns `PyCapsule("arrow_array_stream")` exporting the
    /// materialized Arrow column buffers for `pyarrow.table(tbl)`, `polars.from_arrow(tbl)`, etc.
    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_stream__(
        &self,
        py: Python<'_>,
        requested_schema: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let _ = requested_schema;
        arrow_table_to_c_stream_capsule(py, Arc::clone(&self.arrow))
    }

    /// Return rows as a Python `list[dict]`.
    fn to_dicts(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let list = PyList::empty(py);
        for row in &self.rows {
            let dict = PyDict::new(py);
            for (k, v) in row {
                dict.set_item(k, json_to_py(py, v)?)?;
            }
            list.append(dict)?;
        }
        Ok(list.into_any().unbind())
    }

    /// Column names in Arrow schema order.
    #[getter]
    fn column_names(&self) -> Vec<String> {
        self.arrow.columns.iter().map(|c| c.name.clone()).collect()
    }

    fn __len__(&self) -> usize {
        self.rows.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "Table(rows={}, columns={:?})",
            self.rows.len(),
            self.column_names()
        )
    }
}

#[cfg(test)]
mod tests;
