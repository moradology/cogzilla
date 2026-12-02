//! JSON-to-Python conversion helpers and Arrow C Stream [`PyTable`] (zero `unsafe`).

use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::arrow_ffi::{
    ArrowColumn, ArrowColumnData, ArrowTable, arrow_table_to_c_stream_capsule,
};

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
    serde_json::from_str(&dumped)
        .map_err(|e| PyValueError::new_err(format!("failed to serialize Python object as JSON: {e}")))
}

/// Tabular output from `zonal_stats` and `Catalog.search` implementing the Arrow PyCapsule
/// Interface (`__arrow_c_stream__`) and `.to_dicts()`.
///
/// Materializes typed Arrow column buffers from JSON row records and retains both so
/// `__arrow_c_stream__` and `.to_dicts()` can be called repeatedly.
#[pyclass(name = "Table")]
#[derive(Clone)]
pub struct PyTable {
    pub arrow: Arc<ArrowTable>,
    pub rows: Vec<serde_json::Map<String, serde_json::Value>>,
}

impl PyTable {
    /// Build a [`PyTable`] from a list of JSON row objects, inferring typed Arrow columns
    /// (`Int64`, `Float64`, `Bool`, or `Utf8` fallback).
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

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum ColKind {
            Unknown,
            Bool,
            Int64,
            Float64,
            Utf8,
        }

        let mut columns = Vec::with_capacity(col_names.len());
        for name in col_names {
            let mut kind = ColKind::Unknown;
            for row in &rows {
                let Some(val) = row.get(&name) else { continue };
                match val {
                    serde_json::Value::Null => {}
                    serde_json::Value::Bool(_) => {
                        kind = match kind {
                            ColKind::Unknown | ColKind::Bool => ColKind::Bool,
                            _ => ColKind::Utf8,
                        };
                    }
                    serde_json::Value::Number(n) => {
                        if n.is_i64() {
                            kind = match kind {
                                ColKind::Unknown | ColKind::Int64 => ColKind::Int64,
                                ColKind::Float64 => ColKind::Float64,
                                _ => ColKind::Utf8,
                            };
                        } else {
                            kind = match kind {
                                ColKind::Unknown | ColKind::Int64 | ColKind::Float64 => {
                                    ColKind::Float64
                                }
                                _ => ColKind::Utf8,
                            };
                        }
                    }
                    _ => {
                        kind = ColKind::Utf8;
                    }
                }
            }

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
mod tests {
    use super::*;

    #[test]
    fn py_table_infers_column_types_with_widening_and_utf8_fallback() {
        let mut r1 = serde_json::Map::new();
        r1.insert("flag".to_string(), serde_json::json!(true));
        r1.insert("count".to_string(), serde_json::json!(10));
        r1.insert("widened".to_string(), serde_json::json!(1));
        r1.insert("mixed".to_string(), serde_json::json!(42));
        r1.insert("all_null".to_string(), serde_json::Value::Null);

        let mut r2 = serde_json::Map::new();
        r2.insert("flag".to_string(), serde_json::Value::Null);
        r2.insert("count".to_string(), serde_json::json!(-5));
        r2.insert("widened".to_string(), serde_json::json!(2.5));
        r2.insert("mixed".to_string(), serde_json::json!("text"));
        r2.insert("all_null".to_string(), serde_json::Value::Null);

        let tbl = PyTable::from_json_rows(vec![r1, r2]);
        assert_eq!(tbl.__len__(), 2);
        assert_eq!(
            tbl.column_names(),
            vec!["all_null", "count", "flag", "mixed", "widened"]
        );

        let col = |name: &str| {
            &tbl.arrow
                .columns
                .iter()
                .find(|c| c.name == name)
                .unwrap()
                .data
        };
        assert!(matches!(col("flag"), ArrowColumnData::Bool(v) if v == &[Some(true), None]));
        assert!(matches!(col("count"), ArrowColumnData::Int64(v) if v == &[Some(10), Some(-5)]));
        assert!(matches!(
            col("widened"),
            ArrowColumnData::Float64(v) if v == &[Some(1.0), Some(2.5)]
        ));
        assert!(matches!(
            col("mixed"),
            ArrowColumnData::Utf8(v) if v == &[Some("42".to_string()), Some("text".to_string())]
        ));
        assert!(matches!(col("all_null"), ArrowColumnData::Utf8(v) if v == &[None, None]));
    }

    #[test]
    fn json_to_py_and_py_to_json_roundtrip() {
        Python::initialize();
        Python::attach(|py| {
            let original = serde_json::json!({
                "null": null,
                "bool": true,
                "int": -42,
                "float": 3.5,
                "str": "hello",
                "arr": [1, "two", false, null],
                "obj": { "k": "v" }
            });
            let py_obj = json_to_py(py, &original).unwrap();
            let roundtripped = py_to_json(py, py_obj.bind(py)).unwrap();
            assert_eq!(roundtripped, original);
        });
    }
}
