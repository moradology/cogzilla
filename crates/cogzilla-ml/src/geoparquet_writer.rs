//! GeoParquet v1.1 writer for `cogzilla-ml` backed by the Apache `parquet` crate.
//!
//! Keeps `parqour` strictly reader-only while emitting spec-compliant Zstd-compressed
//! GeoParquet v1.1 files with `geo` key-value metadata and struct `bbox` columns.

use std::sync::Arc;

use parquet::basic::Compression;
use parquet::column::writer::ColumnWriter;
use parquet::data_type::ByteArray;
use parquet::file::metadata::KeyValue;
use parquet::file::properties::WriterProperties;
use parquet::file::writer::SerializedFileWriter;
use parquet::schema::parser::parse_message_type;
use serde_json::json;

use crate::MlError;

/// Required or optional typed column values.
#[derive(Debug, Clone)]
pub enum Values<T> {
    Required(Vec<T>),
    Optional(Vec<Option<T>>),
}

impl<T> Values<T> {
    fn len(&self) -> usize {
        match self {
            Self::Required(v) => v.len(),
            Self::Optional(v) => v.len(),
        }
    }
}

/// Typed column payload supported by `cogzilla-ml` GeoParquet outputs.
#[derive(Debug, Clone)]
pub enum ColumnData {
    Int32(Values<i32>),
    Int64(Values<i64>),
    Utf8(Values<String>),
    Binary(Values<Vec<u8>>),
    /// GeoParquet 1.1 `bbox` struct (`xmin`, `ymin`, `xmax`, `ymax` as `f64`).
    Bbox(Vec<[f64; 4]>),
}

impl ColumnData {
    fn len(&self) -> usize {
        match self {
            Self::Int32(v) => v.len(),
            Self::Int64(v) => v.len(),
            Self::Utf8(v) => v.len(),
            Self::Binary(v) => v.len(),
            Self::Bbox(v) => v.len(),
        }
    }
}

/// One named column in a GeoParquet table.
#[derive(Debug, Clone)]
pub struct Column {
    pub name: String,
    pub data: ColumnData,
}

impl Column {
    pub fn new(name: impl Into<String>, data: ColumnData) -> Self {
        Self {
            name: name.into(),
            data,
        }
    }
}

/// GeoParquet v1.1 `geo` metadata specification.
#[derive(Debug, Clone)]
pub struct GeoParquetSpec {
    primary_column: String,
    geometry_types: Vec<String>,
    bbox: Option<[f64; 4]>,
    covering_bbox_column: Option<String>,
}

impl Default for GeoParquetSpec {
    fn default() -> Self {
        Self {
            primary_column: "geometry".to_owned(),
            geometry_types: Vec::new(),
            bbox: None,
            covering_bbox_column: Some("bbox".to_owned()),
        }
    }
}

impl GeoParquetSpec {
    pub fn with_geometry_types<I, S>(mut self, types: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.geometry_types = types.into_iter().map(Into::into).collect();
        self
    }

    pub fn with_bbox(mut self, bbox: [f64; 4]) -> Self {
        self.bbox = Some(bbox);
        self
    }

    pub(crate) fn with_covering_bbox_column(mut self, name: &str) -> Self {
        self.covering_bbox_column = Some(name.to_owned());
        self
    }

    fn to_json(&self, has_bbox_col: bool) -> String {
        let mut col_obj = serde_json::Map::new();
        col_obj.insert("encoding".into(), json!("WKB"));
        col_obj.insert("geometry_types".into(), json!(self.geometry_types));
        if let Some(bb) = self.bbox {
            col_obj.insert("bbox".into(), json!(bb));
        }
        if has_bbox_col && let Some(ref bname) = self.covering_bbox_column {
            col_obj.insert(
                "covering".into(),
                json!({
                    "bbox": {
                        "xmin": [bname, "xmin"],
                        "ymin": [bname, "ymin"],
                        "xmax": [bname, "xmax"],
                        "ymax": [bname, "ymax"],
                    }
                }),
            );
        }
        let mut columns = serde_json::Map::new();
        columns.insert(
            self.primary_column.clone(),
            serde_json::Value::Object(col_obj),
        );
        let root = json!({
            "version": "1.1.0",
            "primary_column": self.primary_column,
            "columns": columns,
        });
        root.to_string()
    }
}

/// Writer options (kept for call-site ergonomics).
#[derive(Debug, Clone, Default)]
pub struct WriterOptions;

/// Write a GeoParquet v1.1 file into an in-memory buffer.
pub fn write_geoparquet(
    cols: &[Column],
    geo: &GeoParquetSpec,
    _opts: &WriterOptions,
) -> Result<Vec<u8>, MlError> {
    let map_err = |e: parquet::errors::ParquetError| MlError::ParquetWrite(e.to_string());

    let num_rows = cols.first().map_or(0, |c| c.data.len());
    for col in cols {
        if col.data.len() != num_rows {
            return Err(MlError::ParquetWrite(format!(
                "column `{}` length {} does not match row count {num_rows}",
                col.name,
                col.data.len()
            )));
        }
    }

    let mut schema_lines = String::from("message schema {\n");
    let mut has_bbox_col = false;
    for col in cols {
        match &col.data {
            ColumnData::Int32(Values::Required(_)) => {
                schema_lines.push_str(&format!("  REQUIRED INT32 {};\n", col.name));
            }
            ColumnData::Int32(Values::Optional(_)) => {
                schema_lines.push_str(&format!("  OPTIONAL INT32 {};\n", col.name));
            }
            ColumnData::Int64(Values::Required(_)) => {
                schema_lines.push_str(&format!("  REQUIRED INT64 {};\n", col.name));
            }
            ColumnData::Int64(Values::Optional(_)) => {
                schema_lines.push_str(&format!("  OPTIONAL INT64 {};\n", col.name));
            }
            ColumnData::Utf8(Values::Required(_)) => {
                schema_lines.push_str(&format!("  REQUIRED BYTE_ARRAY {} (UTF8);\n", col.name));
            }
            ColumnData::Utf8(Values::Optional(_)) => {
                schema_lines.push_str(&format!("  OPTIONAL BYTE_ARRAY {} (UTF8);\n", col.name));
            }
            ColumnData::Binary(Values::Required(_)) => {
                schema_lines.push_str(&format!("  REQUIRED BYTE_ARRAY {};\n", col.name));
            }
            ColumnData::Binary(Values::Optional(_)) => {
                schema_lines.push_str(&format!("  OPTIONAL BYTE_ARRAY {};\n", col.name));
            }
            ColumnData::Bbox(_) => {
                if geo.covering_bbox_column.as_deref() == Some(col.name.as_str()) {
                    has_bbox_col = true;
                }
                schema_lines.push_str(&format!(
                    "  REQUIRED GROUP {} {{\n    REQUIRED DOUBLE xmin;\n    REQUIRED DOUBLE ymin;\n    REQUIRED DOUBLE xmax;\n    REQUIRED DOUBLE ymax;\n  }}\n",
                    col.name
                ));
            }
        }
    }
    schema_lines.push_str("}\n");

    let schema = Arc::new(parse_message_type(&schema_lines).map_err(map_err)?);
    let props = Arc::new(
        WriterProperties::builder()
            .set_compression(Compression::ZSTD(Default::default()))
            .set_key_value_metadata(Some(vec![KeyValue::new(
                "geo".to_owned(),
                geo.to_json(has_bbox_col),
            )]))
            .build(),
    );

    let mut out = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut out, schema, props).map_err(map_err)?;

    if num_rows > 0 {
        let mut rg = writer.next_row_group().map_err(map_err)?;
        for col in cols {
            match &col.data {
                ColumnData::Int32(Values::Required(vals)) => {
                    let mut cw = rg.next_column().map_err(map_err)?.expect("int32 col");
                    if let ColumnWriter::Int32ColumnWriter(typed) = cw.untyped() {
                        typed.write_batch(vals, None, None).map_err(map_err)?;
                    }
                    cw.close().map_err(map_err)?;
                }
                ColumnData::Int32(Values::Optional(vals)) => {
                    let mut cw = rg.next_column().map_err(map_err)?.expect("opt int32 col");
                    let defs: Vec<i16> = vals.iter().map(|v| i16::from(v.is_some())).collect();
                    let present: Vec<i32> = vals.iter().copied().flatten().collect();
                    if let ColumnWriter::Int32ColumnWriter(typed) = cw.untyped() {
                        typed
                            .write_batch(&present, Some(&defs), None)
                            .map_err(map_err)?;
                    }
                    cw.close().map_err(map_err)?;
                }
                ColumnData::Int64(Values::Required(vals)) => {
                    let mut cw = rg.next_column().map_err(map_err)?.expect("int64 col");
                    if let ColumnWriter::Int64ColumnWriter(typed) = cw.untyped() {
                        typed.write_batch(vals, None, None).map_err(map_err)?;
                    }
                    cw.close().map_err(map_err)?;
                }
                ColumnData::Int64(Values::Optional(vals)) => {
                    let mut cw = rg.next_column().map_err(map_err)?.expect("opt int64 col");
                    let defs: Vec<i16> = vals.iter().map(|v| i16::from(v.is_some())).collect();
                    let present: Vec<i64> = vals.iter().copied().flatten().collect();
                    if let ColumnWriter::Int64ColumnWriter(typed) = cw.untyped() {
                        typed
                            .write_batch(&present, Some(&defs), None)
                            .map_err(map_err)?;
                    }
                    cw.close().map_err(map_err)?;
                }
                ColumnData::Utf8(Values::Required(vals)) => {
                    let mut cw = rg.next_column().map_err(map_err)?.expect("utf8 col");
                    let bytes: Vec<ByteArray> =
                        vals.iter().map(|s| ByteArray::from(s.as_str())).collect();
                    if let ColumnWriter::ByteArrayColumnWriter(typed) = cw.untyped() {
                        typed.write_batch(&bytes, None, None).map_err(map_err)?;
                    }
                    cw.close().map_err(map_err)?;
                }
                ColumnData::Utf8(Values::Optional(vals)) => {
                    let mut cw = rg.next_column().map_err(map_err)?.expect("opt utf8 col");
                    let defs: Vec<i16> = vals.iter().map(|v| i16::from(v.is_some())).collect();
                    let bytes: Vec<ByteArray> = vals
                        .iter()
                        .filter_map(|v| v.as_deref().map(ByteArray::from))
                        .collect();
                    if let ColumnWriter::ByteArrayColumnWriter(typed) = cw.untyped() {
                        typed
                            .write_batch(&bytes, Some(&defs), None)
                            .map_err(map_err)?;
                    }
                    cw.close().map_err(map_err)?;
                }
                ColumnData::Binary(Values::Required(vals)) => {
                    let mut cw = rg.next_column().map_err(map_err)?.expect("binary col");
                    let bytes: Vec<ByteArray> =
                        vals.iter().map(|b| ByteArray::from(b.as_slice())).collect();
                    if let ColumnWriter::ByteArrayColumnWriter(typed) = cw.untyped() {
                        typed.write_batch(&bytes, None, None).map_err(map_err)?;
                    }
                    cw.close().map_err(map_err)?;
                }
                ColumnData::Binary(Values::Optional(vals)) => {
                    let mut cw = rg.next_column().map_err(map_err)?.expect("opt binary col");
                    let defs: Vec<i16> = vals.iter().map(|v| i16::from(v.is_some())).collect();
                    let bytes: Vec<ByteArray> = vals
                        .iter()
                        .filter_map(|v| v.as_deref().map(ByteArray::from))
                        .collect();
                    if let ColumnWriter::ByteArrayColumnWriter(typed) = cw.untyped() {
                        typed
                            .write_batch(&bytes, Some(&defs), None)
                            .map_err(map_err)?;
                    }
                    cw.close().map_err(map_err)?;
                }
                ColumnData::Bbox(vals) => {
                    for axis in 0..4 {
                        let mut cw = rg.next_column().map_err(map_err)?.expect("bbox leaf col");
                        let coords: Vec<f64> = vals.iter().map(|bb| bb[axis]).collect();
                        if let ColumnWriter::DoubleColumnWriter(typed) = cw.untyped() {
                            typed.write_batch(&coords, None, None).map_err(map_err)?;
                        }
                        cw.close().map_err(map_err)?;
                    }
                }
            }
        }
        rg.close().map_err(map_err)?;
    }

    writer.close().map_err(map_err)?;
    Ok(out)
}
