//! GeoParquet v1.1 writer for `cogzilla-ml` backed by the Apache `parquet` crate.
//!
//! Keeps `parqour` strictly reader-only while emitting spec-compliant Zstd-compressed
//! GeoParquet v1.1 files with `geo` key-value metadata and struct `bbox` columns.

use std::sync::Arc;

use parquet::basic::Compression;
use parquet::data_type::{ByteArray, ByteArrayType, DataType, DoubleType, Int32Type, Int64Type};
use parquet::file::metadata::KeyValue;
use parquet::file::properties::WriterProperties;
use parquet::file::writer::{SerializedFileWriter, SerializedRowGroupWriter};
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

fn map_err(e: parquet::errors::ParquetError) -> MlError {
    MlError::ParquetWrite(e.to_string())
}

/// Write the row group's next leaf, whose schema type must be `D`.
fn write_column<D: DataType>(
    rg: &mut SerializedRowGroupWriter<'_, &mut Vec<u8>>,
    values: &[D::T],
    def_levels: Option<&[i16]>,
) -> Result<(), MlError> {
    let mut cw = rg.next_column().map_err(map_err)?.expect("schema leaf");
    cw.typed::<D>()
        .write_batch(values, def_levels, None)
        .map_err(map_err)?;
    cw.close().map_err(map_err)
}

fn write_optional<D: DataType>(
    rg: &mut SerializedRowGroupWriter<'_, &mut Vec<u8>>,
    rows: impl ExactSizeIterator<Item = Option<D::T>>,
) -> Result<(), MlError> {
    let mut defs = Vec::with_capacity(rows.len());
    let mut present = Vec::with_capacity(rows.len());
    for row in rows {
        defs.push(i16::from(row.is_some()));
        present.extend(row);
    }
    write_column::<D>(rg, &present, Some(&defs))
}

/// Write a GeoParquet v1.1 file into an in-memory buffer.
pub fn write_geoparquet(
    cols: &[Column],
    geo: &GeoParquetSpec,
    _opts: &WriterOptions,
) -> Result<Vec<u8>, MlError> {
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
                ColumnData::Int32(Values::Required(v)) => {
                    write_column::<Int32Type>(&mut rg, v, None)?;
                }
                ColumnData::Int32(Values::Optional(v)) => {
                    write_optional::<Int32Type>(&mut rg, v.iter().copied())?;
                }
                ColumnData::Int64(Values::Required(v)) => {
                    write_column::<Int64Type>(&mut rg, v, None)?;
                }
                ColumnData::Int64(Values::Optional(v)) => {
                    write_optional::<Int64Type>(&mut rg, v.iter().copied())?;
                }
                ColumnData::Utf8(Values::Required(v)) => {
                    let bytes: Vec<_> = v.iter().map(|s| ByteArray::from(s.as_str())).collect();
                    write_column::<ByteArrayType>(&mut rg, &bytes, None)?;
                }
                ColumnData::Utf8(Values::Optional(v)) => {
                    let bytes = v.iter().map(|s| s.as_deref().map(ByteArray::from));
                    write_optional::<ByteArrayType>(&mut rg, bytes)?;
                }
                ColumnData::Binary(Values::Required(v)) => {
                    let bytes: Vec<_> = v.iter().map(|b| ByteArray::from(b.as_slice())).collect();
                    write_column::<ByteArrayType>(&mut rg, &bytes, None)?;
                }
                ColumnData::Binary(Values::Optional(v)) => {
                    let bytes = v.iter().map(|b| b.as_deref().map(ByteArray::from));
                    write_optional::<ByteArrayType>(&mut rg, bytes)?;
                }
                ColumnData::Bbox(vals) => {
                    for axis in 0..4 {
                        let coords: Vec<f64> = vals.iter().map(|bb| bb[axis]).collect();
                        write_column::<DoubleType>(&mut rg, &coords, None)?;
                    }
                }
            }
        }
        rg.close().map_err(map_err)?;
    }

    writer.close().map_err(map_err)?;
    Ok(out)
}
