//! Row-oriented test builders on top of [`super::raw_writer`].
//!
//! Test fixtures across the workspace describe columns as `Vec<Option<T>>` plus a nullability
//! flag. The fixture writer splits that into [`Values::Required`] / [`Values::Optional`]; this
//! module keeps the fixture-friendly shape and converts at write time, rejecting nulls in
//! required columns just like the writer does.

use std::collections::BTreeMap;

use super::raw_writer::{Column, ColumnData, Values, WriterOptions};
use parqour::{CompressionCodec, Encoding, ParquetError};

pub use super::pages::wrap_data_page_v1;
pub use super::raw_writer::GeoParquetSpec;
pub use parqour::wkb::{
    encode_wkb_bbox_polygon, encode_wkb_multipolygon, encode_wkb_point, encode_wkb_polygon,
};

/// Options for [`write_parquet`] / [`write_geoparquet`].
#[derive(Debug, Clone)]
pub struct ParquetWriterOptions {
    /// Page compression codec.
    pub compression: CompressionCodec,
    /// Ignored: `parqour` always uses its fastest Zstandard level.
    pub zstd_level: i32,
    /// Maximum rows per row group; `0` is treated as `1`.
    pub row_group_size: usize,
    /// Extra footer key-value metadata entries.
    pub key_value_metadata: BTreeMap<String, String>,
}

impl Default for ParquetWriterOptions {
    fn default() -> Self {
        Self {
            compression: CompressionCodec::Snappy,
            zstd_level: 3,
            row_group_size: 65_536,
            key_value_metadata: BTreeMap::new(),
        }
    }
}

impl ParquetWriterOptions {
    fn to_writer_options(&self) -> WriterOptions {
        let rows = self.row_group_size.max(1);
        let mut opts = WriterOptions::default()
            .with_compression(self.compression)
            .with_row_group_size(rows);
        for (k, v) in &self.key_value_metadata {
            opts = opts.with_key_value(k.clone(), v.clone());
        }
        opts
    }
}

/// Typed column payload; `None` entries are nulls.
#[derive(Debug, Clone)]
pub enum WriteColumnData {
    Bool(Vec<Option<bool>>),
    Int32(Vec<Option<i32>>),
    Int64(Vec<Option<i64>>),
    Float32(Vec<Option<f32>>),
    Float64(Vec<Option<f64>>),
    Utf8(Vec<Option<String>>),
    Binary(Vec<Option<Vec<u8>>>),
    /// GeoParquet v1.1 nested `bbox` struct (always `REQUIRED`).
    BboxStruct(Vec<[f64; 4]>),
}

impl WriteColumnData {
    pub fn len(&self) -> usize {
        match self {
            Self::Bool(v) => v.len(),
            Self::Int32(v) => v.len(),
            Self::Int64(v) => v.len(),
            Self::Float32(v) => v.len(),
            Self::Float64(v) => v.len(),
            Self::Utf8(v) => v.len(),
            Self::Binary(v) => v.len(),
            Self::BboxStruct(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Named column; `nullable == false` emits a `REQUIRED` column and rejects `None` entries.
#[derive(Debug, Clone)]
pub struct WriteColumn {
    pub name: String,
    pub data: WriteColumnData,
    pub nullable: bool,
}

impl WriteColumn {
    pub fn required(name: impl Into<String>, data: WriteColumnData) -> Self {
        Self {
            name: name.into(),
            data,
            nullable: false,
        }
    }

    pub fn optional(name: impl Into<String>, data: WriteColumnData) -> Self {
        Self {
            name: name.into(),
            data,
            nullable: true,
        }
    }

    fn to_column(&self) -> Result<Column, ParquetError> {
        fn values<T: Clone>(
            name: &str,
            v: &[Option<T>],
            nullable: bool,
        ) -> Result<Values<T>, ParquetError> {
            if nullable {
                return Ok(Values::Optional(v.to_vec()));
            }
            v.iter()
                .map(|x| {
                    x.clone().ok_or_else(|| {
                        ParquetError::InvalidInput(format!(
                            "REQUIRED column {name:?} contains a null"
                        ))
                    })
                })
                .collect::<Result<Vec<_>, _>>()
                .map(Values::Required)
        }
        let (n, nl) = (self.name.as_str(), self.nullable);
        let data = match &self.data {
            WriteColumnData::Bool(v) => ColumnData::Bool(values(n, v, nl)?),
            WriteColumnData::Int32(v) => ColumnData::Int32(values(n, v, nl)?),
            WriteColumnData::Int64(v) => ColumnData::Int64(values(n, v, nl)?),
            WriteColumnData::Float32(v) => ColumnData::Float(values(n, v, nl)?),
            WriteColumnData::Float64(v) => ColumnData::Double(values(n, v, nl)?),
            WriteColumnData::Utf8(v) => ColumnData::Utf8(values(n, v, nl)?),
            WriteColumnData::Binary(v) => ColumnData::Binary(values(n, v, nl)?),
            WriteColumnData::BboxStruct(v) => ColumnData::Bbox(v.clone()),
        };
        Ok(Column::new(n, data))
    }
}

fn to_columns(columns: &[WriteColumn]) -> Result<Vec<Column>, ParquetError> {
    columns.iter().map(WriteColumn::to_column).collect()
}

/// Write an in-memory Parquet file.
pub fn write_parquet(
    columns: &[WriteColumn],
    options: &ParquetWriterOptions,
) -> Result<Vec<u8>, ParquetError> {
    super::raw_writer::write_parquet(&to_columns(columns)?, &options.to_writer_options())
}

/// Write an in-memory GeoParquet v1.1 file with `"geo"` metadata from `geo`.
pub fn write_geoparquet(
    columns: &[WriteColumn],
    geo: &GeoParquetSpec,
    options: ParquetWriterOptions,
) -> Result<Vec<u8>, ParquetError> {
    super::raw_writer::write_geoparquet(&to_columns(columns)?, geo, &options.to_writer_options())
}

/// Write an in-memory Parquet file attaching `geo.to_json_string()` verbatim under `"geo"`,
/// without running the strict GeoParquet writer's WKB validation or automatic bbox inference.
/// Useful for hostile / malformed-WKB / bbox-only / missing-file-bbox reader tests.
pub fn write_geoparquet_raw_meta(
    columns: &[WriteColumn],
    geo: &GeoParquetSpec,
    mut options: ParquetWriterOptions,
) -> Result<Vec<u8>, ParquetError> {
    let raw_json = geo.to_json_string().ok_or_else(|| {
        ParquetError::InvalidInput("write_geoparquet_raw_meta requires v1.1 geo metadata".into())
    })?;
    options
        .key_value_metadata
        .insert("geo".to_string(), raw_json);
    write_parquet(columns, &options)
}

/// Compress a raw page payload with `codec` (Uncompressed, Gzip and Zstd only).
pub fn compress_page(
    raw: &[u8],
    codec: CompressionCodec,
    zstd_level: i32,
) -> Result<Vec<u8>, ParquetError> {
    let codec_err = |e: cogzilla_codec::CodecError| {
        ParquetError::InvalidInput(format!("fixture compression failed: {e}"))
    };
    match codec {
        CompressionCodec::Uncompressed => Ok(raw.to_vec()),
        CompressionCodec::Gzip => cogzilla_codec::compress_gzip(raw).map_err(codec_err),
        CompressionCodec::Brotli => cogzilla_codec::compress_brotli(raw).map_err(codec_err),
        CompressionCodec::Zstd => cogzilla_codec::compress_zstd(raw, zstd_level).map_err(codec_err),
        CompressionCodec::Snappy => Ok(encode_snappy_literals(raw)),
        other => Err(ParquetError::InvalidInput(format!(
            "fixture compress_page does not support {other:?}"
        ))),
    }
}

/// Compress `raw_values` with `codec` and wrap them into a `DataPage` v1.
///
/// Returns `(page_bytes, uncompressed_payload_len, total_page_len)`.
pub fn encode_data_page_v1(
    raw_values: &[u8],
    num_values: usize,
    encoding: Encoding,
    codec: CompressionCodec,
) -> Result<(Vec<u8>, usize, usize), ParquetError> {
    let comp = compress_page(raw_values, codec, 3)?;
    Ok(wrap_data_page_v1(
        raw_values.len(),
        &comp,
        num_values,
        encoding,
    ))
}

/// [`write_geoparquet`] with the primary column's `"crs"` written verbatim: `None` omits it
/// (default `OGC:CRS84`), `Some(Value::Null)` writes an explicit unknown CRS, and any other value
/// is inserted as-is — including invalid declarations that [`GeoParquetSpec::crs`] cannot
/// express.
pub fn write_geoparquet_with_raw_crs(
    columns: &[WriteColumn],
    geo: &GeoParquetSpec,
    crs: Option<serde_json::Value>,
    mut options: ParquetWriterOptions,
) -> Result<Vec<u8>, ParquetError> {
    let raw_json = geo.to_json_string().ok_or_else(|| {
        ParquetError::InvalidInput(
            "write_geoparquet_with_raw_crs requires v1.1 geo metadata".into(),
        )
    })?;
    let mut json: serde_json::Value = serde_json::from_str(&raw_json)
        .map_err(|e| ParquetError::InvalidInput(format!("geo metadata JSON: {e}")))?;
    if let Some(col) = json
        .get_mut("columns")
        .and_then(|c| c.get_mut(&geo.primary_column))
        .and_then(serde_json::Value::as_object_mut)
    {
        match crs {
            Some(v) => {
                col.insert("crs".to_string(), v);
            }
            None => {
                col.remove("crs");
            }
        }
    }
    options
        .key_value_metadata
        .insert("geo".to_string(), json.to_string());
    write_parquet(columns, &options)
}

/// Encode `raw` as a valid raw Snappy block using uncompressed literal chunks (test fixture helper).
fn encode_snappy_literals(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len() + raw.len() / 60 + 16);
    let mut n = raw.len();
    loop {
        let mut b = (n & 0x7f) as u8;
        n >>= 7;
        if n != 0 {
            b |= 0x80;
        }
        out.push(b);
        if n == 0 {
            break;
        }
    }
    for chunk in raw.chunks(60) {
        out.push(((chunk.len() - 1) as u8) << 2);
        out.extend_from_slice(chunk);
    }
    out
}
