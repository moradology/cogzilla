//! Pure-Rust, zero-Arrow, `#![forbid(unsafe_code)]` Apache Parquet & GeoParquet v1.1 writer.
//!
//! Emits spec-compliant Parquet files (`PAR1` magic, `DataPage` v1 with `PLAIN` values and
//! `RLE` definition levels, Snappy / Zstd / Uncompressed compression, v2 `min_value`/`max_value`
//! statistics with `ColumnOrder::TypeDefinedOrder`, nested `bbox` struct, and GeoParquet v1.1
//! `"geo"` JSON metadata) using `cogzilla-parquet`'s existing [`CompactWriter`].

use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::ParquetError;
use crate::compact::{CompactType, CompactWriter};
use crate::metadata::{CompressionCodec, Encoding, LogicalType, PARQUET_MAGIC, PhysicalType, Repetition};

/// Options controlling Parquet file generation.
#[derive(Debug, Clone)]
pub struct ParquetWriterOptions {
    /// Page compression codec (defaults to [`CompressionCodec::Snappy`]).
    ///
    /// Codecs that require optional `cogzilla-codec` features return
    /// [`ParquetError::Unsupported`] when those features are not enabled.
    pub compression: CompressionCodec,
    /// Zstandard compression level used when `compression == CompressionCodec::Zstd`.
    pub zstd_level: i32,
    pub row_group_size: usize,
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

/// Typed column payload for [`write_parquet`].
#[derive(Debug, Clone)]
pub enum WriteColumnData {
    Bool(Vec<Option<bool>>),
    Int32(Vec<Option<i32>>),
    Int64(Vec<Option<i64>>),
    Float32(Vec<Option<f32>>),
    Float64(Vec<Option<f64>>),
    Utf8(Vec<Option<String>>),
    Binary(Vec<Option<Vec<u8>>>),
    /// GeoParquet v1.1 nested `bbox` struct (`xmin`, `ymin`, `xmax`, `ymax` as `REQUIRED DOUBLE`).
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

/// Named column passed to [`write_parquet`].
#[derive(Debug, Clone)]
pub struct WriteColumn {
    pub name: String,
    pub data: WriteColumnData,
    /// When `false`, the column is emitted as `REQUIRED` (fails if any element is `None`).
    /// Ignored for `BboxStruct`, which is always emitted as a `REQUIRED` struct of 4 `REQUIRED` doubles.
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
}

/// GeoParquet v1.1 `"geo"` metadata specification attached to `key_value_metadata["geo"]`.
#[derive(Debug, Clone)]
pub struct GeoParquetV11Spec {
    pub primary_column: String,
    pub geometry_types: Vec<String>,
    /// Overall `[xmin, ymin, xmax, ymax]` bounds in CRS84/WGS84 (or `crs` if specified).
    pub bbox: Option<[f64; 4]>,
    /// Name of the nested `bbox` struct column (default `"bbox"`), if present.
    pub bbox_column: Option<String>,
    /// GeoParquet 1.1 `crs` value:
    /// - `None`: omit `"crs"` (default `OGC:CRS84` / WGS84 lon/lat)
    /// - `Some(Value::Null)`: write explicit `"crs": null` (unknown CRS)
    /// - `Some(Value::Object(_))` / `Some(Value::String(_))`: declared PROJJSON or CRS identifier
    pub crs: Option<Value>,
}

impl Default for GeoParquetV11Spec {
    fn default() -> Self {
        Self {
            primary_column: "geometry".to_string(),
            geometry_types: vec!["Polygon".to_string()],
            bbox: None,
            bbox_column: Some("bbox".to_string()),
            crs: None,
        }
    }
}

impl GeoParquetV11Spec {
    /// Serialize the GeoParquet v1.1 `"geo"` metadata JSON string.
    pub fn to_json_string(&self) -> String {
        let mut col = serde_json::Map::new();
        col.insert("encoding".to_string(), Value::String("WKB".to_string()));
        col.insert(
            "geometry_types".to_string(),
            Value::Array(
                self.geometry_types
                    .iter()
                    .map(|s| Value::String(s.clone()))
                    .collect(),
            ),
        );
        if let Some(bb) = self.bbox {
            col.insert("bbox".to_string(), json!([bb[0], bb[1], bb[2], bb[3]]));
        }
        if let Some(ref crs) = self.crs {
            col.insert("crs".to_string(), crs.clone());
        }
        if let Some(ref bbox_col) = self.bbox_column {
            col.insert(
                "covering".to_string(),
                json!({
                    "bbox": {
                        "xmin": [bbox_col, "xmin"],
                        "ymin": [bbox_col, "ymin"],
                        "xmax": [bbox_col, "xmax"],
                        "ymax": [bbox_col, "ymax"],
                    }
                }),
            );
        }
        let mut cols = serde_json::Map::new();
        cols.insert(self.primary_column.clone(), Value::Object(col));
        let root = json!({
            "version": "1.1.0",
            "primary_column": self.primary_column,
            "columns": Value::Object(cols),
        });
        root.to_string()
    }
}

/// Encode an ISO little-endian WKB `Point` (`wkbType = 1`).
pub fn encode_wkb_point(x: f64, y: f64) -> Vec<u8> {
    let mut out = Vec::with_capacity(21);
    out.push(1u8); // NDR (little-endian)
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&x.to_le_bytes());
    out.extend_from_slice(&y.to_le_bytes());
    out
}

/// Encode an ISO little-endian WKB `Polygon` (`wkbType = 3`) from `[exterior, hole1, ...]`.
/// Rings are automatically closed if `first != last`.
pub fn encode_wkb_polygon(rings: &[Vec<[f64; 2]>]) -> Vec<u8> {
    let mut out = Vec::new();
    out.push(1u8); // NDR (little-endian)
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(rings.len() as u32).to_le_bytes());
    for ring in rings {
        let needs_close = ring.len() >= 2 && ring.first() != ring.last();
        let n_pts = ring.len() + usize::from(needs_close);
        out.extend_from_slice(&(n_pts as u32).to_le_bytes());
        for pt in ring {
            out.extend_from_slice(&pt[0].to_le_bytes());
            out.extend_from_slice(&pt[1].to_le_bytes());
        }
        if needs_close {
            let first = ring[0];
            out.extend_from_slice(&first[0].to_le_bytes());
            out.extend_from_slice(&first[1].to_le_bytes());
        }
    }
    out
}

/// Encode an ISO little-endian WKB `MultiPolygon` (`wkbType = 6`).
pub fn encode_wkb_multipolygon(polygons: &[Vec<Vec<[f64; 2]>>]) -> Vec<u8> {
    let mut out = Vec::new();
    out.push(1u8); // NDR (little-endian)
    out.extend_from_slice(&6u32.to_le_bytes());
    out.extend_from_slice(&(polygons.len() as u32).to_le_bytes());
    for poly in polygons {
        out.extend_from_slice(&encode_wkb_polygon(poly));
    }
    out
}

/// Encode an axis-aligned `[xmin, ymin, xmax, ymax]` bounding box as a CCW WKB `Polygon`.
pub fn encode_wkb_bbox_polygon(bbox: [f64; 4]) -> Vec<u8> {
    let [xmin, ymin, xmax, ymax] = bbox;
    encode_wkb_polygon(&[vec![
        [xmin, ymin],
        [xmax, ymin],
        [xmax, ymax],
        [xmin, ymax],
        [xmin, ymin],
    ]])
}

/// Convenience helper: write a GeoParquet v1.1 file with `"geo"` metadata automatically populated.
pub fn write_geoparquet(
    columns: &[WriteColumn],
    geo: &GeoParquetV11Spec,
    mut options: ParquetWriterOptions,
) -> Result<Vec<u8>, ParquetError> {
    options
        .key_value_metadata
        .insert("geo".to_string(), geo.to_json_string());
    write_parquet(columns, &options)
}

struct LeafSpec {
    path: Vec<String>,
    physical_type: PhysicalType,
    repetition: Repetition,
    logical_type: Option<LogicalType>,
    converted_type: Option<i32>,
}

struct WrittenChunk {
    leaf: usize,
    codec: CompressionCodec,
    num_values: i64,
    total_uncompressed_size: i64,
    total_compressed_size: i64,
    data_page_offset: i64,
    null_count: i64,
    nan_count: Option<i64>,
    min_value: Option<Vec<u8>>,
    max_value: Option<Vec<u8>>,
}

struct WrittenRowGroup {
    chunks: Vec<WrittenChunk>,
    total_byte_size: i64,
    num_rows: i64,
}

/// Write a spec-compliant Apache Parquet file into memory.
pub fn write_parquet(
    columns: &[WriteColumn],
    options: &ParquetWriterOptions,
) -> Result<Vec<u8>, ParquetError> {
    if columns.is_empty() {
        return Err(ParquetError::Format(
            "cannot write Parquet file with zero columns".into(),
        ));
    }
    let num_rows = columns[0].data.len();
    for col in columns.iter().skip(1) {
        if col.data.len() != num_rows {
            return Err(ParquetError::Format(format!(
                "column {:?} length {} != expected {num_rows}",
                col.name,
                col.data.len()
            )));
        }
    }

    // Flatten logical columns into Parquet leaf descriptors.
    let mut leaves: Vec<LeafSpec> = Vec::new();
    for col in columns {
        match &col.data {
            WriteColumnData::Bool(_) => leaves.push(LeafSpec {
                path: vec![col.name.clone()],
                physical_type: PhysicalType::Boolean,
                repetition: rep_of(col.nullable),
                logical_type: None,
                converted_type: None,
            }),
            WriteColumnData::Int32(_) => leaves.push(LeafSpec {
                path: vec![col.name.clone()],
                physical_type: PhysicalType::Int32,
                repetition: rep_of(col.nullable),
                logical_type: None,
                converted_type: None,
            }),
            WriteColumnData::Int64(_) => leaves.push(LeafSpec {
                path: vec![col.name.clone()],
                physical_type: PhysicalType::Int64,
                repetition: rep_of(col.nullable),
                logical_type: None,
                converted_type: None,
            }),
            WriteColumnData::Float32(_) => leaves.push(LeafSpec {
                path: vec![col.name.clone()],
                physical_type: PhysicalType::Float,
                repetition: rep_of(col.nullable),
                logical_type: None,
                converted_type: None,
            }),
            WriteColumnData::Float64(_) => leaves.push(LeafSpec {
                path: vec![col.name.clone()],
                physical_type: PhysicalType::Double,
                repetition: rep_of(col.nullable),
                logical_type: None,
                converted_type: None,
            }),
            WriteColumnData::Utf8(_) => leaves.push(LeafSpec {
                path: vec![col.name.clone()],
                physical_type: PhysicalType::ByteArray,
                repetition: rep_of(col.nullable),
                logical_type: Some(LogicalType::String),
                converted_type: Some(0), // UTF8
            }),
            WriteColumnData::Binary(_) => leaves.push(LeafSpec {
                path: vec![col.name.clone()],
                physical_type: PhysicalType::ByteArray,
                repetition: rep_of(col.nullable),
                logical_type: None,
                converted_type: None,
            }),
            WriteColumnData::BboxStruct(_) => {
                for field in ["xmin", "ymin", "xmax", "ymax"] {
                    leaves.push(LeafSpec {
                        path: vec![col.name.clone(), field.to_string()],
                        physical_type: PhysicalType::Double,
                        repetition: Repetition::Required,
                        logical_type: None,
                        converted_type: None,
                    });
                }
            }
        }
    }

    let mut file = Vec::from(*PARQUET_MAGIC);
    let rg_size = options.row_group_size.max(1);
    let mut row_groups = Vec::new();

    if num_rows > 0 {
        let mut start = 0usize;
        while start < num_rows {
            let end = (start + rg_size).min(num_rows);
            let rg_rows = end - start;
            let mut chunks = Vec::with_capacity(leaves.len());
            let mut rg_uncomp_bytes = 0i64;
            let mut leaf_idx = 0usize;

            for col in columns {
                match &col.data {
                    WriteColumnData::BboxStruct(boxes) => {
                        for comp in 0..4 {
                            let slice: Vec<Option<f64>> =
                                boxes[start..end].iter().map(|b| Some(b[comp])).collect();
                            let chunk = write_f64_chunk(
                                &mut file,
                                leaf_idx,
                                &slice,
                                false,
                                options,
                            )?;
                            rg_uncomp_bytes += chunk.total_uncompressed_size;
                            chunks.push(chunk);
                            leaf_idx += 1;
                        }
                    }
                    other => {
                        let chunk = write_scalar_chunk(
                            &mut file,
                            leaf_idx,
                            other,
                            start..end,
                            col.nullable,
                            options,
                        )?;
                        rg_uncomp_bytes += chunk.total_uncompressed_size;
                        chunks.push(chunk);
                        leaf_idx += 1;
                    }
                }
            }

            row_groups.push(WrittenRowGroup {
                chunks,
                total_byte_size: rg_uncomp_bytes,
                num_rows: rg_rows as i64,
            });
            start = end;
        }
    }

    let footer = encode_file_metadata(columns, &leaves, &row_groups, num_rows as i64, options);
    file.extend_from_slice(&footer);
    file.extend_from_slice(&(footer.len() as u32).to_le_bytes());
    file.extend_from_slice(PARQUET_MAGIC);
    Ok(file)
}

#[inline]
fn rep_of(nullable: bool) -> Repetition {
    if nullable {
        Repetition::Optional
    } else {
        Repetition::Required
    }
}

/// Compress a raw Parquet page payload with `codec`.
///
/// Returns [`ParquetError::Unsupported`] if the requested codec is not available in this build.
pub fn compress_page(
    raw: &[u8],
    codec: CompressionCodec,
    zstd_level: i32,
) -> Result<Vec<u8>, ParquetError> {
    match codec {
        CompressionCodec::Uncompressed => Ok(raw.to_vec()),
        CompressionCodec::Snappy => snap::raw::Encoder::new()
            .compress_vec(raw)
            .map_err(|e| ParquetError::Codec(format!("snappy compress error: {e}"))),
        CompressionCodec::Gzip => cogzilla_codec::compress_gzip(raw)
            .map_err(|e| map_codec_error("gzip", e)),
        CompressionCodec::Zstd => cogzilla_codec::compress_zstd(raw, zstd_level)
            .map_err(|e| map_codec_error("zstd", e)),
        CompressionCodec::Brotli => cogzilla_codec::compress_brotli(raw)
            .map_err(|e| map_codec_error("brotli", e)),
    }
}

fn map_codec_error(codec_name: &str, err: cogzilla_codec::CodecError) -> ParquetError {
    match err {
        cogzilla_codec::CodecError::Unsupported(msg) => {
            ParquetError::Unsupported(format!("{codec_name} compress unavailable: {msg}"))
        }
        other => ParquetError::Codec(format!("{codec_name} compress error: {other}")),
    }
}

/// Encode a Parquet `DataPage` v1 header + compressed payload from already-compressed bytes.
///
/// Returns `(page_bytes, uncompressed_payload_len, total_page_len)`.
pub fn wrap_data_page_v1(
    uncompressed_len: usize,
    compressed_payload: &[u8],
    num_values: usize,
    encoding: Encoding,
) -> (Vec<u8>, usize, usize) {
    let mut hdr = CompactWriter::new();
    let mut last = 0i16;
    hdr.write_i32_field(&mut last, 1, 0); // PageType::DATA_PAGE
    hdr.write_i32_field(&mut last, 2, uncompressed_len as i32);
    hdr.write_i32_field(&mut last, 3, compressed_payload.len() as i32);
    hdr.write_field_hdr(&mut last, 5, CompactType::Struct); // data_page_header
    let mut dh = 0i16;
    hdr.write_i32_field(&mut dh, 1, num_values as i32);
    hdr.write_i32_field(&mut dh, 2, encoding as i32);
    hdr.write_i32_field(&mut dh, 3, Encoding::Rle as i32);
    hdr.write_i32_field(&mut dh, 4, Encoding::Rle as i32);
    hdr.write_stop();
    hdr.write_stop();

    let mut out = hdr.buf;
    out.extend_from_slice(compressed_payload);
    let total_len = out.len();
    (out, uncompressed_len, total_len)
}

/// Compress `raw_values` with `codec` and wrap into a Parquet `DataPage` v1.
///
/// Returns `(page_bytes, uncompressed_payload_len, total_page_len)`.
pub fn encode_data_page_v1(
    raw_values: &[u8],
    num_values: usize,
    encoding: Encoding,
    codec: CompressionCodec,
) -> Result<(Vec<u8>, usize, usize), ParquetError> {
    let comp = compress_page(raw_values, codec, 3)?;
    Ok(wrap_data_page_v1(raw_values.len(), &comp, num_values, encoding))
}

/// Write RLE/bit-packed hybrid definition levels (`bit_width = 1`) prefixed by `u32_le` byte length.
fn encode_def_levels_bitwidth1(present: &[bool], out: &mut Vec<u8>) {
    let mut rle = Vec::new();
    let mut i = 0usize;
    while i < present.len() {
        let val = present[i];
        let mut run = 1usize;
        while i + run < present.len() && present[i + run] == val {
            run += 1;
        }
        // RLE run header: (run << 1) | 0, encoded as unsigned LEB128 varint, followed by 1-byte value.
        cogzilla_codec::encode_varint_u64((run as u64) << 1, &mut rle);
        rle.push(u8::from(val));
        i += run;
    }
    out.extend_from_slice(&(rle.len() as u32).to_le_bytes());
    out.extend_from_slice(&rle);
}

struct PageStats {
    null_count: i64,
    nan_count: Option<i64>,
    min_value: Option<Vec<u8>>,
    max_value: Option<Vec<u8>>,
}

fn emit_data_page(
    file: &mut Vec<u8>,
    leaf: usize,
    num_values: usize,
    raw_page: &[u8],
    options: &ParquetWriterOptions,
    stats: PageStats,
) -> Result<WrittenChunk, ParquetError> {
    let data_page_offset = file.len() as i64;
    let codec = options.compression;
    let comp = compress_page(raw_page, codec, options.zstd_level)?;
    let (page, _, total_comp) = wrap_data_page_v1(raw_page.len(), &comp, num_values, Encoding::Plain);
    let hdr_len = total_comp - comp.len();
    file.extend_from_slice(&page);

    Ok(WrittenChunk {
        leaf,
        codec,
        num_values: num_values as i64,
        total_uncompressed_size: (hdr_len + raw_page.len()) as i64,
        total_compressed_size: total_comp as i64,
        data_page_offset,
        null_count: stats.null_count,
        nan_count: stats.nan_count,
        min_value: stats.min_value,
        max_value: stats.max_value,
    })
}

fn write_f64_chunk(
    file: &mut Vec<u8>,
    leaf: usize,
    values: &[Option<f64>],
    nullable: bool,
    options: &ParquetWriterOptions,
) -> Result<WrittenChunk, ParquetError> {
    let mut raw = Vec::new();
    let mut null_count = 0i64;
    let mut nan_count = 0i64;
    let mut min_v: Option<f64> = None;
    let mut max_v: Option<f64> = None;
    let mut saw_non_finite = false;

    if nullable {
        let present: Vec<bool> = values.iter().map(Option::is_some).collect();
        encode_def_levels_bitwidth1(&present, &mut raw);
    }
    for &opt in values {
        match opt {
            Some(v) => {
                raw.extend_from_slice(&v.to_le_bytes());
                if v.is_finite() {
                    min_v = Some(min_v.map_or(v, |m| m.min(v)));
                    max_v = Some(max_v.map_or(v, |m| m.max(v)));
                } else {
                    if v.is_nan() {
                        nan_count += 1;
                    }
                    saw_non_finite = true;
                }
            }
            None => {
                if !nullable {
                    return Err(ParquetError::Format(
                        "null value in REQUIRED f64 column".into(),
                    ));
                }
                null_count += 1;
            }
        }
    }
    let (min_b, max_b) = if saw_non_finite {
        (None, None)
    } else {
        (
            min_v.map(|v| v.to_le_bytes().to_vec()),
            max_v.map(|v| v.to_le_bytes().to_vec()),
        )
    };
    emit_data_page(
        file,
        leaf,
        values.len(),
        &raw,
        options,
        PageStats {
            null_count,
            nan_count: Some(nan_count),
            min_value: min_b,
            max_value: max_b,
        },
    )
}

fn write_scalar_chunk(
    file: &mut Vec<u8>,
    leaf: usize,
    data: &WriteColumnData,
    range: std::ops::Range<usize>,
    nullable: bool,
    options: &ParquetWriterOptions,
) -> Result<WrittenChunk, ParquetError> {
    let n = range.len();
    let mut raw = Vec::new();
    let mut null_count = 0i64;

    match data {
        WriteColumnData::Bool(vals) => {
            let slice = &vals[range];
            if nullable {
                let present: Vec<bool> = slice.iter().map(Option::is_some).collect();
                encode_def_levels_bitwidth1(&present, &mut raw);
            }
            let mut bit_idx = 0usize;
            let mut cur_byte = 0u8;
            let mut min_v: Option<bool> = None;
            let mut max_v: Option<bool> = None;
            for &opt in slice {
                match opt {
                    Some(b) => {
                        if b {
                            cur_byte |= 1u8 << (bit_idx & 7);
                        }
                        bit_idx += 1;
                        if (bit_idx & 7) == 0 {
                            raw.push(cur_byte);
                            cur_byte = 0;
                        }
                        min_v = Some(min_v.map_or(b, |m| m & b));
                        max_v = Some(max_v.map_or(b, |m| m | b));
                    }
                    None => {
                        if !nullable {
                            return Err(ParquetError::Format(
                                "null value in REQUIRED bool column".into(),
                            ));
                        }
                        null_count += 1;
                    }
                }
            }
            if (bit_idx & 7) != 0 {
                raw.push(cur_byte);
            }
            emit_data_page(
                file,
                leaf,
                n,
                &raw,
                options,
                PageStats {
                    null_count,
                    nan_count: None,
                    min_value: min_v.map(|b| vec![u8::from(b)]),
                    max_value: max_v.map(|b| vec![u8::from(b)]),
                },
            )
        }
        WriteColumnData::Int32(vals) => {
            let slice = &vals[range];
            if nullable {
                let present: Vec<bool> = slice.iter().map(Option::is_some).collect();
                encode_def_levels_bitwidth1(&present, &mut raw);
            }
            let mut min_v: Option<i32> = None;
            let mut max_v: Option<i32> = None;
            for &opt in slice {
                match opt {
                    Some(v) => {
                        raw.extend_from_slice(&v.to_le_bytes());
                        min_v = Some(min_v.map_or(v, |m| m.min(v)));
                        max_v = Some(max_v.map_or(v, |m| m.max(v)));
                    }
                    None => {
                        if !nullable {
                            return Err(ParquetError::Format(
                                "null value in REQUIRED i32 column".into(),
                            ));
                        }
                        null_count += 1;
                    }
                }
            }
            emit_data_page(
                file,
                leaf,
                n,
                &raw,
                options,
                PageStats {
                    null_count,
                    nan_count: None,
                    min_value: min_v.map(|v| v.to_le_bytes().to_vec()),
                    max_value: max_v.map(|v| v.to_le_bytes().to_vec()),
                },
            )
        }
        WriteColumnData::Int64(vals) => {
            let slice = &vals[range];
            if nullable {
                let present: Vec<bool> = slice.iter().map(Option::is_some).collect();
                encode_def_levels_bitwidth1(&present, &mut raw);
            }
            let mut min_v: Option<i64> = None;
            let mut max_v: Option<i64> = None;
            for &opt in slice {
                match opt {
                    Some(v) => {
                        raw.extend_from_slice(&v.to_le_bytes());
                        min_v = Some(min_v.map_or(v, |m| m.min(v)));
                        max_v = Some(max_v.map_or(v, |m| m.max(v)));
                    }
                    None => {
                        if !nullable {
                            return Err(ParquetError::Format(
                                "null value in REQUIRED i64 column".into(),
                            ));
                        }
                        null_count += 1;
                    }
                }
            }
            emit_data_page(
                file,
                leaf,
                n,
                &raw,
                options,
                PageStats {
                    null_count,
                    nan_count: None,
                    min_value: min_v.map(|v| v.to_le_bytes().to_vec()),
                    max_value: max_v.map(|v| v.to_le_bytes().to_vec()),
                },
            )
        }
        WriteColumnData::Float32(vals) => {
            let slice = &vals[range];
            if nullable {
                let present: Vec<bool> = slice.iter().map(Option::is_some).collect();
                encode_def_levels_bitwidth1(&present, &mut raw);
            }
            let mut min_v: Option<f32> = None;
            let mut max_v: Option<f32> = None;
            let mut nan_count = 0i64;
            let mut saw_non_finite = false;
            for &opt in slice {
                match opt {
                    Some(v) => {
                        raw.extend_from_slice(&v.to_le_bytes());
                        if v.is_finite() {
                            min_v = Some(min_v.map_or(v, |m| m.min(v)));
                            max_v = Some(max_v.map_or(v, |m| m.max(v)));
                        } else {
                            if v.is_nan() {
                                nan_count += 1;
                            }
                            saw_non_finite = true;
                        }
                    }
                    None => {
                        if !nullable {
                            return Err(ParquetError::Format(
                                "null value in REQUIRED f32 column".into(),
                            ));
                        }
                        null_count += 1;
                    }
                }
            }
            let (min_b, max_b) = if saw_non_finite {
                (None, None)
            } else {
                (
                    min_v.map(|v| v.to_le_bytes().to_vec()),
                    max_v.map(|v| v.to_le_bytes().to_vec()),
                )
            };
            emit_data_page(
                file,
                leaf,
                n,
                &raw,
                options,
                PageStats {
                    null_count,
                    nan_count: Some(nan_count),
                    min_value: min_b,
                    max_value: max_b,
                },
            )
        }
        WriteColumnData::Float64(vals) => {
            write_f64_chunk(file, leaf, &vals[range], nullable, options)
        }
        WriteColumnData::Utf8(vals) => {
            let slice = &vals[range];
            if nullable {
                let present: Vec<bool> = slice.iter().map(Option::is_some).collect();
                encode_def_levels_bitwidth1(&present, &mut raw);
            }
            let mut min_v: Option<&str> = None;
            let mut max_v: Option<&str> = None;
            for opt in slice {
                match opt {
                    Some(s) => {
                        let b = s.as_bytes();
                        raw.extend_from_slice(&(b.len() as u32).to_le_bytes());
                        raw.extend_from_slice(b);
                        min_v = Some(min_v.map_or(s.as_str(), |m| m.min(s.as_str())));
                        max_v = Some(max_v.map_or(s.as_str(), |m| m.max(s.as_str())));
                    }
                    None => {
                        if !nullable {
                            return Err(ParquetError::Format(
                                "null value in REQUIRED utf8 column".into(),
                            ));
                        }
                        null_count += 1;
                    }
                }
            }
            emit_data_page(
                file,
                leaf,
                n,
                &raw,
                options,
                PageStats {
                    null_count,
                    nan_count: None,
                    min_value: min_v.map(|s| s.as_bytes().to_vec()),
                    max_value: max_v.map(|s| s.as_bytes().to_vec()),
                },
            )
        }
        WriteColumnData::Binary(vals) => {
            let slice = &vals[range];
            if nullable {
                let present: Vec<bool> = slice.iter().map(Option::is_some).collect();
                encode_def_levels_bitwidth1(&present, &mut raw);
            }
            let mut min_v: Option<&[u8]> = None;
            let mut max_v: Option<&[u8]> = None;
            for opt in slice {
                match opt {
                    Some(b) => {
                        raw.extend_from_slice(&(b.len() as u32).to_le_bytes());
                        raw.extend_from_slice(b);
                        min_v = Some(min_v.map_or(b.as_slice(), |m| m.min(b.as_slice())));
                        max_v = Some(max_v.map_or(b.as_slice(), |m| m.max(b.as_slice())));
                    }
                    None => {
                        if !nullable {
                            return Err(ParquetError::Format(
                                "null value in REQUIRED binary column".into(),
                            ));
                        }
                        null_count += 1;
                    }
                }
            }
            emit_data_page(
                file,
                leaf,
                n,
                &raw,
                options,
                PageStats {
                    null_count,
                    nan_count: None,
                    min_value: min_v.map(|b| b.to_vec()),
                    max_value: max_v.map(|b| b.to_vec()),
                },
            )
        }
        WriteColumnData::BboxStruct(_) => unreachable!("handled by caller"),
    }
}

fn encode_file_metadata(
    columns: &[WriteColumn],
    leaves: &[LeafSpec],
    row_groups: &[WrittenRowGroup],
    num_rows: i64,
    options: &ParquetWriterOptions,
) -> Vec<u8> {
    let mut fmd = CompactWriter::new();
    let mut fl = 0i16;
    fmd.write_i32_field(&mut fl, 1, 2); // version = 2

    // Count total SchemaElements: 1 root + each scalar column (1) + each BboxStruct (1 group + 4 leaves).
    let schema_count = 1
        + columns
            .iter()
            .map(|c| match c.data {
                WriteColumnData::BboxStruct(_) => 5,
                _ => 1,
            })
            .sum::<usize>();

    fmd.write_field_hdr(&mut fl, 2, CompactType::List);
    fmd.write_list_header(CompactType::Struct, schema_count);

    // Root schema element
    let mut sl = 0i16;
    fmd.write_str_field(&mut sl, 4, "schema");
    fmd.write_i32_field(&mut sl, 5, columns.len() as i32);
    fmd.write_stop();

    // Emit schema elements matching `leaves` order.
    let mut leaf_cursor = 0usize;
    for col in columns {
        match &col.data {
            WriteColumnData::BboxStruct(_) => {
                // Group element
                let mut sl = 0i16;
                fmd.write_i32_field(&mut sl, 3, Repetition::Required as i32);
                fmd.write_str_field(&mut sl, 4, &col.name);
                fmd.write_i32_field(&mut sl, 5, 4);
                fmd.write_stop();
                for _ in 0..4 {
                    write_leaf_schema_element(&mut fmd, &leaves[leaf_cursor]);
                    leaf_cursor += 1;
                }
            }
            _ => {
                write_leaf_schema_element(&mut fmd, &leaves[leaf_cursor]);
                leaf_cursor += 1;
            }
        }
    }

    // Field 3: num_rows
    fmd.write_i64_field(&mut fl, 3, num_rows);

    // Field 4: row_groups
    fmd.write_field_hdr(&mut fl, 4, CompactType::List);
    fmd.write_list_header(CompactType::Struct, row_groups.len());
    for rg in row_groups {
        let mut rl = 0i16;
        fmd.write_field_hdr(&mut rl, 1, CompactType::List);
        fmd.write_list_header(CompactType::Struct, rg.chunks.len());
        for ch in &rg.chunks {
            let leaf = &leaves[ch.leaf];
            let mut cc = 0i16;
            fmd.write_i64_field(&mut cc, 2, ch.data_page_offset);
            fmd.write_field_hdr(&mut cc, 3, CompactType::Struct);
            let mut cm = 0i16;
            fmd.write_i32_field(&mut cm, 1, leaf.physical_type as i32);
            // encodings: [PLAIN, RLE]
            fmd.write_field_hdr(&mut cm, 2, CompactType::List);
            fmd.write_list_header(CompactType::I32, 2);
            fmd.write_i32(Encoding::Plain as i32);
            fmd.write_i32(Encoding::Rle as i32);
            // path_in_schema
            fmd.write_field_hdr(&mut cm, 3, CompactType::List);
            fmd.write_list_header(CompactType::Binary, leaf.path.len());
            for seg in &leaf.path {
                fmd.write_binary(seg.as_bytes());
            }
            fmd.write_i32_field(&mut cm, 4, ch.codec as i32);
            fmd.write_i64_field(&mut cm, 5, ch.num_values);
            fmd.write_i64_field(&mut cm, 6, ch.total_uncompressed_size);
            fmd.write_i64_field(&mut cm, 7, ch.total_compressed_size);
            fmd.write_i64_field(&mut cm, 9, ch.data_page_offset);
            // Field 12: statistics
            fmd.write_field_hdr(&mut cm, 12, CompactType::Struct);
            let mut st = 0i16;
            fmd.write_i64_field(&mut st, 3, ch.null_count);
            if let Some(ref max_b) = ch.max_value {
                fmd.write_binary_field(&mut st, 5, max_b);
            }
            if let Some(ref min_b) = ch.min_value {
                fmd.write_binary_field(&mut st, 6, min_b);
            }
            if let Some(nc) = ch.nan_count {
                fmd.write_i64_field(&mut st, 9, nc);
            }
            fmd.write_stop(); // Statistics
            fmd.write_stop(); // ColumnMetaData
            fmd.write_stop(); // ColumnChunk
        }
        fmd.write_i64_field(&mut rl, 2, rg.total_byte_size);
        fmd.write_i64_field(&mut rl, 3, rg.num_rows);
        fmd.write_stop(); // RowGroup
    }

    // Field 5: key_value_metadata
    if !options.key_value_metadata.is_empty() {
        fmd.write_field_hdr(&mut fl, 5, CompactType::List);
        fmd.write_list_header(CompactType::Struct, options.key_value_metadata.len());
        for (k, v) in &options.key_value_metadata {
            let mut kl = 0i16;
            fmd.write_str_field(&mut kl, 1, k);
            fmd.write_str_field(&mut kl, 2, v);
            fmd.write_stop();
        }
    }

    // Field 6: created_by
    fmd.write_str_field(&mut fl, 6, "cogzilla-parquet");

    // Field 7: column_orders (TypeDefinedOrder for every leaf so readers trust v2 min/max stats)
    fmd.write_field_hdr(&mut fl, 7, CompactType::List);
    fmd.write_list_header(CompactType::Struct, leaves.len());
    for _ in leaves {
        let mut co = 0i16;
        fmd.write_field_hdr(&mut co, 1, CompactType::Struct); // TYPE_ORDER
        fmd.write_stop();
        fmd.write_stop();
    }

    fmd.write_stop();
    fmd.buf
}

fn write_leaf_schema_element(fmd: &mut CompactWriter, leaf: &LeafSpec) {
    let mut sl = 0i16;
    fmd.write_i32_field(&mut sl, 1, leaf.physical_type as i32);
    fmd.write_i32_field(&mut sl, 3, leaf.repetition as i32);
    let leaf_name = leaf.path.last().map(String::as_str).unwrap_or("");
    fmd.write_str_field(&mut sl, 4, leaf_name);
    if let Some(ct) = leaf.converted_type {
        fmd.write_i32_field(&mut sl, 6, ct);
    }
    if let Some(LogicalType::String) = leaf.logical_type {
        fmd.write_field_hdr(&mut sl, 10, CompactType::Struct);
        let mut lt = 0i16;
        fmd.write_field_hdr(&mut lt, 1, CompactType::Struct); // STRING
        fmd.write_stop();
        fmd.write_stop();
    }
    fmd.write_stop();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ColumnOrder, FooterParse, decode_column_chunk, extract_rg_bbox_stat, find_bbox_cols,
        parse_footer_from_tail, parse_geo_metadata,
    };

    #[test]
    fn geoparquet_v11_roundtrip_with_stats_and_wkb() {
        let bboxes = vec![[-122.5, 37.7, -122.4, 37.8], [-122.4, 37.7, -122.3, 37.8]];
        let wkbs: Vec<Option<Vec<u8>>> = bboxes
            .iter()
            .map(|&bb| Some(encode_wkb_bbox_polygon(bb)))
            .collect();

        let cols = vec![
            WriteColumn::required(
                "patch_id",
                WriteColumnData::Utf8(vec![Some("p0001".into()), Some("p0002".into())]),
            ),
            WriteColumn::required(
                "epsg",
                WriteColumnData::Int32(vec![Some(32610), Some(32610)]),
            ),
            WriteColumn::optional(
                "score",
                WriteColumnData::Float64(vec![Some(0.95), None]),
            ),
            WriteColumn::optional(
                "valid",
                WriteColumnData::Bool(vec![Some(true), Some(false)]),
            ),
            WriteColumn::required("bbox", WriteColumnData::BboxStruct(bboxes.clone())),
            WriteColumn::required("geometry", WriteColumnData::Binary(wkbs.clone())),
        ];
        let geo = GeoParquetV11Spec {
            primary_column: "geometry".into(),
            geometry_types: vec!["Polygon".into()],
            bbox: Some([-122.5, 37.7, -122.3, 37.8]),
            bbox_column: Some("bbox".into()),
            crs: None,
        };

        let bytes = write_geoparquet(&cols, &geo, ParquetWriterOptions::default()).unwrap();
        let fsize = bytes.len() as u64;
        let FooterParse::Complete(meta) = parse_footer_from_tail(&bytes, fsize).unwrap() else {
            panic!("expected complete Parquet footer");
        };
        assert_eq!(meta.num_rows, 2);
        assert_eq!(meta.row_groups.len(), 1);
        assert_eq!(meta.column_order(0), ColumnOrder::TypeDefinedOrder);

        let geo_meta = parse_geo_metadata(&meta).unwrap().expect("geo metadata");
        assert_eq!(geo_meta.version.as_deref(), Some("1.1.0"));
        assert_eq!(geo_meta.primary_column, "geometry");
        let primary = geo_meta.primary().unwrap();
        assert_eq!(primary.encoding, "WKB");
        assert!(primary.covering_bbox.is_some());

        let bbox_cols = find_bbox_cols(&meta, primary.covering_bbox.as_ref()).unwrap();
        let rg_stat =
            extract_rg_bbox_stat(&meta.row_groups[0], Some(bbox_cols), &meta.leaves).unwrap();
        assert!((rg_stat.xmin - (-122.5)).abs() < 1e-12);
        assert!((rg_stat.xmax - (-122.3)).abs() < 1e-12);

        // Decode patch_id
        let leaf_pid = meta.leaf_by_path(&["patch_id"]).unwrap();
        let cm_pid = meta.row_groups[0].columns[leaf_pid.leaf_index]
            .meta_data
            .as_ref()
            .unwrap();
        let (s, e) = cm_pid.byte_range(fsize).unwrap();
        let dc_pid = decode_column_chunk(leaf_pid, cm_pid, &bytes[s as usize..e as usize]).unwrap();
        assert_eq!(
            dc_pid.into_flat_strings().unwrap(),
            vec![Some("p0001".to_string()), Some("p0002".to_string())]
        );

        // Decode nullable score
        let leaf_sc = meta.leaf_by_path(&["score"]).unwrap();
        let cm_sc = meta.row_groups[0].columns[leaf_sc.leaf_index]
            .meta_data
            .as_ref()
            .unwrap();
        let (s, e) = cm_sc.byte_range(fsize).unwrap();
        let dc_sc = decode_column_chunk(leaf_sc, cm_sc, &bytes[s as usize..e as usize]).unwrap();
        assert_eq!(dc_sc.into_flat_f64().unwrap(), vec![Some(0.95), None]);

        // Decode WKB geometry
        let leaf_geom = meta.leaf_by_path(&["geometry"]).unwrap();
        let cm_geom = meta.row_groups[0].columns[leaf_geom.leaf_index]
            .meta_data
            .as_ref()
            .unwrap();
        let (s, e) = cm_geom.byte_range(fsize).unwrap();
        let dc_geom =
            decode_column_chunk(leaf_geom, cm_geom, &bytes[s as usize..e as usize]).unwrap();
        assert_eq!(dc_geom.take_flat_bytes().unwrap(), wkbs);
    }

    #[test]
    fn zstd_and_uncompressed_and_multi_row_group_roundtrip() {
        let cols = vec![
            WriteColumn::required(
                "id",
                WriteColumnData::Int64(vec![Some(10), Some(20), Some(30), Some(40), Some(50)]),
            ),
            WriteColumn::optional(
                "tag",
                WriteColumnData::Utf8(vec![
                    Some("a".into()),
                    None,
                    Some("c".into()),
                    Some("d".into()),
                    None,
                ]),
            ),
        ];
        for comp in [
            CompressionCodec::Uncompressed,
            CompressionCodec::Snappy,
            CompressionCodec::Zstd,
        ] {
            let opts = ParquetWriterOptions {
                compression: comp,
                row_group_size: 2,
                ..Default::default()
            };
            let bytes = write_parquet(&cols, &opts).unwrap();
            let fsize = bytes.len() as u64;
            let FooterParse::Complete(meta) = parse_footer_from_tail(&bytes, fsize).unwrap()
            else {
                panic!("expected complete footer");
            };
            assert_eq!(meta.num_rows, 5);
            assert_eq!(meta.row_groups.len(), 3);

            let mut decoded_ids = Vec::new();
            let leaf_id = meta.leaf_by_path(&["id"]).unwrap();
            for rg in &meta.row_groups {
                let cm = rg.columns[leaf_id.leaf_index].meta_data.as_ref().unwrap();
                let (s, e) = cm.byte_range(fsize).unwrap();
                let dc = decode_column_chunk(leaf_id, cm, &bytes[s as usize..e as usize]).unwrap();
                decoded_ids.extend(dc.into_flat_i64().unwrap());
            }
            assert_eq!(
                decoded_ids,
                vec![Some(10), Some(20), Some(30), Some(40), Some(50)]
            );
        }
    }

    #[test]
    fn write_parquet_rejects_zero_columns_mismatched_lengths_and_null_in_required() {
        let opts = ParquetWriterOptions::default();

        assert!(matches!(
            write_parquet(&[], &opts),
            Err(ParquetError::Format(_))
        ));

        let mismatched = [
            WriteColumn::required("a", WriteColumnData::Int32(vec![Some(1), Some(2)])),
            WriteColumn::required("b", WriteColumnData::Int32(vec![Some(1)])),
        ];
        assert!(matches!(
            write_parquet(&mismatched, &opts),
            Err(ParquetError::Format(_))
        ));

        let required_null_cases = [
            WriteColumn::required("c", WriteColumnData::Bool(vec![None])),
            WriteColumn::required("c", WriteColumnData::Int32(vec![None])),
            WriteColumn::required("c", WriteColumnData::Int64(vec![None])),
            WriteColumn::required("c", WriteColumnData::Float32(vec![None])),
            WriteColumn::required("c", WriteColumnData::Float64(vec![None])),
            WriteColumn::required("c", WriteColumnData::Utf8(vec![None])),
            WriteColumn::required("c", WriteColumnData::Binary(vec![None])),
        ];
        for col in required_null_cases {
            assert!(
                matches!(write_parquet(&[col], &opts), Err(ParquetError::Format(_))),
                "expected error for null in REQUIRED column"
            );
        }
    }

    #[test]
    fn zero_row_parquet_file_roundtrips_with_schema_and_kv_metadata() {
        let empty_data = WriteColumnData::Int64(vec![]);
        assert!(empty_data.is_empty());
        assert_eq!(empty_data.len(), 0);

        let cols = [
            WriteColumn::required("id", empty_data),
            WriteColumn::optional("name", WriteColumnData::Utf8(vec![])),
            WriteColumn::required("bbox", WriteColumnData::BboxStruct(vec![])),
        ];
        let mut opts = ParquetWriterOptions::default();
        opts.key_value_metadata
            .insert("source".into(), "unit-test".into());

        let bytes = write_parquet(&cols, &opts).unwrap();
        let file = crate::ParquetFile::from_slice(&bytes).unwrap();
        assert_eq!(file.num_rows(), 0);
        assert_eq!(file.num_row_groups(), 0);
        assert_eq!(file.metadata().leaves.len(), 6);
        assert_eq!(
            file.metadata().key_value_metadata.get("source").map(String::as_str),
            Some("unit-test")
        );
    }

    #[test]
    fn bool_bitpacking_float32_and_nonfinite_stats_omission() {
        // 13 optional booleans cross the 8-bit byte boundary.
        let bools: Vec<Option<bool>> = (0..13)
            .map(|i| if i % 4 == 2 { None } else { Some(i % 2 == 0) })
            .collect();
        let f32_finite: Vec<Option<f32>> = (0..13).map(|i| Some(i as f32 - 5.0)).collect();
        let mut f32_nan = f32_finite.clone();
        f32_nan[3] = Some(f32::NAN);
        let mut f64_inf: Vec<Option<f64>> = (0..13).map(|i| Some(i as f64)).collect();
        f64_inf[7] = Some(f64::INFINITY);

        let cols = [
            WriteColumn::optional("flags", WriteColumnData::Bool(bools.clone())),
            WriteColumn::optional("f32_ok", WriteColumnData::Float32(f32_finite)),
            WriteColumn::optional("f32_nan", WriteColumnData::Float32(f32_nan)),
            WriteColumn::optional("f64_inf", WriteColumnData::Float64(f64_inf)),
        ];
        let bytes = write_parquet(&cols, &ParquetWriterOptions::default()).unwrap();
        let file = crate::ParquetFile::from_slice(&bytes).unwrap();
        let proj = file
            .project_row_group(0, &[&["flags"], &["f32_ok"], &["f32_nan"], &["f64_inf"]])
            .unwrap();

        let flags_col = proj.column(&["flags"]).unwrap();
        let r = flags_col.range();
        let dec_flags = flags_col
            .decode(&bytes[r.start as usize..r.end as usize])
            .unwrap();
        assert_eq!(dec_flags.into_flat_bool().unwrap(), bools);
        assert_eq!(
            flags_col.column_meta().statistics.as_ref().unwrap().null_count,
            Some(3)
        );

        let f32_ok_stats = proj
            .column(&["f32_ok"])
            .unwrap()
            .column_meta()
            .statistics
            .as_ref()
            .unwrap();
        assert!(f32_ok_stats.min_value.is_some());
        assert!(f32_ok_stats.max_value.is_some());

        // Non-finite float/double columns must omit min/max statistics.
        for name in ["f32_nan", "f64_inf"] {
            let stats = proj
                .column(&[name])
                .unwrap()
                .column_meta()
                .statistics
                .as_ref()
                .unwrap();
            assert!(stats.min_value.is_none(), "{name} should omit min_value");
            assert!(stats.max_value.is_none(), "{name} should omit max_value");
        }
    }

    #[test]
    fn gzip_and_brotli_compression_codecs_roundtrip() {
        let cols = [
            WriteColumn::required("k", WriteColumnData::Int32(vec![Some(-7), Some(0), Some(42)])),
            WriteColumn::optional(
                "payload",
                WriteColumnData::Binary(vec![Some(b"abc".to_vec()), None, Some(b"xyz".to_vec())]),
            ),
        ];
        for codec in [CompressionCodec::Gzip, CompressionCodec::Brotli] {
            let opts = ParquetWriterOptions {
                compression: codec,
                ..Default::default()
            };
            let bytes = write_parquet(&cols, &opts).unwrap();
            let file = crate::ParquetFile::from_slice(&bytes).unwrap();
            let proj = file.project_row_group(0, &[&["k"], &["payload"]]).unwrap();

            let k_col = proj.column(&["k"]).unwrap();
            assert_eq!(k_col.column_meta().codec, codec);
            let r = k_col.range();
            assert_eq!(
                k_col
                    .decode(&bytes[r.start as usize..r.end as usize])
                    .unwrap()
                    .into_flat_i64()
                    .unwrap(),
                vec![Some(-7), Some(0), Some(42)]
            );

            let p_col = proj.column(&["payload"]).unwrap();
            let r = p_col.range();
            assert_eq!(
                p_col
                    .decode(&bytes[r.start as usize..r.end as usize])
                    .unwrap()
                    .take_flat_bytes()
                    .unwrap(),
                vec![Some(b"abc".to_vec()), None, Some(b"xyz".to_vec())]
            );
        }
    }

    #[test]
    fn geoparquet_spec_json_variants_and_wkb_encoders() {
        // Explicit crs: null, no bbox, no covering
        let spec_null_crs = GeoParquetV11Spec {
            primary_column: "geom".into(),
            geometry_types: vec!["Point".into()],
            bbox: None,
            bbox_column: None,
            crs: Some(Value::Null),
        };
        let parsed: Value = serde_json::from_str(&spec_null_crs.to_json_string()).unwrap();
        assert_eq!(parsed["version"], "1.1.0");
        assert_eq!(parsed["primary_column"], "geom");
        let geom_obj = &parsed["columns"]["geom"];
        assert!(geom_obj.get("crs").is_some_and(Value::is_null));
        assert!(geom_obj.get("bbox").is_none());
        assert!(geom_obj.get("covering").is_none());

        // WKB Point: 1 byte order (1) + 4 byte type (1) + 2 * 8 byte f64 = 21 bytes
        let pt = encode_wkb_point(12.5, -34.25);
        assert_eq!(pt.len(), 21);
        assert_eq!(pt[0], 1);
        assert_eq!(u32::from_le_bytes(pt[1..5].try_into().unwrap()), 1);
        assert_eq!(f64::from_le_bytes(pt[5..13].try_into().unwrap()), 12.5);
        assert_eq!(f64::from_le_bytes(pt[13..21].try_into().unwrap()), -34.25);

        // WKB Polygon auto-closes unclosed ring (3 pts -> 4 pts)
        let unclosed = encode_wkb_polygon(&[vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]]);
        let closed = encode_wkb_polygon(&[vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]]);
        assert_eq!(unclosed, closed);
        assert_eq!(u32::from_le_bytes(unclosed[1..5].try_into().unwrap()), 3);
        assert_eq!(u32::from_le_bytes(unclosed[5..9].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(unclosed[9..13].try_into().unwrap()), 4);

        // WKB MultiPolygon wraps sub-polygons with wkbType = 6
        let mp = encode_wkb_multipolygon(&[
            vec![vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]],
            vec![vec![[2.0, 2.0], [3.0, 2.0], [3.0, 3.0]]],
        ]);
        assert_eq!(mp[0], 1);
        assert_eq!(u32::from_le_bytes(mp[1..5].try_into().unwrap()), 6);
        assert_eq!(u32::from_le_bytes(mp[5..9].try_into().unwrap()), 2);
    }
}
