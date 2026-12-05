#![forbid(unsafe_code)]
#![warn(missing_debug_implementations)]
#![warn(unreachable_pub)]
#![cfg_attr(not(test), warn(clippy::unwrap_used, clippy::expect_used))]
//! Minimal, pure-Rust, IO-free Apache Parquet reader and writer.
//!
//! Avoids pulling heavy `arrow` / `parquet` / `thrift` crate trees while supporting:
//! - Ranged footer open (`PAR1` + 4-byte metadata length) via 1-RTT speculative suffix reads
//! - Row-group column byte-range calculation and statistics-based pruning
//! - `UNCOMPRESSED`, `SNAPPY`, `GZIP`, `BROTLI`, `ZSTD` pages (`DataPage` v1, `DataPageV2`, `DictionaryPage`)
//! - `PLAIN`, `RLE_DICTIONARY` / `PLAIN_DICTIONARY`, `RLE`, and `DELTA_*` encodings
//! - Flat scalar columns, nested `STRUCT`s (`bbox.{xmin,ymin,xmax,ymax}`), and `MAP<K, V>` (`assets`)
//!
//! # Where to Find Common Operations
//!
//! | Operation | Where to find it |
//! |---|---|
//! | Open an in-memory file and project row-group columns | [`ParquetFile::from_slice`], [`ParquetFile::project_row_group`], [`RowGroupProjection`], [`ProjectedColumn`] |
//! | Parse a footer from a speculative suffix or async range fetcher | [`footer_tail_range`], [`SPECULATIVE_FOOTER_BYTES`], [`parse_footer_from_tail`], [`parse_footer_with_fetch`], [`FileMetaData`] |
//! | Plan and decode column chunk byte ranges | [`FileMetaData::column_byte_range`], [`plan_row_group_leaves`], [`decode_column_chunk`], [`decode_row_group_leaves`], [`TypedValues`] |
//! | Inspect GeoParquet metadata and row-group bbox statistics | [`parse_geo_metadata`], [`GeoParquetMeta`], [`find_bbox_cols`], [`extract_rg_bbox_stat`], [`aggregate_rg_bounds`] |
//! | Write minimal Parquet files and fixtures | [`writer::write_parquet`], [`writer::WriteColumn`], [`writer::WriteColumnData`], [`writer::ParquetWriterOptions`] |
//!
//! # Typical ranged read workflow
//!
//! 1. Fetch a suffix tail of the file (see [`footer_tail_range`] and [`SPECULATIVE_FOOTER_BYTES`])
//!    and parse [`FileMetaData`] via [`parse_footer_from_tail`] (or [`parse_footer_with_fetch`]).
//! 2. Resolve the `[start, end)` byte range for a column with [`FileMetaData::column_byte_range`]
//!    (or batch multiple columns with [`plan_row_group_leaves`]).
//! 3. Fetch those bytes and decode with [`decode_column_chunk`] (or [`decode_row_group_leaves`]).
//!
//! # Example
//!
//! ```
//! use cogzilla_parquet::writer::{
//!     ParquetWriterOptions, WriteColumn, WriteColumnData, write_parquet,
//! };
//! use cogzilla_parquet::{ParquetFile, TypedValues};
//!
//! let cols = [WriteColumn::required(
//!     "id",
//!     WriteColumnData::Int64(vec![Some(1), Some(2)]),
//! )];
//! let bytes = write_parquet(&cols, &ParquetWriterOptions::default())?;
//!
//! let file = ParquetFile::from_slice(&bytes)?;
//! assert_eq!(file.metadata().num_rows, 2);
//!
//! let proj = file.project_row_group(0, &[&["id"]])?;
//! let id_col = proj.column(&["id"]).expect("projected id column");
//! let range = id_col.range();
//! let decoded = id_col.decode(&bytes[range.start as usize..range.end as usize])?;
//! assert!(matches!(decoded.values, TypedValues::Int64(ref v) if v == &[1, 2]));
//! # Ok::<(), cogzilla_parquet::ParquetError>(())
//! ```

use std::collections::HashMap;
use std::future::Future;

pub mod compact;
pub mod encoding;
pub mod file;
/// Declarative Parquet file builder for test fixtures.
#[cfg(any(test, feature = "test-util"))]
pub mod fixture;
pub mod geoparquet;
pub mod metadata;
pub mod writer;

pub use cogzilla_raster::ByteRange;
pub use encoding::{DecodedColumn, TypedValues, decode_column_chunk};
pub use file::{ParquetFile, ProjectedColumn, RowGroupProjection};
pub use geoparquet::{
    BboxCols, BboxCovering, GeoColumnMeta, GeoCrs, GeoCrsState, GeoParquetMeta, RowGroupBboxStat,
    SpatialBoundEvidence, aggregate_rg_bounds, aggregate_spatial_bounds, extract_rg_bbox_evidence,
    extract_rg_bbox_evidence_with_meta, extract_rg_bbox_stat, extract_rg_bbox_stat_with_meta,
    find_bbox_cols, is_geoparquet_path, parse_geo_metadata,
};
pub use metadata::{
    ColumnChunkMetaData, ColumnMetaData, ColumnOrder, ColumnStats, CompressionCodec, Encoding,
    FileMetaData, FooterParse, LeafColumn, LogicalType, MAX_FOOTER_METADATA_BYTES,
    MAX_SCHEMA_DEPTH, PARQUET_MAGIC, PhysicalType, Repetition, RowGroupMetaData,
    SPECULATIVE_FOOTER_BYTES, SchemaElement, TimeUnit, parse_file_metadata,
    parse_footer_from_tail,
};

/// High-level cause classification for [`ParquetError`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorKind {
    /// Malformed or invalid caller input.
    InvalidInput,
    /// Requested Parquet column or entry does not exist.
    NotFound,
    /// Coordinate or index falls outside the valid range.
    OutOfBounds,
    /// Access refused by policy or authorization.
    Forbidden,
    /// Parquet encoding, compression codec, or logical type is not supported.
    Unsupported,
    /// Payload or metadata exceeded a configured size limit.
    LimitExceeded,
    /// Remote origin or upstream service failed.
    Upstream,
    /// Request or upstream operation timed out.
    Timeout,
    /// Parquet header, footer, Thrift metadata, or page payload is structurally corrupt or truncated.
    Corrupt,
    /// Underlying I/O failure.
    Io,
    /// Unexpected internal error.
    Internal,
}

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ParquetError {
    #[error("invalid Parquet format: {0}")]
    Format(String),
    #[error("Thrift CompactProtocol decode error: {0}")]
    Thrift(String),
    #[error("Parquet page codec error: {0}")]
    Codec(String),
    #[error("unsupported Parquet feature: {0}")]
    Unsupported(String),
    #[error("unknown Parquet column: {}", path.join("."))]
    UnknownColumn { path: Vec<String> },
}

impl ParquetError {
    /// Classify this error into a high-level [`ErrorKind`] cause.
    pub fn kind(&self) -> ErrorKind {
        match self {
            Self::Format(_) | Self::Thrift(_) | Self::Codec(_) => ErrorKind::Corrupt,
            Self::Unsupported(_) => ErrorKind::Unsupported,
            Self::UnknownColumn { .. } => ErrorKind::NotFound,
        }
    }
}

/// Planned byte range for a single column chunk within a row group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlannedColumnChunk {
    pub leaf_index: usize,
    pub offset: u64,
    pub length: u64,
}

impl PlannedColumnChunk {
    /// Exclusive end byte offset (`offset + length`).
    #[inline]
    pub fn end(&self) -> u64 {
        self.offset.saturating_add(self.length)
    }
}

/// Compute `(offset, length)` for a speculative footer tail read of `file_size`.
#[inline]
pub fn footer_tail_range(file_size: u64, max_tail_bytes: u64) -> (u64, u64) {
    let len = max_tail_bytes.min(file_size);
    (file_size.saturating_sub(len), len)
}

/// Parse a Parquet [`FileMetaData`] from a speculative `tail` slice, calling
/// `fetch_range(offset, length)` when the Thrift footer metadata extends earlier than `tail`.
pub async fn parse_footer_with_fetch<B, E, F, Fut>(
    tail: &[u8],
    file_size: u64,
    fetch_range: F,
    map_parquet_err: impl FnOnce(ParquetError) -> E,
) -> Result<FileMetaData, E>
where
    B: AsRef<[u8]>,
    F: FnOnce(u64, u64) -> Fut,
    Fut: Future<Output = Result<B, E>>,
{
    match parse_footer_from_tail(tail, file_size) {
        Ok(FooterParse::Complete(meta)) => Ok(meta),
        Ok(FooterParse::NeedBytes { offset, length }) => {
            let meta_bytes = fetch_range(offset, length).await?;
            parse_file_metadata(meta_bytes.as_ref()).map_err(map_parquet_err)
        }
        Err(e) => Err(map_parquet_err(e)),
    }
}

/// Plan deduplicated, sorted column-chunk byte ranges for `leaf_indices` in row group `rg_idx`.
///
/// Missing columns (out of range or without `ColumnMetaData`) and zero-length chunks are skipped.
pub fn plan_row_group_leaves(
    meta: &FileMetaData,
    rg_idx: usize,
    file_size: u64,
    leaf_indices: &[usize],
) -> Result<Vec<PlannedColumnChunk>, ParquetError> {
    let rg = meta.row_groups.get(rg_idx).ok_or_else(|| {
        ParquetError::Format(format!(
            "row group index {rg_idx} out of range (len {})",
            meta.row_groups.len()
        ))
    })?;
    let mut sorted = leaf_indices.to_vec();
    sorted.sort_unstable();
    sorted.dedup();

    let mut planned = Vec::with_capacity(sorted.len());
    for li in sorted {
        if let Some(cm) = rg.columns.get(li).and_then(|c| c.meta_data.as_ref()) {
            let (s, e) = cm.byte_range(file_size)?;
            if e > s {
                planned.push(PlannedColumnChunk {
                    leaf_index: li,
                    offset: s,
                    length: e - s,
                });
            }
        }
    }
    Ok(planned)
}

/// Decode a batch of fetched column chunks produced by [`plan_row_group_leaves`].
///
/// `raw_chunks` must align 1-to-1 with `planned`.
pub fn decode_row_group_leaves<B: AsRef<[u8]>>(
    meta: &FileMetaData,
    rg_idx: usize,
    planned: &[PlannedColumnChunk],
    raw_chunks: &[B],
) -> Result<HashMap<usize, DecodedColumn>, ParquetError> {
    if planned.len() != raw_chunks.len() {
        return Err(ParquetError::Format(format!(
            "row group chunk count mismatch: planned {} vs fetched {}",
            planned.len(),
            raw_chunks.len()
        )));
    }
    let rg = meta.row_groups.get(rg_idx).ok_or_else(|| {
        ParquetError::Format(format!(
            "row group index {rg_idx} out of range (len {})",
            meta.row_groups.len()
        ))
    })?;
    if rg.num_rows < 0 {
        return Err(ParquetError::Format(format!(
            "negative Parquet row group num_rows: {}",
            rg.num_rows
        )));
    }
    let mut decoded = HashMap::with_capacity(planned.len());
    for (plan, raw) in planned.iter().zip(raw_chunks.iter()) {
        let leaf = meta.leaves.get(plan.leaf_index).ok_or_else(|| {
            ParquetError::Format(format!("leaf index {} out of range", plan.leaf_index))
        })?;
        let cm = rg
            .columns
            .get(plan.leaf_index)
            .and_then(|c| c.meta_data.as_ref())
            .ok_or_else(|| {
                ParquetError::Format(format!(
                    "missing ColumnMetaData for leaf {}",
                    plan.leaf_index
                ))
            })?;
        if leaf.max_rep_level == 0 && cm.num_values != rg.num_rows {
            return Err(ParquetError::Format(format!(
                "Parquet scalar column '{}' num_values {} does not match row group num_rows {}",
                leaf.path.join("."),
                cm.num_values,
                rg.num_rows
            )));
        }
        let dc = decode_column_chunk(leaf, cm, raw.as_ref())?;
        encoding::validate_scalar_cardinality(leaf, &dc, rg.num_rows)?;
        decoded.insert(plan.leaf_index, dc);
    }
    Ok(decoded)
}

/// Plan and decode `leaf_indices` of row group `rg_idx` directly from an in-memory Parquet buffer.
pub fn decode_row_group_leaves_from_slice(
    meta: &FileMetaData,
    rg_idx: usize,
    file_bytes: &[u8],
    leaf_indices: &[usize],
) -> Result<HashMap<usize, DecodedColumn>, ParquetError> {
    let planned = plan_row_group_leaves(meta, rg_idx, file_bytes.len() as u64, leaf_indices)?;
    let mut slices = Vec::with_capacity(planned.len());
    for p in &planned {
        let s = p.offset as usize;
        let e = p.end() as usize;
        let slice = file_bytes.get(s..e).ok_or_else(|| {
            ParquetError::Format(format!(
                "column chunk range {s}..{e} exceeds buffer length {}",
                file_bytes.len()
            ))
        })?;
        slices.push(slice);
    }
    decode_row_group_leaves(meta, rg_idx, &planned, &slices)
}

#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub fn compress_snappy_for_test(raw: &[u8]) -> Result<Vec<u8>, ParquetError> {
    writer::compress_page(raw, CompressionCodec::Snappy, 3)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compact::{CompactType, CompactWriter};

    fn write_plain_bytes_page(strings: &[&[u8]], codec: CompressionCodec) -> (Vec<u8>, usize, usize) {
        let mut raw = Vec::new();
        for s in strings {
            raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
            raw.extend_from_slice(s);
        }
        writer::encode_data_page_v1(&raw, strings.len(), Encoding::Plain, codec).unwrap()
    }

    #[test]
    fn parses_footer_and_decodes_snappy_zstd_dict_and_nullable_columns() {
        // Construct a valid minimal Parquet file with:
        // col0: "path" (REQUIRED BYTE_ARRAY, SNAPPY, PLAIN)
        // col1: "offset" (OPTIONAL INT64, ZSTD, RLE_DICTIONARY)
        let mut file = Vec::from(*PARQUET_MAGIC);

        let path_off = file.len() as i64;
        let (path_page, p_uncomp, p_comp) = write_plain_bytes_page(
            &[b"https://cdn/granule.nc", b"https://cdn/granule.nc"],
            CompressionCodec::Snappy,
        );
        file.extend_from_slice(&path_page);

        // col1 dictionary page: [100i64, 500i64]
        let dict_off = file.len() as i64;
        let mut dict_raw = Vec::new();
        dict_raw.extend_from_slice(&100i64.to_le_bytes());
        dict_raw.extend_from_slice(&500i64.to_le_bytes());
        let dict_comp = cogzilla_codec::compress_zstd(&dict_raw, 3).unwrap();
        let mut d_hdr = CompactWriter::new();
        let mut l = 0;
        d_hdr.write_i32_field(&mut l, 1, 2); // DICTIONARY_PAGE
        d_hdr.write_i32_field(&mut l, 2, dict_raw.len() as i32);
        d_hdr.write_i32_field(&mut l, 3, dict_comp.len() as i32);
        d_hdr.write_field_hdr(&mut l, 7, CompactType::Struct);
        let mut dl = 0;
        d_hdr.write_i32_field(&mut dl, 1, 2);
        d_hdr.write_i32_field(&mut dl, 2, Encoding::Plain as i32);
        d_hdr.write_stop();
        d_hdr.write_stop();
        file.extend_from_slice(&d_hdr.buf);
        file.extend_from_slice(&dict_comp);

        // col1 data page: row 0 present (def=1, dict[0]=100), row 1 null (def=0)
        let data_off = file.len() as i64;
        let mut dp_raw = Vec::new();
        // def_levels (bit_width=1, 2 values [1, 0] -> bit-packed 1 group = 8 values = byte 0x01; len=3: varint(3), 0x01)
        let def_rle = [0x03u8, 0x01u8];
        dp_raw.extend_from_slice(&(def_rle.len() as u32).to_le_bytes());
        dp_raw.extend_from_slice(&def_rle);
        // RLE_DICTIONARY: bit_width = 1, 1 value (index 0) -> RLE repeat (count 1 -> hdr=2, byte 0x00)
        dp_raw.push(1);
        dp_raw.extend_from_slice(&[0x02, 0x00]);
        let dp_comp = cogzilla_codec::compress_zstd(&dp_raw, 3).unwrap();

        let mut dp_hdr = CompactWriter::new();
        let mut l = 0;
        dp_hdr.write_i32_field(&mut l, 1, 0); // DATA_PAGE
        dp_hdr.write_i32_field(&mut l, 2, dp_raw.len() as i32);
        dp_hdr.write_i32_field(&mut l, 3, dp_comp.len() as i32);
        dp_hdr.write_field_hdr(&mut l, 5, CompactType::Struct);
        let mut dh = 0;
        dp_hdr.write_i32_field(&mut dh, 1, 2);
        dp_hdr.write_i32_field(&mut dh, 2, Encoding::RleDictionary as i32);
        dp_hdr.write_i32_field(&mut dh, 3, Encoding::Rle as i32);
        dp_hdr.write_i32_field(&mut dh, 4, Encoding::Rle as i32);
        dp_hdr.write_stop();
        dp_hdr.write_stop();
        file.extend_from_slice(&dp_hdr.buf);
        file.extend_from_slice(&dp_comp);
        let col1_total_comp = file.len() as i64 - dict_off;

        // Build FileMetaData
        let mut fmd = CompactWriter::new();
        let mut fl = 0;
        fmd.write_i32_field(&mut fl, 1, 2); // version
        // schema list
        fmd.write_field_hdr(&mut fl, 2, CompactType::List);
        fmd.write_list_header(CompactType::Struct, 3);
        // root
        let mut sl = 0;
        fmd.write_str_field(&mut sl, 4, "schema");
        fmd.write_i32_field(&mut sl, 5, 2);
        fmd.write_stop();
        // path
        let mut sl = 0;
        fmd.write_i32_field(&mut sl, 1, PhysicalType::ByteArray as i32);
        fmd.write_i32_field(&mut sl, 3, Repetition::Required as i32);
        fmd.write_str_field(&mut sl, 4, "path");
        fmd.write_stop();
        // offset
        let mut sl = 0;
        fmd.write_i32_field(&mut sl, 1, PhysicalType::Int64 as i32);
        fmd.write_i32_field(&mut sl, 3, Repetition::Optional as i32);
        fmd.write_str_field(&mut sl, 4, "offset");
        fmd.write_stop();

        fmd.write_i64_field(&mut fl, 3, 2); // num_rows

        // row_groups
        fmd.write_field_hdr(&mut fl, 4, CompactType::List);
        fmd.write_list_header(CompactType::Struct, 1);
        let mut rl = 0;
        fmd.write_field_hdr(&mut rl, 1, CompactType::List);
        fmd.write_list_header(CompactType::Struct, 2);
        // cc0
        let mut cc = 0;
        fmd.write_i64_field(&mut cc, 2, path_off);
        fmd.write_field_hdr(&mut cc, 3, CompactType::Struct);
        let mut cm = 0;
        fmd.write_i32_field(&mut cm, 1, PhysicalType::ByteArray as i32);
        fmd.write_field_hdr(&mut cm, 2, CompactType::List);
        fmd.write_list_header(CompactType::I32, 1);
        fmd.write_i32(Encoding::Plain as i32);
        fmd.write_field_hdr(&mut cm, 3, CompactType::List);
        fmd.write_list_header(CompactType::Binary, 1);
        fmd.write_binary(b"path");
        fmd.write_i32_field(&mut cm, 4, CompressionCodec::Snappy as i32);
        fmd.write_i64_field(&mut cm, 5, 2);
        fmd.write_i64_field(&mut cm, 6, p_uncomp as i64);
        fmd.write_i64_field(&mut cm, 7, p_comp as i64);
        fmd.write_i64_field(&mut cm, 9, path_off);
        fmd.write_stop();
        fmd.write_stop();

        // cc1
        let mut cc = 0;
        fmd.write_i64_field(&mut cc, 2, dict_off);
        fmd.write_field_hdr(&mut cc, 3, CompactType::Struct);
        let mut cm = 0;
        fmd.write_i32_field(&mut cm, 1, PhysicalType::Int64 as i32);
        fmd.write_field_hdr(&mut cm, 2, CompactType::List);
        fmd.write_list_header(CompactType::I32, 1);
        fmd.write_i32(Encoding::RleDictionary as i32);
        fmd.write_field_hdr(&mut cm, 3, CompactType::List);
        fmd.write_list_header(CompactType::Binary, 1);
        fmd.write_binary(b"offset");
        fmd.write_i32_field(&mut cm, 4, CompressionCodec::Zstd as i32);
        fmd.write_i64_field(&mut cm, 5, 2);
        fmd.write_i64_field(&mut cm, 6, (dict_raw.len() + dp_raw.len()) as i64);
        fmd.write_i64_field(&mut cm, 7, col1_total_comp);
        fmd.write_i64_field(&mut cm, 9, data_off);
        fmd.write_i64_field(&mut cm, 11, dict_off);
        fmd.write_stop();
        fmd.write_stop();

        fmd.write_i64_field(&mut rl, 2, 64);
        fmd.write_i64_field(&mut rl, 3, 2);
        fmd.write_stop();

        // kv metadata
        fmd.write_field_hdr(&mut fl, 5, CompactType::List);
        fmd.write_list_header(CompactType::Struct, 1);
        let mut kl = 0;
        fmd.write_str_field(&mut kl, 1, "geo");
        fmd.write_str_field(&mut kl, 2, r#"{"primary_column":"geometry"}"#);
        fmd.write_stop();
        fmd.write_stop();

        let meta_bytes = fmd.buf;
        file.extend_from_slice(&meta_bytes);
        file.extend_from_slice(&(meta_bytes.len() as u32).to_le_bytes());
        file.extend_from_slice(PARQUET_MAGIC);

        let fsize = file.len() as u64;
        let FooterParse::Complete(parsed) = parse_footer_from_tail(&file, fsize).unwrap() else {
            panic!("expected complete footer");
        };
        assert_eq!(parsed.num_rows, 2);
        assert_eq!(parsed.key_value_metadata.get("geo").unwrap(), r#"{"primary_column":"geometry"}"#);

        let rg = &parsed.row_groups[0];
        let cm0 = rg.columns[0].meta_data.as_ref().unwrap();
        let (s0, e0) = cm0.byte_range(fsize).unwrap();
        let dc0 = decode_column_chunk(parsed.leaf_by_path(&["path"]).unwrap(), cm0, &file[s0 as usize..e0 as usize]).unwrap();
        assert_eq!(
            dc0.into_flat_strings().unwrap(),
            vec![
                Some("https://cdn/granule.nc".to_string()),
                Some("https://cdn/granule.nc".to_string()),
            ]
        );

        let cm1 = rg.columns[1].meta_data.as_ref().unwrap();
        let (s1, e1) = cm1.byte_range(fsize).unwrap();
        let dc1 = decode_column_chunk(parsed.leaf_by_path(&["offset"]).unwrap(), cm1, &file[s1 as usize..e1 as usize]).unwrap();
        assert_eq!(dc1.into_flat_i64().unwrap(), vec![Some(100), None]);
    }

    #[test]
    fn parses_logical_types_column_orders_and_typed_stats_safety() {
        let mut fmd = CompactWriter::new();
        let mut fl = 0i16;
        fmd.write_i32_field(&mut fl, 1, 2); // version
        // schema: root + 5 leaves: ts_ns (TIMESTAMP NANOS), dt (DATE), label (STRING), cloud (DOUBLE), flag (BOOLEAN)
        fmd.write_field_hdr(&mut fl, 2, CompactType::List);
        fmd.write_list_header(CompactType::Struct, 6);
        // root
        let mut sl = 0;
        fmd.write_str_field(&mut sl, 4, "schema");
        fmd.write_i32_field(&mut sl, 5, 5);
        fmd.write_stop();

        // 0: ts_ns (INT64, TIMESTAMP(isAdjustedToUTC=true, NANOS))
        let mut sl = 0;
        fmd.write_i32_field(&mut sl, 1, PhysicalType::Int64 as i32);
        fmd.write_i32_field(&mut sl, 3, Repetition::Optional as i32);
        fmd.write_str_field(&mut sl, 4, "ts_ns");
        fmd.write_field_hdr(&mut sl, 10, CompactType::Struct);
        let mut lt = 0;
        fmd.write_field_hdr(&mut lt, 8, CompactType::Struct); // TIMESTAMP
        let mut ts = 0;
        fmd.write_field_hdr(&mut ts, 1, CompactType::BoolTrue);
        fmd.write_field_hdr(&mut ts, 2, CompactType::Struct);
        let mut unit = 0;
        fmd.write_field_hdr(&mut unit, 3, CompactType::Struct); // NANOS
        fmd.write_stop(); // NanoSeconds {}
        fmd.write_stop(); // TimeUnit
        fmd.write_stop(); // TimestampType
        fmd.write_stop(); // LogicalType
        fmd.write_stop(); // SchemaElement

        // 1: dt (INT32, DATE)
        let mut sl = 0;
        fmd.write_i32_field(&mut sl, 1, PhysicalType::Int32 as i32);
        fmd.write_i32_field(&mut sl, 3, Repetition::Optional as i32);
        fmd.write_str_field(&mut sl, 4, "dt");
        fmd.write_field_hdr(&mut sl, 10, CompactType::Struct);
        let mut lt = 0;
        fmd.write_field_hdr(&mut lt, 6, CompactType::Struct); // DATE
        fmd.write_stop();
        fmd.write_stop();
        fmd.write_stop();

        // 2: label (BYTE_ARRAY, STRING)
        let mut sl = 0;
        fmd.write_i32_field(&mut sl, 1, PhysicalType::ByteArray as i32);
        fmd.write_i32_field(&mut sl, 3, Repetition::Optional as i32);
        fmd.write_str_field(&mut sl, 4, "label");
        fmd.write_field_hdr(&mut sl, 10, CompactType::Struct);
        let mut lt = 0;
        fmd.write_field_hdr(&mut lt, 1, CompactType::Struct); // STRING
        fmd.write_stop();
        fmd.write_stop();
        fmd.write_stop();

        // 3: cloud (DOUBLE)
        let mut sl = 0;
        fmd.write_i32_field(&mut sl, 1, PhysicalType::Double as i32);
        fmd.write_i32_field(&mut sl, 3, Repetition::Optional as i32);
        fmd.write_str_field(&mut sl, 4, "cloud");
        fmd.write_stop();

        // 4: flag (BOOLEAN)
        let mut sl = 0;
        fmd.write_i32_field(&mut sl, 1, PhysicalType::Boolean as i32);
        fmd.write_i32_field(&mut sl, 3, Repetition::Required as i32);
        fmd.write_str_field(&mut sl, 4, "flag");
        fmd.write_stop();

        fmd.write_i64_field(&mut fl, 3, 2); // num_rows

        // column_orders (field 7): [TypeDefinedOrder, TypeDefinedOrder, TypeDefinedOrder, TypeDefinedOrder, Undefined]
        fmd.write_field_hdr(&mut fl, 7, CompactType::List);
        fmd.write_list_header(CompactType::Struct, 5);
        for i in 0..5 {
            if i < 4 {
                let mut col_ord = 0;
                fmd.write_field_hdr(&mut col_ord, 1, CompactType::Struct); // TypeDefinedOrder
                fmd.write_stop();
                fmd.write_stop();
            } else {
                // Empty ColumnOrder struct -> Undefined
                fmd.write_stop();
            }
        }
        fmd.write_stop();

        let meta = parse_file_metadata(&fmd.buf).unwrap();
        assert_eq!(meta.leaves.len(), 5);
        assert_eq!(
            meta.leaves[0].logical_type,
            Some(LogicalType::Timestamp {
                is_adjusted_to_utc: true,
                unit: TimeUnit::Nanos,
            })
        );
        assert_eq!(meta.leaves[0].timestamp_unit(), Some((TimeUnit::Nanos, true)));
        assert_eq!(meta.leaves[1].logical_type, Some(LogicalType::Date));
        assert!(meta.leaves[1].is_date());
        assert_eq!(meta.leaves[2].logical_type, Some(LogicalType::String));
        assert!(meta.leaves[2].is_string());
        assert_eq!(meta.column_order(0), ColumnOrder::TypeDefinedOrder);
        assert_eq!(meta.column_order(2), ColumnOrder::TypeDefinedOrder);
        assert_eq!(meta.column_order(4), ColumnOrder::Undefined);

        // Negative pre-1970 INT64 bounds decode cleanly with signed i64::from_le_bytes
        let st_ts = ColumnStats {
            min_value: Some((-86_400_000_000_000i64).to_le_bytes().to_vec()),
            max_value: Some(1_000_000_000i64.to_le_bytes().to_vec()),
            null_count: Some(0),
            nan_count: None,
            is_legacy_min_max: false,
        };
        assert_eq!(
            st_ts.min_max_i64(&meta.leaves[0], meta.column_order(0)),
            Some((-86_400_000_000_000, 1_000_000_000))
        );

        // Legacy min/max (fields 1/2) must conservatively return None
        let st_legacy = ColumnStats {
            is_legacy_min_max: true,
            ..st_ts.clone()
        };
        assert_eq!(
            st_legacy.min_max_i64(&meta.leaves[0], meta.column_order(0)),
            None
        );

        // BYTE_ARRAY string stats require TypeDefinedOrder and valid UTF-8
        let st_str = ColumnStats {
            min_value: Some(b"sentinel-2a".to_vec()),
            max_value: Some(b"sentinel-2b".to_vec()),
            null_count: Some(0),
            nan_count: None,
            is_legacy_min_max: false,
        };
        assert_eq!(
            st_str.min_max_str(&meta.leaves[2], ColumnOrder::TypeDefinedOrder),
            Some(("sentinel-2a", "sentinel-2b"))
        );
        assert_eq!(
            st_str.min_max_str(&meta.leaves[2], ColumnOrder::Undefined),
            None
        );

        // NaN float/double bounds must return None
        let st_nan = ColumnStats {
            min_value: Some(f64::NAN.to_le_bytes().to_vec()),
            max_value: Some(15.0f64.to_le_bytes().to_vec()),
            null_count: Some(0),
            nan_count: Some(1),
            is_legacy_min_max: false,
        };
        assert_eq!(
            st_nan.min_max_f64(&meta.leaves[3], meta.column_order(3)),
            None
        );

        // ColumnOrder::Undefined rejects bool stats
        let st_bool = ColumnStats {
            min_value: Some(vec![0]),
            max_value: Some(vec![1]),
            null_count: Some(0),
            nan_count: None,
            is_legacy_min_max: false,
        };
        assert_eq!(
            st_bool.min_max_bool(&meta.leaves[4], meta.column_order(4)),
            None
        );
        assert_eq!(
            st_bool.min_max_bool(&meta.leaves[4], ColumnOrder::TypeDefinedOrder),
            Some((false, true))
        );
    }

    #[test]
    fn file_metadata_column_meta_by_name_and_column_byte_range() {
        use crate::writer::{ParquetWriterOptions, WriteColumn, WriteColumnData, write_parquet};

        let cols = [
            WriteColumn::required("id", WriteColumnData::Int64(vec![Some(10), Some(20), Some(30)])),
            WriteColumn::optional(
                "name",
                WriteColumnData::Utf8(vec![Some("alpha".into()), None, Some("gamma".into())]),
            ),
        ];
        let bytes = write_parquet(&cols, &ParquetWriterOptions::default()).unwrap();
        let FooterParse::Complete(meta) =
            parse_footer_from_tail(&bytes, bytes.len() as u64).unwrap()
        else {
            panic!("expected complete footer");
        };

        // Flat column lookup and decode via column_byte_range
        let cm_id = meta.column_meta_by_name(0, "id").unwrap();
        let (start, end) = meta.column_byte_range(0, "id").unwrap();
        assert!(end > start && end <= bytes.len() as u64);
        let leaf_id = meta.leaf_by_path(&["id"]).unwrap();
        let dec = decode_column_chunk(leaf_id, cm_id, &bytes[start as usize..end as usize]).unwrap();
        assert!(matches!(dec.values, TypedValues::Int64(ref v) if v == &[10, 20, 30]));

        // Second column lookup
        let (s2, e2) = meta.column_byte_range(0, "name").unwrap();
        assert!(e2 > s2 && s2 >= end);

        // Missing column / out-of-range row group return None
        assert!(meta.column_meta_by_name(0, "missing").is_none());
        assert!(meta.column_byte_range(0, "missing").is_none());
        assert!(meta.column_meta_by_name(1, "id").is_none());
        assert!(meta.column_byte_range(1, "id").is_none());

        // Dotted nested path fallback (e.g. "bbox.xmin")
        let mut nested_meta = meta.clone();
        nested_meta.leaves[0].path = vec!["bbox".into(), "xmin".into()];
        assert!(nested_meta.column_meta_by_name(0, "bbox.xmin").is_some());
        assert_eq!(nested_meta.column_byte_range(0, "bbox.xmin"), Some((start, end)));
        assert!(nested_meta.column_byte_range(0, "bbox.missing").is_none());
    }

    #[test]
    fn parquet_error_kind_classifies_every_variant() {
        let cases: &[(ParquetError, ErrorKind)] = &[
            (
                ParquetError::Format("bad PAR1 magic".into()),
                ErrorKind::Corrupt,
            ),
            (
                ParquetError::Thrift("truncated varint".into()),
                ErrorKind::Corrupt,
            ),
            (
                ParquetError::Codec("snappy decode failed".into()),
                ErrorKind::Corrupt,
            ),
            (
                ParquetError::Unsupported("LZ4_RAW".into()),
                ErrorKind::Unsupported,
            ),
            (
                ParquetError::UnknownColumn {
                    path: vec!["bbox".into(), "missing".into()],
                },
                ErrorKind::NotFound,
            ),
        ];

        for (err, expected) in cases {
            assert_eq!(err.kind(), *expected, "unexpected kind for {err:?}");
        }
    }
}
