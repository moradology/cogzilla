//! High-level opened Parquet file and column-path row-group projection API.

use std::future::Future;

use cogzilla_raster::ByteRange;

use crate::encoding::{DecodedColumn, decode_column_chunk};
use crate::metadata::{
    ColumnMetaData, FileMetaData, FooterParse, LeafColumn, PARQUET_MAGIC, parse_file_metadata,
    parse_footer_from_tail,
};
use crate::ParquetError;

/// An opened Parquet file binding parsed [`FileMetaData`] to the authoritative file length.
#[derive(Debug, Clone)]
pub struct ParquetFile {
    meta: FileMetaData,
    file_len: u64,
}

impl ParquetFile {
    /// Open a Parquet file from a complete in-memory byte slice.
    ///
    /// Binds `bytes.len() as u64` as the authoritative file length for all subsequent range
    /// projections and validates both leading and trailing `PAR1` magic markers.
    pub fn from_slice(bytes: &[u8]) -> Result<Self, ParquetError> {
        let file_len = bytes.len() as u64;
        if file_len < 12 {
            return Err(ParquetError::Format(format!(
                "Parquet file too small ({file_len} bytes)"
            )));
        }
        if bytes.get(..4) != Some(PARQUET_MAGIC.as_slice()) {
            return Err(ParquetError::Format(
                "missing leading PAR1 magic bytes".into(),
            ));
        }
        match parse_footer_from_tail(bytes, file_len)? {
            FooterParse::Complete(meta) => Ok(Self { meta, file_len }),
            FooterParse::NeedBytes { .. } => Err(ParquetError::Format(
                "incomplete Parquet footer in full-file slice".into(),
            )),
        }
    }

    /// Construct a [`ParquetFile`] from pre-parsed [`FileMetaData`] and its authoritative
    /// `file_len` in bytes.
    pub fn from_metadata(meta: FileMetaData, file_len: u64) -> Result<Self, ParquetError> {
        if file_len < 12 {
            return Err(ParquetError::Format(format!(
                "Parquet file too small ({file_len} bytes)"
            )));
        }
        Ok(Self { meta, file_len })
    }

    /// Open a [`ParquetFile`] from a speculative `tail` suffix and authoritative `file_len`,
    /// calling `fetch_range(range)` with a checked [`ByteRange`] when the Thrift footer metadata
    /// extends earlier than `tail`.
    pub async fn open_with_fetch<B, E, F, Fut>(
        tail: &[u8],
        file_len: u64,
        fetch_range: F,
        map_parquet_err: impl FnOnce(ParquetError) -> E,
    ) -> Result<Self, E>
    where
        B: AsRef<[u8]>,
        F: FnOnce(ByteRange) -> Fut,
        Fut: Future<Output = Result<B, E>>,
    {
        match parse_footer_from_tail(tail, file_len) {
            Ok(FooterParse::Complete(meta)) => {
                Self::from_metadata(meta, file_len).map_err(map_parquet_err)
            }
            Ok(FooterParse::NeedBytes { offset, length }) => {
                let range = match ByteRange::from_offset_len(offset, length)
                    .filter(|r| r.end <= file_len)
                {
                    Some(range) => range,
                    None => {
                        return Err(map_parquet_err(ParquetError::Format(format!(
                            "Parquet footer range {offset}..+{length} exceeds file length {file_len}"
                        ))));
                    }
                };
                let meta_bytes = fetch_range(range).await?;
                parse_file_metadata(meta_bytes.as_ref())
                    .and_then(|meta| Self::from_metadata(meta, file_len))
                    .map_err(map_parquet_err)
            }
            Err(e) => Err(map_parquet_err(e)),
        }
    }

    /// Borrow the parsed [`FileMetaData`].
    #[inline]
    pub fn metadata(&self) -> &FileMetaData {
        &self.meta
    }

    /// Consume this handle and return its parsed [`FileMetaData`].
    #[inline]
    pub fn into_metadata(self) -> FileMetaData {
        self.meta
    }

    /// Authoritative byte length of the opened Parquet file.
    #[inline]
    pub const fn file_len(&self) -> u64 {
        self.file_len
    }

    /// Total number of rows reported in the file footer.
    #[inline]
    pub const fn num_rows(&self) -> i64 {
        self.meta.num_rows
    }

    /// Number of row groups in the file.
    #[inline]
    pub fn num_row_groups(&self) -> usize {
        self.meta.row_groups.len()
    }

    /// Project a row group by schema column paths, preserving the caller's requested column order.
    ///
    /// Returns [`ParquetError::UnknownColumn`] if any requested path does not match a leaf column
    /// in the schema, or [`ParquetError::Format`] if `row_group` is out of range or a column
    /// chunk's byte range is invalid or exceeds the authoritative file length.
    pub fn project_row_group(
        &self,
        row_group: usize,
        paths: &[&[&str]],
    ) -> Result<RowGroupProjection, ParquetError> {
        let rg = self.meta.row_groups.get(row_group).ok_or_else(|| {
            ParquetError::Format(format!(
                "row group index {row_group} out of range (len {})",
                self.meta.row_groups.len()
            ))
        })?;
        if rg.num_rows < 0 {
            return Err(ParquetError::Format(format!(
                "negative Parquet row group num_rows: {}",
                rg.num_rows
            )));
        }

        let mut columns = Vec::with_capacity(paths.len());
        for &req_path in paths {
            let leaf = self.meta.leaf_by_path(req_path).ok_or_else(|| {
                ParquetError::UnknownColumn {
                    path: req_path.iter().map(|s| (*s).to_string()).collect(),
                }
            })?;
            let col_meta = rg
                .columns
                .get(leaf.leaf_index)
                .and_then(|c| c.meta_data.as_ref())
                .ok_or_else(|| {
                    ParquetError::Format(format!(
                        "missing ColumnMetaData for column '{}' (leaf {})",
                        leaf.path.join("."),
                        leaf.leaf_index
                    ))
                })?;
            if leaf.max_rep_level == 0 && col_meta.num_values > rg.num_rows {
                return Err(ParquetError::Format(format!(
                    "Parquet column '{}' num_values {} exceeds row group num_rows {}",
                    leaf.path.join("."),
                    col_meta.num_values,
                    rg.num_rows
                )));
            }
            let range = col_meta.checked_byte_range(self.file_len)?;
            columns.push(ProjectedColumn {
                leaf: leaf.clone(),
                column_meta: col_meta.clone(),
                range,
                row_group_num_rows: rg.num_rows,
            });
        }

        Ok(RowGroupProjection {
            row_group,
            num_rows: rg.num_rows,
            columns,
        })
    }
}

/// Checked column-chunk byte range and decoding plan for a single row group.
#[derive(Debug, Clone)]
pub struct RowGroupProjection {
    row_group: usize,
    num_rows: i64,
    columns: Vec<ProjectedColumn>,
}

impl RowGroupProjection {
    /// Zero-based row group index.
    #[inline]
    pub const fn row_group(&self) -> usize {
        self.row_group
    }

    /// Number of rows in this row group.
    #[inline]
    pub const fn num_rows(&self) -> i64 {
        self.num_rows
    }

    /// Projected columns in the exact order requested by the caller.
    #[inline]
    pub fn columns(&self) -> &[ProjectedColumn] {
        &self.columns
    }

    /// Look up a projected column by its exact schema path.
    pub fn column(&self, path: &[&str]) -> Option<&ProjectedColumn> {
        self.columns.iter().find(|col| {
            col.leaf.path.len() == path.len()
                && col.leaf.path.iter().zip(path).all(|(a, b)| a == b)
        })
    }
}

/// A single projected leaf column binding its schema path, checked [`ByteRange`], and decoding
/// metadata together.
#[derive(Debug, Clone)]
pub struct ProjectedColumn {
    leaf: LeafColumn,
    column_meta: ColumnMetaData,
    range: ByteRange,
    row_group_num_rows: i64,
}

impl ProjectedColumn {
    /// Full schema path of this leaf column (e.g. `&["elevation"]` or
    /// `&["values", "list", "element"]`).
    #[inline]
    pub fn path(&self) -> &[String] {
        &self.leaf.path
    }

    /// Schema leaf descriptor including physical type, logical type, and max definition/repetition
    /// levels.
    #[inline]
    pub fn leaf(&self) -> &LeafColumn {
        &self.leaf
    }

    /// Row-group [`ColumnMetaData`] for this column chunk.
    #[inline]
    pub fn column_meta(&self) -> &ColumnMetaData {
        &self.column_meta
    }

    /// Leaf index in the file schema.
    #[inline]
    pub const fn leaf_index(&self) -> usize {
        self.leaf.leaf_index
    }

    /// Checked half-open [`ByteRange`] covering all pages (dictionary + data) of this column chunk.
    #[inline]
    pub const fn range(&self) -> ByteRange {
        self.range
    }

    /// Schema maximum definition level for this leaf.
    #[inline]
    pub const fn max_def_level(&self) -> u16 {
        self.leaf.max_def_level
    }

    /// Schema maximum repetition level for this leaf.
    #[inline]
    pub const fn max_rep_level(&self) -> u16 {
        self.leaf.max_rep_level
    }

    /// Returns `true` when this leaf has any repeated ancestor or leaf (`max_rep_level > 0`).
    #[inline]
    pub const fn is_repeated(&self) -> bool {
        self.leaf.max_rep_level > 0
    }

    /// Decode the fetched byte slice for this column chunk into a [`DecodedColumn`].
    pub fn decode(&self, chunk_bytes: &[u8]) -> Result<DecodedColumn, ParquetError> {
        let decoded = decode_column_chunk(&self.leaf, &self.column_meta, chunk_bytes)?;
        if self.leaf.max_rep_level == 0
            && decoded.def_levels.len() as i64 != self.row_group_num_rows
        {
            return Err(ParquetError::Format(format!(
                "Parquet scalar column '{}' decoded {} slots, expected {} rows",
                self.leaf.path.join("."),
                decoded.def_levels.len(),
                self.row_group_num_rows
            )));
        }
        Ok(decoded)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::writer::{ParquetWriterOptions, WriteColumn, WriteColumnData, write_parquet};
    use std::pin::Pin;
    use std::task::{Context, Poll, Waker};

    fn block_on_ready<F: Future>(fut: F) -> F::Output {
        let mut cx = Context::from_waker(Waker::noop());
        let mut fut = Box::pin(fut);
        match Pin::as_mut(&mut fut).poll(&mut cx) {
            Poll::Ready(out) => out,
            Poll::Pending => panic!("expected synchronous ready future"),
        }
    }

    fn sample_parquet_bytes() -> Vec<u8> {
        let cols = [
            WriteColumn::required("id", WriteColumnData::Int64(vec![Some(10), Some(20)])),
            WriteColumn::optional(
                "label",
                WriteColumnData::Utf8(vec![Some("alpha".into()), None]),
            ),
            WriteColumn::required(
                "bbox",
                WriteColumnData::BboxStruct(vec![
                    [-10.0, 20.0, -9.0, 21.0],
                    [1.0, 2.0, 3.0, 4.0],
                ]),
            ),
        ];
        write_parquet(&cols, &ParquetWriterOptions::default()).unwrap()
    }

    #[test]
    fn from_slice_validates_size_and_magic_and_exposes_accessors() {
        assert!(matches!(
            ParquetFile::from_slice(&[0u8; 11]),
            Err(ParquetError::Format(_))
        ));

        let mut bad_leading = sample_parquet_bytes();
        bad_leading[0..4].copy_from_slice(b"NOPE");
        assert!(matches!(
            ParquetFile::from_slice(&bad_leading),
            Err(ParquetError::Format(_))
        ));

        let mut bad_trailing = sample_parquet_bytes();
        let len = bad_trailing.len();
        bad_trailing[len - 4..].copy_from_slice(b"NOPE");
        assert!(matches!(
            ParquetFile::from_slice(&bad_trailing),
            Err(ParquetError::Format(_))
        ));

        let bytes = sample_parquet_bytes();
        let file = ParquetFile::from_slice(&bytes).unwrap();
        assert_eq!(file.file_len(), bytes.len() as u64);
        assert_eq!(file.num_rows(), 2);
        assert_eq!(file.num_row_groups(), 1);
        assert_eq!(file.metadata().num_rows, 2);
        let meta = file.into_metadata();
        assert_eq!(meta.num_rows, 2);
    }

    #[test]
    fn from_metadata_rejects_file_len_under_12() {
        let bytes = sample_parquet_bytes();
        let meta = ParquetFile::from_slice(&bytes).unwrap().into_metadata();

        assert!(matches!(
            ParquetFile::from_metadata(meta.clone(), 11),
            Err(ParquetError::Format(_))
        ));
        let ok = ParquetFile::from_metadata(meta, 12).unwrap();
        assert_eq!(ok.file_len(), 12);
    }

    #[test]
    fn open_with_fetch_handles_complete_tail_need_bytes_and_errors() {
        let bytes = sample_parquet_bytes();
        let file_len = bytes.len() as u64;

        // Complete tail: fetch_range is not invoked.
        let mut called = false;
        let opened = block_on_ready(ParquetFile::open_with_fetch(
            &bytes,
            file_len,
            |_range| {
                called = true;
                core::future::ready(Ok::<Vec<u8>, String>(Vec::new()))
            },
            |e| e.to_string(),
        ))
        .unwrap();
        assert!(!called);
        assert_eq!(opened.num_rows(), 2);
        assert_eq!(opened.file_len(), file_len);

        // Short 8-byte tail: triggers NeedBytes and fetches exact footer metadata range.
        let short_tail = &bytes[bytes.len() - 8..];
        let mut fetched_range = None;
        let fetched = block_on_ready(ParquetFile::open_with_fetch(
            short_tail,
            file_len,
            |range| {
                fetched_range = Some(range);
                let slice = bytes[range.start as usize..range.end as usize].to_vec();
                core::future::ready(Ok::<Vec<u8>, String>(slice))
            },
            |e| e.to_string(),
        ))
        .unwrap();
        let range = fetched_range.expect("expected NeedBytes fetch");
        assert_eq!(range.end, file_len - 8);
        assert_eq!(fetched.num_rows(), 2);
        assert_eq!(fetched.file_len(), file_len);

        // Fetcher error propagates unchanged.
        let fetch_err = block_on_ready(ParquetFile::open_with_fetch(
            short_tail,
            file_len,
            |_range| core::future::ready(Err::<Vec<u8>, _>("network reset".to_string())),
            |e| format!("parquet: {e}"),
        ));
        assert_eq!(fetch_err.unwrap_err(), "network reset");

        // Invalid tail maps ParquetError without calling fetch_range.
        let mut called_on_err = false;
        let bad_tail = b"0000BAD!";
        let parse_err = block_on_ready(ParquetFile::open_with_fetch(
            bad_tail,
            file_len,
            |_range| {
                called_on_err = true;
                core::future::ready(Ok::<Vec<u8>, String>(Vec::new()))
            },
            |e| format!("mapped: {e}"),
        ));
        assert!(!called_on_err);
        assert!(parse_err.unwrap_err().starts_with("mapped: "));
    }

    #[test]
    fn project_row_group_preserves_order_and_decodes_scalar_and_nested_columns() {
        let bytes = sample_parquet_bytes();
        let file = ParquetFile::from_slice(&bytes).unwrap();

        let proj = file
            .project_row_group(0, &[&["bbox", "xmax"], &["label"], &["id"]])
            .unwrap();
        assert_eq!(proj.row_group(), 0);
        assert_eq!(proj.num_rows(), 2);
        assert_eq!(proj.columns().len(), 3);
        assert_eq!(proj.columns()[0].path(), &["bbox", "xmax"]);
        assert_eq!(proj.columns()[1].path(), &["label"]);
        assert_eq!(proj.columns()[2].path(), &["id"]);
        assert!(proj.column(&["missing"]).is_none());

        let xmax_col = proj.column(&["bbox", "xmax"]).unwrap();
        assert_eq!(xmax_col.max_def_level(), 0);
        assert_eq!(xmax_col.max_rep_level(), 0);
        assert!(!xmax_col.is_repeated());
        assert_eq!(xmax_col.leaf().leaf_index, xmax_col.leaf_index());
        assert_eq!(xmax_col.column_meta().num_values, 2);
        let r = xmax_col.range();
        let dec_xmax = xmax_col
            .decode(&bytes[r.start as usize..r.end as usize])
            .unwrap();
        assert_eq!(dec_xmax.into_flat_f64().unwrap(), vec![Some(-9.0), Some(3.0)]);

        let label_col = proj.column(&["label"]).unwrap();
        assert_eq!(label_col.max_def_level(), 1);
        let r = label_col.range();
        let dec_label = label_col
            .decode(&bytes[r.start as usize..r.end as usize])
            .unwrap();
        assert_eq!(
            dec_label.into_flat_strings().unwrap(),
            vec![Some("alpha".to_string()), None]
        );

        let id_col = proj.column(&["id"]).unwrap();
        let r = id_col.range();
        let dec_id = id_col
            .decode(&bytes[r.start as usize..r.end as usize])
            .unwrap();
        assert_eq!(dec_id.into_flat_i64().unwrap(), vec![Some(10), Some(20)]);
    }

    #[test]
    fn project_row_group_rejects_invalid_indices_unknown_columns_and_corrupt_ranges() {
        let bytes = sample_parquet_bytes();
        let file = ParquetFile::from_slice(&bytes).unwrap();
        let file_len = file.file_len();

        assert!(matches!(
            file.project_row_group(1, &[&["id"]]),
            Err(ParquetError::Format(_))
        ));
        assert!(matches!(
            file.project_row_group(0, &[&["does_not_exist"]]),
            Err(ParquetError::UnknownColumn { path }) if path == vec!["does_not_exist"]
        ));

        // Negative row group num_rows
        let mut meta = file.metadata().clone();
        meta.row_groups[0].num_rows = -1;
        let bad = ParquetFile::from_metadata(meta, file_len).unwrap();
        assert!(matches!(
            bad.project_row_group(0, &[&["id"]]),
            Err(ParquetError::Format(_))
        ));

        // Missing ColumnMetaData
        let mut meta = file.metadata().clone();
        meta.row_groups[0].columns[0].meta_data = None;
        let bad = ParquetFile::from_metadata(meta, file_len).unwrap();
        assert!(matches!(
            bad.project_row_group(0, &[&["id"]]),
            Err(ParquetError::Format(_))
        ));

        // Scalar column num_values > row_group num_rows
        let mut meta = file.metadata().clone();
        meta.row_groups[0].columns[0]
            .meta_data
            .as_mut()
            .unwrap()
            .num_values = 5;
        let bad = ParquetFile::from_metadata(meta, file_len).unwrap();
        assert!(matches!(
            bad.project_row_group(0, &[&["id"]]),
            Err(ParquetError::Format(_))
        ));

        // Negative data_page_offset
        let mut meta = file.metadata().clone();
        meta.row_groups[0].columns[0]
            .meta_data
            .as_mut()
            .unwrap()
            .data_page_offset = -1;
        let bad = ParquetFile::from_metadata(meta, file_len).unwrap();
        assert!(matches!(
            bad.project_row_group(0, &[&["id"]]),
            Err(ParquetError::Format(_))
        ));

        // Negative dictionary_page_offset
        let mut meta = file.metadata().clone();
        meta.row_groups[0].columns[0]
            .meta_data
            .as_mut()
            .unwrap()
            .dictionary_page_offset = Some(-4);
        let bad = ParquetFile::from_metadata(meta, file_len).unwrap();
        assert!(matches!(
            bad.project_row_group(0, &[&["id"]]),
            Err(ParquetError::Format(_))
        ));

        // Column byte range exceeding file_len
        let mut meta = file.metadata().clone();
        meta.row_groups[0].columns[0]
            .meta_data
            .as_mut()
            .unwrap()
            .total_compressed_size = file_len as i64 + 100;
        let bad = ParquetFile::from_metadata(meta, file_len).unwrap();
        assert!(matches!(
            bad.project_row_group(0, &[&["id"]]),
            Err(ParquetError::Format(_))
        ));

        // Dictionary page offset before data_page_offset shifts projected start earlier
        let mut meta = file.metadata().clone();
        let cm = meta.row_groups[0].columns[0].meta_data.as_mut().unwrap();
        cm.data_page_offset = 20;
        cm.dictionary_page_offset = Some(4);
        cm.total_compressed_size = 24;
        let dict_file = ParquetFile::from_metadata(meta, file_len).unwrap();
        let proj = dict_file.project_row_group(0, &[&["id"]]).unwrap();
        assert_eq!(proj.columns()[0].range().start, 4);
        assert_eq!(proj.columns()[0].range().end, 28);
        // ColumnMetaData::byte_range and checked_byte_range share identical validation
        let dict_cm = proj.columns()[0].column_meta();
        assert_eq!(dict_cm.byte_range(file_len).unwrap(), (4, 28));
        assert_eq!(dict_cm.byte_range(27).unwrap_err().kind(), crate::ErrorKind::Corrupt);
        let mut neg_dict = dict_cm.clone();
        neg_dict.dictionary_page_offset = Some(-4);
        assert!(neg_dict.byte_range(file_len).is_err());
        assert!(neg_dict.checked_byte_range(file_len).is_err());

        // Nonempty chunk with data_page_offset outside [start, end) must be rejected
        let mut oob_data = dict_cm.clone();
        oob_data.dictionary_page_offset = Some(4);
        oob_data.data_page_offset = 1000;
        oob_data.total_compressed_size = 20;
        assert!(matches!(
            oob_data.checked_byte_range(100),
            Err(ParquetError::Format(_))
        ));
        assert!(matches!(
            oob_data.byte_range(100),
            Err(ParquetError::Format(_))
        ));

        // data_page_offset == end (leaves zero bytes for data page) must be rejected
        let mut zero_data_room = dict_cm.clone();
        zero_data_room.dictionary_page_offset = Some(4);
        zero_data_room.data_page_offset = 20;
        zero_data_room.total_compressed_size = 16;
        assert!(matches!(
            zero_data_room.checked_byte_range(100),
            Err(ParquetError::Format(_))
        ));

        // dictionary_page_offset >= data_page_offset must be rejected
        for bad_dict in [20, 24] {
            let mut inverted = dict_cm.clone();
            inverted.dictionary_page_offset = Some(bad_dict);
            inverted.data_page_offset = 20;
            inverted.total_compressed_size = 16;
            assert!(matches!(
                inverted.checked_byte_range(100),
                Err(ParquetError::Format(_))
            ));
        }
    }
}
