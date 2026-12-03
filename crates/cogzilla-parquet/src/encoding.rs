//! Parquet page decompression and value decoders (`PLAIN`, `RLE_DICTIONARY`, `RLE`,
//! `DELTA_BINARY_PACKED`, `DELTA_LENGTH_BYTE_ARRAY`, `DELTA_BYTE_ARRAY`).

use crate::ParquetError;
use crate::compact::CompactReader;
use crate::metadata::{
    ColumnMetaData, CompressionCodec, Encoding, LeafColumn, PageHeaderKind, PhysicalType,
    read_page_header,
};

pub const MAX_UNCOMPRESSED_PAGE_BYTES: usize = 64 * 1024 * 1024;
/// Maximum cumulative decoded value bytes allowed across all pages of one Parquet column chunk (#1688).
pub const MAX_DECODED_COLUMN_BYTES: usize = 512 * 1024 * 1024;
/// Maximum number of values allowed in a single Parquet data or dictionary page.
pub const MAX_PAGE_VALUES: usize = 4 * 1024 * 1024;
/// Maximum number of values allowed in a single Parquet column chunk.
pub const MAX_COLUMN_CHUNK_VALUES: usize = 16 * 1024 * 1024;

/// Validate that a decoded non-repeated (scalar) column produced exact row-group cardinality (#1688).
pub(crate) fn validate_scalar_cardinality(
    leaf: &LeafColumn,
    decoded: &DecodedColumn,
    row_group_num_rows: i64,
) -> Result<(), ParquetError> {
    if leaf.max_rep_level == 0 && decoded.def_levels.len() as i64 != row_group_num_rows {
        return Err(ParquetError::Format(format!(
            "Parquet scalar column '{}' decoded {} slots, expected {} rows",
            leaf.path.join("."),
            decoded.def_levels.len(),
            row_group_num_rows
        )));
    }
    Ok(())
}

#[inline]
pub fn bits_required(max_val: u16) -> u8 {
    if max_val == 0 {
        0
    } else {
        (16 - max_val.leading_zeros()) as u8
    }
}

/// Decoded typed value sequence across all non-null entries of a column chunk.
#[derive(Debug, Clone)]
pub enum TypedValues {
    Boolean(Vec<bool>),
    Int32(Vec<i32>),
    Int64(Vec<i64>),
    Float(Vec<f32>),
    Double(Vec<f64>),
    ByteArray(Vec<Vec<u8>>),
}

impl TypedValues {
    fn new_empty(ptype: PhysicalType) -> Result<Self, ParquetError> {
        match ptype {
            PhysicalType::Boolean => Ok(Self::Boolean(Vec::new())),
            PhysicalType::Int32 => Ok(Self::Int32(Vec::new())),
            PhysicalType::Int64 => Ok(Self::Int64(Vec::new())),
            PhysicalType::Float => Ok(Self::Float(Vec::new())),
            PhysicalType::Double => Ok(Self::Double(Vec::new())),
            PhysicalType::ByteArray | PhysicalType::FixedLenByteArray => {
                Ok(Self::ByteArray(Vec::new()))
            }
            PhysicalType::Int96 => Err(ParquetError::Unsupported("Parquet INT96".into())),
        }
    }

    fn extend_from_dict(
        &mut self,
        dict: &TypedValues,
        indices: &[u32],
        decoded_bytes: &mut usize,
        max_column_bytes: usize,
    ) -> Result<(), ParquetError> {
        let charge = |decoded: &mut usize, delta: usize| -> Result<(), ParquetError> {
            let next = decoded
                .checked_add(delta)
                .filter(|&n| n <= max_column_bytes)
                .ok_or_else(|| {
                    ParquetError::Format(format!(
                        "Parquet decoded column bytes exceed cap {max_column_bytes}"
                    ))
                })?;
            *decoded = next;
            Ok(())
        };
        match (self, dict) {
            (Self::Boolean(dst), Self::Boolean(d)) => {
                charge(decoded_bytes, indices.len())?;
                for &i in indices {
                    dst.push(*d.get(i as usize).ok_or_else(|| dict_oob(i, d.len()))?);
                }
            }
            (Self::Int32(dst), Self::Int32(d)) => {
                charge(decoded_bytes, indices.len().saturating_mul(4))?;
                for &i in indices {
                    dst.push(*d.get(i as usize).ok_or_else(|| dict_oob(i, d.len()))?);
                }
            }
            (Self::Int64(dst), Self::Int64(d)) => {
                charge(decoded_bytes, indices.len().saturating_mul(8))?;
                for &i in indices {
                    dst.push(*d.get(i as usize).ok_or_else(|| dict_oob(i, d.len()))?);
                }
            }
            (Self::Float(dst), Self::Float(d)) => {
                charge(decoded_bytes, indices.len().saturating_mul(4))?;
                for &i in indices {
                    dst.push(*d.get(i as usize).ok_or_else(|| dict_oob(i, d.len()))?);
                }
            }
            (Self::Double(dst), Self::Double(d)) => {
                charge(decoded_bytes, indices.len().saturating_mul(8))?;
                for &i in indices {
                    dst.push(*d.get(i as usize).ok_or_else(|| dict_oob(i, d.len()))?);
                }
            }
            (Self::ByteArray(dst), Self::ByteArray(d)) => {
                let mut page_bytes = 0usize;
                for &i in indices {
                    let entry = d.get(i as usize).ok_or_else(|| dict_oob(i, d.len()))?;
                    page_bytes = page_bytes
                        .checked_add(entry.len())
                        .filter(|&n| n <= MAX_UNCOMPRESSED_PAGE_BYTES)
                        .ok_or_else(|| {
                            ParquetError::Format(format!(
                                "Parquet dictionary-decoded BYTE_ARRAY page exceeds cap {MAX_UNCOMPRESSED_PAGE_BYTES}"
                            ))
                        })?;
                    charge(
                        decoded_bytes,
                        entry.len().saturating_add(std::mem::size_of::<Vec<u8>>()),
                    )?;
                    dst.push(entry.clone());
                }
            }
            _ => return Err(ParquetError::Format("dictionary type mismatch".into())),
        }
        Ok(())
    }

    fn payload_bytes(&self) -> usize {
        match self {
            Self::Boolean(v) => v.len(),
            Self::Int32(v) => v.len().saturating_mul(4),
            Self::Int64(v) => v.len().saturating_mul(8),
            Self::Float(v) => v.len().saturating_mul(4),
            Self::Double(v) => v.len().saturating_mul(8),
            Self::ByteArray(v) => v.iter().fold(0usize, |acc, b| {
                acc.saturating_add(b.len().saturating_add(std::mem::size_of::<Vec<u8>>()))
            }),
        }
    }

    fn append(
        &mut self,
        other: TypedValues,
        decoded_bytes: &mut usize,
        max_column_bytes: usize,
    ) -> Result<(), ParquetError> {
        let delta = other.payload_bytes();
        let next = decoded_bytes
            .checked_add(delta)
            .filter(|&n| n <= max_column_bytes)
            .ok_or_else(|| {
                ParquetError::Format(format!(
                    "Parquet decoded column bytes exceed cap {max_column_bytes}"
                ))
            })?;
        *decoded_bytes = next;
        match (self, other) {
            (Self::Boolean(a), Self::Boolean(mut b)) => a.append(&mut b),
            (Self::Int32(a), Self::Int32(mut b)) => a.append(&mut b),
            (Self::Int64(a), Self::Int64(mut b)) => a.append(&mut b),
            (Self::Float(a), Self::Float(mut b)) => a.append(&mut b),
            (Self::Double(a), Self::Double(mut b)) => a.append(&mut b),
            (Self::ByteArray(a), Self::ByteArray(mut b)) => a.append(&mut b),
            _ => return Err(ParquetError::Format("column page type mismatch".into())),
        }
        Ok(())
    }
}

fn dict_oob(idx: u32, len: usize) -> ParquetError {
    ParquetError::Format(format!(
        "Parquet dictionary index {idx} out of bounds for dictionary of length {len}"
    ))
}

/// Decoded column chunk with exact definition/repetition levels aligned per slot.
#[derive(Debug, Clone)]
pub struct DecodedColumn {
    pub max_def_level: u16,
    pub max_rep_level: u16,
    pub def_levels: Vec<u16>,
    pub rep_levels: Vec<u16>,
    pub values: TypedValues,
}

impl DecodedColumn {
    /// Returns `true` when this column's schema has any repeated ancestor or leaf
    /// (`max_rep_level > 0`).
    #[inline]
    pub const fn is_repeated(&self) -> bool {
        self.max_rep_level > 0
    }

    fn ensure_scalar(&self, method: &str) -> Result<(), ParquetError> {
        if self.max_rep_level > 0 {
            return Err(ParquetError::Format(format!(
                "{method} cannot be used on a repeated column (max_rep_level = {})",
                self.max_rep_level
            )));
        }
        Ok(())
    }

    pub fn into_flat_strings(self) -> Result<Vec<Option<String>>, ParquetError> {
        self.ensure_scalar("into_flat_strings")?;
        let TypedValues::ByteArray(raw) = self.values else {
            return Err(ParquetError::Format("expected BYTE_ARRAY column for strings".into()));
        };
        let mut out = Vec::with_capacity(self.def_levels.len());
        let mut iter = raw.into_iter();
        for d in self.def_levels {
            if d == self.max_def_level {
                let b = iter.next().ok_or_else(cursor_oob)?;
                let s = String::from_utf8(b)
                    .map_err(|e| ParquetError::Format(format!("invalid UTF-8 value: {e}")))?;
                out.push(Some(s));
            } else {
                out.push(None);
            }
        }
        Ok(out)
    }

    /// Consume a `BYTE_ARRAY` / `FIXED_LEN_BYTE_ARRAY` column chunk, moving each value buffer out
    /// without cloning.
    pub fn take_flat_bytes(self) -> Result<Vec<Option<Vec<u8>>>, ParquetError> {
        self.ensure_scalar("take_flat_bytes")?;
        let TypedValues::ByteArray(raw) = self.values else {
            return Err(ParquetError::Format("expected BYTE_ARRAY column".into()));
        };
        let mut out = Vec::with_capacity(self.def_levels.len());
        let mut iter = raw.into_iter();
        for d in self.def_levels {
            if d == self.max_def_level {
                let b = iter.next().ok_or_else(cursor_oob)?;
                out.push(Some(b));
            } else {
                out.push(None);
            }
        }
        Ok(out)
    }

    /// Consume a `BOOLEAN` column chunk into a flat row-aligned `Vec<Option<bool>>`.
    pub fn into_flat_bool(self) -> Result<Vec<Option<bool>>, ParquetError> {
        self.ensure_scalar("into_flat_bool")?;
        let TypedValues::Boolean(vals) = self.values else {
            return Err(ParquetError::Format("expected BOOLEAN column".into()));
        };
        let mut out = Vec::with_capacity(self.def_levels.len());
        let mut vi = 0usize;
        for d in self.def_levels {
            if d == self.max_def_level {
                out.push(Some(*vals.get(vi).ok_or_else(cursor_oob)?));
                vi += 1;
            } else {
                out.push(None);
            }
        }
        Ok(out)
    }

    pub fn into_flat_i64(self) -> Result<Vec<Option<i64>>, ParquetError> {
        self.ensure_scalar("into_flat_i64")?;
        let mut out = Vec::with_capacity(self.def_levels.len());
        let mut vi = 0usize;
        match self.values {
            TypedValues::Int64(vals) => {
                for d in self.def_levels {
                    if d == self.max_def_level {
                        out.push(Some(*vals.get(vi).ok_or_else(cursor_oob)?));
                        vi += 1;
                    } else {
                        out.push(None);
                    }
                }
            }
            TypedValues::Int32(vals) => {
                for d in self.def_levels {
                    if d == self.max_def_level {
                        out.push(Some(*vals.get(vi).ok_or_else(cursor_oob)? as i64));
                        vi += 1;
                    } else {
                        out.push(None);
                    }
                }
            }
            _ => return Err(ParquetError::Format("expected integer column".into())),
        }
        Ok(out)
    }

    pub fn into_flat_f64(self) -> Result<Vec<Option<f64>>, ParquetError> {
        self.ensure_scalar("into_flat_f64")?;
        let mut out = Vec::with_capacity(self.def_levels.len());
        let mut vi = 0usize;
        match self.values {
            TypedValues::Double(vals) => {
                for d in self.def_levels {
                    if d == self.max_def_level {
                        out.push(Some(*vals.get(vi).ok_or_else(cursor_oob)?));
                        vi += 1;
                    } else {
                        out.push(None);
                    }
                }
            }
            TypedValues::Float(vals) => {
                for d in self.def_levels {
                    if d == self.max_def_level {
                        out.push(Some(*vals.get(vi).ok_or_else(cursor_oob)? as f64));
                        vi += 1;
                    } else {
                        out.push(None);
                    }
                }
            }
            _ => return Err(ParquetError::Format("expected float/double column".into())),
        }
        Ok(out)
    }

    /// Group a repeated leaf column (`max_rep_level == 1`, e.g. `MAP` key or value leaf) into
    /// one `Vec<Option<String>>` per top-level row.
    pub fn into_row_grouped_strings(
        self,
        num_rows: usize,
    ) -> Result<Vec<Vec<Option<String>>>, ParquetError> {
        let TypedValues::ByteArray(raw) = self.values else {
            return Err(ParquetError::Format("expected BYTE_ARRAY column".into()));
        };
        let mut rows: Vec<Vec<Option<String>>> = Vec::with_capacity(num_rows);
        let mut vi = 0usize;
        for (i, (&d, &rep)) in self.def_levels.iter().zip(&self.rep_levels).enumerate() {
            if i == 0 || rep == 0 {
                rows.push(Vec::new());
            }
            if d == self.max_def_level {
                let b = raw.get(vi).ok_or_else(cursor_oob)?;
                let s = std::str::from_utf8(b)
                    .map_err(|e| ParquetError::Format(format!("invalid UTF-8 value: {e}")))?;
                if let Some(cur) = rows.last_mut() {
                    cur.push(Some(s.to_string()));
                }
                vi += 1;
            } else if d > 0
                && let Some(cur) = rows.last_mut()
            {
                // Non-empty map entry whose leaf string itself was null (def == 0 means empty map/null map)
                if d + 1 >= self.max_def_level {
                    cur.push(None);
                }
            }
        }
        while rows.len() < num_rows {
            rows.push(Vec::new());
        }
        Ok(rows)
    }
}

fn cursor_oob() -> ParquetError {
    ParquetError::Format("column value cursor overflow".into())
}

/// Decode all pages inside one column chunk's contiguous byte slice (dictionary page + data pages).
pub fn decode_column_chunk(
    leaf: &LeafColumn,
    col_meta: &ColumnMetaData,
    chunk_bytes: &[u8],
) -> Result<DecodedColumn, ParquetError> {
    decode_column_chunk_with_cap(leaf, col_meta, chunk_bytes, MAX_DECODED_COLUMN_BYTES)
}

pub(crate) fn decode_column_chunk_with_cap(
    leaf: &LeafColumn,
    col_meta: &ColumnMetaData,
    chunk_bytes: &[u8],
    max_column_bytes: usize,
) -> Result<DecodedColumn, ParquetError> {
    let mut dict: Option<TypedValues> = None;
    let mut def_levels = Vec::new();
    let mut rep_levels = Vec::new();
    let mut values = TypedValues::new_empty(leaf.physical_type)?;
    let mut decoded_bytes = 0usize;

    let mut pos = 0usize;
    let total_target = usize::try_from(col_meta.num_values).map_err(|_| {
        ParquetError::Format(format!(
            "negative Parquet column chunk num_values: {}",
            col_meta.num_values
        ))
    })?;
    if total_target > MAX_COLUMN_CHUNK_VALUES {
        return Err(ParquetError::Format(format!(
            "Parquet column chunk num_values {total_target} exceeds cap {MAX_COLUMN_CHUNK_VALUES}"
        )));
    }

    while pos < chunk_bytes.len()
        && (def_levels.len() < total_target
            || dict.is_none() && col_meta.dictionary_page_offset.is_some())
    {
        let (hdr, hdr_len) = read_page_header(&chunk_bytes[pos..])?;
        pos += hdr_len;
        let payload_end = pos
            .checked_add(hdr.compressed_page_size)
            .filter(|&e| e <= chunk_bytes.len())
            .ok_or_else(|| ParquetError::Format("truncated Parquet page payload".into()))?;
        let compressed_slice = &chunk_bytes[pos..payload_end];
        pos = payload_end;

        if hdr.uncompressed_page_size > MAX_UNCOMPRESSED_PAGE_BYTES {
            return Err(ParquetError::Format(format!(
                "Parquet page uncompressed size {} exceeds cap {MAX_UNCOMPRESSED_PAGE_BYTES}",
                hdr.uncompressed_page_size
            )));
        }

        match hdr.kind {
            PageHeaderKind::Dictionary {
                num_values,
                encoding,
            } => {
                if num_values > MAX_PAGE_VALUES {
                    return Err(ParquetError::Format(format!(
                        "Parquet dictionary page num_values {num_values} exceeds cap {MAX_PAGE_VALUES}"
                    )));
                }
                let raw = decompress_page(
                    col_meta.codec,
                    compressed_slice,
                    hdr.uncompressed_page_size,
                )?;
                match encoding {
                    Encoding::Plain | Encoding::PlainDictionary => {
                        let (parsed, _) = decode_plain_values(
                            leaf.physical_type,
                            leaf.type_length,
                            &raw,
                            num_values,
                        )?;
                        dict = Some(parsed);
                    }
                    other => {
                        return Err(ParquetError::Unsupported(format!(
                            "dictionary encoding {other:?}"
                        )));
                    }
                }
            }
            PageHeaderKind::Data {
                num_values,
                encoding,
            } => {
                let remaining = total_target.saturating_sub(def_levels.len());
                if num_values > remaining {
                    return Err(ParquetError::Format(format!(
                        "Parquet data page num_values {num_values} exceeds remaining column chunk values {remaining}"
                    )));
                }
                if num_values > MAX_PAGE_VALUES {
                    return Err(ParquetError::Format(format!(
                        "Parquet data page num_values {num_values} exceeds cap {MAX_PAGE_VALUES}"
                    )));
                }
                let raw = decompress_page(
                    col_meta.codec,
                    compressed_slice,
                    hdr.uncompressed_page_size,
                )?;
                let mut cur = raw.as_slice();
                let rep_bytes = if leaf.max_rep_level > 0 {
                    let (lvl, rest) = slice_v1_level_bytes(cur)?;
                    cur = rest;
                    Some(lvl)
                } else {
                    None
                };
                let def_bytes = if leaf.max_def_level > 0 {
                    let (lvl, rest) = slice_v1_level_bytes(cur)?;
                    cur = rest;
                    Some(lvl)
                } else {
                    None
                };
                let max_non_null =
                    max_encodable_values(leaf.physical_type, leaf.type_length, encoding, cur.len())?;

                decode_and_append_data_page(
                    leaf,
                    encoding,
                    num_values,
                    DataPageSlices {
                        rep_bytes,
                        def_bytes,
                        val_bytes: cur,
                        max_non_null,
                    },
                    dict.as_ref(),
                    &mut PageOut {
                        def_levels: &mut def_levels,
                        rep_levels: &mut rep_levels,
                        values: &mut values,
                        decoded_bytes: &mut decoded_bytes,
                        max_column_bytes,
                    },
                )?;
            }
            PageHeaderKind::DataV2 {
                num_values,
                encoding,
                def_levels_byte_len,
                rep_levels_byte_len,
                is_compressed,
            } => {
                let remaining = total_target.saturating_sub(def_levels.len());
                if num_values > remaining {
                    return Err(ParquetError::Format(format!(
                        "Parquet DataPageV2 num_values {num_values} exceeds remaining column chunk values {remaining}"
                    )));
                }
                if num_values > MAX_PAGE_VALUES {
                    return Err(ParquetError::Format(format!(
                        "Parquet DataPageV2 num_values {num_values} exceeds cap {MAX_PAGE_VALUES}"
                    )));
                }
                let lvl_end = rep_levels_byte_len
                    .checked_add(def_levels_byte_len)
                    .filter(|&e| e <= compressed_slice.len())
                    .ok_or_else(|| ParquetError::Format("truncated DataPageV2 levels".into()))?;
                let rep_bytes = if leaf.max_rep_level > 0 {
                    Some(&compressed_slice[..rep_levels_byte_len])
                } else {
                    None
                };
                let def_bytes = if leaf.max_def_level > 0 {
                    Some(&compressed_slice[rep_levels_byte_len..lvl_end])
                } else {
                    None
                };
                let val_compressed = &compressed_slice[lvl_end..];

                let expected_vals = hdr
                    .uncompressed_page_size
                    .checked_sub(rep_levels_byte_len + def_levels_byte_len)
                    .ok_or_else(|| {
                        ParquetError::Format(
                            "DataPageV2 level lengths exceed uncompressed_page_size".into(),
                        )
                    })?;
                let val_raw = if is_compressed {
                    decompress_page(col_meta.codec, val_compressed, expected_vals)?
                } else {
                    if val_compressed.len() != expected_vals
                        || val_compressed.len() > MAX_UNCOMPRESSED_PAGE_BYTES
                    {
                        return Err(ParquetError::Format(format!(
                            "uncompressed DataPageV2 payload length {} does not match declared {} (cap {MAX_UNCOMPRESSED_PAGE_BYTES})",
                            val_compressed.len(),
                            expected_vals
                        )));
                    }
                    val_compressed.to_vec()
                };
                let max_non_null = max_encodable_values(
                    leaf.physical_type,
                    leaf.type_length,
                    encoding,
                    val_raw.len(),
                )?;

                decode_and_append_data_page(
                    leaf,
                    encoding,
                    num_values,
                    DataPageSlices {
                        rep_bytes,
                        def_bytes,
                        val_bytes: &val_raw,
                        max_non_null,
                    },
                    dict.as_ref(),
                    &mut PageOut {
                        def_levels: &mut def_levels,
                        rep_levels: &mut rep_levels,
                        values: &mut values,
                        decoded_bytes: &mut decoded_bytes,
                        max_column_bytes,
                    },
                )?;
            }
            PageHeaderKind::Other => {}
        }

        if def_levels.len() >= total_target && total_target > 0 {
            break;
        }
    }

    if def_levels.len() < total_target {
        return Err(ParquetError::Format(format!(
            "truncated Parquet column chunk '{}': decoded {} values before EOF, expected {total_target}",
            leaf.path.join("."),
            def_levels.len()
        )));
    }

    Ok(DecodedColumn {
        max_def_level: leaf.max_def_level,
        max_rep_level: leaf.max_rep_level,
        def_levels,
        rep_levels,
        values,
    })
}

fn decompress_page(
    codec: CompressionCodec,
    src: &[u8],
    uncompressed_len: usize,
) -> Result<Vec<u8>, ParquetError> {
    match codec {
        CompressionCodec::Uncompressed => {
            if src.len() != uncompressed_len || src.len() > MAX_UNCOMPRESSED_PAGE_BYTES {
                return Err(ParquetError::Format(format!(
                    "uncompressed Parquet page length {} does not match declared {} (cap {MAX_UNCOMPRESSED_PAGE_BYTES})",
                    src.len(),
                    uncompressed_len
                )));
            }
            Ok(src.to_vec())
        }
        CompressionCodec::Snappy => {
            let decoded_len = snap::raw::decompress_len(src)
                .map_err(|e| ParquetError::Codec(format!("snappy header error: {e}")))?;
            if decoded_len > MAX_UNCOMPRESSED_PAGE_BYTES {
                return Err(ParquetError::Codec(format!(
                    "snappy page length {decoded_len} exceeds cap"
                )));
            }
            snap::raw::Decoder::new()
                .decompress_vec(src)
                .map_err(|e| ParquetError::Codec(format!("snappy decompress error: {e}")))
        }
        CompressionCodec::Gzip => {
            cogzilla_codec::inflate_to_vec(src, uncompressed_len, cogzilla_codec::DeflateWrapper::Gzip)
                .map_err(|e| ParquetError::Codec(format!("gzip decompress error: {e}")))
        }
        CompressionCodec::Zstd => cogzilla_codec::zstd_to_vec(src, uncompressed_len)
            .map_err(|e| ParquetError::Codec(format!("zstd decompress error: {e}"))),
        CompressionCodec::Brotli => cogzilla_codec::brotli_to_vec(src, uncompressed_len)
            .map_err(|e| ParquetError::Codec(format!("brotli decompress error: {e}"))),
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_page_values(
    leaf: &LeafColumn,
    encoding: Encoding,
    src: &[u8],
    non_null: usize,
    dict: Option<&TypedValues>,
    out: &mut TypedValues,
    decoded_bytes: &mut usize,
    max_column_bytes: usize,
) -> Result<(), ParquetError> {
    if non_null == 0 {
        return Ok(());
    }
    match encoding {
        Encoding::Plain => {
            let (vals, _) =
                decode_plain_values(leaf.physical_type, leaf.type_length, src, non_null)?;
            out.append(vals, decoded_bytes, max_column_bytes)
        }
        Encoding::RleDictionary | Encoding::PlainDictionary => {
            let dict_vals = dict.ok_or_else(|| {
                ParquetError::Format("dictionary-encoded page without dictionary page".into())
            })?;
            let bit_width = *src
                .first()
                .ok_or_else(|| ParquetError::Format("empty RLE dictionary page".into()))?;
            let indices = decode_rle_hybrid(&src[1..], bit_width, non_null)?;
            out.extend_from_dict(dict_vals, &indices, decoded_bytes, max_column_bytes)
        }
        Encoding::Rle => {
            if leaf.physical_type != PhysicalType::Boolean {
                return Err(ParquetError::Unsupported(format!(
                    "RLE encoding for non-boolean {:?}",
                    leaf.physical_type
                )));
            }
            let (raw_bools, _) = read_v1_levels(src, 1, non_null)?;
            let next = decoded_bytes
                .checked_add(raw_bools.len())
                .filter(|&n| n <= max_column_bytes)
                .ok_or_else(|| {
                    ParquetError::Format(format!(
                        "Parquet decoded column bytes exceed cap {max_column_bytes}"
                    ))
                })?;
            *decoded_bytes = next;
            let TypedValues::Boolean(dst) = out else {
                unreachable!();
            };
            dst.extend(raw_bools.into_iter().map(|v| v != 0));
            Ok(())
        }
        Encoding::DeltaBinaryPacked => match leaf.physical_type {
            PhysicalType::Int32 => {
                let (vals, _) = decode_delta_binary_packed(src, non_null)?;
                let next = decoded_bytes
                    .checked_add(vals.len().saturating_mul(4))
                    .filter(|&n| n <= max_column_bytes)
                    .ok_or_else(|| {
                        ParquetError::Format(format!(
                            "Parquet decoded column bytes exceed cap {max_column_bytes}"
                        ))
                    })?;
                *decoded_bytes = next;
                let TypedValues::Int32(dst) = out else {
                    unreachable!();
                };
                dst.extend(vals.into_iter().map(|v| v as i32));
                Ok(())
            }
            PhysicalType::Int64 => {
                let (vals, _) = decode_delta_binary_packed(src, non_null)?;
                let next = decoded_bytes
                    .checked_add(vals.len().saturating_mul(8))
                    .filter(|&n| n <= max_column_bytes)
                    .ok_or_else(|| {
                        ParquetError::Format(format!(
                            "Parquet decoded column bytes exceed cap {max_column_bytes}"
                        ))
                    })?;
                *decoded_bytes = next;
                let TypedValues::Int64(dst) = out else {
                    unreachable!();
                };
                dst.extend(vals);
                Ok(())
            }
            other => Err(ParquetError::Unsupported(format!(
                "DELTA_BINARY_PACKED for {other:?}"
            ))),
        },
        Encoding::DeltaLengthByteArray => {
            let vals = decode_delta_length_byte_array(src, non_null)?;
            out.append(TypedValues::ByteArray(vals), decoded_bytes, max_column_bytes)
        }
        Encoding::DeltaByteArray => {
            let vals = decode_delta_byte_array(src, non_null)?;
            out.append(TypedValues::ByteArray(vals), decoded_bytes, max_column_bytes)
        }
        other => Err(ParquetError::Unsupported(format!(
            "Parquet value encoding {other:?}"
        ))),
    }
}

struct DataPageSlices<'a> {
    rep_bytes: Option<&'a [u8]>,
    def_bytes: Option<&'a [u8]>,
    val_bytes: &'a [u8],
    max_non_null: Option<usize>,
}

struct PageOut<'a> {
    def_levels: &'a mut Vec<u16>,
    rep_levels: &'a mut Vec<u16>,
    values: &'a mut TypedValues,
    decoded_bytes: &'a mut usize,
    max_column_bytes: usize,
}

fn slice_v1_level_bytes(src: &[u8]) -> Result<(&[u8], &[u8]), ParquetError> {
    let Some(len_bytes) = src.get(..4).and_then(|s| <[u8; 4]>::try_from(s).ok()) else {
        return Err(ParquetError::Format("truncated RLE level length".into()));
    };
    let byte_len = u32::from_le_bytes(len_bytes) as usize;
    let end = 4usize
        .checked_add(byte_len)
        .filter(|&e| e <= src.len())
        .ok_or_else(|| ParquetError::Format("truncated RLE level payload".into()))?;
    Ok((&src[4..end], &src[end..]))
}

/// Upper bound on how many non-null values `val_len` payload bytes can encode for `encoding`.
/// Returns `None` for encodings whose wire size depends on data-dependent runs/deltas.
fn max_encodable_values(
    ptype: PhysicalType,
    type_length: Option<i32>,
    encoding: Encoding,
    val_len: usize,
) -> Result<Option<usize>, ParquetError> {
    if encoding != Encoding::Plain {
        return Ok(None);
    }
    let cap = match ptype {
        PhysicalType::Boolean => val_len.saturating_mul(8),
        PhysicalType::Int32 | PhysicalType::Float | PhysicalType::ByteArray => val_len / 4,
        PhysicalType::Int64 | PhysicalType::Double => val_len / 8,
        PhysicalType::FixedLenByteArray => {
            let flen = usize::try_from(type_length.unwrap_or(0))
                .map_err(|_| ParquetError::Format("negative type_length".into()))?;
            val_len.checked_div(flen).unwrap_or(0)
        }
        PhysicalType::Int96 => return Err(ParquetError::Unsupported("Parquet INT96".into())),
    };
    Ok(Some(cap))
}

fn decode_and_append_data_page(
    leaf: &LeafColumn,
    encoding: Encoding,
    num_values: usize,
    slices: DataPageSlices<'_>,
    dict: Option<&TypedValues>,
    out: &mut PageOut<'_>,
) -> Result<(), ParquetError> {
    if let Some(def_bytes) = slices.def_bytes {
        let (page_defs, non_null) = decode_rle_levels_u16(
            def_bytes,
            bits_required(leaf.max_def_level),
            num_values,
            Some((leaf.max_def_level, slices.max_non_null)),
        )?;
        let page_reps = if let Some(rep_bytes) = slices.rep_bytes {
            let (reps, _) =
                decode_rle_levels_u16(rep_bytes, bits_required(leaf.max_rep_level), num_values, None)?;
            Some(reps)
        } else {
            None
        };
        decode_page_values(
            leaf,
            encoding,
            slices.val_bytes,
            non_null,
            dict,
            out.values,
            out.decoded_bytes,
            out.max_column_bytes,
        )?;
        out.def_levels.extend_from_slice(&page_defs);
        if let Some(reps) = page_reps {
            out.rep_levels.extend_from_slice(&reps);
        }
    } else {
        // No definition levels: all `num_values` are non-null. Validate and decode values
        // BEFORE extending `def_levels` so a malformed page cannot force a large allocation.
        if let Some(max_nn) = slices.max_non_null
            && num_values > max_nn
        {
            return Err(ParquetError::Format(format!(
                "Parquet page declares {num_values} non-null values, exceeding payload capacity {max_nn}"
            )));
        }
        let page_reps = if let Some(rep_bytes) = slices.rep_bytes {
            let (reps, _) =
                decode_rle_levels_u16(rep_bytes, bits_required(leaf.max_rep_level), num_values, None)?;
            Some(reps)
        } else {
            None
        };
        decode_page_values(
            leaf,
            encoding,
            slices.val_bytes,
            num_values,
            dict,
            out.values,
            out.decoded_bytes,
            out.max_column_bytes,
        )?;
        out.def_levels.extend(std::iter::repeat_n(0u16, num_values));
        if let Some(reps) = page_reps {
            out.rep_levels.extend_from_slice(&reps);
        }
    }
    Ok(())
}

fn read_v1_levels(
    src: &[u8],
    bit_width: u8,
    num_values: usize,
) -> Result<(Vec<u16>, &[u8]), ParquetError> {
    let (lvl_bytes, rest) = slice_v1_level_bytes(src)?;
    let (levels, _) = decode_rle_levels_u16(lvl_bytes, bit_width, num_values, None)?;
    Ok((levels, rest))
}

/// Decode RLE/Bit-Packed hybrid levels directly into `Vec<u16>`, optionally tracking and bounding
/// how many elements equal `max_def_level` before expanding repeat runs.
fn decode_rle_levels_u16(
    mut src: &[u8],
    bit_width: u8,
    num_values: usize,
    non_null_check: Option<(u16, Option<usize>)>,
) -> Result<(Vec<u16>, usize), ParquetError> {
    if num_values > MAX_PAGE_VALUES {
        return Err(ParquetError::Format(format!(
            "RLE level count {num_values} exceeds cap {MAX_PAGE_VALUES}"
        )));
    }
    if bit_width == 0 {
        let non_null = match non_null_check {
            Some((0, max_nn)) => {
                if let Some(cap) = max_nn
                    && num_values > cap
                {
                    return Err(ParquetError::Format(format!(
                        "Parquet page declares {num_values} non-null values, exceeding payload capacity {cap}"
                    )));
                }
                num_values
            }
            _ => 0,
        };
        return Ok((vec![0u16; num_values], non_null));
    }
    if bit_width > 16 {
        return Err(ParquetError::Format(format!(
            "invalid RLE level bit_width {bit_width}"
        )));
    }
    let mut out = Vec::with_capacity(num_values.min(65536));
    let mut non_null = 0usize;
    let bw = bit_width as usize;
    let byte_width = bw.div_ceil(8);

    while out.len() < num_values {
        let header = read_uleb128_u32(&mut src)?;
        if (header & 1) == 1 {
            let num_groups = (header >> 1) as usize;
            let total_bytes = num_groups
                .checked_mul(bw)
                .filter(|&b| b <= src.len())
                .ok_or_else(|| ParquetError::Format("truncated bit-packed RLE run".into()))?;
            let packed = &src[..total_bytes];
            src = &src[total_bytes..];

            let mask = (1u32 << bit_width) - 1;
            let mut bit_pos = 0usize;
            let run_vals = num_groups.saturating_mul(8);
            for _ in 0..run_vals {
                if out.len() >= num_values {
                    break;
                }
                let byte_idx = bit_pos / 8;
                let bit_off = bit_pos % 8;
                let mut acc = 0u64;
                for k in 0..byte_width.saturating_add(1) {
                    if let Some(&b) = packed.get(byte_idx + k) {
                        acc |= (b as u64) << (k * 8);
                    }
                }
                let v = (((acc >> bit_off) as u32) & mask) as u16;
                if let Some((max_def, max_nn)) = non_null_check
                    && v == max_def
                {
                    non_null += 1;
                    if let Some(cap) = max_nn
                        && non_null > cap
                    {
                        return Err(ParquetError::Format(format!(
                            "Parquet page non-null count {non_null} exceeds payload capacity {cap}"
                        )));
                    }
                }
                out.push(v);
                bit_pos += bw;
            }
        } else {
            let count = (header >> 1) as usize;
            if src.len() < byte_width {
                return Err(ParquetError::Format("truncated RLE repeat value".into()));
            }
            let mut v = 0u32;
            for (k, &b) in src[..byte_width].iter().enumerate() {
                v |= (b as u32) << (k * 8);
            }
            src = &src[byte_width..];
            let v16 = v as u16;
            let take = count.min(num_values - out.len());
            if let Some((max_def, max_nn)) = non_null_check
                && v16 == max_def
            {
                non_null += take;
                if let Some(cap) = max_nn
                    && non_null > cap
                {
                    return Err(ParquetError::Format(format!(
                        "Parquet page non-null count {non_null} exceeds payload capacity {cap}"
                    )));
                }
            }
            out.extend(std::iter::repeat_n(v16, take));
        }
    }

    Ok((out, non_null))
}

/// Parquet RLE/Bit-Packed hybrid decoder.
pub fn decode_rle_hybrid(
    mut src: &[u8],
    bit_width: u8,
    num_values: usize,
) -> Result<Vec<u32>, ParquetError> {
    if num_values > MAX_PAGE_VALUES {
        return Err(ParquetError::Format(format!(
            "RLE value count {num_values} exceeds cap {MAX_PAGE_VALUES}"
        )));
    }
    if bit_width == 0 {
        return Ok(vec![0u32; num_values]);
    }
    if bit_width > 32 {
        return Err(ParquetError::Format(format!(
            "invalid RLE bit_width {bit_width}"
        )));
    }
    let mut out = Vec::with_capacity(num_values.min(65536));
    let bw = bit_width as usize;
    let byte_width = bw.div_ceil(8);

    while out.len() < num_values {
        let header = read_uleb128_u32(&mut src)?;
        if (header & 1) == 1 {
            // Bit-packed run: `(header >> 1)` groups of 8 values.
            let num_groups = (header >> 1) as usize;
            let total_bytes = num_groups
                .checked_mul(bw)
                .filter(|&b| b <= src.len())
                .ok_or_else(|| ParquetError::Format("truncated bit-packed RLE run".into()))?;
            let packed = &src[..total_bytes];
            src = &src[total_bytes..];

            let mask = if bit_width == 32 {
                u32::MAX
            } else {
                (1u32 << bit_width) - 1
            };
            let mut bit_pos = 0usize;
            let run_vals = num_groups.saturating_mul(8);
            for _ in 0..run_vals {
                if out.len() >= num_values {
                    break;
                }
                let byte_idx = bit_pos / 8;
                let bit_off = bit_pos % 8;
                let mut acc = 0u64;
                for k in 0..byte_width.saturating_add(1) {
                    if let Some(&b) = packed.get(byte_idx + k) {
                        acc |= (b as u64) << (k * 8);
                    }
                }
                let v = ((acc >> bit_off) as u32) & mask;
                out.push(v);
                bit_pos += bw;
            }
        } else {
            // Repeat run: `header >> 1` repetitions of `byte_width` LE bytes.
            let count = (header >> 1) as usize;
            if src.len() < byte_width {
                return Err(ParquetError::Format("truncated RLE repeat value".into()));
            }
            let mut v = 0u32;
            for (k, &b) in src[..byte_width].iter().enumerate() {
                v |= (b as u32) << (k * 8);
            }
            src = &src[byte_width..];
            let take = count.min(num_values - out.len());
            out.extend(std::iter::repeat_n(v, take));
        }
    }

    Ok(out)
}

fn read_uleb128_u32(src: &mut &[u8]) -> Result<u32, ParquetError> {
    let mut pos = 0usize;
    let out = cogzilla_codec::decode_varint_u32(src, &mut pos).map_err(|e| match e {
        cogzilla_codec::VarintError::UnexpectedEof => {
            ParquetError::Format("unexpected EOF reading RLE varint".into())
        }
        cogzilla_codec::VarintError::Overflow => {
            ParquetError::Format("RLE varint overflows u32".into())
        }
        other => ParquetError::Format(format!("invalid RLE varint: {other:?}")),
    })?;
    *src = &src[pos..];
    Ok(out)
}

fn decode_plain_values(
    ptype: PhysicalType,
    type_length: Option<i32>,
    mut src: &[u8],
    count: usize,
) -> Result<(TypedValues, &[u8]), ParquetError> {
    match ptype {
        PhysicalType::Boolean => {
            let need = count.div_ceil(8);
            if src.len() < need {
                return Err(ParquetError::Format("truncated PLAIN booleans".into()));
            }
            let mut out = Vec::with_capacity(count);
            for i in 0..count {
                out.push(((src[i / 8] >> (i % 8)) & 1) != 0);
            }
            Ok((TypedValues::Boolean(out), &src[need..]))
        }
        PhysicalType::Int32 => {
            let need = count
                .checked_mul(4)
                .ok_or_else(|| ParquetError::Format("PLAIN INT32 count overflow".into()))?;
            if src.len() < need {
                return Err(ParquetError::Format("truncated PLAIN INT32".into()));
            }
            let out: Vec<i32> = src[..need]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| i32::from_le_bytes(c))
                .collect();
            Ok((TypedValues::Int32(out), &src[need..]))
        }
        PhysicalType::Int64 => {
            let need = count
                .checked_mul(8)
                .ok_or_else(|| ParquetError::Format("PLAIN INT64 count overflow".into()))?;
            if src.len() < need {
                return Err(ParquetError::Format("truncated PLAIN INT64".into()));
            }
            let out: Vec<i64> = src[..need]
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&c| i64::from_le_bytes(c))
                .collect();
            Ok((TypedValues::Int64(out), &src[need..]))
        }
        PhysicalType::Float => {
            let need = count
                .checked_mul(4)
                .ok_or_else(|| ParquetError::Format("PLAIN FLOAT count overflow".into()))?;
            if src.len() < need {
                return Err(ParquetError::Format("truncated PLAIN FLOAT".into()));
            }
            let out: Vec<f32> = src[..need]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();
            Ok((TypedValues::Float(out), &src[need..]))
        }
        PhysicalType::Double => {
            let need = count
                .checked_mul(8)
                .ok_or_else(|| ParquetError::Format("PLAIN DOUBLE count overflow".into()))?;
            if src.len() < need {
                return Err(ParquetError::Format("truncated PLAIN DOUBLE".into()));
            }
            let out: Vec<f64> = src[..need]
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&c| f64::from_le_bytes(c))
                .collect();
            Ok((TypedValues::Double(out), &src[need..]))
        }
        PhysicalType::ByteArray => {
            // Every PLAIN BYTE_ARRAY entry carries a 4-byte length prefix.
            let min_need = count
                .checked_mul(4)
                .ok_or_else(|| ParquetError::Format("PLAIN BYTE_ARRAY count overflow".into()))?;
            if src.len() < min_need {
                return Err(ParquetError::Format("truncated PLAIN BYTE_ARRAY len".into()));
            }
            let mut out = Vec::with_capacity(count.min(4096));
            for _ in 0..count {
                let Some(len_bytes) = src.get(..4).and_then(|s| <[u8; 4]>::try_from(s).ok()) else {
                    return Err(ParquetError::Format("truncated PLAIN BYTE_ARRAY len".into()));
                };
                let len = u32::from_le_bytes(len_bytes) as usize;
                src = &src[4..];
                if src.len() < len {
                    return Err(ParquetError::Format("truncated PLAIN BYTE_ARRAY body".into()));
                }
                out.push(src[..len].to_vec());
                src = &src[len..];
            }
            Ok((TypedValues::ByteArray(out), src))
        }
        PhysicalType::FixedLenByteArray => {
            let flen = usize::try_from(type_length.unwrap_or(0))
                .map_err(|_| ParquetError::Format("negative type_length".into()))?;
            if flen == 0 {
                if count == 0 {
                    return Ok((TypedValues::ByteArray(Vec::new()), src));
                }
                return Err(ParquetError::Format(
                    "FIXED_LEN_BYTE_ARRAY requires positive type_length".into(),
                ));
            }
            let need = count
                .checked_mul(flen)
                .ok_or_else(|| ParquetError::Format("FIXED_LEN_BYTE_ARRAY count overflow".into()))?;
            if src.len() < need {
                return Err(ParquetError::Format("truncated FIXED_LEN_BYTE_ARRAY".into()));
            }
            let mut out = Vec::with_capacity(count.min(4096));
            for i in 0..count {
                out.push(src[i * flen..(i + 1) * flen].to_vec());
            }
            Ok((TypedValues::ByteArray(out), &src[need..]))
        }
        PhysicalType::Int96 => Err(ParquetError::Unsupported("Parquet INT96".into())),
    }
}

fn decode_delta_binary_packed(
    src: &[u8],
    expect_max: usize,
) -> Result<(Vec<i64>, usize), ParquetError> {
    let mut r = CompactReader::new(src);
    let block_size = r.read_varint_u32()? as usize;
    let miniblocks_per_block = r.read_varint_u32()? as usize;
    let total_count = r.read_varint_u32()? as usize;
    let first_value = r.read_i64()?;
    if block_size == 0
        || miniblocks_per_block == 0
        || !block_size.is_multiple_of(128)
        || !block_size.is_multiple_of(miniblocks_per_block)
    {
        return Err(ParquetError::Format("invalid DELTA_BINARY_PACKED block".into()));
    }
    if total_count > expect_max {
        return Err(ParquetError::Format(format!(
            "DELTA_BINARY_PACKED total_count {total_count} exceeds expected {expect_max}"
        )));
    }
    if total_count == 0 {
        return Ok((Vec::new(), r.pos()));
    }
    let vals_per_mini = block_size / miniblocks_per_block;

    let mut out = Vec::with_capacity(total_count.min(65536));
    out.push(first_value);
    let mut prev = first_value;

    while out.len() < total_count {
        let min_delta = r.read_i64()?;
        let bws = r.read_bytes(miniblocks_per_block)?;
        for &bw in bws {
            if out.len() >= total_count {
                break;
            }
            if bw > 64 {
                return Err(ParquetError::Format(format!(
                    "invalid DELTA_BINARY_PACKED bit width {bw}"
                )));
            }
            let total_bits = vals_per_mini
                .checked_mul(bw as usize)
                .ok_or_else(|| ParquetError::Format("DELTA_BINARY_PACKED bit count overflow".into()))?;
            let byte_len = total_bits.div_ceil(8);
            let packed = r.read_bytes(byte_len)?;
            let mask = if bw == 64 {
                u64::MAX
            } else {
                (1u64 << bw) - 1
            };
            let take = vals_per_mini.min(total_count - out.len());
            let mut bit_pos = 0usize;
            for _ in 0..take {
                let mut delta = 0u64;
                if bw > 0 {
                    let byte_idx = bit_pos / 8;
                    let bit_off = bit_pos % 8;
                    let n_bytes = ((bit_off + bw as usize).div_ceil(8)).min(9);
                    let mut acc = 0u128;
                    for k in 0..n_bytes {
                        if let Some(&b) = packed.get(byte_idx + k) {
                            acc |= (b as u128) << (k * 8);
                        }
                    }
                    delta = ((acc >> bit_off) as u64) & mask;
                }
                bit_pos += bw as usize;
                prev = prev.wrapping_add(min_delta).wrapping_add(delta as i64);
                out.push(prev);
            }
        }
    }
    Ok((out, r.pos()))
}

fn decode_delta_length_byte_array(
    src: &[u8],
    count: usize,
) -> Result<Vec<Vec<u8>>, ParquetError> {
    let (lens, used) = decode_delta_binary_packed(src, count)?;
    if lens.len() != count {
        return Err(ParquetError::Format(format!(
            "DELTA_LENGTH_BYTE_ARRAY decoded {} lengths, expected {count}",
            lens.len()
        )));
    }
    let mut data = &src[used..];
    let mut out = Vec::with_capacity(count.min(4096));
    for l in lens {
        let u = usize::try_from(l)
            .map_err(|_| ParquetError::Format("negative DELTA_LENGTH_BYTE_ARRAY len".into()))?;
        if data.len() < u {
            return Err(ParquetError::Format(
                "truncated DELTA_LENGTH_BYTE_ARRAY payload".into(),
            ));
        }
        out.push(data[..u].to_vec());
        data = &data[u..];
    }
    Ok(out)
}

fn decode_delta_byte_array(src: &[u8], count: usize) -> Result<Vec<Vec<u8>>, ParquetError> {
    let (prefixes, used_p) = decode_delta_binary_packed(src, count)?;
    if prefixes.len() != count {
        return Err(ParquetError::Format(format!(
            "DELTA_BYTE_ARRAY decoded {} prefixes, expected {count}",
            prefixes.len()
        )));
    }
    let suffixes = decode_delta_length_byte_array(&src[used_p..], count)?;
    let mut out: Vec<Vec<u8>> = Vec::with_capacity(suffixes.len());
    let mut total_bytes = 0usize;
    for (p, suf) in prefixes.into_iter().zip(suffixes) {
        let plen = usize::try_from(p)
            .map_err(|_| ParquetError::Format("negative DELTA_BYTE_ARRAY prefix".into()))?;
        let prefix_len = if plen > 0 {
            let prev = out
                .last()
                .ok_or_else(|| ParquetError::Format("DELTA_BYTE_ARRAY missing prev".into()))?;
            if plen > prev.len() {
                return Err(ParquetError::Format("DELTA_BYTE_ARRAY prefix overflow".into()));
            }
            plen
        } else {
            0
        };
        let entry_len = prefix_len
            .checked_add(suf.len())
            .ok_or_else(|| ParquetError::Format("DELTA_BYTE_ARRAY length overflow".into()))?;
        total_bytes = total_bytes
            .checked_add(entry_len)
            .filter(|&n| n <= MAX_UNCOMPRESSED_PAGE_BYTES)
            .ok_or_else(|| {
                ParquetError::Format(format!(
                    "DELTA_BYTE_ARRAY decoded size exceeds cap {MAX_UNCOMPRESSED_PAGE_BYTES}"
                ))
            })?;
        let mut cur = Vec::with_capacity(entry_len);
        if prefix_len > 0
            && let Some(prev) = out.last()
        {
            cur.extend_from_slice(&prev[..prefix_len]);
        }
        cur.extend_from_slice(&suf);
        out.push(cur);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;
    use crate::compact::{CompactType, CompactWriter};
    use crate::{
        FooterParse, PARQUET_MAGIC, Repetition, decode_row_group_leaves_from_slice,
        parse_footer_from_tail,
    };

    fn encode_uleb128(mut v: u32, dst: &mut Vec<u8>) {
        loop {
            let mut b = (v & 0x7f) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            dst.push(b);
            if v == 0 {
                break;
            }
        }
    }

    fn encode_zigzag_i64(v: i64, dst: &mut Vec<u8>) {
        let mut zz = ((v << 1) ^ (v >> 63)) as u64;
        loop {
            let mut b = (zz & 0x7f) as u8;
            zz >>= 7;
            if zz != 0 {
                b |= 0x80;
            }
            dst.push(b);
            if zz == 0 {
                break;
            }
        }
    }

    struct SinglePageSpec {
        rg_num_rows: i64,
        col_num_values: i64,
        page_num_values: i32,
        repetition: Repetition,
        physical_type: PhysicalType,
        type_length: Option<i32>,
        encoding: Encoding,
    }

    /// Build a minimal single-column Parquet file with custom row-group/column/page counts,
    /// schema metadata, encoding, and raw page payload.
    fn build_single_page_parquet(spec: SinglePageSpec, page_raw: &[u8]) -> Vec<u8> {
        let SinglePageSpec {
            rg_num_rows,
            col_num_values,
            page_num_values,
            repetition,
            physical_type,
            type_length,
            encoding,
        } = spec;
        let mut file = Vec::from(*PARQUET_MAGIC);
        let data_off = file.len() as i64;

        let mut dp_hdr = CompactWriter::new();
        let mut l = 0i16;
        dp_hdr.write_i32_field(&mut l, 1, 0); // DATA_PAGE
        dp_hdr.write_i32_field(&mut l, 2, page_raw.len() as i32);
        dp_hdr.write_i32_field(&mut l, 3, page_raw.len() as i32);
        dp_hdr.write_field_hdr(&mut l, 5, CompactType::Struct);
        let mut dh = 0i16;
        dp_hdr.write_i32_field(&mut dh, 1, page_num_values);
        dp_hdr.write_i32_field(&mut dh, 2, encoding as i32);
        dp_hdr.write_i32_field(&mut dh, 3, Encoding::Rle as i32);
        dp_hdr.write_i32_field(&mut dh, 4, Encoding::Rle as i32);
        dp_hdr.write_stop();
        dp_hdr.write_stop();
        file.extend_from_slice(&dp_hdr.buf);
        file.extend_from_slice(page_raw);
        let total_comp = file.len() as i64 - data_off;

        let mut fmd = CompactWriter::new();
        let mut fl = 0i16;
        fmd.write_i32_field(&mut fl, 1, 2);
        fmd.write_field_hdr(&mut fl, 2, CompactType::List);
        fmd.write_list_header(CompactType::Struct, 2);
        // root
        let mut sl = 0i16;
        fmd.write_str_field(&mut sl, 4, "schema");
        fmd.write_i32_field(&mut sl, 5, 1);
        fmd.write_stop();
        // geometry column
        let mut sl = 0i16;
        fmd.write_i32_field(&mut sl, 1, physical_type as i32);
        if let Some(tlen) = type_length {
            fmd.write_i32_field(&mut sl, 2, tlen);
        }
        fmd.write_i32_field(&mut sl, 3, repetition as i32);
        fmd.write_str_field(&mut sl, 4, "geometry");
        fmd.write_stop();

        fmd.write_i64_field(&mut fl, 3, rg_num_rows);
        fmd.write_field_hdr(&mut fl, 4, CompactType::List);
        fmd.write_list_header(CompactType::Struct, 1);
        let mut rl = 0i16;
        fmd.write_field_hdr(&mut rl, 1, CompactType::List);
        fmd.write_list_header(CompactType::Struct, 1);
        let mut cc = 0i16;
        fmd.write_i64_field(&mut cc, 2, data_off);
        fmd.write_field_hdr(&mut cc, 3, CompactType::Struct);
        let mut cm = 0i16;
        fmd.write_i32_field(&mut cm, 1, physical_type as i32);
        fmd.write_field_hdr(&mut cm, 2, CompactType::List);
        fmd.write_list_header(CompactType::I32, 1);
        fmd.write_i32(encoding as i32);
        fmd.write_field_hdr(&mut cm, 3, CompactType::List);
        fmd.write_list_header(CompactType::Binary, 1);
        fmd.write_binary(b"geometry");
        fmd.write_i32_field(&mut cm, 4, CompressionCodec::Uncompressed as i32);
        fmd.write_i64_field(&mut cm, 5, col_num_values);
        fmd.write_i64_field(&mut cm, 6, total_comp);
        fmd.write_i64_field(&mut cm, 7, total_comp);
        fmd.write_i64_field(&mut cm, 9, data_off);
        fmd.write_stop();
        fmd.write_stop();
        fmd.write_i64_field(&mut rl, 2, total_comp);
        fmd.write_i64_field(&mut rl, 3, rg_num_rows);
        fmd.write_stop();
        fmd.write_stop();

        let meta_bytes = fmd.buf;
        file.extend_from_slice(&meta_bytes);
        file.extend_from_slice(&(meta_bytes.len() as u32).to_le_bytes());
        file.extend_from_slice(PARQUET_MAGIC);
        file
    }

    #[test]
    fn rejects_tiny_parquet_with_huge_page_num_values_and_rle_repeat_run() {
        // Issue #1180: ~252-byte Parquet file with OPTIONAL BYTE_ARRAY column, huge page
        // num_values, and a single RLE repeat run of 1s (all non-null) with 0 value bytes.
        for &(rg_rows, col_vals, page_vals) in &[
            (1i64, 1i64, 1i32 << 27),             // page > column chunk remaining
            (1i64 << 27, 1i64 << 27, 1i32 << 27), // all declared 2^27 (> cap)
            (1i64 << 20, 1i64 << 20, 1i32 << 20), // within MAX_PAGE_VALUES, caught by payload cap
            (1i64, 10i64, 10i32),                 // non-repeated col_num_values > rg.num_rows
        ] {
            let mut rle = Vec::new();
            encode_uleb128((page_vals as u32) << 1, &mut rle); // repeat run of `page_vals`
            rle.push(1u8); // def_level = 1 (non-null)

            let mut page_raw = Vec::new();
            page_raw.extend_from_slice(&(rle.len() as u32).to_le_bytes());
            page_raw.extend_from_slice(&rle);

            let file = build_single_page_parquet(
                SinglePageSpec {
                    rg_num_rows: rg_rows,
                    col_num_values: col_vals,
                    page_num_values: page_vals,
                    repetition: Repetition::Optional,
                    physical_type: PhysicalType::ByteArray,
                    type_length: None,
                    encoding: Encoding::Plain,
                },
                &page_raw,
            );
            assert!(file.len() < 300, "crafted file should stay tiny, got {}", file.len());

            let FooterParse::Complete(meta) =
                parse_footer_from_tail(&file, file.len() as u64).unwrap()
            else {
                panic!("expected complete footer");
            };
            let start = Instant::now();
            let err = decode_row_group_leaves_from_slice(&meta, 0, &file, &[0]).unwrap_err();
            assert!(
                matches!(err, ParquetError::Format(_)),
                "expected Format error for ({rg_rows}, {col_vals}, {page_vals}), got {err:?}"
            );
            assert!(start.elapsed() < Duration::from_millis(50));
        }
    }

    #[test]
    fn rejects_required_page_with_huge_num_values_and_rle_bit_width_zero() {
        // Required column (no definition levels): must fail before allocating `def_levels`.
        for page_vals in [1i32 << 20, 1i32 << 27, i32::MAX] {
            let file = build_single_page_parquet(
                SinglePageSpec {
                    rg_num_rows: page_vals as i64,
                    col_num_values: page_vals as i64,
                    page_num_values: page_vals,
                    repetition: Repetition::Required,
                    physical_type: PhysicalType::ByteArray,
                    type_length: None,
                    encoding: Encoding::Plain,
                },
                &[],
            );
            let FooterParse::Complete(meta) =
                parse_footer_from_tail(&file, file.len() as u64).unwrap()
            else {
                panic!("expected complete footer");
            };
            let start = Instant::now();
            let err = decode_row_group_leaves_from_slice(&meta, 0, &file, &[0]).unwrap_err();
            assert!(matches!(err, ParquetError::Format(_)));
            assert!(start.elapsed() < Duration::from_millis(50));
        }

        // Direct decode_rle_hybrid with bit_width == 0 above MAX_PAGE_VALUES must fail.
        let err = decode_rle_hybrid(&[], 0, 1 << 27).unwrap_err();
        assert!(matches!(err, ParquetError::Format(_)));
    }

    #[test]
    fn rejects_delta_binary_packed_huge_total_count_and_invalid_headers() {
        // Crafted DELTA_BINARY_PACKED stream with total_count = u32::MAX and miniblock bit width 0.
        let mut delta = Vec::new();
        encode_uleb128(128, &mut delta); // block_size = 128
        encode_uleb128(4, &mut delta); // miniblocks_per_block = 4
        encode_uleb128(u32::MAX, &mut delta); // total_count = u32::MAX (32 GiB of i64 if unchecked)
        encode_zigzag_i64(0, &mut delta); // first_value = 0
        encode_zigzag_i64(0, &mut delta); // min_delta = 0
        delta.extend_from_slice(&[0, 0, 0, 0]); // 4 miniblocks with bit width 0

        let start = Instant::now();
        let err = decode_delta_binary_packed(&delta, 10).unwrap_err();
        assert!(matches!(err, ParquetError::Format(_)));
        assert!(err.to_string().contains("exceeds expected"));
        assert!(start.elapsed() < Duration::from_millis(50));

        // Same payload inside a tiny Parquet file must fail cleanly without allocating.
        let file = build_single_page_parquet(
            SinglePageSpec {
                rg_num_rows: 10,
                col_num_values: 10,
                page_num_values: 10,
                repetition: Repetition::Required,
                physical_type: PhysicalType::Int64,
                type_length: None,
                encoding: Encoding::DeltaBinaryPacked,
            },
            &delta,
        );
        let FooterParse::Complete(meta) =
            parse_footer_from_tail(&file, file.len() as u64).unwrap()
        else {
            panic!("expected complete footer");
        };
        let err = decode_row_group_leaves_from_slice(&meta, 0, &file, &[0]).unwrap_err();
        assert!(matches!(err, ParquetError::Format(_)));

        // Invalid block_size (not multiple of 128, or not divisible by miniblocks_per_block, or 0)
        for &(bs, mb) in &[(0u32, 4u32), (128, 0), (64, 2), (129, 3), (128, 3)] {
            let mut bad = Vec::new();
            encode_uleb128(bs, &mut bad);
            encode_uleb128(mb, &mut bad);
            encode_uleb128(2, &mut bad);
            encode_zigzag_i64(0, &mut bad);
            let err = decode_delta_binary_packed(&bad, 10).unwrap_err();
            assert!(matches!(err, ParquetError::Format(_)));
        }

        // Invalid miniblock bit width > 64 must return Format error (no shift panic)
        let mut bad_bw = Vec::new();
        encode_uleb128(128, &mut bad_bw);
        encode_uleb128(4, &mut bad_bw);
        encode_uleb128(2, &mut bad_bw);
        encode_zigzag_i64(0, &mut bad_bw);
        encode_zigzag_i64(0, &mut bad_bw);
        bad_bw.extend_from_slice(&[65, 0, 0, 0]);
        let err = decode_delta_binary_packed(&bad_bw, 10).unwrap_err();
        assert!(matches!(err, ParquetError::Format(_)));

        // Valid DELTA_BINARY_PACKED round-trip: [10, 12, 14, 16, 18] (constant delta +2, bw = 0)
        let mut valid = Vec::new();
        encode_uleb128(128, &mut valid);
        encode_uleb128(4, &mut valid);
        encode_uleb128(5, &mut valid);
        encode_zigzag_i64(10, &mut valid);
        encode_zigzag_i64(2, &mut valid); // min_delta = 2
        valid.extend_from_slice(&[0, 0, 0, 0]);
        let (vals, used) = decode_delta_binary_packed(&valid, 5).unwrap();
        assert_eq!(vals, vec![10, 12, 14, 16, 18]);
        assert_eq!(used, valid.len());
    }

    #[test]
    fn rejects_delta_byte_array_prefix_overflow_before_allocation() {
        // Issue #1180 comment: `plen` from DELTA_BINARY_PACKED must be validated against
        // `prev.len()` BEFORE `Vec::with_capacity(plen + suf.len())`.
        let mut buf = Vec::new();
        // prefixes: [0, 1_000_000_000_000_000] (min_delta = 10^15, bw = 0)
        encode_uleb128(128, &mut buf);
        encode_uleb128(4, &mut buf);
        encode_uleb128(2, &mut buf);
        encode_zigzag_i64(0, &mut buf);
        encode_zigzag_i64(1_000_000_000_000_000, &mut buf);
        buf.extend_from_slice(&[0, 0, 0, 0]);
        // suffixes: lengths [1, 1] + bytes "ab"
        encode_uleb128(128, &mut buf);
        encode_uleb128(4, &mut buf);
        encode_uleb128(2, &mut buf);
        encode_zigzag_i64(1, &mut buf);
        encode_zigzag_i64(0, &mut buf);
        buf.extend_from_slice(&[0, 0, 0, 0]);
        buf.extend_from_slice(b"ab");

        let err = decode_delta_byte_array(&buf, 2).unwrap_err();
        assert!(matches!(err, ParquetError::Format(_)));
        assert!(err.to_string().contains("prefix overflow"));
    }

    #[test]
    fn rejects_plain_byte_array_and_fixed_len_oversized_counts() {
        // Issue #1180 comment: dictionary / plain BYTE_ARRAY and FIXED_LEN_BYTE_ARRAY
        // must validate count against payload bytes (and reject flen == 0) before allocating.
        let err = decode_plain_values(PhysicalType::ByteArray, None, &[0u8; 16], 1_000_000)
            .unwrap_err();
        assert!(matches!(err, ParquetError::Format(_)));

        // FIXED_LEN_BYTE_ARRAY with type_length = None or Some(0) and count > 0
        for tlen in [None, Some(0)] {
            let err =
                decode_plain_values(PhysicalType::FixedLenByteArray, tlen, &[0u8; 16], 1_000_000)
                    .unwrap_err();
            assert!(matches!(err, ParquetError::Format(_)));
        }

        // FIXED_LEN_BYTE_ARRAY with valid type_length but truncated payload
        let err =
            decode_plain_values(PhysicalType::FixedLenByteArray, Some(16), &[0u8; 16], 1_000_000)
                .unwrap_err();
        assert!(matches!(err, ParquetError::Format(_)));
    }

    #[test]
    fn cumulative_dict_byte_array_cap_and_uncompressed_len_check_1688() {
        let dict = TypedValues::ByteArray(vec![b"abcdefgh".to_vec()]);
        let mut out = TypedValues::ByteArray(Vec::new());
        let mut decoded_bytes = 0usize;
        let entry_cost = 8 + std::mem::size_of::<Vec<u8>>();
        let cap = entry_cost + 4;
        // First page fits within cap.
        out.extend_from_dict(&dict, &[0], &mut decoded_bytes, cap)
            .expect("first page fits cap");
        assert_eq!(decoded_bytes, entry_cost);
        // Second page individually fits cap, but cumulative 2 * entry_cost > cap must fail.
        let err = out
            .extend_from_dict(&dict, &[0], &mut decoded_bytes, cap)
            .unwrap_err();
        assert!(err.to_string().contains("exceed cap"));

        // Uncompressed page whose actual length != declared uncompressed_len must fail.
        let err = decompress_page(CompressionCodec::Uncompressed, &[1, 2, 3, 4], 2).unwrap_err();
        assert!(err.to_string().contains("does not match declared"));

        // Scalar cardinality rejects 1 decoded slot when row_group_num_rows == 2.
        let leaf = LeafColumn {
            leaf_index: 0,
            path: vec!["x".into()],
            physical_type: PhysicalType::Int32,
            type_length: None,
            converted_type: None,
            logical_type: None,
            max_def_level: 0,
            max_rep_level: 0,
        };
        let short = DecodedColumn {
            max_def_level: 0,
            max_rep_level: 0,
            def_levels: vec![0],
            rep_levels: Vec::new(),
            values: TypedValues::Int32(vec![42]),
        };
        let err = validate_scalar_cardinality(&leaf, &short, 2).unwrap_err();
        assert!(err.to_string().contains("decoded 1 slots, expected 2 rows"));
    }
}
