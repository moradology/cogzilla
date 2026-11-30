//! Parquet page decompression and value decoders (`PLAIN`, `RLE_DICTIONARY`, `RLE`,
//! `DELTA_BINARY_PACKED`, `DELTA_LENGTH_BYTE_ARRAY`, `DELTA_BYTE_ARRAY`).

use crate::ParquetError;
use crate::compact::CompactReader;
use crate::metadata::{
    ColumnMetaData, CompressionCodec, Encoding, LeafColumn, PageHeaderKind, PhysicalType,
    read_page_header,
};

pub const MAX_UNCOMPRESSED_PAGE_BYTES: usize = 64 * 1024 * 1024;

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

    fn extend_from_dict(&mut self, dict: &TypedValues, indices: &[u32]) -> Result<(), ParquetError> {
        match (self, dict) {
            (Self::Boolean(dst), Self::Boolean(d)) => {
                for &i in indices {
                    dst.push(*d.get(i as usize).ok_or_else(|| dict_oob(i, d.len()))?);
                }
            }
            (Self::Int32(dst), Self::Int32(d)) => {
                for &i in indices {
                    dst.push(*d.get(i as usize).ok_or_else(|| dict_oob(i, d.len()))?);
                }
            }
            (Self::Int64(dst), Self::Int64(d)) => {
                for &i in indices {
                    dst.push(*d.get(i as usize).ok_or_else(|| dict_oob(i, d.len()))?);
                }
            }
            (Self::Float(dst), Self::Float(d)) => {
                for &i in indices {
                    dst.push(*d.get(i as usize).ok_or_else(|| dict_oob(i, d.len()))?);
                }
            }
            (Self::Double(dst), Self::Double(d)) => {
                for &i in indices {
                    dst.push(*d.get(i as usize).ok_or_else(|| dict_oob(i, d.len()))?);
                }
            }
            (Self::ByteArray(dst), Self::ByteArray(d)) => {
                for &i in indices {
                    dst.push(
                        d.get(i as usize)
                            .ok_or_else(|| dict_oob(i, d.len()))?
                            .clone(),
                    );
                }
            }
            _ => return Err(ParquetError::Format("dictionary type mismatch".into())),
        }
        Ok(())
    }

    fn append(&mut self, other: TypedValues) -> Result<(), ParquetError> {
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
    pub fn into_flat_strings(self) -> Result<Vec<Option<String>>, ParquetError> {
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
    let mut dict: Option<TypedValues> = None;
    let mut def_levels = Vec::new();
    let mut rep_levels = Vec::new();
    let mut values = TypedValues::new_empty(leaf.physical_type)?;

    let mut pos = 0usize;
    let total_target = col_meta.num_values.max(0) as usize;

    while pos < chunk_bytes.len() && (def_levels.len() < total_target || dict.is_none() && col_meta.dictionary_page_offset.is_some()) {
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
                let raw = decompress_page(
                    col_meta.codec,
                    compressed_slice,
                    hdr.uncompressed_page_size,
                )?;
                let mut cur = raw.as_slice();
                let page_reps = if leaf.max_rep_level > 0 {
                    let (levels, rest) =
                        read_v1_levels(cur, bits_required(leaf.max_rep_level), num_values)?;
                    cur = rest;
                    levels
                } else {
                    Vec::new()
                };
                let page_defs = if leaf.max_def_level > 0 {
                    let (levels, rest) =
                        read_v1_levels(cur, bits_required(leaf.max_def_level), num_values)?;
                    cur = rest;
                    levels
                } else {
                    vec![0u16; num_values]
                };

                let non_null = page_defs
                    .iter()
                    .filter(|&&d| d == leaf.max_def_level)
                    .count();

                decode_page_values(
                    leaf,
                    encoding,
                    cur,
                    non_null,
                    dict.as_ref(),
                    &mut values,
                )?;

                def_levels.extend_from_slice(&page_defs);
                if leaf.max_rep_level > 0 {
                    rep_levels.extend_from_slice(&page_reps);
                }
            }
            PageHeaderKind::DataV2 {
                num_values,
                encoding,
                def_levels_byte_len,
                rep_levels_byte_len,
                is_compressed,
            } => {
                let lvl_end = rep_levels_byte_len
                    .checked_add(def_levels_byte_len)
                    .filter(|&e| e <= compressed_slice.len())
                    .ok_or_else(|| ParquetError::Format("truncated DataPageV2 levels".into()))?;
                let rep_bytes = &compressed_slice[..rep_levels_byte_len];
                let def_bytes = &compressed_slice[rep_levels_byte_len..lvl_end];
                let val_compressed = &compressed_slice[lvl_end..];

                let page_reps = if leaf.max_rep_level > 0 {
                    decode_rle_hybrid(rep_bytes, bits_required(leaf.max_rep_level), num_values)?
                        .into_iter()
                        .map(|v| v as u16)
                        .collect()
                } else {
                    Vec::new()
                };
                let page_defs: Vec<u16> = if leaf.max_def_level > 0 {
                    decode_rle_hybrid(def_bytes, bits_required(leaf.max_def_level), num_values)?
                        .into_iter()
                        .map(|v| v as u16)
                        .collect()
                } else {
                    vec![0u16; num_values]
                };

                let expected_vals = hdr
                    .uncompressed_page_size
                    .saturating_sub(rep_levels_byte_len + def_levels_byte_len);
                let val_raw = if is_compressed {
                    decompress_page(col_meta.codec, val_compressed, expected_vals)?
                } else {
                    val_compressed.to_vec()
                };

                let non_null = page_defs
                    .iter()
                    .filter(|&&d| d == leaf.max_def_level)
                    .count();
                decode_page_values(
                    leaf,
                    encoding,
                    &val_raw,
                    non_null,
                    dict.as_ref(),
                    &mut values,
                )?;

                def_levels.extend_from_slice(&page_defs);
                if leaf.max_rep_level > 0 {
                    rep_levels.extend_from_slice(&page_reps);
                }
            }
            PageHeaderKind::Other => {}
        }

        if def_levels.len() >= total_target && total_target > 0 {
            break;
        }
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
        CompressionCodec::Uncompressed => Ok(src.to_vec()),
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

fn decode_page_values(
    leaf: &LeafColumn,
    encoding: Encoding,
    src: &[u8],
    non_null: usize,
    dict: Option<&TypedValues>,
    out: &mut TypedValues,
) -> Result<(), ParquetError> {
    if non_null == 0 {
        return Ok(());
    }
    match encoding {
        Encoding::Plain => {
            let (vals, _) =
                decode_plain_values(leaf.physical_type, leaf.type_length, src, non_null)?;
            out.append(vals)
        }
        Encoding::RleDictionary | Encoding::PlainDictionary => {
            let dict_vals = dict.ok_or_else(|| {
                ParquetError::Format("dictionary-encoded page without dictionary page".into())
            })?;
            let bit_width = *src
                .first()
                .ok_or_else(|| ParquetError::Format("empty RLE dictionary page".into()))?;
            let indices = decode_rle_hybrid(&src[1..], bit_width, non_null)?;
            out.extend_from_dict(dict_vals, &indices)
        }
        Encoding::Rle => {
            if leaf.physical_type != PhysicalType::Boolean {
                return Err(ParquetError::Unsupported(format!(
                    "RLE encoding for non-boolean {:?}",
                    leaf.physical_type
                )));
            }
            let (raw_bools, _) = read_v1_levels(src, 1, non_null)?;
            let TypedValues::Boolean(dst) = out else {
                unreachable!();
            };
            dst.extend(raw_bools.into_iter().map(|v| v != 0));
            Ok(())
        }
        Encoding::DeltaBinaryPacked => match leaf.physical_type {
            PhysicalType::Int32 => {
                let (vals, _) = decode_delta_binary_packed(src, non_null)?;
                let TypedValues::Int32(dst) = out else {
                    unreachable!();
                };
                dst.extend(vals.into_iter().map(|v| v as i32));
                Ok(())
            }
            PhysicalType::Int64 => {
                let (vals, _) = decode_delta_binary_packed(src, non_null)?;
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
            out.append(TypedValues::ByteArray(vals))
        }
        Encoding::DeltaByteArray => {
            let vals = decode_delta_byte_array(src, non_null)?;
            out.append(TypedValues::ByteArray(vals))
        }
        other => Err(ParquetError::Unsupported(format!(
            "Parquet value encoding {other:?}"
        ))),
    }
}

fn read_v1_levels(
    src: &[u8],
    bit_width: u8,
    num_values: usize,
) -> Result<(Vec<u16>, &[u8]), ParquetError> {
    let Some(len_bytes) = src.get(..4).and_then(|s| <[u8; 4]>::try_from(s).ok()) else {
        return Err(ParquetError::Format("truncated RLE level length".into()));
    };
    let byte_len = u32::from_le_bytes(len_bytes) as usize;
    let end = 4usize
        .checked_add(byte_len)
        .filter(|&e| e <= src.len())
        .ok_or_else(|| ParquetError::Format("truncated RLE level payload".into()))?;
    let levels = decode_rle_hybrid(&src[4..end], bit_width, num_values)?
        .into_iter()
        .map(|v| v as u16)
        .collect();
    Ok((levels, &src[end..]))
}

/// Parquet RLE/Bit-Packed hybrid decoder.
pub fn decode_rle_hybrid(
    mut src: &[u8],
    bit_width: u8,
    num_values: usize,
) -> Result<Vec<u32>, ParquetError> {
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
            let need = count * 4;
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
            let need = count * 8;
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
            let need = count * 4;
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
            let need = count * 8;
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
            let need = count * flen;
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
    if block_size == 0 || miniblocks_per_block == 0 {
        return Err(ParquetError::Format("invalid DELTA_BINARY_PACKED block".into()));
    }
    let vals_per_mini = block_size / miniblocks_per_block;

    let mut out = Vec::with_capacity(total_count.min(expect_max));
    out.push(first_value);
    let mut prev = first_value;

    while out.len() < total_count {
        let min_delta = r.read_i64()?;
        let bws = r.read_bytes(miniblocks_per_block)?.to_vec();
        for bw in bws {
            let byte_len = (vals_per_mini * bw as usize).div_ceil(8);
            let packed = r.read_bytes(byte_len)?;
            let mask = if bw == 64 {
                u64::MAX
            } else {
                (1u64 << bw) - 1
            };
            let mut bit_pos = 0usize;
            for _ in 0..vals_per_mini {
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
                if out.len() < total_count {
                    prev = prev.wrapping_add(min_delta).wrapping_add(delta as i64);
                    out.push(prev);
                }
            }
        }
    }
    out.truncate(expect_max);
    Ok((out, r.pos()))
}

fn decode_delta_length_byte_array(
    src: &[u8],
    count: usize,
) -> Result<Vec<Vec<u8>>, ParquetError> {
    let (lens, used) = decode_delta_binary_packed(src, count)?;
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
    let suffixes = decode_delta_length_byte_array(&src[used_p..], count)?;
    let mut out: Vec<Vec<u8>> = Vec::with_capacity(suffixes.len());
    for (p, suf) in prefixes.into_iter().zip(suffixes) {
        let plen = usize::try_from(p)
            .map_err(|_| ParquetError::Format("negative DELTA_BYTE_ARRAY prefix".into()))?;
        let mut cur = Vec::with_capacity(plen + suf.len());
        if plen > 0 {
            let prev = out
                .last()
                .ok_or_else(|| ParquetError::Format("DELTA_BYTE_ARRAY missing prev".into()))?;
            if plen > prev.len() {
                return Err(ParquetError::Format("DELTA_BYTE_ARRAY prefix overflow".into()));
            }
            cur.extend_from_slice(&prev[..plen]);
        }
        cur.extend_from_slice(&suf);
        out.push(cur);
    }
    Ok(out)
}
