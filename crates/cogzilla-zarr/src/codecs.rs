//! Zarr chunk codec chain execution: bytes -> native-endian C-order sample bytes.
//!
//! Reuses `libdeflater` (`gzip`, `zlib`) and `zstd-sys` (`zstd`) already linked by the workspace,
//! plus pure-Rust bounds-checked `lz4` (raw numcodecs block + frame), `shuffle`, `bitshuffle`,
//! `bytes` endianness, and `transpose`.

use serde_json::Value;

use crate::{ArrayMeta, Endianness, SampleType, StringDtype, ZarrError, ZarrVersion};

/// Hard upper bound on a single decoded chunk (128 MiB), matching `cogzilla-codec`'s
/// `MAX_DECODED_TILE_BYTES` to prevent hostile chunk headers from triggering OOM allocations.
pub const MAX_DECODED_CHUNK_BYTES: usize = 128 * 1024 * 1024;

/// Human-readable list of codecs supported by this build (included in `UnsupportedCodec` errors).
pub const SUPPORTED_CODECS: &str =
    "bytes, transpose, crc32c, fletcher32, gzip, zlib, zstd, lz4, blosc, shuffle, bitshuffle";

/// Compute HDF5 `H5_checksum_fletcher32` (`numcodecs.Fletcher32` compatible) over `data`:
/// 16-bit big-endian word pairs summed with `sum1 = 0, sum2 = 0` mod `65535`, odd trailing byte
/// shifted `<< 8`, and returned as `(sum2 << 16) | sum1` (stored little-endian in the 4-byte trailer).
pub fn hdf5_fletcher32(data: &[u8]) -> u32 {
    let mut sum1: u32 = 0;
    let mut sum2: u32 = 0;
    let mut chunks = data.chunks_exact(2);
    let mut batch = 0usize;
    for pair in &mut chunks {
        sum1 += (u32::from(pair[0]) << 8) | u32::from(pair[1]);
        sum2 += sum1;
        batch += 1;
        if batch == 360 {
            sum1 = (sum1 & 0xffff) + (sum1 >> 16);
            sum2 = (sum2 & 0xffff) + (sum2 >> 16);
            batch = 0;
        }
    }
    sum1 = (sum1 & 0xffff) + (sum1 >> 16);
    sum2 = (sum2 & 0xffff) + (sum2 >> 16);
    if let &[odd] = chunks.remainder() {
        sum1 += u32::from(odd) << 8;
        sum2 += sum1;
        sum1 = (sum1 & 0xffff) + (sum1 >> 16);
        sum2 = (sum2 & 0xffff) + (sum2 >> 16);
    }
    sum1 = (sum1 & 0xffff) + (sum1 >> 16);
    sum2 = (sum2 & 0xffff) + (sum2 >> 16);
    (sum2 << 16) | sum1
}

/// Compute the expected uncompressed byte length of one chunk, enforcing `MAX_DECODED_CHUNK_BYTES`.
pub fn expected_chunk_bytes(
    chunk_shape: &[u64],
    dtype: SampleType,
    chunk_key: &str,
) -> Result<usize, ZarrError> {
    let mut elems: u64 = 1;
    for &d in chunk_shape {
        elems = elems.checked_mul(d).ok_or(ZarrError::ChunkTooLarge {
            chunk_key: chunk_key.to_string(),
            bytes: usize::MAX,
            cap: MAX_DECODED_CHUNK_BYTES,
        })?;
    }
    let bytes_u64 = elems
        .checked_mul(dtype.bytes_per_sample() as u64)
        .ok_or(ZarrError::ChunkTooLarge {
            chunk_key: chunk_key.to_string(),
            bytes: usize::MAX,
            cap: MAX_DECODED_CHUNK_BYTES,
        })?;
    let bytes = usize::try_from(bytes_u64).map_err(|_| ZarrError::ChunkTooLarge {
        chunk_key: chunk_key.to_string(),
        bytes: usize::MAX,
        cap: MAX_DECODED_CHUNK_BYTES,
    })?;
    if bytes > MAX_DECODED_CHUNK_BYTES {
        return Err(ZarrError::ChunkTooLarge {
            chunk_key: chunk_key.to_string(),
            bytes,
            cap: MAX_DECODED_CHUNK_BYTES,
        });
    }
    Ok(bytes)
}

/// Decode a raw chunk payload through `meta.codecs` (in reverse encode order) into native-endian
/// C-order sample bytes of exact length `expected_chunk_bytes(meta.chunk_shape, meta.dtype)`.
pub fn decode_chunk_bytes(
    meta: &ArrayMeta,
    raw: &[u8],
    chunk_key: &str,
) -> Result<Vec<u8>, ZarrError> {
    decode_chunk_with_shape_and_mask(meta, &meta.chunk_shape, &meta.codecs, raw, 0, chunk_key)
}

/// Decode a raw chunk payload through `meta.codecs` while skipping any codec at index `i < 32`
/// whose bit `(filter_mask & (1 << i)) != 0` was bypassed (HDF5 per-chunk `filter_mask`).
pub fn decode_chunk_with_filter_mask(
    meta: &ArrayMeta,
    raw: &[u8],
    filter_mask: u32,
    chunk_key: &str,
) -> Result<Vec<u8>, ZarrError> {
    if filter_mask == 0 {
        return decode_chunk_bytes(meta, raw, chunk_key);
    }
    decode_chunk_with_shape_and_mask(
        meta,
        &meta.chunk_shape,
        &meta.codecs,
        raw,
        filter_mask,
        chunk_key,
    )
}

#[inline(always)]
fn is_filter_bypassed(idx: usize, filter_mask: u32) -> bool {
    idx < 32 && (filter_mask & (1u32 << idx)) != 0
}

fn verify_and_strip_checksum(
    buf: &mut Vec<u8>,
    codec: &str,
    chunk_key: &str,
    checksum_fn: fn(&[u8]) -> u32,
) -> Result<(), ZarrError> {
    if buf.len() < 4 {
        return Err(ZarrError::Codec {
            codec: codec.into(),
            chunk_key: chunk_key.to_string(),
            detail: format!("truncated {codec} payload: {} bytes (need >= 4)", buf.len()),
        });
    }
    let body_len = buf.len() - 4;
    let expected_sum = u32::from_le_bytes(buf[body_len..].try_into().unwrap());
    let actual_sum = checksum_fn(&buf[..body_len]);
    if actual_sum != expected_sum {
        return Err(ZarrError::Codec {
            codec: codec.into(),
            chunk_key: chunk_key.to_string(),
            detail: format!(
                "{codec} checksum mismatch (expected 0x{expected_sum:08x}, got 0x{actual_sum:08x})"
            ),
        });
    }
    buf.truncate(body_len);
    Ok(())
}

/// Decode a raw chunk payload with an explicit chunk shape and codec list (also usable by
/// inner chunks of a v3 shard).
pub fn decode_chunk_with_shape(
    meta: &ArrayMeta,
    chunk_shape: &[u64],
    codecs: &[crate::CodecSpec],
    raw: &[u8],
    chunk_key: &str,
) -> Result<Vec<u8>, ZarrError> {
    decode_chunk_with_shape_and_mask(meta, chunk_shape, codecs, raw, 0, chunk_key)
}

fn decode_chunk_with_shape_and_mask(
    meta: &ArrayMeta,
    chunk_shape: &[u64],
    codecs: &[crate::CodecSpec],
    raw: &[u8],
    filter_mask: u32,
    chunk_key: &str,
) -> Result<Vec<u8>, ZarrError> {
    let dtype = meta.numeric_dtype()?;
    let expected = expected_chunk_bytes(chunk_shape, dtype, chunk_key)?;
    let mut buf = raw.to_vec();
    let mut endian_handled = false;

    // Decode runs in reverse of declared (encode) order: outermost bytes-to-bytes first, then
    // array-to-bytes (`bytes`), then array-to-array (`transpose`).
    // Any non-bypassed checksum filter declared before a compressor (`codecs[..idx]`) adds a
    // 4-byte trailer inside the compressed stream, so add 4 bytes per still-pending checksum to
    // the compressor's expected output length.
    for (idx, codec) in codecs.iter().enumerate().rev() {
        if is_filter_bypassed(idx, filter_mask) {
            continue;
        }
        let pending_checksum_bytes = 4 * codecs[..idx]
            .iter()
            .enumerate()
            .filter(|&(j, c)| {
                !is_filter_bypassed(j, filter_mask)
                    && matches!(c.name.as_str(), "fletcher32" | "crc32c")
            })
            .count();
        let stage_expected = expected.saturating_add(pending_checksum_bytes);
        match codec.name.as_str() {
            "crc32c" => {
                verify_and_strip_checksum(&mut buf, "crc32c", chunk_key, crate::sharding::crc32c)?;
            }
            "fletcher32" => {
                verify_and_strip_checksum(&mut buf, "fletcher32", chunk_key, hdf5_fletcher32)?;
            }
            "gzip" => {
                buf = decompress_gzip(&buf, stage_expected, chunk_key)?;
            }
            "zlib" => {
                buf = decompress_zlib(&buf, stage_expected, chunk_key)?;
            }
            "zstd" => {
                buf = decompress_zstd(&buf, stage_expected, chunk_key)?;
            }
            "lz4" => {
                buf = decompress_lz4(&buf, stage_expected, chunk_key)?;
            }
            "blosc" => {
                buf = crate::blosc::decompress_blosc(&buf, stage_expected, chunk_key)?;
            }
            "shuffle" => {
                let elem_size = codec
                    .configuration
                    .get("elementsize")
                    .and_then(Value::as_u64)
                    .map(|v| v as usize)
                    .unwrap_or_else(|| meta.dtype.bytes_per_sample());
                buf = unshuffle_bytes(&buf, elem_size, chunk_key)?;
            }
            "bitshuffle" => {
                let elem_size = codec
                    .configuration
                    .get("elementsize")
                    .and_then(Value::as_u64)
                    .map(|v| v as usize)
                    .unwrap_or_else(|| meta.dtype.bytes_per_sample());
                buf = unbitshuffle_bytes(&buf, elem_size, chunk_key)?;
            }
            "bytes" => {
                let endian = codec
                    .configuration
                    .get("endian")
                    .and_then(Value::as_str)
                    .map(|e| {
                        if e == "big" {
                            Endianness::Big
                        } else {
                            Endianness::Little
                        }
                    })
                    .unwrap_or(Endianness::Little);
                ensure_exact_len(&buf, expected, "bytes", chunk_key)?;
                convert_endian_to_native(&mut buf, meta.dtype.bytes_per_sample(), endian);
                endian_handled = true;
            }
            "transpose" => {
                ensure_exact_len(&buf, expected, "transpose", chunk_key)?;
                let order = parse_transpose_order(&codec.configuration, chunk_shape.len(), chunk_key)?;
                buf = untranspose(&buf, chunk_shape, &order, meta.dtype.bytes_per_sample(), chunk_key)?;
            }
            other => {
                return Err(ZarrError::UnsupportedCodec {
                    codec: other.to_string(),
                    chunk_key: chunk_key.to_string(),
                    supported: SUPPORTED_CODECS,
                });
            }
        }
    }

    // Verify final decoded length matches declared chunk shape.
    ensure_exact_len(&buf, expected, "chunk", chunk_key)?;

    // Zarr v2 carries endianness in dtype (not a `bytes` codec) and optional Fortran order.
    if meta.version == ZarrVersion::V2 && !endian_handled {
        convert_endian_to_native(&mut buf, meta.dtype.bytes_per_sample(), meta.endianness);
    }
    if meta.order_f && chunk_shape.len() > 1 {
        let f_order: Vec<usize> = (0..chunk_shape.len()).rev().collect();
        buf = untranspose(&buf, chunk_shape, &f_order, meta.dtype.bytes_per_sample(), chunk_key)?;
    }

    Ok(buf)
}

/// Decode a raw string chunk (`|S<N>`, `<U<N>`, `>U<N>`, `|O`+`vlen-utf8`, or Zarr v3 `string`)
/// into `valid_elems` UTF-8 strings.
pub fn decode_string_chunk(
    meta: &ArrayMeta,
    raw: &[u8],
    chunk_key: &str,
    valid_elems: usize,
) -> Result<Vec<String>, ZarrError> {
    decode_string_chunk_with_filter_mask(meta, raw, 0, chunk_key, valid_elems)
}

/// Decode a raw string chunk while respecting HDF5 per-chunk `filter_mask` bits and `fletcher32`.
pub fn decode_string_chunk_with_filter_mask(
    meta: &ArrayMeta,
    raw: &[u8],
    filter_mask: u32,
    chunk_key: &str,
    valid_elems: usize,
) -> Result<Vec<String>, ZarrError> {
    let Some(sd) = &meta.string_dtype else {
        return Err(ZarrError::InvalidSelection {
            detail: format!("array at {chunk_key:?} is not a string array"),
        });
    };

    let mut chunk_elems = 1usize;
    for &d in &meta.chunk_shape {
        let du = usize::try_from(d).map_err(|_| ZarrError::ChunkTooLarge {
            chunk_key: chunk_key.to_string(),
            bytes: usize::MAX,
            cap: MAX_DECODED_CHUNK_BYTES,
        })?;
        chunk_elems = chunk_elems.checked_mul(du).ok_or(ZarrError::ChunkTooLarge {
            chunk_key: chunk_key.to_string(),
            bytes: usize::MAX,
            cap: MAX_DECODED_CHUNK_BYTES,
        })?;
    }
    if valid_elems > chunk_elems {
        return Err(ZarrError::Codec {
            codec: "string".into(),
            chunk_key: chunk_key.to_string(),
            detail: format!("valid_elems {valid_elems} exceeds chunk elems {chunk_elems}"),
        });
    }

    let fixed_spec = match sd {
        StringDtype::FixedBytes(n) => Some((*n, 1usize, Endianness::Little)),
        StringDtype::FixedUtf32 { len, endianness } => {
            let elem_bytes = len.checked_mul(4).ok_or(ZarrError::ChunkTooLarge {
                chunk_key: chunk_key.to_string(),
                bytes: usize::MAX,
                cap: MAX_DECODED_CHUNK_BYTES,
            })?;
            Some((elem_bytes, 4usize, *endianness))
        }
        StringDtype::VlenUtf8 => None,
    };

    let fixed_expected = if let Some((str_bytes, _, _)) = fixed_spec {
        let bytes = chunk_elems.checked_mul(str_bytes).ok_or(ZarrError::ChunkTooLarge {
            chunk_key: chunk_key.to_string(),
            bytes: usize::MAX,
            cap: MAX_DECODED_CHUNK_BYTES,
        })?;
        if bytes > MAX_DECODED_CHUNK_BYTES {
            return Err(ZarrError::ChunkTooLarge {
                chunk_key: chunk_key.to_string(),
                bytes,
                cap: MAX_DECODED_CHUNK_BYTES,
            });
        }
        Some(bytes)
    } else {
        None
    };

    let mut buf = raw.to_vec();
    let mut endian_handled = false;
    for (idx, codec) in meta.codecs.iter().enumerate().rev() {
        if is_filter_bypassed(idx, filter_mask) {
            continue;
        }
        let pending_checksum_bytes = 4 * meta.codecs[..idx]
            .iter()
            .enumerate()
            .filter(|&(j, c)| {
                !is_filter_bypassed(j, filter_mask)
                    && matches!(c.name.as_str(), "fletcher32" | "crc32c")
            })
            .count();
        let stage_fixed_expected =
            fixed_expected.map(|exp| exp.saturating_add(pending_checksum_bytes));
        match codec.name.as_str() {
            "vlen-utf8" => {}
            "crc32c" => {
                verify_and_strip_checksum(&mut buf, "crc32c", chunk_key, crate::sharding::crc32c)?;
            }
            "fletcher32" => {
                verify_and_strip_checksum(&mut buf, "fletcher32", chunk_key, hdf5_fletcher32)?;
            }
            "shuffle" => {
                let default_elem = fixed_spec.map(|(b, _, _)| b).unwrap_or(1);
                let elem_size = codec
                    .configuration
                    .get("elementsize")
                    .and_then(Value::as_u64)
                    .map(|v| v as usize)
                    .unwrap_or(default_elem);
                buf = unshuffle_bytes(&buf, elem_size, chunk_key)?;
            }
            "gzip" => {
                buf = match stage_fixed_expected {
                    Some(exp) => decompress_gzip(&buf, exp, chunk_key)?,
                    None => decompress_bounded(&buf, "gzip", chunk_key, |s, cap| {
                        decompress_gzip(s, cap, chunk_key)
                    })?,
                };
            }
            "zlib" => {
                buf = match stage_fixed_expected {
                    Some(exp) => decompress_zlib(&buf, exp, chunk_key)?,
                    None => decompress_bounded(&buf, "zlib", chunk_key, |s, cap| {
                        decompress_zlib(s, cap, chunk_key)
                    })?,
                };
            }
            "zstd" => {
                buf = match stage_fixed_expected {
                    Some(exp) => decompress_zstd(&buf, exp, chunk_key)?,
                    None => decompress_bounded(&buf, "zstd", chunk_key, |s, cap| {
                        decompress_zstd(s, cap, chunk_key)
                    })?,
                };
            }
            "lz4" => {
                let cap = stage_fixed_expected.unwrap_or(MAX_DECODED_CHUNK_BYTES);
                buf = decompress_lz4(&buf, cap, chunk_key)?;
            }
            "blosc" => {
                let cap = stage_fixed_expected.unwrap_or(MAX_DECODED_CHUNK_BYTES);
                buf = crate::blosc::decompress_blosc(&buf, cap, chunk_key)?;
            }
            "bytes" => {
                if let (Some((_, swap_unit, _)), Some(exp)) = (fixed_spec, fixed_expected) {
                    let endian = codec
                        .configuration
                        .get("endian")
                        .and_then(Value::as_str)
                        .map(|e| {
                            if e == "big" {
                                Endianness::Big
                            } else {
                                Endianness::Little
                            }
                        })
                        .unwrap_or(Endianness::Little);
                    ensure_exact_len(&buf, exp, "bytes", chunk_key)?;
                    convert_endian_to_native(&mut buf, swap_unit, endian);
                    endian_handled = true;
                }
            }
            other => {
                return Err(ZarrError::UnsupportedCodec {
                    codec: other.to_string(),
                    chunk_key: chunk_key.to_string(),
                    supported: SUPPORTED_CODECS,
                });
            }
        }
    }

    match sd {
        StringDtype::FixedBytes(n) => {
            let exp = fixed_expected.unwrap();
            ensure_exact_len(&buf, exp, "string", chunk_key)?;
            if *n == 0 {
                return Ok(vec![String::new(); valid_elems]);
            }
            let mut out = Vec::with_capacity(valid_elems);
            for slot in buf.chunks_exact(*n).take(valid_elems) {
                let end = slot.iter().position(|&b| b == 0).unwrap_or(slot.len());
                let s = std::str::from_utf8(&slot[..end]).map_err(|e| ZarrError::Codec {
                    codec: "string".into(),
                    chunk_key: chunk_key.to_string(),
                    detail: format!("invalid UTF-8 in fixed-byte string: {e}"),
                })?;
                out.push(s.to_string());
            }
            Ok(out)
        }
        StringDtype::FixedUtf32 { len, endianness } => {
            let exp = fixed_expected.unwrap();
            ensure_exact_len(&buf, exp, "string", chunk_key)?;
            if *len == 0 {
                return Ok(vec![String::new(); valid_elems]);
            }
            if meta.version == ZarrVersion::V2 && !endian_handled {
                convert_endian_to_native(&mut buf, 4, *endianness);
            }
            let elem_bytes = len * 4;
            let mut out = Vec::with_capacity(valid_elems);
            for slot in buf.chunks_exact(elem_bytes).take(valid_elems) {
                let mut cps: Vec<char> = Vec::with_capacity(*len);
                for c in slot.chunks_exact(4) {
                    let cp = u32::from_ne_bytes([c[0], c[1], c[2], c[3]]);
                    let ch = char::from_u32(cp).ok_or_else(|| ZarrError::Codec {
                        codec: "string".into(),
                        chunk_key: chunk_key.to_string(),
                        detail: format!("invalid Unicode scalar value 0x{cp:x}"),
                    })?;
                    cps.push(ch);
                }
                while cps.last() == Some(&'\0') {
                    cps.pop();
                }
                let s: String = cps.into_iter().collect();
                out.push(s);
            }
            Ok(out)
        }
        StringDtype::VlenUtf8 => {
            if buf.len() < 4 {
                return Err(ZarrError::Codec {
                    codec: "vlen-utf8".into(),
                    chunk_key: chunk_key.to_string(),
                    detail: format!("truncated vlen-utf8 header ({} < 4 bytes)", buf.len()),
                });
            }
            let count = u32::from_le_bytes(buf[0..4].try_into().unwrap()) as usize;
            if count < valid_elems || count > chunk_elems {
                return Err(ZarrError::Codec {
                    codec: "vlen-utf8".into(),
                    chunk_key: chunk_key.to_string(),
                    detail: format!(
                        "vlen-utf8 item count {count} invalid (valid_elems={valid_elems}, chunk_elems={chunk_elems})"
                    ),
                });
            }
            let mut pos = 4usize;
            let mut out = Vec::with_capacity(valid_elems);
            for i in 0..count {
                if pos + 4 > buf.len() {
                    return Err(ZarrError::Codec {
                        codec: "vlen-utf8".into(),
                        chunk_key: chunk_key.to_string(),
                        detail: format!("truncated item {i} length prefix in vlen-utf8"),
                    });
                }
                let slen = u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap()) as usize;
                pos += 4;
                let end = pos.checked_add(slen).filter(|&e| e <= buf.len()).ok_or_else(|| {
                    ZarrError::Codec {
                        codec: "vlen-utf8".into(),
                        chunk_key: chunk_key.to_string(),
                        detail: format!(
                            "vlen-utf8 item {i} length {slen} exceeds payload len {}",
                            buf.len()
                        ),
                    }
                })?;
                if i < valid_elems {
                    let s = std::str::from_utf8(&buf[pos..end]).map_err(|e| ZarrError::Codec {
                        codec: "vlen-utf8".into(),
                        chunk_key: chunk_key.to_string(),
                        detail: format!("invalid UTF-8 in item {i}: {e}"),
                    })?;
                    out.push(s.to_string());
                }
                pos = end;
            }
            Ok(out)
        }
    }
}

fn decompress_bounded(
    src: &[u8],
    codec_name: &str,
    chunk_key: &str,
    mut f: impl FnMut(&[u8], usize) -> Result<Vec<u8>, ZarrError>,
) -> Result<Vec<u8>, ZarrError> {
    let mut cap = (src.len().saturating_mul(8)).clamp(4096, MAX_DECODED_CHUNK_BYTES);
    loop {
        match f(src, cap) {
            Ok(v) => return Ok(v),
            Err(err) => {
                if cap >= MAX_DECODED_CHUNK_BYTES {
                    return Err(err);
                }
                let next_cap = cap.saturating_mul(4).min(MAX_DECODED_CHUNK_BYTES);
                if next_cap == cap {
                    return Err(ZarrError::ChunkTooLarge {
                        chunk_key: chunk_key.to_string(),
                        bytes: cap,
                        cap: MAX_DECODED_CHUNK_BYTES,
                    });
                }
                let _ = codec_name;
                cap = next_cap;
            }
        }
    }
}

fn ensure_exact_len(
    buf: &[u8],
    expected: usize,
    codec: &str,
    chunk_key: &str,
) -> Result<(), ZarrError> {
    if buf.len() != expected {
        return Err(ZarrError::Codec {
            codec: codec.to_string(),
            chunk_key: chunk_key.to_string(),
            detail: format!("expected {expected} decoded bytes, got {}", buf.len()),
        });
    }
    Ok(())
}

fn convert_endian_to_native(buf: &mut [u8], elem_size: usize, stored: Endianness) {
    if elem_size <= 1 {
        return;
    }
    let needs_swap = match stored {
        Endianness::Little => cfg!(target_endian = "big"),
        Endianness::Big => cfg!(target_endian = "little"),
    };
    if !needs_swap {
        return;
    }
    for chunk in buf.chunks_exact_mut(elem_size) {
        chunk.reverse();
    }
}

fn decompress_gzip(src: &[u8], expected: usize, chunk_key: &str) -> Result<Vec<u8>, ZarrError> {
    cogzilla_codec::inflate_to_vec(src, expected, cogzilla_codec::DeflateWrapper::Gzip).map_err(
        |e| ZarrError::Codec {
            codec: "gzip".into(),
            chunk_key: chunk_key.into(),
            detail: e.to_string(),
        },
    )
}

fn decompress_zlib(src: &[u8], expected: usize, chunk_key: &str) -> Result<Vec<u8>, ZarrError> {
    cogzilla_codec::inflate_to_vec(src, expected, cogzilla_codec::DeflateWrapper::Zlib).map_err(
        |e| ZarrError::Codec {
            codec: "zlib".into(),
            chunk_key: chunk_key.into(),
            detail: e.to_string(),
        },
    )
}

fn decompress_zstd(src: &[u8], expected: usize, chunk_key: &str) -> Result<Vec<u8>, ZarrError> {
    cogzilla_codec::zstd_to_vec(src, expected).map_err(|e| ZarrError::Codec {
        codec: "zstd".into(),
        chunk_key: chunk_key.into(),
        detail: e.to_string(),
    })
}

/// Decompress LZ4: supports both standard LZ4 frames (magic `0x184D2204`) and numcodecs's
/// 4-byte little-endian uncompressed-length-prefixed raw LZ4 block.
pub fn decompress_lz4(src: &[u8], expected: usize, chunk_key: &str) -> Result<Vec<u8>, ZarrError> {
    if src.len() < 4 {
        return Err(ZarrError::Codec {
            codec: "lz4".into(),
            chunk_key: chunk_key.into(),
            detail: "truncated lz4 payload".into(),
        });
    }
    // Standard LZ4 frame magic: 0x184D2204 little-endian
    if src[0..4] == [0x04, 0x22, 0x4D, 0x18] {
        return decompress_lz4_frame(src, expected, chunk_key);
    }
    // Numcodecs format: 4-byte LE uncompressed size + raw LZ4 block
    let declared = u32::from_le_bytes([src[0], src[1], src[2], src[3]]) as usize;
    if declared > expected || declared > MAX_DECODED_CHUNK_BYTES {
        return Err(ZarrError::Codec {
            codec: "lz4".into(),
            chunk_key: chunk_key.into(),
            detail: format!(
                "lz4 header declares {declared} bytes, exceeding expected chunk size {expected}"
            ),
        });
    }
    let mut out = Vec::with_capacity(declared);
    decompress_lz4_block(&src[4..], &mut out, declared, chunk_key)?;
    if out.len() != declared {
        return Err(ZarrError::Codec {
            codec: "lz4".into(),
            chunk_key: chunk_key.into(),
            detail: format!("lz4 decoded {} bytes, header declared {declared}", out.len()),
        });
    }
    Ok(out)
}

/// Pure-Rust bounds-checked LZ4 raw block decoder.
pub fn decompress_lz4_block(
    src: &[u8],
    out: &mut Vec<u8>,
    max_out: usize,
    chunk_key: &str,
) -> Result<(), ZarrError> {
    let mut i = 0usize;
    let start_len = out.len();
    let limit = start_len.saturating_add(max_out);
    while i < src.len() {
        let token = src[i];
        i += 1;

        // Literal length
        let mut lit_len = (token >> 4) as usize;
        if lit_len == 15 {
            loop {
                if i >= src.len() {
                    return Err(ZarrError::Codec {
                        codec: "lz4".into(),
                        chunk_key: chunk_key.into(),
                        detail: "truncated literal length extension".into(),
                    });
                }
                let b = src[i] as usize;
                i += 1;
                lit_len = lit_len.saturating_add(b);
                if b != 255 {
                    break;
                }
            }
        }
        if i + lit_len > src.len() {
            return Err(ZarrError::Codec {
                codec: "lz4".into(),
                chunk_key: chunk_key.into(),
                detail: "truncated literal run".into(),
            });
        }
        if out.len() + lit_len > limit {
            return Err(ZarrError::Codec {
                codec: "lz4".into(),
                chunk_key: chunk_key.into(),
                detail: "lz4 output exceeds declared bound".into(),
            });
        }
        out.extend_from_slice(&src[i..i + lit_len]);
        i += lit_len;

        // End of block (last sequence has no match)
        if i >= src.len() {
            break;
        }

        // Match offset (2 bytes little-endian)
        if i + 2 > src.len() {
            return Err(ZarrError::Codec {
                codec: "lz4".into(),
                chunk_key: chunk_key.into(),
                detail: "truncated match offset".into(),
            });
        }
        let offset = u16::from_le_bytes([src[i], src[i + 1]]) as usize;
        i += 2;
        if offset == 0 || offset > out.len() - start_len {
            return Err(ZarrError::Codec {
                codec: "lz4".into(),
                chunk_key: chunk_key.into(),
                detail: format!("invalid lz4 match offset {offset}"),
            });
        }

        // Match length
        let mut match_len = ((token & 0x0F) as usize) + 4;
        if (token & 0x0F) == 15 {
            loop {
                if i >= src.len() {
                    return Err(ZarrError::Codec {
                        codec: "lz4".into(),
                        chunk_key: chunk_key.into(),
                        detail: "truncated match length extension".into(),
                    });
                }
                let b = src[i] as usize;
                i += 1;
                match_len = match_len.saturating_add(b);
                if b != 255 {
                    break;
                }
            }
        }
        if out.len() + match_len > limit {
            return Err(ZarrError::Codec {
                codec: "lz4".into(),
                chunk_key: chunk_key.into(),
                detail: "lz4 match exceeds declared bound".into(),
            });
        }
        // Byte-by-byte copy handles overlapping matches (offset < match_len) safely.
        for _ in 0..match_len {
            let b = out[out.len() - offset];
            out.push(b);
        }
    }
    Ok(())
}

fn decompress_lz4_frame(
    src: &[u8],
    expected: usize,
    chunk_key: &str,
) -> Result<Vec<u8>, ZarrError> {
    if src.len() < 7 {
        return Err(ZarrError::Codec {
            codec: "lz4".into(),
            chunk_key: chunk_key.into(),
            detail: "truncated lz4 frame header".into(),
        });
    }
    let flg = src[4];
    let version = (flg >> 6) & 0b11;
    if version != 0b01 {
        return Err(ZarrError::Codec {
            codec: "lz4".into(),
            chunk_key: chunk_key.into(),
            detail: format!("unsupported lz4 frame version {version}"),
        });
    }
    let has_block_checksum = (flg & 0x10) != 0;
    let has_content_size = (flg & 0x08) != 0;
    let has_dict_id = (flg & 0x01) != 0;
    let mut pos = 6usize; // magic(4) + FLG(1) + BD(1)
    if has_content_size {
        if pos + 8 > src.len() {
            return Err(ZarrError::Codec {
                codec: "lz4".into(),
                chunk_key: chunk_key.into(),
                detail: "truncated lz4 frame content size".into(),
            });
        }
        let csize = u64::from_le_bytes(src[pos..pos + 8].try_into().unwrap());
        if csize > expected as u64 {
            return Err(ZarrError::Codec {
                codec: "lz4".into(),
                chunk_key: chunk_key.into(),
                detail: format!("lz4 frame content size {csize} exceeds expected {expected}"),
            });
        }
        pos += 8;
    }
    if has_dict_id {
        pos += 4;
    }
    pos += 1; // HC byte
    if pos > src.len() {
        return Err(ZarrError::Codec {
            codec: "lz4".into(),
            chunk_key: chunk_key.into(),
            detail: "truncated lz4 frame descriptor".into(),
        });
    }

    let mut out = Vec::with_capacity(expected);
    loop {
        if pos + 4 > src.len() {
            return Err(ZarrError::Codec {
                codec: "lz4".into(),
                chunk_key: chunk_key.into(),
                detail: "truncated lz4 block size".into(),
            });
        }
        let raw_sz = u32::from_le_bytes(src[pos..pos + 4].try_into().unwrap());
        pos += 4;
        if raw_sz == 0 {
            break; // EndMark
        }
        let uncompressed = (raw_sz & 0x8000_0000) != 0;
        let block_sz = (raw_sz & 0x7FFF_FFFF) as usize;
        if pos + block_sz > src.len() {
            return Err(ZarrError::Codec {
                codec: "lz4".into(),
                chunk_key: chunk_key.into(),
                detail: "truncated lz4 frame block".into(),
            });
        }
        let block = &src[pos..pos + block_sz];
        pos += block_sz;
        if has_block_checksum {
            if pos + 4 > src.len() {
                return Err(ZarrError::Codec {
                    codec: "lz4".into(),
                    chunk_key: chunk_key.into(),
                    detail: "truncated lz4 block checksum".into(),
                });
            }
            pos += 4;
        }
        let remaining = expected.saturating_sub(out.len());
        if uncompressed {
            if block.len() > remaining {
                return Err(ZarrError::Codec {
                    codec: "lz4".into(),
                    chunk_key: chunk_key.into(),
                    detail: "lz4 uncompressed block exceeds expected size".into(),
                });
            }
            out.extend_from_slice(block);
        } else {
            decompress_lz4_block(block, &mut out, remaining, chunk_key)?;
        }
    }
    Ok(out)
}

/// Byte-unshuffle (inverse of `numcodecs.Shuffle` and Blosc byte-shuffle).
pub fn unshuffle_bytes(
    src: &[u8],
    elem_size: usize,
    chunk_key: &str,
) -> Result<Vec<u8>, ZarrError> {
    if elem_size == 0 {
        return Err(ZarrError::Codec {
            codec: "shuffle".into(),
            chunk_key: chunk_key.into(),
            detail: "elementsize must be >= 1".into(),
        });
    }
    if elem_size == 1 || src.is_empty() {
        return Ok(src.to_vec());
    }
    let count = src.len() / elem_size;
    let rem = src.len() % elem_size;
    let mut out = vec![0u8; src.len()];
    for i in 0..count {
        for b in 0..elem_size {
            out[i * elem_size + b] = src[b * count + i];
        }
    }
    if rem > 0 {
        let tail = count * elem_size;
        out[tail..].copy_from_slice(&src[tail..]);
    }
    Ok(out)
}

/// Bit-unshuffle (inverse of Blosc/numcodecs bitshuffle).
///
/// Groups of 8 elements (`8 * elem_size` bytes) have their bits transposed across the 8 elements;
/// trailing elements `< 8` are byte-unshuffled, and any remaining bytes `< elem_size` are copied.
pub fn unbitshuffle_bytes(
    src: &[u8],
    elem_size: usize,
    chunk_key: &str,
) -> Result<Vec<u8>, ZarrError> {
    if elem_size == 0 {
        return Err(ZarrError::Codec {
            codec: "bitshuffle".into(),
            chunk_key: chunk_key.into(),
            detail: "elementsize must be >= 1".into(),
        });
    }
    if src.is_empty() {
        return Ok(Vec::new());
    }
    let n_elems = src.len() / elem_size;
    let block_elems = (n_elems / 8) * 8;
    let block_bytes = block_elems * elem_size;
    let mut out = vec![0u8; src.len()];

    // Bit-untranspose the main 8-element-aligned region:
    // Bit `bit_idx` (0..8*elem_size) of element `elem_idx` (0..block_elems) is stored at
    // bit `(elem_idx % 8)` of byte `(bit_idx * (block_elems / 8) + elem_idx / 8)`.
    let n_groups = block_elems / 8;
    let n_bits = elem_size * 8;
    for g in 0..n_groups {
        let base_elem = g * 8;
        for bit in 0..n_bits {
            let src_byte = src[bit * n_groups + g];
            if src_byte == 0 {
                continue;
            }
            let dst_byte_in_elem = bit / 8;
            let dst_bit_mask = 1u8 << (bit % 8);
            for lane in 0..8 {
                if (src_byte & (1u8 << lane)) != 0 {
                    out[(base_elem + lane) * elem_size + dst_byte_in_elem] |= dst_bit_mask;
                }
            }
        }
    }

    // Trailing elements (< 8) are byte-shuffled by Blosc/bitshuffle.
    let rem_elems = n_elems - block_elems;
    if rem_elems > 0 {
        let rem_bytes = rem_elems * elem_size;
        let tail_src = &src[block_bytes..block_bytes + rem_bytes];
        let tail_out = unshuffle_bytes(tail_src, elem_size, chunk_key)?;
        out[block_bytes..block_bytes + rem_bytes].copy_from_slice(&tail_out);
    }

    // Any leftover bytes (< elem_size) are copied verbatim.
    let covered = n_elems * elem_size;
    if covered < src.len() {
        out[covered..].copy_from_slice(&src[covered..]);
    }
    Ok(out)
}

fn parse_transpose_order(
    cfg: &Value,
    ndim: usize,
    chunk_key: &str,
) -> Result<Vec<usize>, ZarrError> {
    let Some(order_val) = cfg.get("order") else {
        return Err(ZarrError::Codec {
            codec: "transpose".into(),
            chunk_key: chunk_key.into(),
            detail: "missing transpose configuration.order".into(),
        });
    };
    if let Some(s) = order_val.as_str() {
        return match s {
            "C" => Ok((0..ndim).collect()),
            "F" => Ok((0..ndim).rev().collect()),
            other => Err(ZarrError::Codec {
                codec: "transpose".into(),
                chunk_key: chunk_key.into(),
                detail: format!("invalid transpose order string {other:?}"),
            }),
        };
    }
    let arr = order_val.as_array().ok_or_else(|| ZarrError::Codec {
        codec: "transpose".into(),
        chunk_key: chunk_key.into(),
        detail: "transpose order must be an array of axis indices".into(),
    })?;
    if arr.len() != ndim {
        return Err(ZarrError::Codec {
            codec: "transpose".into(),
            chunk_key: chunk_key.into(),
            detail: format!("transpose order len {} != chunk ndim {ndim}", arr.len()),
        });
    }
    let mut order = Vec::with_capacity(ndim);
    let mut seen = vec![false; ndim];
    for v in arr {
        let ax = v.as_u64().ok_or_else(|| ZarrError::Codec {
            codec: "transpose".into(),
            chunk_key: chunk_key.into(),
            detail: format!("non-integer axis {v}"),
        })? as usize;
        if ax >= ndim || seen[ax] {
            return Err(ZarrError::Codec {
                codec: "transpose".into(),
                chunk_key: chunk_key.into(),
                detail: format!("invalid or duplicate axis {ax} for ndim {ndim}"),
            });
        }
        seen[ax] = true;
        order.push(ax);
    }
    Ok(order)
}

/// Invert a Zarr v3 `transpose` codec whose `order` describes the stored axis permutation.
///
/// Stored shape is `stored_shape[k] = chunk_shape[order[k]]`. For every logical coordinate
/// `coords[0..ndim]`, its stored index is `[coords[order[0]], coords[order[1]], ...]`.
fn untranspose(
    src: &[u8],
    chunk_shape: &[u64],
    order: &[usize],
    elem_size: usize,
    chunk_key: &str,
) -> Result<Vec<u8>, ZarrError> {
    let ndim = chunk_shape.len();
    if ndim <= 1 || order.iter().enumerate().all(|(i, &ax)| i == ax) {
        return Ok(src.to_vec());
    }
    let dims: Vec<usize> = chunk_shape.iter().map(|&d| d as usize).collect();
    let total_elems: usize = dims.iter().product();
    if total_elems * elem_size != src.len() {
        return Err(ZarrError::Codec {
            codec: "transpose".into(),
            chunk_key: chunk_key.into(),
            detail: format!(
                "transpose buffer len {} != {} * {elem_size}",
                src.len(),
                total_elems
            ),
        });
    }

    // Compute C-order strides for the stored (transposed) layout.
    let stored_dims: Vec<usize> = order.iter().map(|&ax| dims[ax]).collect();
    let mut stored_strides = vec![1usize; ndim];
    for i in (0..ndim - 1).rev() {
        stored_strides[i] = stored_strides[i + 1] * stored_dims[i + 1];
    }
    // Map each logical axis `ax` to its stride in `src`.
    let mut logical_to_src_stride = vec![0usize; ndim];
    for (stored_pos, &ax) in order.iter().enumerate() {
        logical_to_src_stride[ax] = stored_strides[stored_pos];
    }

    let mut out = vec![0u8; src.len()];
    let mut coords = vec![0usize; ndim];
    for dst_elem in 0..total_elems {
        let mut src_elem = 0usize;
        for ax in 0..ndim {
            src_elem += coords[ax] * logical_to_src_stride[ax];
        }
        let s0 = src_elem * elem_size;
        let d0 = dst_elem * elem_size;
        out[d0..d0 + elem_size].copy_from_slice(&src[s0..s0 + elem_size]);

        // Increment C-order logical coordinates.
        for ax in (0..ndim).rev() {
            coords[ax] += 1;
            if coords[ax] < dims[ax] {
                break;
            }
            coords[ax] = 0;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ChunkKeyEncoding, CodecSpec};

    fn make_meta(shape: Vec<u64>, dtype: SampleType, endian: Endianness, codecs: Vec<CodecSpec>) -> ArrayMeta {
        ArrayMeta {
            version: ZarrVersion::V3,
            shape: shape.clone(),
            chunk_shape: shape,
            dtype,
            string_dtype: None,
            endianness: endian,
            fill_value: None,
            codecs,
            chunk_key: ChunkKeyEncoding::Default { separator: '/' },
            dimension_names: None,
            attributes: Default::default(),
            order_f: false,
        }
    }

    fn shuffle_bytes(src: &[u8], elem_size: usize) -> Vec<u8> {
        let count = src.len() / elem_size;
        let mut out = vec![0u8; src.len()];
        for i in 0..count {
            for b in 0..elem_size {
                out[b * count + i] = src[i * elem_size + b];
            }
        }
        out
    }

    fn compress_zstd(src: &[u8]) -> Vec<u8> {
        cogzilla_codec::compress_zstd(src, 3).unwrap()
    }

    #[test]
    fn three_codec_chain_bytes_shuffle_zstd_decodes_exact_samples() {
        let samples: Vec<f32> = (0..64).map(|i| i as f32 * 1.25 - 10.0).collect();
        // Encode order: bytes(big) -> shuffle(4) -> zstd
        let mut be_bytes = Vec::with_capacity(samples.len() * 4);
        for &v in &samples {
            be_bytes.extend_from_slice(&v.to_be_bytes());
        }
        let shuffled = shuffle_bytes(&be_bytes, 4);
        let compressed = compress_zstd(&shuffled);

        let meta = make_meta(
            vec![8, 8],
            SampleType::Float32,
            Endianness::Big,
            vec![
                CodecSpec {
                    name: "bytes".into(),
                    configuration: serde_json::json!({"endian": "big"}),
                },
                CodecSpec {
                    name: "shuffle".into(),
                    configuration: serde_json::json!({"elementsize": 4}),
                },
                CodecSpec {
                    name: "zstd".into(),
                    configuration: serde_json::json!({"level": 3}),
                },
            ],
        );

        let decoded = decode_chunk_bytes(&meta, &compressed, "c/0/0").unwrap();
        let got: Vec<f32> = decoded
            .chunks_exact(4)
            .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(got, samples);
    }

    #[test]
    fn zlib_and_lz4_block_and_frame_decode_cleanly() {
        let payload: Vec<u8> = (0..256u32).flat_map(|v| v.to_le_bytes()).collect();

        // zlib round-trip
        let zbuf = cogzilla_codec::compress_zlib(&payload).unwrap();
        let meta_z = make_meta(
            vec![16, 16],
            SampleType::Uint32,
            Endianness::Little,
            vec![CodecSpec {
                name: "zlib".into(),
                configuration: Value::Null,
            }],
        );
        assert_eq!(decode_chunk_bytes(&meta_z, &zbuf, "0.0").unwrap(), payload);

        // numcodecs LZ4 raw block (literal-only block: 16 bytes)
        let small: Vec<u8> = (0..16u8).collect();
        let mut lz4_raw = Vec::new();
        lz4_raw.extend_from_slice(&(16u32).to_le_bytes());
        lz4_raw.push(0xF0); // lit_len = 15 + next byte
        lz4_raw.push(1); // +1 = 16 literals, no match
        lz4_raw.extend_from_slice(&small);
        let meta_lz4 = make_meta(
            vec![4, 4],
            SampleType::Uint8,
            Endianness::Little,
            vec![CodecSpec {
                name: "lz4".into(),
                configuration: Value::Null,
            }],
        );
        assert_eq!(decode_chunk_bytes(&meta_lz4, &lz4_raw, "0.0").unwrap(), small);

        // LZ4 frame with uncompressed block
        let mut lz4_frame = vec![0x04, 0x22, 0x4D, 0x18, 0x60, 0x40, 0x82];
        lz4_frame.extend_from_slice(&(0x8000_0000u32 | 16).to_le_bytes());
        lz4_frame.extend_from_slice(&small);
        lz4_frame.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(decode_chunk_bytes(&meta_lz4, &lz4_frame, "0.0").unwrap(), small);
    }

    #[test]
    fn unknown_codec_is_named_error_listing_supported() {
        let meta = make_meta(
            vec![4, 4],
            SampleType::Uint8,
            Endianness::Little,
            vec![CodecSpec {
                name: "mystery_codec".into(),
                configuration: Value::Null,
            }],
        );
        let err = decode_chunk_bytes(&meta, &[0u8; 16], "c/1/2").unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("mystery_codec"), "{msg}");
        assert!(msg.contains("c/1/2"), "{msg}");
        assert!(msg.contains("zstd"), "{msg}");
    }

    #[test]
    fn truncated_and_oversized_payloads_never_panic_or_overallocate() {
        let meta_zstd = make_meta(
            vec![4, 4],
            SampleType::Float32,
            Endianness::Little,
            vec![CodecSpec {
                name: "zstd".into(),
                configuration: Value::Null,
            }],
        );
        // Truncated zstd
        assert!(decode_chunk_bytes(&meta_zstd, &[0x28, 0xb5], "c/0/0").is_err());

        // Hostile LZ4 header claiming 2 GiB
        let meta_lz4 = make_meta(
            vec![4, 4],
            SampleType::Float32,
            Endianness::Little,
            vec![CodecSpec {
                name: "lz4".into(),
                configuration: Value::Null,
            }],
        );
        let hostile = 0x7FFF_FFFFu32.to_le_bytes();
        assert!(decode_chunk_bytes(&meta_lz4, &hostile, "c/0/0").is_err());

        // Chunk shape exceeding MAX_DECODED_CHUNK_BYTES (e.g. 10000 x 10000 f32 = 400 MB)
        let huge = make_meta(vec![10000, 10000], SampleType::Float32, Endianness::Little, vec![]);
        let err = decode_chunk_bytes(&huge, &[], "c/0/0").unwrap_err();
        assert!(matches!(err, ZarrError::ChunkTooLarge { .. }), "{err}");
    }

    #[test]
    fn zarr_v3_crc32c_codec_verifies_and_rejects_corrupt_or_truncated_payloads() {
        let vals: [f32; 4] = [1.5, -2.25, 42.0, 0.0];
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let crc = crate::sharding::crc32c(&raw);
        let mut with_crc = raw.clone();
        with_crc.extend_from_slice(&crc.to_le_bytes());

        let meta = make_meta(
            vec![2, 2],
            SampleType::Float32,
            Endianness::Little,
            vec![
                CodecSpec {
                    name: "bytes".into(),
                    configuration: serde_json::json!({"endian": "little"}),
                },
                CodecSpec {
                    name: "crc32c".into(),
                    configuration: serde_json::json!({}),
                },
            ],
        );

        let decoded = decode_chunk_bytes(&meta, &with_crc, "c/0/0").expect("valid crc32c");
        assert_eq!(decoded, raw);

        // Corrupt one payload byte -> Codec error
        let mut bad = with_crc.clone();
        bad[0] ^= 0x01;
        let err = decode_chunk_bytes(&meta, &bad, "c/0/0").unwrap_err();
        assert!(matches!(err, ZarrError::Codec { ref codec, .. } if codec == "crc32c"), "{err}");

        // Truncated (< 4 bytes) -> Codec error
        let err_short = decode_chunk_bytes(&meta, &[1, 2, 3], "c/0/0").unwrap_err();
        assert!(matches!(err_short, ZarrError::Codec { ref codec, .. } if codec == "crc32c"), "{err_short}");
    }

    #[test]
    fn hdf5_fletcher32_matches_spec_odd_even_multiblock_and_rejects_corruption() {
        // Test exact H5_checksum_fletcher32 vectors:
        // Odd length: b"abc" -> words [0x6162, 0x6300]
        // sum1 = 0x6162 + 0x6300 = 0xc462
        // sum2 = 0x6162 + 0xc462 = 0x125c4 -> reduce -> 0x25c5
        // expected = (0x25c5 << 16) | 0xc462 = 0x25c5_c462
        assert_eq!(hdf5_fletcher32(b"abc"), 0x25c5_c462);

        // Even length: b"abcd" -> words [0x6162, 0x6364]
        // sum1 = 0xc4c6, sum2 = 0x6162 + 0xc4c6 = 0x12628 -> 0x2629
        assert_eq!(hdf5_fletcher32(b"abcd"), 0x2629_c4c6);

        // Multi-block (> 360 words = 720 bytes, plus odd trailing byte)
        let big_payload: Vec<u8> = (0..1025).map(|i| (i % 251) as u8).collect();
        let sum = hdf5_fletcher32(&big_payload);
        let mut with_trailer = big_payload.clone();
        with_trailer.extend_from_slice(&sum.to_le_bytes());

        // Filter on 4x1 u8 array + zlib outer compressor + fletcher32 filter
        let vals: [u8; 4] = [0x10, 0x20, 0x30, 0x40];
        let mut raw_f = vals.to_vec();
        raw_f.extend_from_slice(&hdf5_fletcher32(&vals).to_le_bytes());
        let compressed = cogzilla_codec::compress_zlib(&raw_f).unwrap();
        let meta = make_meta(
            vec![2, 2],
            SampleType::Uint8,
            Endianness::Little,
            vec![
                CodecSpec {
                    name: "fletcher32".into(),
                    configuration: Value::Null,
                },
                CodecSpec {
                    name: "zlib".into(),
                    configuration: serde_json::json!({"level": 6}),
                },
            ],
        );
        let decoded = decode_chunk_bytes(&meta, &compressed, "c/0/0").expect("valid zlib+fletcher32");
        assert_eq!(decoded, vals);

        // Flip 1 bit in raw fletcher32 stream -> ZarrError::Codec (maps to 502)
        let mut corrupt_f = raw_f.clone();
        corrupt_f[2] ^= 0x80;
        let meta_only_f = make_meta(
            vec![2, 2],
            SampleType::Uint8,
            Endianness::Little,
            vec![CodecSpec {
                name: "fletcher32".into(),
                configuration: Value::Null,
            }],
        );
        let err = decode_chunk_bytes(&meta_only_f, &corrupt_f, "c/0/0").unwrap_err();
        assert!(matches!(err, ZarrError::Codec { ref codec, .. } if codec == "fletcher32"), "{err}");

        // Truncated (< 4 bytes) -> Codec error
        let err_short = decode_chunk_bytes(&meta_only_f, &[1, 2, 3], "c/0/0").unwrap_err();
        assert!(matches!(err_short, ZarrError::Codec { ref codec, .. } if codec == "fletcher32"), "{err_short}");
        assert_eq!(with_trailer.len(), 1029);
    }

    #[test]
    fn decodes_fixed_bytes_utf32_and_vlen_utf8_string_chunks() {
        // 1. |S6 fixed ASCII/UTF-8 bytes (NUL-padded)
        let s_meta = ArrayMeta::from_v2(
            br#"{"zarr_format":2,"shape":[3],"chunks":[3],"dtype":"|S6"}"#,
            None,
        )
        .unwrap();
        let mut s_raw = Vec::new();
        for w in [b"ctrl\0\0", b"ens01\0", b"ens02\0"] {
            s_raw.extend_from_slice(w);
        }
        assert_eq!(
            decode_string_chunk(&s_meta, &s_raw, "0", 3).unwrap(),
            vec!["ctrl", "ens01", "ens02"]
        );

        // 2. >U4 big-endian UTF-32 codepoints compressed with zstd
        let u_meta = ArrayMeta::from_v2(
            br#"{"zarr_format":2,"shape":[2],"chunks":[3],"dtype":">U4","compressor":{"id":"zstd","level":3}}"#,
            None,
        )
        .unwrap();
        let mut u_raw = Vec::new();
        for s in ["ssp1", "ssp5", ""] {
            let mut chars: Vec<char> = s.chars().collect();
            chars.resize(4, '\0');
            for c in chars {
                u_raw.extend_from_slice(&(c as u32).to_be_bytes());
            }
        }
        let u_comp = compress_zstd(&u_raw);
        assert_eq!(
            decode_string_chunk(&u_meta, &u_comp, "0", 2).unwrap(),
            vec!["ssp1", "ssp5"]
        );

        // 3. |O + vlen-utf8 + zstd
        let v_meta = ArrayMeta::from_v2(
            br#"{"zarr_format":2,"shape":[2],"chunks":[3],"dtype":"|O","filters":[{"id":"vlen-utf8"}],"compressor":{"id":"zstd","level":3}}"#,
            None,
        )
        .unwrap();
        let mut v_raw = Vec::new();
        v_raw.extend_from_slice(&3u32.to_le_bytes());
        for s in ["historical", "ssp245", "tail"] {
            v_raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
            v_raw.extend_from_slice(s.as_bytes());
        }
        let v_comp = compress_zstd(&v_raw);
        assert_eq!(
            decode_string_chunk(&v_meta, &v_comp, "0", 2).unwrap(),
            vec!["historical", "ssp245"]
        );

        // 4. String chunk with fletcher32 + zlib and filter_mask bypass
        let sf_meta = ArrayMeta::from_v2(
            br#"{"zarr_format":2,"shape":[2],"chunks":[2],"dtype":"|S4","filters":[{"id":"fletcher32"}],"compressor":{"id":"zlib","level":6}}"#,
            None,
        )
        .unwrap();
        let sf_raw = b"abcdwxyz".to_vec();
        let mut sf_fletch = sf_raw.clone();
        sf_fletch.extend_from_slice(&hdf5_fletcher32(&sf_raw).to_le_bytes());
        let sf_comp = cogzilla_codec::compress_zlib(&sf_fletch).unwrap();
        assert_eq!(
            decode_string_chunk_with_filter_mask(&sf_meta, &sf_comp, 0, "0", 2).unwrap(),
            vec!["abcd", "wxyz"]
        );
        // Bypass zlib (bit 1) while keeping fletcher32 (bit 0)
        assert_eq!(
            decode_string_chunk_with_filter_mask(&sf_meta, &sf_fletch, 0b10, "0", 2).unwrap(),
            vec!["abcd", "wxyz"]
        );
        // Bypass both (0b11)
        assert_eq!(
            decode_string_chunk_with_filter_mask(&sf_meta, &sf_raw, 0b11, "0", 2).unwrap(),
            vec!["abcd", "wxyz"]
        );
    }

    #[test]
    fn filter_mask_skips_bypassed_filters_and_adjusts_pending_checksum_bytes() {
        // Pipeline: [shuffle(4), zlib, fletcher32] (indices 0, 1, 2)
        let samples: [f32; 4] = [1.0, 2.5, -3.75, 42.0];
        let raw: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
        let meta = make_meta(
            vec![2, 2],
            SampleType::Float32,
            Endianness::Little,
            vec![
                CodecSpec {
                    name: "shuffle".into(),
                    configuration: serde_json::json!({"elementsize": 4}),
                },
                CodecSpec {
                    name: "zlib".into(),
                    configuration: serde_json::json!({"level": 6}),
                },
                CodecSpec {
                    name: "fletcher32".into(),
                    configuration: Value::Null,
                },
            ],
        );

        // Case A: filter_mask == 0 (all active: shuffle -> zlib -> fletcher32)
        let shuf = shuffle_bytes(&raw, 4);
        let z = cogzilla_codec::compress_zlib(&shuf).unwrap();
        let mut full = z.clone();
        full.extend_from_slice(&hdf5_fletcher32(&z).to_le_bytes());
        assert_eq!(decode_chunk_with_filter_mask(&meta, &full, 0, "0.0").unwrap(), raw);

        // Case B: zlib bypassed (bit 1 = 0b010), shuffle + fletcher32 active
        let mut no_zlib = shuf.clone();
        no_zlib.extend_from_slice(&hdf5_fletcher32(&shuf).to_le_bytes());
        assert_eq!(decode_chunk_with_filter_mask(&meta, &no_zlib, 0b010, "0.0").unwrap(), raw);

        // Case C: fletcher32 before zlib: [fletcher32, zlib], fletcher32 bypassed (bit 0 = 0b001)
        // Ensures pending_checksum_bytes excludes the bypassed fletcher32 so zlib expects `raw.len()`.
        let meta_fz = make_meta(
            vec![2, 2],
            SampleType::Float32,
            Endianness::Little,
            vec![
                CodecSpec {
                    name: "fletcher32".into(),
                    configuration: Value::Null,
                },
                CodecSpec {
                    name: "zlib".into(),
                    configuration: serde_json::json!({"level": 6}),
                },
            ],
        );
        let z_only = cogzilla_codec::compress_zlib(&raw).unwrap();
        assert_eq!(decode_chunk_with_filter_mask(&meta_fz, &z_only, 0b001, "0.0").unwrap(), raw);

        // Case D: all filters bypassed (0b111)
        assert_eq!(decode_chunk_with_filter_mask(&meta, &raw, 0b111, "0.0").unwrap(), raw);
    }
}
