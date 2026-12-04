//! Zarr chunk codec chain execution: bytes -> native-endian C-order sample bytes.
//!
//! Reuses `libdeflater` (`gzip`, `zlib`) and `zstd-sys` (`zstd`) already linked by the workspace,
//! plus `lz4` (raw numcodecs block + frame, decoded with `lz4_flex` in safe mode), `shuffle`, `bitshuffle`,
//! `bytes` endianness, and `transpose`.

use std::borrow::Cow;

use serde_json::Value;
use twox_hash::XxHash32;

use crate::scientific::{self, native_endian};
use crate::{ArrayMeta, CodecSpec, Endianness, SampleType, StringDtype, ZarrError, ZarrVersion};

pub use crate::codec_primitives::{
    MAX_DECODED_CHUNK_BYTES, decompress_lz4_block, unbitshuffle_bytes, unshuffle_bytes,
};

/// Human-readable list of codecs supported by this build (included in `UnsupportedCodec` errors).
pub const SUPPORTED_CODECS: &str = "bytes, transpose, crc32c, fletcher32, gzip, zlib, zstd, lz4, blosc, shuffle, bitshuffle, bitround, quantize, fixedscaleoffset, delta, astype, pcodec";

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
    decode_chunk_with_shape(
        meta,
        &meta.chunk_shape,
        &meta.codecs,
        raw,
        chunk_key,
    )
}

#[derive(Debug, Clone)]
enum StageOp {
    Crc32c,
    Fletcher32,
    Gzip,
    Zlib,
    Zstd,
    Lz4,
    Blosc,
    Shuffle(Option<usize>),
    BitShuffle(Option<usize>),
    Bytes(Endianness),
    Transpose {
        order: Vec<usize>,
        input_shape: Vec<u64>,
    },
    BitRound,
    Quantize,
    FixedScaleOffset { scale: f64, offset: f64 },
    Delta,
    AsType,
    Pcodec,
}

#[derive(Debug, Clone)]
struct StageLayout {
    op: StageOp,
    logical_dtype: SampleType,
    logical_endian: Endianness,
    wire_dtype: SampleType,
    wire_endian: Endianness,
    wire_bytes: usize,
    pending_checksum_bytes: usize,
    after_pcodec: bool,
}

#[inline]
pub(crate) fn canonical_codec_name(raw: &str) -> &str {
    let bare = raw.strip_prefix("numcodecs.").unwrap_or(raw);
    match bare {
        "pco" => "pcodec",
        other => other,
    }
}

/// Maximum sample width (in bytes) across `meta.dtype` and any intermediate wire dtype produced by
/// dtype-changing codecs in `meta.codecs` or `sharding_indexed` `inner_codecs`.
pub fn max_decoded_bytes_per_sample(meta: &ArrayMeta) -> Result<usize, ZarrError> {
    // Reads size their caps here before any fetch, so an unreadable array costs no request.
    meta.require_readable()?;
    let cur_dtype = meta.stored_dtype()?;
    let mut max_bps = cur_dtype.bytes_per_sample();
    let sharding = crate::ShardingConfig::from_meta(meta)?;
    let codecs = sharding
        .as_ref()
        .map(|s| s.inner_codecs.as_slice())
        .unwrap_or(&meta.codecs);

    for codec in codecs {
        let key = match canonical_codec_name(&codec.name) {
            "fixedscaleoffset" | "delta" | "quantize" => Some("astype"),
            "astype" => Some("encode_dtype"),
            _ => None,
        };
        if let Some(field) = key
            && let Some(dtype_str) = codec.configuration.get(field).and_then(Value::as_str)
            && let Ok((dt, _)) = crate::parse_codec_dtype(dtype_str)
        {
            max_bps = max_bps.max(dt.bytes_per_sample());
        }
    }
    Ok(max_bps)
}

fn parse_bytes_endian(cfg: &Value, require_endian: bool) -> Result<Endianness, ZarrError> {
    crate::parse_bytes_codec_endian(cfg, require_endian, "codecs[].configuration.endian")
}

fn resolve_stage_plan(
    meta: &ArrayMeta,
    chunk_shape: &[u64],
    codecs: &[CodecSpec],
    chunk_key: &str,
) -> Result<(usize, Vec<StageLayout>), ZarrError> {
    let mut cur_dtype = meta.stored_dtype()?;
    let mut cur_endian = meta.endianness;
    let mut cur_shape = chunk_shape.to_vec();
    let mut cur_bytes = expected_chunk_bytes(chunk_shape, cur_dtype, chunk_key)?;
    let logical_bytes = cur_bytes;
    let mut pending_checksums = 0usize;
    let mut seen_pcodec = false;
    let mut stages = Vec::with_capacity(codecs.len());

    for codec in codecs {
        let pending_checksum_bytes = 4 * pending_checksums;
        let after_pcodec = seen_pcodec;
        let logical_dtype = cur_dtype;
        let logical_endian = cur_endian;
        let mut wire_dtype = cur_dtype;
        let mut wire_endian = cur_endian;
        let mut wire_bytes = cur_bytes;

        let op = match canonical_codec_name(&codec.name) {
            "crc32c" => {
                pending_checksums += 1;
                StageOp::Crc32c
            }
            "fletcher32" => {
                pending_checksums += 1;
                StageOp::Fletcher32
            }
            "gzip" => StageOp::Gzip,
            "zlib" => StageOp::Zlib,
            "zstd" => StageOp::Zstd,
            "lz4" => StageOp::Lz4,
            "blosc" => StageOp::Blosc,
            "shuffle" => {
                let elem_size = codec
                    .configuration
                    .get("elementsize")
                    .and_then(Value::as_u64)
                    .map(|v| v as usize);
                StageOp::Shuffle(elem_size)
            }
            "bitshuffle" => {
                let elem_size = codec
                    .configuration
                    .get("elementsize")
                    .and_then(Value::as_u64)
                    .map(|v| v as usize);
                StageOp::BitShuffle(elem_size)
            }
            "bytes" => {
                let endian =
                    parse_bytes_endian(&codec.configuration, cur_dtype.bytes_per_sample() > 1)?;
                wire_endian = endian;
                StageOp::Bytes(endian)
            }
            "transpose" => {
                let order =
                    parse_transpose_order(&codec.configuration, cur_shape.len(), chunk_key)?;
                let input_shape = cur_shape;
                cur_shape = order.iter().map(|&ax| input_shape[ax]).collect();
                StageOp::Transpose { order, input_shape }
            }
            "bitround" => {
                scientific::validate_bitround_config(&codec.configuration, cur_dtype, chunk_key)?;
                StageOp::BitRound
            }
            "quantize" => {
                let (wd, we) = scientific::parse_quantize_config(
                    &codec.configuration,
                    cur_dtype,
                    cur_endian,
                    chunk_key,
                )?;
                wire_dtype = wd;
                wire_endian = we;
                wire_bytes = expected_chunk_bytes(chunk_shape, wire_dtype, chunk_key)?;
                StageOp::Quantize
            }
            "fixedscaleoffset" => {
                let fso = scientific::parse_fixedscaleoffset_config(
                    &codec.configuration,
                    cur_dtype,
                    cur_endian,
                    chunk_key,
                )?;
                wire_dtype = fso.wire_dtype;
                wire_endian = fso.wire_endian;
                wire_bytes = expected_chunk_bytes(chunk_shape, wire_dtype, chunk_key)?;
                StageOp::FixedScaleOffset {
                    scale: fso.scale,
                    offset: fso.offset,
                }
            }
            "delta" => {
                let (wd, we) = scientific::parse_delta_config(
                    &codec.configuration,
                    cur_dtype,
                    cur_endian,
                    chunk_key,
                )?;
                wire_dtype = wd;
                wire_endian = we;
                wire_bytes = expected_chunk_bytes(chunk_shape, wire_dtype, chunk_key)?;
                StageOp::Delta
            }
            "astype" => {
                let (wd, we) = scientific::parse_astype_config(
                    &codec.configuration,
                    cur_dtype,
                    chunk_key,
                )?;
                wire_dtype = wd;
                wire_endian = we;
                wire_bytes = expected_chunk_bytes(chunk_shape, wire_dtype, chunk_key)?;
                StageOp::AsType
            }
            "pcodec" => {
                scientific::validate_pcodec_dtype(cur_dtype, chunk_key)?;
                seen_pcodec = true;
                StageOp::Pcodec
            }
            _ => {
                return Err(ZarrError::UnsupportedCodec {
                    codec: codec.name.clone(),
                    chunk_key: chunk_key.to_string(),
                    supported: SUPPORTED_CODECS,
                });
            }
        };

        stages.push(StageLayout {
            op,
            logical_dtype,
            logical_endian,
            wire_dtype,
            wire_endian,
            wire_bytes,
            pending_checksum_bytes,
            after_pcodec,
        });
        cur_dtype = wire_dtype;
        cur_endian = wire_endian;
        cur_bytes = wire_bytes;
    }

    Ok((logical_bytes, stages))
}

/// Decode a raw chunk payload with an explicit chunk shape and codec list (also usable by
/// inner chunks of a v3 shard).
pub fn decode_chunk_with_shape(
    meta: &ArrayMeta,
    chunk_shape: &[u64],
    codecs: &[CodecSpec],
    raw: &[u8],
    chunk_key: &str,
) -> Result<Vec<u8>, ZarrError> {
    meta.require_readable()?;
    let (logical_bytes, stages) = resolve_stage_plan(meta, chunk_shape, codecs, chunk_key)?;
    let mut buf = raw.to_vec();
    let mut endian_handled = false;

    // Decode runs in reverse of declared (encode) order: outermost bytes-to-bytes first, then
    // array-to-bytes (`bytes`), then array-to-array (`transpose`, `fixedscaleoffset`, `delta`,
    // `astype`, `bitround`, `quantize`).
    for stage in stages.iter().rev() {
        let stage_expected = stage
            .wire_bytes
            .saturating_add(stage.pending_checksum_bytes);
        match &stage.op {
            StageOp::Crc32c => {
                let Some((body, tail)) = buf.split_last_chunk::<4>() else {
                    return Err(ZarrError::Codec {
                        codec: "crc32c".into(),
                        chunk_key: chunk_key.to_string(),
                        detail: format!("truncated crc32c payload: {} bytes (need >= 4)", buf.len()),
                    });
                };
                let expected_crc = u32::from_le_bytes(*tail);
                let actual_crc = crate::codec_primitives::crc32c(body);
                let body_len = body.len();
                if actual_crc != expected_crc {
                    return Err(ZarrError::Codec {
                        codec: "crc32c".into(),
                        chunk_key: chunk_key.to_string(),
                        detail: format!(
                            "crc32c mismatch (expected 0x{expected_crc:08x}, got 0x{actual_crc:08x})"
                        ),
                    });
                }
                buf.truncate(body_len);
            }
            StageOp::Fletcher32 => {
                let Some((body, tail)) = buf.split_last_chunk::<4>() else {
                    return Err(ZarrError::Codec {
                        codec: "fletcher32".into(),
                        chunk_key: chunk_key.to_string(),
                        detail: format!(
                            "truncated fletcher32 payload: {} bytes (need >= 4)",
                            buf.len()
                        ),
                    });
                };
                let expected_sum = u32::from_le_bytes(*tail);
                let actual_sum = hdf5_fletcher32(body);
                let body_len = body.len();
                if actual_sum != expected_sum {
                    return Err(ZarrError::Codec {
                        codec: "fletcher32".into(),
                        chunk_key: chunk_key.to_string(),
                        detail: format!(
                            "fletcher32 checksum mismatch (expected 0x{expected_sum:08x}, got 0x{actual_sum:08x})"
                        ),
                    });
                }
                buf.truncate(body_len);
            }
            StageOp::Gzip => {
                buf = if stage.after_pcodec {
                    decompress_bounded(&buf, "gzip", chunk_key, |s, cap| {
                        decompress_gzip(s, cap, chunk_key)
                    })?
                } else {
                    decompress_gzip(&buf, stage_expected, chunk_key)?
                };
            }
            StageOp::Zlib => {
                buf = if stage.after_pcodec {
                    decompress_bounded(&buf, "zlib", chunk_key, |s, cap| {
                        decompress_zlib(s, cap, chunk_key)
                    })?
                } else {
                    decompress_zlib(&buf, stage_expected, chunk_key)?
                };
            }
            StageOp::Zstd => {
                buf = if stage.after_pcodec {
                    decompress_bounded(&buf, "zstd", chunk_key, |s, cap| {
                        decompress_zstd(s, cap, chunk_key)
                    })?
                } else {
                    decompress_zstd(&buf, stage_expected, chunk_key)?
                };
            }
            StageOp::Lz4 => {
                let cap = if stage.after_pcodec {
                    MAX_DECODED_CHUNK_BYTES
                } else {
                    stage_expected
                };
                buf = decompress_lz4(&buf, cap, chunk_key)?;
            }
            StageOp::Blosc => {
                let cap = if stage.after_pcodec {
                    MAX_DECODED_CHUNK_BYTES
                } else {
                    stage_expected
                };
                buf = crate::blosc::decompress_blosc(&buf, cap, chunk_key)?;
            }
            StageOp::Shuffle(explicit) => {
                let elem_size = explicit.unwrap_or_else(|| stage.wire_dtype.bytes_per_sample());
                buf = unshuffle_bytes(&buf, elem_size, chunk_key)?;
            }
            StageOp::BitShuffle(explicit) => {
                let elem_size = explicit.unwrap_or_else(|| stage.wire_dtype.bytes_per_sample());
                buf = unbitshuffle_bytes(&buf, elem_size, chunk_key)?;
            }
            StageOp::Bytes(endian) => {
                ensure_exact_len(&buf, stage.wire_bytes, "bytes", chunk_key)?;
                convert_endian_to_native(&mut buf, stage.wire_dtype.component_bytes(), *endian);
                endian_handled = true;
            }
            StageOp::Transpose { order, input_shape } => {
                ensure_exact_len(&buf, stage.wire_bytes, "transpose", chunk_key)?;
                buf = untranspose(
                    &buf,
                    input_shape,
                    order,
                    stage.wire_dtype.bytes_per_sample(),
                    chunk_key,
                )?;
            }
            StageOp::BitRound => {
                ensure_exact_len(&buf, stage.wire_bytes, "bitround", chunk_key)?;
            }
            StageOp::Quantize => {
                ensure_exact_len(&buf, stage.wire_bytes, "quantize", chunk_key)?;
                if stage.wire_dtype != stage.logical_dtype
                    || (!endian_handled && stage.wire_endian != stage.logical_endian)
                {
                    let in_endian = if endian_handled {
                        native_endian()
                    } else {
                        stage.wire_endian
                    };
                    buf = scientific::decode_astype(
                        &buf,
                        stage.wire_dtype,
                        in_endian,
                        stage.logical_dtype,
                        chunk_key,
                    )?;
                    endian_handled = true;
                }
            }
            StageOp::FixedScaleOffset { scale, offset } => {
                ensure_exact_len(&buf, stage.wire_bytes, "fixedscaleoffset", chunk_key)?;
                let in_endian = if endian_handled {
                    native_endian()
                } else {
                    stage.wire_endian
                };
                buf = scientific::decode_fixedscaleoffset(
                    &buf,
                    stage.wire_dtype,
                    in_endian,
                    stage.logical_dtype,
                    *scale,
                    *offset,
                    chunk_key,
                )?;
                endian_handled = true;
            }
            StageOp::Delta => {
                ensure_exact_len(&buf, stage.wire_bytes, "delta", chunk_key)?;
                let in_endian = if endian_handled {
                    native_endian()
                } else {
                    stage.wire_endian
                };
                buf = scientific::decode_delta(
                    &buf,
                    stage.wire_dtype,
                    in_endian,
                    stage.logical_dtype,
                    chunk_key,
                )?;
                endian_handled = true;
            }
            StageOp::AsType => {
                ensure_exact_len(&buf, stage.wire_bytes, "astype", chunk_key)?;
                let in_endian = if endian_handled {
                    native_endian()
                } else {
                    stage.wire_endian
                };
                buf = scientific::decode_astype(
                    &buf,
                    stage.wire_dtype,
                    in_endian,
                    stage.logical_dtype,
                    chunk_key,
                )?;
                endian_handled = true;
            }
            StageOp::Pcodec => {
                let expected_elems = stage.wire_bytes / stage.wire_dtype.bytes_per_sample();
                buf = scientific::decode_pcodec(&buf, stage.wire_dtype, expected_elems, chunk_key)?;
                endian_handled = true;
            }
        }
    }

    // Verify final decoded length matches declared chunk shape.
    ensure_exact_len(&buf, logical_bytes, "chunk", chunk_key)?;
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
    meta.require_readable()?;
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
    for codec in meta.codecs.iter().rev() {
        match canonical_codec_name(&codec.name) {
            "vlen-utf8" => {}
            "crc32c" => {
                let Some((body, tail)) = buf.split_last_chunk::<4>() else {
                    return Err(ZarrError::Codec {
                        codec: "crc32c".into(),
                        chunk_key: chunk_key.to_string(),
                        detail: format!("truncated crc32c payload: {} bytes (need >= 4)", buf.len()),
                    });
                };
                let expected_crc = u32::from_le_bytes(*tail);
                let actual_crc = crate::codec_primitives::crc32c(body);
                let body_len = body.len();
                if actual_crc != expected_crc {
                    return Err(ZarrError::Codec {
                        codec: "crc32c".into(),
                        chunk_key: chunk_key.to_string(),
                        detail: format!(
                            "crc32c mismatch (expected 0x{expected_crc:08x}, got 0x{actual_crc:08x})"
                        ),
                    });
                }
                buf.truncate(body_len);
            }
            "gzip" => {
                buf = match fixed_expected {
                    Some(exp) => decompress_gzip(&buf, exp, chunk_key)?,
                    None => decompress_bounded(&buf, "gzip", chunk_key, |s, cap| {
                        decompress_gzip(s, cap, chunk_key)
                    })?,
                };
            }
            "zlib" => {
                buf = match fixed_expected {
                    Some(exp) => decompress_zlib(&buf, exp, chunk_key)?,
                    None => decompress_bounded(&buf, "zlib", chunk_key, |s, cap| {
                        decompress_zlib(s, cap, chunk_key)
                    })?,
                };
            }
            "zstd" => {
                buf = match fixed_expected {
                    Some(exp) => decompress_zstd(&buf, exp, chunk_key)?,
                    None => decompress_bounded(&buf, "zstd", chunk_key, |s, cap| {
                        decompress_zstd(s, cap, chunk_key)
                    })?,
                };
            }
            "lz4" => {
                let cap = fixed_expected.unwrap_or(MAX_DECODED_CHUNK_BYTES);
                buf = decompress_lz4(&buf, cap, chunk_key)?;
            }
            "blosc" => {
                let cap = fixed_expected.unwrap_or(MAX_DECODED_CHUNK_BYTES);
                buf = crate::blosc::decompress_blosc(&buf, cap, chunk_key)?;
            }
            "bytes" => {
                if let (Some((_, swap_unit, _)), Some(exp)) = (fixed_spec, fixed_expected) {
                    let endian = parse_bytes_endian(&codec.configuration, swap_unit > 1)?;
                    ensure_exact_len(&buf, exp, "bytes", chunk_key)?;
                    convert_endian_to_native(&mut buf, swap_unit, endian);
                    endian_handled = true;
                }
            }
            other => {
                let _ = other;
                return Err(ZarrError::UnsupportedCodec {
                    codec: codec.name.clone(),
                    chunk_key: chunk_key.to_string(),
                    supported: SUPPORTED_CODECS,
                });
            }
        }
    }

    if let Some(exp) = fixed_expected {
        ensure_exact_len(&buf, exp, "string", chunk_key)?;
    }

    match sd {
        StringDtype::FixedBytes(n) => {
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
            let Some((count_bytes, _)) = buf.split_first_chunk::<4>() else {
                return Err(ZarrError::Codec {
                    codec: "vlen-utf8".into(),
                    chunk_key: chunk_key.to_string(),
                    detail: format!("truncated vlen-utf8 header ({} < 4 bytes)", buf.len()),
                });
            };
            let count = u32::from_le_bytes(*count_bytes) as usize;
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
                let Some(&slen_bytes) = buf.get(pos..).and_then(|s| s.first_chunk::<4>()) else {
                    return Err(ZarrError::Codec {
                        codec: "vlen-utf8".into(),
                        chunk_key: chunk_key.to_string(),
                        detail: format!("truncated item {i} length prefix in vlen-utf8"),
                    });
                };
                let slen = u32::from_le_bytes(slen_bytes) as usize;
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
    // An LZ4 block expands at most 255 times, so a larger claim is false whatever the block holds.
    if declared > (src.len() - 4).saturating_mul(255) {
        return Err(ZarrError::Codec {
            codec: "lz4".into(),
            chunk_key: chunk_key.into(),
            detail: format!(
                "lz4 header declares {declared} bytes, more than {} input bytes can decode to",
                src.len() - 4
            ),
        });
    }
    let mut out = Vec::new();
    out.try_reserve_exact(declared).map_err(|e| ZarrError::Codec {
        codec: "lz4".into(),
        chunk_key: chunk_key.into(),
        detail: e.to_string(),
    })?;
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

fn lz4_error(chunk_key: &str, detail: impl Into<String>) -> ZarrError {
    ZarrError::Codec {
        codec: "lz4".into(),
        chunk_key: chunk_key.into(),
        detail: detail.into(),
    }
}

/// Decode one LZ4 frame. The container is parsed here and each block is decoded straight into
/// the output by `lz4_flex`; stored (uncompressed) blocks are copied once.
///
/// A frame is complete only when its EndMark (and content checksum, when the header announces
/// one) has been read, so every proper prefix of a frame is an error. Header, block and content
/// checksums are verified, and a declared content size must match the decoded length. Content
/// size, block checksums and content checksum are optional in the format and may be absent.
/// Frames that need a dictionary are rejected. Bytes after the frame are ignored, as
/// `lz4.frame.decompress` ignores them.
///
/// Memory is reserved and written in proportion to the input. The header's content size
/// (rejected when above `expected`) is reserved up front, capped at 255 times the input length,
/// which is the most LZ4 can expand it to. Without one the vector starts at four times the input
/// length, capped at `expected`, and grows as blocks arrive.
fn decompress_lz4_frame(
    src: &[u8],
    expected: usize,
    chunk_key: &str,
) -> Result<Vec<u8>, ZarrError> {
    const WINDOW: usize = 64 * 1024;
    let error = |detail: &str| lz4_error(chunk_key, detail);
    let word_at = |pos: usize, what: &str| {
        src.get(pos..)
            .and_then(|tail| tail.first_chunk::<4>())
            .map(|bytes| u32::from_le_bytes(*bytes))
            .ok_or_else(|| lz4_error(chunk_key, format!("truncated lz4 frame: missing {what}")))
    };

    // Magic(4) FLG(1) BD(1) [content size(8)] [dictionary id(4)] header checksum(1).
    if src.len() < 7 {
        return Err(error("truncated lz4 frame header"));
    }
    if src[..4] != [0x04, 0x22, 0x4D, 0x18] {
        return Err(error("not an lz4 frame"));
    }
    let (flg, bd) = (src[4], src[5]);
    if flg >> 6 != 0b01 {
        return Err(lz4_error(
            chunk_key,
            format!("unsupported lz4 frame version {}", flg >> 6),
        ));
    }
    if flg & 0x02 != 0 || bd & 0x8F != 0 {
        return Err(error("lz4 frame header has reserved bits set"));
    }
    if flg & 0x01 != 0 {
        return Err(error("lz4 frames that need a dictionary are not supported"));
    }
    let linked = flg & 0x20 == 0;
    let block_checksums = flg & 0x10 != 0;
    let max_block = match bd >> 4 {
        4 => 64 * 1024,
        5 => 256 * 1024,
        6 => 1024 * 1024,
        7 => 4 * 1024 * 1024,
        _ => return Err(error("unsupported lz4 frame block size")),
    };
    let mut pos = 6;
    let mut content_size = None;
    if flg & 0x08 != 0 {
        let Some(bytes) = src[pos..].first_chunk::<8>() else {
            return Err(error("truncated lz4 frame header"));
        };
        content_size = Some(u64::from_le_bytes(*bytes));
        pos += 8;
    }
    let Some(&header_checksum) = src.get(pos) else {
        return Err(error("truncated lz4 frame header"));
    };
    if (XxHash32::oneshot(0, &src[4..pos]) >> 8) as u8 != header_checksum {
        return Err(error("lz4 frame header checksum mismatch"));
    }
    pos += 1;

    if let Some(size) = content_size.filter(|&size| size > expected as u64) {
        return Err(lz4_error(
            chunk_key,
            format!("lz4 frame content size {size} exceeds expected {expected}"),
        ));
    }
    // The most this frame may decode to: what its header declares, else the caller's limit.
    let limit = content_size.map_or(expected, |size| size as usize);
    // Reserve what the header declares. Without a declared size `expected` may be the 128 MiB
    // cap, so start from four times the input and let the vector grow from there.
    let reserve = match content_size {
        Some(_) => limit.min(src.len().saturating_mul(255)),
        None => limit.min(src.len().saturating_mul(4)),
    };
    let mut out = Vec::new();
    out.try_reserve_exact(reserve)
        .map_err(|e| lz4_error(chunk_key, e.to_string()))?;

    let mut content_hasher = (flg & 0x04 != 0).then(|| XxHash32::with_seed(0));
    loop {
        let block_info = word_at(pos, "block size or end mark")?;
        pos += 4;
        if block_info == 0 {
            break; // EndMark
        }
        let stored = block_info & 0x8000_0000 != 0;
        let len = (block_info & 0x7FFF_FFFF) as usize;
        if len > max_block {
            return Err(error("lz4 frame block exceeds the frame's block size"));
        }
        let Some(block) = src.get(pos..pos + len) else {
            return Err(error("truncated lz4 frame block"));
        };
        pos += len;
        if block_checksums {
            if XxHash32::oneshot(0, block) != word_at(pos, "block checksum")? {
                return Err(error("lz4 frame block checksum mismatch"));
            }
            pos += 4;
        }

        let start = out.len();
        let room = limit - start;
        if stored {
            if len > room {
                return Err(lz4_error(
                    chunk_key,
                    format!("lz4 frame output exceeds {limit} bytes"),
                ));
            }
            out.try_reserve(len)
                .map_err(|e| lz4_error(chunk_key, e.to_string()))?;
            out.extend_from_slice(block);
        } else {
            // Safe-mode `lz4_flex` writes into an initialised slice. Its length is bounded by the
            // block size, the output limit and LZ4's maximum expansion of this block.
            let fill = max_block.min(room).min(len.saturating_mul(255));
            out.try_reserve(fill)
                .map_err(|e| lz4_error(chunk_key, e.to_string()))?;
            out.resize(start + fill, 0);
            let (decoded, target) = out.split_at_mut(start);
            let written = if linked && start > 0 {
                let window = &decoded[start.saturating_sub(WINDOW)..];
                lz4_flex::block::decompress_into_with_dict(block, target, window)
            } else {
                lz4_flex::block::decompress_into(block, target)
            }
            .map_err(|e| lz4_error(chunk_key, e.to_string()))?;
            out.truncate(start + written);
        }
        if let Some(hasher) = &mut content_hasher {
            std::hash::Hasher::write(hasher, &out[start..]);
        }
    }

    if let Some(size) = content_size.filter(|&size| size != out.len() as u64) {
        return Err(lz4_error(
            chunk_key,
            format!(
                "lz4 frame decoded {} bytes, header declared {size}",
                out.len()
            ),
        ));
    }
    if let Some(hasher) = content_hasher
        && hasher.finish_32() != word_at(pos, "content checksum")?
    {
        return Err(error("lz4 frame content checksum mismatch"));
    }
    Ok(out)
}

#[cfg(test)]
pub(crate) fn decompress_lz4_frame_for_test(
    src: &[u8],
    expected: usize,
    chunk_key: &str,
) -> Result<Vec<u8>, ZarrError> {
    decompress_lz4_frame(src, expected, chunk_key)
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlaneChecksum {
    Crc32c,
    Fletcher32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlaneCompressor {
    Gzip,
    Zlib,
    Zstd,
    Lz4,
    Blosc,
}

/// Precompiled N-D → 2-D byte-plane extraction plan that algebraically composes any single
/// `Transpose` permutation with pinned non-spatial coordinates and `(y_axis, x_axis)` into affine
/// byte strides, enabling zero-copy raw reads, selective Blosc block decompression, and
/// L2-resident block-streaming gather without materializing the full N-D untransposed volume.
#[derive(Debug, Clone)]
pub(crate) struct PlaneSlicePlan {
    pub(crate) outer_checksums: Vec<PlaneChecksum>,
    pub(crate) compressor: Option<PlaneCompressor>,
    pub(crate) wire_total_bytes: usize,
    pub(crate) wire_endian: Endianness,
    pub(crate) needs_byte_swap: bool,
    pub(crate) dtype: SampleType,
    pub(crate) elem_size: usize,
    pub(crate) ch: usize,
    pub(crate) cw: usize,
    pub(crate) base_bytes: usize,
    pub(crate) y_stride_bytes: usize,
    pub(crate) x_stride_bytes: usize,
}

impl PlaneSlicePlan {
    /// Compile a fused 2-D plane plan for `(meta, chunk_shape, codecs)` if the codec chain is
    /// eligible (optional outer checksums + at most one bytes-to-bytes compressor + optional
    /// `bytes` endianness + at most one `transpose`). Returns `Ok(None)` when the chain contains
    /// whole-chunk array-to-array filters (`fixedscaleoffset`, `delta`, `astype`, `pcodec`, etc.)
    /// so callers fall back cleanly to the general full-volume decoder.
    pub(crate) fn try_compile(
        meta: &ArrayMeta,
        chunk_shape: &[u64],
        codecs: &[CodecSpec],
        y_axis: usize,
        x_axis: usize,
        local_non_spatial: &[(usize, usize)],
        chunk_key: &str,
    ) -> Result<Option<Self>, ZarrError> {
        let dtype = meta.numeric_dtype()?;
        // Byte-plane extraction supports all fixed-width numeric dtypes (including Int64/Uint64
        // and CF `_Unsigned` integer reinterpretations, since stored and logical widths match).
        if !matches!(
            dtype,
            SampleType::Uint8
                | SampleType::Bool
                | SampleType::Uint16
                | SampleType::Int8
                | SampleType::Int16
                | SampleType::Uint32
                | SampleType::Int32
                | SampleType::Uint64
                | SampleType::Int64
                | SampleType::Float16
                | SampleType::Float32
                | SampleType::Float64
        ) {
            return Ok(None);
        }

        let (logical_bytes, stages) =
            resolve_stage_plan(meta, chunk_shape, codecs, chunk_key)?;
        let rank = chunk_shape.len();
        if y_axis >= rank || x_axis >= rank || y_axis == x_axis {
            return Ok(None);
        }
        let elem_size = dtype.bytes_per_sample();

        let mut outer_checksums = Vec::new();
        let mut compressor: Option<PlaneCompressor> = None;
        let mut wire_endian = meta.endianness;
        let mut transpose_order: Option<Vec<usize>> = None;
        let mut seen_bytes = false;
        let mut seen_bytes_or_array = false;

        // Inspect in decode order (reverse of encode order).
        for stage in stages.iter().rev() {
            match &stage.op {
                StageOp::Crc32c => {
                    if compressor.is_some() || seen_bytes_or_array {
                        return Ok(None);
                    }
                    outer_checksums.push(PlaneChecksum::Crc32c);
                }
                StageOp::Fletcher32 => {
                    if compressor.is_some() || seen_bytes_or_array {
                        return Ok(None);
                    }
                    outer_checksums.push(PlaneChecksum::Fletcher32);
                }
                StageOp::Gzip | StageOp::Zlib | StageOp::Zstd | StageOp::Lz4 | StageOp::Blosc => {
                    if compressor.is_some() || seen_bytes_or_array || stage.after_pcodec {
                        return Ok(None);
                    }
                    compressor = Some(match stage.op {
                        StageOp::Gzip => PlaneCompressor::Gzip,
                        StageOp::Zlib => PlaneCompressor::Zlib,
                        StageOp::Zstd => PlaneCompressor::Zstd,
                        StageOp::Lz4 => PlaneCompressor::Lz4,
                        StageOp::Blosc => PlaneCompressor::Blosc,
                        _ => unreachable!(),
                    });
                }
                StageOp::Bytes(endian) => {
                    if seen_bytes {
                        // Decline repeated `bytes` stages so malformed double-swap chains stay
                        // on the full decoder and match its exact behavior.
                        return Ok(None);
                    }
                    seen_bytes = true;
                    seen_bytes_or_array = true;
                    wire_endian = *endian;
                }
                StageOp::Transpose { order, .. } => {
                    seen_bytes_or_array = true;
                    if transpose_order.is_some() || order.len() != rank {
                        return Ok(None);
                    }
                    transpose_order = Some(order.clone());
                }
                _ => return Ok(None),
            }
        }

        let perm: Vec<usize> = transpose_order.unwrap_or_else(|| (0..rank).collect());
        let mut stride_bytes = vec![0usize; rank];
        let mut s = elem_size;
        for &logical_ax in perm.iter().rev() {
            if logical_ax >= rank {
                return Ok(None);
            }
            stride_bytes[logical_ax] = s;
            let Some(next) = s.checked_mul(chunk_shape[logical_ax] as usize) else {
                return Ok(None);
            };
            s = next;
        }
        if s != logical_bytes {
            return Ok(None);
        }

        let mut base_bytes = 0usize;
        for &(ax, coord) in local_non_spatial {
            if ax >= rank || coord >= chunk_shape[ax] as usize {
                return Ok(None);
            }
            let Some(term) = coord.checked_mul(stride_bytes[ax]) else {
                return Ok(None);
            };
            let Some(sum) = base_bytes.checked_add(term) else {
                return Ok(None);
            };
            base_bytes = sum;
        }

        let ch = chunk_shape[y_axis] as usize;
        let cw = chunk_shape[x_axis] as usize;
        let y_stride_bytes = stride_bytes[y_axis];
        let x_stride_bytes = stride_bytes[x_axis];
        let plane_bytes = ch.saturating_mul(cw).saturating_mul(elem_size);

        // Dense contiguous whole-chunk planes (e.g. 2-D [Y, X] or singleton [1, Y, X])
        // are faster on the standard bulk decode path than block-streaming scatter.
        if plane_bytes == logical_bytes
            && base_bytes == 0
            && x_stride_bytes == elem_size
            && y_stride_bytes == cw.saturating_mul(elem_size)
        {
            return Ok(None);
        }

        let needs_byte_swap =
            seen_bytes && dtype.component_bytes() > 1 && wire_endian != native_endian();

        Ok(Some(Self {
            outer_checksums,
            compressor,
            wire_total_bytes: logical_bytes,
            wire_endian,
            needs_byte_swap,
            dtype,
            elem_size,
            ch,
            cw,
            base_bytes,
            y_stride_bytes,
            x_stride_bytes,
        }))
    }

    /// Strip & verify outer checksums in place on a borrowed slice (zero allocation).
    pub(crate) fn verify_outer_checksums<'a>(
        &self,
        mut raw: &'a [u8],
        chunk_key: &str,
    ) -> Result<&'a [u8], ZarrError> {
        for &ck in &self.outer_checksums {
            match ck {
                PlaneChecksum::Crc32c => {
                    let Some((body, tail)) = raw.split_last_chunk::<4>() else {
                        return Err(ZarrError::Codec {
                            codec: "crc32c".into(),
                            chunk_key: chunk_key.to_string(),
                            detail: format!(
                                "truncated crc32c payload: {} bytes (need >= 4)",
                                raw.len()
                            ),
                        });
                    };
                    let expected = u32::from_le_bytes(*tail);
                    let actual = crate::codec_primitives::crc32c(body);
                    if actual != expected {
                        return Err(ZarrError::Codec {
                            codec: "crc32c".into(),
                            chunk_key: chunk_key.to_string(),
                            detail: format!(
                                "crc32c mismatch (expected 0x{expected:08x}, got 0x{actual:08x})"
                            ),
                        });
                    }
                    raw = body;
                }
                PlaneChecksum::Fletcher32 => {
                    let Some((body, tail)) = raw.split_last_chunk::<4>() else {
                        return Err(ZarrError::Codec {
                            codec: "fletcher32".into(),
                            chunk_key: chunk_key.to_string(),
                            detail: format!(
                                "truncated fletcher32 payload: {} bytes (need >= 4)",
                                raw.len()
                            ),
                        });
                    };
                    let expected = u32::from_le_bytes(*tail);
                    let actual = hdf5_fletcher32(body);
                    if actual != expected {
                        return Err(ZarrError::Codec {
                            codec: "fletcher32".into(),
                            chunk_key: chunk_key.to_string(),
                            detail: format!(
                                "fletcher32 checksum mismatch (expected 0x{expected:08x}, got 0x{actual:08x})"
                            ),
                        });
                    }
                    raw = body;
                }
            }
        }
        Ok(raw)
    }

    /// Decompress a single-frame compressed slice directly without `raw.to_vec()`.
    pub(crate) fn decompress_single_frame(
        &self,
        comp: PlaneCompressor,
        src: &[u8],
        chunk_key: &str,
    ) -> Result<Vec<u8>, ZarrError> {
        let out = match comp {
            PlaneCompressor::Gzip => decompress_gzip(src, self.wire_total_bytes, chunk_key)?,
            PlaneCompressor::Zlib => decompress_zlib(src, self.wire_total_bytes, chunk_key)?,
            PlaneCompressor::Zstd => decompress_zstd(src, self.wire_total_bytes, chunk_key)?,
            PlaneCompressor::Lz4 => decompress_lz4(src, self.wire_total_bytes, chunk_key)?,
            PlaneCompressor::Blosc => {
                crate::blosc::decompress_blosc(src, self.wire_total_bytes, chunk_key)?
            }
        };
        if out.len() < self.wire_total_bytes {
            return Err(ZarrError::Codec {
                codec: "chunk".into(),
                chunk_key: chunk_key.to_string(),
                detail: format!(
                    "decoded chunk len {} smaller than expected {}",
                    out.len(),
                    self.wire_total_bytes
                ),
            });
        }
        Ok(out)
    }

    /// Gather a native-endian contiguous C-order 2-D byte plane from `src` starting at
    /// `base_bytes`, borrowing zero-copy when the plane is contiguous and already native-endian.
    pub(crate) fn gather_plane_bytes<'a>(&self, src: &'a [u8], base_bytes: usize) -> Cow<'a, [u8]> {
        let elem_size = self.elem_size;
        let ch = self.ch;
        let cw = self.cw;
        let ys = self.y_stride_bytes;
        let xs = self.x_stride_bytes;
        let plane_len = ch * cw * elem_size;

        if xs == elem_size && ys == cw * elem_size && !self.needs_byte_swap {
            return Cow::Borrowed(&src[base_bytes..base_bytes + plane_len]);
        }

        let mut plane = vec![0u8; plane_len];
        if xs == elem_size {
            // Contiguous rows with a non-unit row stride (bulk endian swap afterwards if needed).
            let row_bytes = cw * elem_size;
            for ry in 0..ch {
                let src_row = base_bytes + ry * ys;
                let dst_row = ry * row_bytes;
                plane[dst_row..dst_row + row_bytes]
                    .copy_from_slice(&src[src_row..src_row + row_bytes]);
            }
            if self.needs_byte_swap {
                convert_endian_to_native(&mut plane, self.dtype.component_bytes(), self.wire_endian);
            }
            return Cow::Owned(plane);
        }

        // 16x16 cache-tiled gather in wire order, followed by a single bulk endian swap.
        const TILE: usize = 16;
        for by in (0..ch).step_by(TILE) {
            let y_end = (by + TILE).min(ch);
            for bx in (0..cw).step_by(TILE) {
                let x_end = (bx + TILE).min(cw);
                for ry in by..y_end {
                    let row_off = base_bytes + ry * ys;
                    for rx in bx..x_end {
                        let off = row_off + rx * xs;
                        let dst_off = (ry * cw + rx) * elem_size;
                        plane[dst_off..dst_off + elem_size]
                            .copy_from_slice(&src[off..off + elem_size]);
                    }
                }
            }
        }
        if self.needs_byte_swap {
            convert_endian_to_native(&mut plane, self.dtype.component_bytes(), self.wire_endian);
        }
        Cow::Owned(plane)
    }

    /// Stream one L2-resident Blosc block at a time, validating every block in the chunk
    /// (preserving whole-chunk corruption semantics) while scattering only intersecting pixels
    /// into a contiguous 2-D plane (avoiding full-volume allocation and transpose).
    pub(crate) fn stream_blosc_blocks_to_plane_bytes(
        &self,
        dec: &crate::blosc::BloscBlockDecoder<'_>,
        chunk_key: &str,
    ) -> Result<Vec<u8>, ZarrError> {
        let elem_size = self.elem_size;
        let cw = self.cw;
        let mut plane = vec![0u8; self.ch * cw * elem_size];

        let (outer_len, outer_stride, inner_len, inner_stride, outer_is_y) =
            if self.y_stride_bytes >= self.x_stride_bytes {
                (self.ch, self.y_stride_bytes, self.cw, self.x_stride_bytes, true)
            } else {
                (self.cw, self.x_stride_bytes, self.ch, self.y_stride_bytes, false)
            };
        let inner_max_off = inner_len.saturating_sub(1).saturating_mul(inner_stride);
        let bsize = dec.blocksize();

        let mut scratch = crate::blosc::BloscScratch::default();
        let mut block_buf = vec![0u8; dec.max_block_len()];

        for j in 0..dec.nblocks() {
            // Always decode every block into bounded L2 scratch so corrupt blocks anywhere in
            // the chunk surface the exact same error as full-chunk decode.
            let cur_bsize = dec.decode_block_into(j, &mut block_buf, &mut scratch, chunk_key)?;
            let b_lo = j * bsize;
            let b_hi = b_lo + cur_bsize;
            if b_hi <= self.base_bytes {
                continue;
            }
            let o_end = ((b_hi - 1 - self.base_bytes) / outer_stride).min(outer_len - 1);
            let o_start = if b_lo > self.base_bytes + inner_max_off {
                (b_lo - (self.base_bytes + inner_max_off)).div_ceil(outer_stride)
            } else {
                0
            };
            if o_start > o_end {
                continue;
            }

            let blk = &block_buf[..cur_bsize];
            for o in o_start..=o_end {
                let o_base = self.base_bytes + o * outer_stride;
                if o_base >= b_hi {
                    break;
                }
                let i_start = if b_lo > o_base {
                    (b_lo - o_base).div_ceil(inner_stride)
                } else {
                    0
                };
                let i_end = ((b_hi - 1 - o_base) / inner_stride).min(inner_len - 1);
                if i_start > i_end {
                    continue;
                }
                if inner_stride == elem_size && outer_is_y {
                    let rel = (o_base + i_start * elem_size) - b_lo;
                    let dst_off = (o * cw + i_start) * elem_size;
                    let run_bytes = (i_end - i_start + 1) * elem_size;
                    plane[dst_off..dst_off + run_bytes]
                        .copy_from_slice(&blk[rel..rel + run_bytes]);
                } else {
                    for i in i_start..=i_end {
                        let rel = (o_base + i * inner_stride) - b_lo;
                        let dst_px = if outer_is_y { o * cw + i } else { i * cw + o };
                        let dst_off = dst_px * elem_size;
                        plane[dst_off..dst_off + elem_size]
                            .copy_from_slice(&blk[rel..rel + elem_size]);
                    }
                }
            }
        }
        if self.needs_byte_swap {
            convert_endian_to_native(&mut plane, self.dtype.component_bytes(), self.wire_endian);
        }
        Ok(plane)
    }

    /// Decode a raw chunk payload straight to a native-endian contiguous C-order 2-D byte plane,
    /// using zero-copy slicing or L2-resident Blosc block streaming whenever eligible while
    /// preserving whole-chunk validation.
    pub(crate) fn extract_plane_bytes<'a>(
        &self,
        raw: &'a [u8],
        chunk_key: &str,
    ) -> Result<Cow<'a, [u8]>, ZarrError> {
        let payload = self.verify_outer_checksums(raw, chunk_key)?;
        match self.compressor {
            None => {
                ensure_exact_len(payload, self.wire_total_bytes, "chunk", chunk_key)?;
                Ok(self.gather_plane_bytes(payload, self.base_bytes))
            }
            Some(PlaneCompressor::Blosc) => {
                let dec = crate::blosc::BloscBlockDecoder::open(
                    payload,
                    self.wire_total_bytes,
                    chunk_key,
                )?;
                if dec.nbytes() != self.wire_total_bytes {
                    return Err(ZarrError::Codec {
                        codec: "blosc".into(),
                        chunk_key: chunk_key.to_string(),
                        detail: format!(
                            "decoded blosc chunk len {} does not match expected {}",
                            dec.nbytes(),
                            self.wire_total_bytes
                        ),
                    });
                }
                if let Some(mc) = dec.memcpy_slice() {
                    return Ok(self.gather_plane_bytes(mc, self.base_bytes));
                }
                let bsize = dec.blocksize();
                if !dec.do_delta()
                    && self.ch > 0
                    && self.cw > 0
                    && self.y_stride_bytes > 0
                    && self.x_stride_bytes > 0
                    && bsize.is_multiple_of(self.elem_size)
                    && dec.nbytes().is_multiple_of(self.elem_size)
                    && self.base_bytes.is_multiple_of(self.elem_size)
                    && self.y_stride_bytes.is_multiple_of(self.elem_size)
                    && self.x_stride_bytes.is_multiple_of(self.elem_size)
                {
                    return Ok(Cow::Owned(
                        self.stream_blosc_blocks_to_plane_bytes(&dec, chunk_key)?,
                    ));
                }
                let decoded =
                    crate::blosc::decompress_blosc(payload, self.wire_total_bytes, chunk_key)?;
                Ok(Cow::Owned(
                    self.gather_plane_bytes(&decoded, self.base_bytes)
                        .into_owned(),
                ))
            }
            Some(comp) => {
                let decoded = self.decompress_single_frame(comp, payload, chunk_key)?;
                Ok(Cow::Owned(
                    self.gather_plane_bytes(&decoded, self.base_bytes)
                        .into_owned(),
                ))
            }
        }
    }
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
            fill_value_typed: None,
            codecs,
            chunk_key: ChunkKeyEncoding::Default { separator: '/' },
            dimension_names: None,
            attributes: Default::default(),
            unreadable: None,
            cf_unsigned: false,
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
        let crc = crate::codec_primitives::crc32c(&raw);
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
    }

    #[test]
    fn complex_big_endian_swaps_per_component_not_across_re_im() {
        // >c8 (big-endian complex64): byteswapping must use component width 4 (keeping re then im),
        // NOT 8 (which would swap re and im).
        let meta = ArrayMeta::from_v2(
            br#"{"zarr_format":2,"shape":[2,2],"chunks":[2,2],"dtype":">c8"}"#,
            None,
        )
        .unwrap();
        let pairs: [(f32, f32); 4] = [(1.25, -3.5), (-7.0, 0.25), (10.0, 20.0), (-0.5, -1.5)];
        let mut raw = Vec::with_capacity(32);
        for (r, i) in pairs {
            raw.extend_from_slice(&r.to_be_bytes());
            raw.extend_from_slice(&i.to_be_bytes());
        }
        let decoded = decode_chunk_bytes(&meta, &raw, "0.0").unwrap();
        for (idx, (want_r, want_i)) in pairs.iter().enumerate() {
            let r = f32::from_ne_bytes(decoded[idx * 8..idx * 8 + 4].try_into().unwrap());
            let i = f32::from_ne_bytes(decoded[idx * 8 + 4..idx * 8 + 8].try_into().unwrap());
            assert_eq!(r, *want_r);
            assert_eq!(i, *want_i);
        }

        // v3 complex128 with big-endian bytes codec + transpose
        let meta_v3 = ArrayMeta::from_v3(
            br#"{"zarr_format":3,"shape":[2,2],"data_type":"complex128","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,2]}},"codecs":[{"name":"bytes","configuration":{"endian":"big"}}]}"#,
        )
        .unwrap();
        let dpairs: [(f64, f64); 4] = [(1.5, -2.5), (3.25, -4.75), (5.5, 6.5), (-7.25, 8.125)];
        let mut raw_v3 = Vec::with_capacity(64);
        for (r, i) in dpairs {
            raw_v3.extend_from_slice(&r.to_be_bytes());
            raw_v3.extend_from_slice(&i.to_be_bytes());
        }
        let dec_v3 = decode_chunk_bytes(&meta_v3, &raw_v3, "c/0/0").unwrap();
        for (idx, (want_r, want_i)) in dpairs.iter().enumerate() {
            let r = f64::from_ne_bytes(dec_v3[idx * 16..idx * 16 + 8].try_into().unwrap());
            let i = f64::from_ne_bytes(dec_v3[idx * 16 + 8..idx * 16 + 16].try_into().unwrap());
            assert_eq!(r, *want_r);
            assert_eq!(i, *want_i);
        }
    }

    fn b64_decode(s: &str) -> Vec<u8> {
        use base64::Engine;
        base64::engine::general_purpose::STANDARD.decode(s).unwrap()
    }

    #[test]
    #[cfg_attr(
        not(feature = "c-codecs"),
        ignore = "builds its chunks with the zstd encoder, which needs c-codecs"
    )]
    fn v2_and_v3_metadata_decode_identically() {
        use serde_json::json;

        let check = |v2: Value, dtype: &str, codecs: Value, raw: &[u8], expected: &[u8]| {
            let v3 = json!({
                "zarr_format": 3,
                "node_type": "array",
                "shape": v2["shape"],
                "data_type": dtype,
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": v2["chunks"]}},
                "codecs": codecs,
            });
            let v2_meta = ArrayMeta::from_v2_value(&v2, None).unwrap();
            let v3_meta = ArrayMeta::from_v3_value(&v3).unwrap();
            assert_eq!(
                decode_chunk_bytes(&v2_meta, raw, "0.0").unwrap(),
                expected,
                "{v2}"
            );
            assert_eq!(
                decode_chunk_bytes(&v3_meta, raw, "c/0/0").unwrap(),
                expected,
                "{v3}"
            );
        };

        let samples = [1i16, -2, 258, 1024, -12345, 3210];
        let big: Vec<u8> = samples.into_iter().flat_map(i16::to_be_bytes).collect();
        let native: Vec<u8> = samples.into_iter().flat_map(i16::to_ne_bytes).collect();
        check(
            json!({
                "shape": [2, 3], "chunks": [2, 3], "dtype": ">i2",
                "compressor": {"id": "zstd", "level": 3},
            }),
            "int16",
            json!([
                {"name": "bytes", "configuration": {"endian": "big"}},
                {"name": "zstd", "configuration": {"level": 3}},
            ]),
            &compress_zstd(&big),
            &native,
        );

        let samples: [f32; 12] = std::array::from_fn(|i| i as f32 * 0.5 - 2.5);
        let f_order: Vec<u8> = (0..4)
            .flat_map(|col| (0..3).map(move |row| row * 4 + col))
            .flat_map(|i| samples[i].to_le_bytes())
            .collect();
        let native: Vec<u8> = samples.into_iter().flat_map(f32::to_ne_bytes).collect();
        check(
            json!({
                "shape": [3, 4], "chunks": [3, 4], "dtype": "<f4", "order": "F",
                "compressor": {"id": "zlib", "level": 6},
            }),
            "float32",
            json!([
                {"name": "transpose", "configuration": {"order": [1, 0]}},
                {"name": "bytes", "configuration": {"endian": "little"}},
                {"name": "zlib", "configuration": {"level": 6}},
            ]),
            &cogzilla_codec::compress_zlib(&f_order).unwrap(),
            &native,
        );

        let little: Vec<u8> = samples.into_iter().flat_map(f32::to_le_bytes).collect();
        let mut kerchunk = cogzilla_codec::compress_zlib(&shuffle_bytes(&little, 4)).unwrap();
        kerchunk.extend_from_slice(&hdf5_fletcher32(&kerchunk).to_le_bytes());
        check(
            json!({
                "shape": [3, 4], "chunks": [3, 4], "dtype": "<f4",
                "filters": [{"id": "shuffle", "elementsize": 4}, {"id": "zlib"}, {"id": "fletcher32"}],
                "compressor": null,
            }),
            "float32",
            json!([
                {"name": "bytes", "configuration": {"endian": "little"}},
                {"name": "shuffle", "configuration": {"elementsize": 4}},
                {"name": "zlib"},
                {"name": "fletcher32"},
            ]),
            &kerchunk,
            &native,
        );

        let scaled: Vec<u8> = [-7i16, 0, 1, 8, 13, 127]
            .into_iter()
            .flat_map(i16::to_le_bytes)
            .collect();
        let native: Vec<u8> = [98.25f64, 100.0, 100.25, 102.0, 103.25, 131.75]
            .into_iter()
            .flat_map(f64::to_ne_bytes)
            .collect();
        check(
            json!({
                "shape": [2, 3], "chunks": [2, 3], "dtype": "<f8",
                "filters": [
                    {"id": "fixedscaleoffset", "dtype": "<f8", "astype": "<i2", "scale": 4.0, "offset": 100.0},
                    {"id": "shuffle", "elementsize": 2},
                ],
                "compressor": {"id": "zstd", "level": 3},
            }),
            "float64",
            json!([
                {"name": "fixedscaleoffset", "configuration": {"dtype": "<f8", "astype": "<i2", "scale": 4.0, "offset": 100.0}},
                {"name": "bytes", "configuration": {"endian": "little"}},
                {"name": "shuffle", "configuration": {"elementsize": 2}},
                {"name": "zstd", "configuration": {"level": 3}},
            ]),
            &compress_zstd(&shuffle_bytes(&scaled, 2)),
            &native,
        );

        // numcodecs 0.15.1 Blosc(lz4, bitshuffle) on eight rows of [0, ..., 7] as <f4.
        let blosc = b64_decode(
            "AgE0BAABAAAAAQAAOwAAABQAAAAjAAAAHwABAJQToAEAE8gBABPyAQAfAgEAHBP8AQCAAAAAAAAAAAA=",
        );
        let native: Vec<u8> = (0..64)
            .flat_map(|i| ((i % 8) as f32).to_ne_bytes())
            .collect();
        check(
            json!({
                "shape": [8, 8], "chunks": [8, 8], "dtype": "<f4",
                "compressor": {"id": "blosc", "cname": "lz4", "clevel": 5, "shuffle": 2, "blocksize": 0},
            }),
            "float32",
            json!([
                {"name": "bytes", "configuration": {"endian": "little"}},
                {"name": "blosc", "configuration": {"cname": "lz4", "clevel": 5, "shuffle": "bitshuffle", "typesize": 4, "blocksize": 0}},
            ]),
            &blosc,
            &native,
        );
    }

    #[test]
    fn python_parity_fixedscaleoffset_v2_shuffle_zstd_and_v3_be_blosc() {
        // 1. V2 FixedScaleOffset(f8->i2) + Shuffle(2) + Zstd
        let v2_zarray = br#"{"shape":[2,3],"chunks":[2,3],"dtype":"<f8","fill_value":0.0,"order":"C","filters":[{"id":"fixedscaleoffset","scale":100.0,"offset":250.0,"dtype":"<f8","astype":"<i2"},{"id":"shuffle","elementsize":2}],"dimension_separator":".","compressor":{"id":"zstd","level":3},"zarr_format":2}"#;
        let v2_meta = ArrayMeta::from_v2(v2_zarray, None).unwrap();
        let v2_raw = b64_decode("KLUv/SAMYQAADIahCwCbAAD/CQD/");
        let v2_dec = decode_chunk_bytes(&v2_meta, &v2_raw, "0.0").unwrap();
        let v2_vals: Vec<f64> = v2_dec
            .chunks_exact(8)
            .map(|c| f64::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        let expected = [250.12_f64, 251.34, 249.05, 273.15, 250.0, 248.99];
        assert_eq!(v2_vals, expected);

        // 2. V3 numcodecs.fixedscaleoffset(f8->i2) + bytes(big) + blosc(zstd+shuffle)
        let v3_json = br#"{"shape":[2,3],"data_type":"float64","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,3]}},"chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},"fill_value":0.0,"codecs":[{"name":"numcodecs.fixedscaleoffset","configuration":{"offset":250.0,"scale":100.0,"dtype":"float64","astype":"int16"}},{"name":"bytes","configuration":{"endian":"big"}},{"name":"blosc","configuration":{"typesize":2,"cname":"zstd","clevel":3,"shuffle":"shuffle","blocksize":0}}],"zarr_format":3}"#;
        let v3_meta = ArrayMeta::from_v3(v3_json).unwrap();
        let v3_raw = b64_decode("AgGTAgwAAAAMAAAAHAAAAAAMAIb/oQkLAAD/mw==");
        let v3_dec = decode_chunk_bytes(&v3_meta, &v3_raw, "c/0/0").unwrap();
        let v3_vals: Vec<f64> = v3_dec
            .chunks_exact(8)
            .map(|c| f64::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(v3_vals, expected);
    }

    #[test]
    fn python_parity_fixedscaleoffset_nan_propagation_and_errors() {
        let zarray = br#"{"shape":[2,2],"chunks":[2,2],"dtype":"<f8","fill_value":0.0,"order":"C","filters":[{"id":"fixedscaleoffset","scale":2.0,"offset":1.5,"dtype":"<f8","astype":"<f4"}],"dimension_separator":".","compressor":{"id":"zstd","level":3},"zarr_format":2}"#;
        let meta = ArrayMeta::from_v2(zarray, None).unwrap();
        let raw = b64_decode("KLUv/SAQgQAAAACQQQAAwH8AACDBAABAwA==");
        let dec = decode_chunk_bytes(&meta, &raw, "0.0").unwrap();
        let bits: Vec<u64> = dec
            .chunks_exact(8)
            .map(|c| u64::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(
            bits,
            [4622100592565682176, 9221120237041090560, 13838435755002691584, 0]
        );

        // scale == 0.0 -> ZarrError::Codec
        let zero_scale = make_meta(
            vec![2, 2],
            SampleType::Float64,
            Endianness::Little,
            vec![CodecSpec {
                name: "fixedscaleoffset".into(),
                configuration: serde_json::json!({"scale": 0.0, "offset": 0.0, "dtype": "<f8", "astype": "<i2"}),
            }],
        );
        let err = decode_chunk_bytes(&zero_scale, &[0u8; 8], "c/0/0").unwrap_err();
        assert!(matches!(err, ZarrError::Codec { ref codec, .. } if codec == "fixedscaleoffset"), "{err}");
    }

    #[test]
    fn python_parity_v2_order_f_delta_crossing_i32_max_and_omitted_astype() {
        let zarray = br#"{"shape":[3,4],"chunks":[3,4],"dtype":"<i8","fill_value":0,"order":"F","filters":[{"id":"delta","dtype":"<i8","astype":"<i4"}],"dimension_separator":".","compressor":{"id":"zstd","level":3},"zarr_format":2}"#;
        let meta = ArrayMeta::from_v2(zarray, None).unwrap();
        let raw = b64_decode("KLUv/SAwpQAAYACUNXcADicHgKd78wIAL0hmHRc=");
        let dec = decode_chunk_bytes(&meta, &raw, "0.0").unwrap();
        let vals: Vec<i64> = dec
            .chunks_exact(8)
            .map(|c| i64::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        let expected: Vec<i64> = (0..12).map(|i| 2_000_000_000 + i * 30_000_000).collect();
        assert_eq!(vals, expected);

        // Delta with astype: null (defaults to dtype) and u4 <- i2 wrapping negative deltas
        let meta_null = make_meta(
            vec![4],
            SampleType::Int32,
            Endianness::Little,
            vec![CodecSpec {
                name: "numcodecs.delta".into(),
                configuration: serde_json::json!({"dtype": "int32", "astype": null}),
            }],
        );
        let enc_null: Vec<u8> = [10i32, -3, 5, 2]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let dec_null: Vec<i32> = decode_chunk_bytes(&meta_null, &enc_null, "c/0")
            .unwrap()
            .chunks_exact(4)
            .map(|c| i32::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(dec_null, [10, 7, 12, 14]);

        let meta_u4_i2 = make_meta(
            vec![4],
            SampleType::Uint32,
            Endianness::Little,
            vec![CodecSpec {
                name: "delta".into(),
                configuration: serde_json::json!({"dtype": "<u4", "astype": "<i2"}),
            }],
        );
        let enc_u4_i2: Vec<u8> = [100i16, -5, 20, -10]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let dec_u4_i2: Vec<u32> = decode_chunk_bytes(&meta_u4_i2, &enc_u4_i2, "c/0")
            .unwrap()
            .chunks_exact(4)
            .map(|c| u32::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(dec_u4_i2, [100, 95, 115, 105]);
    }

    #[test]
    fn python_parity_bitround_quantize_and_astype_v2_and_v3() {
        // V3 numcodecs.bitround + numcodecs.astype + bytes + zstd
        let v3_json = br#"{"shape":[2,2],"data_type":"float64","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,2]}},"chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},"fill_value":0.0,"codecs":[{"name":"numcodecs.bitround","configuration":{"keepbits":10}},{"name":"numcodecs.astype","configuration":{"encode_dtype":"<f4","decode_dtype":"<f8"}},{"name":"bytes","configuration":{"endian":"little"}},{"name":"zstd","configuration":{"level":3,"checksum":false}}],"zarr_format":3}"#;
        let v3_meta = ArrayMeta::from_v3(v3_json).unwrap();
        let v3_raw = b64_decode("KLUv/SAQgQAAAACePwBgGsYAgAE5AAAqQg==");
        let v3_bits: Vec<u64> = decode_chunk_bytes(&v3_meta, &v3_raw, "c/0/0")
            .unwrap()
            .chunks_exact(8)
            .map(|c| u64::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(
            v3_bits,
            [4608237949962682368, 13890029238624452608, 4548688400202334208, 4631178160564600832]
        );

        // V2 quantize + bitround + zstd
        let v2_zarray = br#"{"shape":[2,3],"chunks":[2,3],"dtype":"<f8","fill_value":0.0,"order":"C","filters":[{"id":"quantize","digits":3,"dtype":"<f8","astype":"<f8"},{"id":"bitround","keepbits":12}],"dimension_separator":".","compressor":{"id":"zstd","level":3},"zarr_format":2}"#;
        let v2_meta = ArrayMeta::from_v2(v2_zarray, None).unwrap();
        let v2_raw = b64_decode("KLUv/SAw5QAAeAAAoMk/AKDZMOOY6QDwPwUAYGAw8MpgEIgBsA==");
        let v2_bits: Vec<u64> = decode_chunk_bytes(&v2_meta, &v2_raw, "0.0")
            .unwrap()
            .chunks_exact(8)
            .map(|c| u64::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(
            v2_bits,
            [0, 4596380816568745984, 4600884416196116480, 4603576020660912128, 4605379219730464768, 4607182418800017408]
        );

        // Invalid bitround keepbits > 23 for float32 -> Codec error
        let bad_br = make_meta(
            vec![2, 2],
            SampleType::Float32,
            Endianness::Little,
            vec![CodecSpec {
                name: "bitround".into(),
                configuration: serde_json::json!({"keepbits": 24}),
            }],
        );
        let err = decode_chunk_bytes(&bad_br, &[0u8; 16], "c/0/0").unwrap_err();
        assert!(matches!(err, ZarrError::Codec { ref codec, .. } if codec == "bitround"), "{err}");

        // Invalid quantize on integer dtype -> Codec error
        let bad_q = make_meta(
            vec![2, 2],
            SampleType::Int16,
            Endianness::Little,
            vec![CodecSpec {
                name: "quantize".into(),
                configuration: serde_json::json!({"digits": 2}),
            }],
        );
        let err_q = decode_chunk_bytes(&bad_q, &[0u8; 8], "c/0/0").unwrap_err();
        assert!(matches!(err_q, ZarrError::Codec { ref codec, .. } if codec == "quantize"), "{err_q}");
    }

    #[test]
    fn transpose_combined_with_fixedscaleoffset_tracks_wire_vs_logical_elem_size() {
        // Non-square [2, 3] chunk: logical f64 -> fixedscaleoffset(i16) -> transpose([1, 0]) -> bytes(little)
        let samples = [10.0_f64, 11.0, 12.0, 13.0, 14.0, 15.0];
        // Encoded i16 values (scale=10, offset=0): [100, 110, 120, 130, 140, 150]
        // Transposed [3, 2] stored order: [(0,0)=100, (1,0)=130, (0,1)=110, (1,1)=140, (0,2)=120, (1,2)=150]
        let wire: Vec<u8> = [100i16, 130, 110, 140, 120, 150]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let meta = make_meta(
            vec![2, 3],
            SampleType::Float64,
            Endianness::Little,
            vec![
                CodecSpec {
                    name: "numcodecs.fixedscaleoffset".into(),
                    configuration: serde_json::json!({"scale": 10.0, "offset": 0.0, "dtype": "float64", "astype": "int16"}),
                },
                CodecSpec {
                    name: "transpose".into(),
                    configuration: serde_json::json!({"order": [1, 0]}),
                },
                CodecSpec {
                    name: "bytes".into(),
                    configuration: serde_json::json!({"endian": "little"}),
                },
            ],
        );
        let dec = decode_chunk_bytes(&meta, &wire, "c/0/0").unwrap();
        let got: Vec<f64> = dec
            .chunks_exact(8)
            .map(|c| f64::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(got, samples);

        // Chained rectangular transposes: [2, 3] -> [1, 0] -> [3, 2] -> [1, 0] -> [2, 3] (identity).
        let t_codec = CodecSpec {
            name: "transpose".into(),
            configuration: serde_json::json!({"order": [1, 0]}),
        };
        let chained_meta = make_meta(
            vec![2, 3],
            SampleType::Uint8,
            Endianness::Little,
            vec![t_codec.clone(), t_codec],
        );
        let raw = [0u8, 1, 2, 3, 4, 5];
        assert_eq!(decode_chunk_bytes(&chained_meta, &raw, "c/0/0").unwrap(), raw);
    }

    #[test]
    fn hostile_u8_to_f64_expansion_exceeding_128mib_fails_before_allocation() {
        // 32 MiB of u8 wire (33_554_432 elements) expands 8x to 256 MiB of f64 (> 128 MiB cap).
        let meta = make_meta(
            vec![4096, 8192],
            SampleType::Float64,
            Endianness::Little,
            vec![CodecSpec {
                name: "fixedscaleoffset".into(),
                configuration: serde_json::json!({"scale": 1.0, "offset": 0.0, "dtype": "<f8", "astype": "|u1"}),
            }],
        );
        let err = decode_chunk_bytes(&meta, &[], "c/0/0").unwrap_err();
        assert!(matches!(err, ZarrError::ChunkTooLarge { .. }), "{err}");
    }

    #[cfg(feature = "pcodec")]
    #[test]
    fn python_parity_pcodec_all_dtypes_multichunk_v2_v3_and_fso() {
        // V2 pcodec across f32, f64, f16, i16, i32, u16, u32 (including >f4 no double-swap)
        let f32_raw = b64_decode("cGNvIQMAAgEEAQUDAAAAEAD4///+AQEBAMB/AAAAAAEAkIABACBAAA==");
        let f32_meta = ArrayMeta::from_v2(
            br#"{"zarr_format":2,"shape":[2,2],"chunks":[2,2],"dtype":"<f4","compressor":{"id":"pcodec","level":4}}"#,
            None,
        )
        .unwrap();
        let f32_got: Vec<f32> = decode_chunk_bytes(&f32_meta, &f32_raw, "0.0")
            .unwrap()
            .chunks_exact(4)
            .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(f32_got, [1.25_f32, -2.5, 3.75, 0.0]);

        // Same payload on a V2 >f4 array: pcodec outputs native endianness, must NOT double-swap!
        let f32_be_meta = ArrayMeta::from_v2(
            br#"{"zarr_format":2,"shape":[2,2],"chunks":[2,2],"dtype":">f4","compressor":{"id":"pcodec"}}"#,
            None,
        )
        .unwrap();
        let f32_be_got: Vec<f32> = decode_chunk_bytes(&f32_be_meta, &f32_raw, "0.0")
            .unwrap()
            .chunks_exact(4)
            .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(f32_be_got, [1.25_f32, -2.5, 3.75, 0.0]);

        let f64_raw = b64_decode("cGNvIQMAAgEEAQYDAAAAQgDg///////d8gcAAAAAAABCFjAAAAAAAABmOWAAAAAAAAAAecAAYwAA");
        let f64_meta = ArrayMeta::from_v2(
            br#"{"zarr_format":2,"shape":[2,2],"chunks":[2,2],"dtype":"<f8","compressor":{"id":"pcodec","level":4}}"#,
            None,
        )
        .unwrap();
        let f64_got: Vec<f64> = decode_chunk_bytes(&f64_meta, &f64_raw, "0.0")
            .unwrap()
            .chunks_exact(8)
            .map(|c| f64::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(f64_got, [100.125_f64, -200.5, 300.75, 400.0]);

        let f16_raw = b64_decode("cGNvIQMAAgEEAQkDAAAAEAD4+4GBfgAAwZGBQAA=");
        let f16_meta = ArrayMeta::from_v2(
            br#"{"zarr_format":2,"shape":[2,2],"chunks":[2,2],"dtype":"<f2","compressor":{"id":"pcodec","level":4}}"#,
            None,
        )
        .unwrap();
        let f16_bits: Vec<u16> = decode_chunk_bytes(&f16_meta, &f16_raw, "0.0")
            .unwrap()
            .chunks_exact(2)
            .map(|c| u16::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        // 1.5=0x3E00, -2.25=0xC080, 42.0=0x5140, 0.0=0x0000
        assert_eq!(f16_bits, [0x3E00, 0xC080, 0x5140, 0x0000]);

        let i16_raw = b64_decode("cGNvIQMAAgEEAQgDAAAAEAAAg2uWj/YxQwAAAA==");
        let i16_meta = ArrayMeta::from_v2(
            br#"{"zarr_format":2,"shape":[2,2],"chunks":[2,2],"dtype":"<i2","compressor":{"id":"pcodec","level":4}}"#,
            None,
        )
        .unwrap();
        let i16_got: Vec<i16> = decode_chunk_bytes(&i16_meta, &i16_raw, "0.0")
            .unwrap()
            .chunks_exact(2)
            .map(|c| i16::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(i16_got, [-10i16, 20, 300, -4000]);

        let i32_raw = b64_decode("cGNvIQMAAgEEAQMDAAAAEAAAuBf+uwBggjsgCyDwsxoAAAAA");
        let i32_meta = ArrayMeta::from_v2(
            br#"{"zarr_format":2,"shape":[2,2],"chunks":[2,2],"dtype":"<i4","compressor":{"id":"pcodec","level":4}}"#,
            None,
        )
        .unwrap();
        let i32_got: Vec<i32> = decode_chunk_bytes(&i32_meta, &i32_raw, "0.0")
            .unwrap()
            .chunks_exact(4)
            .map(|c| i32::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(i32_got, [-100_000i32, 200_000, 3_000_000, -4_000_000]);

        let u16_raw = b64_decode("cGNvIQMAAgEEAQcDAAAAEAAAAIAAAGQAiBPc/wA=");
        let u16_meta = ArrayMeta::from_v2(
            br#"{"zarr_format":2,"shape":[2,2],"chunks":[2,2],"dtype":"<u2","compressor":{"id":"pcodec","level":4}}"#,
            None,
        )
        .unwrap();
        let u16_got: Vec<u16> = decode_chunk_bytes(&u16_meta, &u16_raw, "0.0")
            .unwrap()
            .chunks_exact(2)
            .map(|c| u16::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(u16_got, [0u16, 100, 5000, 65500]);

        let u32_raw = b64_decode("cGNvIQMAAgEEAQEDAAAAIgAQAAAA4AIAZc0dAGoAAABADQNAS0wA");
        let u32_meta = ArrayMeta::from_v2(
            br#"{"zarr_format":2,"shape":[2,2],"chunks":[2,2],"dtype":"<u4","compressor":{"id":"pcodec","level":4}}"#,
            None,
        )
        .unwrap();
        let u32_got: Vec<u32> = decode_chunk_bytes(&u32_meta, &u32_raw, "0.0")
            .unwrap()
            .chunks_exact(4)
            .map(|c| u32::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(u32_got, [0u32, 100_000, 5_000_000, 4_000_000_000]);

        // Multi-pco-chunk stream (10 elements across multiple pco chunks, V3 bare pcodec without bytes)
        let mc_raw = b64_decode("cGNvIQMAgwIEAQUDAAAAEAD4///9AQEAAAAAAACAAAEAQEABAACABQIAAAAQAAAAAALGAAAAAAAAUAAAgAUCAAAAEAAAAIAHtgAAAAAAAAgAgAMA");
        let mc_meta = make_meta(
            vec![10],
            SampleType::Float32,
            Endianness::Little,
            vec![CodecSpec {
                name: "pcodec".into(),
                configuration: Value::Null,
            }],
        );
        let mc_got: Vec<f32> = decode_chunk_bytes(&mc_meta, &mc_raw, "c/0")
            .unwrap()
            .chunks_exact(4)
            .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        let mc_exp: Vec<f32> = (0..10).map(|i| i as f32 * 1.5 - 3.0).collect();
        assert_eq!(mc_got, mc_exp);

        // V3 numcodecs.fixedscaleoffset + numcodecs.pcodec + zstd (no bytes codec)
        let v3_fso_pco_json = br#"{"shape":[2,3],"data_type":"float64","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,3]}},"chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},"fill_value":0.0,"codecs":[{"name":"numcodecs.fixedscaleoffset","configuration":{"offset":20.0,"scale":10.0,"dtype":"float64","astype":"int16"}},{"name":"numcodecs.pcodec","configuration":{"level":4}},{"name":"zstd","configuration":{"level":0,"checksum":false}}],"zarr_format":3}"#;
        let v3_fso_pco_meta = ArrayMeta::from_v3(v3_fso_pco_json).unwrap();
        let v3_fso_pco_raw = b64_decode("KLUv/SAb2QAAcGNvIQMAggEEAQgFAAAAEACA/zuRj0MIAQAA");
        let v3_fso_pco_got: Vec<f64> = decode_chunk_bytes(&v3_fso_pco_meta, &v3_fso_pco_raw, "c/0/0")
            .unwrap()
            .chunks_exact(8)
            .map(|c| f64::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(v3_fso_pco_got, [20.1_f64, 21.5, 19.8, 25.0, 20.0, 18.4]);

        // Also cover i64 & u64 via pco::standalone::simple_compress
        let i64_vals = [-9_000_000_000_000_i64, 0, 42, 9_000_000_000_000];
        let i64_comp = pco::standalone::simple_compress(&i64_vals, &Default::default()).unwrap();
        let i64_meta = make_meta(
            vec![4],
            SampleType::Int64,
            Endianness::Little,
            vec![CodecSpec {
                name: "numcodecs.pcodec".into(),
                configuration: Value::Null,
            }],
        );
        let i64_got: Vec<i64> = decode_chunk_bytes(&i64_meta, &i64_comp, "c/0")
            .unwrap()
            .chunks_exact(8)
            .map(|c| i64::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(i64_got, i64_vals);

        let u64_vals = [0u64, 1, 1 << 40, u64::MAX - 7];
        let u64_comp = pco::standalone::simple_compress(&u64_vals, &Default::default()).unwrap();
        let u64_meta = make_meta(
            vec![4],
            SampleType::Uint64,
            Endianness::Little,
            vec![CodecSpec {
                name: "pcodec".into(),
                configuration: Value::Null,
            }],
        );
        let u64_got: Vec<u64> = decode_chunk_bytes(&u64_meta, &u64_comp, "c/0")
            .unwrap()
            .chunks_exact(8)
            .map(|c| u64::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(u64_got, u64_vals);
    }

    #[cfg(feature = "pcodec")]
    #[test]
    fn hostile_pcodec_oversized_counts_truncated_and_dtype_mismatch_fail_safely() {
        // 1. Stream with huge n_hint (1_000_000_000) in header but actual 4 elements succeeds when
        // expected_elems=4 (proving n_hint never causes huge allocation), and fails when expected=2.
        let mut big_hint_pco = Vec::new();
        let fc = pco::standalone::FileCompressor::default().with_n_hint(1_000_000_000);
        fc.write_header(&mut big_hint_pco).unwrap();
        let mut cc = fc
            .chunk_compressor(&[1.0_f32, 2.0, 3.0, 4.0], &Default::default())
            .unwrap();
        cc.write(&mut big_hint_pco).unwrap();
        fc.write_footer(&mut big_hint_pco).unwrap();

        let meta_4 = make_meta(
            vec![2, 2],
            SampleType::Float32,
            Endianness::Little,
            vec![CodecSpec {
                name: "pcodec".into(),
                configuration: Value::Null,
            }],
        );
        let ok_4: Vec<f32> = decode_chunk_bytes(&meta_4, &big_hint_pco, "c/0/0")
            .unwrap()
            .chunks_exact(4)
            .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(ok_4, [1.0, 2.0, 3.0, 4.0]);

        // Oversized chunk element count (4 > expected 2) fails before allocation
        let meta_2 = make_meta(
            vec![1, 2],
            SampleType::Float32,
            Endianness::Little,
            vec![CodecSpec {
                name: "pcodec".into(),
                configuration: Value::Null,
            }],
        );
        let err_over = decode_chunk_bytes(&meta_2, &big_hint_pco, "c/0/0").unwrap_err();
        assert!(matches!(err_over, ZarrError::Codec { ref codec, .. } if codec == "pcodec"), "{err_over}");

        // Dtype mismatch (f32 stream decoded as i32)
        let meta_i32 = make_meta(
            vec![2, 2],
            SampleType::Int32,
            Endianness::Little,
            vec![CodecSpec {
                name: "pcodec".into(),
                configuration: Value::Null,
            }],
        );
        let err_dt = decode_chunk_bytes(&meta_i32, &big_hint_pco, "c/0/0").unwrap_err();
        assert!(matches!(err_dt, ZarrError::Codec { ref codec, .. } if codec == "pcodec"), "{err_dt}");

        // Truncated header
        let err_trunc = decode_chunk_bytes(&meta_4, b"pco!", "c/0/0").unwrap_err();
        assert!(matches!(err_trunc, ZarrError::Codec { ref codec, .. } if codec == "pcodec"), "{err_trunc}");

        // Unsupported dtype (uint8)
        let meta_u8 = make_meta(
            vec![4],
            SampleType::Uint8,
            Endianness::Little,
            vec![CodecSpec {
                name: "pcodec".into(),
                configuration: Value::Null,
            }],
        );
        let err_u8 = decode_chunk_bytes(&meta_u8, &[], "c/0").unwrap_err();
        assert!(matches!(err_u8, ZarrError::Codec { ref codec, .. } if codec == "pcodec"), "{err_u8}");
    }
}
