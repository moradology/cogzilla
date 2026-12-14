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
    MAX_DECODED_CHUNK_BYTES, decompress_lz4_block, unbitshuffle_bytes, unbitshuffle_bytes_into,
    unshuffle_bytes, unshuffle_bytes_into,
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
    let bytes_u64 =
        elems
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
    decode_chunk_with_shape(meta, &meta.chunk_shape, &meta.codecs, raw, chunk_key)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Compressor {
    Gzip,
    Zlib,
    Zstd,
    Lz4,
    Blosc,
}

impl Compressor {
    fn from_canonical_name(
        name: &str,
        codec: &CodecSpec,
        chunk_key: &str,
    ) -> Result<Self, ZarrError> {
        match name {
            "gzip" => Ok(Self::Gzip),
            "zlib" => Ok(Self::Zlib),
            "zstd" => Ok(Self::Zstd),
            "lz4" => Ok(Self::Lz4),
            "blosc" => Ok(Self::Blosc),
            _ => Err(ZarrError::UnsupportedCodec {
                codec: codec.name.clone(),
                chunk_key: chunk_key.to_string(),
                supported: SUPPORTED_CODECS,
            }),
        }
    }
}

#[derive(Debug, Clone)]
enum StageOp {
    Checksum(Checksum),
    Decompress(Compressor),
    Shuffle(Option<usize>),
    BitShuffle(Option<usize>),
    Bytes(Endianness),
    Transpose {
        order: Vec<usize>,
        input_shape: Vec<u64>,
    },
    BitRound,
    Quantize,
    FixedScaleOffset {
        scale: f64,
        offset: f64,
    },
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
    decoded_size: Option<usize>,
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
    let mut variable_size = false;
    let mut stages = Vec::with_capacity(codecs.len());

    for codec in codecs {
        let pending_checksum_bytes = 4 * pending_checksums;
        let decoded_size = (!variable_size).then_some(cur_bytes + pending_checksum_bytes);
        let logical_dtype = cur_dtype;
        let logical_endian = cur_endian;
        let mut wire_dtype = cur_dtype;
        let mut wire_endian = cur_endian;
        let mut wire_bytes = cur_bytes;

        let op = match canonical_codec_name(&codec.name) {
            "crc32c" => {
                pending_checksums += 1;
                StageOp::Checksum(Checksum::crc32c(meta, codec, chunk_key)?)
            }
            "fletcher32" => {
                pending_checksums += 1;
                StageOp::Checksum(Checksum::Fletcher32)
            }
            "shuffle" => {
                let elem_size = codec
                    .configuration
                    .get("elementsize")
                    .and_then(Value::as_u64)
                    .map(|v| v as usize);
                StageOp::Shuffle(elem_size.or((meta.version == ZarrVersion::V2).then_some(4)))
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
                wire_dtype = scientific::bitround_wire_dtype(
                    &codec.configuration,
                    cur_dtype,
                    meta.version == ZarrVersion::V2,
                    chunk_key,
                )?;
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
                let (wd, we) =
                    scientific::parse_astype_config(&codec.configuration, cur_dtype, chunk_key)?;
                wire_dtype = wd;
                wire_endian = we;
                wire_bytes = expected_chunk_bytes(chunk_shape, wire_dtype, chunk_key)?;
                StageOp::AsType
            }
            "pcodec" => {
                scientific::validate_pcodec_dtype(cur_dtype, chunk_key)?;
                StageOp::Pcodec
            }
            name => StageOp::Decompress(Compressor::from_canonical_name(name, codec, chunk_key)?),
        };

        variable_size |= matches!(op, StageOp::Decompress(_) | StageOp::Pcodec);
        stages.push(StageLayout {
            op,
            logical_dtype,
            logical_endian,
            wire_dtype,
            wire_endian,
            wire_bytes,
            decoded_size,
        });
        cur_dtype = wire_dtype;
        cur_endian = wire_endian;
        cur_bytes = wire_bytes;
    }

    Ok((logical_bytes, stages))
}

fn decompress_bytes_stage(
    compressor: Compressor,
    buf: &[u8],
    exact_expected: Option<usize>,
    chunk_key: &str,
) -> Result<Vec<u8>, ZarrError> {
    let run_capped =
        |codec: &str, f: fn(&[u8], usize) -> Result<Vec<u8>, cogzilla_codec::CodecError>| {
            let map_codec_err = |e: cogzilla_codec::CodecError| ZarrError::Codec {
                codec: codec.into(),
                chunk_key: chunk_key.into(),
                detail: e.to_string(),
            };
            match exact_expected {
                Some(exp) => f(buf, exp).map_err(map_codec_err),
                None => decompress_bounded(buf, codec, chunk_key, |s, cap| {
                    f(s, cap).map_err(map_codec_err)
                }),
            }
        };
    match compressor {
        Compressor::Gzip => run_capped("gzip", |s, cap| {
            cogzilla_codec::inflate_to_vec(s, cap, cogzilla_codec::DeflateWrapper::Gzip)
        }),
        Compressor::Zlib => run_capped("zlib", |s, cap| {
            cogzilla_codec::inflate_to_vec(s, cap, cogzilla_codec::DeflateWrapper::Zlib)
        }),
        Compressor::Zstd => run_capped("zstd", cogzilla_codec::zstd_to_vec),
        Compressor::Lz4 => decompress_lz4(
            buf,
            exact_expected.unwrap_or(MAX_DECODED_CHUNK_BYTES),
            chunk_key,
        ),
        Compressor::Blosc => decompress_blosc(
            buf,
            exact_expected.unwrap_or(MAX_DECODED_CHUNK_BYTES),
            chunk_key,
        ),
    }
}

fn blosc_err(chunk_key: &str, e: blosc_decode::Error) -> ZarrError {
    use blosc_decode::Error as E;
    match e {
        E::DecodedLimitExceeded { declared, limit } => ZarrError::ChunkTooLarge {
            chunk_key: chunk_key.into(),
            bytes: declared,
            cap: limit,
        },
        E::WorkingLimitExceeded { required, limit } => ZarrError::CapExceeded {
            kind: "Blosc working memory (bytes)",
            computed: required,
            cap: limit,
        },
        E::Unsupported(_) => ZarrError::UnsupportedCodec {
            codec: format!("blosc ({e})"),
            chunk_key: chunk_key.into(),
            supported: SUPPORTED_CODECS,
        },
        _ => ZarrError::Codec {
            codec: "blosc".into(),
            chunk_key: chunk_key.into(),
            detail: e.to_string(),
        },
    }
}

/// Blosc decode limits capping the decoded size at `expected` (and `MAX_DECODED_CHUNK_BYTES`).
fn blosc_limits(expected: usize) -> blosc_decode::DecodeLimits {
    blosc_decode::DecodeLimits::new(expected.min(MAX_DECODED_CHUNK_BYTES))
}

/// Decompress a Blosc 1.x buffer, enforcing `expected` and `MAX_DECODED_CHUNK_BYTES` before
/// allocating. Reuses a thread-local [`blosc_decode::Scratch`] workspace trimmed to
/// [`MAX_RETAINED_SHUFFLE_SCRATCH_BYTES`] after each call.
pub(crate) fn decompress_blosc(
    src: &[u8],
    expected: usize,
    chunk_key: &str,
) -> Result<Vec<u8>, ZarrError> {
    with_blosc_scratch(|scratch| scratch.decompress_with(src, blosc_limits(expected)))
        .map_err(|e| blosc_err(chunk_key, e))
}

thread_local! {
    static BLOSC_SCRATCH: std::cell::RefCell<blosc_decode::Scratch> =
        std::cell::RefCell::new(blosc_decode::Scratch::new());
}

fn with_blosc_scratch<R>(f: impl FnOnce(&mut blosc_decode::Scratch) -> R) -> R {
    BLOSC_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let out = f(&mut scratch);
        scratch.shrink_to(MAX_RETAINED_SHUFFLE_SCRATCH_BYTES);
        out
    })
}

/// Cap retained thread-local shuffle scratch buffers so a single huge chunk cannot pin excessive
/// heap / WASM linear memory indefinitely.
const MAX_RETAINED_SHUFFLE_SCRATCH_BYTES: usize = 4 * 1024 * 1024;

#[derive(Default)]
struct ShuffleScratch {
    dst: Vec<u8>,
    bit_tmp: Vec<u8>,
}

impl ShuffleScratch {
    fn trim_oversized(&mut self) {
        if self.dst.capacity() > MAX_RETAINED_SHUFFLE_SCRATCH_BYTES {
            self.dst = Vec::new();
        }
        if self.bit_tmp.capacity() > MAX_RETAINED_SHUFFLE_SCRATCH_BYTES {
            self.bit_tmp = Vec::new();
        }
    }
}

thread_local! {
    static SHUFFLE_SCRATCH: std::cell::RefCell<ShuffleScratch> =
        std::cell::RefCell::new(ShuffleScratch::default());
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
    let mut buf: Cow<'_, [u8]> = Cow::Borrowed(raw);
    enum BufferOrder {
        Wire,
        Native,
    }
    let mut order = BufferOrder::Wire;

    // Decode runs in reverse of declared (encode) order: outermost bytes-to-bytes first, then
    // array-to-bytes (`bytes`), then array-to-array (`transpose`, `fixedscaleoffset`, `delta`,
    // `astype`, `bitround`, `quantize`).
    for stage in stages.iter().rev() {
        let exact_expected = stage.decoded_size;
        let in_endian = match order {
            BufferOrder::Wire => stage.wire_endian,
            BufferOrder::Native => native_endian(),
        };
        match &stage.op {
            StageOp::Checksum(checksum) => match &mut buf {
                Cow::Borrowed(slice) => *slice = checksum.verify(slice, chunk_key)?,
                Cow::Owned(vec) => checksum.strip(vec, chunk_key)?,
            },
            StageOp::Decompress(comp) => {
                buf = Cow::Owned(decompress_bytes_stage(
                    *comp,
                    &buf,
                    exact_expected,
                    chunk_key,
                )?);
            }
            StageOp::Shuffle(explicit) => {
                let elem_size = explicit.unwrap_or_else(|| stage.wire_dtype.bytes_per_sample());
                if elem_size == 0 {
                    return Err(ZarrError::Codec {
                        codec: "shuffle".into(),
                        chunk_key: chunk_key.into(),
                        detail: "elementsize must be >= 1".into(),
                    });
                }
                if elem_size > 1 && !buf.is_empty() {
                    match &mut buf {
                        Cow::Owned(vec) => {
                            SHUFFLE_SCRATCH.with(|cell| {
                                let mut scratch = cell.borrow_mut();
                                unshuffle_bytes_into(vec, &mut scratch.dst, elem_size, chunk_key)?;
                                std::mem::swap(vec, &mut scratch.dst);
                                scratch.trim_oversized();
                                Ok::<(), ZarrError>(())
                            })?;
                        }
                        Cow::Borrowed(slice) => {
                            let mut out = Vec::new();
                            unshuffle_bytes_into(slice, &mut out, elem_size, chunk_key)?;
                            buf = Cow::Owned(out);
                        }
                    }
                }
            }
            StageOp::BitShuffle(explicit) => {
                let elem_size = explicit.unwrap_or_else(|| stage.wire_dtype.bytes_per_sample());
                if elem_size == 0 {
                    return Err(ZarrError::Codec {
                        codec: "bitshuffle".into(),
                        chunk_key: chunk_key.into(),
                        detail: "elementsize must be >= 1".into(),
                    });
                }
                if !buf.is_empty() {
                    match &mut buf {
                        Cow::Owned(vec) => {
                            SHUFFLE_SCRATCH.with(|cell| {
                                let mut scratch = cell.borrow_mut();
                                let ShuffleScratch { dst, bit_tmp } = &mut *scratch;
                                unbitshuffle_bytes_into(vec, dst, bit_tmp, elem_size, chunk_key)?;
                                std::mem::swap(vec, dst);
                                scratch.trim_oversized();
                                Ok::<(), ZarrError>(())
                            })?;
                        }
                        Cow::Borrowed(slice) => {
                            let mut out = Vec::new();
                            SHUFFLE_SCRATCH.with(|cell| {
                                let mut scratch = cell.borrow_mut();
                                unbitshuffle_bytes_into(
                                    slice,
                                    &mut out,
                                    &mut scratch.bit_tmp,
                                    elem_size,
                                    chunk_key,
                                )?;
                                scratch.trim_oversized();
                                Ok::<(), ZarrError>(())
                            })?;
                            buf = Cow::Owned(out);
                        }
                    }
                }
            }
            StageOp::Bytes(endian) => {
                ensure_exact_len(&buf, stage.wire_bytes, "bytes", chunk_key)?;
                let comp_bytes = stage.wire_dtype.component_bytes();
                if comp_bytes > 1 && *endian != native_endian() {
                    convert_endian_to_native(buf.to_mut(), comp_bytes, *endian);
                }
                order = BufferOrder::Native;
            }
            StageOp::Transpose { order, input_shape } => {
                ensure_exact_len(&buf, stage.wire_bytes, "transpose", chunk_key)?;
                buf = Cow::Owned(untranspose(
                    &buf,
                    input_shape,
                    order,
                    stage.wire_dtype.bytes_per_sample(),
                    chunk_key,
                )?);
            }
            StageOp::BitRound => {
                // Numcodecs decodes by viewing the integer bits as the same-width float.
                ensure_exact_len(&buf, stage.wire_bytes, "bitround", chunk_key)?;
            }
            StageOp::FixedScaleOffset { scale, offset } => {
                ensure_exact_len(&buf, stage.wire_bytes, "fixedscaleoffset", chunk_key)?;
                buf = Cow::Owned(scientific::decode_fixedscaleoffset(
                    &buf,
                    stage.wire_dtype,
                    in_endian,
                    stage.logical_dtype,
                    *scale,
                    *offset,
                    chunk_key,
                )?);
                order = BufferOrder::Native;
            }
            StageOp::Delta => {
                ensure_exact_len(&buf, stage.wire_bytes, "delta", chunk_key)?;
                buf = Cow::Owned(scientific::decode_delta(
                    &buf,
                    stage.wire_dtype,
                    in_endian,
                    stage.logical_dtype,
                    chunk_key,
                )?);
                order = BufferOrder::Native;
            }
            StageOp::AsType | StageOp::Quantize => {
                let quantize = matches!(&stage.op, StageOp::Quantize);
                let codec = if quantize { "quantize" } else { "astype" };
                ensure_exact_len(&buf, stage.wire_bytes, codec, chunk_key)?;
                if quantize
                    && stage.wire_dtype == stage.logical_dtype
                    && (matches!(order, BufferOrder::Native) || in_endian == stage.logical_endian)
                {
                    continue;
                }
                buf = Cow::Owned(scientific::decode_astype(
                    &buf,
                    stage.wire_dtype,
                    in_endian,
                    stage.logical_dtype,
                    chunk_key,
                )?);
                order = BufferOrder::Native;
            }
            StageOp::Pcodec => {
                let expected_elems = stage.wire_bytes / stage.wire_dtype.bytes_per_sample();
                buf = Cow::Owned(scientific::decode_pcodec(
                    &buf,
                    stage.wire_dtype,
                    expected_elems,
                    chunk_key,
                )?);
                order = BufferOrder::Native;
            }
        }
    }

    // Verify final decoded length matches declared chunk shape.
    ensure_exact_len(&buf, logical_bytes, "chunk", chunk_key)?;
    Ok(buf.into_owned())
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
        chunk_elems = chunk_elems
            .checked_mul(du)
            .ok_or(ZarrError::ChunkTooLarge {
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
        let bytes = chunk_elems
            .checked_mul(str_bytes)
            .ok_or(ZarrError::ChunkTooLarge {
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
    enum BufferOrder {
        Wire,
        Native,
    }
    let mut order = BufferOrder::Wire;
    let stages = meta
        .codecs
        .iter()
        .scan(fixed_expected, |size, codec| {
            let decoded = *size;
            *size = match canonical_codec_name(&codec.name) {
                "crc32c" => decoded.and_then(|n| n.checked_add(4)),
                "bytes" => decoded,
                _ => None,
            };
            Some((codec, decoded))
        })
        .collect::<Vec<_>>();
    for (codec, decoded_size) in stages.into_iter().rev() {
        match canonical_codec_name(&codec.name) {
            "vlen-utf8" => {}
            "crc32c" => {
                Checksum::crc32c(meta, codec, chunk_key)?.strip(&mut buf, chunk_key)?;
            }
            "bytes" => {
                if let (Some((_, swap_unit, _)), Some(exp)) = (fixed_spec, fixed_expected) {
                    let endian = parse_bytes_endian(&codec.configuration, swap_unit > 1)?;
                    ensure_exact_len(&buf, exp, "bytes", chunk_key)?;
                    convert_endian_to_native(&mut buf, swap_unit, endian);
                    order = BufferOrder::Native;
                }
            }
            name => {
                let comp = Compressor::from_canonical_name(name, codec, chunk_key)?;
                buf = decompress_bytes_stage(comp, &buf, decoded_size, chunk_key)?;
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
            if meta.version == ZarrVersion::V2 && matches!(order, BufferOrder::Wire) {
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
                let end = pos
                    .checked_add(slen)
                    .filter(|&e| e <= buf.len())
                    .ok_or_else(|| ZarrError::Codec {
                        codec: "vlen-utf8".into(),
                        chunk_key: chunk_key.to_string(),
                        detail: format!(
                            "vlen-utf8 item {i} length {slen} exceeds payload len {}",
                            buf.len()
                        ),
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
    out.try_reserve_exact(declared)
        .map_err(|e| ZarrError::Codec {
            codec: "lz4".into(),
            chunk_key: chunk_key.into(),
            detail: e.to_string(),
        })?;
    decompress_lz4_block(&src[4..], &mut out, declared, chunk_key)?;
    if out.len() != declared {
        return Err(ZarrError::Codec {
            codec: "lz4".into(),
            chunk_key: chunk_key.into(),
            detail: format!(
                "lz4 decoded {} bytes, header declared {declared}",
                out.len()
            ),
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
pub(crate) enum Checksum {
    Crc32c { prefix: bool },
    Fletcher32,
}

impl Checksum {
    fn crc32c(meta: &ArrayMeta, codec: &CodecSpec, key: &str) -> Result<Self, ZarrError> {
        let prefix = match (meta.version, codec.configuration.get("location")) {
            (ZarrVersion::V3, _) | (_, None) => false,
            (_, Some(v)) if v == "start" => true,
            (_, Some(v)) if v == "end" => false,
            (_, Some(v)) => {
                return Err(ZarrError::Codec {
                    codec: "crc32c".into(),
                    chunk_key: key.into(),
                    detail: format!("invalid checksum location {v}"),
                });
            }
        };
        Ok(Self::Crc32c { prefix })
    }

    pub(crate) fn verify<'a>(self, raw: &'a [u8], key: &str) -> Result<&'a [u8], ZarrError> {
        let (name, compute): (_, fn(&[u8]) -> u32) = match self {
            Self::Crc32c { .. } => ("crc32c", crate::codec_primitives::crc32c),
            Self::Fletcher32 => ("fletcher32", hdf5_fletcher32),
        };
        let parts = if matches!(self, Self::Crc32c { prefix: true }) {
            raw.split_first_chunk::<4>()
                .map(|(head, body)| (body, head))
        } else {
            raw.split_last_chunk::<4>()
        };
        let err = |detail| ZarrError::Codec {
            codec: name.into(),
            chunk_key: key.into(),
            detail,
        };
        let (body, checksum) = parts.ok_or_else(|| err(format!("truncated {name} payload")))?;
        let expected = u32::from_le_bytes(*checksum);
        let actual = compute(body);
        if expected != actual {
            return Err(err(format!(
                "{name} mismatch (expected 0x{expected:08x}, got 0x{actual:08x})"
            )));
        }
        Ok(body)
    }

    fn strip(self, buf: &mut Vec<u8>, key: &str) -> Result<(), ZarrError> {
        let len = self.verify(buf, key)?.len();
        if matches!(self, Self::Crc32c { prefix: true }) {
            buf.copy_within(4.., 0);
        }
        buf.truncate(len);
        Ok(())
    }
}

/// Precompiled N-D → 2-D byte-plane extraction plan that algebraically composes any single
/// `Transpose` permutation with pinned non-spatial coordinates and `(y_axis, x_axis)` into affine
/// byte strides, enabling zero-copy raw reads, selective Blosc block decompression, and
/// L2-resident block-streaming gather without materializing the full N-D untransposed volume.
#[derive(Debug, Clone)]
pub(crate) struct PlaneSlicePlan {
    outer_checksums: Vec<Checksum>,
    compressor: Option<Compressor>,
    pub(crate) wire_total_bytes: usize,
    swap_from: Option<Endianness>,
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

        let (logical_bytes, stages) = resolve_stage_plan(meta, chunk_shape, codecs, chunk_key)?;
        let rank = chunk_shape.len();
        if y_axis >= rank || x_axis >= rank || y_axis == x_axis {
            return Ok(None);
        }
        let elem_size = dtype.bytes_per_sample();

        let mut outer_checksums = Vec::new();
        let mut compressor: Option<Compressor> = None;
        let mut bytes_endian: Option<Endianness> = None;
        let mut transpose_order: Option<Vec<usize>> = None;

        // Inspect in decode order (reverse of encode order).
        for stage in stages.iter().rev() {
            let past_byte_filters = bytes_endian.is_some() || transpose_order.is_some();
            match &stage.op {
                StageOp::Checksum(checksum) => {
                    if compressor.is_some() || past_byte_filters {
                        return Ok(None);
                    }
                    outer_checksums.push(*checksum);
                }
                StageOp::Decompress(comp) => {
                    if compressor.is_some() || past_byte_filters || stage.decoded_size.is_none() {
                        return Ok(None);
                    }
                    compressor = Some(*comp);
                }
                StageOp::Bytes(endian) => {
                    if bytes_endian.is_some() {
                        // Decline repeated `bytes` stages so malformed double-swap chains stay
                        // on the full decoder and match its exact behavior.
                        return Ok(None);
                    }
                    bytes_endian = Some(*endian);
                }
                StageOp::Transpose { order, .. } => {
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

        let swap_from =
            bytes_endian.filter(|&endian| dtype.component_bytes() > 1 && endian != native_endian());

        Ok(Some(Self {
            outer_checksums,
            compressor,
            wire_total_bytes: logical_bytes,
            swap_from,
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
            raw = ck.verify(raw, chunk_key)?;
        }
        Ok(raw)
    }

    /// Decompress a single-frame compressed slice directly without `raw.to_vec()`.
    fn decompress_single_frame(
        &self,
        comp: Compressor,
        src: &[u8],
        chunk_key: &str,
    ) -> Result<Vec<u8>, ZarrError> {
        let out = decompress_bytes_stage(comp, src, Some(self.wire_total_bytes), chunk_key)?;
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

        if xs == elem_size && ys == cw * elem_size && self.swap_from.is_none() {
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
            if let Some(endian) = self.swap_from {
                convert_endian_to_native(&mut plane, self.dtype.component_bytes(), endian);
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
        if let Some(endian) = self.swap_from {
            convert_endian_to_native(&mut plane, self.dtype.component_bytes(), endian);
        }
        Cow::Owned(plane)
    }

    /// Upper bound (exclusive) of the uncompressed byte range touched by this 2-D plane.
    pub(crate) fn plane_end_bytes(&self) -> Option<usize> {
        if self.ch == 0 || self.cw == 0 {
            return Some(self.base_bytes);
        }
        let y_span = (self.ch - 1).checked_mul(self.y_stride_bytes)?;
        let x_span = (self.cw - 1).checked_mul(self.x_stride_bytes)?;
        self.base_bytes
            .checked_add(y_span)?
            .checked_add(x_span)?
            .checked_add(self.elem_size)
    }

    /// Bounded compressed prefix size (in bytes) sufficient to extract this 2-D plane from a
    /// sharded inner chunk without downloading trailing unselected bands/timesteps.
    pub(crate) fn max_prefix_bytes(&self) -> Option<u64> {
        if !self.outer_checksums.is_empty() || self.ch == 0 || self.cw == 0 {
            return None;
        }
        let end_bytes = self.plane_end_bytes()?;
        if end_bytes == 0 || end_bytes > self.wire_total_bytes / 2 {
            return None;
        }
        const BLOCK_MAX: usize = 128 * 1024;
        let bound = match self.compressor {
            Some(Compressor::Zstd) => {
                if !cogzilla_codec::zstd_prefix_supported() {
                    return None;
                }
                let n_blocks = end_bytes.div_ceil(BLOCK_MAX);
                18usize.checked_add(n_blocks.checked_mul(BLOCK_MAX + 3)?)?
            }
            Some(Compressor::Blosc) => {
                let n_blocks = end_bytes.div_ceil(BLOCK_MAX);
                4096usize.checked_add(n_blocks.checked_mul(BLOCK_MAX + 16)?)?
            }
            None => end_bytes,
            _ => return None,
        };
        Some(bound as u64)
    }

    /// Attempt to extract the 2-D plane from a compressed prefix `prefix` of a sharded inner chunk
    /// whose full on-disk length is `full_compressed_len`. Returns `Ok(None)` when the prefix is
    /// insufficient so the caller falls back cleanly to fetching the full inner chunk.
    pub(crate) fn try_extract_plane_from_prefix(
        &self,
        prefix: &[u8],
        full_compressed_len: u64,
        chunk_key: &str,
    ) -> Result<Option<Vec<u8>>, ZarrError> {
        if !self.outer_checksums.is_empty() {
            return Ok(None);
        }
        let Some(end_bytes) = self.plane_end_bytes() else {
            return Ok(None);
        };
        match self.compressor {
            None => {
                if full_compressed_len != self.wire_total_bytes as u64 || prefix.len() < end_bytes {
                    return Ok(None);
                }
                Ok(Some(
                    self.gather_plane_bytes(prefix, self.base_bytes)
                        .into_owned(),
                ))
            }
            Some(Compressor::Zstd) => {
                let mut decoded = vec![0u8; end_bytes];
                match cogzilla_codec::zstd_prefix_into(
                    prefix,
                    &mut decoded,
                    Some(self.wire_total_bytes),
                ) {
                    Ok(Some(n)) if n == end_bytes => {
                        let plane_len = self.ch * self.cw * self.elem_size;
                        if self.base_bytes == 0
                            && self.x_stride_bytes == self.elem_size
                            && self.y_stride_bytes == self.cw * self.elem_size
                            && end_bytes == plane_len
                        {
                            if let Some(endian) = self.swap_from {
                                convert_endian_to_native(
                                    &mut decoded,
                                    self.dtype.component_bytes(),
                                    endian,
                                );
                            }
                            Ok(Some(decoded))
                        } else {
                            Ok(Some(
                                self.gather_plane_bytes(&decoded, self.base_bytes)
                                    .into_owned(),
                            ))
                        }
                    }
                    Ok(_) => Ok(None),
                    Err(e) => Err(ZarrError::Codec {
                        codec: "zstd".into(),
                        chunk_key: chunk_key.to_string(),
                        detail: e.to_string(),
                    }),
                }
            }
            Some(Compressor::Blosc) => {
                let dec = match blosc_decode::Chunk::open_prefix(
                    prefix,
                    usize::try_from(full_compressed_len).unwrap_or(usize::MAX),
                    blosc_limits(self.wire_total_bytes),
                )
                .map_err(|e| blosc_err(chunk_key, e))?
                {
                    blosc_decode::PrefixOpen::Ready(dec) => dec,
                    // The prefix does not reach the block-offset table: fall back to a full read.
                    blosc_decode::PrefixOpen::NeedMore { .. } => return Ok(None),
                };
                let bsize = dec.header().blocksize();
                // A crafted header can claim `blocksize == 0` or an `nbytes` that disagrees with
                // the expected chunk size; defer to the validating full path instead of dividing.
                if bsize == 0 || dec.header().nbytes() != self.wire_total_bytes {
                    return Ok(None);
                }
                if self.ch == 0
                    || self.cw == 0
                    || self.y_stride_bytes == 0
                    || self.x_stride_bytes == 0
                    || !bsize.is_multiple_of(self.elem_size)
                    || !dec.header().nbytes().is_multiple_of(self.elem_size)
                    || !self.base_bytes.is_multiple_of(self.elem_size)
                    || !self.y_stride_bytes.is_multiple_of(self.elem_size)
                    || !self.x_stride_bytes.is_multiple_of(self.elem_size)
                {
                    return Ok(None);
                }
                let j_start = self.base_bytes / bsize;
                let j_end =
                    ((end_bytes.saturating_sub(1)) / bsize).min(dec.nblocks().saturating_sub(1));
                for j in j_start..=j_end {
                    if !dec.block_available(j) {
                        return Ok(None);
                    }
                }
                self.stream_blosc_block_range_to_plane_bytes(&dec, j_start..=j_end, chunk_key)
                    .map(Some)
            }
            _ => Ok(None),
        }
    }

    /// Stream one L2-resident Blosc block at a time, validating every block in the chunk
    /// (preserving whole-chunk corruption semantics) while scattering only intersecting pixels
    /// into a contiguous 2-D plane (avoiding full-volume allocation and transpose).
    pub(crate) fn stream_blosc_blocks_to_plane_bytes(
        &self,
        dec: &blosc_decode::Chunk<'_>,
        chunk_key: &str,
    ) -> Result<Vec<u8>, ZarrError> {
        self.stream_blosc_block_range_to_plane_bytes(
            dec,
            0..=dec.nblocks().saturating_sub(1),
            chunk_key,
        )
    }

    fn stream_blosc_block_range_to_plane_bytes(
        &self,
        dec: &blosc_decode::Chunk<'_>,
        block_range: std::ops::RangeInclusive<usize>,
        chunk_key: &str,
    ) -> Result<Vec<u8>, ZarrError> {
        let elem_size = self.elem_size;
        let cw = self.cw;
        let mut plane = vec![0u8; self.ch * cw * elem_size];
        if dec.nblocks() == 0 {
            return Ok(plane);
        }

        let (outer_len, outer_stride, inner_len, inner_stride, outer_is_y) =
            if self.y_stride_bytes >= self.x_stride_bytes {
                (
                    self.ch,
                    self.y_stride_bytes,
                    self.cw,
                    self.x_stride_bytes,
                    true,
                )
            } else {
                (
                    self.cw,
                    self.x_stride_bytes,
                    self.ch,
                    self.y_stride_bytes,
                    false,
                )
            };
        let inner_max_off = inner_len.saturating_sub(1).saturating_mul(inner_stride);

        let mut block_buf = vec![0u8; dec.max_block_len()];

        with_blosc_scratch(|scratch| -> Result<(), ZarrError> {
            for j in block_range {
                // Decode every block in `block_range` into bounded L2 scratch (the full-chunk path
                // covers `0..nblocks` to preserve whole-chunk corruption semantics; prefix reads cover
                // only `j_start..=j_end`).
                let cur_bsize = dec
                    .decode_block_into(j, &mut block_buf, scratch)
                    .map_err(|e| blosc_err(chunk_key, e))?;
                let b_lo = dec.block_range(j).map_or(0, |r| r.start);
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
            Ok(())
        })?;
        if let Some(endian) = self.swap_from {
            convert_endian_to_native(&mut plane, self.dtype.component_bytes(), endian);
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
            Some(Compressor::Blosc) => {
                let dec = blosc_decode::Chunk::open(payload, blosc_limits(self.wire_total_bytes))
                    .map_err(|e| blosc_err(chunk_key, e))?;
                if dec.header().nbytes() != self.wire_total_bytes {
                    return Err(ZarrError::Codec {
                        codec: "blosc".into(),
                        chunk_key: chunk_key.to_string(),
                        detail: format!(
                            "decoded blosc chunk len {} does not match expected {}",
                            dec.header().nbytes(),
                            self.wire_total_bytes
                        ),
                    });
                }
                if let Some(mc) = dec.stored_bytes() {
                    return Ok(self.gather_plane_bytes(mc, self.base_bytes));
                }
                let bsize = dec.header().blocksize();
                if self.ch > 0
                    && self.cw > 0
                    && self.y_stride_bytes > 0
                    && self.x_stride_bytes > 0
                    && bsize.is_multiple_of(self.elem_size)
                    && dec.header().nbytes().is_multiple_of(self.elem_size)
                    && self.base_bytes.is_multiple_of(self.elem_size)
                    && self.y_stride_bytes.is_multiple_of(self.elem_size)
                    && self.x_stride_bytes.is_multiple_of(self.elem_size)
                {
                    return Ok(Cow::Owned(
                        self.stream_blosc_blocks_to_plane_bytes(&dec, chunk_key)?,
                    ));
                }
                let decoded = decompress_blosc(payload, self.wire_total_bytes, chunk_key)?;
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
mod tests;
