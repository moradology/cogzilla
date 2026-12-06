//! Scientific Zarr filters and numerical codecs (`bitround`, `quantize`, `fixedscaleoffset`,
//! `delta`, `astype`, and `pcodec`).

use half::f16;
#[cfg(feature = "pcodec")]
use pco::data_types::{Number, NumberType};
#[cfg(feature = "pcodec")]
use pco::standalone::{DecompressorItem, FileDecompressor};
use serde_json::Value;

use crate::codec_primitives::MAX_DECODED_CHUNK_BYTES;
use crate::{Endianness, SampleType, ZarrError, parse_codec_dtype};

/// Platform native byte order.
#[inline]
pub(crate) const fn native_endian() -> Endianness {
    if cfg!(target_endian = "big") {
        Endianness::Big
    } else {
        Endianness::Little
    }
}

fn codec_err(codec: &str, chunk_key: &str, detail: impl Into<String>) -> ZarrError {
    ZarrError::Codec {
        codec: codec.to_string(),
        chunk_key: chunk_key.to_string(),
        detail: detail.into(),
    }
}

fn ensure_numeric_zarr_dtype(
    dtype: SampleType,
    codec: &str,
    chunk_key: &str,
) -> Result<(), ZarrError> {
    if matches!(dtype, SampleType::Uint1 | SampleType::Uint4 | SampleType::Uint12)
        || dtype.is_complex()
    {
        return Err(codec_err(
            codec,
            chunk_key,
            format!("sample type {} is not supported by codec {codec}", dtype.numpy_name()),
        ));
    }
    Ok(())
}

fn is_float_dtype(dtype: SampleType) -> bool {
    matches!(dtype, SampleType::Float16 | SampleType::Float32 | SampleType::Float64)
}

fn parse_optional_dtype_field(
    cfg: &Value,
    field: &str,
    codec: &str,
    chunk_key: &str,
) -> Result<Option<(SampleType, Option<Endianness>)>, ZarrError> {
    let Some(val) = cfg.get(field) else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let s = val.as_str().ok_or_else(|| {
        codec_err(codec, chunk_key, format!("{field} must be a dtype string"))
    })?;
    let parsed = parse_codec_dtype(s).map_err(|e| codec_err(codec, chunk_key, e.to_string()))?;
    ensure_numeric_zarr_dtype(parsed.0, codec, chunk_key)?;
    Ok(Some(parsed))
}

/// Validated configuration for `bitround` (decode is an identity no-op).
pub(crate) fn bitround_wire_dtype(
    cfg: &Value,
    logical_dtype: SampleType,
    v2: bool,
    chunk_key: &str,
) -> Result<SampleType, ZarrError> {
    use SampleType::*;
    let (max_bits, rounded_dtype) = match logical_dtype {
        Float16 => (10, Int16),
        Float32 => (23, Int32),
        Float64 => (52, Int64),
        Int8 | Uint8 | Int16 | Uint16 | Int32 | Uint32 | Int64 | Uint64 if !v2 => {
            ((logical_dtype.bytes_per_sample() * 8) as u64, logical_dtype)
        }
        other => {
            return Err(codec_err(
                "bitround",
                chunk_key,
                format!("unsupported bitround dtype {}", other.numpy_name()),
            ));
        }
    };
    let Some(kb_val) = cfg.get("keepbits") else {
        return Err(codec_err("bitround", chunk_key, "missing required keepbits"));
    };
    let keepbits = kb_val.as_u64().ok_or_else(|| {
        codec_err("bitround", chunk_key, format!("invalid keepbits: {kb_val}"))
    })?;
    if keepbits > max_bits {
        return Err(codec_err(
            "bitround",
            chunk_key,
            format!(
                "keepbits {keepbits} exceeds max mantissa bits {max_bits} for {}",
                logical_dtype.numpy_name()
            ),
        ));
    }
    Ok(if v2 && keepbits < max_bits { rounded_dtype } else { logical_dtype })
}

/// Validated configuration for `quantize` (returns wire `(dtype, endian)`).
pub(crate) fn parse_quantize_config(
    cfg: &Value,
    logical_dtype: SampleType,
    logical_endian: Endianness,
    chunk_key: &str,
) -> Result<(SampleType, Endianness), ZarrError> {
    if !is_float_dtype(logical_dtype) {
        return Err(codec_err(
            "quantize",
            chunk_key,
            format!("quantize requires floating-point dtype, got {}", logical_dtype.numpy_name()),
        ));
    }
    let Some(digits_val) = cfg.get("digits") else {
        return Err(codec_err("quantize", chunk_key, "missing required digits"));
    };
    if digits_val.as_i64().is_none() {
        return Err(codec_err(
            "quantize",
            chunk_key,
            format!("digits must be an integer, got {digits_val}"),
        ));
    }
    if let Some((dt, _)) = parse_optional_dtype_field(cfg, "dtype", "quantize", chunk_key)? {
        if !is_float_dtype(dt) {
            return Err(codec_err(
                "quantize",
                chunk_key,
                format!("quantize dtype must be floating-point, got {}", dt.numpy_name()),
            ));
        }
        if dt != logical_dtype {
            return Err(codec_err(
                "quantize",
                chunk_key,
                format!(
                    "quantize dtype {} does not match stage dtype {}",
                    dt.numpy_name(),
                    logical_dtype.numpy_name()
                ),
            ));
        }
    }
    if let Some((ast, ast_end)) = parse_optional_dtype_field(cfg, "astype", "quantize", chunk_key)? {
        if !is_float_dtype(ast) {
            return Err(codec_err(
                "quantize",
                chunk_key,
                format!("quantize astype must be floating-point, got {}", ast.numpy_name()),
            ));
        }
        return Ok((ast, ast_end.unwrap_or_else(native_endian)));
    }
    Ok((logical_dtype, logical_endian))
}

/// Validated `fixedscaleoffset` parameters and resolved wire `(dtype, endian)`.
pub(crate) struct FixedScaleOffsetConfig {
    pub scale: f64,
    pub offset: f64,
    pub wire_dtype: SampleType,
    pub wire_endian: Endianness,
}

pub(crate) fn parse_fixedscaleoffset_config(
    cfg: &Value,
    logical_dtype: SampleType,
    logical_endian: Endianness,
    chunk_key: &str,
) -> Result<FixedScaleOffsetConfig, ZarrError> {
    ensure_numeric_zarr_dtype(logical_dtype, "fixedscaleoffset", chunk_key)?;
    let scale = cfg
        .get("scale")
        .and_then(Value::as_f64)
        .ok_or_else(|| codec_err("fixedscaleoffset", chunk_key, "missing or invalid scale"))?;
    if !scale.is_finite() || scale == 0.0 {
        return Err(codec_err(
            "fixedscaleoffset",
            chunk_key,
            format!("scale must be finite and non-zero, got {scale}"),
        ));
    }
    let offset = cfg
        .get("offset")
        .and_then(Value::as_f64)
        .ok_or_else(|| codec_err("fixedscaleoffset", chunk_key, "missing or invalid offset"))?;
    if !offset.is_finite() {
        return Err(codec_err(
            "fixedscaleoffset",
            chunk_key,
            format!("offset must be finite, got {offset}"),
        ));
    }

    if let Some((dt, _)) = parse_optional_dtype_field(cfg, "dtype", "fixedscaleoffset", chunk_key)?
        && dt != logical_dtype
    {
        return Err(codec_err(
            "fixedscaleoffset",
            chunk_key,
            format!(
                "fixedscaleoffset dtype {} does not match stage dtype {}",
                dt.numpy_name(),
                logical_dtype.numpy_name()
            ),
        ));
    }

    let (wire_dtype, wire_endian) =
        match parse_optional_dtype_field(cfg, "astype", "fixedscaleoffset", chunk_key)? {
            Some((ast, ast_end)) => (ast, ast_end.unwrap_or_else(native_endian)),
            None => (logical_dtype, logical_endian),
        };

    Ok(FixedScaleOffsetConfig {
        scale,
        offset,
        wire_dtype,
        wire_endian,
    })
}

/// Validated `delta` wire `(dtype, endian)`.
pub(crate) fn parse_delta_config(
    cfg: &Value,
    logical_dtype: SampleType,
    logical_endian: Endianness,
    chunk_key: &str,
) -> Result<(SampleType, Endianness), ZarrError> {
    ensure_numeric_zarr_dtype(logical_dtype, "delta", chunk_key)?;
    if logical_dtype == SampleType::Bool {
        return Err(codec_err("delta", chunk_key, "delta does not support bool dtype"));
    }
    if let Some((dt, _)) = parse_optional_dtype_field(cfg, "dtype", "delta", chunk_key)?
        && dt != logical_dtype
    {
        return Err(codec_err(
            "delta",
            chunk_key,
            format!(
                "delta dtype {} does not match stage dtype {}",
                dt.numpy_name(),
                logical_dtype.numpy_name()
            ),
        ));
    }
    match parse_optional_dtype_field(cfg, "astype", "delta", chunk_key)? {
        Some((ast, ast_end)) => Ok((ast, ast_end.unwrap_or_else(native_endian))),
        None => Ok((logical_dtype, logical_endian)),
    }
}

/// Validated `astype` wire `(dtype, endian)`.
pub(crate) fn parse_astype_config(
    cfg: &Value,
    logical_dtype: SampleType,
    chunk_key: &str,
) -> Result<(SampleType, Endianness), ZarrError> {
    ensure_numeric_zarr_dtype(logical_dtype, "astype", chunk_key)?;
    if let Some((dt, _)) = parse_optional_dtype_field(cfg, "decode_dtype", "astype", chunk_key)?
        && dt != logical_dtype
    {
        return Err(codec_err(
            "astype",
            chunk_key,
            format!(
                "astype decode_dtype {} does not match stage dtype {}",
                dt.numpy_name(),
                logical_dtype.numpy_name()
            ),
        ));
    }
    let Some((enc, enc_end)) =
        parse_optional_dtype_field(cfg, "encode_dtype", "astype", chunk_key)?
    else {
        return Err(codec_err("astype", chunk_key, "missing required encode_dtype"));
    };
    Ok((enc, enc_end.unwrap_or_else(native_endian)))
}

#[derive(Debug, Clone, Copy)]
enum Scalar {
    I64(i64),
    U64(u64),
    F16(u16),
    F32(f32),
    F64(f64),
}

impl Scalar {
    #[inline]
    fn is_zero(self) -> bool {
        match self {
            Self::I64(v) => v == 0,
            Self::U64(v) => v == 0,
            Self::F16(bits) => (bits & 0x7FFF) == 0,
            Self::F32(v) => v == 0.0,
            Self::F64(v) => v == 0.0,
        }
    }

    #[inline]
    fn as_i64(self) -> i64 {
        match self {
            Self::I64(v) => v,
            Self::U64(v) => v as i64,
            Self::F16(bits) => f16::from_bits(bits).to_f32() as i64,
            Self::F32(v) => v as i64,
            Self::F64(v) => v as i64,
        }
    }

    #[inline]
    fn as_u64(self) -> u64 {
        match self {
            Self::I64(v) => v as u64,
            Self::U64(v) => v,
            Self::F16(bits) => f16::from_bits(bits).to_f32() as u64,
            Self::F32(v) => v as u64,
            Self::F64(v) => v as u64,
        }
    }

    #[inline]
    fn as_f32(self) -> f32 {
        match self {
            Self::I64(v) => v as f32,
            Self::U64(v) => v as f32,
            Self::F16(bits) => f16::from_bits(bits).to_f32(),
            Self::F32(v) => v,
            Self::F64(v) => v as f32,
        }
    }

    #[inline]
    fn as_f64(self) -> f64 {
        match self {
            Self::I64(v) => v as f64,
            Self::U64(v) => v as f64,
            Self::F16(bits) => f16::from_bits(bits).to_f64(),
            Self::F32(v) => v as f64,
            Self::F64(v) => v,
        }
    }

    #[inline]
    fn as_f16_bits(self) -> u16 {
        match self {
            Self::F16(bits) => bits,
            other => crate::packed_f16(other.as_f64()).to_bits(),
        }
    }
}

#[inline]
fn read_u16(b: &[u8], endian: Endianness) -> u16 {
    let arr = [b[0], b[1]];
    match endian {
        Endianness::Little => u16::from_le_bytes(arr),
        Endianness::Big => u16::from_be_bytes(arr),
    }
}

#[inline]
fn read_u32(b: &[u8], endian: Endianness) -> u32 {
    let arr = [b[0], b[1], b[2], b[3]];
    match endian {
        Endianness::Little => u32::from_le_bytes(arr),
        Endianness::Big => u32::from_be_bytes(arr),
    }
}

#[inline]
fn read_u64(b: &[u8], endian: Endianness) -> u64 {
    let arr = [b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]];
    match endian {
        Endianness::Little => u64::from_le_bytes(arr),
        Endianness::Big => u64::from_be_bytes(arr),
    }
}

#[inline]
fn read_scalar(chunk: &[u8], dtype: SampleType, endian: Endianness) -> Scalar {
    match dtype {
        SampleType::Bool => Scalar::U64(u64::from(chunk[0] != 0)),
        SampleType::Uint8 => Scalar::U64(u64::from(chunk[0])),
        SampleType::Int8 => Scalar::I64(i64::from(chunk[0] as i8)),
        SampleType::Uint16 => Scalar::U64(u64::from(read_u16(chunk, endian))),
        SampleType::Int16 => Scalar::I64(i64::from(read_u16(chunk, endian) as i16)),
        SampleType::Float16 => Scalar::F16(read_u16(chunk, endian)),
        SampleType::Uint32 => Scalar::U64(u64::from(read_u32(chunk, endian))),
        SampleType::Int32 => Scalar::I64(i64::from(read_u32(chunk, endian) as i32)),
        SampleType::Float32 => Scalar::F32(f32::from_bits(read_u32(chunk, endian))),
        SampleType::Uint64 => Scalar::U64(read_u64(chunk, endian)),
        SampleType::Int64 => Scalar::I64(read_u64(chunk, endian) as i64),
        SampleType::Float64 => Scalar::F64(f64::from_bits(read_u64(chunk, endian))),
        SampleType::Uint1
        | SampleType::Uint4
        | SampleType::Uint12
        | SampleType::CInt16
        | SampleType::CInt32
        | SampleType::CFloat32
        | SampleType::CFloat64 => unreachable!(),
    }
}

#[inline]
fn write_scalar_ne(out: &mut Vec<u8>, dtype: SampleType, val: Scalar) {
    // NumPy narrows 8- and 16-bit integer outputs via a signed 32-bit conversion.
    let val = match val {
        Scalar::F16(_) | Scalar::F32(_) | Scalar::F64(_) => match dtype {
            SampleType::Uint8 | SampleType::Int8 | SampleType::Uint16 | SampleType::Int16 | SampleType::Int32 => {
                Scalar::I64(i64::from(val.as_f64() as i32))
            }
            SampleType::Uint32 => Scalar::U64(u64::from(val.as_f64() as u32)),
            _ => val,
        },
        _ => val,
    };
    match dtype {
        SampleType::Bool => out.push(u8::from(!val.is_zero())),
        SampleType::Uint8 => out.push(val.as_u64() as u8),
        SampleType::Int8 => out.push((val.as_i64() as i8) as u8),
        SampleType::Uint16 => out.extend_from_slice(&(val.as_u64() as u16).to_ne_bytes()),
        SampleType::Int16 => out.extend_from_slice(&(val.as_i64() as i16).to_ne_bytes()),
        SampleType::Float16 => out.extend_from_slice(&val.as_f16_bits().to_ne_bytes()),
        SampleType::Uint32 => out.extend_from_slice(&(val.as_u64() as u32).to_ne_bytes()),
        SampleType::Int32 => out.extend_from_slice(&(val.as_i64() as i32).to_ne_bytes()),
        SampleType::Float32 => out.extend_from_slice(&val.as_f32().to_ne_bytes()),
        SampleType::Uint64 => out.extend_from_slice(&val.as_u64().to_ne_bytes()),
        SampleType::Int64 => out.extend_from_slice(&val.as_i64().to_ne_bytes()),
        SampleType::Float64 => out.extend_from_slice(&val.as_f64().to_ne_bytes()),
        SampleType::Uint1
        | SampleType::Uint4
        | SampleType::Uint12
        | SampleType::CInt16
        | SampleType::CInt32
        | SampleType::CFloat32
        | SampleType::CFloat64 => unreachable!(),
    }
}

fn prepare_output(
    src_len: usize,
    in_dtype: SampleType,
    out_dtype: SampleType,
    codec: &str,
    chunk_key: &str,
) -> Result<Option<(usize, Vec<u8>)>, ZarrError> {
    ensure_numeric_zarr_dtype(in_dtype, codec, chunk_key)?;
    ensure_numeric_zarr_dtype(out_dtype, codec, chunk_key)?;
    let in_bps = in_dtype.bytes_per_sample();
    if !src_len.is_multiple_of(in_bps) {
        return Err(codec_err(
            codec,
            chunk_key,
            format!("input byte length {src_len} is not a multiple of {in_bps}"),
        ));
    }
    if src_len == 0 {
        return Ok(None);
    }
    let elems = src_len / in_bps;
    let out_bytes = elems
        .checked_mul(out_dtype.bytes_per_sample())
        .ok_or_else(|| ZarrError::ChunkTooLarge {
            chunk_key: chunk_key.to_string(),
            bytes: usize::MAX,
            cap: MAX_DECODED_CHUNK_BYTES,
        })?;
    if out_bytes > MAX_DECODED_CHUNK_BYTES {
        return Err(ZarrError::ChunkTooLarge {
            chunk_key: chunk_key.to_string(),
            bytes: out_bytes,
            cap: MAX_DECODED_CHUNK_BYTES,
        });
    }
    Ok(Some((in_bps, Vec::with_capacity(out_bytes))))
}

/// Decode `numcodecs.FixedScaleOffset`: `(enc / scale) + offset`, matching NumPy scalar
/// promotion rules (`f16` when wire is `f16`, `f32` when wire is `f32`, `f64` otherwise)
/// followed by cast to `out_dtype` in native endianness.
pub(crate) fn decode_fixedscaleoffset(
    src: &[u8],
    in_dtype: SampleType,
    in_endian: Endianness,
    out_dtype: SampleType,
    scale: f64,
    offset: f64,
    chunk_key: &str,
) -> Result<Vec<u8>, ZarrError> {
    if !scale.is_finite() || scale == 0.0 || !offset.is_finite() {
        return Err(codec_err(
            "fixedscaleoffset",
            chunk_key,
            format!("invalid scale={scale} or offset={offset}"),
        ));
    }
    let Some((in_bps, mut out)) =
        prepare_output(src.len(), in_dtype, out_dtype, "fixedscaleoffset", chunk_key)?
    else {
        return Ok(Vec::new());
    };

    match in_dtype {
        SampleType::Float16 => {
            let s16 = f16::from_f64(scale).to_f32();
            let o16 = f16::from_f64(offset).to_f32();
            for chunk in src.chunks_exact(in_bps) {
                let x = f16::from_bits(read_u16(chunk, in_endian)).to_f32();
                let q1 = f16::from_f64((x / s16) as f64).to_f32();
                let q2 = f16::from_f64((q1 + o16) as f64).to_bits();
                write_scalar_ne(&mut out, out_dtype, Scalar::F16(q2));
            }
        }
        SampleType::Float32 => {
            let s32 = scale as f32;
            let o32 = offset as f32;
            for chunk in src.chunks_exact(in_bps) {
                let x = f32::from_bits(read_u32(chunk, in_endian));
                let v = (x / s32) + o32;
                write_scalar_ne(&mut out, out_dtype, Scalar::F32(v));
            }
        }
        _ => {
            for chunk in src.chunks_exact(in_bps) {
                let x = read_scalar(chunk, in_dtype, in_endian).as_f64();
                let v = (x / scale) + offset;
                write_scalar_ne(&mut out, out_dtype, Scalar::F64(v));
            }
        }
    }
    Ok(out)
}

/// Decode `numcodecs.Delta`: accumulate in the promoted dtype, casting each emitted value to
/// the native-endian output dtype.
pub(crate) fn decode_delta(
    src: &[u8],
    in_dtype: SampleType,
    in_endian: Endianness,
    out_dtype: SampleType,
    chunk_key: &str,
) -> Result<Vec<u8>, ZarrError> {
    if out_dtype == SampleType::Bool {
        return Err(codec_err("delta", chunk_key, "delta does not support bool dtype"));
    }
    let Some((in_bps, mut out)) =
        prepare_output(src.len(), in_dtype, out_dtype, "delta", chunk_key)?
    else {
        return Ok(Vec::new());
    };

    use SampleType::*;
    let accumulator = match (in_dtype, out_dtype) {
        (Float64, _) | (_, Float64) => Float64,
        (Float16 | Float32, Int32 | Uint32 | Int64 | Uint64)
        | (Int32 | Uint32 | Int64 | Uint64, Float16 | Float32)
        | (Uint64, Int8 | Int16 | Int32 | Int64)
        | (Int8 | Int16 | Int32 | Int64, Uint64) => Float64,
        (Float32, _) | (_, Float32) | (Float16, Int16 | Uint16) | (Int16 | Uint16, Float16) => Float32,
        (Float16, _) | (_, Float16) => Float16,
        _ => out_dtype,
    };
    match accumulator {
        SampleType::Int8 | SampleType::Int16 | SampleType::Int32 | SampleType::Int64 => {
            let mut acc: i64 = 0;
            for chunk in src.chunks_exact(in_bps) {
                acc = acc.wrapping_add(read_scalar(chunk, in_dtype, in_endian).as_i64());
                write_scalar_ne(&mut out, out_dtype, Scalar::I64(acc));
            }
        }
        SampleType::Uint8 | SampleType::Uint16 | SampleType::Uint32 | SampleType::Uint64 => {
            let mut acc: u64 = 0;
            for chunk in src.chunks_exact(in_bps) {
                acc = acc.wrapping_add(read_scalar(chunk, in_dtype, in_endian).as_u64());
                write_scalar_ne(&mut out, out_dtype, Scalar::U64(acc));
            }
        }
        SampleType::Float16 => {
            let mut acc: f32 = 0.0;
            for chunk in src.chunks_exact(in_bps) {
                let x = read_scalar(chunk, in_dtype, in_endian).as_f32();
                let f = f16::from_f64((acc + x) as f64);
                acc = f.to_f32();
                write_scalar_ne(&mut out, out_dtype, Scalar::F16(f.to_bits()));
            }
        }
        SampleType::Float32 => {
            let mut acc: f32 = 0.0;
            for chunk in src.chunks_exact(in_bps) {
                acc += read_scalar(chunk, in_dtype, in_endian).as_f32();
                write_scalar_ne(&mut out, out_dtype, Scalar::F32(acc));
            }
        }
        SampleType::Float64 => {
            let mut acc: f64 = 0.0;
            for chunk in src.chunks_exact(in_bps) {
                acc += read_scalar(chunk, in_dtype, in_endian).as_f64();
                write_scalar_ne(&mut out, out_dtype, Scalar::F64(acc));
            }
        }
        SampleType::Bool
        | SampleType::Uint1
        | SampleType::Uint4
        | SampleType::Uint12
        | SampleType::CInt16
        | SampleType::CInt32
        | SampleType::CFloat32
        | SampleType::CFloat64 => {
            unreachable!()
        }
    }
    Ok(out)
}

/// Decode `numcodecs.AsType`: numeric element-wise cast from `(in_dtype, in_endian)` to
/// `out_dtype` in native endianness.
pub(crate) fn decode_astype(
    src: &[u8],
    in_dtype: SampleType,
    in_endian: Endianness,
    out_dtype: SampleType,
    chunk_key: &str,
) -> Result<Vec<u8>, ZarrError> {
    let Some((in_bps, mut out)) =
        prepare_output(src.len(), in_dtype, out_dtype, "astype", chunk_key)?
    else {
        return Ok(Vec::new());
    };
    for chunk in src.chunks_exact(in_bps) {
        let v = read_scalar(chunk, in_dtype, in_endian);
        write_scalar_ne(&mut out, out_dtype, v);
    }
    Ok(out)
}

/// Validate that `dtype` is supported by `pcodec` (`u16/u32/u64/i16/i32/i64/f16/f32/f64`).
pub(crate) fn validate_pcodec_dtype(dtype: SampleType, chunk_key: &str) -> Result<(), ZarrError> {
    #[cfg(not(feature = "pcodec"))]
    {
        let _ = dtype;
        Err(codec_err(
            "pcodec",
            chunk_key,
            "pcodec decoding disabled (enable the `pcodec` feature)",
        ))
    }
    #[cfg(feature = "pcodec")]
    {
        if pco_number_type(dtype).is_none() {
            return Err(codec_err(
                "pcodec",
                chunk_key,
                format!("unsupported pcodec sample type {}", dtype.numpy_name()),
            ));
        }
        Ok(())
    }
}

#[cfg(feature = "pcodec")]
fn pco_number_type(dtype: SampleType) -> Option<NumberType> {
    match dtype {
        SampleType::Uint16 => Some(NumberType::U16),
        SampleType::Uint32 => Some(NumberType::U32),
        SampleType::Uint64 => Some(NumberType::U64),
        SampleType::Int16 => Some(NumberType::I16),
        SampleType::Int32 => Some(NumberType::I32),
        SampleType::Int64 => Some(NumberType::I64),
        SampleType::Float16 => Some(NumberType::F16),
        SampleType::Float32 => Some(NumberType::F32),
        SampleType::Float64 => Some(NumberType::F64),
        _ => None,
    }
}

#[cfg(feature = "pcodec")]
fn decode_pco_typed<T, F>(
    src: &[u8],
    expected_num_type: NumberType,
    expected_elems: usize,
    elem_bytes: usize,
    chunk_key: &str,
    write_ne: F,
) -> Result<Vec<u8>, ZarrError>
where
    T: Number,
    F: Fn(&mut Vec<u8>, T),
{
    let max_bytes = expected_elems
        .checked_mul(elem_bytes)
        .ok_or_else(|| ZarrError::ChunkTooLarge {
            chunk_key: chunk_key.to_string(),
            bytes: usize::MAX,
            cap: MAX_DECODED_CHUNK_BYTES,
        })?;
    if max_bytes > MAX_DECODED_CHUNK_BYTES {
        return Err(ZarrError::ChunkTooLarge {
            chunk_key: chunk_key.to_string(),
            bytes: max_bytes,
            cap: MAX_DECODED_CHUNK_BYTES,
        });
    }

    let (fd, mut cursor) =
        FileDecompressor::new(src).map_err(|e| codec_err("pcodec", chunk_key, e.to_string()))?;
    if let Some(uniform) = fd.uniform_type()
        && uniform != expected_num_type
    {
        return Err(codec_err(
            "pcodec",
            chunk_key,
            format!("pcodec uniform type {uniform:?} does not match expected {expected_num_type:?}"),
        ));
    }

    let mut total_elems = 0usize;
    let mut chunk_buf: Vec<T> = Vec::new();
    let mut out_bytes: Vec<u8> = Vec::new();

    loop {
        match fd
            .chunk_decompressor::<T, _>(cursor)
            .map_err(|e| codec_err("pcodec", chunk_key, e.to_string()))?
        {
            DecompressorItem::EndOfData(_) => break,
            DecompressorItem::Chunk(mut cd) => {
                let n = cd.n();
                let new_total = total_elems.checked_add(n).ok_or_else(|| {
                    codec_err("pcodec", chunk_key, "pcodec element count overflow")
                })?;
                if new_total > expected_elems {
                    return Err(codec_err(
                        "pcodec",
                        chunk_key,
                        format!(
                            "pcodec stream declares at least {new_total} elements, exceeding expected {expected_elems}"
                        ),
                    ));
                }
                let new_bytes = new_total.checked_mul(elem_bytes).ok_or_else(|| {
                    ZarrError::ChunkTooLarge {
                        chunk_key: chunk_key.to_string(),
                        bytes: usize::MAX,
                        cap: MAX_DECODED_CHUNK_BYTES,
                    }
                })?;
                if new_bytes > MAX_DECODED_CHUNK_BYTES {
                    return Err(ZarrError::ChunkTooLarge {
                        chunk_key: chunk_key.to_string(),
                        bytes: new_bytes,
                        cap: MAX_DECODED_CHUNK_BYTES,
                    });
                }

                chunk_buf.resize(n, T::default());
                let progress = cd
                    .read(&mut chunk_buf)
                    .map_err(|e| codec_err("pcodec", chunk_key, e.to_string()))?;
                if !progress.finished || progress.n_processed != n {
                    return Err(codec_err(
                        "pcodec",
                        chunk_key,
                        format!(
                            "incomplete pcodec chunk decode: processed {} of {n}",
                            progress.n_processed
                        ),
                    ));
                }
                if out_bytes.is_empty() && expected_elems > 0 {
                    out_bytes.reserve_exact(max_bytes);
                }
                for &val in &chunk_buf {
                    write_ne(&mut out_bytes, val);
                }
                total_elems = new_total;
                cursor = cd.into_src();
            }
        }
    }

    if total_elems != expected_elems {
        return Err(codec_err(
            "pcodec",
            chunk_key,
            format!("pcodec decoded {total_elems} elements, expected {expected_elems}"),
        ));
    }
    Ok(out_bytes)
}

/// Decode a standalone `pcodec` (`pco`) payload into native-endian sample bytes, verifying chunk
/// element counts against `expected_elems` and `MAX_DECODED_CHUNK_BYTES` before allocating.
#[cfg(not(feature = "pcodec"))]
pub(crate) fn decode_pcodec(
    _src: &[u8],
    _dtype: SampleType,
    _expected_elems: usize,
    chunk_key: &str,
) -> Result<Vec<u8>, ZarrError> {
    Err(codec_err(
        "pcodec",
        chunk_key,
        "pcodec decoding disabled (enable the `pcodec` feature)",
    ))
}

/// Decode a standalone `pcodec` (`pco`) payload into native-endian sample bytes, verifying chunk
/// element counts against `expected_elems` and `MAX_DECODED_CHUNK_BYTES` before allocating.
#[cfg(feature = "pcodec")]
pub(crate) fn decode_pcodec(
    src: &[u8],
    dtype: SampleType,
    expected_elems: usize,
    chunk_key: &str,
) -> Result<Vec<u8>, ZarrError> {
    let num_type = pco_number_type(dtype).ok_or_else(|| {
        codec_err(
            "pcodec",
            chunk_key,
            format!("unsupported pcodec sample type {}", dtype.numpy_name()),
        )
    })?;
    let elem_bytes = dtype.bytes_per_sample();

    match dtype {
        SampleType::Uint16 => {
            decode_pco_typed::<u16, _>(src, num_type, expected_elems, elem_bytes, chunk_key, |o, v| {
                o.extend_from_slice(&v.to_ne_bytes());
            })
        }
        SampleType::Uint32 => {
            decode_pco_typed::<u32, _>(src, num_type, expected_elems, elem_bytes, chunk_key, |o, v| {
                o.extend_from_slice(&v.to_ne_bytes());
            })
        }
        SampleType::Uint64 => {
            decode_pco_typed::<u64, _>(src, num_type, expected_elems, elem_bytes, chunk_key, |o, v| {
                o.extend_from_slice(&v.to_ne_bytes());
            })
        }
        SampleType::Int16 => {
            decode_pco_typed::<i16, _>(src, num_type, expected_elems, elem_bytes, chunk_key, |o, v| {
                o.extend_from_slice(&v.to_ne_bytes());
            })
        }
        SampleType::Int32 => {
            decode_pco_typed::<i32, _>(src, num_type, expected_elems, elem_bytes, chunk_key, |o, v| {
                o.extend_from_slice(&v.to_ne_bytes());
            })
        }
        SampleType::Int64 => {
            decode_pco_typed::<i64, _>(src, num_type, expected_elems, elem_bytes, chunk_key, |o, v| {
                o.extend_from_slice(&v.to_ne_bytes());
            })
        }
        SampleType::Float16 => {
            decode_pco_typed::<f16, _>(src, num_type, expected_elems, elem_bytes, chunk_key, |o, v| {
                o.extend_from_slice(&v.to_bits().to_ne_bytes());
            })
        }
        SampleType::Float32 => {
            decode_pco_typed::<f32, _>(src, num_type, expected_elems, elem_bytes, chunk_key, |o, v| {
                o.extend_from_slice(&v.to_ne_bytes());
            })
        }
        SampleType::Float64 => {
            decode_pco_typed::<f64, _>(src, num_type, expected_elems, elem_bytes, chunk_key, |o, v| {
                o.extend_from_slice(&v.to_ne_bytes());
            })
        }
        _ => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn bitround_config_validates_dtype_and_keepbits_bounds() {
        assert!(bitround_wire_dtype(&json!({"keepbits": 0}), SampleType::Float16, true, "c").is_ok());
        assert!(bitround_wire_dtype(&json!({"keepbits": 10}), SampleType::Float16, true, "c").is_ok());
        assert!(bitround_wire_dtype(&json!({"keepbits": 23}), SampleType::Float32, true, "c").is_ok());
        assert!(bitround_wire_dtype(&json!({"keepbits": 52}), SampleType::Float64, true, "c").is_ok());

        // Exceeding mantissa bits is rejected
        assert!(bitround_wire_dtype(&json!({"keepbits": 11}), SampleType::Float16, true, "c").is_err());
        assert!(bitround_wire_dtype(&json!({"keepbits": 24}), SampleType::Float32, true, "c").is_err());
        assert!(bitround_wire_dtype(&json!({"keepbits": 53}), SampleType::Float64, true, "c").is_err());

        // Missing / invalid keepbits or non-float dtype
        assert!(bitround_wire_dtype(&json!({}), SampleType::Float32, true, "c").is_err());
        assert!(bitround_wire_dtype(&json!({"keepbits": -1}), SampleType::Float32, true, "c").is_err());
        assert!(bitround_wire_dtype(&json!({"keepbits": "4"}), SampleType::Float32, true, "c").is_err());
        assert!(bitround_wire_dtype(&json!({"keepbits": 4}), SampleType::Int32, true, "c").is_err());
        assert!(bitround_wire_dtype(&json!({"keepbits": 4}), SampleType::Bool, true, "c").is_err());
    }

    #[test]
    fn quantize_config_parses_dtype_and_astype_and_rejects_invalid() {
        assert_eq!(
            parse_quantize_config(&json!({"digits": 3}), SampleType::Float64, Endianness::Little, "c")
                .unwrap(),
            (SampleType::Float64, Endianness::Little)
        );
        assert_eq!(
            parse_quantize_config(
                &json!({"digits": -2, "dtype": "<f8", "astype": ">f4"}),
                SampleType::Float64,
                Endianness::Little,
                "c",
            )
            .unwrap(),
            (SampleType::Float32, Endianness::Big)
        );

        // Non-float logical, missing/non-int digits, mismatched dtype, non-float astype
        assert!(parse_quantize_config(&json!({"digits": 2}), SampleType::Int16, Endianness::Little, "c").is_err());
        assert!(parse_quantize_config(&json!({}), SampleType::Float32, Endianness::Little, "c").is_err());
        assert!(parse_quantize_config(&json!({"digits": 1.5}), SampleType::Float32, Endianness::Little, "c").is_err());
        assert!(parse_quantize_config(
            &json!({"digits": 2, "dtype": "<f8"}),
            SampleType::Float32,
            Endianness::Little,
            "c",
        ).is_err());
        assert!(parse_quantize_config(
            &json!({"digits": 2, "dtype": "<i4"}),
            SampleType::Float32,
            Endianness::Little,
            "c",
        ).is_err());
        assert!(parse_quantize_config(
            &json!({"digits": 2, "astype": "<i2"}),
            SampleType::Float32,
            Endianness::Little,
            "c",
        ).is_err());
    }

    #[test]
    fn fixedscaleoffset_config_validates_scale_offset_and_dtypes() {
        let cfg = parse_fixedscaleoffset_config(
            &json!({"scale": 100.0, "offset": 273.15, "dtype": "<f8", "astype": ">i2"}),
            SampleType::Float64,
            Endianness::Little,
            "c",
        )
        .unwrap();
        assert_eq!(cfg.scale, 100.0);
        assert_eq!(cfg.offset, 273.15);
        assert_eq!(cfg.wire_dtype, SampleType::Int16);
        assert_eq!(cfg.wire_endian, Endianness::Big);

        // Without astype, inherits logical dtype/endian
        let cfg2 = parse_fixedscaleoffset_config(
            &json!({"scale": 10.0, "offset": 0.0}),
            SampleType::Float32,
            Endianness::Big,
            "c",
        )
        .unwrap();
        assert_eq!((cfg2.wire_dtype, cfg2.wire_endian), (SampleType::Float32, Endianness::Big));

        // Zero scale, missing offset, mismatched dtype, unsupported complex dtype
        assert!(parse_fixedscaleoffset_config(
            &json!({"scale": 0.0, "offset": 0.0}),
            SampleType::Float32,
            Endianness::Little,
            "c",
        ).is_err());
        assert!(parse_fixedscaleoffset_config(
            &json!({"scale": 10.0}),
            SampleType::Float32,
            Endianness::Little,
            "c",
        ).is_err());
        assert!(parse_fixedscaleoffset_config(
            &json!({"scale": 10.0, "offset": 0.0, "dtype": "<f4"}),
            SampleType::Float64,
            Endianness::Little,
            "c",
        ).is_err());
        assert!(parse_fixedscaleoffset_config(
            &json!({"scale": 10.0, "offset": 0.0}),
            SampleType::CFloat32,
            Endianness::Little,
            "c",
        ).is_err());
    }

    #[test]
    fn delta_and_astype_configs_validate_dtypes_and_required_fields() {
        assert_eq!(
            parse_delta_config(&json!({"dtype": "<i4", "astype": ">i2"}), SampleType::Int32, Endianness::Little, "c")
                .unwrap(),
            (SampleType::Int16, Endianness::Big)
        );
        assert_eq!(
            parse_delta_config(&json!({}), SampleType::Uint8, Endianness::Little, "c").unwrap(),
            (SampleType::Uint8, Endianness::Little)
        );
        assert!(parse_delta_config(&json!({}), SampleType::Bool, Endianness::Little, "c").is_err());
        assert!(parse_delta_config(&json!({"dtype": "<i2"}), SampleType::Int32, Endianness::Little, "c").is_err());

        assert_eq!(
            parse_astype_config(&json!({"encode_dtype": ">i2", "decode_dtype": "<f4"}), SampleType::Float32, "c")
                .unwrap(),
            (SampleType::Int16, Endianness::Big)
        );
        assert!(parse_astype_config(&json!({}), SampleType::Float32, "c").is_err());
        assert!(parse_astype_config(&json!({"encode_dtype": 123}), SampleType::Float32, "c").is_err());
        assert!(parse_astype_config(
            &json!({"encode_dtype": "<i2", "decode_dtype": "<f8"}),
            SampleType::Float32,
            "c",
        ).is_err());
    }

    #[test]
    fn fixedscaleoffset_casts_at_each_integer_width() {
        use SampleType::*;
        let cast = |dtype, value: f64| {
            decode_fixedscaleoffset(&value.to_le_bytes(), Float64, Endianness::Little, dtype, 1.0, 0.0, "c").unwrap()
        };
        assert_eq!(cast(Uint8, -1.125), [255]);
        assert_eq!(cast(Int8, 128.75), i8::MIN.to_ne_bytes());
        assert_eq!(cast(Uint16, -1.125), u16::MAX.to_ne_bytes());
        assert_eq!(cast(Int16, 32768.75), i16::MIN.to_ne_bytes());
        assert_eq!(cast(Uint32, 4_000_000_000.75), 4_000_000_000u32.to_ne_bytes());
        assert_eq!(cast(Int32, -2_000_000_000.75), (-2_000_000_000i32).to_ne_bytes());
        assert_eq!(cast(Uint64, 2f64.powi(63)), (1u64 << 63).to_ne_bytes());
        assert_eq!(cast(Int64, -2f64.powi(55)), (-(1i64 << 55)).to_ne_bytes());
    }

    #[test]
    fn decode_fixedscaleoffset_covers_int_f32_f16_endianness_and_errors() {
        // Big-endian i16 -> f64: (x / 10.0) + 100.0
        let raw_be: Vec<u8> = [0_i16, 25_i16, -50_i16]
            .into_iter()
            .flat_map(i16::to_be_bytes)
            .collect();
        let out = decode_fixedscaleoffset(
            &raw_be,
            SampleType::Int16,
            Endianness::Big,
            SampleType::Float64,
            10.0,
            100.0,
            "0.0",
        )
        .unwrap();
        let vals: Vec<f64> = out
            .chunks_exact(8)
            .map(|c| f64::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(vals, vec![100.0, 102.5, 95.0]);

        // Float32 wire promotion path
        let raw_f32: Vec<u8> = [2.0_f32, 6.0_f32]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let out32 = decode_fixedscaleoffset(
            &raw_f32,
            SampleType::Float32,
            Endianness::Little,
            SampleType::Float32,
            2.0,
            10.0,
            "0.0",
        )
        .unwrap();
        let vals32: Vec<f32> = out32
            .chunks_exact(4)
            .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(vals32, vec![11.0, 13.0]);

        // Float16 wire promotion path
        let raw_f16: Vec<u8> = [f16::from_f32(4.0), f16::from_f32(-2.0)]
            .into_iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect();
        let out16 = decode_fixedscaleoffset(
            &raw_f16,
            SampleType::Float16,
            Endianness::Little,
            SampleType::Float32,
            2.0,
            1.0,
            "0.0",
        )
        .unwrap();
        let vals16: Vec<f32> = out16
            .chunks_exact(4)
            .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(vals16, vec![3.0, 0.0]);

        // Empty input and error cases
        assert!(decode_fixedscaleoffset(
            &[],
            SampleType::Int16,
            Endianness::Little,
            SampleType::Float64,
            1.0,
            0.0,
            "0.0",
        )
        .unwrap()
        .is_empty());
        assert!(decode_fixedscaleoffset(
            &[0, 1, 2],
            SampleType::Int16,
            Endianness::Little,
            SampleType::Float64,
            1.0,
            0.0,
            "0.0",
        )
        .is_err());
        assert!(decode_fixedscaleoffset(
            &[0, 0],
            SampleType::Int16,
            Endianness::Little,
            SampleType::Float64,
            0.0,
            0.0,
            "0.0",
        )
        .is_err());
        assert!(decode_fixedscaleoffset(
            &[0, 0],
            SampleType::Int16,
            Endianness::Little,
            SampleType::Float64,
            1.0,
            f64::NAN,
            "0.0",
        )
        .is_err());
    }

    #[test]
    fn decode_delta_covers_wrapping_ints_floats_and_errors() {
        // Signed i8 wrapping cumsum: 100, +50 -> -106, -50 -> 100
        let out_i8 = decode_delta(
            &[100_i8 as u8, 50_i8 as u8, (-50_i8) as u8],
            SampleType::Int8,
            Endianness::Little,
            SampleType::Int8,
            "c",
        )
        .unwrap();
        let vals_i8: Vec<i8> = out_i8.into_iter().map(|b| b as i8).collect();
        assert_eq!(vals_i8, vec![100, -106, 100]);

        // Unsigned u8 wrapping cumsum: 250, +10 -> 4, +2 -> 6
        let out_u8 = decode_delta(
            &[250, 10, 2],
            SampleType::Uint8,
            Endianness::Little,
            SampleType::Uint8,
            "c",
        )
        .unwrap();
        assert_eq!(out_u8, vec![250, 4, 6]);

        // Cross-dtype BE i16 -> i32
        let raw_be: Vec<u8> = [10_i16, -3_i16, 5_i16]
            .into_iter()
            .flat_map(i16::to_be_bytes)
            .collect();
        let out_i32 = decode_delta(
            &raw_be,
            SampleType::Int16,
            Endianness::Big,
            SampleType::Int32,
            "c",
        )
        .unwrap();
        let vals_i32: Vec<i32> = out_i32
            .chunks_exact(4)
            .map(|c| i32::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(vals_i32, vec![10, 7, 12]);

        // Float16, Float32, Float64 cumsum
        let raw_f32: Vec<u8> = [1.5_f32, 2.5_f32, -1.0_f32]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let out_f32 = decode_delta(
            &raw_f32,
            SampleType::Float32,
            Endianness::Little,
            SampleType::Float32,
            "c",
        )
        .unwrap();
        let vals_f32: Vec<f32> = out_f32
            .chunks_exact(4)
            .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(vals_f32, vec![1.5, 4.0, 3.0]);

        let raw_f64: Vec<u8> = [0.25_f64, 0.75_f64]
            .into_iter()
            .flat_map(f64::to_be_bytes)
            .collect();
        let out_f64 = decode_delta(
            &raw_f64,
            SampleType::Float64,
            Endianness::Big,
            SampleType::Float64,
            "c",
        )
        .unwrap();
        let vals_f64: Vec<f64> = out_f64
            .chunks_exact(8)
            .map(|c| f64::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(vals_f64, vec![0.25, 1.0]);

        let raw_f16: Vec<u8> = [f16::from_f32(1.0), f16::from_f32(0.5)]
            .into_iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect();
        let out_f16 = decode_delta(
            &raw_f16,
            SampleType::Float16,
            Endianness::Little,
            SampleType::Float16,
            "c",
        )
        .unwrap();
        let vals_f16: Vec<f32> = out_f16
            .chunks_exact(2)
            .map(|c| f16::from_bits(u16::from_ne_bytes(c.try_into().unwrap())).to_f32())
            .collect();
        assert_eq!(vals_f16, vec![1.0, 1.5]);

        // Empty and error cases
        assert!(decode_delta(&[], SampleType::Int32, Endianness::Little, SampleType::Int32, "c")
            .unwrap()
            .is_empty());
        assert!(decode_delta(&[1], SampleType::Bool, Endianness::Little, SampleType::Bool, "c").is_err());
        assert!(decode_delta(&[1, 2, 3], SampleType::Int32, Endianness::Little, SampleType::Int32, "c").is_err());
    }

    #[test]
    fn decode_delta_mixed_u64_and_signed_promotes_to_float64() {
        // NumPy promotes mixed Uint64 + signed integer pairs (e.g. i8/u8, u8/i8) to float64.
        // At 2^53, adding 1 in f64 rounds back to 2^53 (ties-to-even), matching numcodecs 0.17.1.
        let base_u64 = 1_u64 << 53;
        let raw_u64: Vec<u8> = [base_u64, 1_u64, 1_u64]
            .into_iter()
            .flat_map(u64::to_le_bytes)
            .collect();
        let out_i64 = decode_delta(
            &raw_u64,
            SampleType::Uint64,
            Endianness::Little,
            SampleType::Int64,
            "c",
        )
        .unwrap();
        let vals_i64: Vec<i64> = out_i64
            .chunks_exact(8)
            .map(|c| i64::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(vals_i64, vec![1_i64 << 53, 1_i64 << 53, 1_i64 << 53]);

        // Reverse signedness pair: dtype=u8 (Uint64), astype=i8 (Int64).
        let base_i64 = 1_i64 << 53;
        let raw_i64: Vec<u8> = [base_i64, 1_i64, 1_i64]
            .into_iter()
            .flat_map(i64::to_le_bytes)
            .collect();
        let out_u64 = decode_delta(
            &raw_i64,
            SampleType::Int64,
            Endianness::Little,
            SampleType::Uint64,
            "c",
        )
        .unwrap();
        let vals_u64: Vec<u64> = out_u64
            .chunks_exact(8)
            .map(|c| u64::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(vals_u64, vec![base_u64, base_u64, base_u64]);
    }

    #[test]
    fn decode_astype_casts_across_numeric_and_bool_types() {
        // BE u16 -> f32
        let raw_u16: Vec<u8> = [0_u16, 42_u16, 1000_u16]
            .into_iter()
            .flat_map(u16::to_be_bytes)
            .collect();
        let out_f32 = decode_astype(
            &raw_u16,
            SampleType::Uint16,
            Endianness::Big,
            SampleType::Float32,
            "c",
        )
        .unwrap();
        let vals: Vec<f32> = out_f32
            .chunks_exact(4)
            .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(vals, vec![0.0, 42.0, 1000.0]);

        // f16 (+0.0, -0.0, 1.5) -> Bool
        let raw_f16: Vec<u8> = [
            f16::from_f32(0.0).to_bits(),
            f16::from_f32(-0.0).to_bits(),
            f16::from_f32(1.5).to_bits(),
        ]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();
        let out_bool = decode_astype(
            &raw_f16,
            SampleType::Float16,
            Endianness::Little,
            SampleType::Bool,
            "c",
        )
        .unwrap();
        assert_eq!(out_bool, vec![0, 0, 1]);

        // Empty & misaligned
        assert!(decode_astype(&[], SampleType::Uint8, Endianness::Little, SampleType::Float64, "c")
            .unwrap()
            .is_empty());
        assert!(decode_astype(&[1, 2, 3], SampleType::Float32, Endianness::Little, SampleType::Float64, "c").is_err());
    }

    #[cfg(feature = "pcodec")]
    #[test]
    fn pcodec_validates_dtypes_and_roundtrips_or_rejects_mismatches() {
        for ok in [
            SampleType::Uint16,
            SampleType::Uint32,
            SampleType::Uint64,
            SampleType::Int16,
            SampleType::Int32,
            SampleType::Int64,
            SampleType::Float16,
            SampleType::Float32,
            SampleType::Float64,
        ] {
            assert!(validate_pcodec_dtype(ok, "c").is_ok(), "expected {ok:?} valid");
        }
        for bad in [SampleType::Uint8, SampleType::Int8, SampleType::Bool, SampleType::CFloat32] {
            assert!(validate_pcodec_dtype(bad, "c").is_err(), "expected {bad:?} invalid");
        }

        // Round-trip f32
        let src_f32 = vec![1.25_f32, -3.5, 0.0, 42.75];
        let compressed = pco::standalone::simple_compress(&src_f32, &pco::ChunkConfig::default())
            .expect("pco compress f32");
        let decoded = decode_pcodec(&compressed, SampleType::Float32, src_f32.len(), "0.0").unwrap();
        let got_f32: Vec<f32> = decoded
            .chunks_exact(4)
            .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(got_f32, src_f32);

        // Wrong expected_elems (too small and too large)
        assert!(decode_pcodec(&compressed, SampleType::Float32, 2, "0.0").is_err());
        assert!(decode_pcodec(&compressed, SampleType::Float32, 8, "0.0").is_err());

        // Mismatched dtype (f32 payload decoded as i32)
        assert!(decode_pcodec(&compressed, SampleType::Int32, src_f32.len(), "0.0").is_err());

        // Corrupt bytes
        assert!(decode_pcodec(&[0xde, 0xad, 0xbe, 0xef], SampleType::Float32, 4, "0.0").is_err());

        // Round-trip i16
        let src_i16 = vec![-1000_i16, 0, 123, 32767];
        let comp_i16 = pco::standalone::simple_compress(&src_i16, &pco::ChunkConfig::default())
            .expect("pco compress i16");
        let dec_i16 = decode_pcodec(&comp_i16, SampleType::Int16, src_i16.len(), "0.0").unwrap();
        let got_i16: Vec<i16> = dec_i16
            .chunks_exact(2)
            .map(|c| i16::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(got_i16, src_i16);
    }

    #[cfg(not(feature = "pcodec"))]
    #[test]
    fn pcodec_reports_disabled_when_feature_off() {
        assert!(validate_pcodec_dtype(SampleType::Float32, "c").is_err());
        assert!(decode_pcodec(&[], SampleType::Float32, 0, "c").is_err());
    }
}
