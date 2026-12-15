#[cfg(doc)]
use crate::ArrayMeta;
use crate::{Endianness, SampleType, StringDtype, UnreadableArray, ZarrError};
use base64::Engine as _;
use serde_json::Value;
use std::collections::BTreeMap;

/// Typed Zarr storage `fill_value`, preserving exact 64-bit integer values above `2^53` and
/// complex `(re, im)` pairs, as well as decoded string labels.
#[derive(Debug, Clone, PartialEq)]
pub enum StorageFillValue {
    Float(f64),
    Int64(i64),
    Uint64(u64),
    Complex(f64, f64),
    String(String),
}

impl StorageFillValue {
    /// Lossy `f64` view of this storage fill value (used by float pipelines and legacy accessors).
    /// For [`StorageFillValue::Complex`], returns the real component.
    #[inline]
    pub fn as_f64(&self) -> f64 {
        match *self {
            Self::Float(v) => v,
            Self::Int64(v) => v as f64,
            Self::Uint64(v) => v as f64,
            Self::Complex(re, _) => re,
            Self::String(_) => f64::NAN,
        }
    }

    /// Scalar `f64` view when representable without discarding a nonzero imaginary part.
    #[inline]
    pub fn as_scalar_f64(&self) -> Option<f64> {
        match *self {
            Self::Float(v) => Some(v),
            Self::Int64(v) => Some(v as f64),
            Self::Uint64(v) => Some(v as f64),
            Self::Complex(re, 0.0) => Some(re),
            Self::Complex(_, _) | Self::String(_) => None,
        }
    }

    /// Complex `(re, im)` view of this storage fill value.
    #[inline]
    pub fn as_complex(&self) -> (f64, f64) {
        match *self {
            Self::Complex(re, im) => (re, im),
            Self::String(_) => (f64::NAN, f64::NAN),
            Self::Float(v) => (v, 0.0),
            Self::Int64(v) => (v as f64, 0.0),
            Self::Uint64(v) => (v as f64, 0.0),
        }
    }

    /// Exact `i64` storage fill value when representable as a signed 64-bit integer.
    #[inline]
    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Self::Int64(v) => Some(v),
            Self::Uint64(v) => i64::try_from(v).ok(),
            Self::Float(v) => cogzilla_raster::exact_i64_from_f64(v),
            Self::Complex(_, _) | Self::String(_) => None,
        }
    }

    /// Exact `u64` storage fill value when representable as an unsigned 64-bit integer.
    #[inline]
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::Uint64(v) => Some(v),
            Self::Int64(v) => u64::try_from(v).ok(),
            Self::Float(v) => cogzilla_raster::exact_u64_from_f64(v),
            Self::Complex(_, _) | Self::String(_) => None,
        }
    }
}

pub(super) fn decode_string_fill_value(
    dtype: &StringDtype,
    raw: &Value,
) -> Result<StorageFillValue, String> {
    let label = raw.as_str().ok_or("expected a string fill value")?;
    let label = match dtype {
        StringDtype::FixedBytes(width) => {
            let mut bytes = base64::engine::general_purpose::STANDARD
                .decode(label)
                .map_err(|e| format!("invalid Base64 string fill: {e}"))?;
            if bytes.len() > *width {
                return Err(format!("string fill exceeds {width} bytes"));
            }
            if let Some(end) = bytes.iter().position(|&b| b == 0) {
                bytes.truncate(end);
            }
            String::from_utf8(bytes).map_err(|e| format!("invalid UTF-8 string fill: {e}"))?
        }
        StringDtype::FixedUtf32 { len, .. } => label
            .chars()
            .take(*len)
            .take_while(|&c| c != '\0')
            .collect(),
        StringDtype::VlenUtf8 => label.to_owned(),
    };
    Ok(StorageFillValue::String(label))
}

/// Round directly to binary16 even on targets whose hardware conversion goes through f32.
/// Round the intermediate to odd so an inexact value cannot become a false half-way tie.
pub(super) fn packed_f16(value: f64) -> half::f16 {
    let mut x = value as f32;
    if x.to_bits() & 1 == 0 {
        if f64::from(x) < value {
            x = x.next_up();
        } else if f64::from(x) > value {
            x = x.next_down();
        }
    }
    half::f16::from_f32(x)
}

/// Extract a finite scalar `f64` from a CF attribute value (number or single-element numeric array).
pub(super) fn cf_scalar(v: Option<&Value>) -> Option<&serde_json::Number> {
    match v? {
        Value::Number(n) => Some(n),
        Value::Array(arr) if arr.len() == 1 => arr[0].as_number(),
        _ => None,
    }
}

pub(super) fn cf_scalar_f64(v: Option<&Value>) -> Option<f64> {
    cf_scalar(v)?.as_f64().filter(|x| x.is_finite())
}

fn is_float_dtype(dtype: SampleType) -> bool {
    matches!(
        dtype,
        SampleType::Float16 | SampleType::Float32 | SampleType::Float64
    )
}

pub(super) fn is_complex_dtype(dtype: SampleType) -> bool {
    matches!(
        dtype,
        SampleType::CInt16 | SampleType::CInt32 | SampleType::CFloat32 | SampleType::CFloat64
    )
}

/// Validate CF `_FillValue` and `missing_value` attributes on a numeric array so an undecodable
/// sentinel is reported via [`ArrayMeta::unreadable`] instead of silently falling back to the
/// array's `fill_value`.
pub(super) fn validate_cf_fill_attrs(
    attributes: &BTreeMap<String, Value>,
    dtype: SampleType,
    endianness: Endianness,
) -> Result<(), UnreadableArray> {
    if is_complex_dtype(dtype) {
        return Ok(());
    }
    if let Some(v) = attributes.get("_FillValue")
        && let Err(detail) = decode_cf_fill_attr(v, dtype, endianness)
    {
        return Err(UnreadableArray::bad_field("_FillValue", detail));
    }
    if let Some(v) = attributes.get("missing_value")
        && let Err(detail) = decode_fill_values_list(v, dtype, endianness)
    {
        return Err(UnreadableArray::bad_field("missing_value", detail));
    }
    Ok(())
}

/// Validate that a decoded scalar `f64` fill value is an exact finite integer within the range
/// of an integer `dtype` (floating-point dtypes pass through unchanged).
fn validate_integer_fill_f64(fv: f64, dtype: SampleType) -> Result<f64, String> {
    let bounds: (f64, f64) = match dtype {
        SampleType::Bool | SampleType::Uint1 => (0.0, 1.0),
        SampleType::Uint4 => (0.0, 15.0),
        SampleType::Uint8 => (0.0, f64::from(u8::MAX)),
        SampleType::Int8 => (f64::from(i8::MIN), f64::from(i8::MAX)),
        SampleType::Uint12 => (0.0, 4095.0),
        SampleType::Uint16 => (0.0, f64::from(u16::MAX)),
        SampleType::Int16 => (f64::from(i16::MIN), f64::from(i16::MAX)),
        SampleType::Uint32 => (0.0, f64::from(u32::MAX)),
        SampleType::Int32 => (f64::from(i32::MIN), f64::from(i32::MAX)),
        SampleType::Float16
        | SampleType::Float32
        | SampleType::Float64
        | SampleType::CFloat32
        | SampleType::CFloat64
        | SampleType::CInt16
        | SampleType::CInt32
        | SampleType::Int64
        | SampleType::Uint64 => return Ok(fv),
    };
    if !fv.is_finite() || fv.fract() != 0.0 {
        return Err(format!(
            "fill value {fv} is not a finite integer representable as {}",
            dtype.numpy_name()
        ));
    }
    if fv < bounds.0 || fv > bounds.1 {
        return Err(format!(
            "fill value {fv} is out of range [{}..={}] for {}",
            bounds.0 as i64,
            bounds.1 as i64,
            dtype.numpy_name()
        ));
    }
    Ok(fv)
}

pub(super) fn decode_complex_fill_value(
    v: &Value,
    dtype: SampleType,
    endianness: Endianness,
) -> Result<Option<(f64, f64)>, String> {
    if matches!(v, Value::Null) {
        return Ok(None);
    }
    let comp_dtype = match dtype {
        SampleType::CFloat32 => SampleType::Float32,
        SampleType::CFloat64 => SampleType::Float64,
        SampleType::CInt16 => SampleType::Int16,
        SampleType::CInt32 => SampleType::Int32,
        other => {
            return Err(format!(
                "complex fill value is not valid for non-complex dtype {}",
                other.numpy_name()
            ));
        }
    };
    match v {
        Value::Array(parts) if parts.len() == 2 => {
            let re = decode_fill_value(&parts[0], comp_dtype, endianness)?
                .ok_or_else(|| "complex fill_value real component cannot be null".to_string())?;
            let im = decode_fill_value(&parts[1], comp_dtype, endianness)?.ok_or_else(|| {
                "complex fill_value imaginary component cannot be null".to_string()
            })?;
            let re = validate_integer_fill_f64(re, comp_dtype)?;
            let im = validate_integer_fill_f64(im, comp_dtype)?;
            Ok(Some((re, im)))
        }
        other => Err(format!(
            "expected 2-element [re, im] array for {} fill_value, got {other}",
            dtype.numpy_name()
        )),
    }
}

pub(super) fn decode_complex_fill_values_list(
    v: &Value,
    dtype: SampleType,
    endianness: Endianness,
) -> Result<Vec<(f64, f64)>, String> {
    match v {
        Value::Null => Ok(Vec::new()),
        Value::Array(arr) if arr.iter().all(Value::is_array) => {
            let mut out = Vec::with_capacity(arr.len());
            for elem in arr {
                if let Some(pair) = decode_complex_fill_value(elem, dtype, endianness)? {
                    out.push(pair);
                }
            }
            Ok(out)
        }
        other => Ok(decode_complex_fill_value(other, dtype, endianness)?
            .into_iter()
            .collect()),
    }
}

pub(super) fn push_unique_complex(out: &mut Vec<(f64, f64)>, pair: (f64, f64)) {
    let dup = out.iter().any(|&(re, im)| {
        ((re.is_nan() && pair.0.is_nan()) || re == pair.0)
            && ((im.is_nan() && pair.1.is_nan()) || im == pair.1)
    });
    if !dup {
        out.push(pair);
    }
}

/// Decode a Zarr storage `fill_value` into a typed [`StorageFillValue`], preserving exact
/// 64-bit integer values (`Int64`/`Uint64`) and complex `(re, im)` pairs across JSON numbers,
/// numeric strings, `[re, im]` arrays, and `_Unsigned` reinterpretation.
pub(super) fn decode_storage_fill_value(
    v: &Value,
    dtype: SampleType,
    endianness: Endianness,
    cf_unsigned: bool,
) -> Result<Option<StorageFillValue>, String> {
    if matches!(v, Value::Null) {
        return Ok(None);
    }
    match dtype {
        SampleType::CFloat32 | SampleType::CFloat64 | SampleType::CInt16 | SampleType::CInt32 => {
            Ok(decode_complex_fill_value(v, dtype, endianness)?
                .map(|(re, im)| StorageFillValue::Complex(re, im)))
        }
        SampleType::Int64 | SampleType::Uint64 => {
            let from_float = |f| {
                cogzilla_raster::exact_i64_from_f64(f)
                    .map(i128::from)
                    .or_else(|| cogzilla_raster::exact_u64_from_f64(f).map(i128::from))
            };
            let integer = match v {
                Value::Number(n) => n
                    .as_i64()
                    .map(i128::from)
                    .or_else(|| n.as_u64().map(i128::from))
                    .or_else(|| n.as_f64().and_then(from_float)),
                Value::String(s) => s
                    .trim()
                    .parse::<i128>()
                    .ok()
                    .or_else(|| s.trim().parse::<f64>().ok().and_then(from_float)),
                Value::Bool(b) => Some(i128::from(*b)),
                _ => None,
            };
            integer
                .and_then(|i| {
                    if dtype == SampleType::Int64 {
                        i64::try_from(i).ok().map(StorageFillValue::Int64)
                    } else if cf_unsigned && i < 0 {
                        i64::try_from(i)
                            .ok()
                            .map(|i| StorageFillValue::Uint64(i as u64))
                    } else {
                        u64::try_from(i).ok().map(StorageFillValue::Uint64)
                    }
                })
                .map(Some)
                .ok_or_else(|| {
                    format!(
                        "fill value {v} is not representable as {}",
                        dtype.numpy_name()
                    )
                })
        }
        _ => {
            let raw = decode_fill_value(v, dtype, endianness)?;
            let adjusted = match raw {
                Some(fv) => {
                    let fv = if cf_unsigned {
                        reinterpret_unsigned_f64(fv, dtype)
                    } else {
                        fv
                    };
                    Some(validate_integer_fill_f64(fv, dtype)?)
                }
                None => None,
            };
            Ok(adjusted.map(StorageFillValue::Float))
        }
    }
}

/// xarray packs floating-point _FillValue attributes as little-endian doubles,
/// independently of the byte order used for chunks. Shorter encodings retain
/// the array byte order.
pub(super) fn decode_cf_fill_attr(
    v: &Value,
    dtype: SampleType,
    endianness: Endianness,
) -> Result<Option<f64>, String> {
    if let Value::String(s) = v {
        return decode_fill_value_str(s, dtype, endianness, Endianness::Little).map(Some);
    }
    decode_fill_value(v, dtype, endianness)
}

/// Decode a Zarr/CF fill value (`fill_value`, `_FillValue`, or one element of `missing_value`)
/// for a numeric array of `dtype` and `endianness`.
///
/// Accepts JSON `null` (`Ok(None)`), numbers, booleans, special float spellings (`"NaN"`,
/// `"Infinity"`, `"-Infinity"`), numeric strings, and — on floating-point dtypes — Zarr v3
/// `"0x..."` hex bit patterns and standard base64-encoded IEEE 754 floats (2, 4, or 8 bytes in
/// the array's byte order).
pub(super) fn decode_fill_value(
    v: &Value,
    dtype: SampleType,
    endianness: Endianness,
) -> Result<Option<f64>, String> {
    match v {
        Value::Null => Ok(None),
        Value::Number(n) => n
            .as_f64()
            .map(Some)
            .ok_or_else(|| format!("numeric fill value {n} is out of f64 range")),
        Value::Bool(b) => Ok(Some(if *b { 1.0 } else { 0.0 })),
        Value::String(s) => decode_fill_value_str(s, dtype, endianness, endianness).map(Some),
        other => Err(format!("cannot decode fill value {other}")),
    }
}

fn decode_fill_value_str(
    s: &str,
    dtype: SampleType,
    endianness: Endianness,
    double_endian: Endianness,
) -> Result<f64, String> {
    match s {
        "NaN" => return Ok(f64::NAN),
        "Infinity" => return Ok(f64::INFINITY),
        "-Infinity" => return Ok(f64::NEG_INFINITY),
        _ => {}
    }

    if is_float_dtype(dtype) {
        if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
            return decode_hex_float(hex, s, dtype);
        }
        if let Ok(v) = s.parse::<f64>() {
            return Ok(v);
        }
        if let Ok(bytes) = base64::engine::general_purpose::STANDARD.decode(s) {
            let endian = if bytes.len() == 8 {
                double_endian
            } else {
                endianness
            };
            return decode_float_bytes(&bytes, endian, s);
        }
        return Err(format!(
            "cannot decode string {s:?} as a {} fill value (expected number, NaN/Infinity/-Infinity, 0x hex, or 2/4/8-byte base64 float)",
            dtype.numpy_name()
        ));
    }

    if let Ok(v) = s.parse::<f64>() {
        return Ok(v);
    }

    Err(format!(
        "cannot decode string {s:?} as a {} fill value",
        dtype.numpy_name()
    ))
}

fn decode_hex_float(hex: &str, raw: &str, dtype: SampleType) -> Result<f64, String> {
    let digits = dtype.bytes_per_sample() * 2;
    if hex.len() != digits || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!(
            "invalid hex float fill value {raw:?}: expected {digits} hex digits for {}",
            dtype.numpy_name()
        ));
    }
    match hex.len() {
        4 => u16::from_str_radix(hex, 16)
            .map(|bits| f64::from(half::f16::from_bits(bits).to_f32()))
            .map_err(|_| format!("invalid hex float fill value {raw:?}")),
        8 => u32::from_str_radix(hex, 16)
            .map(|bits| f64::from(f32::from_bits(bits)))
            .map_err(|_| format!("invalid hex float fill value {raw:?}")),
        16 => u64::from_str_radix(hex, 16)
            .map(f64::from_bits)
            .map_err(|_| format!("invalid hex float fill value {raw:?}")),
        _ => Err(format!(
            "invalid hex float fill value {raw:?}: expected 4, 8, or 16 hex digits"
        )),
    }
}

fn decode_float_bytes(bytes: &[u8], endianness: Endianness, raw: &str) -> Result<f64, String> {
    let le = endianness == Endianness::Little;
    match bytes {
        &[b0, b1] => {
            let f = if le {
                half::f16::from_le_bytes([b0, b1])
            } else {
                half::f16::from_be_bytes([b0, b1])
            };
            Ok(f64::from(f.to_f32()))
        }
        &[b0, b1, b2, b3] => {
            let arr = [b0, b1, b2, b3];
            Ok(f64::from(if le {
                f32::from_le_bytes(arr)
            } else {
                f32::from_be_bytes(arr)
            }))
        }
        &[b0, b1, b2, b3, b4, b5, b6, b7] => {
            let arr = [b0, b1, b2, b3, b4, b5, b6, b7];
            Ok(if le {
                f64::from_le_bytes(arr)
            } else {
                f64::from_be_bytes(arr)
            })
        }
        other => Err(format!(
            "cannot decode base64 fill value {raw:?}: decoded {} bytes, expected 2, 4, or 8 bytes for IEEE 754 float",
            other.len()
        )),
    }
}

/// Extract one or more fill/missing values from a JSON scalar or array (used for CF `missing_value`).
pub(super) fn decode_fill_values_list(
    v: &Value,
    dtype: SampleType,
    endianness: Endianness,
) -> Result<Vec<f64>, String> {
    // CF missing_value can mix sentinel precisions independently of the
    // storage dtype. Only these attributes may infer precision from hex width.
    let values = v
        .as_array()
        .map_or_else(|| std::slice::from_ref(v), Vec::as_slice);
    let mut out = Vec::with_capacity(values.len());
    for elem in values {
        let mut precision = dtype;
        if is_float_dtype(dtype)
            && let Some(s) = elem.as_str()
            && let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X"))
        {
            precision = match hex.len() {
                4 => SampleType::Float16,
                8 => SampleType::Float32,
                16 => SampleType::Float64,
                _ => dtype,
            };
        }
        if let Some(val) = decode_fill_value(elem, precision, endianness)? {
            out.push(val);
        }
    }
    Ok(out)
}

pub(super) fn push_unique_f64(out: &mut Vec<f64>, v: f64) {
    let dup = if v.is_nan() {
        out.iter().any(|x| x.is_nan())
    } else {
        out.contains(&v)
    };
    if !dup {
        out.push(v);
    }
}

/// Parse the CF/NetCDF `_Unsigned` attribute (`"true"`/`"false"` case-insensitively, or JSON bool).
pub(super) fn parse_cf_unsigned(attrs: &BTreeMap<String, Value>) -> Result<bool, ZarrError> {
    let Some(v) = attrs.get("_Unsigned") else {
        return Ok(false);
    };
    match v {
        Value::Null => Ok(false),
        Value::Bool(b) => Ok(*b),
        Value::String(s) if s.eq_ignore_ascii_case("true") => Ok(true),
        Value::String(s) if s.eq_ignore_ascii_case("false") => Ok(false),
        other => Err(ZarrError::BadField {
            field: "_Unsigned",
            detail: format!("expected boolean or \"true\"/\"false\", got {other}"),
        }),
    }
}

/// Apply CF `_Unsigned = true` bit-reinterpretation to a parsed Zarr dtype.
///
/// Returns `(effective_dtype, was_reinterpreted_from_signed)`. Already-unsigned integer dtypes
/// are accepted as a no-op; floating-point, complex, boolean, and string dtypes are rejected with
/// [`ZarrError::BadField`] naming `_Unsigned`.
pub(super) fn apply_cf_unsigned(
    dtype: SampleType,
    string_dtype: Option<&StringDtype>,
    cf_unsigned_attr: bool,
) -> Result<(SampleType, bool), ZarrError> {
    if !cf_unsigned_attr {
        return Ok((dtype, false));
    }
    if let Some(sd) = string_dtype {
        return Err(ZarrError::BadField {
            field: "_Unsigned",
            detail: format!(
                "_Unsigned=true is not valid for string dtype {}",
                sd.label()
            ),
        });
    }
    match dtype {
        SampleType::Int8 => Ok((SampleType::Uint8, true)),
        SampleType::Int16 => Ok((SampleType::Uint16, true)),
        SampleType::Int32 => Ok((SampleType::Uint32, true)),
        SampleType::Int64 => Ok((SampleType::Uint64, true)),
        SampleType::Uint8 | SampleType::Uint16 | SampleType::Uint32 | SampleType::Uint64 => {
            Ok((dtype, false))
        }
        other => Err(ZarrError::BadField {
            field: "_Unsigned",
            detail: format!(
                "_Unsigned=true requires an integer dtype, got {}",
                other.numpy_name()
            ),
        }),
    }
}

/// Bit-reinterpret a negative signed-integer sentinel value (`_FillValue`, `missing_value`, or
/// Zarr `fill_value`) as the unsigned integer of the same width.
pub(crate) fn reinterpret_unsigned_f64(v: f64, effective_dtype: SampleType) -> f64 {
    if !v.is_finite() || v.fract() != 0.0 || v >= 0.0 {
        return v;
    }
    match effective_dtype {
        SampleType::Uint8 if v >= f64::from(i8::MIN) => f64::from((v as i8) as u8),
        SampleType::Uint16 if v >= f64::from(i16::MIN) => f64::from((v as i16) as u16),
        SampleType::Uint32 if v >= f64::from(i32::MIN) => f64::from((v as i32) as u32),
        SampleType::Uint64 if v >= (i64::MIN as f64) => ((v as i64) as u64) as f64,
        _ => v,
    }
}
