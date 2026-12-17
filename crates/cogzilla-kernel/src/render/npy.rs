//! NumPy v1.0 `.npy` array serialization and retyping.

use bytes::{BufMut, Bytes, BytesMut};
use cogzilla_raster::{NodataFill, SampleType};

/// Encode a 64-byte-aligned NumPy v1.0 `.npy` header for a C-contiguous array of the
/// dtype `descr` (`<f4`, `|u1`, ...) and of `shape`: the magic, the version, the length of
/// what follows, then the dict padded with spaces and ended by a newline so that the data
/// starts on a multiple of 64 bytes. Every `.npy` this crate writes begins with it.
pub fn encode_npy_header(descr: &str, shape: &[usize]) -> Vec<u8> {
    use std::fmt::Write;
    let mut dict = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': (");
    for (i, dim) in shape.iter().enumerate() {
        if i > 0 {
            dict.push_str(", ");
        }
        let _ = write!(dict, "{dim}");
    }
    // A tuple of one is written `(n,)`.
    dict.push_str(if shape.len() == 1 { ",), }" } else { "), }" });
    let unpadded = 10 + dict.len() + 1;
    let pad = (64 - (unpadded % 64)) % 64;
    for _ in 0..pad {
        dict.push(' ');
    }
    dict.push('\n');
    let hlen = dict.len() as u16;
    let mut hdr = Vec::with_capacity(10 + dict.len());
    hdr.extend_from_slice(b"\x93NUMPY\x01\x00");
    hdr.extend_from_slice(&hlen.to_le_bytes());
    hdr.extend_from_slice(dict.as_bytes());
    hdr
}

/// Encode a 64-byte-aligned NumPy v1.0 `.npy` header for a C-contiguous `<f4` array
/// of shape `(bands, height, width)`.
pub fn encode_npy_f32_header(bands: usize, height: u32, width: u32) -> Vec<u8> {
    encode_npy_header("<f4", &[bands, height as usize, width as usize])
}

/// The NumPy dtype string of a sample type: little-endian, and `|` for the single bytes.
#[inline(always)]
pub const fn npy_descr(kind: SampleType) -> &'static str {
    kind.npy_descr()
}

fn write_npy_typed_planes(
    out: &mut Vec<u8>,
    kind: SampleType,
    data: impl Iterator<Item = f64>,
    mask_bits: Option<impl Iterator<Item = bool>>,
) {
    macro_rules! write_planes {
        ($t:ty, $cast:expr) => {{
            let cast = $cast;
            for v in data {
                let x: $t = cast(v);
                out.extend_from_slice(&x.to_le_bytes());
            }
            if let Some(bits) = mask_bits {
                for there in bits {
                    let x: $t = if there { <$t>::MAX } else { <$t>::MIN };
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
        }};
    }
    match kind {
        SampleType::Bool => {
            for v in data {
                out.push(u8::from(v != 0.0 && !v.is_nan()));
            }
            if let Some(bits) = mask_bits {
                for there in bits {
                    out.push(u8::from(there));
                }
            }
        }
        SampleType::Uint1 | SampleType::Uint4 | SampleType::Uint8 => {
            write_planes!(u8, |v: f64| v as u8)
        }
        SampleType::Int8 => write_planes!(i8, |v: f64| v as i8),
        SampleType::Uint12 | SampleType::Uint16 => write_planes!(u16, |v: f64| v as u16),
        SampleType::Int16 => write_planes!(i16, |v: f64| v as i16),
        SampleType::Uint32 => write_planes!(u32, |v: f64| v as u32),
        SampleType::Int32 => write_planes!(i32, |v: f64| v as i32),
        SampleType::Uint64 => write_planes!(u64, |v: f64| v as u64),
        SampleType::Int64 => write_planes!(i64, |v: f64| v as i64),
        SampleType::Float16 => {
            for v in data {
                out.extend_from_slice(&f32_to_f16_bits(v as f32).to_le_bytes());
            }
            if let Some(bits) = mask_bits {
                for there in bits {
                    // Max finite f16 = 65504.0 (0x7BFF), min finite f16 = -65504.0 (0xFBFF).
                    let bits: u16 = if there { 0x7BFF } else { 0xFBFF };
                    out.extend_from_slice(&bits.to_le_bytes());
                }
            }
        }
        SampleType::Float32 => write_planes!(f32, |v: f64| (v as f32).clamp(f32::MIN, f32::MAX)),
        SampleType::Float64 => write_planes!(f64, |v: f64| v.clamp(f64::MIN, f64::MAX)),
        SampleType::CInt16 | SampleType::CFloat32 => {
            for v in data {
                let re = (v as f32).clamp(f32::MIN, f32::MAX);
                out.extend_from_slice(&re.to_le_bytes());
                out.extend_from_slice(&0.0f32.to_le_bytes());
            }
            if let Some(bits) = mask_bits {
                for there in bits {
                    let re = if there { f32::MAX } else { f32::MIN };
                    out.extend_from_slice(&re.to_le_bytes());
                    out.extend_from_slice(&0.0f32.to_le_bytes());
                }
            }
        }
        SampleType::CInt32 | SampleType::CFloat64 => {
            for v in data {
                let re = v.clamp(f64::MIN, f64::MAX);
                out.extend_from_slice(&re.to_le_bytes());
                out.extend_from_slice(&0.0f64.to_le_bytes());
            }
            if let Some(bits) = mask_bits {
                for there in bits {
                    let re = if there { f64::MAX } else { f64::MIN };
                    out.extend_from_slice(&re.to_le_bytes());
                    out.extend_from_slice(&0.0f64.to_le_bytes());
                }
            }
        }
    }
}

/// Convert `f32` to IEEE-754 binary16 bits (preserving `NaN` as canonical quiet NaN `0x7E00`
/// and clamping infinities to `±65504.0`).
fn f32_to_f16_bits(v: f32) -> u16 {
    if v.is_nan() {
        0x7E00
    } else {
        cogzilla_codec::f32_to_f16_bits(v.clamp(-65504.0, 65504.0))
    }
}

/// A `.npy` array of `bands` planes of `height` by `width`, written in the dtype of `kind`
/// from CHW float32 `values` in which NaN marks a value that is not there.
///
/// A value that is not there is written as `absent`, or without one as `NaN` for
/// floating-point/complex types (`kind.storable_range().is_none()`) and zero for integer
/// and boolean types. Integers take
/// the value truncated toward zero and held to the type's range (a NaN `absent` is zero);
/// the float types hold an infinity to their largest finite number. With `mask`, one more
/// plane follows the bands, as rio-tiler's `ImageData.mask` is: the type's largest number
/// (`255` for `u1`, `65535` for `u2`, `f32::MAX` for `f4`, ...) where any band has a value,
/// and its smallest elsewhere (`0` for the unsigned types, `-32768` for `i2`, `f32::MIN`
/// for `f4`, ...). Only the first
/// `bands * height * width` of `values` are written, and a shorter slice makes a shorter
/// body under a header that still names every plane.
///
/// This is not the float32 path of [`wrap_raw_f32_as_npy_with_mask`], which copies its
/// planes as they are, counts an infinity as absent and writes `255.0` in its mask.
pub fn encode_npy_typed(
    values: &[f32],
    bands: usize,
    height: usize,
    width: usize,
    kind: SampleType,
    absent: Option<f32>,
    mask: bool,
) -> Bytes {
    encode_npy_typed_slice(
        values,
        bands,
        height,
        width,
        kind,
        absent.map(f64::from).into(),
        None,
        mask,
        f64::from,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_npy_typed_slice<T: Copy>(
    values: &[T],
    bands: usize,
    height: usize,
    width: usize,
    kind: SampleType,
    absent: NodataFill<'_>,
    alpha_mask: Option<&[f32]>,
    mask: bool,
    to_f64: impl Fn(T) -> f64,
) -> Bytes {
    let pixels = width * height;
    let planes = bands + usize::from(mask);
    let hdr = encode_npy_header(npy_descr(kind), &[planes, height, width]);
    let mut out = Vec::with_capacity(hdr.len() + planes * pixels * kind.bytes_per_sample());
    out.extend_from_slice(&hdr);
    let absent = match absent {
        NodataFill::Uniform(None) if kind.storable_range().is_some() => {
            NodataFill::Uniform(Some(0.0))
        }
        other => other,
    };
    let data = &values[..(bands * pixels).min(values.len())];
    let vals = data.iter().enumerate().map(|(i, &v)| {
        let f = to_f64(v);
        if f.is_nan() {
            absent.missing(i / pixels, None)
        } else {
            f
        }
    });
    if mask && let Some(alpha) = alpha_mask.filter(|a| a.len() == pixels) {
        if supports_continuous_alpha(kind) {
            write_npy_typed_planes(&mut out, kind, vals, None::<std::iter::Empty<bool>>);
            write_continuous_alpha_plane(&mut out, kind, alpha.iter().copied());
            return Bytes::from(out);
        }
        let mask_bits = Some(alpha.iter().map(|&m| is_valid_mask_sample(f64::from(m))));
        write_npy_typed_planes(&mut out, kind, vals, mask_bits);
        return Bytes::from(out);
    }
    let mask_bits = mask.then(|| {
        (0..pixels).map(|i| {
            (0..bands).any(|band| {
                data.get(band * pixels + i)
                    .is_some_and(|&v| !to_f64(v).is_nan())
            })
        })
    });
    write_npy_typed_planes(&mut out, kind, vals, mask_bits);
    Bytes::from(out)
}

pub use cogzilla_raster::{f32_npy_shape, is_valid_mask_sample, retype_value_with_mask};

/// A float32 `.npy` of CHW planes rewritten in the dtype of `kind`, or `None` when `npy` is
/// not such an array or its body is not the size its header names.
///
/// The values are cast as [`encode_npy_typed`] casts them: integers truncated toward zero
/// and held to the type's range (NaN as zero), floats with an infinity held to their largest
/// finite number. With `mask` the last plane is a validity mask (any value but zero where a
/// pixel is there), written as the type's largest number there and its smallest elsewhere,
/// as rio-tiler's `ImageData.mask` is. The values under the mask are kept as they are: what
/// the renderer put there is the raster's own fill.
pub fn retype_f32_npy(npy: &[u8], kind: SampleType, mask: bool) -> Option<Bytes> {
    retype_f32_npy_with(npy, kind, mask, None, |v| v)
}

/// [`retype_f32_npy`], each value (not the mask) passed through `prepare` before it is cast:
/// how an algorithm rounds or wraps it into `kind`. `nodata_fill` is substituted for per-band
/// `NaN`s on pixels whose dataset mask is valid (#636).
pub fn retype_f32_npy_with<'a>(
    npy: &[u8],
    kind: SampleType,
    mask: bool,
    nodata_fill: impl Into<NodataFill<'a>>,
    prepare: impl Fn(f64) -> f64,
) -> Option<Bytes> {
    let nodata_fill = nodata_fill.into();
    let (shape, start) = f32_npy_shape(npy)?;
    let [planes, height, width] = shape[..] else {
        return None;
    };
    let body = &npy[start..];
    let pixels = height.checked_mul(width)?;
    if planes == 0 || body.len() != planes.checked_mul(pixels)?.checked_mul(4)? {
        return None;
    }
    let bands = planes - usize::from(mask);
    let data_bytes = bands * pixels * 4;
    let hdr = encode_npy_header(npy_descr(kind), &[planes, height, width]);
    let mut out = Vec::with_capacity(hdr.len() + planes * pixels * kind.bytes_per_sample());
    out.extend_from_slice(&hdr);
    let mask_slice = mask.then(|| &body[data_bytes..]);
    let data = body[..data_bytes]
        .chunks_exact(4)
        .enumerate()
        .map(|(i, v)| {
            let x = f64::from(f32::from_le_bytes([v[0], v[1], v[2], v[3]]));
            let val = if x.is_nan() {
                let mask_sample = mask_slice
                    .map(|ms| f64::from(f32::from_le_bytes(ms.as_chunks::<4>().0[i % pixels])));
                nodata_fill.missing(i / pixels, mask_sample)
            } else {
                x
            };
            prepare(val)
        });
    if matches!(kind, SampleType::Uint8 | SampleType::Uint16)
        && let Some(ms) = mask_slice
    {
        write_npy_typed_planes(&mut out, kind, data, None::<std::iter::Empty<bool>>);
        write_continuous_alpha_plane(
            &mut out,
            kind,
            ms.chunks_exact(4)
                .map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]])),
        );
        return Some(Bytes::from(out));
    }
    let mask_bits = mask_slice.map(|ms| {
        ms.chunks_exact(4)
            .map(|v| is_valid_mask_sample(f64::from(f32::from_le_bytes([v[0], v[1], v[2], v[3]]))))
    });
    write_npy_typed_planes(&mut out, kind, data, mask_bits);
    Some(Bytes::from(out))
}

/// Zero-allocation in-place specialization of [`retype_f32_npy_with`] when the target dtype is
/// already [`SampleType::Float32`] (#3352).
///
/// - If `npy` is uniquely owned (`Bytes::try_into_mut`), rewrites any `NaN` fills, infinity
///   clamps, `prepare` transforms, and `f32::MIN`/`f32::MAX` mask normalization directly in place
///   without allocating a second multi-hundred-megabyte buffer.
/// - If `npy` is shared (`refcount > 1`) and every sample/mask element is already bit-identical
///   to the post-retype output, returns `Ok(npy)` zero-copy.
/// - Otherwise returns `Err(npy)` so the caller can fall back to [`retype_f32_npy_with`] (or
///   fallback when `npy` is not a valid `<f4` `.npy`).
pub fn retype_f32_npy_in_place_with<'a>(
    npy: Bytes,
    mask: bool,
    nodata_fill: impl Into<NodataFill<'a>>,
    prepare: impl Fn(f64) -> f64,
) -> Result<Bytes, Bytes> {
    let nodata_fill = nodata_fill.into();
    let Some((shape, start)) = f32_npy_shape(&npy) else {
        return Err(npy);
    };
    let [planes, height, width] = shape[..] else {
        return Err(npy);
    };
    let Some(pixels) = height.checked_mul(width) else {
        return Err(npy);
    };
    let Some(expected_body) = planes.checked_mul(pixels).and_then(|n| n.checked_mul(4)) else {
        return Err(npy);
    };
    if planes == 0 || npy.len() - start != expected_body {
        return Err(npy);
    }
    let bands = planes - usize::from(mask);
    let data_bytes = bands * pixels * 4;

    match npy.try_into_mut() {
        Ok(mut buf) => {
            let (data_slice, mask_slice) = buf[start..].split_at_mut(data_bytes);
            for (i, chunk) in data_slice.chunks_exact_mut(4).enumerate() {
                let x = f64::from(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                let val = if x.is_nan() {
                    let mask_sample = mask.then(|| {
                        let moff = (i % pixels) * 4;
                        f64::from(f32::from_le_bytes([
                            mask_slice[moff],
                            mask_slice[moff + 1],
                            mask_slice[moff + 2],
                            mask_slice[moff + 3],
                        ]))
                    });
                    nodata_fill.missing(i / pixels, mask_sample)
                } else {
                    x
                };
                let out_f32 = (prepare(val) as f32).clamp(f32::MIN, f32::MAX);
                chunk.copy_from_slice(&out_f32.to_le_bytes());
            }
            if mask {
                for chunk in mask_slice.chunks_exact_mut(4) {
                    let there = is_valid_mask_sample(f64::from(f32::from_le_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3],
                    ])));
                    let out_f32 = if there { f32::MAX } else { f32::MIN };
                    chunk.copy_from_slice(&out_f32.to_le_bytes());
                }
            }
            Ok(buf.freeze())
        }
        Err(shared) => {
            let body = &shared[start..];
            let (data_slice, mask_slice) = body.split_at(data_bytes);
            let data_identical = data_slice.chunks_exact(4).enumerate().all(|(i, chunk)| {
                let raw = [chunk[0], chunk[1], chunk[2], chunk[3]];
                let orig = f32::from_le_bytes(raw);
                let x = f64::from(orig);
                let val = if x.is_nan() {
                    let mask_sample = mask.then(|| {
                        let moff = (i % pixels) * 4;
                        f64::from(f32::from_le_bytes([
                            mask_slice[moff],
                            mask_slice[moff + 1],
                            mask_slice[moff + 2],
                            mask_slice[moff + 3],
                        ]))
                    });
                    nodata_fill.missing(i / pixels, mask_sample)
                } else {
                    x
                };
                let out_f32 = (prepare(val) as f32).clamp(f32::MIN, f32::MAX);
                out_f32.to_bits() == orig.to_bits()
            });
            let mask_identical = !mask
                || mask_slice.chunks_exact(4).all(|chunk| {
                    let raw = [chunk[0], chunk[1], chunk[2], chunk[3]];
                    let orig = f32::from_le_bytes(raw);
                    let there = is_valid_mask_sample(f64::from(orig));
                    let out_f32 = if there { f32::MAX } else { f32::MIN };
                    out_f32.to_bits() == orig.to_bits()
                });
            if data_identical && mask_identical {
                Ok(shared)
            } else {
                Err(shared)
            }
        }
    }
}

fn supports_continuous_alpha(kind: SampleType) -> bool {
    matches!(
        kind,
        SampleType::Uint8 | SampleType::Uint16 | SampleType::Float32 | SampleType::Float64
    )
}

/// Emit a continuous `0.0..=255.0` alpha plane quantized for `kind` (`Uint8`, `Uint16` scaled
/// bit-exact `0..=65535`, `Float32`, or `Float64`).
fn write_continuous_alpha_plane(
    out: &mut Vec<u8>,
    kind: SampleType,
    alpha: impl Iterator<Item = f32>,
) {
    match kind {
        SampleType::Uint8 => {
            for m in alpha {
                let b = if !m.is_finite() || m <= 0.0 {
                    0u8
                } else if m >= 255.0 {
                    255u8
                } else {
                    m.round() as u8
                };
                out.push(b);
            }
        }
        SampleType::Uint16 => {
            // Preserve continuous 0..=65535 alpha for uint16 RGBA / Gray+Alpha rasters.
            // f32 has 24-bit significand precision, so scaling 0..=65535 -> 0..=255 -> 0..=65535
            // round-trips every u16 value bit-exactly.
            for m in alpha {
                let u = if !m.is_finite() || m <= 0.0 {
                    0u16
                } else if m >= 255.0 {
                    u16::MAX
                } else {
                    (f64::from(m) * (f64::from(u16::MAX) / 255.0)).round() as u16
                };
                out.extend_from_slice(&u.to_le_bytes());
            }
        }
        SampleType::Float32 => {
            for m in alpha {
                out.extend_from_slice(&m.to_le_bytes());
            }
        }
        SampleType::Float64 => {
            for m in alpha {
                out.extend_from_slice(&f64::from(m).to_le_bytes());
            }
        }
        _ => unreachable!(),
    }
}

/// Like [`encode_npy_typed`], taking full-precision CHW `f64` values (preserving exact
/// `uint32`/`int32`/`int64` up to ±2^53 and 17-digit `float64` without `f32` quantization).
pub fn encode_npy_typed_f64(
    values: &[f64],
    bands: usize,
    height: usize,
    width: usize,
    kind: SampleType,
    absent: Option<f64>,
    mask: bool,
) -> Bytes {
    encode_npy_typed_f64_with(values, bands, height, width, kind, absent, mask, |v| v)
}

/// Like [`encode_npy_typed_f64`], applying `prepare` (e.g. GDAL integer rounding) to each
/// non-NaN value before casting into `kind`.
#[allow(clippy::too_many_arguments)]
pub fn encode_npy_typed_f64_with<'a>(
    values: &[f64],
    bands: usize,
    height: usize,
    width: usize,
    kind: SampleType,
    absent: impl Into<NodataFill<'a>>,
    mask: bool,
    prepare: impl Fn(f64) -> f64,
) -> Bytes {
    encode_npy_typed_f64_with_alpha(
        values, bands, height, width, kind, absent, None, mask, prepare,
    )
}

/// Like [`encode_npy_typed_f64_with`], optionally writing a continuous `0.0..=255.0` alpha mask
/// plane when `mask` is `true` and `alpha_mask` is provided.
#[allow(clippy::too_many_arguments)]
pub fn encode_npy_typed_f64_with_alpha<'a>(
    values: &[f64],
    bands: usize,
    height: usize,
    width: usize,
    kind: SampleType,
    absent: impl Into<NodataFill<'a>>,
    alpha_mask: Option<&[f32]>,
    mask: bool,
    prepare: impl Fn(f64) -> f64,
) -> Bytes {
    encode_npy_typed_slice(
        values,
        bands,
        height,
        width,
        kind,
        absent.into(),
        alpha_mask,
        mask,
        |v| {
            if v.is_nan() { v } else { prepare(v) }
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_npy_exact_int<T: Copy>(
    descr: &str,
    values: &[Option<T>],
    bands: usize,
    height: usize,
    width: usize,
    fill: T,
    mask: bool,
    mask_valid: T,
    mask_invalid: T,
    to_le: fn(T) -> [u8; 8],
) -> Bytes {
    let pixels = width * height;
    let planes = bands + usize::from(mask);
    let hdr = encode_npy_header(descr, &[planes, height, width]);
    let mut out = Vec::with_capacity(hdr.len() + planes * pixels * 8);
    out.extend_from_slice(&hdr);
    let data = &values[..(bands * pixels).min(values.len())];
    for &v in data {
        out.extend_from_slice(&to_le(v.unwrap_or(fill)));
    }
    if mask {
        for i in 0..pixels {
            let valid = (0..bands).any(|b| data.get(b * pixels + i).is_some_and(Option::is_some));
            out.extend_from_slice(&to_le(if valid { mask_valid } else { mask_invalid }));
        }
    }
    Bytes::from(out)
}

/// Encode exact CHW `i64` planes (`Option<i64>`, where `None` is filled with `absent.unwrap_or(0)`
/// and mask `i64::MIN`) as a `<i8` `.npy` payload without any `f64` round-trip.
pub fn encode_npy_exact_i64(
    values: &[Option<i64>],
    bands: usize,
    height: usize,
    width: usize,
    absent: Option<i64>,
    mask: bool,
) -> Bytes {
    encode_npy_exact_int(
        "<i8",
        values,
        bands,
        height,
        width,
        absent.unwrap_or(0),
        mask,
        i64::MAX,
        i64::MIN,
        i64::to_le_bytes,
    )
}

/// Encode exact CHW `u64` planes (`Option<u64>`, where `None` is filled with `absent.unwrap_or(0)`
/// and mask `u64::MIN`) as a `<u8` `.npy` payload without any `f64` round-trip.
pub fn encode_npy_exact_u64(
    values: &[Option<u64>],
    bands: usize,
    height: usize,
    width: usize,
    absent: Option<u64>,
    mask: bool,
) -> Bytes {
    encode_npy_exact_int(
        "<u8",
        values,
        bands,
        height,
        width,
        absent.unwrap_or(0),
        mask,
        u64::MAX,
        u64::MIN,
        u64::to_le_bytes,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_npy_exact_int_masked<T: Copy>(
    descr: &str,
    values: &[T],
    valid: &[bool],
    height: usize,
    width: usize,
    absent: T,
    mask: bool,
    valid_mask: T,
    invalid_mask: T,
    to_le: fn(T) -> [u8; 8],
) -> Bytes {
    let pixels = height.saturating_mul(width);
    let planes = 1 + usize::from(mask);
    let hdr = encode_npy_header(descr, &[planes, height, width]);
    let mut out = Vec::with_capacity(
        hdr.len()
            .saturating_add(planes.saturating_mul(pixels).saturating_mul(8)),
    );
    out.extend_from_slice(&hdr);
    for (&v, &ok) in values.iter().zip(valid.iter()).take(pixels) {
        out.extend_from_slice(&to_le(if ok { v } else { absent }));
    }
    if mask {
        for &ok in valid.iter().take(pixels) {
            out.extend_from_slice(&to_le(if ok { valid_mask } else { invalid_mask }));
        }
    }
    Bytes::from(out)
}

/// Encode a single-band `i64` plane with a separate `valid` mask as `<i8` `.npy` without
/// materializing an intermediate `Vec<Option<i64>>` (#3317).
pub fn encode_npy_exact_i64_masked(
    values: &[i64],
    valid: &[bool],
    height: usize,
    width: usize,
    absent: Option<i64>,
    mask: bool,
) -> Bytes {
    encode_npy_exact_int_masked(
        "<i8",
        values,
        valid,
        height,
        width,
        absent.unwrap_or(0),
        mask,
        i64::MAX,
        i64::MIN,
        i64::to_le_bytes,
    )
}

/// Encode a single-band `u64` plane with a separate `valid` mask as `<u8` `.npy` without
/// materializing an intermediate `Vec<Option<u64>>` (#3317).
pub fn encode_npy_exact_u64_masked(
    values: &[u64],
    valid: &[bool],
    height: usize,
    width: usize,
    absent: Option<u64>,
    mask: bool,
) -> Bytes {
    encode_npy_exact_int_masked(
        "<u8",
        values,
        valid,
        height,
        width,
        absent.unwrap_or(0),
        mask,
        u64::MAX,
        u64::MIN,
        u64::to_le_bytes,
    )
}

/// Prepend a NumPy v1.0 `.npy` `<f4` header to raw CHW little-endian float32 bytes.
pub fn wrap_raw_f32_as_npy(raw: Bytes, bands: usize, height: u32, width: u32) -> Bytes {
    wrap_raw_f32_as_npy_with_mask(raw, bands, height, width, false)
}

/// Prepend a NumPy v1.0 `.npy` `<f4` header to raw CHW little-endian float32 bytes,
/// optionally stacking a `(1, H, W)` float32 validity mask band (`255.0` valid / `0.0` nodata)
/// when `return_mask` is `true` (matching TiTiler / `rio-tiler` `.npy` output).
pub fn wrap_raw_f32_as_npy_with_mask(
    raw: Bytes,
    bands: usize,
    height: u32,
    width: u32,
    return_mask: bool,
) -> Bytes {
    wrap_raw_f32_as_npy_with_alpha_mask(raw, bands, height, width, None, return_mask)
}

/// Like [`wrap_raw_f32_as_npy_with_mask`], but when `alpha_mask` is `Some` and `return_mask`
/// is `true`, writes the continuous `0.0..=255.0` resampled alpha values for valid pixels
/// instead of binarizing to `255.0`.
pub fn wrap_raw_f32_as_npy_with_alpha_mask(
    raw: Bytes,
    bands: usize,
    height: u32,
    width: u32,
    alpha_mask: Option<&[f32]>,
    return_mask: bool,
) -> Bytes {
    if !return_mask {
        let hdr = encode_npy_f32_header(bands, height, width);
        let mut out = BytesMut::with_capacity(hdr.len() + raw.len());
        out.put_slice(&hdr);
        out.put_slice(&raw);
        return out.freeze();
    }
    let n_px = (height as usize).saturating_mul(width as usize);
    let plane_bytes = n_px * 4;
    let hdr = encode_npy_f32_header(bands + 1, height, width);
    let mut out = vec![0u8; hdr.len() + raw.len() + plane_bytes];
    let hdr_len = hdr.len();
    out[..hdr_len].copy_from_slice(&hdr);
    out[hdr_len..hdr_len + raw.len()].copy_from_slice(&raw);
    let mask_out = &mut out[hdr_len + raw.len()..];
    let valid_le = 255.0f32.to_le_bytes();
    let zero_le = 0.0f32.to_le_bytes();
    if alpha_mask.is_none() && raw.len() >= bands * plane_bytes {
        for (px, dst_slot) in mask_out.chunks_exact_mut(4).enumerate() {
            let any_valid = any_band_finite_le_f32::<false>(&raw, bands, plane_bytes, px * 4);
            dst_slot.copy_from_slice(if any_valid { &valid_le } else { &zero_le });
        }
    } else {
        for (px, dst_slot) in mask_out.chunks_exact_mut(4).enumerate() {
            let any_valid = any_band_finite_le_f32::<true>(&raw, bands, plane_bytes, px * 4);
            if !any_valid {
                dst_slot.copy_from_slice(&zero_le);
            } else if let Some(alpha) = alpha_mask {
                let a = alpha.get(px).copied().unwrap_or(0.0);
                let clamped = if a.is_finite() && a > 0.0 {
                    a.clamp(0.0, 255.0)
                } else {
                    0.0
                };
                dst_slot.copy_from_slice(&clamped.to_le_bytes());
            } else {
                dst_slot.copy_from_slice(&valid_le);
            }
        }
    }
    Bytes::from(out)
}

#[inline(always)]
fn any_band_finite_le_f32<const CHECKED: bool>(
    raw: &[u8],
    bands: usize,
    plane_bytes: usize,
    px_off: usize,
) -> bool {
    for b in 0..bands {
        let off = b * plane_bytes + px_off;
        if CHECKED && off + 4 > raw.len() {
            continue;
        }
        let bits = u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
        // IEEE-754 f32 is finite iff exponent bits (0x7f80_0000) are not all 1s.
        if (bits & 0x7f80_0000) != 0x7f80_0000 {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests;
