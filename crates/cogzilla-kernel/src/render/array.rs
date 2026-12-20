//! Ergonomic rendering of arbitrary in-memory `f32` arrays without georeferencing or
//! tile-grid boilerplate.

use bytes::Bytes;
use cogzilla_codec::{AlignedF32Slab, BandData, BlockStats, CodecError, DecodedBand};
use cogzilla_raster::Size;

use crate::source::BandSource;

use super::single_band::encode_single_band_f32_rows_wh;
use super::{
    OutputFormat, ResampleMode, SingleBandStyle, encode_npy_header, kernel_widens, sample_bilinear,
    sample_cubic, sample_general_unwidened, sample_nearest, widened_plane_separable,
};

/// Numeric encoding for a dense 2D `f32` array produced by [`encode_f32_array`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ArrayEncoding {
    /// Headerless row-major little-endian `f32` bytes (`4` bytes/sample).
    RawF32,
    /// Headerless row-major little-endian `f64` bytes (`8` bytes/sample, widened from `f32`).
    RawF64,
    /// NumPy v1.0 `.npy` array with `<f4` dtype and 2D C-order shape `(height, width)`.
    NpyF32,
    /// NumPy v1.0 `.npy` array with `<f8` dtype and 2D C-order shape `(height, width)` (widened from `f32`).
    NpyF64,
}

fn validate_dims(width: u32, height: u32) -> Result<usize, CodecError> {
    if width == 0 || height == 0 {
        return Err(CodecError::Unsupported(format!(
            "array dimensions must be non-zero (got {width}x{height})"
        )));
    }
    let w = usize::try_from(width)
        .map_err(|_| CodecError::Unsupported(format!("array width {width} overflows usize")))?;
    let h = usize::try_from(height)
        .map_err(|_| CodecError::Unsupported(format!("array height {height} overflows usize")))?;
    w.checked_mul(h).ok_or_else(|| {
        CodecError::Unsupported(format!("array dimensions {width}x{height} overflow"))
    })
}

fn ensure_visual_format(format: OutputFormat, width: u32, height: u32) -> Result<(), CodecError> {
    match format {
        OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64 => {
            Err(CodecError::Unsupported(format!(
                "render_f32_array only supports visual output formats (got {format}); use encode_f32_array for numeric array encodings"
            )))
        }
        OutputFormat::Png => {
            // `pnjet 0.2` rejects encodes where width * height * channels > MAX_DECODED_BYTES
            // (GrayAlpha and indexed+tRNS count as 4 channels), and `png_fast` panics on encode
            // errors; return a typed error instead.
            if u64::from(width) * u64::from(height) * 4 > pnjet::MAX_DECODED_BYTES as u64 {
                return Err(CodecError::Unsupported(format!(
                    "PNG encoder rejects {width}x{height} image (exceeds {} MiB limit)",
                    pnjet::MAX_DECODED_BYTES / (1024 * 1024)
                )));
            }
            Ok(())
        }
        OutputFormat::Webp { .. }
        | OutputFormat::Avif { .. }
        | OutputFormat::Jxl { .. }
        | OutputFormat::Jpeg { .. }
        | OutputFormat::RawRgba => Ok(()),
    }
}

/// Encode a row-major `size.width × size.height` single-band `f32` array into a numeric
/// binary format ([`ArrayEncoding::RawF32`], [`ArrayEncoding::RawF64`],
/// [`ArrayEncoding::NpyF32`], or [`ArrayEncoding::NpyF64`]).
///
/// NumPy `.npy` outputs write a 64-byte-aligned v1.0 header with C-order 2D shape
/// `(size.height, size.width)` and `<f4` or `<f8` dtype descriptors.
///
/// # Errors
///
/// Returns [`CodecError::SizeMismatch`] when `data.len() != (size.width as usize) * (size.height as usize)`,
/// or [`CodecError::Unsupported`] when either dimension is zero or the encoded byte size
/// overflows `usize`.
pub fn encode_f32_array(
    data: &[f32],
    size: Size,
    encoding: ArrayEncoding,
) -> Result<Bytes, CodecError> {
    let expected = validate_dims(size.width, size.height)?;
    if data.len() != expected {
        return Err(CodecError::SizeMismatch {
            expected,
            got: data.len(),
        });
    }

    let sample_bytes = match encoding {
        ArrayEncoding::RawF32 | ArrayEncoding::NpyF32 => 4usize,
        ArrayEncoding::RawF64 | ArrayEncoding::NpyF64 => 8usize,
    };
    let payload_bytes = expected.checked_mul(sample_bytes).ok_or_else(|| {
        CodecError::Unsupported(format!(
            "array byte size overflow for {}x{}",
            size.width, size.height
        ))
    })?;

    match encoding {
        ArrayEncoding::RawF32 => {
            let mut out = Vec::with_capacity(payload_bytes);
            for &v in data {
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(Bytes::from(out))
        }
        ArrayEncoding::RawF64 => {
            let mut out = Vec::with_capacity(payload_bytes);
            for &v in data {
                out.extend_from_slice(&f64::from(v).to_le_bytes());
            }
            Ok(Bytes::from(out))
        }
        ArrayEncoding::NpyF32 => {
            let hdr = encode_npy_header("<f4", &[size.height as usize, size.width as usize]);
            let total = hdr.len().checked_add(payload_bytes).ok_or_else(|| {
                CodecError::Unsupported(format!(
                    "NPY output size overflow for {}x{}",
                    size.width, size.height
                ))
            })?;
            let mut out = Vec::with_capacity(total);
            out.extend_from_slice(&hdr);
            for &v in data {
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(Bytes::from(out))
        }
        ArrayEncoding::NpyF64 => {
            let hdr = encode_npy_header("<f8", &[size.height as usize, size.width as usize]);
            let total = hdr.len().checked_add(payload_bytes).ok_or_else(|| {
                CodecError::Unsupported(format!(
                    "NPY output size overflow for {}x{}",
                    size.width, size.height
                ))
            })?;
            let mut out = Vec::with_capacity(total);
            out.extend_from_slice(&hdr);
            for &v in data {
                out.extend_from_slice(&f64::from(v).to_le_bytes());
            }
            Ok(Bytes::from(out))
        }
    }
}

/// Render a row-major `width × height` single-band `f32` array directly to a styled visual image
/// (`PNG`, `WebP`, `JPEG`, or `RawRgba`) without constructing a [`BandSource`] or
/// [`cogzilla_proj::CoordPlan`].
///
/// `NaN` values are treated as transparent nodata in PNG, WebP, and `RawRgba` outputs.
/// For numeric array encodings (`RawF32`, `RawF64`, `NpyF32`, `NpyF64`), use [`encode_f32_array`].
///
/// # Errors
///
/// Returns [`CodecError::SizeMismatch`] when `data.len() != (width as usize) * (height as usize)`,
/// or [`CodecError::Unsupported`] when `width == 0`, `height == 0`, dimensions overflow,
/// `style.format` is a numeric array format, or the target encoder is disabled or rejects the
/// image dimensions.
pub fn render_f32_array(
    data: &[f32],
    width: u32,
    height: u32,
    style: &SingleBandStyle,
) -> Result<Bytes, CodecError> {
    let expected = validate_dims(width, height)?;
    if data.len() != expected {
        return Err(CodecError::SizeMismatch {
            expected,
            got: data.len(),
        });
    }
    ensure_visual_format(style.format, width, height)?;

    let w = width as usize;
    let h = height as usize;
    let has_nan = data.iter().any(|v| v.is_nan());
    let mut img_buf = Vec::new();
    let mut row_buf = Vec::new();
    let mut row_f32 = vec![0.0f32; w];
    let copy_row = |py: usize, dst: &mut [f32]| {
        dst.copy_from_slice(&data[py * w..(py + 1) * w]);
    };
    let encoded = if has_nan {
        encode_single_band_f32_rows_wh::<false>(
            w,
            h,
            style,
            &mut img_buf,
            &mut row_buf,
            &mut row_f32,
            copy_row,
        )
    } else {
        encode_single_band_f32_rows_wh::<true>(
            w,
            h,
            style,
            &mut img_buf,
            &mut row_buf,
            &mut row_f32,
            copy_row,
        )
    };
    if encoded.is_empty() {
        match style.format {
            OutputFormat::Webp { .. } => {
                return Err(CodecError::Unsupported(format!(
                    "WebP encoder rejected {width}x{height} image"
                )));
            }
            OutputFormat::Jpeg { .. } => {
                return Err(CodecError::Unsupported(format!(
                    "JPEG encoder rejected {width}x{height} image"
                )));
            }
            OutputFormat::Avif { .. } => {
                return Err(CodecError::Unsupported(format!(
                    "AVIF encoder rejected {width}x{height} image"
                )));
            }
            OutputFormat::Jxl { .. } => {
                return Err(CodecError::Unsupported(format!(
                    "JPEG-XL encoder rejected {width}x{height} image"
                )));
            }
            _ => {}
        }
    }
    Ok(encoded)
}

/// Resample a row-major `src_w × src_h` single-band `f32` array to `dst_w × dst_h` using
/// `style.resample` and render it to a visual `style.format`.
///
/// When `src_w == dst_w && src_h == dst_h`, this delegates directly to [`render_f32_array`]
/// with zero resampling overhead.
///
/// # Errors
///
/// Returns [`CodecError::SizeMismatch`] when `data.len() != (src_w as usize) * (src_h as usize)`,
/// or [`CodecError::Unsupported`] when any dimension is zero, dimensions overflow,
/// `style.format` is a numeric array format, or the target encoder is disabled or rejects
/// `dst_w × dst_h`.
pub fn render_f32_array_to_size(
    data: &[f32],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    style: &SingleBandStyle,
) -> Result<Bytes, CodecError> {
    let src_expected = validate_dims(src_w, src_h)?;
    let dst_expected = validate_dims(dst_w, dst_h)?;
    if data.len() != src_expected {
        return Err(CodecError::SizeMismatch {
            expected: src_expected,
            got: data.len(),
        });
    }
    ensure_visual_format(style.format, dst_w, dst_h)?;
    if src_w == dst_w && src_h == dst_h {
        return render_f32_array(data, src_w, src_h, style);
    }

    let mut slab = AlignedF32Slab::new_uninit(src_expected);
    slab.as_mut_slice().copy_from_slice(data);
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    let mut any_valid = false;
    let mut any_nan = false;
    for &v in data {
        if v.is_nan() {
            any_nan = true;
        } else {
            any_valid = true;
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
    }
    let stats = if !any_valid {
        BlockStats::ALL_NODATA
    } else {
        BlockStats {
            all_nodata: false,
            no_nodata: !any_nan,
            min: min_v,
            max: max_v,
        }
    };
    let band = DecodedBand {
        width: src_w,
        height: src_h,
        data: BandData::F32(slab),
        stats,
    };
    let blocks = [Some(&band)];
    let src = BandSource::try_new(src_w, src_h, src_w, src_h, 0, 0, 1, 1, &blocks)
        .map_err(|e| CodecError::Unsupported(e.to_string()))?;

    let scale_x = src_w as f32 / dst_w as f32;
    let scale_y = src_h as f32 / dst_h as f32;
    let dw = dst_w as usize;
    let dh = dst_h as usize;

    let us: Vec<f32> = (0..dw)
        .map(|px| (px as f32 + 0.5) * scale_x - 0.5)
        .collect();
    let vs: Vec<f32> = (0..dh)
        .map(|py| (py as f32 + 0.5) * scale_y - 0.5)
        .collect();

    let resampled = if kernel_widens(style.resample, scale_x, scale_y) {
        widened_plane_separable(&us, &vs, &src, style.resample, scale_x, scale_y)
    } else {
        let mut out = vec![0.0f32; dst_expected];
        match style.resample {
            ResampleMode::Nearest => {
                for (py, &v) in vs.iter().enumerate() {
                    let row = &mut out[py * dw..(py + 1) * dw];
                    for (px, &u) in us.iter().enumerate() {
                        row[px] = sample_nearest::<false>(&src, u, v);
                    }
                }
            }
            ResampleMode::Bilinear => {
                for (py, &v) in vs.iter().enumerate() {
                    let row = &mut out[py * dw..(py + 1) * dw];
                    for (px, &u) in us.iter().enumerate() {
                        row[px] = sample_bilinear::<false>(&src, u, v);
                    }
                }
            }
            ResampleMode::Cubic => {
                for (py, &v) in vs.iter().enumerate() {
                    let row = &mut out[py * dw..(py + 1) * dw];
                    for (px, &u) in us.iter().enumerate() {
                        row[px] = sample_cubic(&src, u, v);
                    }
                }
            }
            other => {
                for (py, &v) in vs.iter().enumerate() {
                    let row = &mut out[py * dw..(py + 1) * dw];
                    for (px, &u) in us.iter().enumerate() {
                        row[px] = sample_general_unwidened(&src, u, v, scale_x, scale_y, other);
                    }
                }
            }
        }
        out
    };

    render_f32_array(&resampled, dst_w, dst_h, style)
}

#[cfg(test)]
mod tests;
