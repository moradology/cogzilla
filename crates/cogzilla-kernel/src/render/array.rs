//! Ergonomic rendering of arbitrary in-memory `f32` arrays without georeferencing or
//! tile-grid boilerplate.

use bytes::Bytes;
use cogzilla_codec::{AlignedF32Slab, BandData, BlockStats, CodecError, DecodedBand};
use cogzilla_raster::Size;

use crate::colormap::{ColormapLut, ColormapName, nodata_index};
use crate::jpeg_fast::{encode_jpeg_rgb, encode_jpeg_rgba};
use crate::png_fast::{
    encode_filtered_png, encode_indexed_png, filter_sub_ga_row, filter_sub_u8_row,
};
use crate::source::BandSource;
use crate::webp_fast::{encode_webp_rgb, encode_webp_rgba};

use super::{
    OutputFormat, ResampleMode, SingleBandStyle, build_plte_nodata, build_plte_opaque,
    encode_npy_header, kernel_widens, rescale_u8, safe_rescale_denom, sample_bilinear,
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
    w.checked_mul(h)
        .ok_or_else(|| CodecError::Unsupported(format!("array dimensions {width}x{height} overflow")))
}

fn ensure_visual_format(format: OutputFormat) -> Result<(), CodecError> {
    match format {
        OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64 => {
            Err(CodecError::Unsupported(format!(
                "render_f32_array only supports visual output formats (got {format}); use encode_f32_array for numeric array encodings"
            )))
        }
        OutputFormat::Png
        | OutputFormat::Webp { .. }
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
    ensure_visual_format(style.format)?;

    let w = width as usize;
    let h = height as usize;
    let range = safe_rescale_denom(style.rescale_min, style.rescale_max);
    let inv_range = 255.0 / range;
    let min_val = style.rescale_min;

    match style.format {
        OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64 => {
            ensure_visual_format(style.format)?;
            unreachable!("numeric formats rejected by ensure_visual_format")
        }
        OutputFormat::Png => {
            let has_nan = data.iter().any(|v| v.is_nan());
            let lut: &ColormapLut = style.colormap.lut();

            if !has_nan {
                let stride = 1 + w;
                let mut filtered = vec![0u8; h * stride];
                let mut row_idx = vec![0u8; w];
                for py in 0..h {
                    let src_row = &data[py * w..(py + 1) * w];
                    for (dst, &val) in row_idx.iter_mut().zip(src_row.iter()) {
                        *dst = rescale_u8(val, inv_range, min_val);
                    }
                    filter_sub_u8_row(&row_idx, &mut filtered[py * stride..(py + 1) * stride]);
                }
                let encoded = if matches!(style.colormap, ColormapName::Grayscale) {
                    encode_filtered_png(width, height, 0, &filtered)
                } else {
                    let plte = build_plte_opaque(lut);
                    encode_indexed_png(width, height, plte, None, &filtered)
                };
                Ok(encoded)
            } else if matches!(style.colormap, ColormapName::Grayscale) {
                let stride = 1 + w * 2;
                let mut filtered = vec![0u8; h * stride];
                let mut row_ga = vec![0u8; w * 2];
                for py in 0..h {
                    let src_row = &data[py * w..(py + 1) * w];
                    for (px, &val) in src_row.iter().enumerate() {
                        let off = px * 2;
                        if val.is_nan() {
                            row_ga[off] = 0;
                            row_ga[off + 1] = 0;
                        } else {
                            row_ga[off] = rescale_u8(val, inv_range, min_val);
                            row_ga[off + 1] = 255;
                        }
                    }
                    filter_sub_ga_row(&row_ga, &mut filtered[py * stride..(py + 1) * stride]);
                }
                Ok(encode_filtered_png(width, height, 4, &filtered))
            } else {
                let (plte, merged) = build_plte_nodata(lut);
                let stride = 1 + w;
                let mut filtered = vec![0u8; h * stride];
                let mut row_idx = vec![0u8; w];
                for py in 0..h {
                    let src_row = &data[py * w..(py + 1) * w];
                    for (dst, &val) in row_idx.iter_mut().zip(src_row.iter()) {
                        *dst = if val.is_nan() {
                            0
                        } else {
                            nodata_index(rescale_u8(val, inv_range, min_val), merged)
                        };
                    }
                    filter_sub_u8_row(&row_idx, &mut filtered[py * stride..(py + 1) * stride]);
                }
                Ok(encode_indexed_png(
                    width,
                    height,
                    plte,
                    Some(&[0u8]),
                    &filtered,
                ))
            }
        }
        OutputFormat::Webp { quality } => {
            let has_nan = data.iter().any(|v| v.is_nan());
            let lut: &ColormapLut = style.colormap.lut();
            let encoded = if !has_nan {
                let mut rgb = vec![0u8; expected * 3];
                for (px, &val) in data.iter().enumerate() {
                    let c = lut.rgb[rescale_u8(val, inv_range, min_val) as usize];
                    let off = px * 3;
                    rgb[off] = c[0];
                    rgb[off + 1] = c[1];
                    rgb[off + 2] = c[2];
                }
                encode_webp_rgb(width, height, &rgb, quality)
            } else {
                let rgba = pack_rgba(data, lut, inv_range, min_val);
                encode_webp_rgba(width, height, &rgba, quality)
            };
            if encoded.is_empty() {
                return Err(CodecError::Unsupported(format!(
                    "WebP encoder rejected {width}x{height} image"
                )));
            }
            Ok(encoded)
        }
        OutputFormat::Jpeg { quality } => {
            let has_nan = data.iter().any(|v| v.is_nan());
            let lut: &ColormapLut = style.colormap.lut();
            let encoded = if !has_nan {
                let mut rgb = vec![0u8; expected * 3];
                for (px, &val) in data.iter().enumerate() {
                    let c = lut.rgb[rescale_u8(val, inv_range, min_val) as usize];
                    let off = px * 3;
                    rgb[off] = c[0];
                    rgb[off + 1] = c[1];
                    rgb[off + 2] = c[2];
                }
                encode_jpeg_rgb(width, height, &rgb, quality)
            } else {
                let rgba = pack_rgba(data, lut, inv_range, min_val);
                encode_jpeg_rgba(width, height, &rgba, quality)
            };
            if encoded.is_empty() {
                return Err(CodecError::Unsupported(format!(
                    "JPEG encoder rejected {width}x{height} image"
                )));
            }
            Ok(encoded)
        }
        OutputFormat::RawRgba => {
            let lut: &ColormapLut = style.colormap.lut();
            Ok(Bytes::from(pack_rgba(data, lut, inv_range, min_val)))
        }
    }
}

fn pack_rgba(data: &[f32], lut: &ColormapLut, inv_range: f32, min_val: f32) -> Vec<u8> {
    let mut rgba = vec![0u8; data.len() * 4];
    for (px, &val) in data.iter().enumerate() {
        let px_u32 = if val.is_nan() {
            0
        } else {
            lut.rgba_u32[rescale_u8(val, inv_range, min_val) as usize]
        };
        let off = px * 4;
        rgba[off..off + 4].copy_from_slice(&px_u32.to_le_bytes());
    }
    rgba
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
    ensure_visual_format(style.format)?;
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
mod tests {
    use super::*;

    #[test]
    fn render_f32_array_non_square_png_jpeg_webp_and_raw() {
        let (w, h) = (300u32, 200u32);
        let mut data = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                data.push((x + y) as f32);
            }
        }

        // PNG (grayscale)
        let style = SingleBandStyle::default().rescale(0.0, 510.0);
        let png = render_f32_array(&data, w, h, &style).unwrap();
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
        let (dec_w, dec_h, _rgba) = cogzilla_codec::decode_png_rgba(&png).unwrap();
        assert_eq!((dec_w, dec_h), (w, h));

        // PNG (colormapped + NaN transparency)
        let mut data_nan = data.clone();
        data_nan[0] = f32::NAN;
        let png_cmap = render_f32_array(
            &data_nan,
            w,
            h,
            &SingleBandStyle::default()
                .rescale(0.0, 510.0)
                .colormap(ColormapName::Viridis),
        )
        .unwrap();
        let (cmap_w, cmap_h, cmap_rgba) = cogzilla_codec::decode_png_rgba(&png_cmap).unwrap();
        assert_eq!((cmap_w, cmap_h), (w, h));
        assert_eq!(cmap_rgba[3], 0, "NaN pixel must be transparent");
        assert_eq!(cmap_rgba[7], 255, "valid pixel must be opaque");

        // JPEG
        #[cfg(any(all(feature = "mozjpeg", not(target_arch = "wasm32")), feature = "jpeg-encode"))]
        {
            let jpeg = render_f32_array(
                &data,
                w,
                h,
                &SingleBandStyle::default()
                    .rescale(0.0, 510.0)
                    .format(OutputFormat::Jpeg { quality: 85 }),
            )
            .unwrap();
            assert!(jpeg.len() > 4);
            assert_eq!(&jpeg[..2], &[0xFF, 0xD8]);
            assert_eq!(&jpeg[jpeg.len() - 2..], &[0xFF, 0xD9]);
        }

        // WebP
        #[cfg(any(all(feature = "c-codecs", not(target_arch = "wasm32")), feature = "webp-encode"))]
        {
            let webp = render_f32_array(
                &data,
                w,
                h,
                &SingleBandStyle::default()
                    .rescale(0.0, 510.0)
                    .format(OutputFormat::Webp { quality: Some(80.0) }),
            )
            .unwrap();
            assert!(webp.len() > 12);
            assert_eq!(&webp[..4], b"RIFF");
            assert_eq!(&webp[8..12], b"WEBP");
        }

        // RawRgba (visual styled RGBA8)
        let rgba = render_f32_array(
            &data,
            w,
            h,
            &SingleBandStyle::default()
                .rescale(0.0, 510.0)
                .format(OutputFormat::RawRgba),
        )
        .unwrap();
        assert_eq!(rgba.len(), (w * h * 4) as usize);

        // Numeric formats are rejected by render_f32_array and handled by encode_f32_array.
        for numeric_fmt in [
            OutputFormat::RawF32,
            OutputFormat::RawF64,
            OutputFormat::Npy,
            OutputFormat::NpyF64,
        ] {
            assert!(matches!(
                render_f32_array(&data, w, h, &SingleBandStyle::default().format(numeric_fmt)),
                Err(CodecError::Unsupported(_))
            ));
        }

        let size = Size::new(w, h);
        let raw32 = encode_f32_array(&data, size, ArrayEncoding::RawF32).unwrap();
        assert_eq!(raw32.len(), (w * h * 4) as usize);
        let raw64 = encode_f32_array(&data, size, ArrayEncoding::RawF64).unwrap();
        assert_eq!(raw64.len(), (w * h * 8) as usize);
    }

    #[test]
    fn render_f32_array_rejects_mismatched_and_zero_dims() {
        let style = SingleBandStyle::default();
        assert!(matches!(
            render_f32_array(&[0.0; 10], 4, 3, &style),
            Err(CodecError::SizeMismatch {
                expected: 12,
                got: 10
            })
        ));
        assert!(render_f32_array(&[], 0, 10, &style).is_err());
        assert!(render_f32_array(&[], 10, 0, &style).is_err());
    }

    #[test]
    fn render_f32_array_to_size_upsample_and_downsample() {
        let src_w = 40u32;
        let src_h = 20u32;
        let data: Vec<f32> = (0..(src_w * src_h)).map(|i| (i % src_w) as f32).collect();
        let style = SingleBandStyle::default()
            .rescale(0.0, 40.0)
            .colormap(ColormapName::Turbo)
            .resample(ResampleMode::Bilinear);

        // Upsample to non-square 120x60
        let up = render_f32_array_to_size(&data, src_w, src_h, 120, 60, &style).unwrap();
        let (up_w, up_h, _) = cogzilla_codec::decode_png_rgba(&up).unwrap();
        assert_eq!((up_w, up_h), (120, 60));

        // Downsample to non-square 15x10 (triggers widened separable kernel)
        let down = render_f32_array_to_size(&data, src_w, src_h, 15, 10, &style).unwrap();
        let (down_w, down_h, _) = cogzilla_codec::decode_png_rgba(&down).unwrap();
        assert_eq!((down_w, down_h), (15, 10));

        // Same-size fast path
        let same = render_f32_array_to_size(&data, src_w, src_h, src_w, src_h, &style).unwrap();
        let direct = render_f32_array(&data, src_w, src_h, &style).unwrap();
        assert_eq!(same, direct);
    }
}
