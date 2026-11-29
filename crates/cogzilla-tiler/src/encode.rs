//! RGBA and raw array output encoders (moved from `cogzilla-server::stats` so `gpu_backend`
//! and `cog` have zero back-edges).

use bytes::{BufMut, Bytes, BytesMut};
use cogzilla_kernel::OutputFormat;
use cogzilla_kernel::jpeg_fast::encode_jpeg_rgba;
use cogzilla_kernel::png_fast::{encode_filtered_png, filter_sub_rgb_row, filter_sub_rgba_row};
use cogzilla_kernel::webp_fast::{encode_webp_rgb, encode_webp_rgba};

/// Canonical HTTP `Content-Type` for a raster [`OutputFormat`].
pub const fn raster_content_type(format: OutputFormat) -> &'static str {
    match format {
        OutputFormat::Png => "image/png",
        OutputFormat::Webp { .. } => "image/webp",
        OutputFormat::Jpeg { .. } => "image/jpeg",
        OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::RawRgba => {
            "application/octet-stream"
        }
        OutputFormat::Npy | OutputFormat::NpyF64 => "application/x-binary",
    }
}

/// TiTiler auto-format encoder for extension-less routes: emits `image/jpeg` when all pixels
/// are opaque (alpha == 255) and `image/png` when any pixel is transparent/masked.
pub fn encode_auto_image(
    w: usize,
    h: usize,
    rgba: &[u8],
    jpeg_quality: u8,
    return_mask: bool,
) -> (Bytes, &'static str) {
    let pixels = w.saturating_mul(h);
    let all_opaque = !return_mask
        || (pixels > 0 && rgba.chunks_exact(4).take(pixels).all(|p| p[3] == 255));
    if all_opaque {
        (
            encode_rgba_output(w, h, rgba, OutputFormat::Jpeg { quality: jpeg_quality }, false),
            "image/jpeg",
        )
    } else {
        (
            encode_rgba_output(w, h, rgba, OutputFormat::Png, return_mask),
            "image/png",
        )
    }
}

/// Encode an interleaved `RGBA8` buffer (`w * h * 4` bytes) into PNG, WebP, JPEG, or RawRgba.
pub fn encode_rgba_output(
    w: usize,
    h: usize,
    rgba: &[u8],
    format: OutputFormat,
    return_mask: bool,
) -> Bytes {
    encode_rgba_output_as(w, h, rgba, format, return_mask, true)
}

/// [`encode_rgba_output`] for a picture known to be of three bands: written in colour whatever
/// its pixels hold.
pub fn encode_rgba_output_colour(
    w: usize,
    h: usize,
    rgba: &[u8],
    format: OutputFormat,
    return_mask: bool,
) -> Bytes {
    encode_rgba_output_as(w, h, rgba, format, return_mask, false)
}

fn encode_rgba_output_as(
    w: usize,
    h: usize,
    rgba: &[u8],
    format: OutputFormat,
    return_mask: bool,
    grey_if_grey: bool,
) -> Bytes {
    thread_local! {
        static PNG_SCRATCH: std::cell::RefCell<(Vec<u8>, Vec<u8>)> =
            const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
    }
    const MAX_TLS_SCRATCH: usize = 4 * 1024 * 1024;
    match format {
        OutputFormat::Png => {
            let pixels = w.saturating_mul(h);
            let is_gray = grey_if_grey
                && rgba
                    .chunks_exact(4)
                    .take(pixels)
                    .all(|p| p[3] == 0 || (p[0] == p[1] && p[1] == p[2]));
            let all_opaque = return_mask
                && rgba.chunks_exact(4).take(pixels).all(|p| p[3] == 255);
            PNG_SCRATCH.with(|cell| {
                let mut guard = cell.borrow_mut();
                let (ref mut filtered, ref mut row_buf) = *guard;
                let out = if is_gray && (!return_mask || all_opaque) {
                    let stride = 1 + w;
                    filtered.resize(h * stride, 0);
                    row_buf.resize(w, 0);
                    for py in 0..h {
                        let src_row = &rgba[py * w * 4..(py + 1) * w * 4];
                        for (src, dst) in src_row.chunks_exact(4).zip(row_buf.iter_mut()) {
                            *dst = if src[3] != 0 { src[0] } else { 0 };
                        }
                        cogzilla_kernel::png_fast::filter_sub_u8_row(
                            row_buf,
                            &mut filtered[py * stride..(py + 1) * stride],
                        );
                    }
                    encode_filtered_png(w as u32, h as u32, 0, filtered)
                } else if is_gray {
                    let stride = 1 + w * 2;
                    filtered.resize(h * stride, 0);
                    row_buf.resize(w * 2, 0);
                    for py in 0..h {
                        let src_row = &rgba[py * w * 4..(py + 1) * w * 4];
                        for (src, dst) in
                            src_row.chunks_exact(4).zip(row_buf.chunks_exact_mut(2))
                        {
                            dst[0] = if src[3] != 0 { src[0] } else { 0 };
                            dst[1] = src[3];
                        }
                        cogzilla_kernel::png_fast::filter_sub_ga_row(
                            row_buf,
                            &mut filtered[py * stride..(py + 1) * stride],
                        );
                    }
                    encode_filtered_png(w as u32, h as u32, 4, filtered)
                } else if !return_mask {
                    let stride = 1 + w * 3;
                    filtered.resize(h * stride, 0);
                    row_buf.resize(w * 3, 0);
                    for py in 0..h {
                        let src_row = &rgba[py * w * 4..(py + 1) * w * 4];
                        for (src, dst) in
                            src_row.chunks_exact(4).zip(row_buf.chunks_exact_mut(3))
                        {
                            if src[3] != 0 {
                                dst[0] = src[0];
                                dst[1] = src[1];
                                dst[2] = src[2];
                            } else {
                                dst[0] = 0;
                                dst[1] = 0;
                                dst[2] = 0;
                            }
                        }
                        filter_sub_rgb_row(
                            row_buf,
                            &mut filtered[py * stride..(py + 1) * stride],
                        );
                    }
                    encode_filtered_png(w as u32, h as u32, 2, filtered)
                } else {
                    let stride = 1 + w * 4;
                    filtered.resize(h * stride, 0);
                    for py in 0..h {
                        filter_sub_rgba_row(
                            &rgba[py * w * 4..(py + 1) * w * 4],
                            &mut filtered[py * stride..(py + 1) * stride],
                        );
                    }
                    encode_filtered_png(w as u32, h as u32, 6, filtered)
                };
                if filtered.capacity() > MAX_TLS_SCRATCH {
                    *filtered = Vec::new();
                }
                if row_buf.capacity() > MAX_TLS_SCRATCH {
                    *row_buf = Vec::new();
                }
                out
            })
        }
        OutputFormat::Webp { quality } => {
            if !return_mask {
                let mut rgb = vec![0u8; w * h * 3];
                for i in 0..(w * h) {
                    if rgba[i * 4 + 3] != 0 {
                        rgb[i * 3] = rgba[i * 4];
                        rgb[i * 3 + 1] = rgba[i * 4 + 1];
                        rgb[i * 3 + 2] = rgba[i * 4 + 2];
                    }
                }
                encode_webp_rgb(w as u32, h as u32, &rgb, quality)
            } else {
                encode_webp_rgba(w as u32, h as u32, rgba, quality)
            }
        }
        OutputFormat::Jpeg { quality } if grey_if_grey => {
            encode_jpeg_rgba(w as u32, h as u32, rgba, quality)
        }
        OutputFormat::Jpeg { quality } => {
            cogzilla_kernel::jpeg_fast::encode_jpeg_rgba_colour(w as u32, h as u32, rgba, quality)
        }
        OutputFormat::RawF32
        | OutputFormat::RawF64
        | OutputFormat::Npy
        | OutputFormat::NpyF64
        | OutputFormat::RawRgba => Bytes::copy_from_slice(rgba),
    }
}

/// Encode planar `f32` band slices into NumPy `.npy` (`(C, H, W)` float32, C-order).
pub fn encode_npy_f32_planes(planes: &[&[f32]], width: usize, height: usize) -> Bytes {
    let c = planes.len();
    let header_dict = format!(
        "{{'descr': '<f4', 'fortran_order': False, 'shape': ({c}, {height}, {width}), }}"
    );
    let preamble = 10usize;
    let total_header = (preamble + header_dict.len() + 1).div_ceil(64) * 64;
    let pad = total_header - preamble - header_dict.len() - 1;
    let payload_bytes = c * width * height * 4;
    let mut out = BytesMut::with_capacity(total_header + payload_bytes);
    out.put_slice(b"\x93NUMPY");
    out.put_u8(1);
    out.put_u8(0);
    out.put_u16_le((total_header - preamble) as u16);
    out.put_slice(header_dict.as_bytes());
    for _ in 0..pad {
        out.put_u8(b' ');
    }
    out.put_u8(b'\n');
    for plane in planes {
        for &v in *plane {
            out.put_f32_le(v);
        }
    }
    out.freeze()
}
