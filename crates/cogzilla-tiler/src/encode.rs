//! Canonical RGBA, 16-bit PNG, and NumPy array output encoders shared across
//! `cog`, `gpu_backend`, `output`, `plan`, and `pgstac_ops`.

use bytes::{BufMut, Bytes, BytesMut};
use cogzilla_kernel::jpeg_fast::{encode_jpeg_gray, encode_jpeg_rgba, encode_jpeg_rgba_colour};
use cogzilla_kernel::png_fast::{
    encode_filtered_png, encode_filtered_png_depth, filter_sub_ga_row, filter_sub_rgb_row,
    filter_sub_rgba_row, filter_sub_u8_row,
};
use cogzilla_kernel::webp_fast::{encode_webp_rgb, encode_webp_rgba};
use cogzilla_kernel::{ColorFormula, DemAlgorithm, OutputFormat};
use cogzilla_raster::SampleType;

use crate::error::TilerError;
use crate::plan::RenderStyle;

/// Canonical HTTP `Content-Type` for a GeoTIFF output.
pub const GEOTIFF_CONTENT_TYPE: &str = "image/tiff; application=geotiff";

/// Canonical HTTP `Content-Type` for a raster [`OutputFormat`].
pub const fn raster_content_type(format: OutputFormat) -> &'static str {
    match format {
        OutputFormat::Png => "image/png",
        OutputFormat::Webp { .. } => "image/webp",
        OutputFormat::Jpeg { .. } => "image/jpeg",
        OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::RawRgba => "application/octet-stream",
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
    let all_opaque = !return_mask || (pixels > 0 && rgba.chunks_exact(4).take(pixels).all(|p| p[3] == 255));
    if all_opaque {
        (encode_rgba_output(w, h, rgba, OutputFormat::Jpeg { quality: jpeg_quality }, false), "image/jpeg")
    } else {
        (encode_rgba_output(w, h, rgba, OutputFormat::Png, return_mask), "image/png")
    }
}

/// Encode an interleaved `RGBA8` buffer (`w * h * 4` bytes) into PNG, WebP, JPEG, or RawRgba.
pub fn encode_rgba_output(w: usize, h: usize, rgba: &[u8], format: OutputFormat, return_mask: bool) -> Bytes {
    encode_rgba_output_as(w, h, rgba, format, return_mask, true)
}

/// [`encode_rgba_output`] for a picture known to be of three bands: written in colour whatever
/// its pixels hold.
pub fn encode_rgba_output_colour(w: usize, h: usize, rgba: &[u8], format: OutputFormat, return_mask: bool) -> Bytes {
    encode_rgba_output_as(w, h, rgba, format, return_mask, false)
}

/// [`encode_rgba_output`] for the picture of `style`: a terrain encoding
/// ([`RenderStyle::terrain_encoding`]) goes through [`encode_terrain_rgba_output`].
pub fn encode_styled_rgba_output(
    style: &RenderStyle,
    w: usize,
    h: usize,
    rgba: &[u8],
    format: OutputFormat,
    return_mask: bool,
) -> Bytes {
    match style.terrain_encoding() {
        Some(algorithm) => encode_terrain_rgba_output(algorithm, w, h, rgba, format, return_mask),
        None => encode_rgba_output(w, h, rgba, format, return_mask),
    }
}

/// Give every clear pixel (alpha 0) of a `Terrarium` or `TerrainRgb` picture
/// [`cogzilla_kernel::terrain_missing_rgba`], so that one no sample or scene reached reads as
/// that height and not as the encoding's floor.
pub fn fill_terrain_missing(algorithm: DemAlgorithm, rgba: &mut [u8]) {
    let missing = u32::from_ne_bytes(cogzilla_kernel::terrain_missing_rgba(algorithm));
    for p in rgba.chunks_exact_mut(4) {
        // No branch on the store, so that it vectorises.
        let word = u32::from_ne_bytes([p[0], p[1], p[2], p[3]]);
        p.copy_from_slice(&(if p[3] == 0 { missing } else { word }).to_ne_bytes());
    }
}

/// Encode a `Terrarium` or `TerrainRgb` picture, whose colour is an elevation at every pixel.
///
/// A clear pixel (alpha 0) is written as [`cogzilla_kernel::terrain_missing_rgba`], so that one
/// no sample or scene reached reads as that height and not as the encoding's floor. Colour is
/// otherwise written as given, masked or not, and never folded to grey, since a reader may
/// decode it whatever the alpha says.
pub fn encode_terrain_rgba_output(
    algorithm: DemAlgorithm,
    w: usize,
    h: usize,
    rgba: &[u8],
    format: OutputFormat,
    return_mask: bool,
) -> Bytes {
    let pixels = w.saturating_mul(h);
    let rgba = &rgba[..pixels * 4];
    let missing = cogzilla_kernel::terrain_missing_rgba(algorithm);
    if format == OutputFormat::Png {
        return encode_terrain_png(w, h, rgba, missing, return_mask);
    }
    let mut filled = rgba.to_vec();
    fill_terrain_missing(algorithm, &mut filled);
    match format {
        OutputFormat::Webp { quality } if !return_mask => {
            let rgb: Vec<u8> = filled.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
            encode_webp_rgb(w as u32, h as u32, &rgb, quality)
        }
        _ => encode_rgba_output_as(w, h, &filled, format, return_mask, false),
    }
}

/// The PNG of [`encode_terrain_rgba_output`]: RGBA with `alpha`, RGB without. The clear pixels
/// are given `missing` a row at a time on the way to the filter, which costs less than looking
/// for them first or rewriting the picture.
fn encode_terrain_png(w: usize, h: usize, rgba: &[u8], missing: [u8; 4], alpha: bool) -> Bytes {
    let missing_word = u32::from_ne_bytes(missing);
    PNG_SCRATCH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let (ref mut filtered, ref mut row_buf) = *guard;
        let out = if alpha {
            let stride = 1 + w * 4;
            filtered.resize(h * stride, 0);
            row_buf.resize(w * 4, 0);
            for (src, out) in rgba.chunks_exact(w * 4).zip(filtered.chunks_exact_mut(stride)) {
                substitute_clear(src, row_buf, missing_word);
                filter_sub_rgba_row(row_buf, out);
            }
            encode_filtered_png(w as u32, h as u32, 6, filtered)
        } else {
            let stride = 1 + w * 3;
            filtered.resize(h * stride, 0);
            row_buf.resize(w * 3, 0);
            for (src, out) in rgba.chunks_exact(w * 4).zip(filtered.chunks_exact_mut(stride)) {
                for (s, d) in src.chunks_exact(4).zip(row_buf.chunks_exact_mut(3)) {
                    d.copy_from_slice(if s[3] == 0 { &missing[..3] } else { &s[..3] });
                }
                filter_sub_rgb_row(row_buf, out);
            }
            encode_filtered_png(w as u32, h as u32, 2, filtered)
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

/// `src` into `dst` with every clear pixel replaced by `missing`. A function of its own, with
/// no branch on the store, so that it vectorises.
fn substitute_clear(src: &[u8], dst: &mut [u8], missing: u32) {
    for (s, d) in src.chunks_exact(4).zip(dst.chunks_exact_mut(4)) {
        let word = u32::from_ne_bytes([s[0], s[1], s[2], s[3]]);
        d.copy_from_slice(&(if s[3] == 0 { missing } else { word }).to_ne_bytes());
    }
}

thread_local! {
    /// The filtered rows and one row of scratch for the PNG encoders here.
    static PNG_SCRATCH: std::cell::RefCell<(Vec<u8>, Vec<u8>)> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}
const MAX_TLS_SCRATCH: usize = 4 * 1024 * 1024;

/// A grey PNG of an RGBA picture whose red is the grey: one channel, or two with `alpha`.
pub fn grey_png(rgba: &[u8], width: usize, height: usize, alpha: bool) -> Bytes {
    encode_png_rgba_impl(width, height, rgba, true, alpha)
}

fn encode_png_rgba_impl(w: usize, h: usize, rgba: &[u8], is_gray: bool, alpha: bool) -> Bytes {
    PNG_SCRATCH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let (ref mut filtered, ref mut row_buf) = *guard;
        let out = if is_gray && !alpha {
            let stride = 1 + w;
            filtered.resize(h * stride, 0);
            row_buf.resize(w, 0);
            for py in 0..h {
                let src_row = &rgba[py * w * 4..(py + 1) * w * 4];
                for (src, dst) in src_row.chunks_exact(4).zip(row_buf.iter_mut()) {
                    *dst = if src[3] != 0 { src[0] } else { 0 };
                }
                filter_sub_u8_row(row_buf, &mut filtered[py * stride..(py + 1) * stride]);
            }
            encode_filtered_png(w as u32, h as u32, 0, filtered)
        } else if is_gray {
            let stride = 1 + w * 2;
            filtered.resize(h * stride, 0);
            row_buf.resize(w * 2, 0);
            for py in 0..h {
                let src_row = &rgba[py * w * 4..(py + 1) * w * 4];
                for (src, dst) in src_row.chunks_exact(4).zip(row_buf.chunks_exact_mut(2)) {
                    dst[0] = if src[3] != 0 { src[0] } else { 0 };
                    dst[1] = src[3];
                }
                filter_sub_ga_row(row_buf, &mut filtered[py * stride..(py + 1) * stride]);
            }
            encode_filtered_png(w as u32, h as u32, 4, filtered)
        } else if !alpha {
            let stride = 1 + w * 3;
            filtered.resize(h * stride, 0);
            row_buf.resize(w * 3, 0);
            for py in 0..h {
                let src_row = &rgba[py * w * 4..(py + 1) * w * 4];
                for (src, dst) in src_row.chunks_exact(4).zip(row_buf.chunks_exact_mut(3)) {
                    if src[3] != 0 {
                        dst.copy_from_slice(&src[..3]);
                    } else {
                        dst.fill(0);
                    }
                }
                filter_sub_rgb_row(row_buf, &mut filtered[py * stride..(py + 1) * stride]);
            }
            encode_filtered_png(w as u32, h as u32, 2, filtered)
        } else {
            let stride = 1 + w * 4;
            filtered.resize(h * stride, 0);
            for py in 0..h {
                filter_sub_rgba_row(&rgba[py * w * 4..(py + 1) * w * 4], &mut filtered[py * stride..(py + 1) * stride]);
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

fn encode_rgba_output_as(
    w: usize,
    h: usize,
    rgba: &[u8],
    format: OutputFormat,
    return_mask: bool,
    grey_if_grey: bool,
) -> Bytes {
    match format {
        OutputFormat::Png => {
            let pixels = w.saturating_mul(h);
            let is_gray = grey_if_grey
                && rgba.chunks_exact(4).take(pixels).all(|p| p[3] == 0 || (p[0] == p[1] && p[1] == p[2]));
            let all_opaque = return_mask && rgba.chunks_exact(4).take(pixels).all(|p| p[3] == 255);
            let alpha = return_mask && !(is_gray && all_opaque);
            encode_png_rgba_impl(w, h, rgba, is_gray, alpha)
        }
        OutputFormat::Webp { quality } => {
            if !return_mask {
                let mut rgb = vec![0u8; w * h * 3];
                for (src, dst) in rgba.chunks_exact(4).take(w * h).zip(rgb.chunks_exact_mut(3)) {
                    if src[3] != 0 {
                        dst.copy_from_slice(&src[..3]);
                    }
                }
                encode_webp_rgb(w as u32, h as u32, &rgb, quality)
            } else {
                encode_webp_rgba(w as u32, h as u32, rgba, quality)
            }
        }
        OutputFormat::Jpeg { quality } if grey_if_grey => encode_jpeg_rgba(w as u32, h as u32, rgba, quality),
        OutputFormat::Jpeg { quality } => encode_jpeg_rgba_colour(w as u32, h as u32, rgba, quality),
        OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64 | OutputFormat::RawRgba => {
            Bytes::copy_from_slice(rgba)
        }
    }
}

/// An RGBA picture as the response's bytes and media type (optional colour formula, auto JPEG/PNG, grey shortcut).
#[allow(clippy::too_many_arguments)]
pub fn encode_picture(
    mut rgba: Vec<u8>,
    width: usize,
    height: usize,
    formula: Option<&ColorFormula>,
    asked: Option<(OutputFormat, &'static str)>,
    jpeg_quality: u8,
    return_mask: bool,
    grey: bool,
) -> Result<(Bytes, &'static str), TilerError> {
    if let Some(formula) = formula {
        formula.apply_buffer_in_place(&mut rgba, 4);
        if grey {
            rgba.chunks_exact_mut(4).for_each(|p| (p[1], p[2]) = (p[0], p[0]));
        }
    }
    let all_opaque = rgba.len() == width * height * 4 && rgba.chunks_exact(4).all(|p| p[3] == 255);
    let (format, content_type) = asked.unwrap_or(if all_opaque {
        (OutputFormat::Jpeg { quality: jpeg_quality }, "image/jpeg")
    } else {
        (OutputFormat::Png, "image/png")
    });
    let alpha = return_mask && !(matches!(format, OutputFormat::Png) && all_opaque);
    if grey && rgba.len() == width * height * 4 {
        match format {
            OutputFormat::Png => return Ok((grey_png(&rgba, width, height, alpha), content_type)),
            OutputFormat::Jpeg { quality } => {
                let luma: Vec<u8> = rgba.chunks_exact(4).map(|p| if p[3] == 0 { 0 } else { p[0] }).collect();
                return Ok((encode_jpeg_gray(width as u32, height as u32, &luma, quality), content_type));
            }
            _ => {}
        }
    }
    Ok((encode_rgba_output_colour(width, height, &rgba, format, alpha), content_type))
}

/// 16-bit PNG encoder for 1..=4 band uint12/uint16 planes.
pub fn png_of_16_bits(values: &[f32], bands: usize, width: usize, height: usize, alpha: bool) -> Bytes {
    let pixels = width * height;
    let samples = bands + usize::from(alpha);
    let mut rows = Vec::with_capacity(height * (1 + width * samples * 2));
    for row in 0..height {
        rows.push(0);
        for i in row * width..(row + 1) * width {
            let mut there = false;
            for band in 0..bands {
                let v = values.get(band * pixels + i).copied().unwrap_or(f32::NAN);
                there |= !v.is_nan();
                let sample = if v.is_nan() { 0u16 } else { v.round().clamp(0.0, 65535.0) as u16 };
                rows.extend_from_slice(&sample.to_be_bytes());
            }
            if alpha {
                rows.extend_from_slice(&(if there { u16::MAX } else { 0 }).to_be_bytes());
            }
        }
    }
    let colour_type = match samples {
        1 => 0,
        2 => 4,
        3 => 2,
        _ => 6,
    };
    encode_filtered_png_depth(width as u32, height as u32, colour_type, 16, &rows)
}

/// A NumPy array of `bands` planes of `width` by `height`, as TiTiler writes one.
pub fn npy_array(
    values: &[f32],
    bands: usize,
    width: usize,
    height: usize,
    kind: SampleType,
    mask: bool,
    absent: Option<f32>,
) -> Bytes {
    cogzilla_kernel::encode_npy_typed(values, bands, height, width, kind, absent, mask)
}

/// Encode an RGBA buffer as a NumPy `|u1` array of shape `(C, H, W)` (or `(C + 1, H, W)` with mask).
pub fn rgba_to_npy_u8(rgba: &[u8], width: usize, height: usize, grey: bool, return_mask: bool) -> Bytes {
    let pixels = width.saturating_mul(height);
    let shown = if grey { 1 } else { 3 };
    let planes = shown + usize::from(return_mask);
    let hdr = cogzilla_kernel::encode_npy_header("|u1", &[planes, height, width]);
    let mut out = Vec::with_capacity(hdr.len().saturating_add(planes.saturating_mul(pixels)));
    out.extend_from_slice(&hdr);
    for band in 0..shown {
        out.extend(rgba.chunks_exact(4).map(|px| px[band]).chain(std::iter::repeat(0u8)).take(pixels));
    }
    if return_mask {
        out.extend(
            rgba.chunks_exact(4)
                .map(|px| if px[3] == 0 { 0 } else { 255 })
                .chain(std::iter::repeat(0u8))
                .take(pixels),
        );
    }
    Bytes::from(out)
}

/// Encode planar `f32` band slices into NumPy `.npy` (`(C, H, W)` float32, C-order).
pub fn encode_npy_f32_planes(planes: &[&[f32]], width: usize, height: usize) -> Bytes {
    let hdr = cogzilla_kernel::encode_npy_header("<f4", &[planes.len(), height, width]);
    let mut out = BytesMut::with_capacity(hdr.len() + planes.len() * width * height * 4);
    out.put_slice(&hdr);
    for plane in planes {
        for &v in *plane {
            out.put_f32_le(v);
        }
    }
    out.freeze()
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_codec::png::decode_png_rgba;

    #[test]
    fn terrain_pictures_keep_their_colour_under_the_mask() {
        let terrarium = DemAlgorithm::Terrarium { nodata_height: None };
        let data = [133u8, 133, 133, 255]; // 1413.52 m, and grey: r == g == b.
        let px = |rgba: &[u8], i: usize| -> [u8; 4] { rgba[i * 4..i * 4 + 4].try_into().unwrap() };

        // A canvas no scene reached: every pixel reads as 0 m, masked.
        let png = encode_terrain_rgba_output(terrarium, 4, 4, &[0u8; 64], OutputFormat::Png, true);
        let (_, _, rgba) = decode_png_rgba(&png).unwrap();
        assert!(rgba.chunks_exact(4).all(|p| p == [128, 0, 0, 0]), "{rgba:?}");
        // The ordinary encoder folds the same canvas to grey and blanks it.
        let (_, _, plain) = decode_png_rgba(&encode_rgba_output(4, 4, &[0u8; 64], OutputFormat::Png, true)).unwrap();
        assert!(plain.chunks_exact(4).all(|p| p == [0, 0, 0, 0]));

        // Grey data beside a clear pixel is not folded to grey, which would blank the clear one.
        let mut half = data.repeat(16);
        half[4..8].fill(0);
        let (_, _, rgba) = decode_png_rgba(&encode_terrain_rgba_output(terrarium, 4, 4, &half, OutputFormat::Png, true)).unwrap();
        assert_eq!((px(&rgba, 0), px(&rgba, 1)), (data, [128, 0, 0, 0]));

        // With no mask in the picture the colour is all there is.
        let (_, _, rgba) = decode_png_rgba(&encode_terrain_rgba_output(terrarium, 4, 4, &half, OutputFormat::Png, false)).unwrap();
        assert_eq!((px(&rgba, 0), px(&rgba, 1)), (data, [128, 0, 0, 255]));

        // A `nodata_height` is data.
        let asked = DemAlgorithm::Terrarium { nodata_height: Some(250.0) };
        let (_, _, rgba) = decode_png_rgba(&encode_terrain_rgba_output(asked, 4, 4, &half, OutputFormat::Png, true)).unwrap();
        assert_eq!(px(&rgba, 1), [128, 250, 0, 255]);

        // Other codecs are handed the filled picture.
        let raw = encode_terrain_rgba_output(terrarium, 4, 4, &half, OutputFormat::RawRgba, true);
        assert_eq!(raw[..8], [133, 133, 133, 255, 128, 0, 0, 0]);
        let mut whole = half.clone();
        fill_terrain_missing(terrarium, &mut whole);
        assert_eq!(raw[..], whole[..]);

        // Only an elevation encoding takes this path.
        let style = RenderStyle::Terrain { band_1based: 1, algorithm: terrarium, math: None };
        assert_eq!(
            encode_styled_rgba_output(&style, 4, 4, &half, OutputFormat::Png, true),
            encode_terrain_rgba_output(terrarium, 4, 4, &half, OutputFormat::Png, true)
        );
        let contours = DemAlgorithm::Contours { increment: 10.0, thickness: 1, minz: 0.0, maxz: 100.0 };
        let style = RenderStyle::Terrain { band_1based: 1, algorithm: contours, math: None };
        assert_eq!(
            encode_styled_rgba_output(&style, 4, 4, &half, OutputFormat::Png, true),
            encode_rgba_output(4, 4, &half, OutputFormat::Png, true)
        );
    }
}
