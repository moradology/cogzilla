//! Canonical RGBA, 16-bit PNG, NumPy `.npy`, and GeoTIFF output encoders.

use bytes::{BufMut, Bytes, BytesMut};
use cogzilla_kernel::OutputFormat;
use cogzilla_kernel::jpeg_fast::{encode_jpeg_rgba, encode_jpeg_rgba_colour};
use cogzilla_kernel::png_fast::{
    encode_filtered_png, encode_filtered_png_depth, filter_sub_ga_row, filter_sub_rgb_row,
    filter_sub_rgba_row, filter_sub_u8_row,
};
use cogzilla_kernel::webp_fast::{encode_webp_rgb, encode_webp_rgba};
use cogzilla_raster::SampleType;
use cogzilla_tiff::geotiff::GeoTiffWriteOptions;

use crate::plan::RenderStyle;

/// Canonical HTTP `Content-Type` for a GeoTIFF output.
pub const GEOTIFF_CONTENT_TYPE: &str = "image/tiff; application=geotiff";

#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub use compat::{EncodePictureOptions, as_geotiff, encode_auto_image, encode_picture};
#[cfg(not(feature = "server-compat"))]
#[allow(unused_imports)]
pub(crate) use compat::{EncodePictureOptions, as_geotiff, encode_auto_image, encode_picture};

/// Encode raw `f32` band values into little-endian bytes, optionally wrapped as `.npy`.
pub fn encode_raw_f32_or_npy(
    values: &[f32],
    bands: usize,
    w: u32,
    h: u32,
    is_npy: bool,
    return_mask: bool,
) -> Bytes {
    let mut out = BytesMut::with_capacity(values.len() * 4);
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    let raw = out.freeze();
    if is_npy {
        cogzilla_kernel::wrap_raw_f32_as_npy_with_mask(raw, bands, h, w, return_mask)
    } else {
        raw
    }
}

/// Canonical MIME media type for a raster [`OutputFormat`].
pub const fn raster_content_type(format: OutputFormat) -> &'static str {
    match format {
        OutputFormat::Png => "image/png",
        OutputFormat::Webp { .. } => "image/webp",
        OutputFormat::Jpeg { .. } => "image/jpeg",
        OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::RawRgba => "application/octet-stream",
        OutputFormat::Npy | OutputFormat::NpyF64 => "application/x-binary",
    }
}

/// Colorize a single-band `f32` plane into uncompressed `RGBA8` (`data.len() * 4` bytes) via
/// [`cogzilla_kernel::render_f32_array`], guaranteeing exact parity with PNG/WebP rendering.
pub fn encode_f32_plane_rgba(
    data: &[f32],
    rescale_min: f32,
    rescale_max: f32,
    colormap: cogzilla_kernel::ColormapName,
) -> Result<Vec<u8>, String> {
    if data.is_empty() {
        return Ok(Vec::new());
    }
    let width = u32::try_from(data.len())
        .map_err(|_| format!("f32 plane length {} exceeds u32::MAX", data.len()))?;
    let style = cogzilla_kernel::SingleBandStyle {
        rescale_min,
        rescale_max,
        colormap,
        resample: cogzilla_kernel::ResampleMode::Nearest,
        format: OutputFormat::RawRgba,
    };
    cogzilla_kernel::render_f32_array(data, width, 1, &style)
        .map(|b| b.to_vec())
        .map_err(|e| e.to_string())
}

/// Colorize a single-band `f32` plane into a compact 8-bit indexed/grayscale PNG via
/// [`cogzilla_kernel::render_f32_array`] (4× smaller & faster than 32-bit RGBA PNG).
pub fn encode_f32_plane_png(
    data: &[f32],
    width: u32,
    height: u32,
    rescale_min: f32,
    rescale_max: f32,
    colormap: cogzilla_kernel::ColormapName,
) -> Result<Bytes, String> {
    let style = cogzilla_kernel::SingleBandStyle {
        rescale_min,
        rescale_max,
        colormap,
        resample: cogzilla_kernel::ResampleMode::Nearest,
        format: OutputFormat::Png,
    };
    cogzilla_kernel::render_f32_array(data, width, height, &style).map_err(|e| e.to_string())
}

/// Encode an interleaved `RGBA8` buffer (`w * h * 4` bytes) into PNG, WebP, JPEG, or RawRgba.
///
/// JPEG and WebP encoding require the `full-codecs` feature (or `cogzilla-kernel`'s
/// `jpeg-encode` / `webp-encode` features); under `--no-default-features`, JPEG and WebP
/// requests return empty [`Bytes`].
pub fn encode_rgba_output(w: usize, h: usize, rgba: &[u8], format: OutputFormat, return_mask: bool) -> Bytes {
    encode_rgba_output_as(w, h, rgba, format, return_mask, true)
}

/// [`encode_rgba_output`] for a picture known to be of three bands: written in colour whatever
/// its pixels hold.
///
/// Like [`encode_rgba_output`], JPEG and WebP encoding require the `full-codecs` feature (or
/// `cogzilla-kernel`'s `jpeg-encode` / `webp-encode` features); under `--no-default-features`,
/// JPEG and WebP requests return empty [`Bytes`].
pub fn encode_rgba_output_colour(w: usize, h: usize, rgba: &[u8], format: OutputFormat, return_mask: bool) -> Bytes {
    encode_rgba_output_as(w, h, rgba, format, return_mask, false)
}

/// Empty `tile_size × tile_size` tile for `style`: honours a terrain encoding's `nodata_height`
/// when set, otherwise returns the shared transparent/NaN empty tile.
pub(crate) fn empty_tile_for_style(tile_size: u32, format: OutputFormat, style: &RenderStyle) -> Bytes {
    if let Some(fill) = style.terrain_nodata_fill() {
        cogzilla_kernel::empty_terrain_tile_bytes(tile_size, fill, format)
    } else {
        cogzilla_kernel::empty_tile_bytes(tile_size, format, style.output_bands())
    }
}

/// Give every clear pixel (alpha 0) of an RGBA picture the colour `fill`.
///
/// A mosaic draws each scene of a terrain encoding masked and then gives what no scene covered
/// the `nodata_height` ([`RenderStyle::terrain_nodata_fill`]) with this, so that one scene's
/// fill cannot hide the next scene's data.
pub(crate) fn fill_clear_pixels(rgba: &mut [u8], fill: [u8; 4]) {
    let fill = u32::from_ne_bytes(fill);
    for p in rgba.chunks_exact_mut(4) {
        // No branch on the store, so that it vectorises.
        let word = u32::from_ne_bytes([p[0], p[1], p[2], p[3]]);
        p.copy_from_slice(&(if p[3] == 0 { fill } else { word }).to_ne_bytes());
    }
}

/// [`encode_rgba_output`] for a mosaic's composited picture of `style`: a terrain encoding that
/// asked for a `nodata_height` has it written into the clear pixels first
/// ([`fill_clear_pixels`]).
#[cfg(any(test, all(feature = "mosaic", feature = "native-io", not(target_arch = "wasm32"))))]
pub(crate) fn encode_mosaic_rgba_output(
    style: &RenderStyle,
    w: usize,
    h: usize,
    rgba: &[u8],
    format: OutputFormat,
    return_mask: bool,
) -> Bytes {
    match style.terrain_nodata_fill() {
        Some(fill) => {
            let mut filled = rgba[..w.saturating_mul(h) * 4].to_vec();
            fill_clear_pixels(&mut filled, fill);
            encode_rgba_output(w, h, &filled, format, return_mask)
        }
        None => encode_rgba_output(w, h, rgba, format, return_mask),
    }
}

/// Resolve [`crate::plan::TilerOutputFormat::Auto`] and encode a mosaic RGBA buffer after
/// applying any [`RenderStyle::terrain_nodata_fill`].
///
/// Effective opacity is measured *after* painting (so palette/colormap alpha such as `128` stays
/// PNG) and *after* terrain nodata fill (which only replaces `alpha == 0` pixels, leaving
/// partially transparent pixels at `alpha < 255` as PNG).
#[cfg(any(feature = "mosaic", test))]
pub(crate) fn encode_mosaic_rgba_for_plan(
    style: &RenderStyle,
    w: usize,
    h: usize,
    rgba: &mut [u8],
    format: &crate::plan::TilerOutputFormat,
    return_mask: bool,
    known_opaque: bool,
) -> (Bytes, OutputFormat) {
    let len = w.saturating_mul(h).saturating_mul(4).min(rgba.len());
    let rgba = &mut rgba[..len];
    if !known_opaque
        && let Some(fill) = style.terrain_nodata_fill()
    {
        fill_clear_pixels(rgba, fill);
    }
    let out_fmt = match format {
        crate::plan::TilerOutputFormat::Raster(f) => *f,
        crate::plan::TilerOutputFormat::Auto => {
            let has_transparent = !known_opaque && rgba.chunks_exact(4).any(|p| p[3] < 255);
            if return_mask && has_transparent {
                OutputFormat::Png
            } else {
                OutputFormat::Jpeg { quality: 85 }
            }
        }
        _ => OutputFormat::Png,
    };
    let bytes = encode_rgba_output(w, h, rgba, out_fmt, return_mask);
    (bytes, out_fmt)
}

/// Encode a grayscale PNG (1 channel, or 2 with `alpha`) from an RGBA buffer using the red channel.
pub fn grey_png(rgba: &[u8], width: usize, height: usize, alpha: bool) -> Bytes {
    encode_png_rgba_impl(width, height, rgba, true, alpha)
}

fn encode_png_rgba_impl(w: usize, h: usize, rgba: &[u8], is_gray: bool, alpha: bool) -> Bytes {
    thread_local! {
        static PNG_SCRATCH: std::cell::RefCell<(Vec<u8>, Vec<u8>)> =
            const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
    }
    const MAX_TLS_SCRATCH: usize = 4 * 1024 * 1024;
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

/// 16-bit PNG encoder for planar `uint12`/`uint16` data (encoded from `f32` values).
///
/// Total output channels (`bands + usize::from(alpha)`) must be in `1..=4` (mapping to PNG
/// color types 0, 4, 2, and 6 respectively). Returns empty [`Bytes`] if `bands == 0`,
/// `bands + usize::from(alpha) > 4` (for example `bands == 4 && alpha`), or either dimension
/// is `0`.
pub fn png_of_16_bits(values: &[f32], bands: usize, width: usize, height: usize, alpha: bool) -> Bytes {
    png_of_16_bits_with_alpha(values, bands, width, height, None, alpha)
}

/// 16-bit PNG encoder for 1..=4 band uint12/uint16 planes, optionally preserving a continuous
/// `0.0..=255.0` alpha plane instead of binarizing alpha to `0` / `65535`.
pub fn png_of_16_bits_with_alpha(
    values: &[f32],
    bands: usize,
    width: usize,
    height: usize,
    alpha_plane: Option<&[f32]>,
    alpha: bool,
) -> Bytes {
    let samples = bands.saturating_add(usize::from(alpha));
    let colour_type = match samples {
        1 => 0,
        2 => 4,
        3 => 2,
        4 => 6,
        _ => return Bytes::new(),
    };
    if bands == 0 || width == 0 || height == 0 {
        return Bytes::new();
    }
    let pixels = width * height;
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
                let a = if !there {
                    0u16
                } else if let Some(ap) = alpha_plane {
                    let av = ap.get(i).copied().unwrap_or(0.0);
                    if !av.is_finite() || av <= 0.0 {
                        0u16
                    } else if av >= 255.0 {
                        u16::MAX
                    } else {
                        (f64::from(av) * (f64::from(u16::MAX) / 255.0)).round() as u16
                    }
                } else {
                    u16::MAX
                };
                rows.extend_from_slice(&a.to_be_bytes());
            }
        }
    }
    encode_filtered_png_depth(width as u32, height as u32, colour_type, 16, &rows)
}

/// Encode `bands` planar `f32` planes of `width` × `height` into a typed NumPy `.npy` array.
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

/// Turn a planar NumPy array into a GeoTIFF with `bounds`, `epsg`, and `options`.
pub fn npy_as_geotiff(
    npy: &[u8],
    bounds: [f64; 4],
    epsg: u16,
    mask: bool,
    options: GeoTiffWriteOptions,
) -> Option<Bytes> {
    cogzilla_tiff::geotiff::encode_geotiff_from_npy_with_options(npy, bounds, epsg, mask, options)
}

#[cfg_attr(not(feature = "server-compat"), allow(dead_code, unreachable_pub))]
mod compat {
    use bytes::Bytes;
    use cogzilla_kernel::jpeg_fast::encode_jpeg_gray;
    use cogzilla_kernel::{ColorFormula, OutputFormat};
    use cogzilla_tiff::geotiff::GeoTiffWriteOptions;

    use super::{
        GEOTIFF_CONTENT_TYPE, encode_rgba_output, encode_rgba_output_colour, grey_png,
        npy_as_geotiff,
    };
    use crate::error::TilerError;

    /// Auto-format encoder for extension-less HTTP routes: emits `image/jpeg` when all pixels
    /// are opaque (alpha == 255) and `image/png` when any pixel is transparent/masked.
    pub fn encode_auto_image(
        w: usize,
        h: usize,
        rgba: &[u8],
        jpeg_quality: u8,
        return_mask: bool,
    ) -> (Bytes, &'static str) {
        let pixels = w.saturating_mul(h);
        let all_opaque =
            !return_mask || (pixels > 0 && rgba.chunks_exact(4).take(pixels).all(|p| p[3] == 255));
        if all_opaque {
            (
                encode_rgba_output(w, h, rgba, OutputFormat::Jpeg { quality: jpeg_quality }, false),
                "image/jpeg",
            )
        } else {
            (encode_rgba_output(w, h, rgba, OutputFormat::Png, return_mask), "image/png")
        }
    }

    /// Options for [`encode_picture`].
    #[derive(Debug, Clone, Copy)]
    pub struct EncodePictureOptions<'a> {
        /// Optional color formula applied to the RGBA buffer before encoding.
        pub formula: Option<&'a ColorFormula>,
        /// Explicitly requested output format and media type, or `None` for auto JPEG/PNG.
        pub asked: Option<(OutputFormat, &'static str)>,
        /// JPEG quality when auto-selecting JPEG for opaque frames.
        pub jpeg_quality: u8,
        /// Whether to preserve an alpha channel when requested.
        pub return_mask: bool,
        /// Whether the image is greyscale (enabling single-channel PNG/JPEG shortcuts).
        pub grey: bool,
    }

    /// An RGBA picture as the response's bytes and media type (optional colour formula, auto JPEG/PNG, grey shortcut).
    pub fn encode_picture(
        mut rgba: Vec<u8>,
        width: usize,
        height: usize,
        opts: EncodePictureOptions<'_>,
    ) -> Result<(Bytes, &'static str), TilerError> {
        let EncodePictureOptions { formula, asked, jpeg_quality, return_mask, grey } = opts;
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

    /// [`npy_as_geotiff`] of a route's answer when a GeoTIFF was asked for.
    pub fn as_geotiff(
        made: (Bytes, &'static str),
        tiff: bool,
        bounds: [f64; 4],
        epsg: u16,
        mask: bool,
        options: GeoTiffWriteOptions,
    ) -> (Bytes, &'static str) {
        if tiff
            && made.1 != GEOTIFF_CONTENT_TYPE
            && let Some(body) = npy_as_geotiff(&made.0, bounds, epsg, mask, options)
        {
            return (body, GEOTIFF_CONTENT_TYPE);
        }
        made
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_kernel::DemAlgorithm;

    #[test]
    fn a_mosaic_fills_clear_pixels_only_when_nodata_height_is_asked() {
        let data = [133u8, 20, 7, 255];
        let mut half = data.repeat(16);
        half[4..8].fill(0);
        let style = |nodata_height| RenderStyle::Terrain {
            band_1based: 1,
            algorithm: DemAlgorithm::Terrarium { nodata_height },
            math: None,
        };

        // Unasked: the picture is encoded as it stands, the clear pixel still clear.
        assert_eq!(style(None).terrain_nodata_fill(), None);
        let raw = encode_mosaic_rgba_output(&style(None), 4, 4, &half, OutputFormat::RawRgba, true);
        assert_eq!(raw[..], half[..]);

        // Asked: the clear pixel is that height, as data; data pixels are untouched.
        assert_eq!(style(Some(250.0)).terrain_nodata_fill(), Some([128, 250, 0, 255]));
        let raw = encode_mosaic_rgba_output(&style(Some(250.0)), 4, 4, &half, OutputFormat::RawRgba, true);
        assert_eq!(raw[..8], [133, 20, 7, 255, 128, 250, 0, 255]);
        assert!(raw.chunks_exact(4).skip(2).all(|p| p == data));

        // Not an elevation encoding: nothing to fill.
        let contours = DemAlgorithm::Contours { increment: 10.0, thickness: 1, minz: 0.0, maxz: 100.0 };
        let contours = RenderStyle::Terrain { band_1based: 1, algorithm: contours, math: None };
        assert_eq!(contours.terrain_nodata_fill(), None);

        // Out-of-bounds / empty tiles honour nodata_height across RGBA and raw float formats.
        let oob_rgba = empty_tile_for_style(4, OutputFormat::RawRgba, &style(Some(250.0)));
        assert_eq!(oob_rgba.len(), 4 * 4 * 4);
        assert!(oob_rgba.chunks_exact(4).all(|p| p == [128, 250, 0, 255]));
        let oob_none = empty_tile_for_style(4, OutputFormat::RawRgba, &style(None));
        assert!(oob_none.iter().all(|&b| b == 0));
        let oob_f32 = empty_tile_for_style(2, OutputFormat::RawF32, &style(Some(250.0)));
        let vals: Vec<f32> = oob_f32
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(vals, vec![128.0, 128.0, 128.0, 128.0, 250.0, 250.0, 250.0, 250.0, 0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn npy_as_geotiff_and_as_geotiff_match_canonical_geotiff_writer() {
        let values = [1.0f32, f32::NAN, 3.0, 4.0];
        let npy = npy_array(&values, 2, 2, 1, SampleType::Uint16, true, None);
        let bounds = [8.0, 45.0, 9.0, 46.0];
        let opts = GeoTiffWriteOptions::default();

        let direct = cogzilla_tiff::geotiff::encode_geotiff_from_npy_with_options(
            &npy, bounds, 4326, true, opts,
        )
        .unwrap();
        let via_helper = npy_as_geotiff(&npy, bounds, 4326, true, opts).unwrap();
        assert_eq!(via_helper, direct);

        let (wrapped, ct) = as_geotiff((npy.clone(), "application/x-binary"), true, bounds, 4326, true, opts);
        assert_eq!(ct, GEOTIFF_CONTENT_TYPE);
        assert_eq!(wrapped, direct);

        // When tiff=false or already GeoTIFF or non-NPY payload, input passes through verbatim.
        assert_eq!(
            as_geotiff((npy.clone(), "application/x-binary"), false, bounds, 4326, true, opts),
            (npy, "application/x-binary")
        );
        assert_eq!(
            as_geotiff((wrapped.clone(), GEOTIFF_CONTENT_TYPE), true, bounds, 4326, true, opts),
            (wrapped, GEOTIFF_CONTENT_TYPE)
        );
        let png = grey_png(&[10, 10, 10, 255, 20, 20, 20, 255], 2, 1, false);
        assert_eq!(
            as_geotiff((png.clone(), "image/png"), true, bounds, 4326, true, opts),
            (png, "image/png")
        );
    }

    #[test]
    fn encode_raw_f32_or_npy_preserves_rectangular_height_width_1670() {
        let values = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let npy = encode_raw_f32_or_npy(&values, 1, 3, 2, true, false);
        let (shape, _) = cogzilla_raster::f32_npy_shape(&npy).expect("valid f32 npy");
        assert_eq!(shape, vec![1, 2, 3]);
    }

    #[cfg(feature = "mosaic")]
    #[test]
    fn pgstac_ops_encoding_reexports_produce_exact_same_bytes() {
        let rgba = vec![10u8, 20, 30, 255, 40, 50, 60, 0, 70, 80, 90, 255, 100, 110, 120, 255];
        let opts = EncodePictureOptions {
            formula: None,
            asked: Some((OutputFormat::Png, "image/png")),
            jpeg_quality: 85,
            return_mask: true,
            grey: false,
        };
        assert_eq!(
            crate::pgstac_ops::encoding::encode_picture(rgba.clone(), 2, 2, opts).unwrap(),
            encode_picture(rgba.clone(), 2, 2, opts).unwrap()
        );
        assert_eq!(
            crate::pgstac_ops::encoding::rgba_to_npy_u8(&rgba, 2, 2, false, true),
            rgba_to_npy_u8(&rgba, 2, 2, false, true)
        );
        let vals = [100.0f32, 200.0, 300.0, 400.0];
        let npy_a = crate::pgstac_ops::encoding::npy_array(&vals, 1, 2, 2, SampleType::Float32, true, None);
        let npy_b = npy_array(&vals, 1, 2, 2, SampleType::Float32, true, None);
        assert_eq!(npy_a, npy_b);
        let gt_opts = GeoTiffWriteOptions::default();
        assert_eq!(
            crate::pgstac_ops::encoding::as_geotiff((npy_a.clone(), "application/x-binary"), true, [0.0, 0.0, 1.0, 1.0], 4326, true, gt_opts),
            as_geotiff((npy_b, "application/x-binary"), true, [0.0, 0.0, 1.0, 1.0], 4326, true, gt_opts)
        );
    }

    #[test]
    fn encode_f32_plane_rgba_and_png_match_render_f32_array() {
        let data = [
            f32::NAN,
            f32::NEG_INFINITY,
            -10.0,
            0.0,
            50.0,
            100.0,
            200.0,
            f32::INFINITY,
        ];
        for (min, max) in [(0.0, 100.0), (50.0, 50.0), (100.0, 0.0)] {
            for cmap in [
                cogzilla_kernel::ColormapName::Viridis,
                cogzilla_kernel::ColormapName::Grayscale,
            ] {
                let style_rgba = cogzilla_kernel::SingleBandStyle {
                    rescale_min: min,
                    rescale_max: max,
                    colormap: cmap,
                    resample: cogzilla_kernel::ResampleMode::Nearest,
                    format: OutputFormat::RawRgba,
                };
                let expected_rgba =
                    cogzilla_kernel::render_f32_array(&data, 4, 2, &style_rgba).unwrap();
                let actual_rgba = encode_f32_plane_rgba(&data, min, max, cmap).unwrap();
                assert_eq!(actual_rgba.as_slice(), expected_rgba.as_ref());

                let style_png = cogzilla_kernel::SingleBandStyle {
                    format: OutputFormat::Png,
                    ..style_rgba
                };
                let expected_png =
                    cogzilla_kernel::render_f32_array(&data, 4, 2, &style_png).unwrap();
                let actual_png = encode_f32_plane_png(&data, 4, 2, min, max, cmap).unwrap();
                assert_eq!(actual_png, expected_png);
            }
        }
    }

    #[test]
    fn encode_raw_f32_or_npy_writes_chw_shape_for_rectangular_rasters() {
        let values = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let npy = encode_raw_f32_or_npy(&values, 1, 3, 2, true, false);
        assert_eq!(&npy[..6], b"\x93NUMPY");
        let hdr_len = u16::from_le_bytes([npy[8], npy[9]]) as usize;
        let hdr = std::str::from_utf8(&npy[10..10 + hdr_len]).unwrap();
        assert!(hdr.contains("'shape': (1, 2, 3)"), "unexpected NPY header: {hdr}");
        assert_eq!(npy.len(), 10 + hdr_len + values.len() * 4);

        let npy_masked = encode_raw_f32_or_npy(&values, 1, 3, 2, true, true);
        let hdr_len_m = u16::from_le_bytes([npy_masked[8], npy_masked[9]]) as usize;
        let hdr_m = std::str::from_utf8(&npy_masked[10..10 + hdr_len_m]).unwrap();
        assert!(hdr_m.contains("'shape': (2, 2, 3)"), "unexpected masked NPY header: {hdr_m}");
        assert_eq!(npy_masked.len(), 10 + hdr_len_m + 2 * values.len() * 4);
    }

    #[test]
    fn png_of_16_bits_rejects_more_than_four_total_channels() {
        let four_bands = vec![100.0f32; 4 * 2 * 2];
        assert!(png_of_16_bits(&four_bands, 4, 2, 2, true).is_empty());
        assert!(png_of_16_bits(&four_bands, 5, 2, 2, false).is_empty());
        assert!(png_of_16_bits(&[], 0, 2, 2, false).is_empty());
        assert!(png_of_16_bits(&[], 0, 2, 2, true).is_empty());
        assert!(png_of_16_bits(&four_bands, 1, 0, 2, false).is_empty());
        assert!(png_of_16_bits(&four_bands, 1, 2, 0, false).is_empty());

        let valid_rgba = png_of_16_bits(&four_bands, 4, 2, 2, false);
        assert_eq!(&valid_rgba[..8], b"\x89PNG\r\n\x1a\n");
        // IHDR starts at byte 16: width(4), height(4), bit_depth(1), color_type(1)
        assert_eq!(valid_rgba[24], 16);
        assert_eq!(valid_rgba[25], 6);

        let valid_rgb_alpha = png_of_16_bits(&four_bands[..3 * 4], 3, 2, 2, true);
        assert_eq!(&valid_rgb_alpha[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(valid_rgb_alpha[24], 16);
        assert_eq!(valid_rgb_alpha[25], 6);
    }
}
