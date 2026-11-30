//! Encoding, colormap, and band-painting helpers for pgSTAC mosaics.

use bytes::Bytes;
use cogzilla_catalog::pixel_selection::Selected;
use cogzilla_kernel::geotiff::GeoTiffWriteOptions;
use cogzilla_kernel::{ColorFormula, ColormapName, CustomColormap, OutputFormat};
use cogzilla_raster::SampleType;
use serde_json::Value;

use crate::cog::BandRequest;
use crate::encode::encode_rgba_output_colour;
use crate::error::TilerError;

/// Canonical GeoTIFF content-type matching TiTiler.
pub const GEOTIFF_CONTENT_TYPE: &str = "image/tiff; application=geotiff";

/// The most intervals a colour map may have: each pixel is tried against them all.
pub const MAX_COLORMAP_INTERVALS: usize = 256;

/// A value as a byte, by rio-tiler's `linear_rescale` step for step in double precision.
#[inline(always)]
pub fn rescale_byte(v: f32, min: f32, max: f32) -> u8 {
    let (v, min, max) = (f64::from(v), f64::from(min), f64::from(max));
    let span = if (max - min).abs() < 1e-12 { 1e-12 } else { max - min };
    let within = if min <= max { v.max(min).min(max) } else { v.min(min).max(max) };
    ((within - min) / span * 255.0) as u8
}

/// What a colour formula makes of each grey level.
pub fn formula_levels(formula: &ColorFormula) -> [u8; 256] {
    let mut levels = [0u8; 256];
    for (level, out) in levels.iter_mut().enumerate() {
        let mut px = [level as u8, level as u8, level as u8, 255];
        formula.apply_buffer_in_place(&mut px, 4);
        *out = px[0];
    }
    levels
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
    let body = planes.saturating_mul(pixels);
    let mut out = Vec::with_capacity(hdr.len().saturating_add(body));
    out.extend_from_slice(&hdr);
    for band in 0..shown {
        out.extend(
            rgba.chunks_exact(4)
                .map(|px| px[band])
                .chain(std::iter::repeat(0u8))
                .take(pixels),
        );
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
    cogzilla_kernel::png_fast::encode_filtered_png_depth(width as u32, height as u32, colour_type, 16, &rows)
}

/// A colour map given in the request as JSON, read the way rio-tiler applies one.
pub struct MosaicColormap {
    pub map: CustomColormap,
    pub every_byte: bool,
}

impl MosaicColormap {
    /// `None` for a map with nothing in it, which TiTiler takes as no map at all.
    pub fn parse(json: &str) -> Result<Option<Self>, String> {
        let given: Value = serde_json::from_str(json).map_err(|e| format!("invalid colormap JSON: {e}"))?;
        let every_byte = match &given {
            Value::Object(classes) if classes.is_empty() => return Ok(None),
            Value::Array(spans) if spans.is_empty() => return Ok(None),
            Value::Array(spans) if spans.len() > MAX_COLORMAP_INTERVALS => {
                return Err(format!("a colormap takes at most {MAX_COLORMAP_INTERVALS} intervals"));
            }
            Value::Object(classes) => classes.len() == 256 && (0..256).all(|k| classes.contains_key(&k.to_string())),
            _ => false,
        };
        let map = CustomColormap::from_json_str(json, false)?;
        Ok(Some(Self { map, every_byte }))
    }

    /// The colour of a value, with the range `rescale` gave when it gave one.
    pub fn colour(&self, v: f32, scaled: Option<(f32, f32)>) -> [u8; 4] {
        const NOTHING: [u8; 4] = [0; 4];
        match &self.map {
            CustomColormap::Discrete { lut, extra, .. } => {
                let key = match scaled {
                    Some((min, max)) => i64::from(rescale_byte(v, min, max)),
                    None if self.every_byte => (v.trunc() as i64).rem_euclid(256),
                    None if v.fract() == 0.0 => v as i64,
                    None => return NOTHING,
                };
                match usize::try_from(key) {
                    Ok(byte) if byte < 256 => lut.rgba_u32[byte].to_le_bytes(),
                    _ => extra.get(&key).copied().unwrap_or(NOTHING),
                }
            }
            CustomColormap::Intervals { intervals: spans, .. } => {
                let x = scaled.map_or(v, |(min, max)| f32::from(rescale_byte(v, min, max)));
                spans.iter().rev().find(|(low, high, _)| x >= *low && x < *high).map_or(NOTHING, |span| span.2)
            }
            CustomColormap::Linear { .. } => NOTHING,
        }
    }
}

/// A colour formula on one band under a colour map, for a picture the renderer draws.
pub struct MapAfterFormula {
    pub levels: [u8; 256],
    pub colormap: ColormapName,
}

impl MapAfterFormula {
    /// Takes the colour map out of `bands`, when they are one band under a map that is not grey.
    pub fn take(formula: &ColorFormula, bands: &mut BandRequest) -> Option<Self> {
        let colormap = match bands {
            BandRequest::Single { colormap, .. }
            | BandRequest::Complex { colormap, .. }
            | BandRequest::ComplexCoherence { colormap, .. }
            | BandRequest::Spectral { colormap, .. }
            | BandRequest::CustomExpr { colormap, .. } => colormap,
            BandRequest::Dem { algorithm, colormap, .. } if !algorithm.is_colorized_rgba() => colormap,
            BandRequest::Speckle { post, bands_1based, colormap, .. }
                if !matches!(post, Some(cogzilla_kernel::SpectralExpr::SarRgb))
                    && (post.is_some() || bands_1based.len() < 3) =>
            {
                colormap
            }
            _ => return None,
        };
        if *colormap == ColormapName::Grayscale {
            return None;
        }
        let taken = std::mem::replace(colormap, ColormapName::Grayscale);
        Some(Self { levels: formula_levels(formula), colormap: taken })
    }

    /// The grey picture as the coloured one.
    pub fn colour(&self, rgba: &mut [u8]) {
        let lut = self.colormap.lut();
        for px in rgba.chunks_exact_mut(4) {
            if px[3] != 0 {
                let level = self.levels[usize::from(px[0])];
                px[..3].copy_from_slice(&lut.rgb[usize::from(level)]);
            }
        }
    }
}

/// Whether the bands are one band's values shown in grey.
pub fn one_grey_band(bands: &BandRequest) -> bool {
    matches!(
        bands,
        BandRequest::Single { colormap: ColormapName::Grayscale, .. }
            | BandRequest::Complex { colormap: ColormapName::Grayscale, .. }
            | BandRequest::ComplexCoherence { colormap: ColormapName::Grayscale, .. }
            | BandRequest::Spectral { colormap: ColormapName::Grayscale, .. }
            | BandRequest::CustomExpr { colormap: ColormapName::Grayscale, .. }
            | BandRequest::Speckle { post: None, colormap: ColormapName::Grayscale, .. }
            | BandRequest::Speckle { post: Some(cogzilla_kernel::SpectralExpr::Db), colormap: ColormapName::Grayscale, .. }
    ) || matches!(
        bands,
        BandRequest::Dem { algorithm, colormap: ColormapName::Grayscale, .. }
            if !algorithm.is_colorized_rgba()
    )
}

/// Colours for the bands a mosaic of planes leaves, as TiTiler encodes them.
pub fn paint_bands(
    selected: &Selected,
    pixels: usize,
    rescale: &[(f32, f32)],
    default: (f32, f32),
    colormap: ColormapName,
    custom: Option<&MosaicColormap>,
    before_map: Option<&ColorFormula>,
) -> Result<Vec<u8>, usize> {
    let range = |band: usize| match rescale {
        [] => default,
        several if several.len() == selected.bands => several[band],
        several => several[0],
    };
    match selected.bands {
        1 => {
            let (min, max) = range(0);
            let levels = before_map.map(formula_levels);
            let Some(custom) = custom else {
                let lut = colormap.lut();
                let mut out = vec![0u8; pixels * 4];
                for (px, v) in out.chunks_exact_mut(4).zip(&selected.values) {
                    if !v.is_nan() {
                        let b = rescale_byte(*v, min, max);
                        let idx = levels.map_or(b, |lv| lv[usize::from(b)]);
                        px[..3].copy_from_slice(&lut.rgb[usize::from(idx)]);
                        px[3] = 255;
                    }
                }
                return Ok(out);
            };
            let scaled = (!rescale.is_empty()).then_some((min, max));
            let mut out = vec![0u8; pixels * 4];
            for (px, v) in out.chunks_exact_mut(4).zip(&selected.values) {
                if !v.is_nan() {
                    px.copy_from_slice(&match &levels {
                        Some(levels) => custom.colour(f32::from(levels[usize::from(rescale_byte(*v, min, max))]), Some((0.0, 255.0))),
                        None => custom.colour(*v, scaled),
                    });
                }
            }
            Ok(out)
        }
        3 => {
            let (r, g, b) = (range(0), range(1), range(2));
            let mut out = vec![0u8; pixels * 4];
            let p0 = &selected.values[..pixels];
            let p1 = &selected.values[pixels..2 * pixels];
            let p2 = &selected.values[2 * pixels..3 * pixels];
            for (i, px) in out.chunks_exact_mut(4).enumerate() {
                let (v0, v1, v2) = (p0[i], p1[i], p2[i]);
                if !(v0.is_nan() && v1.is_nan() && v2.is_nan()) {
                    px[0] = rescale_byte(v0, r.0, r.1);
                    px[1] = rescale_byte(v1, g.0, g.1);
                    px[2] = rescale_byte(v2, b.0, b.1);
                    px[3] = 255;
                }
            }
            Ok(out)
        }
        2 => {
            let byte = |v: f32, (min, max): (f32, f32)| if v.is_nan() { 0 } else { rescale_byte(v, min, max) };
            let mut out = vec![255u8; pixels * 4];
            for (i, px) in out.chunks_exact_mut(4).enumerate() {
                let (a, b) = (selected.values[i], selected.values[pixels + i]);
                px[0] = byte(a, range(0));
                px[1] = byte(b, range(1));
                px[2] = if a.is_nan() && b.is_nan() { 0 } else { 255 };
            }
            Ok(out)
        }
        other => Err(other),
    }
}

/// A number as Python writes it, which is how the reference's headers carry bounds.
pub fn python_float(c: f64) -> String {
    let c = c + 0.0;
    let short = format!("{c:e}");
    let Some((digits, power)) = short.split_once('e') else { return short };
    match power.parse::<i32>() {
        Ok(power) if c.is_finite() && !(-4..16).contains(&power) => {
            format!("{digits}e{}{:02}", if power < 0 { '-' } else { '+' }, power.abs())
        }
        _ => format!("{c:?}"),
    }
}

/// Turn a planar NumPy array into a GeoTIFF with `bounds`, `epsg`, and `options`.
pub fn npy_as_geotiff(
    npy: &[u8],
    bounds: [f64; 4],
    epsg: u16,
    mask: bool,
    options: GeoTiffWriteOptions,
) -> Option<Bytes> {
    cogzilla_kernel::geotiff::encode_geotiff_from_npy_with_options(npy, bounds, epsg, mask, options)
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

/// An RGBA picture as the response's bytes and media type.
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
    let (format, content_type) = match asked {
        Some(asked) => asked,
        None => {
            let opaque = rgba.len() == width * height * 4 && rgba.chunks_exact(4).all(|p| p[3] == 255);
            if opaque {
                (OutputFormat::Jpeg { quality: jpeg_quality }, "image/jpeg")
            } else {
                (OutputFormat::Png, "image/png")
            }
        }
    };
    let alpha = return_mask
        && !(matches!(format, OutputFormat::Png) && rgba.chunks_exact(4).all(|p| p[3] == 255));
    if grey && rgba.len() == width * height * 4 {
        match format {
            OutputFormat::Png => return Ok((grey_png(&rgba, width, height, alpha), content_type)),
            OutputFormat::Jpeg { quality } => {
                let luma: Vec<u8> = rgba.chunks_exact(4).map(|p| if p[3] == 0 { 0 } else { p[0] }).collect();
                return Ok((cogzilla_kernel::jpeg_fast::encode_jpeg_gray(width as u32, height as u32, &luma, quality), content_type));
            }
            _ => {}
        }
    }
    Ok((encode_rgba_output_colour(width, height, &rgba, format, alpha), content_type))
}

/// A grey PNG of an RGBA picture whose red is the grey: one channel, or two with `alpha`.
pub fn grey_png(rgba: &[u8], width: usize, height: usize, alpha: bool) -> Bytes {
    let channels = if alpha { 2 } else { 1 };
    let stride = 1 + width * channels;
    let mut filtered = vec![0u8; height * stride];
    for (row, out) in rgba.chunks_exact(width * 4).zip(filtered.chunks_exact_mut(stride)) {
        out[0] = 1;
        let mut before = [0u8; 2];
        for (p, o) in row.chunks_exact(4).zip(out[1..].chunks_exact_mut(channels)) {
            let now = [if p[3] == 0 && !alpha { 0 } else { p[0] }, p[3]];
            for c in 0..channels {
                o[c] = now[c].wrapping_sub(before[c]);
            }
            before = now;
        }
    }
    cogzilla_kernel::png_fast::encode_filtered_png(width as u32, height as u32, if alpha { 4 } else { 0 }, &filtered)
}
