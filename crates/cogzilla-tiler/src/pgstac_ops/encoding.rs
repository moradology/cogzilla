//! Encoding, colormap, and band-painting helpers for pgSTAC mosaics.

use bytes::Bytes;
use cogzilla_catalog::pixel_selection::Selected;
use cogzilla_kernel::geotiff::GeoTiffWriteOptions;
use cogzilla_kernel::{ColorFormula, ColormapName, CustomColormap};
use serde_json::Value;

use crate::cog::BandRequest;
use crate::server_core::paint::Paint;

pub use crate::encode::{encode_picture, grey_png, npy_array, png_of_16_bits, rgba_to_npy_u8};
pub use crate::server_core::paint::{formula_levels, rescale_byte};
pub use crate::server_core::parsing::GEOTIFF_CONTENT_TYPE;

/// The most intervals a colour map may have: each pixel is tried against them all.
pub const MAX_COLORMAP_INTERVALS: usize = 256;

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
        Ok(Some(Self { map: CustomColormap::from_json_str(json, false)?, every_byte }))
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
        BandRequest::Dem { algorithm, colormap: ColormapName::Grayscale, .. } if !algorithm.is_colorized_rgba()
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
                let paint = Paint::Gray { min, max, colormap };
                return Ok(match &levels {
                    Some(lv) => paint.rgba_through(selected, pixels, lv),
                    None => paint.rgba(selected, pixels),
                });
            };
            let scaled = (!rescale.is_empty()).then_some((min, max));
            let mut out = vec![0u8; pixels * 4];
            for (px, v) in out.chunks_exact_mut(4).zip(&selected.values) {
                if !v.is_nan() {
                    px.copy_from_slice(&match &levels {
                        Some(lv) => custom.colour(f32::from(lv[usize::from(rescale_byte(*v, min, max))]), Some((0.0, 255.0))),
                        None => custom.colour(*v, scaled),
                    });
                }
            }
            Ok(out)
        }
        3 => {
            let (r, g, b) = (range(0), range(1), range(2));
            Ok(Paint::Rgb { min: [r.0, g.0, b.0], max: [r.1, g.1, b.1] }.rgba(selected, pixels))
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
