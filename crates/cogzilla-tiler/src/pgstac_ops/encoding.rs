//! Encoding, colormap, and band-painting helpers for pgSTAC mosaics.

use cogzilla_kernel::colormap::ColormapView;
use cogzilla_kernel::pixel_selection::Selected;
use cogzilla_kernel::{ColorFormula, ColormapName, CustomColormap};
use serde_json::Value;

use crate::error::TilerError;
use crate::plan::RenderStyle;
use crate::style::paint::Paint;

pub use crate::encode::{GEOTIFF_CONTENT_TYPE, as_geotiff, encode_picture};
pub use crate::encode::{grey_png, npy_array, npy_as_geotiff, png_of_16_bits, rgba_to_npy_u8};
pub use crate::style::paint::{formula_levels, rescale_byte};

/// The most intervals a colour map may have: each pixel is tried against them all.
pub const MAX_COLORMAP_INTERVALS: usize = 256;

/// A colour map given in the request as JSON, read the way rio-tiler applies one.
#[derive(Debug)]
pub struct MosaicColormap {
    pub map: CustomColormap,
    pub every_byte: bool,
}

impl MosaicColormap {
    /// `None` for a map with nothing in it, which TiTiler takes as no map at all.
    pub fn parse(json: &str) -> Result<Option<Self>, TilerError> {
        Self::parse_with_options(json, false, false)
    }

    /// Like [`Self::parse`]; `linear` (`colormap_type=linear`) reads an object as a linear
    /// ramp. `has_rescale` does not change the map itself: [`Self::colour`] takes the range.
    pub fn parse_with_options(
        json: &str,
        has_rescale: bool,
        linear: bool,
    ) -> Result<Option<Self>, TilerError> {
        let given: Value = serde_json::from_str(json)
            .map_err(|e| TilerError::BadRequest(format!("invalid colormap JSON: {e}")))?;
        let every_byte = match &given {
            Value::Object(classes) if classes.is_empty() => return Ok(None),
            Value::Array(spans) if spans.is_empty() => return Ok(None),
            Value::Array(spans) if spans.len() > MAX_COLORMAP_INTERVALS => {
                return Err(TilerError::BadRequest(format!(
                    "a colormap takes at most {MAX_COLORMAP_INTERVALS} intervals"
                )));
            }
            Value::Object(classes) if !linear => {
                classes.len() == 256 && (0..256).all(|k| classes.contains_key(&k.to_string()))
            }
            _ => false,
        };
        let _ = has_rescale;
        let kind = if linear {
            cogzilla_kernel::colormap::JsonKind::Linear(cogzilla_kernel::ColormapSpace::Srgb)
        } else {
            cogzilla_kernel::colormap::JsonKind::Discrete
        };
        let map = match CustomColormap::from_json(json, kind) {
            Ok(map) => map,
            Err(e) if e.kind() == cogzilla_kernel::colormap::ColormapErrorKind::Empty => {
                return Ok(None);
            }
            Err(e) => return Err(TilerError::BadRequest(e.to_string())),
        };
        Ok(Some(Self { map, every_byte }))
    }

    /// The colour of a value, with the range `rescale` gave when it gave one.
    pub fn colour(&self, v: f32, scaled: Option<(f32, f32)>) -> [u8; 4] {
        const NOTHING: [u8; 4] = [0; 4];
        match self.map.view() {
            ColormapView::Discrete { dense, sparse } => {
                let key = match scaled {
                    Some((min, max)) => i64::from(rescale_byte(v, min, max)),
                    None if self.every_byte => (v.trunc() as i64).rem_euclid(256),
                    None if v.fract() == 0.0 => v as i64,
                    None => return NOTHING,
                };
                match usize::try_from(key) {
                    Ok(byte) if byte < 256 => dense.rgba_u32()[byte].to_le_bytes(),
                    _ => sparse.get(&key).copied().unwrap_or(NOTHING),
                }
            }
            ColormapView::Intervals(spans) => {
                let x =
                    f64::from(scaled.map_or(v, |(min, max)| f32::from(rescale_byte(v, min, max))));
                spans
                    .iter()
                    .rev()
                    .find(|(low, high, _)| x >= *low && x < *high)
                    .map_or(NOTHING, |span| span.2)
            }
            ColormapView::Linear { .. } => {
                let (min, max) = scaled.unwrap_or((0.0, 255.0));
                let rescale =
                    cogzilla_kernel::colormap::Rescale::new(f64::from(min), f64::from(max));
                self.map.color_at(rescale.to_byte(f64::from(v)))
            }
            _ => NOTHING,
        }
    }
}

/// A colour formula on one band under a colour map, for a picture the renderer draws.
#[derive(Debug)]
pub struct MapAfterFormula {
    pub levels: [u8; 256],
    pub colormap: ColormapName,
}

impl MapAfterFormula {
    /// Takes the colour map out of `bands`, when they are one band under a map that is not grey.
    pub fn take(formula: &ColorFormula, bands: &mut RenderStyle) -> Option<Self> {
        let colormap = match bands {
            RenderStyle::SingleBand { colormap, .. }
            | RenderStyle::Complex { colormap, .. }
            | RenderStyle::ComplexCoherence { colormap, .. }
            | RenderStyle::Spectral { colormap, .. }
            | RenderStyle::ExprVm { colormap, .. } => colormap,
            RenderStyle::Dem {
                algorithm,
                colormap,
                ..
            } if !algorithm.is_colorized_rgba() => colormap,
            RenderStyle::Speckle {
                post,
                bands_1based,
                colormap,
                ..
            } if !matches!(post, Some(cogzilla_kernel::SpectralExpr::SarRgb))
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
        Some(Self {
            levels: formula_levels(formula),
            colormap: taken,
        })
    }

    /// The grey picture as the coloured one.
    pub fn colour(&self, rgba: &mut [u8]) {
        let lut = self.colormap.lut();
        for px in rgba.chunks_exact_mut(4) {
            if px[3] != 0 {
                let level = self.levels[usize::from(px[0])];
                px[..3].copy_from_slice(&lut.rgb()[usize::from(level)]);
            }
        }
    }
}

/// Whether the bands are one band's values shown in grey.
pub fn one_grey_band(bands: &RenderStyle) -> bool {
    matches!(
        bands,
        RenderStyle::SingleBand {
            colormap: ColormapName::Grayscale,
            ..
        } | RenderStyle::Complex {
            colormap: ColormapName::Grayscale,
            ..
        } | RenderStyle::ComplexCoherence {
            colormap: ColormapName::Grayscale,
            ..
        } | RenderStyle::Spectral {
            colormap: ColormapName::Grayscale,
            ..
        } | RenderStyle::ExprVm {
            colormap: ColormapName::Grayscale,
            ..
        } | RenderStyle::Speckle {
            post: Some(cogzilla_kernel::SpectralExpr::Db),
            colormap: ColormapName::Grayscale,
            ..
        }
    ) || matches!(
        bands,
        RenderStyle::Speckle { post: None, bands_1based, colormap: ColormapName::Grayscale, .. } if bands_1based.len() == 1
    ) || matches!(
        bands,
        RenderStyle::Dem { algorithm, colormap: ColormapName::Grayscale, .. } if !algorithm.is_colorized_rgba()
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
                        Some(lv) => custom.colour(
                            f32::from(lv[usize::from(rescale_byte(*v, min, max))]),
                            Some((0.0, 255.0)),
                        ),
                        None => custom.colour(*v, scaled),
                    });
                }
            }
            Ok(out)
        }
        3 => {
            let (r, g, b) = (range(0), range(1), range(2));
            Ok(Paint::Rgb {
                min: [r.0, g.0, b.0],
                max: [r.1, g.1, b.1],
            }
            .rgba(selected, pixels))
        }
        2 => {
            let byte = |v: f32, (min, max): (f32, f32)| {
                if v.is_nan() {
                    0
                } else {
                    rescale_byte(v, min, max)
                }
            };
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

pub use cogzilla_rt::text::python_float;

#[cfg(test)]
mod tests;
