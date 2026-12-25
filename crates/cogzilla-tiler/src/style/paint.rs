//! Colours for the values a pixel selection leaves, as rio-tiler makes them.
//!
//! A mosaic made by a pixel selection method is an array of values, not a picture. What
//! turns it into one is the [`RenderStyle`]'s rescaling, its colour formula and its colour map,
//! in that order (`ImageData.post_process`, then `ImageData.render`):
//!
//! - a value becomes a byte by `rio_tiler.utils.linear_rescale`, in double precision;
//! - a colour formula works on those bytes;
//! - one band is then looked up in the colour map, or is the grey itself without one;
//! - a pixel is transparent where no band of it has a finite value, and a band without one
//!   among bands that have is 0 (`rescale_image` and `ImageData._mask`).

use cogzilla_kernel::{ColorFormula, Colormap2dName, ColormapName, LuptonParams};
pub use cogzilla_kernel::{formula_levels, rescale_byte};

use crate::plan::RenderStyle;
use cogzilla_kernel::pixel_selection::Selected;

/// How the values a pixel selection leaves become colours: a [`RenderStyle`]'s rescaling
/// and colour map, applied as the renderer applies them to a single scene.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Paint {
    /// Single-band rescale with a named colormap (or raw grayscale).
    Gray {
        min: f32,
        max: f32,
        colormap: ColormapName,
    },
    /// Three-band per-channel linear rescale to opaque RGB.
    Rgb { min: [f32; 3], max: [f32; 3] },
    /// Three-band Lupton asinh RGB stretch.
    Lupton(LuptonParams),
    /// Two-band `(x, y)` lookup in a 2D colormap, each axis rescaled on its own; a pixel is
    /// transparent where either band has no value.
    Bivariate {
        min: [f32; 2],
        max: [f32; 2],
        colormap: Colormap2dName,
    },
}

impl Paint {
    /// `None` for a [`RenderStyle`] whose pixels are not values put through a rescale (such as a terrain encoding).
    pub fn of(bands: &RenderStyle) -> Option<Self> {
        Some(match bands {
            RenderStyle::SingleBand {
                rescale, colormap, ..
            }
            | RenderStyle::Complex {
                rescale, colormap, ..
            }
            | RenderStyle::ComplexCoherence {
                rescale, colormap, ..
            }
            | RenderStyle::Spectral {
                rescale, colormap, ..
            }
            | RenderStyle::ExprVm {
                rescale, colormap, ..
            } => Self::Gray {
                min: rescale.0,
                max: rescale.1,
                colormap: *colormap,
            },
            RenderStyle::Dem {
                algorithm,
                rescale,
                colormap,
                ..
            } => {
                if algorithm.is_colorized_rgba() {
                    return None;
                }
                Self::Gray {
                    min: rescale.0,
                    max: rescale.1,
                    colormap: *colormap,
                }
            }
            RenderStyle::Rgb {
                rescale_min,
                rescale_max,
                ..
            }
            | RenderStyle::SarRgb {
                rescale_min,
                rescale_max,
                ..
            }
            | RenderStyle::Pansharpen {
                rescale_min,
                rescale_max,
                ..
            } => Self::Rgb {
                min: *rescale_min,
                max: *rescale_max,
            },
            RenderStyle::LuptonRgb { params, .. } => Self::Lupton(*params),
            RenderStyle::Speckle {
                post,
                bands_1based,
                rescale_min,
                rescale_max,
                colormap,
                ..
            } => {
                if matches!(post, Some(cogzilla_kernel::SpectralExpr::SarRgb))
                    || (post.is_none() && bands_1based.len() >= 3)
                {
                    Self::Rgb {
                        min: *rescale_min,
                        max: *rescale_max,
                    }
                } else {
                    Self::Gray {
                        min: rescale_min[0],
                        max: rescale_max[0],
                        colormap: *colormap,
                    }
                }
            }
            RenderStyle::Terrain { .. }
            | RenderStyle::ExprRgb { .. }
            | RenderStyle::ExprMulti { .. }
            | RenderStyle::MultiBand { .. }
            | RenderStyle::Vector { .. } => return None,
        })
    }

    /// [`Paint::of`] `bands`, then its [`Paint::rgba`] of `selected`; `None` when `bands` has no paint.
    pub fn rgba_for(bands: &RenderStyle, selected: &Selected, pixels: usize) -> Option<Vec<u8>> {
        Self::of(bands).map(|paint| paint.rgba(selected, pixels))
    }

    /// RGBA for `pixels` pixels. A pixel is transparent when no band of it has a value.
    ///
    /// `pixels` is the number of samples **per band** in `selected`: `selected.values` is
    /// band-major and `selected.values.len()` must equal `selected.bands * pixels` (for
    /// 3-band RGB/Lupton paints, shorter slices will panic and mismatched lengths will
    /// misalign the red, green, and blue planes).
    pub fn rgba(&self, selected: &Selected, pixels: usize) -> Vec<u8> {
        self.paint(selected, pixels, |byte| byte)
    }

    /// As [`Paint::rgba`], with a colour formula's `levels` (see [`formula_levels`]) between
    /// the rescale and the colour map: the formula works on the band's byte and the map is
    /// looked up with what it leaves, which is rio-tiler's order. This is for one band;
    /// a formula for red, green and blue is applied to the finished picture.
    ///
    /// As with [`Paint::rgba`], `pixels` is the number of samples **per band** and
    /// `selected.values.len()` must equal `selected.bands * pixels`.
    pub fn rgba_through(&self, selected: &Selected, pixels: usize, levels: &[u8; 256]) -> Vec<u8> {
        self.paint(selected, pixels, |byte| levels[usize::from(byte)])
    }

    /// Every pixel is written once and none is decided by a branch: a pixel without a
    /// value is worked out like any other and then left as nothing. That is what keeps
    /// the double precision arithmetic as quick as the renderer's single.
    fn paint(&self, selected: &Selected, pixels: usize, after: impl Fn(u8) -> u8) -> Vec<u8> {
        const NOTHING: [u8; 4] = [0; 4];
        const OPAQUE: u32 = u32::from_le_bytes([0, 0, 0, 255]);
        let painted: Vec<[u8; 4]> = match (self, selected.bands) {
            (Self::Bivariate { min, max, colormap }, 2) => {
                let (x, y) = selected.values.split_at(pixels);
                let mut out = vec![0u8; pixels * 4];
                cogzilla_kernel::colorize_bivariate_rgba(
                    x,
                    y,
                    (min[0], max[0]),
                    (min[1], max[1]),
                    colormap.lut(),
                    &mut out,
                );
                return out;
            }
            (Self::Rgb { min, max }, 3) => {
                let (red, rest) = selected.values.split_at(pixels);
                let (green, blue) = rest.split_at(pixels);
                red.iter()
                    .zip(green)
                    .zip(blue)
                    .map(|((r, g), b)| {
                        // A band without a value among bands that have one is 0.
                        let level = |k: usize, v: f32| {
                            if v.is_finite() {
                                rescale_byte(v, min[k], max[k])
                            } else {
                                0
                            }
                        };
                        let px = [level(0, *r), level(1, *g), level(2, *b), 255];
                        if !r.is_finite() && !g.is_finite() && !b.is_finite() {
                            NOTHING
                        } else {
                            px
                        }
                    })
                    .collect()
            }
            (Self::Lupton(params), 3) => {
                let (red, rest) = selected.values.split_at(pixels);
                let (green, blue) = rest.split_at(pixels);
                let mut out = vec![0u8; pixels * 4];
                crate::encode::paint_lupton_planes_rgba(&mut out, [red, green, blue], params, None);
                return out;
            }
            _ => {
                // One band: the request's colour map, or grey for the count of an RGB request.
                let (min, max, colormap) = match self {
                    Self::Gray { min, max, colormap } => (*min, *max, *colormap),
                    Self::Bivariate { min, max, .. } => (min[0], max[0], ColormapName::Grayscale),
                    Self::Rgb { min, max } => (min[0], max[0], ColormapName::Grayscale),
                    Self::Lupton(_) => (0.0, 255.0, ColormapName::Grayscale),
                };
                let values = selected.values.iter().take(pixels);
                if colormap == ColormapName::Grayscale {
                    // Without a colour map the byte is the grey, as in TiTiler: written as it
                    // is, with no table to look it up in.
                    values
                        .map(|v| {
                            let level = after(rescale_byte(*v, min, max));
                            if !v.is_finite() {
                                NOTHING
                            } else {
                                [level, level, level, 255]
                            }
                        })
                        .collect()
                } else {
                    // The table's colours, opaque whatever the table says: what is absent is
                    // for the values to say.
                    let lut = colormap.lut();
                    values
                        .map(|v| {
                            let colour = lut.rgba_u32()
                                [usize::from(after(rescale_byte(*v, min, max)))]
                                | OPAQUE;
                            if !v.is_finite() {
                                NOTHING
                            } else {
                                colour.to_le_bytes()
                            }
                        })
                        .collect()
                }
            }
        };
        let mut out = painted.into_flattened();
        // Fewer values than pixels is not a picture of them; the rest is nothing.
        out.resize(pixels * 4, 0);
        out
    }
}

/// Paint a rendered 2-band `.npy` with its validity mask plane (`return_mask=true`, so
/// `[x, y, mask]` band-major `f32`) through `paint`, as `pixels` RGBA8 pixels.
pub fn paint_masked_npy(
    npy: &[u8],
    pixels: usize,
    paint: &Paint,
) -> Result<Vec<u8>, crate::TilerError> {
    let values = masked_npy_planes(npy, pixels)?;
    Ok(paint.rgba(&Selected { bands: 2, values }, pixels))
}

/// The two `pixels`-long channels of a 2-band masked `.npy`, `NaN` where the mask is unset.
pub fn masked_npy_planes(npy: &[u8], pixels: usize) -> Result<Vec<f32>, crate::TilerError> {
    let bad =
        || crate::TilerError::NotImplemented("2-band render did not produce a masked .npy".into());
    let data_at = match npy.get(6) {
        Some(1) => {
            10 + usize::from(u16::from_le_bytes(
                npy.get(8..10)
                    .ok_or_else(bad)?
                    .try_into()
                    .map_err(|_| bad())?,
            ))
        }
        Some(_) => {
            12 + u32::from_le_bytes(
                npy.get(8..12)
                    .ok_or_else(bad)?
                    .try_into()
                    .map_err(|_| bad())?,
            ) as usize
        }
        None => return Err(bad()),
    };
    // Exactly `(3, pixels)` f32s: two channels plus the mask, so a size mismatch cannot shift planes.
    if npy.len() != data_at + pixels * 12 {
        return Err(bad());
    }
    let floats: Vec<f32> = npy[data_at..]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let (values, mask) = floats.split_at(pixels * 2);
    Ok(values
        .iter()
        .enumerate()
        .map(|(i, &v)| if mask[i % pixels] == 0.0 { f32::NAN } else { v })
        .collect())
}

/// Encode a 1-band composited elevation [`Selected`] into 3-band `[R, G, B]` terrain planes
/// (`terrarium` / `terrainrgb`), preserving `algorithm`'s configured `nodata_height` (#3294).
#[cfg(all(feature = "mosaic", feature = "native-io", not(target_arch = "wasm32")))]
pub(crate) fn encode_selected_terrain_f32(
    selected: Selected,
    pixels: usize,
    algorithm: cogzilla_kernel::DemAlgorithm,
) -> Selected {
    let mut out = vec![f32::NAN; 3 * pixels];
    let n = pixels.min(selected.values.len());
    let (r_plane, rest) = out.split_at_mut(pixels);
    let (g_plane, b_plane) = rest.split_at_mut(pixels);
    crate::encode::eval_terrain_planes_f32(
        &selected.values[..n],
        algorithm,
        None,
        &mut r_plane[..n],
        &mut g_plane[..n],
        &mut b_plane[..n],
    );
    Selected {
        bands: 3,
        values: out,
    }
}

/// Write `style`'s terrain `nodata_height` into the pixels of composited `[R, G, B]` planes
/// that no scene filled (NaN in every plane), which makes them valid, in the NPY mask's `alpha`
/// too. Scenes of a mosaic are drawn without it ([`RenderStyle::drop_terrain_nodata_height`]).
#[cfg(all(feature = "mosaic", feature = "native-io", not(target_arch = "wasm32")))]
pub(crate) fn fill_missing_terrain_planes(
    planes: &mut [f32],
    mut alpha: Option<&mut [f32]>,
    style: &RenderStyle,
) {
    let Some([r, g, b, _]) = style.terrain_nodata_fill() else {
        return;
    };
    let n = planes.len() / 3;
    let (red, rest) = planes.split_at_mut(n);
    let (green, blue) = rest.split_at_mut(n);
    for (i, ((pr, pg), pb)) in red.iter_mut().zip(green).zip(blue).enumerate() {
        if pr.is_nan() && pg.is_nan() && pb.is_nan() {
            (*pr, *pg, *pb) = (f32::from(r), f32::from(g), f32::from(b));
            if let Some(a) = alpha.as_deref_mut().and_then(|a| a.get_mut(i)) {
                *a = 255.0;
            }
        }
    }
}

/// Paint a composited [`Selected`] raster into an RGBA byte buffer using `bands`, optional
/// per-band numeric rescales, colormap, custom LUT, and color formula.
pub fn paint_selected(
    mut selected: Selected,
    pixels: usize,
    bands: &RenderStyle,
    rescales: &[(f32, f32)],
    colormap: ColormapName,
    custom: Option<&cogzilla_kernel::CustomColormapLookup>,
    formula: Option<&ColorFormula>,
) -> Vec<u8> {
    if let RenderStyle::Terrain { algorithm, .. } = *bands
        && selected.bands == 1
    {
        let mut rgba = vec![0u8; pixels * 4];
        let n = pixels.min(selected.values.len());
        crate::encode::paint_terrain_plane_rgba(
            &mut rgba[..n * 4],
            &selected.values[..n],
            None,
            algorithm,
            formula,
        );
        if n < pixels
            && let Some(fill) = bands.terrain_nodata_fill()
        {
            crate::encode::fill_clear_pixels(&mut rgba[n * 4..], fill);
        }
        return rgba;
    }
    let three = selected.bands >= 3;
    let paint = match (Paint::of(bands), bands) {
        (Some(p @ (Paint::Rgb { .. } | Paint::Lupton(_))), _) if three => p,
        (Some(p @ Paint::Gray { .. }), _) if !three => p,
        (
            _,
            RenderStyle::ExprRgb {
                rescale_min,
                rescale_max,
                ..
            },
        ) if three => Paint::Rgb {
            min: *rescale_min,
            max: *rescale_max,
        },
        (_, RenderStyle::MultiBand { .. }) if three && !rescales.is_empty() => {
            let r0 = rescales[0];
            let r1 = rescales.get(1).copied().unwrap_or(r0);
            let r2 = rescales.get(2).copied().unwrap_or(r0);
            Paint::Rgb {
                min: [r0.0, r1.0, r2.0],
                max: [r0.1, r1.1, r2.1],
            }
        }
        (_, RenderStyle::MultiBand { .. }) if !three && !rescales.is_empty() => {
            let (min, max) = rescales[0];
            Paint::Gray { min, max, colormap }
        }
        _ if three => Paint::Rgb {
            min: [0.0; 3],
            max: [255.0; 3],
        },
        _ => Paint::Gray {
            min: 0.0,
            max: 255.0,
            colormap,
        },
    };
    if three {
        selected.bands = 3;
        let mut rgba = paint.rgba(&selected, pixels);
        if let Some(f) = formula {
            f.apply_rgba(
                rgba.as_chunks_mut::<4>().0,
                cogzilla_kernel::color_formula::Transparent::Skip,
            );
        }
        return rgba;
    }
    if let (Some(custom), Paint::Gray { min, max, .. }) = (custom, paint) {
        let mut rgba = cogzilla_kernel::colorize_f32_plane_rgba(
            &selected.values[..pixels.min(selected.values.len())],
            (min, max),
            colormap,
            Some(custom),
            formula,
        );
        rgba.resize(pixels * 4, 0);
        return rgba;
    }
    match formula {
        Some(f) => paint.rgba_through(&selected, pixels, &formula_levels(f)),
        None => paint.rgba(&selected, pixels),
    }
}

#[cfg(test)]
mod tests;
