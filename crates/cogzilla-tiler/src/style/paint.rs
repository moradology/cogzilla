//! Colours for the values a pixel selection leaves, as rio-tiler makes them.
//!
//! A mosaic made by a pixel selection method is an array of values, not a picture. What
//! turns it into one is the [`RenderStyle`]'s rescaling, its colour formula and its colour map,
//! in that order (`ImageData.post_process`, then `ImageData.render`):
//!
//! - a value becomes a byte by `rio_tiler.utils.linear_rescale`, in double precision;
//! - a colour formula works on those bytes;
//! - one band is then looked up in the colour map, or is the grey itself without one;
//! - a pixel is transparent where no band of it has a value, and a band without one
//!   among bands that have is 0 (`rescale_image` and `ImageData._mask`).

use cogzilla_kernel::{ColorFormula, ColormapName, LuptonParams};

use cogzilla_kernel::pixel_selection::Selected;
use crate::plan::RenderStyle;

/// A value as a byte, by rio-tiler's `linear_rescale` step for step and in its double
/// precision: clip to the range, take the share of it, scale to 255, drop the fraction.
/// Done in another order or in single precision, a value on a boundary lands a level off.
///
/// The cast is numpy's and the clamp besides: it drops the fraction, and takes what is
/// under 0 (or not a number) as 0 and what is over 255 as 255.
///
/// An inverted range (`min > max`, e.g. `min = 255.0, max = 0.0`) is the one place this
/// leaves rio-tiler, which has no such stretch: numpy's `clip` with its bounds crossed
/// answers the upper one, so every pixel comes out 255. Here it is the ramp inverted, as
/// the renderer draws it for a single scene.
#[inline(always)]
pub fn rescale_byte(v: f32, min: f32, max: f32) -> u8 {
    let (v, min, max) = (f64::from(v), f64::from(min), f64::from(max));
    let span = if (max - min).abs() < 1e-12 { 1e-12 } else { max - min };
    // Either way, what is not a number lands on `min` and so on 0.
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

/// How the values a pixel selection leaves become colours: a [`RenderStyle`]'s rescaling
/// and colour map, applied as the renderer applies them to a single scene.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Paint {
    /// Single-band rescale with a named colormap (or raw grayscale).
    Gray { min: f32, max: f32, colormap: ColormapName },
    /// Three-band per-channel linear rescale to opaque RGB.
    Rgb { min: [f32; 3], max: [f32; 3] },
    /// Three-band Lupton asinh RGB stretch.
    Lupton(LuptonParams),
}

impl Paint {
    /// `None` for a [`RenderStyle`] whose pixels are not values put through a rescale (such as a terrain encoding).
    pub fn of(bands: &RenderStyle) -> Option<Self> {
        Some(match bands {
            RenderStyle::SingleBand { rescale, colormap, .. }
            | RenderStyle::Complex { rescale, colormap, .. }
            | RenderStyle::ComplexCoherence { rescale, colormap, .. }
            | RenderStyle::Spectral { rescale, colormap, .. }
            | RenderStyle::ExprVm { rescale, colormap, .. } => Self::Gray { min: rescale.0, max: rescale.1, colormap: *colormap },
            RenderStyle::Dem { algorithm, rescale, colormap, .. } => {
                if algorithm.is_colorized_rgba() {
                    return None;
                }
                Self::Gray { min: rescale.0, max: rescale.1, colormap: *colormap }
            }
            RenderStyle::Rgb { rescale_min, rescale_max, .. }
            | RenderStyle::SarRgb { rescale_min, rescale_max, .. }
            | RenderStyle::Pansharpen { rescale_min, rescale_max, .. } => Self::Rgb { min: *rescale_min, max: *rescale_max },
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
                    Self::Rgb { min: *rescale_min, max: *rescale_max }
                } else {
                    Self::Gray { min: rescale_min[0], max: rescale_max[0], colormap: *colormap }
                }
            }
            RenderStyle::Terrain { .. }
            | RenderStyle::ExprRgb { .. }
            | RenderStyle::ExprMulti { .. }
            | RenderStyle::MultiBand { .. }
            | RenderStyle::Vector { .. } => return None,
        })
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
            (Self::Rgb { min, max }, 3) => {
                let (red, rest) = selected.values.split_at(pixels);
                let (green, blue) = rest.split_at(pixels);
                red.iter()
                    .zip(green)
                    .zip(blue)
                    .map(|((r, g), b)| {
                        // A band without a value among bands that have one is 0.
                        let level = |k: usize, v: f32| if v.is_nan() { 0 } else { rescale_byte(v, min[k], max[k]) };
                        let px = [level(0, *r), level(1, *g), level(2, *b), 255];
                        if r.is_nan() && g.is_nan() && b.is_nan() { NOTHING } else { px }
                    })
                    .collect()
            }
            (Self::Lupton(params), 3) => {
                let (red, rest) = selected.values.split_at(pixels);
                let (green, blue) = rest.split_at(pixels);
                red.iter()
                    .zip(green)
                    .zip(blue)
                    .map(|((r, g), b)| {
                        if r.is_nan() && g.is_nan() && b.is_nan() {
                            NOTHING
                        } else {
                            let [ru, gu, bu] = cogzilla_kernel::lupton_rgb_u8(
                                if r.is_nan() { 0.0 } else { *r },
                                if g.is_nan() { 0.0 } else { *g },
                                if b.is_nan() { 0.0 } else { *b },
                                params,
                            );
                            [ru, gu, bu, 255]
                        }
                    })
                    .collect()
            }
            _ => {
                // One band: the request's colour map, or grey for the count of an RGB request.
                let (min, max, colormap) = match self {
                    Self::Gray { min, max, colormap } => (*min, *max, *colormap),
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
                            if v.is_nan() { NOTHING } else { [level, level, level, 255] }
                        })
                        .collect()
                } else {
                    // The table's colours, opaque whatever the table says: what is absent is
                    // for the values to say.
                    let lut = colormap.lut();
                    values
                        .map(|v| {
                            let colour = lut.rgba_u32[usize::from(after(rescale_byte(*v, min, max)))] | OPAQUE;
                            if v.is_nan() { NOTHING } else { colour.to_le_bytes() }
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

/// Colorize a single scalar `f32` plane into a packed `plane.len() * 4` RGBA buffer using
/// `rescale`, `colormap` (or `custom` LUT), and optional `formula`.
///
/// Non-finite values (`NaN`, `±Inf`) map to transparent `[0, 0, 0, 0]`. When `custom` is `None`,
/// `formula` is pre-composed via [`formula_levels`] (matching rio-tiler order with zero per-pixel
/// formula evaluation); when `custom` is `Some`, `formula` is applied to the RGBA output.
pub fn paint_scalar_rgba(
    plane: &[f32],
    rescale: (f32, f32),
    colormap: ColormapName,
    custom: Option<&cogzilla_kernel::CustomColormap>,
    formula: Option<&ColorFormula>,
) -> Vec<u8> {
    let (rmin, rmax) = rescale;
    let mut rgba = vec![0u8; plane.len() * 4];
    if let Some(custom) = custom {
        let inv = 255.0 / cogzilla_kernel::safe_rescale_denom(rmin, rmax);
        for (px, &val) in rgba.chunks_exact_mut(4).zip(plane) {
            if val.is_finite() {
                px.copy_from_slice(&custom.lookup(val, rmin, inv));
            }
        }
        if let Some(cf) = formula {
            cf.apply_buffer_in_place(&mut rgba, 4);
        }
        return rgba;
    }
    let lut = colormap.lut();
    let cf_lut = formula.map(formula_levels);
    for (px, &val) in rgba.chunks_exact_mut(4).zip(plane) {
        if val.is_finite() {
            let mut idx = usize::from(rescale_byte(val, rmin, rmax));
            if let Some(ref t) = cf_lut {
                idx = usize::from(t[idx]);
            }
            let c = lut.rgb[idx];
            px.copy_from_slice(&[c[0], c[1], c[2], 255]);
        }
    }
    rgba
}

/// Paint a composited [`Selected`] raster into an RGBA byte buffer using `bands`, optional
/// per-band numeric rescales, colormap, custom LUT, and color formula.
pub fn paint_selected(
    mut selected: Selected,
    pixels: usize,
    bands: &RenderStyle,
    rescales: &[(f32, f32)],
    colormap: ColormapName,
    custom: Option<&cogzilla_kernel::CustomColormap>,
    formula: Option<&ColorFormula>,
) -> Vec<u8> {
    let three = selected.bands >= 3;
    let paint = match (Paint::of(bands), bands) {
        (Some(p @ (Paint::Rgb { .. } | Paint::Lupton(_))), _) if three => p,
        (Some(p @ Paint::Gray { .. }), _) if !three => p,
        (_, RenderStyle::ExprRgb { rescale_min, rescale_max, .. }) if three => {
            Paint::Rgb { min: *rescale_min, max: *rescale_max }
        }
        (_, RenderStyle::MultiBand { .. }) if three && !rescales.is_empty() => {
            let r0 = rescales[0];
            let r1 = rescales.get(1).copied().unwrap_or(r0);
            let r2 = rescales.get(2).copied().unwrap_or(r0);
            Paint::Rgb { min: [r0.0, r1.0, r2.0], max: [r0.1, r1.1, r2.1] }
        }
        (_, RenderStyle::MultiBand { .. }) if !three && !rescales.is_empty() => {
            let (min, max) = rescales[0];
            Paint::Gray { min, max, colormap }
        }
        _ if three => Paint::Rgb { min: [0.0; 3], max: [255.0; 3] },
        _ => Paint::Gray { min: 0.0, max: 255.0, colormap },
    };
    if three {
        selected.bands = 3;
        let mut rgba = paint.rgba(&selected, pixels);
        if let Some(f) = formula {
            f.apply_buffer_in_place(&mut rgba, 4);
        }
        return rgba;
    }
    if let (Some(custom), Paint::Gray { min, max, .. }) = (custom, paint) {
        return paint_scalar_rgba(&selected.values[..pixels.min(selected.values.len())], (min, max), colormap, Some(custom), formula);
    }
    match formula {
        Some(f) => paint.rgba_through(&selected, pixels, &formula_levels(f)),
        None => paint.rgba(&selected, pixels),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one(values: &[f32]) -> Selected {
        Selected { bands: 1, values: values.to_vec() }
    }

    /// The renderer's arithmetic, which this module's replaced for a pixel selection: the
    /// range's reciprocal in single precision, multiplied.
    fn single_precision_byte(v: f32, min: f32, max: f32) -> u8 {
        ((v - min) * (255.0 / (max - min))).clamp(0.0, 255.0) as u8
    }

    #[test]
    fn a_value_becomes_a_byte_in_linear_rescales_order() {
        assert_eq!(rescale_byte(1600.0, 0.0, 4000.0), 102);
        assert_eq!(rescale_byte(51.0, 0.0, 255.0), 51);
        assert_eq!(rescale_byte(1168.0, 0.0, 4000.0), 74);
        // Clipped to the range first.
        assert_eq!(rescale_byte(-5.0, 0.0, 100.0), 0);
        assert_eq!(rescale_byte(500.0, 0.0, 100.0), 255);
        assert_eq!(rescale_byte(f32::INFINITY, 0.0, 100.0), 255);
        assert_eq!(rescale_byte(f32::NEG_INFINITY, 0.0, 100.0), 0);
        // Every byte over its own range is itself.
        for level in 0..=255u8 {
            assert_eq!(rescale_byte(f32::from(level), 0.0, 255.0), level);
        }
        // A range with no width: numpy divides nothing by nothing and the cast makes 0 of it.
        assert_eq!(rescale_byte(3.0, 3.0, 3.0), 0);
        assert_eq!(rescale_byte(9.0, 3.0, 3.0), 0);
        assert_eq!(rescale_byte(f32::NAN, 0.0, 100.0), 0);
        // A range upside down is the ramp inverted, where numpy's clip would answer its
        // upper bound and make everything 255.
        assert_eq!(rescale_byte(3.0, 10.0, 0.0), 178);
        assert_eq!(rescale_byte(0.0, 255.0, 0.0), 255);
        assert_eq!(rescale_byte(255.0, 255.0, 0.0), 0);
        assert_eq!(rescale_byte(-5.0, 10.0, 0.0), 255);
        assert_eq!(rescale_byte(50.0, 10.0, 0.0), 0);
        assert_eq!(rescale_byte(f32::NAN, 10.0, 0.0), 0);
        for level in 0..=255u8 {
            assert_eq!(rescale_byte(f32::from(level), 255.0, 0.0), 255 - level);
        }
    }

    #[test]
    fn a_value_on_a_boundary_lands_where_double_precision_puts_it() {
        // (value, min, max, rio-tiler's byte, the single precision byte)
        let cases: [(f32, f32, f32, u8, u8); 5] = [
            // The top of the range is 255, not a level short of it.
            (0.3, 0.0, 0.3, 255, 254),
            (-0.2, -1.0, 1.0, 101, 102),
            (47.058_823, 0.0, 4000.0, 2, 3),
            (4.313_725_5, 0.0, 100.0, 10, 11),
            (117.647_06, 0.0, 10000.0, 2, 3),
        ];
        for (v, min, max, exact, single) in cases {
            assert_eq!(rescale_byte(v, min, max), exact, "{v} over {min}..{max}");
            assert_eq!(single_precision_byte(v, min, max), single, "{v} over {min}..{max} in single precision");
            let grey = Paint::Gray { min, max, colormap: ColormapName::Grayscale };
            assert_eq!(grey.rgba(&one(&[v]), 1), [exact, exact, exact, 255]);
        }
    }

    #[test]
    fn grey_without_a_colour_map_is_the_byte_itself() {
        let levels: Vec<f32> = (0..=255u8).map(f32::from).collect();
        let grey = Paint::Gray { min: 0.0, max: 255.0, colormap: ColormapName::Grayscale };
        let rgba = grey.rgba(&one(&levels), 256);
        for (level, px) in rgba.chunks_exact(4).enumerate() {
            assert_eq!(px, [level as u8, level as u8, level as u8, 255], "level {level}");
        }
        // And what the kernel's grey table holds, which draws the same band on its own road.
        let table = ColormapName::Grayscale.lut();
        for level in 0..256 {
            assert_eq!(usize::from(table.rgb[level][0]), level);
            assert_eq!(rgba[level * 4], level as u8);
        }
    }

    #[test]
    fn one_band_goes_through_the_colour_map_and_is_opaque_where_it_has_a_value() {
        let viridis = Paint::Gray { min: 0.0, max: 255.0, colormap: ColormapName::Viridis };
        let table = ColormapName::Viridis.lut();
        let rgba = viridis.rgba(&one(&[0.0, f32::NAN, 64.0, 300.0, f32::INFINITY, f32::NEG_INFINITY]), 6);
        let colour = |level: usize| [table.rgb[level][0], table.rgb[level][1], table.rgb[level][2], 255];
        assert_eq!(rgba[..4], colour(0));
        assert_eq!(rgba[4..8], [0, 0, 0, 0]);
        assert_eq!(rgba[8..12], colour(64));
        assert_eq!(rgba[12..16], colour(255));
        // An infinity is a value: clipped to the range like any other, as numpy clips it.
        assert_eq!(rgba[16..20], colour(255));
        assert_eq!(rgba[20..24], colour(0));
        // Of two bands under one band's paint, the first is the picture.
        let two = Selected { bands: 2, values: vec![64.0, f32::NAN, 9.0, 9.0] };
        assert_eq!(viridis.rgba(&two, 2), [colour(64), [0, 0, 0, 0]].concat());
        // One band left of an RGB request (a count) is grey over the first band's range.
        let rgb = Paint::Rgb { min: [0.0, 5.0, 5.0], max: [2.0, 6.0, 6.0] };
        assert_eq!(rgb.rgba(&one(&[1.0, f32::NAN]), 2), [127, 127, 127, 255, 0, 0, 0, 0]);
    }

    #[test]
    fn a_pixel_is_transparent_only_where_no_band_has_a_value() {
        let nan = f32::NAN;
        let rgb = Paint::Rgb { min: [0.0; 3], max: [255.0, 100.0, 10.0] };
        // Pixels: all three, red absent, red and green absent, none; band-major.
        let values = vec![10.0, nan, nan, nan, 50.0, 50.0, nan, nan, 5.0, 5.0, 5.0, nan];
        let rgba = rgb.rgba(&Selected { bands: 3, values }, 4);
        assert_eq!(rgba[..4], [10, 127, 127, 255]);
        // A band without a value among bands that have one is 0, and the pixel is there.
        assert_eq!(rgba[4..8], [0, 127, 127, 255]);
        assert_eq!(rgba[8..12], [0, 0, 127, 255]);
        assert_eq!(rgba[12..16], [0, 0, 0, 0]);
    }

    #[test]
    fn a_colour_formula_works_on_the_byte_before_the_colour_map() {
        let formula = ColorFormula::parse("gamma rgb 2").unwrap();
        let levels = formula_levels(&formula);
        assert_eq!(levels[0], 0);
        assert_eq!(levels[255], 255);
        assert!(levels[64] > 64, "gamma 2 brightens: {}", levels[64]);
        let table = ColormapName::Viridis.lut();
        let viridis = Paint::Gray { min: 0.0, max: 255.0, colormap: ColormapName::Viridis };
        let values = one(&[64.0, f32::NAN]);
        let through = usize::from(levels[64]);
        assert_eq!(
            viridis.rgba_through(&values, 2, &levels),
            [table.rgb[through][0], table.rgb[through][1], table.rgb[through][2], 255, 0, 0, 0, 0]
        );
        // Without a colour map what the formula leaves is the grey.
        let grey = Paint::Gray { min: 0.0, max: 255.0, colormap: ColormapName::Grayscale };
        assert_eq!(grey.rgba_through(&values, 2, &levels)[..4], [levels[64], levels[64], levels[64], 255]);
        // The levels as they are change nothing.
        let same: [u8; 256] = std::array::from_fn(|i| i as u8);
        assert_eq!(viridis.rgba_through(&values, 2, &same), viridis.rgba(&values, 2));
    }

    #[test]
    fn a_range_upside_down_is_the_ramp_inverted() {
        let values = one(&[0.0, 51.0, 255.0, f32::NAN]);
        let rgba = Paint::Gray { min: 255.0, max: 0.0, colormap: ColormapName::Grayscale }.rgba(&values, 4);
        assert_eq!([rgba[0], rgba[4], rgba[8]], [255, 204, 0]);
        assert_eq!(rgba[12..], [0, 0, 0, 0]);
        // Only the bands whose range is upside down.
        let three = Selected { bands: 3, values: vec![10.0, 10.0, 10.0] };
        let rgb = Paint::Rgb { min: [0.0, 20.0, 0.0], max: [20.0, 0.0, 20.0] };
        assert_eq!(rgb.rgba(&three, 1), [127, 127, 127, 255]);
    }

    #[test]
    fn a_request_names_its_own_paint() {
        let gray = Paint::of(&RenderStyle::SingleBand { band_1based: 1, rescale: (0.0, 100.0), colormap: ColormapName::Grayscale }).unwrap();
        assert_eq!(gray, Paint::Gray { min: 0.0, max: 100.0, colormap: ColormapName::Grayscale });
        let rgb = Paint::of(&RenderStyle::Rgb { bands_1based: [1, 2, 3], rescale_min: [0.0, 1.0, 2.0], rescale_max: [255.0, 100.0, 10.0] }).unwrap();
        assert_eq!(rgb, Paint::Rgb { min: [0.0, 1.0, 2.0], max: [255.0, 100.0, 10.0] });
        assert!(Paint::of(&RenderStyle::MultiBand { bands_1based: vec![1, 2] }).is_none());
    }

    /// The picture a pixel at a time, by `rescale_byte` and nothing else.
    fn plainly(paint: &Paint, selected: &Selected, pixels: usize) -> Vec<u8> {
        let mut out = vec![0u8; pixels * 4];
        match (paint, selected.bands) {
            (Paint::Rgb { min, max }, 3) => {
                for (i, px) in out.chunks_exact_mut(4).enumerate() {
                    let v = [selected.values[i], selected.values[pixels + i], selected.values[2 * pixels + i]];
                    if v.iter().all(|v| v.is_nan()) {
                        continue;
                    }
                    for k in 0..3 {
                        px[k] = if v[k].is_nan() { 0 } else { rescale_byte(v[k], min[k], max[k]) };
                    }
                    px[3] = 255;
                }
            }
            (Paint::Lupton(params), 3) => {
                for (i, px) in out.chunks_exact_mut(4).enumerate() {
                    let v = [selected.values[i], selected.values[pixels + i], selected.values[2 * pixels + i]];
                    if v.iter().all(|v| v.is_nan()) {
                        continue;
                    }
                    let [ru, gu, bu] = cogzilla_kernel::lupton_rgb_u8(
                        if v[0].is_nan() { 0.0 } else { v[0] },
                        if v[1].is_nan() { 0.0 } else { v[1] },
                        if v[2].is_nan() { 0.0 } else { v[2] },
                        params,
                    );
                    px[0] = ru;
                    px[1] = gu;
                    px[2] = bu;
                    px[3] = 255;
                }
            }
            _ => {
                let (min, max, colormap) = match paint {
                    Paint::Gray { min, max, colormap } => (*min, *max, *colormap),
                    Paint::Rgb { min, max } => (min[0], max[0], ColormapName::Grayscale),
                    Paint::Lupton(_) => (0.0, 255.0, ColormapName::Grayscale),
                };
                let lut = (colormap != ColormapName::Grayscale).then(|| colormap.lut());
                for (px, v) in out.chunks_exact_mut(4).zip(&selected.values) {
                    if !v.is_nan() {
                        let level = rescale_byte(*v, min, max);
                        match lut {
                            Some(lut) => px[..3].copy_from_slice(&lut.rgb[usize::from(level)]),
                            None => px[..3].fill(level),
                        }
                        px[3] = 255;
                    }
                }
            }
        }
        out
    }

    #[test]
    fn the_quick_way_paints_what_the_plain_way_does() {
        let mut state = 0xD1B5_4A32_D192_ED03u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let usual: [(f32, f32); 12] = [
            (0.0, 255.0),
            (0.0, 4000.0),
            (0.0, 1.0),
            (-1.0, 1.0),
            (0.0, 0.3),
            (100.0, 3500.0),
            (0.0, 65535.0),
            (255.0, 0.0),
            (3.0, 3.0),
            (-1e30, 1e30),
            (0.0, 1e-13),
            (1e-20, 3e-20),
        ];
        let pixels = 61;
        for round in 0..600 {
            let mut range = || {
                let r = next();
                let any = (f32::from_bits((next() >> 32) as u32), f32::from_bits((next() >> 32) as u32));
                if r % 4 == 0 && any.0.is_finite() && any.1.is_finite() { any } else { usual[(r >> 8) as usize % usual.len()] }
            };
            let ranges = [range(), range(), range()];
            let values: Vec<f32> = (0..3 * pixels)
                .map(|i| {
                    let (min, max) = ranges[i / pixels];
                    let r = next();
                    match r % 16 {
                        0 => f32::NAN,
                        1 => f32::from_bits((r >> 32) as u32),
                        2 => [f32::INFINITY, f32::NEG_INFINITY, min, max, 0.0, -0.0][(r >> 8) as usize % 6],
                        // On a level's boundary, and a step either side of it.
                        3..=8 => {
                            let level = ((r >> 8) % 256) as f64;
                            let v = (f64::from(min) + level * (f64::from(max) - f64::from(min)) / 255.0) as f32;
                            match (r >> 20) % 3 {
                                0 => v,
                                1 => f32::from_bits(v.to_bits().wrapping_add(1)),
                                _ => f32::from_bits(v.to_bits().wrapping_sub(1)),
                            }
                        }
                        9..=11 => (min + ((r >> 8) % 70000) as f32).round(),
                        _ => min + (max - min) * ((r >> 40) as f32 / (1u64 << 24) as f32 * 1.2 - 0.1),
                    }
                })
                .collect();
            // The cast alone is the cast after a clamp, for every value there is.
            for (i, v) in values.iter().enumerate() {
                let (min, max) = ranges[i / pixels];
                let clamped = {
                    let (v, min, max) = (f64::from(*v), f64::from(min), f64::from(max));
                    let span = if (max - min).abs() < 1e-12 { 1e-12 } else { max - min };
                    let (low, high) = if min <= max { (min, max) } else { (max, min) };
                    if v.is_nan() { 0 } else { (((v.max(low).min(high) - min) / span) * 255.0).clamp(0.0, 255.0) as u8 }
                };
                assert_eq!(rescale_byte(*v, min, max), clamped, "{v} over {min}..{max}");
            }
            let colormap = [ColormapName::Grayscale, ColormapName::Viridis, ColormapName::Terrain][round % 3];
            let paints = [
                Paint::Rgb { min: [ranges[0].0, ranges[1].0, ranges[2].0], max: [ranges[0].1, ranges[1].1, ranges[2].1] },
                Paint::Gray { min: ranges[0].0, max: ranges[0].1, colormap },
            ];
            for paint in &paints {
                for bands in 1..=3 {
                    let selected = Selected { bands, values: values[..bands * pixels].to_vec() };
                    assert_eq!(paint.rgba(&selected, pixels), plainly(paint, &selected, pixels), "round {round}: {paint:?} of {bands}");
                }
            }
        }
    }
}
