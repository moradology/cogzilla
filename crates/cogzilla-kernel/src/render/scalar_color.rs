//! Scalar `f32`-to-RGBA colorization with named/custom colormaps and `rio-color` formulas.

use crate::color_formula::ColorFormula;
use crate::colormap::{ColormapLut, ColormapName, CustomColormap};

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
    if min == max {
        return 0;
    }
    let span = max - min;
    // Either way, what is not a number lands on `min` and so on 0.
    let within = if min <= max { v.max(min).min(max) } else { v.min(min).max(max) };
    ((within - min) / span * 255.0) as u8
}

/// What a [`ColorFormula`] makes of each grey level (`0..=255`).
pub fn formula_levels(formula: &ColorFormula) -> [u8; 256] {
    let mut levels = [0u8; 256];
    for (level, out) in levels.iter_mut().enumerate() {
        let mut px = [level as u8, level as u8, level as u8, 255];
        formula.apply_buffer_in_place(&mut px, 4);
        *out = px[0];
    }
    levels
}

#[derive(Debug, Clone)]
enum ColorizerMode<'a> {
    Named(&'static ColormapLut),
    NamedWithFormula(Box<[[u8; 4]; 256]>),
    Custom {
        cmap: &'a CustomColormap,
        formula: Option<&'a ColorFormula>,
    },
}

/// Precomputed scalar `f32`-to-RGBA colorizer for a rescale range, colormap (named or
/// [`CustomColormap`]), and optional [`ColorFormula`].
///
/// Non-finite samples (`NaN`, `±Inf`) map to transparent `[0, 0, 0, 0]`.
/// For named colormaps, `color_formula` is pre-composed with [`formula_levels`] into a
/// 256-entry RGBA table once at construction (rio-tiler order, zero per-pixel formula
/// evaluation). For [`CustomColormap`], `color_formula` is applied post-lookup to
/// non-transparent pixels (preserving custom alpha and skipping `alpha == 0`).
#[derive(Debug, Clone)]
pub struct ScalarColorizer<'a> {
    rmin: f32,
    rmax: f32,
    mode: ColorizerMode<'a>,
}

impl<'a> ScalarColorizer<'a> {
    /// Prepare a scalar colorizer for `rescale`, `colormap` (overridden by `custom` when
    /// `Some`), and optional `color_formula`.
    pub fn new(
        rescale: (f32, f32),
        colormap: ColormapName,
        custom: Option<&'a CustomColormap>,
        color_formula: Option<&'a ColorFormula>,
    ) -> Self {
        let (rmin, rmax) = rescale;
        let mode = if let Some(cmap) = custom {
            ColorizerMode::Custom {
                cmap,
                formula: color_formula,
            }
        } else {
            let lut = colormap.lut();
            match color_formula {
                Some(cf) => {
                    let levels = formula_levels(cf);
                    let mut table = Box::new([[0u8; 4]; 256]);
                    for (slot, &mapped) in table.iter_mut().zip(&levels) {
                        let [r, g, b] = lut.rgb[usize::from(mapped)];
                        *slot = [r, g, b, 255];
                    }
                    ColorizerMode::NamedWithFormula(table)
                }
                None => ColorizerMode::Named(lut),
            }
        };
        Self { rmin, rmax, mode }
    }

    /// Map a single `f32` sample to packed `[R, G, B, A]`. Non-finite samples return `[0; 4]`.
    #[inline]
    pub fn rgba(&self, val: f32) -> [u8; 4] {
        if !val.is_finite() {
            return [0; 4];
        }
        match &self.mode {
            ColorizerMode::Named(lut) => {
                let [r, g, b] = lut.rgb[usize::from(rescale_byte(val, self.rmin, self.rmax))];
                [r, g, b, 255]
            }
            ColorizerMode::NamedWithFormula(table) => {
                table[usize::from(rescale_byte(val, self.rmin, self.rmax))]
            }
            ColorizerMode::Custom {
                cmap,
                formula,
            } => {
                let mut px = cmap.lookup_range(val, self.rmin, self.rmax);
                if px[3] != 0
                    && let Some(cf) = formula
                {
                    let (r, g, b) = cf.apply_rgb(px[0], px[1], px[2]);
                    px[0] = r;
                    px[1] = g;
                    px[2] = b;
                }
                px
            }
        }
    }

    /// Colorize `plane` into the packed RGBA destination slice `dst` (`dst.len() >= plane.len() * 4`).
    ///
    /// Non-finite samples write `[0, 0, 0, 0]`. Extra trailing bytes in `dst` are left untouched.
    ///
    /// # Panics
    ///
    /// Panics if `dst.len() / 4 < plane.len()`.
    pub fn colorize_into(&self, dst: &mut [u8], plane: &[f32]) {
        assert!(
            dst.len() / 4 >= plane.len(),
            "destination RGBA buffer too small: {} bytes for {} pixels",
            dst.len(),
            plane.len()
        );
        let active = &mut dst[..plane.len() * 4];
        match &self.mode {
            ColorizerMode::Named(lut) => {
                let (rmin, rmax) = (self.rmin, self.rmax);
                for (px, &val) in active.chunks_exact_mut(4).zip(plane) {
                    if val.is_finite() {
                        let [r, g, b] = lut.rgb[usize::from(rescale_byte(val, rmin, rmax))];
                        px.copy_from_slice(&[r, g, b, 255]);
                    } else {
                        px.copy_from_slice(&[0; 4]);
                    }
                }
            }
            ColorizerMode::NamedWithFormula(table) => {
                let (rmin, rmax) = (self.rmin, self.rmax);
                for (px, &val) in active.chunks_exact_mut(4).zip(plane) {
                    if val.is_finite() {
                        px.copy_from_slice(&table[usize::from(rescale_byte(val, rmin, rmax))]);
                    } else {
                        px.copy_from_slice(&[0; 4]);
                    }
                }
            }
            ColorizerMode::Custom {
                cmap,
                formula,
            } => {
                let rmin = self.rmin;
                for (px, &val) in active.chunks_exact_mut(4).zip(plane) {
                    if val.is_finite() {
                        px.copy_from_slice(&cmap.lookup_range(val, rmin, self.rmax));
                    } else {
                        px.copy_from_slice(&[0; 4]);
                    }
                }
                if let Some(cf) = formula {
                    cf.apply_buffer_in_place(active, 4);
                }
            }
        }
    }
}

/// Colorize a single scalar `f32` plane into a packed `plane.len() * 4` RGBA buffer using
/// `rescale`, `colormap` (or `custom` LUT), and optional `color_formula`.
///
/// Non-finite values (`NaN`, `±Inf`) map to transparent `[0, 0, 0, 0]`. When `custom` is `None`,
/// `color_formula` is pre-composed into a 256-entry LUT (rio-tiler order, zero per-pixel formula
/// evaluation); when `custom` is `Some`, `color_formula` is applied post-lookup to RGBA.
pub fn colorize_f32_plane_rgba(
    plane: &[f32],
    rescale: (f32, f32),
    colormap: ColormapName,
    custom: Option<&CustomColormap>,
    color_formula: Option<&ColorFormula>,
) -> Vec<u8> {
    let colorizer = ScalarColorizer::new(rescale, colormap, custom, color_formula);
    let mut rgba = vec![0u8; plane.len() * 4];
    colorizer.colorize_into(&mut rgba, plane);
    rgba
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn narrow_stretches_and_discrete_endpoint_use_the_full_byte_range() {
        let s = 2.0_f32.powi(-42);
        assert_eq!(rescale_byte(s, 0.0, s), 255);
        assert_eq!(rescale_byte(0.0, s, 0.0), 255);
        let map = CustomColormap::from_json_str(r##"{"255":"#f00"}"##, true).unwrap();
        let color = ScalarColorizer::new((0.0, 7.0), ColormapName::Grayscale, Some(&map), None);
        assert_eq!(color.rgba(7.0), [255, 0, 0, 255]);
        let mut buf = [0; 4];
        color.colorize_into(&mut buf, &[7.0]);
        assert_eq!(buf, color.rgba(7.0));
    }

    #[test]
    fn non_finite_transparency_and_degenerate_or_inverted_rescale() {
        let lut = ColormapName::Viridis.lut();
        let plane = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, 50.0, 100.0];

        let rgba = colorize_f32_plane_rgba(&plane, (0.0, 100.0), ColormapName::Viridis, None, None);
        assert_eq!(&rgba[0..4], &[0, 0, 0, 0], "NaN");
        assert_eq!(&rgba[4..8], &[0, 0, 0, 0], "+Inf");
        assert_eq!(&rgba[8..12], &[0, 0, 0, 0], "-Inf");
        assert_eq!(&rgba[12..16], &[lut.rgb[0][0], lut.rgb[0][1], lut.rgb[0][2], 255]);
        assert_eq!(&rgba[16..20], &[lut.rgb[127][0], lut.rgb[127][1], lut.rgb[127][2], 255]);
        assert_eq!(&rgba[20..24], &[lut.rgb[255][0], lut.rgb[255][1], lut.rgb[255][2], 255]);

        // Degenerate rescale (min == max): all finite values collapse to index 0.
        let degen = colorize_f32_plane_rgba(&[0.0, 50.0, 100.0], (50.0, 50.0), ColormapName::Grayscale, None, None);
        assert_eq!(degen, [0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255]);

        // Inverted rescale (min > max): ramp reverses cleanly.
        let inv = colorize_f32_plane_rgba(&[0.0, 100.0], (100.0, 0.0), ColormapName::Grayscale, None, None);
        assert_eq!(inv, [255, 255, 255, 255, 0, 0, 0, 255]);

        // Oversized dst preserves trailing sentinel bytes.
        let colorizer = ScalarColorizer::new((0.0, 1.0), ColormapName::Grayscale, None, None);
        let mut buf = [0xAAu8; 6];
        colorizer.colorize_into(&mut buf, &[1.0]);
        assert_eq!(buf, [255, 255, 255, 255, 0xAA, 0xAA]);
    }

    #[test]
    fn custom_discrete_interval_and_linear_colormaps() {
        let discrete = CustomColormap::from_json_str(
            r#"{"1":[10,20,30,255],"2":[40,50,60,128]}"#,
            false,
        )
        .unwrap();
        assert_eq!(
            colorize_f32_plane_rgba(&[1.0, 2.0, 9.0, f32::NAN], (0.0, 10.0), ColormapName::Grayscale, Some(&discrete), None),
            [10, 20, 30, 255, 40, 50, 60, 128, 0, 0, 0, 0, 0, 0, 0, 0]
        );

        let intervals = CustomColormap::Intervals {
            intervals: vec![(0.0, 10.0, [1, 2, 3, 255]), (10.0, 20.0, [4, 5, 6, 200])],
            direct_lookup: true,
        };
        assert_eq!(
            colorize_f32_plane_rgba(&[5.0, 15.0, 25.0], (0.0, 100.0), ColormapName::Grayscale, Some(&intervals), None),
            [1, 2, 3, 255, 4, 5, 6, 200, 0, 0, 0, 0]
        );

        let linear = CustomColormap::Linear {
            stops: vec![(0.0, [0, 0, 255, 255]), (100.0, [255, 0, 0, 255])],
            direct_lookup: true,
        };
        let out = colorize_f32_plane_rgba(&[0.0, 50.0, 100.0], (0.0, 100.0), ColormapName::Grayscale, Some(&linear), None);
        assert_eq!(&out[0..4], &[0, 0, 255, 255]);
        assert!((127..=128).contains(&out[4]) && out[5] == 0 && (127..=128).contains(&out[6]) && out[7] == 255);
        assert_eq!(&out[8..12], &[255, 0, 0, 255]);
    }

    #[test]
    fn color_formula_ordering_named_vs_custom_and_per_pixel_parity() {
        let cf = ColorFormula::parse("Gamma RGB 2.0").unwrap();
        let levels = formula_levels(&cf);
        let plane = [0.0, 50.0, 100.0, f32::NAN];

        // Named non-gray colormap: formula applies to grey level BEFORE Viridis LUT lookup.
        let named = colorize_f32_plane_rgba(&plane, (0.0, 100.0), ColormapName::Viridis, None, Some(&cf));
        let expected_mid = ColormapName::Viridis.lut().rgb[usize::from(levels[127])];
        let post_lut_mid = {
            let raw = ColormapName::Viridis.lut().rgb[127];
            cf.apply_rgb(raw[0], raw[1], raw[2])
        };
        assert_ne!(expected_mid, [post_lut_mid.0, post_lut_mid.1, post_lut_mid.2]);
        assert_eq!(&named[4..8], &[expected_mid[0], expected_mid[1], expected_mid[2], 255]);
        assert_eq!(&named[12..16], &[0, 0, 0, 0]);

        // Custom colormap: formula applies POST-lookup, preserving partial alpha and skipping alpha == 0.
        let custom = CustomColormap::from_json_str(
            r#"{"1":[64,128,192,128],"2":[64,128,192,0]}"#,
            false,
        )
        .unwrap();
        let colorizer = ScalarColorizer::new((0.0, 10.0), ColormapName::Viridis, Some(&custom), Some(&cf));
        let custom_plane = [1.0, 2.0, f32::NAN];
        let custom_rgba = colorize_f32_plane_rgba(&custom_plane, (0.0, 10.0), ColormapName::Viridis, Some(&custom), Some(&cf));
        let (er, eg, eb) = cf.apply_rgb(64, 128, 192);
        assert_eq!(&custom_rgba[0..4], &[er, eg, eb, 128]);
        assert_eq!(&custom_rgba[4..8], &[64, 128, 192, 0], "alpha == 0 untouched");
        assert_eq!(&custom_rgba[8..12], &[0, 0, 0, 0]);

        // ScalarColorizer::rgba matches colorize_f32_plane_rgba byte-for-byte.
        for (chunk, &v) in custom_rgba.chunks_exact(4).zip(&custom_plane) {
            assert_eq!(colorizer.rgba(v), chunk);
        }
    }
}
