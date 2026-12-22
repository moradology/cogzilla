//! Scalar `f32`-to-RGBA colorization with named/custom colormaps and `rio-color` formulas.

use crate::color_formula::{ColorFormula, Transparent};
use crate::colormap::{ColormapLut, ColormapName, CustomColormapLookup};

/// A value as a byte, delegating to [`cogzilla_raster::RescaleSpec::apply_u8`] so every
/// CPU rescaler uses the exact same `f64` multiply-before-divide rounding and inverted-ramp
/// semantics.
#[inline(always)]
pub fn rescale_byte(v: f32, min: f32, max: f32) -> u8 {
    cogzilla_raster::RescaleSpec::new(min, max).apply_u8(v)
}

/// What a [`ColorFormula`] makes of each grey level (`0..=255`).
pub fn formula_levels(formula: &ColorFormula) -> [u8; 256] {
    let mut levels = [0u8; 256];
    for (level, out) in levels.iter_mut().enumerate() {
        *out = formula.apply([level as u8; 3])[0];
    }
    levels
}

#[derive(Debug, Clone)]
enum ColorizerMode<'a> {
    Named(&'static ColormapLut),
    NamedWithFormula(Box<[[u8; 4]; 256]>),
    Custom {
        cmap: &'a CustomColormapLookup,
        formula: Option<&'a ColorFormula>,
        palette_alpha: bool,
    },
}

/// Precomputed scalar `f32`-to-RGBA colorizer for a rescale range, colormap (named or
/// [`CustomColormapLookup`]), and optional [`ColorFormula`].
///
/// Non-finite samples (`NaN`, `±Inf`) map to transparent `[0, 0, 0, 0]`.
/// For named colormaps, `color_formula` is pre-composed with [`formula_levels`] into a
/// 256-entry RGBA table once at construction (rio-tiler order, zero per-pixel formula
/// evaluation). For [`CustomColormapLookup`], `color_formula` is applied post-lookup to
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
        custom: Option<&'a CustomColormapLookup>,
        color_formula: Option<&'a ColorFormula>,
    ) -> Self {
        let (rmin, rmax) = rescale;
        let mode = if let Some(cmap) = custom {
            ColorizerMode::Custom {
                cmap,
                formula: color_formula,
                palette_alpha: true,
            }
        } else {
            let lut = colormap.lut();
            match color_formula {
                Some(cf) => {
                    let levels = formula_levels(cf);
                    let mut table = Box::new([[0u8; 4]; 256]);
                    for (slot, &mapped) in table.iter_mut().zip(&levels) {
                        let [r, g, b] = lut.rgb_table()[usize::from(mapped)];
                        *slot = [r, g, b, 255];
                    }
                    ColorizerMode::NamedWithFormula(table)
                }
                None => ColorizerMode::Named(lut),
            }
        };
        Self { rmin, rmax, mode }
    }

    /// Ignore palette opacity for unmasked output, keeping missing samples transparent.
    pub fn with_palette_alpha(mut self, enabled: bool) -> Self {
        if let ColorizerMode::Custom { palette_alpha, .. } = &mut self.mode {
            *palette_alpha = enabled;
        }
        self
    }

    /// Map a single `f32` sample to packed `[R, G, B, A]`. Non-finite samples return `[0; 4]`.
    #[inline]
    pub fn rgba(&self, val: f32) -> [u8; 4] {
        if !val.is_finite() {
            return [0; 4];
        }
        match &self.mode {
            ColorizerMode::Named(lut) => {
                let [r, g, b] =
                    lut.rgb_table()[usize::from(rescale_byte(val, self.rmin, self.rmax))];
                [r, g, b, 255]
            }
            ColorizerMode::NamedWithFormula(table) => {
                table[usize::from(rescale_byte(val, self.rmin, self.rmax))]
            }
            ColorizerMode::Custom {
                cmap,
                formula,
                palette_alpha,
            } => {
                let mut px = cmap.color(val, self.rmin, self.rmax);
                if !palette_alpha {
                    px[3] = 255;
                }
                if px[3] != 0
                    && let Some(cf) = formula
                {
                    let [r, g, b] = cf.apply([px[0], px[1], px[2]]);
                    px = [r, g, b, px[3]];
                }
                px
            }
        }
    }

    /// Colorize a plane into a newly allocated packed RGBA buffer.
    pub fn colorize(&self, plane: &[f32]) -> Vec<u8> {
        let mut rgba = vec![0u8; plane.len() * 4];
        self.colorize_into(&mut rgba, plane);
        rgba
    }

    /// [`Self::colorize_into`] for the pixels whose `mask` byte is non-zero. Masked-out pixels
    /// are transparent and skip the colour lookup (they go through as NaN).
    ///
    /// # Panics
    ///
    /// Panics if `mask.len() < plane.len()` or `dst.len() / 4 < plane.len()`.
    pub fn colorize_masked_into(&self, dst: &mut [u8], plane: &[f32], mask: &[u8]) {
        let mask = &mask[..plane.len()];
        if mask.contains(&0) {
            let kept: Vec<f32> = plane
                .iter()
                .zip(mask)
                .map(|(&v, &a)| if a == 0 { f32::NAN } else { v })
                .collect();
            self.colorize_into(dst, &kept);
        } else {
            self.colorize_into(dst, plane);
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
                        let [r, g, b] = lut.rgb_table()[usize::from(rescale_byte(val, rmin, rmax))];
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
                palette_alpha,
            } => {
                let pixels = active.as_chunks_mut::<4>().0;
                cmap.colors_into(plane, self.rmin, self.rmax, pixels);
                // NaN is already transparent. Infinities are too here, where cmaps maps them to
                // the ends of the ramp.
                if plane.iter().any(|v| v.is_infinite()) {
                    for (px, &val) in pixels.iter_mut().zip(plane) {
                        if val.is_infinite() {
                            *px = [0; 4];
                        }
                    }
                }
                if !palette_alpha {
                    for (px, &val) in pixels.iter_mut().zip(plane) {
                        if val.is_finite() {
                            px[3] = 255;
                        }
                    }
                }
                if let Some(cf) = formula {
                    cf.apply_rgba(active.as_chunks_mut::<4>().0, Transparent::Skip);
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
    custom: Option<&CustomColormapLookup>,
    color_formula: Option<&ColorFormula>,
) -> Vec<u8> {
    ScalarColorizer::new(rescale, colormap, custom, color_formula).colorize(plane)
}

#[cfg(test)]
mod tests;
