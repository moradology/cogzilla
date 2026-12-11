//! 2D bivariate colormaps (`colormap_2d=`): re-exports [`Lut2d`], [`Colormap2d`], and
//! [`Colormap2dName`] from `cmaps::bivariate`, plus `cogzilla-kernel` raster colorization
//! and PNG legend rendering.

use bytes::Bytes;

pub use cmaps::bivariate::{Colormap2d, Colormap2dName, Lut2d};

use crate::render::rescale_byte;

/// Colour paired `x` / `y` planes into interleaved RGBA8 through `lut`, rescaling each axis by its
/// own `(min, max)`. A pixel where either value is non-finite is `[0, 0, 0, 0]`.
pub fn colorize_bivariate_rgba(
    x: &[f32],
    y: &[f32],
    rescale_x: (f32, f32),
    rescale_y: (f32, f32),
    lut: &Lut2d,
    out_rgba: &mut [u8],
) {
    for ((px, &vx), &vy) in out_rgba.chunks_exact_mut(4).zip(x).zip(y) {
        let rgba = if vx.is_finite() && vy.is_finite() {
            lut.at(
                rescale_byte(vx, rescale_x.0, rescale_x.1),
                rescale_byte(vy, rescale_y.0, rescale_y.1),
            )
        } else {
            [0; 4]
        };
        px.copy_from_slice(&rgba);
    }
}

/// A `size × size` RGBA PNG legend of `lut`, with `x` increasing rightward and `y` upward.
pub fn render_legend_png(lut: &Lut2d, size: u32) -> Result<Bytes, String> {
    if !(1..=1024).contains(&size) {
        return Err(format!("legend size {size} must be within 1..=1024"));
    }
    let n = size as usize;
    let byte = |i: usize| if n == 1 { 0 } else { (i * 255 / (n - 1)) as u8 };
    let mut rows = Vec::with_capacity(n * (1 + n * 4));
    for r in 0..n {
        rows.push(0); // PNG filter type None
        for c in 0..n {
            rows.extend_from_slice(&lut.at(byte(c), 255 - byte(r)));
        }
    }
    Ok(crate::png_fast::encode_filtered_png(size, size, 6, &rows))
}

#[cfg(test)]
mod tests;
