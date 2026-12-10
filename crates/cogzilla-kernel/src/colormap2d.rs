//! 2D bivariate colormaps (`colormap_2d=`): two rescaled channels `(x, y)` index a pre-baked
//! `256 × 256` RGBA8 table (`lut[y * 256 + x]`, 256 KiB), bilinearly interpolated in OKLab
//! between four corner colours once per process.

use std::sync::OnceLock;

use bytes::Bytes;

use crate::oklab::{oklab_to_srgb, srgb_to_oklab};
use crate::render::rescale_byte;

/// A baked `256 × 256` RGBA8 bivariate lookup table, indexed `[y * 256 + x]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Lut2d {
    rgba: Box<[[u8; 4]]>,
}

/// A 2D colormap is its baked table.
pub type Colormap2d = Lut2d;

impl Lut2d {
    /// Bake a table from four opaque corners `[x0y0, x1y0, x0y1, x1y1]`, bilinear in OKLab.
    pub fn from_corners(corners: [[u8; 3]; 4]) -> Self {
        let lab = corners.map(srgb_to_oklab);
        let mut rgba = vec![[0u8; 4]; 256 * 256].into_boxed_slice();
        for (i, px) in rgba.iter_mut().enumerate() {
            let (tx, ty) = ((i % 256) as f32 / 255.0, (i / 256) as f32 / 255.0);
            let w = [
                (1.0 - tx) * (1.0 - ty),
                tx * (1.0 - ty),
                (1.0 - tx) * ty,
                tx * ty,
            ];
            let mix = std::array::from_fn(|k| (0..4).map(|c| w[c] * lab[c][k]).sum());
            let [r, g, b] = oklab_to_srgb(mix);
            *px = [r, g, b, 255];
        }
        // The OKLab round trip can land a corner 1 LSB off its stop; the corners are the stops.
        for (c, idx) in [0, 255, 255 * 256, 256 * 256 - 1].into_iter().enumerate() {
            let [r, g, b] = corners[c];
            rgba[idx] = [r, g, b, 255];
        }
        Self { rgba }
    }

    /// Entry at byte coordinates `(x, y)`.
    #[inline(always)]
    pub fn at(&self, x: u8, y: u8) -> [u8; 4] {
        self.rgba[usize::from(y) * 256 + usize::from(x)]
    }

    /// Colour for normalized `(x, y) ∈ [0, 1]²` (clamped); transparent when either is non-finite.
    pub fn lookup(&self, x_norm: f32, y_norm: f32) -> [u8; 4] {
        if !(x_norm.is_finite() && y_norm.is_finite()) {
            return [0; 4];
        }
        let byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        self.at(byte(x_norm), byte(y_norm))
    }
}

/// Built-in 2D colormaps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Colormap2dName {
    /// Joshua Stevens' classic grey × red × cyan bivariate scheme.
    JoshuaStevens,
    /// Grey × magenta × teal (Stevens' pink-green / teal-magenta scheme).
    TealMagenta,
    /// Grey × orange (gold) × blue.
    BlueOrange,
    /// Grey × purple × green.
    PurpleGreen,
}

impl Colormap2dName {
    /// Every built-in, in listing order.
    pub const ALL: [Self; 4] = [
        Self::JoshuaStevens,
        Self::TealMagenta,
        Self::BlueOrange,
        Self::PurpleGreen,
    ];

    /// Canonical query spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::JoshuaStevens => "joshua_stevens",
            Self::TealMagenta => "teal_magenta",
            Self::BlueOrange => "blue_orange",
            Self::PurpleGreen => "purple_green",
        }
    }

    /// Corner colours `[x0y0, x1y0, x0y1, x1y1]`.
    pub fn corners(self) -> [[u8; 3]; 4] {
        match self {
            Self::JoshuaStevens => [
                [0xe8, 0xe8, 0xe8],
                [0xc8, 0x5a, 0x5a],
                [0x64, 0xac, 0xbe],
                [0x57, 0x42, 0x49],
            ],
            Self::TealMagenta => [
                [0xf3, 0xf3, 0xf3],
                [0xbe, 0x64, 0xac],
                [0x5a, 0xc8, 0xc8],
                [0x3b, 0x49, 0x94],
            ],
            Self::BlueOrange => [
                [0xe8, 0xe8, 0xe8],
                [0xe4, 0xa0, 0x3c],
                [0x4f, 0x8f, 0xc0],
                [0x3c, 0x3c, 0x46],
            ],
            Self::PurpleGreen => [
                [0xf3, 0xf3, 0xf3],
                [0x8c, 0x62, 0xaa],
                [0x4d, 0xaf, 0x4a],
                [0x2a, 0x3a, 0x3a],
            ],
        }
    }

    /// The baked table, built once per process.
    pub fn lut(self) -> &'static Lut2d {
        static LUTS: [OnceLock<Lut2d>; 4] = [const { OnceLock::new() }; 4];
        LUTS[self as usize].get_or_init(|| Lut2d::from_corners(self.corners()))
    }
}

impl std::fmt::Display for Colormap2dName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for Colormap2dName {
    type Err = cogzilla_raster::ParseEnumError;

    /// Case-insensitive; `-` and `_` are interchangeable. Aliases from issue #799's preset
    /// names map onto the closest built-in.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let key = s.trim().to_ascii_lowercase().replace('-', "_");
        Ok(match key.as_str() {
            "joshua_stevens" | "joshuastevens" | "stevens" | "joshua_tree" => Self::JoshuaStevens,
            "teal_magenta" | "tealmagenta" | "stevens_pinkgreen" => Self::TealMagenta,
            "blue_orange" | "blueorange" | "stevens_bluegold" => Self::BlueOrange,
            "purple_green" | "purplegreen" => Self::PurpleGreen,
            _ => {
                return Err(cogzilla_raster::ParseEnumError(format!(
                    "unknown colormap_2d '{}' (expected joshua_stevens, teal_magenta, blue_orange, or purple_green)",
                    s.trim()
                )));
            }
        })
    }
}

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
