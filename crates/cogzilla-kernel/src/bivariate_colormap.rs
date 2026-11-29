//! 2D bivariate colormaps: 256x256 RGBA8 LUTs, built-in cartographic presets,
//! custom N x M OKLab/sRGB JSON grids, and 2D legend card rendering.

use std::sync::{Arc, OnceLock};

use bytes::Bytes;

use crate::ColorFormula;
use crate::colormap::{ColormapSpace, parse_json_rgba};
use crate::oklab::{oklab_to_srgb, srgb_to_oklab};
use crate::render::{OutputFormat, encode_rgba_rect};

/// Names of all built-in 2D bivariate colormap presets exposed by `/colorMaps2d`.
pub const BIVARIATE_COLORMAP_NAMES: &[&str] = &[
    "stevens_bluegold",
    "stevens_pinkgreen",
    "joshua_tree",
    "brewer_div_seq",
    "value_uncertainty",
];

/// Cache-friendly 256x256 RGBA8 bivariate colormap LUT (256 KiB, heap-allocated behind `Arc`).
/// Indexed as `rgba_u32[y * 256 + x]` where `x` (axis 0) and `y` (axis 1) are in `0..=255`.
#[derive(Clone)]
#[repr(align(64))]
pub struct BivariateColormapLut {
    pub rgba_u32: Arc<[u32; 65536]>,
    pub all_opaque: bool,
}

impl std::fmt::Debug for BivariateColormapLut {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BivariateColormapLut")
            .field("entries", &self.rgba_u32.len())
            .field("all_opaque", &self.all_opaque)
            .finish()
    }
}

impl BivariateColormapLut {
    /// Bake an `M x N` RGBA8 grid (`2 <= M, N <= 16`, indexed `grid[y_row][x_col]` from low to high)
    /// into a 256x256 RGBA8 LUT using bilinear interpolation in `space`.
    pub fn from_grid(grid: &[Vec<[u8; 4]>], space: ColormapSpace) -> Result<Self, String> {
        let rows = grid.len();
        if !(2..=16).contains(&rows) {
            return Err(format!(
                "bivariate colormap grid height must be 2..=16 rows, got {rows}"
            ));
        }
        let cols = grid[0].len();
        if !(2..=16).contains(&cols) {
            return Err(format!(
                "bivariate colormap grid width must be 2..=16 columns, got {cols}"
            ));
        }
        for (r, row) in grid.iter().enumerate() {
            if row.len() != cols {
                return Err(format!(
                    "bivariate colormap grid row {r} has {} columns, expected {cols}",
                    row.len()
                ));
            }
        }

        let oklab_grid: Vec<Vec<[f32; 3]>> = if space == ColormapSpace::Oklab {
            grid.iter()
                .map(|row| row.iter().map(|c| srgb_to_oklab([c[0], c[1], c[2]])).collect())
                .collect()
        } else {
            Vec::new()
        };

        let mut rgba_u32: Box<[u32; 65536]> = vec![0u32; 65536]
            .into_boxed_slice()
            .try_into()
            .expect("65536 elements");
        let mut all_opaque = true;

        for y in 0..256usize {
            let v = (y as f32 / 255.0) * ((rows - 1) as f32);
            let r0 = (v.floor() as usize).min(rows - 2);
            let r1 = r0 + 1;
            let ty = (v - r0 as f32).clamp(0.0, 1.0);
            for x in 0..256usize {
                let u = (x as f32 / 255.0) * ((cols - 1) as f32);
                let c0 = (u.floor() as usize).min(cols - 2);
                let c1 = c0 + 1;
                let tx = (u - c0 as f32).clamp(0.0, 1.0);

                // Snap exact grid corners so exact hex stops round-trip without +/-1 rounding.
                let px = if (tx <= 1e-6 || tx >= 1.0 - 1e-6) && (ty <= 1e-6 || ty >= 1.0 - 1e-6) {
                    let rr = if ty >= 0.5 { r1 } else { r0 };
                    let cc = if tx >= 0.5 { c1 } else { c0 };
                    grid[rr][cc]
                } else {
                    let w00 = (1.0 - tx) * (1.0 - ty);
                    let w10 = tx * (1.0 - ty);
                    let w01 = (1.0 - tx) * ty;
                    let w11 = tx * ty;

                    let a00 = grid[r0][c0][3] as f32;
                    let a10 = grid[r0][c1][3] as f32;
                    let a01 = grid[r1][c0][3] as f32;
                    let a11 = grid[r1][c1][3] as f32;
                    let alpha = (a00 * w00 + a10 * w10 + a01 * w01 + a11 * w11)
                        .round()
                        .clamp(0.0, 255.0) as u8;

                    let rgb = match space {
                        ColormapSpace::Oklab => {
                            let l00 = oklab_grid[r0][c0];
                            let l10 = oklab_grid[r0][c1];
                            let l01 = oklab_grid[r1][c0];
                            let l11 = oklab_grid[r1][c1];
                            oklab_to_srgb([
                                l00[0] * w00 + l10[0] * w10 + l01[0] * w01 + l11[0] * w11,
                                l00[1] * w00 + l10[1] * w10 + l01[1] * w01 + l11[1] * w11,
                                l00[2] * w00 + l10[2] * w10 + l01[2] * w01 + l11[2] * w11,
                            ])
                        }
                        ColormapSpace::Srgb => {
                            let p00 = grid[r0][c0];
                            let p10 = grid[r0][c1];
                            let p01 = grid[r1][c0];
                            let p11 = grid[r1][c1];
                            let ch = |k: usize| -> u8 {
                                (p00[k] as f32 * w00
                                    + p10[k] as f32 * w10
                                    + p01[k] as f32 * w01
                                    + p11[k] as f32 * w11)
                                    .round()
                                    .clamp(0.0, 255.0) as u8
                            };
                            [ch(0), ch(1), ch(2)]
                        }
                    };
                    [rgb[0], rgb[1], rgb[2], alpha]
                };

                if px[3] < 255 {
                    all_opaque = false;
                }
                rgba_u32[y * 256 + x] = u32::from_le_bytes(px);
            }
        }

        Ok(Self {
            rgba_u32: Arc::from(rgba_u32),
            all_opaque,
        })
    }

    /// Return a new LUT with `ColorFormula` pre-folded into every non-transparent entry.
    pub fn with_color_formula(&self, cf: &ColorFormula) -> Self {
        let mut rgba_u32: Box<[u32; 65536]> = self
            .rgba_u32
            .iter()
            .map(|&word| {
                let [r, g, b, a] = word.to_le_bytes();
                if a != 0 {
                    let (nr, ng, nb) = cf.apply_rgb(r, g, b);
                    u32::from_le_bytes([nr, ng, nb, a])
                } else {
                    word
                }
            })
            .collect::<Vec<u32>>()
            .into_boxed_slice()
            .try_into()
            .expect("65536 elements");
        let _ = &mut rgba_u32;
        Self {
            rgba_u32: Arc::from(rgba_u32),
            all_opaque: self.all_opaque,
        }
    }

    #[inline(always)]
    pub fn lookup_bytes(&self, x: u8, y: u8) -> [u8; 4] {
        self.rgba_u32[(y as usize) * 256 + (x as usize)].to_le_bytes()
    }

    /// Render a cartographic 2D legend card (`width x height` RGBA8) with `y=0` at the bottom
    /// and `y=255` at the top, `x=0` at the left and `x=255` at the right.
    pub fn render_legend_rgba(&self, width: u32, height: u32) -> Vec<u8> {
        let w = width.clamp(1, 4096) as usize;
        let h = height.clamp(1, 4096) as usize;
        let denom_x = w.saturating_sub(1).max(1);
        let denom_y = h.saturating_sub(1).max(1);
        let mut rgba = vec![0u8; w * h * 4];
        for py in 0..h {
            let yi = 255usize.saturating_sub(((py * 255 + denom_y / 2) / denom_y).min(255));
            let row_off = yi * 256;
            let dst_row = py * w * 4;
            for px in 0..w {
                let xi = ((px * 255 + denom_x / 2) / denom_x).min(255);
                let bytes = self.rgba_u32[row_off + xi].to_le_bytes();
                let off = dst_row + px * 4;
                rgba[off..off + 4].copy_from_slice(&bytes);
            }
        }
        rgba
    }

    /// Encode a 2D legend card in PNG (true-color RGB8 or RGBA8), WebP, JPEG, or NPY `(4, H, W) |u1`.
    pub fn render_legend_image(&self, format: OutputFormat, width: u32, height: u32) -> Bytes {
        let w = width.clamp(1, 4096) as usize;
        let h = height.clamp(1, 4096) as usize;
        if matches!(format, OutputFormat::Npy | OutputFormat::NpyF64) {
            let denom_x = w.saturating_sub(1).max(1);
            let denom_y = h.saturating_sub(1).max(1);
            let mut dict = format!(
                "{{'descr': '|u1', 'fortran_order': False, 'shape': (4, {h}, {w}), }}"
            );
            while (10 + dict.len() + 1) % 64 != 0 {
                dict.push(' ');
            }
            dict.push('\n');
            let hlen = dict.len() as u16;
            let pixels = w * h;
            let mut out = Vec::with_capacity(10 + dict.len() + 4 * pixels);
            out.extend_from_slice(b"\x93NUMPY\x01\x00");
            out.extend_from_slice(&hlen.to_le_bytes());
            out.extend_from_slice(dict.as_bytes());
            for ch in 0..4usize {
                for py in 0..h {
                    let yi = 255usize.saturating_sub(((py * 255 + denom_y / 2) / denom_y).min(255));
                    let row_off = yi * 256;
                    for px in 0..w {
                        let xi = ((px * 255 + denom_x / 2) / denom_x).min(255);
                        out.push(self.rgba_u32[row_off + xi].to_le_bytes()[ch]);
                    }
                }
            }
            return Bytes::from(out);
        }
        let rgba = self.render_legend_rgba(w as u32, h as u32);
        encode_rgba_rect(&rgba, w as u32, h as u32, self.all_opaque, format)
    }
}

/// Built-in cartographic 2D bivariate colormap presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BivariateColormapName {
    StevensBlueGold,
    StevensPinkGreen,
    JoshuaTree,
    BrewerDivSeq,
    ValueUncertainty,
}

impl BivariateColormapName {
    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "stevens_bluegold" => Some(Self::StevensBlueGold),
            "stevens_pinkgreen" => Some(Self::StevensPinkGreen),
            "joshua_tree" => Some(Self::JoshuaTree),
            "brewer_div_seq" => Some(Self::BrewerDivSeq),
            "value_uncertainty" => Some(Self::ValueUncertainty),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::StevensBlueGold => "stevens_bluegold",
            Self::StevensPinkGreen => "stevens_pinkgreen",
            Self::JoshuaTree => "joshua_tree",
            Self::BrewerDivSeq => "brewer_div_seq",
            Self::ValueUncertainty => "value_uncertainty",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::StevensBlueGold => "Classic Stevens cyan/blue x gold/ochre 2D bivariate ramp (OKLab)",
            Self::StevensPinkGreen => "High-contrast magenta/pink x forest/teal 2D bivariate ramp (OKLab)",
            Self::JoshuaTree => "Joshua Stevens / Esri desert-sage x terracotta 2D bivariate ramp (OKLab)",
            Self::BrewerDivSeq => "Diverging x sequential 2D bivariate ramp for anomaly x magnitude (OKLab)",
            Self::ValueUncertainty => "Value-Suppressing Uncertainty Palette (VSUP): hue value x OKLab desaturation + alpha fade",
        }
    }

    /// Control grid stops (low-Y row to high-Y row, low-X col to high-X col) for JSON metadata.
    pub fn stops_hex(self) -> Vec<Vec<&'static str>> {
        match self {
            Self::StevensBlueGold => vec![
                vec!["#e8e8e8", "#e6d285", "#d9a426"],
                vec!["#9cd6e3", "#8fb8a8", "#7d8f52"],
                vec!["#3c9ec9", "#36728c", "#2b4b5c"],
            ],
            Self::StevensPinkGreen => vec![
                vec!["#e8e8e8", "#e59ec6", "#c93b8b"],
                vec!["#88cbb2", "#908aa8", "#7b3b75"],
                vec!["#1e8468", "#2d5866", "#3b254f"],
            ],
            Self::JoshuaTree => vec![
                vec!["#e8e8e8", "#b8d6be", "#73ae80"],
                vec!["#dfaa8c", "#a89f86", "#667f5e"],
                vec!["#c8643c", "#8e513a", "#47352b"],
            ],
            Self::BrewerDivSeq => vec![
                vec!["#d1e5f0", "#f7f7f7", "#fddbc7"],
                vec!["#67a9cf", "#d9d9d9", "#ef8a62"],
                vec!["#2166ac", "#525252", "#b2182b"],
            ],
            Self::ValueUncertainty => vec![
                vec!["#2c3e9eff", "#1b78a8ff", "#21a884ff", "#a5cf3eff", "#f7d026ff"],
                vec!["#6e789ecc", "#678fa4cc", "#6aa898cc", "#a5bc77cc", "#d3be69cc"],
                vec!["#99999930", "#99999930", "#99999930", "#99999930", "#99999930"],
            ],
        }
    }

    pub fn lut(self) -> &'static Arc<BivariateColormapLut> {
        match self {
            Self::StevensBlueGold => {
                static LUT: OnceLock<Arc<BivariateColormapLut>> = OnceLock::new();
                LUT.get_or_init(|| Arc::new(bake_hex_grid(&self.stops_hex())))
            }
            Self::StevensPinkGreen => {
                static LUT: OnceLock<Arc<BivariateColormapLut>> = OnceLock::new();
                LUT.get_or_init(|| Arc::new(bake_hex_grid(&self.stops_hex())))
            }
            Self::JoshuaTree => {
                static LUT: OnceLock<Arc<BivariateColormapLut>> = OnceLock::new();
                LUT.get_or_init(|| Arc::new(bake_hex_grid(&self.stops_hex())))
            }
            Self::BrewerDivSeq => {
                static LUT: OnceLock<Arc<BivariateColormapLut>> = OnceLock::new();
                LUT.get_or_init(|| Arc::new(bake_hex_grid(&self.stops_hex())))
            }
            Self::ValueUncertainty => {
                static LUT: OnceLock<Arc<BivariateColormapLut>> = OnceLock::new();
                LUT.get_or_init(|| Arc::new(bake_value_uncertainty()))
            }
        }
    }
}

fn parse_hex_literal(s: &str) -> [u8; 4] {
    let hex = s.trim().strip_prefix('#').unwrap_or(s.trim());
    let r = u8::from_str_radix(&hex[0..2], 16).unwrap_or(0);
    let g = u8::from_str_radix(&hex[2..4], 16).unwrap_or(0);
    let b = u8::from_str_radix(&hex[4..6], 16).unwrap_or(0);
    let a = if hex.len() == 8 {
        u8::from_str_radix(&hex[6..8], 16).unwrap_or(255)
    } else {
        255
    };
    [r, g, b, a]
}

fn bake_hex_grid(rows: &[Vec<&'static str>]) -> BivariateColormapLut {
    let grid: Vec<Vec<[u8; 4]>> = rows
        .iter()
        .map(|row| row.iter().map(|s| parse_hex_literal(s)).collect())
        .collect();
    BivariateColormapLut::from_grid(&grid, ColormapSpace::Oklab)
        .expect("built-in bivariate colormap preset must be valid")
}

/// VSUP-style Value-Suppressing Uncertainty Palette:
/// X encodes value along a perceptual 5-stop OKLab hue ramp;
/// Y encodes uncertainty via progressive OKLab chroma desaturation toward neutral + smooth alpha fade.
fn bake_value_uncertainty() -> BivariateColormapLut {
    let x_stops: [[u8; 3]; 5] = [
        [0x2c, 0x3e, 0x9e],
        [0x1b, 0x78, 0xa8],
        [0x21, 0xa8, 0x84],
        [0xa5, 0xcf, 0x3e],
        [0xf7, 0xd0, 0x26],
    ];
    let x_labs: [[f32; 3]; 5] = x_stops.map(srgb_to_oklab);
    let neutral_l = 0.68f32;

    let mut rgba_u32: Box<[u32; 65536]> = vec![0u32; 65536]
        .into_boxed_slice()
        .try_into()
        .expect("65536 elements");
    for y in 0..256usize {
        let u = (y as f32) / 255.0;
        let chroma_scale = (1.0 - 0.88 * u.powf(0.9)).clamp(0.0, 1.0);
        let l_pull = 0.55 * u;
        let alpha = (255.0 - 207.0 * u).round().clamp(48.0, 255.0) as u8;
        for x in 0..256usize {
            let pos = (x as f32 / 255.0) * 4.0;
            let i0 = (pos.floor() as usize).min(3);
            let i1 = i0 + 1;
            let tx = (pos - i0 as f32).clamp(0.0, 1.0);
            let l_base = x_labs[i0][0] + tx * (x_labs[i1][0] - x_labs[i0][0]);
            let a_base = x_labs[i0][1] + tx * (x_labs[i1][1] - x_labs[i0][1]);
            let b_base = x_labs[i0][2] + tx * (x_labs[i1][2] - x_labs[i0][2]);

            let l_out = l_base * (1.0 - l_pull) + neutral_l * l_pull;
            let rgb = oklab_to_srgb([l_out, a_base * chroma_scale, b_base * chroma_scale]);
            rgba_u32[y * 256 + x] = u32::from_le_bytes([rgb[0], rgb[1], rgb[2], alpha]);
        }
    }
    BivariateColormapLut {
        rgba_u32: Arc::from(rgba_u32),
        all_opaque: false,
    }
}

/// Parser & resolver for `colormap_2d` preset names and custom `N x M` JSON grids.
pub struct BivariateColormap;

impl BivariateColormap {
    /// Parse a custom JSON 2D grid (`[[c00, c01, ...], [c10, c11, ...]]` or
    /// `{"grid": [[...]], "space": "oklab"|"srgb"}`) and bake it to 256x256 RGBA8.
    pub fn from_json_str(
        json_str: &str,
        default_space: ColormapSpace,
    ) -> Result<BivariateColormapLut, String> {
        let val: serde_json::Value = serde_json::from_str(json_str)
            .map_err(|e| format!("invalid colormap_2d JSON: {e}"))?;
        let (rows_val, eff_space) = if let Some(arr) = val.as_array() {
            (arr, default_space)
        } else if let Some(obj) = val.as_object() {
            let grid_val = obj
                .get("grid")
                .and_then(|v| v.as_array())
                .ok_or_else(|| {
                    "colormap_2d JSON object must contain a 'grid' 2D array".to_string()
                })?;
            let space = if let Some(sp) = obj.get("space") {
                let s = sp
                    .as_str()
                    .ok_or_else(|| "colormap_2d 'space' must be 'oklab' or 'srgb'".to_string())?;
                ColormapSpace::from_str_opt(s).ok_or_else(|| {
                    format!("unsupported colormap_2d space '{s}' (expected 'oklab' or 'srgb')")
                })?
            } else {
                default_space
            };
            (grid_val, space)
        } else {
            return Err(
                "colormap_2d JSON must be a 2D color array [[...]] or {\"grid\": [[...]], \"space\": \"oklab\"|\"srgb\"}"
                    .to_string(),
            );
        };

        let mut grid: Vec<Vec<[u8; 4]>> = Vec::with_capacity(rows_val.len());
        for (r, row_v) in rows_val.iter().enumerate() {
            let row_arr = row_v.as_array().ok_or_else(|| {
                format!("colormap_2d grid row {r} must be an array of colors")
            })?;
            let mut row = Vec::with_capacity(row_arr.len());
            for (c, cell_v) in row_arr.iter().enumerate() {
                let rgba = parse_json_rgba(cell_v).ok_or_else(|| {
                    format!("colormap_2d grid[{r}][{c}] must be [r,g,b(,a)] or #rrggbb(aa)")
                })?;
                row.push(rgba);
            }
            grid.push(row);
        }
        BivariateColormapLut::from_grid(&grid, eff_space)
    }

    /// Resolve a `colormap_2d` query value (either a built-in preset name or custom JSON grid).
    pub fn resolve(
        spec: &str,
        space_override: Option<ColormapSpace>,
    ) -> Result<Arc<BivariateColormapLut>, String> {
        let trimmed = spec.trim();
        if trimmed.starts_with('[') || trimmed.starts_with('{') {
            let lut = Self::from_json_str(trimmed, space_override.unwrap_or(ColormapSpace::Oklab))?;
            Ok(Arc::new(lut))
        } else if let Some(preset) = BivariateColormapName::from_str_opt(trimmed) {
            Ok(Arc::clone(preset.lut()))
        } else {
            Err(format!(
                "unknown 2D colormap '{trimmed}' (supported: {}; or pass a 2D JSON grid)",
                BIVARIATE_COLORMAP_NAMES.join(", ")
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_presets_bake_cleanly_and_vsup_preserves_alpha() {
        for name in BIVARIATE_COLORMAP_NAMES {
            let preset = BivariateColormapName::from_str_opt(name).expect(name);
            assert_eq!(preset.as_str(), *name);
            let lut = preset.lut();
            assert_eq!(lut.rgba_u32.len(), 65536);
            if preset == BivariateColormapName::ValueUncertainty {
                assert!(!lut.all_opaque);
                assert_eq!(lut.lookup_bytes(128, 0)[3], 255);
                let high_u = lut.lookup_bytes(128, 255);
                assert!(high_u[3] > 0 && high_u[3] < 255, "VSUP high-Y alpha={}", high_u[3]);
                // High-Y uncertainty must desaturate chroma in OKLab compared to Y=0.
                let low_u = lut.lookup_bytes(128, 0);
                let lab_lo = srgb_to_oklab([low_u[0], low_u[1], low_u[2]]);
                let lab_hi = srgb_to_oklab([high_u[0], high_u[1], high_u[2]]);
                let chroma_lo = (lab_lo[1] * lab_lo[1] + lab_lo[2] * lab_lo[2]).sqrt();
                let chroma_hi = (lab_hi[1] * lab_hi[1] + lab_hi[2] * lab_hi[2]).sqrt();
                assert!(chroma_hi < chroma_lo * 0.3, "chroma should desaturate: {chroma_lo} -> {chroma_hi}");
            } else {
                assert!(lut.all_opaque, "{name} should be all-opaque");
            }
        }
    }

    #[test]
    fn custom_json_grid_validates_bounds_and_interpolates_corners() {
        let json = r##"[["#0000ff","#00ff00"],["#ff0000","#ffffff"]]"##;
        let lut = BivariateColormap::from_json_str(json, ColormapSpace::Oklab).unwrap();
        assert!(lut.all_opaque);
        assert_eq!(lut.lookup_bytes(0, 0), [0, 0, 255, 255]);
        assert_eq!(lut.lookup_bytes(255, 0), [0, 255, 0, 255]);
        assert_eq!(lut.lookup_bytes(0, 255), [255, 0, 0, 255]);
        assert_eq!(lut.lookup_bytes(255, 255), [255, 255, 255, 255]);

        // Legend card puts y=0 at bottom (py = h-1) and y=255 at top (py = 0).
        let rgba = lut.render_legend_rgba(256, 256);
        assert_eq!(&rgba[0..4], &[255, 0, 0, 255]); // top-left = (0, 255)
        assert_eq!(&rgba[(255 * 256) * 4..(255 * 256) * 4 + 4], &[0, 0, 255, 255]); // bottom-left = (0, 0)

        // Reject 1x2 and ragged grids.
        assert!(BivariateColormap::from_json_str(r##"[["#000000","#ffffff"]]"##, ColormapSpace::Oklab).is_err());
        assert!(BivariateColormap::from_json_str(r##"[["#000000","#ffffff"],["#ff0000"]]"##, ColormapSpace::Oklab).is_err());
    }
}
