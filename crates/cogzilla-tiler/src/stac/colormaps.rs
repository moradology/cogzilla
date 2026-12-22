//! ColorMap discovery JSON and swatch image rendering (`/colorMaps`, `/colorMaps/{id}`).

use bytes::Bytes;
use cogzilla_kernel::png_fast::{encode_filtered_png, filter_sub_rgb_row};

use crate::encode::encode_rgba_output;
use crate::error::TilerError;

pub const AVAILABLE_COLORMAPS: &[&str] = &[
    "gray", "viridis", "magma", "plasma", "inferno", "turbo", "terrain", "coolwarm", "rdylgn",
    "ndvi",
];

pub fn get_colormap_json(id: &str) -> Result<serde_json::Value, TilerError> {
    let cm =
        cogzilla_kernel::parse_catalog_name(id).ok_or_else(|| TilerError::unknown_colormap(id))?;
    let lut = cm.lut();
    let mut map = serde_json::Map::with_capacity(256);
    for i in 0..256 {
        let [r, g, b, a] = lut.rgba_u32()[i].to_le_bytes();
        map.insert(i.to_string(), serde_json::json!([r, g, b, a]));
    }
    Ok(serde_json::Value::Object(map))
}

pub fn get_colormap_png(
    id: &str,
    vertical: bool,
    width: Option<u32>,
    height: Option<u32>,
) -> Result<Bytes, TilerError> {
    let cm =
        cogzilla_kernel::parse_catalog_name(id).ok_or_else(|| TilerError::unknown_colormap(id))?;
    let lut = cm.lut();
    let (def_w, def_h) = if vertical {
        (20u32, 256u32)
    } else {
        (256u32, 20u32)
    };
    let w = width.unwrap_or(def_w).clamp(1, 4096) as usize;
    let h = height.unwrap_or(def_h).clamp(1, 4096) as usize;
    let stride = 1 + w * 3;
    let mut filtered = vec![0u8; h * stride];
    let mut row = vec![0u8; w * 3];
    if vertical {
        let denom = (h.saturating_sub(1)).max(1);
        for y in 0..h {
            let c = lut.rgb_table()[((y * 255 + denom / 2) / denom).min(255)];
            for x in 0..w {
                row[x * 3..x * 3 + 3].copy_from_slice(&c);
            }
            filter_sub_rgb_row(&row, &mut filtered[y * stride..(y + 1) * stride]);
        }
    } else {
        let denom = (w.saturating_sub(1)).max(1);
        for x in 0..w {
            let c = lut.rgb_table()[((x * 255 + denom / 2) / denom).min(255)];
            row[x * 3..x * 3 + 3].copy_from_slice(&c);
        }
        for y in 0..h {
            filter_sub_rgb_row(&row, &mut filtered[y * stride..(y + 1) * stride]);
        }
    }
    Ok(encode_filtered_png(w as u32, h as u32, 2, &filtered))
}

pub fn get_colormap_image(
    id: &str,
    format: cogzilla_kernel::OutputFormat,
    vertical: bool,
    width: Option<u32>,
    height: Option<u32>,
) -> Result<Bytes, TilerError> {
    if matches!(format, cogzilla_kernel::OutputFormat::Png) {
        return get_colormap_png(id, vertical, width, height);
    }
    let cm =
        cogzilla_kernel::parse_catalog_name(id).ok_or_else(|| TilerError::unknown_colormap(id))?;
    let lut = cm.lut();
    let (def_w, def_h) = if vertical {
        (20u32, 256u32)
    } else {
        (256u32, 20u32)
    };
    let w = width.unwrap_or(def_w).clamp(1, 4096) as usize;
    let h = height.unwrap_or(def_h).clamp(1, 4096) as usize;
    let denom = if vertical { h } else { w }.saturating_sub(1).max(1);
    if matches!(format, cogzilla_kernel::OutputFormat::Npy) {
        let mut out = cogzilla_kernel::encode_npy_header("|u1", &[4, h, w]);
        out.reserve_exact(4 * w * h);
        for ch in 0..4usize {
            for y in 0..h {
                for x in 0..w {
                    let pos = if vertical { y } else { x };
                    let idx = ((pos * 255 + denom / 2) / denom).min(255);
                    out.push(lut.rgba_u32()[idx].to_le_bytes()[ch]);
                }
            }
        }
        return Ok(Bytes::from(out));
    }
    let mut rgba = vec![0u8; w * h * 4];
    for y in 0..h {
        let row_off = y * w * 4;
        for x in 0..w {
            let pos = if vertical { y } else { x };
            let idx = ((pos * 255 + denom / 2) / denom).min(255);
            rgba[row_off + x * 4..row_off + x * 4 + 4]
                .copy_from_slice(&lut.rgba_u32()[idx].to_le_bytes());
        }
    }
    Ok(encode_rgba_output(w, h, &rgba, format, false))
}
