use std::collections::HashMap;
use std::sync::OnceLock;

/// Interpolation color space for continuous linear and 2D bivariate colormap ramps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColormapSpace {
    #[default]
    Srgb,
    Oklab,
}

impl ColormapSpace {
    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "srgb" => Some(Self::Srgb),
            "oklab" => Some(Self::Oklab),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Srgb => "srgb",
            Self::Oklab => "oklab",
        }
    }
}

/// Parse a TiTiler JSON color value: `[r, g, b]` / `[r, g, b, a]` or `"#rrggbb"` / `"#rrggbbaa"`.
pub(crate) fn parse_json_rgba(v: &serde_json::Value) -> Option<[u8; 4]> {
    if let Some(arr) = v.as_array() {
        if arr.len() >= 3 {
            let r = arr[0].as_u64().unwrap_or(0).min(255) as u8;
            let g = arr[1].as_u64().unwrap_or(0).min(255) as u8;
            let b = arr[2].as_u64().unwrap_or(0).min(255) as u8;
            let a = arr.get(3).and_then(|x| x.as_u64()).unwrap_or(255).min(255) as u8;
            return Some([r, g, b, a]);
        }
    } else if let Some(s) = v.as_str() {
        let hex = s.trim().strip_prefix('#').unwrap_or(s.trim());
        if (hex.len() == 6 || hex.len() == 8) && hex.is_ascii()
            && let (Ok(r), Ok(g), Ok(b)) = (
                u8::from_str_radix(&hex[0..2], 16),
                u8::from_str_radix(&hex[2..4], 16),
                u8::from_str_radix(&hex[4..6], 16),
            ) {
                let a = if hex.len() == 8 {
                    u8::from_str_radix(&hex[6..8], 16).unwrap_or(255)
                } else {
                    255
                };
                return Some([r, g, b, a]);
            }
    }
    None
}

/// Custom TiTiler JSON `?colormap=` supporting discrete class maps (`{"10": [r,g,b,a], ...}`),
/// linear continuous ramps (`?colormap_type=linear&colormap={"0":"#0000ff","255":"#ff0000"}`),
/// and interval colormaps (`[[[min, max], [r,g,b,a]], ...]`).
#[derive(Clone)]
pub enum CustomColormap {
    Discrete {
        lut: Box<ColormapLut>,
        extra: HashMap<i64, [u8; 4]>,
        /// When true (`?rescale=` was NOT explicitly supplied), look up raw integer values directly
        /// instead of rescaling by the dtype range (fixes classified `Uint16`/`Int16`/`Float32` COGs).
        direct_lookup: bool,
    },
    Linear {
        /// Sorted `(stop_value, [r, g, b, a])` control points.
        stops: Vec<(f32, [u8; 4])>,
        space: ColormapSpace,
        /// Pre-baked 256-entry LUT when `!direct_lookup` (`?rescale=` was supplied).
        lut: Option<Box<ColormapLut>>,
        direct_lookup: bool,
    },
    Intervals {
        intervals: Vec<(f32, f32, [u8; 4])>,
        direct_lookup: bool,
    },
}

impl CustomColormap {
    /// Build a direct-lookup discrete colormap from an embedded TIFF Tag 320 RGBA palette.
    pub fn from_rgba_palette(entries: &[[u8; 4]]) -> Self {
        let mut rgba_u32 = [0u32; 256];
        let mut rgb = [[0u8; 3]; 256];
        let mut extra = HashMap::new();
        for (idx, &[r, g, b, a]) in entries.iter().enumerate() {
            if idx < 256 {
                rgb[idx] = [r, g, b];
                rgba_u32[idx] = u32::from_le_bytes([r, g, b, a]);
            } else {
                extra.insert(idx as i64, [r, g, b, a]);
            }
        }
        Self::Discrete {
            lut: Box::new(ColormapLut::new(rgba_u32, rgb)),
            extra,
            direct_lookup: true,
        }
    }

    /// Parse a TiTiler custom JSON colormap (object for discrete classes, array for intervals).
    pub fn from_json_str(json_str: &str, rescale_explicit: bool) -> Result<Self, String> {
        Self::from_json_str_with_type(json_str, rescale_explicit, false)
    }

    /// Parse a TiTiler custom JSON colormap with optional `colormap_type=linear` interpolation.
    pub fn from_json_str_with_type(
        json_str: &str,
        rescale_explicit: bool,
        linear: bool,
    ) -> Result<Self, String> {
        Self::from_json_str_with_type_and_space(json_str, rescale_explicit, linear, ColormapSpace::Srgb)
    }

    /// Parse a TiTiler custom JSON colormap with optional `colormap_type=linear` and
    /// interpolation color space (`Srgb` or `Oklab`). Rescaled linear ramps are pre-baked into a
    /// 256-entry `ColormapLut` at parse time so CPU and GPU share the `O(1)` lookup path.
    pub fn from_json_str_with_type_and_space(
        json_str: &str,
        rescale_explicit: bool,
        linear: bool,
        space: ColormapSpace,
    ) -> Result<Self, String> {
        let val: serde_json::Value =
            serde_json::from_str(json_str).map_err(|e| format!("invalid colormap JSON: {e}"))?;
        if let Some(obj) = val.as_object() {
            if linear {
                let mut stops: Vec<(f32, [u8; 4])> = Vec::with_capacity(obj.len());
                for (k, v) in obj {
                    let Ok(key) = k.trim().parse::<f32>() else {
                        continue;
                    };
                    if !key.is_finite() {
                        continue;
                    }
                    let Some(rgba) = parse_json_rgba(v) else {
                        continue;
                    };
                    stops.push((key, rgba));
                }
                if stops.is_empty() {
                    return Err("linear colormap JSON must contain at least one numeric stop".to_string());
                }
                stops.sort_by(|a, b| a.0.total_cmp(&b.0));
                stops.dedup_by(|a, b| a.0 == b.0);
                let direct_lookup = !rescale_explicit;
                let lut = if !direct_lookup {
                    let mut rgba_u32 = [0u32; 256];
                    let mut rgb = [[0u8; 3]; 256];
                    for i in 0..256 {
                        let c = eval_linear_stops(&stops, i as f32, space);
                        rgb[i] = [c[0], c[1], c[2]];
                        rgba_u32[i] = u32::from_le_bytes(c);
                    }
                    Some(Box::new(ColormapLut::new(rgba_u32, rgb)))
                } else {
                    None
                };
                return Ok(Self::Linear {
                    stops,
                    space,
                    lut,
                    direct_lookup,
                });
            }
            let mut rgba_u32 = [0u32; 256];
            let mut rgb = [[0u8; 3]; 256];
            let mut extra = HashMap::new();
            for (k, v) in obj {
                let Ok(key) = k.trim().parse::<i64>() else {
                    continue;
                };
                let Some([r, g, b, a]) = parse_json_rgba(v) else {
                    continue;
                };
                if (0..=255).contains(&key) {
                    let idx = key as usize;
                    rgb[idx] = [r, g, b];
                    rgba_u32[idx] = u32::from_le_bytes([r, g, b, a]);
                } else {
                    extra.insert(key, [r, g, b, a]);
                }
            }
            Ok(Self::Discrete {
                lut: Box::new(ColormapLut::new(rgba_u32, rgb)),
                extra,
                direct_lookup: !rescale_explicit,
            })
        } else if let Some(arr) = val.as_array() {
            let mut intervals = Vec::with_capacity(arr.len());
            for item in arr {
                let pair = item.as_array().ok_or_else(|| {
                    "interval colormap entries must be [[min, max], color]".to_string()
                })?;
                if pair.len() != 2 {
                    return Err("interval colormap entries must be [[min, max], color]".to_string());
                }
                let bounds = pair[0].as_array().ok_or_else(|| {
                    "interval colormap bounds must be [min, max]".to_string()
                })?;
                if bounds.len() != 2 {
                    return Err("interval colormap bounds must be [min, max]".to_string());
                }
                let lo = bounds[0]
                    .as_f64()
                    .ok_or_else(|| "interval min must be a number".to_string())?
                    as f32;
                let hi = bounds[1]
                    .as_f64()
                    .ok_or_else(|| "interval max must be a number".to_string())?
                    as f32;
                let color = parse_json_rgba(&pair[1]).ok_or_else(|| {
                    "interval color must be [r,g,b(,a)] or #rrggbb(aa)".to_string()
                })?;
                intervals.push((lo, hi, color));
            }
            Ok(Self::Intervals {
                intervals,
                direct_lookup: !rescale_explicit,
            })
        } else {
            Err(
                "colormap JSON must be an object {idx: color} or interval array [[[min,max], color], ...]"
                    .to_string(),
            )
        }
    }

    /// True when this colormap indexes raw (unrescaled) pixel values directly.
    #[inline(always)]
    pub fn uses_direct_lookup(&self) -> bool {
        match self {
            Self::Discrete { direct_lookup, .. }
            | Self::Linear { direct_lookup, .. }
            | Self::Intervals { direct_lookup, .. } => *direct_lookup,
        }
    }

    /// Map a finite pixel value `v` to `[r, g, b, a]`.
    #[inline(always)]
    pub fn lookup(&self, v: f32, rescale_min: f32, inv_range: f32) -> [u8; 4] {
        match self {
            Self::Discrete {
                lut,
                extra,
                direct_lookup,
            } => {
                if *direct_lookup {
                    let key = v.round() as i64;
                    if (0..=255).contains(&key) {
                        lut.rgba_u32[key as usize].to_le_bytes()
                    } else {
                        extra.get(&key).copied().unwrap_or([0, 0, 0, 0])
                    }
                } else {
                    let idx = ((v - rescale_min) * inv_range).clamp(0.0, 255.0) as usize;
                    lut.rgba_u32[idx].to_le_bytes()
                }
            }
            Self::Linear {
                stops,
                space,
                lut,
                direct_lookup,
            } => {
                if let Some(lut) = lut {
                    let idx = ((v - rescale_min) * inv_range).clamp(0.0, 255.0) as usize;
                    return lut.rgba_u32[idx].to_le_bytes();
                }
                let x = if *direct_lookup {
                    v
                } else {
                    ((v - rescale_min) * inv_range).clamp(0.0, 255.0)
                };
                eval_linear_stops(stops, x, *space)
            }
            Self::Intervals {
                intervals,
                direct_lookup,
            } => {
                let x = if *direct_lookup {
                    v
                } else {
                    ((v - rescale_min) * inv_range).clamp(0.0, 255.0)
                };
                for &(lo, hi, rgba) in intervals {
                    if x >= lo && x < hi {
                        return rgba;
                    }
                }
                [0, 0, 0, 0]
            }
        }
    }
}

#[inline]
fn eval_linear_stops(stops: &[(f32, [u8; 4])], x: f32, space: ColormapSpace) -> [u8; 4] {
    if stops.is_empty() {
        return [0, 0, 0, 0];
    }
    if x <= stops[0].0 {
        return stops[0].1;
    }
    let last = stops.len() - 1;
    if x >= stops[last].0 {
        return stops[last].1;
    }
    let hi_idx = stops.partition_point(|&(k, _)| k < x);
    if hi_idx == 0 {
        return stops[0].1;
    }
    let (k0, c0) = stops[hi_idx - 1];
    let (k1, c1) = stops[hi_idx];
    let span = k1 - k0;
    if span <= 0.0 {
        return c1;
    }
    let t = ((x - k0) / span).clamp(0.0, 1.0);
    match space {
        ColormapSpace::Oklab => crate::oklab::lerp_oklab_rgba(c0, c1, t),
        ColormapSpace::Srgb => {
            let lerp = |a: u8, b: u8| -> u8 {
                (a as f32 + t * (b as f32 - a as f32))
                    .round()
                    .clamp(0.0, 255.0) as u8
            };
            [
                lerp(c0[0], c1[0]),
                lerp(c0[1], c1[1]),
                lerp(c0[2], c1[2]),
                lerp(c0[3], c1[3]),
            ]
        }
    }
}

/// L1-resident 256-entry colormap LUT in both RGBA8 (`[u32; 256]`) and opaque RGB8 (`[[u8; 3]; 256]`).
#[derive(Clone)]
#[repr(align(64))]
pub struct ColormapLut {
    pub rgba_u32: [u32; 256],
    pub rgb: [[u8; 3]; 256],
    /// The palette of a palette PNG with empty pixels: index 0 is transparent and the 256
    /// entries share the other 255. Entry `nodata_merged` shares the index of the entry before
    /// it, the one nearest it in colour, so the picture is exact for the colour maps that
    /// repeat a colour next to itself and, for the rest, one entry is drawn with its
    /// neighbour's colour (one step of one channel for most maps). `nodata_index` places a
    /// byte value.
    pub(crate) nodata_plte: [u8; 768],
    pub(crate) nodata_merged: u8,
}

/// Where a byte value (rio-tiler's `rescale_u8`) goes in `ColormapLut::nodata_plte`: as
/// arithmetic, not a table, so the loops that call it stay vectorised.
#[inline(always)]
pub(crate) fn nodata_index(v: u8, merged: u8) -> u8 {
    v + u8::from(v < merged)
}

impl ColormapLut {
    pub fn new(rgba_u32: [u32; 256], rgb: [[u8; 3]; 256]) -> Self {
        let step = |i: usize| -> u32 {
            (0..3).map(|k| u32::from(rgb[i - 1][k].abs_diff(rgb[i][k])).pow(2)).sum()
        };
        let nodata_merged = (1..256).min_by_key(|i| step(*i)).unwrap_or(1) as u8;
        let mut nodata_plte = [0u8; 768];
        for v in (0..=255u8).filter(|v| *v != nodata_merged) {
            let at = usize::from(nodata_index(v, nodata_merged)) * 3;
            nodata_plte[at..at + 3].copy_from_slice(&rgb[usize::from(v)]);
        }
        Self { rgba_u32, rgb, nodata_plte, nodata_merged }
    }

    pub fn from_rgb_table(rgb: [[u8; 3]; 256]) -> Self {
        let mut rgba_u32 = [0u32; 256];
        for i in 0..256 {
            let c = rgb[i];
            rgba_u32[i] = u32::from_le_bytes([c[0], c[1], c[2], 255]);
        }
        Self::new(rgba_u32, rgb)
    }

    /// Parse TiTiler custom JSON colormap `{"0":[r,g,b,a], "128":"#rrggbb", ...}`.
    pub fn from_json_str(json_str: &str) -> Result<Self, String> {
        let val: serde_json::Value =
            serde_json::from_str(json_str).map_err(|e| format!("invalid colormap JSON: {e}"))?;
        let obj = val
            .as_object()
            .ok_or_else(|| "colormap JSON must be an object mapping index -> [r,g,b(,a)] or #rrggbb(aa)".to_string())?;
        let mut rgba_u32 = [0u32; 256];
        let mut rgb = [[0u8; 3]; 256];
        for (k, v) in obj {
            let Ok(idx) = k.parse::<usize>() else {
                continue;
            };
            if idx >= 256 {
                continue;
            }
            if let Some(arr) = v.as_array() {
                if arr.len() >= 3 {
                    let r = arr[0].as_u64().unwrap_or(0).min(255) as u8;
                    let g = arr[1].as_u64().unwrap_or(0).min(255) as u8;
                    let b = arr[2].as_u64().unwrap_or(0).min(255) as u8;
                    let a = arr.get(3).and_then(|x| x.as_u64()).unwrap_or(255).min(255) as u8;
                    rgb[idx] = [r, g, b];
                    rgba_u32[idx] = u32::from_le_bytes([r, g, b, a]);
                }
            } else if let Some(s) = v.as_str() {
                let hex = s.trim().strip_prefix('#').unwrap_or(s.trim());
                if (hex.len() == 6 || hex.len() == 8) && hex.is_ascii()
                    && let (Ok(r), Ok(g), Ok(b)) = (
                        u8::from_str_radix(&hex[0..2], 16),
                        u8::from_str_radix(&hex[2..4], 16),
                        u8::from_str_radix(&hex[4..6], 16),
                    ) {
                        let a = if hex.len() == 8 {
                            u8::from_str_radix(&hex[6..8], 16).unwrap_or(255)
                        } else {
                            255
                        };
                        rgb[idx] = [r, g, b];
                        rgba_u32[idx] = u32::from_le_bytes([r, g, b, a]);
                    }
            }
        }
        Ok(Self::new(rgba_u32, rgb))
    }
}

const fn identity_grayscale_rgb() -> [[u8; 3]; 256] {
    let mut table = [[0u8; 3]; 256];
    let mut i = 0usize;
    while i < 256 {
        let v = i as u8;
        table[i] = [v, v, v];
        i += 1;
    }
    table
}

/// Spellings not present in `rio-tiler`'s 211-entry catalog that alias an existing catalog ramp.
const ALIASES: &[(&str, &str)] = &[
    ("grey", "gray"),
    ("grayscale", "gray"),
    ("ndvi", "rdylgn"),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ColormapName {
    /// Identity 0..=255 grayscale ramp used when a single-band raster is drawn without a
    /// colormap (distinct from matplotlib's `gray` in the catalog, which rounds 24 entries by 1).
    Grayscale,
    /// Index into the full 211-entry `rio-tiler` colormap catalog (`COLORMAP_CATALOG_NAMES`).
    Catalog(u16),
}

impl ColormapName {
    /// Named catalog constants so internal defaults and explicit `?colormap_name=` requests
    /// resolve to the exact same `Catalog(idx)` entry and LUT bytes.
    #[allow(non_upper_case_globals)]
    pub const Viridis: Self = Self::Catalog(crate::colormap_catalog::lookup_catalog_index_const("viridis"));
    #[allow(non_upper_case_globals)]
    pub const Magma: Self = Self::Catalog(crate::colormap_catalog::lookup_catalog_index_const("magma"));
    #[allow(non_upper_case_globals)]
    pub const Plasma: Self = Self::Catalog(crate::colormap_catalog::lookup_catalog_index_const("plasma"));
    #[allow(non_upper_case_globals)]
    pub const Inferno: Self = Self::Catalog(crate::colormap_catalog::lookup_catalog_index_const("inferno"));
    #[allow(non_upper_case_globals)]
    pub const Turbo: Self = Self::Catalog(crate::colormap_catalog::lookup_catalog_index_const("turbo"));
    #[allow(non_upper_case_globals)]
    pub const Terrain: Self = Self::Catalog(crate::colormap_catalog::lookup_catalog_index_const("terrain"));
    #[allow(non_upper_case_globals)]
    pub const Coolwarm: Self = Self::Catalog(crate::colormap_catalog::lookup_catalog_index_const("coolwarm"));
    #[allow(non_upper_case_globals)]
    pub const Ndvi: Self = Self::Catalog(crate::colormap_catalog::lookup_catalog_index_const("rdylgn"));

    pub fn from_str_opt(s: &str) -> Option<Self> {
        let lower = s.to_ascii_lowercase();
        let canonical = ALIASES
            .iter()
            .find_map(|&(alias, target)| (alias == lower).then_some(target))
            .unwrap_or(lower.as_str());
        crate::colormap_catalog::lookup_catalog_index(canonical).map(Self::Catalog)
    }

    pub fn lut(self) -> &'static ColormapLut {
        match self {
            Self::Catalog(idx) => crate::colormap_catalog::catalog_lut(idx),
            Self::Grayscale => {
                static LUT: OnceLock<ColormapLut> = OnceLock::new();
                LUT.get_or_init(|| ColormapLut::from_rgb_table(identity_grayscale_rgb()))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_band_with_no_colour_map_is_drawn_as_its_own_byte() {
        let lut = ColormapName::Grayscale.lut();
        for level in 0..=255u8 {
            assert_eq!(lut.rgb[usize::from(level)], [level; 3], "grey {level}");
            assert_eq!(lut.rgba_u32[usize::from(level)], u32::from_le_bytes([level, level, level, 255]), "grey {level}");
        }
        // The colour map TiTiler calls `gray` is another table, matplotlib's, and stays so.
        let named = ColormapName::from_str_opt("gray").expect("a colour map called gray");
        assert_ne!(named, ColormapName::Grayscale);
        assert_eq!(named.lut().rgb[33], [32; 3]);
    }

    #[test]
    fn named_constants_and_aliases_resolve_to_single_catalog_table() {
        for (name, constant) in [
            ("viridis", ColormapName::Viridis),
            ("magma", ColormapName::Magma),
            ("plasma", ColormapName::Plasma),
            ("inferno", ColormapName::Inferno),
            ("turbo", ColormapName::Turbo),
            ("terrain", ColormapName::Terrain),
            ("coolwarm", ColormapName::Coolwarm),
            ("rdylgn", ColormapName::Ndvi),
            ("ndvi", ColormapName::Ndvi),
        ] {
            let parsed = ColormapName::from_str_opt(name).expect(name);
            assert_eq!(parsed, constant, "{name} should resolve to identical Catalog variant");
            assert_eq!(parsed.lut().rgb, constant.lut().rgb, "{name} LUT bytes");
        }
        // gray, grey, and grayscale are all aliases for matplotlib's `gray` in the catalog.
        let gray = ColormapName::from_str_opt("gray").unwrap();
        assert_eq!(ColormapName::from_str_opt("grey").unwrap(), gray);
        assert_eq!(ColormapName::from_str_opt("grayscale").unwrap(), gray);
        assert_eq!(ColormapName::from_str_opt("GRAYSCALE").unwrap(), gray);
    }

    #[test]
    fn custom_colormap_discrete_direct_and_extra_keys_work_without_rescaling() {
        let json = r##"{"-1":[1,2,3,255],"10":[0,100,0,255],"80":[0,100,200,255],"300":"#ff880080"}"##;
        // Without explicit `?rescale=`, Uint16 rescale (0, 65535) must NOT crush classes into idx 0.
        let cmap = CustomColormap::from_json_str(json, false).unwrap();
        assert!(cmap.uses_direct_lookup());
        let inv_u16 = 255.0 / 65535.0;
        assert_eq!(cmap.lookup(-1.0, 0.0, inv_u16), [1, 2, 3, 255]);
        assert_eq!(cmap.lookup(10.0, 0.0, inv_u16), [0, 100, 0, 255]);
        assert_eq!(cmap.lookup(80.0, 0.0, inv_u16), [0, 100, 200, 255]);
        assert_eq!(cmap.lookup(300.0, 0.0, inv_u16), [255, 136, 0, 128]);
        assert_eq!(cmap.lookup(99.0, 0.0, inv_u16), [0, 0, 0, 0]);

        // With explicit `?rescale=0,1000`, lookup rescales into 0..=255.
        let rescaled = CustomColormap::from_json_str(r#"{"0":[10,20,30,255],"255":[200,210,220,255]}"#, true).unwrap();
        assert!(!rescaled.uses_direct_lookup());
        assert_eq!(rescaled.lookup(0.0, 0.0, 255.0 / 1000.0), [10, 20, 30, 255]);
        assert_eq!(rescaled.lookup(1000.0, 0.0, 255.0 / 1000.0), [200, 210, 220, 255]);
    }

    #[test]
    fn custom_colormap_intervals_match_half_open_bounds() {
        let json = r##"[[[0,100],[0,0,255,255]],[[100,500],"#00ff00"]]"##;
        let cmap = CustomColormap::from_json_str(json, false).unwrap();
        assert!(cmap.uses_direct_lookup());
        assert_eq!(cmap.lookup(-0.1, 0.0, 1.0), [0, 0, 0, 0]);
        assert_eq!(cmap.lookup(0.0, 0.0, 1.0), [0, 0, 255, 255]);
        assert_eq!(cmap.lookup(99.9, 0.0, 1.0), [0, 0, 255, 255]);
        assert_eq!(cmap.lookup(100.0, 0.0, 1.0), [0, 255, 0, 255]);
        assert_eq!(cmap.lookup(499.9, 0.0, 1.0), [0, 255, 0, 255]);
        assert_eq!(cmap.lookup(500.0, 0.0, 1.0), [0, 0, 0, 0]);

        // With explicit `?rescale=0,1000`, interval bounds apply to the rescaled 0..=255 value.
        let json_rescaled = r#"[[[0,128],[0,0,255,255]],[[128,256],[255,0,0,255]]]"#;
        let rcmap = CustomColormap::from_json_str(json_rescaled, true).unwrap();
        assert!(!rcmap.uses_direct_lookup());
        let inv = 255.0 / 1000.0;
        assert_eq!(rcmap.lookup(200.0, 0.0, inv), [0, 0, 255, 255]); // 51 -> [0, 128)
        assert_eq!(rcmap.lookup(800.0, 0.0, inv), [255, 0, 0, 255]); // 204 -> [128, 256)
    }

    #[test]
    fn custom_colormap_linear_interpolates_stops() {
        let json = r##"{"0":"#0000ff","255":"#ff0000"}"##;
        let cmap = CustomColormap::from_json_str_with_type(json, false, true).unwrap();
        assert_eq!(cmap.lookup(0.0, 0.0, 1.0), [0, 0, 255, 255]);
        assert_eq!(cmap.lookup(255.0, 0.0, 1.0), [255, 0, 0, 255]);
        let mid = cmap.lookup(127.5, 0.0, 1.0);
        assert!((mid[0] as i32 - 128).abs() <= 1);
        assert_eq!(mid[1], 0);
        assert!((mid[2] as i32 - 128).abs() <= 1);
        assert_eq!(mid[3], 255);
    }

    #[test]
    fn custom_colormap_linear_oklab_preserves_perceptual_lightness_and_bakes_lut() {
        let json = r##"{"0":"#0000ff","255":"#ff0000"}"##;
        let oklab_direct = CustomColormap::from_json_str_with_type_and_space(
            json,
            false,
            true,
            ColormapSpace::Oklab,
        )
        .unwrap();
        let srgb_direct = CustomColormap::from_json_str_with_type_and_space(
            json,
            false,
            true,
            ColormapSpace::Srgb,
        )
        .unwrap();
        assert_eq!(oklab_direct.lookup(0.0, 0.0, 1.0), [0, 0, 255, 255]);
        assert_eq!(oklab_direct.lookup(255.0, 0.0, 1.0), [255, 0, 0, 255]);

        let mid_ok = oklab_direct.lookup(127.5, 0.0, 1.0);
        let mid_sr = srgb_direct.lookup(127.5, 0.0, 1.0);
        // sRGB midpoint is dark muddy purple [128, 0, 128]; OKLab midpoint maintains smooth lightness
        // between blue (L~0.452) and red (L~0.628) -> L~0.54 (brighter magenta/purple, not dark gray).
        assert_ne!(mid_ok, mid_sr);
        let l_blue = crate::oklab::srgb_to_oklab([0, 0, 255])[0];
        let l_red = crate::oklab::srgb_to_oklab([255, 0, 0])[0];
        let l_mid_ok = crate::oklab::srgb_to_oklab([mid_ok[0], mid_ok[1], mid_ok[2]])[0];
        let l_mid_sr = crate::oklab::srgb_to_oklab([mid_sr[0], mid_sr[1], mid_sr[2]])[0];
        let expected_l = 0.5 * (l_blue + l_red);
        assert!(
            (l_mid_ok - expected_l).abs() < 0.03,
            "OKLab midpoint lightness {l_mid_ok} should be close to {expected_l} (got rgb {mid_ok:?})"
        );
        assert!(
            l_mid_ok > l_mid_sr + 0.05,
            "OKLab midpoint ({l_mid_ok}) must be significantly brighter/less muddy than sRGB ({l_mid_sr})"
        );

        // Rescaled linear ramp pre-bakes 256-entry ColormapLut.
        let baked = CustomColormap::from_json_str_with_type_and_space(
            json,
            true,
            true,
            ColormapSpace::Oklab,
        )
        .unwrap();
        assert!(!baked.uses_direct_lookup());
        match &baked {
            CustomColormap::Linear { lut: Some(lut), .. } => {
                assert_eq!(lut.rgb[0], [0, 0, 255]);
                assert_eq!(lut.rgb[255], [255, 0, 0]);
                assert_eq!(
                    baked.lookup(50.0, 0.0, 255.0 / 100.0),
                    [lut.rgb[127][0], lut.rgb[127][1], lut.rgb[127][2], 255]
                );
            }
            _ => panic!("expected pre-baked Linear LUT"),
        }
    }
}
