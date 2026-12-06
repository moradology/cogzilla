use std::collections::HashMap;
use std::sync::OnceLock;

/// Parse a single RGBA channel from JSON: integer or integral float in `0..=255`.
fn parse_json_channel(v: &serde_json::Value) -> Option<u8> {
    if let Some(u) = v.as_u64() {
        return u8::try_from(u).ok();
    }
    let f = v.as_f64()?;
    if f.is_finite() && f.fract() == 0.0 && (0.0..=255.0).contains(&f) {
        Some(f as u8)
    } else {
        None
    }
}

/// Parse a TiTiler JSON color value: `[r, g, b]` / `[r, g, b, a]` (integers or integral floats in
/// `0..=255`) or hex `"#rgb"` / `"#rgba"` / `"#rrggbb"` / `"#rrggbbaa"`.
fn parse_json_rgba(v: &serde_json::Value) -> Option<[u8; 4]> {
    if let Some(arr) = v.as_array() {
        if arr.len() == 3 || arr.len() == 4 {
            let r = parse_json_channel(&arr[0])?;
            let g = parse_json_channel(&arr[1])?;
            let b = parse_json_channel(&arr[2])?;
            let a = if arr.len() == 4 {
                parse_json_channel(&arr[3])?
            } else {
                255
            };
            return Some([r, g, b, a]);
        }
    } else if let Some(s) = v.as_str() {
        let trimmed = s.trim();
        let hex = trimmed.strip_prefix('#').unwrap_or(trimmed);
        if !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        match hex.len() {
            3 | 4 => {
                let expand = |i: usize| -> Option<u8> {
                    let nibble = u8::from_str_radix(&hex[i..i + 1], 16).ok()?;
                    Some((nibble << 4) | nibble)
                };
                let r = expand(0)?;
                let g = expand(1)?;
                let b = expand(2)?;
                let a = if hex.len() == 4 { expand(3)? } else { 255 };
                return Some([r, g, b, a]);
            }
            6 | 8 => {
                let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
                let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
                let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
                let a = if hex.len() == 8 {
                    u8::from_str_radix(&hex[6..8], 16).ok()?
                } else {
                    255
                };
                return Some([r, g, b, a]);
            }
            _ => {}
        }
    }
    None
}

fn truncate_key_for_error(k: &str) -> std::borrow::Cow<'_, str> {
    const MAX_CHARS: usize = 64;
    match k.char_indices().nth(MAX_CHARS) {
        Some((idx, _)) => std::borrow::Cow::Owned(format!("{}...", &k[..idx])),
        None => std::borrow::Cow::Borrowed(k),
    }
}

/// Custom JSON colormap supporting discrete class maps (`{"10": [r,g,b,a], ...}`),
/// linear continuous ramps (`{"0":"#0000ff","255":"#ff0000"}`), and interval colormaps
/// (`[[[min, max], [r,g,b,a]], ...]`).
#[derive(Debug, Clone)]
pub enum CustomColormap {
    Discrete {
        lut: Box<ColormapLut>,
        extra: HashMap<i64, [u8; 4]>,
        /// When true (no explicit rescale was supplied), look up raw integer values directly
        /// instead of rescaling by the dtype range (preserves classified `Uint16`/`Int16`/`Float32` rasters).
        direct_lookup: bool,
    },
    Linear {
        /// Sorted `(stop_value, [r, g, b, a])` control points.
        stops: Vec<(f32, [u8; 4])>,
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

    /// Parse a TiTiler custom JSON colormap (object for discrete classes, array for intervals),
    /// returning `Err` on empty `{}` / `[]`. Use [`Self::parse_opt`] for TiTiler HTTP parity
    /// where empty `{}` / `[]` means "no colormap".
    pub fn from_json_str(json_str: &str, rescale_explicit: bool) -> Result<Self, String> {
        Self::from_json_str_with_type(json_str, rescale_explicit, false)
    }

    /// Parse a TiTiler custom JSON colormap with optional `colormap_type=linear` interpolation,
    /// returning `Err` on empty `{}` / `[]`. Use [`Self::parse_opt`] for TiTiler HTTP parity
    /// where empty `{}` / `[]` means "no colormap".
    pub fn from_json_str_with_type(
        json_str: &str,
        rescale_explicit: bool,
        linear: bool,
    ) -> Result<Self, String> {
        Self::parse_opt(json_str, rescale_explicit, linear)?
            .ok_or_else(|| "colormap JSON must contain at least one entry".to_string())
    }

    /// Parse a TiTiler custom JSON colormap with optional `colormap_type=linear` interpolation.
    ///
    /// Empty JSON objects (`{}`) and arrays (`[]`) return `Ok(None)`, matching TiTiler /
    /// `rio-tiler` where an empty colormap means "no colormap". Malformed JSON or invalid
    /// keys/colors/bounds return `Err`.
    pub fn parse_opt(
        json_str: &str,
        rescale_explicit: bool,
        linear: bool,
    ) -> Result<Option<Self>, String> {
        let val: serde_json::Value =
            serde_json::from_str(json_str).map_err(|e| format!("invalid colormap JSON: {e}"))?;
        if let Some(obj) = val.as_object() {
            if obj.is_empty() {
                return Ok(None);
            }
            if linear {
                let mut stops: Vec<(f32, [u8; 4])> = Vec::with_capacity(obj.len());
                for (k, v) in obj {
                    let key = k.trim().parse::<f32>().map_err(|_| {
                        format!(
                            "invalid linear colormap stop key '{}': expected a finite number",
                            truncate_key_for_error(k)
                        )
                    })?;
                    if !key.is_finite() {
                        return Err(format!(
                            "invalid linear colormap stop key '{}': expected a finite number",
                            truncate_key_for_error(k)
                        ));
                    }
                    let rgba = parse_json_rgba(v).ok_or_else(|| {
                        format!(
                            "invalid color for colormap stop '{}': expected [r,g,b(,a)] or #rgb(a)/#rrggbb(aa)",
                            truncate_key_for_error(k)
                        )
                    })?;
                    stops.push((key, rgba));
                }
                stops.sort_by(|a, b| a.0.total_cmp(&b.0));
                stops.dedup_by(|a, b| a.0 == b.0);
                return Ok(Some(Self::Linear {
                    stops,
                    direct_lookup: !rescale_explicit,
                }));
            }
            let mut rgba_u32 = [0u32; 256];
            let mut rgb = [[0u8; 3]; 256];
            let mut extra = HashMap::new();
            for (k, v) in obj {
                let key = k.trim().parse::<i64>().map_err(|_| {
                    format!(
                        "invalid discrete colormap key '{}': expected an integer",
                        truncate_key_for_error(k)
                    )
                })?;
                let [r, g, b, a] = parse_json_rgba(v).ok_or_else(|| {
                    format!(
                        "invalid color for colormap key '{}': expected [r,g,b(,a)] or #rgb(a)/#rrggbb(aa)",
                        truncate_key_for_error(k)
                    )
                })?;
                if (0..=255).contains(&key) {
                    let idx = key as usize;
                    rgb[idx] = [r, g, b];
                    rgba_u32[idx] = u32::from_le_bytes([r, g, b, a]);
                } else {
                    extra.insert(key, [r, g, b, a]);
                }
            }
            Ok(Some(Self::Discrete {
                lut: Box::new(ColormapLut::new(rgba_u32, rgb)),
                extra,
                direct_lookup: !rescale_explicit,
            }))
        } else if let Some(arr) = val.as_array() {
            if arr.is_empty() {
                return Ok(None);
            }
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
                // Preserve ±inf when finite f64 sentinel bounds (e.g. -1e308 / 1.7976931348623157e308)
                // overflow f32, so open-ended interval comparisons (`x >= lo && x < hi`) keep working.
                let lo = bounds[0]
                    .as_f64()
                    .ok_or_else(|| "interval min must be a number".to_string())?
                    as f32;
                let hi = bounds[1]
                    .as_f64()
                    .ok_or_else(|| "interval max must be a number".to_string())?
                    as f32;
                if lo.is_nan() || hi.is_nan() {
                    return Err("interval bounds must not be NaN".to_string());
                }
                let color = parse_json_rgba(&pair[1]).ok_or_else(|| {
                    "interval color must be [r,g,b(,a)] or #rgb(a)/#rrggbb(aa)".to_string()
                })?;
                intervals.push((lo, hi, color));
            }
            Ok(Some(Self::Intervals {
                intervals,
                direct_lookup: !rescale_explicit,
            }))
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

    /// Map a finite pixel using a supplied reciprocal scale (`255 / span`).
    /// With explicit range endpoints, [`Self::lookup_range`] retains their full precision.
    #[inline(always)]
    pub fn lookup(&self, v: f32, rescale_min: f32, inv_range: f32) -> [u8; 4] {
        self.lookup_scaled(v, || {
            // Callers with only a rounded reciprocal can still recognize the upper endpoint
            // by applying the same rounding to the candidate span.
            if v != rescale_min && 255.0 / (v - rescale_min) == inv_range {
                255.0
            } else {
                (f64::from(v) - f64::from(rescale_min)) * f64::from(inv_range)
            }
        })
    }

    /// Map a finite pixel using the original endpoints of its rescale interval.
    pub fn lookup_range(&self, v: f32, min: f32, max: f32) -> [u8; 4] {
        self.lookup_scaled(v, || {
            if min == max {
                return 0.0;
            }
            (f64::from(v) - f64::from(min)) / (f64::from(max) - f64::from(min)) * 255.0
        })
    }

    fn lookup_scaled(&self, v: f32, scaled: impl FnOnce() -> f64) -> [u8; 4] {
        let direct = self.uses_direct_lookup();
        let x = if direct { f64::from(v) } else { scaled().clamp(0.0, 255.0) };
        match self {
            Self::Discrete { lut, extra, .. } => {
                if direct && (x.fract() != 0.0 || x < i64::MIN as f64 || x >= -(i64::MIN as f64)) {
                    return [0; 4];
                }
                let key = x as i64;
                if (0..=255).contains(&key) {
                    lut.rgba_u32[key as usize].to_le_bytes()
                } else {
                    extra.get(&key).copied().unwrap_or([0; 4])
                }
            }
            Self::Linear { stops, .. } => {
                let x = x as f32;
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
            Self::Intervals { intervals, .. } => {
                for &(lo, hi, rgba) in intervals.iter().rev() {
                    if x >= f64::from(lo) && x < f64::from(hi) {
                        return rgba;
                    }
                }
                [0, 0, 0, 0]
            }
        }
    }
}

pub use crate::colormap_catalog::ColormapLut;
pub(crate) use crate::colormap_catalog::nodata_index;

impl ColormapLut {
    /// Closest-color-neighbor 256-entry RGB palette for indexed PNGs with transparent nodata
    /// at index 0, and the colormap entry (`1..=255`) merged into its predecessor.
    #[inline]
    pub fn nodata_plte(&self) -> (&[u8; 768], u8) {
        (&self.nodata_plte, self.nodata_merged)
    }
}

/// Build the closest-color-neighbor nodata PNG palette (`[u8; 768]`) and merged entry index
/// directly from a 256-entry RGB table, matching [`ColormapLut::nodata_plte`] bit-for-bit.
pub fn build_nodata_plte(rgb: &[[u8; 3]; 256]) -> ([u8; 768], u8) {
    let step = |i: usize| -> u32 {
        (0..3)
            .map(|k| u32::from(rgb[i - 1][k].abs_diff(rgb[i][k])).pow(2))
            .sum()
    };
    let nodata_merged = (1..256).min_by_key(|i| step(*i)).unwrap_or(1) as u8;
    let mut nodata_plte = [0u8; 768];
    for v in (0..=255u8).filter(|v| *v != nodata_merged) {
        let at = usize::from(nodata_index(v, nodata_merged)) * 3;
        nodata_plte[at..at + 3].copy_from_slice(&rgb[usize::from(v)]);
    }
    (nodata_plte, nodata_merged)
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
    /// Named catalog constants so internal defaults and explicit colormap lookups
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

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Grayscale => "grayscale",
            Self::Catalog(idx) => crate::colormap_catalog::COLORMAP_CATALOG_NAMES
                .get(usize::from(idx))
                .copied()
                .unwrap_or("unknown"),
        }
    }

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

impl std::fmt::Display for ColormapName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for ColormapName {
    type Err = cogzilla_raster::ParseEnumError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let trimmed = s.trim();
        Self::from_str_opt(trimmed).ok_or_else(|| {
            cogzilla_raster::ParseEnumError(format!(
                "unknown colormap '{trimmed}' (expected a rio-tiler colormap name such as viridis, magma, plasma, inferno, turbo, terrain, coolwarm, rdylgn)"
            ))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_classes_are_exact_and_last_matching_interval_wins() {
        let palette = CustomColormap::from_json_str(r##"{"255":"#f00"}"##, true).unwrap();
        assert_eq!(palette.lookup(7.0, 0.0, 255.0 / 7.0), [255, 0, 0, 255]);
        let map = CustomColormap::from_json_str(r##"{"1":"#f00"}"##, false).unwrap();
        assert_eq!(map.lookup(0.75, 0.0, 1.0), [0; 4]);
        let intervals = CustomColormap::from_json_str(r##"[[[0,10],"#f00"],[[5,15],"#00f"]]"##, false).unwrap();
        assert_eq!(intervals.lookup(7.0, 0.0, 1.0), [0, 0, 255, 255]);
    }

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
    fn custom_colormap_empty_is_none_in_parse_opt_and_malformed_is_rejected() {
        // Empty discrete, linear, and interval colormaps return Ok(None) via parse_opt (TiTiler parity).
        assert!(CustomColormap::parse_opt("{}", false, false).unwrap().is_none());
        assert!(CustomColormap::parse_opt("{ }", false, true).unwrap().is_none());
        assert!(CustomColormap::parse_opt("[]", false, false).unwrap().is_none());

        // Non-optional from_json_str* still rejects empty inputs.
        let err = CustomColormap::from_json_str("{}", false).unwrap_err();
        assert!(err.contains("at least one"), "unexpected error: {err}");
        let err = CustomColormap::from_json_str_with_type("{}", false, true).unwrap_err();
        assert!(err.contains("at least one"), "unexpected error: {err}");
        let err = CustomColormap::from_json_str("[]", false).unwrap_err();
        assert!(err.contains("at least one"), "unexpected error: {err}");

        // Invalid keys, colors, channels, hex signs, and top-level types must error in both modes.
        for bad in [
            r#"{"a":"zz"}"#,
            r##"{"0":"#0000ff","a":"#ff0000"}"##,
            r#"{"0":"zz"}"#,
            r#"{"0":null}"#,
            r##"{"0":"#ff0000zz"}"##,
            r##"{"0":"#+f+f+f"}"##,
            r##"{"0":"#+f+f+f+f"}"##,
            r##"{"0":"#12345"}"##,
            r#"{"0":["a","b","c"]}"#,
            r#"{"0":[1,2]}"#,
            r#"{"0":[1,2,3,4,5]}"#,
            r#"{"0":[-1,0,0]}"#,
            r#"{"0":[-1.0,0,0]}"#,
            r#"{"0":[256,0,0]}"#,
            r#"{"0":[256.0,0,0]}"#,
            r#"{"0":[127.5,0,0]}"#,
            "42",
            "null",
            r#""viridis""#,
        ] {
            assert!(
                CustomColormap::parse_opt(bad, false, false).is_err(),
                "discrete should reject {bad}"
            );
            assert!(
                CustomColormap::parse_opt(bad, false, true).is_err(),
                "linear should reject {bad}"
            );
        }

        // Linear mode also rejects non-finite stop keys.
        for bad in [r##"{"NaN":"#ff0000"}"##, r##"{"inf":"#ff0000"}"##] {
            assert!(
                CustomColormap::parse_opt(bad, false, true).is_err(),
                "linear should reject {bad}"
            );
        }

        // Valid 3/4-channel RGB(A) arrays (including integral floats) and 3/4/6/8-digit hex parse cleanly.
        let discrete = CustomColormap::parse_opt(
            r##"{"1":[10,20,30],"2":"#112233","3":"#11223344","4":"#f0a","5":"#f0a8","6":"0f8","7":[255.0,0.0,128.0],"8":[10.0,20,30.0,255.0]}"##,
            false,
            false,
        )
        .unwrap()
        .unwrap();
        assert_eq!(discrete.lookup(1.0, 0.0, 1.0), [10, 20, 30, 255]);
        assert_eq!(discrete.lookup(2.0, 0.0, 1.0), [0x11, 0x22, 0x33, 255]);
        assert_eq!(discrete.lookup(3.0, 0.0, 1.0), [0x11, 0x22, 0x33, 0x44]);
        assert_eq!(discrete.lookup(4.0, 0.0, 1.0), [0xff, 0x00, 0xaa, 255]);
        assert_eq!(discrete.lookup(5.0, 0.0, 1.0), [0xff, 0x00, 0xaa, 0x88]);
        assert_eq!(discrete.lookup(6.0, 0.0, 1.0), [0x00, 0xff, 0x88, 255]);
        assert_eq!(discrete.lookup(7.0, 0.0, 1.0), [255, 0, 128, 255]);
        assert_eq!(discrete.lookup(8.0, 0.0, 1.0), [10, 20, 30, 255]);

        // Interval colormaps support 3/4/6/8-digit hex and float64 sentinel bounds that overflow f32 to ±inf.
        let interval = CustomColormap::parse_opt(
            r##"[[[-1e308,0],"#00f"],[[0,10],[10.0,20.0,30.0]],[[10,1.7976931348623157e308],"#f008"]]"##,
            false,
            false,
        )
        .unwrap()
        .unwrap();
        assert_eq!(interval.lookup(f32::MIN, 0.0, 1.0), [0, 0, 255, 255]);
        assert_eq!(interval.lookup(-1e30, 0.0, 1.0), [0, 0, 255, 255]);
        assert_eq!(interval.lookup(5.0, 0.0, 1.0), [10, 20, 30, 255]);
        assert_eq!(interval.lookup(1e30, 0.0, 1.0), [255, 0, 0, 0x88]);
        assert_eq!(interval.lookup(f32::MAX, 0.0, 1.0), [255, 0, 0, 0x88]);
    }
}
