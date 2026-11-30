use std::sync::OnceLock;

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

impl std::fmt::Debug for ColormapLut {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ColormapLut")
            .field("entries", &256usize)
            .field("nodata_merged", &self.nodata_merged)
            .finish_non_exhaustive()
    }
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

const RAW_RGBA: &[u8] = include_bytes!("colormaps_all.bin");

pub const COLORMAP_CATALOG_NAMES: &[&str; 211] = &[
    "accent",
    "accent_r",
    "afmhot",
    "afmhot_r",
    "algae",
    "algae_r",
    "amp",
    "amp_r",
    "autumn",
    "autumn_r",
    "balance",
    "balance_r",
    "binary",
    "binary_r",
    "blues",
    "blues_r",
    "bone",
    "bone_r",
    "brbg",
    "brbg_r",
    "brg",
    "brg_r",
    "bugn",
    "bugn_r",
    "bupu",
    "bupu_r",
    "bwr",
    "bwr_r",
    "cfastie",
    "cividis",
    "cividis_r",
    "cmrmap",
    "cmrmap_r",
    "cool",
    "cool_r",
    "coolwarm",
    "coolwarm_r",
    "copper",
    "copper_r",
    "cubehelix",
    "cubehelix_r",
    "curl",
    "curl_r",
    "dark2",
    "dark2_r",
    "deep",
    "deep_r",
    "delta",
    "delta_r",
    "dense",
    "dense_r",
    "diff",
    "diff_r",
    "flag",
    "flag_r",
    "gist_earth",
    "gist_earth_r",
    "gist_gray",
    "gist_gray_r",
    "gist_heat",
    "gist_heat_r",
    "gist_ncar",
    "gist_ncar_r",
    "gist_rainbow",
    "gist_rainbow_r",
    "gist_stern",
    "gist_stern_r",
    "gist_yarg",
    "gist_yarg_r",
    "gnbu",
    "gnbu_r",
    "gnuplot",
    "gnuplot2",
    "gnuplot2_r",
    "gnuplot_r",
    "gray",
    "gray_r",
    "greens",
    "greens_r",
    "greys",
    "greys_r",
    "haline",
    "haline_r",
    "hot",
    "hot_r",
    "hsv",
    "hsv_r",
    "ice",
    "ice_r",
    "inferno",
    "inferno_r",
    "jet",
    "jet_r",
    "magma",
    "magma_r",
    "matter",
    "matter_r",
    "nipy_spectral",
    "nipy_spectral_r",
    "ocean",
    "ocean_r",
    "oranges",
    "oranges_r",
    "orrd",
    "orrd_r",
    "oxy",
    "oxy_r",
    "paired",
    "paired_r",
    "pastel1",
    "pastel1_r",
    "pastel2",
    "pastel2_r",
    "phase",
    "phase_r",
    "pink",
    "pink_r",
    "piyg",
    "piyg_r",
    "plasma",
    "plasma_r",
    "prgn",
    "prgn_r",
    "prism",
    "prism_r",
    "pubu",
    "pubu_r",
    "pubugn",
    "pubugn_r",
    "puor",
    "puor_r",
    "purd",
    "purd_r",
    "purples",
    "purples_r",
    "rain",
    "rain_r",
    "rainbow",
    "rainbow_r",
    "rdbu",
    "rdbu_r",
    "rdgy",
    "rdgy_r",
    "rdpu",
    "rdpu_r",
    "rdylbu",
    "rdylbu_r",
    "rdylgn",
    "rdylgn_r",
    "reds",
    "reds_r",
    "rplumbo",
    "schwarzwald",
    "seismic",
    "seismic_r",
    "set1",
    "set1_r",
    "set2",
    "set2_r",
    "set3",
    "set3_r",
    "solar",
    "solar_r",
    "spectral",
    "spectral_r",
    "speed",
    "speed_r",
    "spring",
    "spring_r",
    "summer",
    "summer_r",
    "tab10",
    "tab10_r",
    "tab20",
    "tab20_r",
    "tab20b",
    "tab20b_r",
    "tab20c",
    "tab20c_r",
    "tarn",
    "tarn_r",
    "tempo",
    "tempo_r",
    "terrain",
    "terrain_r",
    "thermal",
    "thermal_r",
    "topo",
    "topo_r",
    "turbid",
    "turbid_r",
    "turbo",
    "turbo_r",
    "twilight",
    "twilight_r",
    "twilight_shifted",
    "twilight_shifted_r",
    "viridis",
    "viridis_r",
    "winter",
    "winter_r",
    "wistia",
    "wistia_r",
    "ylgn",
    "ylgn_r",
    "ylgnbu",
    "ylgnbu_r",
    "ylorbr",
    "ylorbr_r",
    "ylorrd",
    "ylorrd_r",
];

pub fn lookup_catalog_index(lower_name: &str) -> Option<u16> {
    COLORMAP_CATALOG_NAMES.binary_search(&lower_name).ok().map(|i| i as u16)
}

/// Compile-time lookup of a canonical lowercase name in `COLORMAP_CATALOG_NAMES`.
/// Panics at compile time if the name is absent from the catalog.
pub const fn lookup_catalog_index_const(lower_name: &str) -> u16 {
    let target = lower_name.as_bytes();
    let mut i = 0;
    while i < COLORMAP_CATALOG_NAMES.len() {
        let cand = COLORMAP_CATALOG_NAMES[i].as_bytes();
        if cand.len() == target.len() {
            let mut j = 0;
            let mut eq = true;
            while j < cand.len() {
                if cand[j] != target[j] {
                    eq = false;
                    break;
                }
                j += 1;
            }
            if eq {
                return i as u16;
            }
        }
        i += 1;
    }
    panic!("colormap name missing from COLORMAP_CATALOG_NAMES")
}

fn all_catalog_luts() -> &'static [ColormapLut] {
    static ALL: OnceLock<Box<[ColormapLut]>> = OnceLock::new();
    ALL.get_or_init(|| {
        let count = COLORMAP_CATALOG_NAMES.len();
        let mut v = Vec::with_capacity(count);
        for c in 0..count {
            let base = c * 256 * 4;
            let mut rgba_u32 = [0u32; 256];
            let mut rgb = [[0u8; 3]; 256];
            for i in 0..256 {
                let o = base + i * 4;
                let r = RAW_RGBA[o];
                let g = RAW_RGBA[o + 1];
                let b = RAW_RGBA[o + 2];
                let a = RAW_RGBA[o + 3];
                rgb[i] = [r, g, b];
                rgba_u32[i] = u32::from_le_bytes([r, g, b, a]);
            }
            v.push(ColormapLut::new(rgba_u32, rgb));
        }
        v.into_boxed_slice()
    })
}

/// Fallible lookup into the built-in colormap catalog by index.
///
/// Returns `None` when `idx` is out of range (`idx as usize >= COLORMAP_CATALOG_NAMES.len()`)
/// instead of silently clamping to the last colormap.
pub fn try_catalog_lut(idx: u16) -> Option<&'static ColormapLut> {
    all_catalog_luts().get(idx as usize)
}

/// Look up a built-in colormap catalog LUT by index, clamping out-of-range indices
/// to the last catalog entry for backwards compatibility.
///
/// Prefer [`try_catalog_lut`] when validating untrusted or dynamically constructed
/// [`crate::ColormapName::Catalog`] indices.
pub fn catalog_lut(idx: u16) -> &'static ColormapLut {
    let luts = all_catalog_luts();
    &luts[(idx as usize).min(luts.len() - 1)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn try_catalog_lut_bounds_check() {
        assert!(try_catalog_lut(0).is_some());
        let last = (COLORMAP_CATALOG_NAMES.len() - 1) as u16;
        assert!(try_catalog_lut(last).is_some());
        assert!(try_catalog_lut(COLORMAP_CATALOG_NAMES.len() as u16).is_none());
        assert!(try_catalog_lut(9999).is_none());
    }
}
