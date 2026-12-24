//! The [`cmaps`] surface the kernel and its dependents use, under the kernel's historical
//! module paths (`colormap`, `colormap_catalog`, `color_formula`, `oklab`).

/// 1-D colormap names, LUTs, and custom (JSON) colormaps.
pub mod colormap {
    pub use crate::custom_colormap::{ColormapKeys, CustomColormapLookup};
    pub use cmaps::{
        ColormapError, ColormapErrorKind, ColormapLut, ColormapName, ColormapSpace, ColormapView,
        CustomColormap, JsonKind, NodataPalette, Rescale,
    };

    /// Whether every entry of `rgb` is a grey (`r == g == b`).
    pub fn is_grayscale_lut(rgb: &[[u8; 3]; 256]) -> bool {
        rgb.iter().all(|c| c[0] == c[1] && c[1] == c[2])
    }

    /// Whether a masked indexed PNG can carry all 256 entries of `rgb` unchanged (#3269, #3328).
    ///
    /// [`NodataPalette::from_rgb`] frees the transparent slot by merging the closest adjacent
    /// pair, which changes nothing only if two neighbours are identical. Grayscale tables are
    /// excluded because they are written as L/LA rather than indexed.
    pub fn lut_supports_lossless_indexed_nodata(rgb: &[[u8; 3]; 256]) -> bool {
        !is_grayscale_lut(rgb) && rgb.windows(2).any(|w| w[0] == w[1])
    }

    /// Return the palette entry index (`1..=255`) merged with `index - 1` by
    /// [`NodataPalette::from_rgb`] so GPU indexed-PNG quantization matches CPU bit-for-bit.
    pub fn nodata_merged_index(rgb: &[[u8; 3]; 256]) -> u32 {
        let pal = NodataPalette::from_rgb(rgb);
        (1..=255u8)
            .find(|&v| pal.index(v - 1) == pal.index(v))
            .unwrap_or(1) as u32
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn lossless_indexed_nodata_predicate_matches_the_palette_for_every_colormap() {
            assert_eq!(ColormapName::ALL.len(), 212);
            for &name in ColormapName::ALL {
                let rgb = name.lut().rgb_table();
                let pal = NodataPalette::from_rgb(rgb);
                let exact = (0..=255u8).all(|v| {
                    let at = usize::from(pal.index(v)) * 3;
                    pal.plte()[at..at + 3] == rgb[usize::from(v)]
                });
                assert_eq!(
                    lut_supports_lossless_indexed_nodata(rgb),
                    !is_grayscale_lut(rgb) && exact,
                    "{name}"
                );
            }
        }
    }
}

/// The built-in rio-tiler colormap catalog (every [`ColormapName`] except the identity
/// [`ColormapName::Grayscale`] ramp).
///
/// [`ColormapName`]: cmaps::ColormapName
/// [`ColormapName::Grayscale`]: cmaps::ColormapName::Grayscale
pub mod colormap_catalog {
    use cmaps::ColormapName;

    /// The 211 rio-tiler catalog colormaps, in name order.
    pub const CATALOG: &[ColormapName] = ColormapName::CATALOG;

    const CATALOG_LEN: usize = ColormapName::CATALOG.len();

    /// Canonical names of [`CATALOG`], in the same order (what TiTiler's
    /// `/colorMaps` lists).
    pub const COLORMAP_CATALOG_NAMES: &[&str; CATALOG_LEN] = &{
        let mut names = [""; CATALOG_LEN];
        let mut i = 0;
        while i < CATALOG_LEN {
            names[i] = CATALOG[i].as_str();
            i += 1;
        }
        names
    };

    /// Parse a request's `colormap_name` the way TiTiler resolves it against the catalog:
    /// case-insensitive, no surrounding whitespace, aliases `grey`/`grayscale` = `gray` and
    /// `ndvi` = `rdylgn`. Never returns the identity [`ColormapName::Grayscale`].
    pub fn parse_catalog_name(s: &str) -> Option<ColormapName> {
        if s.trim().len() != s.len() {
            return None;
        }
        match s.parse().ok()? {
            ColormapName::Grayscale => Some(ColormapName::Gray),
            name => Some(name),
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn catalog_excludes_identity_grayscale_and_round_trips() {
            assert_eq!(COLORMAP_CATALOG_NAMES.len(), 211);
            assert!(!CATALOG.contains(&ColormapName::Grayscale));
            for (&name, &cm) in COLORMAP_CATALOG_NAMES.iter().zip(CATALOG) {
                assert_eq!(parse_catalog_name(name), Some(cm));
                assert_eq!(cm.as_str(), name);
            }
            assert_eq!(parse_catalog_name("Grayscale"), Some(ColormapName::Gray));
            assert_eq!(parse_catalog_name("GREY"), Some(ColormapName::Gray));
            assert_eq!(parse_catalog_name("ndvi"), Some(ColormapName::Rdylgn));
            assert_eq!(parse_catalog_name(" viridis"), None);
            assert_eq!(parse_catalog_name("nope"), None);
        }
    }
}

/// `rio-color` style color formulas.
pub mod color_formula {
    pub use cmaps::{
        ColorFormula, ColorFormulaError, ColorFormulaErrorKind, SinglePass, Transparent,
    };
}

/// OKLab colour math.
pub mod oklab {
    pub use cmaps::oklab::{LightnessPlan, lerp_oklab_rgba, oklab_to_srgb, srgb_to_oklab};
}
