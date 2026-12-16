//! The [`cmaps`] surface the kernel and its dependents use, under the kernel's historical
//! module paths (`colormap`, `colormap_catalog`, `color_formula`, `oklab`).

/// 1-D colormap names, LUTs, and custom (JSON) colormaps.
pub mod colormap {
    pub use crate::custom_colormap::{ColormapKeys, CustomColormapLookup};
    pub use cmaps::{
        ColormapError, ColormapErrorKind, ColormapLut, ColormapName, ColormapSpace, ColormapView,
        CustomColormap, JsonKind, NodataPalette, Rescale,
    };

    /// Return the palette entry index (`1..=255`) merged with `index - 1` by
    /// [`NodataPalette::from_rgb`] so GPU indexed-PNG quantization matches CPU bit-for-bit.
    pub fn nodata_merged_index(rgb: &[[u8; 3]; 256]) -> u32 {
        let pal = NodataPalette::from_rgb(rgb);
        (1..=255u8)
            .find(|&v| pal.index(v - 1) == pal.index(v))
            .unwrap_or(1) as u32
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
