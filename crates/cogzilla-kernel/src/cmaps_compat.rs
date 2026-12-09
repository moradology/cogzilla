//! Re-exports of the external [`cmaps`] crate under the kernel's historical module paths
//! (`colormap`, `colormap_catalog`, `color_formula`, `oklab`).

/// 1-D colormap names, LUTs, and custom (JSON) colormaps.
pub mod colormap {
    pub use cmaps::{
        ColormapLut, ColormapName, ColormapSpace, CustomColormap, ParseColormapError,
        build_nodata_plte, nodata_index,
    };
}

/// Built-in rio-tiler colormap catalog.
pub mod colormap_catalog {
    pub use cmaps::{
        COLORMAP_CATALOG_NAMES, catalog_lut, lookup_catalog_index, lookup_catalog_index_const,
        try_catalog_lut,
    };
}

/// `rio-color` style color formulas.
pub mod color_formula {
    pub use cmaps::{ColorFormula, ColorFormulaError, LutThenSaturation, RgbLutRefs};
}

/// OKLab colour math.
pub mod oklab {
    pub use cmaps::oklab::*;
}
