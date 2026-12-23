//! Fixtures shared by several integration test binaries; each uses only some of them.
#![allow(dead_code)]

#[cfg(feature = "mosaic")]
pub mod catalog;
#[cfg(feature = "zarr")]
pub mod zarr_v2;

#[cfg(feature = "zonal")]
pub fn stat_count_to_f64(c: cogzilla_zonal::StatCount) -> f64 {
    match c {
        cogzilla_zonal::StatCount::Int(n) => n as f64,
        cogzilla_zonal::StatCount::Float(v) => v,
    }
}

/// Single-band style with an explicit rescale and colormap.
pub fn band_style(
    band_1based: u16,
    rescale: (f32, f32),
    colormap: cogzilla_kernel::ColormapName,
) -> cogzilla_tiler::RenderStyle {
    cogzilla_tiler::RenderStyle::SingleBand {
        band_1based,
        rescale,
        colormap,
    }
}

/// RGB style that keeps pixels with any valid band.
pub fn rgb_style(
    bands_1based: [u16; 3],
    rescale_min: [f32; 3],
    rescale_max: [f32; 3],
) -> cogzilla_tiler::RenderStyle {
    cogzilla_tiler::RenderStyle::Rgb {
        require_all_valid: false,
        bands_1based,
        rescale_min,
        rescale_max,
    }
}

/// Catalog entry for one scene.
#[cfg(feature = "mosaic")]
pub fn scene_entry(
    uri: impl Into<String>,
    bbox_3857: [f64; 4],
    priority: i64,
) -> cogzilla_catalog::SceneEntry {
    cogzilla_catalog::SceneEntry {
        uri: uri.into(),
        bbox_3857,
        priority,
    }
}
