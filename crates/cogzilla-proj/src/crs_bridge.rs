//! Cogzilla-side glue between the raster [`Crs`] identifier (which lives in `cogzilla-raster`)
//! and `pure-proj`'s [`CrsModel`].

use cogzilla_raster::{Crs, TileCoord};
use pure_proj::{CrsError, CrsModel};

/// Resolve a [`Crs`] identifier (EPSG code, WKT, or PROJ string) into a [`CrsModel`].
pub fn crs_model_from_crs(crs: &Crs) -> Result<CrsModel, CrsError> {
    match crs {
        Crs::Epsg(code) => CrsModel::from_epsg(*code),
        Crs::Wkt(wkt) => CrsModel::from_wkt(wkt).map(|(model, _)| model),
        Crs::Proj4(proj) => CrsModel::from_user_str(proj).map(|(model, _)| model),
    }
}

/// The EPSG [`Crs`] identifier of `model`, when it has one.
pub fn crs_of_model(model: &CrsModel) -> Option<Crs> {
    model.epsg().map(Crs::Epsg)
}

/// [`pure_proj::tiles::from_3857`] kept out of line on `wasm32` so per-pixel plan builders do not
/// bloat their callers.
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
pub fn project_from_3857_outlined(crs: &CrsModel, mx: f64, my: f64) -> (f64, f64) {
    pure_proj::tiles::from_3857(crs, mx, my)
}

/// Target pixel resolution `(rx, ry)` in `crs` units at the centre of a Web Mercator tile of
/// `tile_size` pixels (see [`pure_proj::tiles::target_resolution_for_tile`]); out-of-grid tile
/// addresses use the nearest valid tile.
pub fn target_resolution_for_tile(crs: &CrsModel, tile: TileCoord, tile_size: u32) -> (f64, f64) {
    pure_proj::tiles::target_resolution_for_tile(crs, tile.clamped_xyz(), tile_size)
}
