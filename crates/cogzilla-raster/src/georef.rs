//! Raster georeferencing without the projection engine.

pub use pure_proj_core::GeoKeys;
pub use pure_proj_sensor::absolute::{GcpFit, GcpPoly, RpcCoeffs, fit_gcps};

/// Classify geographic codes for TIFF metadata, including shifted datums.
/// The projection layer handles CRS resolution and datum transformations.
pub fn is_geographic_epsg(code: u32) -> bool {
    pure_proj_core::geotiff::is_geographic_epsg(code, true)
}
