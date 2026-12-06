//! Ground Control Point (GCP) affine & polynomial fitting and evaluation (`#![forbid(unsafe_code)]`).

pub use cogzilla_raster::{GcpFit, GcpPoly, fit_gcps};

/// Evaluate a [`GcpPoly`] in the forward direction: pixel `(col, row)` -> CRS `(x, y)`.
#[inline(always)]
pub fn gcp_pixel_to_crs(poly: &GcpPoly, col: f64, row: f64) -> (f64, f64) {
    poly.pixel_to_crs(col, row)
}

/// Evaluate a [`GcpPoly`] in the inverse direction: CRS `(x, y)` -> pixel `(col, row)`.
#[inline(always)]
pub fn gcp_crs_to_pixel(poly: &GcpPoly, x: f64, y: f64) -> (f64, f64) {
    poly.crs_to_pixel(x, y)
}

/// Scale a [`GcpPoly`] from full-resolution pixel coordinates to an overview IFD where
/// `col_full = col_ov * scale_x` and `row_full = row_ov * scale_y`.
pub fn gcp_scaled_for_overview(poly: &GcpPoly, scale_x: f64, scale_y: f64) -> GcpPoly {
    poly.scaled_for_overview(scale_x, scale_y)
}

/// Convenience extension trait providing evaluation and overview-scaling methods on [`GcpPoly`].
pub trait GcpPolyExt {
    fn pixel_to_crs(&self, col: f64, row: f64) -> (f64, f64);
    fn crs_to_pixel(&self, x: f64, y: f64) -> (f64, f64);
    fn scaled_for_overview(&self, scale_x: f64, scale_y: f64) -> GcpPoly;
}

impl GcpPolyExt for GcpPoly {
    #[inline(always)]
    fn pixel_to_crs(&self, col: f64, row: f64) -> (f64, f64) {
        GcpPoly::pixel_to_crs(self, col, row)
    }

    #[inline(always)]
    fn crs_to_pixel(&self, x: f64, y: f64) -> (f64, f64) {
        GcpPoly::crs_to_pixel(self, x, y)
    }

    fn scaled_for_overview(&self, scale_x: f64, scale_y: f64) -> GcpPoly {
        GcpPoly::scaled_for_overview(self, scale_x, scale_y)
    }
}

#[cfg(test)]
mod tests;
