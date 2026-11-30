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
mod tests {
    use super::*;

    #[test]
    fn fits_exact_affine_and_nonlinear_quadratic_gcps() {
        // 9 exact affine GCPs matching odd/gcp_affine.tif layout
        let mut tp = Vec::new();
        for &row in &[0.0, 256.0, 511.999] {
            for &col in &[0.0, 256.0, 511.999] {
                let x = -122.5 + col * 0.0005;
                let y = 37.9 - row * 0.0005;
                tp.extend_from_slice(&[col, row, 0.0, x, y, 0.0]);
            }
        }
        let fit = fit_gcps(&tp, false).unwrap();
        assert!(fit.poly.is_none(), "exact affine GCPs should use zero-overhead Affine2D");
        assert!(fit.residual_px < 1e-9, "residual={}", fit.residual_px);
        let (x, y) = fit.affine.forward(200.0, 200.0);
        assert!((x - (-122.4)).abs() < 1e-10);
        assert!((y - 37.8).abs() < 1e-10);

        // 9 nonlinear (quadratic bow) GCPs -> should select order-2 polynomial with near-zero residual
        let mut tp2 = Vec::new();
        for &row in &[0.0, 256.0, 512.0] {
            for &col in &[0.0, 256.0, 512.0] {
                let u = col / 512.0;
                let v = row / 512.0;
                let x = 10.0 + 0.5 * u + 0.02 * u * v + 0.01 * v * v;
                let y = 45.0 - 0.5 * v - 0.015 * u * u;
                tp2.extend_from_slice(&[col, row, 0.0, x, y, 0.0]);
            }
        }
        let fit2 = fit_gcps(&tp2, false).unwrap();
        let poly = fit2.poly.expect("nonlinear GCPs should fit order-2 GcpPoly");
        assert_eq!(poly.order, 2);
        assert!(fit2.residual_px < 0.2, "poly residual={}", fit2.residual_px);
        let (x, y) = poly.pixel_to_crs(128.0, 384.0);
        let (rc, rr) = poly.crs_to_pixel(x, y);
        assert!((rc - 128.0).abs() < 0.2 && (rr - 384.0).abs() < 0.2);

        // Overview scaling preserves exact CRS mapping
        let ov = poly.scaled_for_overview(2.0, 2.0);
        let (ox, oy) = ov.pixel_to_crs(64.0, 192.0);
        assert!((ox - x).abs() < 1e-12 && (oy - y).abs() < 1e-12);
        let (oc, or) = ov.crs_to_pixel(x, y);
        assert!((oc * 2.0 - rc).abs() < 1e-10 && (or * 2.0 - rr).abs() < 1e-10);
    }
}
