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
