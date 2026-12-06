use super::*;

#[test]
fn wgs84_like_gcs_is_strictly_sorted_and_geographic_epsg_lookup_works() {
    for pair in WGS84_LIKE_GCS.windows(2) {
        assert!(pair[0] < pair[1], "WGS84_LIKE_GCS not strictly sorted at {pair:?}");
    }
    // WGS84, first/last table entries, common datums, and datum-shifted geographic CRSes
    for code in [
        4326,
        4979,
        WGS84_LIKE_GCS[0],
        *WGS84_LIKE_GCS.last().unwrap(),
        4269,
        4258,
        4149,
        4150,
        4267,
        4277,
        4289,
    ] {
        assert!(is_geographic_epsg(code), "expected EPSG:{code} to be geographic");
    }
    // Projected or unknown codes
    for code in [0, 3857, 32610, 32718, 2154, u16::MAX] {
        assert!(!is_geographic_epsg(code), "expected EPSG:{code} not to be geographic");
    }
}

#[test]
fn fit_gcps_exact_affine_and_pixel_is_point_shift() {
    // Exact affine: x = 10*col + 2*row + 500_000, y = -1*col - 10*row + 4_500_000
    let true_aff = Affine2D {
        a: 10.0,
        b: 2.0,
        c: 500_000.0,
        d: -1.0,
        e: -10.0,
        f: 4_500_000.0,
    };
    let pts = [(0.0, 0.0), (100.0, 0.0), (0.0, 80.0), (100.0, 80.0)];
    let mut tiepoints = Vec::new();
    for &(col, row) in &pts {
        let (x, y) = true_aff.forward(col, row);
        tiepoints.extend_from_slice(&[col, row, 0.0, x, y, 0.0]);
    }

    let fit = fit_gcps(&tiepoints, false).unwrap();
    assert!(fit.poly.is_none());
    assert!(fit.residual_px < 1e-9, "residual={}", fit.residual_px);
    assert!((fit.affine.a - true_aff.a).abs() < 1e-9);
    assert!((fit.affine.b - true_aff.b).abs() < 1e-9);
    assert!((fit.affine.c - true_aff.c).abs() < 1e-6);
    assert!((fit.affine.d - true_aff.d).abs() < 1e-9);
    assert!((fit.affine.e - true_aff.e).abs() < 1e-9);
    assert!((fit.affine.f - true_aff.f).abs() < 1e-6);

    // pixel_is_point shifts tiepoint (col, row) by +0.5
    let fit_pt = fit_gcps(&tiepoints, true).unwrap();
    assert!(fit_pt.poly.is_none());
    let (x0, y0) = fit_pt.affine.forward(0.5, 0.5);
    assert!((x0 - 500_000.0).abs() < 1e-6);
    assert!((y0 - 4_500_000.0).abs() < 1e-6);
}

#[test]
fn fit_gcps_rejects_too_few_collinear_and_non_finite() {
    // Fewer than 3 GCPs (0, 1, 2, and 17 floats = 2 full + partial)
    assert!(fit_gcps(&[], false).is_none());
    assert!(fit_gcps(&[0.0; 12], false).is_none());
    assert!(fit_gcps(&[0.0; 17], false).is_none());

    let mut tiepoints = vec![
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        10.0, 0.0, 0.0, 100.0, 0.0, 0.0,
        0.0, 10.0, 0.0, 0.0, 100.0, 0.0,
    ];
    assert!(fit_gcps(&tiepoints, false).is_some());
    tiepoints.push(42.0);
    assert!(fit_gcps(&tiepoints, false).is_none());

    // Non-finite value in tiepoints
    let bad_nan = [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        10.0, 0.0, 0.0, 100.0, 0.0, 0.0,
        0.0, 10.0, 0.0, f64::NAN, 100.0, 0.0,
    ];
    assert!(fit_gcps(&bad_nan, false).is_none());

    // Collinear GCPs (singular)
    let collinear = [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        10.0, 10.0, 0.0, 100.0, 100.0, 0.0,
        20.0, 20.0, 0.0, 200.0, 200.0, 0.0,
    ];
    assert!(fit_gcps(&collinear, false).is_none());
}

#[test]
fn fitted_quadratic_inverts_between_controls() {
    let mut tiepoints = Vec::new();
    for row in [0.0, 50.0, 100.0] {
        for col in [0.0, 50.0, 100.0] {
            tiepoints.extend([col, row, 0.0, col + 0.01 * col * col, row, 0.0]);
        }
    }
    let poly = fit_gcps(&tiepoints, false).unwrap().poly.unwrap();
    let (x, y) = poly.pixel_to_crs(25.0, 25.0);
    assert!((x - 31.25).hypot(y - 25.0) < 1e-9);
    let (col, row) = poly.crs_to_pixel(31.25, 25.0);
    assert!((col - 25.0).hypot(row - 25.0) < 1e-9, "({col}, {row})");
}

#[test]
fn fit_gcps_order2_and_order3_polynomial_and_overview_scaling() {
    // Order-2 warp with 9 GCPs (3x3 grid) -> should pick order 2
    let mut tiepoints2 = Vec::new();
    for r in [0.0, 50.0, 100.0] {
        for c in [0.0, 50.0, 100.0] {
            let x = 1000.0 + 10.0 * c + 0.005 * c * c + 0.002 * c * r;
            let y = 2000.0 - 10.0 * r - 0.004 * r * r;
            tiepoints2.extend_from_slice(&[c, r, 0.0, x, y, 0.0]);
        }
    }
    let fit2 = fit_gcps(&tiepoints2, false).unwrap();
    let poly2 = fit2.poly.expect("expected order-2 GcpPoly");
    assert_eq!(poly2.order, 2);
    assert!(fit2.residual_px < 0.05, "residual={}", fit2.residual_px);
    let (x_mid, y_mid) = poly2.pixel_to_crs(25.0, 75.0);
    let (c_back, r_back) = poly2.crs_to_pixel(x_mid, y_mid);
    assert!((c_back - 25.0).abs() < 0.05);
    assert!((r_back - 75.0).abs() < 0.05);

    // Overview scaling (2x in col, 4x in row) preserves CRS mapping
    let poly2_ov = poly2.scaled_for_overview(2.0, 4.0);
    let (x_ov, y_ov) = poly2_ov.pixel_to_crs(12.5, 18.75);
    assert!((x_ov - x_mid).abs() < 1e-9);
    assert!((y_ov - y_mid).abs() < 1e-9);
    let (c_ov, r_ov) = poly2_ov.crs_to_pixel(x_mid, y_mid);
    assert!((c_ov - c_back / 2.0).abs() < 1e-9);
    assert!((r_ov - r_back / 4.0).abs() < 1e-9);

    // Order-3 warp with 16 GCPs (4x4 grid) -> should pick order 3
    let mut tiepoints3 = Vec::new();
    for r in [0.0, 30.0, 60.0, 90.0] {
        for c in [0.0, 30.0, 60.0, 90.0] {
            let x = 500.0 + 10.0 * c + 1e-5 * c * c * c + 2e-5 * c * r * r;
            let y = 800.0 - 10.0 * r - 1.5e-5 * r * r * r;
            tiepoints3.extend_from_slice(&[c, r, 0.0, x, y, 0.0]);
        }
    }
    let fit3 = fit_gcps(&tiepoints3, false).unwrap();
    let poly3 = fit3.poly.expect("expected order-3 GcpPoly");
    assert_eq!(poly3.order, 3);
    assert!(fit3.residual_px < 0.05, "residual={}", fit3.residual_px);
    let (x3, y3) = poly3.pixel_to_crs(45.0, 45.0);
    let (c3, r3) = poly3.crs_to_pixel(x3, y3);
    assert!((c3 - 45.0).abs() < 0.05);
    assert!((r3 - 45.0).abs() < 0.05);

    // Only 4 non-linear GCPs (< 6) cannot fit order-2, falls back to affine
    let fit_small = fit_gcps(&tiepoints2[..24], false).unwrap();
    assert!(fit_small.poly.is_none());
    assert!(fit_small.residual_px > 0.05);
}

#[test]
fn fitted_cubic_inverts_off_center_uv2_term() {
    let mut tiepoints = Vec::new();
    for c in [0.0, 25.0, 50.0, 75.0, 100.0] {
        for r in [0.0, 25.0, 50.0, 75.0, 100.0] {
            let x = c + 1e-4 * c * r * r;
            let y = r + 5e-5 * c * r * r;
            tiepoints.extend_from_slice(&[c, r, 0.0, x, y, 0.0]);
        }
    }
    let fit = fit_gcps(&tiepoints, false).unwrap();
    let poly = fit.poly.expect("order-3 polynomial fit");
    assert_eq!(poly.order, 3);
    let (x, y) = poly.pixel_to_crs(80.0, 85.0);
    let (col, row) = poly.crs_to_pixel(x, y);
    assert!((col - 80.0).abs() < 1e-9, "got col={col}");
    assert!((row - 85.0).abs() < 1e-9, "got row={row}");
}

fn sample_linear_rpc(pixel_is_area: bool) -> RpcCoeffs {
    // Linear camera:
    // samp = 500 + 500 * ((lon - (-120.0)) / 0.5) => dlon/dsamp = 0.001
    // line = 400 + 400 * (-(lat - 37.0) / 0.4)   => dlat/dline = -0.001
    let mut line_num = [0.0; 20];
    let mut line_den = [0.0; 20];
    let mut samp_num = [0.0; 20];
    let mut samp_den = [0.0; 20];
    line_den[0] = 1.0;
    samp_den[0] = 1.0;
    samp_num[1] = 1.0; // linear in lon
    line_num[2] = -1.0; // linear in -lat
    RpcCoeffs {
        err_bias: 1.0,
        err_rand: 0.5,
        line_off: 400.0,
        samp_off: 500.0,
        lat_off: 37.0,
        long_off: -120.0,
        height_off: 100.0,
        line_scale: 400.0,
        samp_scale: 500.0,
        lat_scale: 0.4,
        long_scale: 0.5,
        height_scale: 500.0,
        line_num_coeff: line_num,
        line_den_coeff: line_den,
        samp_num_coeff: samp_num,
        samp_den_coeff: samp_den,
        pixel_is_area,
    }
}

#[test]
fn rpc_coeffs_validity_tangent_affine_and_gsd() {
    let rpc_area = sample_linear_rpc(true);
    assert!(rpc_area.is_valid());
    let aff_area = rpc_area.nominal_tangent_affine().unwrap();
    assert!((aff_area.a - 0.001).abs() < 1e-12);
    assert!((aff_area.e - (-0.001)).abs() < 1e-12);
    let (lon, lat) = aff_area.forward(500.0, 400.0);
    assert!((lon - (-120.0)).abs() < 1e-12);
    assert!((lat - 37.0).abs() < 1e-12);

    let (rx, ry) = rpc_area.nominal_deg_per_px().unwrap();
    assert!((rx - 0.001).abs() < 1e-12);
    assert!((ry - 0.001).abs() < 1e-12);

    // pixel_is_area = false shifts col0/row0 by +0.5
    let rpc_center = sample_linear_rpc(false);
    assert!(rpc_center.is_valid());
    let aff_center = rpc_center.nominal_tangent_affine().unwrap();
    let (lon_c, lat_c) = aff_center.forward(500.5, 400.5);
    assert!((lon_c - (-120.0)).abs() < 1e-12);
    assert!((lat_c - 37.0).abs() < 1e-12);
}

#[test]
fn rpc_coeffs_rejects_invalid_scales_non_finite_and_singular() {
    let mut r = sample_linear_rpc(true);
    r.line_scale = 0.0;
    assert!(!r.is_valid());

    let mut r = sample_linear_rpc(true);
    r.samp_scale = 0.0;
    assert!(!r.is_valid());

    let mut r = sample_linear_rpc(true);
    r.lat_scale = 0.0;
    assert!(!r.is_valid());

    let mut r = sample_linear_rpc(true);
    r.long_scale = 0.0;
    assert!(!r.is_valid());

    let mut r = sample_linear_rpc(true);
    r.height_scale = 0.0;
    assert!(!r.is_valid());

    let mut r = sample_linear_rpc(true);
    r.err_bias = f64::NAN;
    assert!(!r.is_valid());

    let mut r = sample_linear_rpc(true);
    r.samp_num_coeff[19] = f64::INFINITY;
    assert!(!r.is_valid());

    // Zero denominator
    let mut r = sample_linear_rpc(true);
    r.line_den_coeff = [0.0; 20];
    assert!(!r.is_valid());
    assert!(r.nominal_tangent_affine().is_none());
    assert!(r.nominal_deg_per_px().is_none());

    // Non-zero denominator array, but den[0] == 0 -> nominal_tangent_affine returns None
    let mut r = sample_linear_rpc(true);
    r.samp_den_coeff[0] = 0.0;
    r.samp_den_coeff[1] = 1.0;
    assert!(!r.is_valid());
    assert!(r.nominal_tangent_affine().is_none());

    // Singular Jacobian (line depends on lon same as samp, zero lat derivative)
    let mut r = sample_linear_rpc(true);
    r.line_num_coeff[2] = 0.0;
    r.line_num_coeff[1] = 1.0;
    assert!(!r.is_valid());
    assert!(r.nominal_tangent_affine().is_none());
}
