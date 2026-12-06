use super::*;

fn realistic_cubic_rpc() -> RpcModel {
    // Off-nadir sensor model with full degree-1/2/3 numerator & denominator terms and terrain parallax
    let mut line_num = [0.0; 20];
    line_num[0] = 0.0012;
    line_num[1] = 0.035;
    line_num[2] = -0.995;
    line_num[3] = 0.042;
    line_num[4] = 0.008;
    line_num[5] = -0.003;
    line_num[6] = 0.005;
    line_num[7] = -0.004;
    line_num[8] = 0.006;
    line_num[10] = 0.0015;
    line_num[11] = -0.0008;
    line_num[14] = 0.0011;
    line_num[15] = 0.0019;

    let mut line_den = [0.0; 20];
    line_den[0] = 1.0;
    line_den[1] = 0.004;
    line_den[2] = -0.007;
    line_den[3] = 0.002;
    line_den[7] = 0.001;

    let mut samp_num = [0.0; 20];
    samp_num[0] = -0.0009;
    samp_num[1] = 0.992;
    samp_num[2] = 0.048;
    samp_num[3] = 0.115; // ~57 m height shift across 500 m height scale
    samp_num[4] = -0.006;
    samp_num[5] = 0.004;
    samp_num[6] = -0.002;
    samp_num[7] = 0.005;
    samp_num[8] = -0.003;
    samp_num[10] = -0.0012;
    samp_num[11] = 0.0014;
    samp_num[12] = -0.0009;
    samp_num[15] = -0.0007;

    let mut samp_den = [0.0; 20];
    samp_den[0] = 1.0;
    samp_den[1] = -0.005;
    samp_den[2] = 0.003;
    samp_den[3] = -0.0015;
    samp_den[8] = 0.0012;

    let coeffs = RpcCoeffs {
        err_bias: 0.8,
        err_rand: 0.3,
        line_off: 2048.0,
        samp_off: 2048.0,
        lat_off: 37.75,
        long_off: -122.25,
        height_off: 250.0,
        line_scale: 2048.0,
        samp_scale: 2048.0,
        lat_scale: 0.08,
        long_scale: 0.10,
        height_scale: 500.0,
        line_num_coeff: line_num,
        line_den_coeff: line_den,
        samp_num_coeff: samp_num,
        samp_den_coeff: samp_den,
        pixel_is_area: false,
    };
    RpcModel::new(coeffs).unwrap()
}

#[test]
fn rpc00b_forward_inverse_roundtrip_subpixel() {
    let model = realistic_cubic_rpc();
    for &h in &[-50.0, 250.0, 900.0] {
        let bounds = crate::Bounds::from_array(model.wgs84_bounds(4096, 4096, h));
        for &row in &[0.0, 512.0, 2048.0, 3584.0, 4095.0] {
            for &col in &[0.0, 512.0, 2048.0, 3584.0, 4095.0] {
                let (lon, lat) = model.inverse_pixel_h(col, row, h);
                assert!(lon.is_finite() && lat.is_finite(), "col={col} row={row} h={h}");
                assert!(bounds.contains(lon, lat), "col={col} row={row} h={h}");
                let (rc, rr) = model.forward_lonlat_h(lon, lat, h);
                assert!(
                    (rc - col).abs() < 1e-6 && (rr - row).abs() < 1e-6,
                    "roundtrip mismatch col={col}->{rc}, row={row}->{rr}"
                );
            }
        }
    }
}

#[test]
fn rpc00b_overview_half_pixel_alignment_and_bounds() {
    let model = realistic_cubic_rpc();
    let (lon, lat) = model.inverse_pixel_h(0.0, 0.0, 250.0);
    let (u0, v0) = model.forward_to_ifd_uv(lon, lat, 250.0, 1.0, 1.0);
    assert!((u0 - 0.0).abs() < 1e-6 && (v0 - 0.0).abs() < 1e-6);

    // On 4x overview, IFD-0 pixel center 0.0 sits at corner 0.5 -> overview corner 0.125 -> overview center -0.375
    let (u4, v4) = model.forward_to_ifd_uv(lon, lat, 250.0, 4.0, 4.0);
    assert!((u4 - (-0.375)).abs() < 1e-6 && (v4 - (-0.375)).abs() < 1e-6);

    // Bounds & zoom range
    let b = model.wgs84_bounds(4096, 4096, 250.0);
    assert!(b[0] < -122.25 && b[2] > -122.25);
    assert!(b[1] < 37.75 && b[3] > 37.75);
    let (minz, maxz) = model.web_mercator_zoom_range(4096, 4096, 250.0);
    assert!(minz <= maxz && maxz >= 14);
}

#[test]
fn rpc00b_zero_denominator_returns_nan() {
    let mut coeffs = realistic_cubic_rpc().coeffs().clone();
    // Force denominator to zero at L = 1, P = 0, H = 0: line_den[0] = 1, line_den[1] = -1
    coeffs.long_scale = 1.0;
    coeffs.line_den_coeff = [0.0; 20];
    coeffs.line_den_coeff[0] = 1.0;
    coeffs.line_den_coeff[1] = -1.0;
    let model = RpcModel::new(coeffs).unwrap();
    let (s, l) = model.forward_lonlat_h(-121.25, 37.75, 250.0);
    assert!(s.is_nan() && l.is_nan());
}
