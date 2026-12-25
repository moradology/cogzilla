use crate::{RpcModel, RpcZoomExt};
use cogzilla_raster::RpcCoeffs;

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
fn rpc00b_web_mercator_zoom_range_is_ordered_and_deep() {
    let model = realistic_cubic_rpc();
    let (minz, maxz) = model.web_mercator_zoom_range(4096, 4096, 250.0);
    assert!(minz <= maxz && maxz >= 14);
}

#[test]
fn interior_terrain_footprint_widens_the_web_mercator_grid() {
    let model = realistic_cubic_rpc();
    let ground = |col: f64, row: f64| {
        let (s, l) = model.corner_to_rpc_samp_line(col, row);
        Some(model.inverse_pixel_h(s, l, 250.0))
    };
    let flat = model
        .wgs84_bounds(1024, 1024, 250.0)
        .to_unwrapped_bounds()
        .to_array();
    // Same perimeter, but terrain inside pushes the footprint to four times the extent.
    let [w, s, e, n] = flat;
    let (dx, dy) = (1.5 * (e - w), 1.5 * (n - s));
    let zooms = |bounds: [f64; 4]| {
        crate::rpc_web_mercator_zoom_range_with(&model, 1024, 1024, 250.0, &|| bounds, &ground)
    };
    let (min, max) = zooms(flat);
    let (wide_min, wide_max) = zooms([w - dx, s - dy, e + dx, n + dy]);
    assert_eq!(wide_max, max);
    assert!(wide_min < min, "{wide_min} vs {min}");
}
