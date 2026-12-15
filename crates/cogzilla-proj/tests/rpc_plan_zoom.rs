use cogzilla_proj::{
    CoordPlan, CrsModel, RpcCoeffs, RpcModel, RpcPlanSpec, RpcZoomExt, TileCoord, fit_gcps,
};

fn unit_rpc() -> RpcCoeffs {
    let mut sample = [0.0; 20];
    let mut line = [0.0; 20];
    let mut den = [0.0; 20];
    sample[1] = 1.0;
    line[2] = 1.0;
    den[0] = 1.0;
    RpcCoeffs {
        err_bias: 0.0,
        err_rand: 0.0,
        long_off: 0.0,
        lat_off: 0.0,
        height_off: 0.0,
        samp_off: 0.0,
        line_off: 0.0,
        long_scale: 1.0,
        lat_scale: 1.0,
        height_scale: 1.0,
        samp_scale: 1.0,
        line_scale: 1.0,
        samp_num_coeff: sample,
        line_num_coeff: line,
        samp_den_coeff: den,
        line_den_coeff: den,
        pixel_is_area: false,
    }
}

#[test]
fn continuous_wide_rpc_uses_warped_diagonal() {
    let mut c = unit_rpc();
    c.pixel_is_area = true;
    c.samp_off = 512.0;
    c.samp_scale = 512.0;
    c.line_off = 1024.0;
    c.line_scale = 1024.0;
    c.long_scale = 100.0;
    c.line_num_coeff[2] = -1.0;
    let m = RpcModel::new(c).unwrap();
    assert_eq!(m.web_mercator_zoom_range(1024, 2048, 0.0), (4, 4));
}

#[test]
fn rpc_zoom_uses_resolution_at_requested_height() {
    let mut c = unit_rpc();
    c.samp_off = 127.5;
    c.line_off = 127.5;
    c.samp_scale = 1024.0;
    c.line_scale = 1024.0;
    c.lat_scale = 180.0 / 256.0;
    c.long_scale = c.lat_scale;
    c.height_scale = 1000.0;
    c.line_num_coeff[2] = -1.0;
    c.line_num_coeff[6] = 0.75;
    c.samp_num_coeff[5] = -0.75;
    let m = RpcModel::new(c).unwrap();
    assert_eq!(m.world_crs84_zoom_range(256, 256, 0.0), (10, 10));
    assert_eq!(m.world_crs84_zoom_range(256, 256, 1000.0), (8, 8));
}

#[test]
fn cubic_rpc_between_zeroes_survives_culling_and_keeps_exact_sample() {
    let tile = TileCoord::new(8, 128, 128);
    for (size, bias, expected) in [(16, -8.0, 2.997253), (64, 16.0, 26.997253)] {
        let mut c = unit_rpc();
        c.long_scale = 360.0 / 65536.0;
        c.long_off = c.long_scale / 2.0;
        c.line_num_coeff = c.samp_num_coeff;
        // L = t, sample = b + lat - t(t-7)(t-15)/16.
        c.samp_off = bias;
        c.samp_num_coeff[1] = -105.0 / 16.0;
        c.samp_num_coeff[2] = 1.0;
        c.samp_num_coeff[7] = 22.0 / 16.0;
        c.samp_num_coeff[11] = -1.0 / 16.0;
        let spec = RpcPlanSpec {
            rpc_height: 0.0,
            scale_x: 1.0,
            scale_y: 1.0,
            ifd_w: size,
            ifd_h: size,
        };
        let m = RpcModel::new(c).unwrap();
        let Some(CoordPlan::Exact2D { origin, u, v, .. }) =
            CoordPlan::<256>::build_rpc(&m, None, spec, tile)
        else {
            panic!("missing exact plan for {size}x{size} source");
        };
        assert!(
            (u[11] + origin.col as f32 - expected).abs() < 1e-5
                && (v[11] + origin.row as f32 - 11.0).abs() < 1e-5
        );
    }
}

#[test]
fn geographic_gcp_plan_uses_fitted_longitudes() {
    let mut gcps = Vec::new();
    for c in [0.0, 180.0, 360.0] {
        for r in [0.0, 90.0, 180.0] {
            gcps.extend([c, r, 0.0, c + r * r / 10000.0, 90.0 - r, 0.0]);
        }
    }
    let fit = fit_gcps(&gcps, false).unwrap();
    let tile = TileCoord::new(2, 0, 1);
    let Some(CoordPlan::Exact2D { origin, u, v, .. }) = CoordPlan::<256>::build(
        &CrsModel::WGS84,
        &fit.affine().invert().unwrap(),
        Some(fit.poly().unwrap()),
        360,
        180,
        tile,
    ) else {
        panic!("missing GCP tile");
    };
    let i = 128 * 256 + 128;
    assert!(
        (u[i] as f64 + origin.col as f64 - 224.434180).abs() < 1e-5
            && (v[i] as f64 + origin.row as f64 - 48.652940).abs() < 1e-5
    );
}

#[test]
fn antimeridian_rpc_scales_only_latitude_at_sixty_north() {
    use cogzilla_proj::{LatDegreesPerPixel, LonDegreesPerPixel, MercatorResolution};
    let mut c = unit_rpc();
    c.long_off = 180.0;
    c.lat_off = 60.0;
    c.samp_off = 127.5;
    c.line_off = 127.5;
    c.long_scale = 0.128;
    c.lat_scale = 0.00128;
    c.samp_scale = 128.;
    c.line_scale = 128.;
    c.line_num_coeff[2] = -1.;
    let rpc = RpcModel::new(c).unwrap();
    let (rx, ry) = rpc.deg_per_px_at_height(0.).unwrap();
    let res = MercatorResolution::from_degrees(LonDegreesPerPixel(rx), LatDegreesPerPixel(ry), 60.);
    assert!((res.x - 111.32).abs() < 0.01, "{res:?}");
    assert!((res.y - 2.2264).abs() < 0.001);
    assert_eq!(rpc.web_mercator_zoom_range(256, 256, 0.).1, 10);
}

#[test]
fn fractional_grid_cells_keep_last_pixel_overlap() {
    use cogzilla_proj::GridPlan;
    // The sole overlapping pixel is in the final 1.5-pixel cell on both axes.
    let grid =
        GridPlan::<24>::try_build(8, 8, |x, y| ((x - 23.) as f32, (y - 23.) as f32)).unwrap();
    assert!(grid.touches(8, 8));
    assert_eq!(grid.eval_uv(23, 23), (0., 0.));
    assert!(GridPlan::<24>::try_build(8, 8, |x, y| ((x - 24.) as f32, (y - 24.) as f32)).is_none());
}
