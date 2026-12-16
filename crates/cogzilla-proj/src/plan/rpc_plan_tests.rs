use super::*;
use cogzilla_raster::RpcCoeffs;

fn make_off_nadir_rpc() -> RpcModel {
    let mut ln = [0.0; 20];
    let mut ld = [0.0; 20];
    let mut sn = [0.0; 20];
    let mut sd = [0.0; 20];
    ln[2] = -1.0;
    ln[3] = 0.03;
    ln[7] = 0.004;
    ld[0] = 1.0;
    sn[1] = 1.0;
    sn[3] = 0.20; // strong off-nadir parallax: 100 m relief across 500 m scale = 0.04 * 2048 = 82 px
    sn[8] = -0.005;
    sd[0] = 1.0;
    let coeffs = RpcCoeffs {
        err_bias: 0.0,
        err_rand: 0.0,
        line_off: 2048.0,
        samp_off: 2048.0,
        lat_off: 37.75,
        long_off: -122.25,
        height_off: 0.0,
        line_scale: 2048.0,
        samp_scale: 2048.0,
        lat_scale: 0.04,
        long_scale: 0.04,
        height_scale: 500.0,
        line_num_coeff: ln,
        line_den_coeff: ld,
        samp_num_coeff: sn,
        samp_den_coeff: sd,
        pixel_is_area: false,
    };
    RpcModel::new(coeffs).unwrap()
}

struct RidgeDem;
impl ElevationSampler for RidgeDem {
    fn sample_lonlat(&self, lon_deg: f64, _lat_deg: f64) -> Option<f64> {
        // Sharp 400 m ridge centred at -122.25 with ~100 m half-width (inside a z14 cell)
        let dx = (lon_deg - (-122.25)) / 0.0005;
        Some(400.0 * (-dx * dx).exp())
    }
    fn may_have_subcell_relief(&self) -> bool {
        true
    }
}

#[test]
fn constant_height_and_steep_dem_rpc_plans_use_exact_pixels() {
    let rpc = make_off_nadir_rpc();
    // Tile at z=14 covering (-122.25, 37.75)
    let n = 1u32 << 14;
    let tx = (((-122.25 + 180.0) / 360.0) * (n as f64)).floor() as u32;
    let lat_r = 37.75_f64.to_radians();
    let ty = (((1.0 - (lat_r.tan() + 1.0 / lat_r.cos()).ln() / std::f64::consts::PI) / 2.0)
        * (n as f64))
        .floor() as u32;
    let tile = TileCoord::new(14, tx, ty);

    let const_plan = CoordPlan::<256>::build_rpc(
        &rpc,
        None,
        RpcPlanSpec {
            rpc_height: 100.0,
            scale_x: 1.0,
            scale_y: 1.0,
            ifd_w: 4096,
            ifd_h: 4096,
        },
        tile,
    )
    .expect("constant height tile intersects");
    assert!(
        matches!(const_plan, CoordPlan::Exact2D { .. }),
        "nonlinear RPC needs per-pixel evaluation"
    );

    let dem = RidgeDem;
    let dem_plan = CoordPlan::<256>::build_rpc(
        &rpc,
        Some(&dem),
        RpcPlanSpec {
            rpc_height: 0.0,
            scale_x: 1.0,
            scale_y: 1.0,
            ifd_w: 4096,
            ifd_h: 4096,
        },
        tile,
    )
    .expect("DEM tile intersects");
    let CoordPlan::Exact2D { ref u, ref v, .. } = dem_plan else {
        panic!("steep ridge DEM must subdivide to Exact2D instead of aliasing on 17x17 Grid2D");
    };

    // Verify every pixel against exact RPC + DEM elevation (< 0.05 px)
    let [min_x, min_y, max_x, max_y] = tile_bounds_3857(tile).to_array();
    let step_x = (max_x - min_x) / 256.0;
    let step_y = (max_y - min_y) / 256.0;
    let mut max_err = 0.0f64;
    for py in 0..256 {
        let my = max_y - (py as f64 + 0.5) * step_y;
        for px in 0..256 {
            let mx = min_x + (px as f64 + 0.5) * step_x;
            let (lon, lat) = mercator_to_lonlat_deg(mx, my);
            let h = dem.sample_lonlat(lon, lat).unwrap();
            let (eu, ev) = rpc.forward_to_ifd_uv(lon, lat, h, 1.0, 1.0);
            let idx = py * 256 + px;
            max_err = max_err
                .max((u[idx] as f64 + f64::from(dem_plan.origin().col) - eu).abs())
                .max((v[idx] as f64 + f64::from(dem_plan.origin().row) - ev).abs());
        }
    }
    assert!(max_err < 0.05, "steep DEM Exact2D max_err={max_err}");
}

#[test]
fn global_geographic_half_cell_antimeridian_clamps_without_seam() {
    // Global 0.25° GFS grid: cell centers -180.0 .. 179.75 -> outer bounds [-180.125, 179.875]
    let pixel_to_crs = Affine2D {
        a: 0.25,
        b: 0.0,
        c: -180.125,
        d: 0.0,
        e: -0.25,
        f: 90.125,
    };
    let crs_to_pixel = pixel_to_crs.invert().unwrap();
    // Rightmost z=4 tile touching 180° (lon in [157.5°, 180.0°])
    let tile = TileCoord::new(4, 15, 6);
    let plan = CoordPlan::<256>::build(&CrsModel::WGS84, &crs_to_pixel, None, 1440, 721, tile)
        .expect("antimeridian tile intersects global GFS grid");
    let CoordPlan::Separable1D {
        ref u,
        src_min_col,
        src_max_col,
        ..
    } = plan
    else {
        panic!("expected Separable1D for global Geographic grid");
    };
    // Every pixel including lon in (179.875°, 180.0°] must stay inside valid sample bounds
    assert!(
        u[255] <= 1439.5,
        "rightmost pixel at ~179.96° must clamp into [-0.5, 1439.5], got {}",
        u[255]
    );
    // Must NOT wrap src_min_col back to 0 (which would fetch every chunk around the globe)
    assert!(
        src_min_col > 1300 && src_max_col == 1439,
        "bounds={src_min_col}..={src_max_col}"
    );
}

#[test]
fn fill_adaptive_grid_jump_guard_subdivides_branch_cut() {
    // Synthetic antimeridian wrap on a 16x16 cell over a 100x100 source raster:
    // left half maps near u=95, right half wraps to u=5, and the exact midpoint (xm=7)
    // happens to return u=50 so err_m would be small without jump_guard.
    let project = |px: usize, py: usize| -> (f32, f32) {
        let u = if px < 7 {
            95.0
        } else if px == 7 {
            50.0
        } else {
            5.0
        };
        (u, py as f32)
    };
    let cfg = AdaptiveGridConfig {
        origin: Default::default(),
        grid_w: 16,
        grid_h: 16,
        halo: 0,
        out_w: 16,
        out_h: 16,
        src_w: 100.0,
        src_h: 100.0,
        check_subcell: false,
        jump_guard: true,
    };
    let mut u = vec![f32::NAN; 16 * 16];
    let mut v = vec![f32::NAN; 16 * 16];
    let bounds = fill_adaptive_grid(&cfg, project, |_, _, _, _| false, &mut u, &mut v);
    assert!(bounds.any_in);
    // Every pixel must match the true step function rather than being smeared linearly.
    for py in 0..16 {
        for px in 0..16 {
            let (eu, ev) = project(px, py);
            let idx = py * 16 + px;
            assert!(
                (u[idx] - eu).abs() < 1e-3 && (v[idx] - ev).abs() < 1e-3,
                "pixel ({px},{py}) smeared across branch cut: got ({}, {}), expected ({eu}, {ev})",
                u[idx],
                v[idx]
            );
        }
    }
}

#[test]
fn fill_adaptive_grid_halo_excludes_border_from_any_in() {
    // 8x8 interior + 2px halo => 12x12 grid. Only px == 0 (halo) lands inside [0..100].
    let cfg = AdaptiveGridConfig {
        origin: Default::default(),
        grid_w: 12,
        grid_h: 12,
        halo: 2,
        out_w: 8,
        out_h: 8,
        src_w: 100.0,
        src_h: 100.0,
        check_subcell: false,
        jump_guard: true,
    };
    let mut u = vec![f32::NAN; 12 * 12];
    let mut v = vec![f32::NAN; 12 * 12];
    let bounds = fill_adaptive_grid(
        &cfg,
        |px, py| (5.0 - (px as f32) * 4.0, py as f32),
        |_, _, _, _| false,
        &mut u,
        &mut v,
    );
    // px=0 -> u=5 (in halo), px=1 -> u=1 (in halo), px>=2 (interior) -> u <= -3 (out of bounds)
    assert!(!bounds.any_in, "halo-only intersection must not set any_in");
    assert!((bounds.min_u - 1.0).abs() < 1e-3 && (bounds.max_u - 5.0).abs() < 1e-3);
}

#[test]
fn fill_adaptive_grid_check_subcell_catches_quarter_point_bump() {
    // Bump localized around (px=4, py=4) = (1/4, 1/4) of a 16x16 cell; corners, center,
    // and edge midpoints are exact linear (px, py) so only check_subcell detects it.
    let project = |px: usize, py: usize| -> (f32, f32) {
        let bump = if px == 3 && py == 3 { 2.0 } else { 0.0 };
        (px as f32 + bump, py as f32)
    };
    let cfg = AdaptiveGridConfig {
        origin: Default::default(),
        grid_w: 16,
        grid_h: 16,
        halo: 0,
        out_w: 16,
        out_h: 16,
        src_w: 100.0,
        src_h: 100.0,
        check_subcell: true,
        jump_guard: true,
    };
    let mut u = vec![f32::NAN; 16 * 16];
    let mut v = vec![f32::NAN; 16 * 16];
    fill_adaptive_grid(&cfg, project, |_, _, _, _| false, &mut u, &mut v);
    assert!(
        (u[3 * 16 + 3] - 5.0).abs() < 1e-3,
        "check_subcell must detect quarter-point bump at (3,3), got {}",
        u[3 * 16 + 3]
    );
}

#[test]
fn fill_adaptive_grid_catches_5x5_symmetric_equator_inflection_3268() {
    // #3268 reproducer: 5x5 cell (w=4, h=4) with odd-symmetric curvature (like Mercator
    // straddling the equator) where corners AND midpoints are collinear (0 error), so
    // only quarter-point validation detects the 3.17 px inflection at (1,1) and (3,3).
    let project = |px: usize, py: usize| -> (f32, f32) {
        let t = (py as f32 - 2.0) / 2.0; // -1, -0.5, 0, +0.5, +1
        let odd_curve = (t - t * t * t) * 8.45; // 0 at t=-1,0,+1; +/-3.17 at t=+/-0.5
        (px as f32, py as f32 + odd_curve)
    };
    let cfg = AdaptiveGridConfig {
        origin: Default::default(),
        grid_w: 5,
        grid_h: 5,
        halo: 0,
        out_w: 5,
        out_h: 5,
        src_w: 100.0,
        src_h: 100.0,
        check_subcell: true,
        jump_guard: true,
    };
    let mut u = vec![f32::NAN; 25];
    let mut v = vec![f32::NAN; 25];
    fill_adaptive_grid(&cfg, project, |_, _, _, _| false, &mut u, &mut v);
    for py in 0..5 {
        for px in 0..5 {
            let (eu, ev) = project(px, py);
            let idx = py * 5 + px;
            assert!(
                (u[idx] - eu).abs() <= 0.05 && (v[idx] - ev).abs() <= 0.05,
                "5x5 symmetric inflection missed at ({px},{py}): got ({}, {}), expected ({eu}, {ev})",
                u[idx],
                v[idx]
            );
        }
    }
}

#[test]
fn fill_adaptive_grid_skips_all_nan_cell() {
    let calls = std::cell::Cell::new(0usize);
    let cfg = AdaptiveGridConfig {
        origin: Default::default(),
        grid_w: 16,
        grid_h: 16,
        halo: 0,
        out_w: 16,
        out_h: 16,
        src_w: 100.0,
        src_h: 100.0,
        check_subcell: false,
        jump_guard: true,
    };
    let mut u = vec![f32::NAN; 16 * 16];
    let mut v = vec![f32::NAN; 16 * 16];
    let bounds = fill_adaptive_grid(
        &cfg,
        |_px, _py| {
            calls.set(calls.get() + 1);
            (f32::NAN, f32::NAN)
        },
        |_, _, _, _| true,
        &mut u,
        &mut v,
    );
    assert!(!bounds.any_in);
    // Only the 4 top-level corners should be evaluated before skip_all_nan_cell returns.
    assert_eq!(calls.get(), 4);
}

#[test]
fn coord_plan_debug_formats_concisely() {
    let plan: CoordPlan<4> = CoordPlan::Separable1D {
        origin: Default::default(),
        u: Box::new([0.0, 1.0, 2.0, 3.0]),
        v: Box::new([0.0, 1.0, 2.0, 3.0]),
        src_min_col: 0,
        src_max_col: 3,
        src_min_row: 0,
        src_max_row: 3,
        all_in_bounds: true,
    };
    let dbg = format!("{plan:?}");
    assert!(dbg.contains("CoordPlan::Separable1D"));
    assert!(dbg.contains("all_in_bounds: true"));
}

#[test]
fn grid2d_has_seam_or_curvature_detects_antimeridian_and_pole_curvature() {
    let mut grid_u = [0.0f32; GRID_DIM * GRID_DIM];
    let mut grid_v = [0.0f32; GRID_DIM * GRID_DIM];
    for gy in 0..GRID_DIM {
        for gx in 0..GRID_DIM {
            grid_u[gy * GRID_DIM + gx] = (gx as f32) * 2.0;
            grid_v[gy * GRID_DIM + gx] = (gy as f32) * 2.0;
        }
    }
    assert!(
        !grid2d_has_seam_or_curvature(&grid_u, &grid_v, 1440.0, 1440.0),
        "smooth affine grid must pass"
    );

    // Antimeridian wrap on rightmost column (gx = 16), mimicking UPSArcticWGS84Quad/5/15/14.
    let mut right_seam_u = grid_u;
    for gy in 0..GRID_DIM {
        right_seam_u[gy * GRID_DIM + (GRID_DIM - 1)] = 1439.5;
    }
    assert!(
        grid2d_has_seam_or_curvature(&right_seam_u, &grid_v, 1440.0, 1440.0),
        "right-edge antimeridian jump must be detected"
    );

    // Antimeridian wrap in center column (gx = 8), mimicking EPSG:3995 bbox centered on x=0.
    let mut center_seam_u = grid_u;
    for gy in 0..GRID_DIM {
        for gx in 8..GRID_DIM {
            center_seam_u[gy * GRID_DIM + gx] = 1430.0 - ((gx - 8) as f32) * 2.0;
        }
    }
    assert!(
        grid2d_has_seam_or_curvature(&center_seam_u, &grid_v, 1440.0, 1440.0),
        "interior antimeridian jump must be detected"
    );

    // Local curvature (> 0.05 px midpoint error => |d2| > 0.4) in corner cell (0,0) only.
    let mut curved_u = grid_u;
    curved_u[0] += 1.0;
    assert!(
        grid2d_has_seam_or_curvature(&curved_u, &grid_v, 1440.0, 1440.0),
        "corner curvature > 0.05 px must be detected"
    );

    // Non-finite knot must also be rejected.
    let mut nan_u = grid_u;
    nan_u[GRID_DIM * GRID_DIM - 1] = f32::NAN;
    assert!(
        grid2d_has_seam_or_curvature(&nan_u, &grid_v, 1440.0, 1440.0),
        "non-finite knot must be rejected"
    );
}

#[test]
fn fill_adaptive_grid_jump_guard_catches_single_corner_wrap() {
    // Only the bottom-right corner wraps across the antimeridian (from u=5 to u=95).
    let project = |px: usize, py: usize| -> (f32, f32) {
        let u = if px >= 12 && py >= 12 { 95.0 } else { 5.0 };
        (u, py as f32)
    };
    let cfg = AdaptiveGridConfig {
        origin: Default::default(),
        grid_w: 16,
        grid_h: 16,
        halo: 0,
        out_w: 16,
        out_h: 16,
        src_w: 100.0,
        src_h: 100.0,
        check_subcell: false,
        jump_guard: true,
    };
    let mut u = vec![f32::NAN; 16 * 16];
    let mut v = vec![f32::NAN; 16 * 16];
    fill_adaptive_grid(&cfg, project, |_, _, _, _| false, &mut u, &mut v);
    for py in 0..16 {
        for px in 0..16 {
            let (eu, ev) = project(px, py);
            let idx = py * 16 + px;
            assert!(
                (u[idx] - eu).abs() < 1e-3 && (v[idx] - ev).abs() < 1e-3,
                "pixel ({px},{py}) smeared: got ({}, {}), expected ({eu}, {ev})",
                u[idx],
                v[idx]
            );
        }
    }
}

struct NodataDem;
impl ElevationSampler for NodataDem {
    fn sample_lonlat(&self, _lon_deg: f64, _lat_deg: f64) -> Option<f64> {
        None
    }
}

#[test]
fn build_rpc_low_zoom_off_tile_dem_fallback_and_overview_scale() {
    let rpc = make_off_nadir_rpc();

    // Tile completely outside RPC footprint (opposite hemisphere) returns None
    let far_tile = TileCoord::new(14, 12000, 8000);
    assert!(
        CoordPlan::<256>::build_rpc(
            &rpc,
            None,
            RpcPlanSpec {
                rpc_height: 0.0,
                scale_x: 1.0,
                scale_y: 1.0,
                ifd_w: 4096,
                ifd_h: 4096,
            },
            far_tile,
        )
        .is_none()
    );

    // A low-zoom overview tile still returns the source window for its exact samples.
    let n8 = 1u32 << 8;
    let tx8 = (((-122.25 + 180.0) / 360.0) * (n8 as f64)).floor() as u32;
    let lat_r = 37.75_f64.to_radians();
    let ty8 = (((1.0 - (lat_r.tan() + 1.0 / lat_r.cos()).ln() / std::f64::consts::PI) / 2.0)
        * (n8 as f64))
        .floor() as u32;
    let low_z_tile = TileCoord::new(8, tx8, ty8);
    let low_plan = CoordPlan::<64>::build_rpc(
        &rpc,
        None,
        RpcPlanSpec {
            rpc_height: 50.0,
            scale_x: 2.0,
            scale_y: 2.0,
            ifd_w: 2048,
            ifd_h: 2048,
        },
        low_z_tile,
    )
    .expect("z=8 tile covers RPC scene");
    assert!(matches!(low_plan, CoordPlan::Exact2D { .. }));
    let (c0, c1, r0, r1) = low_plan.src_pixel_bounds();
    assert!(c0 >= 0 && c0 <= c1 && c1 < 2048);
    assert!(r0 >= 0 && r0 <= r1 && r1 < 2048);
    let (tx0, tx1, ty0, ty1) = low_plan
        .src_tile_range(256, 256, 8, 8)
        .expect("valid tile grid yields a non-empty tile range");
    assert!(tx0 <= tx1 && tx1 < 8 && ty0 <= ty1 && ty1 < 8);

    // Nodata DEM falls back to RpcPlanSpec::rpc_height identically to dem = None
    let n14 = 1u32 << 14;
    let tx14 = (((-122.25 + 180.0) / 360.0) * (n14 as f64)).floor() as u32;
    let ty14 = (((1.0 - (lat_r.tan() + 1.0 / lat_r.cos()).ln() / std::f64::consts::PI) / 2.0)
        * (n14 as f64))
        .floor() as u32;
    let tile14 = TileCoord::new(14, tx14, ty14);
    let spec_ov = RpcPlanSpec {
        rpc_height: 125.0,
        scale_x: 2.0,
        scale_y: 2.0,
        ifd_w: 2048,
        ifd_h: 2048,
    };
    let plan_none = CoordPlan::<256>::build_rpc(&rpc, None, spec_ov, tile14).unwrap();
    let nodata = NodataDem;
    let plan_nodata = CoordPlan::<256>::build_rpc(&rpc, Some(&nodata), spec_ov, tile14).unwrap();
    assert_eq!(plan_none.src_pixel_bounds(), plan_nodata.src_pixel_bounds());
    assert_eq!(plan_none.all_in_bounds(), plan_nodata.all_in_bounds());

    // Verify the center sample matches exact forward_to_ifd_uv at overview scale (2.0, 2.0)
    let CoordPlan::Exact2D { ref u, ref v, .. } = plan_none else {
        panic!("expected per-pixel RPC overview coordinates");
    };
    let [min_x, min_y, max_x, max_y] = tile_bounds_3857(tile14).to_array();
    let step_x = (max_x - min_x) / 256.0;
    let step_y = (max_y - min_y) / 256.0;
    let (lon_c, lat_c) = mercator_to_lonlat_deg(
        min_x + (128.0 + 0.5) * step_x,
        max_y - (128.0 + 0.5) * step_y,
    );
    let (eu, ev) = rpc.forward_to_ifd_uv(lon_c, lat_c, 125.0, 2.0, 2.0);
    let mid_idx = 128 * 256 + 128;
    assert!((u[mid_idx] as f64 + f64::from(plan_none.origin().col) - eu).abs() < 1e-3);
    assert!((v[mid_idx] as f64 + f64::from(plan_none.origin().row) - ev).abs() < 1e-3);
}

#[test]
fn coord_plan_debug_variants_and_zero_size_adaptive_grid() {
    let grid_plan: CoordPlan<4> =
        CoordPlan::Grid2D(GridPlan::try_build(1, 1, |_, _| (0.0, 0.0)).unwrap());
    let exact_plan: CoordPlan<4> = CoordPlan::Exact2D {
        origin: Default::default(),
        u: vec![0.0; 16].into_boxed_slice(),
        v: vec![0.0; 16].into_boxed_slice(),
        src_min_col: 1,
        src_max_col: 2,
        src_min_row: 1,
        src_max_row: 2,
        all_in_bounds: false,
    };
    assert!(format!("{grid_plan:?}").contains("CoordPlan::Grid2D"));
    assert!(format!("{exact_plan:?}").contains("CoordPlan::Exact2D"));
    assert!(!grid_plan.all_in_bounds());
    assert_eq!(exact_plan.src_pixel_bounds(), (1, 2, 1, 2));
    assert_eq!(
        exact_plan.src_pixel_window(10, 10),
        cogzilla_raster::PixelWindow::new(1..3, 1..3)
    );
    // Clamps to raster size and rejects zero-sized rasters
    assert_eq!(
        exact_plan.src_pixel_window(2, 2),
        cogzilla_raster::PixelWindow::new(1..2, 1..2)
    );
    assert_eq!(exact_plan.src_pixel_window(1, 10), None);
    assert_eq!(exact_plan.src_pixel_window(0, 10), None);

    // Zero-sized adaptive grid returns empty default bounds without panicking
    let cfg = AdaptiveGridConfig {
        origin: Default::default(),
        grid_w: 0,
        grid_h: 0,
        halo: 0,
        out_w: 0,
        out_h: 0,
        src_w: 10.0,
        src_h: 10.0,
        check_subcell: false,
        jump_guard: true,
    };
    let bounds = fill_adaptive_grid(
        &cfg,
        |_, _| (0.0, 0.0),
        |_, _, _, _| false,
        &mut [],
        &mut [],
    );
    assert!(!bounds.any_in);
}

#[test]
fn checked_src_bounds_handles_large_dimensions_and_src_tile_range_guards_zero() {
    // Dimensions >= 2^31 must not overflow `i32` or collapse valid start-of-raster windows.
    for huge_dim in [2_147_483_648u32, 2_147_483_649u32, u32::MAX] {
        assert_eq!(
            checked_src_bounds(0.0, 10.0, 0.0, 10.0, huge_dim, 256),
            Some((0, 11, 0, 11))
        );
        assert_eq!(
            checked_src_bounds(0.0, 10.0, 0.0, 10.0, 256, huge_dim),
            Some((0, 11, 0, 11))
        );
        assert!(src_window_all_in_bounds(
            0.0, 10.0, 0.0, 10.0, huge_dim, 256
        ));
        assert!(src_window_all_in_bounds(
            0.0, 10.0, 0.0, 10.0, 256, huge_dim
        ));
    }

    // Coordinates beyond i32::MAX cleanly return None rather than truncating.
    assert_eq!(
        checked_src_bounds(0.0, 3.0e9, 0.0, 10.0, u32::MAX, 256),
        None
    );

    // Zero dimensions and non-finite coordinates return None / false.
    assert_eq!(checked_src_bounds(0.0, 10.0, 0.0, 10.0, 0, 256), None);
    assert_eq!(checked_src_bounds(0.0, 10.0, 0.0, 10.0, 256, 0), None);
    assert_eq!(
        checked_src_bounds(f32::NAN, 10.0, 0.0, 10.0, 256, 256),
        None
    );
    assert_eq!(
        checked_src_bounds(0.0, f32::INFINITY, 0.0, 10.0, 256, 256),
        None
    );
    assert!(!src_window_all_in_bounds(0.0, -2.0, 0.0, 0.0, 0, 256));
    assert!(!src_window_all_in_bounds(
        f32::NAN,
        10.0,
        0.0,
        10.0,
        256,
        256
    ));

    // CoordPlan::src_tile_range handles zero tile sizes, empty tile grids, and out-of-range windows.
    let plan = CoordPlan::<2>::Separable1D {
        origin: Default::default(),
        u: Box::new([512.0, 600.0]),
        v: Box::new([256.0, 300.0]),
        src_min_col: 512,
        src_max_col: 601,
        src_min_row: 256,
        src_max_row: 301,
        all_in_bounds: true,
    };
    assert_eq!(plan.src_tile_range(0, 256, 8, 8), None);
    assert_eq!(plan.src_tile_range(256, 0, 8, 8), None);
    assert_eq!(plan.src_tile_range(256, 256, 0, 8), None);
    assert_eq!(plan.src_tile_range(256, 256, 8, 0), None);
    // Pixel range 512..=601 starts at tile column 2, outside a 2-tile-wide grid (0..=1).
    assert_eq!(plan.src_tile_range(256, 256, 2, 8), None);
    assert_eq!(plan.src_tile_range(256, 256, 4, 4), Some((2, 2, 1, 1)));
}
