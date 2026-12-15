//! Empirical Oracle #5: Projection-planning footprint & valid-sliver oracle.
//!
//! Tests `CoordPlan::<256>::build` against an independent per-pixel-center forward transform
//! across:
//! 1. Rotated UTM corner sliver (`Grid2D` at z=10)
//! 2. Exact 1-valid-pixel tile vs adjacent near-miss (`Grid2D` at z=11)
//! 3. Antimeridian ±180° seam (`Exact2D` at z=4, EPSG:3413)
//! 4. South Polar partial footprint (`Exact2D` at z=3, EPSG:3031)
//!
//! Unlike tests that skip pixels Cogzilla marked invalid, this oracle asserts validity AND
//! exact source `(col, row)` at EVERY geometrically unambiguous pixel center, plus verifies
//! that `src_pixel_bounds()` never clips any valid source pixel.

use cogzilla_proj::{Affine2D, CoordPlan, CrsModel, TileCoord, tile_bounds_3857};

/// Evaluate `(u, v)` from a `CoordPlan<256>` at output pixel `(px, py)` identically to `render.rs`.
fn eval_plan_uv(plan: &CoordPlan<256>, px: usize, py: usize) -> (f64, f64) {
    let (u, v) = match plan {
        CoordPlan::Separable1D { u, v, .. } => (u[px], v[py]),
        CoordPlan::Exact2D { u, v, .. } => {
            let idx = py * 256 + px;
            (u[idx], v[idx])
        }
        CoordPlan::Grid2D(grid) => grid.eval_uv(px, py),
    };
    (
        f64::from(u) + f64::from(plan.origin().col),
        f64::from(v) + f64::from(plan.origin().row),
    )
}

/// Independent per-pixel-center oracle checking every unambiguous valid AND invalid pixel.
#[allow(clippy::too_many_arguments)]
fn verify_plan_against_exact_centers(
    label: &str,
    crs: &CrsModel,
    crs_to_pixel: &Affine2D,
    ifd_w: u32,
    ifd_h: u32,
    tile: TileCoord,
    plan: &CoordPlan<256>,
    uv_tol: f32,
) -> (usize, usize) {
    let [min_x, min_y, max_x, max_y] = tile_bounds_3857(tile).to_array();
    let step_x = (max_x - min_x) / 256.0;
    let step_y = (max_y - min_y) / 256.0;
    let max_u_in = ifd_w as f64 - 0.5;
    let max_v_in = ifd_h as f64 - 0.5;
    let margin = 0.08_f64; // unambiguous interior/exterior margin (in source pixels)

    let (b_min_c, b_max_c, b_min_r, b_max_r) = plan.src_pixel_bounds();

    let mut unambiguous_valid = 0usize;
    let mut unambiguous_invalid = 0usize;

    for py in 0..256usize {
        let my = max_y - (py as f64 + 0.5) * step_y;
        for px in 0..256usize {
            let mx = min_x + (px as f64 + 0.5) * step_x;
            let (sx, sy) = cogzilla_proj::tiles::from_3857(crs, mx, my);
            let (pu, pv) = eval_plan_uv(plan, px, py);
            let plan_in = pu.is_finite()
                && pv.is_finite()
                && pu >= -0.5
                && pu <= max_u_in
                && pv >= -0.5
                && pv <= max_v_in;

            if !sx.is_finite() || !sy.is_finite() {
                unambiguous_invalid += 1;
                assert!(
                    !plan_in,
                    "{label}: pixel ({px},{py}) has non-finite source CRS but plan marked valid ({pu},{pv})"
                );
                continue;
            }

            let col = crs_to_pixel.a * sx + crs_to_pixel.b * sy + crs_to_pixel.c;
            let row = crs_to_pixel.d * sx + crs_to_pixel.e * sy + crs_to_pixel.f;
            let ref_u = col - 0.5;
            let ref_v = row - 0.5;
            let clearly_in = ref_u >= -0.5 + margin
                && ref_u <= (ifd_w as f64 - 0.5) - margin
                && ref_v >= -0.5 + margin
                && ref_v <= (ifd_h as f64 - 0.5) - margin;
            let clearly_out = ref_u < -0.5 - margin
                || ref_u > (ifd_w as f64 - 0.5) + margin
                || ref_v < -0.5 - margin
                || ref_v > (ifd_h as f64 - 0.5) + margin;

            if clearly_in {
                unambiguous_valid += 1;
                assert!(
                    plan_in,
                    "{label}: valid pixel ({px},{py}) erased by plan! ref=({ref_u:.3},{ref_v:.3}) plan=({pu:.3},{pv:.3})"
                );
                let du = (pu - ref_u).abs() as f32;
                let dv = (pv - ref_v).abs() as f32;
                assert!(
                    du <= uv_tol && dv <= uv_tol,
                    "{label}: coord error at ({px},{py}): ref=({ref_u:.3},{ref_v:.3}) plan=({pu:.3},{pv:.3}) err=({du:.3},{dv:.3}) > {uv_tol}"
                );
                let ic = col.floor() as i32;
                let ir = row.floor() as i32;
                assert!(
                    ic >= b_min_c && ic <= b_max_c && ir >= b_min_r && ir <= b_max_r,
                    "{label}: src_pixel_bounds ({b_min_c}..={b_max_c}, {b_min_r}..={b_max_r}) clipped valid source ({ic},{ir}) at tile ({px},{py})"
                );
            } else if clearly_out {
                unambiguous_invalid += 1;
                assert!(
                    !plan_in,
                    "{label}: out-of-bounds pixel ({px},{py}) falsely marked valid! ref=({ref_u:.3},{ref_v:.3}) plan=({pu:.3},{pv:.3})"
                );
            }
        }
    }

    (unambiguous_valid, unambiguous_invalid)
}

#[test]
fn proj_grid2d_rotated_utm_corner_sliver_preserves_every_valid_pixel() {
    // EPSG:32632 (UTM Zone 32N, central meridian 9°E).
    let crs = CrsModel::from_epsg(32632).expect("EPSG:32632");
    // Tile at z=10 over ~9°E, 48°N (high enough zoom to select Grid2D).
    let tile = TileCoord::new(10, 537, 355);
    let [min_x, min_y, max_x, max_y] = tile_bounds_3857(tile).to_array();
    // Anchor a 35-degree rotated 64x64 raster so one corner pokes cleanly into the tile's
    // bottom-right corner (~10% of the tile), leaving both valid and invalid pixels.
    let anchor_mx = min_x + 0.85 * (max_x - min_x);
    let anchor_my = min_y + 0.15 * (max_y - min_y);
    let (ax, ay) = cogzilla_proj::tiles::from_3857(&crs, anchor_mx, anchor_my);
    let px_m = (max_x - min_x) / 256.0 * 0.7; // ~0.7x tile pixel size
    let theta = 35.0_f64.to_radians();
    let (ct, st) = (theta.cos(), theta.sin());
    // Pixel-to-CRS affine: X = ax + ct*px_m*c - st*px_m*r, Y = ay - st*px_m*c - ct*px_m*r
    let p2c = Affine2D {
        a: ct * px_m,
        b: -st * px_m,
        c: ax,
        d: -st * px_m,
        e: -ct * px_m,
        f: ay,
    };
    let c2p = p2c.invert().expect("invertible rotated affine");

    let plan = CoordPlan::<256>::build(&crs, &c2p, None, 64, 64, tile)
        .expect("rotated corner sliver must NOT be culled");
    assert!(
        matches!(plan, CoordPlan::Grid2D(_)),
        "expected Grid2D at z=10, got {plan:?}"
    );
    let (valid, invalid) = verify_plan_against_exact_centers(
        "rotated_utm_sliver",
        &crs,
        &c2p,
        64,
        64,
        tile,
        &plan,
        0.15,
    );
    assert!(
        valid > 50 && invalid > 10_000,
        "rotated sliver must have both valid ({valid}) and invalid ({invalid}) regions"
    );
}

#[test]
fn proj_grid2d_single_valid_pixel_tile_vs_adjacent_near_miss() {
    // EPSG:32632 at z=11: place a tiny 1x1-pixel-equivalent raster dead-center on ONE tile pixel
    // (px=137, py=73) inside a Grid2D cell (NOT on a 17x17 control knot!).
    let crs = CrsModel::from_epsg(32632).expect("EPSG:32632");
    let tile = TileCoord::new(11, 1075, 710);
    let [min_x, min_y, max_x, max_y] = tile_bounds_3857(tile).to_array();
    let step_x = (max_x - min_x) / 256.0;
    let step_y = (max_y - min_y) / 256.0;
    // Choose (px=137, py=73): neither 137 nor 73 is a multiple of 16 (Grid2D knot spacing).
    let target_mx = min_x + (137.0 + 0.5) * step_x;
    let target_my = max_y - (73.0 + 0.5) * step_y;
    let (cx, cy) = cogzilla_proj::tiles::from_3857(&crs, target_mx, target_my);
    // Make a 2x2 raster of size ~0.85 tile pixels centered at (cx, cy) so ONLY (137, 73) hits it!
    let px_m = step_x * 0.40;
    let p2c = Affine2D {
        a: px_m,
        b: 0.0,
        c: cx - px_m,
        d: 0.0,
        e: -px_m,
        f: cy + px_m,
    };
    let c2p = p2c.invert().expect("invertible");

    let plan = CoordPlan::<256>::build(&crs, &c2p, None, 2, 2, tile)
        .expect("single-valid-pixel interior tile must NOT be culled");
    assert!(
        matches!(plan, CoordPlan::Exact2D { .. }),
        "tiny 2x2 raster whose cell span exceeds Grid2D threshold should promote to Exact2D, got {plan:?}"
    );
    let (valid, invalid) = verify_plan_against_exact_centers(
        "single_pixel_hit_exact2d",
        &crs,
        &c2p,
        2,
        2,
        tile,
        &plan,
        0.10,
    );
    assert_eq!(
        valid, 1,
        "expected exactly 1 unambiguous valid pixel, got {valid}"
    );
    assert!(invalid > 65_000);

    // Adjacent tile (x + 1) must be a clean near-miss -> None!
    let miss_tile = TileCoord::new(11, 1076, 710);
    assert!(
        CoordPlan::<256>::build(&crs, &c2p, None, 2, 2, miss_tile).is_none(),
        "adjacent non-overlapping tile must return None"
    );
}

#[test]
fn proj_exact2d_polar_antimeridian_and_south_pole_partial_footprints() {
    // 1) North Polar Stereographic (EPSG:3413) at z=2, x=0, y=0 (lon -180..-90, lat 66.5..85.05):
    // wide polar span forces Exact2D.
    let crs_n = CrsModel::from_epsg(3413).expect("EPSG:3413");
    let tile_n = TileCoord::new(2, 0, 0);
    let [min_x, min_y, max_x, max_y] = tile_bounds_3857(tile_n).to_array();
    let mid_mx = 0.5 * (min_x + max_x);
    let mid_my = 0.5 * (min_y + max_y);
    let (sx_c, sy_c) = cogzilla_proj::tiles::from_3857(&crs_n, mid_mx, mid_my);
    let px_m = 20_000.0;
    let p2c_n = Affine2D {
        a: px_m,
        b: 0.0,
        c: sx_c - 64.0 * px_m,
        d: 0.0,
        e: -px_m,
        f: sy_c + 64.0 * px_m,
    };
    let c2p_n = p2c_n.invert().expect("invertible");

    let plan_n = CoordPlan::<256>::build(&crs_n, &c2p_n, None, 128, 128, tile_n)
        .expect("EPSG:3413 polar tile must build");
    assert!(
        matches!(plan_n, CoordPlan::Exact2D { .. }),
        "expected Exact2D for z=2 polar tile, got {plan_n:?}"
    );
    let (valid_n, invalid_n) = verify_plan_against_exact_centers(
        "epsg3413_antimeridian",
        &crs_n,
        &c2p_n,
        128,
        128,
        tile_n,
        &plan_n,
        0.06,
    );
    assert!(
        valid_n > 500 && invalid_n > 500,
        "EPSG:3413 tile must have both valid ({valid_n}) and invalid ({invalid_n}) pixels"
    );

    // 2) South Polar Stereographic (EPSG:3031) partial footprint at z=2, x=2, y=3.
    let crs_s = CrsModel::from_epsg(3031).expect("EPSG:3031");
    let tile_s = TileCoord::new(2, 2, 3);
    let [smin_x, smin_y, smax_x, smax_y] = tile_bounds_3857(tile_s).to_array();
    let (ssx, ssy) =
        cogzilla_proj::tiles::from_3857(&crs_s, 0.5 * (smin_x + smax_x), 0.5 * (smin_y + smax_y));
    let px_ms = 20_000.0;
    let p2c_s = Affine2D {
        a: px_ms,
        b: 0.0,
        c: ssx - 64.0 * px_ms,
        d: 0.0,
        e: -px_ms,
        f: ssy + 64.0 * px_ms,
    };
    let c2p_s = p2c_s.invert().expect("invertible");

    let plan_s = CoordPlan::<256>::build(&crs_s, &c2p_s, None, 128, 128, tile_s)
        .expect("EPSG:3031 south polar tile must build");
    assert!(
        matches!(plan_s, CoordPlan::Exact2D { .. }),
        "expected Exact2D for z=2 south polar tile, got {plan_s:?}"
    );
    let (valid_s, invalid_s) = verify_plan_against_exact_centers(
        "epsg3031_south_polar",
        &crs_s,
        &c2p_s,
        128,
        128,
        tile_s,
        &plan_s,
        0.06,
    );
    assert!(
        valid_s > 500 && invalid_s > 500,
        "EPSG:3031 tile must have both valid ({valid_s}) and invalid ({invalid_s}) pixels"
    );
}

#[test]
fn large_grid_and_polynomial_plans_match_absolute_f64_pixels() {
    let tile = TileCoord::new(18, 196608, 131072);
    let [left, bottom, right, top] = tile_bounds_3857(tile).to_array();
    let dx = (right - left) / 256.0;
    let dy = (top - bottom) / 256.0;
    let base = 50_331_648.0;
    let affine = Affine2D {
        a: 1.0 / dx,
        b: 0.125 / dy,
        c: base - left / dx,
        d: 0.0,
        e: -1.0 / dy,
        f: top / dy,
    };
    let crs = CrsModel::WEB_MERCATOR;
    let grid = CoordPlan::<256>::build(&crs, &affine, None, 1 << 26, 256, tile).unwrap();
    assert!(matches!(grid, CoordPlan::Grid2D(_)));
    verify_plan_against_exact_centers(
        "large rotated affine",
        &crs,
        &affine,
        1 << 26,
        256,
        tile,
        &grid,
        1e-3,
    );

    let mut points = Vec::new();
    for x in [0.0, 128.0, 256.0] {
        for y in [0.0, 128.0, 256.0] {
            points.extend([
                base + x + y * y / 4096.0,
                y,
                0.0,
                left + x * dx,
                top - y * dy,
                0.0,
            ]);
        }
    }
    let fit = cogzilla_proj::fit_gcps(&points, false).unwrap();
    let poly = fit.poly().unwrap();
    let plan = CoordPlan::<256>::build(
        &crs,
        &fit.affine().invert().unwrap(),
        Some(poly),
        1 << 26,
        256,
        tile,
    )
    .unwrap();
    assert!(matches!(plan, CoordPlan::Exact2D { .. }));
    for y in 0..256 {
        for x in 0..256 {
            let (u, v) = eval_plan_uv(&plan, x, y);
            let row = y as f64 + 0.5;
            assert!((u - (base + x as f64 + row * row / 4096.0)).abs() < 1e-3);
            assert!((v - y as f64).abs() < 1e-3);
        }
    }
}
