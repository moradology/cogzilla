use super::*;

#[test]
fn wide_ring_overlaps_shifted_dateline_leaf() {
    let xs = (0..22).map(|i| 179.5 + (i % 11) as f64).collect();
    let ys = (0..22).map(|i| if i < 11 { -0.5 } else { 0.5 }).collect();
    let grid = CurvilinearGrid2D::new("lon", "lat", 11, 2, xs, ys, true).unwrap();
    // [-176, 176] shifted east by one turn contains cell 7, spanning [186, 187].
    let [x0, y0, x1, y1] = grid
        .covering_pixel_bounds_for_crs_bbox(-176.0, -2.0, 176.0, 2.0)
        .unwrap();
    assert!(x0 <= 7 && x1 > 7 && y0 == 0 && y1 == 2);
    assert!(!grid.intersects_crs_bbox(-160.0, -2.0, 160.0, 2.0));
}

fn make_rotated_swath(
    w: u32,
    h: u32,
    origin_lon: f64,
    origin_lat: f64,
    theta_deg: f64,
) -> CurvilinearGrid2D {
    let th = theta_deg.to_radians();
    let (st, ct) = th.sin_cos();
    let mut xs = Vec::with_capacity((w * h) as usize);
    let mut ys = Vec::with_capacity((w * h) as usize);
    let sx = 0.12;
    let sy = 0.09;
    for r in 0..h {
        for c in 0..w {
            let u = c as f64;
            let v = r as f64;
            // Rotated + nonlinear sinusoidal swath curvature
            let curve_x = 0.015 * (v * 0.18).sin() + 0.0008 * u * v;
            let curve_y = 0.012 * (u * 0.14).cos() - 0.0005 * u * v;
            let lx = u * sx + curve_x;
            let ly = v * sy + curve_y;
            let lon = origin_lon + lx * ct - ly * st;
            let lat = origin_lat + lx * st + ly * ct;
            xs.push(lon);
            ys.push(lat);
        }
    }
    CurvilinearGrid2D::new("lon", "lat", w, h, xs, ys, true).unwrap()
}

#[test]
fn planar_quads_in_wide_geographic_patch_round_trip() {
    let g = CurvilinearGrid2D::new(
        "lon",
        "lat",
        3,
        2,
        vec![0., 60., 120., 0., 60., 120.],
        vec![60., 60., 60., 70., 70., 70.],
        true,
    )
    .unwrap();
    assert_eq!(g.pixel_to_crs(1., 1.), (30., 65.));
    let mut cursor = CurvilinearCursor::new();
    for _ in 0..2 {
        assert_eq!(
            g.crs_to_pixel_with_cursor(30., 65., &mut cursor),
            Some((1., 1.))
        );
    }
    assert_eq!(g.crs_to_pixel(30., 65.), Some((1., 1.)));
}

#[test]
fn overlapping_quads_in_one_patch_ignore_cursor_history() {
    let g = CurvilinearGrid2D::new(
        "x",
        "y",
        6,
        2,
        vec![1., 0., -1., 0., 1.5, 0., 2., 0., -2., 0., 2.5, 0.],
        vec![0., 1., 0., -1., 0., 1.5, 0., 2., 0., -2., 0., 2.5],
        false,
    )
    .unwrap();
    let mut cursor = CurvilinearCursor::new();
    assert_eq!(
        g.crs_to_pixel_with_cursor(1.125, 1.125, &mut cursor),
        Some((5., 1.25))
    );
    assert_eq!(g.crs_to_pixel(0.875, 0.875), Some((1., 1.25)));
    assert_eq!(
        g.crs_to_pixel_with_cursor(0.875, 0.875, &mut cursor),
        Some((1., 1.25))
    );
}

#[test]
fn spherical_bounds_include_edge_and_interior_latitude_extrema() {
    let g = CurvilinearGrid2D::new(
        "lon",
        "lat",
        2,
        2,
        vec![-60., 60., -60., 60.],
        vec![85., 85., 86., 86.],
        true,
    )
    .unwrap();
    let (_, lat) = g.pixel_to_crs(1., 1.);
    assert!((lat - 87.746525).abs() < 1e-6);
    for row in [0., 1., 2.] {
        let (x, y) = g.pixel_to_crs(1., row);
        assert!(
            point_in_aabb2(x, y, &g.bounds),
            "{x}, {y} outside {:?}",
            g.bounds
        );
        assert!(g.intersects_crs_bbox(x, y, x, y));
        let (c, r) = g.crs_to_pixel(x, y).unwrap();
        assert!((c - 1.).hypot(r - row) < 1e-8);
    }
    // The pole lies strictly inside this quad and none of its edges reaches it.
    let polar = CurvilinearGrid2D::new(
        "lon",
        "lat",
        2,
        2,
        vec![-135., -45., 135., 45.],
        vec![85.; 4],
        true,
    )
    .unwrap();
    assert_eq!(polar.bounds, [-180., polar.bounds[1], 180., 90.]);
}

#[test]
fn boundary_bounds_follow_bilinear_half_cell_extrapolation() {
    let g = CurvilinearGrid2D::new(
        "x",
        "y",
        2,
        2,
        vec![0., 0.01, 0., 1.],
        vec![0., 0., 1., 1.],
        false,
    )
    .unwrap();
    let (x, y) = g.pixel_to_crs(1.99, 1.99);
    assert!((x - 2.212799).abs() < 1e-12 && (y - 1.49).abs() < 1e-12);
    assert!(g.intersects_crs_bbox(x, y, x, y));
    let (c, r) = g.crs_to_pixel(x, y).unwrap();
    assert!((c - 1.99).hypot(r - 1.99) < 1e-8);
}

#[test]
fn stalled_singular_inverse_recovers_a_verified_root() {
    let g = CurvilinearGrid2D::new(
        "x",
        "y",
        2,
        2,
        vec![0., 1., 2., 3.],
        vec![0.25, -0.25, -0.25, 0.25],
        false,
    )
    .unwrap();
    let target = (1.5, -0.03125);
    let roots = [(0.75, 1.125), (1.25, 0.875)];
    for (c, r) in roots {
        assert_eq!(g.pixel_to_crs(c, r), target);
    }
    let (c, r) = g.crs_to_pixel(target.0, target.1).unwrap();
    assert!(roots.iter().any(|&(a, b)| (c - a).hypot(r - b) < 1e-10));
    assert_eq!(g.pixel_to_crs(c, r), target);
    assert!(g.crs_to_pixel(1.5, 0.03125).is_none());
}

#[test]
fn missing_column_limits_extrapolation_to_half_a_cell() {
    let g = CurvilinearGrid2D::new(
        "x",
        "y",
        3,
        2,
        vec![0., 1., f64::NAN, 0., 1., f64::NAN],
        vec![0., 0., 0., 1., 1., 1.],
        false,
    )
    .unwrap();
    assert_eq!(g.crs_to_pixel(1.5, 0.5), Some((2., 1.)));
    assert_eq!(g.crs_to_pixel(1.75, 0.5), None);
    assert!(g.pixel_to_crs(2.25, 1.).0.is_nan());
    assert!(g.pixel_to_crs(-0.25, 1.).0.is_nan());
}

#[test]
fn rotated_and_curved_swath_round_trips_under_1e4_px() {
    let g = make_rotated_swath(40, 36, -124.0, 34.0, 32.0);
    assert!(!g.crosses_antimeridian);
    for &(col, row) in &[
        (0.5, 0.5),
        (5.5, 4.5),
        (15.25, 16.75),
        (23.81, 19.37),
        (38.9, 34.85),
        (0.2, 0.2),   // outer half-cell margin
        (39.8, 35.8), // far outer half-cell margin
    ] {
        let (lon, lat) = g.pixel_to_crs(col, row);
        let (ic, ir) = g
            .crs_to_pixel(lon, lat)
            .unwrap_or_else(|| panic!("missed ({col}, {row}) -> ({lon}, {lat})"));
        let err = (ic - col).hypot(ir - row);
        assert!(
            err < 1e-4,
            "round-trip error {err:.2e} px at ({col}, {row}) -> ({ic}, {ir})"
        );
    }

    // Far outside swath must return None
    assert!(g.crs_to_pixel(-10.0, -10.0).is_none());
    assert!(g.crs_to_pixel(-150.0, 60.0).is_none());
}

#[test]
fn antimeridian_crossing_swath_does_not_span_earth_and_inverts_under_1e4_px() {
    // 36x28 swath centered right on +/-180 deg
    let g = make_rotated_swath(36, 28, 177.5, -18.0, 22.0);
    assert!(g.crosses_antimeridian);
    let wgs = g.wgs84_bounds(&CrsModel::WGS84);
    assert!(
        wgs[0] > 175.0 && wgs[2] > 180.0 && (wgs[2] - wgs[0]) < 15.0,
        "expected compact unwrapped antimeridian bounds, got {wgs:?}"
    );

    // Check both sides of the antimeridian with wrapped (-180..180) AND 0..360 query longitudes
    for &(col, row) in &[(2.5, 3.5), (17.37, 14.62), (33.8, 25.4)] {
        let (lon_raw, lat) = g.pixel_to_crs(col, row);
        let lon_neg180 = normalize_geographic_lon(lon_raw).unwrap();
        let lon_0_360 = lon_neg180.rem_euclid(360.0);
        for &qlon in &[lon_neg180, lon_0_360] {
            let (ic, ir) = g.crs_to_pixel(qlon, lat).unwrap_or_else(|| {
                panic!("missed antimeridian point ({col}, {row}) at qlon={qlon}")
            });
            let err = (ic - col).hypot(ir - row);
            assert!(err < 1e-4, "antimeridian error {err:.2e} px at qlon={qlon}");
        }
    }

    // Far side of globe (0, 0) must NOT match any patch
    assert!(g.crs_to_pixel(0.0, 0.0).is_none());
    assert!(!g.intersects_crs_bbox(-10.0, -10.0, 10.0, 10.0));
}

#[test]
fn nan_swath_margin_excludes_affected_quads_while_keeping_neighbors_queryable() {
    let w = 24u32;
    let h = 24u32;
    let mut g = make_rotated_swath(w, h, 10.0, 45.0, 15.0);
    // Set corner bow-margin triangles (row 0..4, col 0..4 and row 20..24, col 20..24) to NaN
    for r in 0..h {
        for c in 0..w {
            if (r < 3 && c < 3) || (r >= 21 && c >= 21) {
                let idx = (r * w + c) as usize;
                g.xs[idx] = f64::NAN;
                g.ys[idx] = f64::NAN;
            }
        }
    }
    let g = CurvilinearGrid2D::new("lon", "lat", w, h, g.xs, g.ys, true).unwrap();

    // Cell inside valid neighbor of the same 16x16 first patch remains queryable to < 1e-4 px
    for &(col, row) in &[(6.42, 7.19), (12.25, 10.75), (18.6, 14.3)] {
        let (lon, lat) = g.pixel_to_crs(col, row);
        let (ic, ir) = g.crs_to_pixel(lon, lat).unwrap();
        assert!((ic - col).hypot(ir - row) < 1e-4);
    }

    // Entirely NaN 2x2 grid is refused
    let err = CurvilinearGrid2D::new(
        "lon",
        "lat",
        2,
        2,
        vec![f64::NAN; 4],
        vec![f64::NAN; 4],
        true,
    )
    .unwrap_err();
    assert!(matches!(err, ZarrError::IrregularGrid { .. }));
}

#[test]
fn high_latitude_polar_curvilinear_swath_round_trips_via_tangent_plane() {
    // Curved grid over 84N..89.5N wrapping right past the North Pole & 180E
    let w = 20u32;
    let h = 20u32;
    let mut xs = Vec::with_capacity((w * h) as usize);
    let mut ys = Vec::with_capacity((w * h) as usize);
    // Polar stereographic-like tangent offsets around North Pole (in degrees-equivalent offset)
    for r in 0..h {
        for c in 0..w {
            let x = (c as f64 - 9.5) * 0.45 + 0.08 * (r as f64 * 0.2).sin();
            let y = (r as f64 - 9.5) * 0.45 + 0.08 * (c as f64 * 0.2).cos();
            let radius_deg = x.hypot(y).max(0.2);
            let lat = 90.0 - radius_deg;
            let lon = y.atan2(x).to_degrees();
            xs.push(lon);
            ys.push(lat);
        }
    }
    let g = CurvilinearGrid2D::new("lon", "lat", w, h, xs, ys, true).unwrap();
    for &(col, row) in &[(5.3, 6.7), (9.8, 9.6), (13.4, 14.1), (10.5, 4.5)] {
        let (lon, lat) = g.pixel_to_crs(col, row);
        assert!(lat > 80.0);
        let (ic, ir) = g
            .crs_to_pixel(lon, lat)
            .unwrap_or_else(|| panic!("polar miss at ({col}, {row}) -> ({lon}, {lat})"));
        let err = (ic - col).hypot(ir - row);
        assert!(
            err < 1e-4,
            "polar error {err:.2e} px at ({col}, {row}) -> ({ic}, {ir})"
        );
    }
}

#[test]
fn self_folding_bowtie_quad_resolves_deterministically_without_nan() {
    // Quad corners flip/cross inside a 3x3 grid; valid non-folded interior must still invert cleanly
    // and any query inside overlapping region must stay finite & deterministic.
    let xs = vec![
        0.0, 1.0, 2.0, 0.0, 1.5, 2.0, 0.0, 0.5, 2.0, // twisted quad at bottom row
    ];
    let ys = vec![2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0];
    let g = CurvilinearGrid2D::new("x", "y", 3, 3, xs, ys, false).unwrap();
    let (sx, sy) = g.pixel_to_crs(0.75, 0.75);
    let r1 = g.crs_to_pixel(sx, sy);
    let r2 = g.crs_to_pixel(sx, sy);
    assert_eq!(r1, r2);
    let (ic, ir) = r1.unwrap();
    assert!(ic.is_finite() && ir.is_finite());
    assert!((ic - 0.75).hypot(ir - 0.75) < 1e-4);
}

#[test]
fn cursor_matches_bvh_on_rotated_and_polar_swaths() {
    // 1. Smooth rotated geographic swath: all patches should be certified non-overlapping.
    let g = make_rotated_swath(40, 36, -124.0, 34.0, 32.0);
    assert!(
        g.patches.iter().all(|p| !p.may_overlap),
        "smooth rotated swath should certify all patches non-overlapping"
    );
    let mut cursor = CurvilinearCursor::new();
    for iy in 0..30 {
        for ix in 0..34 {
            let col = 1.2 + ix as f64 * 1.1;
            let row = 1.2 + iy as f64 * 1.1;
            let (lon, lat) = g.pixel_to_crs(col, row);
            let ref_px = g.crs_to_pixel(lon, lat);
            let cur_px = g.crs_to_pixel_with_cursor(lon, lat, &mut cursor);
            match (ref_px, cur_px) {
                (Some((rc, rr)), Some((cc, cr))) => {
                    let diff = (rc - cc).hypot(rr - cr);
                    assert!(
                        diff < 1e-6,
                        "cursor/BVH mismatch {diff:.2e} px at ({col}, {row}): ref=({rc},{rr}) cur=({cc},{cr})"
                    );
                }
                (None, None) => {}
                _ => panic!("presence mismatch at ({col}, {row}): ref={ref_px:?} cur={cur_px:?}"),
            }
        }
    }

    // 2. Polar tangent-plane swath spanning multiple 16x16 patches (use_tangent = true).
    let w = 40u32;
    let h = 40u32;
    let mut xs = Vec::with_capacity((w * h) as usize);
    let mut ys = Vec::with_capacity((w * h) as usize);
    for r in 0..h {
        for c in 0..w {
            let x = (c as f64 - 19.5) * 0.22 + 0.03 * (r as f64 * 0.15).sin();
            let y = (r as f64 - 19.5) * 0.22 + 0.03 * (c as f64 * 0.15).cos();
            let radius_deg = x.hypot(y).max(0.05);
            let lat = 90.0 - radius_deg;
            let lon = y.atan2(x).to_degrees();
            xs.push(lon);
            ys.push(lat);
        }
    }
    let polar = CurvilinearGrid2D::new("lon", "lat", w, h, xs, ys, true).unwrap();
    assert!(polar.patches.iter().all(|p| p.use_tangent));
    assert!(
        polar.patches.iter().any(|p| !p.may_overlap),
        "polar tangent-plane swath should certify non-overlapping patches via 3D triple product"
    );
    cursor.reset();
    for iy in 2..36 {
        for ix in 2..36 {
            let (lon, lat) = polar.pixel_to_crs(ix as f64 + 0.37, iy as f64 + 0.63);
            let ref_px = polar.crs_to_pixel(lon, lat);
            let cur_px = polar.crs_to_pixel_with_cursor(lon, lat, &mut cursor);
            match (ref_px, cur_px) {
                (Some((rc, rr)), Some((cc, cr))) => {
                    let diff = (rc - cc).hypot(rr - cr);
                    assert!(
                        diff < 1e-6,
                        "polar cursor/BVH mismatch {diff:.2e} px at ({ix},{iy})"
                    );
                }
                (None, None) => {}
                _ => {
                    panic!("polar presence mismatch at ({ix},{iy}): ref={ref_px:?} cur={cur_px:?}")
                }
            }
        }
    }
}

#[test]
fn cursor_matches_bvh_on_nan_seam_adjacent_patch_overlap() {
    // Adjacent patches separated by a NaN seam where patch row 1 (iy = 16..32) jumps
    // backwards to overlap patch row 0 (iy = 0..16) with the exact SAME Jacobian orientation.
    // Patch row 0 has 100% valid quads; patch row 1 has NaN quads at iy = 16, 17.
    let w = 20u32;
    let h = 35u32;
    let mut xs = Vec::with_capacity((w * h) as usize);
    let mut ys = Vec::with_capacity((w * h) as usize);
    for r in 0..h {
        for c in 0..w {
            if r == 17 {
                xs.push(f64::NAN);
                ys.push(f64::NAN);
            } else if r <= 16 {
                xs.push(c as f64);
                ys.push(r as f64);
            } else {
                // Jump backwards to overlap y in [4.25, 20.25] with identical positive orientation
                xs.push(c as f64 + 0.15);
                ys.push((r - 18) as f64 + 4.25);
            }
        }
    }
    let g = CurvilinearGrid2D::new("x", "y", w, h, xs, ys, false).unwrap();

    // Both patch row 0 (100% valid quads) and patch row 1 (NaN seam) must be marked may_overlap.
    for leaf in &g.patches {
        if leaf.py0 < 32 {
            assert!(
                leaf.may_overlap,
                "patch ({}..{}, {}..{}) must be marked may_overlap across NaN seam",
                leaf.px0, leaf.px1, leaf.py0, leaf.py1
            );
        }
    }

    // Coherent scan starting in non-overlapping patch 0 (y = 1.0) and walking into the overlap
    // zone (y = 4.0..16.0) must match crs_to_pixel exactly at every point.
    let mut cursor = CurvilinearCursor::new();
    for sy_step in 2..36 {
        let sy = sy_step as f64 * 0.5;
        for sx_step in 2..34 {
            let sx = sx_step as f64 * 0.5;
            let ref_px = g.crs_to_pixel(sx, sy);
            let cur_px = g.crs_to_pixel_with_cursor(sx, sy, &mut cursor);
            assert_eq!(
                cur_px, ref_px,
                "NaN-seam overlap mismatch at ({sx}, {sy}): cur={cur_px:?} vs ref={ref_px:?}"
            );
        }
    }
}

#[test]
fn cursor_matches_bvh_on_bowtie_scan_boundary_overlap() {
    // 20x33 grid simulating a 16-row MODIS/VIIRS bowtie scan overlap at row 16:
    // rows 0..=16 advance in +y, then row 17 steps backwards by 3 rows and continues in +y.
    let w = 20u32;
    let h = 33u32;
    let mut xs = Vec::with_capacity((w * h) as usize);
    let mut ys = Vec::with_capacity((w * h) as usize);
    for r in 0..h {
        for c in 0..w {
            let x = c as f64;
            let y = if r <= 16 { r as f64 } else { (r as f64) - 3.5 };
            xs.push(x);
            ys.push(y);
        }
    }
    let g = CurvilinearGrid2D::new("x", "y", w, h, xs, ys, false).unwrap();
    assert!(
        g.patches.iter().any(|p| p.may_overlap),
        "bowtie scan overlap must mark affected patches may_overlap"
    );
    let mut cursor = CurvilinearCursor::new();
    for sy_step in 0..56 {
        let sy = sy_step as f64 * 0.5;
        for sx_step in 0..38 {
            let sx = sx_step as f64 * 0.5;
            let ref_px = g.crs_to_pixel(sx, sy);
            let cur_px = g.crs_to_pixel_with_cursor(sx, sy, &mut cursor);
            assert_eq!(
                cur_px, ref_px,
                "bowtie overlap mismatch at ({sx}, {sy}): cur={cur_px:?} vs ref={ref_px:?}"
            );
        }
    }
}

#[test]
fn winding_400deg_two_patch_grid_is_not_certified_and_cursor_matches_bvh() {
    // 33x17 geographic grid winding 400° of longitude across 2 adjacent patches (0..16, 16..32).
    // Each patch spans 200° (crossing ±180°, so `use_tangent` is true). Certification MUST mark
    // both patches `may_overlap` so cursor and cold BVH agree everywhere with no scan-history drift.
    let w = 33u32;
    let h = 17u32;
    let mut lons = Vec::with_capacity((w * h) as usize);
    let mut lats = Vec::with_capacity((w * h) as usize);
    for r in 0..h {
        let lat = -10.0 + (r as f64) * 1.25;
        for c in 0..w {
            let raw_lon = (c as f64) * (400.0 / 32.0);
            let lon = if raw_lon > 180.0 {
                raw_lon - 360.0
            } else {
                raw_lon
            };
            lons.push(lon);
            lats.push(lat);
        }
    }
    let g = CurvilinearGrid2D::new("lon", "lat", w, h, lons, lats, true).unwrap();
    assert!(
        g.patches.iter().all(|p| p.may_overlap),
        "400°-winding 2-patch grid must not certify either patch as injective"
    );
    let mut cursor = CurvilinearCursor::new();
    for lat_i in 0..16 {
        let lat = -9.5 + (lat_i as f64) * 1.2;
        for lon_i in 0..36 {
            let lon = -175.0 + (lon_i as f64) * 10.0;
            let ref_px = g.crs_to_pixel(lon, lat);
            let cur_px = g.crs_to_pixel_with_cursor(lon, lat, &mut cursor);
            assert_eq!(
                cur_px, ref_px,
                "400°-winding mismatch at ({lon}, {lat}): cur={cur_px:?} vs ref={ref_px:?}"
            );
        }
    }
}

#[test]
fn polar_curvilinear_grid_certification_and_warm_start_accuracy() {
    // Arctic North-Pole stereographic curvilinear grid (64x64 vertices -> 4x4 = 16 patches)
    // spanning latitudes ~75°N..89.76°N across all longitudes [-180, 180].
    //
    // Fast-path certification measurement (thresholds in `mark_overlapping_patches`:
    // 3D chord span > 1.5, 2D lon span > 120°):
    //   - Total patches:     16 (all 16 use tangent-plane projection, max_lat > 80°)
    //   - Certified patches: 16 (may_overlap = false)
    //   - Declined patches:   0 (may_overlap = true)
    //   - Fast-path decline rate: 0 / 16 (0.0%)
    let w = 64u32;
    let h = 64u32;
    let cx = (w as f64 - 1.0) * 0.5;
    let cy = (h as f64 - 1.0) * 0.5;
    // Scale so corner radius (31.5 * sqrt(2)) maps to colatitude 15° (lat = 75°N)
    // under polar stereographic projection rho = 2 * tan(colat / 2).
    let corner_rho = 2.0 * (15.0_f64.to_radians() * 0.5).tan();
    let scale = corner_rho / (cx * std::f64::consts::SQRT_2);

    let mut xs = Vec::with_capacity((w * h) as usize);
    let mut ys = Vec::with_capacity((w * h) as usize);
    let mut min_lat = f64::INFINITY;
    let mut max_lat = f64::NEG_INFINITY;
    let mut min_lon = f64::INFINITY;
    let mut max_lon = f64::NEG_INFINITY;
    for r in 0..h {
        for c in 0..w {
            let u = (c as f64) - cx;
            let v = (r as f64) - cy;
            // Gentle curvilinear warp around polar stereographic plane.
            let x = (u + 0.15 * (v * 0.12).sin()) * scale;
            let y = (v + 0.15 * (u * 0.12).cos()) * scale;
            let rho = x.hypot(y);
            let colat_deg = (2.0 * (rho * 0.5).atan()).to_degrees();
            let lat = 90.0 - colat_deg;
            let lon = y.atan2(x).to_degrees();
            min_lat = min_lat.min(lat);
            max_lat = max_lat.max(lat);
            min_lon = min_lon.min(lon);
            max_lon = max_lon.max(lon);
            xs.push(lon);
            ys.push(lat);
        }
    }
    assert!(
        (74.5..=75.5).contains(&min_lat) && (89.5..90.0).contains(&max_lat),
        "unexpected polar lat range: [{min_lat}, {max_lat}]"
    );
    assert!(
        min_lon < -175.0 && max_lon > 175.0,
        "expected full [-180, 180] longitude span, got [{min_lon}, {max_lon}]"
    );

    let g = CurvilinearGrid2D::new("lon", "lat", w, h, xs, ys, true).unwrap();
    let total_patches = g.patches.len();
    let declined_patches = g.patches.iter().filter(|p| p.may_overlap).count();
    let certified_patches = total_patches - declined_patches;
    let tangent_patches = g.patches.iter().filter(|p| p.use_tangent).count();
    assert_eq!(total_patches, 16);
    assert_eq!(tangent_patches, 16);
    assert_eq!(certified_patches, 16);
    assert_eq!(declined_patches, 0);

    let mut cursor = CurvilinearCursor::new();
    for iy in 1..(h - 2) {
        for ix in 1..(w - 2) {
            let col = ix as f64 + 0.37;
            let row = iy as f64 + 0.63;
            let (lon, lat) = g.pixel_to_crs(col, row);
            let ref_px = g.crs_to_pixel(lon, lat).unwrap_or_else(|| {
                panic!("polar cold BVH miss at ({col}, {row}) -> ({lon}, {lat})")
            });
            let cur_px = g
                .crs_to_pixel_with_cursor(lon, lat, &mut cursor)
                .unwrap_or_else(|| panic!("polar cursor miss at ({col}, {row}) -> ({lon}, {lat})"));
            let ref_err = (ref_px.0 - col).hypot(ref_px.1 - row);
            let cur_err = (cur_px.0 - col).hypot(cur_px.1 - row);
            let diff = (ref_px.0 - cur_px.0).hypot(ref_px.1 - cur_px.1);
            assert!(
                ref_err < 1e-4,
                "polar ref error {ref_err:.2e} px at ({col}, {row}) lat={lat:.2} -> {ref_px:?}"
            );
            assert!(
                cur_err < 1e-4,
                "polar cursor error {cur_err:.2e} px at ({col}, {row}) lat={lat:.2} -> {cur_px:?}"
            );
            assert!(
                diff < 1e-6,
                "polar cursor/BVH mismatch {diff:.2e} px at ({col}, {row}): ref={ref_px:?} cur={cur_px:?}"
            );
        }
    }
}

#[test]
fn antimeridian_curvilinear_grid_certification_and_warm_start_accuracy() {
    // Pacific curvilinear swath (64x48 vertices -> 4x3 = 12 patches) crossing ±180°
    // from ~170°E to ~170°W (unwrapped 170°..190°, stored wrapped in [-180, 180]).
    //
    // Fast-path certification measurement (thresholds in `mark_overlapping_patches`:
    // 3D chord span > 1.5, 2D lon span > 120°):
    //   - Total patches:     12 (all 12 stay in unwrapped 2D lon/lat, use_tangent = false)
    //   - Certified patches: 12 (may_overlap = false)
    //   - Declined patches:   0 (may_overlap = true)
    //   - Fast-path decline rate: 0 / 12 (0.0%)
    let w = 64u32;
    let h = 48u32;
    let th = 14.0_f64.to_radians();
    let (st, ct) = th.sin_cos();
    let mut xs = Vec::with_capacity((w * h) as usize);
    let mut ys = Vec::with_capacity((w * h) as usize);
    for r in 0..h {
        for c in 0..w {
            let u = c as f64;
            let v = r as f64;
            // 20° longitude span across 63 intervals, rotated + gentle sinusoidal curvature.
            let lx = u * (20.0 / 63.0) + 0.08 * (v * 0.14).sin();
            let ly = v * (14.0 / 47.0) + 0.06 * (u * 0.11).cos();
            let raw_lon = 170.0 + lx * ct - ly * st;
            let lat = -5.0 + lx * st + ly * ct;
            let lon = normalize_geographic_lon(raw_lon).unwrap();
            xs.push(lon);
            ys.push(lat);
        }
    }
    let g = CurvilinearGrid2D::new("lon", "lat", w, h, xs, ys, true).unwrap();
    assert!(g.crosses_antimeridian);

    let total_patches = g.patches.len();
    let declined_patches = g.patches.iter().filter(|p| p.may_overlap).count();
    let certified_patches = total_patches - declined_patches;
    let tangent_patches = g.patches.iter().filter(|p| p.use_tangent).count();
    assert_eq!(total_patches, 12);
    assert_eq!(tangent_patches, 0);
    assert_eq!(certified_patches, 12);
    assert_eq!(declined_patches, 0);

    // Two separate coherent cursor scans: one in [-180, 180] (stepping directly across the
    // +180°/-180° discontinuity) and one in [0, 360] (stepping smoothly across 180°).
    let mut cursor_neg180 = CurvilinearCursor::new();
    let mut cursor_0_360 = CurvilinearCursor::new();
    let mut east_count = 0usize;
    let mut west_count = 0usize;
    for iy in 1..(h - 2) {
        for ix in 1..(w - 2) {
            let col = ix as f64 + 0.41;
            let row = iy as f64 + 0.59;
            let (lon_raw, lat) = g.pixel_to_crs(col, row);
            let lon_neg180 = normalize_geographic_lon(lon_raw).unwrap();
            let lon_0_360 = lon_neg180.rem_euclid(360.0);
            if lon_neg180 > 0.0 {
                east_count += 1;
            } else {
                west_count += 1;
            }
            for (qlon, cursor) in [
                (lon_neg180, &mut cursor_neg180),
                (lon_0_360, &mut cursor_0_360),
            ] {
                let ref_px = g.crs_to_pixel(qlon, lat).unwrap_or_else(|| {
                    panic!("antimeridian ref miss at ({col}, {row}) qlon={qlon}")
                });
                let cur_px = g
                    .crs_to_pixel_with_cursor(qlon, lat, cursor)
                    .unwrap_or_else(|| {
                        panic!("antimeridian cursor miss at ({col}, {row}) qlon={qlon}")
                    });
                let ref_err = (ref_px.0 - col).hypot(ref_px.1 - row);
                let cur_err = (cur_px.0 - col).hypot(cur_px.1 - row);
                let diff = (ref_px.0 - cur_px.0).hypot(ref_px.1 - cur_px.1);
                assert!(
                    ref_err < 1e-4,
                    "antimeridian ref error {ref_err:.2e} px at ({col}, {row}) qlon={qlon}"
                );
                assert!(
                    cur_err < 1e-4,
                    "antimeridian cursor error {cur_err:.2e} px at ({col}, {row}) qlon={qlon}"
                );
                assert!(
                    diff < 1e-6,
                    "antimeridian cursor/BVH mismatch {diff:.2e} px at ({col}, {row}) qlon={qlon}"
                );
            }
        }
    }
    assert!(east_count > 100 && west_count > 100);

    // Opposite hemisphere (Prime Meridian) must never snap onto the Pacific swath.
    assert!(g.crs_to_pixel(0.0, 2.0).is_none());
    assert!(
        g.crs_to_pixel_with_cursor(0.0, 2.0, &mut cursor_neg180)
            .is_none()
    );
    assert!(
        g.crs_to_pixel_with_cursor(0.0, 2.0, &mut cursor_0_360)
            .is_none()
    );
}
