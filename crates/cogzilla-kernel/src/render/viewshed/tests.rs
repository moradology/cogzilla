use super::*;

const R: f64 = 6_371_000.0;

fn params(col: f32, row: f32, eye: f32, cell: f64, k: f64) -> ViewshedParams {
    ViewshedParams {
        observer_col: col,
        observer_row: row,
        observer_height_m: eye,
        target_height_m: 0.0,
        max_distance_m: f64::INFINITY,
        cell_size_m: cell,
        earth_radius_m: R,
        refraction_k: k,
        observer_elevation_override: None,
    }
}

#[test]
fn flat_earth_horizon_matches_curvature_formula() {
    let (n, cell) = (121, 1000.0f64);
    let dem = vec![0.0f32; n * n];
    let c = (n / 2) as f32;
    let out = compute_viewshed(&dem, n, n, &params(c, c, 100.0, cell, 0.13)).unwrap();
    let expected_px = (2.0 * R * 100.0 / 0.87).sqrt() / cell;
    let row = &out[(n / 2) * n..(n / 2 + 1) * n];
    let last_visible = (n / 2..n)
        .take_while(|&x| row[x] == VIEWSHED_VISIBLE)
        .last()
        .unwrap();
    let got = (last_visible - n / 2) as f64;
    assert!(
        (got - expected_px).abs() <= 1.0,
        "horizon {got} px vs {expected_px} px"
    );
    assert!(
        row[n / 2 + expected_px.ceil() as usize + 1..]
            .iter()
            .all(|&v| v == VIEWSHED_OCCLUDED)
    );
}

#[test]
fn wall_casts_exact_geometric_shadow() {
    let n = 81;
    let mut dem = vec![0.0f32; n * n];
    for r in 0..n {
        dem[r * n + 30] = 5.0;
    }
    // Eye 10 m up, wall top 5 m at 20 px: the shadow ends at 40 px.
    let out = compute_viewshed(&dem, n, n, &params(10.0, 40.0, 10.0, 1.0, 1.0)).unwrap();
    let row = &out[40 * n..41 * n];
    assert!(row[..=30].iter().all(|&v| v == VIEWSHED_VISIBLE));
    assert!(
        row[31..50].iter().all(|&v| v == VIEWSHED_OCCLUDED),
        "{:?}",
        &row[31..50]
    );
    assert!(row[51..].iter().all(|&v| v == VIEWSHED_VISIBLE));
}

/// Exact line of sight from the observer to one cell centre, sampled every 1/8 px.
fn brute_force(dem: &[f32], n: usize, p: &ViewshedParams, cx: usize, cy: usize) -> bool {
    let (ox, oy) = (f64::from(p.observer_col), f64::from(p.observer_row));
    let eye = f64::from(dem[oy as usize * n + ox as usize]) + f64::from(p.observer_height_m);
    let curv = (1.0 - p.refraction_k) / (2.0 * p.earth_radius_m);
    let (rx, ry) = (cx as f64 - ox, cy as f64 - oy);
    let len = rx.hypot(ry);
    let cell = p.cell_size_m;
    let slope = |z: f64, s: f64| (z - s * s * curv - eye) / s;
    let target = slope(
        f64::from(dem[cy * n + cx]) + f64::from(p.target_height_m),
        len * cell,
    );
    let steps = (len * 8.0).ceil() as usize;
    (1..steps).all(|i| {
        let t = i as f64 / steps as f64;
        let z = sample(dem, n, n, ox + rx * t, oy + ry * t);
        slope(f64::from(z), len * t * cell) <= target
    })
}

#[test]
fn r2_agrees_with_brute_force_on_rolling_hills() {
    let n = 65;
    let dem: Vec<f32> = (0..n * n)
        .map(|i| {
            let (x, y) = ((i % n) as f32, (i / n) as f32);
            40.0 * (x * 0.31).sin() * (y * 0.23).cos() + 25.0 * ((x + y) * 0.17).sin()
        })
        .collect();
    let p = params(32.0, 32.0, 10.0, 30.0, 0.13);
    let out = compute_viewshed(&dem, n, n, &p).unwrap();
    let agree = (0..n * n)
        .filter(|&i| {
            (out[i] == VIEWSHED_VISIBLE)
                == (i == 32 * n + 32 || brute_force(&dem, n, &p, i % n, i / n))
        })
        .count();
    let ratio = agree as f64 / (n * n) as f64;
    assert!(ratio >= 0.99, "agreement {ratio}");
}

#[test]
fn nodata_observer_errors_and_nodata_cells_are_transparent() {
    let n = 41;
    let mut dem = vec![0.0f32; n * n];
    dem[20 * n + 20] = f32::NAN;
    let p = params(20.0, 20.0, 2.0, 1.0, 1.0);
    assert_eq!(
        compute_viewshed(&dem, n, n, &p),
        Err(ViewshedError::ObserverNodata)
    );
    let ok = ViewshedParams {
        observer_elevation_override: Some(0.0),
        ..p
    };
    let out = compute_viewshed(&dem, n, n, &ok).unwrap();
    assert_eq!(out[20 * n + 20], VIEWSHED_NODATA);
    assert_eq!(out[20 * n + 21], VIEWSHED_VISIBLE);

    // A tall wall with a nodata gap: the gap does not block, the cells behind it stay visible.
    let mut dem = vec![0.0f32; n * n];
    for r in 0..n {
        dem[r * n + 25] = if (18..=22).contains(&r) {
            f32::NAN
        } else {
            100.0
        };
    }
    let out = compute_viewshed(&dem, n, n, &p).unwrap();
    assert_eq!(out[20 * n + 25], VIEWSHED_NODATA);
    assert!(
        out[20 * n + 26..21 * n]
            .iter()
            .all(|&v| v == VIEWSHED_VISIBLE)
    );
    assert_eq!(out[10 * n + 35], VIEWSHED_OCCLUDED);
}

#[test]
fn fractional_observer_keeps_rounded_cell_outside_max_distance_nodata() {
    let mut p = params(1.25, 1.0, 2.0, 4.0, 1.0);
    // The nearest cell centre is exactly one metre away.
    p.max_distance_m = 0.9;
    let out = compute_viewshed(&[0.0; 9], 3, 3, &p).unwrap();
    assert_eq!(out, [VIEWSHED_NODATA; 9]);
    p.max_distance_m = 1.0;
    let out = compute_viewshed(&[0.0; 9], 3, 3, &p).unwrap();
    assert_eq!(out[4], VIEWSHED_VISIBLE);
}

#[test]
fn max_distance_marks_nodata() {
    let n = 21;
    let dem = vec![0.0f32; n * n];
    let p = ViewshedParams {
        max_distance_m: 5.0,
        ..params(10.0, 10.0, 2.0, 1.0, 1.0)
    };
    let out = compute_viewshed(&dem, n, n, &p).unwrap();
    assert_eq!(out[10 * n + 15], VIEWSHED_VISIBLE);
    assert_eq!(out[10 * n + 16], VIEWSHED_NODATA);
    assert_eq!(out[0], VIEWSHED_NODATA);
}

#[test]
fn even_grid_observer_elevation_is_interpolated() {
    // 4x4 plane z = 10 col + 2 row; the even-grid centre (1.5, 1.5) sits at 18 m, not the 26 m of
    // the rounded cell (2, 2).
    let n = 4;
    let dem: Vec<f32> = (0..n * n)
        .map(|i| 10.0 * (i % n) as f32 + 2.0 * (i / n) as f32)
        .collect();
    assert_eq!(observer_ground(&dem, n, n, 1.5, 1.5), Some(18.0));
    // A nodata corner falls back to the nearest finite corner; all-nodata is an error.
    let mut holed = dem.clone();
    holed[2 * n + 2] = f32::NAN;
    assert_eq!(observer_ground(&holed, n, n, 1.6, 1.6), Some(dem[n + 2]));
    for i in [n + 1, n + 2, 2 * n + 1] {
        holed[i] = f32::NAN;
    }
    let p = params(1.5, 1.5, 2.0, 1.0, 1.0);
    assert_eq!(
        compute_viewshed(&holed, n, n, &p),
        Err(ViewshedError::ObserverNodata)
    );

    // End to end: raise cells off the 2x2 so the line of sight to (0, 0) clears the slope from
    // the old rounded-cell eye (26 m + 0.5 m) but not from the interpolated one (18 m + 0.5 m).
    let mut ridge = dem.clone();
    (ridge[0], ridge[1], ridge[n]) = (24.6, 40.0, 40.0);
    let p = params(1.5, 1.5, 0.5, 1.0, 1.0);
    let got = compute_viewshed(&ridge, n, n, &p).unwrap();
    assert_eq!(
        got,
        compute_viewshed(
            &ridge,
            n,
            n,
            &ViewshedParams {
                observer_elevation_override: Some(18.0),
                ..p
            }
        )
        .unwrap()
    );
    assert_eq!(got[0], VIEWSHED_OCCLUDED);
    let rounded = ViewshedParams {
        observer_elevation_override: Some(26.0),
        ..p
    };
    assert_eq!(
        compute_viewshed(&ridge, n, n, &rounded).unwrap()[0],
        VIEWSHED_VISIBLE
    );
}

#[test]
fn exact_diagonal_ray_decides_cell_on_it() {
    let n = 4;
    let dem = vec![0.0f32; n * n];
    let mut owner = Vec::new();
    run_viewshed(
        &dem,
        n,
        n,
        &params(1.5, 1.5, 2.0, 1.0, 1.0),
        Some(&mut owner),
    )
    .unwrap();
    assert_eq!(owner[n + 1], (0.0, 0.0));
}

#[test]
fn fractional_observer_preserves_missing_targets_including_rounded_cell() {
    let mut p = params(0.5, 0.5, 1.7, 1200., 1.);
    p.max_distance_m = 1200.;
    for missing in 0..4 {
        let mut dem = [100.; 4];
        dem[missing] = f32::NAN;
        let mut expected = [1; 4];
        expected[missing] = 255;
        assert_eq!(compute_viewshed(&dem, 2, 2, &p).unwrap(), expected);
    }
}

#[test]
fn fractional_cell_size_includes_exact_radius_only() {
    let mut p = params(1., 1.5, 1.7, 2000. / 3., 1.);
    p.max_distance_m = 1000.;
    let render = |p: &ViewshedParams| compute_viewshed(&[100.; 12], 3, 4, p).unwrap();
    assert_eq!(render(&p), [255, 1, 255, 1, 1, 1, 1, 1, 1, 255, 1, 255]);
    p.max_distance_m = 999.99999;
    assert_eq!(render(&p)[1], 255);
}

#[test]
fn perimeter_ridge_blocks_target_at_radius() {
    let p = ViewshedParams {
        max_distance_m: 2.0,
        earth_radius_m: 6_378_137.0,
        ..params(0.0, 0.0, 1.0, 1.0, 1.0)
    };
    let row = [0.0, 2.0, 2.5];
    assert_eq!(compute_viewshed(&row, 3, 1, &p).unwrap(), [1, 1, 0]);
    assert_eq!(
        compute_viewshed(&row.repeat(2), 3, 2, &p).unwrap(),
        [1, 1, 0, 1, 1, VIEWSHED_NODATA]
    );

    // Raising the target to the ridge's sight line makes it visible.
    let raised = ViewshedParams {
        target_height_m: 0.5,
        ..p
    };
    assert_eq!(compute_viewshed(&row, 3, 1, &raised).unwrap(), [1, 1, 1]);
}

#[test]
fn ridge_blocks_in_both_directions_along_axes_and_diagonals() {
    for (w, h, start, end) in [(3, 1, 0, 2), (1, 3, 0, 2), (3, 3, 0, 8), (3, 3, 2, 6)] {
        for (eye, target) in [(start, end), (end, start)] {
            let mut dem = vec![0.0; w * h];
            let ridge = (eye + target) / 2;
            dem[ridge] = 2.0;
            dem[target] = 2.5;
            let p = params((eye % w) as f32, (eye / w) as f32, 1.0, 1.0, 1.0);
            let out = compute_viewshed(&dem, w, h, &p).unwrap();
            assert_eq!(
                [out[eye], out[ridge], out[target]],
                [1, 1, 0],
                "{w}x{h} from {eye}"
            );
        }
    }
}

#[test]
fn fractional_observer_axis_ray_does_not_step_over_ridge() {
    // From (0.25, 1.5 m) the sight line to column 3 passes column 1 at 21/11 m, below the 2 m ridge.
    let p = ViewshedParams {
        max_distance_m: 10_000.0,
        earth_radius_m: 6_378_137.0,
        ..params(0.25, 0.0, 1.0, 1.0, 1.0)
    };
    let row = [0.0, 2.0, 0.0, 3.0];
    assert_eq!(compute_viewshed(&row, 4, 1, &p).unwrap(), [1, 1, 0, 0]);
    let p = ViewshedParams {
        observer_row: 1.0,
        ..p
    };
    let out = compute_viewshed(&row.repeat(3), 4, 3, &p).unwrap();
    assert_eq!(out[4..8], [1, 1, 0, 0]);
}

/// Exact visibility along a piecewise-linear profile without curvature: only the whole-cell
/// vertices between the observer and a target can hide it.
fn exact_profile(profile: &[f32], at: f64, eye_height: f64) -> Vec<u8> {
    let i = at.floor() as usize;
    let next = (i + 1).min(profile.len() - 1);
    let (z0, z1) = (f64::from(profile[i]), f64::from(profile[next]));
    let eye = z0 + (z1 - z0) * (at - i as f64) + eye_height;
    let slope = |j: usize| (f64::from(profile[j]) - eye) / (j as f64 - at).abs();
    (0..profile.len())
        .map(|target| {
            let x = target as f64;
            let visible = x == at
                || (0..profile.len())
                    .filter(|&j| {
                        let between = j as f64;
                        between > at.min(x) && between < at.max(x)
                    })
                    .all(|j| slope(target) >= slope(j) - 1e-12);
            u8::from(visible)
        })
        .collect()
}

#[test]
fn fractional_observer_axis_profiles_match_exact_visibility() {
    let mut seed = 0x3300_u64;
    let mut next = move || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (seed >> 61) as f32
    };
    for case in 0..100 {
        for len in [4, 5] {
            let profile: Vec<f32> = (0..len).map(|_| next()).collect();
            for at in [0.25f32, 0.5, 0.75, 1.25, 2.75] {
                let expected = exact_profile(&profile, f64::from(at), 1.0);
                // 1D strips, then every interior row and column of a 5x5 grid.
                let mut grids = vec![(len, 1, 0, false), (1, len, 0, true)];
                if len == 5 {
                    for line in 1..4 {
                        grids.extend([(5, 5, line, false), (5, 5, line, true)]);
                    }
                }
                for (w, h, line, vertical) in grids {
                    let index = |j: usize| {
                        if vertical { j * w + line } else { line * w + j }
                    };
                    let mut dem: Vec<f32> = (0..w * h).map(|_| next()).collect();
                    for (j, &z) in profile.iter().enumerate() {
                        dem[index(j)] = z;
                    }
                    let (col, row) = if vertical {
                        (line as f32, at)
                    } else {
                        (at, line as f32)
                    };
                    let p = params(col, row, 1.0, 1.0, 1.0);
                    let out = compute_viewshed(&dem, w, h, &p).unwrap();
                    let got: Vec<u8> = (0..len).map(|j| out[index(j)]).collect();
                    assert_eq!(
                        got, expected,
                        "case {case}: {profile:?} at ({col}, {row}) on {w}x{h}"
                    );
                }
            }
        }
    }
}

#[test]
fn observer_in_outer_half_cell_traces_axis_rays() {
    // Outside the cell-centre hull on either side, including one-cell-wide grids.
    let flat = [0.0; 4];
    for at in [-0.25, 0.0, 3.0, 3.25] {
        for off in [-0.25, 0.0, 0.25] {
            let p = params(at, off, 1.0, 1.0, 1.0);
            assert_eq!(compute_viewshed(&flat, 4, 1, &p).unwrap(), [1; 4]);
            let p = params(off, at, 1.0, 1.0, 1.0);
            assert_eq!(compute_viewshed(&flat, 1, 4, &p).unwrap(), [1; 4]);
        }
    }
    let p = params(0.0, 0.0, 1.0, 1.0, 1.0);
    assert_eq!(compute_viewshed(&[0.0], 1, 1, &p).unwrap(), [1]);
}
