use super::*;

fn bilinear_sample_grid(grid: &ContourGrid, x: f64, y: f64) -> f64 {
    let fx = (x - grid.origin_x) / grid.step_x;
    let fy = (y - grid.origin_y) / grid.step_y;
    let c0 = (fx.floor() as isize).clamp(0, (grid.width - 2) as isize) as usize;
    let r0 = (fy.floor() as isize).clamp(0, (grid.height - 2) as isize) as usize;
    let tx = (fx - (c0 as f64)).clamp(0.0, 1.0);
    let ty = (fy - (r0 as f64)).clamp(0.0, 1.0);
    let w = grid.width;
    let v00 = grid.values[r0 * w + c0];
    let v10 = grid.values[r0 * w + c0 + 1];
    let v01 = grid.values[(r0 + 1) * w + c0];
    let v11 = grid.values[(r0 + 1) * w + c0 + 1];
    (1.0 - ty) * ((1.0 - tx) * v00 + tx * v10) + ty * ((1.0 - tx) * v01 + tx * v11)
}

#[test]
fn offset_ramp_and_asymmetric_saddle_cross_the_expected_edges() {
    let cell = |values| ContourGrid::from_vertex_corners([0.0, 0.0, 1.0, 1.0], 2, 2, values).unwrap();
    let z = 1e9;
    let ramp = cell(vec![z - 0.5, z + 0.5, z - 0.5, z + 0.5]);
    let lines = &march_contours(&ramp, &[z], 0).unwrap()[0].lines;
    assert_eq!(lines, &[vec![[0.5, 1.0], [0.5, 0.0]]]);

    for scale in [1.0, 1e-200, 1e200] {
        let saddle = cell(vec![10.0 * scale, -4.0 * scale, -4.0 * scale, scale]);
        let levels = march_contours(&saddle, &[0.0], 0).unwrap();
        assert_eq!(levels[0].lines.len(), 2);
        for line in &levels[0].lines {
            assert_eq!(line.len(), 2);
            assert!(
                line.iter().any(|p| p[1] == 1.0) && line.iter().any(|p| p[0] == 0.0)
                    || line.iter().any(|p| p[1] == 0.0) && line.iter().any(|p| p[0] == 1.0)
            );
        }
        assert_eq!(
            crate::vector::march_isobands(&saddle, &[0.0, 11.0 * scale], 0).unwrap()[0].polygons.len(),
            2
        );
    }
}

#[test]
fn analytical_gaussian_hill_produces_closed_rings_within_1e4() {
    let n = 81usize;
    let mut vals = Vec::with_capacity(n * n);
    for r in 0..n {
        let y = 1.0 - (r as f64) * (2.0 / ((n - 1) as f64));
        for c in 0..n {
            let x = -1.0 + (c as f64) * (2.0 / ((n - 1) as f64));
            vals.push(100.0 * (-3.0 * (x * x + y * y)).exp());
        }
    }
    let grid = ContourGrid::from_vertex_corners([-1.0, -1.0, 1.0, 1.0], n, n, vals).unwrap();
    let levels = [20.0, 40.0, 60.0, 80.0];
    let extracted = march_contours(&grid, &levels, DEFAULT_MAX_CONTOUR_VERTICES).unwrap();
    assert_eq!(extracted.len(), 4);
    for lvl in &extracted {
        assert_eq!(lvl.lines.len(), 1, "level {} should yield 1 closed ring", lvl.elevation);
        let ring = &lvl.lines[0];
        assert!(ring.len() >= 8);
        assert_eq!(ring.first(), ring.last(), "ring must close topologically");
        for &[x, y] in ring {
            let bval = bilinear_sample_grid(&grid, x, y);
            assert!(
                (bval - lvl.elevation).abs() < 1e-4,
                "vertex ({x}, {y}) bilinear={bval} vs target={}",
                lvl.elevation
            );
        }
    }
}

#[test]
fn saddle_quad_disambiguates_and_nodata_holes_break_cleanly() {
    // Explicit 2x2 saddle `5` (`TR=10, BL=10, TL=0, BR=0` -> center=5.0)
    // At z=4.0 (< center=5.0), high ridge bridges TR-BL cleanly into 2 non-crossing lines.
    let saddle = ContourGrid::from_vertex_corners(
        [0.0, 0.0, 1.0, 1.0],
        2,
        2,
        vec![0.0, 10.0, 10.0, 0.0],
    )
    .unwrap();
    let res_low = march_contours(&saddle, &[4.0], 1000).unwrap();
    assert_eq!(res_low[0].lines.len(), 2);

    // Nodata hole breaks loop cleanly into open chain without NaN coordinates.
    let vals = vec![
        0.0, 0.0, 0.0, 0.0, //
        0.0, 10.0, f64::NAN, 0.0, //
        0.0, 10.0, 10.0, 0.0, //
        0.0, 0.0, 0.0, 0.0, //
    ];
    let hole_grid = ContourGrid::from_vertex_corners([0.0, 0.0, 3.0, 3.0], 4, 4, vals).unwrap();
    let res_hole = march_contours(&hole_grid, &[5.0], 1000).unwrap();
    assert!(!res_hole.is_empty());
    for line in &res_hole[0].lines {
        assert!(line.iter().all(|p| p[0].is_finite() && p[1].is_finite()));
        assert_ne!(line.first(), line.last(), "hole must leave open polyline");
    }
}

#[test]
fn adjacent_vertex_aligned_tiles_share_exact_boundary_coordinates() {
    // Analytical tilted plane z(x, y) = 100*x + 50*y evaluated over two adjacent [0..1] and [1..2] tiles
    let n = 17usize;
    let eval_tile = |x0: f64, x1: f64| -> ContourGrid {
        let mut vals = Vec::with_capacity(n * n);
        for r in 0..n {
            let y = 1.0 - (r as f64) / ((n - 1) as f64);
            for c in 0..n {
                let x = x0 + (x1 - x0) * (c as f64) / ((n - 1) as f64);
                vals.push(100.0 * x + 50.0 * y);
            }
        }
        ContourGrid::from_vertex_corners([x0, 0.0, x1, 1.0], n, n, vals).unwrap()
    };
    let g_left = eval_tile(0.0, 1.0);
    let g_right = eval_tile(1.0, 2.0);
    let c_left = march_contours(&g_left, &[125.0], 10_000).unwrap();
    let c_right = march_contours(&g_right, &[125.0], 10_000).unwrap();

    let left_seam = c_left[0]
        .lines
        .iter()
        .flat_map(|l| l.iter())
        .find(|p| (p[0] - 1.0).abs() < 1e-12)
        .expect("crossing on shared edge x=1.0 in left tile");
    let right_seam = c_right[0]
        .lines
        .iter()
        .flat_map(|l| l.iter())
        .find(|p| (p[0] - 1.0).abs() < 1e-12)
        .expect("crossing on shared edge x=1.0 in right tile");
    assert!((left_seam[0] - right_seam[0]).abs() < 1e-12);
    assert!((left_seam[1] - right_seam[1]).abs() < 1e-12);
}

#[test]
fn malformed_contour_grid_struct_literals_return_err_without_panicking() {
    let short_values = ContourGrid {
        width: 4,
        height: 4,
        origin_x: 0.0,
        origin_y: 4.0,
        step_x: 1.0,
        step_y: -1.0,
        values: vec![1.0, 2.0, 3.0],
    };
    assert!(march_contours(&short_values, &[1.5], 0).is_err());
    assert!(crate::vector::march_isobands(&short_values, &[0.0, 2.0], 0).is_err());
    assert!(crate::vector::polygonize_grid(&short_values, 0).is_err());

    let tiny = ContourGrid {
        width: 1,
        height: 1,
        origin_x: 0.0,
        origin_y: 1.0,
        step_x: 1.0,
        step_y: -1.0,
        values: vec![5.0],
    };
    assert!(march_contours(&tiny, &[5.0], 0).is_err());
    assert!(crate::vector::march_isobands(&tiny, &[0.0, 10.0], 0).is_err());
    // 1x1 grid is valid for discrete pixel polygonization.
    assert_eq!(crate::vector::polygonize_grid(&tiny, 0).unwrap().len(), 1);

    let zero = ContourGrid {
        width: 0,
        height: 0,
        origin_x: 0.0,
        origin_y: 0.0,
        step_x: 1.0,
        step_y: -1.0,
        values: Vec::new(),
    };
    assert!(march_contours(&zero, &[0.0], 0).is_err());
    assert!(crate::vector::march_isobands(&zero, &[0.0, 1.0], 0).is_err());
    assert!(crate::vector::polygonize_grid(&zero, 0).unwrap().is_empty());
}
