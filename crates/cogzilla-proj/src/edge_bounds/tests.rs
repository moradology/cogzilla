use super::*;

// -------------------------------------------------------------------------
// EdgeBoundsAcc
// -------------------------------------------------------------------------

#[test]
fn edge_bounds_acc_empty_initial_state() {
    let acc = EdgeBoundsAcc::new(180.0);
    assert!(!acc.is_valid());
    assert!(acc.all_ok);
    assert!(!acc.crosses_seam);
    assert_eq!(
        acc.bounds(),
        [
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ]
    );
}

#[test]
fn edge_bounds_acc_single_point() {
    let mut acc = EdgeBoundsAcc::new(180.0);
    acc.push_point(Some((3.5, -7.25)));
    assert!(acc.is_valid());
    assert!(acc.all_ok);
    assert!(!acc.crosses_seam);
    assert_eq!(acc.bounds(), [3.5, -7.25, 3.5, -7.25]);
}

#[test]
fn edge_bounds_acc_normal_accumulation_negative_and_positive() {
    let mut acc = EdgeBoundsAcc::new(10.0);
    // Large x jumps via push_point do not trigger seam-jump tracking.
    acc.push_point(Some((-120.5, 35.0)));
    acc.push_point(Some((140.25, -45.5)));
    acc.push_point(Some((0.0, 0.0)));
    acc.push_point(Some((-10.0, 89.0)));

    assert!(acc.is_valid());
    assert!(acc.all_ok);
    assert!(!acc.crosses_seam);
    assert_eq!(acc.bounds(), [-120.5, -45.5, 140.25, 89.0]);
}

#[test]
fn edge_bounds_acc_rejects_none_nan_and_infinite() {
    // Only invalid points: remains invalid and marks all_ok = false.
    let mut only_bad = EdgeBoundsAcc::new(180.0);
    only_bad.push_point(None);
    only_bad.push_point(Some((f64::NAN, 1.0)));
    only_bad.push_point(Some((1.0, f64::NAN)));
    only_bad.push_point(Some((f64::INFINITY, 1.0)));
    only_bad.push_point(Some((1.0, f64::NEG_INFINITY)));
    only_bad.push_point(Some((f64::NEG_INFINITY, f64::INFINITY)));
    assert!(!only_bad.is_valid());
    assert!(!only_bad.all_ok);
    assert!(!only_bad.crosses_seam);

    // Mixed valid and invalid points: valid bounds are preserved, all_ok = false.
    let mut mixed = EdgeBoundsAcc::new(180.0);
    mixed.push_point(Some((-5.0, 2.0)));
    mixed.push_point(Some((f64::NAN, 100.0)));
    mixed.push_point(Some((f64::INFINITY, -100.0)));
    mixed.push_point(None);
    mixed.push_point(Some((10.0, -3.0)));
    assert!(mixed.is_valid());
    assert!(!mixed.all_ok);
    assert_eq!(mixed.bounds(), [-5.0, -3.0, 10.0, 2.0]);
}

#[test]
fn edge_bounds_acc_walk_polyline_seam_detection_and_reset() {
    // Empty polyline leaves state untouched.
    let mut empty = EdgeBoundsAcc::new(180.0);
    empty.walk_polyline(std::iter::empty(), |x, y| Some((x, y)));
    assert!(!empty.is_valid());
    assert!(empty.all_ok);
    assert!(!empty.crosses_seam);

    // Exact jump == jump_threshold does NOT flag crosses_seam (strict `>`).
    let mut exact = EdgeBoundsAcc::new(180.0);
    exact.walk_polyline([(0.0, 0.0), (180.0, 10.0)], |x, y| Some((x, y)));
    assert!(exact.is_valid());
    assert!(exact.all_ok);
    assert!(!exact.crosses_seam);
    assert_eq!(exact.bounds(), [0.0, 0.0, 180.0, 10.0]);

    // Jump strictly greater than jump_threshold flags crosses_seam.
    let mut crossed = EdgeBoundsAcc::new(180.0);
    crossed.walk_polyline([(179.0, 10.0), (-179.0, 10.0)], |x, y| Some((x, y)));
    assert!(crossed.is_valid());
    assert!(crossed.all_ok);
    assert!(crossed.crosses_seam);
    assert_eq!(crossed.bounds(), [-179.0, 10.0, 179.0, 10.0]);

    // Separate walk_polyline calls reset prev_x, so a jump across polylines
    // does NOT flag crosses_seam.
    let mut separate = EdgeBoundsAcc::new(180.0);
    separate.walk_polyline([(170.0, 0.0), (179.0, 0.0)], |x, y| Some((x, y)));
    separate.walk_polyline([(-179.0, 5.0), (-170.0, 5.0)], |x, y| Some((x, y)));
    assert!(separate.is_valid());
    assert!(separate.all_ok);
    assert!(!separate.crosses_seam);
    assert_eq!(separate.bounds(), [-179.0, 0.0, 179.0, 5.0]);

    // A failed/non-finite point mid-polyline marks all_ok = false without
    // clearing prev_x, so a seam jump across the gap is still detected.
    let mut gapped = EdgeBoundsAcc::new(180.0);
    gapped.walk_polyline([(179.0, 0.0), (0.0, 0.0), (-179.0, 1.0)], |x, y| {
        if x == 0.0 { None } else { Some((x, y)) }
    });
    assert!(gapped.is_valid());
    assert!(!gapped.all_ok);
    assert!(gapped.crosses_seam);
    assert_eq!(gapped.bounds(), [-179.0, 0.0, 179.0, 1.0]);
}

// -------------------------------------------------------------------------
// walk_edge_bounds / walk_edges
// -------------------------------------------------------------------------

#[test]
fn walk_edge_bounds_samples_corners_and_curved_interior_edges() {
    let width = 100.0;
    let height = 50.0;
    let steps = 16;
    let mut sample_count = 0usize;

    // Simulate a bowed projection where the midpoints of top/bottom edges
    // bulge outward in y and left/right edges bulge outward in x.
    let acc = walk_edge_bounds(width, height, steps, 1000.0, |c, r| {
        sample_count += 1;
        let u = c / width;
        let v = r / height;
        let x_bulge = 10.0 * (4.0 * v * (1.0 - v)); // peaks at +10 when v = 0.5
        let y_bulge = 5.0 * (4.0 * u * (1.0 - u)); // peaks at +5 when u = 0.5
        let x = c + if c == width { x_bulge } else { -x_bulge };
        let y = r + if r == height { y_bulge } else { -y_bulge };
        Some((x, y))
    });

    assert_eq!(sample_count, 4 * (steps + 1));
    assert!(acc.is_valid());
    assert!(acc.all_ok);
    assert!(!acc.crosses_seam);
    assert!((acc.min_x - (-10.0)).abs() < 1e-12);
    assert!((acc.max_x - 110.0).abs() < 1e-12);
    assert!((acc.min_y - (-5.0)).abs() < 1e-12);
    assert!((acc.max_y - 55.0).abs() < 1e-12);

    // With steps = 1, only the four corners are sampled (bulge is 0 at corners).
    let corners_only = walk_edge_bounds(width, height, 1, 1000.0, |c, r| Some((c, r)));
    assert!(corners_only.is_valid());
    assert!(corners_only.all_ok);
    assert_eq!(corners_only.bounds(), [0.0, 0.0, width, height]);
}

#[test]
fn walk_edge_bounds_steps_zero_avoids_division_by_zero() {
    let mut visited = Vec::new();
    let acc = walk_edge_bounds(100.0, 50.0, 0, 1000.0, |c, r| {
        visited.push((c, r));
        Some((c, r))
    });
    assert_eq!(visited.len(), 4);
    assert!(acc.is_valid());
    assert!(acc.all_ok);
    assert!(!acc.crosses_seam);
    assert_eq!(acc.bounds(), [0.0, 0.0, 100.0, 50.0]);
}

#[test]
fn walk_edge_bounds_antimeridian_seam_crossing() {
    // Raster spanning 175°..185° wrapped into [-180°, 180°].
    let acc = walk_edge_bounds(100.0, 100.0, 10, 180.0, |c, r| {
        let mut lon = 175.0 + (c / 100.0) * 10.0;
        if lon > 180.0 {
            lon -= 360.0;
        }
        let lat = -10.0 + (r / 100.0) * 20.0;
        Some((lon, lat))
    });

    assert!(acc.is_valid());
    assert!(acc.all_ok);
    assert!(acc.crosses_seam);
    assert_eq!(acc.min_y, -10.0);
    assert_eq!(acc.max_y, 10.0);
}

#[test]
fn walk_edge_bounds_partial_and_total_non_finite_fallbacks() {
    // Partial failures (e.g. polar / out-of-domain corners return None or NaN).
    let partial = walk_edge_bounds(100.0, 100.0, 4, 1000.0, |c, r| {
        if c == 0.0 && r == 0.0 {
            None
        } else if c == 100.0 && r == 100.0 {
            Some((f64::NAN, r))
        } else if c == 100.0 && r == 0.0 {
            Some((c, f64::INFINITY))
        } else {
            Some((c, r))
        }
    });
    assert!(partial.is_valid());
    assert!(!partial.all_ok);
    assert!(!partial.crosses_seam);
    assert_eq!(partial.bounds(), [0.0, 0.0, 100.0, 100.0]);

    // Total failure: every edge sample returns None or non-finite.
    let total = walk_edge_bounds(100.0, 100.0, 4, 1000.0, |c, _| {
        if c < 50.0 {
            None
        } else {
            Some((f64::INFINITY, f64::NAN))
        }
    });
    assert!(!total.is_valid());
    assert!(!total.all_ok);
}

#[test]
fn walk_edge_bounds_degenerate_zero_width_and_height() {
    let zero_w = walk_edge_bounds(0.0, 80.0, 4, 1000.0, |c, r| Some((c + 5.0, r - 10.0)));
    assert!(zero_w.is_valid());
    assert!(zero_w.all_ok);
    assert_eq!(zero_w.bounds(), [5.0, -10.0, 5.0, 70.0]);

    let zero_h = walk_edge_bounds(80.0, 0.0, 4, 1000.0, |c, r| Some((c + 5.0, r - 10.0)));
    assert!(zero_h.is_valid());
    assert!(zero_h.all_ok);
    assert_eq!(zero_h.bounds(), [5.0, -10.0, 85.0, -10.0]);

    let zero_both = walk_edge_bounds(0.0, 0.0, 4, 1000.0, |c, r| Some((c + 5.0, r - 10.0)));
    assert!(zero_both.is_valid());
    assert!(zero_both.all_ok);
    assert_eq!(zero_both.bounds(), [5.0, -10.0, 5.0, -10.0]);
}

// -------------------------------------------------------------------------
// warped_diagonal_res
// -------------------------------------------------------------------------
