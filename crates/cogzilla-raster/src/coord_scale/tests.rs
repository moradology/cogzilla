use super::*;

#[test]
fn rotated_warp_measures_source_columns_and_rows() {
    let u: Vec<_> = (0..GRID_DIM * GRID_DIM)
        .map(|i| (4 * (i / GRID_DIM)) as f32)
        .collect();
    let v: Vec<_> = (0..GRID_DIM * GRID_DIM)
        .map(|i| (i % GRID_DIM) as f32)
        .collect();
    assert_eq!(grid_coord_scale(&u, &v, 16, 16), (4.0, 1.0));
    assert_eq!(exact_coord_scale(&u, &v, GRID_DIM, GRID_DIM), (4.0, 1.0));
}

#[test]
fn identity_grid_uses_fractional_cell_width() {
    let u: Vec<_> = (0..GRID_DIM * GRID_DIM)
        .map(|i| (i % GRID_DIM) as f32 * 31.0 / 16.0)
        .collect();
    let v: Vec<_> = (0..GRID_DIM * GRID_DIM)
        .map(|i| (i / GRID_DIM) as f32)
        .collect();
    assert_eq!(grid_coord_scale(&u, &v, 31, 16), (1.0, 1.0));
}

#[test]
fn single_row_and_column_keep_measurable_steps() {
    let steps = [0.0, 4.0, 8.0, 12.0];
    assert_eq!(exact_coord_scale(&steps, &[0.0; 4], 4, 1), (4.0, 1.0));
    assert_eq!(exact_coord_scale(&[0.0; 4], &steps, 1, 4), (1.0, 4.0));
}

#[test]
fn axis_scale_follows_uneven_spacing_and_ignores_rounding_3210() {
    // c(i) = i^2 + 10 i has slope 2 i + 10, which second-order differences recover exactly.
    let curve: Vec<f32> = (0..32).map(|i| (i * i + 10 * i) as f32).collect();
    let flipped: Vec<f32> = curve.iter().map(|x| -x).collect();
    for coords in [&curve, &flipped] {
        let scale = AxisScale::new(coords);
        for (i, &c) in coords.iter().enumerate() {
            assert_eq!(scale.at(c), (2 * i + 10) as f32, "{i}");
        }
        // A halo sample past either end takes the scale of that end.
        let sign = coords[31].signum();
        assert_eq!(scale.at(-50. * sign), 10.);
        assert_eq!(scale.at(1e6 * sign), 72.);
        assert_eq!(scale.at_ends(), 72.);
    }

    // Rounding noise on an even axis must not perturb its footprints.
    let even: Vec<f32> = (0..256)
        .map(|i| (f64::from(i) * 1.1 + 900.3) as f32)
        .collect();
    let mean = separable_coord_scale(&even, &even).0;
    let scale = AxisScale::new(&even);
    assert!(even.iter().all(|&c| scale.at(c) == mean));
    assert_eq!(scale.at_ends(), mean);

    // A missing coordinate must not reach the lookup in either direction.
    for sign in [1., -1.] {
        let mut gap: Vec<f32> = curve.iter().map(|x| sign * x).collect();
        gap[9] = f32::NAN;
        let scale = AxisScale::new(&gap);
        let mean = separable_coord_scale(&gap, &gap).0;
        assert!(gap.iter().all(|&c| scale.at(c) == mean), "{sign}");
    }

    // A longitude seam recovers the periodic step (1.0) instead of collapsing to 1/31.
    let seam: Vec<f32> = (0..32).map(|i| ((i + 16) % 32) as f32).collect();
    let scale = AxisScale::new(&seam);
    assert!(seam.iter().all(|&c| (scale.at(c) - 1.0).abs() < 1e-6));
    let rev_seam: Vec<f32> = seam.iter().copied().rev().collect();
    let rev_scale = AxisScale::new(&rev_seam);
    assert!(
        rev_seam
            .iter()
            .all(|&c| (rev_scale.at(c) - 1.0).abs() < 1e-6)
    );
    assert_eq!(AxisScale::new(&[]).at(0.), 1.);
    assert_eq!(AxisScale::new(&[1., 4.]).at(0.), 3.);
}
