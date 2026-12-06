use super::*;

#[test]
fn plateau_belongs_to_the_band_starting_at_its_value() {
    let cell = ContourGrid::from_vertex_corners([0.0, 0.0, 1.0, 1.0], 2, 2, vec![1.0; 4]).unwrap();
    let bands = march_isobands(&cell, &[0.0, 1.0, 2.0], 0).unwrap();
    assert_eq!(bands.len(), 1);
    assert_eq!((bands[0].min_elevation, bands[0].max_elevation), (1.0, 2.0));
    assert_eq!(shoelace_2x_f64(&bands[0].polygons[0][0]).abs(), 2.0);
}

#[test]
fn analytical_gaussian_hill_isobands_conserve_domain_area_and_nest_donuts() {
    let n = 65usize;
    let mut vals = Vec::with_capacity(n * n);
    for r in 0..n {
        let y = 1.0 - (r as f64) * (2.0 / ((n - 1) as f64));
        for c in 0..n {
            let x = -1.0 + (c as f64) * (2.0 / ((n - 1) as f64));
            vals.push(100.0 * (-3.0 * (x * x + y * y)).exp());
        }
    }
    let grid = ContourGrid::from_vertex_corners([-1.0, -1.0, 1.0, 1.0], n, n, vals).unwrap();
    let breaks = [0.0, 20.0, 40.0, 60.0, 80.0, 120.0];
    let bands = march_isobands(&grid, &breaks, 500_000).unwrap();
    assert_eq!(bands.len(), 5);

    // Bands [20,40), [40,60), [60,80) are donuts -> 1 exterior + 1 hole!
    for b in &bands[1..=3] {
        assert_eq!(b.polygons.len(), 1);
        assert_eq!(
            b.polygons[0].len(),
            2,
            "band [{}, {}) should have 1 exterior + 1 hole",
            b.min_elevation,
            b.max_elevation
        );
    }
    // Top peak [80, 120) has 1 exterior + 0 holes.
    assert_eq!(bands[4].polygons.len(), 1);
    assert_eq!(bands[4].polygons[0].len(), 1);

    // Exact area conservation across [-1, 1] x [-1, 1] (domain area = 4.0):
    let mut total_area = 0.0f64;
    for band in &bands {
        for poly in &band.polygons {
            let ext_a = (shoelace_2x_f64(&poly[0][..poly[0].len() - 1]) * 0.5).abs();
            let hole_a: f64 = poly[1..]
                .iter()
                .map(|h| (shoelace_2x_f64(&h[..h.len() - 1]) * 0.5).abs())
                .sum();
            assert!(ext_a > hole_a);
            total_area += ext_a - hole_a;
        }
    }
    assert!(
        (total_area - 4.0).abs() < 1e-9,
        "isobands area {total_area} != domain area 4.0"
    );
}

#[test]
fn saddle_and_double_saddle_isobands_conserve_area_with_zero_gaps() {
    // Explicit 2x2 saddle: TL=0, TR=10, BR=0, BL=10 -> center=5.0
    let grid = ContourGrid::from_vertex_corners(
        [0.0, 0.0, 1.0, 1.0],
        2,
        2,
        vec![0.0, 10.0, 10.0, 0.0],
    )
    .unwrap();
    let breaks = [-1.0, 3.0, 7.0, 11.0];
    let bands = march_isobands(&grid, &breaks, 10_000).unwrap();
    assert_eq!(bands.len(), 3);
    // Middle band [3, 7) spans the double saddle cleanly into 1 octagon.
    assert_eq!(bands[1].polygons.len(), 1);
    assert_eq!(bands[1].polygons[0][0].len(), 9); // 8 vertices + closing vertex

    let mut total_area = 0.0;
    for b in &bands {
        for poly in &b.polygons {
            let ext_a = (shoelace_2x_f64(&poly[0][..poly[0].len() - 1]) * 0.5).abs();
            total_area += ext_a;
        }
    }
    assert!(
        (total_area - 1.0).abs() < 1e-12,
        "double-saddle area {total_area} != 1.0"
    );
}
