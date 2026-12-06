use super::*;
use super::super::mvt::shoelace_2x_f64;

#[test]
fn touching_hole_and_shell_are_individually_simple() {
    let grid = ContourGrid::from_pixel_centers(
        [0.0, 0.0, 3.0, 3.0],
        3,
        3,
        vec![1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0],
    )
    .unwrap();
    let classes = polygonize_grid(&grid, 0).unwrap();
    let polys = &classes.iter().find(|c| c.value == 1).unwrap().polygons;
    assert_eq!(polys.len(), 1);
    assert_eq!(polys[0].len(), 2);
    for (ring, area) in polys[0].iter().zip([8.0, 1.0]) {
        assert_eq!(ring.first(), ring.last());
        for i in 1..ring.len() - 1 {
            assert!(!ring[..i].contains(&ring[i]));
        }
        assert_eq!(shoelace_2x_f64(ring).abs(), 2.0 * area);
    }
}

#[test]
fn two_to_the_63_is_outside_the_class_range() {
    let grid = ContourGrid {
        width: 1,
        height: 1,
        origin_x: 0.5,
        origin_y: 0.5,
        step_x: 1.0,
        step_y: -1.0,
        values: vec![2.0_f64.powi(63)],
    };
    assert!(polygonize_grid(&grid, 0).unwrap().is_empty());
}

#[test]
fn polygonize_nested_islands_holes_and_nodata_on_pixel_corners() {
    // 5x5 discrete class grid:
    // Class 1 outer frame with a class 2 island inside, containing a class 1 hole inside class 2,
    // plus a NaN nodata cell in the corner.
    let vals = vec![
        f64::NAN, 1.0, 1.0, 1.0, 1.0, //
        1.0, 2.0, 2.0, 2.0, 1.0, //
        1.0, 2.0, 1.0, 2.0, 1.0, //
        1.0, 2.0, 2.0, 2.0, 1.0, //
        1.0, 1.0, 1.0, 1.0, 1.0, //
    ];
    let grid = ContourGrid::from_pixel_centers([0.0, 0.0, 5.0, 5.0], 5, 5, vals).unwrap();
    let classes = polygonize_grid(&grid, 100_000).unwrap();
    assert_eq!(classes.len(), 2);
    assert_eq!(classes[0].value, 1);
    assert_eq!(classes[1].value, 2);

    // Class 1 has 2 polygons: outer donut (with 3x3 hole) + inner 1x1 island at [2..3, 2..3].
    assert_eq!(classes[0].polygons.len(), 2);
    let c1_area: f64 = classes[0]
        .polygons
        .iter()
        .map(|p| {
            let ext = (shoelace_2x_f64(&p[0][..p[0].len() - 1]) * 0.5).abs();
            let holes: f64 = p[1..]
                .iter()
                .map(|h| (shoelace_2x_f64(&h[..h.len() - 1]) * 0.5).abs())
                .sum();
            ext - holes
        })
        .sum();
    assert!((c1_area - 16.0).abs() < 1e-12, "class 1 area {c1_area} != 16.0");

    // Class 2 has 1 donut polygon (3x3 outer minus 1x1 hole = 8.0) with exact integer pixel-corner vertices.
    assert_eq!(classes[1].polygons.len(), 1);
    assert_eq!(classes[1].polygons[0].len(), 2);
    for ring in &classes[1].polygons[0] {
        assert_eq!(ring.len(), 5, "orthogonal rectangle should simplify to 4 corners + close");
        for &[x, y] in ring {
            assert!((x - x.round()).abs() < 1e-12 && (y - y.round()).abs() < 1e-12);
        }
    }
    let c2_ext = (shoelace_2x_f64(&classes[1].polygons[0][0][..4]) * 0.5).abs();
    let c2_hole = (shoelace_2x_f64(&classes[1].polygons[0][1][..4]) * 0.5).abs();
    assert!((c2_ext - c2_hole - 8.0).abs() < 1e-12);
}
