use cogzilla_proj::{CoordPlan, FilterFootprint::*, GridPlan};

#[test]
fn last_pixel_slivers_and_adjacent_misses() {
    fn check<const N: usize>() {
        // Only the final column, row, or bottom-right pixel reaches the raster.
        let end = (N - 1) as f32;
        for (right, bottom) in [(true, false), (false, true), (true, true)] {
            let build = |offset: f32| {
                GridPlan::<N>::try_build(1024, 1024, |x, y| {
                    (
                        if right { x as f32 - end - offset } else { 2.0 },
                        if bottom { y as f32 - end - offset } else { 2.0 },
                    )
                })
            };
            let grid = build(0.25).expect("last pixel must survive culling");
            assert!(grid.touches(1024, 1024));
            // At -0.75 the centre misses, but half of its unit footprint still reaches in.
            assert!(build(0.75).is_some());
            assert!(build(1.01).is_none());
            let mut hits = 0;
            for py in 0..N {
                grid.for_each_row_uv(py, |px, u, v| {
                    if u >= -0.5 && v >= -0.5 {
                        assert!(!right || px == N - 1);
                        assert!(!bottom || py == N - 1);
                        hits += 1;
                    }
                });
            }
            assert_eq!(hits, if right && bottom { 1 } else { N });
            let cols = if right { (0, 0) } else { (2, 3) };
            let rows = if bottom { (0, 0) } else { (2, 3) };
            assert_eq!(grid.source_window(), (cols.0, cols.1, rows.0, rows.1));
        }
    }
    check::<1>();
    check::<2>();
    check::<7>();
    check::<15>();
    check::<16>();
    check::<17>();
    check::<24>();
    check::<31>();
    check::<32>();
    check::<33>();
    check::<255>();
    check::<256>();
    check::<257>();
    check::<513>();
}

#[test]
fn bounds_require_all_taps_on_both_axes() {
    for (x, expected) in [
        (-0.5, [true, false, false, false]),
        (0.0, [true, true, false, false]),
        (1.0, [true, true, true, false]),
        (2.0, [true; 4]),
        (4.75, [true; 4]),
        (5.0, [true, true, true, false]),
        (6.0, [true, true, false, false]),
        (7.0, [true, false, false, false]),
        (7.5, [false; 4]),
    ] {
        for uv in [(x, 3.0), (3.0, x)] {
            let grid = GridPlan::<17>::try_build(8, 8, |_, _| uv).unwrap();
            assert_eq!(
                [Nearest, Bilinear, Cubic, Lanczos].map(|f| grid.all_in_bounds_for(f, 8, 8)),
                expected,
                "{uv:?}"
            );
        }
    }
    let grid = GridPlan::<1>::try_build(8, 8, |_, _| (3.0, 3.0)).unwrap();
    let plan = CoordPlan::Grid2D(grid);
    assert_eq!(plan.in_bounds_window(Cubic, 8, 8), Some((2, 5, 2, 5)));
    assert_eq!(plan.in_bounds_window(Lanczos, 8, 8), Some((1, 6, 1, 6)));
    assert_eq!(plan.in_bounds_window(Lanczos, 6, 8), None);
}

#[test]
fn invalid_grid_construction_is_rejected() {
    assert!(GridPlan::<0>::try_build(8, 8, |_, _| unreachable!()).is_none());
    assert!(GridPlan::<7>::try_build(8, 8, |_, _| (0.0, f32::NAN)).is_none());
    assert!(
        GridPlan::<7>::try_build(8, 8, |x, _| (if x < 3.0 { 0.0 } else { 7.0 }, 1.0)).is_none()
    );
}
