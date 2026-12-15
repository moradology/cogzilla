use super::*;

fn plan(n: u32, x: f64, y: f64, tile: TileCoord) -> Option<CoordPlan<256>> {
    let affine = Affine2D {
        a: 14.,
        b: 0.,
        c: x,
        d: 0.,
        e: -14.,
        f: y,
    };
    CoordPlan::build(
        &CrsModel::from_epsg(3857).unwrap(),
        &affine.invert().unwrap(),
        None,
        n,
        n,
        tile,
    )
}

#[test]
fn xyz_14m_footprint() {
    let tile = TileCoord::new(10, 512, 512);
    assert_eq!(
        plan(1, 1., -1., tile).unwrap().src_pixel_bounds(),
        (0, 0, 0, 0)
    );
    assert!(plan(1, -15., -1., tile).is_none());
    assert!(plan(1, 1., 15., tile).is_none());
}

#[test]
fn xyz_14m_nearest() {
    let CoordPlan::Separable1D { origin, u, .. } =
        plan(128, 99302., 14., TileCoord::new(16, 32932, 32768)).unwrap()
    else {
        panic!()
    };
    assert_eq!(
        origin.col + cogzilla_raster::nearest_index_f64(u[86].into()),
        84
    );
    // Exercise the same boundary with zero origin as well.
    let (axis, ..) = fill_axis::<2>(128, |i| i as f64 * 84.99999658811223, 1., 0.);
    assert_eq!(axis[1], 84.5_f32.next_down());
}

#[test]
fn xyz_14m_dense_footprint() {
    let project = |x: usize, y: usize| (5. + 11. * x as f64, 5. + 11. * y as f64);
    assert!(CoordPlan::<4>::build_exact_2d(1, 1, project).is_some());
    assert!(CoordPlan::<4>::build_exact_2d(1, 1, |x, y| project(x + 1, y)).is_none());
}

#[test]
fn grid_footprint_requires_positive_overlap() {
    let grid = |start: f32| {
        GridPlan::<16>::try_build(64, 64, |x, y| {
            (start + 4. * x as f32, start + 4. * y as f32)
        })
    };
    assert_eq!(grid(65.).unwrap().source_window(), (63, 63, 63, 63));
    assert!(grid(65.5).is_none());
}
