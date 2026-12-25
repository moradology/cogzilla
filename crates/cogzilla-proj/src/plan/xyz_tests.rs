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

/// Pixels of a control-grid plan whose nearest cell differs from exact `f64` projection, and those
/// among them that a coordinate error of 0.01 px cannot explain.
fn misplaced_centres(
    crs: &CrsModel,
    inverse: &Affine2D,
    tile: TileCoord,
    plan: &CoordPlan<256>,
) -> (usize, usize) {
    let CoordPlan::Grid2D(grid) = plan else {
        panic!("{plan:?}")
    };
    let [west, _, east, north] = tile_bounds_3857(tile).to_array();
    let step = (east - west) / 256.;
    let origin = grid.origin();
    let (mut wrong, mut gross) = (0, 0);
    for py in 0..256 {
        grid.for_each_row_uv(py, |px, u, v| {
            let x = west + (px as f64 + 0.5) * step;
            let y = north - (py as f64 + 0.5) * step;
            let (x, y) = from_3857(crs, x, y);
            let (col, row) = inverse.forward(x, y);
            for (exact, x, origin) in [(col, u, origin.col), (row, v, origin.row)] {
                let cell = origin + cogzilla_raster::nearest_index_f64(x.into());
                wrong += usize::from(cell != exact.floor() as i32);
                let error = f64::from(origin) + f64::from(x) + 0.5 - exact;
                gross += usize::from(error.abs() > 0.01);
            }
        });
    }
    (wrong, gross)
}

#[test]
fn xyz_rotated_cross_crs_rounds_each_centre_once_3210() {
    for epsg in [4326, 32613] {
        let crs = CrsModel::from_epsg(epsg).unwrap();
        // Street-level tiles are flat enough for the grid to be exact. Wider ones bend slightly
        // between knots, which only moves centres already on a cell edge.
        for (z, x, y, exact) in [
            (20, 212_592, 398_000, true),
            (20, 213_001, 397_123, true),
            (20, 214_777, 401_555, true),
            (10, 207, 388, false),
        ] {
            let tile = TileCoord::new(z, x, y);
            let [west, south, east, north] = tile_bounds_3857(tile).to_array();
            let (cx, cy) = from_3857(&crs, 0.5 * (west + east), 0.5 * (south + north));
            let (ax, ay) = from_3857(&crs, east, 0.5 * (south + north));
            for turn in 1..5 {
                let pixel = (ax - cx).hypot(ay - cy) / 128. * (0.45 + 0.21 * f64::from(turn));
                let (sin, cos) = (0.7 * f64::from(turn)).sin_cos();
                let (a, b) = (pixel * cos, pixel * sin);
                let inverse = Affine2D {
                    a,
                    b,
                    c: cx - 1024. * (a + b),
                    d: b,
                    e: -a,
                    f: cy - 1024. * (b - a),
                }
                .invert()
                .unwrap();
                let plan = CoordPlan::build(&crs, &inverse, None, 2048, 2048, tile).unwrap();
                let (wrong, gross) = misplaced_centres(&crs, &inverse, tile, &plan);
                assert_eq!(gross, 0, "{epsg} z{z} {turn}");
                assert!(
                    wrong <= if exact { 0 } else { 256 },
                    "{epsg} z{z} {turn}: {wrong}"
                );
            }
        }
    }
}

#[test]
fn xyz_rotated_same_crs_rounds_each_centre_once_3210() {
    let tile = TileCoord::new(16, 56741, 17392);
    let [west, south, _, north] = tile_bounds_3857(tile).to_array();
    let build = |c: f64, f: f64, n: u32| {
        let pixel_to_crs = Affine2D {
            a: 2.794728846674552,
            b: 0.549391140799271,
            c,
            d: 0.549391140799271,
            e: -2.65140941863996,
            f,
        };
        let inverse = pixel_to_crs.invert().unwrap();
        let crs = CrsModel::from_epsg(3857).unwrap();
        let plan = CoordPlan::<256>::build(&crs, &inverse, None, n, n, tile).unwrap();
        assert_eq!(misplaced_centres(&crs, &inverse, tile, &plan), (0, 0));
        plan
    };
    build(14658898.659139285, 9402567.823997298, 512);
    // Half of this raster's columns are missing, so the tile runs past its edge.
    assert!(!build(14658898.659139285, 9402567.823997298, 256).all_in_bounds());
    // The tile lies well inside this raster, so samplers may skip their bounds checks.
    let inside = build(west - 3000., 0.5 * (north + south), 4096);
    assert_eq!(
        inside.all_in_bounds(),
        inside
            .in_bounds_window(FilterFootprint::Bilinear, 4096, 4096)
            .is_some()
    );
    assert!(inside.all_in_bounds());
}

#[test]
fn xyz_utm_edge_footprint_3210() {
    let affine = |c: f64| Affine2D {
        a: 14.331513356650248,
        b: 0.,
        c,
        d: 0.,
        e: -13.551532563753426,
        f: 4360254.5554498425,
    };
    let build = |c: f64| {
        CoordPlan::<256>::build(
            &CrsModel::from_epsg(32613).unwrap(),
            &affine(c).invert().unwrap(),
            None,
            1,
            1,
            TileCoord::new(10, 219, 390),
        )
    };
    // Destination columns 255.973..256.097 overlap the last column, whose centre is outside.
    let plan = build(701901.777146995).unwrap();
    assert_eq!(plan.src_pixel_bounds(), (0, 0, 0, 0));
    // Moving the raster 5 m east takes all of it off the tile.
    assert!(build(701906.777146995).is_none());
}

#[test]
fn exact_window_covers_footprints_beside_inside_centres_3210() {
    // Centres left of column 125 miss the raster, but their ten-row footprints reach it.
    let plan = CoordPlan::<256>::build_exact_2d(256, 4, |px, py| {
        (px as f64, -3. + 0.02 * px as f64 + 10. * py as f64)
    })
    .unwrap();
    assert_eq!(plan.src_pixel_bounds(), (0, 255, 0, 3));
}

#[test]
fn magnified_footprint_overlapping_the_edge_is_kept_3210() {
    // Half-pixel footprints reach 0.25 px past each centre. The raster starts at -0.5.
    let axis = |last: f32| [last - 1., last - 0.5, last];
    assert!(fetch_axis(-1.6, -0.6, 4, &axis(-0.6)).is_some());
    assert!(fetch_axis(-1.75, -0.75, 4, &axis(-0.75)).is_none());
    let grid = |last: f32| {
        GridPlan::<16>::try_build(4, 4, |x, y| {
            (last + 0.5 * (x as f32 - 15.), 0.1 * y as f32 + 1.)
        })
    };
    assert!(grid(-0.6).is_some());
    assert!(grid(-0.75).is_none());
}
