use super::*;

#[test]
fn step_m_always_appends_exact_terminal_endpoint() {
    let part = vec![(0.0, 0.0), (0.01, 0.0)]; // ~1113.19 m along equator
    let prof = discretize_geodesic_profile(
        &[part],
        false,
        &ProfileSampling::StepMeters(400.0),
        MAX_PROFILE_OUTPUT_SAMPLES,
    )
    .unwrap();
    // Should emit 0, 400, 800, 1113.1949...
    assert_eq!(prof.distances_m.len(), 4);
    assert_eq!(prof.distances_m[0], 0.0);
    assert_eq!(prof.distances_m[1], 400.0);
    assert_eq!(prof.distances_m[2], 800.0);
    assert!((prof.distances_m[3] - prof.length_m).abs() < 1e-9);
    assert!((prof.lonlat_pts.last().unwrap().0 - 0.01).abs() < 1e-12);
}

#[test]
fn fixed_samples_follows_curved_geodesic_over_long_arc() {
    // Seattle (-122.3321, 47.6062) -> Chicago (-87.6298, 41.8781)
    let part = vec![(-122.3321, 47.6062), (-87.6298, 41.8781)];
    let prof = discretize_geodesic_profile(
        &[part],
        false,
        &ProfileSampling::FixedSamples(3),
        MAX_PROFILE_OUTPUT_SAMPLES,
    )
    .unwrap();
    assert_eq!(prof.lonlat_pts.len(), 3);
    let mid_lat = prof.lonlat_pts[1].1;
    let linear_mid_lat = 0.5 * (47.6062 + 41.8781);
    assert!(mid_lat > linear_mid_lat + 1.2, "mid_lat={mid_lat}");
    assert!((prof.distances_m[1] - prof.length_m * 0.5).abs() < 1e-6);
}

#[test]
fn native_cog_profile_caps_off_raster_candidate_cells() {
    // 100_000 x 100_000 EPSG:4326 raster covering [0..10, 0..10] deg.
    let p2c = Affine2D {
        a: 0.0001,
        b: 0.0,
        c: 0.0,
        d: 0.0,
        e: -0.0001,
        f: 10.0,
    };
    let crs = CrsModel::WGS84;

    // 1. Single off-raster segment spanning 100k X columns at lat = -1.0 (outside Y bounds).
    let long_off_raster = vec![(0.0, -1.0), (10.0, -1.0)];
    let err =
        discretize_native_profile(&[long_off_raster], false, &crs, &p2c, 100_000, 100_000, 128)
            .unwrap_err();
    assert!(
        matches!(err, TilerError::BadRequest(_)),
        "expected BadRequest for huge off-raster COG segment, got {err:?}"
    );

    // 2. 10,000-vertex zigzag off-raster transect crossing 100 columns per segment.
    let mut zigzag = Vec::with_capacity(MAX_PROFILE_INPUT_VERTICES);
    for i in 0..MAX_PROFILE_INPUT_VERTICES {
        let lon = if i % 2 == 0 { 0.0 } else { 0.01 }; // 100 columns at 0.0001 deg/px
        zigzag.push((lon, -2.0));
    }
    let err_zig =
        discretize_native_profile(&[zigzag], false, &crs, &p2c, 100_000, 100_000, 256).unwrap_err();
    assert!(
        matches!(err_zig, TilerError::BadRequest(_)),
        "expected BadRequest for off-raster 10k-vertex COG transect, got {err_zig:?}"
    );
}

#[cfg(feature = "zarr")]
#[test]
fn native_zarr_rectilinear_profile_caps_off_raster_steps() {
    // Non-uniformly spaced 1D axes -> Rectilinear1D ZarrGeo covering [0..1, 0..1] deg.
    let x_axis =
        cogzilla_zarr::RectilinearAxis::from_centers("lon", &[0.0, 0.05, 0.15, 0.35, 0.65, 1.0])
            .unwrap();
    let y_axis =
        cogzilla_zarr::RectilinearAxis::from_centers("lat", &[0.0, 0.1, 0.25, 0.5, 0.8, 1.0])
            .unwrap();
    let bounds = [
        x_axis.min_val,
        y_axis.min_val,
        x_axis.max_val,
        y_axis.max_val,
    ];
    let geo = ZarrGeo {
        crs: cogzilla_zarr::ZarrCrs {
            model: CrsModel::WGS84,
            epsg: Some(4326),
            description: "EPSG:4326".into(),
        },
        grid: cogzilla_zarr::ZarrGrid::Rectilinear1D(cogzilla_zarr::RectilinearGrid {
            x: x_axis,
            y: y_axis,
        }),
        width: 6,
        height: 6,
        bounds,
        x_dim: "lon".into(),
        y_dim: "lat".into(),
        lon_0_360: false,
        lon_wrap_shift: 0,
    };
    assert!(
        geo.regular_affine().is_none(),
        "expected Rectilinear1D grid"
    );

    // 1. Single long off-raster segment far outside [0..1, 0..1].
    let long_off = vec![(10.0, 10.0), (50.0, 10.0)];
    let err = discretize_native_profile_zarr(&[long_off], false, &geo, 6, 6, 32).unwrap_err();
    assert!(
        matches!(err, TilerError::BadRequest(_)),
        "expected BadRequest for long off-raster Zarr segment, got {err:?}"
    );

    // 2. 10,000-vertex off-raster zigzag transect (must reject in O(cap) time).
    let mut zigzag = Vec::with_capacity(MAX_PROFILE_INPUT_VERTICES);
    for i in 0..MAX_PROFILE_INPUT_VERTICES {
        let lon = if i % 2 == 0 { 20.0 } else { 20.5 };
        zigzag.push((lon, 20.0));
    }
    let err_zig = discretize_native_profile_zarr(&[zigzag], false, &geo, 6, 6, 64).unwrap_err();
    assert!(
        matches!(err_zig, TilerError::BadRequest(_)),
        "expected BadRequest for 10k-vertex off-raster Zarr transect, got {err_zig:?}"
    );
}

fn four_by_one_grid() -> (CrsModel, Affine2D, [u8; 4]) {
    // 4 x 1 EPSG:4326 raster covering [0, 0, 4, 1] with cell values [10, 20, 30, 40].
    let p2c = Affine2D {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 0.0,
        e: -1.0,
        f: 1.0,
    };
    (CrsModel::WGS84, p2c, [10, 20, 30, 40])
}

fn sample_nearest_4x1(p2c: &Affine2D, samples: &[u8; 4], pts: &[(f64, f64)]) -> Vec<u8> {
    let inv = p2c.invert().unwrap();
    pts.iter()
        .map(|&(lon, lat)| {
            let (px, py) = inv.forward(lon, lat);
            let col = px.floor() as usize;
            let row = py.floor() as usize;
            assert_eq!(row, 0, "expected row 0 for ({lon}, {lat}), got {row}");
            samples[col]
        })
        .collect()
}

#[test]
fn native_midpoint_tracks_ellipsoidal_distance_in_projected_cell() {
    let grid = Affine2D {
        a: 20e6,
        b: 0.,
        c: -1e6,
        d: 0.,
        e: -20e6,
        f: 18e6,
    };
    let p = discretize_native_profile(
        &[vec![(0., 0.), (0., 80.)]],
        false,
        &CrsModel::WEB_MERCATOR,
        &grid,
        1,
        1,
        4,
    )
    .unwrap();
    assert_eq!(p.lonlat_pts.len(), 1);
    let (lon, lat) = p.lonlat_pts[0];
    assert!((lat - 40.117448).abs() < 1e-6);
    assert!((geodesic_inverse(0., 0., lon, lat).distance_m - p.distances_m[0]).abs() < 1e-5);
    let grid = Affine2D {
        e: -4e6,
        f: 16e6,
        ..grid
    };
    let p = discretize_native_profile(
        &[vec![(0., 0.), (0., 80.)]],
        false,
        &CrsModel::WEB_MERCATOR,
        &grid,
        1,
        4,
        8,
    )
    .unwrap();
    let rows: Vec<_> = p
        .lonlat_pts
        .iter()
        .map(|&(lon, lat)| {
            let (_, y) = CrsModel::WEB_MERCATOR.from_lonlat_deg_raw(lon, lat);
            ((grid.f - y) / -grid.e).floor() as i32
        })
        .collect();
    assert_eq!(rows, [3, 2, 1, 0]);
}

#[test]
fn native_periodic_grid_visits_both_sides_of_seam() {
    let grid = Affine2D {
        a: 1.,
        b: 0.,
        c: -180.,
        d: 0.,
        e: -1.,
        f: 0.5,
    };
    for (start, end, columns) in [(179.5, -179.5, [359, 0]), (-179.5, 179.5, [0, 359])] {
        let p = discretize_native_profile(
            &[vec![(start, 0.), (end, 0.)]],
            false,
            &CrsModel::WGS84,
            &grid,
            360,
            1,
            4,
        )
        .unwrap();
        assert_eq!(
            p.lonlat_pts
                .iter()
                .map(|p| (p.0 + 180.).floor() as i32)
                .collect::<Vec<_>>(),
            columns
        );
        assert_eq!(p.distances_m.len(), 2);
        assert!(p.distances_m[0] < p.distances_m[1]);
    }
}

#[test]
fn native_profile_merges_collinear_vertices_inside_cell_1242() {
    let (crs, mut p2c, raster) = four_by_one_grid();
    p2c.f = 0.5; // Collinear geodesic segments on the equator.

    let base = discretize_native_profile(
        &[vec![(0.2, 0.0), (2.8, 0.0)]],
        false,
        &crs,
        &p2c,
        4,
        1,
        MAX_PROFILE_OUTPUT_SAMPLES,
    )
    .unwrap();
    assert_eq!(
        sample_nearest_4x1(&p2c, &raster, &base.lonlat_pts),
        vec![10, 20, 30]
    );
    assert!((base.lonlat_pts[0].0 - 0.6).abs() < 1e-9);
    assert!((base.lonlat_pts[1].0 - 1.5).abs() < 1e-9);
    assert!((base.lonlat_pts[2].0 - 2.4).abs() < 1e-9);

    // Single intermediate collinear vertex inside cell 0.
    let with_one = discretize_native_profile(
        &[vec![(0.2, 0.0), (0.6, 0.0), (2.8, 0.0)]],
        false,
        &crs,
        &p2c,
        4,
        1,
        MAX_PROFILE_OUTPUT_SAMPLES,
    )
    .unwrap();
    assert_eq!(
        sample_nearest_4x1(&p2c, &raster, &with_one.lonlat_pts),
        vec![10, 20, 30]
    );
    assert_eq!(with_one.lonlat_pts.len(), base.lonlat_pts.len());
    for i in 0..base.lonlat_pts.len() {
        assert!(
            (with_one.lonlat_pts[i].0 - base.lonlat_pts[i].0).abs() < 1e-9,
            "lon mismatch at {i}: {} vs {}",
            with_one.lonlat_pts[i].0,
            base.lonlat_pts[i].0
        );
        assert!(
            (with_one.lonlat_pts[i].1 - base.lonlat_pts[i].1).abs() < 1e-9,
            "lat mismatch at {i}"
        );
        assert!(
            (with_one.distances_m[i] - base.distances_m[i]).abs() < 0.1,
            "distance mismatch at {i}: {} vs {}",
            with_one.distances_m[i],
            base.distances_m[i]
        );
    }

    // Multiple intermediate collinear vertices inside cell 0.
    let with_many = discretize_native_profile(
        &[vec![
            (0.2, 0.0),
            (0.4, 0.0),
            (0.6, 0.0),
            (0.8, 0.0),
            (2.8, 0.0),
        ]],
        false,
        &crs,
        &p2c,
        4,
        1,
        MAX_PROFILE_OUTPUT_SAMPLES,
    )
    .unwrap();
    assert_eq!(
        sample_nearest_4x1(&p2c, &raster, &with_many.lonlat_pts),
        vec![10, 20, 30]
    );
    assert_eq!(with_many.lonlat_pts.len(), 3);
    for i in 0..3 {
        assert!((with_many.lonlat_pts[i].0 - base.lonlat_pts[i].0).abs() < 1e-9);
        assert!(
            (with_many.distances_m[i] - base.distances_m[i]).abs() < 0.1,
            "distance mismatch at {i}: {} vs {}",
            with_many.distances_m[i],
            base.distances_m[i]
        );
    }

    // Vertex landing exactly on the cell 0 / cell 1 boundary.
    let on_boundary = discretize_native_profile(
        &[vec![(0.2, 0.0), (1.0, 0.0), (2.8, 0.0)]],
        false,
        &crs,
        &p2c,
        4,
        1,
        MAX_PROFILE_OUTPUT_SAMPLES,
    )
    .unwrap();
    assert_eq!(
        sample_nearest_4x1(&p2c, &raster, &on_boundary.lonlat_pts),
        vec![10, 20, 30]
    );
    assert_eq!(on_boundary.lonlat_pts.len(), 3);
    for i in 0..3 {
        assert!((on_boundary.lonlat_pts[i].0 - base.lonlat_pts[i].0).abs() < 1e-9);
        assert!(
            (on_boundary.distances_m[i] - base.distances_m[i]).abs() < 0.1,
            "distance mismatch at {i}: {} vs {}",
            on_boundary.distances_m[i],
            base.distances_m[i]
        );
    }
}

#[test]
fn native_profile_preserves_cell_reentry_and_multilinestring_parts_1242() {
    let (crs, p2c, raster) = four_by_one_grid();

    // 1. Path leaves cell 0 -> enters cell 1 -> returns to cell 0: must emit [10, 20, 10].
    let uturn = discretize_native_profile(
        &[vec![(0.2, 0.5), (1.5, 0.5), (0.2, 0.5)]],
        false,
        &crs,
        &p2c,
        4,
        1,
        MAX_PROFILE_OUTPUT_SAMPLES,
    )
    .unwrap();
    assert_eq!(
        sample_nearest_4x1(&p2c, &raster, &uturn.lonlat_pts),
        vec![10, 20, 10]
    );
    assert!(uturn.distances_m[0] < uturn.distances_m[1]);
    assert!(uturn.distances_m[1] < uturn.distances_m[2]);
    assert!(uturn.distances_m[2] < uturn.length_m);

    let touch = discretize_native_profile(
        &[vec![(0.2, 0.5), (1.0, 0.5), (0.2, 0.5)]],
        false,
        &crs,
        &p2c,
        4,
        1,
        MAX_PROFILE_OUTPUT_SAMPLES,
    )
    .unwrap();
    assert_eq!(
        sample_nearest_4x1(&p2c, &raster, &touch.lonlat_pts),
        vec![10]
    );

    // 2. Disconnected MultiLineString parts both touching cell 0: must NOT merge across parts.
    let multi = discretize_native_profile(
        &[vec![(0.2, 0.5), (0.8, 0.5)], vec![(0.3, 0.5), (1.6, 0.5)]],
        true,
        &crs,
        &p2c,
        4,
        1,
        MAX_PROFILE_OUTPUT_SAMPLES,
    )
    .unwrap();
    assert_eq!(
        sample_nearest_4x1(&p2c, &raster, &multi.lonlat_pts),
        vec![10, 10, 20]
    );
    assert_eq!(multi.part_breaks, Some(vec![0, 1]));
    assert!(multi.distances_m[0] < multi.distances_m[1]);
    assert!(multi.distances_m[1] < multi.distances_m[2]);

    // 3. Path leaves raster bounds from cell 0 and re-enters cell 0: must emit [10, 10].
    let leave_and_reenter = discretize_native_profile(
        &[vec![(0.2, 0.5), (-0.5, 0.5), (0.2, 0.5)]],
        false,
        &crs,
        &p2c,
        4,
        1,
        MAX_PROFILE_OUTPUT_SAMPLES,
    )
    .unwrap();
    assert_eq!(
        sample_nearest_4x1(&p2c, &raster, &leave_and_reenter.lonlat_pts),
        vec![10, 10]
    );
    assert!(leave_and_reenter.distances_m[0] < leave_and_reenter.distances_m[1]);
}

#[test]
fn discretize_step_meters_handles_usize_max_output_cap_without_overflow() {
    let prof = discretize_geodesic_profile(
        &[vec![(0.0, 0.0), (0.01, 0.0)]],
        false,
        &ProfileSampling::StepMeters(500.0),
        usize::MAX,
    )
    .unwrap();
    assert!(prof.lonlat_pts.len() >= 2);
}
