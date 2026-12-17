use super::*;
use crate::lookup_tms;

fn assert_bounds_close(a: [f64; 4], b: [f64; 4], tol: f64) {
    for i in 0..4 {
        assert!(
            (a[i] - b[i]).abs() < tol,
            "bounds[{i}] mismatch: {} vs {} (diff {})",
            a[i],
            b[i],
            (a[i] - b[i]).abs()
        );
    }
}

#[test]
fn from_tms_tile_matches_tile_bounds_across_grids() {
    // WebMercatorQuad native 256 and @2x 512
    let wm = lookup_tms("WebMercatorQuad").unwrap();
    let gb_wm = GeoBox::from_tms_tile(wm, 4, 3, 5, None).unwrap();
    assert_eq!((gb_wm.width, gb_wm.height), (256, 256));
    assert_bounds_close(
        gb_wm.bounds(),
        wm.tile_bounds(4, 3, 5, 0.0, 256).unwrap(),
        1e-9,
    );

    let gb_wm_2x = GeoBox::from_tms_tile(wm, 4, 3, 5, Some(512)).unwrap();
    assert_eq!((gb_wm_2x.width, gb_wm_2x.height), (512, 512));
    assert_bounds_close(
        gb_wm_2x.bounds(),
        wm.tile_bounds(4, 3, 5, 0.0, 512).unwrap(),
        1e-9,
    );

    // WorldCRS84Quad
    let crs84 = lookup_tms("WorldCRS84Quad").unwrap();
    let gb_84 = GeoBox::from_tms_tile(crs84, 2, 3, 1, None).unwrap();
    assert_bounds_close(
        gb_84.bounds(),
        crs84.tile_bounds(2, 3, 1, 0.0, 256).unwrap(),
        1e-9,
    );

    // CDB1GlobalGrid: z=0 has native tile_width = 1024; matrix id "-10" has tile_width = 1
    // Verify z=0 native tile_width=1024 and tile_size=Some(512)
    let cdb = lookup_tms("CDB1GlobalGrid").unwrap();
    let gb_cdb = GeoBox::from_tms_tile(cdb, 0, 10, 20, None).unwrap();
    assert_eq!((gb_cdb.width, gb_cdb.height), (1024, 1024));
    assert_bounds_close(
        gb_cdb.bounds(),
        cdb.tile_bounds(0, 10, 20, 0.0, 1024).unwrap(),
        1e-9,
    );
    // Synthetic single-pixel tile_size=Some(1)
    let gb_cdb_1 = GeoBox::from_tms_tile(cdb, 0, 10, 20, Some(1)).unwrap();
    assert_eq!((gb_cdb_1.width, gb_cdb_1.height), (1, 1));
    assert_bounds_close(
        gb_cdb_1.bounds(),
        cdb.tile_bounds(0, 10, 20, 0.0, 1).unwrap(),
        1e-9,
    );

    // Out-of-bounds tile coord & zero tile_size rejected
    assert!(matches!(
        GeoBox::from_tms_tile(wm, 0, 1, 0, None),
        Err(TmsError::InvalidTileCoord { .. })
    ));
    assert!(matches!(
        GeoBox::from_tms_tile(wm, 0, 0, 0, Some(0)),
        Err(TmsError::InvalidGeoBox(_))
    ));
}

#[test]
fn pad_and_crop_roundtrip_north_up_south_up_and_rotated() {
    let affines = [
        // North-up
        Affine2D {
            a: 10.0,
            b: 0.0,
            c: 500_000.0,
            d: 0.0,
            e: -10.0,
            f: 4_500_000.0,
        },
        // South-up (e > 0)
        Affine2D {
            a: 10.0,
            b: 0.0,
            c: 500_000.0,
            d: 0.0,
            e: 10.0,
            f: 4_500_000.0,
        },
        // Rotated / sheared (b != 0, d != 0)
        Affine2D {
            a: 8.0,
            b: 6.0,
            c: 500_000.0,
            d: 6.0,
            e: -8.0,
            f: 4_500_000.0,
        },
    ];

    let crs = CrsModel::from_epsg(32631).unwrap();
    for affine in affines {
        let orig = GeoBox::new(crs.clone(), affine, 64, 48).unwrap();
        let padded = orig.pad_pixels(4).unwrap();
        assert_eq!((padded.width, padded.height), (72, 56));
        // Pixel (4, 4) of padded must map to the exact same CRS point as pixel (0, 0) of orig
        assert_eq!(padded.pixel_ul(4, 4), orig.pixel_ul(0, 0));
        assert_eq!(padded.pixel_center(4, 4), orig.pixel_center(0, 0));

        let cropped = padded.crop_halo(4).unwrap();
        assert_eq!(cropped, orig);
    }

    // crop_halo rejects 2 * h >= width or height
    let orig = GeoBox::new(crs, affines[0], 16, 10).unwrap();
    assert!(matches!(orig.crop_halo(5), Err(TmsError::InvalidGeoBox(_))));
    assert!(matches!(orig.crop_halo(8), Err(TmsError::InvalidGeoBox(_))));
    assert!(orig.crop_halo(4).is_ok());
}

#[test]
fn bounds_handles_south_up_and_rotated_affines() {
    let crs = CrsModel::from_epsg(32631).unwrap();
    // South-up: x in [100, 200], y in [300, 350]
    let south_up = GeoBox::new(
        crs.clone(),
        Affine2D {
            a: 10.0,
            b: 0.0,
            c: 100.0,
            d: 0.0,
            e: 5.0,
            f: 300.0,
        },
        10,
        10,
    )
    .unwrap();
    assert_eq!(south_up.bounds(), [100.0, 300.0, 200.0, 350.0]);

    // 90-degree rotated: col -> +y, row -> -x
    let rotated = GeoBox::new(
        crs,
        Affine2D {
            a: 0.0,
            b: -10.0,
            c: 100.0,
            d: 10.0,
            e: 0.0,
            f: 200.0,
        },
        4,
        6,
    )
    .unwrap();
    // Corners: (0,0)->(100,200), (4,0)->(100,240), (0,6)->(40,200), (4,6)->(40,240)
    assert_eq!(rotated.bounds(), [40.0, 200.0, 100.0, 240.0]);
}

#[test]
fn bounds_wgs84_handles_antimeridian_and_polar() {
    // Geographic antimeridian-crossing bbox
    let gb_am = GeoBox::from_bbox([170.0, -10.0, -170.0, 10.0], CrsModel::WGS84, 64, 64).unwrap();
    let wgs = gb_am.bounds_wgs84();
    assert!(wgs.iter().all(|v| v.is_finite()));
    assert!((wgs[1] - (-10.0)).abs() < 1e-6);
    assert!((wgs[3] - 10.0).abs() < 1e-6);

    // Arctic polar stereographic (UPS North, EPSG:32661) covering the North Pole
    let gb_pole = GeoBox::centered_utm(0.0, 89.0, 64, 64, 10_000.0).unwrap();
    let wgs_pole = gb_pole.bounds_wgs84();
    assert!(wgs_pole.iter().all(|v| v.is_finite()));
    assert!(wgs_pole[3] > 88.0);
}

#[test]
fn from_bbox_resolution_snap_origin_aligns_adjacent_grids() {
    let crs = CrsModel::from_epsg(32631).unwrap();
    let g1 =
        GeoBox::from_bbox_resolution([103.2, 201.7, 248.9, 349.1], crs.clone(), 10.0, 10.0, true)
            .unwrap();
    let g2 =
        GeoBox::from_bbox_resolution([248.9, 201.7, 391.4, 349.1], crs, 10.0, 10.0, true).unwrap();

    // Both origins snap to exact multiples of 10.0
    assert_eq!(g1.affine.c, 100.0);
    assert_eq!(g1.affine.f, 350.0);
    assert_eq!(g2.affine.c, 240.0);
    assert_eq!(g2.affine.f, 350.0);

    // The pixel grid offset between g1 and g2 is an exact integer number of pixels
    let col_offset = (g2.affine.c - g1.affine.c) / g1.affine.a;
    let row_offset = (g2.affine.f - g1.affine.f) / g1.affine.e;
    assert_eq!(col_offset, col_offset.round());
    assert_eq!(row_offset, row_offset.round());

    // Overflow / absurd dimension cap checks
    let huge = GeoBox::from_bbox_resolution(
        [0.0, 0.0, 1e12, 1e12],
        CrsModel::WEB_MERCATOR,
        1.0,
        1.0,
        false,
    );
    assert!(matches!(huge, Err(TmsError::InvalidGeoBox(_))));

    // Exceeding DEFAULT_MAX_GEOBOX_DIM (65_536) is rejected by default...
    let over_cap = GeoBox::from_bbox_resolution(
        [0.0, 0.0, 70_000.0, 100.0],
        crate::CrsModel::WEB_MERCATOR,
        1.0,
        1.0,
        false,
    );
    assert!(matches!(over_cap, Err(TmsError::InvalidGeoBox(_))));

    // ...while from_bbox_resolution_capped allows overriding the cap explicitly.
    let allowed = GeoBox::from_bbox_resolution_capped(
        [0.0, 0.0, 70_000.0, 100.0],
        crate::CrsModel::WEB_MERCATOR,
        1.0,
        1.0,
        false,
        100_000,
    )
    .unwrap();
    assert_eq!((allowed.width, allowed.height), (70_000, 100));
    assert_eq!(
        allowed.affine,
        crate::Affine2D::from_gdal([0.0, 1.0, 0.0, 100.0, 0.0, -1.0])
    );

    // Zero max_dim and non-positive / non-finite resolutions are rejected.
    assert!(matches!(
        GeoBox::from_bbox_resolution_capped(
            [0.0, 0.0, 10.0, 10.0],
            CrsModel::WEB_MERCATOR,
            1.0,
            1.0,
            false,
            0
        ),
        Err(TmsError::InvalidGeoBox(_))
    ));
    assert!(matches!(
        GeoBox::from_bbox_resolution(
            [0.0, 0.0, 10.0, 10.0],
            CrsModel::WEB_MERCATOR,
            0.0,
            1.0,
            false
        ),
        Err(TmsError::InvalidGeoBox(_))
    ));
    assert!(matches!(
        GeoBox::from_bbox_resolution(
            [0.0, 0.0, 10.0, 10.0],
            CrsModel::WEB_MERCATOR,
            f64::NAN,
            1.0,
            false
        ),
        Err(TmsError::InvalidGeoBox(_))
    ));
}

#[test]
fn centered_utm_constructs_snapped_metric_grid() {
    let gb = GeoBox::centered_utm(-122.4194, 37.7749, 256, 256, 10.0).unwrap();
    assert_eq!(gb.crs, CrsModel::from_epsg(32610).unwrap());
    assert_eq!((gb.width, gb.height), (256, 256));
    assert_eq!(gb.affine.a, 10.0);
    assert_eq!(gb.affine.e, -10.0);
    assert_eq!(gb.affine.c % 10.0, 0.0);
    assert_eq!(gb.affine.f % 10.0, 0.0);

    // Center of GeoBox projects back close to San Francisco
    let (cx, cy) = gb.pixel_ul(128, 128);
    let (lon, lat) = gb.crs.to_lonlat_deg_raw(cx, cy);
    assert!((lon - (-122.4194)).abs() < 1e-3);
    assert!((lat - 37.7749).abs() < 1e-3);
}

#[test]
fn rejects_invalid_geobox_inputs() {
    let crs = CrsModel::WEB_MERCATOR;
    let id = Affine2D {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 0.0,
        e: -1.0,
        f: 0.0,
    };
    // Zero dims
    assert!(GeoBox::new(crs.clone(), id, 0, 10).is_err());
    assert!(GeoBox::new(crs.clone(), id, 10, 0).is_err());
    // Singular affine (det = 0)
    let singular = Affine2D {
        a: 1.0,
        b: 2.0,
        c: 0.0,
        d: 2.0,
        e: 4.0,
        f: 0.0,
    };
    assert!(GeoBox::new(crs.clone(), singular, 10, 10).is_err());
    // NaN coefficient
    let nan_aff = Affine2D {
        a: f64::NAN,
        b: 0.0,
        c: 0.0,
        d: 0.0,
        e: -1.0,
        f: 0.0,
    };
    assert!(GeoBox::new(crs.clone(), nan_aff, 10, 10).is_err());
    // Non-geographic inverted X bbox rejected
    assert!(GeoBox::from_bbox([10.0, 0.0, 5.0, 10.0], crs, 10, 10).is_err());
}

#[test]
fn epsg_identity_is_tracked_and_inferred() {
    // Explicit TMS EPSG (projected non-Mercator LAEA)
    let laea = lookup_tms("EuropeanETRS89_LAEAQuad").unwrap();
    let gb_laea = GeoBox::from_tms_tile(laea, 0, 0, 0, None).unwrap();
    assert_eq!(gb_laea.epsg(), Some(3035));
    assert_eq!(gb_laea.pad_pixels(2).unwrap().epsg(), Some(3035));
    assert_eq!(gb_laea.crop_halo(2).unwrap().epsg(), Some(3035));

    // centered_utm populates UTM and UPS codes
    let gb_sf = GeoBox::centered_utm(-122.4194, 37.7749, 64, 64, 10.0).unwrap();
    assert_eq!(gb_sf.epsg(), Some(32610));
    let gb_pole = GeoBox::centered_utm(0.0, 89.0, 64, 64, 10_000.0).unwrap();
    assert_eq!(gb_pole.epsg(), Some(32661));

    // from_bbox_epsg preserves arbitrary EPSG codes
    let gb_5070 = GeoBox::from_bbox_epsg([0.0, 0.0, 1000.0, 1000.0], 5070, 32, 32).unwrap();
    assert_eq!(gb_5070.epsg(), Some(5070));

    // from_bbox infers 3857, 4326, 3395, and WGS84 UTM North/South
    assert_eq!(
        GeoBox::from_bbox([0.0, 0.0, 100.0, 100.0], CrsModel::WEB_MERCATOR, 8, 8)
            .unwrap()
            .epsg(),
        Some(3857)
    );
    assert_eq!(
        GeoBox::from_bbox([0.0, 0.0, 1.0, 1.0], CrsModel::WGS84, 8, 8)
            .unwrap()
            .epsg(),
        Some(4326)
    );
    assert_eq!(
        GeoBox::from_bbox([0.0, 0.0, 100.0, 100.0], CrsModel::WORLD_MERCATOR, 8, 8)
            .unwrap()
            .epsg(),
        Some(3395)
    );
    assert_eq!(
        GeoBox::from_bbox(
            [500_000.0, 4_000_000.0, 501_000.0, 4_001_000.0],
            CrsModel::from_epsg(32610).unwrap(),
            8,
            8
        )
        .unwrap()
        .epsg(),
        Some(32610)
    );
    assert_eq!(
        GeoBox::from_bbox(
            [500_000.0, 6_000_000.0, 501_000.0, 6_001_000.0],
            CrsModel::from_epsg(32755).unwrap(),
            8,
            8
        )
        .unwrap()
        .epsg(),
        Some(32755)
    );

    // Resolved projected CRSes (e.g. Albers 5070, LAEA 3035) preserve their EPSG identity
    let albers_5070 = CrsModel::from_epsg(5070).unwrap();
    let gb_5070_from_model =
        GeoBox::from_bbox([0.0, 0.0, 1000.0, 1000.0], albers_5070, 8, 8).unwrap();
    assert_eq!(gb_5070_from_model.epsg(), Some(5070));
    assert_eq!(
        gb_5070_from_model
            .clone()
            .try_with_epsg(5070)
            .unwrap()
            .epsg(),
        Some(5070)
    );
    assert!(matches!(
        gb_5070_from_model.try_with_epsg(4326),
        Err(TmsError::CrsMismatch {
            expected: Some(5070),
            actual: 4326,
        })
    ));

    let laea_3035 = CrsModel::from_epsg(3035).unwrap();
    let gb_3035 = GeoBox::from_bbox(
        [2_500_000.0, 1_500_000.0, 2_501_000.0, 1_501_000.0],
        laea_3035,
        8,
        8,
    )
    .unwrap();
    assert_eq!(gb_3035.epsg(), Some(3035));

    // Unregistered custom projection returns None rather than 4326, and rejects conflicting tags
    let custom_crs = cogzilla_proj::CrsModel::new(cogzilla_proj::Projection::TransverseMercator(
        cogzilla_proj::TransverseMercator::new(
            cogzilla_proj::Ellipsoid::WGS84,
            12.345,
            1.234,
            0.9997,
            123_456.0,
            654_321.0,
        ),
    ));
    let gb_custom = GeoBox::from_bbox([0.0, 0.0, 1000.0, 1000.0], custom_crs, 8, 8).unwrap();
    assert_eq!(gb_custom.epsg(), None);
    assert!(matches!(
        gb_custom.try_with_epsg(4326),
        Err(TmsError::CrsMismatch {
            expected: None,
            actual: 4326,
        })
    ));
}

#[test]
fn window_of_round_trips_an_integer_window_on_a_rotated_grid() {
    let crs = CrsModel::from_epsg(32610).unwrap();
    let affine = Affine2D {
        a: 10.0,
        b: 3.0,
        c: 500_000.0,
        d: -2.0,
        e: 8.0,
        f: 4_100_000.0,
    };
    let parent = GeoBox::new(crs.clone(), affine, 10, 8).unwrap();
    let window = PixelWindow::new(3..8, 2..6).unwrap();
    let child = parent.window(window.clone()).unwrap();
    assert_eq!(parent.window_of(&child).unwrap(), window);

    let (c, f) = affine.forward(3.49, 2.0);
    let fractional = GeoBox::new(crs, Affine2D { c, f, ..affine }, 5, 4).unwrap();
    assert!(parent.window_of(&fractional).is_err());
}

#[test]
fn window_of_rejects_crs_basis_fractional_and_out_of_parent() {
    let crs = CrsModel::from_epsg(32610).unwrap();
    let affine = Affine2D {
        a: 10.0,
        b: 3.0,
        c: 500_000.0,
        d: -2.0,
        e: 8.0,
        f: 4_100_000.0,
    };
    let parent = GeoBox::new(crs.clone(), affine, 10, 8).unwrap();

    // Full-parent identity window round-trips
    assert_eq!(
        parent.window_of(&parent).unwrap(),
        PixelWindow::new(0..10, 0..8).unwrap()
    );

    // Numerical noise well within SUBPIXEL_TOLERANCE is accepted
    let (c_jit, f_jit) = affine.forward(3.0 + 1e-9, 2.0 - 1e-9);
    let jittered = GeoBox::new(
        crs.clone(),
        Affine2D {
            c: c_jit,
            f: f_jit,
            ..affine
        },
        5,
        4,
    )
    .unwrap();
    assert_eq!(
        parent.window_of(&jittered).unwrap(),
        PixelWindow::new(3..8, 2..6).unwrap()
    );

    // Incompatible CRS
    let other_crs = CrsModel::from_epsg(32611).unwrap();
    let wrong_crs = GeoBox::new(other_crs, affine, 5, 4).unwrap();
    assert!(matches!(
        parent.window_of(&wrong_crs),
        Err(TmsError::InvalidGeoBox(_))
    ));

    // Conflicting EPSG tag even with same CrsModel (e.g. direct field mutation)
    let mut wrong_epsg = parent
        .window(PixelWindow::new(0..5, 0..4).unwrap())
        .unwrap();
    wrong_epsg.epsg = Some(4326);
    assert!(matches!(
        parent.window_of(&wrong_epsg),
        Err(TmsError::InvalidGeoBox(_))
    ));

    // Incompatible pixel basis (scale mismatch)
    let wrong_scale = GeoBox::new(crs.clone(), Affine2D { a: 10.1, ..affine }, 5, 4).unwrap();
    assert!(matches!(
        parent.window_of(&wrong_scale),
        Err(TmsError::InvalidGeoBox(_))
    ));

    // Incompatible pixel basis (rotation/shear mismatch)
    let wrong_rot = GeoBox::new(crs.clone(), Affine2D { b: 3.1, ..affine }, 5, 4).unwrap();
    assert!(matches!(
        parent.window_of(&wrong_rot),
        Err(TmsError::InvalidGeoBox(_))
    ));

    // Fractional row placement
    let (c_fr, f_fr) = affine.forward(3.0, 2.01);
    let frac_row = GeoBox::new(
        crs.clone(),
        Affine2D {
            c: c_fr,
            f: f_fr,
            ..affine
        },
        5,
        4,
    )
    .unwrap();
    assert!(matches!(
        parent.window_of(&frac_row),
        Err(TmsError::InvalidGeoBox(_))
    ));

    // Negative start (outside parent on left/top)
    let (c_neg, f_neg) = affine.forward(-1.0, 0.0);
    let neg_start = GeoBox::new(
        crs.clone(),
        Affine2D {
            c: c_neg,
            f: f_neg,
            ..affine
        },
        5,
        4,
    )
    .unwrap();
    assert!(matches!(
        parent.window_of(&neg_start),
        Err(TmsError::InvalidGeoBox(_))
    ));

    // End exceeding parent width / height
    let (c_oob, f_oob) = affine.forward(6.0, 2.0);
    let oob_col = GeoBox::new(
        crs.clone(),
        Affine2D {
            c: c_oob,
            f: f_oob,
            ..affine
        },
        5,
        4,
    )
    .unwrap();
    assert!(matches!(
        parent.window_of(&oob_col),
        Err(TmsError::InvalidGeoBox(_))
    ));

    let (c_oob_r, f_oob_r) = affine.forward(0.0, 5.0);
    let oob_row = GeoBox::new(
        crs,
        Affine2D {
            c: c_oob_r,
            f: f_oob_r,
            ..affine
        },
        5,
        4,
    )
    .unwrap();
    assert!(matches!(
        parent.window_of(&oob_row),
        Err(TmsError::InvalidGeoBox(_))
    ));

    // GeoBox::window rejects out-of-bounds window
    assert!(matches!(
        parent.window(PixelWindow::new(3..11, 2..6).unwrap()),
        Err(TmsError::InvalidGeoBox(_))
    ));
}

#[test]
fn from_bounds_and_from_bbox_edge_cases_and_invalid_bounds() {
    let b = Bounds::new(10.0, 20.0, 30.0, 40.0);
    let gb = GeoBox::from_bounds(b, CrsModel::WGS84, Size::new(20, 40)).unwrap();
    assert_eq!(gb.size(), Size::new(20, 40));
    assert_eq!(gb.bounds(), [10.0, 20.0, 30.0, 40.0]);
    assert_eq!(gb.epsg(), Some(4326));

    // Empty / degenerate / inverted Y / non-finite bounds rejected
    for bad_bbox in [
        [10.0, 20.0, 10.0, 40.0],
        [10.0, 20.0, 30.0, 20.0],
        [10.0, 40.0, 30.0, 20.0],
        [f64::NAN, 0.0, 10.0, 10.0],
        [0.0, 0.0, f64::INFINITY, 10.0],
    ] {
        assert!(
            matches!(
                GeoBox::from_bbox(bad_bbox, CrsModel::WGS84, 10, 10),
                Err(TmsError::InvalidGeoBox(_))
            ),
            "expected InvalidGeoBox for {bad_bbox:?}"
        );
    }
    assert!(matches!(
        GeoBox::from_bbox([0.0, 0.0, 10.0, 10.0], CrsModel::WGS84, 0, 10),
        Err(TmsError::InvalidGeoBox(_))
    ));
    assert!(matches!(
        GeoBox::from_bbox([0.0, 0.0, 10.0, 10.0], CrsModel::WGS84, 10, 0),
        Err(TmsError::InvalidGeoBox(_))
    ));

    // Geographic antimeridian bbox unwraps max_x += 360.0
    let am = GeoBox::from_bbox([170.0, -5.0, -170.0, 5.0], CrsModel::WGS84, 20, 10).unwrap();
    assert_bounds_close(am.bounds(), [170.0, -5.0, 190.0, 5.0], 1e-12);

    // Unknown EPSG rejected by from_bbox_epsg
    assert!(matches!(
        GeoBox::from_bbox_epsg([0.0, 0.0, 10.0, 10.0], 65534, 10, 10),
        Err(TmsError::Proj(
            cogzilla_proj::CrsError::UnsupportedEpsg { .. }
                | cogzilla_proj::CrsError::Unsupported { .. }
        ))
    ));

    // centered_utm invalid arguments
    assert!(matches!(
        GeoBox::centered_utm(0.0, 0.0, 0, 10, 10.0),
        Err(TmsError::InvalidGeoBox(_))
    ));
    assert!(matches!(
        GeoBox::centered_utm(0.0, 0.0, 10, 10, 0.0),
        Err(TmsError::InvalidGeoBox(_))
    ));
    assert!(matches!(
        GeoBox::centered_utm(0.0, 0.0, 10, 10, f64::NAN),
        Err(TmsError::InvalidGeoBox(_))
    ));
    assert!(matches!(
        GeoBox::centered_utm(0.0, 95.0, 10, 10, 10.0),
        Err(TmsError::InvalidCoord { .. })
    ));
}

#[test]
fn pad_crop_snap_and_epsg_validation_edge_cases() {
    let gb =
        GeoBox::from_bbox([103.2, 201.7, 248.9, 349.1], CrsModel::WEB_MERCATOR, 16, 16).unwrap();
    assert_eq!(gb.pad_pixels(0).unwrap(), gb);
    assert_eq!(gb.crop_halo(0).unwrap(), gb);
    assert!(matches!(
        gb.pad_pixels(u32::MAX),
        Err(TmsError::InvalidGeoBox(_))
    ));
    assert!(matches!(
        gb.crop_halo(u32::MAX),
        Err(TmsError::InvalidGeoBox(_))
    ));

    // Unsnapped from_bbox_resolution preserves exact [min_x, max_y] origin
    let unsnapped = GeoBox::from_bbox_resolution(
        [103.2, 201.7, 248.9, 349.1],
        CrsModel::WEB_MERCATOR,
        10.0,
        10.0,
        false,
    )
    .unwrap();
    assert_eq!(unsnapped.affine.c, 103.2);
    assert_eq!(unsnapped.affine.f, 349.1);
    assert_eq!((unsnapped.width, unsnapped.height), (15, 15));

    // validated_epsg returns inferred EPSG when None, and detects mutated conflicting EPSG
    let mut tagged = gb.clone();
    tagged.epsg = None;
    assert_eq!(tagged.validated_epsg().unwrap(), Some(3857));
    tagged.epsg = Some(4326);
    assert!(matches!(
        tagged.validated_epsg(),
        Err(TmsError::CrsMismatch {
            expected: Some(3857),
            actual: 4326,
        })
    ));
    // Unknown EPSG code conflicts with known CRS EPSG
    assert!(matches!(
        gb.clone().try_with_epsg(65534),
        Err(TmsError::CrsMismatch {
            expected: Some(3857),
            actual: 65534,
        })
    ));
    // Unregistered custom CRS allows attaching an unknown custom EPSG code
    let custom_crs = cogzilla_proj::CrsModel::new(cogzilla_proj::Projection::TransverseMercator(
        cogzilla_proj::TransverseMercator::new(
            cogzilla_proj::Ellipsoid::WGS84,
            12.345,
            1.234,
            0.9997,
            123_456.0,
            654_321.0,
        ),
    ));
    let custom_gb = GeoBox::from_bbox([0.0, 0.0, 100.0, 100.0], custom_crs, 10, 10)
        .unwrap()
        .try_with_epsg(65534)
        .unwrap();
    assert_eq!(custom_gb.validated_epsg().unwrap(), Some(65534));
}

#[test]
fn window_and_window_of_additional_error_paths() {
    let crs = CrsModel::from_epsg(32610).unwrap();
    let parent = GeoBox::from_bbox(
        [500_000.0, 4_000_000.0, 501_000.0, 4_001_000.0],
        crs,
        100,
        100,
    )
    .unwrap();

    // Row end out of bounds in window()
    assert!(matches!(
        parent.window(PixelWindow::new(0..10, 90..101).unwrap()),
        Err(TmsError::InvalidGeoBox(_))
    ));

    // Window preserves EPSG identity
    let sub = parent
        .window(PixelWindow::new(10..30, 20..50).unwrap())
        .unwrap();
    assert_eq!(sub.epsg(), Some(32610));
    assert_eq!(
        parent.window_of(&sub).unwrap(),
        PixelWindow::new(10..30, 20..50).unwrap()
    );

    // Mutated zero-width child rejected by window_of
    let mut zero_child = sub.clone();
    zero_child.width = 0;
    assert!(matches!(
        parent.window_of(&zero_child),
        Err(TmsError::InvalidGeoBox(_))
    ));

    // Mutated singular parent rejected by window_of
    let mut singular_parent = parent.clone();
    singular_parent.affine.a = 0.0;
    singular_parent.affine.b = 0.0;
    assert!(matches!(
        singular_parent.window_of(&sub),
        Err(TmsError::InvalidGeoBox(_))
    ));
}
