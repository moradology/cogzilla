use super::*;

#[test]
fn all_13_tms_are_registered_and_have_valid_crs() {
    assert_eq!(ALL_TMS.len(), 13);
    for tms in ALL_TMS {
        assert!(lookup_tms(tms.id).is_some(), "missing {}", tms.id);
        assert!(
            tms.crs_model().is_ok(),
            "failed to build CrsModel for {} (EPSG:{})",
            tms.id,
            tms.epsg
        );
        let json = get_tms_def_json(tms.id).unwrap();
        assert_eq!(json["id"], tms.id);
    }
    assert!(matches!(
        get_tms_def_json("NoSuchTms"),
        Err(TmsError::UnknownTileMatrixSet(ref id)) if id == "NoSuchTms"
    ));
}

#[test]
fn tile_limits_handle_antimeridian_bounds() {
    let tms = lookup_tms("WorldCRS84Quad").unwrap();
    let m1 = tms.matrix(1).unwrap();
    // RFC 7946 w > e crossing antimeridian
    let (c0, c1, _, _) = m1.tile_limits_for_wgs84_bounds([170.0, -10.0, -170.0, 10.0]);
    assert_eq!((c0, c1), (0, m1.matrix_width - 1));
    // Unwrapped e > 180 crossing antimeridian
    let (c0b, c1b, _, _) = m1.tile_limits_for_wgs84_bounds([170.0, -20.0, 190.0, 0.0]);
    assert_eq!((c0b, c1b), (0, m1.matrix_width - 1));
}

#[test]
fn tile_bounds_rejects_zero_tile_size_and_non_finite_buffer() {
    let tms = lookup_tms_or_err("WebMercatorQuad").unwrap();
    assert_eq!(tms.tile_bounds(4, 3, 5, 64.0, 0), None);
    assert_eq!(tms.tile_bounds(4, 3, 5, 0.0, 0), None);
    assert_eq!(tms.tile_bounds(4, 3, 5, f32::NAN, 256), None);
    assert_eq!(tms.tile_bounds(4, 3, 5, f32::INFINITY, 256), None);
    assert!(tms.tile_bounds(4, 3, 5, 64.0, 256).is_some());
}

#[test]
fn lookup_tms_or_err_returns_typed_error_for_unknown_id() {
    let wm = lookup_tms_or_err("WebMercatorQuad").unwrap();
    assert_eq!(wm.epsg, 3857);
    assert!(matches!(
        lookup_tms_or_err("DoesNotExist"),
        Err(TmsError::UnknownTileMatrixSet(ref id)) if id == "DoesNotExist"
    ));
}

#[test]
fn matrix_lookup_matches_string_scan_across_all_tms_and_out_of_range_zooms() {
    for tms in ALL_TMS {
        for z in 0u8..=30 {
            let expected = tms.matrices.iter().find(|m| m.id == z.to_string());
            let got = tms.matrix(z);
            assert_eq!(
                got.map(|m| m.id),
                expected.map(|m| m.id),
                "TMS {} zoom {z} mismatch",
                tms.id
            );
            assert_eq!(
                tms.matrix_by_id(&z.to_string()).map(|m| m.id),
                expected.map(|m| m.id),
                "TMS {} matrix_by_id({z}) mismatch",
                tms.id
            );
        }
        for z in [31u8, 32, 33, 64, 255] {
            assert!(
                tms.matrix(z).is_none(),
                "TMS {} expected None for out-of-range zoom {z}",
                tms.id
            );
        }
    }
    // Negative IDs in CDB1GlobalGrid still resolve via matrix_by_id.
    let cdb = lookup_tms("CDB1GlobalGrid").unwrap();
    assert_eq!(cdb.matrix_by_id("-10").map(|m| m.id), Some("-10"));
    assert_eq!(cdb.matrix_by_id("01").map(|m| m.id), None);
    // UTM31WGS84Quad starts at zoom 1 (no zoom 0).
    let utm31 = lookup_tms("UTM31WGS84Quad").unwrap();
    assert!(utm31.matrix(0).is_none());
    assert_eq!(utm31.matrix(1).map(|m| m.id), Some("1"));

    // Custom TMS with zoom > 32 and non-numeric ID exercises fallback paths.
    const CUSTOM_MATRICES: &[TileMatrixDef] = &[
        TileMatrixDef {
            id: "custom-a",
            scale_denominator: 1.0,
            cell_size: 1.0,
            origin_x: 0.0,
            origin_y: 100.0,
            tile_width: 256,
            tile_height: 256,
            matrix_width: 1,
            matrix_height: 1,
            variable_matrix_widths: &[],
        },
        TileMatrixDef {
            id: "35",
            scale_denominator: 0.5,
            cell_size: 0.5,
            origin_x: 0.0,
            origin_y: 100.0,
            tile_width: 256,
            tile_height: 256,
            matrix_width: 2,
            matrix_height: 2,
            variable_matrix_widths: &[],
        },
    ];
    const CUSTOM_TMS: TmsDef = TmsDef::new(
        "Custom",
        "Custom",
        "http://www.opengis.net/def/crs/EPSG/0/3857",
        3857,
        ["X", "Y"],
        false,
        CUSTOM_MATRICES,
    );
    assert_eq!(CUSTOM_TMS.matrix(35).map(|m| m.id), Some("35"));
    assert!(CUSTOM_TMS.matrix(34).is_none());
    assert_eq!(
        CUSTOM_TMS.matrix_by_id("custom-a").map(|m| m.id),
        Some("custom-a")
    );
}

#[test]
fn tile_origin_span_computes_unbuffered_bounds_and_rejects_oob() {
    let wm = lookup_tms("WebMercatorQuad").unwrap();
    let m4 = wm.matrix(4).unwrap();
    let (ox, oy, sx, sy) = tile_origin_span(m4, 3, 5).unwrap();
    let [min_x, min_y, max_x, max_y] = wm.tile_bounds_for_matrix(&m4, 3, 5, 0.0, 256).unwrap();
    assert!((ox - min_x).abs() < 1e-9);
    assert!((oy - max_y).abs() < 1e-9);
    assert!(((ox + sx) - max_x).abs() < 1e-9);
    assert!(((oy - sy) - min_y).abs() < 1e-9);

    // Out-of-bounds coordinates rejected
    assert_eq!(tile_origin_span(m4, 16, 0), None);
    assert_eq!(tile_origin_span(m4, 0, 16), None);
}

#[test]
fn tms_by_id_resolves_known_and_rejects_unknown() {
    let wm = TmsDef::by_id("WebMercatorQuad").unwrap();
    assert_eq!(wm.id, "WebMercatorQuad");
    assert_eq!(wm.epsg, 3857);
    let crs84 = TmsDef::by_id("WorldCRS84Quad").unwrap();
    assert_eq!(crs84.epsg, 4326);
    assert!(matches!(
        TmsDef::by_id("UnknownGrid"),
        Err(TmsError::UnknownTileMatrixSet(ref id)) if id == "UnknownGrid"
    ));
}

#[test]
fn tile_at_maps_wgs84_and_rejects_out_of_domain_and_non_finite() {
    let wm = TmsDef::by_id("WebMercatorQuad").unwrap();
    // z=0 single tile
    assert_eq!(wm.tile_at(0.0, 0.0, 0), Some((0, 0)));
    assert_eq!(wm.tile_at(-180.0, 85.0, 0), Some((0, 0)));
    assert_eq!(wm.tile_at(180.0, -85.0, 0), Some((0, 0)));
    // z=1 quadrants
    assert_eq!(wm.tile_at(-90.0, 45.0, 1), Some((0, 0)));
    assert_eq!(wm.tile_at(90.0, 45.0, 1), Some((1, 0)));
    assert_eq!(wm.tile_at(-90.0, -45.0, 1), Some((0, 1)));
    assert_eq!(wm.tile_at(90.0, -45.0, 1), Some((1, 1)));
    // San Francisco at z=4
    assert_eq!(wm.tile_at(-122.4194, 37.7749, 4), Some((2, 6)));
    // Beyond Web Mercator latitude limit
    assert_eq!(wm.tile_at(0.0, 89.0, 2), None);
    assert_eq!(wm.tile_at(0.0, -89.0, 2), None);
    // Invalid WGS84 coords, non-finite, unknown zoom
    assert_eq!(wm.tile_at(181.0, 0.0, 2), None);
    assert_eq!(wm.tile_at(0.0, 91.0, 2), None);
    assert_eq!(wm.tile_at(f64::NAN, 0.0, 2), None);
    assert_eq!(wm.tile_at(0.0, f64::INFINITY, 2), None);
    assert_eq!(wm.tile_at(0.0, 0.0, 30), None);

    // WorldCRS84Quad (2x1 at z=0)
    let crs84 = TmsDef::by_id("WorldCRS84Quad").unwrap();
    assert_eq!(crs84.tile_at(-90.0, 0.0, 0), Some((0, 0)));
    assert_eq!(crs84.tile_at(90.0, 0.0, 0), Some((1, 0)));
    assert_eq!(crs84.tile_at(180.0, -90.0, 0), Some((1, 0)));

    // Regional TMS: UTM31WGS84Quad has no z=0 and rejects points far outside zone 31
    let utm31 = TmsDef::by_id("UTM31WGS84Quad").unwrap();
    assert_eq!(utm31.tile_at(3.0, 45.0, 0), None);
    assert!(utm31.tile_at(3.0, 45.0, 1).is_some());
    assert_eq!(utm31.tile_at(-120.0, 0.0, 1), None);
}

#[test]
fn tiles_covering_wgs84_handles_normal_antimeridian_and_edge_cases() {
    let wm = TmsDef::by_id("WebMercatorQuad").unwrap();

    // Normal bbox around null island at z=2 (4x4): touches (1,1), (2,1), (1,2), (2,2)
    let iter = wm
        .tiles_covering_wgs84([-10.0, -10.0, 10.0, 10.0], 2)
        .unwrap();
    assert_eq!(iter.size_hint(), (4, Some(4)));
    let tiles: Vec<(u32, u32)> = iter.collect();
    assert_eq!(tiles, vec![(1, 1), (2, 1), (1, 2), (2, 2)]);

    // Antimeridian crossing (RFC 7946 w > e) at z=4 (16x16):
    // Should ONLY yield columns 0 and 15 across rows 7..=8 (4 tiles, not 32!)
    let am_iter = wm
        .tiles_covering_wgs84([170.0, -10.0, -170.0, 10.0], 4)
        .unwrap();
    assert_eq!(am_iter.size_hint(), (4, Some(4)));
    let am_tiles: Vec<(u32, u32)> = am_iter.collect();
    assert_eq!(am_tiles, vec![(0, 7), (15, 7), (0, 8), (15, 8)]);

    // Unwrapped antimeridian crossing [170, -10, 190, 10] produces identical tiles
    let am_unwrapped: Vec<(u32, u32)> = wm
        .tiles_covering_wgs84([170.0, -10.0, 190.0, 10.0], 4)
        .unwrap()
        .collect();
    assert_eq!(am_unwrapped, am_tiles);

    // Antimeridian crossing at z=0 and z=1 merges touching/overlapping spans without duplicates
    let z0_tiles: Vec<(u32, u32)> = wm
        .tiles_covering_wgs84([170.0, -10.0, -170.0, 10.0], 0)
        .unwrap()
        .collect();
    assert_eq!(z0_tiles, vec![(0, 0)]);

    let z1_tiles: Vec<(u32, u32)> = wm
        .tiles_covering_wgs84([170.0, -10.0, -170.0, 10.0], 1)
        .unwrap()
        .collect();
    assert_eq!(z1_tiles, vec![(0, 0), (1, 0), (0, 1), (1, 1)]);

    // Entirely above Web Mercator max latitude yields empty iterator
    let polar_empty: Vec<(u32, u32)> = wm
        .tiles_covering_wgs84([-10.0, 86.0, 10.0, 89.0], 2)
        .unwrap()
        .collect();
    assert!(polar_empty.is_empty());

    // Unknown zoom, inverted latitude, or NaN returns None
    assert!(
        wm.tiles_covering_wgs84([-10.0, -10.0, 10.0, 10.0], 30)
            .is_none()
    );
    assert!(
        wm.tiles_covering_wgs84([-10.0, 20.0, 10.0, 10.0], 2)
            .is_none()
    );
    assert!(
        wm.tiles_covering_wgs84([f64::NAN, -10.0, 10.0, 10.0], 2)
            .is_none()
    );
}

#[test]
fn lookup_tms_exact_case_and_unknown_errors() {
    for tms in ALL_TMS {
        assert_eq!(lookup_tms(tms.id).unwrap().id, tms.id);
        assert_eq!(lookup_tms_or_err(tms.id).unwrap().id, tms.id);
        assert_eq!(TmsDef::by_id(tms.id).unwrap().id, tms.id);
    }

    // Canonical OGC TMS identifiers are case-sensitive exact matches
    for bad in [
        "webmercatorquad",
        "WEBMERCATORQUAD",
        "worldcrs84quad",
        " WebMercatorQuad ",
        "",
        "UnknownTMS",
    ] {
        assert!(lookup_tms(bad).is_none(), "expected None for {bad:?}");
        assert!(
            matches!(
                lookup_tms_or_err(bad),
                Err(TmsError::UnknownTileMatrixSet(ref id)) if id == bad
            ),
            "expected UnknownTileMatrixSet for {bad:?}"
        );
        assert!(matches!(
            TmsDef::by_id(bad),
            Err(TmsError::UnknownTileMatrixSet(ref id)) if id == bad
        ));
    }
}

#[test]
fn all_tms_matrix_bounds_out_of_range_coords_and_ogc_json() {
    for tms in ALL_TMS {
        let json = tms.to_ogc_json();
        assert_eq!(json["id"], tms.id);
        assert_eq!(json["title"], tms.title);
        assert_eq!(json["crs"], tms.crs_uri);
        assert_eq!(json["orderedAxes"][0], tms.ordered_axes[0]);
        assert_eq!(json["orderedAxes"][1], tms.ordered_axes[1]);
        let matrices = json["tileMatrices"].as_array().unwrap();
        assert_eq!(matrices.len(), tms.matrices.len());

        // Verify pointOfOrigin honors invert_axis and cornerOfOrigin is topLeft
        let first = &tms.matrices[0];
        assert_eq!(matrices[0]["cornerOfOrigin"], "topLeft");
        let expected_origin = if tms.invert_axis {
            serde_json::json!([first.origin_y, first.origin_x])
        } else {
            serde_json::json!([first.origin_x, first.origin_y])
        };
        assert_eq!(matrices[0]["pointOfOrigin"], expected_origin);

        // Check first integer zoom level matrix bounds & out-of-range InvalidTileCoord
        let first_z = tms
            .matrices
            .iter()
            .find_map(|m| m.id.parse::<u8>().ok())
            .expect("every TMS has at least one integer zoom");
        let m = tms.matrix(first_z).unwrap();
        let max_x = (m.matrix_width - 1) as u32;
        let max_y = (m.matrix_height - 1) as u32;
        assert!(tms.tile_bounds(first_z, 0, 0, 0.0, 256).is_some());
        assert!(tms.tile_bounds(first_z, max_x, max_y, 0.0, 256).is_some());
        assert!(tms.geobox(TileCoord::new(first_z, 0, 0)).is_ok());

        // Out-of-range column, row, and zoom produce None / InvalidTileCoord
        assert_eq!(tms.tile_bounds(first_z, max_x + 1, 0, 0.0, 256), None);
        assert_eq!(tms.tile_bounds(first_z, 0, max_y + 1, 0.0, 256), None);
        assert_eq!(tms.tile_bounds(255, 0, 0, 0.0, 256), None);
        assert!(matches!(
            tms.geobox(TileCoord::new(first_z, max_x + 1, 0)),
            Err(TmsError::InvalidTileCoord { z, x, y, .. }) if z == first_z && x == max_x + 1 && y == 0
        ));
        assert!(matches!(
            tms.geobox(TileCoord::new(255, 0, 0)),
            Err(TmsError::InvalidTileCoord { z: 255, .. })
        ));
    }

    // Verify wellKnownScaleSet mapping across all 13 built-in OGC grids
    const GOOGLE_MAPS: &str = "http://www.opengis.net/def/wkss/OGC/1.0/GoogleMapsCompatible";
    const GOOGLE_CRS84: &str = "http://www.opengis.net/def/wkss/OGC/1.0/GoogleCRS84Quad";
    const WORLD_MERCATOR: &str = "http://www.opengis.net/def/wkss/OGC/1.0/WorldMercatorWGS84";
    let expected_wkss = [
        ("CDB1GlobalGrid", None),
        ("CanadianNAD83_LCC", None),
        ("EuropeanETRS89_LAEAQuad", None),
        ("GNOSISGlobalGrid", Some(GOOGLE_CRS84)),
        ("LINZAntarticaMapTilegrid", None),
        ("NZTM2000Quad", None),
        ("UPSAntarcticWGS84Quad", None),
        ("UPSArcticWGS84Quad", None),
        ("UTM31WGS84Quad", None),
        ("WGS1984Quad", Some(GOOGLE_CRS84)),
        ("WebMercatorQuad", Some(GOOGLE_MAPS)),
        ("WorldCRS84Quad", Some(GOOGLE_CRS84)),
        ("WorldMercatorWGS84Quad", Some(WORLD_MERCATOR)),
    ];
    assert_eq!(expected_wkss.len(), ALL_TMS.len());
    for (id, expected) in expected_wkss {
        let tms = lookup_tms(id).unwrap();
        assert_eq!(
            tms.well_known_scale_set, expected,
            "{id}: metadata mismatch"
        );
        let json = tms.to_ogc_json();
        let got = json.get("wellKnownScaleSet").and_then(|v| v.as_str());
        assert_eq!(
            got, expected,
            "{id}: to_ogc_json wellKnownScaleSet mismatch"
        );
    }
}

#[test]
fn tile_bounds_buffer_tile_at_lonlat_and_zoom_range_for_cog() {
    let wm = TmsDef::by_id("WebMercatorQuad").unwrap();
    let unbuf = wm.tile_bounds(2, 1, 1, 0.0, 256).unwrap();
    let buf = wm.tile_bounds(2, 1, 1, 64.0, 256).unwrap();
    let span_x = unbuf[2] - unbuf[0];
    let span_y = unbuf[3] - unbuf[1];
    // 64 / 256 = 0.25 tile span expansion on all 4 sides
    assert!((unbuf[0] - buf[0] - 0.25 * span_x).abs() < 1e-6);
    assert!((buf[2] - unbuf[2] - 0.25 * span_x).abs() < 1e-6);
    assert!((unbuf[1] - buf[1] - 0.25 * span_y).abs() < 1e-6);
    assert!((buf[3] - unbuf[3] - 0.25 * span_y).abs() < 1e-6);

    assert_eq!(
        wm.tile_at_lonlat(-122.4194, 37.7749, 4),
        Some(TileCoord::new(4, 2, 6))
    );
    assert_eq!(wm.tile_at_lonlat(0.0, 89.0, 4), None);

    // zoom_range_for_cog across WebMercatorQuad, WorldCRS84Quad, and EuropeanETRS89_LAEAQuad
    let affine = Affine2D {
        a: 100.0,
        b: 0.0,
        c: 4_000_000.0,
        d: 0.0,
        e: -100.0,
        f: 3_000_000.0,
    };
    let laea_crs = CrsModel::from_epsg(3035).unwrap();
    // 1024x1024 @ 100 m/px in EPSG:3035 (~102.4 km square):
    // Verify a non-degenerate zoom range (`0 < min_z < max_z`) plus monotonicity across grids.
    let wm_range = wm.zoom_range_for_cog(&laea_crs, &affine, 1024, 1024);
    assert!(
        wm_range.0 > 0 && wm_range.0 < wm_range.1,
        "wm_range={wm_range:?}"
    );
    for tms_id in [
        "WebMercatorQuad",
        "WorldCRS84Quad",
        "EuropeanETRS89_LAEAQuad",
    ] {
        let tms = TmsDef::by_id(tms_id).unwrap();
        let (min_z, max_z) = tms.zoom_range_for_cog(&laea_crs, &affine, 1024, 1024);
        assert!(min_z <= max_z, "{tms_id}: min_z={min_z} > max_z={max_z}");
    }
    // Halving pixel size (doubling resolution) must raise max_z by 1 on WebMercatorQuad.
    let affine_2x = Affine2D {
        a: 50.0,
        e: -50.0,
        ..affine
    };
    let wm_range_2x = wm.zoom_range_for_cog(&laea_crs, &affine_2x, 2048, 2048);
    assert_eq!(wm_range_2x.1, wm_range.1 + 1);
}

#[test]
fn high_zoom_projected_bbox_does_not_blow_up_to_full_grid() {
    let tms = TmsDef::by_id("NZTM2000Quad").unwrap();
    let crs = tms.crs_model().unwrap();
    let m = tms.matrices.last().unwrap();
    let [Some((min_x, max_x, min_y, max_y)), None] =
        tms.coverage(m, &crs, [170.0, -45.0, 178.0, -35.0], false)
    else {
        panic!("expected single finite tile coverage range");
    };
    assert!(min_x > 0 || max_x + 1 < m.matrix_width);
    assert!(min_y > 0 || max_y + 1 < m.matrix_height);
}

#[test]
fn global_grids_index_prime_meridian_and_equator_consistently_across_all_zooms() {
    for id in [
        "WorldCRS84Quad",
        "WGS1984Quad",
        "GNOSISGlobalGrid",
        "CDB1GlobalGrid",
        "WebMercatorQuad",
        "WorldMercatorWGS84Quad",
    ] {
        let tms = TmsDef::by_id(id).unwrap();
        for m in tms.matrices {
            let Ok(z) = m.id.parse::<u8>() else {
                continue;
            };
            let expected_x = if m.matrix_width.is_multiple_of(2) {
                (m.matrix_width / 2) as u32
            } else {
                0
            };
            let expected_y = if m.matrix_height.is_multiple_of(2) {
                (m.matrix_height / 2) as u32
            } else {
                0
            };
            let (x, y) = tms
                .tile_at(0.0, 0.0, z)
                .unwrap_or_else(|| panic!("{id} z={z}: tile_at(0, 0) returned None"));
            assert_eq!(
                (x, y),
                (expected_x, expected_y),
                "{id} z={z}: prime meridian / equator mis-indexed"
            );
            let [min_x, min_y, max_x, max_y] = tms.tile_bounds(z, x, y, 0.0, 256).unwrap();
            assert!(
                min_x <= 0.0 && 0.0 <= max_x && min_y <= 0.0 && 0.0 <= max_y,
                "{id} z={z}: tile ({x}, {y}) bounds [{min_x}, {min_y}, {max_x}, {max_y}] do not contain (0, 0)"
            );
        }
    }
}

#[test]
fn half_open_coverage_distinguishes_exact_boundary_from_small_positive_overlap() {
    let tms = TmsDef::by_id("WorldCRS84Quad").unwrap();
    // Exact boundary at lon=0.0 has zero positive overlap with the east tile (1, 0).
    let exact: Vec<_> = tms
        .tiles_covering_wgs84([-1.0, -1.0, 0.0, 1.0], 0)
        .unwrap()
        .collect();
    assert_eq!(exact, vec![(0, 0)]);

    // Like morecantile's LL_EPSILON, an overlap under 1e-11 degrees is still a boundary touch.
    let touch: Vec<_> = tms
        .tiles_covering_wgs84([-1.0, -1.0, 1e-12, 1.0], 0)
        .unwrap()
        .collect();
    assert_eq!(touch, vec![(0, 0)]);

    // A larger positive crossing beyond lon=0.0 includes the east tile (1, 0).
    for eps in [1e-10, 1e-8] {
        let crossing: Vec<_> = tms
            .tiles_covering_wgs84([-1.0, -1.0, eps, 1.0], 0)
            .unwrap()
            .collect();
        assert_eq!(
            crossing,
            vec![(0, 0), (1, 0)],
            "eps={eps}: expected both z=0 columns"
        );
    }
}

#[test]
fn tile_origin_span_matches_bounds_at_every_builtin_level() {
    fn check(tms: &TmsDef, m: &TileMatrixDef, x: u32, y: u32) {
        let resolved = tms.matrix_by_id(m.id).unwrap();
        let (left, top, width, height) = tile_origin_span(resolved, x, y).unwrap();
        assert_eq!(
            resolved.tile_bounds(x, y),
            Some([left, top - height, left + width, top])
        );
        let bounds = match m.id.parse::<u8>() {
            Ok(z) => tms.tile_bounds(z, x, y, 0.0, m.tile_width),
            // CDB1 also defines negative matrix IDs.
            Err(_) => tms.tile_bounds_for_matrix(m, x, y, 0.0, m.tile_width),
        };
        assert_eq!(
            bounds,
            Some([left, top - height, left + width, top]),
            "{} z{} ({x}, {y})",
            tms.id,
            m.id
        );
    }

    for (id, z, x, y) in [
        ("CDB1GlobalGrid", 21, 100_000_000, 100_000_000),
        ("GNOSISGlobalGrid", 22, 1_070_529, 6_204_171),
    ] {
        let tms = lookup_tms(id).unwrap();
        check(tms, &tms.matrix(z).unwrap(), x, y);
    }

    for tms in ALL_TMS {
        for m in tms.matrices {
            let w = u32::try_from(m.matrix_width).unwrap();
            let h = u32::try_from(m.matrix_height).unwrap();
            for (x, y) in [(0, 0), (w / 2, h / 2), (w - 1, h - 1)] {
                check(tms, m, x, y);
            }
        }
    }
}

#[test]
fn ups_rejects_disjoint_latitude_bands() {
    for (id, south, north) in [
        ("UPSArcticWGS84Quad", -50.0, -45.0),
        ("UPSAntarcticWGS84Quad", 45.0, 50.0),
    ] {
        let tms = TmsDef::by_id(id).unwrap();
        assert_eq!(
            tms.tiles_covering_wgs84([-180.0, south, 180.0, north], 8)
                .unwrap()
                .count(),
            0,
            "{id}"
        );
    }
}

#[test]
fn gnosis_zoom_preserves_unwrapped_affine_resolution() {
    let tms = TmsDef::by_id("GNOSISGlobalGrid").unwrap();
    let affine = Affine2D {
        a: 2.0 / 1440.0,
        b: 0.0,
        c: 179.0,
        d: 0.0,
        e: -2.0 / 1440.0,
        f: 1.0,
    };
    assert_eq!(
        tms.zoom_range_for_cog(&CrsModel::WGS84, &affine, 1440, 1440),
        (5, 8)
    );
}

#[test]
fn geographic_coverage_uses_native_longitude_interval() {
    let tms = TmsDef::new(
        "Custom",
        "Custom",
        "http://www.opengis.net/def/crs/EPSG/0/4326",
        4326,
        ["Lon", "Lat"],
        false,
        &[TileMatrixDef {
            id: "0",
            scale_denominator: 1.0,
            cell_size: 1.0,
            origin_x: 0.0,
            origin_y: 90.0,
            tile_width: 10,
            tile_height: 10,
            matrix_width: 36,
            matrix_height: 18,
            variable_matrix_widths: &[],
        }],
    );
    assert_eq!(tms.tile_at(-5.0, 5.0, 0), Some((35, 8)));
    let tiles = |w, e| {
        tms.tiles_covering_wgs84([w, 1.0, e, 9.0], 0)
            .unwrap()
            .collect::<Vec<_>>()
    };
    assert_eq!(tiles(-9.0, -1.0), [(35, 8)]);
    assert_eq!(tiles(-9.0, 9.0), [(0, 8), (35, 8)]);
    assert_eq!(tiles(171.0, -171.0), [(17, 8), (18, 8)]);
    assert_eq!(tiles(-180.0, 180.0).len(), 36);
}

#[test]
fn regional_zoom_range_matches_rio_tiler() {
    // `(tms, epsg, pixel size, ulx, uly, width, height, (minzoom, maxzoom))`, the zooms from
    // `rio_tiler.io.Reader` 9.6.1 with morecantile 7.1.0 on rasters of these grids.
    #[rustfmt::skip]
    let cases = [
        ("NZTM2000Quad", 2193, 10.0, 1700000.0, 5500000.0, 256, 256, (12, 12)),
        ("NZTM2000Quad", 2193, 10.0, 1700000.0, 5500000.0, 1024, 1024, (10, 12)),
        ("NZTM2000Quad", 2193, 10.0, 1700000.0, 5500000.0, 5000, 700, (10, 12)),
        ("NZTM2000Quad", 2193, 10.0, 1700000.0, 5500000.0, 4097, 3000, (8, 12)),
        ("NZTM2000Quad", 32759, 30.0, 400000.0, 5300000.0, 256, 256, (9, 10)),
        ("NZTM2000Quad", 32759, 30.0, 400000.0, 5300000.0, 1024, 1024, (7, 10)),
        ("NZTM2000Quad", 32759, 30.0, 400000.0, 5300000.0, 5000, 700, (8, 10)),
        ("NZTM2000Quad", 32759, 30.0, 400000.0, 5300000.0, 4097, 3000, (6, 10)),
        ("NZTM2000Quad", 4326, 0.001, 172.0, -40.0, 256, 256, (9, 9)),
        ("NZTM2000Quad", 4326, 0.001, 172.0, -40.0, 1024, 1024, (7, 9)),
        ("NZTM2000Quad", 4326, 0.001, 172.0, -40.0, 5000, 700, (7, 9)),
        ("NZTM2000Quad", 4326, 0.001, 172.0, -40.0, 4097, 3000, (5, 9)),
        ("EuropeanETRS89_LAEAQuad", 3035, 100.0, 4000000.0, 3000000.0, 256, 256, (7, 7)),
        ("EuropeanETRS89_LAEAQuad", 3035, 100.0, 4000000.0, 3000000.0, 1024, 1024, (5, 7)),
        ("EuropeanETRS89_LAEAQuad", 3035, 100.0, 4000000.0, 3000000.0, 5000, 700, (5, 7)),
        ("EuropeanETRS89_LAEAQuad", 3035, 100.0, 4000000.0, 3000000.0, 4097, 3000, (3, 7)),
        ("EuropeanETRS89_LAEAQuad", 32633, 20.0, 400000.0, 5800000.0, 256, 256, (9, 10)),
        ("WorldMercatorWGS84Quad", 32633, 20.0, 400000.0, 5800000.0, 256, 256, (11, 12)),
        ("EuropeanETRS89_LAEAQuad", 32633, 20.0, 400000.0, 5800000.0, 1024, 1024, (7, 10)),
        ("WorldMercatorWGS84Quad", 32633, 20.0, 400000.0, 5800000.0, 1024, 1024, (9, 12)),
        ("EuropeanETRS89_LAEAQuad", 32633, 20.0, 400000.0, 5800000.0, 5000, 700, (7, 10)),
        ("WorldMercatorWGS84Quad", 32633, 20.0, 400000.0, 5800000.0, 5000, 700, (10, 12)),
        ("EuropeanETRS89_LAEAQuad", 32633, 20.0, 400000.0, 5800000.0, 4097, 3000, (6, 10)),
        ("WorldMercatorWGS84Quad", 32633, 20.0, 400000.0, 5800000.0, 4097, 3000, (8, 12)),
        ("CanadianNAD83_LCC", 3978, 50.0, 0.0, 500000.0, 256, 256, (13, 13)),
        ("CanadianNAD83_LCC", 3978, 50.0, 0.0, 500000.0, 1024, 1024, (10, 13)),
        ("CanadianNAD83_LCC", 3978, 50.0, 0.0, 500000.0, 5000, 700, (10, 13)),
        ("CanadianNAD83_LCC", 3978, 50.0, 0.0, 500000.0, 4097, 3000, (7, 13)),
        ("CanadianNAD83_LCC", 32618, 10.0, 440000.0, 5030000.0, 256, 256, (14, 16)),
        ("CanadianNAD83_LCC", 32618, 10.0, 440000.0, 5030000.0, 1024, 1024, (12, 16)),
        ("CanadianNAD83_LCC", 32618, 10.0, 440000.0, 5030000.0, 5000, 700, (10, 16)),
        ("CanadianNAD83_LCC", 32618, 10.0, 440000.0, 5030000.0, 4097, 3000, (9, 16)),
        ("UPSArcticWGS84Quad", 5041, 250.0, 1500000.0, 2500000.0, 256, 256, (9, 9)),
        ("UPSArcticWGS84Quad", 5041, 250.0, 1500000.0, 2500000.0, 1024, 1024, (7, 9)),
        ("UPSArcticWGS84Quad", 5041, 250.0, 1500000.0, 2500000.0, 5000, 700, (7, 9)),
        ("UPSArcticWGS84Quad", 5041, 250.0, 1500000.0, 2500000.0, 4097, 3000, (5, 9)),
        ("UPSArcticWGS84Quad", 4326, 0.01, 10.0, 85.0, 256, 256, (7, 7)),
        ("UPSArcticWGS84Quad", 4326, 0.01, 10.0, 85.0, 1024, 1024, (5, 7)),
        ("UPSArcticWGS84Quad", 4326, 0.01, 10.0, 85.0, 5000, 700, (4, 9)),
        ("UPSArcticWGS84Quad", 4326, 0.01, 10.0, 85.0, 4097, 3000, (2, 7)),
        ("UPSAntarcticWGS84Quad", 5042, 500.0, 1000000.0, 2500000.0, 256, 256, (8, 8)),
        ("UPSAntarcticWGS84Quad", 5042, 500.0, 1000000.0, 2500000.0, 1024, 1024, (6, 8)),
        ("UPSAntarcticWGS84Quad", 5042, 500.0, 1000000.0, 2500000.0, 5000, 700, (6, 8)),
        ("UPSAntarcticWGS84Quad", 5042, 500.0, 1000000.0, 2500000.0, 4097, 3000, (4, 8)),
        ("UPSAntarcticWGS84Quad", 3031, 500.0, 500000.0, 1500000.0, 256, 256, (8, 8)),
        ("UPSAntarcticWGS84Quad", 3031, 500.0, 500000.0, 1500000.0, 1024, 1024, (6, 8)),
        ("UPSAntarcticWGS84Quad", 3031, 500.0, 500000.0, 1500000.0, 5000, 700, (6, 8)),
        ("UPSAntarcticWGS84Quad", 3031, 500.0, 500000.0, 1500000.0, 4097, 3000, (4, 8)),
    ];
    for (id, epsg, res, x, y, width, height, want) in cases {
        let affine = Affine2D {
            a: res,
            b: 0.0,
            c: x,
            d: 0.0,
            e: -res,
            f: y,
        };
        let crs = CrsModel::from_epsg(epsg).unwrap();
        let tms = TmsDef::by_id(id).unwrap();
        assert_eq!(
            tms.zoom_range_for_cog(&crs, &affine, width, height),
            want,
            "{id} EPSG:{epsg} {width}x{height}"
        );
    }
}
