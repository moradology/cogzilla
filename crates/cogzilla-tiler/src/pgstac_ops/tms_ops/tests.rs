use super::*;

#[test]
fn parse_pixel_selection_with_quality_accepts_canonical_names_and_aliases() {
    assert_eq!(parse_pixel_selection_with_quality(None, None), Ok(None));
    assert_eq!(
        parse_pixel_selection_with_quality(Some("first"), None),
        Ok(None)
    );
    assert_eq!(
        parse_pixel_selection_with_quality(Some("  FIRST  "), None),
        Ok(None)
    );

    let cases = [
        ("highest", Selection::Highest),
        ("lowest", Selection::Lowest),
        ("mean", Selection::Mean),
        ("median", Selection::Median),
        ("stdev", Selection::Stdev),
        ("std", Selection::Stdev),
        ("count", Selection::Count),
        ("lastbandlow", Selection::LastBandLow),
        ("lastbandhigh", Selection::LastBandHigh),
        ("iqr", Selection::Iqr),
        ("medoid", Selection::Medoid),
        ("p1", Selection::Percentile(1)),
        ("p25", Selection::Percentile(25)),
        ("p50", Selection::Median),
        ("p99", Selection::Percentile(99)),
        ("percentile_1", Selection::Percentile(1)),
        ("percentile_25", Selection::Percentile(25)),
        ("percentile_50", Selection::Median),
        ("percentile_99", Selection::Percentile(99)),
        ("  MEAN  ", Selection::Mean),
        ("\tStd\n", Selection::Stdev),
        (" P75 ", Selection::Percentile(75)),
        (" Percentile_10 ", Selection::Percentile(10)),
        ("LASTBANDHIGH", Selection::LastBandHigh),
    ];
    for (raw, expected) in cases {
        assert_eq!(
            parse_pixel_selection_with_quality(Some(raw), None),
            Ok(Some(expected)),
            "input: {raw:?}"
        );
    }
}

#[test]
fn parse_pixel_selection_with_quality_enforces_quality_expr_pairing() {
    for (raw, expected) in [
        ("quality_high", Selection::QualityHigh),
        ("qualityhigh", Selection::QualityHigh),
        ("  QualityHigh  ", Selection::QualityHigh),
        ("quality_low", Selection::QualityLow),
        ("qualitylow", Selection::QualityLow),
        ("  QUALITY_LOW ", Selection::QualityLow),
    ] {
        assert_eq!(
            parse_pixel_selection_with_quality(Some(raw), Some("b1")),
            Ok(Some(expected)),
            "with quality_expr for {raw:?}"
        );
        assert_eq!(
            parse_pixel_selection_with_quality(Some(raw), None),
            Err(PixelSelectionParamError::IncompatibleQualityExpr(format!(
                "pixel_selection={} requires 'quality_expr'",
                expected.name()
            ))),
            "without quality_expr for {raw:?}"
        );
    }

    for (raw, got) in [
        (None, "first"),
        (Some("first"), "first"),
        (Some("MEAN"), "mean"),
    ] {
        assert_eq!(
            parse_pixel_selection_with_quality(raw, Some("b1")),
            Err(PixelSelectionParamError::IncompatibleQualityExpr(format!(
                "quality_expr requires pixel_selection=quality_high or quality_low (got {got})"
            ))),
            "quality_expr rejected for {raw:?}"
        );
    }
}

#[test]
fn parse_pixel_selection_with_quality_rejects_invalid_values() {
    for invalid in [
        "",
        "   ",
        "bogus",
        "p0",
        "p100",
        "p-5",
        "percentile_",
        "percentile_0",
        "percentile_100",
    ] {
        let expected_err = invalid.parse::<Selection>().unwrap_err().to_string();
        assert_eq!(
            parse_pixel_selection_with_quality(Some(invalid), None),
            Err(PixelSelectionParamError::InvalidSelection(expected_err)),
            "invalid input: {invalid:?}"
        );
    }
}

#[test]
fn zones_burn_onto_grids_a_turn_away() {
    use cogzilla_zonal::ZoneGeometry;

    let rect = |w: f64, s: f64, e: f64, n: f64| vec![[w, s], [e, s], [e, n], [w, n], [w, s]];
    let burn = |geom: &ZoneGeometry, west: f64, width: usize, mercator: bool| -> Vec<usize> {
        let (mask, _) = PolygonMask::from_zone_geometry(geom).unwrap();
        let mut bounds = [west, 0.0, west + width as f64, 1.0];
        if mercator {
            (bounds[0], bounds[1]) = lonlat_deg_to_mercator(bounds[0], bounds[1]);
            (bounds[2], bounds[3]) = lonlat_deg_to_mercator(bounds[2], bounds[3]);
        }
        let counts = burn_polygon_counts(&mask, bounds, (width, 1), mercator).unwrap();
        assert!(counts.iter().all(|&c| c <= 1));
        (0..width).filter(|&i| counts[i] > 0).collect()
    };
    let zone = |w: f64, e: f64| ZoneGeometry::Polygon(vec![rect(w, 0.2, e, 0.8)]);
    for mercator in [false, true] {
        for (w, e) in [(178.1, 181.9), (-181.9, -178.1)] {
            let geom = zone(w, e);
            assert_eq!(burn(&geom, -180.0, 360, mercator), [0, 1, 358, 359]);
            assert_eq!(burn(&geom, 0.0, 360, mercator), [178, 179, 180, 181]);
            assert_eq!(burn(&geom, 175.0, 10, mercator), [3, 4, 5, 6]);
            assert_eq!(burn(&geom, -185.0, 10, mercator), [3, 4, 5, 6]);
            assert!(burn(&geom, 0.0, 10, mercator).is_empty());
        }
        // Lines and points too.
        let line = ZoneGeometry::LineString(vec![[178.5, 0.5], [181.5, 0.5]]);
        assert_eq!(burn(&line, -180.0, 360, mercator), [0, 1, 358, 359]);
        let meridian = ZoneGeometry::LineString(vec![[181.5, 0.2], [181.5, 0.8]]);
        assert_eq!(burn(&meridian, -180.0, 360, mercator), [1]);
        let point = ZoneGeometry::Point([-0.5, 0.5]);
        assert_eq!(burn(&point, 0.0, 360, mercator), [359]);
    }
    // A zone that ends at 180° does not touch the cells on the other side.
    assert_eq!(burn(&zone(178.1, 180.0), -180.0, 360, false), [358, 359]);
}

#[test]
fn polar_cap_cut_away_from_the_antimeridian_burns_whole() {
    use cogzilla_zonal::ZoneGeometry;

    // 2,048 holes along ±180° exceed the engine's ring limit unless the cap is cut elsewhere.
    let crs = CrsModel::from_epsg(3413).unwrap();
    let (x, y) = crs.from_lonlat_deg_raw(180.0, 80.0);
    let (ux, uy) = (x / x.hypot(y), y / x.hypot(y));
    let (side, d) = (4e6, 400.0);
    let mut rings = vec![vec![
        [-side, -side],
        [side, -side],
        [side, side],
        [-side, side],
        [-side, -side],
    ]];
    rings.extend((0..2048).map(|i| {
        let r = 1e5 + 1e3 * f64::from(i);
        let (x, y) = (r * ux, r * uy);
        vec![[x - d, y], [x, y - d], [x + d, y], [x, y + d], [x - d, y]]
    }));
    let geom = ZoneGeometry::Polygon(rings);
    let (mask, _) = PolygonMask::from_zone_geometry_in_crs(&geom, Some(&crs)).unwrap();
    assert_eq!(mask.polygons()[0].len(), 2049);
    let lons = mask.polygons()[0][0].iter().map(|p| p[0]);
    assert!(lons.fold(0.0, |m: f64, lon| m.max(lon.abs())) > 180.0);

    for west in [-180.0, 0.0] {
        let bounds = [west, 60.0, west + 360.0, 90.0];
        let counts = burn_polygon_counts(&mask, bounds, (360, 30), false).unwrap();
        assert!(counts.iter().all(|&c| c == 1), "{west}");
    }
    // Cells inside a hole, on either side of the antimeridian.
    let r = 1e5 + 1e3 * 1000.0;
    let lat = crs.to_lonlat_deg_raw(r * ux, r * uy).1;
    for (west, east) in [(-180.0, -179.999), (179.999, 180.0), (180.0, 180.001)] {
        let bounds = [west, lat - 1e-4, east, lat + 1e-4];
        assert_eq!(
            burn_polygon_counts(&mask, bounds, (1, 1), false).unwrap(),
            [0]
        );
    }
}
