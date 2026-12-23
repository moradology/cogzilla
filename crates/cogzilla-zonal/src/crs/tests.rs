use cogzilla_proj::CrsModel;
use serde_json::json;

use super::*;
use crate::zone_types::ZoneGeometry;

fn web_mercator_xy(lon: f64, lat: f64) -> (f64, f64) {
    CrsModel::from_epsg(3857)
        .unwrap()
        .from_lonlat_deg_raw(lon, lat)
}

#[test]
fn extract_geojson_crs_legacy_forms() {
    assert!(
        extract_geojson_crs(&json!({"type": "Point"}))
            .unwrap()
            .is_none()
    );
    assert!(
        extract_geojson_crs(&json!({"type": "Point", "crs": null}))
            .unwrap()
            .is_none()
    );
    assert!(
        extract_geojson_crs(&json!({
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [500_000.0, 4_200_000.0],
                "crs": { "type": "name", "properties": { "name": "EPSG:32610" } }
            }
        }))
        .unwrap()
        .is_some()
    );
    assert!(
        extract_geojson_crs(&json!({"crs": { "type": "EPSG", "properties": { "code": 3857 } }}))
            .unwrap()
            .is_some()
    );
    assert!(
        extract_geojson_crs(&json!({"crs": { "type": "EPSG", "properties": { "code": "4326" } }}))
            .unwrap()
            .is_some()
    );
    assert!(
        extract_geojson_crs(&json!({
            "crs": { "type": "link", "properties": { "href": "http://example.test" } }
        }))
        .is_err()
    );
}

#[test]
fn from_geojson_in_crs_reprojects_web_mercator_to_wgs84() {
    let merc = cogzilla_proj::CrsModel::from_epsg(3857).unwrap();
    let (x0, y0) = web_mercator_xy(0.0, 0.0);
    let (x1, y1) = web_mercator_xy(10.0, 45.0);
    let poly = json!({
        "type": "Polygon",
        "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]
    });
    let (mask, bbox) = PolygonMask::from_geojson_in_crs(&poly, Some(&merc)).unwrap();
    assert!(mask.coord_crs_projected);
    assert!((mask.raw_bbox[0] - x0).abs() < 1e-6);
    assert!((mask.raw_bbox[1] - y0).abs() < 1e-6);
    assert!((mask.raw_bbox[2] - x1).abs() < 1e-6);
    assert!((mask.raw_bbox[3] - y1).abs() < 1e-6);
    assert!((bbox[0] - 0.0).abs() < 1e-9);
    assert!((bbox[1] - 0.0).abs() < 1e-9);
    assert!((bbox[2] - 10.0).abs() < 1e-9);
    assert!((bbox[3] - 45.0).abs() < 1e-9);
    assert!(mask.contains(5.0, 20.0));
    assert!(!mask.contains(12.0, 20.0));
}

#[test]
fn from_geojson_uses_embedded_crs_member() {
    let (x0, y0) = web_mercator_xy(0.0, 0.0);
    let (x1, y1) = web_mercator_xy(10.0, 45.0);
    let poly = json!({
        "type": "Polygon",
        "crs": { "type": "name", "properties": { "name": "EPSG:3857" } },
        "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]
    });
    let (mask, bbox) = PolygonMask::from_geojson_in_crs(&poly, None).unwrap();
    assert!(mask.coord_crs_projected);
    assert!((bbox[2] - 10.0).abs() < 1e-9);
    assert!((bbox[3] - 45.0).abs() < 1e-9);
}

#[test]
fn from_geojson_in_crs_explicit_crs_overrides_embedded_crs() {
    let poly = json!({
        "type": "Polygon",
        "crs": { "type": "name", "properties": { "name": "EPSG:3857" } },
        "coordinates": [[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]]]
    });
    let (mask, bbox) =
        PolygonMask::from_geojson_in_crs(&poly, Some(&cogzilla_proj::CrsModel::WGS84)).unwrap();
    assert!(!mask.coord_crs_projected);
    assert_eq!(bbox, [0.0, 0.0, 10.0, 10.0]);
}

#[test]
fn extract_geojson_crs_string_shorthand() {
    let crs = extract_geojson_crs(&json!({ "crs": "EPSG:3857" }))
        .unwrap()
        .expect("expected Some(CrsModel)");
    assert!(crs.is_web_mercator());
}

#[test]
fn extract_geojson_crs_feature_top_level_overrides_geometry_crs() {
    let crs = extract_geojson_crs(&json!({
        "type": "Feature",
        "crs": "EPSG:3857",
        "geometry": {
            "type": "Point",
            "coordinates": [0.0, 0.0],
            "crs": { "type": "EPSG", "properties": { "code": 4326 } }
        }
    }))
    .unwrap()
    .expect("expected Some(CrsModel)");
    assert!(crs.is_web_mercator());
}

#[test]
fn extract_geojson_crs_epsg_prefixed_string_code() {
    let crs = extract_geojson_crs(&json!({
        "crs": { "type": "EPSG", "properties": { "code": "EPSG:3857" } }
    }))
    .unwrap()
    .expect("expected Some(CrsModel)");
    assert!(crs.is_web_mercator());
}

#[test]
fn extract_geojson_crs_missing_name_property_returns_bad_request() {
    let err = extract_geojson_crs(&json!({
        "crs": { "type": "name", "properties": {} }
    }))
    .unwrap_err();
    assert!(matches!(err, ZonalError::InvalidInput(ref m) if m.contains("properties.name")));
}

#[test]
fn extract_geojson_crs_missing_epsg_code_returns_bad_request() {
    let err = extract_geojson_crs(&json!({
        "crs": { "type": "EPSG", "properties": {} }
    }))
    .unwrap_err();
    assert!(matches!(err, ZonalError::InvalidInput(ref m) if m.contains("properties.code")));
}

#[test]
fn bbox_in_crs_projects_wgs84_polygon_to_web_mercator() {
    let (mask, _) = PolygonMask::from_geojson_in_crs(
        &json!({
            "type": "Polygon",
            "coordinates": [[[0.0, 0.0], [10.0, 0.0], [10.0, 45.0], [0.0, 45.0], [0.0, 0.0]]]
        }),
        None,
    )
    .unwrap();
    let merc = cogzilla_proj::CrsModel::from_epsg(3857).unwrap();
    let proj_bbox = mask
        .bbox_in_crs(&merc)
        .expect("non-degenerate projected bbox");
    let (x0, y0) = web_mercator_xy(0.0, 0.0);
    let (x1, y1) = web_mercator_xy(10.0, 45.0);
    assert!((proj_bbox[0] - x0).abs() < 1e-4);
    assert!((proj_bbox[1] - y0).abs() < 1e-4);
    assert!((proj_bbox[2] - x1).abs() < 1e-4);
    assert!((proj_bbox[3] - y1).abs() < 1e-4);
}

#[test]
fn bbox_in_crs_returns_degenerate_bbox_for_single_point() {
    let (mask, _) = PolygonMask::from_geojson_in_crs(
        &json!({
            "type": "Point",
            "coordinates": [5.0, 10.0]
        }),
        None,
    )
    .unwrap();
    let merc = cogzilla_proj::CrsModel::from_epsg(3857).unwrap();
    let proj_bbox = mask
        .bbox_in_crs(&merc)
        .expect("point mask yields degenerate projected bbox");
    let (x, y) = web_mercator_xy(5.0, 10.0);
    assert!((proj_bbox[0] - x).abs() < 1e-4);
    assert!((proj_bbox[1] - y).abs() < 1e-4);
    assert!((proj_bbox[2] - x).abs() < 1e-4);
    assert!((proj_bbox[3] - y).abs() < 1e-4);
}

#[test]
fn from_zone_geometry_non_finite_coord_returns_bad_request() {
    let err_nan =
        PolygonMask::from_zone_geometry_in_crs(&ZoneGeometry::Point([f64::NAN, 0.0]), None)
            .unwrap_err();
    assert!(matches!(err_nan, ZonalError::InvalidInput(ref m) if m.contains("finite")));

    let err_inf =
        PolygonMask::from_zone_geometry_in_crs(&ZoneGeometry::Point([0.0, f64::INFINITY]), None)
            .unwrap_err();
    assert!(matches!(err_inf, ZonalError::InvalidInput(ref m) if m.contains("finite")));
}

#[test]
fn from_zone_geometry_reprojects_projected_polygon() {
    let merc = cogzilla_proj::CrsModel::from_epsg(3857).unwrap();
    let (x0, y0) = web_mercator_xy(0.0, 0.0);
    let (x1, y1) = web_mercator_xy(10.0, 45.0);
    let geom = ZoneGeometry::Polygon(vec![vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]);
    let (mask, bbox) = PolygonMask::from_zone_geometry_in_crs(&geom, Some(&merc)).unwrap();
    assert!(mask.coord_crs_projected);
    assert!((mask.raw_bbox[2] - x1).abs() < 1e-6);
    assert!((mask.raw_bbox[3] - y1).abs() < 1e-6);
    assert!((bbox[0] - 0.0).abs() < 1e-9);
    assert!((bbox[2] - 10.0).abs() < 1e-9);
    assert!((bbox[3] - 45.0).abs() < 1e-9);
    assert!(mask.contains(5.0, 20.0));
}

#[test]
fn from_zone_geometry_out_of_bounds_wgs84_returns_bad_request() {
    let err = PolygonMask::from_zone_geometry_in_crs(
        &ZoneGeometry::Point([500_000.0, 4_200_000.0]),
        None,
    )
    .unwrap_err();
    assert!(matches!(err, ZonalError::InvalidInput(ref m) if m.contains("WGS84")));
}

#[test]
fn zone_geometry_to_geojson_reprojects_polygon_to_wgs84() {
    let merc = cogzilla_proj::CrsModel::from_epsg(3857).unwrap();
    let (x1, y1) = web_mercator_xy(10.0, 45.0);
    let geom = ZoneGeometry::Polygon(vec![vec![
        [0.0, 0.0],
        [x1, 0.0],
        [x1, y1],
        [0.0, y1],
        [0.0, 0.0],
    ]]);
    let gj = zone_geometry_to_geojson(&geom, Some(&merc));
    assert_eq!(gj["type"], "Polygon");
    let corner = &gj["coordinates"][0][2];
    assert!((corner[0].as_f64().unwrap() - 10.0).abs() < 1e-9);
    assert!((corner[1].as_f64().unwrap() - 45.0).abs() < 1e-9);
}

#[test]
fn matching_utm_grid_preserves_straight_pixel_edges() {
    let crs = CrsModel::from_epsg(32610).unwrap();
    let ring = vec![
        [500_300., 4_200_300.],
        [500_390., 4_200_300.],
        [500_390., 4_200_390.],
        [500_300., 4_200_390.],
        [500_300., 4_200_300.],
    ];
    let geojson = json!({"type": "Polygon", "coordinates": [ring]});
    let geometry = ZoneGeometry::Polygon(vec![ring]);
    let grid = GridDesc {
        width: 32,
        height: 32,
        pixel_to_crs: Affine2D {
            a: 30.,
            b: 0.,
            c: 500_000.,
            d: 0.,
            e: -30.,
            f: 4_200_690.,
        },
        gcp_poly: None,
    };
    for (mask, _) in [
        PolygonMask::from_geojson_in_crs(&geojson, Some(&crs)).unwrap(),
        PolygonMask::from_zone_geometry_in_crs(&geometry, Some(&crs)).unwrap(),
    ] {
        let projected = project_mask_to_grid(&mask, &crs, &grid, false).unwrap();
        assert_eq!(projected.area_px(), 9.);
        let window = projected.window().unwrap();
        assert_eq!((window.width, window.height), (3, 3));
    }
}

fn assert_mask_grid(
    mask: &PolygonMask,
    dst: &CrsModel,
    bounds: [f64; 4],
    oracle: &exactcover::PolygonMask,
) {
    let grid = Grid::from_bbox(bounds, 65, 63, GridKind::Planar).unwrap();
    let expected = oracle.rasterize_all_touched(&grid).unwrap();
    let actual = mask.rasterize_all_touched_in_crs(65, 63, bounds, dst);
    let differences = actual.iter().zip(&expected).filter(|(a, b)| a != b).count();
    assert_eq!((mask.bbox_in_crs(dst), differences), (oracle.bbox(), 0));
    assert_eq!(actual.len(), expected.len());
    let (bits, count) = mask.rasterize_all_touched_bits_in_crs(65, 63, bounds, dst);
    assert_eq!(count, expected.iter().filter(|&&v| v).count());
    assert_eq!(bits.len(), expected.len().div_ceil(32));
    for (i, on) in expected.into_iter().enumerate() {
        assert_eq!(bits[i / 32] & (1 << (i % 32)) != 0, on, "pixel {i}");
    }
}

fn check_planar(code: u32, bounds: [f64; 4], geometry: ZoneGeometry) {
    let source = CrsModel::from_epsg(code).unwrap();
    let dst = CrsModel::from_wkt(&format!(r#"PROJCRS["test",ID["EPSG",{code}]]"#)).unwrap();
    assert!(same_crs(&source, &dst));
    let oracle = exactcover::PolygonMask::from_geometry(&geometry).unwrap();
    for (mask, _) in [
        PolygonMask::from_zone_geometry_in_crs(&geometry, Some(&source)).unwrap(),
        PolygonMask::from_geojson_in_crs(&geometry.to_geojson(), Some(&source)).unwrap(),
    ] {
        assert_mask_grid(&mask, &dst, bounds, &oracle);
    }
}

fn pole_box() -> ZoneGeometry {
    ZoneGeometry::Polygon(vec![vec![
        [-1200000., -800000.],
        [1200000., -800000.],
        [1200000., 1100000.],
        [-1200000., 1100000.],
        [-1200000., -800000.],
    ]])
}

#[test]
fn planar_north_pole() {
    check_planar(3413, [-2000000., -2000000., 2000000., 2000000.], pole_box());
}

#[test]
fn planar_south_pole() {
    check_planar(3031, [-2000000., -2000000., 2000000., 2000000.], pole_box());
}

fn long_edges(scale: f64) -> ZoneGeometry {
    let ring = |points: &[(f64, f64)]| {
        points
            .iter()
            .map(|&(x, y)| [500000. + x * scale, y * 1000000.])
            .collect()
    };
    ZoneGeometry::MultiPolygon(vec![
        vec![
            ring(&[(-3., 1.), (2., 6.), (-3., 6.), (-3., 1.)]),
            ring(&[(-2., 3.), (-2., 5.), (-1., 5.), (-2., 3.)]),
        ],
        vec![ring(&[(1., 1.), (3., 1.), (3., 4.), (1., 1.)])],
    ])
}

#[test]
fn planar_utm() {
    check_planar(32633, [100000., 0., 900000., 7000000.], long_edges(100000.));
}

#[test]
fn planar_mercator() {
    check_planar(
        3857,
        [-3500000., 0., 4500000., 7000000.],
        long_edges(1000000.),
    );
}

#[test]
fn planar_empty_and_cross_crs() {
    let src = CrsModel::from_epsg(32633).unwrap();
    let dst = CrsModel::from_epsg(3857).unwrap();
    let bounds = [900000., 0., 2400000., 8000000.];
    assert_mask_grid(
        &PolygonMask::empty(),
        &dst,
        bounds,
        &exactcover::PolygonMask::default(),
    );
    let geometry = long_edges(100000.);
    let mask = PolygonMask::from_zone_geometry_in_crs(&geometry, Some(&src))
        .unwrap()
        .0;
    let original = exactcover::PolygonMask::from_geometry(&geometry).unwrap();
    let convert = |x, y| {
        let (lon, lat) = src.to_lonlat_deg_raw(x, y);
        Some(dst.from_lonlat_deg_raw(lon, lat))
    };
    let grid = Grid::from_bbox(bounds, 65, 63, GridKind::Planar).unwrap();
    let expected = original.rasterize_all_touched_with(&grid, convert).unwrap();
    assert!(expected.contains(&true) && expected.contains(&false));
    assert_eq!(mask.bbox_in_crs(&dst), original.bbox_in_grid(convert));
    assert_eq!(
        mask.rasterize_all_touched_in_crs(65, 63, bounds, &dst),
        expected
    );
}

#[test]
fn planar_grid_stats_preserve_coverage() {
    let crs = CrsModel::from_epsg(3857).unwrap();
    let geometry = long_edges(1000000.);
    let mask = PolygonMask::from_zone_geometry_in_crs(&geometry, Some(&crs))
        .unwrap()
        .0;
    let bounds = [-3500000., 0., 4500000., 7000000.];
    let grid = Grid::from_bbox(bounds, 16, 14, GridKind::Planar).unwrap();
    let area = exactcover::PolygonMask::from_geometry(&geometry)
        .unwrap()
        .project(&grid)
        .area_px();
    let opts = StatsOptions::default();
    for stats in [
        compute_exact_grid_polygon_stats_in_crs(
            &[("b", "", &[1f32; 224])],
            bounds,
            &crs,
            16,
            14,
            &mask,
            &opts,
        ),
        compute_exact_grid_polygon_stats_in_crs(
            &[("b", "", &[1f64; 224])],
            bounds,
            &crs,
            16,
            14,
            &mask,
            &opts,
        ),
    ] {
        assert_eq!(stats.unwrap()["b"]["count"], area);
    }
}

#[test]
fn planar_gcp_warps_source_edges() {
    let crs = CrsModel::from_epsg(3413).unwrap();
    let geometry = pole_box();
    let mask = PolygonMask::from_zone_geometry_in_crs(&geometry, Some(&crs))
        .unwrap()
        .0;
    let mut ties = Vec::new();
    for x in [-2., 0., 2.] {
        for y in [-2., 0., 2.] {
            ties.extend([
                20. + 10. * x,
                20. - 10. * y + x * x,
                0.,
                x * 1000000.,
                y * 1000000.,
                0.,
            ]);
        }
    }
    let fit = cogzilla_raster::fit_gcps(&ties, false).unwrap();
    let poly = fit.poly().unwrap();
    let desc = GridDesc {
        width: 48,
        height: 48,
        pixel_to_crs: Affine2D {
            a: 1.,
            b: 0.,
            c: 0.,
            d: 0.,
            e: 1.,
            f: 0.,
        },
        gcp_poly: Some(poly),
    };
    let grid = ec_grid(&desc.pixel_to_crs, 48, 48, false).unwrap();
    let oracle = exactcover::PolygonMask::from_geometry(&geometry)
        .unwrap()
        .project_with(&grid, |x, y| Some(poly.crs_to_pixel(x, y)));
    assert_eq!(
        project_mask_to_grid(&mask, &crs, &desc, false)
            .unwrap()
            .area_px(),
        oracle.area_px()
    );
}

#[test]
fn mercator_triangle_curves_over_wgs84_cell() {
    // At 5 degrees east the diagonal rises to ~57 degrees north in
    // Mercator. Joining only its WGS84 endpoints puts it at 40 degrees.
    let ring =
        [(0., 0.), (10., 0.), (10., 80.), (0., 0.)].map(|(lon, lat)| web_mercator_xy(lon, lat));
    let geojson = json!({"type":"Polygon","coordinates":[ring]});
    let (mask, _) =
        PolygonMask::from_geojson_in_crs(&geojson, Some(&CrsModel::WEB_MERCATOR)).unwrap();
    let bounds = [4.9, 49.9, 5.1, 50.1];
    let crs = CrsModel::WGS84;
    let desc = GridDesc {
        width: 1,
        height: 1,
        pixel_to_crs: Affine2D {
            a: 0.2,
            b: 0.,
            c: 4.9,
            d: 0.,
            e: -0.2,
            f: 50.1,
        },
        gcp_poly: None,
    };
    let projected = project_mask_to_grid(&mask, &crs, &desc, true).unwrap();
    assert_eq!(projected.window().unwrap().width, 1);
    assert_eq!(
        mask.rasterize_all_touched_in_crs(1, 1, bounds, &crs),
        [true]
    );
    let stats = compute_exact_grid_polygon_stats_in_crs(
        &[("b", "", &[42f32])],
        bounds,
        &crs,
        1,
        1,
        &mask,
        &StatsOptions::default(),
    )
    .unwrap();
    assert_eq!(stats["b"]["count"], 1.);
    assert_eq!(stats["b"]["mean"], 42.);
}

#[test]
fn cross_utm_triangle_touches_upper_right_pixel() {
    let src = CrsModel::from_epsg(32614).unwrap();
    let dst = CrsModel::from_epsg(32613).unwrap();
    let tri = json!({"type":"Polygon","coordinates":[[
        [400000,4100000],[100000,4700000],[100000,4100000],[400000,4100000]
    ]]});
    let (mask, _) = PolygonMask::from_geojson_in_crs(&tri, Some(&src)).unwrap();
    let bbox = mask.bbox_in_crs(&dst).unwrap();
    // Place a cell corner between the projected diagonal midpoint (764338,
    // 4400480) and the chord midpoint (763970, 4399870). On the original
    // tight bbox even the straight chord crosses the upper-right cell.
    let shifted = [584100., 4090100., 944100., 4710100.];
    assert_eq!(
        mask.rasterize_all_touched_in_crs(2, 2, shifted, &dst),
        [true; 4]
    );
    let chords =
        exactcover::PolygonMask::from_geojson_with(&tri, transform_between(&src, &dst)).unwrap();
    let grid = Grid::from_bbox(shifted, 2, 2, GridKind::Planar).unwrap();
    assert_eq!(
        chords.rasterize_all_touched(&grid).unwrap(),
        [true, false, true, true]
    );
    assert_eq!(
        mask.rasterize_all_touched_in_crs(2, 2, bbox, &dst),
        [true; 4]
    );
    assert_eq!(
        mask.rasterize_all_touched_bits_in_crs(2, 2, bbox, &dst),
        (vec![15], 4)
    );
}
