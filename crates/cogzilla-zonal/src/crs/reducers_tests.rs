use super::super::*;
use crate::StatsOptions;
use cogzilla_proj::CrsModel;
use cogzilla_raster::Affine2D;
use exactcover::wgs84::geographic_cell_area_m2;

fn zonal_json(
    pixels: &[f32],
    cov: &Coverage,
    weights: ZonalWeights<'_>,
    opts: &StatsOptions,
) -> serde_json::Value {
    let core = opts.zonal_core();
    let stats = exactcover::weighted_stats(pixels, cov, weights, &core).unwrap();
    BandStats::from_engine(stats, "b1", StatsFlavor::Zonal, &core, None).to_json()
}

fn full_coverage(w: usize, h: usize) -> Coverage {
    Coverage::new(Window::new(0, 0, w, h), vec![1.0; w * h]).unwrap()
}

#[test]
fn ellipsoidal_area_and_40n_60n_cos_weighted_mean() {
    // 1. 1° x 1° box at equator (0..1N) and at 60N (59.5..60.5N) on WGS84
    // Exact reference values verified against pyproj.Geod(ellps="WGS84"):
    // 0..1N = 12308.463926 km^2, 59.5..60.5N = 6216.722658 km^2
    let eq_km2 = geographic_cell_area_m2([0.0, 0.0], [1.0, 1.0]) / 1e6;
    let hi_km2 = geographic_cell_area_m2([0.0, 59.5], [1.0, 60.5]) / 1e6;
    assert!(
        (eq_km2 - 12_308.463_9).abs() < 1e-3,
        "equator 1x1 deg area expected 12308.4639 km2, got {eq_km2}"
    );
    assert!(
        (hi_km2 - 6_216.722_7).abs() < 1e-3,
        "60N 1x1 deg area expected 6216.7227 km2, got {hi_km2}"
    );

    // 2. Synthetic EPSG:4326 raster over 40N..60N (0.05° resolution -> 400 rows x 20 cols)
    // whose pixel value equals its center latitude.
    let win_w = 20usize;
    let win_h = 400usize;
    let step = 20.0 / win_h as f64;
    let p2c = Affine2D {
        a: step,
        b: 0.0,
        c: 0.0,
        d: 0.0,
        e: -step,
        f: 60.0,
    };
    let mut pixels = vec![0.0_f32; win_w * win_h];
    for r in 0..win_h {
        let lat_center = 60.0 - (r as f64 + 0.5) * step;
        for c in 0..win_w {
            pixels[r * win_w + c] = lat_center as f32;
        }
    }
    let grid = ec_grid(&p2c, win_w as u32, win_h as u32, true).unwrap();
    let cov = full_coverage(win_w, win_h);
    let cells = cell_areas_in_crs(&CrsModel::WGS84, &grid, cov.window());
    let weights = ZonalWeights::Polygon {
        areas: AreaWeights::Cells(&cells),
        total_area_px: None,
    };
    let st_weighted = zonal_json(&pixels, &cov, weights, &StatsOptions::default());
    let unweighted = StatsOptions {
        area_weighted: false,
        ..Default::default()
    };
    let st_unweighted = zonal_json(&pixels, &cov, weights, &unweighted);

    // Exact analytic WGS84 ellipsoidal mean latitude over 40..60N:
    // Compare against exact sum(lat_center * band_area) / sum(band_area) (~49.306° vs 50.0° unweighted)
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for r in 0..win_h {
        let lat_top = 60.0 - r as f64 * step;
        let lat_bot = lat_top - step;
        let a = geographic_cell_area_m2([0.0, lat_bot], [step, lat_top]);
        num += (0.5 * (lat_top + lat_bot)) * a;
        den += a;
    }
    let expected_weighted = num / den;
    let got_weighted = st_weighted["mean"].as_f64().unwrap();
    let got_unweighted = st_unweighted["mean"].as_f64().unwrap();
    assert!(
        ((got_weighted - expected_weighted) / expected_weighted).abs() < 1e-6,
        "weighted mean {got_weighted} vs analytic {expected_weighted}"
    );
    assert!(
        (got_unweighted - 50.0).abs() < 1e-5,
        "unweighted mean expected 50.0, got {got_unweighted}"
    );
    assert!(
        (got_weighted - 49.306).abs() < 0.02,
        "40N..60N ellipsoidal mean should be ~49.306°, got {got_weighted}"
    );

    // 3. Small UTM window: the area lattice short-circuits to a constant.
    let utm = CrsModel::from_epsg(32610).unwrap();
    let p2c_utm = Affine2D {
        a: 30.0,
        b: 0.0,
        c: 500_000.0,
        d: 0.0,
        e: -30.0,
        f: 4_200_000.0,
    };
    let utm_grid = ec_grid(&p2c_utm, 10, 10, false).unwrap();
    let utm_cells = cell_areas_in_crs(&utm, &utm_grid, Window::new(0, 0, 10, 10));
    assert!(
        utm_cells.is_constant(),
        "small UTM window must short-circuit to Constant"
    );

    // 4. An ellipsoidal equal-area CRS uses the exact constant cell area.
    let laea = CrsModel::from_epsg(3035).unwrap();
    let laea_grid = ec_grid(&p2c_utm, 10, 10, false).unwrap();
    let laea_cells = cell_areas_in_crs(&laea, &laea_grid, Window::new(0, 0, 10, 10));
    assert!(matches!(laea_cells.view(), CellAreasView::Constant(a) if a == 900.0));
}

#[test]
fn q1_q2_q3_zero_cov_categorical_and_point_line_semantics() {
    let utm = CrsModel::from_epsg(32610).unwrap();
    let p2c = Affine2D {
        a: 30.0,
        b: 0.0,
        c: 500_000.0,
        d: 0.0,
        e: -30.0,
        f: 4_200_000.0,
    };
    let grid = ec_grid(&p2c, 100, 100, false).unwrap();
    let cells = CellAreas::equal_area(&grid, 1.0).unwrap();
    let poly_weights = ZonalWeights::Polygon {
        areas: AreaWeights::Cells(&cells),
        total_area_px: None,
    };

    // Q1: Grid-aligned 3x3 square surrounded by extreme outlier neighbors (-999, +999)
    // with floating-point edge-touch perturbation (1e-15).
    // valid_pixels must be 9 (not 15) and min/max must reflect only the 9 interior pixels.
    let win = 5usize;
    let mut pixels = vec![999.0f32; win * win];
    pixels[0] = -999.0;
    for r in 1..4 {
        for c in 1..4 {
            pixels[r * win + c] = (r * 10 + c) as f32; // 11..33
        }
    }
    let ring = vec![
        [1.0 - 1e-15, 1.0 - 1e-15],
        [4.0 + 1e-15, 1.0 - 1e-15],
        [4.0 + 1e-15, 4.0 + 1e-15],
        [1.0 - 1e-15, 4.0 + 1e-15],
        [1.0 - 1e-15, 1.0 - 1e-15],
    ];
    let cov = Coverage::rasterize(&[vec![ring]], &[], &[], Window::new(0, 0, win, win)).unwrap();
    let opts = StatsOptions::default();
    let st = zonal_json(&pixels, &cov, poly_weights, &opts);
    assert_eq!(st["valid_pixels"].as_f64().unwrap(), 9.0);
    assert_eq!(st["count"].as_f64().unwrap(), 9.0);
    assert_eq!(st["min"].as_f64().unwrap(), 11.0);
    assert_eq!(st["max"].as_f64().unwrap(), 33.0);

    // Q2: categorical=true returns [[counts], [values]] histogram + categories map
    let cat_px = vec![1.0f32; 1600];
    let cat_cov = full_coverage(40, 40);
    let cat_opts = StatsOptions {
        categorical: true,
        ..Default::default()
    };
    let st_cat = zonal_json(&cat_px, &cat_cov, poly_weights, &cat_opts);
    assert_eq!(st_cat["histogram"], serde_json::json!([[1600.0], [1.0]]));
    assert_eq!(st_cat["categories"]["1"], serde_json::json!(1600.0));
    assert_eq!(
        st_cat["category_areas"]["1"],
        serde_json::json!(1_440_000.0)
    );

    let cat_opts2 = StatsOptions {
        categorical: true,
        categories: Some(vec![1.0, 2.0]),
        ..Default::default()
    };
    let st_cat2 = zonal_json(&cat_px, &cat_cov, poly_weights, &cat_opts2);
    assert_eq!(
        st_cat2["histogram"],
        serde_json::json!([[1600.0, 0.0], [1.0, 2.0]])
    );

    // Q3: Point -> count=1, area=null; 100-px diagonal LineString -> count=141.421..., area=null,
    // length in m
    let pt_cov = Coverage::rasterize(&[], &[], &[[2.5, 2.5]], Window::new(0, 0, 5, 5)).unwrap();
    let st_pt = zonal_json(&[42.0f32; 25], &pt_cov, ZonalWeights::Point, &opts);
    assert_eq!(st_pt["count"].as_f64().unwrap(), 1.0);
    assert!(
        st_pt["area"].is_null(),
        "Point must have area=null, got {:?}",
        st_pt["area"]
    );

    // A line given in the grid's own UTM coordinates.
    let (x0, y0) = p2c.forward(0.0, 0.0);
    let (x1, y1) = p2c.forward(100.0, 100.0);
    let (pm, _) = PolygonMask::from_zone_geometry_with(
        &ZoneGeometry::LineString(vec![[x0, y0], [x1, y1]]),
        |x, y| Some((x, y)),
    )
    .unwrap();
    let projected = pm.project(&grid);
    let zone = ZonalGeom::new(
        projected,
        GroundMapping::Crs(&utm),
        Coverage::DEFAULT_MAX_CELLS,
    )
    .unwrap();
    let w = zone.window();
    let st_line = zone
        .stats_json(&vec![5.0f32; w.width * w.height], "b1", &opts)
        .unwrap();
    let expected_px = 100.0 * std::f64::consts::SQRT_2;
    assert!(
        (st_line["count"].as_f64().unwrap() - expected_px).abs() < 1e-6,
        "100-px diagonal count expected {expected_px}, got {}",
        st_line["count"]
    );
    assert!(st_line["area"].is_null(), "LineString must have area=null");
    let len_m = st_line["length"].as_f64().unwrap();
    let expected_m = expected_px * 30.0;
    assert!(
        (len_m - expected_m).abs() / expected_m < 2e-3,
        "100-px 30m UTM diagonal geodesic length expected ~{expected_m} m, got {len_m} m"
    );
}

#[test]
fn exact_grid_polygon_stats_matches_titiler_zonal_shape() {
    let (pm, _) = PolygonMask::from_geojson(&serde_json::json!({
        "type": "Polygon",
        "coordinates": [[[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [0.0, 0.0]]]
    }))
    .unwrap();
    let band = [1.0_f32; 16];
    let out = compute_exact_grid_polygon_stats(
        &[("b1", "band 1", &band[..])],
        [0.0, 0.0, 4.0, 4.0],
        4,
        4,
        &pm,
        &StatsOptions::default(),
    )
    .unwrap();
    assert_eq!(out["b1"]["count"], serde_json::json!(4.0));
    assert_eq!(out["b1"]["valid_pixels"], serde_json::json!(4.0));
    assert_eq!(out["b1"]["valid_percent"], serde_json::json!(100.0));
    assert_eq!(out["b1"]["description"], "band 1");
    assert!(out["b1"]["area"].as_f64().unwrap() > 4.9e10);
    assert!(out["b1"]["histogram"][0][0].is_f64());
}

#[test]
fn exact_grid_line_stats_propagates_geodesic_measurement_error() {
    // The grid is invertible, but the second endpoint has an invalid geodetic latitude.
    let (pm, _) = PolygonMask::from_zone_geometry_with(
        &ZoneGeometry::LineString(vec![[1.0, 0.0], [1.0, 1e305]]),
        |x, y| Some((x, y)),
    )
    .unwrap();
    let data = vec![10.0_f32; 4];
    let opts = StatsOptions::default();
    let err = compute_exact_grid_polygon_stats_in_crs(
        &[("b1", "b1", &data)],
        [0.0, 0.0, 2.0, 1e305],
        &CrsModel::WGS84,
        2,
        2,
        &pm,
        &opts,
    )
    .unwrap_err();
    assert!(
        matches!(err, crate::ZonalError::InvalidGeometry(_)),
        "expected InvalidGeometry error, got {err:?}"
    );
}
