use super::super::*;
use crate::StatsOptions;
use cogzilla_proj::CrsModel;
use cogzilla_raster::Affine2D;
use exactcover::{
    WeightedGeom, WeightedStatsParams, compute_typed_weighted_band_stats, rasterize_exact_coverage,
    wgs84_geographic_cell_area_m2,
};

#[test]
fn ellipsoidal_area_and_40n_60n_cos_weighted_mean() {
    // 1. 1° x 1° box at equator (0..1N) and at 60N (59.5..60.5N) on WGS84
    // Exact reference values verified against pyproj.Geod(ellps="WGS84"):
    // 0..1N = 12308.463926 km^2, 59.5..60.5N = 6216.722658 km^2
    let eq_km2 = wgs84_geographic_cell_area_m2(0.0, 1.0, 0.0, 1.0) / 1e6;
    let hi_km2 = wgs84_geographic_cell_area_m2(0.0, 1.0, 59.5, 60.5) / 1e6;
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
    let cov = vec![1.0_f64; win_w * win_h];
    let area_model = PixelAreaModel::build(&CrsModel::Geographic, &p2c, 0, 0, win_w, win_h);
    let default_opts = StatsOptions::default();
    let st_weighted = compute_typed_weighted_band_stats(
        &pixels,
        &WeightedStatsParams {
            cov: &cov,
            win_w,
            win_h,
            geom: WeightedGeom::Polygon {
                area_model: &area_model,
                total_area_px: None,
            },
            area_weighted: true,
            description: "lat",
            opts: &default_opts.core(),
        },
    );
    let st_unweighted = compute_typed_weighted_band_stats(
        &pixels,
        &WeightedStatsParams {
            cov: &cov,
            win_w,
            win_h,
            geom: WeightedGeom::Polygon {
                area_model: &area_model,
                total_area_px: None,
            },
            area_weighted: false,
            description: "lat",
            opts: &default_opts.core(),
        },
    );

    // Exact analytic WGS84 ellipsoidal mean latitude over 40..60N:
    // Compare against exact sum(lat_center * band_area) / sum(band_area) (~49.306° vs 50.0° unweighted)
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for r in 0..win_h {
        let lat_top = 60.0 - r as f64 * step;
        let lat_bot = lat_top - step;
        let a = wgs84_geographic_cell_area_m2(0.0, step, lat_bot, lat_top);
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

    // 3. Small UTM polygon: PixelAreaModel short-circuits to Constant so area_weighted true == false
    let utm = CrsModel::from_epsg(32610).unwrap();
    let p2c_utm = Affine2D {
        a: 30.0,
        b: 0.0,
        c: 500_000.0,
        d: 0.0,
        e: -30.0,
        f: 4_200_000.0,
    };
    let utm_model = PixelAreaModel::build(&utm, &p2c_utm, 0, 0, 10, 10);
    assert!(utm_model.is_constant(), "small UTM window must short-circuit to Constant");
}

#[test]
fn q1_q2_q3_zero_cov_categorical_and_point_line_semantics() {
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
        (1.0 - 1e-15, 1.0 - 1e-15),
        (4.0 + 1e-15, 1.0 - 1e-15),
        (4.0 + 1e-15, 4.0 + 1e-15),
        (1.0 - 1e-15, 4.0 + 1e-15),
        (1.0 - 1e-15, 1.0 - 1e-15),
    ];
    let cov = rasterize_exact_coverage(&[vec![ring]], &[], &[], 0, 0, win, win);
    let opts = StatsOptions::default();
    let st = compute_typed_weighted_band_stats(
        &pixels,
        &WeightedStatsParams {
            cov: &cov,
            win_w: win,
            win_h: win,
            geom: WeightedGeom::Polygon {
                area_model: &PixelAreaModel::Constant(900.0),
                total_area_px: None,
            },
            area_weighted: true,
            description: "b1",
            opts: &opts.core(),
        },
    );
    assert_eq!(st["valid_pixels"].as_f64().unwrap(), 9.0);
    assert_eq!(st["count"].as_f64().unwrap(), 9.0);
    assert_eq!(st["min"].as_f64().unwrap(), 11.0);
    assert_eq!(st["max"].as_f64().unwrap(), 33.0);

    // Q2: categorical=true returns [[counts], [values]] histogram + categories map
    let cat_px = vec![1.0f32; 1600];
    let cat_cov = vec![1.0f64; 1600];
    let cat_opts = StatsOptions {
        categorical: true,
        ..Default::default()
    };
    let st_cat = compute_typed_weighted_band_stats(
        &cat_px,
        &WeightedStatsParams {
            cov: &cat_cov,
            win_w: 40,
            win_h: 40,
            geom: WeightedGeom::Polygon {
                area_model: &PixelAreaModel::Constant(900.0),
                total_area_px: None,
            },
            area_weighted: true,
            description: "b1",
            opts: &cat_opts.core(),
        },
    );
    assert_eq!(st_cat["histogram"], serde_json::json!([[1600.0], [1.0]]));
    assert_eq!(st_cat["categories"]["1"], serde_json::json!(1600.0));

    let cat_opts2 = StatsOptions {
        categorical: true,
        categories: Some(vec![1.0, 2.0]),
        ..Default::default()
    };
    let st_cat2 = compute_typed_weighted_band_stats(
        &cat_px,
        &WeightedStatsParams {
            cov: &cat_cov,
            win_w: 40,
            win_h: 40,
            geom: WeightedGeom::Polygon {
                area_model: &PixelAreaModel::Constant(900.0),
                total_area_px: None,
            },
            area_weighted: true,
            description: "b1",
            opts: &cat_opts2.core(),
        },
    );
    assert_eq!(st_cat2["histogram"], serde_json::json!([[1600.0, 0.0], [1.0, 2.0]]));

    // Q3: Point -> count=1, area=null; 100-px diagonal LineString -> count=141.421..., area=null, length in m
    let utm = CrsModel::from_epsg(32610).unwrap();
    let p2c = Affine2D {
        a: 30.0,
        b: 0.0,
        c: 500_000.0,
        d: 0.0,
        e: -30.0,
        f: 4_200_000.0,
    };
    let pt_cov = rasterize_exact_coverage(&[], &[], &[(2.5, 2.5)], 0, 0, 5, 5);
    let st_pt = compute_typed_weighted_band_stats(
        &[42.0f32; 25],
        &WeightedStatsParams {
            cov: &pt_cov,
            win_w: 5,
            win_h: 5,
            geom: WeightedGeom::Point,
            area_weighted: true,
            description: "b1",
            opts: &opts.core(),
        },
    );
    assert_eq!(st_pt["count"].as_f64().unwrap(), 1.0);
    assert!(st_pt["area"].is_null(), "Point must have area=null, got {:?}", st_pt["area"]);

    let diag = vec![(0.0, 0.0), (100.0, 100.0)];
    let line_cov =
        rasterize_exact_coverage(&[], std::slice::from_ref(&diag), &[], 0, 0, 100, 100);
    let line_len_m =
        rasterize_line_geodesic_lengths_m(&[diag], &utm, &p2c, 0, 0, 100, 100).unwrap();
    let st_line = compute_typed_weighted_band_stats(
        &vec![5.0f32; 10_000],
        &WeightedStatsParams {
            cov: &line_cov,
            win_w: 100,
            win_h: 100,
            geom: WeightedGeom::Line {
                line_len_m: &line_len_m,
            },
            area_weighted: true,
            description: "b1",
            opts: &opts.core(),
        },
    );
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
fn exact_grid_line_stats_propagates_geodesic_measurement_error() {
    // The grid is invertible, but the second endpoint has an invalid geodetic latitude.
    let pm = PolygonMask {
        polygons: Vec::new(),
        lines: vec![vec![(1.0, 0.0), (1.0, 1e305)]],
        points: Vec::new(),
        bbox: [0.0, 0.0, 2.0, 1e305],
        raw_bbox: [0.0, 0.0, 2.0, 1e305],
        coord_crs_projected: false,
    };
    let data = vec![10.0_f32; 4];
    let opts = StatsOptions::default();
    let err = compute_exact_grid_polygon_stats_in_crs(
        &[("b1", "b1", &data)],
        [0.0, 0.0, 2.0, 1e305],
        &CrsModel::Geographic,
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
