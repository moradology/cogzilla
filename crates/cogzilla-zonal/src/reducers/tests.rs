use super::*;
use cogzilla_raster::Affine2D;
use crate::coverage::{ring_area_px, wgs84_geographic_cell_area_m2};

#[test]
fn overlapping_geometry_collection_is_fully_valid_over_valid_data() {
    // 10x10 one-degree grid of valid data; two 5x5 squares sharing a 2x2 corner (union 46).
    let data = vec![1.0f32; 100];
    let gc = serde_json::json!({"type": "GeometryCollection", "geometries": [
        {"type": "Polygon", "coordinates": [[[1.0, 1.0], [6.0, 1.0], [6.0, 6.0], [1.0, 6.0], [1.0, 1.0]]]},
        {"type": "Polygon", "coordinates": [[[4.0, 4.0], [9.0, 4.0], [9.0, 9.0], [4.0, 9.0], [4.0, 4.0]]]}
    ]});
    let (pm, _) = crate::PolygonMask::from_geojson(&gc).unwrap();
    let out = compute_exact_grid_polygon_stats(
        &[("b1", "b1", &data)],
        [0.0, 0.0, 10.0, 10.0],
        10,
        10,
        &pm,
        &StatsOptions::default(),
    )
    .unwrap();
    let b1 = &out["b1"];
    assert!((b1["count"].as_f64().unwrap() - 46.0).abs() < 1e-6, "{b1}");
    assert_eq!(b1["valid_percent"].as_f64(), Some(100.0), "{b1}");
    assert_eq!(b1["masked_pixels"].as_f64(), Some(0.0), "{b1}");
}

fn sum_cov(cov: &[f64]) -> f64 {
    cov.iter().sum()
}

#[test]
fn exact_coverage_matches_analytic_area_to_1e_6_on_all_shapes() {
    // 1. 3x3 grid-aligned (true = 9.0)
    let poly = vec![vec![vec![(2.0, 2.0), (5.0, 2.0), (5.0, 5.0), (2.0, 5.0), (2.0, 2.0)]]];
    let cov = rasterize_exact_coverage(&poly, &[], &[], 0, 0, 10, 10);
    assert!((sum_cov(&cov) - 9.0).abs() < 1e-12);

    // 2. 3x3 shifted half a pixel (true = 9.0)
    let poly = vec![vec![vec![(2.5, 2.5), (5.5, 2.5), (5.5, 5.5), (2.5, 5.5), (2.5, 2.5)]]];
    let cov = rasterize_exact_coverage(&poly, &[], &[], 0, 0, 10, 10);
    assert!((sum_cov(&cov) - 9.0).abs() < 1e-12);

    // 3. 3x3 grown 0.1 px per side -> 3.2 x 3.2 (true = 10.24)
    let poly = vec![vec![vec![(1.9, 1.9), (5.1, 1.9), (5.1, 5.1), (1.9, 5.1), (1.9, 1.9)]]];
    let cov = rasterize_exact_coverage(&poly, &[], &[], 0, 0, 10, 10);
    assert!((sum_cov(&cov) - 10.24).abs() < 1e-12);

    // 4. Sliver 0.2 px wide by 100 long (true = 20.0)
    let poly = vec![vec![vec![(5.3, 1.0), (5.5, 1.0), (5.5, 101.0), (5.3, 101.0), (5.3, 1.0)]]];
    let cov = rasterize_exact_coverage(&poly, &[], &[], 0, 0, 10, 105);
    assert!((sum_cov(&cov) - 20.0).abs() < 1e-12);

    // 5. Right triangle 100x100 (true = 5000.0)
    let poly = vec![vec![vec![(1.3, 2.7), (101.3, 2.7), (101.3, 102.7), (1.3, 2.7)]]];
    let cov = rasterize_exact_coverage(&poly, &[], &[], 0, 0, 110, 110);
    assert!((sum_cov(&cov) - 5000.0).abs() < 1e-9);

    // 6. 50x50 square (true = 2500.0)
    let poly = vec![vec![vec![(3.7, 4.2), (53.7, 4.2), (53.7, 54.2), (3.7, 54.2), (3.7, 4.2)]]];
    let cov = rasterize_exact_coverage(&poly, &[], &[], 0, 0, 60, 60);
    assert!((sum_cov(&cov) - 2500.0).abs() < 1e-10);
}

#[test]
fn adjacent_polygons_holes_multipolygon_and_subpixel() {
    // Adjacent polygons split along a diagonal line inside cells -> sum equals union with no double count
    let left = vec![vec![vec![(1.2, 1.3), (4.7, 1.3), (4.7, 6.8), (1.2, 1.3)]]];
    let right = vec![vec![vec![(1.2, 1.3), (4.7, 6.8), (1.2, 6.8), (1.2, 1.3)]]];
    let union = vec![vec![vec![(1.2, 1.3), (4.7, 1.3), (4.7, 6.8), (1.2, 6.8), (1.2, 1.3)]]];
    let cl = rasterize_exact_coverage(&left, &[], &[], 0, 0, 10, 10);
    let cr = rasterize_exact_coverage(&right, &[], &[], 0, 0, 10, 10);
    let cu = rasterize_exact_coverage(&union, &[], &[], 0, 0, 10, 10);
    for i in 0..cu.len() {
        assert!((cl[i] + cr[i] - cu[i]).abs() < 1e-12, "cell {i} double-count mismatch");
    }

    // Polygon with hole: 6x6 outer (36) minus 2x2 hole (4) = 32.0
    let with_hole = vec![vec![
        vec![(1.0, 1.0), (7.0, 1.0), (7.0, 7.0), (1.0, 7.0), (1.0, 1.0)],
        vec![(3.0, 3.0), (5.0, 3.0), (5.0, 5.0), (3.0, 5.0), (3.0, 3.0)],
    ]];
    let ch = rasterize_exact_coverage(&with_hole, &[], &[], 0, 0, 10, 10);
    assert!((sum_cov(&ch) - 32.0).abs() < 1e-12);

    // MultiPolygon: two disjoint 2x2 squares = 8.0
    let mp = vec![
        vec![vec![(0.5, 0.5), (2.5, 0.5), (2.5, 2.5), (0.5, 2.5), (0.5, 0.5)]],
        vec![vec![(5.2, 5.2), (7.2, 5.2), (7.2, 7.2), (5.2, 7.2), (5.2, 5.2)]],
    ];
    let cm = rasterize_exact_coverage(&mp, &[], &[], 0, 0, 10, 10);
    assert!((sum_cov(&cm) - 8.0).abs() < 1e-12);

    // Sub-pixel polygon (0.2 x 0.3 = 0.06) inside pixel (4, 4) returns fractional weight & pixel value
    let tiny = vec![vec![vec![(4.2, 4.3), (4.4, 4.3), (4.4, 4.6), (4.2, 4.6), (4.2, 4.3)]]];
    let ct = rasterize_exact_coverage(&tiny, &[], &[], 4, 4, 1, 1);
    assert!((ct[0] - 0.06).abs() < 1e-12);
    let st = compute_typed_weighted_band_stats(
        &[42.5_f32],
        &WeightedStatsParams {
            cov: &ct,
            win_w: 1,
            win_h: 1,
            geom: WeightedGeom::Polygon {
                area_model: &PixelAreaModel::Constant(900.0),
                total_area_px: None,
            },
            area_weighted: true,
            description: "b1",
            opts: &StatsOptions::default(),
        },
    );
    assert!((st["count"].as_f64().unwrap() - 0.06).abs() < 1e-12);
    assert!((st["mean"].as_f64().unwrap() - 42.5).abs() < 1e-6);
    assert!((st["area"].as_f64().unwrap() - 54.0).abs() < 1e-9);
}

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
            opts: &default_opts,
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
            opts: &default_opts,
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
            opts: &opts,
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
            opts: &cat_opts,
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
            opts: &cat_opts2,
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
            opts: &opts,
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
            opts: &opts,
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
fn radix_sort_and_unit_fast_path_match_general_weighted_stats() {
    // Verify order-preserving f32 <-> u32 bijection across negative, -0.0, +0.0, subnormals, positive.
    let specials = [-1e20f32, -10.5, -1.0, -1e-40, -0.0, 0.0, 1e-40, 1.0, 10.5, 1e20];
    let mut keys: Vec<u32> = specials.iter().map(|&v| f32_to_sortable_u32(v)).collect();
    for w in keys.windows(2) {
        assert!(w[0] <= w[1], "sortable u32 order broken: {:?}", keys);
    }
    assert_eq!(f32_to_sortable_u32(-0.0), f32_to_sortable_u32(0.0));
    for (&orig, &k) in specials.iter().zip(&keys) {
        let rt = sortable_u32_to_f32(k);
        assert_eq!(rt, orig);
    }

    // Verify radix sort on 2500 elements (> 1024 threshold) for u32 and (u32, f64).
    let n = 2500usize;
    let pixels: Vec<f32> = (0..n)
        .map(|i| (((i * 7919 + 104729) % 2000) as f32 - 1000.0) * 0.013)
        .collect();
    let cov_unit = vec![1.0f64; n];
    let mut cov_frac = vec![1.0f64; n];
    cov_frac[0] = 0.25;
    cov_frac[n - 1] = 0.75;

    let opts = StatsOptions::default();
    // Unit-weight fast path (all c == 1.0, Constant area) vs general variable-area path
    // (same constant value per row via RowArea -> exercises Path 3).
    let st_unit = compute_typed_weighted_band_stats(
        &pixels,
        &WeightedStatsParams {
            cov: &cov_unit,
            win_w: 50,
            win_h: 50,
            geom: WeightedGeom::Polygon {
                area_model: &PixelAreaModel::Constant(900.0),
                total_area_px: None,
            },
            area_weighted: true,
            description: "b1",
            opts: &opts,
        },
    );
    let st_general = compute_typed_weighted_band_stats(
        &pixels,
        &WeightedStatsParams {
            cov: &cov_unit,
            win_w: 50,
            win_h: 50,
            geom: WeightedGeom::Polygon {
                area_model: &PixelAreaModel::PerRow(vec![900.0; 50]),
                total_area_px: None,
            },
            area_weighted: true,
            description: "b1",
            opts: &opts,
        },
    );
    for k in [
        "min",
        "max",
        "mean",
        "count",
        "sum",
        "std",
        "median",
        "majority",
        "minority",
        "unique",
        "percentile_2",
        "percentile_98",
        "area",
    ] {
        let a = st_unit[k].as_f64().unwrap();
        let b = st_general[k].as_f64().unwrap();
        assert!((a - b).abs() <= 1e-6 * a.abs().max(1.0), "mismatch on {k}: {a} vs {b}");
    }
    assert_eq!(st_unit["histogram"], st_general["histogram"]);

    // Fractional-coverage Path 2 vs Path 3
    let st_cov = compute_typed_weighted_band_stats(
        &pixels,
        &WeightedStatsParams {
            cov: &cov_frac,
            win_w: 50,
            win_h: 50,
            geom: WeightedGeom::Polygon {
                area_model: &PixelAreaModel::Constant(900.0),
                total_area_px: None,
            },
            area_weighted: true,
            description: "b1",
            opts: &opts,
        },
    );
    let st_cov_gen = compute_typed_weighted_band_stats(
        &pixels,
        &WeightedStatsParams {
            cov: &cov_frac,
            win_w: 50,
            win_h: 50,
            geom: WeightedGeom::Polygon {
                area_model: &PixelAreaModel::PerRow(vec![900.0; 50]),
                total_area_px: None,
            },
            area_weighted: true,
            description: "b1",
            opts: &opts,
        },
    );
    for k in ["mean", "std", "median", "percentile_2", "percentile_98", "unique"] {
        let a = st_cov[k].as_f64().unwrap();
        let b = st_cov_gen[k].as_f64().unwrap();
        assert!((a - b).abs() <= 1e-6 * a.abs().max(1.0), "cov mismatch on {k}: {a} vs {b}");
    }
    assert_eq!(st_cov["histogram"], st_cov_gen["histogram"]);

    // Verify histogram upper edge pinning never drops max_v due to float rounding (Fix #5)
    let opts_h = StatsOptions {
        histogram_bins: 3,
        histogram_range: Some((0.3, 1.0)),
        ..StatsOptions::default()
    };
    let st_h1 = compute_typed_weighted_band_stats(
        &[0.3f32, 0.5, 1.0, 1.0],
        &WeightedStatsParams {
            cov: &[1.0; 4],
            win_w: 4,
            win_h: 1,
            geom: WeightedGeom::Polygon {
                area_model: &PixelAreaModel::Constant(1.0),
                total_area_px: None,
            },
            area_weighted: false,
            description: "b1",
            opts: &opts_h,
        },
    );
    let h1_sum: f64 = st_h1["histogram"][0]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .sum();
    assert_eq!(h1_sum, 4.0, "max_v=1.0 dropped from histogram: {:?}", st_h1["histogram"]);

    let st_h2 = compute_typed_weighted_band_stats(
        &[-4.440528e-8_f32, 27.136889_f32],
        &WeightedStatsParams {
            cov: &[1.0; 2],
            win_w: 2,
            win_h: 1,
            geom: WeightedGeom::Polygon {
                area_model: &PixelAreaModel::Constant(1.0),
                total_area_px: None,
            },
            area_weighted: false,
            description: "b1",
            opts: &opts,
        },
    );
    let h2_sum: f64 = st_h2["histogram"][0]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .sum();
    assert_eq!(h2_sum, 2.0, "max_v dropped on default 10 bins: {:?}", st_h2["histogram"]);

    keys.clear();
}

#[test]
fn exact_coverage_ignores_non_finite_projected_ring_vertices_without_scanline_bleed() {
    // A 4x4 square [2..6, 2..6] with an injected (NaN, NaN) vertex (simulating a pole/out-of-domain vertex)
    let poly = vec![vec![
        (2.0, 2.0),
        (f64::NAN, f64::NAN),
        (6.0, 2.0),
        (6.0, 6.0),
        (2.0, 6.0),
    ]];
    assert!((ring_area_px(&poly[0]) - 16.0).abs() < 1e-12);
    let cov = rasterize_exact_coverage(&[poly], &[], &[], 0, 0, 10, 10);
    let sum: f64 = cov.iter().sum();
    assert!((sum - 16.0).abs() < 1e-9, "expected exact 16.0 coverage without bleed, got {sum}");
    // Pixels to the right of col 6 must remain 0.0 (no unmatched run_delta bleed)
    assert_eq!(cov[3 * 10 + 8], 0.0);
}

#[test]
fn multipoint_on_window_edges_is_not_dropped() {
    // MultiPoint whose extrema sit directly on the window corners (0, 10), (5, 5), (10, 0),
    // plus one strictly outside point (10.5, 5.0) that must still be excluded.
    let pts = [(0.0, 10.0), (5.0, 5.0), (10.0, 0.0), (10.5, 5.0)];
    let cov = rasterize_exact_coverage(&[], &[], &pts, 0, 0, 10, 10);
    assert_eq!(cov.iter().sum::<f64>(), 3.0);
    assert_eq!(cov[9 * 10], 1.0); // (0, 10) -> bottom-left cell (0, 9)
    assert_eq!(cov[5 * 10 + 5], 1.0); // (5, 5) -> center cell (5, 5)
    assert_eq!(cov[9], 1.0); // (10, 0) -> top-right cell (9, 0)
}

#[test]
fn weighted_reducers_all_nan_zero_weight_single_pixel_and_f64_precision() {
    let opts = StatsOptions {
        percentiles: vec![0.0, 25.0, 50.0, 75.0, 100.0],
        ..Default::default()
    };

    // 1. All-NaN pixels across Polygon, Line, and Point geometry kinds.
    let nan_px = [f32::NAN; 4];
    let full_cov = [1.0; 4];
    let poly_nan = compute_typed_weighted_band_stats(
        &nan_px,
        &WeightedStatsParams {
            cov: &full_cov,
            win_w: 2,
            win_h: 2,
            geom: WeightedGeom::Polygon {
                area_model: &PixelAreaModel::Constant(100.0),
                total_area_px: Some(4.0),
            },
            area_weighted: true,
            description: "b1",
            opts: &opts,
        },
    );
    assert!(poly_nan["min"].is_null());
    assert!(poly_nan["mean"].is_null());
    assert_eq!(poly_nan["valid_pixels"].as_f64().unwrap(), 0.0);
    assert_eq!(poly_nan["masked_pixels"].as_f64().unwrap(), 4.0);
    assert_eq!(poly_nan["area"].as_f64().unwrap(), 0.0);

    let line_nan = compute_typed_weighted_band_stats(
        &nan_px,
        &WeightedStatsParams {
            cov: &full_cov,
            win_w: 2,
            win_h: 2,
            geom: WeightedGeom::Line {
                line_len_m: &[10.0; 4],
            },
            area_weighted: true,
            description: "b1",
            opts: &opts,
        },
    );
    assert!(line_nan["area"].is_null());
    assert_eq!(line_nan["length"].as_f64().unwrap(), 0.0);

    // 2. All-zero coverage weights -> empty stats even with finite pixels.
    let zero_cov = compute_typed_weighted_band_stats(
        &[10.0f32, 20.0, 30.0, 40.0],
        &WeightedStatsParams {
            cov: &[0.0; 4],
            win_w: 2,
            win_h: 2,
            geom: WeightedGeom::Polygon {
                area_model: &PixelAreaModel::Constant(100.0),
                total_area_px: None,
            },
            area_weighted: true,
            description: "b1",
            opts: &opts,
        },
    );
    assert!(zero_cov["min"].is_null());
    assert_eq!(zero_cov["count"].as_f64().unwrap(), 0.0);
    assert_eq!(zero_cov["valid_pixels"].as_f64().unwrap(), 0.0);

    // 3. Single-pixel f64 raster with fractional coverage.
    let single_f64 = compute_typed_weighted_f64_band_stats(
        &[1_000_000_000_001.0f64],
        &WeightedStatsParams {
            cov: &[0.25],
            win_w: 1,
            win_h: 1,
            geom: WeightedGeom::Polygon {
                area_model: &PixelAreaModel::Constant(400.0),
                total_area_px: Some(0.25),
            },
            area_weighted: true,
            description: "id64",
            opts: &opts,
        },
    );
    assert_eq!(single_f64["min"].as_f64().unwrap(), 1_000_000_000_001.0);
    assert_eq!(single_f64["mean"].as_f64().unwrap(), 1_000_000_000_001.0);
    assert_eq!(single_f64["std"].as_f64().unwrap(), 0.0);
    assert_eq!(single_f64["count"].as_f64().unwrap(), 0.25);
    assert_eq!(single_f64["area"].as_f64().unwrap(), 100.0);
    assert_eq!(single_f64["valid_percent"].as_f64().unwrap(), 100.0);

    // 4. f64 categorical stats with category_areas preserves >24-bit integer keys.
    let cat_opts = StatsOptions {
        categorical: true,
        ..Default::default()
    };
    let cat_f64 = compute_typed_weighted_f64_band_stats(
        &[1_000_000_000_001.0, 1_000_000_000_003.0],
        &WeightedStatsParams {
            cov: &[0.5, 1.0],
            win_w: 2,
            win_h: 1,
            geom: WeightedGeom::Polygon {
                area_model: &PixelAreaModel::Constant(100.0),
                total_area_px: Some(1.5),
            },
            area_weighted: true,
            description: "cat64",
            opts: &cat_opts,
        },
    );
    assert_eq!(cat_f64["categories"]["1000000000001"].as_f64().unwrap(), 0.5);
    assert_eq!(cat_f64["categories"]["1000000000003"].as_f64().unwrap(), 1.0);
    assert_eq!(cat_f64["category_areas"]["1000000000001"].as_f64().unwrap(), 50.0);
    assert_eq!(cat_f64["category_areas"]["1000000000003"].as_f64().unwrap(), 100.0);
    assert_eq!(cat_f64["majority"].as_f64().unwrap(), 1_000_000_000_003.0);
    assert_eq!(cat_f64["minority"].as_f64().unwrap(), 1_000_000_000_001.0);
}

#[test]
fn streaming_zonal_acc_and_valid_percent_snapping_edge_cases() {
    // 1. Empty / all-NaN StreamingZonalAcc
    let mut acc = StreamingZonalAcc::default();
    acc.push(f64::NAN, 1.0, 1.0, 100.0, true);
    acc.push_masked(1, 1);
    let empty = acc.finalize_json(ZonalGeomKind::Polygon, Some(2.0), "t0");
    assert!(empty["min"].is_null());
    assert_eq!(empty["valid_pixels"], 0);
    assert_eq!(empty["masked_pixels"].as_f64().unwrap(), 2.0);
    assert_eq!(empty["area"].as_f64().unwrap(), 0.0);
    assert_eq!(empty["description"], "t0");

    let empty_pt = acc.finalize_json(ZonalGeomKind::Point, None, "");
    assert!(empty_pt["area"].is_null());
    assert!(empty_pt.get("description").is_none());

    // 2. reset() clears state; weighted mean & std match exact weighted formula.
    acc.reset();
    acc.push(10.0, 0.25, 0.25, 25.0, true);
    acc.push(30.0, 0.75, 0.75, 75.0, true);
    let res = acc.finalize_json(ZonalGeomKind::Polygon, Some(1.0), "t1");
    // mean = 0.25*10 + 0.75*30 = 25.0; var = 0.25*(15^2) + 0.75*(5^2) = 75.0; std = sqrt(75)
    assert!((res["mean"].as_f64().unwrap() - 25.0).abs() < 1e-12);
    assert!((res["std"].as_f64().unwrap() - 75.0f64.sqrt()).abs() < 1e-12);
    assert_eq!(res["min"].as_f64().unwrap(), 10.0);
    assert_eq!(res["max"].as_f64().unwrap(), 30.0);
    assert_eq!(res["area"].as_f64().unwrap(), 100.0);
    assert_eq!(res["valid_percent"].as_f64().unwrap(), 100.0);

    // 3. Sub-pixel fallback when all pixels have in_pixel_set = false.
    acc.reset();
    acc.push(7.0, 1e-8, 1e-8, 1e-6, false);
    let tiny = acc.finalize_json(ZonalGeomKind::Polygon, None, "tiny");
    assert_eq!(tiny["min"].as_f64().unwrap(), 7.0);
    assert_eq!(tiny["valid_pixels"].as_f64().unwrap(), 1.0);

    // 4. weighted_valid_percent_and_masked drift-snapping vs partial coverage vs None total_area.
    assert_eq!(
        weighted_valid_percent_and_masked(9.999_999, 10, 0, Some(10.0)),
        (100.0, 0.0)
    );
    let (vp, mp) = weighted_valid_percent_and_masked(5.0, 5, 5, Some(10.0));
    assert!((vp - 50.0).abs() < 1e-12 && (mp - 5.0).abs() < 1e-12);
    assert_eq!(weighted_valid_percent_and_masked(0.0, 0, 0, None), (0.0, 0.0));
    assert_eq!(weighted_valid_percent_and_masked(3.0, 3, 1, None), (75.0, 1.0));
}

#[test]
fn nonfinite_line_cell_edge_propagates_error() {
    let line = vec![(0.0, 0.5), (2.0, 0.5)];
    let err = crate::coverage::rasterize_line_geodesic_lengths_m_with(
        &[line],
        0,
        0,
        2,
        1,
        |px, py| {
            if (px - 1.0).abs() < 1e-9 {
                (f64::NAN, f64::NAN)
            } else {
                (px * 0.01, py * 0.01)
            }
        },
    )
    .expect_err("non-finite cell-edge coordinate must propagate an error");
    assert!(
        matches!(err, crate::ZonalError::InvalidGeometry(_)),
        "expected InvalidGeometry, got {err:?}"
    );
}

#[test]
fn line_plus_disjoint_point_geometry_collection_gives_point_zero_length_weight() {
    // 4x1 grid in EPSG:4326 ([0..4] x [0..1]).
    // Line crosses cells 0 and 1 (value = 10.0), disjoint Point sits in cell 3 (value = 9999.0).
    let gc = serde_json::json!({
        "type": "GeometryCollection",
        "geometries": [
            { "type": "LineString", "coordinates": [[0.0, 0.5], [2.0, 0.5]] },
            { "type": "Point", "coordinates": [3.5, 0.5] }
        ]
    });
    let (pm, _) = crate::PolygonMask::from_geojson(&gc).unwrap();
    let pixels = [10.0_f32, 10.0, 50.0, 9999.0];
    let opts = StatsOptions {
        area_weighted: true,
        percentiles: vec![0.0, 50.0, 100.0],
        ..Default::default()
    };
    let out = compute_exact_grid_polygon_stats(
        &[("b1", "b1", &pixels)],
        [0.0, 0.0, 4.0, 1.0],
        4,
        1,
        &pm,
        &opts,
    )
    .unwrap();
    let b1 = &out["b1"];
    assert!(
        (b1["mean"].as_f64().unwrap() - 10.0).abs() < 1e-9,
        "disjoint point must have 0.0 length weight, got mean={}",
        b1["mean"]
    );
    assert!(
        b1["std"].as_f64().unwrap().abs() < 1e-9,
        "disjoint point must not affect length-weighted std, got std={}",
        b1["std"]
    );
    assert!(
        (b1["median"].as_f64().unwrap() - 10.0).abs() < 1e-9,
        "disjoint point must not affect length-weighted median, got median={}",
        b1["median"]
    );
    assert!(
        (b1["percentile_100"].as_f64().unwrap() - 10.0).abs() < 1e-9,
        "disjoint point must not affect length-weighted p100, got p100={}",
        b1["percentile_100"]
    );
}

#[test]
fn weighted_stats_params_typed_geometry_matches_reducers() {
    let cov = [0.5_f64, 1.0];
    let area_model = PixelAreaModel::Constant(100.0);
    let opts = StatsOptions::default();
    let params = WeightedStatsParams {
        cov: &cov,
        win_w: 2,
        win_h: 1,
        geom: WeightedGeom::Polygon {
            area_model: &area_model,
            total_area_px: Some(1.5),
        },
        area_weighted: true,
        description: "b1",
        opts: &opts,
    };
    assert_eq!(
        compute_weighted_band_stats_with_params(&[10.0_f32, 20.0], &params),
        compute_typed_weighted_band_stats(&[10.0_f32, 20.0], &params),
    );

    let line_len_m = [25.0_f64, 75.0];
    let line_stats = compute_weighted_f64_band_stats_with_params(
        &[10.0_f64, 50.0],
        &WeightedStatsParams {
            cov: &[1.0, 1.0],
            win_w: 2,
            win_h: 1,
            geom: WeightedGeom::Line {
                line_len_m: &line_len_m,
            },
            area_weighted: true,
            description: "b1",
            opts: &opts,
        },
    );
    assert!((line_stats["mean"].as_f64().unwrap() - 40.0).abs() < 1e-9);
    assert!((line_stats["length"].as_f64().unwrap() - 100.0).abs() < 1e-9);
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

#[test]
fn streaming_zonal_acc_is_order_independent_at_large_offset() {
    let a = (1u64 << 53) as f64;
    for order in [[a, a + 2.0], [a + 2.0, a]] {
        let mut acc = StreamingZonalAcc::new();
        for v in order {
            acc.push(v, 1.0, 1.0, 1.0, true);
        }
        let json = acc.finalize_json(ZonalGeomKind::Polygon, None, "b1");
        assert_eq!(json["mean"].as_f64(), Some(a + 1.0));
        assert_eq!(json["std"].as_f64(), Some(1.0));
    }
}
