use super::*;
use crate::ExprProgram;
use cogzilla_proj::CrsModel;
use cogzilla_raster::Affine2D;
use cogzilla_zonal::{
    AreaWeights, Coverage, Grid, GridKind, StatsFlavor, Window, ZonalWeights, cell_areas_in_crs,
    ec_affine, weighted_stats,
};

fn const_area(area_m2: f64) -> CellAreas {
    let grid = Grid::new(
        ec_affine(&Affine2D {
            a: area_m2,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            e: -1.0,
            f: 0.0,
        }),
        1024,
        1024,
        GridKind::Planar,
    )
    .unwrap();
    CellAreas::equal_area(&grid, 1.0).unwrap()
}

fn per_row_area(win_w: usize, win_h: usize) -> CellAreas {
    let grid = Grid::new(
        ec_affine(&Affine2D {
            a: 0.1,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            e: -0.1,
            f: 50.0,
        }),
        win_w.max(1) as u32,
        win_h.max(1) as u32,
        GridKind::Geographic,
    )
    .unwrap();
    CellAreas::geographic(&grid, Window::new(0, 0, win_w, win_h))
}

fn lattice_area(win_w: usize, win_h: usize) -> CellAreas {
    let grid = Grid::new(
        ec_affine(&Affine2D {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            e: -1.0,
            f: 10.0,
        }),
        win_w.max(1) as u32,
        win_h.max(1) as u32,
        GridKind::Planar,
    )
    .unwrap();
    CellAreas::from_mapping(&grid, Window::new(0, 0, win_w, win_h), |x, y| {
        (x + 0.1 * x * x, y)
    })
}

#[allow(clippy::too_many_arguments)]
fn cpu_weighted_json(
    pixels: &[f32],
    cov: &[f64],
    win_w: usize,
    win_h: usize,
    area_model: &CellAreas,
    total_area_px: Option<f64>,
    desc: &str,
    opts: &StatsOptions,
) -> serde_json::Value {
    let cov_obj = Coverage::new(Window::new(0, 0, win_w, win_h), cov.to_vec()).unwrap();
    let core = opts.zonal_core();
    let stats = weighted_stats(
        pixels,
        &cov_obj,
        ZonalWeights::Polygon {
            areas: AreaWeights::Cells(area_model),
            total_area_px,
        },
        &core,
    )
    .unwrap();
    BandStats::from_engine(stats, desc, StatsFlavor::Zonal, &core, opts.hist_dtype).to_json()
}

fn sample_gpu_stats() -> ReducedWeightedBandStats {
    ReducedWeightedBandStats {
        valid_pixels: 4,
        masked_pixels: 2,
        count_cov: 3.5,
        sum_cov: 85.0,
        w_total: 3.5,
        area_valid_m2: 1.75,
        min: 10.0,
        max: 40.0,
        mean: 24.285_714_285_714_285,
        std: 10.5,
        median: 25.0,
        majority: 20.0,
        minority: 40.0,
        unique_bins: 4,
        percentiles: vec![(2.0, 10.5), (98.0, 39.5)],
        hist_counts: vec![1.0, 1.5, 0.5, 0.5],
        hist_edges: vec![10.0, 17.5, 25.0, 32.5, 40.0],
    }
}

fn test_gpu_backend() -> Option<std::sync::Arc<GpuBackend>> {
    if let Some(gpu) = GpuBackend::try_init(0) {
        return Some(gpu);
    }
    #[cfg(not(all(feature = "gpu", not(target_arch = "wasm32"))))]
    {
        Some(std::sync::Arc::new(GpuBackend::default()))
    }
    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    {
        None
    }
}

// -------------------------------------------------------------------------
// prepare_gpu_zonal_weights
// -------------------------------------------------------------------------

#[test]
fn prepare_weights_constant_positive_area_normalizes_to_ones() {
    let cov = vec![0.0, 0.25, 0.5, 1.0];
    let opts = StatsOptions::default();
    let w = prepare_gpu_zonal_weights(&cov, 2, &const_area(125.0), &opts)
        .expect("Constant area model should be eligible");
    assert_eq!(w.area_scale, 125.0);
    assert_eq!(w.row_areas, vec![1.0f32, 1.0f32]);
    assert_eq!(w.cov_f32, vec![0.0f32, 0.25, 0.5, 1.0]);
    assert_eq!(w.pcts, vec![2.0, 98.0]);
}

#[test]
fn prepare_weights_constant_small_area_normalizes_to_ones() {
    let cov = vec![0.5, 1.0];
    let opts = StatsOptions::default();

    let w_small = prepare_gpu_zonal_weights(&cov, 2, &const_area(1e-6), &opts)
        .expect("small positive constant area should return Some");
    assert!((w_small.area_scale - 1e-6).abs() < 1e-18);
    assert_eq!(w_small.row_areas, vec![1.0f32, 1.0f32]);
}

#[test]
fn prepare_weights_per_row_normalizes_by_max_and_checks_length() {
    let cov = vec![1.0; 8];
    let opts = StatsOptions::default();
    let areas = per_row_area(2, 4);
    let rows = match areas.view() {
        CellAreasView::PerRow(r) => r.to_vec(),
        other => panic!("expected PerRow, got {other:?}"),
    };
    let max_a = rows.iter().copied().fold(0.0_f64, f64::max);

    let w = prepare_gpu_zonal_weights(&cov, 4, &areas, &opts)
        .expect("matching PerRow length should be eligible");
    assert_eq!(w.area_scale, max_a);
    let expected: Vec<f32> = rows.iter().map(|&a| (a / max_a) as f32).collect();
    assert_eq!(w.row_areas, expected);

    // Mismatched row count must be rejected.
    assert!(prepare_gpu_zonal_weights(&cov, 3, &areas, &opts).is_none());
}

#[test]
fn prepare_weights_rejects_unsupported_area_models() {
    let cov = vec![1.0; 4];
    let opts = StatsOptions::default();

    let lattice = lattice_area(2, 2);
    assert!(matches!(lattice.view(), CellAreasView::Lattice { .. }));
    assert!(prepare_gpu_zonal_weights(&cov, 2, &lattice, &opts).is_none());
}

#[test]
fn prepare_weights_percentiles_default_and_custom() {
    let cov = vec![1.0; 4];
    let area = const_area(10.0);

    let empty_pcts = StatsOptions {
        percentiles: vec![],
        ..StatsOptions::default()
    };
    let w_default = prepare_gpu_zonal_weights(&cov, 2, &area, &empty_pcts).unwrap();
    assert_eq!(w_default.pcts, vec![2.0, 98.0]);

    let custom_pcts = StatsOptions {
        percentiles: vec![5.0, 25.0, 75.0, 95.0],
        ..StatsOptions::default()
    };
    let w_custom = prepare_gpu_zonal_weights(&cov, 2, &area, &custom_pcts).unwrap();
    assert_eq!(w_custom.pcts, vec![5.0, 25.0, 75.0, 95.0]);
}

#[test]
fn prepare_weights_parallel_cov_f32_conversion_matches_scalar() {
    // Exceeds the 256*256 parallel threshold with a non-multiple-of-threads remainder.
    let n = 256 * 256 + 37;
    let cov: Vec<f64> = (0..n).map(|i| ((i % 1000) as f64) / 999.0).collect();
    let opts = StatsOptions::default();

    let w = prepare_gpu_zonal_weights(&cov, 256, &const_area(10.0), &opts)
        .expect("large cov buffer should succeed");
    assert_eq!(w.cov_f32.len(), n);
    for (i, (&got, &src)) in w.cov_f32.iter().zip(cov.iter()).enumerate() {
        assert_eq!(got, src as f32, "mismatch at index {i}");
    }
}

#[test]
fn prepare_weights_with_built_geographic_and_projected_crs_models() {
    let opts = StatsOptions::default();
    let cov = vec![1.0; 16];

    // Geographic EPSG:4326 spanning 0°..40°N: cell area shrinks with latitude -> PerRow.
    let geo_affine = Affine2D {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 0.0,
        e: -10.0,
        f: 40.0,
    };
    let geo_grid = Grid::new(ec_affine(&geo_affine), 4, 4, GridKind::Geographic).unwrap();
    let geo_model = cell_areas_in_crs(&CrsModel::WGS84, &geo_grid, Window::new(0, 0, 4, 4));
    assert!(matches!(geo_model.view(), CellAreasView::PerRow(_)));
    let w_geo = prepare_gpu_zonal_weights(&cov, 4, &geo_model, &opts)
        .expect("Geographic PerRow model should be eligible");
    assert_eq!(w_geo.row_areas.len(), 4);
    assert!(w_geo.area_scale > 0.0);
    // Southernmost row (closest to equator) has the largest area -> normalized to 1.0.
    assert!((w_geo.row_areas[3] - 1.0).abs() < 1e-6);
    assert!(w_geo.row_areas[0] < w_geo.row_areas[3]);

    // Small UTM window (10 m pixels): constant area -> Constant.
    let utm_affine = Affine2D {
        a: 10.0,
        b: 0.0,
        c: 500_000.0,
        d: 0.0,
        e: -10.0,
        f: 4_500_000.0,
    };
    let utm_crs = CrsModel::from_epsg(32632).expect("UTM 32N should resolve");
    let utm_grid = Grid::new(ec_affine(&utm_affine), 4, 4, GridKind::Planar).unwrap();
    let utm_model = cell_areas_in_crs(&utm_crs, &utm_grid, Window::new(0, 0, 4, 4));
    let w_utm = prepare_gpu_zonal_weights(&cov, 4, &utm_model, &opts)
        .expect("small UTM model should be eligible");
    assert_eq!(w_utm.row_areas.len(), 4);
    assert!((w_utm.area_scale - 100.0).abs() < 0.5);
    assert!(w_utm.row_areas.iter().all(|&r| (r - 1.0).abs() < 1e-5));
}

// -------------------------------------------------------------------------
// weighted_gpu_stats_to_json
// -------------------------------------------------------------------------

#[test]
fn stats_to_json_with_values_recomputes_histogram_and_formats_all_fields() {
    let mut gs = sample_gpu_stats();
    // Near-integer count should snap cleanly via `snap_near_int`.
    gs.count_cov = 3.999_999_999_9;
    let opts = StatsOptions {
        histogram_bins: 4,
        percentiles: vec![2.0, 98.0],
        ..StatsOptions::default()
    };
    let values = [10.0f32, 20.0, 30.0, 40.0, f32::NAN, 99.0];
    let cov = [1.0, 1.0, 1.0, 1.0, 1.0, 0.0];

    let json = weighted_gpu_stats_to_json(
        &gs,
        WeightedGpuStatsFormat {
            area_scale: 100.0,
            total_poly_area_px: Some(6.0),
            description: "band_1",
            opts: &opts,
            dtype: HistDtype::Float32,
            source: HistogramSource::Band(&values),
            cov: &cov,
        },
    );

    assert_eq!(json["min"].as_f64().unwrap(), 10.0);
    assert_eq!(json["max"].as_f64().unwrap(), 40.0);
    assert!((json["mean"].as_f64().unwrap() - gs.mean).abs() < 1e-12);
    assert_eq!(json["std"].as_f64().unwrap(), 10.5);
    assert_eq!(json["sum"].as_f64().unwrap(), 85.0);
    assert_eq!(json["count"].as_f64().unwrap(), 4.0);
    assert_eq!(json["median"].as_f64().unwrap(), 25.0);
    assert_eq!(json["majority"].as_f64().unwrap(), 20.0);
    assert_eq!(json["minority"].as_f64().unwrap(), 40.0);
    assert_eq!(json["unique"].as_f64().unwrap(), 4.0);
    assert_eq!(json["valid_pixels"].as_f64().unwrap(), 4.0);
    assert_eq!(json["percentile_2"].as_f64().unwrap(), 10.5);
    assert_eq!(json["percentile_98"].as_f64().unwrap(), 39.5);
    assert_eq!(json["area"].as_f64().unwrap(), 175.0);
    assert_eq!(json["description"].as_str().unwrap(), "band_1");
    assert!(json.get("categories").is_none());
    assert!(json.get("category_areas").is_none());
    assert!(json.get("length").is_none());

    let (expected_vp, expected_mp) = weighted_valid_percent_and_masked(
        gs.count_cov,
        gs.valid_pixels,
        gs.masked_pixels,
        Some(6.0),
    );
    assert!((json["valid_percent"].as_f64().unwrap() - expected_vp).abs() < 1e-12);
    assert!((json["masked_pixels"].as_f64().unwrap() - expected_mp).abs() < 1e-12);

    // Histogram recomputed from `(values, cov)`: NaN and zero-cov pixels excluded.
    let hist = json["histogram"].as_array().unwrap();
    let counts: Vec<f64> = hist[0]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let edges: Vec<f64> = hist[1]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    assert_eq!(edges.len(), 5);
    assert_eq!(counts.len(), 4);
    assert!((counts.iter().sum::<f64>() - 4.0).abs() < 1e-12);
}

#[test]
fn stats_to_json_without_values_uses_gpu_hist_counts_and_omits_empty_description() {
    let gs = sample_gpu_stats();
    let opts = StatsOptions {
        histogram_bins: 4,
        ..StatsOptions::default()
    };

    let json = weighted_gpu_stats_to_json(
        &gs,
        WeightedGpuStatsFormat {
            area_scale: 10.0,
            total_poly_area_px: None,
            description: "",
            opts: &opts,
            dtype: HistDtype::Float32,
            source: HistogramSource::Expression(&ExprProgram::compile("b1").unwrap(), &[]),
            cov: &[],
        },
    );

    assert!(json.get("description").is_none());
    assert_eq!(json["area"].as_f64().unwrap(), 17.5);
    assert_eq!(json["count"].as_f64().unwrap(), 3.5);
    let counts: Vec<f64> = json["histogram"][0]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    assert_eq!(counts, gs.hist_counts);
}

#[test]
fn stats_to_json_constant_value_without_values_places_mass_in_single_bin() {
    let mut gs = sample_gpu_stats();
    gs.min = 42.0;
    gs.max = 42.0;
    gs.mean = 42.0;
    gs.std = 0.0;
    gs.median = 42.0;
    gs.majority = 42.0;
    gs.minority = 42.0;
    gs.unique_bins = 1;
    gs.count_cov = 7.25;
    gs.hist_counts = vec![]; // ignored when min == max and values is None

    let opts = StatsOptions {
        histogram_bins: 5,
        ..StatsOptions::default()
    };
    let json = weighted_gpu_stats_to_json(
        &gs,
        WeightedGpuStatsFormat {
            area_scale: 1.0,
            total_poly_area_px: None,
            description: "const",
            opts: &opts,
            dtype: HistDtype::Float32,
            source: HistogramSource::Expression(&ExprProgram::compile("b1").unwrap(), &[]),
            cov: &[],
        },
    );

    let counts: Vec<f64> = json["histogram"][0]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let edges: Vec<f64> = json["histogram"][1]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    assert_eq!(counts.len(), edges.len() - 1);
    let expected_bin = bin_of(&edges, 42.0).expect("42.0 must fall in a bin");
    for (idx, &c) in counts.iter().enumerate() {
        if idx == expected_bin {
            assert_eq!(c, 7.25);
        } else {
            assert_eq!(c, 0.0);
        }
    }
}

#[test]
fn stats_to_json_zero_valid_all_masked() {
    let gs = ReducedWeightedBandStats {
        valid_pixels: 0,
        masked_pixels: 8,
        count_cov: 0.0,
        sum_cov: 0.0,
        w_total: 0.0,
        area_valid_m2: 0.0,
        min: 0.0,
        max: 0.0,
        mean: 0.0,
        std: 0.0,
        median: 0.0,
        majority: 0.0,
        minority: 0.0,
        unique_bins: 0,
        percentiles: vec![],
        hist_counts: vec![0.0; 4],
        hist_edges: vec![0.0, 0.25, 0.5, 0.75, 1.0],
    };
    let opts = StatsOptions {
        histogram_bins: 4,
        ..StatsOptions::default()
    };
    let json = weighted_gpu_stats_to_json(
        &gs,
        WeightedGpuStatsFormat {
            area_scale: 50.0,
            total_poly_area_px: Some(8.0),
            description: "empty",
            opts: &opts,
            dtype: HistDtype::Float32,
            source: HistogramSource::Band(&[f32::NAN; 8]),
            cov: &[1.0; 8],
        },
    );
    assert_eq!(json["valid_pixels"].as_f64().unwrap(), 0.0);
    assert_eq!(json["masked_pixels"].as_f64().unwrap(), 8.0);
    assert_eq!(json["valid_percent"].as_f64().unwrap(), 0.0);
    assert_eq!(json["count"].as_f64().unwrap(), 0.0);
    assert_eq!(json["area"].as_f64().unwrap(), 0.0);
    let counts: Vec<f64> = json["histogram"][0]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    assert!(counts.iter().all(|&c| c == 0.0));
}

// -------------------------------------------------------------------------
// try_gpu_weighted_polygon_bands & try_gpu_weighted_polygon_exprs guards
// -------------------------------------------------------------------------

#[test]
fn explicit_categories_require_cpu_even_without_categorical_flag() {
    let mut opts = StatsOptions {
        categorical: false,
        categories: Some(vec![2.0, 1.0]),
        ..StatsOptions::default()
    };
    assert!(!supports_gpu_histogram(&opts));
    opts.categories = Some(vec![]);
    assert!(supports_gpu_histogram(&opts));
}

#[test]
fn bands_early_none_guards() {
    let Some(gpu) = test_gpu_backend() else {
        return;
    };
    let vals = vec![1.0f32, 2.0, 3.0, 4.0];
    let cov = vec![1.0; 4];
    let area = const_area(10.0);
    let bands = [("b1", vals.as_slice())];

    // categorical == true -> None
    let cat_opts = StatsOptions {
        categorical: true,
        ..StatsOptions::default()
    };
    assert!(
        try_gpu_weighted_polygon_bands(&gpu, &bands, &cov, 2, 2, &area, None, &cat_opts).is_none()
    );

    // explicit histogram_edges -> None
    let edges_opts = StatsOptions {
        histogram_edges: Some(vec![0.0, 2.5, 5.0]),
        ..StatsOptions::default()
    };
    assert!(
        try_gpu_weighted_polygon_bands(&gpu, &bands, &cov, 2, 2, &area, None, &edges_opts)
            .is_none()
    );

    // empty bands -> None
    let default_opts = StatsOptions::default();
    assert!(
        try_gpu_weighted_polygon_bands(&gpu, &[], &cov, 2, 2, &area, None, &default_opts).is_none()
    );

    // unsupported area model -> None
    let unsupported = lattice_area(2, 2);
    assert!(
        try_gpu_weighted_polygon_bands(&gpu, &bands, &cov, 2, 2, &unsupported, None, &default_opts)
            .is_none()
    );

    // PerRow length mismatch -> None
    let bad_rows = per_row_area(2, 1);
    assert!(
        try_gpu_weighted_polygon_bands(&gpu, &bands, &cov, 2, 2, &bad_rows, None, &default_opts)
            .is_none()
    );

    // All-masked (zero coverage) -> None (even on large windows)
    let zero_cov = vec![0.0; 4];
    assert!(
        try_gpu_weighted_polygon_bands(&gpu, &bands, &zero_cov, 2, 2, &area, None, &default_opts)
            .is_none()
    );
}

#[test]
fn exprs_early_none_guards() {
    let Some(gpu) = test_gpu_backend() else {
        return;
    };
    let band_bufs = vec![(1u16, vec![1.0f32; 4]), (2u16, vec![2.0f32; 4])];
    let cov = vec![1.0; 4];
    let area = const_area(10.0);
    let prog = ExprProgram::compile("b1 + b2").expect("valid expr");
    let exprs = vec![("b1 + b2".to_string(), prog)];
    let default_opts = StatsOptions::default();
    fn make_params<'a>(
        cov: &'a [f64],
        opts: &'a StatsOptions,
        area_model: &'a CellAreas,
    ) -> GpuWeightedExprParams<'a> {
        GpuWeightedExprParams {
            cov,
            win_w: 2,
            win_h: 2,
            area_model,
            total_poly_area_px: None,
            opts,
            band_dtype: HistDtype::Float32,
        }
    }

    // categorical == true -> None
    let cat_opts = StatsOptions {
        categorical: true,
        ..StatsOptions::default()
    };
    assert!(
        try_gpu_weighted_polygon_exprs(
            &gpu,
            &band_bufs,
            &exprs,
            &make_params(&cov, &cat_opts, &area)
        )
        .is_none()
    );

    // explicit histogram_edges -> None
    let edges_opts = StatsOptions {
        histogram_edges: Some(vec![0.0, 5.0]),
        ..StatsOptions::default()
    };
    assert!(
        try_gpu_weighted_polygon_exprs(
            &gpu,
            &band_bufs,
            &exprs,
            &make_params(&cov, &edges_opts, &area)
        )
        .is_none()
    );

    // empty exprs -> None
    assert!(
        try_gpu_weighted_polygon_exprs(
            &gpu,
            &band_bufs,
            &[],
            &make_params(&cov, &default_opts, &area)
        )
        .is_none()
    );

    // empty band_bufs -> None
    assert!(
        try_gpu_weighted_polygon_exprs(&gpu, &[], &exprs, &make_params(&cov, &default_opts, &area))
            .is_none()
    );

    // > 8 band_bufs -> None
    let nine_bands: Vec<(u16, Vec<f32>)> = (1..=9).map(|b| (b, vec![1.0f32; 4])).collect();
    assert!(
        try_gpu_weighted_polygon_exprs(
            &gpu,
            &nine_bands,
            &exprs,
            &make_params(&cov, &default_opts, &area)
        )
        .is_none()
    );

    // expression containing `where(...)` -> None
    let where_prog = ExprProgram::compile("where(b1 > 0, b1, b2)").expect("valid where expr");
    assert!(where_prog.contains_where());
    let where_exprs = vec![("where".to_string(), where_prog)];
    assert!(
        try_gpu_weighted_polygon_exprs(
            &gpu,
            &band_bufs,
            &where_exprs,
            &make_params(&cov, &default_opts, &area)
        )
        .is_none()
    );

    // expression referencing missing band b3 -> None
    let missing_prog = ExprProgram::compile("b1 + b3").expect("valid expr");
    let missing_exprs = vec![("b1 + b3".to_string(), missing_prog)];
    assert!(
        try_gpu_weighted_polygon_exprs(
            &gpu,
            &band_bufs,
            &missing_exprs,
            &make_params(&cov, &default_opts, &area)
        )
        .is_none()
    );

    // unsupported area model -> None
    let unsupported = lattice_area(2, 2);
    assert!(
        try_gpu_weighted_polygon_exprs(
            &gpu,
            &band_bufs,
            &exprs,
            &make_params(&cov, &default_opts, &unsupported)
        )
        .is_none()
    );
}

// -------------------------------------------------------------------------
// GPU-vs-CPU parity (runs when a real GPU adapter is available; skips cleanly otherwise)
// -------------------------------------------------------------------------

#[test]
fn gpu_bands_parity_with_cpu_weighted_stats() {
    let Some(gpu) = GpuBackend::try_init(0) else {
        return;
    };

    // 512x512 exceeds both discrete (256^2) and unified-memory (512^2) GPU thresholds.
    let win_w = 512usize;
    let win_h = 512usize;
    let n = win_w * win_h;

    let mut b1 = Vec::with_capacity(n);
    let mut b2 = Vec::with_capacity(n);
    let mut cov = Vec::with_capacity(n);
    for r in 0..win_h {
        for c in 0..win_w {
            let idx = r * win_w + c;
            let v1 = if idx.is_multiple_of(37) {
                f32::NAN
            } else {
                ((idx % 200) as f32) * 0.5 + 10.0
            };
            let v2 = if idx.is_multiple_of(53) {
                f32::NAN
            } else {
                ((idx % 100) as f32) * 1.25 - 20.0
            };
            let cv = match idx % 7 {
                0 => 0.0,
                1 => 0.25,
                2 => 0.75,
                _ => 1.0,
            };
            b1.push(v1);
            b2.push(v2);
            cov.push(cv);
        }
    }

    let area_model = per_row_area(win_w, win_h);
    let total_poly_area_px = Some(cov.iter().sum::<f64>());
    let opts = StatsOptions {
        histogram_bins: 10,
        percentiles: vec![2.0, 50.0, 98.0],
        area_weighted: true,
        ..StatsOptions::default()
    };

    let gpu_res = try_gpu_weighted_polygon_bands(
        &gpu,
        &[("b1", b1.as_slice()), ("b2", b2.as_slice())],
        &cov,
        win_w,
        win_h,
        &area_model,
        total_poly_area_px,
        &opts,
    )
    .expect("GPU weighted polygon bands should succeed on 512x512");
    assert_eq!(gpu_res.len(), 2);

    for ((desc, pixels), gpu_json) in [("b1", &b1), ("b2", &b2)].into_iter().zip(gpu_res.iter()) {
        let cpu_json = cpu_weighted_json(
            pixels,
            &cov,
            win_w,
            win_h,
            &area_model,
            total_poly_area_px,
            desc,
            &opts,
        );

        assert_eq!(gpu_json["min"], cpu_json["min"]);
        assert_eq!(gpu_json["max"], cpu_json["max"]);
        assert_eq!(gpu_json["valid_pixels"], cpu_json["valid_pixels"]);
        assert_eq!(gpu_json["masked_pixels"], cpu_json["masked_pixels"]);
        assert_eq!(gpu_json["description"], cpu_json["description"]);

        for key in ["mean", "std", "count", "sum", "area", "valid_percent"] {
            let g = gpu_json[key].as_f64().unwrap();
            let c = cpu_json[key].as_f64().unwrap();
            let tol = (c.abs() * 1e-3).max(1e-3);
            assert!(
                (g - c).abs() <= tol,
                "band {desc} field {key} mismatch: gpu={g} cpu={c} tol={tol}"
            );
        }
    }

    // All-NaN band must trigger the `valid_pixels == 0` -> `None` guard on GPU too.
    let all_nan = vec![f32::NAN; n];
    assert!(
        try_gpu_weighted_polygon_bands(
            &gpu,
            &[("nan", all_nan.as_slice())],
            &cov,
            win_w,
            win_h,
            &area_model,
            total_poly_area_px,
            &opts,
        )
        .is_none()
    );
}

#[test]
fn gpu_exprs_parity_with_cpu_weighted_stats() {
    let Some(gpu) = GpuBackend::try_init(0) else {
        return;
    };

    let win_w = 512usize;
    let win_h = 512usize;
    let n = win_w * win_h;

    // Use non-sequential band IDs (2 and 5) to exercise slot remapping in `try_gpu_weighted_polygon_exprs`.
    let b2: Vec<f32> = (0..n)
        .map(|i| {
            if i.is_multiple_of(41) {
                f32::NAN
            } else {
                ((i % 150) as f32) + 20.0
            }
        })
        .collect();
    let b5: Vec<f32> = (0..n).map(|i| ((i % 90) as f32) + 5.0).collect();
    let cov: Vec<f64> = (0..n)
        .map(|i| match i % 5 {
            0 => 0.0,
            1 => 0.5,
            _ => 1.0,
        })
        .collect();

    let area_model = const_area(25.0);
    let total_poly_area_px = Some(cov.iter().sum::<f64>());
    let opts = StatsOptions {
        histogram_bins: 10,
        percentiles: vec![2.0, 98.0],
        area_weighted: true,
        ..StatsOptions::default()
    };

    let expr_str = "(b2 - b5) / (b2 + b5)";
    let prog = ExprProgram::compile(expr_str).expect("valid expression");
    let band_bufs = vec![(2u16, b2.clone()), (5u16, b5.clone())];
    let exprs = vec![(expr_str.to_string(), prog.clone())];

    let gpu_res = try_gpu_weighted_polygon_exprs(
        &gpu,
        &band_bufs,
        &exprs,
        &GpuWeightedExprParams {
            cov: &cov,
            win_w,
            win_h,
            area_model: &area_model,
            total_poly_area_px,
            opts: &opts,
            band_dtype: HistDtype::Float32,
        },
    )
    .expect("GPU weighted polygon exprs should succeed on 512x512");
    assert_eq!(gpu_res.len(), 1);
    let gpu_json = &gpu_res[0];

    // Reference CPU evaluation of the same expression.
    let cpu_px: Vec<f32> = (0..n)
        .map(|i| {
            if cov[i] <= COV_EPS || !b2[i].is_finite() || !b5[i].is_finite() {
                f32::NAN
            } else {
                let r = prog.eval(&[b2[i], b5[i]]);
                if r.is_finite() { r } else { f32::NAN }
            }
        })
        .collect();
    let cpu_json = cpu_weighted_json(
        &cpu_px,
        &cov,
        win_w,
        win_h,
        &area_model,
        total_poly_area_px,
        expr_str,
        &opts,
    );

    assert_eq!(gpu_json["valid_pixels"], cpu_json["valid_pixels"]);
    assert_eq!(gpu_json["description"], cpu_json["description"]);
    for key in [
        "min",
        "max",
        "mean",
        "std",
        "count",
        "sum",
        "area",
        "valid_percent",
    ] {
        let g = gpu_json[key].as_f64().unwrap();
        let c = cpu_json[key].as_f64().unwrap();
        let tol = (c.abs() * 1e-3).max(1e-3);
        assert!(
            (g - c).abs() <= tol,
            "expr field {key} mismatch: gpu={g} cpu={c} tol={tol}"
        );
    }
}

#[test]
fn expression_histogram_recounts_at_rounded_cpu_edges() {
    // The nearest f32 to 0.7 lies below the GPU's f64 threshold. It is
    // exactly the lower edge of bin 7 in the CPU Float32 histogram.
    let mut gs = sample_gpu_stats();
    gs.min = 0.;
    gs.max = 1.;
    gs.hist_edges = (0..=10).map(|i| i as f64 / 10.).collect();
    gs.hist_counts = vec![1., 0., 0., 0., 0., 0., 0.5, 0., 0., 1.];
    let opts = StatsOptions {
        histogram_bins: 10,
        ..Default::default()
    };
    let prog = ExprProgram::compile("b2 * 2").unwrap();
    let bands = [(2, vec![0., 0.35, 0.5])];
    let cov = [1., 0.5, 1.];
    let result = weighted_gpu_stats_to_json(
        &gs,
        WeightedGpuStatsFormat {
            area_scale: 1.,
            total_poly_area_px: None,
            description: "b2 * 2",
            opts: &opts,
            dtype: HistDtype::Float32,
            source: HistogramSource::Expression(&prog, &bands),
            cov: &cov,
        },
    );
    let edges = opts
        .histogram_bin_edges(Some((0., 1.)), HistDtype::Float32)
        .unwrap();
    assert_eq!(edges[7], f64::from(0.7f32));
    assert_eq!(
        result["histogram"],
        serde_json::json!([[1., 0., 0., 0., 0., 0., 0., 0.5, 0., 1.], edges])
    );
}
