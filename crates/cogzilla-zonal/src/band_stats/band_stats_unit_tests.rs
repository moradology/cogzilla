use std::sync::Arc;

use cogzilla_raster::{AlignedF32Slab, BandData, SampleType};

use super::{
    BandHistogram, BandStats, BandStatsAcc, BandStatsFinalize, StatCount, StatScalar,
    StatsOptions, TileStrideWindow, TileTransformParams, compute_f32_band_stats,
    compute_f64_band_stats, compute_weighted_step_band_stats, f32_to_sortable_u32,
    quantile_linear_type7, quantile_linear_type7_f32, sort_f32_radix, sort_f64_radix,
    sortable_u32_to_f32,
};
use crate::histogram::HistDtype;

fn f32_slab(values: &[f32]) -> AlignedF32Slab {
    let mut slab = AlignedF32Slab::filled(values.len(), 0.0);
    slab.as_mut_slice().copy_from_slice(values);
    slab
}

fn finalize_default<'a>(denom_pixels: usize, opts: &'a StatsOptions) -> BandStatsFinalize<'a> {
    BandStatsFinalize {
        denom_pixels,
        unscale: false,
        scale: 1.0,
        offset: 0.0,
        nodata_override: None,
        description: "b1",
        opts,
        dtype: None,
    }
}

// -------------------------------------------------------------------------
// Unweighted vs weighted summary statistics
// -------------------------------------------------------------------------

#[test]
fn f32_unweighted_summary_statistics_match_analytical_values() {
    // Classic textbook dataset: n=8, sum=40, mean=5, var=4, std=2.
    // Sorted: [2, 4, 4, 4, 5, 5, 7, 9]; quantile_rank(8, 0.5) = 3 -> median = 4.
    let data = [7.0f32, 4.0, 2.0, 9.0, 5.0, 4.0, 5.0, 4.0];
    let stats = compute_f32_band_stats(&data, "elev", &StatsOptions::default());

    assert_eq!(stats["min"].as_f64().unwrap(), 2.0);
    assert_eq!(stats["max"].as_f64().unwrap(), 9.0);
    assert!((stats["sum"].as_f64().unwrap() - 40.0).abs() < 1e-12);
    assert!((stats["mean"].as_f64().unwrap() - 5.0).abs() < 1e-12);
    assert!((stats["std"].as_f64().unwrap() - 2.0).abs() < 1e-12);
    assert_eq!(stats["median"].as_f64().unwrap(), 4.0);
    assert_eq!(stats["majority"].as_f64().unwrap(), 4.0);
    assert_eq!(stats["minority"].as_f64().unwrap(), 2.0);
    assert_eq!(stats["unique"], 5);
    assert_eq!(stats["count"], 8);
    assert_eq!(stats["valid_pixels"], 8);
    assert_eq!(stats["masked_pixels"], 0);
    assert_eq!(stats["valid_percent"], 100.0);
    assert_eq!(stats["description"], "elev");
}

#[test]
fn f64_unweighted_preserves_precision_beyond_f32_mantissa() {
    // Values above 2^24 (16_777_216) cannot be represented distinctly in f32.
    let data = [16_777_217.0f64, 16_777_218.0, 16_777_219.0];
    let stats = compute_f64_band_stats(&data, "wide", &StatsOptions::default());

    assert_eq!(stats["min"].as_f64().unwrap(), 16_777_217.0);
    assert_eq!(stats["max"].as_f64().unwrap(), 16_777_219.0);
    assert_eq!(stats["mean"].as_f64().unwrap(), 16_777_218.0);
    assert_eq!(stats["sum"].as_f64().unwrap(), 50_331_654.0);
    assert!((stats["std"].as_f64().unwrap() - (2.0f64 / 3.0).sqrt()).abs() < 1e-12);
    assert_eq!(stats["median"].as_f64().unwrap(), 16_777_218.0);
    assert_eq!(stats["unique"], 3);
}

#[test]
fn weighted_step_summary_statistics_match_analytical_values() {
    // Weights [0.25, 0.25, 0.5] sum to 1.0 (exact in f32).
    // mean = 0.25*10 + 0.25*20 + 0.5*40 = 2.5 + 5 + 20 = 27.5
    // var  = 0.25*(17.5)^2 + 0.25*(7.5)^2 + 0.5*(12.5)^2
    //      = 76.5625 + 14.0625 + 78.125 = 168.75
    let values = [10.0, 20.0, 40.0];
    let coverage = [0.25f32, 0.25, 0.5];
    let stats =
        compute_weighted_step_band_stats(&values, &coverage, "w", &StatsOptions::default())
            .to_json();

    assert_eq!(stats["min"].as_f64().unwrap(), 10.0);
    assert_eq!(stats["max"].as_f64().unwrap(), 40.0);
    assert!((stats["count"].as_f64().unwrap() - 1.0).abs() < 1e-12);
    assert!((stats["sum"].as_f64().unwrap() - 27.5).abs() < 1e-12);
    assert!((stats["mean"].as_f64().unwrap() - 27.5).abs() < 1e-12);
    assert!((stats["std"].as_f64().unwrap() - 168.75f64.sqrt()).abs() < 1e-12);
    assert_eq!(stats["median"].as_f64().unwrap(), 20.0);
    assert_eq!(stats["unique"].as_f64().unwrap(), 3.0);
    assert_eq!(stats["valid_pixels"].as_f64().unwrap(), 3.0);
    assert_eq!(stats["masked_pixels"].as_f64().unwrap(), 0.0);
    assert_eq!(stats["valid_percent"].as_f64().unwrap(), 100.0);
}

#[test]
fn band_stats_to_json_emits_optional_zonal_fields() {
    let mut cat_areas = serde_json::Map::new();
    cat_areas.insert("1".to_string(), serde_json::json!(250.0));
    let mut stats = BandStats::empty(
        StatCount::Float(0.0),
        None,
        &StatsOptions::default(),
        HistDtype::Float64,
    );
    stats.area = Some(Some(500.0));
    stats.length = Some(42.5);
    stats.category_areas = Some(cat_areas);
    stats.histogram = BandHistogram::NumericFloat(vec![1.5, 2.5], vec![0.0, 1.0, 2.0]);
    stats.min = Some(StatScalar::F64(0.5));

    let json = stats.to_json();
    assert_eq!(json["area"], 500.0);
    assert_eq!(json["length"], 42.5);
    assert_eq!(json["category_areas"]["1"], 250.0);
    assert_eq!(json["histogram"], serde_json::json!([[1.5, 2.5], [0.0, 1.0, 2.0]]));
    assert!(json.get("description").is_none());

    // `Some(None)` explicitly serialises `"area": null`, whereas `None` omits the key.
    stats.area = Some(None);
    assert!(stats.to_json()["area"].is_null());
    stats.area = None;
    assert!(stats.to_json().get("area").is_none());
}

// -------------------------------------------------------------------------
// Percentiles
// -------------------------------------------------------------------------

#[test]
fn default_percentiles_are_p2_and_p98() {
    let data: Vec<f32> = (1..=100).map(|i| i as f32).collect();
    let stats = compute_f32_band_stats(&data, "b1", &StatsOptions::default());

    // quantile_rank(100, 0.02) = 1 -> 2.0; quantile_rank(100, 0.98) = 97 -> 98.0.
    assert_eq!(stats["percentile_2"].as_f64().unwrap(), 2.0);
    assert_eq!(stats["percentile_98"].as_f64().unwrap(), 98.0);
    assert!(stats.get("percentile_50").is_none());
}

#[test]
fn custom_and_fractional_percentiles_format_keys_and_clamp_bounds() {
    let data = [10.0f32, 20.0, 30.0, 40.0, 50.0];
    let opts = StatsOptions {
        percentiles: vec![-10.0, 0.0, 12.5, 50.0, 100.0, 150.0],
        ..Default::default()
    };
    let stats = compute_f32_band_stats(&data, "b1", &opts);

    assert_eq!(stats["percentile_-10"].as_f64().unwrap(), 10.0);
    assert_eq!(stats["percentile_0"].as_f64().unwrap(), 10.0);
    assert_eq!(stats["percentile_12.5"].as_f64().unwrap(), 10.0);
    assert_eq!(stats["percentile_50"].as_f64().unwrap(), 30.0);
    assert_eq!(stats["percentile_100"].as_f64().unwrap(), 50.0);
    assert_eq!(stats["percentile_150"].as_f64().unwrap(), 50.0);
}

#[test]
fn single_element_percentiles_all_equal_the_element() {
    let opts = StatsOptions {
        percentiles: vec![0.0, 2.0, 50.0, 98.0, 100.0],
        ..Default::default()
    };
    let stats = compute_f32_band_stats(&[7.25f32], "b1", &opts);

    for key in [
        "percentile_0",
        "percentile_2",
        "percentile_50",
        "percentile_98",
        "percentile_100",
    ] {
        assert_eq!(stats[key].as_f64().unwrap(), 7.25, "mismatch at {key}");
    }
}

#[test]
fn constant_value_percentiles_and_zero_std() {
    let data = [5.0f32; 20];
    let stats = compute_f32_band_stats(&data, "b1", &StatsOptions::default());

    assert_eq!(stats["min"].as_f64().unwrap(), 5.0);
    assert_eq!(stats["max"].as_f64().unwrap(), 5.0);
    assert_eq!(stats["mean"].as_f64().unwrap(), 5.0);
    assert_eq!(stats["median"].as_f64().unwrap(), 5.0);
    assert_eq!(stats["std"].as_f64().unwrap(), 0.0);
    assert_eq!(stats["unique"], 1);
    assert_eq!(stats["percentile_2"].as_f64().unwrap(), 5.0);
    assert_eq!(stats["percentile_98"].as_f64().unwrap(), 5.0);
}

#[test]
fn weighted_step_p100_reaches_the_last_tiny_mass() {
    let opts = StatsOptions { percentiles: vec![100.0], ..Default::default() };
    let w = 2.0_f32.powi(-25);
    let stats = compute_weighted_step_band_stats(&[1., 2., 3.], &[1., w, w], "", &opts);
    assert_eq!(stats.to_json()["percentile_100"], 3.0);
}

#[test]
fn weighted_step_percentiles_follow_cumulative_coverage() {
    // Exact dyadic weights -> cumulative [0.125, 0.375, 0.625, 1.0].
    let values = [100.0, 200.0, 300.0, 400.0];
    let coverage = [0.125f32, 0.25, 0.25, 0.375];
    let opts = StatsOptions {
        percentiles: vec![10.0, 12.5, 25.0, 50.0, 75.0],
        ..Default::default()
    };
    let stats = compute_weighted_step_band_stats(&values, &coverage, "w", &opts).to_json();

    assert_eq!(stats["percentile_10"].as_f64().unwrap(), 100.0);
    assert_eq!(stats["percentile_12.5"].as_f64().unwrap(), 100.0);
    assert_eq!(stats["percentile_25"].as_f64().unwrap(), 200.0);
    assert_eq!(stats["percentile_50"].as_f64().unwrap(), 300.0);
    assert_eq!(stats["percentile_75"].as_f64().unwrap(), 400.0);
}

#[test]
fn quantile_linear_type7_clamps_out_of_range_probabilities() {
    let vals64 = [10.0f64, 20.0, 30.0];
    assert_eq!(quantile_linear_type7(&vals64, -0.5), 10.0);
    assert_eq!(quantile_linear_type7(&vals64, 1.5), 30.0);

    let vals32 = [10.0f32, 20.0, 30.0];
    assert_eq!(quantile_linear_type7_f32(&vals32, -0.25), 10.0);
    assert_eq!(quantile_linear_type7_f32(&vals32, 2.0), 30.0);
}

// -------------------------------------------------------------------------
// Histograms
// -------------------------------------------------------------------------

#[test]
fn histogram_default_auto_bins_counts_and_right_endpoint() {
    let data = [0.0f32, 1.0, 2.0, 5.0, 9.5, 10.0];
    let stats = compute_f32_band_stats(&data, "b1", &StatsOptions::default());

    let counts = stats["histogram"][0].as_array().unwrap();
    let edges = stats["histogram"][1].as_array().unwrap();
    assert_eq!(edges.len(), 11);
    assert_eq!(edges[0].as_f64().unwrap(), 0.0);
    assert_eq!(edges[10].as_f64().unwrap(), 10.0);
    assert_eq!(
        counts.iter().map(|v| v.as_u64().unwrap()).collect::<Vec<_>>(),
        vec![1, 1, 1, 0, 0, 1, 0, 0, 0, 2]
    );
}

#[test]
fn histogram_explicit_bins_and_range_drops_out_of_range() {
    let data = [-5.0f32, 0.0, 1.5, 3.9, 4.0, 8.0, 12.0];
    let opts = StatsOptions {
        histogram_bins: 4,
        histogram_range: Some((0.0, 8.0)),
        ..Default::default()
    };
    let stats = compute_f32_band_stats(&data, "b1", &opts);

    assert_eq!(
        stats["histogram"],
        serde_json::json!([[2, 1, 1, 1], [0.0, 2.0, 4.0, 6.0, 8.0]])
    );
}

#[test]
fn histogram_explicit_edges_ignores_range_and_uses_uneven_bins() {
    let data = [-1.0f32, 0.0, 0.5, 1.0, 4.9, 5.0, 10.0, 11.0];
    let opts = StatsOptions {
        histogram_edges: Some(vec![0.0, 1.0, 5.0, 10.0]),
        histogram_range: Some((100.0, 200.0)),
        ..Default::default()
    };
    let stats = compute_f32_band_stats(&data, "b1", &opts);

    assert_eq!(
        stats["histogram"],
        serde_json::json!([[2, 2, 2], [0.0, 1.0, 5.0, 10.0]])
    );
}

#[test]
fn histogram_hist_dtype_controls_edge_precision() {
    let data = [0.0f32, 0.5, 1.0];
    let opts_f32 = StatsOptions {
        histogram_bins: 3,
        hist_dtype: Some(HistDtype::Float32),
        ..Default::default()
    };
    let opts_f64 = StatsOptions {
        histogram_bins: 3,
        hist_dtype: Some(HistDtype::Float64),
        ..Default::default()
    };
    let edges_f32: Vec<f64> = compute_f32_band_stats(&data, "b1", &opts_f32)["histogram"][1]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let edges_f64: Vec<f64> = compute_f32_band_stats(&data, "b1", &opts_f64)["histogram"][1]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();

    assert_eq!(edges_f32.len(), 4);
    assert_eq!(edges_f64.len(), 4);
    // Float32 rounds 1/3 to f32 precision; Float64 retains full f64 precision.
    assert_eq!(edges_f32[1], f64::from(1.0f32 / 3.0f32));
    assert_eq!(edges_f64[1], 1.0f64 / 3.0f64);
    assert_ne!(edges_f32[1], edges_f64[1]);
}

#[test]
fn histogram_constant_values_widens_range_by_half() {
    let data = [5.0f32, 5.0, 5.0];
    let opts = StatsOptions {
        histogram_bins: 2,
        ..Default::default()
    };
    let stats = compute_f32_band_stats(&data, "b1", &opts);

    assert_eq!(
        stats["histogram"],
        serde_json::json!([[0, 3], [4.5, 5.0, 5.5]])
    );
}

#[test]
fn weighted_step_histogram_supports_explicit_edges() {
    let opts = StatsOptions {
        histogram_edges: Some(vec![0.0, 10.0, 20.0]),
        ..Default::default()
    };
    let stats = compute_weighted_step_band_stats(
        &[5.0, 15.0, 20.0, 25.0],
        &[1.0, 1.0, 1.0, 1.0],
        "w",
        &opts,
    )
    .to_json();

    assert_eq!(
        stats["histogram"],
        serde_json::json!([[1, 2], [0.0, 10.0, 20.0]])
    );
}

// -------------------------------------------------------------------------
// Categorical mode
// -------------------------------------------------------------------------

#[test]
fn categorical_f32_unfiltered_reports_all_classes_and_histogram() {
    let data = [3.0f32, 1.0, 3.0, 2.0, 1.0, 3.0];
    let opts = StatsOptions {
        categorical: true,
        ..Default::default()
    };
    let stats = compute_f32_band_stats(&data, "lc", &opts);

    assert_eq!(stats["categories"], serde_json::json!({"1": 2, "2": 1, "3": 3}));
    assert_eq!(stats["histogram"], serde_json::json!([[2, 1, 3], [1, 2, 3]]));
    assert_eq!(stats["majority"].as_f64().unwrap(), 3.0);
    assert_eq!(stats["minority"].as_f64().unwrap(), 2.0);
    assert_eq!(stats["unique"], 3);
}

#[test]
fn categorical_f32_filtered_includes_missing_zero_in_histogram_and_excludes_unlisted() {
    let data = [1.0f32, 2.0, 2.0, 3.0];
    let opts = StatsOptions {
        categorical: true,
        categories: Some(vec![2.0, 99.0]),
        ..Default::default()
    };
    let stats = compute_f32_band_stats(&data, "lc", &opts);

    assert_eq!(stats["categories"], serde_json::json!({"2": 2}));
    assert!(stats["categories"].get("1").is_none());
    assert!(stats["categories"].get("3").is_none());
    assert_eq!(stats["histogram"], serde_json::json!([[2, 0], [2, 99]]));
}

#[test]
fn categorical_fractional_values_preserve_float_keys() {
    let data = [1.5f32, 2.5, 1.5];
    let opts = StatsOptions {
        categorical: true,
        ..Default::default()
    };
    let stats = compute_f32_band_stats(&data, "frac", &opts);

    assert_eq!(stats["categories"], serde_json::json!({"1.5": 2, "2.5": 1}));
    assert_eq!(
        stats["histogram"],
        serde_json::json!([[2, 1], [1.5, 2.5]])
    );
}

#[test]
fn categorical_weighted_step_unfiltered_uses_sorted_observed_keys() {
    let opts = StatsOptions {
        categorical: true,
        ..Default::default()
    };
    let stats = compute_weighted_step_band_stats(&[3.0, 1.0, 3.0], &[0.5, 1.0, 0.5], "lc", &opts)
        .to_json();

    assert_eq!(stats["histogram"], serde_json::json!([[1, 2], [1, 3]]));
}

#[test]
fn empty_categorical_band_stats_has_empty_categories_and_histogram() {
    let opts = StatsOptions {
        categorical: true,
        ..Default::default()
    };
    let stats = compute_f32_band_stats(&[], "lc", &opts);

    assert_eq!(stats["categories"], serde_json::json!({}));
    assert_eq!(stats["histogram"], serde_json::json!([[], []]));
    assert_eq!(stats["valid_pixels"], 0);
}

// -------------------------------------------------------------------------
// Nodata / NaN / ±Inf / empty / masked edge cases
// -------------------------------------------------------------------------

#[test]
fn empty_f32_and_f64_inputs_produce_null_stats() {
    let opts = StatsOptions::default();
    for stats in [
        compute_f32_band_stats(&[], "e32", &opts),
        compute_f64_band_stats(&[], "e64", &opts),
    ] {
        assert!(stats["min"].is_null());
        assert!(stats["max"].is_null());
        assert!(stats["mean"].is_null());
        assert!(stats["std"].is_null());
        assert!(stats["median"].is_null());
        assert!(stats["percentile_2"].is_null());
        assert!(stats["percentile_98"].is_null());
        assert_eq!(stats["count"], 0);
        assert_eq!(stats["sum"], 0.0);
        assert_eq!(stats["unique"], 0);
        assert_eq!(stats["valid_pixels"], 0);
        assert_eq!(stats["masked_pixels"], 0);
        assert_eq!(stats["valid_percent"], 0.0);
        assert_eq!(stats["histogram"][0].as_array().unwrap().len(), 10);
    }
}

#[test]
fn empty_weighted_step_input_produces_null_stats() {
    let stats =
        compute_weighted_step_band_stats(&[], &[], "ew", &StatsOptions::default()).to_json();

    assert!(stats["min"].is_null());
    assert!(stats["mean"].is_null());
    assert_eq!(stats["valid_pixels"].as_f64().unwrap(), 0.0);
    assert_eq!(stats["masked_pixels"].as_f64().unwrap(), 0.0);
    assert_eq!(stats["valid_percent"].as_f64().unwrap(), 0.0);
}

#[test]
fn non_finite_values_are_masked_and_valid_percent_is_rounded() {
    let stats32 = compute_f32_band_stats(
        &[1.0f32, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 3.0, 5.0],
        "b1",
        &StatsOptions::default(),
    );
    assert_eq!(stats32["valid_pixels"], 3);
    assert_eq!(stats32["masked_pixels"], 3);
    assert_eq!(stats32["valid_percent"], 50.0);
    assert_eq!(stats32["mean"].as_f64().unwrap(), 3.0);

    // 1 valid of 3 -> 33.333...% rounded to 2 decimal places.
    let stats64 = compute_f64_band_stats(
        &[10.0f64, f64::NAN, f64::INFINITY],
        "b1",
        &StatsOptions::default(),
    );
    assert_eq!(stats64["valid_pixels"], 1);
    assert_eq!(stats64["masked_pixels"], 2);
    assert_eq!(stats64["valid_percent"], 33.33);
    assert_eq!(stats64["mean"].as_f64().unwrap(), 10.0);
}

#[test]
fn nodata_override_nan_does_not_mask_finite_values() {
    let band = BandData::F32(f32_slab(&[1.0, 2.0, 3.0, 4.0]));
    let mut acc = BandStatsAcc::for_sample_type(SampleType::Float32, 4);
    acc.push_tile_unmasked(
        &band,
        2,
        2,
        2,
        TileTransformParams {
            nodata_override: Some(f64::NAN),
            ..Default::default()
        },
    )
    .unwrap();
    let opts = StatsOptions::default();
    let stats = acc.finalize(&finalize_default(4, &opts));

    assert_eq!(stats["valid_pixels"], 4);
    assert_eq!(stats["masked_pixels"], 0);
    assert_eq!(stats["mean"].as_f64().unwrap(), 2.5);
}

#[test]
fn hist_u8_nodata_override_ignores_fractional_and_out_of_range_values() {
    let opts = StatsOptions::default();
    for nd in [Some(5.5), Some(-1.0), Some(300.0), Some(f64::NAN)] {
        let mut h = [0u64; 256];
        h[5] = 2;
        h[10] = 3;
        let stats = BandStatsAcc::HistU8(h).finalize(&BandStatsFinalize {
            nodata_override: nd,
            ..finalize_default(5, &opts)
        });
        assert_eq!(stats["valid_pixels"], 5, "unexpected mask for nd={nd:?}");
    }

    let mut h = [0u64; 256];
    h[5] = 2;
    h[10] = 3;
    let masked = BandStatsAcc::HistU8(h).finalize(&BandStatsFinalize {
        nodata_override: Some(5.0),
        ..finalize_default(5, &opts)
    });
    assert_eq!(masked["valid_pixels"], 3);
    assert_eq!(masked["masked_pixels"], 2);
    assert_eq!(masked["min"].as_f64().unwrap(), 10.0);
}

// -------------------------------------------------------------------------
// Typed fast paths, unscale, tile push modes, and radix sort
// -------------------------------------------------------------------------

#[test]
fn for_sample_type_selects_expected_accumulator_variant() {
    assert!(matches!(
        BandStatsAcc::for_sample_type(SampleType::Uint1, 4),
        BandStatsAcc::HistU8(_)
    ));
    assert!(matches!(
        BandStatsAcc::for_sample_type(SampleType::Uint4, 4),
        BandStatsAcc::HistU8(_)
    ));
    assert!(matches!(
        BandStatsAcc::for_sample_type(SampleType::Uint8, 4),
        BandStatsAcc::HistU8(_)
    ));
    assert!(matches!(
        BandStatsAcc::for_sample_type(SampleType::Uint12, 4),
        BandStatsAcc::HistU16(ref h) if h.len() == 65_536
    ));
    assert!(matches!(
        BandStatsAcc::for_sample_type(SampleType::Uint16, 4),
        BandStatsAcc::HistU16(ref h) if h.len() == 65_536
    ));
    assert!(matches!(
        BandStatsAcc::for_sample_type(SampleType::Int16, 4),
        BandStatsAcc::Floats(_)
    ));
    assert!(matches!(
        BandStatsAcc::for_sample_type(SampleType::Float32, 4),
        BandStatsAcc::Floats(_)
    ));
    assert!(matches!(
        BandStatsAcc::for_sample_type(SampleType::Int32, 4),
        BandStatsAcc::Floats64(_)
    ));
    assert!(matches!(
        BandStatsAcc::for_sample_type(SampleType::Uint32, 4),
        BandStatsAcc::Floats64(_)
    ));
    assert!(matches!(
        BandStatsAcc::for_sample_type(SampleType::Float64, 4),
        BandStatsAcc::Floats64(_)
    ));
}

#[test]
fn push_tile_unmasked_u8_respects_row_stride_and_nodata() {
    // 4x2 tile, reading only the left 2x2 sub-window; columns 2..4 hold sentinel 200.
    let band = BandData::U8 {
        data: vec![10, 0, 200, 200, 30, 50, 200, 200].into_boxed_slice(),
        nodata: Some(0),
    };
    let mut acc = BandStatsAcc::for_sample_type(SampleType::Uint8, 4);
    acc.push_tile_unmasked(&band, 4, 2, 2, TileTransformParams::default())
        .unwrap();
    let opts = StatsOptions::default();
    let stats = acc.finalize(&finalize_default(4, &opts));

    assert_eq!(stats["valid_pixels"], 3);
    assert_eq!(stats["masked_pixels"], 1);
    assert_eq!(stats["min"].as_f64().unwrap(), 10.0);
    assert_eq!(stats["max"].as_f64().unwrap(), 50.0);
    assert_eq!(stats["mean"].as_f64().unwrap(), 30.0);
}

#[test]
fn push_tile_unmasked_rgb_u8_channel_selects_target_channel() {
    // 2x2 interleaved RGB; green channel is [10, 255 (nodata), 30, 50].
    let rgb: Arc<[u8]> = Arc::from([
        1, 10, 2, // (0,0)
        3, 255, 4, // (1,0)
        5, 30, 6, // (0,1)
        7, 50, 8, // (1,1)
    ]);
    let band = BandData::RgbU8Channel {
        rgb,
        channel: 1,
        nodata: Some(255),
    };
    let mut acc = BandStatsAcc::for_sample_type(SampleType::Uint8, 4);
    acc.push_tile_unmasked(&band, 2, 2, 2, TileTransformParams::default())
        .unwrap();
    let opts = StatsOptions::default();
    let stats = acc.finalize(&finalize_default(4, &opts));

    assert_eq!(stats["valid_pixels"], 3);
    assert_eq!(stats["masked_pixels"], 1);
    assert_eq!(stats["min"].as_f64().unwrap(), 10.0);
    assert_eq!(stats["max"].as_f64().unwrap(), 50.0);
    assert_eq!(stats["mean"].as_f64().unwrap(), 30.0);
}

#[test]
fn push_tile_unmasked_u16_fast_path_above_u8_range() {
    let band = BandData::U16 {
        data: vec![1000, 2000, 3000, 65535].into_boxed_slice(),
        nodata: Some(65535),
    };
    let mut acc = BandStatsAcc::for_sample_type(SampleType::Uint16, 4);
    acc.push_tile_unmasked(&band, 2, 2, 2, TileTransformParams::default())
        .unwrap();
    let opts = StatsOptions::default();
    let stats = acc.finalize(&finalize_default(4, &opts));

    assert_eq!(stats["valid_pixels"], 3);
    assert_eq!(stats["masked_pixels"], 1);
    assert_eq!(stats["min"].as_f64().unwrap(), 1000.0);
    assert_eq!(stats["max"].as_f64().unwrap(), 3000.0);
    assert_eq!(stats["mean"].as_f64().unwrap(), 2000.0);
}

#[test]
fn push_tile_unmasked_f32_applies_unscale_and_nodata_override() {
    let band = BandData::F32(f32_slab(&[10.0, 20.0, -9999.0, 30.0]));
    let mut acc = BandStatsAcc::for_sample_type(SampleType::Float32, 4);
    acc.push_tile_unmasked(
        &band,
        2,
        2,
        2,
        TileTransformParams {
            unscale: true,
            scale: 0.5,
            offset: 5.0,
            nodata_override: Some(-9999.0),
        },
    )
    .unwrap();
    let opts = StatsOptions::default();
    let stats = acc.finalize(&finalize_default(4, &opts));

    // Unscaled valid pixels: [10*0.5+5=10, 20*0.5+5=15, 30*0.5+5=20].
    assert_eq!(stats["valid_pixels"], 3);
    assert_eq!(stats["masked_pixels"], 1);
    assert_eq!(stats["min"].as_f64().unwrap(), 10.0);
    assert_eq!(stats["max"].as_f64().unwrap(), 20.0);
    assert_eq!(stats["mean"].as_f64().unwrap(), 15.0);
}

#[test]
fn push_tile_unmasked_i64_with_valid_mask_and_unscale() {
    let band = BandData::I64 {
        data: vec![-10, 20, 30, 40].into_boxed_slice(),
        nodata: Some(-10),
        valid: Some(vec![1, 1, 0, 1].into_boxed_slice()),
    };
    let mut acc = BandStatsAcc::for_sample_type(SampleType::Int64, 4);
    acc.push_tile_unmasked(
        &band,
        2,
        2,
        2,
        TileTransformParams {
            unscale: true,
            scale: 2.0,
            offset: 1.0,
            nodata_override: None,
        },
    )
    .unwrap();
    let opts = StatsOptions::default();
    let stats = acc.finalize(&finalize_default(4, &opts));

    // Valid non-nodata values: 20 -> 41, 40 -> 81.
    assert_eq!(stats["valid_pixels"], 2);
    assert_eq!(stats["masked_pixels"], 2);
    assert_eq!(stats["min"].as_f64().unwrap(), 41.0);
    assert_eq!(stats["max"].as_f64().unwrap(), 81.0);
    assert_eq!(stats["mean"].as_f64().unwrap(), 61.0);
}

#[test]
fn push_tile_masked_u16_respects_mask_bits_and_nodata() {
    // 3x2 tile, reading 2x2 sub-window; mask selects (0,0)=100, (0,1)=999(nodata), (1,1)=300.
    let band = BandData::U16 {
        data: vec![100, 200, 999, 999, 300, 999].into_boxed_slice(),
        nodata: Some(999),
    };
    let mut acc = BandStatsAcc::for_sample_type(SampleType::Uint16, 4);
    acc.push_tile_masked(&band, 3, 2, 2, &[1, 0, 1, 1], TileTransformParams::default())
        .unwrap();
    let opts = StatsOptions::default();
    let stats = acc.finalize(&finalize_default(4, &opts));

    assert_eq!(stats["valid_pixels"], 2);
    assert_eq!(stats["min"].as_f64().unwrap(), 100.0);
    assert_eq!(stats["max"].as_f64().unwrap(), 300.0);
    assert_eq!(stats["mean"].as_f64().unwrap(), 200.0);
}

#[test]
fn push_tile_strided_with_unmasked_and_masked_sampling() {
    // 4x4 grid with values 0..16.
    let vals: Vec<f32> = (0..16).map(|i| i as f32).collect();
    let band = BandData::F32(f32_slab(&vals));
    let win = TileStrideWindow {
        tile_width: 4,
        x_max: 4,
        y_max: 4,
        lx0: 1,
        ly0: 0,
        step: 2,
    };

    // Unmasked visits (1,0)=1, (3,0)=3, (1,2)=9, (3,2)=11.
    let mut acc_unmasked = BandStatsAcc::Floats(Vec::new());
    acc_unmasked
        .push_tile_strided_with(&band, win, None, TileTransformParams::default())
        .unwrap();
    assert!(
        matches!(acc_unmasked, BandStatsAcc::Floats(ref v) if v == &[1.0, 3.0, 9.0, 11.0])
    );

    // Masked keeps only (1,0)=1 and (1,2)=9.
    let mut acc_masked = BandStatsAcc::Floats(Vec::new());
    acc_masked
        .push_tile_strided_with(&band, win, Some(&[1, 0, 1, 0]), TileTransformParams::default())
        .unwrap();
    assert!(matches!(acc_masked, BandStatsAcc::Floats(ref v) if v == &[1.0, 9.0]));
}

#[test]
fn push_tile_coords_samples_explicit_coordinates_with_unscale() {
    // 3x3 grid: row 0=[0,1,2], row 1=[3,4,5], row 2=[6,7,8].
    let band = BandData::F64((0..9).map(|i| i as f64).collect::<Vec<_>>().into_boxed_slice());
    let mut acc = BandStatsAcc::Floats64(Vec::new());
    acc.push_tile_coords(
        &band,
        3,
        &[0, 2],
        &[1, 2],
        TileTransformParams {
            unscale: true,
            scale: 10.0,
            offset: -1.0,
            nodata_override: None,
        },
    )
    .unwrap();

    // Visits (0,1)=3, (2,1)=5, (0,2)=6, (2,2)=8 -> unscaled [29, 49, 59, 79].
    assert!(
        matches!(acc, BandStatsAcc::Floats64(ref v) if v == &[29.0, 49.0, 59.0, 79.0])
    );
}

#[test]
fn hist_u16_finalize_positive_unscale_transforms_stats() {
    let mut h = vec![0u64; 65_536];
    h[100] = 1;
    h[200] = 1;
    h[300] = 1;
    let opts = StatsOptions::default();
    let stats = BandStatsAcc::HistU16(h).finalize(&BandStatsFinalize {
        unscale: true,
        scale: 0.01,
        offset: -1.0,
        ..finalize_default(3, &opts)
    });

    // Raw [100, 200, 300] * 0.01 - 1.0 = [0.0, 1.0, 2.0].
    assert!((stats["min"].as_f64().unwrap() - 0.0).abs() < 1e-6);
    assert!((stats["max"].as_f64().unwrap() - 2.0).abs() < 1e-6);
    assert!((stats["mean"].as_f64().unwrap() - 1.0).abs() < 1e-6);
    assert!((stats["median"].as_f64().unwrap() - 1.0).abs() < 1e-6);
}

#[test]
fn sort_f32_radix_large_mixed_sign_matches_total_cmp() {
    // >= 512 elements exercises the 3-pass LSD radix sort path.
    let mut data: Vec<f32> = (0i32..600)
        .map(|i| {
            let signed = (i * 37 % 600) - 300;
            (signed as f32) * 0.125
        })
        .collect();
    data[0] = -0.0;
    data[1] = 0.0;
    data[2] = -f32::MIN_POSITIVE;
    data[3] = f32::MIN_POSITIVE;
    data[4] = -1e20;
    data[5] = 1e20;

    let mut expected = data.clone();
    expected.sort_by(f32::total_cmp);
    sort_f32_radix(&mut data);

    for (a, b) in data.iter().zip(expected.iter()) {
        assert_eq!(a, b);
    }
}

#[test]
fn sort_f64_radix_large_mixed_sign_matches_total_cmp() {
    // >= 512 elements exercises the 6-pass LSD radix sort path.
    let mut data: Vec<f64> = (0..600)
        .map(|i| {
            let signed = (i as i64 * 73 % 600) - 300;
            (signed as f64) * 0.0625
        })
        .collect();
    data[0] = -0.0;
    data[1] = 0.0;
    data[2] = -f64::MIN_POSITIVE;
    data[3] = f64::MIN_POSITIVE;
    data[4] = -1e100;
    data[5] = 1e100;

    let mut expected = data.clone();
    expected.sort_by(f64::total_cmp);
    sort_f64_radix(&mut data);

    for (a, b) in data.iter().zip(expected.iter()) {
        assert_eq!(a, b);
    }
}

#[test]
fn f32_sortable_u32_round_trips_and_preserves_order() {
    let ascending = [
        -1e30f32,
        -1.0,
        -f32::MIN_POSITIVE,
        0.0,
        f32::MIN_POSITIVE,
        1.0,
        1e30,
    ];
    let keys: Vec<u32> = ascending.iter().map(|&v| f32_to_sortable_u32(v)).collect();
    for w in keys.windows(2) {
        assert!(w[0] < w[1], "keys not strictly increasing: {:?}", w);
    }
    for (&v, &k) in ascending.iter().zip(&keys) {
        assert_eq!(sortable_u32_to_f32(k), v);
    }
}

#[test]
fn finalize_sorted_handles_constant_256_block_fast_path() {
    // 260 copies of 10.0 and 40 copies of 20.0 (300 total) exercises the 256-element
    // constant-run fast path in `finalize_sorted`.
    let mut data = vec![10.0f32; 260];
    data.extend(std::iter::repeat_n(20.0f32, 40));
    let stats = compute_f32_band_stats(&data, "block", &StatsOptions::default());

    assert_eq!(stats["min"].as_f64().unwrap(), 10.0);
    assert_eq!(stats["max"].as_f64().unwrap(), 20.0);
    assert_eq!(stats["sum"].as_f64().unwrap(), 3400.0);
    assert!((stats["mean"].as_f64().unwrap() - (3400.0 / 300.0)).abs() < 1e-12);
    assert_eq!(stats["unique"], 2);
    assert_eq!(stats["majority"].as_f64().unwrap(), 10.0);
    assert_eq!(stats["minority"].as_f64().unwrap(), 20.0);
    assert_eq!(stats["valid_pixels"], 300);
}

#[test]
fn dense_and_weighted_stats_handle_underflow_categorical_midpoint_and_p100() {
    // 1. Tiny variance [0, 2^-600] must not underflow std to 0.
    let tiny = 2.0f64.powi(-600);
    let s = BandStatsAcc::finalize_sorted(
        vec![0.0, tiny],
        2,
        "b1",
        &StatsOptions::default(),
        HistDtype::Float64,
        |v| v.sort_unstable_by(f64::total_cmp),
    )
    .to_json();
    assert_eq!(s["std"].as_f64(), Some(2.0f64.powi(-601)));

    // 2. Toggling categorical must not change sum or mean.
    let big = (1u64 << 54) as f64;
    let data = vec![-big, -1.0, 2.0, big];
    let s1 = BandStatsAcc::finalize_sorted(
        data.clone(),
        4,
        "b1",
        &StatsOptions::default(),
        HistDtype::Float64,
        |v| v.sort_unstable_by(f64::total_cmp),
    )
    .to_json();
    let s2 = BandStatsAcc::finalize_sorted(
        data,
        4,
        "b1",
        &StatsOptions { categorical: true, ..Default::default() },
        HistDtype::Float64,
        |v| v.sort_unstable_by(f64::total_cmp),
    )
    .to_json();
    assert_eq!(s1["sum"], s2["sum"]);
    assert_eq!(s1["mean"], s2["mean"]);

    // 3. Type-7 midpoint must not overflow on +/- 2^1023.
    let l = 2.0f64.powi(1023);
    assert_eq!(quantile_linear_type7(&[l, l], 0.5), l);
    assert_eq!(quantile_linear_type7(&[-l, l], 0.5), 0.0);

    // 4. Weighted-step p100 returns the positive-mass upper endpoint and canonicalizes -0.0.
    let ws = compute_weighted_step_band_stats(
        &[1.0, 2.0],
        &[1.0, 2.0f32.powi(-60)],
        "b1",
        &StatsOptions { percentiles: vec![100.0], ..Default::default() },
    );
    assert_eq!(ws.to_json()["percentile_100"].as_f64(), Some(2.0));

    let ws_zero = compute_weighted_step_band_stats(
        &[-0.0, 0.0],
        &[1.0, 1.0],
        "b1",
        &StatsOptions { categorical: true, categories: Some(vec![0.0]), ..Default::default() },
    );
    let BandHistogram::Categorical(v) = ws_zero.histogram else { panic!("expected categorical") };
    assert_eq!(v[0][0], 2);
}
