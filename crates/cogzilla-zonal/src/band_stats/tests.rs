use std::borrow::Cow;

use super::*;
use crate::error::{ErrorKind, ZonalError, ZonalErrorExt};

#[test]
fn band_data_borrows_real_bands_and_reduces_complex_to_magnitude() {
    let real = BandData::U8 {
        data: vec![1, 2, 3].into_boxed_slice(),
        nodata: Some(2),
    };
    match band_data(&real) {
        exactcover::BandData::U8 { data, nodata } => {
            assert!(matches!(data, Cow::Borrowed(_)));
            assert_eq!((&*data, nodata), (&[1u8, 2, 3][..], Some(2)));
        }
        other => panic!("unexpected {other:?}"),
    }
    let cplx = BandData::ComplexF64 {
        re: vec![3.0, f64::NAN].into_boxed_slice(),
        im: vec![4.0, 1.0].into_boxed_slice(),
    };
    match band_data(&cplx) {
        exactcover::BandData::F64(m) => {
            assert_eq!(m[0], 5.0);
            assert!(m[1].is_nan(), "non-finite component is nodata");
        }
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn stats_options_core_maps_histogram_and_weighting() {
    let opts = StatsOptions {
        percentiles: vec![10.0, 90.0],
        histogram_bins: 7,
        ..Default::default()
    };
    let core = opts.core();
    assert_eq!(core.percentiles, vec![10.0, 90.0]);
    assert_eq!(
        core.histogram,
        HistogramSpec::Bins {
            count: 7,
            range: None,
            dtype: None
        }
    );
    assert_eq!(core.weighting, Weighting::Area);

    let cat = StatsOptions {
        categorical: true,
        categories: Some(vec![1.0]),
        ..Default::default()
    };
    assert_eq!(
        cat.core().histogram,
        HistogramSpec::Categorical {
            categories: Some(vec![1.0])
        }
    );
    let cats_only = StatsOptions {
        categories: Some(vec![1.0]),
        ..Default::default()
    };
    assert!(matches!(
        cats_only.core().histogram,
        HistogramSpec::Bins { .. }
    ));
    assert!(matches!(
        cats_only.zonal_core().histogram,
        HistogramSpec::Categorical { .. }
    ));

    let edges = StatsOptions {
        histogram_edges: Some(vec![0.0, 1.0, 2.0]),
        area_weighted: false,
        ..Default::default()
    };
    let core = edges.core();
    assert_eq!(core.histogram, HistogramSpec::Edges(vec![0.0, 1.0, 2.0]));
    assert_eq!(core.weighting, Weighting::Coverage);
}

#[test]
fn dense_json_matches_titiler_shape() {
    let opts = StatsOptions {
        histogram_bins: 2,
        ..Default::default()
    };
    let stats = compute_f32_band_stats(&[1.0, 2.0, 3.0, f32::NAN], "b1", &opts);
    assert_eq!(stats["count"], serde_json::json!(3));
    assert_eq!(
        stats["histogram"],
        serde_json::json!([[1, 2], [1.0, 2.0, 3.0]])
    );
    assert_eq!(stats["masked_pixels"], serde_json::json!(1));
    assert_eq!(stats["valid_percent"], serde_json::json!(75.0));
    assert_eq!(stats["description"], "b1");
    assert!(stats.get("percentile_2").is_some());
    assert!(stats.get("area").is_none());

    let cat = StatsOptions {
        categorical: true,
        ..Default::default()
    };
    let stats = compute_f64_band_stats(&[1.0, 1.0, 2.5], "c", &cat);
    assert_eq!(stats["histogram"], serde_json::json!([[2, 1], [1, 2.5]]));
    assert_eq!(stats["categories"], serde_json::json!({"1": 2, "2.5": 1}));
}

#[test]
fn empty_band_json_keeps_layout() {
    let opts = StatsOptions {
        histogram_bins: 2,
        ..Default::default()
    };
    let v = empty_band_stats_json(4, "e", &opts, HistDtype::Float64);
    assert_eq!(v["masked_pixels"], serde_json::json!(4));
    assert_eq!(v["histogram"], serde_json::json!([[0, 0], [0.0, 0.5, 1.0]]));
    assert_eq!(v["percentile_98"], serde_json::Value::Null);
    let dense = compute_f32_band_stats(&[f32::NAN; 4], "e", &opts);
    assert_eq!(dense, v);
}

#[test]
fn weighted_step_uses_integer_histogram() {
    let stats = compute_weighted_step_band_stats(
        &[10.0, 20.0, f64::NAN, 30.0],
        &[1.0, 0.5, 1.0, 0.5],
        "b1",
        &StatsOptions::default(),
    );
    assert_eq!(stats.mean, Some(17.5));
    assert!(matches!(stats.histogram, BandHistogram::NumericInt(..)));
    assert!(matches!(stats.valid_pixels, StatCount::Float(3.0)));
    assert!(stats.categories.is_none());
}

#[test]
fn accumulator_applies_transform_and_value_paths() {
    let opts = StatsOptions::default();
    let data = exactcover::BandData::U8 {
        data: Cow::Owned(vec![1, 2, 0, 4]),
        nodata: Some(0),
    };
    let mut acc = band_stats_acc_for(SampleType::Uint8, 4);
    let t = TileTransformParams {
        unscale: true,
        scale: 2.0,
        offset: 1.0,
        nodata_override: None,
    };
    acc.push_tile_unmasked(&data, 2, 2, 2, t).unwrap();
    let fin = BandStatsFinalize {
        denom_pixels: 4,
        unscale: true,
        scale: 2.0,
        offset: 1.0,
        nodata_override: None,
        description: "u8",
        opts: &opts,
        dtype: None,
    };
    let stats = acc.finalize_typed(&fin);
    assert!(matches!(stats.count, StatCount::Int(3)));
    assert_eq!(stats.min.map(StatScalar::as_f64), Some(3.0));
    assert_eq!(stats.max.map(StatScalar::as_f64), Some(9.0));

    let vals = BandStatsAcc::from_f32_values(vec![1.0, 2.0]);
    assert_eq!(vals.f32_values(), Some(&[1.0f32, 2.0][..]));
    let fin = BandStatsFinalize {
        unscale: false,
        scale: 1.0,
        offset: 0.0,
        ..fin
    };
    let stats = vals.finalize_typed(&fin);
    assert!(matches!(stats.masked_pixels, StatCount::Int(2)));
}

#[test]
fn sample_type_helpers_dispatch_to_engine() {
    assert_eq!(
        hist_dtype_for(SampleType::Float64, false),
        HistDtype::Float64
    );
    assert_eq!(quantile_linear_type7(&[10.0, 20.0, 30.0, 40.0], 0.5), 25.0);
    assert_eq!(quantile_rank(4, 0.5), 1);
}

#[test]
fn zonal_error_ext_maps_kinds() {
    assert_eq!(
        ZonalError::InvalidInput("x".into()).error_kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        ZonalError::AllocationLimitExceeded {
            requested_bytes: 2,
            max_bytes: 1
        }
        .error_kind(),
        ErrorKind::LimitExceeded
    );
}
