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
        Some(HistogramSpec::Bins {
            count: 7,
            range: None,
            dtype: None
        })
    );
    assert_eq!(core.weighting, Weighting::Area);

    let cat = StatsOptions {
        categorical: true,
        categories: Some(vec![1.0]),
        ..Default::default()
    };
    assert_eq!(
        cat.core().histogram,
        Some(HistogramSpec::Categorical {
            categories: Some(vec![1.0.into()])
        })
    );
    let cats_only = StatsOptions {
        categories: Some(vec![1.0]),
        ..Default::default()
    };
    assert!(matches!(
        cats_only.core().histogram,
        Some(HistogramSpec::Bins { .. })
    ));
    assert!(matches!(
        cats_only.zonal_core().histogram,
        Some(HistogramSpec::Categorical { .. })
    ));

    let edges = StatsOptions {
        histogram_edges: Some(vec![0.0, 1.0, 2.0]),
        area_weighted: false,
        ..Default::default()
    };
    let core = edges.core();
    assert_eq!(
        core.histogram,
        Some(HistogramSpec::Edges(vec![0.0, 1.0, 2.0]))
    );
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
        ZonalError::GeometryTooComplex {
            what: "vertices",
            limit: 4
        }
        .error_kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        ZonalError::WindowTooLarge {
            width: 2,
            height: 2,
            max_cells: 3
        }
        .error_kind(),
        ErrorKind::LimitExceeded
    );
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

#[test]
fn raw_histogram_slice_constructors_match_tile_ingestion() {
    let opts = StatsOptions {
        histogram_bins: 4,
        percentiles: vec![25.0, 50.0, 75.0],
        ..Default::default()
    };

    // 1. from_u8_slice with alpha mask, unscale/scale/offset, and nodata_override.
    let u8_vals = [10u8, 20, 255, 30, 40, 255];
    let alpha = [255u8, 255, 255, 0, 255, 0];
    let t_u8 = TileTransformParams {
        unscale: true,
        scale: 0.5,
        offset: -5.0,
        nodata_override: Some(255.0),
    };
    let fin_u8 = BandStatsFinalize {
        denom_pixels: u8_vals.len(),
        unscale: t_u8.unscale,
        scale: t_u8.scale,
        offset: t_u8.offset,
        nodata_override: t_u8.nodata_override,
        description: "u8",
        opts: &opts,
        dtype: None,
    };
    let from_slice = BandStatsAcc::from_u8_slice(&u8_vals, Some(&alpha)).finalize(&fin_u8);
    let mut from_tile_acc = band_stats_acc_for(SampleType::Uint8, u8_vals.len());
    let u8_tile = exactcover::BandData::U8 {
        data: Cow::Borrowed(&u8_vals),
        nodata: None,
    };
    from_tile_acc
        .push_tile_masked(&u8_tile, u8_vals.len(), u8_vals.len(), 1, &alpha, t_u8)
        .unwrap();
    let from_tile = from_tile_acc.finalize(&fin_u8);
    assert_eq!(from_slice, from_tile);
    assert_eq!(from_slice["count"], serde_json::json!(3));

    // 2. from_bool_slice with alpha mask, unscale/scale/offset, and nodata_override.
    let raw_bool = [0u8, 7, 0, 42, 1, 9];
    let norm_bool: Vec<u8> = raw_bool.iter().map(|&b| u8::from(b != 0)).collect();
    let t_bool = TileTransformParams {
        unscale: true,
        scale: 10.0,
        offset: 2.0,
        nodata_override: Some(0.0),
    };
    let fin_bool = BandStatsFinalize {
        denom_pixels: raw_bool.len(),
        unscale: t_bool.unscale,
        scale: t_bool.scale,
        offset: t_bool.offset,
        nodata_override: t_bool.nodata_override,
        description: "bool",
        opts: &opts,
        dtype: None,
    };
    let from_slice = BandStatsAcc::from_bool_slice(&raw_bool, Some(&alpha)).finalize(&fin_bool);
    let mut from_tile_acc = band_stats_acc_for(SampleType::Uint8, norm_bool.len());
    let bool_tile = exactcover::BandData::U8 {
        data: Cow::Borrowed(&norm_bool),
        nodata: None,
    };
    from_tile_acc
        .push_tile_masked(
            &bool_tile,
            norm_bool.len(),
            norm_bool.len(),
            1,
            &alpha,
            t_bool,
        )
        .unwrap();
    let from_tile = from_tile_acc.finalize(&fin_bool);
    assert_eq!(from_slice, from_tile);
    assert_eq!(from_slice["count"], serde_json::json!(2));
    assert_eq!(from_slice["mean"], serde_json::json!(12.0));

    // 3. from_u16_slice with alpha mask, unscale/scale/offset, and nodata_override.
    let u16_vals = [100u16, 200, 65535, 300, 400, 65535];
    let t_u16 = TileTransformParams {
        unscale: true,
        scale: 0.1,
        offset: 5.0,
        nodata_override: Some(65535.0),
    };
    let fin_u16 = BandStatsFinalize {
        denom_pixels: u16_vals.len(),
        unscale: t_u16.unscale,
        scale: t_u16.scale,
        offset: t_u16.offset,
        nodata_override: t_u16.nodata_override,
        description: "u16",
        opts: &opts,
        dtype: None,
    };
    let from_slice = BandStatsAcc::from_u16_slice(&u16_vals, Some(&alpha)).finalize(&fin_u16);
    let mut from_tile_acc = band_stats_acc_for(SampleType::Uint16, u16_vals.len());
    let u16_tile = exactcover::BandData::U16 {
        data: Cow::Borrowed(&u16_vals),
        nodata: None,
    };
    from_tile_acc
        .push_tile_masked(&u16_tile, u16_vals.len(), u16_vals.len(), 1, &alpha, t_u16)
        .unwrap();
    let from_tile = from_tile_acc.finalize(&fin_u16);
    assert_eq!(from_slice, from_tile);
    assert_eq!(from_slice["count"], serde_json::json!(3));
}

#[test]
fn strided_windows_honor_phase_offset_and_mask() {
    let sum_and_count = |acc: BandStatsAcc| {
        let stats = acc.finalize(&BandStatsFinalize {
            denom_pixels: 6,
            unscale: false,
            scale: 1.0,
            offset: 0.0,
            nodata_override: None,
            description: "b1",
            opts: &StatsOptions::default(),
            dtype: None,
        });
        (stats["sum"].as_f64(), stats["valid_pixels"].as_u64())
    };
    let window = |lx0, step| TileStrideWindow {
        tile_width: 4,
        x_max: 4,
        y_max: 4,
        lx0,
        ly0: 0,
        step,
    };
    let vals: Vec<u8> = (1..=32).collect();
    let tile = |i: usize| exactcover::BandData::U8 {
        data: Cow::Borrowed(&vals[16 * i..16 * (i + 1)]),
        nodata: None,
    };
    let transform = TileTransformParams::default();

    // Step 3 over two adjacent tiles: 1, 4, 13, 16 and, from column 2 of the second, 19, 31.
    let mut acc = band_stats_acc_for(SampleType::Uint8, 6);
    acc.push_tile_strided_with(&tile(0), window(0, 3), None, transform)
        .unwrap();
    acc.push_tile_strided_with(&tile(1), window(2, 3), None, transform)
        .unwrap();
    assert_eq!(sum_and_count(acc), (Some(84.0), Some(6)));

    // Step 2 samples 1, 3, 9, 11; the mask has one byte per sample and missing bytes are masked.
    let mut acc = band_stats_acc_for(SampleType::Uint8, 6);
    acc.push_tile_strided_with(&tile(0), window(0, 2), Some(&[1, 0, 1]), transform)
        .unwrap();
    assert_eq!(sum_and_count(acc), (Some(10.0), Some(2)));
}

#[test]
fn engine_tile_accumulator_never_double_applies_finalize_transform() {
    let opts = StatsOptions::default();
    let vals = [1u8, 2, 3, 255];
    let tile = exactcover::BandData::U8 {
        data: Cow::Borrowed(&vals),
        nodata: None,
    };
    let t = TileTransformParams {
        unscale: true,
        scale: 2.0,
        offset: 1.0,
        nodata_override: Some(255.0),
    };
    let mut acc = band_stats_acc_for(SampleType::Uint8, vals.len());
    acc.push_tile_unmasked(&tile, vals.len(), vals.len(), 1, t)
        .unwrap();
    let stats = acc.finalize_typed(&BandStatsFinalize {
        denom_pixels: vals.len(),
        unscale: true,
        scale: 2.0,
        offset: 1.0,
        nodata_override: Some(255.0),
        description: "u8",
        opts: &opts,
        dtype: None,
    });
    // [1, 2, 3] * 2 + 1 = [3, 5, 7], mean = 5.0 (double-applying would give 11.0).
    assert_eq!(stats.count, StatCount::Int(3));
    assert_eq!(stats.min.map(StatScalar::as_f64), Some(3.0));
    assert_eq!(stats.max.map(StatScalar::as_f64), Some(7.0));
    assert_eq!(stats.mean, Some(5.0));

    // Empty slices and tile-push rejection on raw histogram accumulators.
    let empty_fin = BandStatsFinalize {
        denom_pixels: 0,
        unscale: true,
        scale: 2.0,
        offset: 1.0,
        nodata_override: Some(0.0),
        description: "empty",
        opts: &opts,
        dtype: None,
    };
    assert_eq!(
        BandStatsAcc::from_u8_slice(&[], None)
            .finalize_typed(&empty_fin)
            .count,
        StatCount::Int(0)
    );
    assert_eq!(
        BandStatsAcc::from_bool_slice(&[], None)
            .finalize_typed(&empty_fin)
            .count,
        StatCount::Int(0)
    );
    assert_eq!(
        BandStatsAcc::from_u16_slice(&[], None)
            .finalize_typed(&empty_fin)
            .count,
        StatCount::Int(0)
    );

    let mut raw = BandStatsAcc::from_u8_slice(&[1, 2], None);
    assert!(
        raw.push_tile_unmasked(&tile, vals.len(), vals.len(), 1, t)
            .is_err()
    );
}

#[test]
fn categorical_float32_at_i64_boundary_does_not_saturate() {
    let limit = 2_f32.powi(63);
    let opts = StatsOptions {
        categorical: true,
        ..Default::default()
    };
    let stats = compute_f32_band_stats(&[-limit, limit], "c", &opts);
    assert_eq!(
        stats["histogram"][1],
        serde_json::json!([i64::MIN, 1_u64 << 63])
    );
}

#[test]
fn titiler_json_preserves_signed_and_unsigned_category_boundaries() {
    let limit = 2_f64.powi(63);
    let opts = StatsOptions {
        categorical: true,
        ..Default::default()
    };
    let stats = exactcover::dense_stats(&[-limit, limit], &opts.core()).unwrap();
    let doc = to_titiler_json(&stats, "c");
    assert_eq!(doc["categories"]["9223372036854775808"], 1);
    assert_eq!(
        doc["histogram"][1],
        serde_json::json!([i64::MIN, 1_u64 << 63])
    );
}

#[test]
fn categorical_keys_match_histogram_labels() {
    let opts = StatsOptions {
        categorical: true,
        ..Default::default()
    };
    for (value, expected) in [
        (i64::MIN as f64, "-9223372036854775808"),
        (2_f64.powi(53), "9007199254740992"),
        (2_f64.powi(62), "4611686018427387904"),
        (2_f64.powi(63), "9223372036854775808"),
        (2_f64.powi(64) - 2048.0, "18446744073709549568"),
        (-0.0, "0"),
        (-7.0, "-7"),
        (42.0, "42"),
        (1.5, "1.5"),
    ] {
        let doc = compute_f64_band_stats(&[value], "c", &opts);
        assert_eq!(doc["histogram"][1][0].to_string(), expected);
        assert_eq!(doc["categories"][expected], 1, "{doc}");
    }
    let weighted =
        compute_weighted_step_band_stats(&[2_f64.powi(63)], &[1.0], "c", &opts).to_json();
    assert_eq!(weighted["histogram"][1][0], 1_u64 << 63);

    for value in [2_f64.powi(64), 1e25, -1e25, 1e-9] {
        let doc = compute_f64_band_stats(&[value], "c", &opts);
        let label = &doc["histogram"][1][0];
        assert!(label.is_f64());
        assert_eq!(doc["categories"][label.to_string()], 1, "{doc}");
    }
}

#[test]
fn integer_categories_survive_nodata_and_json_without_rounding() {
    let opts = StatsOptions {
        categorical: true,
        ..Default::default()
    };
    let reduce = |sample, data: BandData, nodata| {
        let mut acc = band_stats_acc_for(sample, 3);
        let params = BandStatsFinalize {
            denom_pixels: 3,
            unscale: false,
            scale: 1.0,
            offset: 0.0,
            nodata_override: Some(nodata),
            description: "c",
            opts: &opts,
            dtype: None,
        };
        acc.push_tile_unmasked(&band_data(&data), 3, 3, 1, params.transform())
            .unwrap();
        acc.finalize(&params)
    };
    // All three raw samples in each tile narrow to the same f64.
    let lo = i64::MIN;
    let signed = reduce(
        SampleType::Int64,
        BandData::I64 {
            data: vec![lo, lo + 1, lo + 2].into_boxed_slice(),
            nodata: None,
            valid: None,
        },
        lo as f64,
    );
    assert_eq!(
        signed["categories"],
        serde_json::json!({(lo+1).to_string():1, (lo+2).to_string():1})
    );
    assert_eq!(signed["histogram"][1], serde_json::json!([lo + 1, lo + 2]));
    let hi = u64::MAX;
    // 2^64 is out of range and must not exclude u64::MAX.
    let unsigned = reduce(
        SampleType::Uint64,
        BandData::U64 {
            data: vec![hi, hi - 1, hi].into_boxed_slice(),
            nodata: None,
            valid: None,
        },
        hi as f64,
    );
    assert_eq!(
        unsigned["categories"],
        serde_json::json!({(hi-1).to_string():1, hi.to_string():2})
    );
    assert_eq!(unsigned["histogram"][1], serde_json::json!([hi - 1, hi]));
    assert_eq!(unsigned["majority"], hi);
}
