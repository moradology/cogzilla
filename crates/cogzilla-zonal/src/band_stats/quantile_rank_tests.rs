use super::{quantile_linear_type7, quantile_linear_type7_f32, quantile_rank};

#[test]
fn ranks_are_rio_tilers() {
    // An even count's median is its lower middle value; an odd count's, its middle one.
    assert_eq!(quantile_rank(4, 0.5), 1);
    assert_eq!(quantile_rank(5, 0.5), 2);
    assert_eq!(quantile_rank(65536, 0.5), 32767);
    // A whole `q * n` is that many values in: the last of them.
    assert_eq!(quantile_rank(100, 0.02), 1);
    assert_eq!(quantile_rank(65536, 0.25), 16383);
    // Otherwise the value whose count first passes it.
    assert_eq!(quantile_rank(50577, 0.02), 1011);
    assert_eq!(quantile_rank(50577, 0.98), 49565);
    assert_eq!((quantile_rank(1, 0.5), quantile_rank(0, 0.5), quantile_rank(7, 0.0), quantile_rank(7, 1.0)), (0, 0, 0, 6));
}

#[test]
fn linear_type7_matches_numpy() {
    let vals = [0.0f64, 10.0, 20.0, 30.0, 40.0];
    assert!((quantile_linear_type7(&vals, 0.0) - 0.0).abs() < 1e-12);
    assert!((quantile_linear_type7(&vals, 0.25) - 10.0).abs() < 1e-12);
    assert!((quantile_linear_type7(&vals, 0.5) - 20.0).abs() < 1e-12);
    assert!((quantile_linear_type7(&vals, 1.0) - 40.0).abs() < 1e-12);
    assert!((quantile_linear_type7(&vals, 0.125) - 5.0).abs() < 1e-12);
    assert!((quantile_linear_type7(&[42.0], 0.5) - 42.0).abs() < 1e-12);

    let vals32 = [0.0f32, 10.0, 20.0, 30.0, 40.0];
    assert!((quantile_linear_type7_f32(&vals32, 0.125) - 5.0).abs() < 1e-12);
    assert!((quantile_linear_type7_f32(&[7.5f32], 0.98) - 7.5).abs() < 1e-12);
}

#[test]
fn push_tile_methods_guard_short_buffers_bad_coords_and_mismatched_variants() {
    use std::sync::Arc;
    use cogzilla_raster::{AlignedF32Slab, BandData};
    use super::BandStatsAcc;

    let short_u8 = BandData::U8 {
        data: vec![1u8, 2, 3].into_boxed_slice(),
        nodata: None,
    };
    let valid_u8 = BandData::U8 {
        data: vec![10u8, 20, 30, 40].into_boxed_slice(),
        nodata: None,
    };
    let valid_f64 = BandData::F64(vec![1.5, 2.5, 3.5, 4.5].into_boxed_slice());
    let mut slab = AlignedF32Slab::filled(4, 0.0);
    slab.as_mut_slice().copy_from_slice(&[5.0, 10.0, 15.0, 20.0]);
    let valid_f32 = BandData::F32(slab);
    let bad_rgb = BandData::RgbU8Channel {
        rgb: Arc::from([1u8; 12]),
        channel: 3,
        nodata: None,
    };

    let identity = super::TileTransformParams {
        unscale: false,
        scale: 1.0,
        offset: 0.0,
        nodata_override: None,
    };

    // push_tile_masked: short BandData, short mask_bits, short HistU16, bad RGB channel
    let mut acc_u8 = BandStatsAcc::HistU8([0; 256]);
    assert!(acc_u8.push_tile_masked(&short_u8, 2, 2, 2, &[1, 1, 1, 1], identity).is_err());
    assert!(acc_u8.push_tile_masked(&valid_u8, 2, 2, 2, &[1, 1], identity).is_err());
    assert!(acc_u8.push_tile_masked(&bad_rgb, 2, 2, 2, &[1, 1, 1, 1], identity).is_err());
    let mut short_hist16 = BandStatsAcc::HistU16(vec![0; 16]);
    assert!(short_hist16.push_tile_masked(&valid_u8, 2, 2, 2, &[1, 1, 1, 1], identity).is_err());

    // push_tile_coords: out-of-bounds coords, overflow, short HistU16
    let mut acc_f64 = BandStatsAcc::Floats64(Vec::new());
    assert!(acc_f64.push_tile_coords(&valid_f64, 2, &[0, 5], &[0], identity).is_err());
    assert!(acc_f64.push_tile_coords(&valid_f64, usize::MAX, &[0], &[2], identity).is_err());
    assert!(short_hist16.push_tile_coords(&valid_f32, 2, &[0], &[0], identity).is_err());

    // push_tile_strided_with: step == 0 returns Err instead of hanging
    assert!(
        acc_f64
            .push_tile_strided_with(
                &valid_f64,
                super::TileStrideWindow {
                    tile_width: 2,
                    x_max: 2,
                    y_max: 2,
                    lx0: 0,
                    ly0: 0,
                    step: 0,
                },
                None,
                identity,
            )
            .is_err()
    );

    // push_tile_unmasked: short BandData returns Err
    assert!(acc_u8.push_tile_unmasked(&short_u8, 2, 2, 2, identity).is_err());

    // Valid mismatched accumulator/band combinations succeed without panicking
    let mut f64_from_u8 = BandStatsAcc::Floats64(Vec::new());
    f64_from_u8
        .push_tile_masked(&valid_u8, 2, 2, 2, &[1, 0, 1, 1], identity)
        .expect("Floats64 + U8 masked");
    assert!(matches!(f64_from_u8, BandStatsAcc::Floats64(ref v) if v == &[10.0, 30.0, 40.0]));

    let mut u8_from_f32 = BandStatsAcc::HistU8([0; 256]);
    u8_from_f32
        .push_tile_coords(&valid_f32, 2, &[0, 1], &[1], identity)
        .expect("HistU8 + F32 coords");
    assert!(matches!(u8_from_f32, BandStatsAcc::HistU8(h) if h[15] == 1 && h[20] == 1));
}

#[test]
fn compute_weighted_step_band_stats_edge_cases() {
    use super::{StatsOptions, compute_weighted_step_band_stats};

    // 1. All-NaN / non-finite raster -> null summary stats, 0% valid.
    let opts = StatsOptions {
        percentiles: vec![0.0, 50.0, 100.0],
        ..Default::default()
    };
    let all_nan = compute_weighted_step_band_stats(
        &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY],
        &[1.0, 0.5, 0.25],
        "b1",
        &opts,
    )
    .to_json();
    assert!(all_nan["min"].is_null());
    assert!(all_nan["max"].is_null());
    assert!(all_nan["mean"].is_null());
    assert!(all_nan["std"].is_null());
    assert!(all_nan["median"].is_null());
    assert!(all_nan["percentile_0"].is_null());
    assert!(all_nan["percentile_50"].is_null());
    assert_eq!(all_nan["valid_pixels"].as_f64().unwrap(), 0.0);
    assert_eq!(all_nan["masked_pixels"].as_f64().unwrap(), 3.0);
    assert_eq!(all_nan["valid_percent"].as_f64().unwrap(), 0.0);

    // 2. Single-pixel raster with fractional weight.
    let single = compute_weighted_step_band_stats(&[42.25], &[0.5], "b1", &opts).to_json();
    assert_eq!(single["min"].as_f64().unwrap(), 42.25);
    assert_eq!(single["max"].as_f64().unwrap(), 42.25);
    assert_eq!(single["mean"].as_f64().unwrap(), 42.25);
    assert_eq!(single["median"].as_f64().unwrap(), 42.25);
    assert_eq!(single["std"].as_f64().unwrap(), 0.0);
    assert_eq!(single["count"].as_f64().unwrap(), 0.5);
    assert!((single["sum"].as_f64().unwrap() - 21.125).abs() < 1e-12);
    assert_eq!(single["unique"].as_f64().unwrap(), 1.0);
    assert_eq!(single["percentile_50"].as_f64().unwrap(), 42.25);

    // 3. Zero-weight pixels mixed with non-uniform weights: step quantiles follow cumulative weight.
    let weighted_opts = StatsOptions {
        percentiles: vec![10.0, 50.0, 90.0],
        ..Default::default()
    };
    let weighted = compute_weighted_step_band_stats(
        &[10.0, 20.0, 30.0, 40.0],
        &[0.0, 0.25, 0.75, 0.0],
        "b1",
        &weighted_opts,
    )
    .to_json();
    // count = 1.0, sum = 0.25*20 + 0.75*30 = 27.5, mean = 27.5
    assert!((weighted["count"].as_f64().unwrap() - 1.0).abs() < 1e-6);
    assert!((weighted["mean"].as_f64().unwrap() - 27.5).abs() < 1e-6);
    assert_eq!(weighted["percentile_10"].as_f64().unwrap(), 20.0);
    assert_eq!(weighted["percentile_50"].as_f64().unwrap(), 30.0);
    assert_eq!(weighted["percentile_90"].as_f64().unwrap(), 30.0);

    // 4. Categorical mode with explicit categories (including unseen category 99).
    let cat_opts = StatsOptions {
        categorical: true,
        categories: Some(vec![1.0, 2.0, 99.0]),
        ..Default::default()
    };
    let cat = compute_weighted_step_band_stats(
        &[2.0, 1.0, 2.0, 2.0, 3.0],
        &[1.0, 1.0, 1.0, 1.0, 1.0],
        "lc",
        &cat_opts,
    )
    .to_json();
    assert_eq!(cat["histogram"], serde_json::json!([[1, 3, 0], [1, 2, 99]]));
    assert_eq!(cat["majority"].as_f64().unwrap(), 2.0);
    assert_eq!(cat["minority"].as_f64().unwrap(), 1.0);
    assert_eq!(cat["unique"].as_f64().unwrap(), 3.0);
}

#[test]
fn band_stats_acc_finalize_all_nan_single_pixel_extreme_and_categorical() {
    use super::{BandStatsAcc, BandStatsFinalize, StatsOptions, TileTransformParams};
    use cogzilla_raster::{AlignedF32Slab, BandData, SampleType};

    let opts = StatsOptions {
        percentiles: vec![0.0, 25.0, 50.0, 75.0, 100.0],
        ..Default::default()
    };

    // 1. All-NaN Floats and all-nodata HistU8 produce empty stats JSON.
    let mut nan_slab = AlignedF32Slab::filled(4, f32::NAN);
    nan_slab.as_mut_slice()[1] = f32::INFINITY;
    let mut f_acc = BandStatsAcc::for_sample_type(SampleType::Float32, 4);
    f_acc
        .push_tile_unmasked(&BandData::F32(nan_slab), 2, 2, 2, TileTransformParams::default())
        .unwrap();
    let empty_f = f_acc.finalize(&BandStatsFinalize {
        denom_pixels: 4,
        unscale: false,
        scale: 1.0,
        offset: 0.0,
        nodata_override: None,
        description: "f32",
        opts: &opts,
        dtype: None,
    });
    assert!(empty_f["min"].is_null());
    assert!(empty_f["mean"].is_null());
    assert_eq!(empty_f["valid_pixels"], 0);
    assert_eq!(empty_f["masked_pixels"], 4);

    let all_nd_u8 = BandData::U8 {
        data: vec![255u8; 4].into_boxed_slice(),
        nodata: Some(255),
    };
    let mut u8_acc = BandStatsAcc::for_sample_type(SampleType::Uint8, 4);
    u8_acc
        .push_tile_unmasked(&all_nd_u8, 2, 2, 2, TileTransformParams::default())
        .unwrap();
    let empty_u8 = u8_acc.finalize(&BandStatsFinalize {
        denom_pixels: 4,
        unscale: false,
        scale: 1.0,
        offset: 0.0,
        nodata_override: None,
        description: "u8",
        opts: &opts,
        dtype: None,
    });
    assert!(empty_u8["min"].is_null());
    assert_eq!(empty_u8["valid_pixels"], 0);

    // 2. Single-pixel Floats64 and extreme f64 values (> 1e150) keep finite mean & std.
    let single_f64 = BandStatsAcc::Floats64(vec![-7.5]).finalize(&BandStatsFinalize {
        denom_pixels: 1,
        unscale: false,
        scale: 1.0,
        offset: 0.0,
        nodata_override: None,
        description: "single",
        opts: &opts,
        dtype: None,
    });
    assert_eq!(single_f64["min"], -7.5);
    assert_eq!(single_f64["max"], -7.5);
    assert_eq!(single_f64["mean"], -7.5);
    assert_eq!(single_f64["std"], 0.0);
    assert_eq!(single_f64["unique"], 1);

    let extreme = BandStatsAcc::Floats64(vec![1e200, 3e200]).finalize(&BandStatsFinalize {
        denom_pixels: 2,
        unscale: false,
        scale: 1.0,
        offset: 0.0,
        nodata_override: None,
        description: "extreme",
        opts: &opts,
        dtype: None,
    });
    let ext_mean = extreme["mean"].as_f64().unwrap();
    let ext_std = extreme["std"].as_f64().unwrap();
    assert!(ext_mean.is_finite() && ((ext_mean - 2e200) / 2e200).abs() < 1e-12);
    assert!(ext_std.is_finite() && ((ext_std - 1e200) / 1e200).abs() < 1e-12);

    // 3. HistU8 with negative unscale, nodata_override, categorical filter, and percentiles.
    let mut h = [0u64; 256];
    h[1] = 2; // unscaled: 1 * -2 + 10 = 8
    h[2] = 5; // unscaled: 2 * -2 + 10 = 6
    h[3] = 1; // unscaled: 3 * -2 + 10 = 4
    h[9] = 4; // excluded via nodata_override = Some(9.0)
    let cat_opts = StatsOptions {
        categorical: true,
        categories: Some(vec![4.0, 6.0]),
        percentiles: vec![0.0, 50.0, 100.0],
        ..Default::default()
    };
    let cat_json = BandStatsAcc::HistU8(h).finalize(&BandStatsFinalize {
        denom_pixels: 12,
        unscale: true,
        scale: -2.0,
        offset: 10.0,
        nodata_override: Some(9.0),
        description: "neg_scale",
        opts: &cat_opts,
        dtype: None,
    });
    assert_eq!(cat_json["min"], 4.0);
    assert_eq!(cat_json["max"], 8.0);
    assert_eq!(cat_json["valid_pixels"], 8);
    assert_eq!(cat_json["masked_pixels"], 4);
    assert_eq!(cat_json["majority"], 6.0);
    assert_eq!(cat_json["minority"], 4.0);
    assert_eq!(cat_json["percentile_0"], 4.0);
    assert_eq!(cat_json["percentile_50"], 6.0);
    assert_eq!(cat_json["percentile_100"], 8.0);
    assert_eq!(cat_json["categories"]["4"], 1);
    assert_eq!(cat_json["categories"]["6"], 5);
    assert!(cat_json["categories"].get("8").is_none());

    // 4. Integer histogram collision: distinct raw values [1, 2] with tiny scale=1e-20 and
    //    offset=7 both round to 7.0f32 -> unique must be 1 and category "7" count must be 2.
    let mut h_collide = [0u64; 256];
    h_collide[1] = 1;
    h_collide[2] = 1;
    let collide_opts = StatsOptions {
        categorical: true,
        ..Default::default()
    };
    let collide_json = BandStatsAcc::HistU8(h_collide).finalize(&BandStatsFinalize {
        denom_pixels: 2,
        unscale: true,
        scale: 1e-20,
        offset: 7.0,
        nodata_override: None,
        description: "collide",
        opts: &collide_opts,
        dtype: None,
    });
    assert_eq!(collide_json["unique"], 1);
    assert_eq!(collide_json["categories"]["7"], 2);
    assert_eq!(collide_json["majority"], 7.0);
    assert_eq!(collide_json["minority"], 7.0);
    assert_eq!(collide_json["valid_pixels"], 2);

    // 4. High-precision f64 scale/offset on HistU8 does not narrow to f32 (#1654).
    let mut h_f64 = [0u64; 256];
    h_f64[1] = 1;
    h_f64[2] = 1;
    let f64_json = BandStatsAcc::HistU8(h_f64).finalize(&BandStatsFinalize {
        denom_pixels: 2,
        unscale: true,
        scale: 1e-6,
        offset: 100_000_000.0,
        nodata_override: None,
        description: "f64_scale",
        opts: &opts,
        dtype: None,
    });
    assert_eq!(f64_json["unique"], 2);
    assert_eq!(f64_json["min"], 100_000_000.000_001);
    assert_eq!(f64_json["max"], 100_000_000.000_002);
}
