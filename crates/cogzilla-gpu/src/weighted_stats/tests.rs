use super::*;
use cogzilla_kernel::expr_vm::Op;

/// Mirror the packed staging buffer using observed values, quantile masses and coverage.
fn pack_weighted_readback(
    resolved: WeightedResolved,
    user_hist: &[f32],
    groups: &[(f32, f32, f32)],
    var_partials: &[f32],
) -> Vec<u32> {
    let mut words: Vec<u32> = bytemuck::cast_slice(bytemuck::bytes_of(&resolved)).to_vec();
    let mut hist = vec![0u32; HIST_BYTES as usize / 4];
    hist[..user_hist.len()].copy_from_slice(bytemuck::cast_slice(user_hist));
    for (i, &(value, mass, coverage)) in groups.iter().enumerate() {
        hist[CDF_BINS + i] = mass.to_bits();
        hist[2 * CDF_BINS + i] = coverage.to_bits();
        hist[3 * CDF_BINS + i] = value.to_bits() + 1;
    }
    words.extend_from_slice(&hist);
    for &second in var_partials {
        words.extend([0, second.to_bits()]);
    }
    words
}

#[test]
fn weighted_expr_params_pod_layout() {
    assert_eq!(std::mem::size_of::<WeightedExprParams>(), 32);
    assert_eq!(std::mem::align_of::<WeightedExprParams>(), 4);
    assert_eq!(std::mem::size_of::<WeightedExprParams>() % 16, 0);
    let zeroed: WeightedExprParams = Zeroable::zeroed();
    assert_eq!(bytemuck::bytes_of(&zeroed), &[0u8; 32]);
}

#[test]
fn weighted_stats_params_pod_layout() {
    assert_eq!(std::mem::size_of::<WeightedStatsParams>(), 4144);
    assert_eq!(std::mem::align_of::<WeightedStatsParams>(), 4);
    assert_eq!(std::mem::size_of::<WeightedStatsParams>() % 16, 0);
    let zeroed: WeightedStatsParams = Zeroable::zeroed();
    assert_eq!(bytemuck::bytes_of(&zeroed), &[0u8; 4144]);
}

#[test]
fn weighted_partial_pod_layout() {
    assert_eq!(std::mem::size_of::<WeightedPartial>(), 56);
    assert_eq!(std::mem::align_of::<WeightedPartial>(), 8);
    let zeroed: WeightedPartial = Zeroable::zeroed();
    assert_eq!(bytemuck::bytes_of(&zeroed), &[0u8; 56]);
}

#[test]
fn weighted_resolved_pod_layout() {
    assert_eq!(std::mem::size_of::<WeightedResolved>(), 64);
    assert_eq!(std::mem::align_of::<WeightedResolved>(), 4);
    assert_eq!(std::mem::size_of::<WeightedResolved>() % 16, 0);
    assert_eq!(RESOLVED_BYTES, 64);
    assert_eq!(HIST_BYTES, 16392);
    assert_eq!(VAR_BYTES, 8192);
    assert_eq!(READBACK_BYTES, 24648);
    let zeroed: WeightedResolved = Zeroable::zeroed();
    assert_eq!(bytemuck::bytes_of(&zeroed), &[0u8; 64]);
}

#[test]
fn decode_weighted_readback_empty_when_valid_px_zero() {
    let res = WeightedResolved {
        valid_px: 0,
        masked_px: 17,
        w_total: 10.0,
        ..Zeroable::zeroed()
    };
    let words = pack_weighted_readback(res, &[], &[], &[0.0]);
    let stats = decode_weighted_readback(
        bytemuck::cast_slice(&words),
        1,
        4,
        None,
        &[10.0, 50.0, 90.0],
    );
    assert_eq!(stats.valid_pixels, 0);
    assert_eq!(stats.masked_pixels, 17);
    assert_eq!(stats.count_cov, 0.0);
    assert_eq!(stats.sum_cov, 0.0);
    assert_eq!(stats.w_total, 0.0);
    assert_eq!(stats.area_valid_m2, 0.0);
    assert_eq!(stats.min, 0.0);
    assert_eq!(stats.max, 0.0);
    assert_eq!(stats.mean, 0.0);
    assert_eq!(stats.std, 0.0);
    assert_eq!(stats.median, 0.0);
    assert_eq!(stats.majority, 0.0);
    assert_eq!(stats.minority, 0.0);
    assert_eq!(stats.unique_bins, 0);
    assert_eq!(
        stats.percentiles,
        vec![(10.0, 0.0), (50.0, 0.0), (90.0, 0.0)]
    );
    assert_eq!(stats.hist_counts, vec![0.0; 4]);
    assert_eq!(stats.hist_edges, vec![0.0; 5]);
}

#[test]
fn decode_weighted_readback_empty_when_w_total_non_positive() {
    for bad_w in [0.0f32, -2.5f32] {
        let res = WeightedResolved {
            valid_px: 5,
            masked_px: 3,
            w_total: bad_w,
            min_val: 1.0,
            max_val: 9.0,
            mean: 5.0,
            ..Zeroable::zeroed()
        };
        let words = pack_weighted_readback(res, &[1.0], &[], &[4.0]);
        let stats = decode_weighted_readback(bytemuck::cast_slice(&words), 1, 2, None, &[50.0]);
        assert_eq!(stats.valid_pixels, 0);
        assert_eq!(stats.masked_pixels, 3);
        assert_eq!(stats.w_total, 0.0);
        assert_eq!(stats.mean, 0.0);
        assert_eq!(stats.hist_counts, vec![0.0; 2]);
        assert_eq!(stats.hist_edges, vec![0.0; 3]);
    }
}

#[test]
fn decode_weighted_readback_preserves_scalar_accumulators() {
    let res = WeightedResolved {
        min_val: -12.5,
        max_val: 87.5,
        w_total: 120.5,
        w_sum: 3615.0,
        mean: 30.0,
        c_total: 14.25,
        c_sum: 427.5,
        area_valid: 9876.5,
        valid_px: 22,
        masked_px: 8,
        ..Zeroable::zeroed()
    };
    let words = pack_weighted_readback(res, &[1.0, 1.0], &[], &[0.0]);
    let stats = decode_weighted_readback(bytemuck::cast_slice(&words), 1, 2, None, &[]);
    assert_eq!(stats.valid_pixels, 22);
    assert_eq!(stats.masked_pixels, 8);
    assert_eq!(stats.count_cov, 14.25);
    assert_eq!(stats.sum_cov, 427.5);
    assert_eq!(stats.w_total, 120.5);
    assert_eq!(stats.area_valid_m2, 9876.5);
    assert_eq!(stats.min, -12.5);
    assert_eq!(stats.max, 87.5);
    assert_eq!(stats.mean, 30.0);
}

#[test]
fn decode_weighted_readback_computes_weighted_std_from_partials() {
    // var_sum = 3.0 + 5.0 + 8.0 = 16.0 over num_wg=3 (trailing 999.0 must be ignored);
    // w_total = 4.0 => std = sqrt(16.0 / 4.0) = 2.0.
    let res = WeightedResolved {
        min_val: 0.0,
        max_val: 10.0,
        w_total: 4.0,
        mean: 5.0,
        valid_px: 4,
        ..Zeroable::zeroed()
    };
    let words = pack_weighted_readback(res, &[1.0], &[], &[3.0, 5.0, 8.0, 999.0]);
    let stats = decode_weighted_readback(bytemuck::cast_slice(&words), 3, 1, None, &[]);
    assert!((stats.std - 2.0).abs() < 1e-12);
}

#[test]
fn decode_weighted_readback_clamps_negative_var_sum_to_zero() {
    let res = WeightedResolved {
        min_val: 1.0,
        max_val: 2.0,
        w_total: 10.0,
        mean: 1.5,
        valid_px: 2,
        ..Zeroable::zeroed()
    };
    let words = pack_weighted_readback(res, &[1.0], &[], &[-1e-5]);
    let stats = decode_weighted_readback(bytemuck::cast_slice(&words), 1, 1, None, &[]);
    assert_eq!(stats.std, 0.0);
    assert!(!stats.std.is_nan());
}

#[test]
fn decode_weighted_readback_weighted_quantiles_match_analytical_cdf() {
    let res = WeightedResolved {
        min_val: 0.0,
        max_val: 1024.0,
        w_total: 4.0,
        c_total: 4.0,
        mean: 768.0,
        valid_px: 4,
        ..Zeroable::zeroed()
    };
    let groups = [(0.0, 1.0, 1.0), (1024.0, 3.0, 3.0)];
    let words = pack_weighted_readback(res, &[res.c_total], &groups, &[0.0]);
    let stats = decode_weighted_readback(
        bytemuck::cast_slice(&words),
        1,
        1,
        None,
        &[0.0, 24.0, 25.0, 26.0, 50.0, 100.0],
    );
    // Only p25 falls exactly between the two observed values.
    assert_eq!(
        stats.percentiles,
        [
            (0.0, 0.0),
            (24.0, 0.0),
            (25.0, 512.0),
            (26.0, 1024.0),
            (50.0, 1024.0),
            (100.0, 1024.0),
        ]
    );
    assert_eq!(stats.median, 1024.0);
}

#[test]
fn decode_weighted_readback_clamps_out_of_range_percentiles() {
    let res = WeightedResolved {
        min_val: 10.0,
        max_val: 1034.0,
        w_total: 2.0,
        valid_px: 2,
        ..Zeroable::zeroed()
    };
    let groups = [(10.0, 1.0, 1.0), (1034.0, 1.0, 1.0)];
    let words = pack_weighted_readback(res, &[res.c_total], &groups, &[0.0]);
    let stats = decode_weighted_readback(
        bytemuck::cast_slice(&words),
        1,
        1,
        None,
        &[-15.0, 0.0, 100.0, 150.0],
    );
    assert_eq!(stats.percentiles[0].1, stats.percentiles[1].1);
    assert_eq!(stats.percentiles[2].1, stats.percentiles[3].1);
}

#[test]
fn decode_weighted_readback_constant_span_returns_min() {
    let res = WeightedResolved {
        min_val: 12.5,
        max_val: 12.5,
        w_total: 3.0,
        c_total: 3.0,
        mean: 12.5,
        valid_px: 3,
        ..Zeroable::zeroed()
    };
    let words = pack_weighted_readback(res, &[3.0], &[(12.5, 3.0, 3.0)], &[0.0]);
    let stats = decode_weighted_readback(bytemuck::cast_slice(&words), 1, 2, None, &[5.0, 95.0]);
    assert_eq!(stats.median, 12.5);
    assert_eq!(stats.majority, 12.5);
    assert_eq!(stats.minority, 12.5);
    assert_eq!(stats.unique_bins, 1);
    assert_eq!(stats.percentiles, vec![(5.0, 12.5), (95.0, 12.5)]);
}

#[test]
fn decode_weighted_readback_zero_cdf_weights_returns_min() {
    let res = WeightedResolved {
        min_val: 5.0,
        max_val: 15.0,
        w_total: 4.0,
        mean: 10.0,
        valid_px: 4,
        ..Zeroable::zeroed()
    };
    let words = pack_weighted_readback(res, &[], &[], &[0.0]);
    let stats = decode_weighted_readback(bytemuck::cast_slice(&words), 1, 2, None, &[25.0, 75.0]);
    assert_eq!(stats.median, 5.0);
    assert_eq!(stats.percentiles, vec![(25.0, 5.0), (75.0, 5.0)]);
    assert_eq!(stats.unique_bins, 0);
}

#[test]
fn decode_weighted_readback_majority_minority_observed_values() {
    let res = WeightedResolved {
        min_val: 0.0,
        max_val: 1024.0,
        w_total: 10.0,
        valid_px: 10,
        ..Zeroable::zeroed()
    };
    let groups = [(50.0, 5.0, 2.0), (400.0, 1.0, 7.0), (800.0, 4.0, 1.0)];
    let words = pack_weighted_readback(res, &[res.c_total], &groups, &[0.0]);
    let stats = decode_weighted_readback(bytemuck::cast_slice(&words), 1, 1, None, &[]);
    assert_eq!(stats.unique_bins, 3);
    assert_eq!(stats.majority, 400.0);
    assert_eq!(stats.minority, 800.0);
}

#[test]
fn decode_weighted_readback_retains_fractional_coverage() {
    let res = WeightedResolved {
        min_val: 0.0,
        max_val: 20.0,
        w_total: 3.0,
        c_total: 3.0,
        mean: 10.0,
        valid_px: 4,
        ..Zeroable::zeroed()
    };
    // Coverage masses sum to three pixels.
    let words = pack_weighted_readback(res, &[0.75, 1.5, 0.0, 0.75], &[], &[0.0]);
    let stats = decode_weighted_readback(bytemuck::cast_slice(&words), 1, 4, None, &[]);
    assert_eq!(stats.hist_edges, vec![0.0, 5.0, 10.0, 15.0, 20.0]);
    assert_eq!(stats.hist_counts, vec![0.75, 1.5, 0.0, 0.75]);
    let total: f64 = stats.hist_counts.iter().sum();
    assert!((total - stats.count_cov).abs() < 1e-12);
}

#[test]
fn decode_weighted_readback_explicit_hist_range_preserves_in_range_coverage() {
    let res = WeightedResolved {
        min_val: 10.0,
        max_val: 90.0,
        w_total: 10.0,
        c_total: 10.0, // deliberately larger than in-range coverage (3.0)
        mean: 50.0,
        valid_px: 10,
        ..Zeroable::zeroed()
    };
    // An explicit range can exclude some covered pixels.
    let words = pack_weighted_readback(res, &[0.5, 1.0, 0.0, 1.5], &[], &[0.0]);
    let stats =
        decode_weighted_readback(bytemuck::cast_slice(&words), 1, 4, Some((0.0, 100.0)), &[]);
    assert_eq!(stats.hist_edges, vec![0.0, 25.0, 50.0, 75.0, 100.0]);
    assert_eq!(stats.hist_counts, vec![0.5, 1.0, 0.0, 1.5]);
}

#[test]
fn decode_weighted_readback_zero_raw_hist_produces_zero_counts() {
    let res = WeightedResolved {
        min_val: 0.0,
        max_val: 10.0,
        w_total: 2.0,
        c_total: 2.0,
        valid_px: 2,
        ..Zeroable::zeroed()
    };
    let words = pack_weighted_readback(res, &[0.0; 4], &[], &[0.0]);
    let stats = decode_weighted_readback(bytemuck::cast_slice(&words), 1, 4, None, &[]);
    assert_eq!(stats.hist_counts, vec![0.0; 4]);
}

#[test]
fn reduce_weighted_bands_rejects_empty_covs() {
    let Some(ctx) = crate::context::test_gpu_context("reduce_weighted_bands_rejects_empty_covs")
    else {
        return;
    };
    let mut red = GpuWeightedStatsReducer::new(&ctx);
    let req = WeightedStatsRequest {
        covs: &[],
        win_w: 1,
        row_areas: &[1.0],
        area_weighted: false,
        cov_eps: 1e-12,
        pixel_set_eps: 1e-12,
        num_bins: 4,
        hist_range: None,
        percentiles: &[],
    };
    let err = red.reduce_weighted_bands(&[&[]], req).unwrap_err();
    assert!(matches!(err, GpuError::InvalidDimensions(_)));
}

#[test]
fn reduce_weighted_bands_rejects_zero_win_w() {
    let Some(ctx) = crate::context::test_gpu_context("reduce_weighted_bands_rejects_zero_win_w")
    else {
        return;
    };
    let mut red = GpuWeightedStatsReducer::new(&ctx);
    let band = [1.0f32; 4];
    let cov = [1.0f32; 4];
    let req = WeightedStatsRequest {
        covs: &cov,
        win_w: 0,
        row_areas: &[1.0, 1.0],
        area_weighted: false,
        cov_eps: 1e-12,
        pixel_set_eps: 1e-12,
        num_bins: 4,
        hist_range: None,
        percentiles: &[],
    };
    let err = red.reduce_weighted_bands(&[&band], req).unwrap_err();
    assert!(matches!(err, GpuError::InvalidDimensions(_)));
}

#[test]
fn reduce_weighted_bands_rejects_short_row_areas() {
    let Some(ctx) =
        crate::context::test_gpu_context("reduce_weighted_bands_rejects_short_row_areas")
    else {
        return;
    };
    let mut red = GpuWeightedStatsReducer::new(&ctx);
    let band = [1.0f32; 5];
    let cov = [1.0f32; 5];
    // 5 pixels with win_w = 2 needs ceil(5/2) = 3 row_areas; only 2 supplied.
    let req = WeightedStatsRequest {
        covs: &cov,
        win_w: 2,
        row_areas: &[1.0, 1.0],
        area_weighted: true,
        cov_eps: 1e-12,
        pixel_set_eps: 1e-12,
        num_bins: 4,
        hist_range: None,
        percentiles: &[],
    };
    let err = red.reduce_weighted_bands(&[&band], req).unwrap_err();
    assert!(matches!(err, GpuError::InvalidDimensions(_)));
}

#[test]
fn reduce_weighted_bands_rejects_band_length_mismatch() {
    let Some(ctx) =
        crate::context::test_gpu_context("reduce_weighted_bands_rejects_band_length_mismatch")
    else {
        return;
    };
    let mut red = GpuWeightedStatsReducer::new(&ctx);
    let band = [1.0f32; 3];
    let cov = [1.0f32; 4];
    let req = WeightedStatsRequest {
        covs: &cov,
        win_w: 2,
        row_areas: &[1.0, 1.0],
        area_weighted: false,
        cov_eps: 1e-12,
        pixel_set_eps: 1e-12,
        num_bins: 4,
        hist_range: None,
        percentiles: &[],
    };
    let err = red.reduce_weighted_bands(&[&band], req).unwrap_err();
    assert!(matches!(err, GpuError::InvalidDimensions(_)));
}

#[test]
fn reduce_weighted_exprs_rejects_more_than_eight_raw_bands() {
    let Some(ctx) =
        crate::context::test_gpu_context("reduce_weighted_exprs_rejects_more_than_eight_raw_bands")
    else {
        return;
    };
    let mut red = GpuWeightedStatsReducer::new(&ctx);
    let b = [1.0f32; 4];
    let cov = [1.0f32; 4];
    let nine_bands: [&[f32]; 9] = [&b; 9];
    let ins = [GpuInstr::load_band(0)];
    let req = WeightedStatsRequest {
        covs: &cov,
        win_w: 2,
        row_areas: &[1.0, 1.0],
        area_weighted: false,
        cov_eps: 1e-12,
        pixel_set_eps: 1e-12,
        num_bins: 4,
        hist_range: None,
        percentiles: &[],
    };
    let err = red
        .reduce_weighted_exprs(&nine_bands, &[(&ins, 0b1)], req)
        .unwrap_err();
    assert!(matches!(err, GpuError::InvalidDimensions(_)));
}

#[test]
fn reduce_weighted_exprs_rejects_empty_instructions() {
    let Some(ctx) =
        crate::context::test_gpu_context("reduce_weighted_exprs_rejects_empty_instructions")
    else {
        return;
    };
    let mut red = GpuWeightedStatsReducer::new(&ctx);
    let b = [1.0f32; 4];
    let cov = [1.0f32; 4];
    let req = WeightedStatsRequest {
        covs: &cov,
        win_w: 2,
        row_areas: &[1.0, 1.0],
        area_weighted: false,
        cov_eps: 1e-12,
        pixel_set_eps: 1e-12,
        num_bins: 4,
        hist_range: None,
        percentiles: &[],
    };
    let err = red
        .reduce_weighted_exprs(&[&b], &[(&[], 0b1)], req)
        .unwrap_err();
    assert!(matches!(err, GpuError::InvalidDimensions(_)));
}

#[test]
fn gpu_weighted_expr_stats_matches_two_pass() {
    let Some(ctx) = crate::context::test_gpu_context("gpu_weighted_expr_stats_matches_two_pass")
    else {
        return;
    };
    let mut red = GpuWeightedStatsReducer::new(&ctx);

    let w = 256usize;
    let h = 256usize;
    let n = w * h;
    let mut b0 = vec![0.0f32; n];
    let mut b1 = vec![0.0f32; n];
    let mut b2 = vec![0.0f32; n];
    let mut b3 = vec![0.0f32; n];
    let mut cov = vec![0.0f32; n];
    let row_areas: Vec<f32> = (0..h)
        .map(|r| 0.85 + 0.15 * (r as f32 / h as f32))
        .collect();

    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let dx = (x as f32) - 128.0;
            let dy = (y as f32) - 128.0;
            let dist = (dx * dx + dy * dy).sqrt();
            cov[i] = if dist < 90.0 {
                1.0
            } else if dist < 96.0 {
                (96.0 - dist) / 6.0
            } else {
                0.0
            };
            let class = i % 4;
            if i.is_multiple_of(37) {
                b2[i] = f32::NAN;
            } else {
                b2[i] = 500.0 + (class * 13) as f32;
            }
            b0[i] = 200.0 + (class * 7) as f32;
            b1[i] = 300.0 + (class * 11) as f32;
            b3[i] = 1000.0 + (class * 17) as f32;
        }
    }

    let op = |o: Op| GpuInstr::op(o.wire_opcode().unwrap());
    // Expr 0: NDVI = (b3 - b2) / (b3 + b2), uses bands {2, 3} -> mask 0b1100
    let ndvi_ins = vec![
        GpuInstr::load_band(3),
        GpuInstr::load_band(2),
        op(Op::Sub),
        GpuInstr::load_band(3),
        GpuInstr::load_band(2),
        op(Op::Add),
        op(Op::Div),
    ];
    // Expr 1: NDWI = (b1 - b3) / (b1 + b3), uses bands {1, 3} -> mask 0b1010
    let ndwi_ins = vec![
        GpuInstr::load_band(1),
        GpuInstr::load_band(3),
        op(Op::Sub),
        GpuInstr::load_band(1),
        GpuInstr::load_band(3),
        op(Op::Add),
        op(Op::Div),
    ];
    // Expr 2: EVI-like = 2.5 * (b3 - b2) / (b3 + 6.0 * b2 - 7.5 * b0 + 10000.0), uses {0, 2, 3} -> mask 0b1101
    let evi_ins = vec![
        GpuInstr::push_const(2.5),
        GpuInstr::load_band(3),
        GpuInstr::load_band(2),
        op(Op::Sub),
        op(Op::Mul),
        GpuInstr::load_band(3),
        GpuInstr::push_const(6.0),
        GpuInstr::load_band(2),
        op(Op::Mul),
        op(Op::Add),
        GpuInstr::push_const(7.5),
        GpuInstr::load_band(0),
        op(Op::Mul),
        op(Op::Sub),
        GpuInstr::push_const(10000.0),
        op(Op::Add),
        op(Op::Div),
    ];

    // CPU reference evaluated bands
    let mut ndvi_cpu = vec![f32::NAN; n];
    let mut ndwi_cpu = vec![f32::NAN; n];
    let mut evi_cpu = vec![f32::NAN; n];
    for i in 0..n {
        if cov[i] <= 1e-12 {
            continue;
        }
        if b2[i].is_finite() && b3[i].is_finite() {
            ndvi_cpu[i] = (b3[i] - b2[i]) / (b3[i] + b2[i]);
        }
        if b1[i].is_finite() && b3[i].is_finite() {
            ndwi_cpu[i] = (b1[i] - b3[i]) / (b1[i] + b3[i]);
        }
        if b0[i].is_finite() && b2[i].is_finite() && b3[i].is_finite() {
            evi_cpu[i] = 2.5 * (b3[i] - b2[i]) / (b3[i] + 6.0 * b2[i] - 7.5 * b0[i] + 10000.0);
        }
    }

    let req = WeightedStatsRequest {
        covs: &cov,
        win_w: w,
        row_areas: &row_areas,
        area_weighted: true,
        cov_eps: 1e-12,
        pixel_set_eps: 1e-12,
        num_bins: 10,
        hist_range: None,
        percentiles: &[2.0, 98.0],
    };
    let fused = red
        .reduce_weighted_exprs(
            &[&b0, &b1, &b2, &b3],
            &[(&ndvi_ins, 0b1100), (&ndwi_ins, 0b1010), (&evi_ins, 0b1101)],
            req,
        )
        .unwrap();
    let ref_2pass = red
        .reduce_weighted_bands(&[&ndvi_cpu, &ndwi_cpu, &evi_cpu], req)
        .unwrap();

    assert_eq!(fused.len(), 3);
    for (ei, (g, r)) in fused.iter().zip(&ref_2pass).enumerate() {
        assert_eq!(g.valid_pixels, r.valid_pixels, "expr {ei} valid_pixels");
        assert_eq!(g.masked_pixels, r.masked_pixels, "expr {ei} masked_pixels");
        assert!(
            (g.min - r.min).abs() < 1e-5,
            "expr {ei} min {} vs {}",
            g.min,
            r.min
        );
        assert!(
            (g.max - r.max).abs() < 1e-5,
            "expr {ei} max {} vs {}",
            g.max,
            r.max
        );
        assert!(
            (g.mean - r.mean).abs() < 1e-5,
            "expr {ei} mean {} vs {}",
            g.mean,
            r.mean
        );
        assert!(
            (g.std - r.std).abs() < 1e-5,
            "expr {ei} std {} vs {}",
            g.std,
            r.std
        );
        assert!(
            (g.area_valid_m2 - r.area_valid_m2).abs() < 1e-2,
            "expr {ei} area {} vs {}",
            g.area_valid_m2,
            r.area_valid_m2
        );
    }
}

#[test]
fn readback_staging_unmaps_on_decode_panic_so_subsequent_reduce_succeeds() {
    let Some(ctx) = crate::context::test_gpu_context(
        "readback_staging_unmaps_on_decode_panic_so_subsequent_reduce_succeeds",
    ) else {
        return;
    };
    let mut red = GpuWeightedStatsReducer::new(&ctx);
    let vals = [10.0f32, 20.0, 30.0, 40.0];
    let cov = [1.0f32; 4];
    let row_areas = [1.0f32; 2];
    let req = WeightedStatsRequest {
        covs: &cov,
        win_w: 2,
        row_areas: &row_areas,
        area_weighted: false,
        cov_eps: 1e-12,
        pixel_set_eps: 1e-12,
        num_bins: 4,
        hist_range: None,
        percentiles: &[50.0],
    };

    // 1. Baseline reduction works.
    let before = red.reduce_weighted_bands(&[&vals], req).unwrap();
    assert_eq!(before[0].valid_pixels, 4);
    assert!((before[0].mean - 25.0).abs() < 1e-5);

    // 2. Simulate a panic inside the readback decode closure; UnmapGuard inside
    //    `readback_staging` must unmap `staging_buf` during unwind.
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = red
            .poller
            .readback_staging(red.staging_buf.get_mut(), 64, |_mapped| -> () {
                panic!("simulated decode panic");
            });
    }));
    assert!(panicked.is_err(), "closure must have panicked");

    // 3. Subsequent reduction reuses `red.staging_buf` cleanly (would fail/panic if left mapped).
    let after = red.reduce_weighted_bands(&[&vals], req).unwrap();
    assert_eq!(after[0].valid_pixels, 4);
    assert!((after[0].mean - 25.0).abs() < 1e-5);
}

fn precision_request(
    covs: &[f32],
    num_bins: usize,
    hist_range: Option<(f64, f64)>,
) -> WeightedStatsRequest<'_> {
    WeightedStatsRequest {
        covs,
        win_w: covs.len(),
        row_areas: &[1.0],
        area_weighted: false,
        cov_eps: 0.0,
        pixel_set_eps: 0.0,
        num_bins,
        hist_range,
        percentiles: &[],
    }
}

#[test]
fn precision_weighted_variance() {
    let mut gpu = crate::context::test_gpu_context("precision_weighted_variance")
        .map(|ctx| GpuWeightedStatsReducer::new(&ctx));
    for (lo, step, weights, copies) in [
        (8_388_608., 1., [1., 1.], 1),
        (0., 2f32.powi(65), [1., 1.], 1),
        (16_777_216.0f32, 2., [1.0, 1.0], 1),
        (10_000_001.0, 2., [1.0, 1.0], 1),
        (16_777_216.0, 2., [0.25, 0.75], 1),
        (16_777_216.0, 2., [1.0, 1.0], 4097),
        (16_777_216.0, 2., [0.75, 0.25], 4097),
    ] {
        let values = [lo, lo + step].repeat(copies);
        let covs = weights.repeat(copies);
        let total = covs.iter().map(|&w| f64::from(w)).sum::<f64>();
        let mean = values
            .iter()
            .zip(&covs)
            .map(|(&v, &w)| f64::from(v) * f64::from(w))
            .sum::<f64>()
            / total;
        let variance = values
            .iter()
            .zip(&covs)
            .map(|(&v, &w)| (f64::from(v) - mean).powi(2) * f64::from(w))
            .sum::<f64>()
            / total;
        // Exercise the real packed decoder even without an adapter. Use
        // the nearest f32 anchor and one pair of moments per workgroup.
        // Mirror moment_scale for these nonnegative finite inputs.
        let exponent = ((lo + step).to_bits() >> 23) as i32 - 127;
        let scale = 2f32.powi((exponent - 24).max(0));
        let res = WeightedResolved {
            moment_scale: scale,
            mean: mean as f32,
            w_total: total as f32,
            valid_px: values.len() as u32,
            ..Zeroable::zeroed()
        };
        let mut words = pack_weighted_readback(res, &[], &[], &[]);
        for (vs, ws) in values.chunks(256).zip(covs.chunks(256)) {
            let mut first = 0.0f32;
            let mut second = 0.0f32;
            for (&v, &w) in vs.iter().zip(ws) {
                let d = (v - res.mean) / scale;
                first += w * d;
                second += w * d * d;
            }
            words.extend([first.to_bits(), second.to_bits()]);
        }
        let cpu = decode_weighted_readback(
            bytemuck::cast_slice(&words),
            values.len().div_ceil(256),
            2,
            None,
            &[],
        );
        assert_eq!(cpu.std, variance.sqrt());
        assert_eq!(cpu.mean, mean);
        if let Some(reducer) = &mut gpu {
            let got = reducer
                .reduce_weighted_bands(&[&values], precision_request(&covs, 2, None))
                .unwrap();
            assert_eq!(got[0].std, cpu.std);
            assert_eq!(got[0].mean, cpu.mean);
        }
    }
}

fn check_precision_histograms(
    gpu: &mut Option<(crate::stats::GpuStatsReducer, GpuWeightedStatsReducer)>,
    values: &[f32],
    bins: usize,
    range: Option<(f64, f64)>,
) {
    let (lo, hi) = range.unwrap_or((f64::from(values[0]), f64::from(values[values.len() - 1])));
    let mut edges: Vec<_> = (0..=bins)
        .map(|i| lo + (hi - lo) * i as f64 / bins as f64)
        .collect();
    edges[bins] = hi;
    let mut counts = vec![0u64; bins];
    for &v in values {
        let x = f64::from(v);
        if (lo..=hi).contains(&x) {
            counts[edges[1..bins].partition_point(|&e| e <= x)] += 1;
        }
    }
    let params = crate::stats::StatsParams::new(values.len(), (1, 1), None, bins, range).unwrap();
    assert_eq!(histogram_edges(range, lo, hi, bins), edges);
    let mut cpu = vec![0u64; bins];
    for &v in values {
        if range.is_some() && !(params.member_min..=params.member_max).contains(&v) {
            continue;
        }
        let bin = (1..bins)
            .take_while(|&k| {
                if range.is_some() {
                    v >= params.thresholds[k / 4][k % 4]
                } else {
                    f64::from(v) * bins as f64 >= lo * (bins - k) as f64 + hi * k as f64
                }
            })
            .count();
        cpu[bin] += 1;
    }
    assert_eq!(cpu, counts);
    let Some((plain, weighted)) = gpu else { return };
    let a = plain.reduce_f32(values, None, bins, range, &[]).unwrap();
    let b = weighted
        .reduce_weighted_bands(
            &[values],
            precision_request(&vec![1.0; values.len()], bins, range),
        )
        .unwrap();
    assert_eq!(a.hist_counts, counts);
    assert_eq!(
        b[0].hist_counts,
        counts.iter().map(|&c| c as f64).collect::<Vec<_>>()
    );
    assert_eq!(a.hist_edges, edges);
    assert_eq!(b[0].hist_edges, edges);
}

fn histogram_reducers() -> Option<(crate::stats::GpuStatsReducer, GpuWeightedStatsReducer)> {
    let ctx = crate::context::test_gpu_context("precision_histograms")?;
    Some((
        crate::stats::GpuStatsReducer::new(&ctx),
        GpuWeightedStatsReducer::new(&ctx),
    ))
}

#[test]
fn precision_histogram_edges() {
    let mut gpu = histogram_reducers();
    check_precision_histograms(&mut gpu, &[-5.0, -2.0, 0.0, 1.0, 8.0], 13, None);
    check_precision_histograms(&mut gpu, &[0.0, 7.0, 57.0, 100.0], 100, Some((0.0, 100.0)));
    check_precision_histograms(&mut gpu, &[1.0], 8, Some((1.0 - 1e-9, 1.0 + 1e-9)));
    for lo in [16_777_216.0f32, -16_777_218.0, 1.0] {
        check_precision_histograms(&mut gpu, &[lo, lo.next_up()], 2, None);
        let data: Vec<_> = (0..=5)
            .scan(lo, |x, _| {
                let v = *x;
                *x = x.next_up();
                Some(v)
            })
            .collect();
        check_precision_histograms(&mut gpu, &data, 3, None);
        check_precision_histograms(&mut gpu, &data, 7, Some((lo.into(), data[5].into())));
    }
}

#[test]
fn precision_histogram_membership() {
    let mut gpu = histogram_reducers();
    for hi in [0.1f64, 0.2, 0.3] {
        let v = hi as f32;
        check_precision_histograms(&mut gpu, &[0.0, v.next_down(), v], 2, Some((0.0, hi)));
        check_precision_histograms(&mut gpu, &[-v, -v.next_down(), 0.0], 2, Some((-hi, 0.0)));
    }
}
