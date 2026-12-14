use super::*;

fn pack_stats_readback(
    resolved: ResolvedStats,
    user_hist: &[u32],
    cdf_hist: &[u32],
    var_partials: &[f32],
) -> Vec<u8> {
    let mut hist = vec![0u32; 2 * CDF_BINS];
    for (i, &c) in user_hist.iter().enumerate() {
        hist[i] = c;
    }
    for (i, &c) in cdf_hist.iter().enumerate() {
        hist[CDF_BINS + i] = c;
    }
    let mut bytes = Vec::with_capacity(
        std::mem::size_of::<ResolvedStats>()
            + std::mem::size_of_val(hist.as_slice())
            + std::mem::size_of_val(var_partials),
    );
    bytes.extend_from_slice(bytemuck::bytes_of(&resolved));
    bytes.extend_from_slice(bytemuck::cast_slice(&hist));
    bytes.extend_from_slice(bytemuck::cast_slice(var_partials));
    bytes
}

#[test]
fn stats_params_pod_layout() {
    assert_eq!(std::mem::size_of::<StatsParams>(), 48);
    assert_eq!(std::mem::align_of::<StatsParams>(), 4);
    assert_eq!(std::mem::size_of::<StatsParams>() % 16, 0);
    let zeroed: StatsParams = Zeroable::zeroed();
    assert_eq!(bytemuck::bytes_of(&zeroed), &[0u8; 48]);
}

#[test]
fn partial_stats_pod_layout() {
    assert_eq!(std::mem::size_of::<PartialStats>(), 20);
    assert_eq!(std::mem::align_of::<PartialStats>(), 4);
    let zeroed: PartialStats = Zeroable::zeroed();
    assert_eq!(bytemuck::bytes_of(&zeroed), &[0u8; 20]);
}

#[test]
fn resolved_stats_pod_layout() {
    assert_eq!(std::mem::size_of::<ResolvedStats>(), 48);
    assert_eq!(std::mem::align_of::<ResolvedStats>(), 4);
    assert_eq!(std::mem::size_of::<ResolvedStats>() % 16, 0);
    let zeroed: ResolvedStats = Zeroable::zeroed();
    assert_eq!(bytemuck::bytes_of(&zeroed), &[0u8; 48]);
}

#[test]
fn empty_stats_marks_all_pixels_masked() {
    let stats = empty_stats(120, &[5.0, 50.0, 95.0]);
    assert_eq!(stats.total_pixels, 120);
    assert_eq!(stats.valid_pixels, 0);
    assert_eq!(stats.masked_pixels, 120);
    assert_eq!(stats.valid_percent, 0.0);
    assert_eq!(stats.min, None);
    assert_eq!(stats.max, None);
    assert_eq!(stats.mean, None);
    assert_eq!(stats.sum, 0.0);
    assert_eq!(stats.std, None);
    assert_eq!(stats.median, None);
    assert_eq!(stats.majority, None);
    assert_eq!(stats.minority, None);
    assert_eq!(stats.unique_bins, 0);
    assert_eq!(
        stats.percentiles,
        vec![(5.0, None), (50.0, None), (95.0, None)]
    );
    assert!(stats.hist_counts.is_empty());
    assert!(stats.hist_edges.is_empty());
}

#[test]
fn cdf_percentile_returns_min_when_total_is_zero() {
    assert_eq!(cdf_percentile(&[0, 0, 0, 0], 0, 10.0, 50.0, 50.0), 10.0);
}

#[test]
fn cdf_percentile_returns_min_for_constant_range() {
    assert_eq!(cdf_percentile(&[5, 0, 0, 0], 5, 42.0, 42.0, 75.0), 42.0);
    assert_eq!(cdf_percentile(&[5, 0, 0, 0], 5, 42.0, 10.0, 50.0), 42.0);
}

#[test]
fn cdf_percentile_interpolates_within_single_bin() {
    // 4 bins over [0.0, 4.0] => bin_w = 1.0; all 4 samples in bin 1 ([1.0, 2.0)).
    let cdf = [0u64, 4, 0, 0];
    // p = 25% => rank = ceil(0.25 * 4) - 1 = 0, at the start of the bin
    assert!((cdf_percentile(&cdf, 4, 0.0, 4.0, 25.0) - 1.0).abs() < 1e-12);
    // p = 50% => rank = ceil(0.5 * 4) - 1 = 1, one quarter into the bin
    assert!((cdf_percentile(&cdf, 4, 0.0, 4.0, 50.0) - 1.25).abs() < 1e-12);
    // p = 99% => rank = 3 => frac = 3 / 4 = 0.75 => 1.75
    assert!((cdf_percentile(&cdf, 4, 0.0, 4.0, 99.0) - 1.75).abs() < 1e-12);
    // p0 / p100 are the observed extrema (#2841).
    assert_eq!(cdf_percentile(&cdf, 4, 0.0, 4.0, 0.0), 0.0);
    assert_eq!(cdf_percentile(&cdf, 4, 0.0, 4.0, 100.0), 4.0);
}

#[test]
fn cdf_percentile_skips_empty_bins_across_distribution() {
    // 4 bins over [10.0, 50.0] => bin_w = 10.0; 2 in bin 0, 3 in bin 3.
    let cdf = [2u64, 0, 0, 3];
    // p = 50% => rank = 0.5 * 4 = 2.0; bin 0 reaches acc=2 (not > 2.0), so bin 3 with frac=0.0 => 40.0
    assert!((cdf_percentile(&cdf, 5, 10.0, 50.0, 50.0) - 40.0).abs() < 1e-12);
    // p = 75% => rank = 0.75 * 4 = 3.0; bin 3 with frac = (3.0 - 2.0) / 3.0 = 1/3 => 40 + 10/3
    let expected = 40.0 + 10.0 / 3.0;
    assert!((cdf_percentile(&cdf, 5, 10.0, 50.0, 75.0) - expected).abs() < 1e-12);
}

#[test]
fn cdf_percentile_clamps_out_of_range_percentiles() {
    let cdf = [1u64, 2, 1, 0];
    assert_eq!(
        cdf_percentile(&cdf, 4, 0.0, 4.0, -25.0),
        cdf_percentile(&cdf, 4, 0.0, 4.0, 0.0)
    );
    assert_eq!(
        cdf_percentile(&cdf, 4, 0.0, 4.0, 150.0),
        cdf_percentile(&cdf, 4, 0.0, 4.0, 100.0)
    );
}

#[test]
fn cdf_percentile_falls_back_to_max_when_cdf_underfilled() {
    let cdf = [1u64, 0, 0, 0];
    assert_eq!(cdf_percentile(&cdf, 10, 0.0, 100.0, 50.0), 100.0);
}

#[test]
fn decode_stats_readback_returns_empty_on_truncated_buffer() {
    let min_len = std::mem::size_of::<ResolvedStats>() + 2 * CDF_BINS * std::mem::size_of::<u32>();
    let short = vec![0u8; min_len - 1];
    let stats = decode_stats_readback(&short, 50, 8, None, &[50.0]);
    assert_eq!(stats.total_pixels, 50);
    assert_eq!(stats.valid_pixels, 0);
    assert_eq!(stats.masked_pixels, 50);
    assert_eq!(stats.min, None);
}

#[test]
fn decode_stats_readback_returns_empty_on_unaligned_trailing_bytes() {
    let base_len = std::mem::size_of::<ResolvedStats>() + 2 * CDF_BINS * std::mem::size_of::<u32>();
    let bad = vec![0u8; base_len + 3];
    let stats = decode_stats_readback(&bad, 20, 4, None, &[25.0]);
    assert_eq!(stats.valid_pixels, 0);
    assert_eq!(stats.masked_pixels, 20);
    assert_eq!(stats.percentiles, vec![(25.0, None)]);
}

#[test]
fn decode_stats_readback_returns_empty_when_valid_count_is_zero() {
    let res = ResolvedStats {
        valid_count: 0,
        ..Zeroable::zeroed()
    };
    let bytes = pack_stats_readback(res, &[], &[], &[0.0]);
    let stats = decode_stats_readback(&bytes, 64, 10, None, &[2.0, 98.0]);
    assert_eq!(stats.total_pixels, 64);
    assert_eq!(stats.valid_pixels, 0);
    assert_eq!(stats.masked_pixels, 64);
    assert_eq!(stats.mean, None);
    assert_eq!(stats.percentiles, vec![(2.0, None), (98.0, None)]);
}

#[test]
fn decode_stats_readback_computes_mean_from_sum() {
    let res = ResolvedStats {
        min_val: 10.0,
        max_val: 40.0,
        sum: 100.0,
        mean: 999.0, // decode derives mean from sum / valid_count
        valid_count: 4,
        ..Zeroable::zeroed()
    };
    let bytes = pack_stats_readback(res, &[1, 1, 1, 1], &[1], &[0.0]);
    let stats = decode_stats_readback(&bytes, 5, 4, None, &[50.0]);
    assert_eq!(stats.min, Some(10.0));
    assert_eq!(stats.max, Some(40.0));
    assert_eq!(stats.sum, 100.0);
    assert_eq!(stats.mean, Some(25.0));
    assert_eq!(stats.valid_pixels, 4);
    assert_eq!(stats.masked_pixels, 1);
    assert_eq!(stats.valid_percent, 80.0);
}

#[test]
fn decode_stats_readback_computes_std_across_workgroup_partials() {
    // Values {10, 20, 30, 40}, mean = 25 => sum((x - 25)^2) = 225 + 25 + 25 + 225 = 500
    let res = ResolvedStats {
        min_val: 10.0,
        max_val: 40.0,
        sum: 100.0,
        valid_count: 4,
        ..Zeroable::zeroed()
    };
    let bytes = pack_stats_readback(res, &[2, 2], &[4], &[250.0, 250.0]);
    let stats = decode_stats_readback(&bytes, 4, 2, None, &[]);
    let expected_std = (500.0_f64 / 4.0).sqrt();
    assert!((stats.std.unwrap() - expected_std).abs() < 1e-12);
}

#[test]
fn decode_stats_readback_zero_var_partials_yields_zero_std() {
    let res = ResolvedStats {
        min_val: 5.0,
        max_val: 15.0,
        sum: 20.0,
        valid_count: 2,
        ..Zeroable::zeroed()
    };
    let bytes = pack_stats_readback(res, &[1, 1], &[2], &[]);
    let stats = decode_stats_readback(&bytes, 2, 2, None, &[]);
    assert_eq!(stats.std, Some(0.0));
}

#[test]
fn decode_stats_readback_handles_unaligned_byte_slice() {
    let res = ResolvedStats {
        min_val: 0.0,
        max_val: 100.0,
        sum: 200.0,
        valid_count: 4,
        ..Zeroable::zeroed()
    };
    let aligned = pack_stats_readback(res, &[1, 2, 1], &[1, 2, 1], &[100.0, 300.0]);
    let mut padded = Vec::with_capacity(aligned.len() + 1);
    padded.push(0xAA);
    padded.extend_from_slice(&aligned);

    let expected = decode_stats_readback(&aligned, 4, 3, None, &[25.0, 50.0, 75.0]);
    let unaligned = decode_stats_readback(&padded[1..], 4, 3, None, &[25.0, 50.0, 75.0]);
    assert_eq!(unaligned.mean, expected.mean);
    assert_eq!(unaligned.std, expected.std);
    assert_eq!(unaligned.hist_counts, expected.hist_counts);
    assert_eq!(unaligned.median, expected.median);
    assert_eq!(unaligned.percentiles, expected.percentiles);
}

#[test]
fn decode_stats_readback_clamps_num_bins_bounds() {
    let res = ResolvedStats {
        min_val: 0.0,
        max_val: 10.0,
        sum: 10.0,
        valid_count: 2,
        ..Zeroable::zeroed()
    };
    let bytes = pack_stats_readback(res, &[2], &[2], &[0.0]);

    let min_bins = decode_stats_readback(&bytes, 2, 0, None, &[]);
    assert_eq!(min_bins.hist_counts.len(), 1);
    assert_eq!(min_bins.hist_edges.len(), 2);

    let max_bins = decode_stats_readback(&bytes, 2, CDF_BINS + 500, None, &[]);
    assert_eq!(max_bins.hist_counts.len(), CDF_BINS);
    assert_eq!(max_bins.hist_edges.len(), CDF_BINS + 1);
}

#[test]
fn decode_stats_readback_uses_explicit_hist_range_for_edges() {
    let res = ResolvedStats {
        min_val: 10.0,
        max_val: 20.0,
        sum: 30.0,
        valid_count: 2,
        ..Zeroable::zeroed()
    };
    let bytes = pack_stats_readback(res, &[1, 1, 0, 0], &[2], &[50.0]);
    let stats = decode_stats_readback(&bytes, 2, 4, Some((0.0, 100.0)), &[]);
    assert_eq!(stats.min, Some(10.0));
    assert_eq!(stats.max, Some(20.0));
    assert_eq!(stats.hist_edges, vec![0.0, 25.0, 50.0, 75.0, 100.0]);
}

#[test]
fn decode_stats_readback_constant_raster_edge_case() {
    let res = ResolvedStats {
        min_val: 7.5,
        max_val: 7.5,
        sum: 75.0,
        valid_count: 10,
        ..Zeroable::zeroed()
    };
    let bytes = pack_stats_readback(res, &[10, 0], &[10], &[0.0]);
    let stats = decode_stats_readback(&bytes, 10, 2, None, &[2.0, 98.0]);
    assert_eq!(stats.std, Some(0.0));
    assert_eq!(stats.median, Some(7.5));
    assert_eq!(stats.majority, Some(7.5));
    assert_eq!(stats.minority, Some(7.5));
    assert_eq!(stats.unique_bins, 1);
    assert_eq!(stats.percentiles, vec![(2.0, Some(7.5)), (98.0, Some(7.5))]);
    assert_eq!(stats.hist_edges.len(), 3);
    assert!((stats.hist_edges[0] - 7.5).abs() < 1e-15);
    assert!((stats.hist_edges[2] - (7.5 + 1e-12)).abs() < 1e-15);
}

#[test]
fn decode_stats_readback_majority_minority_bin_centers() {
    // min=0, max=1024 => bin_w = 1.0 exactly, so bin i has center i + 0.5
    let res = ResolvedStats {
        min_val: 0.0,
        max_val: 1024.0,
        sum: 5000.0,
        valid_count: 19,
        ..Zeroable::zeroed()
    };
    let mut cdf = vec![0u32; CDF_BINS];
    cdf[10] = 5;
    cdf[200] = 12;
    cdf[900] = 2;
    let bytes = pack_stats_readback(res, &[19], &cdf, &[0.0]);
    let stats = decode_stats_readback(&bytes, 19, 1, None, &[]);
    assert_eq!(stats.unique_bins, 3);
    assert_eq!(stats.majority, Some(200.5));
    assert_eq!(stats.minority, Some(900.5));
}

#[test]
fn decode_stats_readback_rounds_valid_percent_to_two_decimals() {
    let res_one = ResolvedStats {
        min_val: 1.0,
        max_val: 1.0,
        sum: 1.0,
        valid_count: 1,
        ..Zeroable::zeroed()
    };
    let s1 = decode_stats_readback(
        &pack_stats_readback(res_one, &[1], &[1], &[0.0]),
        3,
        1,
        None,
        &[],
    );
    assert_eq!(s1.valid_percent, 33.33);
    assert_eq!(s1.masked_pixels, 2);

    let res_two = ResolvedStats {
        valid_count: 2,
        sum: 2.0,
        ..res_one
    };
    let s2 = decode_stats_readback(
        &pack_stats_readback(res_two, &[2], &[2], &[0.0]),
        3,
        1,
        None,
        &[],
    );
    assert_eq!(s2.valid_percent, 66.67);
    assert_eq!(s2.masked_pixels, 1);
}

#[test]
fn decode_stats_readback_saturates_masked_pixels_when_total_is_zero() {
    let res = ResolvedStats {
        min_val: 1.0,
        max_val: 2.0,
        sum: 7.0,
        valid_count: 5,
        ..Zeroable::zeroed()
    };
    let bytes = pack_stats_readback(res, &[5], &[5], &[0.0]);
    let stats = decode_stats_readback(&bytes, 0, 1, None, &[]);
    assert_eq!(stats.masked_pixels, 0);
    assert_eq!(stats.valid_percent, 0.0);
}

#[test]
fn gpu_stats_reducer_matches_cpu_exact_and_percentiles() {
    let Some(ctx) =
        crate::context::test_gpu_context("gpu_stats_reducer_matches_cpu_exact_and_percentiles")
    else {
        return;
    };
    let mut reducer = GpuStatsReducer::new(&ctx);
    let n = 512 * 512usize;
    let mut data = Vec::with_capacity(n);
    for i in 0..n {
        if i % 17 == 0 {
            data.push(f32::NAN);
        } else if i % 29 == 0 {
            data.push(-9999.0);
        } else {
            let x = (i as f32) / (n as f32);
            data.push(100.0 + 900.0 * x + 50.0 * (x * 37.0).sin());
        }
    }
    let stats = reducer
        .reduce_f32(&data, Some(-9999.0), 10, None, &[2.0, 50.0, 98.0])
        .expect("gpu stats");

    let mut valid: Vec<f32> = data
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v != -9999.0)
        .collect();
    valid.sort_unstable_by(|a, b| a.total_cmp(b));
    let cpu_min = valid[0] as f64;
    let cpu_max = *valid.last().unwrap() as f64;
    let cpu_mean = valid.iter().map(|&v| v as f64).sum::<f64>() / valid.len() as f64;
    let cpu_std = (valid
        .iter()
        .map(|&v| {
            let d = v as f64 - cpu_mean;
            d * d
        })
        .sum::<f64>()
        / valid.len() as f64)
        .sqrt();
    let percentile = |q: f64| valid[(valid.len() as f64 * q).ceil() as usize - 1] as f64;
    let (cpu_p2, cpu_p50, cpu_p98) = (percentile(0.02), percentile(0.50), percentile(0.98));

    assert_eq!(stats.valid_pixels, valid.len());
    assert_eq!(stats.masked_pixels, n - valid.len());
    assert!((stats.min.unwrap() - cpu_min).abs() < 1e-4);
    assert!((stats.max.unwrap() - cpu_max).abs() < 1e-4);
    assert!((stats.mean.unwrap() - cpu_mean).abs() < 1e-1);
    assert!((stats.std.unwrap() - cpu_std).abs() < 1e-1);
    assert_eq!(stats.hist_counts.iter().sum::<u64>(), valid.len() as u64);
    let span = cpu_max - cpu_min;
    assert!((stats.percentiles[0].1.unwrap() - cpu_p2).abs() < span * 0.002);
    assert!((stats.percentiles[1].1.unwrap() - cpu_p50).abs() < span * 0.002);
    assert!((stats.percentiles[2].1.unwrap() - cpu_p98).abs() < span * 0.002);
}

#[test]
fn gpu_histogram_inner_bin_edge_ties_match_numpy() {
    let Some(ctx) =
        crate::context::test_gpu_context("gpu_histogram_inner_bin_edge_ties_match_numpy")
    else {
        return;
    };
    let mut reducer = GpuStatsReducer::new(&ctx);
    for &(lo, hi, n_bins) in &[
        (0.0f32, 3.0f32, 3usize),
        (0.0, 7.0, 7),
        (0.0, 10.0, 10),
        (0.1, 0.8, 7),
        (-5.0, 8.0, 13),
    ] {
        let step = (hi - lo) / (n_bins as f32);
        let mut edges: Vec<f32> = (0..=n_bins).map(|k| (k as f32) * step + lo).collect();
        edges[n_bins] = hi;
        // Place 1 sample on every edge (0..=n_bins), plus 1 extra on each inner edge.
        // Under numpy.histogram (`edges[i] <= v < edges[i+1]`, last bin closed):
        // bin 0 gets edge 0 (count 1); inner bins 1..n_bins-1 get 2 samples each;
        // last bin gets edge n_bins-1 (2 samples) + edge n_bins (1 sample) = 3 samples.
        let mut data = Vec::new();
        data.push(edges[0]);
        for &e in &edges[1..n_bins] {
            data.push(e);
            data.push(e);
        }
        data.push(edges[n_bins]);

        let stats = reducer
            .reduce_f32(&data, None, n_bins, None, &[50.0])
            .expect("gpu stats");
        let mut expected = vec![0u64; n_bins];
        for &v in &data {
            let bin = edges[1..n_bins].partition_point(|&e| e <= v);
            expected[bin] += 1;
        }
        assert_eq!(
            stats.hist_counts, expected,
            "GPU histogram bin-edge mismatch for [{lo}, {hi}] with {n_bins} bins"
        );
    }
}

// --- #2841: tiny numeric ranges must use the observed span, not a 1e-12 floor ---

#[test]
fn cdf_percentile_returns_observed_extrema_for_p0_and_p100() {
    let mut cdf = vec![0u64; CDF_BINS];
    cdf[0] = 1;
    cdf[CDF_BINS - 1] = 1;
    assert_eq!(cdf_percentile(&cdf, 2, 0.0, 1e-15, 0.0), 0.0);
    assert_eq!(cdf_percentile(&cdf, 2, 0.0, 1e-15, 50.0), 0.0);
    assert_eq!(cdf_percentile(&cdf, 2, 0.0, 1e-15, 100.0), 1e-15);
    // Even a CDF whose top sample was mis-binned (the pre-fix 1e-12 floor put 1e-15 into bin
    // 1) must report p100 as the observed max instead of ~9.77e-19.
    let mut floored = vec![0u64; CDF_BINS];
    floored[0] = 1;
    floored[1] = 1;
    assert_eq!(cdf_percentile(&floored, 2, 0.0, 1e-15, 100.0), 1e-15);
    assert_eq!(cdf_percentile(&floored, 2, 0.0, 1e-15, 0.0), 0.0);
}

#[test]
fn decode_stats_readback_tiny_range_edges_use_observed_span() {
    let max = 1e-15f32;
    let res = ResolvedStats {
        min_val: 0.0,
        max_val: max,
        sum: max,
        valid_count: 2,
        ..Zeroable::zeroed()
    };
    let mut cdf = vec![0u32; CDF_BINS];
    cdf[0] = 1;
    cdf[CDF_BINS - 1] = 1;
    let bytes = pack_stats_readback(res, &[1, 1], &cdf, &[0.0]);
    let stats = decode_stats_readback(&bytes, 2, 2, None, &[0.0, 50.0, 100.0]);
    let max = f64::from(max);
    assert_eq!(
        stats.percentiles,
        vec![(0.0, Some(0.0)), (50.0, Some(0.0)), (100.0, Some(max))]
    );
    assert_eq!(stats.hist_edges, vec![0.0, max / 2.0, max]);
}

#[test]
fn stats_wgsl_has_no_absolute_span_floor() {
    let src = crate::shaders::STATS_WGSL;
    assert!(
        !src.contains("1e-12"),
        "stats.wgsl must not clamp spans to 1e-12"
    );
}

#[test]
fn gpu_stats_tiny_range_percentiles_and_histogram() {
    let Some(ctx) =
        crate::context::test_gpu_context("gpu_stats_tiny_range_percentiles_and_histogram")
    else {
        return;
    };
    let mut reducer = GpuStatsReducer::new(&ctx);
    let max = 1e-15f32;
    let stats = reducer
        .reduce_f32(&[0.0, max], None, 2, None, &[0.0, 50.0, 100.0])
        .expect("gpu stats");
    let max = f64::from(max);
    assert_eq!(stats.min, Some(0.0));
    assert_eq!(stats.max, Some(max));
    assert_eq!(
        stats.percentiles,
        vec![(0.0, Some(0.0)), (50.0, Some(0.0)), (100.0, Some(max))]
    );
    assert_eq!(stats.median, Some(0.0));
    assert_eq!(stats.hist_counts, vec![1, 1]);
    assert_eq!(stats.hist_edges, vec![0.0, max / 2.0, max]);

    // Many samples spread over [0, 1e-15]: percentiles must track the CPU quantile.
    let n = 1001usize;
    let data: Vec<f32> = (0..n).map(|i| (i as f32) * 1e-18).collect();
    let stats = reducer
        .reduce_f32(&data, None, 4, None, &[0.0, 25.0, 50.0, 100.0])
        .expect("gpu stats");
    let span = f64::from(data[n - 1]);
    let p = |q: f64| {
        stats
            .percentiles
            .iter()
            .find(|(k, _)| *k == q)
            .unwrap()
            .1
            .unwrap()
    };
    assert_eq!(p(0.0), 0.0);
    assert_eq!(p(100.0), span);
    assert!(
        (p(25.0) - span * 0.25).abs() < span * 0.005,
        "p25 {}",
        p(25.0)
    );
    assert!(
        (p(50.0) - span * 0.5).abs() < span * 0.005,
        "p50 {}",
        p(50.0)
    );
    assert_eq!(stats.hist_counts.iter().sum::<u64>(), n as u64);
    assert!(
        stats.hist_counts.iter().all(|&c| (245..=256).contains(&c)),
        "{:?}",
        stats.hist_counts
    );
}

#[test]
fn gpu_stats_constant_array_bins_to_first_bucket() {
    let Some(ctx) = crate::context::test_gpu_context("gpu_stats_constant_array_bins_to_first")
    else {
        return;
    };
    let mut reducer = GpuStatsReducer::new(&ctx);
    for c in [0.0f32, 3.5, -1e-20, 1e30] {
        let stats = reducer
            .reduce_f32(&[c; 37], None, 4, None, &[0.0, 50.0, 100.0])
            .expect("gpu stats");
        let c = f64::from(c);
        assert_eq!(stats.min, Some(c));
        assert_eq!(stats.max, Some(c));
        assert_eq!(
            stats.percentiles,
            vec![(0.0, Some(c)), (50.0, Some(c)), (100.0, Some(c))]
        );
        assert_eq!(stats.hist_counts, vec![37, 0, 0, 0], "constant {c}");
        assert_eq!(stats.unique_bins, 1);
    }
}
