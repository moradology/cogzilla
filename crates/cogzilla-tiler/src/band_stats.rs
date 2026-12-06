//! Band statistics re-exported from [`cogzilla_zonal::band_stats`], plus
//! [`TilerContext`]-aware convenience wrappers with optional GPU acceleration.

pub use cogzilla_zonal::band_stats::{
    BandHistogram, BandStats, BandStatsAcc, BandStatsFinalize, StatCount, StatScalar, StatsOptions,
    compute_f32_band_stats, compute_f64_band_stats, empty_band_stats_json,
};

use cogzilla_zonal::histogram::HistDtype;

use crate::block_store::CogBlockStore;
use crate::context::TilerContext;

/// Compute band statistics on an f32 raster slice, using the context's GPU reducer when available
/// and beneficial, and formats the identical TiTiler JSON object.
pub fn compute_f32_band_stats_with_context<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    pixels: &[f32],
    description: &str,
    opts: &StatsOptions,
) -> serde_json::Value {
    compute_f32_band_stats_with_gpu(ctx.gpu.as_deref(), pixels, description, opts)
}

/// A binned GPU reduction alone can recover exact frequencies only for a constant band.
pub(crate) fn constant_finite_samples(pixels: &[f32]) -> bool {
    let mut values = pixels.iter().copied().filter(|v| v.is_finite());
    values.next().is_none_or(|first| values.all(|v| v == first))
}

fn compute_f32_band_stats_with_gpu_impl(
    gpu: Option<&crate::gpu::GpuBackend>,
    pixels: &[f32],
    description: &str,
    opts: &StatsOptions,
) -> serde_json::Value {
    if !opts.categorical
        && opts.histogram_edges.is_none()
        && let Some(gpu) = gpu
        && constant_finite_samples(pixels)
        && let Some(gs) = gpu.try_reduce_f32_stats(
            pixels,
            None,
            opts.histogram_bins.clamp(1, 1000),
            opts.histogram_range,
            &opts.percentiles,
        )
    {
        let dtype = opts
            .hist_dtype
            .unwrap_or_else(|| HistDtype::infer(pixels.iter().copied()));
        if let Some(stats) = gpu_band_stats_to_json(&gs, pixels.len(), description, opts, dtype, None) {
            return stats;
        }
    }
    compute_f32_band_stats(pixels, description, opts)
}

/// Compute band statistics on an f32 raster slice, using an optional GPU
/// reducer when available and beneficial.
#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub fn compute_f32_band_stats_with_gpu(
    gpu: Option<&crate::gpu::GpuBackend>,
    pixels: &[f32],
    description: &str,
    opts: &StatsOptions,
) -> serde_json::Value {
    compute_f32_band_stats_with_gpu_impl(gpu, pixels, description, opts)
}

#[cfg(not(feature = "server-compat"))]
pub(crate) fn compute_f32_band_stats_with_gpu(
    gpu: Option<&crate::gpu::GpuBackend>,
    pixels: &[f32],
    description: &str,
    opts: &StatsOptions,
) -> serde_json::Value {
    compute_f32_band_stats_with_gpu_impl(gpu, pixels, description, opts)
}

fn gpu_band_stats_to_json_impl(
    gs: &crate::gpu::GpuBandStats,
    denom_pixels: usize,
    description: &str,
    opts: &StatsOptions,
    dtype: HistDtype,
    values: Option<&[f32]>,
) -> Option<serde_json::Value> {
    let masked_pixels = denom_pixels.saturating_sub(gs.valid_pixels);
    if gs.valid_pixels == 0 {
        return Some(empty_band_stats_json(masked_pixels, description, opts, dtype));
    }
    // A binned CDF cannot distinguish samples in the same bin. Only a constant
    // band has exact order and frequency statistics without the original values.
    if gs.min != gs.max {
        let values = values?;
        let acc = BandStatsAcc::Floats(values.iter().copied().filter(|v| v.is_finite()).collect());
        return Some(acc.finalize(&BandStatsFinalize {
            denom_pixels, description, opts, dtype: Some(dtype),
            unscale: false, scale: 1.0, offset: 0.0, nodata_override: None,
        }));
    }
    let value = gs.min?;
    let edges = opts.histogram_bin_edges(Some((value, value)), dtype);
    let histogram = BandHistogram::from_edges(edges, |edges| {
        let mut counts = vec![0; edges.len().saturating_sub(1)];
        if let Some(bin) = cogzilla_zonal::bin_of(&edges, value) {
            counts[bin] = gs.valid_pixels as u64;
        }
        BandHistogram::NumericInt(counts, edges)
    });
    let valid_percent = if denom_pixels > 0 {
        ((gs.valid_pixels as f64 / denom_pixels as f64) * 100.0 * 100.0).round() / 100.0
    } else {
        0.0
    };
    Some(BandStats {
        min: gs.min.map(StatScalar::from),
        max: gs.max.map(StatScalar::from),
        mean: gs.mean,
        count: StatCount::Int(gs.valid_pixels),
        sum: gs.sum,
        std: gs.std,
        median: Some(value.into()),
        majority: Some(value.into()),
        minority: Some(value.into()),
        unique: StatCount::Int(1),
        valid_percent,
        masked_pixels: StatCount::Int(masked_pixels),
        valid_pixels: StatCount::Int(gs.valid_pixels),
        percentiles: gs
            .percentiles
            .iter()
            .map(|&(p, val)| (p, val.map(StatScalar::from)))
            .collect(),
        histogram,
        categories: None,
        category_areas: None,
        area: None,
        length: None,
        description: Some(description.to_string()),
    }
    .to_json())
}

/// Format exact GPU statistics, returning `None` when the sample values are required.
#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub fn gpu_band_stats_to_json(
    gs: &crate::gpu::GpuBandStats,
    denom_pixels: usize,
    description: &str,
    opts: &StatsOptions,
    dtype: HistDtype,
    values: Option<&[f32]>,
) -> Option<serde_json::Value> {
    gpu_band_stats_to_json_impl(gs, denom_pixels, description, opts, dtype, values)
}

#[cfg(not(feature = "server-compat"))]
pub(crate) fn gpu_band_stats_to_json(
    gs: &crate::gpu::GpuBandStats,
    denom_pixels: usize,
    description: &str,
    opts: &StatsOptions,
    dtype: HistDtype,
    values: Option<&[f32]>,
) -> Option<serde_json::Value> {
    gpu_band_stats_to_json_impl(gs, denom_pixels, description, opts, dtype, values)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::GpuBandStats;
    use cogzilla_io::MemoryByteStore;

    fn default_opts() -> StatsOptions {
        StatsOptions {
            histogram_bins: 4,
            percentiles: vec![2.0, 50.0, 98.0],
            ..StatsOptions::default()
        }
    }

    #[test]
    fn compute_f32_band_stats_with_context_matches_analytical_values() {
        let opts = default_opts();
        let pixels = [10.0f32, 20.0, f32::NAN, 30.0, 40.0];

        let ctx = TilerContext::new(MemoryByteStore::new(), 1024 * 1024);
        let stats = compute_f32_band_stats_with_context(&ctx, &pixels, "b1", &opts);

        // Hand-computed expectations for valid values [10, 20, 30, 40] (1 NaN out of 5):
        // mean = 25, variance = ((15^2 + 5^2 + 5^2 + 15^2) / 4) = 125, std = sqrt(125).
        // Rio-tiler quantile rank = ceil(q * n) - 1 -> p2=10, median/p50=20, p98=40.
        assert_eq!(stats["min"], 10.0);
        assert_eq!(stats["max"], 40.0);
        assert_eq!(stats["mean"], 25.0);
        assert_eq!(stats["sum"], 100.0);
        let std = stats["std"].as_f64().expect("numeric std");
        assert!((std - 125.0_f64.sqrt()).abs() < 1e-12, "got std={std}");
        assert_eq!(stats["median"], 20.0);
        assert_eq!(stats["count"], 4);
        assert_eq!(stats["valid_pixels"], 4);
        assert_eq!(stats["masked_pixels"], 1);
        assert_eq!(stats["valid_percent"], 80.0);
        assert_eq!(stats["unique"], 4);
        assert_eq!(stats["percentile_2"], 10.0);
        assert_eq!(stats["percentile_50"], 20.0);
        assert_eq!(stats["percentile_98"], 40.0);
        assert_eq!(stats["histogram"][0], serde_json::json!([1, 1, 1, 1]));
        assert_eq!(
            stats["histogram"][1],
            serde_json::json!([10.0, 17.5, 25.0, 32.5, 40.0])
        );
        assert_eq!(stats["description"], "b1");
    }

    #[test]
    fn compute_f32_band_stats_with_gpu_none_handles_all_nan_and_empty() {
        let opts = default_opts();

        // All-NaN / non-finite input produces empty band stats with all pixels masked.
        let all_nan = compute_f32_band_stats_with_gpu(None, &[f32::NAN, f32::INFINITY], "b2", &opts);
        assert_eq!(all_nan["valid_pixels"], 0);
        assert_eq!(all_nan["masked_pixels"], 2);
        assert_eq!(all_nan["valid_percent"], 0.0);
        assert!(all_nan["min"].is_null());
        assert!(all_nan["std"].is_null());
        assert_eq!(all_nan["description"], "b2");

        // Empty slice.
        let empty = compute_f32_band_stats_with_gpu(None, &[], "empty", &opts);
        assert_eq!(empty["valid_pixels"], 0);
        assert_eq!(empty["masked_pixels"], 0);
        assert_eq!(empty["valid_percent"], 0.0);
        assert!(empty["min"].is_null());
    }

    #[test]
    fn compute_f32_band_stats_categorical_and_custom_edges() {
        let cat_opts = StatsOptions {
            categorical: true,
            ..StatsOptions::default()
        };
        let cat = compute_f32_band_stats_with_gpu(None, &[1.0, 2.0, 2.0, 3.0, f32::NAN], "lc", &cat_opts);
        assert_eq!(cat["valid_pixels"], 4);
        assert_eq!(cat["masked_pixels"], 1);
        assert_eq!(cat["majority"], 2.0);
        assert!(cat["categories"].is_object());

        let edge_opts = StatsOptions {
            histogram_edges: Some(vec![0.0, 10.0, 20.0, 30.0]),
            ..StatsOptions::default()
        };
        let edged = compute_f32_band_stats_with_gpu(None, &[5.0, 15.0, 15.0, 25.0], "edged", &edge_opts);
        assert_eq!(edged["histogram"][0], serde_json::json!([1, 2, 1]));
        assert_eq!(edged["histogram"][1], serde_json::json!([0.0, 10.0, 20.0, 30.0]));
    }

    #[test]
    fn gpu_band_stats_to_json_covers_empty_constant_values_and_prebinned_paths() {
        let opts = StatsOptions {
            histogram_bins: 4,
            percentiles: vec![25.0, 75.0],
            ..StatsOptions::default()
        };

        // 1. valid_pixels == 0 -> empty band stats JSON.
        let empty_gs = GpuBandStats {
            total_pixels: 10,
            valid_pixels: 0,
            masked_pixels: 10,
            valid_percent: 0.0,
            min: None,
            max: None,
            mean: None,
            sum: 0.0,
            std: None,
            median: None,
            majority: None,
            minority: None,
            unique_bins: 0,
            percentiles: vec![(25.0, None), (75.0, None)],
            hist_counts: vec![0, 0, 0, 0],
            hist_edges: vec![0.0, 0.25, 0.5, 0.75, 1.0],
        };
        let empty_json = gpu_band_stats_to_json(&empty_gs, 10, "zero", &opts, HistDtype::Float32, None).unwrap();
        assert_eq!(empty_json["valid_pixels"], 0);
        assert_eq!(empty_json["masked_pixels"], 10);
        assert!(empty_json["min"].is_null());
        assert_eq!(empty_json["description"], "zero");

        // 2. values = Some(...) recomputes histogram counts from values and rounds valid_percent.
        let gs = GpuBandStats {
            total_pixels: 3,
            valid_pixels: 2,
            masked_pixels: 1,
            valid_percent: 66.67,
            min: Some(10.0),
            max: Some(30.0),
            mean: Some(20.0),
            sum: 40.0,
            std: Some(10.0),
            median: Some(20.0),
            majority: Some(10.0),
            minority: Some(30.0),
            unique_bins: 2,
            percentiles: vec![(25.0, Some(15.0)), (75.0, Some(25.0))],
            hist_counts: vec![99, 99, 99, 99], // overridden by values
            hist_edges: vec![10.0, 15.0, 20.0, 25.0, 30.0],
        };
        let raw_vals = [10.0f32, 30.0, f32::NAN];
        let with_vals = gpu_band_stats_to_json(&gs, 3, "vals", &opts, HistDtype::Float32, Some(&raw_vals)).unwrap();
        assert_eq!(with_vals["valid_pixels"], 2);
        assert_eq!(with_vals["masked_pixels"], 1);
        assert_eq!(with_vals["valid_percent"], 66.67);
        assert_eq!(with_vals["percentile_25"], compute_f32_band_stats(&raw_vals, "vals", &opts)["percentile_25"]);

        assert_eq!(with_vals["histogram"][0], serde_json::json!([1, 0, 0, 1]));

        // 3. values = None with constant min == max puts all valid_pixels in one bin.
        let const_gs = GpuBandStats {
            total_pixels: 5,
            valid_pixels: 5,
            masked_pixels: 0,
            valid_percent: 100.0,
            min: Some(42.0),
            max: Some(42.0),
            mean: Some(42.0),
            sum: 210.0,
            std: Some(0.0),
            median: Some(42.0),
            majority: Some(42.0),
            minority: Some(42.0),
            unique_bins: 1,
            percentiles: vec![(25.0, Some(42.0)), (75.0, Some(42.0))],
            hist_counts: vec![0, 0, 0, 0],
            hist_edges: vec![41.5, 41.75, 42.0, 42.25, 42.5],
        };
        let const_json = gpu_band_stats_to_json(&const_gs, 5, "const", &opts, HistDtype::Float64, None).unwrap();
        let counts: Vec<u64> = const_json["histogram"][0]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        assert_eq!(counts.iter().sum::<u64>(), 5);
        assert_eq!(const_json["valid_percent"], 100.0);

        // A fused readback cannot recover exact ranks without the sample plane.
        assert!(gpu_band_stats_to_json(&gs, 3, "vals", &opts, HistDtype::Float32, None).is_none());
        let values = [0.0, 0.25, 1024.0, 1024.0];
        let binned = GpuBandStats { min: Some(0.0), max: Some(1024.0), valid_pixels: 4,
            median: Some(0.75), majority: Some(0.5), unique_bins: 2, ..gs };
        let exact = gpu_band_stats_to_json(&binned, 4, "b1", &opts, HistDtype::Float32, Some(&values)).unwrap();
        assert_eq!((&exact["median"], &exact["majority"], &exact["unique"]), (&serde_json::json!(0.25), &serde_json::json!(1024.0), &serde_json::json!(3)));

    }

    #[test]
    fn compute_f64_band_stats_preserves_wide_values_and_excludes_nan() {
        let opts = default_opts();
        let vals = [1_000_000_000.25_f64, 1_000_000_000.75_f64, f64::NAN];
        let stats = compute_f64_band_stats(&vals, "f64_band", &opts);
        assert_eq!(stats["min"], 1_000_000_000.25);
        assert_eq!(stats["max"], 1_000_000_000.75);
        assert_eq!(stats["mean"], 1_000_000_000.5);
        assert_eq!(stats["valid_pixels"], 2);
        assert_eq!(stats["masked_pixels"], 1);
    }
}
