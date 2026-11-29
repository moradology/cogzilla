//! Re-export shim for band statistics extracted to [`cogzilla_zonal::band_stats`],
//! plus server-local `TileEngine` and `GpuBackend` wrappers (retained here until Wave 2).

pub use cogzilla_zonal::band_stats::{
    BandHistogram, BandStats, BandStatsAcc, BandStatsFinalize, StatCount, StatScalar, StatsOptions,
    compute_f32_band_stats, compute_f64_band_stats, empty_band_stats_json,
};

use cogzilla_zonal::histogram::HistDtype;

use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;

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

/// Compute band statistics on an f32 raster slice, using an optional [`crate::gpu::GpuBackend`]
/// reducer when available and beneficial.
pub fn compute_f32_band_stats_with_gpu(
    gpu: Option<&crate::gpu::GpuBackend>,
    pixels: &[f32],
    description: &str,
    opts: &StatsOptions,
) -> serde_json::Value {
    if !opts.categorical
        && opts.histogram_edges.is_none()
        && let Some(gpu) = gpu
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
        return gpu_band_stats_to_json(&gs, pixels.len(), description, opts, dtype, Some(pixels));
    }
    compute_f32_band_stats(pixels, description, opts)
}

/// Format GPU band statistics into the identical TiTiler JSON object.
pub fn gpu_band_stats_to_json(
    gs: &crate::gpu::GpuBandStats,
    denom_pixels: usize,
    description: &str,
    opts: &StatsOptions,
    dtype: HistDtype,
    values: Option<&[f32]>,
) -> serde_json::Value {
    let masked_pixels = denom_pixels.saturating_sub(gs.valid_pixels);
    if gs.valid_pixels == 0 {
        return empty_band_stats_json(masked_pixels, description, opts, dtype);
    }
    let edges = opts.histogram_bin_edges(gs.min.zip(gs.max), dtype);
    let counts = match values {
        Some(v) => cogzilla_zonal::unsorted_counts(v, &edges),
        None if gs.min.is_some() && gs.min == gs.max => {
            let mut c = vec![0u64; edges.len().saturating_sub(1)];
            if let Some(v) = gs.min
                && let Some(b) = cogzilla_zonal::bin_of(&edges, v)
            {
                c[b] = gs.valid_pixels as u64;
            }
            c
        }
        None => gs.hist_counts.clone(),
    };
    let valid_percent = if denom_pixels > 0 {
        ((gs.valid_pixels as f64 / denom_pixels as f64) * 100.0 * 100.0).round() / 100.0
    } else {
        0.0
    };
    BandStats {
        min: gs.min.map(StatScalar::from),
        max: gs.max.map(StatScalar::from),
        mean: gs.mean,
        count: StatCount::Int(gs.valid_pixels),
        sum: gs.sum,
        std: gs.std,
        median: gs.median.map(StatScalar::from),
        majority: gs.majority.map(StatScalar::from),
        minority: gs.minority.map(StatScalar::from),
        unique: StatCount::Int(gs.unique_bins),
        valid_percent,
        masked_pixels: StatCount::Int(masked_pixels),
        valid_pixels: StatCount::Int(gs.valid_pixels),
        percentiles: gs
            .percentiles
            .iter()
            .map(|&(p, val)| (p, val.map(StatScalar::from)))
            .collect(),
        histogram: BandHistogram::NumericInt(counts, edges),
        categories: None,
        category_areas: None,
        area: None,
        length: None,
        description: Some(description.to_string()),
    }
    .to_json()
}
