//! Band statistics re-exported from [`cogzilla_zonal::band_stats`], plus
//! [`TilerContext`]-aware convenience wrappers with optional GPU acceleration.

pub use cogzilla_zonal::band_stats::{
    BandHistogram, BandStats, BandStatsAcc, BandStatsFinalize, StatCount, StatScalar, StatsOptions,
    compute_f32_band_stats, compute_f64_band_stats, empty_band_stats_json,
};

use cogzilla_zonal::histogram::HistDtype;

use crate::block_store::CogBlockStore;
use crate::context::TilerContext;

/// How a polygon contributes weight to each raster pixel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoverageModel {
    /// Analytical polygon-pixel area fraction from [`cogzilla_zonal::rasterize_exact_coverage`].
    ExactAreaFraction,
    /// A touched pixel contributes one, as in `PolygonMask::rasterize_all_touched_bits`.
    AllTouchedBinary,
    /// GDAL all-touched fraction on a square sub-grid with this many cells per side.
    SubCellGrid(u32),
}

impl CoverageModel {
    /// pgSTAC uses a binary burn at scale zero or one. Larger scales count
    /// touched sub-cells in a u32 accumulator.
    pub fn for_pgstac(cover_scale: usize) -> Result<Self, String> {
        if cover_scale <= 1 {
            return Ok(Self::AllTouchedBinary);
        }
        crate::zonal_grid::checked_cover_scale(cover_scale).map(Self::SubCellGrid)
    }

    /// Polygon coverage selected by the TiTiler-compatible statistics route.
    pub fn for_statistics(opts: &StatsOptions) -> Self {
        if opts.width.is_some() || opts.height.is_some() {
            Self::AllTouchedBinary
        } else {
            Self::ExactAreaFraction
        }
    }
}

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
    gs: &crate::gpu::ReducedBandStats,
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
    gs: &crate::gpu::ReducedBandStats,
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
    gs: &crate::gpu::ReducedBandStats,
    denom_pixels: usize,
    description: &str,
    opts: &StatsOptions,
    dtype: HistDtype,
    values: Option<&[f32]>,
) -> Option<serde_json::Value> {
    gpu_band_stats_to_json_impl(gs, denom_pixels, description, opts, dtype, values)
}

/// Return `true` when `style` produces a single scalar plane eligible for the fused
/// single-band statistics fast path.
pub(crate) fn is_single_band_fast_stats(style: &crate::plan::RenderStyle) -> bool {
    use crate::plan::RenderStyle;
    style.output_bands() == 1
        && matches!(
            style,
            RenderStyle::SingleBand { .. }
                | RenderStyle::Dem { .. }
                | RenderStyle::ExprVm { .. }
                | RenderStyle::Spectral { .. }
                | RenderStyle::Speckle { .. }
        )
}

/// Convert packed little-endian `RawF32` CHW planes into a TiTiler `{ "b1": ..., "b2": ... }`
/// band-statistics JSON object.
pub fn raw_f32_planes_to_stats_map<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    raw: &bytes::Bytes,
    n_px: usize,
    alg_name: &str,
    stats_opts: &StatsOptions,
) -> serde_json::Value {
    let nb = if n_px > 0 && raw.len() >= n_px * 4 {
        (raw.len() / (n_px * 4)).clamp(1, 16)
    } else {
        1
    };
    let mut map = serde_json::Map::new();
    for b in 0..nb {
        let start = b * n_px * 4;
        let end = (start + n_px * 4).min(raw.len());
        let plane = crate::bbox::mixed_grid::le_bytes_to_f32_vec(&raw[start..end], (end - start) / 4);
        let desc = if nb == 1 {
            alg_name.to_string()
        } else {
            format!("{alg_name}_b{}", b + 1)
        };
        map.insert(
            format!("b{}", b + 1),
            compute_f32_band_stats_with_context(ctx, &plane, &desc, stats_opts),
        );
    }
    serde_json::Value::Object(map)
}

#[cfg(test)]
mod tests;
