//! GPU-accelerated coverage- & area-weighted polygon zonal statistics helpers.
//!
//! Hosted in `cogzilla_tiler::gpu` so `#855` (`ZarrReader`) and `#856` (`StacReader`/`MosaicReader`)
//! can both invoke GPU weighted polygon reductions cleanly in parallel.

use cogzilla_zonal::{
    BandHistogram, BandStats, COV_EPS, CellAreas, CellAreasView, HistDtype, PIXEL_SET_EPS,
    StatCount, StatScalar, StatsOptions, bin_of, unsorted_weighted_counts,
    weighted_valid_percent_and_masked,
};

use crate::gpu::{GpuBackend, ReducedWeightedBandStats};

struct GpuZonalWeights {
    row_areas: Vec<f32>,
    area_scale: f64,
    cov_f32: Vec<f32>,
    pcts: Vec<f64>,
}

fn prepare_gpu_zonal_weights(
    cov: &[f64],
    win_h: usize,
    area_model: &CellAreas,
    opts: &StatsOptions,
) -> Option<GpuZonalWeights> {
    let (row_areas, area_scale): (Vec<f32>, f64) = match area_model.view() {
        CellAreasView::Constant(a) => {
            let scale = if a > 0.0 { a } else { 1.0 };
            (vec![(a / scale) as f32; win_h], scale)
        }
        CellAreasView::PerRow(rows) => {
            if rows.len() != win_h {
                return None;
            }
            let max_a = rows.iter().copied().fold(0.0_f64, f64::max);
            let scale = if max_a > 0.0 { max_a } else { 1.0 };
            (rows.iter().map(|&a| (a / scale) as f32).collect(), scale)
        }
        _ => return None,
    };
    #[cfg(not(target_arch = "wasm32"))]
    let cov_f32: Vec<f32> = if cov.len() >= 256 * 256 {
        let mut out = vec![0.0f32; cov.len()];
        let threads = std::thread::available_parallelism()
            .map(|p| p.get().clamp(2, 8))
            .unwrap_or(4);
        let chunk = cov.len().div_ceil(threads);
        std::thread::scope(|s| {
            for (dst, src) in out.chunks_mut(chunk).zip(cov.chunks(chunk)) {
                s.spawn(move || {
                    for (d, &c) in dst.iter_mut().zip(src.iter()) {
                        *d = c as f32;
                    }
                });
            }
        });
        out
    } else {
        cov.iter().map(|&c| c as f32).collect()
    };
    #[cfg(target_arch = "wasm32")]
    let cov_f32: Vec<f32> = cov.iter().map(|&c| c as f32).collect();

    let pcts: Vec<f64> = if opts.percentiles.is_empty() {
        vec![2.0, 98.0]
    } else {
        opts.percentiles.clone()
    };
    Some(GpuZonalWeights {
        row_areas,
        area_scale,
        cov_f32,
        pcts,
    })
}

#[derive(Debug, Clone, Copy)]
enum HistogramSource<'a> {
    Band(&'a [f32]),
    Expression(&'a crate::ExprProgram, &'a [(u16, Vec<f32>)]),
}

#[derive(Debug, Clone, Copy)]
struct WeightedGpuStatsFormat<'a> {
    area_scale: f64,
    total_poly_area_px: Option<f64>,
    description: &'a str,
    opts: &'a StatsOptions,
    dtype: HistDtype,
    source: HistogramSource<'a>,
    cov: &'a [f64],
}

fn weighted_gpu_stats_to_json(
    gs: &ReducedWeightedBandStats,
    fmt: WeightedGpuStatsFormat<'_>,
) -> serde_json::Value {
    let WeightedGpuStatsFormat {
        area_scale,
        total_poly_area_px,
        description,
        opts,
        dtype,
        source,
        cov,
    } = fmt;
    let edges = opts.histogram_bin_edges(Some((gs.min, gs.max)), dtype);
    let histogram = BandHistogram::from_edges(edges, |edges| {
        let counts = match source {
            HistogramSource::Band(v) => unsorted_weighted_counts(v, cov, COV_EPS, &edges),
            HistogramSource::Expression(..) if gs.min == gs.max => {
                let mut c = vec![0.0f64; edges.len().saturating_sub(1)];
                if let Some(b) = bin_of(&edges, gs.min) {
                    c[b] = gs.count_cov;
                }
                c
            }
            // GPU thresholds can differ from the dtype-rounded CPU edges. Never
            // relabel counts when a boundary sample could move to another bin.
            HistogramSource::Expression(..) if gs.hist_edges == edges => gs.hist_counts.clone(),
            HistogramSource::Expression(prog, bands) => {
                let values = crate::zonal_native::eval_zonal_expr_plane(prog, bands, cov);
                unsorted_weighted_counts(&values, cov, COV_EPS, &edges)
            }
        };
        BandHistogram::NumericFloat(counts, edges)
    });
    let count_out = cogzilla_zonal::snap_count(gs.count_cov);
    let (valid_percent, masked_pixels) = weighted_valid_percent_and_masked(
        gs.count_cov,
        gs.valid_pixels,
        gs.masked_pixels,
        total_poly_area_px,
    );
    BandStats {
        min: Some(StatScalar::F64(gs.min)),
        max: Some(StatScalar::F64(gs.max)),
        mean: Some(gs.mean),
        count: StatCount::Float(count_out),
        sum: gs.sum_cov,
        std: Some(gs.std),
        median: Some(StatScalar::F64(gs.median)),
        majority: Some(StatScalar::F64(gs.majority)),
        minority: Some(StatScalar::F64(gs.minority)),
        unique: StatCount::Float(gs.unique_bins as f64),
        valid_percent,
        masked_pixels: StatCount::Float(masked_pixels),
        valid_pixels: StatCount::Float(gs.valid_pixels as f64),
        percentiles: gs
            .percentiles
            .iter()
            .map(|&(p, val)| (p, Some(StatScalar::F64(val))))
            .collect(),
        histogram,
        categories: None,
        category_areas: None,
        area: Some(Some(gs.area_valid_m2 * area_scale)),
        length: None,
        description: (!description.is_empty()).then(|| description.to_string()),
    }
    .to_json()
}

fn supports_gpu_histogram(opts: &StatsOptions) -> bool {
    !opts.is_zonal_categorical() && opts.histogram_edges.is_none()
}

/// Try GPU-accelerated coverage- and area-weighted zonal stats over raw `f32` band planes.
#[allow(clippy::too_many_arguments)]
pub fn try_gpu_weighted_polygon_bands(
    gpu: &GpuBackend,
    bands: &[(&str, &[f32])],
    cov: &[f64],
    win_w: usize,
    win_h: usize,
    area_model: &CellAreas,
    total_poly_area_px: Option<f64>,
    opts: &StatsOptions,
) -> Option<Vec<serde_json::Value>> {
    if !supports_gpu_histogram(opts) || bands.is_empty() {
        return None;
    }
    let weights = prepare_gpu_zonal_weights(cov, win_h, area_model, opts)?;
    let slices: Vec<&[f32]> = bands.iter().map(|&(_, s)| s).collect();
    let cfg = crate::gpu_types::WeightedZonalConfig {
        covs: &weights.cov_f32,
        win_w,
        row_areas: &weights.row_areas,
        area_weighted: opts.area_weighted,
        cov_eps: COV_EPS as f32,
        pixel_set_eps: PIXEL_SET_EPS as f32,
        num_bins: opts.histogram_bins.clamp(1, 1000),
        hist_range: opts.histogram_range,
        percentiles: &weights.pcts,
    };
    let gs_list = gpu.try_reduce_weighted_zonal_stats(&slices, &cfg)?;
    if gs_list.iter().any(|gs| gs.valid_pixels == 0) {
        return None;
    }
    Some(
        gs_list
            .iter()
            .zip(bands.iter())
            .map(|(gs, &(desc, values))| {
                let dtype = opts
                    .hist_dtype
                    .unwrap_or_else(|| HistDtype::infer(values.iter().copied()));
                weighted_gpu_stats_to_json(
                    gs,
                    WeightedGpuStatsFormat {
                        area_scale: weights.area_scale,
                        total_poly_area_px,
                        description: desc,
                        opts,
                        dtype,
                        source: HistogramSource::Band(values),
                        cov,
                    },
                )
            })
            .collect(),
    )
}

/// Parameters for [`try_gpu_weighted_polygon_exprs`].
#[derive(Debug, Clone, Copy)]
pub struct GpuWeightedExprParams<'a> {
    /// Per-pixel polygon coverage weights.
    pub cov: &'a [f64],
    /// Window width in pixels.
    pub win_w: usize,
    /// Window height in pixels.
    pub win_h: usize,
    /// Full-cell ground areas (constant or per row; see
    /// [`cogzilla_zonal::ZonalGeom::full_cell_areas`]).
    pub area_model: &'a CellAreas,
    /// Total polygon area in pixels (when known).
    pub total_poly_area_px: Option<f64>,
    /// Statistics options.
    pub opts: &'a StatsOptions,
    /// Histogram dtype for the source bands.
    pub band_dtype: HistDtype,
}

/// Try GPU-accelerated coverage- and area-weighted zonal stats over `ExprProgram` expressions.
pub fn try_gpu_weighted_polygon_exprs(
    gpu: &GpuBackend,
    band_bufs: &[(u16, Vec<f32>)],
    exprs: &[(String, crate::ExprProgram)],
    params: &GpuWeightedExprParams<'_>,
) -> Option<Vec<serde_json::Value>> {
    let GpuWeightedExprParams {
        cov,
        win_w,
        win_h,
        area_model,
        total_poly_area_px,
        opts,
        band_dtype,
    } = *params;
    if !supports_gpu_histogram(opts)
        || exprs.is_empty()
        || !GpuBackend::supports_band_count(band_bufs.len())
        || exprs.iter().any(|(_, prog)| prog.contains_where())
    {
        return None;
    }

    let band_ids: Vec<u16> = band_bufs.iter().map(|(k, _)| *k).collect();
    let weights = prepare_gpu_zonal_weights(cov, win_h, area_model, opts)?;
    let raw_slices: Vec<&[f32]> = band_bufs.iter().map(|(_, b)| b.as_slice()).collect();
    let progs: Vec<&crate::ExprProgram> = exprs.iter().map(|(_, prog)| prog).collect();
    let cfg = crate::gpu_types::WeightedZonalConfig {
        covs: &weights.cov_f32,
        win_w,
        row_areas: &weights.row_areas,
        area_weighted: opts.area_weighted,
        cov_eps: COV_EPS as f32,
        pixel_set_eps: PIXEL_SET_EPS as f32,
        num_bins: opts.histogram_bins.clamp(1, 1000),
        hist_range: opts.histogram_range,
        percentiles: &weights.pcts,
    };
    let gs_list = gpu.try_reduce_weighted_zonal_expr_stats(&band_ids, &raw_slices, &progs, &cfg)?;
    if gs_list.iter().any(|gs| gs.valid_pixels == 0) {
        return None;
    }
    Some(
        gs_list
            .iter()
            .zip(exprs.iter())
            .map(|(gs, (desc, prog))| {
                let dtype = opts
                    .hist_dtype
                    .unwrap_or(crate::statistics::expression_hist_dtype(desc, band_dtype));
                weighted_gpu_stats_to_json(
                    gs,
                    WeightedGpuStatsFormat {
                        area_scale: weights.area_scale,
                        total_poly_area_px,
                        description: desc,
                        opts,
                        dtype,
                        source: HistogramSource::Expression(prog, band_bufs),
                        cov,
                    },
                )
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests;
