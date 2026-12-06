//! GPU-accelerated coverage- & area-weighted polygon zonal statistics helpers.
//!
//! Hosted in `cogzilla_tiler::gpu` so `#855` (`ZarrReader`) and `#856` (`StacReader`/`MosaicReader`)
//! can both invoke GPU weighted polygon reductions cleanly in parallel.

use cogzilla_zonal::{
    BandHistogram, BandStats, COV_EPS, HistDtype, PIXEL_SET_EPS, PixelAreaModel, StatCount,
    StatScalar, StatsOptions, bin_of, unsorted_weighted_counts,
    weighted_valid_percent_and_masked,
};

use crate::gpu::{GpuBackend, GpuInstr, GpuWeightedBandStats};

struct GpuZonalWeights {
    row_areas: Vec<f32>,
    area_scale: f64,
    cov_f32: Vec<f32>,
    pcts: Vec<f64>,
}

fn prepare_gpu_zonal_weights(
    cov: &[f64],
    win_h: usize,
    area_model: &PixelAreaModel,
    opts: &StatsOptions,
) -> Option<GpuZonalWeights> {
    let (row_areas, area_scale): (Vec<f32>, f64) = match area_model {
        PixelAreaModel::Constant(a) => {
            let scale = if *a > 0.0 { *a } else { 1.0 };
            (vec![(*a / scale) as f32; win_h], scale)
        }
        PixelAreaModel::PerRow(rows) => {
            if rows.len() != win_h {
                return None;
            }
            let max_a = rows.iter().copied().fold(0.0_f64, f64::max);
            let scale = if max_a > 0.0 { max_a } else { 1.0 };
            (rows.iter().map(|&a| (a / scale) as f32).collect(), scale)
        }
        PixelAreaModel::Lattice { .. }
        | PixelAreaModel::Separable { .. }
        | PixelAreaModel::Covered { .. }
        | PixelAreaModel::PerCell { .. } => return None,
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
struct WeightedGpuStatsFormat<'a> {
    area_scale: f64,
    total_poly_area_px: Option<f64>,
    description: &'a str,
    opts: &'a StatsOptions,
    dtype: HistDtype,
    values: Option<(&'a [f32], &'a [f64])>,
}

fn weighted_gpu_stats_to_json(
    gs: &GpuWeightedBandStats,
    fmt: WeightedGpuStatsFormat<'_>,
) -> serde_json::Value {
    let WeightedGpuStatsFormat {
        area_scale,
        total_poly_area_px,
        description,
        opts,
        dtype,
        values,
    } = fmt;
    let edges = opts.histogram_bin_edges(Some((gs.min, gs.max)), dtype);
    let histogram = BandHistogram::from_edges(edges, |edges| {
        let counts = match values {
            Some((v, cov)) => unsorted_weighted_counts(v, cov, COV_EPS, &edges),
            None if gs.min == gs.max => {
                let mut c = vec![0.0f64; edges.len().saturating_sub(1)];
                if let Some(b) = bin_of(&edges, gs.min) {
                    c[b] = gs.count_cov;
                }
                c
            }
            None => gs.hist_counts.clone(),
        };
        BandHistogram::NumericFloat(counts, edges)
    });
    let count_out = cogzilla_zonal::reducers::snap_count(gs.count_cov);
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

/// Try GPU-accelerated coverage- and area-weighted zonal stats over raw `f32` band planes.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(feature = "server-compat"), allow(unreachable_pub))]
pub fn try_gpu_weighted_polygon_bands(
    gpu: &GpuBackend,
    bands: &[(&str, &[f32])],
    cov: &[f64],
    win_w: usize,
    win_h: usize,
    area_model: &PixelAreaModel,
    total_poly_area_px: Option<f64>,
    opts: &StatsOptions,
) -> Option<Vec<serde_json::Value>> {
    if opts.categorical || opts.histogram_edges.is_some() || bands.is_empty() {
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
                        values: Some((values, cov)),
                    },
                )
            })
            .collect(),
    )
}

/// Parameters for [`try_gpu_weighted_polygon_exprs`].
#[derive(Debug, Clone, Copy)]
#[cfg_attr(not(feature = "server-compat"), allow(unreachable_pub))]
pub struct GpuWeightedExprParams<'a> {
    /// Per-pixel polygon coverage weights.
    pub cov: &'a [f64],
    /// Window width in pixels.
    pub win_w: usize,
    /// Window height in pixels.
    pub win_h: usize,
    /// Ellipsoidal pixel area model.
    pub area_model: &'a PixelAreaModel,
    /// Total polygon area in pixels (when known).
    pub total_poly_area_px: Option<f64>,
    /// Statistics options.
    pub opts: &'a StatsOptions,
    /// Histogram dtype for the source bands.
    pub band_dtype: HistDtype,
}

/// Try GPU-accelerated coverage- and area-weighted zonal stats over `ExprProgram` expressions.
#[cfg_attr(not(feature = "server-compat"), allow(unreachable_pub))]
pub fn try_gpu_weighted_polygon_exprs(
    gpu: &GpuBackend,
    band_bufs: &[(u16, Vec<f32>)],
    exprs: &[(String, cogzilla_kernel::ExprProgram)],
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
    if opts.categorical
        || opts.histogram_edges.is_some()
        || exprs.is_empty()
        || !GpuBackend::supports_band_count(band_bufs.len())
        || exprs.iter().any(|(_, prog)| prog.contains_where())
    {
        return None;
    }

    let mut compiled: Vec<(Vec<GpuInstr>, u32)> = Vec::with_capacity(exprs.len());
    for (_, prog) in exprs {
        let mut instrs = GpuBackend::compile_expr_to_gpu(prog).ok()?;
        let mut band_mask = 0u32;
        let mut slot_remap: Vec<u32> = Vec::with_capacity(prog.used_bands.len());
        for &b1 in &prog.used_bands {
            let shared_idx = band_bufs.iter().position(|(k, _)| *k == b1)?;
            slot_remap.push(shared_idx as u32);
            band_mask |= 1u32 << (shared_idx as u32);
        }
        for ins in &mut instrs {
            if ins.opcode == 1 {
                let local = ins.imm_u32 as usize;
                ins.imm_u32 = *slot_remap.get(local)?;
            }
        }
        compiled.push((instrs, band_mask));
    }

    let weights = prepare_gpu_zonal_weights(cov, win_h, area_model, opts)?;
    let raw_slices: Vec<&[f32]> = band_bufs.iter().map(|(_, b)| b.as_slice()).collect();
    let expr_refs: Vec<(&[GpuInstr], u32)> = compiled
        .iter()
        .map(|(ins, mask)| (ins.as_slice(), *mask))
        .collect();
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
    let gs_list = gpu.try_reduce_weighted_zonal_expr_stats(&raw_slices, &expr_refs, &cfg)?;
    if gs_list.iter().any(|gs| gs.valid_pixels == 0) {
        return None;
    }
    Some(
        gs_list
            .iter()
            .zip(exprs.iter())
            .map(|(gs, (desc, _))| {
                let dtype = opts
                    .hist_dtype
                    .unwrap_or(HistDtype::for_expression(desc, band_dtype));
                weighted_gpu_stats_to_json(
                    gs,
                    WeightedGpuStatsFormat {
                        area_scale: weights.area_scale,
                        total_poly_area_px,
                        description: desc,
                        opts,
                        dtype,
                        values: None,
                    },
                )
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_kernel::ExprProgram;
    use cogzilla_proj::CrsModel;
    use cogzilla_raster::Affine2D;
    use cogzilla_zonal::{WeightedGeom, WeightedStatsParams, compute_weighted_band_stats_with_params};

    fn sample_gpu_stats() -> GpuWeightedBandStats {
        GpuWeightedBandStats {
            valid_pixels: 4,
            masked_pixels: 2,
            count_cov: 3.5,
            sum_cov: 85.0,
            w_total: 3.5,
            area_valid_m2: 1.75,
            min: 10.0,
            max: 40.0,
            mean: 24.285_714_285_714_285,
            std: 10.5,
            median: 25.0,
            majority: 20.0,
            minority: 40.0,
            unique_bins: 4,
            percentiles: vec![(2.0, 10.5), (98.0, 39.5)],
            hist_counts: vec![1.0, 1.5, 0.5, 0.5],
            hist_edges: vec![10.0, 17.5, 25.0, 32.5, 40.0],
        }
    }

    fn test_gpu_backend() -> Option<std::sync::Arc<GpuBackend>> {
        if let Some(gpu) = GpuBackend::try_init(0) {
            return Some(gpu);
        }
        #[cfg(not(all(feature = "gpu", not(target_arch = "wasm32"))))]
        {
            Some(std::sync::Arc::new(GpuBackend::default()))
        }
        #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
        {
            None
        }
    }

    // -------------------------------------------------------------------------
    // prepare_gpu_zonal_weights
    // -------------------------------------------------------------------------

    #[test]
    fn prepare_weights_constant_positive_area_normalizes_to_ones() {
        let cov = vec![0.0, 0.25, 0.5, 1.0];
        let opts = StatsOptions::default();
        let w = prepare_gpu_zonal_weights(&cov, 2, &PixelAreaModel::Constant(125.0), &opts)
            .expect("Constant area model should be eligible");
        assert_eq!(w.area_scale, 125.0);
        assert_eq!(w.row_areas, vec![1.0f32, 1.0f32]);
        assert_eq!(w.cov_f32, vec![0.0f32, 0.25, 0.5, 1.0]);
        assert_eq!(w.pcts, vec![2.0, 98.0]);
    }

    #[test]
    fn prepare_weights_constant_non_positive_area_uses_unit_scale() {
        let cov = vec![0.5, 1.0];
        let opts = StatsOptions::default();

        let w_zero = prepare_gpu_zonal_weights(&cov, 2, &PixelAreaModel::Constant(0.0), &opts)
            .expect("zero constant area should still return Some");
        assert_eq!(w_zero.area_scale, 1.0);
        assert_eq!(w_zero.row_areas, vec![0.0f32, 0.0f32]);

        let w_neg = prepare_gpu_zonal_weights(&cov, 2, &PixelAreaModel::Constant(-4.0), &opts)
            .expect("negative constant area uses scale=1.0");
        assert_eq!(w_neg.area_scale, 1.0);
        assert_eq!(w_neg.row_areas, vec![-4.0f32, -4.0f32]);
    }

    #[test]
    fn prepare_weights_per_row_normalizes_by_max_and_checks_length() {
        let cov = vec![1.0; 8];
        let opts = StatsOptions::default();
        let rows = vec![10.0, 25.0, 50.0, 20.0];

        let w = prepare_gpu_zonal_weights(&cov, 4, &PixelAreaModel::PerRow(rows.clone()), &opts)
            .expect("matching PerRow length should be eligible");
        assert_eq!(w.area_scale, 50.0);
        assert_eq!(w.row_areas, vec![0.2f32, 0.5, 1.0, 0.4]);

        // Mismatched row count must be rejected.
        assert!(
            prepare_gpu_zonal_weights(&cov, 3, &PixelAreaModel::PerRow(rows), &opts).is_none()
        );

        // All-zero PerRow falls back to unit scale without NaN/inf.
        let w_zero =
            prepare_gpu_zonal_weights(&cov, 2, &PixelAreaModel::PerRow(vec![0.0, 0.0]), &opts)
                .expect("all-zero PerRow should use unit scale");
        assert_eq!(w_zero.area_scale, 1.0);
        assert_eq!(w_zero.row_areas, vec![0.0f32, 0.0f32]);
    }

    #[test]
    fn prepare_weights_rejects_unsupported_area_models() {
        let cov = vec![1.0; 4];
        let opts = StatsOptions::default();

        let lattice = PixelAreaModel::Lattice {
            nx: 2,
            ny: 2,
            vals: vec![100.0; 4],
            win_w: 2,
            win_h: 2,
        };
        assert!(prepare_gpu_zonal_weights(&cov, 2, &lattice, &opts).is_none());

        let separable = PixelAreaModel::Separable {
            col_widths: vec![10.0, 10.0],
            row_factors: vec![10.0, 10.0],
        };
        assert!(prepare_gpu_zonal_weights(&cov, 2, &separable, &opts).is_none());

        let per_cell = PixelAreaModel::PerCell {
            vals: vec![100.0; 4],
            win_w: 2,
        };
        assert!(prepare_gpu_zonal_weights(&cov, 2, &per_cell, &opts).is_none());
    }

    #[test]
    fn prepare_weights_percentiles_default_and_custom() {
        let cov = vec![1.0; 4];
        let area = PixelAreaModel::Constant(10.0);

        let empty_pcts = StatsOptions {
            percentiles: vec![],
            ..StatsOptions::default()
        };
        let w_default = prepare_gpu_zonal_weights(&cov, 2, &area, &empty_pcts).unwrap();
        assert_eq!(w_default.pcts, vec![2.0, 98.0]);

        let custom_pcts = StatsOptions {
            percentiles: vec![5.0, 25.0, 75.0, 95.0],
            ..StatsOptions::default()
        };
        let w_custom = prepare_gpu_zonal_weights(&cov, 2, &area, &custom_pcts).unwrap();
        assert_eq!(w_custom.pcts, vec![5.0, 25.0, 75.0, 95.0]);
    }

    #[test]
    fn prepare_weights_parallel_cov_f32_conversion_matches_scalar() {
        // Exceeds the 256*256 parallel threshold with a non-multiple-of-threads remainder.
        let n = 256 * 256 + 37;
        let cov: Vec<f64> = (0..n).map(|i| ((i % 1000) as f64) / 999.0).collect();
        let opts = StatsOptions::default();

        let w = prepare_gpu_zonal_weights(&cov, 256, &PixelAreaModel::Constant(10.0), &opts)
            .expect("large cov buffer should succeed");
        assert_eq!(w.cov_f32.len(), n);
        for (i, (&got, &src)) in w.cov_f32.iter().zip(cov.iter()).enumerate() {
            assert_eq!(got, src as f32, "mismatch at index {i}");
        }
    }

    #[test]
    fn prepare_weights_with_built_geographic_and_projected_crs_models() {
        let opts = StatsOptions::default();
        let cov = vec![1.0; 16];

        // Geographic EPSG:4326 spanning 0°..40°N: cell area shrinks with latitude -> PerRow.
        let geo_affine = Affine2D {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            e: -10.0,
            f: 40.0,
        };
        let geo_model = PixelAreaModel::build(&CrsModel::Geographic, &geo_affine, 0, 0, 4, 4);
        assert!(matches!(geo_model, PixelAreaModel::PerRow(_)));
        let w_geo = prepare_gpu_zonal_weights(&cov, 4, &geo_model, &opts)
            .expect("Geographic PerRow model should be eligible");
        assert_eq!(w_geo.row_areas.len(), 4);
        assert!(w_geo.area_scale > 0.0);
        // Southernmost row (closest to equator) has the largest area -> normalized to 1.0.
        assert!((w_geo.row_areas[3] - 1.0).abs() < 1e-6);
        assert!(w_geo.row_areas[0] < w_geo.row_areas[3]);

        // Small UTM window (10 m pixels): constant area -> Constant.
        let utm_affine = Affine2D {
            a: 10.0,
            b: 0.0,
            c: 500_000.0,
            d: 0.0,
            e: -10.0,
            f: 4_500_000.0,
        };
        let utm_crs = CrsModel::from_epsg(32632).expect("UTM 32N should resolve");
        let utm_model = PixelAreaModel::build(&utm_crs, &utm_affine, 0, 0, 4, 4);
        let w_utm = prepare_gpu_zonal_weights(&cov, 4, &utm_model, &opts)
            .expect("small UTM model should be eligible");
        assert_eq!(w_utm.row_areas.len(), 4);
        assert!((w_utm.area_scale - 100.0).abs() < 0.5);
        assert!(w_utm.row_areas.iter().all(|&r| (r - 1.0).abs() < 1e-5));
    }

    // -------------------------------------------------------------------------
    // weighted_gpu_stats_to_json
    // -------------------------------------------------------------------------

    #[test]
    fn stats_to_json_with_values_recomputes_histogram_and_formats_all_fields() {
        let mut gs = sample_gpu_stats();
        // Near-integer count should snap cleanly via `snap_near_int`.
        gs.count_cov = 3.999_999_999_9;
        let opts = StatsOptions {
            histogram_bins: 4,
            percentiles: vec![2.0, 98.0],
            ..StatsOptions::default()
        };
        let values = [10.0f32, 20.0, 30.0, 40.0, f32::NAN, 99.0];
        let cov = [1.0, 1.0, 1.0, 1.0, 1.0, 0.0];

        let json = weighted_gpu_stats_to_json(
            &gs,
            WeightedGpuStatsFormat {
                area_scale: 100.0,
                total_poly_area_px: Some(6.0),
                description: "band_1",
                opts: &opts,
                dtype: HistDtype::Float32,
                values: Some((&values, &cov)),
            },
        );

        assert_eq!(json["min"].as_f64().unwrap(), 10.0);
        assert_eq!(json["max"].as_f64().unwrap(), 40.0);
        assert!((json["mean"].as_f64().unwrap() - gs.mean).abs() < 1e-12);
        assert_eq!(json["std"].as_f64().unwrap(), 10.5);
        assert_eq!(json["sum"].as_f64().unwrap(), 85.0);
        assert_eq!(json["count"].as_f64().unwrap(), 4.0);
        assert_eq!(json["median"].as_f64().unwrap(), 25.0);
        assert_eq!(json["majority"].as_f64().unwrap(), 20.0);
        assert_eq!(json["minority"].as_f64().unwrap(), 40.0);
        assert_eq!(json["unique"].as_f64().unwrap(), 4.0);
        assert_eq!(json["valid_pixels"].as_f64().unwrap(), 4.0);
        assert_eq!(json["percentile_2"].as_f64().unwrap(), 10.5);
        assert_eq!(json["percentile_98"].as_f64().unwrap(), 39.5);
        assert_eq!(json["area"].as_f64().unwrap(), 175.0);
        assert_eq!(json["description"].as_str().unwrap(), "band_1");
        assert!(json.get("categories").is_none());
        assert!(json.get("category_areas").is_none());
        assert!(json.get("length").is_none());

        let (expected_vp, expected_mp) =
            weighted_valid_percent_and_masked(gs.count_cov, gs.valid_pixels, gs.masked_pixels, Some(6.0));
        assert!((json["valid_percent"].as_f64().unwrap() - expected_vp).abs() < 1e-12);
        assert!((json["masked_pixels"].as_f64().unwrap() - expected_mp).abs() < 1e-12);

        // Histogram recomputed from `(values, cov)`: NaN and zero-cov pixels excluded.
        let hist = json["histogram"].as_array().unwrap();
        let counts: Vec<f64> = hist[0]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let edges: Vec<f64> = hist[1]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        assert_eq!(edges.len(), 5);
        assert_eq!(counts.len(), 4);
        assert!((counts.iter().sum::<f64>() - 4.0).abs() < 1e-12);
    }

    #[test]
    fn stats_to_json_without_values_uses_gpu_hist_counts_and_omits_empty_description() {
        let gs = sample_gpu_stats();
        let opts = StatsOptions {
            histogram_bins: 4,
            ..StatsOptions::default()
        };

        let json = weighted_gpu_stats_to_json(
            &gs,
            WeightedGpuStatsFormat {
                area_scale: 10.0,
                total_poly_area_px: None,
                description: "",
                opts: &opts,
                dtype: HistDtype::Float32,
                values: None,
            },
        );

        assert!(json.get("description").is_none());
        assert_eq!(json["area"].as_f64().unwrap(), 17.5);
        assert_eq!(json["count"].as_f64().unwrap(), 3.5);
        let counts: Vec<f64> = json["histogram"][0]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        assert_eq!(counts, gs.hist_counts);
    }

    #[test]
    fn stats_to_json_constant_value_without_values_places_mass_in_single_bin() {
        let mut gs = sample_gpu_stats();
        gs.min = 42.0;
        gs.max = 42.0;
        gs.mean = 42.0;
        gs.std = 0.0;
        gs.median = 42.0;
        gs.majority = 42.0;
        gs.minority = 42.0;
        gs.unique_bins = 1;
        gs.count_cov = 7.25;
        gs.hist_counts = vec![]; // ignored when min == max and values is None

        let opts = StatsOptions {
            histogram_bins: 5,
            ..StatsOptions::default()
        };
        let json = weighted_gpu_stats_to_json(
            &gs,
            WeightedGpuStatsFormat {
                area_scale: 1.0,
                total_poly_area_px: None,
                description: "const",
                opts: &opts,
                dtype: HistDtype::Float32,
                values: None,
            },
        );

        let counts: Vec<f64> = json["histogram"][0]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let edges: Vec<f64> = json["histogram"][1]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        assert_eq!(counts.len(), edges.len() - 1);
        let expected_bin = bin_of(&edges, 42.0).expect("42.0 must fall in a bin");
        for (idx, &c) in counts.iter().enumerate() {
            if idx == expected_bin {
                assert_eq!(c, 7.25);
            } else {
                assert_eq!(c, 0.0);
            }
        }
    }

    #[test]
    fn stats_to_json_zero_valid_all_masked() {
        let gs = GpuWeightedBandStats {
            valid_pixels: 0,
            masked_pixels: 8,
            count_cov: 0.0,
            sum_cov: 0.0,
            w_total: 0.0,
            area_valid_m2: 0.0,
            min: 0.0,
            max: 0.0,
            mean: 0.0,
            std: 0.0,
            median: 0.0,
            majority: 0.0,
            minority: 0.0,
            unique_bins: 0,
            percentiles: vec![],
            hist_counts: vec![0.0; 4],
            hist_edges: vec![0.0, 0.25, 0.5, 0.75, 1.0],
        };
        let opts = StatsOptions {
            histogram_bins: 4,
            ..StatsOptions::default()
        };
        let json = weighted_gpu_stats_to_json(
            &gs,
            WeightedGpuStatsFormat {
                area_scale: 50.0,
                total_poly_area_px: Some(8.0),
                description: "empty",
                opts: &opts,
                dtype: HistDtype::Float32,
                values: Some((&[f32::NAN; 8], &[1.0; 8])),
            },
        );
        assert_eq!(json["valid_pixels"].as_f64().unwrap(), 0.0);
        assert_eq!(json["masked_pixels"].as_f64().unwrap(), 8.0);
        assert_eq!(json["valid_percent"].as_f64().unwrap(), 0.0);
        assert_eq!(json["count"].as_f64().unwrap(), 0.0);
        assert_eq!(json["area"].as_f64().unwrap(), 0.0);
        let counts: Vec<f64> = json["histogram"][0]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        assert!(counts.iter().all(|&c| c == 0.0));
    }

    // -------------------------------------------------------------------------
    // try_gpu_weighted_polygon_bands & try_gpu_weighted_polygon_exprs guards
    // -------------------------------------------------------------------------

    #[test]
    fn bands_early_none_guards() {
        let Some(gpu) = test_gpu_backend() else {
            return;
        };
        let vals = vec![1.0f32, 2.0, 3.0, 4.0];
        let cov = vec![1.0; 4];
        let area = PixelAreaModel::Constant(10.0);
        let bands = [("b1", vals.as_slice())];

        // categorical == true -> None
        let cat_opts = StatsOptions {
            categorical: true,
            ..StatsOptions::default()
        };
        assert!(
            try_gpu_weighted_polygon_bands(&gpu, &bands, &cov, 2, 2, &area, None, &cat_opts)
                .is_none()
        );

        // explicit histogram_edges -> None
        let edges_opts = StatsOptions {
            histogram_edges: Some(vec![0.0, 2.5, 5.0]),
            ..StatsOptions::default()
        };
        assert!(
            try_gpu_weighted_polygon_bands(&gpu, &bands, &cov, 2, 2, &area, None, &edges_opts)
                .is_none()
        );

        // empty bands -> None
        let default_opts = StatsOptions::default();
        assert!(
            try_gpu_weighted_polygon_bands(&gpu, &[], &cov, 2, 2, &area, None, &default_opts)
                .is_none()
        );

        // unsupported area model -> None
        let unsupported = PixelAreaModel::PerCell {
            vals: vec![10.0; 4],
            win_w: 2,
        };
        assert!(
            try_gpu_weighted_polygon_bands(
                &gpu,
                &bands,
                &cov,
                2,
                2,
                &unsupported,
                None,
                &default_opts
            )
            .is_none()
        );

        // PerRow length mismatch -> None
        let bad_rows = PixelAreaModel::PerRow(vec![10.0]);
        assert!(
            try_gpu_weighted_polygon_bands(
                &gpu,
                &bands,
                &cov,
                2,
                2,
                &bad_rows,
                None,
                &default_opts
            )
            .is_none()
        );

        // All-masked (zero coverage) -> None (even on large windows)
        let zero_cov = vec![0.0; 4];
        assert!(
            try_gpu_weighted_polygon_bands(
                &gpu,
                &bands,
                &zero_cov,
                2,
                2,
                &area,
                None,
                &default_opts
            )
            .is_none()
        );
    }

    #[test]
    fn exprs_early_none_guards() {
        let Some(gpu) = test_gpu_backend() else {
            return;
        };
        let band_bufs = vec![(1u16, vec![1.0f32; 4]), (2u16, vec![2.0f32; 4])];
        let cov = vec![1.0; 4];
        let area = PixelAreaModel::Constant(10.0);
        let prog = ExprProgram::compile("b1 + b2").expect("valid expr");
        let exprs = vec![("b1 + b2".to_string(), prog)];
        let default_opts = StatsOptions::default();
        fn make_params<'a>(
            cov: &'a [f64],
            opts: &'a StatsOptions,
            area_model: &'a PixelAreaModel,
        ) -> GpuWeightedExprParams<'a> {
            GpuWeightedExprParams {
                cov,
                win_w: 2,
                win_h: 2,
                area_model,
                total_poly_area_px: None,
                opts,
                band_dtype: HistDtype::Float32,
            }
        }

        // categorical == true -> None
        let cat_opts = StatsOptions {
            categorical: true,
            ..StatsOptions::default()
        };
        assert!(
            try_gpu_weighted_polygon_exprs(
                &gpu,
                &band_bufs,
                &exprs,
                &make_params(&cov, &cat_opts, &area)
            )
            .is_none()
        );

        // explicit histogram_edges -> None
        let edges_opts = StatsOptions {
            histogram_edges: Some(vec![0.0, 5.0]),
            ..StatsOptions::default()
        };
        assert!(
            try_gpu_weighted_polygon_exprs(
                &gpu,
                &band_bufs,
                &exprs,
                &make_params(&cov, &edges_opts, &area)
            )
            .is_none()
        );

        // empty exprs -> None
        assert!(
            try_gpu_weighted_polygon_exprs(
                &gpu,
                &band_bufs,
                &[],
                &make_params(&cov, &default_opts, &area)
            )
            .is_none()
        );

        // empty band_bufs -> None
        assert!(
            try_gpu_weighted_polygon_exprs(
                &gpu,
                &[],
                &exprs,
                &make_params(&cov, &default_opts, &area)
            )
            .is_none()
        );

        // > 8 band_bufs -> None
        let nine_bands: Vec<(u16, Vec<f32>)> = (1..=9).map(|b| (b, vec![1.0f32; 4])).collect();
        assert!(
            try_gpu_weighted_polygon_exprs(
                &gpu,
                &nine_bands,
                &exprs,
                &make_params(&cov, &default_opts, &area)
            )
            .is_none()
        );

        // expression containing `where(...)` -> None
        let where_prog = ExprProgram::compile("where(b1 > 0, b1, b2)").expect("valid where expr");
        assert!(where_prog.contains_where());
        let where_exprs = vec![("where".to_string(), where_prog)];
        assert!(
            try_gpu_weighted_polygon_exprs(
                &gpu,
                &band_bufs,
                &where_exprs,
                &make_params(&cov, &default_opts, &area)
            )
            .is_none()
        );

        // expression referencing missing band b3 -> None
        let missing_prog = ExprProgram::compile("b1 + b3").expect("valid expr");
        let missing_exprs = vec![("b1 + b3".to_string(), missing_prog)];
        assert!(
            try_gpu_weighted_polygon_exprs(
                &gpu,
                &band_bufs,
                &missing_exprs,
                &make_params(&cov, &default_opts, &area)
            )
            .is_none()
        );

        // unsupported area model -> None
        let unsupported = PixelAreaModel::Separable {
            col_widths: vec![1.0, 1.0],
            row_factors: vec![1.0, 1.0],
        };
        assert!(
            try_gpu_weighted_polygon_exprs(
                &gpu,
                &band_bufs,
                &exprs,
                &make_params(&cov, &default_opts, &unsupported)
            )
            .is_none()
        );
    }

    // -------------------------------------------------------------------------
    // GPU-vs-CPU parity (runs when a real GPU adapter is available; skips cleanly otherwise)
    // -------------------------------------------------------------------------

    #[test]
    fn gpu_bands_parity_with_cpu_weighted_stats() {
        let Some(gpu) = GpuBackend::try_init(0) else {
            return;
        };

        // 512x512 exceeds both discrete (256^2) and unified-memory (512^2) GPU thresholds.
        let win_w = 512usize;
        let win_h = 512usize;
        let n = win_w * win_h;

        let mut b1 = Vec::with_capacity(n);
        let mut b2 = Vec::with_capacity(n);
        let mut cov = Vec::with_capacity(n);
        for r in 0..win_h {
            for c in 0..win_w {
                let idx = r * win_w + c;
                let v1 = if idx.is_multiple_of(37) {
                    f32::NAN
                } else {
                    ((idx % 200) as f32) * 0.5 + 10.0
                };
                let v2 = if idx.is_multiple_of(53) {
                    f32::NAN
                } else {
                    ((idx % 100) as f32) * 1.25 - 20.0
                };
                let cv = match idx % 7 {
                    0 => 0.0,
                    1 => 0.25,
                    2 => 0.75,
                    _ => 1.0,
                };
                b1.push(v1);
                b2.push(v2);
                cov.push(cv);
            }
        }

        let row_areas: Vec<f64> = (0..win_h)
            .map(|r| 100.0 * (1.0 - 0.3 * (r as f64) / (win_h as f64)))
            .collect();
        let area_model = PixelAreaModel::PerRow(row_areas);
        let total_poly_area_px = Some(cov.iter().sum::<f64>());
        let opts = StatsOptions {
            histogram_bins: 10,
            percentiles: vec![2.0, 50.0, 98.0],
            area_weighted: true,
            ..StatsOptions::default()
        };

        let gpu_res = try_gpu_weighted_polygon_bands(
            &gpu,
            &[("b1", b1.as_slice()), ("b2", b2.as_slice())],
            &cov,
            win_w,
            win_h,
            &area_model,
            total_poly_area_px,
            &opts,
        )
        .expect("GPU weighted polygon bands should succeed on 512x512");
        assert_eq!(gpu_res.len(), 2);

        for ((desc, pixels), gpu_json) in [("b1", &b1), ("b2", &b2)].into_iter().zip(gpu_res.iter())
        {
            let cpu_json = compute_weighted_band_stats_with_params(
                pixels,
                &WeightedStatsParams {
                    cov: &cov,
                    win_w,
                    win_h,
                    geom: WeightedGeom::Polygon {
                        area_model: &area_model,
                        total_area_px: total_poly_area_px,
                    },
                    area_weighted: opts.area_weighted,
                    description: desc,
                    opts: &opts,
                },
            );

            assert_eq!(gpu_json["min"], cpu_json["min"]);
            assert_eq!(gpu_json["max"], cpu_json["max"]);
            assert_eq!(gpu_json["valid_pixels"], cpu_json["valid_pixels"]);
            assert_eq!(gpu_json["masked_pixels"], cpu_json["masked_pixels"]);
            assert_eq!(gpu_json["description"], cpu_json["description"]);

            for key in ["mean", "std", "count", "sum", "area", "valid_percent"] {
                let g = gpu_json[key].as_f64().unwrap();
                let c = cpu_json[key].as_f64().unwrap();
                let tol = (c.abs() * 1e-3).max(1e-3);
                assert!(
                    (g - c).abs() <= tol,
                    "band {desc} field {key} mismatch: gpu={g} cpu={c} tol={tol}"
                );
            }
        }

        // All-NaN band must trigger the `valid_pixels == 0` -> `None` guard on GPU too.
        let all_nan = vec![f32::NAN; n];
        assert!(
            try_gpu_weighted_polygon_bands(
                &gpu,
                &[("nan", all_nan.as_slice())],
                &cov,
                win_w,
                win_h,
                &area_model,
                total_poly_area_px,
                &opts,
            )
            .is_none()
        );
    }

    #[test]
    fn gpu_exprs_parity_with_cpu_weighted_stats() {
        let Some(gpu) = GpuBackend::try_init(0) else {
            return;
        };

        let win_w = 512usize;
        let win_h = 512usize;
        let n = win_w * win_h;

        // Use non-sequential band IDs (2 and 5) to exercise slot remapping in `try_gpu_weighted_polygon_exprs`.
        let b2: Vec<f32> = (0..n)
            .map(|i| {
                if i.is_multiple_of(41) {
                    f32::NAN
                } else {
                    ((i % 150) as f32) + 20.0
                }
            })
            .collect();
        let b5: Vec<f32> = (0..n).map(|i| ((i % 90) as f32) + 5.0).collect();
        let cov: Vec<f64> = (0..n)
            .map(|i| match i % 5 {
                0 => 0.0,
                1 => 0.5,
                _ => 1.0,
            })
            .collect();

        let area_model = PixelAreaModel::Constant(25.0);
        let total_poly_area_px = Some(cov.iter().sum::<f64>());
        let opts = StatsOptions {
            histogram_bins: 10,
            percentiles: vec![2.0, 98.0],
            area_weighted: true,
            ..StatsOptions::default()
        };

        let expr_str = "(b2 - b5) / (b2 + b5)";
        let prog = ExprProgram::compile(expr_str).expect("valid expression");
        let band_bufs = vec![(2u16, b2.clone()), (5u16, b5.clone())];
        let exprs = vec![(expr_str.to_string(), prog.clone())];

        let gpu_res = try_gpu_weighted_polygon_exprs(
            &gpu,
            &band_bufs,
            &exprs,
            &GpuWeightedExprParams {
                cov: &cov,
                win_w,
                win_h,
                area_model: &area_model,
                total_poly_area_px,
                opts: &opts,
                band_dtype: HistDtype::Float32,
            },
        )
        .expect("GPU weighted polygon exprs should succeed on 512x512");
        assert_eq!(gpu_res.len(), 1);
        let gpu_json = &gpu_res[0];

        // Reference CPU evaluation of the same expression.
        let cpu_px: Vec<f32> = (0..n)
            .map(|i| {
                if cov[i] <= COV_EPS || !b2[i].is_finite() || !b5[i].is_finite() {
                    f32::NAN
                } else {
                    let r = prog.eval(&[b2[i], b5[i]]);
                    if r.is_finite() { r } else { f32::NAN }
                }
            })
            .collect();
        let cpu_json = compute_weighted_band_stats_with_params(
            &cpu_px,
            &WeightedStatsParams {
                cov: &cov,
                win_w,
                win_h,
                geom: WeightedGeom::Polygon {
                    area_model: &area_model,
                    total_area_px: total_poly_area_px,
                },
                area_weighted: opts.area_weighted,
                description: expr_str,
                opts: &opts,
            },
        );

        assert_eq!(gpu_json["valid_pixels"], cpu_json["valid_pixels"]);
        assert_eq!(gpu_json["description"], cpu_json["description"]);
        for key in ["min", "max", "mean", "std", "count", "sum", "area", "valid_percent"] {
            let g = gpu_json[key].as_f64().unwrap();
            let c = cpu_json[key].as_f64().unwrap();
            let tol = (c.abs() * 1e-3).max(1e-3);
            assert!(
                (g - c).abs() <= tol,
                "expr field {key} mismatch: gpu={g} cpu={c} tol={tol}"
            );
        }
    }
}
