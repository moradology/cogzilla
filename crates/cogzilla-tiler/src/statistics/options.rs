//! Statistics option resolution and expression/algorithm compilation.

use cogzilla_kernel::{ExprProgram, ResampleMode};
use cogzilla_raster::SampleType;

use crate::algorithm_math;
use crate::band_stats::StatsOptions;
use crate::error::TilerError;
use crate::algorithm_math::{compile_expr_or_preset, expression_parts};
use crate::style::resolve::band_math_output_type;

/// Borrowed inputs needed for [`compile_stats_parts`] and [`build_stats_options_with_bands`].
#[derive(Debug)]
pub struct StatsInputs<'a> {
    pub resample: ResampleMode,
    pub percentiles: &'a [f64],
    pub histogram_bins: Option<usize>,
    pub histogram_edges: Option<&'a [f64]>,
    pub histogram_range: Option<(f64, f64)>,
    pub categorical: bool,
    pub categories: &'a [f64],
    pub bidx: &'a [u16],
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub max_size_explicit: bool,
    pub area_weighted: bool,
    pub expr_raw: Option<&'a str>,
    pub algorithm: Option<&'a str>,
    pub cast_dtype: Option<&'a str>,
    pub threshold: f32,
    pub unscale: bool,
    pub band_math_type: Option<SampleType>,
}

/// Compiled expression parts and optional histogram dtype for statistics evaluation.
pub type CompiledStatsParts =
    (Vec<(String, ExprProgram)>, Option<cogzilla_zonal::histogram::HistDtype>);

pub fn compile_stats_parts(
    q: &StatsInputs<'_>,
    parts: Vec<(String, String)>,
    read: Option<SampleType>,
) -> Result<CompiledStatsParts, TilerError> {
    if parts.len() > 16 {
        return Err(TilerError::BadRequest(
            "expression exceeds max 16 semicolon-separated outputs".into(),
        ));
    }
    let typed = band_math_output_type(q.band_math_type, q.unscale, &parts, read);
    let composed = match q.algorithm {
        Some(alg) => {
            algorithm_math::over_results(alg, typed, q.cast_dtype, q.threshold, &parts)?
        }
        None => None,
    };
    let (parts, max_ops, hist) = match composed {
        Some(c) => (
            c.outputs,
            c.max_ops,
            c.kind
                .map(|kind| cogzilla_zonal::histogram::HistDtype::for_sample_type(kind, false)),
        ),
        None => (parts, ExprProgram::MAX_OPS, None),
    };
    let compiled = parts
        .into_iter()
        .map(|(desc, text)| Ok((desc, compile_expr_or_preset(&text, max_ops, q.bidx)?)))
        .collect::<Result<Vec<_>, TilerError>>()?;
    Ok((compiled, hist))
}

pub fn build_stats_options_with_bands(
    q: &StatsInputs<'_>,
    allow_expr: bool,
    default_bands: u16,
    read: Option<SampleType>,
) -> Result<StatsOptions, TilerError> {
    let mut opts = StatsOptions {
        resample: q.resample,
        ..StatsOptions::default()
    };
    if !q.percentiles.is_empty() {
        opts.percentiles = q.percentiles.to_vec();
    }
    if let Some(bins) = q.histogram_bins {
        opts.histogram_bins = bins;
    }
    opts.histogram_edges = q.histogram_edges.map(|e| e.to_vec());
    opts.histogram_range = q.histogram_range;
    opts.categorical = q.categorical;
    if !q.categories.is_empty() {
        opts.categories = Some(q.categories.to_vec());
    }
    if !q.bidx.is_empty() {
        opts.bidx = Some(q.bidx.to_vec());
    }
    opts.width = q.width;
    opts.height = q.height;
    opts.max_size_explicit = q.max_size_explicit;
    opts.area_weighted = q.area_weighted;
    if allow_expr && let Some(raw) = q.expr_raw {
        let parts: Vec<(String, String)> = expression_parts(raw)
            .map(|p| (p.to_string(), p.to_string()))
            .collect();
        let (compiled, hist) = compile_stats_parts(q, parts, read)?;
        for (_, prog) in &compiled {
            if prog.halo_pixels() > 0 {
                return Err(TilerError::BadRequest(format!(
                    "spatial operator '{}' requires a 2D raster neighborhood and is not supported on statistics routes",
                    prog.first_spatial_op_name().unwrap_or("focal")
                )));
            }
        }
        if !compiled.is_empty() {
            opts.expressions = Some(compiled);
        }
        if hist.is_some() {
            opts.hist_dtype = hist;
        }
    } else if allow_expr && let Some(alg_raw) = q.algorithm {
        let bands: Vec<u16> = if !q.bidx.is_empty() {
            q.bidx.to_vec()
        } else {
            (1..=default_bands.clamp(1, 16)).collect()
        };
        let alg = alg_raw.to_ascii_lowercase();
        let expr_str = algorithm_math::band_math(&alg, &bands, None, q.cast_dtype, q.threshold)
            .map_err(|e| match alg.as_str() {
                "normalizedindex" => TilerError::BadRequest(e),
                _ => TilerError::BadRequest(format!(
                    "algorithm '{alg_raw}' is not supported on statistics routes"
                )),
            })?;
        let prog = ExprProgram::compile(&expr_str).map_err(TilerError::BadRequest)?;
        opts.expressions = Some(vec![(alg_raw.to_string(), prog)]);
    }
    Ok(opts)
}

#[cfg(test)]
mod tests {
    use cogzilla_kernel::ResampleMode;
    use cogzilla_raster::SampleType;

    use crate::error::TilerError;

    use super::{StatsInputs, build_stats_options_with_bands, compile_stats_parts};

    fn default_inputs<'a>() -> StatsInputs<'a> {
        StatsInputs {
            resample: ResampleMode::Nearest,
            percentiles: &[],
            histogram_bins: None,
            histogram_edges: None,
            histogram_range: None,
            categorical: false,
            categories: &[],
            bidx: &[],
            width: None,
            height: None,
            max_size_explicit: false,
            area_weighted: false,
            expr_raw: None,
            algorithm: None,
            cast_dtype: None,
            threshold: 0.0,
            unscale: false,
            band_math_type: None,
        }
    }

    #[test]
    fn build_stats_options_populates_histogram_percentiles_and_categories() {
        let mut q = default_inputs();
        q.percentiles = &[10.0, 50.0, 90.0];
        q.histogram_bins = Some(8);
        q.histogram_edges = Some(&[0.0, 5.0, 10.0]);
        q.histogram_range = Some((0.0, 10.0));
        q.categorical = true;
        q.categories = &[1.0, 2.0];
        q.bidx = &[1, 2];
        q.width = Some(64);
        q.height = Some(32);

        let opts = build_stats_options_with_bands(&q, true, 3, Some(SampleType::Uint8)).unwrap();
        assert_eq!(opts.percentiles, vec![10.0, 50.0, 90.0]);
        assert_eq!(opts.histogram_bins, 8);
        assert_eq!(opts.histogram_edges, Some(vec![0.0, 5.0, 10.0]));
        assert_eq!(opts.histogram_range, Some((0.0, 10.0)));
        assert!(opts.categorical);
        assert_eq!(opts.categories, Some(vec![1.0, 2.0]));
        assert_eq!(opts.bidx, Some(vec![1, 2]));
        assert_eq!(opts.width, Some(64));
        assert_eq!(opts.height, Some(32));
    }

    #[test]
    fn compile_stats_parts_and_options_reject_excess_parts_spatial_ops_and_bad_algorithms() {
        let q = default_inputs();
        let too_many: Vec<(String, String)> =
            (0..17).map(|i| (format!("e{i}"), "b1".to_string())).collect();
        let err = compile_stats_parts(&q, too_many, Some(SampleType::Float32)).unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)), "got {err:?}");

        // Valid band math expression compiles
        let mut q_expr = default_inputs();
        q_expr.expr_raw = Some("(b1 - b2) / (b1 + b2)");
        let opts =
            build_stats_options_with_bands(&q_expr, true, 2, Some(SampleType::Float32)).unwrap();
        let exprs = opts.expressions.as_ref().expect("compiled expression");
        assert_eq!(exprs.len(), 1);
        assert_eq!(exprs[0].1.used_bands, vec![1, 2]);

        // Spatial focal operator rejected on statistics routes
        let mut q_spatial = default_inputs();
        q_spatial.expr_raw = Some("focal_mean(b1, 3)");
        let err = build_stats_options_with_bands(&q_spatial, true, 1, Some(SampleType::Float32))
            .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)), "got {err:?}");

        // Unsupported algorithm rejected
        let mut q_alg = default_inputs();
        q_alg.algorithm = Some("nonexistent_algorithm");
        let err = build_stats_options_with_bands(&q_alg, true, 1, Some(SampleType::Float32))
            .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)), "got {err:?}");
    }
}
