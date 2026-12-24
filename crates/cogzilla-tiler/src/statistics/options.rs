//! Statistics option resolution and expression/algorithm compilation.

use crate::ExprProgram;
use cogzilla_kernel::ResampleMode;
use cogzilla_raster::SampleType;

use crate::algorithm_math;
use crate::algorithm_math::{compile_expr_or_preset, expression_parts};
use crate::band_stats::StatsOptions;
use crate::error::TilerError;
use crate::output::select::DefaultBands;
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
pub type CompiledStatsParts = (
    Vec<(String, ExprProgram)>,
    Option<cogzilla_zonal::histogram::HistDtype>,
);

pub fn compile_stats_parts(
    q: &StatsInputs<'_>,
    parts: Vec<(String, String)>,
    read: Option<SampleType>,
    data_bands: DefaultBands,
) -> Result<CompiledStatsParts, TilerError> {
    if parts.len() > 16 {
        return Err(TilerError::BadRequest(
            "expression exceeds max 16 semicolon-separated outputs".into(),
        ));
    }
    let typed = band_math_output_type(q.band_math_type, q.unscale, &parts, read);
    let composed = match q.algorithm {
        Some(alg) => algorithm_math::over_results(alg, typed, q.cast_dtype, q.threshold, &parts)?,
        None => None,
    };
    let (parts, max_ops, hist) = match composed {
        Some(c) => (
            c.outputs,
            c.max_ops,
            c.kind
                .map(|kind| cogzilla_zonal::hist_dtype_for(kind, false)),
        ),
        None => (parts, ExprProgram::MAX_OPS, None),
    };
    let compiled = parts
        .into_iter()
        .map(|(desc, text)| {
            let prog = compile_expr_or_preset(&text, max_ops, q.bidx, data_bands)?;
            Ok((desc, prog))
        })
        .collect::<Result<Vec<_>, TilerError>>()?;
    Ok((compiled, hist))
}

pub fn build_stats_options_with_bands(
    q: &StatsInputs<'_>,
    allow_expr: bool,
    default_bands: impl Into<DefaultBands>,
    read: Option<SampleType>,
) -> Result<StatsOptions, TilerError> {
    let mut opts = StatsOptions {
        resample: q.resample,
        ..StatsOptions::default()
    };
    let default_bands = default_bands.into();
    if !q.percentiles.is_empty() {
        opts.percentiles = q.percentiles.to_vec();
    }
    if let Some(bins) = q.histogram_bins {
        opts.histogram_bins = crate::HistogramBins::try_from(bins)
            .map_err(|msg| TilerError::BadRequest(msg.into()))?
            .get() as usize;
    }
    opts.histogram_edges = q.histogram_edges.map(|e| e.to_vec());
    opts.histogram_range = q.histogram_range;
    opts.categorical = q.categorical;
    if !q.categories.is_empty() {
        opts.categories = Some(q.categories.to_vec());
    }
    if !q.bidx.is_empty() {
        crate::validate_bidx_selection(q.bidx, usize::MAX).map_err(TilerError::BadRequest)?;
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
        let (compiled, hist) = compile_stats_parts(q, parts, read, default_bands)?;
        for (_, prog) in &compiled {
            if prog.halo_pixels() > 0 {
                return Err(TilerError::BadRequest(format!(
                    "spatial operator '{}' requires a 2D raster neighborhood and is not supported on statistics routes",
                    prog.first_spatial_op_name().unwrap_or("focal")
                )));
            }
        }
        if !compiled.is_empty() {
            opts.expressions = Some(crate::ExprProgram::unwrap_all(compiled));
        }
        if hist.is_some() {
            opts.hist_dtype = hist;
        }
    } else if allow_expr && let Some(alg_raw) = q.algorithm {
        let bands: Vec<u16> = if !q.bidx.is_empty() {
            q.bidx.to_vec()
        } else {
            default_bands.iter().take(16).collect()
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
        opts.expressions = Some(vec![(alg_raw.to_string(), prog.into_program())]);
    }
    Ok(opts)
}

#[cfg(test)]
mod tests;
