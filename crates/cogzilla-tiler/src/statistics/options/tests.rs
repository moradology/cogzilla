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
    let too_many: Vec<(String, String)> = (0..17)
        .map(|i| (format!("e{i}"), "b1".to_string()))
        .collect();
    let err = compile_stats_parts(&q, too_many, Some(SampleType::Float32), 1.into()).unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(_)), "got {err:?}");

    // Valid band math expression compiles
    let mut q_expr = default_inputs();
    q_expr.expr_raw = Some("(b1 - b2) / (b1 + b2)");
    let opts = build_stats_options_with_bands(&q_expr, true, 2, Some(SampleType::Float32)).unwrap();
    let exprs = opts.expressions.as_ref().expect("compiled expression");
    assert_eq!(exprs.len(), 1);
    assert_eq!(
        crate::shims::ExprProgram::used_bands_of(&exprs[0].1),
        vec![1, 2]
    );

    // Spatial focal operator rejected on statistics routes
    let mut q_spatial = default_inputs();
    q_spatial.expr_raw = Some("focal_mean(b1, 3)");
    let err =
        build_stats_options_with_bands(&q_spatial, true, 1, Some(SampleType::Float32)).unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(_)), "got {err:?}");

    // Unsupported algorithm rejected
    let mut q_alg = default_inputs();
    q_alg.algorithm = Some("nonexistent_algorithm");
    let err =
        build_stats_options_with_bands(&q_alg, true, 1, Some(SampleType::Float32)).unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(_)), "got {err:?}");
}
