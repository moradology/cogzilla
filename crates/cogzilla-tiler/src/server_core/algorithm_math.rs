//! Band-math algorithm composition over expression results (extending [`crate::algorithm_math`]).

use cogzilla_raster::SampleType;

pub use crate::algorithm_math::{band_math, integer_band, whole_numbers};
use crate::array_type::cast_type;
use crate::error::TilerError;
use crate::stac::server_helpers::substitute_band_tokens;

/// A request expression over the results of the assets' own band math: each `bK` of it is
/// the Kth result, worked out in brackets.
pub fn compose_over_results(request: &str, results: &[String]) -> Result<String, TilerError> {
    let mut missing = None;
    let composed = substitute_band_tokens(request, |k| match results.get(k.wrapping_sub(1)) {
        Some(part) => Some(format!("({part})")),
        None => {
            missing.get_or_insert(k);
            None
        }
    });
    match missing {
        Some(k) => Err(TilerError::BadRequest(format!(
            "band {k} out of range ({} bands)",
            results.len()
        ))),
        None => Ok(composed),
    }
}

/// What an algorithm worked over band math gives ([`over_results`]).
#[derive(Debug, Clone, PartialEq)]
pub struct Composed {
    /// Each output's description and band math.
    pub outputs: Vec<(String, String)>,
    /// The ops the outputs may compile to: as many as the band math they are made of took,
    /// twice over where the algorithm reads an output twice (`normalizedIndex`).
    pub max_ops: usize,
    /// The type TiTiler's algorithm writes its outputs in, when the band math's is known.
    pub kind: Option<SampleType>,
}

/// Band math and TiTiler's one-output algorithm `alg` together, as rio-tiler works them: the
/// expression's outputs first, then the algorithm over them as its bands (a post-process of
/// what was read).
pub fn over_results(
    alg: &str,
    typed: Option<SampleType>,
    cast_dtype: Option<&str>,
    threshold: f32,
    parts: &[(String, String)],
) -> Result<Option<Composed>, TilerError> {
    let alg = alg.to_ascii_lowercase();
    if parts.is_empty() {
        return Ok(None);
    }
    let one_output = matches!(
        alg.as_str(),
        "normalizedindex"
            | "min"
            | "max"
            | "sum"
            | "mean"
            | "median"
            | "var"
            | "std"
            | "grayscale"
            | "bitonal"
    );
    if !one_output && !matches!(alg.as_str(), "cast" | "ceil" | "floor") {
        return Ok(None);
    }
    if parts.len() > 16 {
        return Err(TilerError::BadRequest(
            "expression exceeds max 16 semicolon-separated outputs".into(),
        ));
    }
    let mut ops = 0usize;
    for (_, text) in parts {
        ops += cogzilla_kernel::ExprProgram::compile(text)
            .map_err(TilerError::BadRequest)?
            .op_count();
    }
    let max_ops = 2 * ops + 64;
    let whole = typed.and_then(|kind| whole_numbers(kind, false));
    let kind = typed.and_then(|kind| {
        let cast = if alg == "cast" {
            cast_type(cast_dtype)
        } else {
            None
        };
        crate::algorithms::lookup_algorithm(&alg)?
            .out_dtype
            .resolve(cast, kind)
    });
    if !one_output {
        let one = integer_band(&alg, 1, whole, cast_dtype).0;
        let outputs = parts
            .iter()
            .map(|(desc, text)| {
                Ok((
                    desc.clone(),
                    compose_over_results(&one, std::slice::from_ref(text))?,
                ))
            })
            .collect::<Result<Vec<_>, TilerError>>()?;
        return Ok(Some(Composed {
            outputs,
            max_ops,
            kind,
        }));
    }
    let texts: Vec<String> = parts.iter().map(|(_, text)| text.clone()).collect();
    let bands: Vec<u16> = (1..=parts.len().min(usize::from(u16::MAX)) as u16).collect();
    let expr = band_math(&alg, &bands, whole, cast_dtype, threshold).map_err(TilerError::BadRequest)?;
    let desc = if alg == "normalizedindex" {
        substitute_band_tokens(&expr, |k| {
            parts.get(k.wrapping_sub(1)).map(|(desc, _)| desc.clone())
        })
    } else {
        alg.clone()
    };
    Ok(Some(Composed {
        outputs: vec![(desc, compose_over_results(&expr, &texts)?)],
        max_ops,
        kind,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_kernel::ExprProgram;

    fn eval(expr: &str, values: &[f32]) -> f32 {
        ExprProgram::compile_with_limit(expr, 1024).unwrap().eval(values)
    }

    #[test]
    fn an_algorithm_works_over_band_math_results() {
        let parts = |exprs: &[&str]| {
            exprs
                .iter()
                .map(|e| (e.to_string(), e.to_string()))
                .collect::<Vec<_>>()
        };
        let over = |alg: &str, exprs: &[&str]| {
            over_results(alg, None, None, 127.0, &parts(exprs))
                .unwrap()
                .unwrap()
                .outputs
        };
        let floor = over("floor", &["b1/2", "b1*300"]);
        assert_eq!(
            floor.iter().map(|(d, _)| d.as_str()).collect::<Vec<_>>(),
            ["b1/2", "b1*300"]
        );
        assert_eq!(eval(&floor[0].1, &[77.0]), 38.0);
        assert_eq!(eval(&floor[1].1, &[1.0]), 44.0);
        let max = over("max", &["b1/2", "b1*3"]);
        assert_eq!(max.len(), 1);
        assert_eq!(max[0].0, "max");
        assert_eq!(eval(&max[0].1, &[10.0]), 30.0);
        let ndi = over("normalizedIndex", &["b1/2", "b1"]);
        assert_eq!(ndi[0].0, "(b1 - b1/2) / (b1 + b1/2)");
        assert!((eval(&ndi[0].1, &[6.0]) - 1.0 / 3.0).abs() < 1e-6);
        assert!(over_results("hillshade", None, None, 127.0, &parts(&["b1"])).unwrap().is_none());
        assert!(over_results("floor", None, None, 127.0, &[]).unwrap().is_none());
        assert!(over_results("normalizedIndex", None, None, 127.0, &parts(&["b1"])).is_err());
        assert!(over_results("normalizedIndex", None, None, 127.0, &parts(&["b1", "b2", "bogus("])).is_err());
        let gray = |typed| {
            over_results("grayscale", typed, None, 127.0, &parts(&["b1", "b2", "b3"]))
                .unwrap()
                .unwrap()
        };
        assert_eq!(eval(&gray(Some(SampleType::Uint8)).outputs[0].1, &[101.0, 200.0, 50.0]), 153.0);
        assert!((eval(&gray(Some(SampleType::Float64)).outputs[0].1, &[101.0, 200.0, 50.0]) - 153.299).abs() < 1e-3);
        assert!((eval(&gray(None).outputs[0].1, &[101.0, 200.0, 50.0]) - 153.299).abs() < 1e-3);
        let typed = over_results("normalizedIndex", Some(SampleType::Uint16), None, 127.0, &parts(&["b1", "b2"]))
            .unwrap()
            .unwrap();
        assert_eq!(typed.kind, Some(SampleType::Float32));
        let long = format!("b1{}", "+1".repeat(32));
        let long2 = long.replace("b1", "b2");
        let ndi = over_results("normalizedIndex", None, None, 127.0, &parts(&[&long, &long2]))
            .unwrap()
            .unwrap();
        let program = ExprProgram::compile_with_limit(&ndi.outputs[0].1, ndi.max_ops).unwrap();
        assert!(program.ops.len() > ExprProgram::MAX_OPS);
        let many = vec!["b1"; 17];
        assert!(over_results("sum", None, None, 127.0, &parts(&many)).is_err());
        assert!(over_results("sum", None, None, 127.0, &parts(&many[..16])).unwrap().is_some());
    }
}
