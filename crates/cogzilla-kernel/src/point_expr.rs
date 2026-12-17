//! TiTiler's band math on single pixel values (pgSTAC `/point`, pixel-selection scoring).
//!
//! Parsing and evaluation are [`rastermath::numexpr`]; [`apply`] and [`describe`] add the
//! TiTiler response shaping (nodata results and `bN` -> band-description rewriting).

pub use rastermath::numexpr::{Kind, MAX_EXPRESSION_BYTES, MAX_RESULTS, NumexprProgram, Output};
pub use rastermath::{CompileError, CompileErrorKind};

/// Evaluate `expression` over one pixel. A band with no value makes every result that
/// touches it `None`, as does a non-finite result. Also returns each result's
/// [`describe`]d text.
pub fn apply(
    expression: &str,
    values: &[Option<f64>],
    descriptions: &[String],
) -> Result<(Vec<Option<f64>>, Vec<String>), CompileError> {
    let program = NumexprProgram::compile(expression, values.len())?;
    let bands: Vec<f64> = values.iter().map(|v| v.unwrap_or(f64::NAN)).collect();
    let out = program
        .outputs()
        .map(|o| Some(o.eval(&bands)).filter(|v| v.is_finite()))
        .collect();
    Ok((out, describe(&program, descriptions)))
}

/// Each result's source text with every `bN` (or `BN`) replaced by `descriptions[N - 1]`;
/// band references without a description are kept as written.
pub fn describe(program: &NumexprProgram, descriptions: &[String]) -> Vec<String> {
    program
        .outputs()
        .map(|o| describe_part(o.source(), descriptions))
        .collect()
}

/// `b3` (or `B3`, as rio-tiler takes it) -> `Some(2)`.
fn band_index(ident: &str) -> Option<usize> {
    let n: usize = ident.strip_prefix(['b', 'B'])?.parse().ok()?;
    n.checked_sub(1)
}

fn describe_part(part: &str, descriptions: &[String]) -> String {
    let bytes = part.as_bytes();
    let mut out = String::with_capacity(part.len() * 2);
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let ident = &part[start..i];
            match band_index(ident).and_then(|n| descriptions.get(n)) {
                Some(d) => out.push_str(d),
                None => out.push_str(ident),
            }
        } else {
            // Not an identifier start: copy one whole character.
            let ch = part[i..].chars().next().unwrap_or(' ');
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apply_evaluates_and_describes_each_result() {
        let descs = vec!["red_b1".to_string(), "nir_b1".to_string()];
        let (vals, described) = apply("(b2-b1)/(b2+b1); B1*2", &[Some(10.0), Some(30.0)], &descs)
            .expect("valid expression");
        assert_eq!(vals, [Some(0.5), Some(20.0)]);
        assert_eq!(described, ["(nir_b1-red_b1)/(nir_b1+red_b1)", "red_b1*2"]);
    }

    #[test]
    fn apply_maps_missing_bands_to_none_and_keeps_unknown_identifiers() {
        let (vals, described) = apply("b1+b2;b3", &[None, Some(1.0), Some(2.0)], &[]).unwrap();
        assert_eq!(vals, [None, Some(2.0)]);
        assert_eq!(described, ["b1+b2", "b3"]);
        assert!(apply("b9", &[Some(1.0)], &[]).is_err());
    }
}
