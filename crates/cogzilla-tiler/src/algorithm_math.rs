//! TiTiler's one-output algorithms as band math for the expression VM, worked as TiTiler
//! works them: `std` and `var` over the bands as a sample (`ddof=1`), `grayscale` truncated
//! back to the whole numbers it was given, and `cast`, `ceil` and `floor` wrapped into
//! their integer type as numpy's `astype` wraps (300 is 44 and -1 is 255 in uint8).
//!
//! `whole` is the type of the bands when they are read as a raster's own whole numbers
//! (an integer type, not unscaled), and `None` when they may have fractions (a float
//! raster, unscaled values, or a type not known): only then do they need rounding.

use crate::shims::ExprProgram;
use cogzilla_raster::SampleType;

use crate::array_type::cast_type;
use crate::error::TilerError;
use crate::output::select::DefaultBands;

/// Source bands a named preset reads: the first of `bidx`, or of the data bands when `bidx` is
/// empty. Too few of either is an error.
pub(crate) fn preset_bands(
    name: &str,
    preset: cogzilla_kernel::SpectralExpr,
    bidx: &[u16],
    data_bands: DefaultBands,
) -> Result<Vec<u16>, TilerError> {
    let need = preset.required_bands();
    let bands: Vec<u16> = if bidx.is_empty() {
        data_bands.iter().take(need).collect()
    } else {
        bidx.iter().copied().take(need).collect()
    };
    if bands.len() < need {
        return Err(TilerError::BadRequest(format!(
            "spectral expression '{name}' requires {need} bands, got {}",
            bands.len()
        )));
    }
    Ok(bands)
}

/// Compile band math, whose `bN` are source bands, or a named preset over [`preset_bands`].
pub fn compile_expr_or_preset(
    text: &str,
    max_ops: usize,
    bidx: &[u16],
    data_bands: DefaultBands,
) -> Result<ExprProgram, TilerError> {
    #[cfg(feature = "expr-vm")]
    if let Some(preset) = cogzilla_kernel::SpectralExpr::from_str_opt(text.trim())
        && let Some(ops) = preset.to_ops()
    {
        let used_bands = preset_bands(text.trim(), preset, bidx, data_bands)?;
        return ExprProgram::from_pointwise_ops(ops.to_vec(), used_bands)
            .map_err(TilerError::BadRequest);
    }
    #[cfg(not(feature = "expr-vm"))]
    let _ = (bidx, data_bands);
    ExprProgram::compile_with_limit(text, max_ops).map_err(TilerError::BadRequest)
}

pub fn expression_parts(expr: &str) -> impl Iterator<Item = &str> {
    expr.split(';').map(str::trim).filter(|p| !p.is_empty())
}

/// Whether a request leaves the choice of bands to each raster: it has no `bidx`, and no
/// expression but named presets.
pub fn reads_default_bands(bidx: &[u16], expr_raw: Option<&str>) -> bool {
    bidx.is_empty()
        && expr_raw.is_none_or(|expr| {
            expression_parts(expr)
                .all(|part| cogzilla_kernel::SpectralExpr::from_str_opt(part).is_some())
        })
}

/// Whether a part of `expr` is a named preset, which reads bands the request does not number.
#[cfg(any(feature = "stac", feature = "mosaic"))]
pub(crate) fn names_preset(expr: &str) -> bool {
    expression_parts(expr).any(|part| cogzilla_kernel::SpectralExpr::from_str_opt(part).is_some())
}

pub fn substitute_band_tokens(expr: &str, mut to: impl FnMut(usize) -> Option<String>) -> String {
    let bytes = expr.as_bytes();
    let mut out = String::with_capacity(expr.len() + 8);
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let ident = &expr[start..i];
            let replaced = ident
                .strip_prefix(['b', 'B'])
                .filter(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
                .and_then(|n| n.parse().ok())
                .and_then(&mut to);
            out.push_str(replaced.as_deref().unwrap_or(ident));
        } else {
            let ch = expr[i..].chars().next().unwrap_or(' ');
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

/// The type `whole` asks for: `source` when its bands are read as its own whole numbers.
pub fn whole_numbers(source: SampleType, unscale: bool) -> Option<SampleType> {
    (!unscale && source.storable_range().is_some()).then_some(source)
}

/// Canonical ITU-R 601-2 RGB luminance in `f64` without overflowing large finite floats (#3316).
#[cfg(all(feature = "mosaic", feature = "zonal"))]
#[inline]
pub(crate) fn rgb_luma_f64(r: f64, g: f64, b: f64) -> f64 {
    (r * (299.0 / 1024.0) + g * (587.0 / 1024.0) + b * (114.0 / 1024.0)) / (1000.0 / 1024.0)
}

/// NumPy `astype(uint8)` modular wrap for `cast`/`ceil`/`floor` in `f64` (#3316).
#[cfg(all(feature = "mosaic", feature = "zonal"))]
#[inline]
pub(crate) fn wrap_u8_f64(v: f64) -> f64 {
    if v.is_nan() {
        v
    } else {
        (v.trunc() as i64).rem_euclid(256) as f64
    }
}

/// NumPy `astype(uint8)` modular wrap for `cast`/`ceil`/`floor` in `f32` (#3316).
#[cfg(feature = "zarr")]
#[inline]
pub(crate) fn wrap_u8_f32(v: f32) -> f32 {
    if v.is_nan() {
        v
    } else {
        f32::from((v.trunc() as i64).rem_euclid(256) as u8)
    }
}

/// Canonical bitonal threshold step in `f64` (`NaN` preserved, `v > threshold => 255.0`, else `0.0`; #3316).
#[cfg(all(feature = "mosaic", feature = "zonal"))]
#[inline]
pub(crate) fn bitonal_f64(v: f64, threshold: f64) -> f64 {
    if v.is_nan() {
        v
    } else if v > threshold {
        255.0
    } else {
        0.0
    }
}

/// Canonical bitonal threshold step in `f32` (`NaN` preserved, `v > threshold => 255.0`, else `0.0`; #3316).
#[cfg(feature = "zarr")]
#[inline]
pub(crate) fn bitonal_f32(v: f32, threshold: f32) -> f32 {
    if v.is_nan() {
        v
    } else if v > threshold {
        255.0
    } else {
        0.0
    }
}

/// `b{band}` as TiTiler's `cast` (to `dtype`, uint8 when none is named), `ceil` or
/// `floor` leaves it: rounded (`cast` truncates toward zero), then wrapped into a type of up
/// to 32 bits, and the type's range, which a picture of it spans.
/// A `cast` to a float type, or to a name that is not a type, leaves the band
/// as it is, with no range of its own.
pub fn integer_band(
    alg: &str,
    band: u16,
    whole: Option<SampleType>,
    dtype: Option<&str>,
) -> (String, Option<(f32, f32)>) {
    let b = format!("b{band}");
    let kind = if alg == "cast" {
        cast_type(dtype)
    } else {
        Some(SampleType::Uint8)
    };
    let Some((kind, (lo, hi))) = kind.and_then(|kind| Some((kind, kind.storable_range()?))) else {
        return (b, None);
    };
    let rounded = match (whole, alg) {
        (Some(_), _) => b,
        (None, "ceil") => format!("ceil({b})"),
        (None, "floor") => format!("floor({b})"),
        (None, _) => format!("trunc({b})"),
    };
    // Powers of two through 2^32 are exact literals in both expression evaluators.
    let fits = whole
        .and_then(SampleType::storable_range)
        .is_some_and(|(from, to)| from >= lo && to <= hi);
    let expr = if fits || kind.bytes_per_sample() > 4 {
        rounded
    } else if kind == SampleType::Int32 {
        let unsigned = format!("({rounded} % 4294967296)");
        format!("where({unsigned} >= 2147483648, -((-{rounded}) % 4294967296), {unsigned})")
    } else if lo == 0.0 {
        format!("{rounded} % {}", hi + 1.0)
    } else {
        format!("({rounded} + {}) % {} - {}", -lo, hi - lo + 1.0, -lo)
    };
    (expr, Some((lo as f32, hi as f32)))
}

/// ITU-R 601-2 in the shared CPU/GPU f32 VM. A 16-bit weighted sum can
/// exceed 2^24. Split each channel into thousands and a floored remainder
/// so both sums are exact for 16-bit inputs. This also protects 32-bit
/// inputs in that range, though f32 cannot represent every 32-bit integer.
fn rgb_luma([r, g, b]: [u16; 3], whole: Option<SampleType>, threshold: Option<f32>) -> String {
    let weighted = |[r, g, b]: [String; 3]| format!("(299 * {r} + 587 * {g} + 114 * {b})");
    if matches!(
        whole,
        Some(SampleType::Uint16 | SampleType::Int16 | SampleType::Uint32 | SampleType::Int32)
    ) {
        let high = weighted([r, g, b].map(|n| format!("floor(b{n} / 1000)")));
        let low = weighted([r, g, b].map(|n| format!("(b{n} % 1000)")));
        if let Some(t) = threshold {
            return format!("where({low} > ({t} - {high}) * 1000, 255, 0)");
        }
        let fraction = format!("({low} / 1000)");
        return if matches!(whole, Some(SampleType::Int16 | SampleType::Int32)) {
            // Adding before truncation can round a .999 tail up to the next integer.
            // Correct floor toward zero only for negative, non-integral totals.
            format!("{high} + floor({fraction}) + ({high} + {fraction} < 0) * (({low} % 1000) > 0)")
        } else {
            format!("{high} + floor({fraction})")
        };
    }
    let luma = if whole.is_none() {
        // Scale by a power of two to avoid overflowing finite float channels.
        let sum = weighted([r, g, b].map(|n| format!("(b{n} / 1024)")));
        format!("{sum} / (1000 / 1024)")
    } else {
        let sum = weighted([r, g, b].map(|n| format!("b{n}")));
        format!("{sum} / 1000")
    };
    match threshold {
        Some(t) => format!("where({luma} > {t}, 255, 0)"),
        None if whole.is_some() => format!("trunc({luma})"),
        None => luma,
    }
}

/// The band math of TiTiler's one-output algorithm `alg` (lowercase) over `bands`, its
/// `cast` to `cast_dtype` and its `bitonal` split at `threshold`; an error for an algorithm
/// that is not band math, or `normalizedIndex` over fewer than two bands.
pub fn band_math(
    alg: &str,
    bands: &[u16],
    whole: Option<SampleType>,
    cast_dtype: Option<&str>,
    threshold: f32,
) -> Result<String, String> {
    let list = |sep: &str| {
        bands
            .iter()
            .map(|b| format!("b{b}"))
            .collect::<Vec<_>>()
            .join(sep)
    };
    let rgb = (bands.len() >= 3).then(|| [bands[0], bands[1], bands[2]]);
    Ok(match alg {
        "normalizedindex" => {
            let [b1, b2] = match bands {
                [b1, b2, ..] => [b1, b2],
                _ => return Err("algorithm 'normalizedIndex' requires at least 2 bands".into()),
            };
            format!("(b{b2} - b{b1}) / (b{b2} + b{b1})")
        }
        "min" | "max" => {
            let Some((&first, rest)) = bands.split_first() else {
                return Err(format!("algorithm '{alg}' requires at least 1 band"));
            };
            rest.iter()
                .fold(format!("b{first}"), |acc, b| format!("{alg}({acc}, b{b})"))
        }
        "sum" => {
            if bands.is_empty() {
                return Err("algorithm 'sum' requires at least 1 band".into());
            }
            list(" + ")
        }
        "mean" => {
            if bands.is_empty() {
                return Err("algorithm 'mean' requires at least 1 band".into());
            }
            format!("({}) / {}", list(" + "), bands.len())
        }
        "median" => {
            if bands.is_empty() {
                return Err("algorithm 'median' requires at least 1 band".into());
            }
            format!("median({})", list(", "))
        }
        // A sample's spread, numpy's `ddof=1`: the population's scaled by n / (n - 1).
        "var" | "std" if bands.len() >= 2 => {
            let n = bands.len() as f64;
            let scale = if alg == "var" {
                n / (n - 1.0)
            } else {
                (n / (n - 1.0)).sqrt()
            };
            format!("{alg}({}) * {scale}", list(", "))
        }
        // One sample has no spread under `ddof=1`: numpy's NaN, which TiTiler masks.
        "var" | "std" => {
            let Some(&first) = bands.first() else {
                return Err(format!("algorithm '{alg}' requires at least 1 band"));
            };
            format!("(b{first} - b{first}) / 0")
        }
        // TiTiler fails (a `500`) on fewer than three bands; its words, as a `400`.
        "grayscale" => match rgb {
            Some(rgb) => rgb_luma(rgb, whole, None),
            None => {
                return Err(format!(
                    "Cannot apply `grayscale` algorithm on image with {} bands.",
                    bands.len()
                ));
            }
        },
        "bitonal" if bands.len() == 2 => {
            return Err("Cannot apply `bitonal` algorithm on image with 2 bands.".into());
        }
        "bitonal" => match rgb {
            Some(rgb) => rgb_luma(rgb, whole, Some(threshold)),
            None => {
                let Some(&first) = bands.first() else {
                    return Err("algorithm 'bitonal' requires at least 1 band".into());
                };
                format!("where(b{first} > {threshold}, 255, 0)")
            }
        },
        "cast" | "ceil" | "floor" => {
            let Some(&first) = bands.first() else {
                return Err(format!("algorithm '{alg}' requires at least 1 band"));
            };
            integer_band(alg, first, whole, cast_dtype).0
        }
        _ => return Err(format!("algorithm '{alg}' is not band math")),
    })
}

/// Resolved 1- or 3-channel band-math expression(s) and default rescale range(s).
pub(crate) enum AlgorithmExprChannels {
    Single(String, (f32, f32)),
    Rgb([(String, (f32, f32)); 3]),
}

/// Resolve a band-math [`crate::algorithms::AlgorithmDef`] into 1 or 3 `(expression, default_range)` channels.
pub(crate) fn algorithm_expr_channels(
    def: &crate::algorithms::AlgorithmDef,
    bidx: &[u16],
    default_bands: DefaultBands,
    sample_type: SampleType,
    unscale: bool,
    cast_dtype: Option<&str>,
    threshold: f32,
) -> Result<AlgorithmExprChannels, TilerError> {
    use crate::algorithms::AlgorithmId;

    let alg_lower = def.name.to_ascii_lowercase();
    let alg = alg_lower.as_str();
    let bands: Vec<u16> = if !bidx.is_empty() {
        bidx.to_vec()
    } else {
        default_bands.iter().take(16).collect()
    };
    let whole = whole_numbers(sample_type, unscale);
    let source_range = crate::array_type::default_rescale_for_dtype(sample_type, true);
    if matches!(
        def.id,
        AlgorithmId::Cast | AlgorithmId::Ceil | AlgorithmId::Floor
    ) && bands.len() >= 3
    {
        let one = |b: u16| {
            let (expr, range) = integer_band(alg, b, whole, cast_dtype);
            (expr, range.unwrap_or(source_range))
        };
        return Ok(AlgorithmExprChannels::Rgb([
            one(bands[0]),
            one(bands[1]),
            one(bands[2]),
        ]));
    }
    let expr_str =
        band_math(alg, &bands, whole, cast_dtype, threshold).map_err(TilerError::BadRequest)?;
    let fallback = match def.id {
        AlgorithmId::NormalizedIndex => (-1.0, 1.0),
        AlgorithmId::Cast | AlgorithmId::Ceil | AlgorithmId::Floor => {
            integer_band(alg, bands[0], whole, cast_dtype)
                .1
                .unwrap_or(source_range)
        }
        AlgorithmId::Bitonal => (0.0, 255.0),
        AlgorithmId::Sum => (source_range.0, source_range.1 * bands.len() as f32),
        _ => source_range,
    };
    Ok(AlgorithmExprChannels::Single(expr_str, fallback))
}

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
    /// including repeated reads by the algorithm.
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
        ops += ExprProgram::compile(text)
            .map_err(TilerError::BadRequest)?
            .op_count();
    }
    let max_ops =
        if alg == "grayscale" && matches!(typed, Some(SampleType::Int16 | SampleType::Int32)) {
            // Signed luma reads each input twice for the high part and three times for the remainder.
            5 * ops + 96
        } else {
            2 * ops + 64
        };
    let whole = typed.and_then(|kind| whole_numbers(kind, false));
    let kind = typed.and_then(|kind| {
        let cast = (alg == "cast").then(|| cast_type(cast_dtype)).flatten();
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
    let expr =
        band_math(&alg, &bands, whole, cast_dtype, threshold).map_err(TilerError::BadRequest)?;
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
mod tests;
