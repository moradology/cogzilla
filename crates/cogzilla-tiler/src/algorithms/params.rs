//! TiTiler's algorithms' parameters as their pydantic models check them: each algorithm reads
//! its own fields, in pydantic's lax mode (`"45"`, `45.0` and `true` are all the integer they
//! spell), within its bounds, and passes over any other key. What it refuses TiTiler answers
//! `400` with pydantic's words, which [`check`] writes the same way (but for the line that
//! links to pydantic's documentation of its version). One field is wider than TiTiler's:
//! `contours`' `increment` may be a fraction.

use serde_json::Value;

use crate::algorithms::{
    DEFAULT_CONTOUR_MAXZ, DEFAULT_CONTOUR_MINZ, DEFAULT_LUPTON_Q, DEFAULT_LUPTON_STRETCH, ParamDef,
    ParamKind, lookup_algorithm,
};

/// A value as Python writes it in pydantic's messages, and the name of its type.
fn python(v: &Value) -> (String, &'static str) {
    match v {
        Value::Null => ("None".into(), "NoneType"),
        Value::Bool(b) => ((if *b { "True" } else { "False" }).into(), "bool"),
        Value::Number(n) if n.is_f64() => {
            let f = n.as_f64().unwrap_or(f64::NAN);
            (
                if f.fract() == 0.0 && f.abs() < 1e16 {
                    format!("{f:.1}")
                } else {
                    format!("{f}")
                },
                "float",
            )
        }
        Value::Number(n) => (n.to_string(), "int"),
        Value::String(s) => (format!("'{s}'"), "str"),
        Value::Array(_) => (v.to_string(), "list"),
        Value::Object(_) => (v.to_string(), "dict"),
    }
}

/// A bound as pydantic prints it: a whole number without its point, `1e-06` as `0.000001`.
fn bound(x: f64) -> String {
    if x.fract() == 0.0 && x.abs() < 1e15 {
        format!("{}", x as i64)
    } else {
        format!("{x}")
    }
}

fn parse_bool_value(v: &Value) -> Result<bool, (String, &'static str)> {
    match v {
        Value::Bool(b) => Ok(*b),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                match i {
                    0 => Ok(false),
                    1 => Ok(true),
                    _ => Err((
                        "Input should be a valid boolean, unable to interpret input".into(),
                        "bool_parsing",
                    )),
                }
            } else if let Some(f) = n.as_f64() {
                if f == 0.0 {
                    Ok(false)
                } else if f == 1.0 {
                    Ok(true)
                } else {
                    Err((
                        "Input should be a valid boolean, unable to interpret input".into(),
                        "bool_parsing",
                    ))
                }
            } else {
                Err(("Input should be a valid boolean".into(), "bool_type"))
            }
        }
        Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
            "true" | "1" | "t" | "y" | "yes" | "on" => Ok(true),
            "false" | "0" | "f" | "n" | "no" | "off" => Ok(false),
            _ => Err((
                "Input should be a valid boolean, unable to interpret input".into(),
                "bool_parsing",
            )),
        },
        _ => Err(("Input should be a valid boolean".into(), "bool_type")),
    }
}

/// The number a field holds, as pydantic's lax mode reads it, or what it says instead: the
/// message and its error type.
// NOTE: Pydantic-style wording and error type codes here are intentionally preserved for
// TiTiler 2.4 / `titiler-pgstac` HTTP 400 parity (see `docs/titiler-divergences.md`,
// `benches/pgstac_diff_oracle.py`, and `tests::titilers_words_for_what_it_refuses`).
fn lax(kind: ParamKind, v: &Value) -> Result<Option<f64>, (String, &'static str)> {
    if matches!(kind, ParamKind::Bool) {
        return parse_bool_value(v).map(|b| Some(f64::from(u8::from(b))));
    }
    let int = matches!(kind, ParamKind::Int | ParamKind::OddInt);
    let number = match v {
        Value::Null if matches!(kind, ParamKind::OptionalFloat) => return Ok(None),
        Value::Null if int => return Err(("Input should be a valid integer".into(), "int_type")),
        Value::Null => return Err(("Input should be a valid number".into(), "float_type")),
        Value::Bool(b) => f64::from(u8::from(*b)),
        Value::Number(n) => n.as_f64().unwrap_or(f64::NAN),
        Value::String(s) => {
            let s = s.trim();
            let parsed = if int {
                s.parse::<i64>().ok().map(|n| n as f64)
            } else {
                s.parse::<f64>().ok()
            };
            match parsed {
                Some(n) => n,
                None if int => {
                    return Err((
                        "Input should be a valid integer, unable to parse string as an integer"
                            .into(),
                        "int_parsing",
                    ));
                }
                None => {
                    return Err((
                        "Input should be a valid number, unable to parse string as a number".into(),
                        "float_parsing",
                    ));
                }
            }
        }
        _ if int => return Err(("Input should be a valid integer".into(), "int_type")),
        _ => return Err(("Input should be a valid number".into(), "float_type")),
    };
    if int && number.fract() != 0.0 {
        return Err((
            "Input should be a valid integer, got a number with a fractional part".into(),
            "int_from_float",
        ));
    }
    Ok(Some(number))
}

fn field<'a>(params: &'a serde_json::Map<String, Value>, key: &str) -> Option<&'a Value> {
    let aliases: &[&str] = match key {
        "altitude" => &["angle_altitude", "angle"],
        "angle_altitude" => &["altitude", "angle"],
        "z_exaggeration" => &["z_factor", "zfactor"],
        "looks" => &["enl"],
        _ => &[],
    };
    params
        .get(key)
        .or_else(|| aliases.iter().find_map(|alias| params.get(*alias)))
}

/// What TiTiler's algorithm `name` (case-insensitive, aliases accepted) says of `params`, a JSON
/// object: `Ok` when its model takes them, else pydantic's message for every field it refuses.
pub fn check(name: &str, params: &serde_json::Map<String, Value>) -> Result<(), String> {
    let Some(def) = lookup_algorithm(name) else {
        return Ok(());
    };
    let Some(title) = def.pydantic_name else {
        return Ok(());
    };
    let mut errors = Vec::new();
    for ParamDef {
        name: key,
        kind,
        min: lo,
        max: hi,
        ..
    } in def.params
    {
        let v = field(params, key).or_else(|| match *key {
            "q" => params.get("Q"),
            "minimum" => params.get("min"),
            _ => None,
        });
        let Some(v) = v else { continue };
        match kind {
            ParamKind::StringEnum(choices) => {
                let refused = match v {
                    Value::String(s) => {
                        if choices.iter().any(|c| c.eq_ignore_ascii_case(s.trim())) {
                            None
                        } else {
                            Some((
                                format!("Input should be one of: {}", choices.join(", ")),
                                "enum",
                            ))
                        }
                    }
                    _ => Some(("Input should be a valid string".into(), "string_type")),
                };
                if let Some((msg, err_kind)) = refused {
                    let (value, ty) = python(v);
                    errors.push(format!(
                        "{key}\n  {msg} [type={err_kind}, input_value={value}, input_type={ty}]"
                    ));
                }
                continue;
            }
            ParamKind::FloatList => {
                match v {
                    Value::Null => {}
                    Value::Array(arr) => {
                        if !(3..=4).contains(&arr.len()) {
                            let (value, ty) = python(v);
                            errors.push(format!("{key}\n  Input list must have 3 or 4 weights [type=too_short, input_value={value}, input_type={ty}]"));
                            continue;
                        }
                        let mut sum = 0.0f64;
                        let mut all_ok = true;
                        for item in arr {
                            let refused = match lax(ParamKind::Float, item) {
                                Err(refused) => Some(refused),
                                Ok(Some(n)) if !n.is_finite() => Some((
                                    "Input should be a finite number".into(),
                                    "finite_number",
                                )),
                                Ok(Some(n)) if n < *lo => Some((
                                    format!(
                                        "Input should be greater than or equal to {}",
                                        bound(*lo)
                                    ),
                                    "greater_than_equal",
                                )),
                                Ok(Some(n)) if n > *hi => Some((
                                    format!("Input should be less than or equal to {}", bound(*hi)),
                                    "less_than_equal",
                                )),
                                Ok(Some(n)) => {
                                    sum += n;
                                    None
                                }
                                Ok(None) => {
                                    Some(("Input should be a valid number".into(), "float_type"))
                                }
                            };
                            if let Some((msg, err_kind)) = refused {
                                all_ok = false;
                                let (value, ty) = python(item);
                                errors.push(format!("{key}\n  {msg} [type={err_kind}, input_value={value}, input_type={ty}]"));
                            }
                        }
                        if all_ok && sum <= 1e-6 {
                            let (value, ty) = python(v);
                            errors.push(format!("{key}\n  Sum of weights must be strictly positive [type=value_error, input_value={value}, input_type={ty}]"));
                        }
                    }
                    _ => {
                        let (value, ty) = python(v);
                        errors.push(format!("{key}\n  Input should be a valid list [type=list_type, input_value={value}, input_type={ty}]"));
                    }
                }
                continue;
            }
            _ => {}
        }
        if matches!(kind, ParamKind::FloatOrFloat3)
            && let Value::Array(arr) = v
        {
            if arr.len() != 3 {
                let (value, ty) = python(v);
                errors.push(format!("{key}\n  Input should be a number or a 3-element array [type=list_type, input_value={value}, input_type={ty}]"));
                continue;
            }
            for item in arr {
                let refused = match lax(ParamKind::Float, item) {
                    Err(refused) => Some(refused),
                    Ok(Some(n)) if !n.is_finite() => {
                        Some(("Input should be a finite number".into(), "finite_number"))
                    }
                    Ok(Some(n)) if n < *lo => Some((
                        format!("Input should be greater than or equal to {}", bound(*lo)),
                        "greater_than_equal",
                    )),
                    Ok(Some(n)) if n > *hi => Some((
                        format!("Input should be less than or equal to {}", bound(*hi)),
                        "less_than_equal",
                    )),
                    Ok(_) => None,
                };
                if let Some((msg, err_kind)) = refused {
                    let (value, ty) = python(item);
                    errors.push(format!(
                        "{key}\n  {msg} [type={err_kind}, input_value={value}, input_type={ty}]"
                    ));
                }
            }
            continue;
        }
        let refused = match *kind {
            ParamKind::Enum(variants) => match v {
                Value::String(s) if variants.contains(&s.as_str()) => None,
                _ => {
                    let list = match variants {
                        [] => String::new(),
                        [a] => format!("'{a}'"),
                        [init @ .., last] => {
                            let head = init
                                .iter()
                                .map(|s| format!("'{s}'"))
                                .collect::<Vec<_>>()
                                .join(", ");
                            format!("{head} or '{last}'")
                        }
                    };
                    Some((format!("Input should be {list}"), "literal_error"))
                }
            },
            _ => match lax(*kind, v) {
                Err(refused) => Some(refused),
                Ok(Some(n)) if !matches!(kind, ParamKind::Bool) && !n.is_finite() => {
                    Some(("Input should be a finite number".into(), "finite_number"))
                }
                Ok(Some(n))
                    if matches!(
                        (def.id, *key),
                        (crate::algorithms::AlgorithmId::Contours, "increment")
                            | (crate::algorithms::AlgorithmId::TerrainRgb, "interval")
                    ) && n <= 0.0 =>
                {
                    Some(("Input should be greater than 0".into(), "greater_than"))
                }
                Ok(Some(n)) if !matches!(kind, ParamKind::Bool) && n < *lo => Some((
                    format!("Input should be greater than or equal to {}", bound(*lo)),
                    "greater_than_equal",
                )),
                Ok(Some(n)) if !matches!(kind, ParamKind::Bool) && n > *hi => Some((
                    format!("Input should be less than or equal to {}", bound(*hi)),
                    "less_than_equal",
                )),
                Ok(Some(n)) if matches!(kind, ParamKind::OddInt) && (n as i64) % 2 == 0 => {
                    Some(("Input should be an odd integer".into(), "odd_int"))
                }
                Ok(_) => None,
            },
        };
        if let Some((msg, kind)) = refused {
            let (value, ty) = python(v);
            errors.push(format!(
                "{key}\n  {msg} [type={kind}, input_value={value}, input_type={ty}]"
            ));
        }
    }
    if def.id == crate::algorithms::AlgorithmId::Contours && errors.is_empty() {
        let minz = params
            .get("minz")
            .and_then(|v| lax(ParamKind::Float, v).ok().flatten())
            .unwrap_or(DEFAULT_CONTOUR_MINZ);
        let maxz = params
            .get("maxz")
            .and_then(|v| lax(ParamKind::Float, v).ok().flatten())
            .unwrap_or(DEFAULT_CONTOUR_MAXZ);
        if !minz.is_finite() || !maxz.is_finite() || minz >= maxz {
            errors.push(format!(
                "minz\n  Input minz ({minz}) must be finite and strictly less than maxz ({maxz}) [type=value_error]"
            ));
        }
    }
    if errors.is_empty() {
        return Ok(());
    }
    let count = if errors.len() == 1 {
        "1 validation error".to_string()
    } else {
        format!("{} validation errors", errors.len())
    };
    Err(format!("{count} for {title}\n{}", errors.join("\n")))
}

/// A parameter's number as pydantic's lax mode reads it (`"45"`, `true`), for the values the
/// renderer takes; `None` where [`check`] refuses it or the key is not there.
pub fn number(params: &serde_json::Map<String, Value>, key: &str) -> Option<f64> {
    lax(ParamKind::Float, field(params, key)?).ok().flatten()
}

/// Resolve a checked TerrainRGB object with the same coercions as the registry.
pub fn terrain_rgb(
    params: &serde_json::Map<String, Value>,
) -> Result<crate::TerrainRgbSpec, &'static str> {
    let default = crate::TerrainRgbSpec::DEFAULT;
    crate::TerrainRgbSpec::new(
        number(params, "baseval").unwrap_or(default.baseval()),
        number(params, "interval").unwrap_or(default.interval()),
    )
}

/// Integral kernel parameter within its inclusive bounds.
pub fn int_in(params: &serde_json::Map<String, Value>, key: &str, lo: u8, hi: u8) -> Option<u8> {
    number(params, key)
        .filter(|x| x.fract() == 0.0 && (f64::from(lo)..=f64::from(hi)).contains(x))
        .map(|x| x as u8)
}

pub fn radius_m(params: &serde_json::Map<String, Value>) -> Option<f32> {
    number(params, "radius_m")
        .filter(|x| (1.0..=100_000.0).contains(x))
        .map(|x| x as f32)
}

pub fn boolean(params: &serde_json::Map<String, Value>, key: &str) -> Option<bool> {
    parse_bool_value(params.get(key)?).ok()
}

/// A string parameter value when present as a JSON string.
pub fn string<'a>(params: &'a serde_json::Map<String, Value>, key: &str) -> Option<&'a str> {
    params.get(key)?.as_str().map(str::trim)
}

/// Read `[f32; 3]` from either a scalar number `[v; 3]` or a 3-element JSON array.
pub fn float3(params: &serde_json::Map<String, Value>, key: &str) -> Option<[f32; 3]> {
    let v = params.get(key)?;
    if let Value::Array(arr) = v
        && arr.len() == 3
    {
        return Some([
            lax(ParamKind::Float, &arr[0]).ok().flatten()? as f32,
            lax(ParamKind::Float, &arr[1]).ok().flatten()? as f32,
            lax(ParamKind::Float, &arr[2]).ok().flatten()? as f32,
        ]);
    }
    let s = lax(ParamKind::Float, v).ok().flatten()? as f32;
    Some([s; 3])
}

pub fn float_list(params: &serde_json::Map<String, Value>, key: &str) -> Option<Vec<f32>> {
    let arr = params.get(key)?.as_array()?;
    let mut out = Vec::with_capacity(arr.len());
    for v in arr {
        let f = lax(ParamKind::Float, v).ok().flatten()?;
        out.push(f as f32);
    }
    Some(out)
}

/// Resolve [`cogzilla_kernel::LuptonParams`] from optional `algorithm_params`, preferring
/// canonical keys (`q` before `Q`, `minimum` before `min`) and broadcasting scalar `minimum`.
pub(crate) fn lupton_params(
    map: Option<&serde_json::Map<String, Value>>,
) -> cogzilla_kernel::LuptonParams {
    let Some(map) = map else {
        return cogzilla_kernel::LuptonParams {
            q: DEFAULT_LUPTON_Q as f32,
            stretch: DEFAULT_LUPTON_STRETCH as f32,
            minimum: [0.0; 3],
        };
    };
    let q = number(map, "q")
        .or_else(|| number(map, "Q"))
        .unwrap_or(DEFAULT_LUPTON_Q) as f32;
    let stretch = number(map, "stretch").unwrap_or(DEFAULT_LUPTON_STRETCH) as f32;
    let minimum = float3(map, "minimum")
        .or_else(|| float3(map, "min"))
        .unwrap_or([0.0; 3]);
    cogzilla_kernel::LuptonParams {
        q,
        stretch,
        minimum,
    }
}

#[cfg(test)]
mod tests;
