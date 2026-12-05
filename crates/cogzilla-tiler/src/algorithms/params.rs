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
            (if f.fract() == 0.0 && f.abs() < 1e16 { format!("{f:.1}") } else { format!("{f}") }, "float")
        }
        Value::Number(n) => (n.to_string(), "int"),
        Value::String(s) => (format!("'{s}'"), "str"),
        Value::Array(_) => (v.to_string(), "list"),
        Value::Object(_) => (v.to_string(), "dict"),
    }
}

/// A bound as pydantic prints it: a whole number without its point, `1e-06` as `0.000001`.
fn bound(x: f64) -> String {
    if x.fract() == 0.0 && x.abs() < 1e15 { format!("{}", x as i64) } else { format!("{x}") }
}

fn parse_bool_value(v: &Value) -> Result<bool, (String, &'static str)> {
    match v {
        Value::Bool(b) => Ok(*b),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                match i {
                    0 => Ok(false),
                    1 => Ok(true),
                    _ => Err(("Input should be a valid boolean, unable to interpret input".into(), "bool_parsing")),
                }
            } else if let Some(f) = n.as_f64() {
                if f == 0.0 {
                    Ok(false)
                } else if f == 1.0 {
                    Ok(true)
                } else {
                    Err(("Input should be a valid boolean, unable to interpret input".into(), "bool_parsing"))
                }
            } else {
                Err(("Input should be a valid boolean".into(), "bool_type"))
            }
        }
        Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
            "true" | "1" | "t" | "y" | "yes" | "on" => Ok(true),
            "false" | "0" | "f" | "n" | "no" | "off" => Ok(false),
            _ => Err(("Input should be a valid boolean, unable to interpret input".into(), "bool_parsing")),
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
            let parsed = if int { s.parse::<i64>().ok().map(|n| n as f64) } else { s.parse::<f64>().ok() };
            match parsed {
                Some(n) => n,
                None if int => return Err(("Input should be a valid integer, unable to parse string as an integer".into(), "int_parsing")),
                None => return Err(("Input should be a valid number, unable to parse string as a number".into(), "float_parsing")),
            }
        }
        _ if int => return Err(("Input should be a valid integer".into(), "int_type")),
        _ => return Err(("Input should be a valid number".into(), "float_type")),
    };
    if int && number.fract() != 0.0 {
        return Err(("Input should be a valid integer, got a number with a fractional part".into(), "int_from_float"));
    }
    Ok(Some(number))
}

/// What TiTiler's algorithm `name` (case-insensitive, aliases accepted) says of `params`, a JSON
/// object: `Ok` when its model takes them, else pydantic's message for every field it refuses.
pub fn check(name: &str, params: &serde_json::Map<String, Value>) -> Result<(), String> {
    let Some(def) = lookup_algorithm(name) else { return Ok(()) };
    let Some(title) = def.pydantic_name else { return Ok(()) };
    let mut errors = Vec::new();
    for ParamDef { name: key, kind, min: lo, max: hi, .. } in def.params {
        let v = params.get(*key).or_else(|| match *key {
            "q" => params.get("Q"),
            "minimum" => params.get("min"),
            "altitude" => params.get("angle_altitude"),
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
                            Some((format!("Input should be one of: {}", choices.join(", ")), "enum"))
                        }
                    }
                    _ => Some(("Input should be a valid string".into(), "string_type")),
                };
                if let Some((msg, err_kind)) = refused {
                    let (value, ty) = python(v);
                    errors.push(format!("{key}\n  {msg} [type={err_kind}, input_value={value}, input_type={ty}]"));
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
                                Ok(Some(n)) if !n.is_finite() => Some(("Input should be a finite number".into(), "finite_number")),
                                Ok(Some(n)) if n < *lo => Some((format!("Input should be greater than or equal to {}", bound(*lo)), "greater_than_equal")),
                                Ok(Some(n)) if n > *hi => Some((format!("Input should be less than or equal to {}", bound(*hi)), "less_than_equal")),
                                Ok(Some(n)) => {
                                    sum += n;
                                    None
                                }
                                Ok(None) => Some(("Input should be a valid number".into(), "float_type")),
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
                    Ok(Some(n)) if !n.is_finite() => Some(("Input should be a finite number".into(), "finite_number")),
                    Ok(Some(n)) if n < *lo => Some((format!("Input should be greater than or equal to {}", bound(*lo)), "greater_than_equal")),
                    Ok(Some(n)) if n > *hi => Some((format!("Input should be less than or equal to {}", bound(*hi)), "less_than_equal")),
                    Ok(_) => None,
                };
                if let Some((msg, err_kind)) = refused {
                    let (value, ty) = python(item);
                    errors.push(format!("{key}\n  {msg} [type={err_kind}, input_value={value}, input_type={ty}]"));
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
                            let head = init.iter().map(|s| format!("'{s}'")).collect::<Vec<_>>().join(", ");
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
                Ok(Some(n)) if !matches!(kind, ParamKind::Bool) && n < *lo => {
                    Some((format!("Input should be greater than or equal to {}", bound(*lo)), "greater_than_equal"))
                }
                Ok(Some(n)) if !matches!(kind, ParamKind::Bool) && n > *hi => {
                    Some((format!("Input should be less than or equal to {}", bound(*hi)), "less_than_equal"))
                }
                Ok(Some(n)) if matches!(kind, ParamKind::OddInt) && (n as i64) % 2 == 0 => {
                    Some(("Input should be an odd integer".into(), "odd_int"))
                }
                Ok(_) => None,
            },
        };
        if let Some((msg, kind)) = refused {
            let (value, ty) = python(v);
            errors.push(format!("{key}\n  {msg} [type={kind}, input_value={value}, input_type={ty}]"));
        }
    }
    if def.id == crate::algorithms::AlgorithmId::Contours && errors.is_empty() {
        let minz = params.get("minz").and_then(|v| lax(ParamKind::Float, v).ok().flatten()).unwrap_or(DEFAULT_CONTOUR_MINZ);
        let maxz = params.get("maxz").and_then(|v| lax(ParamKind::Float, v).ok().flatten()).unwrap_or(DEFAULT_CONTOUR_MAXZ);
        if !minz.is_finite() || !maxz.is_finite() || minz >= maxz {
            errors.push(format!(
                "minz\n  Input minz ({minz}) must be finite and strictly less than maxz ({maxz}) [type=value_error]"
            ));
        }
    }
    if errors.is_empty() {
        return Ok(());
    }
    let count = if errors.len() == 1 { "1 validation error".to_string() } else { format!("{} validation errors", errors.len()) };
    Err(format!("{count} for {title}\n{}", errors.join("\n")))
}

/// A parameter's number as pydantic's lax mode reads it (`"45"`, `true`), for the values the
/// renderer takes; `None` where [`check`] refuses it or the key is not there.
pub fn number(params: &serde_json::Map<String, Value>, key: &str) -> Option<f64> {
    lax(ParamKind::Float, params.get(key)?).ok().flatten()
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
    cogzilla_kernel::LuptonParams { q, stretch, minimum }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(name: &str, json: &str) -> Result<(), String> {
        check(name, serde_json::from_str::<Value>(json).unwrap().as_object().unwrap())
    }

    #[test]
    fn titilers_words_for_what_it_refuses() {
        // As TiTiler 2.4 and titiler-pgstac answer them, but for the documentation link.
        assert_eq!(
            run("hillshade", r#"{"azimuth":400}"#).unwrap_err(),
            "1 validation error for HillShade\nazimuth\n  Input should be less than or equal to 360 [type=less_than_equal, input_value=400, input_type=int]"
        );
        assert_eq!(
            run("hillshade", r#"{"buffer":null}"#).unwrap_err(),
            "1 validation error for HillShade\nbuffer\n  Input should be a valid integer [type=int_type, input_value=None, input_type=NoneType]"
        );
        assert_eq!(
            run("slope", r#"{"z_exaggeration":0}"#).unwrap_err(),
            "1 validation error for Slope\nz_exaggeration\n  Input should be greater than or equal to 0.000001 [type=greater_than_equal, input_value=0, input_type=int]"
        );
        assert!(run("hillshade", r#"{"angle_altitude":"x"}"#).unwrap_err().contains("[type=float_parsing, input_value='x', input_type=str]"));
        assert!(run("contours", r#"{"thickness":11,"increment":1000}"#).unwrap_err().starts_with("2 validation errors for Contours\nincrement"));
        // A fractional increment is taken, beyond TiTiler.
        assert!(run("contours", r#"{"increment":0.1}"#).is_ok());
        assert!(run("terrarium", r#"{"nodata_height":100000}"#).is_err());
        assert!(run("terrainrgb", r#"{"interval":2}"#).is_err());
        assert!(run("hillshade", r#"{"azimuth":45.5}"#).unwrap_err().contains("int_from_float"));
        assert!(run("shaded_relief", r#"{"multidirectional":"maybe"}"#).unwrap_err().contains("bool_parsing"));
        assert!(run("shaded_relief", r#"{"multidirectional":[1]}"#).unwrap_err().contains("bool_type"));
        assert!(run("shaded_relief", r#"{"blend_intensity":1.5}"#).unwrap_err().contains("less_than_equal"));
        assert!(run("curvature", r#"{"kind":"profile"}"#).is_ok());
        assert_eq!(
            run("curvature", r#"{"kind":"bogus"}"#).unwrap_err(),
            "1 validation error for Curvature\nkind\n  Input should be 'mean', 'profile', 'planform', 'tangential' or 'gaussian' [type=literal_error, input_value='bogus', input_type=str]"
        );
        assert!(run("curvature", r#"{"kind":123}"#).unwrap_err().contains("[type=literal_error, input_value=123, input_type=int]"));
    }

    #[test]
    fn what_pydantic_takes_and_passes_over() {
        for ok in [r#"{"azimuth":"45"}"#, r#"{"azimuth":45.0}"#, r#"{"azimuth":true}"#, r#"{"foo":1}"#, r#"{"angle_altitude":-90}"#] {
            assert!(run("hillshade", ok).is_ok(), "{ok}");
        }
        for ok in [r#"{"multidirectional":true,"blend_intensity":0.8}"#, r#"{"multidirectional":"1"}"#, r#"{"multidirectional":"false"}"#] {
            assert!(run("shaded_relief", ok).is_ok(), "{ok}");
        }
        assert!(run("terrarium", r#"{"nodata_height":null}"#).is_ok());
        // An algorithm without parameters takes whatever it is given.
        assert!(run("cast", r#"{"azimuth":400}"#).is_ok());
        let params = serde_json::from_str::<Value>(r#"{"azimuth":"30","buffer":true,"x":null}"#).unwrap();
        let params = params.as_object().unwrap();
        assert_eq!((number(params, "azimuth"), number(params, "buffer"), number(params, "x")), (Some(30.0), Some(1.0), None));
        assert!(run("lee", r#"{"window":7,"looks":4.4,"to_db":true}"#).is_ok());
        assert!(run("lee", r#"{"window":6}"#).unwrap_err().contains("odd_int"));
        assert!(run("gamma_map", r#"{"to_db":"nope"}"#).unwrap_err().contains("bool_parsing"));
        assert!(run("svf", r#"{"radius":32,"directions":8}"#).is_ok());
        assert!(run("svf", r#"{"radius":64}"#).is_ok());
        assert!(run("svf", r#"{"radius":4}"#).unwrap_err().contains("greater_than_equal"));
        assert!(run("svf", r#"{"radius":65}"#).unwrap_err().contains("less_than_equal"));
        assert!(run("openness", r#"{"kind":"negative","radius":32,"directions":16}"#).is_ok());
        assert!(run("openness", r#"{"kind":"bogus"}"#).unwrap_err().contains("literal_error"));
        assert!(run("shadows", r#"{"azimuth":315,"altitude":25,"radius":32,"penumbra_deg":0.53}"#).is_ok());
        assert!(run("shadows", r#"{"penumbra_deg":12}"#).unwrap_err().contains("less_than_equal"));
        assert!(run("shaded_relief", r#"{"cast_shadows":true,"ambient_svf":0.4,"shadow_radius":32,"penumbra_deg":0.53}"#).is_ok());
        assert!(run("shaded_relief", r#"{"ambient_svf":1.5}"#).unwrap_err().contains("less_than_equal"));
    }

    #[test]
    fn contours_rejects_inverted_equal_and_non_finite_bounds() {
        assert!(run("contours", r#"{"minz":500,"maxz":500}"#).is_err());
        assert!(run("contours", r#"{"minz":1000,"maxz":500}"#).is_err());
        assert!(run("contours", r#"{"minz":9000}"#).is_err()); // >= default maxz 8000
        assert!(run("contours", r#"{"maxz":-12000}"#).is_err()); // <= default minz -12000
        assert!(run("contours", r#"{"increment":"NaN"}"#).unwrap_err().contains("finite_number"));
        assert!(run("contours", r#"{"increment":"inf"}"#).unwrap_err().contains("finite_number"));
        assert!(run("contours", r#"{"minz":100,"maxz":500}"#).is_ok());
    }
}
