//! TiTiler's algorithms' parameters as their pydantic models check them: each algorithm reads
//! its own fields, in pydantic's lax mode (`"45"`, `45.0` and `true` are all the integer they
//! spell), within its bounds, and passes over any other key. What it refuses TiTiler answers
//! `400` with pydantic's words, which [`check`] writes the same way (but for the line that
//! links to pydantic's documentation of its version). One field is wider than TiTiler's:
//! `contours`' `increment` may be a fraction.

use serde_json::Value;

use crate::algorithms::{ParamDef, ParamKind, lookup_algorithm};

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
pub(crate) fn check(name: &str, params: &serde_json::Map<String, Value>) -> Result<(), String> {
    let Some(def) = lookup_algorithm(name) else { return Ok(()) };
    let Some(title) = def.pydantic_name else { return Ok(()) };
    let mut errors = Vec::new();
    for ParamDef { name: key, kind, min: lo, max: hi, .. } in def.params {
        let v = params.get(*key).or_else(|| match *key {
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
            ParamKind::FloatPair => {
                match v {
                    Value::Null => {}
                    Value::Array(arr) => {
                        if arr.len() != 2 {
                            let (value, ty) = python(v);
                            errors.push(format!("{key}\n  Input should be a 2-element [min, max] list [type=value_error, input_value={value}, input_type={ty}]"));
                            continue;
                        }
                        let mut vals = [0.0f64; 2];
                        let mut all_ok = true;
                        for (idx, item) in arr.iter().enumerate() {
                            let refused = match lax(ParamKind::Float, item) {
                                Err(refused) => Some(refused),
                                Ok(Some(n)) if !n.is_finite() => Some(("Input should be a finite number".into(), "finite_number")),
                                Ok(Some(n)) if n < *lo => Some((format!("Input should be greater than or equal to {}", bound(*lo)), "greater_than_equal")),
                                Ok(Some(n)) if n > *hi => Some((format!("Input should be less than or equal to {}", bound(*hi)), "less_than_equal")),
                                Ok(Some(n)) => {
                                    vals[idx] = n;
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
                        if all_ok && vals[0] >= vals[1] {
                            let (value, ty) = python(v);
                            errors.push(format!("{key}\n  Range min must be strictly less than max [type=value_error, input_value={value}, input_type={ty}]"));
                        }
                    }
                    _ => {
                        let (value, ty) = python(v);
                        errors.push(format!("{key}\n  Input should be a valid list [type=list_type, input_value={value}, input_type={ty}]"));
                    }
                }
                continue;
            }
            ParamKind::IntEnum(choices) => {
                let refused = match lax(ParamKind::Int, v) {
                    Err(refused) => Some(refused),
                    Ok(Some(n)) => {
                        let iv = n as i64;
                        if choices.contains(&iv) {
                            None
                        } else {
                            let list = choices.iter().map(ToString::to_string).collect::<Vec<_>>().join(", ");
                            Some((format!("Input should be one of: {list}"), "literal_error"))
                        }
                    }
                    Ok(None) => Some(("Input should be a valid integer".into(), "int_type")),
                };
                if let Some((msg, err_kind)) = refused {
                    let (value, ty) = python(v);
                    errors.push(format!("{key}\n  {msg} [type={err_kind}, input_value={value}, input_type={ty}]"));
                }
                continue;
            }
            ParamKind::Color => {
                if parse_rgba_color_value(v).is_none() {
                    let (value, ty) = python(v);
                    errors.push(format!("{key}\n  Input should be a hex color (#RRGGBB or #RRGGBBAA), color name, or [r,g,b[,a]] array [type=value_error, input_value={value}, input_type={ty}]"));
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
    if errors.is_empty() {
        return Ok(());
    }
    let count = if errors.len() == 1 { "1 validation error".to_string() } else { format!("{} validation errors", errors.len()) };
    Err(format!("{count} for {title}\n{}", errors.join("\n")))
}

/// A parameter's number as pydantic's lax mode reads it (`"45"`, `true`), for the values the
/// renderer takes; `None` where [`check`] refuses it or the key is not there.
pub(crate) fn number(params: &serde_json::Map<String, Value>, key: &str) -> Option<f64> {
    lax(ParamKind::Float, params.get(key)?).ok().flatten()
}

pub(crate) fn boolean(params: &serde_json::Map<String, Value>, key: &str) -> Option<bool> {
    parse_bool_value(params.get(key)?).ok()
}

/// A string parameter value when present as a JSON string.
pub(crate) fn string<'a>(params: &'a serde_json::Map<String, Value>, key: &str) -> Option<&'a str> {
    params.get(key)?.as_str().map(str::trim)
}

/// Read `[f32; 3]` from either a scalar number `[v; 3]` or a 3-element JSON array.
pub(crate) fn float3(params: &serde_json::Map<String, Value>, key: &str) -> Option<[f32; 3]> {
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

pub(crate) fn float_list(params: &serde_json::Map<String, Value>, key: &str) -> Option<Vec<f32>> {
    let arr = params.get(key)?.as_array()?;
    let mut out = Vec::with_capacity(arr.len());
    for v in arr {
        let f = lax(ParamKind::Float, v).ok().flatten()?;
        out.push(f as f32);
    }
    Some(out)
}

pub(crate) fn float_pair(params: &serde_json::Map<String, Value>, key: &str) -> Option<(f32, f32)> {
    let arr = params.get(key)?.as_array()?;
    if arr.len() != 2 {
        return None;
    }
    let lo = lax(ParamKind::Float, &arr[0]).ok().flatten()? as f32;
    let hi = lax(ParamKind::Float, &arr[1]).ok().flatten()? as f32;
    (lo.is_finite() && hi.is_finite() && lo < hi).then_some((lo, hi))
}

pub(crate) fn parse_rgba_color_value(v: &Value) -> Option<[u8; 4]> {
    match v {
        Value::String(s) => {
            let t = s.trim();
            if let Some(hex) = t.strip_prefix('#') {
                return match hex.len() {
                    6 => {
                        let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
                        let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
                        let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
                        Some([r, g, b, 255])
                    }
                    8 => {
                        let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
                        let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
                        let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
                        let a = u8::from_str_radix(&hex[6..8], 16).ok()?;
                        Some([r, g, b, a])
                    }
                    _ => None,
                };
            }
            match t.to_ascii_lowercase().as_str() {
                "white" => Some([255, 255, 255, 255]),
                "black" => Some([0, 0, 0, 255]),
                "red" => Some([255, 0, 0, 255]),
                "green" => Some([0, 200, 0, 255]),
                "blue" => Some([0, 100, 255, 255]),
                "yellow" => Some([255, 220, 0, 255]),
                "cyan" => Some([0, 220, 255, 255]),
                "orange" => Some([255, 140, 0, 255]),
                _ => None,
            }
        }
        Value::Array(arr) if arr.len() == 3 || arr.len() == 4 => {
            let mut out = [255u8; 4];
            for (i, item) in arr.iter().enumerate() {
                let n = lax(ParamKind::Int, item).ok().flatten()?;
                if !(0.0..=255.0).contains(&n) {
                    return None;
                }
                out[i] = n as u8;
            }
            Some(out)
        }
        _ => None,
    }
}

pub(crate) fn rgba_color(params: &serde_json::Map<String, Value>, key: &str) -> Option<[u8; 4]> {
    parse_rgba_color_value(params.get(key)?)
}

pub(crate) fn parse_uv_frame(params: &serde_json::Map<String, Value>) -> Result<cogzilla_raster::UvFrame, String> {
    match string(params, "uv_frame") {
        Some(raw) => cogzilla_raster::UvFrame::from_str_opt(raw)
            .ok_or_else(|| format!("unknown uv_frame '{raw}' (expected 'auto', 'earth', or 'grid')")),
        None => Ok(cogzilla_raster::UvFrame::Auto),
    }
}

pub(crate) fn build_vector_field_algorithm(
    id: crate::algorithms::AlgorithmId,
    params: &serde_json::Map<String, Value>,
) -> Result<(cogzilla_kernel::VectorFieldAlgorithm, (f32, f32), Option<cogzilla_kernel::ColormapName>), String> {
    use crate::algorithms::AlgorithmId;
    use cogzilla_kernel::{ColormapName, VectorFieldAlgorithm, VectorUnits};
    let frame = parse_uv_frame(params)?;
    let rdbu_r = ColormapName::from_str_opt("rdbu_r").or(Some(ColormapName::Viridis));
    match id {
        AlgorithmId::Divergence => Ok((VectorFieldAlgorithm::Divergence { frame }, (-1e-4, 1e-4), rdbu_r)),
        AlgorithmId::Vorticity => Ok((VectorFieldAlgorithm::Vorticity { frame }, (-1e-4, 1e-4), rdbu_r)),
        AlgorithmId::ShearStrain => Ok((VectorFieldAlgorithm::ShearStrain { frame }, (0.0, 1e-4), None)),
        AlgorithmId::WindPng => {
            let bit_depth = number(params, "bit_depth").map(|v| v as u8).unwrap_or(8);
            let u_range = float_pair(params, "u_range");
            let v_range = float_pair(params, "v_range");
            Ok((
                VectorFieldAlgorithm::WindPng {
                    bit_depth,
                    u_range,
                    v_range,
                    frame,
                },
                (0.0, 255.0),
                None,
            ))
        }
        AlgorithmId::WindBarbs => {
            let spacing_px = number(params, "spacing_px")
                .map(|v| v.round().clamp(8.0, 256.0) as u16)
                .unwrap_or(32);
            let barb_size_px = number(params, "barb_size_px")
                .map(|v| v.round().clamp(8.0, 128.0) as u16)
                .unwrap_or(24);
            let units = match string(params, "units") {
                Some(raw) => VectorUnits::from_str_opt(raw)
                    .ok_or_else(|| format!("unknown wind_barbs units '{raw}' (expected 'm/s' or 'kt')"))?,
                None => VectorUnits::MetersPerSecond,
            };
            let color = rgba_color(params, "color").unwrap_or([255, 255, 255, 255]);
            Ok((
                VectorFieldAlgorithm::WindBarbs {
                    frame,
                    spacing_px,
                    barb_size_px,
                    units,
                    color,
                },
                (0.0, 255.0),
                None,
            ))
        }
        AlgorithmId::Quiver => {
            let spacing_px = number(params, "spacing_px")
                .map(|v| v.round().clamp(8.0, 256.0) as u16)
                .unwrap_or(32);
            let max_len_px = number(params, "max_len_px")
                .map(|v| v.round().clamp(4.0, 256.0) as u16)
                .unwrap_or(24);
            let max_speed = number(params, "max_speed")
                .map(|v| (v as f32).clamp(0.1, 1000.0))
                .unwrap_or(30.0);
            let color = rgba_color(params, "color").unwrap_or([255, 255, 255, 255]);
            Ok((
                VectorFieldAlgorithm::Quiver {
                    frame,
                    spacing_px,
                    max_len_px,
                    max_speed,
                    color,
                },
                (0.0, 255.0),
                None,
            ))
        }
        other => Err(format!("algorithm '{other:?}' is not a vector-field algorithm")),
    }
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
    }
}
