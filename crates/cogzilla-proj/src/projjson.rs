//! PROJJSON parameter and identifier extraction (unit-normalised).
//!
//! Single source of truth for reading declared CRS parameters out of PROJJSON,
//! shared by the Zarr and GeoParquet CRS validators. Linear parameters are
//! converted to metres and angular parameters to degrees.

use serde_json::Value;

use crate::{DeclaredCrsParams, parse_linear_unit_metres};

/// Linear PROJJSON `unit` (name or `{conversion_factor}`) as metres per unit.
pub fn projjson_unit_to_metres(unit: Option<&Value>) -> Option<f64> {
    match unit? {
        Value::String(s) => parse_linear_unit_metres(s),
        Value::Object(obj) => obj
            .get("conversion_factor")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && *v > 0.0),
        _ => None,
    }
}

/// Angular PROJJSON `unit` as degrees per unit (defaults to 1.0).
pub fn projjson_unit_to_degrees(unit: Option<&Value>) -> f64 {
    match unit {
        Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
            "radian" | "rad" | "radians" => 180.0 / std::f64::consts::PI,
            "grad" | "gon" => 0.9,
            _ => 1.0,
        },
        Some(Value::Object(obj)) => obj
            .get("conversion_factor")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && *v > 0.0)
            .map(|r| r.to_degrees())
            .unwrap_or(1.0),
        _ => 1.0,
    }
}

/// Extract [`DeclaredCrsParams`] from a PROJJSON object, converting units.
pub fn extract_params_from_projjson(val: &Value) -> DeclaredCrsParams {
    let mut out = DeclaredCrsParams::default();
    let Some(obj) = val.as_object() else {
        return out;
    };
    let crs_type = obj.get("type").and_then(Value::as_str).unwrap_or("");
    let is_proj = crs_type.eq_ignore_ascii_case("ProjectedCRS");
    let is_geog = crs_type.eq_ignore_ascii_case("GeographicCRS")
        || crs_type.eq_ignore_ascii_case("GeodeticCRS");
    if is_proj {
        out.is_geographic = Some(false);
    } else if is_geog {
        out.is_geographic = Some(true);
    }

    let geog_obj = if is_proj {
        obj.get("base_crs").and_then(Value::as_object)
    } else {
        Some(obj)
    };
    if let Some(geog) = geog_obj {
        if is_proj {
            out.base_geog_epsg = geog
                .get("id")
                .and_then(extract_epsg_from_projjson_id);
        }
        let datum_obj = geog
            .get("datum")
            .or_else(|| geog.get("datum_ensemble"))
            .and_then(Value::as_object);
        if let Some(datum) = datum_obj {
            out.datum_name = datum.get("name").and_then(Value::as_str).map(String::from);
            out.datum_epsg = datum.get("id").and_then(extract_epsg_from_projjson_id);
            if let Some(ellip) = datum.get("ellipsoid").and_then(Value::as_object) {
                out.ellipsoid_name = ellip.get("name").and_then(Value::as_str).map(String::from);
                if let Some(a) = ellip
                    .get("semi_major_axis")
                    .or_else(|| ellip.get("radius"))
                    .and_then(Value::as_f64)
                    .filter(|v| v.is_finite())
                {
                    let rf = if let Some(rf) = ellip
                        .get("inverse_flattening")
                        .and_then(Value::as_f64)
                        .filter(|v| v.is_finite())
                    {
                        rf
                    } else if let Some(b) = ellip
                        .get("semi_minor_axis")
                        .and_then(Value::as_f64)
                        .filter(|v| v.is_finite())
                    {
                        if (a - b).abs() < 1e-9 {
                            0.0
                        } else {
                            a / (a - b)
                        }
                    } else {
                        0.0
                    };
                    out.ellipsoid = Some((a, rf));
                }
            }
            if let Some(pm) = datum.get("prime_meridian").and_then(Value::as_object)
                && let Some(lon) = pm.get("longitude").and_then(Value::as_f64)
            {
                out.prime_meridian_deg = Some(lon);
            }
        }
    }

    if !is_proj {
        return out;
    }

    if let Some(cs) = obj.get("coordinate_system").and_then(Value::as_object)
        && let Some(axes) = cs.get("axis").and_then(Value::as_array)
    {
        for axis in axes {
            if let Some(u) = projjson_unit_to_metres(axis.get("unit")) {
                out.linear_unit_m = Some(u);
                break;
            }
        }
    }
    let crs_unit_m = out.linear_unit_m.unwrap_or(1.0);

    if let Some(conv) = obj.get("conversion").and_then(Value::as_object) {
        if let Some(method) = conv.get("method").and_then(Value::as_object) {
            out.projection_method = method.get("name").and_then(Value::as_str).map(String::from);
        }
        if let Some(params) = conv.get("parameters").and_then(Value::as_array) {
            for p in params {
                let Some(pobj) = p.as_object() else { continue };
                let Some(name) = pobj.get("name").and_then(Value::as_str) else {
                    continue;
                };
                let Some(raw) = pobj.get("value").and_then(Value::as_f64).filter(|v| v.is_finite())
                else {
                    continue;
                };
                let norm = name.trim().to_ascii_lowercase().replace(['_', '-'], " ");
                let deg_per_unit = projjson_unit_to_degrees(pobj.get("unit"));
                let m_per_unit = projjson_unit_to_metres(pobj.get("unit")).unwrap_or(crs_unit_m);
                out.apply_named_parameter(&norm, raw, deg_per_unit, m_per_unit);
            }
        }
    }

    out
}

/// EPSG code from a PROJJSON `{"authority","code"}` id object.
pub fn extract_epsg_from_projjson_id(id: &Value) -> Option<u16> {
    let obj = id.as_object()?;
    let authority = obj.get("authority")?.as_str()?.trim();
    if !authority.eq_ignore_ascii_case("EPSG") {
        return None;
    }
    match obj.get("code")? {
        Value::Number(n) => n.as_u64().and_then(|v| u16::try_from(v).ok()).filter(|&c| c > 0),
        Value::String(s) => s.trim().parse::<u16>().ok().filter(|&c| c > 0),
        _ => None,
    }
}

/// EPSG code from a PROJJSON `id` or the first EPSG entry of `ids`.
pub fn extract_epsg_from_projjson(val: &Value) -> Option<u16> {
    let obj = val.as_object()?;
    if let Some(id) = obj.get("id")
        && let Some(code) = extract_epsg_from_projjson_id(id)
    {
        return Some(code);
    }
    if let Some(ids) = obj.get("ids").and_then(Value::as_array) {
        for id in ids {
            if let Some(code) = extract_epsg_from_projjson_id(id) {
                return Some(code);
            }
        }
    }
    None
}
