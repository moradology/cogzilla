//! Canonical user CRS-string parsing and WKT EPSG extraction.

use crate::crs::{CrsModel, ProjError};
use crate::ellipsoid::{Ellipsoid, SweepAxis};

impl CrsModel {
    /// Parse a user CRS string (`EPSG:32610`, `EPSG:900913`, `CRS84`, `http://.../EPSG/0/32610`,
    /// `urn:ogc:def:crs:EPSG::32610`, common PROJ4 fragments, etc.) into `(CrsModel, epsg_code)`
    /// using the built-in 3,260+ EPSG table.
    pub fn from_user_str(raw: &str) -> Result<(Self, u16), ProjError> {
        let invalid = |reason: String| ProjError::InvalidCrsString {
            input: raw.to_string(),
            reason,
        };
        let raw_trimmed = raw.trim();
        let trimmed = raw_trimmed
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .unwrap_or(raw_trimmed)
            .trim();
        let lower = trimmed.to_ascii_lowercase();
        if lower == "crs84"
            || lower == "crs:84"
            || lower.ends_with(":crs84")
            || lower.ends_with("/crs84")
        {
            return Ok((Self::Geographic, 4326));
        }
        if lower == "esri:102100" || lower == "esri:102113" {
            return Ok((Self::Epsg3857, 3857));
        }
        if lower == "esri:54009"
            || lower.ends_with(":esri::54009")
            || lower.ends_with("/esri/0/54009")
        {
            return Ok((Self::world_mollweide(), 54009));
        }
        // Common PROJ4 strings (both `%2Bproj=...` and raw `+proj=...` where `+` was decoded as space)
        if lower.contains("proj=") || lower.contains("init=epsg:") {
            let tokens: Vec<&str> = iter_proj_tokens(&lower).collect();
            return parse_proj4(&tokens, &invalid);
        }
        let digits = if let Some(rest) = lower.strip_prefix("epsg:") {
            rest.trim()
        } else if let Some((_, rest)) = lower.split_once("epsg:") {
            // e.g. urn:ogc:def:crs:epsg::32610 or urn:ogc:def:crs:epsg:6.3:32610
            rest.rsplit(':').next().unwrap_or("").trim()
        } else if let Some((_, rest)) = lower.split_once("/epsg/") {
            // e.g. http://www.opengis.net/def/crs/EPSG/0/32610
            rest.rsplit('/').next().unwrap_or("").trim()
        } else {
            return Err(invalid(
                "expected EPSG:<code>, CRS84, or PROJ string".into(),
            ));
        };
        if digits == "900913" {
            return Ok((Self::Epsg3857, 3857));
        }
        let Ok(code) = digits.parse::<u16>() else {
            return Err(invalid("expected EPSG:<code> or CRS84".into()));
        };
        let model = Self::from_epsg(code).map_err(|e| invalid(e.to_string()))?;
        Ok((model, code))
    }
    /// Parse a WKT1 or WKT2 CRS string into `(CrsModel, epsg_code)`, validating WKT syntax and
    /// verifying that any explicit parameters in the WKT (CRS kind, datum/ellipsoid, prime
    /// meridian, projection method, projection parameters, linear unit) agree with the EPSG
    /// code's known definition.
    ///
    /// Returns [`ProjError::InvalidCrsString`] when the WKT is syntactically malformed (including
    /// unclosed brackets or trailing unparsed tokens), has no top-level EPSG authority code, or
    /// when its explicit parameters contradict the named EPSG code.
    pub fn from_wkt(wkt: &str) -> Result<(Self, u16), ProjError> {
        let root = crate::wkt::parse_wkt(wkt).map_err(|detail| ProjError::InvalidCrsString {
            input: wkt.to_string(),
            reason: format!("invalid WKT syntax: {detail}"),
        })?;
        if let Some(code) = root.top_level_epsg_code() {
            let model = Self::from_epsg(code)?;
            crate::wkt::validate_wkt_node_against_epsg(&root, code, &model).map_err(|detail| {
                ProjError::InvalidCrsString {
                    input: format!("EPSG:{code}"),
                    reason: format!("WKT parameters contradict EPSG:{code}: {detail}"),
                }
            })?;
            return Ok((model, code));
        }
        if let Some(54009) = root.top_level_esri_code() {
            let model = Self::world_mollweide();
            crate::wkt::validate_wkt_against_model(wkt, "ESRI:54009", &model).map_err(|detail| {
                ProjError::InvalidCrsString {
                    input: "ESRI:54009".into(),
                    reason: format!("WKT parameters contradict ESRI:54009: {detail}"),
                }
            })?;
            return Ok((model, 54009));
        }
        match crate::wkt::model_from_wkt_node(&root) {
            Ok(Some(resolved)) => Ok(resolved),
            Ok(None) => Err(ProjError::InvalidCrsString {
                input: wkt.to_string(),
                reason: "WKT does not contain a top-level EPSG authority code".into(),
            }),
            Err(detail) => Err(ProjError::InvalidCrsString {
                input: wkt.to_string(),
                reason: detail,
            }),
        }
    }
}

/// Parse a user CRS string (`EPSG:32610`, `CRS84`, URN, OGC URL, PROJ4 fragment, etc.) into
/// `(CrsModel, epsg_code)`, returning a human-readable error message on failure.
pub fn parse_coord_crs_with_epsg(raw: &str) -> Result<(CrsModel, u16), String> {
    CrsModel::from_user_str(raw).map_err(|e| e.to_string())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProjDatum {
    Wgs84,
    Nad83,
    Nad27,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProjEllps {
    Wgs84Like,
    Clarke1866,
}

/// Split a lowercased PROJ4 string into bare tokens with leading `+` stripped.
pub(crate) fn iter_proj_tokens(lower: &str) -> impl Iterator<Item = &str> {
    lower
        .split_whitespace()
        .map(|t| t.trim_start_matches('+'))
        .filter(|t| !t.is_empty())
}

/// Parse a PROJ4 `+sweep=` value (`"x"` or `"y"`, already lowercased).
pub(crate) fn parse_proj_sweep(val: &str) -> Option<SweepAxis> {
    match val {
        "x" => Some(SweepAxis::X),
        "y" => Some(SweepAxis::Y),
        _ => None,
    }
}

fn canonical_proj_unit(u: &str) -> &str {
    match u {
        "m" | "metre" | "meter" => "m",
        "km" | "kilometre" | "kilometer" => "km",
        "ft" | "foot" => "ft",
        other => other,
    }
}

fn set_unique<T: PartialEq>(
    slot: &mut Option<T>,
    val: T,
    label: &str,
    invalid: &impl Fn(String) -> ProjError,
) -> Result<(), ProjError> {
    if let Some(prev) = slot.as_ref()
        && *prev != val
    {
        return Err(invalid(format!(
            "conflicting +{label} parameters in PROJ string"
        )));
    }
    *slot = Some(val);
    Ok(())
}

fn parse_proj_unit_metres(
    u: &str,
    invalid: &impl Fn(String) -> ProjError,
) -> Result<f64, ProjError> {
    match u {
        "m" | "metre" | "meter" => Ok(1.0),
        "km" | "kilometre" | "kilometer" => Ok(1000.0),
        "dm" => Ok(0.1),
        "cm" => Ok(0.01),
        "mm" => Ok(0.001),
        "ft" | "foot" => Ok(0.3048),
        "us-ft" => Ok(1200.0 / 3937.0),
        "yd" => Ok(0.9144),
        "mi" => Ok(1609.344),
        _ => Err(invalid(format!(
            "unsupported linear units '+units={u}' in PROJ string"
        ))),
    }
}

fn resolve_proj_linear_unit(
    units: Option<&str>,
    to_meter: Option<f64>,
    invalid: &impl Fn(String) -> ProjError,
) -> Result<f64, ProjError> {
    let named_unit_m = units
        .map(|u| parse_proj_unit_metres(u, invalid))
        .transpose()?;
    match (named_unit_m, to_meter) {
        (Some(u), Some(tm)) => {
            if (u - tm).abs() / u.max(tm) > 1e-6 {
                return Err(invalid(format!(
                    "conflicting '+units=' ({u} m) and '+to_meter={tm}' in PROJ string"
                )));
            }
            Ok(tm)
        }
        (Some(u), None) => Ok(u),
        (None, Some(tm)) => Ok(tm),
        (None, None) => Ok(1.0),
    }
}

fn parse_proj4(
    tokens: &[&str],
    invalid: &impl Fn(String) -> ProjError,
) -> Result<(CrsModel, u16), ProjError> {
    let parse_finite = |label: &str, val: &str| -> Result<f64, ProjError> {
        val.parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .ok_or_else(|| invalid(format!("invalid '+{label}={val}' in PROJ string")))
    };
    let set_finite = |slot: &mut Option<f64>, label: &str, val: &str| -> Result<(), ProjError> {
        set_unique(slot, parse_finite(label, val)?, label, invalid)
    };
    let mut init_epsg: Option<&str> = None;
    let mut proj_name: Option<&str> = None;
    let mut zone: Option<&str> = None;
    let mut is_south = false;
    let mut datum: Option<ProjDatum> = None;
    let mut ellps: Option<ProjEllps> = None;
    let mut has_zero_towgs84 = false;
    let mut nadgrids: Option<&str> = None;
    let mut has_pm = false;
    let mut a: Option<f64> = None;
    let mut b: Option<f64> = None;
    let mut r: Option<f64> = None;
    let mut rf: Option<f64> = None;
    let mut has_custom_ellps_param = false;
    let mut units: Option<&str> = None;
    let mut to_meter: Option<f64> = None;
    let mut lon_0: Option<f64> = None;
    let mut lat_ts: Option<f64> = None;
    let mut x_0: Option<f64> = None;
    let mut y_0: Option<f64> = None;
    let mut k: Option<f64> = None;
    let mut h: Option<f64> = None;
    let mut sweep: Option<SweepAxis> = None;

    for &tok in tokens {
        let Some((key, val)) = tok.split_once('=') else {
            match tok {
                "south" => is_south = true,
                // Standard harmless metadata flags.
                "no_defs" | "wktext" => {}
                other => {
                    return Err(invalid(format!(
                        "unsupported PROJ flag '+{other}' in PROJ string"
                    )));
                }
            }
            continue;
        };
        match key {
            "init" => {
                let digits = val
                    .strip_prefix("epsg:")
                    .ok_or_else(|| invalid(format!("unsupported '+init={val}' in PROJ string")))?;
                set_unique(&mut init_epsg, digits, "init", invalid)?;
            }
            "proj" => set_unique(&mut proj_name, val, "proj", invalid)?,
            "zone" => set_unique(&mut zone, val, "zone", invalid)?,
            "type" => {
                if val != "crs" {
                    return Err(invalid(format!(
                        "unsupported PROJ parameter '+type={val}' in PROJ string"
                    )));
                }
            }
            "datum" => {
                let parsed = match val {
                    "wgs84" => ProjDatum::Wgs84,
                    "nad83" => ProjDatum::Nad83,
                    "nad27" => ProjDatum::Nad27,
                    other => {
                        return Err(invalid(format!(
                            "unsupported PROJ datum '+datum={other}'"
                        )));
                    }
                };
                set_unique(&mut datum, parsed, "datum", invalid)?;
            }
            "ellps" => {
                let parsed = match val {
                    "wgs84" | "grs80" => ProjEllps::Wgs84Like,
                    "clrk66" => ProjEllps::Clarke1866,
                    other => {
                        return Err(invalid(format!(
                            "unsupported PROJ ellipsoid '+ellps={other}'"
                        )));
                    }
                };
                set_unique(&mut ellps, parsed, "ellps", invalid)?;
            }
            "towgs84" => {
                let parts: Vec<&str> = val.split(',').collect();
                if parts.is_empty()
                    || parts.iter().any(|p| {
                        p.trim()
                            .parse::<f64>()
                            .map(|v| !v.is_finite() || v != 0.0)
                            .unwrap_or(true)
                    })
                {
                    return Err(invalid(format!(
                        "unsupported non-zero '+towgs84={val}' in PROJ string"
                    )));
                }
                has_zero_towgs84 = true;
            }
            "nadgrids" => set_unique(&mut nadgrids, val, "nadgrids", invalid)?,
            "pm" => {
                let is_greenwich = val == "greenwich"
                    || val
                        .strip_suffix('d')
                        .unwrap_or(val)
                        .parse::<f64>()
                        .is_ok_and(|v| v.is_finite() && v == 0.0);
                if !is_greenwich {
                    return Err(invalid(format!(
                        "unsupported prime meridian '+pm={val}' in PROJ string"
                    )));
                }
                has_pm = true;
            }
            "a" => set_finite(&mut a, "a", val)?,
            "b" => set_finite(&mut b, "b", val)?,
            "r" => set_finite(&mut r, "R", val)?,
            "rf" => {
                set_finite(&mut rf, "rf", val)?;
                has_custom_ellps_param = true;
            }
            "f" | "es" | "e" => {
                has_custom_ellps_param = true;
            }
            "units" => set_unique(&mut units, canonical_proj_unit(val), "units", invalid)?,
            "to_meter" => {
                let v = val
                    .parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .ok_or_else(|| invalid(format!("invalid '+to_meter={val}' in PROJ string")))?;
                set_unique(&mut to_meter, v, "to_meter", invalid)?;
            }
            "h" => set_finite(&mut h, "h", val)?,
            "sweep" => {
                let parsed = parse_proj_sweep(val).ok_or_else(|| {
                    invalid(format!(
                        "unsupported '+sweep={val}' in PROJ string (expected 'x' or 'y')"
                    ))
                })?;
                set_unique(&mut sweep, parsed, "sweep", invalid)?;
            }
            "lon_0" => set_finite(&mut lon_0, "lon_0", val)?,
            "lat_ts" => set_finite(&mut lat_ts, "lat_ts", val)?,
            "x_0" => set_finite(&mut x_0, "x_0", val)?,
            "y_0" => set_finite(&mut y_0, "y_0", val)?,
            "k" | "k_0" => set_finite(&mut k, key, val)?,
            other => {
                return Err(invalid(format!(
                    "unsupported PROJ parameter '+{other}={val}' in PROJ string"
                )));
            }
        }
    }

    if let Some(digits) = init_epsg {
        if proj_name.is_some()
            || zone.is_some()
            || is_south
            || datum.is_some()
            || ellps.is_some()
            || has_zero_towgs84
            || nadgrids.is_some()
            || has_pm
            || a.is_some()
            || b.is_some()
            || r.is_some()
            || has_custom_ellps_param
            || lon_0.is_some()
            || lat_ts.is_some()
            || x_0.is_some()
            || y_0.is_some()
            || k.is_some()
            || h.is_some()
            || sweep.is_some()
            || to_meter.is_some()
        {
            return Err(invalid(
                "+init=epsg: with semantic parameter overrides is not supported".into(),
            ));
        }
        let (model, code) = if digits == "900913" {
            (CrsModel::Epsg3857, 3857)
        } else {
            let code = digits
                .parse::<u16>()
                .map_err(|_| invalid(format!("invalid EPSG code in '+init=epsg:{digits}'")))?;
            let model = CrsModel::from_epsg(code).map_err(|e| invalid(e.to_string()))?;
            (model, code)
        };
        if let Some(u) = units {
            if model.is_geographic() || matches!(model.unshifted(), CrsModel::RotatedPole(_)) {
                return Err(invalid(format!(
                    "linear units '+units={u}' cannot be used with geographic EPSG:{code}"
                )));
            }
            let unit_m = parse_proj_unit_metres(u, invalid)?;
            let expected_unit = model.linear_unit_metres();
            if (unit_m - expected_unit).abs() / expected_unit.max(unit_m) > 1e-6 {
                return Err(invalid(format!(
                    "linear units '+units={u}' ({unit_m} m) contradict EPSG:{code} (expected {expected_unit} m)"
                )));
            }
        }
        return Ok((model, code));
    }

    let check_metre_units = || -> Result<(), ProjError> {
        if let Some(u) = units
            && !matches!(u, "m" | "metre" | "meter")
        {
            return Err(invalid(format!(
                "unsupported linear units '+units={u}' in PROJ string"
            )));
        }
        Ok(())
    };

    let resolve_datum = || -> Result<ProjDatum, ProjError> {
        if nadgrids.is_some() {
            return Err(invalid("unsupported '+nadgrids' in PROJ string".into()));
        }
        if a.is_some() || b.is_some() || r.is_some() || has_custom_ellps_param {
            return Err(invalid(
                "custom ellipsoid/sphere parameters (+a/+b/+rf/+f/+R) are not supported in PROJ string"
                    .into(),
            ));
        }
        match (datum, ellps) {
            (None, None) | (None, Some(ProjEllps::Wgs84Like)) => Ok(ProjDatum::Wgs84),
            (Some(ProjDatum::Wgs84), None | Some(ProjEllps::Wgs84Like)) => Ok(ProjDatum::Wgs84),
            (Some(ProjDatum::Nad83), None | Some(ProjEllps::Wgs84Like)) => Ok(ProjDatum::Nad83),
            (Some(ProjDatum::Nad27), None | Some(ProjEllps::Clarke1866)) => {
                if has_zero_towgs84 {
                    return Err(invalid(
                        "conflicting '+towgs84=0,...' with '+datum=NAD27' in PROJ string".into(),
                    ));
                }
                Ok(ProjDatum::Nad27)
            }
            (None, Some(ProjEllps::Clarke1866)) => Err(invalid(
                "'+ellps=clrk66' without a supported '+datum=' is not supported in PROJ string"
                    .into(),
            )),
            (Some(_), Some(_)) => Err(invalid(
                "conflicting '+datum=' and '+ellps=' in PROJ string".into(),
            )),
        }
    };

    let check_common_proj_unsupported =
        |proj_label: &str, allow_geos_params: bool| -> Result<(), ProjError> {
            if zone.is_some() || is_south || lat_ts.is_some() || k.is_some() {
                return Err(invalid(format!(
                    "unsupported parameters (+zone/+south/+lat_ts/+k) for '{proj_label}'"
                )));
            }
            if !allow_geos_params && (h.is_some() || sweep.is_some() || to_meter.is_some()) {
                return Err(invalid(format!(
                    "unsupported parameters (+h/+sweep/+to_meter) for '{proj_label}'"
                )));
            }
            if nadgrids.is_some() {
                return Err(invalid(format!(
                    "unsupported '+nadgrids' for '{proj_label}' in PROJ string"
                )));
            }
            Ok(())
        };

    let resolve_wgs84_or_sphere_ellipsoid =
        |proj_label: &str, allow_explicit_ab_rf: bool| -> Result<Ellipsoid, ProjError> {
            if let Some(radius) = r {
                if a.is_some() || b.is_some() || has_custom_ellps_param {
                    return Err(invalid(format!(
                        "conflicting ellipsoid parameters with '+R=' for '{proj_label}'"
                    )));
                }
                if !Ellipsoid::is_earth_sphere_radius(radius) {
                    return Err(invalid(format!(
                        "sphere radius '+R={radius}' is outside Earth range"
                    )));
                }
                if datum.is_some_and(|d| d != ProjDatum::Wgs84)
                    || ellps.is_some_and(|e| e != ProjEllps::Wgs84Like)
                {
                    return Err(invalid(format!(
                        "conflicting datum/ellipsoid on '{proj_label}' PROJ string"
                    )));
                }
                Ok(Ellipsoid::sphere(radius))
            } else if allow_explicit_ab_rf && (a.is_some() || b.is_some() || rf.is_some()) {
                if has_custom_ellps_param && rf.is_none() {
                    return Err(invalid(format!(
                        "unsupported custom ellipsoid parameter (+f/+es/+e) for '{proj_label}'"
                    )));
                }
                if datum.is_some_and(|d| !matches!(d, ProjDatum::Wgs84 | ProjDatum::Nad83))
                    || ellps.is_some_and(|e| e != ProjEllps::Wgs84Like)
                {
                    return Err(invalid(format!(
                        "conflicting datum/ellipsoid on '{proj_label}' PROJ string"
                    )));
                }
                let a_val = a.ok_or_else(|| {
                    invalid(format!(
                        "incomplete ellipsoid for '{proj_label}': missing '+a='"
                    ))
                })?;
                if !a_val.is_finite() || a_val <= 0.0 {
                    return Err(invalid(format!("invalid '+a={a_val}' for '{proj_label}'")));
                }
                let inv_f = match (b, rf) {
                    (Some(_), Some(_)) => {
                        return Err(invalid(format!(
                            "conflicting '+b=' and '+rf=' for '{proj_label}'"
                        )));
                    }
                    (None, Some(rf_val)) => {
                        if !rf_val.is_finite() || (rf_val != 0.0 && rf_val <= 1.0) {
                            return Err(invalid(format!(
                                "invalid '+rf={rf_val}' for '{proj_label}'"
                            )));
                        }
                        rf_val
                    }
                    (Some(b_val), None) => {
                        if !b_val.is_finite() || b_val <= 0.0 || b_val > a_val {
                            return Err(invalid(format!(
                                "invalid '+b={b_val}' for '{proj_label}'"
                            )));
                        }
                        if (a_val - b_val).abs() < 1e-6 {
                            0.0
                        } else {
                            a_val / (a_val - b_val)
                        }
                    }
                    (None, None) => {
                        return Err(invalid(format!(
                            "incomplete ellipsoid for '{proj_label}': missing '+b=' or '+rf='"
                        )));
                    }
                };
                Ellipsoid::resolve_wgs84_or_sphere(a_val, inv_f, &format!("'{proj_label}'"))
                    .map_err(invalid)
            } else {
                let eff_datum = resolve_datum()?;
                if !matches!(eff_datum, ProjDatum::Wgs84 | ProjDatum::Nad83) {
                    return Err(invalid(format!(
                        "unsupported datum for '{proj_label}' in PROJ string"
                    )));
                }
                Ok(Ellipsoid::WGS84)
            }
        };

    match proj_name {
        Some("longlat" | "latlong") => {
            if zone.is_some()
                || is_south
                || units.is_some()
                || to_meter.is_some()
                || lon_0.is_some()
                || lat_ts.is_some()
                || x_0.is_some()
                || y_0.is_some()
                || k.is_some()
                || h.is_some()
                || sweep.is_some()
            {
                return Err(invalid(
                    "projected/UTM parameters are not supported with '+proj=longlat'".into(),
                ));
            }
            let eff_datum = resolve_datum()?;
            let code = match eff_datum {
                ProjDatum::Wgs84 => 4326,
                ProjDatum::Nad83 => 4269,
                ProjDatum::Nad27 => 4267,
            };
            let model = CrsModel::from_epsg(code).map_err(|e| invalid(e.to_string()))?;
            Ok((model, code))
        }
        Some("utm") => {
            check_metre_units()?;
            if lon_0.is_some()
                || lat_ts.is_some()
                || x_0.is_some()
                || y_0.is_some()
                || k.is_some()
                || h.is_some()
                || sweep.is_some()
                || to_meter.is_some()
            {
                return Err(invalid(
                    "non-default projection overrides (+lon_0/+lat_ts/+x_0/+y_0/+k) are not supported with '+proj=utm'".into(),
                ));
            }
            let eff_datum = resolve_datum()?;
            let zone_num = zone
                .and_then(|z| z.parse::<u16>().ok())
                .filter(|&z| (1..=60).contains(&z))
                .ok_or_else(|| invalid("missing or invalid '+zone=' for '+proj=utm'".into()))?;
            let code = match eff_datum {
                ProjDatum::Wgs84 => {
                    if is_south {
                        32700 + zone_num
                    } else {
                        32600 + zone_num
                    }
                }
                ProjDatum::Nad27 => {
                    if is_south || !(1..=23).contains(&zone_num) {
                        return Err(invalid(format!(
                            "NAD27 UTM is only supported for northern zones 1..=23 (got zone={zone_num}, south={is_south})"
                        )));
                    }
                    26700 + zone_num
                }
                ProjDatum::Nad83 => {
                    if is_south || !(1..=23).contains(&zone_num) {
                        return Err(invalid(format!(
                            "NAD83 UTM is only supported for northern zones 1..=23 (got zone={zone_num}, south={is_south})"
                        )));
                    }
                    26900 + zone_num
                }
            };
            let model = CrsModel::from_epsg(code).map_err(|e| invalid(e.to_string()))?;
            Ok((model, code))
        }
        Some("merc") => {
            check_metre_units()?;
            if zone.is_some() || is_south || h.is_some() || sweep.is_some() || to_meter.is_some() {
                return Err(invalid(
                    "UTM/geostationary/custom-unit parameters are not supported with '+proj=merc'"
                        .into(),
                ));
            }
            if lon_0.is_some_and(|v| v != 0.0)
                || lat_ts.is_some_and(|v| v != 0.0)
                || x_0.is_some_and(|v| v != 0.0)
                || y_0.is_some_and(|v| v != 0.0)
                || k.is_some_and(|v| (v - 1.0).abs() > 1e-12)
            {
                return Err(invalid(
                    "non-default Mercator parameters (+lon_0/+lat_ts/+x_0/+y_0/+k) are not supported in PROJ string"
                        .into(),
                ));
            }
            const WEB_MERC_R: f64 = 6_378_137.0;
            let is_web_merc_sphere = !has_custom_ellps_param
                && ((a.is_some_and(|v| (v - WEB_MERC_R).abs() <= 1e-6)
                    && b.is_some_and(|v| (v - WEB_MERC_R).abs() <= 1e-6)
                    && r.is_none())
                    || (r.is_some_and(|v| (v - WEB_MERC_R).abs() <= 1e-6)
                        && a.is_none()
                        && b.is_none()));
            if is_web_merc_sphere {
                if datum.is_some_and(|d| d != ProjDatum::Wgs84)
                    || ellps.is_some_and(|e| e != ProjEllps::Wgs84Like)
                {
                    return Err(invalid(
                        "conflicting datum/ellipsoid on Web Mercator PROJ string".into(),
                    ));
                }
                if let Some(grid) = nadgrids
                    && grid != "@null"
                {
                    return Err(invalid(format!(
                        "unsupported '+nadgrids={grid}' on Web Mercator PROJ string"
                    )));
                }
                return Ok((CrsModel::Epsg3857, 3857));
            }
            let eff_datum = resolve_datum()?;
            if eff_datum == ProjDatum::Wgs84 {
                return Ok((CrsModel::WorldMercator, 3395));
            }
            Err(invalid(
                "unsupported datum for '+proj=merc' in PROJ string".into(),
            ))
        }
        Some("moll") => {
            check_common_proj_unsupported("+proj=moll", false)?;
            let unit_m = resolve_proj_linear_unit(units, None, invalid)?;
            let ellip = resolve_wgs84_or_sphere_ellipsoid("+proj=moll", false)?;
            let lon0_deg = lon_0.unwrap_or(0.0);
            let fe_m = x_0.unwrap_or(0.0);
            let fn_m = y_0.unwrap_or(0.0);
            Ok(crate::crs::build_mollweide_from_metres(
                ellip, lon0_deg, fe_m, fn_m, unit_m,
            ))
        }
        Some("geos") => {
            check_common_proj_unsupported("+proj=geos", true)?;
            let h_m = h.ok_or_else(|| invalid("missing required '+h=' for '+proj=geos'".into()))?;
            if !h_m.is_finite() || h_m <= 0.0 {
                return Err(invalid(format!(
                    "invalid '+h={h_m}' for '+proj=geos' (must be finite and > 0)"
                )));
            }
            let unit_m = resolve_proj_linear_unit(units, to_meter, invalid)?;
            let ellip = resolve_wgs84_or_sphere_ellipsoid("+proj=geos", true)?;
            let lon0_deg = lon_0.unwrap_or(0.0);
            let fe_m = x_0.unwrap_or(0.0);
            let fn_m = y_0.unwrap_or(0.0);
            let sweep_axis = sweep.unwrap_or(SweepAxis::Y);
            Ok(crate::crs::build_geostationary_from_metres(
                ellip, h_m, lon0_deg, sweep_axis, fe_m, fn_m, unit_m,
            ))
        }
        _ => Err(invalid(format!(
            "unsupported PROJ projection '{}'",
            proj_name.unwrap_or("")
        ))),
    }
}

/// Extract the top-level EPSG code from a WKT1 (`AUTHORITY["EPSG","<code>"]`) or WKT2
/// (`ID["EPSG",<code>]`) CRS string, returning `None` if the WKT is syntactically malformed,
/// has trailing unparsed tokens, has no top-level EPSG code, or if the WKT's explicit CRS
/// parameters contradict the EPSG code's known definition.
///
/// Parses the WKT in a single pass so only top-level `AUTHORITY` / `ID` clauses belonging to the
/// outer CRS node are matched. Inner datum, ellipsoid, prime-meridian, base-CRS, and unit
/// authorities (such as `9001` for metre) are ignored, even when they appear after the outer CRS
/// authority or when the outer CRS has no authority clause of its own.
///
/// For a detailed syntax or mismatch error message, prefer [`CrsModel::from_wkt`].
pub fn extract_epsg_from_wkt(wkt: &str) -> Option<u16> {
    let root = crate::wkt::parse_wkt(wkt).ok()?;
    let code = root.top_level_epsg_code()?;
    if let Ok(model) = CrsModel::from_epsg(code)
        && crate::wkt::validate_wkt_node_against_epsg(&root, code, &model).is_err()
    {
        return None;
    }
    Some(code)
}

#[cfg(test)]
mod tests;
