//! Canonical user CRS-string parsing and WKT EPSG extraction.

use crate::crs::{CrsModel, ProjError};
use crate::ellipsoid::{Ellipsoid, Geostationary, Mollweide, SweepAxis};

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
                if !(6.35e6..=6.40e6).contains(&radius) {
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
                if inv_f == 0.0 {
                    if !(6.35e6..=6.40e6).contains(&a_val) {
                        return Err(invalid(format!(
                            "sphere radius '+a={a_val}' is outside Earth range"
                        )));
                    }
                    Ok(Ellipsoid::sphere(a_val))
                } else if (a_val - Ellipsoid::WGS84.a).abs() <= 1.0
                    && (inv_f - 298.257_223_563).abs() <= 0.01
                {
                    Ok(Ellipsoid::new(a_val, inv_f))
                } else {
                    Err(invalid(format!(
                        "unsupported ellipsoid (a={a_val}, 1/f={inv_f}) for '{proj_label}'"
                    )))
                }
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
            let mut m = Mollweide::new(ellip, lon0_deg, fe_m / unit_m, fn_m / unit_m);
            m.unit = unit_m;
            let is_world_mollweide = (m.a - Ellipsoid::WGS84.a).abs() <= 1.0
                && lon0_deg.abs() <= 1e-9
                && fe_m.abs() <= 1e-6
                && fn_m.abs() <= 1e-6
                && (unit_m - 1.0).abs() <= 1e-9;
            let code = if is_world_mollweide { 54009 } else { 0 };
            Ok((CrsModel::Mollweide(m), code))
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
            let mut g =
                Geostationary::new(ellip, h_m, lon0_deg, sweep_axis, fe_m / unit_m, fn_m / unit_m);
            g.unit = unit_m;
            Ok((CrsModel::Geostationary(g), 0))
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
mod tests {
    use super::*;

    #[test]
    fn parses_user_crs_strings() {
        assert_eq!(
            CrsModel::from_user_str("EPSG:3857").unwrap(),
            (CrsModel::Epsg3857, 3857)
        );
        assert_eq!(
            CrsModel::from_user_str("CRS:84").unwrap(),
            (CrsModel::Geographic, 4326)
        );
        assert_eq!(
            CrsModel::from_user_str("urn:ogc:def:crs:EPSG::32610")
                .unwrap()
                .1,
            32610
        );
        assert_eq!(
            CrsModel::from_user_str("http://www.opengis.net/def/crs/EPSG/0/32610")
                .unwrap()
                .1,
            32610
        );
        assert_eq!(
            CrsModel::from_user_str("+proj=utm +zone=10 +south")
                .unwrap()
                .1,
            32710
        );
        assert_eq!(
            CrsModel::from_user_str("EPSG:900913").unwrap(),
            (CrsModel::Epsg3857, 3857)
        );
        assert!(CrsModel::from_user_str("not-a-crs").is_err());
    }

    #[test]
    fn extracts_epsg_from_wkt1_and_wkt2() {
        let wkt1 = r#"PROJCS["WGS 84 / Pseudo-Mercator",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]],AUTHORITY["EPSG","6326"]],UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],AUTHORITY["EPSG","4326"]],UNIT["metre",1,AUTHORITY["EPSG","9001"]],AUTHORITY["EPSG","3857"]]"#;
        assert_eq!(extract_epsg_from_wkt(wkt1), Some(3857));

        let wkt2 = r#"PROJCRS["WGS 84 / UTM zone 10N",BASEGEOGCRS["WGS 84",ID["EPSG",4326]],CS[Cartesian,2],AXIS["(E)",east,LENGTHUNIT["metre",1,ID["EPSG",9001]]],ID["EPSG",32610]]"#;
        assert_eq!(extract_epsg_from_wkt(wkt2), Some(32610));

        // Case-insensitive and whitespace-tolerant
        let lower = r#"projcs["WGS 84 / Pseudo-Mercator", authority[ "epsg" , "3857" ]]"#;
        assert_eq!(extract_epsg_from_wkt(lower), Some(3857));

        // Quoted brackets inside CRS name must not corrupt depth tracking
        let quoted_brackets = r#"PROJCS["Custom [Zone 10] (m)",AUTHORITY["EPSG","32610"]]"#;
        assert_eq!(extract_epsg_from_wkt(quoted_brackets), Some(32610));
    }

    #[test]
    fn wkt_ending_with_unit_9001_never_returns_9001() {
        // Regression for #874: when the last AUTHORITY["EPSG", ...] in the WKT is the
        // metre unit (9001) after a top-level CRS authority, return the CRS EPSG code
        // and NEVER 9001.
        let crs_then_unit = r#"PROJCS["WGS 84 / UTM zone 10N",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]],AUTHORITY["EPSG","6326"]],UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],AUTHORITY["EPSG","4326"]],AUTHORITY["EPSG","32610"],UNIT["metre",1,AUTHORITY["EPSG","9001"]]]"#;
        assert_eq!(extract_epsg_from_wkt(crs_then_unit), Some(32610));

        // WKT2 with top-level ID followed by LENGTHUNIT["metre",1,ID["EPSG",9001]]
        let wkt2_crs_then_unit = r#"PROJCRS["WGS 84 / UTM zone 10N",ID["EPSG",32610],CS[Cartesian,2],AXIS["(E)",east,LENGTHUNIT["metre",1,ID["EPSG",9001]]]]"#;
        assert_eq!(extract_epsg_from_wkt(wkt2_crs_then_unit), Some(32610));

        // Custom PROJCS with NO outer CRS authority where the last AUTHORITY is 9001 (metre):
        // must return None (never 9001, and never the inner GEOGCS 4326).
        let no_outer_with_geogcs = r#"PROJCS["Custom",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]],AUTHORITY["EPSG","6326"]],UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],AUTHORITY["EPSG","4326"]],UNIT["metre",1,AUTHORITY["EPSG","9001"]]]"#;
        assert_eq!(extract_epsg_from_wkt(no_outer_with_geogcs), None);

        let no_outer_unit_only = r#"PROJCS["Custom",UNIT["metre",1,AUTHORITY["EPSG","9001"]]]"#;
        assert_eq!(extract_epsg_from_wkt(no_outer_unit_only), None);

        // Bare unit or datum fragment must also be rejected
        let bare_unit = r#"UNIT["metre",1,AUTHORITY["EPSG","9001"]]"#;
        assert_eq!(extract_epsg_from_wkt(bare_unit), None);
        let bare_datum = r#"DATUM["WGS_1984",AUTHORITY["EPSG","6326"]]"#;
        assert_eq!(extract_epsg_from_wkt(bare_datum), None);
    }

    #[test]
    fn wkt_non_ascii_utf8_never_panics_and_resolves_epsg() {
        // Regression for #1265: multi-byte UTF-8 characters outside quotes at depth 1
        // previously panicked when slicing `&wkt[pos..]` on a continuation byte.
        assert_eq!(extract_epsg_from_wkt("PROJCS[é]"), None);
        assert!(CrsModel::from_user_str("PROJCS[é]").is_err());

        // Real-world European WKT1 with accented names inside quotes
        let wkt1_french = r#"PROJCS["RGF93 / Île-de-France (Gauß-Krüger)",GEOGCS["RGF93",DATUM["Reseau_Geodesique_Francais_1993",SPHEROID["GRS 1980",6378137,298.257222101,AUTHORITY["EPSG","7019"]],AUTHORITY["EPSG","6171"]],UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],AUTHORITY["EPSG","4171"]],UNIT["metre",1,AUTHORITY["EPSG","9001"]],AUTHORITY["EPSG","2154"]]"#;
        assert_eq!(extract_epsg_from_wkt(wkt1_french), Some(2154));

        // Real-world European WKT2 with accented names inside quotes
        let wkt2_german = r#"PROJCRS["Gauß-Krüger",BASEGEOGCRS["DHDN",ID["EPSG",4314]],CS[Cartesian,2],AXIS["(N)",north,LENGTHUNIT["metre",1,ID["EPSG",9001]]],ID["EPSG",31467]]"#;
        assert_eq!(extract_epsg_from_wkt(wkt2_german), Some(31467));

        // Non-ASCII outside quotes and immediately before AUTHORITY / ID
        let non_ascii_before_authority =
            r#"PROJCS["RGF93 / Lambert-93",é,AUTHORITY["EPSG","2154"]]"#;
        assert_eq!(
            extract_epsg_from_wkt(non_ascii_before_authority),
            Some(2154)
        );

        // Malformed non-ASCII glued directly onto AUTHORITY/ID must never panic and is rejected
        // by single-pass WKT syntax validation (#1700).
        let non_ascii_adjacent_authority =
            r#"PROJCS["RGF93 / Lambert-93",éAUTHORITY["EPSG","2154"]]"#;
        assert_eq!(extract_epsg_from_wkt(non_ascii_adjacent_authority), None);

        let non_ascii_adjacent_id = r#"PROJCRS["Gauß-Krüger",üID["EPSG",31467]]"#;
        assert_eq!(extract_epsg_from_wkt(non_ascii_adjacent_id), None);

        // 4-byte emoji inside quotes, outside quotes, and around clauses
        let emoji_inside_quotes = r#"PROJCS["Earth 🌍 / UTM 🗺️",AUTHORITY["EPSG","32610"]]"#;
        assert_eq!(extract_epsg_from_wkt(emoji_inside_quotes), Some(32610));

        let emoji_outside_quotes = r#"PROJCS["Earth",🌍,AUTHORITY["EPSG","32610"],🛰️]"#;
        assert_eq!(extract_epsg_from_wkt(emoji_outside_quotes), Some(32610));

        let emoji_only = "PROJCS[🌍🛰️🗺️]";
        assert_eq!(extract_epsg_from_wkt(emoji_only), None);

        // Escaped non-ASCII inside quotes
        let escaped_non_ascii_in_quotes = r#"PROJCS["Gau\ß-Krüger",AUTHORITY["EPSG","31467"]]"#;
        assert_eq!(
            extract_epsg_from_wkt(escaped_non_ascii_in_quotes),
            Some(31467)
        );
    }

    #[test]
    fn proj4_resolves_nad27_and_nad83_datums() {
        // NAD27 UTM zone 10N -> EPSG:26710 and matches its exact datum-shifted transform
        let (proj_nad27_utm, code) =
            CrsModel::from_user_str("+proj=utm +zone=10 +datum=NAD27").unwrap();
        let epsg_26710 = CrsModel::from_epsg(26710).unwrap();
        let epsg_32610 = CrsModel::from_epsg(32610).unwrap();
        assert_eq!(code, 26710);
        assert_eq!(proj_nad27_utm, epsg_26710);

        let p_from_proj = proj_nad27_utm
            .transform_point(&epsg_32610, 501_000.0, 4_101_000.0)
            .unwrap();
        let p_from_epsg = epsg_26710
            .transform_point(&epsg_32610, 501_000.0, 4_101_000.0)
            .unwrap();
        assert_eq!(p_from_proj, p_from_epsg);
        let shift_m =
            ((p_from_proj.0 - 501_000.0).powi(2) + (p_from_proj.1 - 4_101_000.0).powi(2)).sqrt();
        assert!(
            shift_m > 150.0 && shift_m < 300.0,
            "expected ~216 m NAD27->WGS84 shift, got {shift_m:.2} m"
        );

        // NAD27 UTM with explicit compatible ellipsoid +ellps=clrk66
        let (proj_nad27_clrk, code) =
            CrsModel::from_user_str("+proj=utm +zone=10 +datum=NAD27 +ellps=clrk66 +units=m +no_defs")
                .unwrap();
        assert_eq!(code, 26710);
        assert_eq!(proj_nad27_clrk, epsg_26710);

        // NAD27 geographic -> EPSG:4267
        let (proj_nad27_ll, code) = CrsModel::from_user_str("+proj=longlat +datum=NAD27").unwrap();
        assert_eq!(code, 4267);
        assert_eq!(proj_nad27_ll, CrsModel::from_epsg(4267).unwrap());
        assert!(!proj_nad27_ll.is_wgs84_degrees());

        // NAD83 UTM zone 10N -> EPSG:26910
        let (proj_nad83_utm, code) =
            CrsModel::from_user_str("+proj=utm +zone=10 +datum=NAD83").unwrap();
        assert_eq!(code, 26910);
        assert_eq!(proj_nad83_utm, CrsModel::from_epsg(26910).unwrap());

        // NAD83 geographic -> EPSG:4269
        let (proj_nad83_ll, code) = CrsModel::from_user_str("+proj=longlat +datum=NAD83").unwrap();
        assert_eq!(code, 4269);
        assert_eq!(proj_nad83_ll, CrsModel::from_epsg(4269).unwrap());

        // WGS84 and compatible ellipsoids still resolve to WGS84 codes
        assert_eq!(
            CrsModel::from_user_str("+proj=utm +zone=10 +datum=WGS84")
                .unwrap()
                .1,
            32610
        );
        assert_eq!(
            CrsModel::from_user_str("+proj=utm +zone=10 +ellps=WGS84")
                .unwrap()
                .1,
            32610
        );
        assert_eq!(
            CrsModel::from_user_str("+proj=utm +zone=10 +ellps=GRS80")
                .unwrap()
                .1,
            32610
        );
        assert_eq!(
            CrsModel::from_user_str("+proj=longlat +datum=WGS84 +pm=greenwich +towgs84=0,0,0")
                .unwrap(),
            (CrsModel::Geographic, 4326)
        );
    }

    #[test]
    fn proj4_refuses_unsupported_datums_ellipsoids_shifts_and_pm() {
        let refused = [
            "+proj=longlat +ellps=clrk66",
            "+proj=longlat +ellps=clrk66 +nadgrids=@conus",
            "+proj=utm +zone=10 +towgs84=1,2,3",
            "+proj=utm +zone=10 +towgs84=0,0,0,0,0,0,1",
            "+proj=longlat +pm=paris",
            "+proj=longlat +pm=2.33722917",
            "+proj=utm +zone=10 +datum=OSGB36",
            "+proj=longlat +datum=potsdam",
            "+proj=utm +zone=10 +datum=NAD27 +south",
            "+proj=utm +zone=30 +datum=NAD27",
            "+proj=utm +zone=10 +datum=NAD83 +south",
            "+proj=utm +zone=30 +datum=NAD83",
            "+proj=utm +zone=10 +datum=NAD27 +ellps=WGS84",
            "+proj=utm +zone=10 +datum=NAD27 +towgs84=0,0,0",
            "+proj=utm +zone=10 +datum=NAD27 +nadgrids=@conus",
            "+proj=longlat +a=6378137 +b=6378137",
            "+proj=longlat +R=6371000",
            "+proj=utm +zone=10 +rf=294.9786982",
            "+proj=utm +zone=10 +units=us-ft",
            "+init=epsg:32610 +towgs84=1,2,3",
            "+init=epsg:4326 +pm=paris",
        ];
        for s in refused {
            assert!(
                CrsModel::from_user_str(s).is_err(),
                "expected PROJ string to be refused, but parsed as Ok: {s}"
            );
        }
    }

    #[test]
    fn proj4_handles_web_mercator_and_world_mercator() {
        // Standard GDAL/PROJ Web Mercator string -> EPSG:3857
        let web_merc = "+proj=merc +a=6378137 +b=6378137 +lat_ts=0 +lon_0=0 +x_0=0 +y_0=0 +k=1 +units=m +nadgrids=@null +wktext +no_defs";
        assert_eq!(
            CrsModel::from_user_str(web_merc).unwrap(),
            (CrsModel::Epsg3857, 3857)
        );
        assert_eq!(
            CrsModel::from_user_str("+proj=merc +R=6378137 +nadgrids=@null").unwrap(),
            (CrsModel::Epsg3857, 3857)
        );

        // Bare +proj=merc or WGS84 ellipsoidal Mercator -> EPSG:3395 (World Mercator), NOT 3857
        assert_eq!(
            CrsModel::from_user_str("+proj=merc").unwrap(),
            (CrsModel::WorldMercator, 3395)
        );
        assert_eq!(
            CrsModel::from_user_str("+proj=merc +datum=WGS84 +units=m +no_defs").unwrap(),
            (CrsModel::WorldMercator, 3395)
        );

        // Non-standard spheres, non-null nadgrids, or shifted origins are refused
        for bad_merc in [
            "+proj=merc +a=6371000 +b=6371000 +nadgrids=@null",
            "+proj=merc +R=6371000",
            "+proj=merc +nadgrids=@null",
            "+proj=merc +a=6378137 +b=6378137 +nadgrids=@conus",
            "+proj=merc +a=6378137 +b=6378137 +lon_0=150",
            "+proj=merc +a=6378137 +b=6378137 +lat_ts=30",
            "+proj=merc +datum=NAD27",
        ] {
            assert!(
                CrsModel::from_user_str(bad_merc).is_err(),
                "expected Mercator PROJ string to be refused: {bad_merc}"
            );
        }
    }

    #[test]
    fn wkt_refuses_contradicting_datum_ellipsoid_and_projection_issue_1267() {
        // 1. NAD27 / Clarke 1866 UTM 11N WKT1 ending with AUTHORITY["EPSG","32611"] (WGS84)
        let nad27_as_32611_wkt1 = concat!(
            r#"PROJCS["NAD27 / UTM 11N","#,
            r#"GEOGCS["NAD27",DATUM["North_American_Datum_1927","#,
            r#"SPHEROID["Clarke 1866",6378206.4,294.978698213898]],"#,
            r#"PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],"#,
            r#"PROJECTION["Transverse_Mercator"],"#,
            r#"PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",-117],"#,
            r#"PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",500000],"#,
            r#"PARAMETER["false_northing",0],UNIT["metre",1],AUTHORITY["EPSG","32611"]]"#,
        );
        let err = CrsModel::from_wkt(nad27_as_32611_wkt1).unwrap_err();
        assert!(err.to_string().contains("32611"), "{err}");
        assert_eq!(extract_epsg_from_wkt(nad27_as_32611_wkt1), None);
        assert!(CrsModel::from_crs(&cogzilla_raster::Crs::Wkt(nad27_as_32611_wkt1.into())).is_err());

        // 2. NAD27 / Clarke 1866 UTM 11N WKT2 ending with ID["EPSG",32611]
        let nad27_as_32611_wkt2 = concat!(
            r#"PROJCRS["NAD27 / UTM 11N","#,
            r#"BASEGEOGCRS["NAD27",DATUM["North American Datum 1927","#,
            r#"ELLIPSOID["Clarke 1866",6378206.4,294.978698213898,LENGTHUNIT["metre",1]]]],"#,
            r#"CONVERSION["UTM 11N",METHOD["Transverse Mercator"],"#,
            r#"PARAMETER["Latitude of natural origin",0],"#,
            r#"PARAMETER["Longitude of natural origin",-117],"#,
            r#"PARAMETER["Scale factor at natural origin",0.9996],"#,
            r#"PARAMETER["False easting",500000],PARAMETER["False northing",0]],"#,
            r#"CS[Cartesian,2],AXIS["E",east,LENGTHUNIT["metre",1]],ID["EPSG",32611]]"#,
        );
        assert!(CrsModel::from_wkt(nad27_as_32611_wkt2).is_err());
        assert_eq!(extract_epsg_from_wkt(nad27_as_32611_wkt2), None);

        // 3. Reverse fixture: WGS84 UTM 11N WKT1 & WKT2 ending with EPSG:26711 (NAD27)
        let wgs84_as_26711_wkt1 = concat!(
            r#"PROJCS["WGS 84 / UTM 11N","#,
            r#"GEOGCS["WGS 84",DATUM["WGS_1984","#,
            r#"SPHEROID["WGS 84",6378137,298.257223563]],"#,
            r#"PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],"#,
            r#"PROJECTION["Transverse_Mercator"],"#,
            r#"PARAMETER["central_meridian",-117],PARAMETER["scale_factor",0.9996],"#,
            r#"PARAMETER["false_easting",500000],PARAMETER["false_northing",0],"#,
            r#"UNIT["metre",1],AUTHORITY["EPSG","26711"]]"#,
        );
        assert!(CrsModel::from_wkt(wgs84_as_26711_wkt1).is_err());
        assert_eq!(extract_epsg_from_wkt(wgs84_as_26711_wkt1), None);

        let wgs84_as_26711_wkt2 = concat!(
            r#"PROJCRS["WGS 84 / UTM 11N","#,
            r#"BASEGEOGCRS["WGS 84",DATUM["World Geodetic System 1984","#,
            r#"ELLIPSOID["WGS 84",6378137,298.257223563]]],"#,
            r#"ID["EPSG",26711]]"#,
        );
        assert!(CrsModel::from_wkt(wgs84_as_26711_wkt2).is_err());

        // 4. Projection method mismatch (LCC or Mercator with UTM EPSG:32611)
        let lcc_as_32611 = concat!(
            r#"PROJCS["Custom LCC",GEOGCS["WGS 84",DATUM["WGS_1984","#,
            r#"SPHEROID["WGS 84",6378137,298.257223563]]],"#,
            r#"PROJECTION["Lambert_Conformal_Conic_2SP"],AUTHORITY["EPSG","32611"]]"#,
        );
        assert!(CrsModel::from_wkt(lcc_as_32611).is_err());

        let merc_as_32611 = concat!(
            r#"PROJCS["Custom Merc",GEOGCS["WGS 84",DATUM["WGS_1984","#,
            r#"SPHEROID["WGS 84",6378137,298.257223563]]],"#,
            r#"PROJECTION["Mercator_1SP"],AUTHORITY["EPSG","32611"]]"#,
        );
        assert!(CrsModel::from_wkt(merc_as_32611).is_err());

        // 5. UTM zone / central meridian mismatch (-123 for zone 10N vs EPSG:32611 = -117)
        let zone10_as_32611 = concat!(
            r#"PROJCS["UTM 10N",GEOGCS["WGS 84",DATUM["WGS_1984","#,
            r#"SPHEROID["WGS 84",6378137,298.257223563]]],"#,
            r#"PROJECTION["Transverse_Mercator"],"#,
            r#"PARAMETER["central_meridian",-123],PARAMETER["scale_factor",0.9996],"#,
            r#"PARAMETER["false_easting",500000],PARAMETER["false_northing",0],"#,
            r#"UNIT["metre",1],AUTHORITY["EPSG","32611"]]"#,
        );
        assert!(CrsModel::from_wkt(zone10_as_32611).is_err());

        // 6. Hemisphere / false northing mismatch (10_000_000 south vs EPSG:32611 north = 0)
        let south_as_north = concat!(
            r#"PROJCS["UTM 11S",GEOGCS["WGS 84",DATUM["WGS_1984","#,
            r#"SPHEROID["WGS 84",6378137,298.257223563]]],"#,
            r#"PROJECTION["Transverse_Mercator"],"#,
            r#"PARAMETER["central_meridian",-117],PARAMETER["false_northing",10000000],"#,
            r#"UNIT["metre",1],AUTHORITY["EPSG","32611"]]"#,
        );
        assert!(CrsModel::from_wkt(south_as_north).is_err());

        // 7. Geographic vs projected kind mismatch
        assert!(
            CrsModel::from_wkt(r#"GEOGCS["WGS 84",AUTHORITY["EPSG","32611"]]"#).is_err()
        );
        assert!(
            CrsModel::from_wkt(r#"PROJCS["Projected",AUTHORITY["EPSG","4326"]]"#).is_err()
        );

        // 8. Linear unit mismatch (US survey foot vs metre-based EPSG:32611)
        let foot_as_32611 = concat!(
            r#"PROJCS["UTM 11N ft",GEOGCS["WGS 84",DATUM["WGS_1984","#,
            r#"SPHEROID["WGS 84",6378137,298.257223563]]],"#,
            r#"PROJECTION["Transverse_Mercator"],"#,
            r#"UNIT["US survey foot",0.3048006096012192],AUTHORITY["EPSG","32611"]]"#,
        );
        assert!(CrsModel::from_wkt(foot_as_32611).is_err());
    }

    #[test]
    fn wkt_accepts_valid_consistent_crs_definitions() {
        let valid_cases: [(&str, u16); 9] = [
            // WGS84 / UTM 11N (WKT1)
            (
                concat!(
                    r#"PROJCS["WGS 84 / UTM 11N",GEOGCS["WGS 84",DATUM["WGS_1984","#,
                    r#"SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],"#,
                    r#"UNIT["degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],"#,
                    r#"PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",-117],"#,
                    r#"PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",500000],"#,
                    r#"PARAMETER["false_northing",0],UNIT["metre",1],AUTHORITY["EPSG","32611"]]"#,
                ),
                32611,
            ),
            // NAD27 / UTM 11N (WKT1)
            (
                concat!(
                    r#"PROJCS["NAD27 / UTM 11N",GEOGCS["NAD27",DATUM["North_American_Datum_1927","#,
                    r#"SPHEROID["Clarke 1866",6378206.4,294.978698213898]],PRIMEM["Greenwich",0],"#,
                    r#"UNIT["degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],"#,
                    r#"PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",-117],"#,
                    r#"PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",500000],"#,
                    r#"PARAMETER["false_northing",0],UNIT["metre",1],AUTHORITY["EPSG","26711"]]"#,
                ),
                26711,
            ),
            // Web Mercator EPSG:3857 (WKT1 with Mercator_1SP)
            (
                concat!(
                    r#"PROJCS["Web Mercator",GEOGCS["WGS 84",DATUM["WGS_1984","#,
                    r#"SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0]],"#,
                    r#"PROJECTION["Mercator_1SP"],PARAMETER["central_meridian",0],"#,
                    r#"PARAMETER["scale_factor",1],PARAMETER["false_easting",0],"#,
                    r#"PARAMETER["false_northing",0],UNIT["metre",1],AUTHORITY["EPSG","3857"]]"#,
                ),
                3857,
            ),
            // ETRS89 / LAEA Europe EPSG:3035 (WKT2 with ENSEMBLE)
            (
                concat!(
                    r#"PROJCRS["ETRS89 / LAEA Europe",BASEGEOGCRS["ETRS89","#,
                    r#"ENSEMBLE["European Terrestrial Reference System 1989 ensemble","#,
                    r#"ELLIPSOID["GRS 1980",6378137,298.257222101,LENGTHUNIT["metre",1]]]],"#,
                    r#"CONVERSION["Europe Equal Area",METHOD["Lambert Azimuthal Equal Area"],"#,
                    r#"PARAMETER["Latitude of natural origin",52],"#,
                    r#"PARAMETER["Longitude of natural origin",10],"#,
                    r#"PARAMETER["False easting",4321000],PARAMETER["False northing",3210000]],"#,
                    r#"CS[Cartesian,2],AXIS["Y",north,LENGTHUNIT["metre",1]],ID["EPSG",3035]]"#,
                ),
                3035,
            ),
            // NZGD2000 / NZTM EPSG:2193
            (
                concat!(
                    r#"PROJCS["NZTM",GEOGCS["NZGD2000",DATUM["New_Zealand_Geodetic_Datum_2000","#,
                    r#"SPHEROID["GRS 1980",6378137,298.257222101]],PRIMEM["Greenwich",0]],"#,
                    r#"PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",0],"#,
                    r#"PARAMETER["central_meridian",173],PARAMETER["scale_factor",0.9996],"#,
                    r#"PARAMETER["false_easting",1600000],PARAMETER["false_northing",10000000],"#,
                    r#"UNIT["metre",1],AUTHORITY["EPSG","2193"]]"#,
                ),
                2193,
            ),
            // WGS84 geographic EPSG:4326
            (
                concat!(
                    r#"GEOGCS["WGS 84",DATUM["WGS_1984","#,
                    r#"SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],"#,
                    r#"UNIT["degree",0.0174532925199433],AUTHORITY["EPSG","4326"]]"#,
                ),
                4326,
            ),
            // NAD83 geographic EPSG:4269
            (
                concat!(
                    r#"GEOGCS["NAD83",DATUM["North_American_Datum_1983","#,
                    r#"SPHEROID["GRS 1980",6378137,298.257222101]],PRIMEM["Greenwich",0],"#,
                    r#"UNIT["degree",0.0174532925199433],AUTHORITY["EPSG","4269"]]"#,
                ),
                4269,
            ),
            // OSGB36 / British National Grid EPSG:27700
            (
                concat!(
                    r#"PROJCS["OSGB36 / BNG",GEOGCS["OSGB 1936",DATUM["OSGB_1936","#,
                    r#"SPHEROID["Airy 1830",6377563.396,299.3249646]],PRIMEM["Greenwich",0]],"#,
                    r#"PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",49],"#,
                    r#"PARAMETER["central_meridian",-2],PARAMETER["scale_factor",0.9996012717],"#,
                    r#"PARAMETER["false_easting",400000],PARAMETER["false_northing",-100000],"#,
                    r#"UNIT["metre",1],AUTHORITY["EPSG","27700"]]"#,
                ),
                27700,
            ),
            // RGF93 / Lambert-93 EPSG:2154
            (
                concat!(
                    r#"PROJCS["RGF93 / Lambert-93",GEOGCS["RGF93","#,
                    r#"DATUM["Reseau_Geodesique_Francais_1993","#,
                    r#"SPHEROID["GRS 1980",6378137,298.257222101]]],"#,
                    r#"PROJECTION["Lambert_Conformal_Conic_2SP"],"#,
                    r#"PARAMETER["standard_parallel_1",49],PARAMETER["standard_parallel_2",44],"#,
                    r#"PARAMETER["latitude_of_origin",46.5],PARAMETER["central_meridian",3],"#,
                    r#"PARAMETER["false_easting",700000],PARAMETER["false_northing",6600000],"#,
                    r#"UNIT["metre",1],AUTHORITY["EPSG","2154"]]"#,
                ),
                2154,
            ),
        ];

        for (wkt, expected_code) in valid_cases {
            let (model, code) = CrsModel::from_wkt(wkt)
                .unwrap_or_else(|e| panic!("expected EPSG:{expected_code} WKT to succeed, got {e}"));
            assert_eq!(code, expected_code);
            assert_eq!(model, CrsModel::from_epsg(expected_code).unwrap());
            assert_eq!(extract_epsg_from_wkt(wkt), Some(expected_code));
        }
    }

    #[test]
    fn from_user_str_accepts_canonical_aliases_urns_urls_and_brackets() {
        let cases: &[(&str, CrsModel, u16)] = &[
            ("OGC:CRS84", CrsModel::Geographic, 4326),
            ("CRS84", CrsModel::Geographic, 4326),
            ("  crs:84  ", CrsModel::Geographic, 4326),
            (
                "http://www.opengis.net/def/crs/OGC/1.3/CRS84",
                CrsModel::Geographic,
                4326,
            ),
            (
                "urn:ogc:def:crs:OGC:1.3:CRS84",
                CrsModel::Geographic,
                4326,
            ),
            ("[EPSG:4326]", CrsModel::Geographic, 4326),
            ("  [ EPSG:3857 ]  ", CrsModel::Epsg3857, 3857),
            ("ESRI:102100", CrsModel::Epsg3857, 3857),
            ("esri:102113", CrsModel::Epsg3857, 3857),
            ("EPSG:4979", CrsModel::Geographic, 4979),
            ("urn:ogc:def:crs:EPSG:6.3:3857", CrsModel::Epsg3857, 3857),
            (
                "https://www.opengis.net/def/crs/EPSG/0/4326",
                CrsModel::Geographic,
                4326,
            ),
            ("+init=epsg:900913", CrsModel::Epsg3857, 3857),
            ("+init=epsg:4326", CrsModel::Geographic, 4326),
            ("+init=epsg:4979", CrsModel::Geographic, 4979),
            ("+proj=latlong", CrsModel::Geographic, 4326),
        ];
        for (input, expected_model, expected_code) in cases {
            let (model, code) = CrsModel::from_user_str(input)
                .unwrap_or_else(|e| panic!("expected {input:?} to parse, got {e}"));
            assert_eq!(code, *expected_code, "code mismatch for {input:?}");
            assert_eq!(model, *expected_model, "model mismatch for {input:?}");
        }

        // UTM zone boundary + metre unit spellings
        assert_eq!(
            CrsModel::from_user_str("+proj=utm +zone=1 +units=metre")
                .unwrap()
                .1,
            32601
        );
        assert_eq!(
            CrsModel::from_user_str("+proj=utm +zone=60 +south +units=meter")
                .unwrap()
                .1,
            32760
        );
        assert_eq!(
            parse_coord_crs_with_epsg("OGC:CRS84").unwrap(),
            (CrsModel::Geographic, 4326)
        );
        assert!(parse_coord_crs_with_epsg("bogus-crs").is_err());
    }

    #[test]
    fn from_user_str_and_from_wkt_reject_invalid_and_unsupported_inputs() {
        let invalid_user_strs = [
            "",
            "   ",
            "EPSG:",
            "EPSG:abc",
            "EPSG:0",
            "EPSG:99999",
            "+proj=utm",
            "+proj=utm +zone=0",
            "+proj=utm +zone=61",
            "+proj=utm +zone=abc",
            "+proj=utm +zone=10 +datum=WGS84 +datum=NAD83",
            "+proj=utm +zone=10 +ellps=WGS84 +ellps=clrk66",
            "+proj=utm +zone=10 +nadgrids=@a +nadgrids=@b",
            "+proj=merc +a=notanumber",
            "+proj=merc +b=nan",
            "+proj=merc +R=inf",
            "+proj=merc +lon_0=nan",
            "+proj=merc +lat_ts=inf",
            "+proj=merc +x_0=abc",
            "+proj=merc +y_0=nan",
            "+proj=merc +k=abc",
            "+proj=merc +k_0=1.5",
            "+proj=merc +x_0=100",
            "+proj=merc +y_0=100",
            "+proj=lcc +lat_1=33 +lat_2=45",
            "+init=esri:102100",
            "+init=epsg:notanumber",
        ];
        for s in invalid_user_strs {
            assert!(
                matches!(
                    CrsModel::from_user_str(s),
                    Err(ProjError::InvalidCrsString { .. })
                ),
                "expected InvalidCrsString for {s:?}"
            );
        }

        // CrsModel::from_wkt rejections
        assert!(matches!(
            CrsModel::from_wkt(""),
            Err(ProjError::InvalidCrsString { .. })
        ));
        assert!(matches!(
            CrsModel::from_wkt(r#"PROJCS["No Authority",UNIT["metre",1]]"#),
            Err(ProjError::InvalidCrsString { .. })
        ));
        assert!(CrsModel::from_wkt(r#"PROJCS["Unknown",AUTHORITY["EPSG","65534"]]"#).is_err());
    }

    #[test]
    fn wkt_single_pass_rejects_malformed_syntax_and_trailing_garbage_issue_1700() {
        // Missing outer closing bracket must be rejected even though ID["EPSG",4326] is present.
        let missing_outer = r#"PROJCRS["broken",ID["EPSG",4326]"#;
        assert!(matches!(
            CrsModel::from_wkt(missing_outer),
            Err(ProjError::InvalidCrsString { .. })
        ));
        assert_eq!(extract_epsg_from_wkt(missing_outer), None);
        assert!(
            crate::wkt::validate_wkt_against_epsg(missing_outer, 4326, &CrsModel::Geographic)
                .is_err()
        );

        // Valid prefix followed by trailing unparsed garbage must be rejected.
        let trailing_garbage = r#"PROJCRS["WGS 84 / Pseudo-Mercator",ID["EPSG",3857]] garbage"#;
        assert!(matches!(
            CrsModel::from_wkt(trailing_garbage),
            Err(ProjError::InvalidCrsString { .. })
        ));
        assert_eq!(extract_epsg_from_wkt(trailing_garbage), None);
        assert!(
            crate::wkt::validate_wkt_against_epsg(trailing_garbage, 3857, &CrsModel::Epsg3857)
                .is_err()
        );

        // Extra closing bracket is trailing garbage.
        let extra_bracket = r#"PROJCRS["WGS 84 / Pseudo-Mercator",ID["EPSG",3857]]]"#;
        assert!(CrsModel::from_wkt(extra_bracket).is_err());
        assert_eq!(extract_epsg_from_wkt(extra_bracket), None);

        // Mismatched delimiter is malformed syntax.
        let mismatched = r#"PROJCRS["WGS 84 / Pseudo-Mercator",ID["EPSG",3857])"#;
        assert!(CrsModel::from_wkt(mismatched).is_err());
        assert_eq!(extract_epsg_from_wkt(mismatched), None);

        // Trailing comma without a following argument is malformed syntax.
        let trailing_comma = r#"PROJCRS["x",ID["EPSG",3857],]"#;
        assert!(matches!(
            CrsModel::from_wkt(trailing_comma),
            Err(ProjError::InvalidCrsString { .. })
        ));
        assert_eq!(extract_epsg_from_wkt(trailing_comma), None);
        assert!(
            crate::wkt::validate_wkt_against_epsg(trailing_comma, 3857, &CrsModel::Epsg3857)
                .is_err()
        );

        // Unrecognized root keyword must be rejected before resolving its authority.
        let bad_root = r#"BANANA["x",ID["EPSG",4326]]"#;
        assert!(matches!(
            CrsModel::from_wkt(bad_root),
            Err(ProjError::InvalidCrsString { .. })
        ));
        assert_eq!(extract_epsg_from_wkt(bad_root), None);
        assert!(
            crate::wkt::validate_wkt_against_epsg(bad_root, 4326, &CrsModel::Geographic).is_err()
        );
    }

    #[test]
    fn proj4_init_overrides_and_unknown_params_issue_1700() {
        // Harmless metadata flags and agreeing explicit modifiers on +init=epsg:... succeed.
        assert_eq!(
            CrsModel::from_user_str("+init=epsg:3857 +wktext +no_defs").unwrap(),
            (CrsModel::Epsg3857, 3857)
        );
        assert_eq!(
            CrsModel::from_user_str("+init=epsg:3857 +no_defs +type=crs").unwrap(),
            (CrsModel::Epsg3857, 3857)
        );
        assert_eq!(
            CrsModel::from_user_str("+init=epsg:3857 +units=m").unwrap(),
            (CrsModel::Epsg3857, 3857)
        );
        assert_eq!(
            CrsModel::from_user_str("EPSG:3857").unwrap(),
            (CrsModel::Epsg3857, 3857)
        );

        // Conflicting modifiers / semantic overrides on +init=epsg:... and unknown params fail.
        let refused = [
            "+init=epsg:3857 +units=ft",
            "+init=epsg:3857 +units=us-ft",
            "+init=epsg:4326 +units=m",
            "+init=epsg:3857 +lon_0=10",
            "+init=epsg:3857 +x_0=500000",
            "+init=epsg:3857 +proj=utm +zone=10",
            "+init=epsg:3857 +south",
            "+init=epsg:3857 +init=epsg:4326",
            "+init=epsg:3857 +foo=bar",
            "+init=epsg:3857 +unknown_flag",
            "+proj=utm +zone=10 +foo=bar",
            "+proj=utm +zone=10 +to_meter=0.3048",
            "+proj=utm +zone=10 +over",
            "+proj=utm +zone=10 +x_0=100",
            "+proj=longlat +lon_0=10",
            "+proj=longlat +units=ft",
            "+proj=merc +zone=10",
        ];
        for s in refused {
            assert!(
                matches!(
                    CrsModel::from_user_str(s),
                    Err(ProjError::InvalidCrsString { .. })
                ),
                "expected PROJ string to be rejected, but got Ok: {s}"
            );
        }
    }

    #[test]
    fn mollweide_user_str_proj4_and_wkt_parsing() {
        let expected = CrsModel::world_mollweide();

        // Authority code & URI forms
        for s in [
            "ESRI:54009",
            "esri:54009",
            "urn:ogc:def:crs:ESRI::54009",
            "http://www.opengis.net/def/crs/ESRI/0/54009",
        ] {
            let (model, code) = CrsModel::from_user_str(s).unwrap();
            assert_eq!(model, expected, "input={s}");
            assert_eq!(code, 54009, "input={s}");
        }

        // PROJ4 strings
        let (m, code) = CrsModel::from_user_str(
            "+proj=moll +lon_0=0 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs +type=crs",
        )
        .unwrap();
        assert_eq!(m, expected);
        assert_eq!(code, 54009);

        let (m_shifted, code_shifted) = CrsModel::from_user_str(
            "+proj=moll +lon_0=15 +x_0=304.8 +y_0=0 +datum=WGS84 +units=ft +no_defs",
        )
        .unwrap();
        assert_eq!(code_shifted, 0);
        let (ox, oy) = m_shifted.from_lonlat_deg(15.0, 0.0);
        assert!((ox - 1000.0).abs() < 1e-9 && oy.abs() < 1e-9);

        let (m_sphere, code_sphere) =
            CrsModel::from_user_str("+proj=moll +R=6371000 +units=m +no_defs").unwrap();
        assert_eq!(code_sphere, 0);
        assert!(matches!(m_sphere, CrsModel::Mollweide(p) if (p.a - 6_371_000.0).abs() < 1e-9));

        // Invalid +proj=moll overrides rejected
        for bad in [
            "+proj=moll +zone=10",
            "+proj=moll +datum=NAD27",
            "+proj=moll +k=0.9996",
            "+proj=moll +R=100",
        ] {
            assert!(CrsModel::from_user_str(bad).is_err(), "should reject {bad}");
        }

        // WKT1_GDAL with AUTHORITY["ESRI","54009"]
        let wkt1_gdal = r#"PROJCS["World_Mollweide",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]],AUTHORITY["EPSG","6326"]],PRIMEM["Greenwich",0],UNIT["Degree",0.0174532925199433]],PROJECTION["Mollweide"],PARAMETER["central_meridian",0],PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1,AUTHORITY["EPSG","9001"]],AXIS["Easting",EAST],AXIS["Northing",NORTH],AUTHORITY["ESRI","54009"]]"#;
        assert_eq!(CrsModel::from_wkt(wkt1_gdal).unwrap(), (expected.clone(), 54009));

        // WKT1_ESRI without top-level authority (as embedded in GDAL ESRI PE String)
        let wkt1_esri = r#"PROJCS["World_Mollweide",GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137.0,298.257223563]],PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]],PROJECTION["Mollweide"],PARAMETER["False_Easting",0.0],PARAMETER["False_Northing",0.0],PARAMETER["Central_Meridian",0.0],UNIT["Meter",1.0]]"#;
        assert_eq!(CrsModel::from_wkt(wkt1_esri).unwrap(), (expected.clone(), 54009));

        // WKT2 with METHOD["Mollweide"] and ID["ESRI",54009]
        let wkt2 = r#"PROJCRS["World_Mollweide",BASEGEOGCRS["WGS 84",DATUM["World Geodetic System 1984",ELLIPSOID["WGS 84",6378137,298.257223563,LENGTHUNIT["metre",1]]],PRIMEM["Greenwich",0,ANGLEUNIT["Degree",0.0174532925199433]]],CONVERSION["World_Mollweide",METHOD["Mollweide"],PARAMETER["Longitude of natural origin",0,ANGLEUNIT["Degree",0.0174532925199433],ID["EPSG",8802]],PARAMETER["False easting",0,LENGTHUNIT["metre",1],ID["EPSG",8806]],PARAMETER["False northing",0,LENGTHUNIT["metre",1],ID["EPSG",8807]]],CS[Cartesian,2],AXIS["(E)",east,ORDER[1],LENGTHUNIT["metre",1]],AXIS["(N)",north,ORDER[2],LENGTHUNIT["metre",1]],ID["ESRI",54009]]"#;
        assert_eq!(CrsModel::from_wkt(wkt2).unwrap(), (expected, 54009));

        // Custom Mollweide WKT without authority (non-zero central meridian & feet)
        let wkt_custom = r#"PROJCS["Custom_Mollweide",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["Degree",0.0174532925199433]],PROJECTION["Mollweide"],PARAMETER["Central_Meridian",15.0],PARAMETER["False_Easting",1000.0],PARAMETER["False_Northing",0.0],UNIT["Foot",0.3048]]"#;
        let (custom_m, custom_code) = CrsModel::from_wkt(wkt_custom).unwrap();
        assert_eq!(custom_code, 0);
        let (cx, cy) = custom_m.from_lonlat_deg(15.0, 0.0);
        assert!((cx - 1000.0).abs() < 1e-6 && cy.abs() < 1e-6);

        // Contradicting WKT for ESRI:54009 (wrong central meridian) must be rejected
        let wkt_bad = r#"PROJCS["World_Mollweide",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["Degree",0.0174532925199433]],PROJECTION["Mollweide"],PARAMETER["central_meridian",30],PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1],AUTHORITY["ESRI","54009"]]"#;
        assert!(CrsModel::from_wkt(wkt_bad).is_err());

        // AUTHORITY["EPSG","54009"] must NOT be accepted (54009 is an ESRI code, not EPSG)
        let wkt_epsg_54009 = r#"PROJCS["World_Mollweide",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["Degree",0.0174532925199433]],PROJECTION["Mollweide"],PARAMETER["central_meridian",0],UNIT["metre",1],AUTHORITY["EPSG","54009"]]"#;
        assert!(CrsModel::from_wkt(wkt_epsg_54009).is_err());

        // Unrecognized datum (e.g. D_GGRS_1987 even on GRS80) must be rejected
        let wkt_ggrs87 = r#"PROJCS["GGRS87_Mollweide",GEOGCS["GCS_GGRS_1987",DATUM["D_GGRS_1987",SPHEROID["GRS_1980",6378137.0,298.257222101]],PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]],PROJECTION["Mollweide"],PARAMETER["Central_Meridian",0.0],UNIT["Meter",1.0]]"#;
        assert!(CrsModel::from_wkt(wkt_ggrs87).is_err());

        // 7-parameter TOWGS84 with rotation/scale-only non-zero shift must be rejected
        let wkt_rot_towgs84 = r#"PROJCS["World_Mollweide",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563],TOWGS84[0,0,0,1.5,0,0,0]],PRIMEM["Greenwich",0],UNIT["Degree",0.0174532925199433]],PROJECTION["Mollweide"],PARAMETER["Central_Meridian",0],UNIT["metre",1]]"#;
        assert!(CrsModel::from_wkt(wkt_rot_towgs84).is_err());
    }

    #[test]
    fn parses_geostationary_proj4_and_wkt1_wkt2_and_sweep_discrimination() {
        // 1. GOES-16 (+proj=geos, sweep=x)
        let (goes_m, goes_code) = CrsModel::from_user_str(
            "+proj=geos +h=35786023 +lon_0=-75 +sweep=x +datum=WGS84 +units=m +no_defs",
        )
        .unwrap();
        assert_eq!(goes_code, 0);
        assert_eq!(goes_m.epsg(), None);
        assert!(matches!(
            goes_m,
            CrsModel::Geostationary(g)
                if g.sweep == SweepAxis::X
                    && (g.h - 35_786_023.0).abs() < 1e-6
                    && (g.lon0.to_degrees() + 75.0).abs() < 1e-9
                    && (g.unit - 1.0).abs() < 1e-12
        ));

        // GOES-16 with explicit GRS80 (+a/+b) matches exact PROJ reference off-axis point
        let (goes_grs80, _) = CrsModel::from_user_str(
            "+proj=geos +h=35786023 +lon_0=-75 +sweep=x +a=6378137 +b=6356752.31414 +units=m +no_defs",
        )
        .unwrap();
        let (gx, gy) = goes_grs80.from_lonlat_deg(-100.0, 40.0);
        assert!(
            (gx - (-1_947_935.148_979_773_3)).abs() < 1e-3
                && (gy - 3_852_931.246_131_861).abs() < 1e-3,
            "GOES-16 off-axis mismatch: ({gx}, {gy})"
        );
        let (gx2, gy2) = goes_grs80.from_lonlat_deg(-55.0, 30.0);
        assert!(
            (gx2 - 1_821_988.025_964_811_2).abs() < 1e-3
                && (gy2 - 3_061_409.562_816_923_5).abs() < 1e-3,
            "GOES-16 off-axis #2 mismatch: ({gx2}, {gy2})"
        );

        // 2. Meteosat (+proj=geos, sweep=y explicit and default)
        let (met_y, met_code) = CrsModel::from_user_str(
            "+proj=geos +h=35785831 +lon_0=0 +sweep=y +datum=WGS84 +units=m +no_defs",
        )
        .unwrap();
        assert_eq!(met_code, 0);
        let (met_default, _) = CrsModel::from_user_str(
            "+proj=geos +h=35785831 +lon_0=0 +datum=WGS84 +units=m +no_defs",
        )
        .unwrap();
        assert_eq!(met_y, met_default);
        assert!(matches!(
            met_y,
            CrsModel::Geostationary(g)
                if g.sweep == SweepAxis::Y && (g.h - 35_785_831.0).abs() < 1e-6
        ));

        // Himawari-8 (sweep=y, WGS84) off-axis PROJ reference point
        let (hima, _) = CrsModel::from_user_str(
            "+proj=geos +h=35785863 +lon_0=140.7 +sweep=y +datum=WGS84 +units=m +no_defs",
        )
        .unwrap();
        let (hx, hy) = hima.from_lonlat_deg(110.0, 20.0);
        assert!(
            (hx - (-2_953_282.054_206_965_5)).abs() < 1e-3
                && (hy - 2_086_583.615_838_211).abs() < 1e-3,
            "Himawari-8 off-axis mismatch: ({hx}, {hy})"
        );

        // Off-axis sweep=x vs sweep=y discrimination (> 10 km apart at off-axis points!)
        let (goes_wrong_sweep, _) = CrsModel::from_user_str(
            "+proj=geos +h=35786023 +lon_0=-75 +sweep=y +a=6378137 +b=6356752.31414 +units=m",
        )
        .unwrap();
        let (wx, wy) = goes_wrong_sweep.from_lonlat_deg(-100.0, 40.0);
        assert!(
            (gx - wx).hypot(gy - wy) > 10_000.0,
            "sweep=x vs sweep=y must produce clearly distinct off-axis coordinates"
        );
        let (met_x, _) = CrsModel::from_user_str(
            "+proj=geos +h=35785831 +lon_0=0 +sweep=x +datum=WGS84 +units=m",
        )
        .unwrap();
        let (myx, myy) = met_y.from_lonlat_deg(15.0, 30.0);
        let (mxx, mxy) = met_x.from_lonlat_deg(15.0, 30.0);
        assert!(
            (myx - mxx).hypot(myy - mxy) > 2_000.0,
            "Meteosat off-axis (15°, 30°) must distinguish sweep=y vs sweep=x"
        );

        // +to_meter, +units=km, +x_0/+y_0, +rf, and +R sphere
        let (geos_km, _) = CrsModel::from_user_str(
            "+proj=geos +h=35786023 +lon_0=-75 +sweep=x +x_0=10000 +y_0=-5000 +to_meter=1000 +datum=WGS84",
        )
        .unwrap();
        let (ox, oy) = geos_km.from_lonlat_deg(-75.0, 0.0);
        assert!((ox - 10.0).abs() < 1e-9 && (oy + 5.0).abs() < 1e-9);
        assert!(CrsModel::from_user_str(
            "+proj=geos +h=35786023 +lon_0=-75 +a=6378137 +rf=298.257222101 +units=km"
        )
        .is_ok());
        assert!(CrsModel::from_user_str("+proj=geos +h=35786023 +R=6371000 +units=m").is_ok());

        // Error cases for +proj=geos
        for bad in [
            "+proj=geos +lon_0=-75 +sweep=x +datum=WGS84",
            "+proj=geos +h=0 +lon_0=-75 +sweep=x +datum=WGS84",
            "+proj=geos +h=-35786023 +lon_0=-75 +sweep=x +datum=WGS84",
            "+proj=geos +h=35786023 +lon_0=-75 +sweep=z +datum=WGS84",
            "+proj=geos +h=35786023 +sweep=x +sweep=y +datum=WGS84",
            "+proj=geos +h=35786023 +h=35785831 +datum=WGS84",
            "+proj=geos +h=35786023 +units=m +to_meter=1000 +datum=WGS84",
            "+proj=geos +h=35786023 +datum=NAD27",
            "+proj=geos +h=35786023 +zone=10",
            "+proj=geos +h=35786023 +k=0.9996",
            "+proj=geos +h=35786023 +a=6378137",
            "+proj=geos +h=35786023 +a=6378206.4 +rf=294.9786982",
            "+proj=moll +h=35786023",
            "+proj=utm +zone=10 +sweep=x",
        ] {
            assert!(CrsModel::from_user_str(bad).is_err(), "should reject {bad}");
        }

        // 3. WKT1 with EXTENSION["PROJ4", "...+sweep=x..."] (GDAL GOES-16)
        let wkt1_goes = r#"PROJCS["unnamed",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]],AUTHORITY["EPSG","6326"]],PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],AUTHORITY["EPSG","4326"]],PROJECTION["Geostationary_Satellite"],PARAMETER["central_meridian",-75],PARAMETER["satellite_height",35786023],PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1,AUTHORITY["EPSG","9001"]],AXIS["Easting",EAST],AXIS["Northing",NORTH],EXTENSION["PROJ4","+proj=geos +h=35786023 +lon_0=-75 +sweep=x +datum=WGS84 +units=m +no_defs"]]"#;
        let (wkt1_goes_m, wkt1_goes_code) = CrsModel::from_wkt(wkt1_goes).unwrap();
        assert_eq!(wkt1_goes_code, 0);
        assert!(matches!(
            wkt1_goes_m,
            CrsModel::Geostationary(g)
                if g.sweep == SweepAxis::X
                    && (g.h - 35_786_023.0).abs() < 1e-6
                    && (g.lon0.to_degrees() + 75.0).abs() < 1e-12
                    && (g.unit - 1.0).abs() < 1e-12
        ));
        let (w1x, w1y) = wkt1_goes_m.from_lonlat_deg(-100.0, 40.0);
        let (p4x, p4y) = goes_m.from_lonlat_deg(-100.0, 40.0);
        assert!((w1x - p4x).hypot(w1y - p4y) < 1e-6);

        // WKT1 without EXTENSION defaults to SweepAxis::Y (Meteosat)
        let wkt1_met = r#"PROJCS["unnamed",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Geostationary_Satellite"],PARAMETER["central_meridian",0],PARAMETER["satellite_height",35785831],PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1]]"#;
        let (wkt1_met_m, _) = CrsModel::from_wkt(wkt1_met).unwrap();
        assert_eq!(wkt1_met_m, met_y);

        // 4. WKT2 METHOD["Geostationary Satellite (Sweep X)"] & (Sweep Y)
        let wkt2_goes = r#"PROJCRS["GOES-16",BASEGEOGCRS["WGS 84",DATUM["World Geodetic System 1984",ELLIPSOID["WGS 84",6378137,298.257223563,LENGTHUNIT["metre",1]]],PRIMEM["Greenwich",0,ANGLEUNIT["degree",0.0174532925199433]],ID["EPSG",4326]],CONVERSION["GOES-16",METHOD["Geostationary Satellite (Sweep X)"],PARAMETER["Longitude of natural origin",-75,ANGLEUNIT["degree",0.0174532925199433]],PARAMETER["Satellite Height",35786023,LENGTHUNIT["metre",1]],PARAMETER["False easting",0,LENGTHUNIT["metre",1]],PARAMETER["False northing",0,LENGTHUNIT["metre",1]]],CS[Cartesian,2],AXIS["(E)",east,ORDER[1],LENGTHUNIT["metre",1]],AXIS["(N)",north,ORDER[2],LENGTHUNIT["metre",1]]]"#;
        let (wkt2_goes_m, wkt2_goes_code) = CrsModel::from_wkt(wkt2_goes).unwrap();
        assert_eq!(wkt2_goes_code, 0);
        assert!(matches!(
            wkt2_goes_m,
            CrsModel::Geostationary(g)
                if g.sweep == SweepAxis::X
                    && (g.h - 35_786_023.0).abs() < 1e-6
                    && (g.lon0.to_degrees() + 75.0).abs() < 1e-12
                    && (g.unit - 1.0).abs() < 1e-12
        ));
        let (w2x, w2y) = wkt2_goes_m.from_lonlat_deg(-100.0, 40.0);
        assert!((w2x - p4x).hypot(w2y - p4y) < 1e-6);

        let wkt2_met = r#"PROJCRS["Meteosat",BASEGEOGCRS["WGS 84",DATUM["World Geodetic System 1984",ELLIPSOID["WGS 84",6378137,298.257223563,LENGTHUNIT["metre",1]]],PRIMEM["Greenwich",0,ANGLEUNIT["degree",0.0174532925199433]],ID["EPSG",4326]],CONVERSION["Meteosat",METHOD["Geostationary_Satellite (Sweep Y)"],PARAMETER["Longitude of natural origin",0,ANGLEUNIT["degree",0.0174532925199433]],PARAMETER["Satellite Height",35785831,LENGTHUNIT["metre",1]],PARAMETER["False easting",0,LENGTHUNIT["metre",1]],PARAMETER["False northing",0,LENGTHUNIT["metre",1]]],CS[Cartesian,2],AXIS["(E)",east,ORDER[1],LENGTHUNIT["metre",1]],AXIS["(N)",north,ORDER[2],LENGTHUNIT["metre",1]]]"#;
        let (wkt2_met_m, _) = CrsModel::from_wkt(wkt2_met).unwrap();
        assert_eq!(wkt2_met_m, met_y);

        // 5. WKT contradiction & strict datum/TOWGS84 rejection
        // Method (Sweep X) contradicts EXTENSION["PROJ4", "...+sweep=y..."]
        let wkt_sweep_conflict = r#"PROJCRS["Conflict",BASEGEOGCRS["WGS 84",DATUM["World Geodetic System 1984",ELLIPSOID["WGS 84",6378137,298.257223563,LENGTHUNIT["metre",1]]]],CONVERSION["Conflict",METHOD["Geostationary_Satellite (Sweep X)"],PARAMETER["Longitude of natural origin",-75],PARAMETER["Satellite Height",35786023]],CS[Cartesian,2],AXIS["(E)",east,LENGTHUNIT["metre",1]],EXTENSION["PROJ4","+proj=geos +h=35786023 +lon_0=-75 +sweep=y"]]"#;
        assert!(CrsModel::from_wkt(wkt_sweep_conflict).is_err());

        // Missing satellite_height
        let wkt_no_h = r#"PROJCS["unnamed",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Geostationary_Satellite"],PARAMETER["central_meridian",-75],UNIT["metre",1]]"#;
        assert!(CrsModel::from_wkt(wkt_no_h).is_err());

        // Conflicting satellite_height vs EXTENSION["PROJ4"] +h
        let wkt_h_conflict = r#"PROJCS["unnamed",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Geostationary_Satellite"],PARAMETER["central_meridian",-75],PARAMETER["satellite_height",35786023],UNIT["metre",1],EXTENSION["PROJ4","+proj=geos +h=35785831 +sweep=x"]]"#;
        assert!(CrsModel::from_wkt(wkt_h_conflict).is_err());

        // Unrecognized datum (D_GGRS_1987) and 7-param TOWGS84 rotation/scale must be rejected
        let wkt_bad_datum = r#"PROJCS["GGRS87_Geos",GEOGCS["GCS_GGRS_1987",DATUM["D_GGRS_1987",SPHEROID["GRS_1980",6378137.0,298.257222101]],PRIMEM["Greenwich",0],UNIT["Degree",0.0174532925199433]],PROJECTION["Geostationary_Satellite"],PARAMETER["satellite_height",35786023],UNIT["metre",1]]"#;
        assert!(CrsModel::from_wkt(wkt_bad_datum).is_err());

        let wkt_rot_towgs84 = r#"PROJCS["Geos_Rot",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563],TOWGS84[0,0,0,0,0,0,1.5]],PRIMEM["Greenwich",0],UNIT["Degree",0.0174532925199433]],PROJECTION["Geostationary_Satellite"],PARAMETER["satellite_height",35786023],UNIT["metre",1]]"#;
        assert!(CrsModel::from_wkt(wkt_rot_towgs84).is_err());

        // 6. Real GDAL 3.12 / rasterio 1.5 WKT formats
        // GOES-16 GRS80 serialized with "Unknown based on GRS 1980 ellipsoid"
        let wkt_gdal_goes_grs80 = r#"PROJCS["unnamed",GEOGCS["unknown",DATUM["Unknown based on GRS 1980 ellipsoid",SPHEROID["GRS 1980",6378137,298.257222101,AUTHORITY["EPSG","7019"]]],PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]]],PROJECTION["Geostationary_Satellite"],PARAMETER["central_meridian",-75],PARAMETER["satellite_height",35786023],PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1,AUTHORITY["EPSG","9001"]],EXTENSION["PROJ4","+proj=geos +h=35786023 +lon_0=-75 +sweep=x +a=6378137 +b=6356752.31414 +units=m +no_defs"]]"#;
        let (gdal_goes_m, _) = CrsModel::from_wkt(wkt_gdal_goes_grs80).unwrap();
        let (ggx, ggy) = gdal_goes_m.from_lonlat_deg(-100.0, 40.0);
        assert!(
            (ggx - (-1_947_935.148_979_773_3)).abs() < 1e-2
                && (ggy - 3_852_931.246_131_861).abs() < 1e-2,
            "GDAL GRS80 GOES-16 mismatch: ({ggx}, {ggy})"
        );

        // Meteosat ESRI WKT: PARAMETER["Height", ...], Longitude_Of_Center, Option=0, NO PROJ4 extension
        let wkt_gdal_met_esri = r#"PROJCS["unnamed",GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137.0,298.257223563]],PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]],PROJECTION["Geostationary_Satellite"],PARAMETER["False_Easting",0.0],PARAMETER["False_Northing",0.0],PARAMETER["Longitude_Of_Center",0.0],PARAMETER["Height",35785831.0],PARAMETER["Option",0.0],UNIT["Meter",1.0]]"#;
        let (gdal_met_m, _) = CrsModel::from_wkt(wkt_gdal_met_esri).unwrap();
        assert_eq!(gdal_met_m, met_y);

        // ESRI Option=1 selects SweepAxis::X; invalid Option=2 or conflicting Option vs PROJ4 rejected
        let wkt_opt1 = r#"PROJCS["unnamed",GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137.0,298.257223563]],PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]],PROJECTION["Geostationary_Satellite"],PARAMETER["Longitude_Of_Center",-75.0],PARAMETER["Height",35786023.0],PARAMETER["Option",1.0],UNIT["Meter",1.0]]"#;
        assert!(matches!(
            CrsModel::from_wkt(wkt_opt1).unwrap().0,
            CrsModel::Geostationary(g) if g.sweep == SweepAxis::X
        ));
        let wkt_opt2 = wkt_opt1.replace(r#"PARAMETER["Option",1.0]"#, r#"PARAMETER["Option",2.0]"#);
        assert!(CrsModel::from_wkt(&wkt_opt2).is_err());

        // WKT1 in kilometres: satellite_height is in outer PROJCS UNIT (35786.023 km -> 35786023 m)
        let wkt_km = r#"PROJCS["GOES_KM",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Geostationary_Satellite"],PARAMETER["central_meridian",-75],PARAMETER["satellite_height",35786.023],PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["kilometre",1000],EXTENSION["PROJ4","+proj=geos +h=35786023 +lon_0=-75 +sweep=x +datum=WGS84 +units=km +no_defs"]]"#;
        let (km_m, _) = CrsModel::from_wkt(wkt_km).unwrap();
        assert!(matches!(
            km_m,
            CrsModel::Geostationary(g)
                if g.sweep == SweepAxis::X
                    && (g.h - 35_786_023.0).abs() < 1e-3
                    && (g.unit - 1000.0).abs() < 1e-9
        ));

        // EXTENSION["PROJ4", ...] contradictions (+proj, +lon_0, +x_0) must be rejected
        for bad_ext in [
            "+proj=moll +lon_0=-75",
            "+proj=geos +h=35786023 +lon_0=-137 +sweep=x",
            "+proj=geos +h=35786023 +lon_0=-75 +x_0=5000 +sweep=x",
        ] {
            let wkt_bad_ext = format!(
                r#"PROJCS["unnamed",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Geostationary_Satellite"],PARAMETER["central_meridian",-75],PARAMETER["satellite_height",35786023],PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1],EXTENSION["PROJ4","{bad_ext}"]]"#
            );
            assert!(
                CrsModel::from_wkt(&wkt_bad_ext).is_err(),
                "should reject conflicting EXTENSION: {bad_ext}"
            );
        }
    }

    #[test]
    fn epsg_4979_consistent_across_from_epsg_wkt2_and_proj_init() {
        assert_eq!(CrsModel::from_epsg(4979).unwrap(), CrsModel::Geographic);

        assert_eq!(
            CrsModel::from_user_str("EPSG:4979").unwrap(),
            (CrsModel::Geographic, 4979)
        );
        assert_eq!(
            CrsModel::from_user_str("+init=epsg:4979").unwrap(),
            (CrsModel::Geographic, 4979)
        );

        let wkt2_4979 = concat!(
            r#"GEOGCRS["WGS 84","#,
            r#"DATUM["World Geodetic System 1984","#,
            r#"ELLIPSOID["WGS 84",6378137,298.257223563,LENGTHUNIT["metre",1]]],"#,
            r#"PRIMEM["Greenwich",0,ANGLEUNIT["degree",0.0174532925199433]],"#,
            r#"CS[ellipsoidal,3],"#,
            r#"AXIS["geodetic latitude (Lat)",north,ORDER[1],ANGLEUNIT["degree",0.0174532925199433]],"#,
            r#"AXIS["geodetic longitude (Lon)",east,ORDER[2],ANGLEUNIT["degree",0.0174532925199433]],"#,
            r#"AXIS["ellipsoidal height (h)",up,ORDER[3],LENGTHUNIT["metre",1]],"#,
            r#"ID["EPSG",4979]]"#,
        );
        assert_eq!(
            CrsModel::from_wkt(wkt2_4979).unwrap(),
            (CrsModel::Geographic, 4979)
        );
        assert_eq!(
            CrsModel::from_crs(&crate::Crs::Wkt(wkt2_4979.to_string())).unwrap(),
            CrsModel::Geographic
        );
        assert_eq!(
            CrsModel::from_crs(&crate::Crs::Proj4("+init=epsg:4979".to_string())).unwrap(),
            CrsModel::Geographic
        );
        assert_eq!(
            CrsModel::from_crs(&crate::Crs::Epsg(4979)).unwrap(),
            CrsModel::Geographic
        );
    }

    #[test]
    fn proj4_rejects_conflicting_repeated_params_and_accepts_identical_issue_1964() {
        // Conflicting repeats must be rejected with InvalidCrsString (all 6 examples from #1964
        // plus +proj, +y_0, +lat_ts, +k/+k_0, +a, +b, +rf, and +to_meter).
        let conflicting = [
            "+proj=geos +h=35785831 +lon_0=0 +lon_0=75 +datum=WGS84 +units=m +no_defs",
            "+proj=moll +lon_0=0 +lon_0=75 +datum=WGS84 +units=m +no_defs",
            "+proj=moll +x_0=0 +x_0=500000 +datum=WGS84 +units=m +no_defs",
            "+proj=moll +units=m +units=km +datum=WGS84 +no_defs",
            "+proj=moll +R=6371007 +R=6378137",
            "+proj=utm +zone=10 +zone=11 +datum=WGS84 +units=m +no_defs",
            "+proj=utm +proj=merc +zone=10",
            "+proj=moll +y_0=0 +y_0=500000 +datum=WGS84",
            "+proj=merc +lat_ts=0 +lat_ts=30 +a=6378137 +b=6378137 +nadgrids=@null",
            "+proj=merc +k=1 +k=0.9996 +a=6378137 +b=6378137 +nadgrids=@null",
            "+proj=merc +k=0.9996 +k_0=1.0 +a=6378137 +b=6378137 +nadgrids=@null",
            "+proj=merc +k_0=1 +k_0=0.9996 +a=6378137 +b=6378137 +nadgrids=@null",
            "+proj=geos +h=35786023 +a=6378137 +a=6378206.4 +b=6356752.31414",
            "+proj=geos +h=35786023 +a=6378137 +b=6356752.31414 +b=6356752.314245",
            "+proj=geos +h=35786023 +a=6378137 +rf=298.257223563 +rf=298.257222101",
            "+proj=geos +h=35786023 +to_meter=1 +to_meter=1000 +datum=WGS84",
        ];
        for s in conflicting {
            let err = CrsModel::from_user_str(s).expect_err(&format!(
                "expected conflicting repeated PROJ param to be rejected: {s}"
            ));
            assert!(
                matches!(err, ProjError::InvalidCrsString { ref reason, .. } if reason.contains("conflicting")),
                "expected InvalidCrsString mentioning conflict for {s:?}, got {err:?}"
            );
        }

        // Identical repeats (including equivalent unit aliases like m/metre/meter) stay accepted.
        let identical = [
            "+proj=geos +proj=geos +h=35785831 +h=35785831.0 +lon_0=0 +lon_0=0.0 +x_0=0 +x_0=0 +y_0=0 +y_0=0 +sweep=y +sweep=y +to_meter=1 +to_meter=1.0 +datum=WGS84 +datum=WGS84 +units=m +units=metre +no_defs",
            "+proj=geos +h=35786023 +a=6378137 +a=6378137.0 +b=6356752.31414 +b=6356752.31414 +units=m +units=meter",
            "+proj=geos +h=35786023 +a=6378137 +rf=298.257222101 +rf=298.257222101 +units=km +units=kilometre",
            "+proj=moll +lon_0=15 +lon_0=15 +x_0=100 +x_0=100 +y_0=-50 +y_0=-50 +R=6371007 +R=6371007 +units=m +units=m",
            "+proj=utm +proj=utm +zone=10 +zone=10 +datum=WGS84 +units=m +units=m +no_defs",
            "+proj=merc +a=6378137 +b=6378137 +lat_ts=0 +lat_ts=0 +lon_0=0 +lon_0=-0 +k=1 +k_0=1.0 +units=m +nadgrids=@null +nadgrids=@null",
        ];
        for s in identical {
            assert!(
                CrsModel::from_user_str(s).is_ok(),
                "expected identical repeated PROJ param to be accepted: {s}"
            );
        }
        assert_eq!(
            CrsModel::from_user_str("+proj=utm +zone=10 +zone=10 +datum=WGS84")
                .unwrap()
                .1,
            32610
        );
        assert_eq!(
            CrsModel::from_user_str(
                "+proj=merc +a=6378137 +b=6378137 +k=1 +k_0=1.0 +nadgrids=@null"
            )
            .unwrap(),
            (CrsModel::Epsg3857, 3857)
        );
    }
}
