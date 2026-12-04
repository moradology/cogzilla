//! WKT1 / WKT2 parameter extraction and consistency validation against EPSG definitions (#1267).
//!
//! When a WKT or PROJJSON CRS definition carries both an EPSG authority code and explicit CRS
//! parameters (datum/ellipsoid, prime meridian, projection method, projection parameters, linear
//! units), this module validates that the declared parameters agree with the EPSG code's known
//! definition in `cogzilla-proj` rather than silently trusting the code alone.

use crate::crs::CrsModel;
use crate::ellipsoid::{Ellipsoid, Geostationary, HelmertTransform, Mollweide, SweepAxis};
use crate::epsg_def::{Method, unit_metres};

/// Explicit CRS parameters extracted from a WKT1, WKT2, or PROJJSON definition
/// for consistency validation against an EPSG authority code.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct DeclaredCrsParams {
    /// `Some(true)` for geographic CRS (`GEOGCS`/`GEOGCRS`/`GeographicCRS`),
    /// `Some(false)` for projected CRS (`PROJCS`/`PROJCRS`/`ProjectedCRS`).
    pub is_geographic: Option<bool>,
    /// Datum or ensemble name (e.g. `"North_American_Datum_1927"`, `"WGS_1984"`).
    pub datum_name: Option<String>,
    /// Datum or ensemble EPSG authority code (e.g. `6267`, `6326`).
    pub datum_epsg: Option<u16>,
    /// Base geographic CRS EPSG authority code (e.g. `4267`, `4326`).
    pub base_geog_epsg: Option<u16>,
    /// Ellipsoid/spheroid `(semi_major_axis_m, inverse_flattening)` (`rf == 0.0` for a sphere).
    pub ellipsoid: Option<(f64, f64)>,
    /// Ellipsoid/spheroid name (e.g. `"Clarke 1866"`, `"WGS 84"`).
    pub ellipsoid_name: Option<String>,
    /// WKT1 `TOWGS84` translation components `(dx, dy, dz)` in metres.
    pub towgs84_xyz: Option<(f64, f64, f64)>,
    /// WKT1 `TOWGS84` rotation and scale components `(rx, ry, rz, ds)` (arc-seconds & ppm) when non-zero.
    pub towgs84_rot_scale: Option<(f64, f64, f64, f64)>,
    /// Prime meridian longitude in degrees (e.g. `0.0` for Greenwich).
    pub prime_meridian_deg: Option<f64>,
    /// Projection method name (WKT1 `PROJECTION[...]` or WKT2 `CONVERSION[..., METHOD[...]]`).
    pub projection_method: Option<String>,
    /// Central meridian / longitude of origin in degrees.
    pub lon0_deg: Option<f64>,
    /// Latitude of origin / center in degrees.
    pub lat0_deg: Option<f64>,
    /// Scale factor at natural origin.
    pub k0: Option<f64>,
    /// Standard parallel 1 in degrees.
    pub std_parallel_1_deg: Option<f64>,
    /// Standard parallel 2 in degrees.
    pub std_parallel_2_deg: Option<f64>,
    /// False easting in metres.
    pub false_easting_m: Option<f64>,
    /// False northing in metres.
    pub false_northing_m: Option<f64>,
    /// Projected CRS linear unit in metres (`1.0` for metre, `0.3048` for foot, etc.).
    pub linear_unit_m: Option<f64>,
    /// Geostationary perspective point / satellite height above ellipsoid equator in metres.
    pub satellite_height_m: Option<f64>,
    /// Geostationary scan sweep axis (`X` or `Y`), when explicitly declared by method name or `EXTENSION["PROJ4", ...]`.
    pub sweep_axis: Option<SweepAxis>,
}

/// Validate a WKT1/WKT2 CRS string's syntax and explicit parameters against `EPSG:<code>` and
/// its resolved [`CrsModel`].
///
/// Returns `Ok(())` when the WKT parses cleanly with no trailing tokens and all explicitly
/// declared parameters agree with `EPSG:<code>` (or when the WKT omits parameters and only names
/// the CRS/code). Returns `Err(reason)` when the WKT is syntactically malformed or when any
/// explicit parameter (CRS kind, datum, ellipsoid, prime meridian, projection method, central
/// meridian / origin / scale / false origins / parallels, or linear unit) contradicts
/// `EPSG:<code>`.
pub fn validate_wkt_against_epsg(wkt: &str, code: u16, model: &CrsModel) -> Result<(), String> {
    let root = parse_wkt(wkt)?;
    validate_wkt_node_against_epsg(&root, code, model)
}

/// Validate a WKT1/WKT2 CRS string's syntax and explicit parameters against a resolved
/// [`CrsModel`] that may not have an EPSG authority code (for example, a CF `grid_mapping`
/// projection).
pub fn validate_wkt_against_model(
    wkt: &str,
    label: &str,
    model: &CrsModel,
) -> Result<(), String> {
    validate_wkt_against_model_with_ellipsoid(wkt, label, model, None)
}

/// Validate a WKT1/WKT2 CRS string's syntax and explicit parameters against a resolved
/// [`CrsModel`] and an optional explicit expected [`Ellipsoid`] (for example, a CF
/// `grid_mapping` declaring a spherical Earth such as `a=6371229, 1/f=0` on a
/// `latitude_longitude` grid that maps to [`CrsModel::Geographic`]).
pub fn validate_wkt_against_model_with_ellipsoid(
    wkt: &str,
    label: &str,
    model: &CrsModel,
    ellipsoid: Option<Ellipsoid>,
) -> Result<(), String> {
    let root = parse_wkt(wkt)?;
    let params = extract_params_from_wkt_node(&root);
    validate_crs_params_against_model_with_ellipsoid(label, model, ellipsoid, &params)
}

pub(crate) fn validate_wkt_node_against_epsg(
    root: &WktNode<'_>,
    code: u16,
    model: &CrsModel,
) -> Result<(), String> {
    let params = extract_params_from_wkt_node(root);
    validate_crs_params_against_epsg(code, model, &params)
}

/// Validate explicit [`DeclaredCrsParams`] (extracted from WKT1, WKT2, or PROJJSON) against
/// `EPSG:<code>` and its resolved [`CrsModel`].
pub fn validate_crs_params_against_epsg(
    code: u16,
    model: &CrsModel,
    params: &DeclaredCrsParams,
) -> Result<(), String> {
    let expected = ExpectedEpsgParams::from_epsg_and_model(code, model);
    validate_crs_params_against_expected(&format!("EPSG:{code}"), &expected, params)
}

/// Validate explicit [`DeclaredCrsParams`] (extracted from WKT1, WKT2, or PROJJSON) against a
/// resolved [`CrsModel`] identified by `label` (e.g. `"CF:transverse_mercator"`).
pub fn validate_crs_params_against_model(
    label: &str,
    model: &CrsModel,
    params: &DeclaredCrsParams,
) -> Result<(), String> {
    validate_crs_params_against_model_with_ellipsoid(label, model, None, params)
}

/// Validate explicit [`DeclaredCrsParams`] against a resolved [`CrsModel`] and an optional
/// explicit expected [`Ellipsoid`].
///
/// When `ellipsoid` is `Some(e)`, `expected.ellipsoid` is pinned to `e`. When `ellipsoid` is
/// `None` on an unshifted [`CrsModel::Geographic`] model, both WGS84/GRS80 and Earth-radius
/// spheres (`a in 6.35e6..6.40e6, 1/f == 0`) are accepted to match the CF `grid_mapping`
/// geographic gate.
pub fn validate_crs_params_against_model_with_ellipsoid(
    label: &str,
    model: &CrsModel,
    ellipsoid: Option<Ellipsoid>,
    params: &DeclaredCrsParams,
) -> Result<(), String> {
    let mut expected = ExpectedEpsgParams::from_model(model);
    if let Some(ellip) = ellipsoid {
        expected.ellipsoid = Some(ellipsoid_to_a_rf(ellip));
        expected.allow_earth_sphere = false;
    } else if matches!(model, CrsModel::Geographic) {
        expected.allow_earth_sphere = true;
    }
    validate_crs_params_against_expected(label, &expected, params)
}

fn validate_crs_params_against_expected(
    target: &str,
    expected: &ExpectedEpsgParams,
    params: &DeclaredCrsParams,
) -> Result<(), String> {
    // 1. Geographic vs Projected CRS kind
    if let Some(wkt_is_geo) = params.is_geographic
        && wkt_is_geo != expected.is_geographic
    {
        return Err(if wkt_is_geo {
            format!("CRS defines a geographic CRS, but {target} is projected")
        } else {
            format!("CRS defines a projected CRS, but {target} is geographic")
        });
    }

    // 2. Datum name & datum EPSG authority
    if let Some(ref datum_name) = params.datum_name
        && let Some(declared_datum) = classify_datum_name(datum_name)
        && !declared_datum.matches(expected.datum)
    {
        return Err(format!(
            "datum '{}' ({}) contradicts {target} ({})",
            datum_name,
            declared_datum.label(),
            expected.datum.label()
        ));
    }
    if let Some(datum_epsg) = params.datum_epsg {
        if let Some(declared_datum) = classify_datum_epsg(datum_epsg) {
            if !declared_datum.matches(expected.datum) {
                return Err(format!(
                    "datum EPSG:{datum_epsg} ({}) contradicts {target} ({})",
                    declared_datum.label(),
                    expected.datum.label()
                ));
            }
        } else if let ExpectedDatum::ShiftedEpsg(exp_datum) = expected.datum
            && exp_datum != 0
            && datum_epsg != exp_datum
        {
            return Err(format!(
                "datum EPSG:{datum_epsg} contradicts {target} (expected datum EPSG:{exp_datum})"
            ));
        }
    }

    // 3. Base geographic CRS EPSG code (for projected CRSes)
    if let Some(base_geog) = params.base_geog_epsg {
        let declared_datum = if let Ok(geog_model) = CrsModel::from_epsg(base_geog) {
            Some(DeclaredDatum::from_expected(datum_from_model(
                base_geog,
                &geog_model,
            )))
        } else {
            classify_geog_epsg(base_geog)
        };
        if let Some(d) = declared_datum
            && !d.matches(expected.datum)
        {
            return Err(format!(
                "base geographic CRS EPSG:{base_geog} ({}) contradicts {target} ({})",
                d.label(),
                expected.datum.label()
            ));
        }
    }

    // 4. Ellipsoid / Spheroid semi-major axis and inverse flattening
    if let (Some((wkt_a, wkt_rf)), Some((exp_a, exp_rf))) = (params.ellipsoid, expected.ellipsoid) {
        let sphere_ok = (expected.allow_sphere
            && wkt_rf == 0.0
            && (wkt_a - exp_a).abs() <= 1.0)
            || (expected.allow_earth_sphere
                && wkt_rf == 0.0
                && (6.35e6..6.40e6).contains(&wkt_a));
        if !sphere_ok {
            let a_mismatch = (wkt_a - exp_a).abs() > 1.0;
            let rf_mismatch = if exp_rf == 0.0 {
                wkt_rf != 0.0
            } else {
                wkt_rf == 0.0 || (wkt_rf - exp_rf).abs() > 0.01
            };
            if a_mismatch || rf_mismatch {
                let ellip_label = params.ellipsoid_name.as_deref().unwrap_or("ellipsoid");
                return Err(format!(
                    "ellipsoid '{ellip_label}' (a={wkt_a}, 1/f={wkt_rf}) contradicts {target} (expected a={exp_a}, 1/f={exp_rf})"
                ));
            }
        }
    }

    // 5. WKT1 TOWGS84 large datum shift on an unshifted WGS84-like CRS
    if let Some((dx, dy, dz)) = params.towgs84_xyz
        && expected.datum == ExpectedDatum::Wgs84Like
        && (dx.abs() > 10.0 || dy.abs() > 10.0 || dz.abs() > 10.0)
    {
        return Err(format!(
            "non-zero TOWGS84[{dx}, {dy}, {dz}] datum shift contradicts WGS84-like {target}"
        ));
    }
    if let Some((rx, ry, rz, ds)) = params.towgs84_rot_scale
        && expected.datum == ExpectedDatum::Wgs84Like
        && (rx.abs() > 1e-6 || ry.abs() > 1e-6 || rz.abs() > 1e-6 || ds.abs() > 1e-6)
    {
        return Err(format!(
            "non-zero TOWGS84 rotation/scale [{rx}, {ry}, {rz}, {ds}] contradicts WGS84-like {target}"
        ));
    }

    // 6. Prime meridian
    if let Some(pm_deg) = params.prime_meridian_deg
        && !expected.non_greenwich_pm_allowed
        && pm_deg.abs() > 1e-6
    {
        return Err(format!(
            "non-Greenwich prime meridian ({pm_deg}°) contradicts {target}"
        ));
    }

    // 7. Projection method (projected CRSes)
    if let Some(ref method_name) = params.projection_method
        && let Some(expected_method) = expected.method
    {
        let declared_method = classify_projection_method(method_name);
        if !expected_method.matches(&declared_method) {
            return Err(format!(
                "projection method '{}' contradicts {target} (expected {})",
                method_name,
                expected_method.label()
            ));
        }
    }

    // 8. Linear unit (projected CRSes)
    if let (Some(wkt_unit), Some(exp_unit)) = (params.linear_unit_m, expected.linear_unit_m)
        && wkt_unit > 0.0
        && (wkt_unit - exp_unit).abs() / exp_unit > 1e-6
    {
        return Err(format!(
            "linear unit {wkt_unit} m contradicts {target} (expected {exp_unit} m)"
        ));
    }

    // 9. Central meridian / longitude of origin (skip when non-Greenwich prime meridian applies)
    let has_non_zero_pm = params.prime_meridian_deg.is_some_and(|v| v.abs() > 1e-6);
    if !expected.non_greenwich_pm_allowed
        && !has_non_zero_pm
        && let (Some(wkt_lon0), Some(exp_lon0)) = (params.lon0_deg, expected.lon0_deg)
        && angular_diff_deg(wkt_lon0, exp_lon0) > 1e-3
    {
        return Err(format!(
            "central meridian {wkt_lon0}° contradicts {target} (expected {exp_lon0}°)"
        ));
    }

    // 10. Latitude of origin
    if let (Some(wkt_lat0), Some(exp_lat0)) = (params.lat0_deg, expected.lat0_deg) {
        if expected.method == Some(ExpectedMethod::PolarStereographic) {
            // Polar Stereographic WKT1 often writes lat_ts (e.g. ±71°) in latitude_of_origin
            // instead of ±90°; check hemisphere sign matches.
            if (wkt_lat0 >= 0.0) != (exp_lat0 >= 0.0) {
                return Err(format!(
                    "latitude of origin {wkt_lat0}° has wrong hemisphere for {target} (expected {})",
                    if exp_lat0 >= 0.0 { "north" } else { "south" }
                ));
            }
        } else if (wkt_lat0 - exp_lat0).abs() > 1e-3 {
            return Err(format!(
                "latitude of origin {wkt_lat0}° contradicts {target} (expected {exp_lat0}°)"
            ));
        }
    }

    // 11. Scale factor
    if let (Some(wkt_k0), Some(exp_k0)) = (params.k0, expected.k0)
        && (wkt_k0 - exp_k0).abs() > 1e-5
    {
        return Err(format!(
            "scale factor {wkt_k0} contradicts {target} (expected {exp_k0})"
        ));
    }

    // 12. Standard parallels (unordered pair comparison)
    if let Some((exp_p1, exp_p2)) = expected.standard_parallels {
        match (params.std_parallel_1_deg, params.std_parallel_2_deg) {
            (Some(w1), Some(w2)) => {
                let direct = (w1 - exp_p1).abs() <= 1e-3 && (w2 - exp_p2).abs() <= 1e-3;
                let swapped = (w1 - exp_p2).abs() <= 1e-3 && (w2 - exp_p1).abs() <= 1e-3;
                if !direct && !swapped {
                    return Err(format!(
                        "standard parallels ({w1}°, {w2}°) contradict {target} (expected ({exp_p1}°, {exp_p2}°))"
                    ));
                }
            }
            (Some(w1), None) => {
                if (w1 - exp_p1).abs() > 1e-3 && (w1 - exp_p2).abs() > 1e-3 {
                    return Err(format!(
                        "standard parallel {w1}° contradicts {target} (expected ({exp_p1}°, {exp_p2}°))"
                    ));
                }
            }
            (None, Some(w2)) => {
                if (w2 - exp_p1).abs() > 1e-3 && (w2 - exp_p2).abs() > 1e-3 {
                    return Err(format!(
                        "standard parallel {w2}° contradicts {target} (expected ({exp_p1}°, {exp_p2}°))"
                    ));
                }
            }
            (None, None) => {}
        }
    }

    // 13. False easting & false northing (compared in metres)
    if let (Some(wkt_fe), Some(exp_fe)) = (params.false_easting_m, expected.false_easting_m)
        && (wkt_fe - exp_fe).abs() > 1.0
    {
        return Err(format!(
            "false easting {wkt_fe} m contradicts {target} (expected {exp_fe} m)"
        ));
    }
    if let (Some(wkt_fn), Some(exp_fn)) = (params.false_northing_m, expected.false_northing_m)
        && (wkt_fn - exp_fn).abs() > 1.0
    {
        return Err(format!(
            "false northing {wkt_fn} m contradicts {target} (expected {exp_fn} m)"
        ));
    }

    // 14. Geostationary satellite height & sweep axis
    if let (Some(wkt_h), Some(exp_h)) = (params.satellite_height_m, expected.satellite_height_m)
        && (wkt_h - exp_h).abs() > 1.0
    {
        return Err(format!(
            "satellite height {wkt_h} m contradicts {target} (expected {exp_h} m)"
        ));
    }
    if let (Some(wkt_sweep), Some(exp_sweep)) = (params.sweep_axis, expected.sweep_axis)
        && wkt_sweep != exp_sweep
    {
        return Err(format!(
            "geostationary sweep axis {wkt_sweep:?} contradicts {target} (expected {exp_sweep:?})"
        ));
    }

    Ok(())
}

fn angular_diff_deg(a: f64, b: f64) -> f64 {
    let mut d = (a - b) % 360.0;
    if d > 180.0 {
        d -= 360.0;
    } else if d < -180.0 {
        d += 360.0;
    }
    d.abs()
}

// ---------------------------------------------------------------------------
// Expected EPSG parameters derived from CrsModel + EpsgDef
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExpectedDatum {
    Wgs84Like,
    Nad27,
    Osgb36,
    Amersfoort,
    Ch1903,
    Sjtsk,
    Kertau,
    Tananarive,
    /// Any other Helmert-shifted historical datum identified by its EPSG datum code
    /// (or `0` when no EPSG datum code is recorded).
    ShiftedEpsg(u16),
}

impl ExpectedDatum {
    fn label(self) -> &'static str {
        match self {
            Self::Wgs84Like => "WGS84/GRS80-like datum",
            Self::Nad27 => "NAD27",
            Self::Osgb36 => "OSGB36",
            Self::Amersfoort => "Amersfoort",
            Self::Ch1903 => "CH1903",
            Self::Sjtsk => "S-JTSK",
            Self::Kertau => "Kertau",
            Self::Tananarive => "Tananarive",
            Self::ShiftedEpsg(_) => "non-WGS84 shifted datum",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum DeclaredDatum {
    Known(ExpectedDatum),
    OtherNonWgs84 { label: String, epsg: Option<u16> },
}

impl DeclaredDatum {
    fn from_expected(d: ExpectedDatum) -> Self {
        Self::Known(d)
    }

    fn matches(&self, expected: ExpectedDatum) -> bool {
        match (self, expected) {
            (Self::Known(d), exp) => *d == exp,
            (Self::OtherNonWgs84 { epsg: Some(d), .. }, ExpectedDatum::ShiftedEpsg(exp)) => {
                exp == 0 || *d == exp
            }
            (Self::OtherNonWgs84 { epsg: None, .. }, ExpectedDatum::ShiftedEpsg(_)) => true,
            (Self::OtherNonWgs84 { .. }, _) => false,
        }
    }

    fn label(&self) -> &str {
        match self {
            Self::Known(d) => d.label(),
            Self::OtherNonWgs84 { label, .. } => label.as_str(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExpectedMethod {
    PseudoMercator,
    Mercator,
    TransverseMercator,
    Albers,
    LambertConformalConic,
    PolarStereographic,
    Laea,
    Sinusoidal,
    CylindricalEqualArea,
    EqualEarth,
    Mollweide,
    Equirectangular,
    ObliqueStereographic,
    SwissObliqueMercator,
    HotineObliqueMercator,
    Krovak,
    Geostationary,
}

impl ExpectedMethod {
    fn label(self) -> &'static str {
        match self {
            Self::PseudoMercator => "Pseudo-Mercator",
            Self::Mercator => "Mercator",
            Self::TransverseMercator => "Transverse Mercator",
            Self::Albers => "Albers Equal Area",
            Self::LambertConformalConic => "Lambert Conformal Conic",
            Self::PolarStereographic => "Polar Stereographic",
            Self::Laea => "Lambert Azimuthal Equal Area",
            Self::Sinusoidal => "Sinusoidal",
            Self::CylindricalEqualArea => "Cylindrical Equal Area",
            Self::EqualEarth => "Equal Earth",
            Self::Mollweide => "Mollweide",
            Self::Equirectangular => "Equirectangular",
            Self::ObliqueStereographic => "Oblique Stereographic",
            Self::SwissObliqueMercator => "Swiss Oblique Cylindrical",
            Self::HotineObliqueMercator => "Hotine Oblique Mercator",
            Self::Krovak => "Krovak",
            Self::Geostationary => "Geostationary",
        }
    }

    fn matches(self, declared: &DeclaredMethod) -> bool {
        matches!(
            (self, declared),
            (
                Self::PseudoMercator,
                DeclaredMethod::PseudoMercator | DeclaredMethod::Mercator
            ) | (Self::Mercator, DeclaredMethod::Mercator)
                | (Self::TransverseMercator, DeclaredMethod::TransverseMercator)
                | (Self::Albers, DeclaredMethod::Albers)
                | (
                    Self::LambertConformalConic,
                    DeclaredMethod::LambertConformalConic
                )
                | (Self::PolarStereographic, DeclaredMethod::PolarStereographic)
                | (Self::Laea, DeclaredMethod::Laea)
                | (Self::Sinusoidal, DeclaredMethod::Sinusoidal)
                | (
                    Self::CylindricalEqualArea,
                    DeclaredMethod::CylindricalEqualArea
                )
                | (Self::EqualEarth, DeclaredMethod::EqualEarth)
                | (Self::Mollweide, DeclaredMethod::Mollweide)
                | (Self::Equirectangular, DeclaredMethod::Equirectangular)
                | (
                    Self::ObliqueStereographic,
                    DeclaredMethod::ObliqueStereographic
                )
                | (
                    Self::SwissObliqueMercator,
                    DeclaredMethod::SwissObliqueMercator | DeclaredMethod::HotineObliqueMercator,
                )
                | (
                    Self::HotineObliqueMercator,
                    DeclaredMethod::HotineObliqueMercator | DeclaredMethod::SwissObliqueMercator,
                )
                | (Self::Krovak, DeclaredMethod::Krovak)
                | (Self::Geostationary, DeclaredMethod::Geostationary)
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum DeclaredMethod {
    PseudoMercator,
    Mercator,
    TransverseMercator,
    Albers,
    LambertConformalConic,
    PolarStereographic,
    Laea,
    Sinusoidal,
    CylindricalEqualArea,
    EqualEarth,
    Mollweide,
    Equirectangular,
    ObliqueStereographic,
    SwissObliqueMercator,
    HotineObliqueMercator,
    Krovak,
    Geostationary,
    Other,
}

#[derive(Debug, Clone)]
struct ExpectedEpsgParams {
    is_geographic: bool,
    datum: ExpectedDatum,
    ellipsoid: Option<(f64, f64)>,
    allow_sphere: bool,
    allow_earth_sphere: bool,
    non_greenwich_pm_allowed: bool,
    method: Option<ExpectedMethod>,
    lon0_deg: Option<f64>,
    lat0_deg: Option<f64>,
    k0: Option<f64>,
    standard_parallels: Option<(f64, f64)>,
    false_easting_m: Option<f64>,
    false_northing_m: Option<f64>,
    linear_unit_m: Option<f64>,
    satellite_height_m: Option<f64>,
    sweep_axis: Option<SweepAxis>,
}

fn datum_from_model(code: u16, model: &CrsModel) -> ExpectedDatum {
    match model {
        CrsModel::DatumShifted { helmert, .. } => {
            if *helmert == HelmertTransform::NAD27_TO_WGS84 {
                ExpectedDatum::Nad27
            } else if *helmert == HelmertTransform::OSGB36_TO_WGS84 {
                ExpectedDatum::Osgb36
            } else if *helmert == HelmertTransform::AMERSFOORT_TO_WGS84 {
                ExpectedDatum::Amersfoort
            } else if *helmert == HelmertTransform::CH1903_TO_WGS84 {
                ExpectedDatum::Ch1903
            } else if *helmert == HelmertTransform::SJTSK_TO_WGS84 {
                ExpectedDatum::Sjtsk
            } else if *helmert == HelmertTransform::KERTAU_TO_WGS84 {
                ExpectedDatum::Kertau
            } else if *helmert == HelmertTransform::TANANARIVE_TO_WGS84 {
                ExpectedDatum::Tananarive
            } else {
                match crate::epsg_extended::lookup_datum_epsg(code).unwrap_or(0) {
                    6267 => ExpectedDatum::Nad27,
                    6277 => ExpectedDatum::Osgb36,
                    6289 => ExpectedDatum::Amersfoort,
                    6149 | 6150 => ExpectedDatum::Ch1903,
                    6156 => ExpectedDatum::Sjtsk,
                    6245 => ExpectedDatum::Kertau,
                    6297 => ExpectedDatum::Tananarive,
                    other => ExpectedDatum::ShiftedEpsg(other),
                }
            }
        }
        _ => ExpectedDatum::Wgs84Like,
    }
}

fn ellipsoid_to_a_rf(ellip: Ellipsoid) -> (f64, f64) {
    let rf = if ellip.f == 0.0 { 0.0 } else { 1.0 / ellip.f };
    (ellip.a, rf)
}

impl ExpectedEpsgParams {
    fn from_epsg_and_model(code: u16, model: &CrsModel) -> Self {
        let is_geographic = model.is_geographic();
        let datum = datum_from_model(code, model);
        let non_greenwich_pm_allowed = matches!(code, 2065 | 5221 | 29702);

        let method = match model.unshifted() {
            CrsModel::Geographic | CrsModel::RotatedPole(_) => None,
            CrsModel::Epsg3857 => Some(ExpectedMethod::PseudoMercator),
            CrsModel::WorldMercator | CrsModel::Mercator(_) => Some(ExpectedMethod::Mercator),
            CrsModel::TransverseMercator(_) => Some(ExpectedMethod::TransverseMercator),
            CrsModel::Albers(_) => Some(ExpectedMethod::Albers),
            CrsModel::LambertConformalConic(_) => Some(ExpectedMethod::LambertConformalConic),
            CrsModel::PolarStereographic(_) => Some(ExpectedMethod::PolarStereographic),
            CrsModel::Laea(_) => Some(ExpectedMethod::Laea),
            CrsModel::Sinusoidal(_) => Some(ExpectedMethod::Sinusoidal),
            CrsModel::CylindricalEqualArea(_) => Some(ExpectedMethod::CylindricalEqualArea),
            CrsModel::EqualEarth(_) => Some(ExpectedMethod::EqualEarth),
            CrsModel::Mollweide(_) => Some(ExpectedMethod::Mollweide),
            CrsModel::Equirectangular(_) => Some(ExpectedMethod::Equirectangular),
            CrsModel::ObliqueStereographic(_) => Some(ExpectedMethod::ObliqueStereographic),
            CrsModel::SwissObliqueMercator(_) => Some(ExpectedMethod::SwissObliqueMercator),
            CrsModel::HotineObliqueMercator(_) => Some(ExpectedMethod::HotineObliqueMercator),
            CrsModel::Krovak(_) => Some(ExpectedMethod::Krovak),
            CrsModel::Geostationary(_) => Some(ExpectedMethod::Geostationary),
            CrsModel::DatumShifted { .. } => None,
        };

        let linear_unit_m = if is_geographic {
            None
        } else {
            Some(model.linear_unit_metres())
        };

        // Fast path: table-driven projected EPSG codes carry exact ellipsoid and parameters.
        if let Some(def) = crate::epsg::lookup(code) {
            let u = unit_metres(def.unit);
            let p = def.p;
            let (lon0_deg, lat0_deg, k0, standard_parallels, fe, fn_) = match def.method {
                Method::Tm => (Some(p[1]), Some(p[0]), Some(p[2]), None, Some(p[3] * u), Some(p[4] * u)),
                Method::Lcc2sp => (
                    Some(p[3]),
                    Some(p[2]),
                    None,
                    Some((p[0], p[1])),
                    Some(p[4] * u),
                    Some(p[5] * u),
                ),
                Method::Lcc1sp => (Some(p[1]), Some(p[0]), Some(p[2]), None, Some(p[3] * u), Some(p[4] * u)),
                Method::Albers => (
                    Some(p[3]),
                    Some(p[2]),
                    None,
                    Some((p[0], p[1])),
                    Some(p[4] * u),
                    Some(p[5] * u),
                ),
                Method::PolarTs => (
                    Some(p[1]),
                    Some(if p[0] >= 0.0 { 90.0 } else { -90.0 }),
                    None,
                    None,
                    Some(p[2] * u),
                    Some(p[3] * u),
                ),
                Method::PolarK => (
                    Some(p[2]),
                    Some(if p[0] >= 0.0 { 90.0 } else { -90.0 }),
                    Some(p[1]),
                    None,
                    Some(p[3] * u),
                    Some(p[4] * u),
                ),
                Method::Laea => (Some(p[1]), Some(p[0]), None, None, Some(p[2] * u), Some(p[3] * u)),
                Method::Sinusoidal | Method::EqualEarth => {
                    (Some(p[0]), None, None, None, Some(p[1] * u), Some(p[2] * u))
                }
                Method::Cea => (Some(p[1]), None, None, None, Some(p[2] * u), Some(p[3] * u)),
                Method::OmercA | Method::OmercB => (
                    Some(p[1]),
                    Some(p[0]),
                    Some(p[4]),
                    None,
                    Some(p[5] * u),
                    Some(p[6] * u),
                ),
            };
            return Self {
                is_geographic,
                datum,
                ellipsoid: Some((def.a, def.rf)),
                allow_sphere: false,
                allow_earth_sphere: false,
                non_greenwich_pm_allowed,
                method,
                lon0_deg,
                lat0_deg,
                k0,
                standard_parallels,
                false_easting_m: fe,
                false_northing_m: fn_,
                linear_unit_m,
                satellite_height_m: None,
                sweep_axis: None,
            };
        }

        // Extended table-driven projected EPSG codes also carry exact ellipsoid and parameters.
        if let Some((ext_method, a, rf, p, unit)) = crate::epsg_extended::lookup_proj_params(code) {
            use crate::epsg_extended::ExtMethod;
            let u = unit_metres(unit);
            let (lon0_deg, lat0_deg, k0, standard_parallels, fe, fn_) = match ext_method {
                ExtMethod::Tm | ExtMethod::Lcc1sp | ExtMethod::ObliqueStere => (
                    Some(p[1]),
                    Some(p[0]),
                    Some(p[2]),
                    None,
                    Some(p[3] * u),
                    Some(p[4] * u),
                ),
                ExtMethod::Lcc2sp | ExtMethod::Albers => (
                    Some(p[3]),
                    Some(p[2]),
                    None,
                    Some((p[0], p[1])),
                    Some(p[4] * u),
                    Some(p[5] * u),
                ),
                ExtMethod::PolarTs => (
                    Some(p[1]),
                    Some(if p[0] >= 0.0 { 90.0 } else { -90.0 }),
                    None,
                    None,
                    Some(p[2] * u),
                    Some(p[3] * u),
                ),
                ExtMethod::PolarK => (
                    Some(p[2]),
                    Some(if p[0] >= 0.0 { 90.0 } else { -90.0 }),
                    Some(p[1]),
                    None,
                    Some(p[3] * u),
                    Some(p[4] * u),
                ),
                ExtMethod::Laea | ExtMethod::Somerc => {
                    (Some(p[1]), Some(p[0]), None, None, Some(p[2] * u), Some(p[3] * u))
                }
                ExtMethod::Sinusoidal | ExtMethod::EqualEarth => {
                    (Some(p[0]), None, None, None, Some(p[1] * u), Some(p[2] * u))
                }
                ExtMethod::Cea | ExtMethod::Merc2sp => {
                    (Some(p[1]), None, None, None, Some(p[2] * u), Some(p[3] * u))
                }
                ExtMethod::Merc1sp => {
                    (Some(p[0]), None, Some(p[1]), None, Some(p[2] * u), Some(p[3] * u))
                }
                ExtMethod::Eqc => {
                    (Some(p[2]), Some(p[0]), None, None, Some(p[3] * u), Some(p[4] * u))
                }
                ExtMethod::OmercA | ExtMethod::OmercB => (
                    Some(p[1]),
                    Some(p[0]),
                    Some(p[4]),
                    None,
                    Some(p[5] * u),
                    Some(p[6] * u),
                ),
            };
            return Self {
                is_geographic,
                datum,
                ellipsoid: Some((a, rf)),
                allow_sphere: false,
                allow_earth_sphere: false,
                non_greenwich_pm_allowed,
                method,
                lon0_deg,
                lat0_deg,
                k0,
                standard_parallels,
                false_easting_m: fe,
                false_northing_m: fn_,
                linear_unit_m,
                satellite_height_m: None,
                sweep_axis: None,
            };
        }

        // Special & geographic EPSG codes (or non-EPSG models when `code == 0`).
        let ellipsoid = match model {
            CrsModel::DatumShifted { helmert, .. } => Some(ellipsoid_to_a_rf(helmert.local_ellip)),
            CrsModel::Geographic | CrsModel::WorldMercator | CrsModel::Epsg3857 => {
                Some(ellipsoid_to_a_rf(Ellipsoid::WGS84))
            }
            CrsModel::Mollweide(m) => Some(if (m.a - Ellipsoid::WGS84.a).abs() <= 1.0 {
                ellipsoid_to_a_rf(Ellipsoid::WGS84)
            } else {
                (m.a, 0.0)
            }),
            CrsModel::Geostationary(g) => Some(if (g.a - g.b).abs() < 1e-6 {
                (g.a, 0.0)
            } else {
                (g.a, g.a / (g.a - g.b))
            }),
            _ if code != 0 => Some(ellipsoid_to_a_rf(Ellipsoid::WGS84)),
            _ => None,
        };
        let allow_sphere = matches!(model.unshifted(), CrsModel::Epsg3857 | CrsModel::Mollweide(_));

        let (lon0_deg, lat0_deg, k0, fe, fn_, satellite_height_m, sweep_axis) = match model.unshifted() {
            CrsModel::Epsg3857 | CrsModel::WorldMercator => {
                (Some(0.0), Some(0.0), Some(1.0), Some(0.0), Some(0.0), None, None)
            }
            CrsModel::Mollweide(m) => (
                Some(m.lon0.to_degrees()),
                None,
                None,
                Some(m.false_easting * m.unit),
                Some(m.false_northing * m.unit),
                None,
                None,
            ),
            CrsModel::Geostationary(g) => (
                Some(g.lon0.to_degrees()),
                None,
                None,
                Some(g.false_easting * g.unit),
                Some(g.false_northing * g.unit),
                Some(g.h),
                Some(g.sweep),
            ),
            CrsModel::TransverseMercator(tm) => (
                Some(tm.lon0.to_degrees()),
                None,
                Some(tm.k0),
                Some(tm.false_easting * tm.unit),
                Some(tm.false_northing * tm.unit),
                None,
                None,
            ),
            CrsModel::Mercator(m) => (
                Some(m.lon0.to_degrees()),
                None,
                None,
                Some(m.false_easting * m.unit),
                Some(m.false_northing * m.unit),
                None,
                None,
            ),
            CrsModel::Equirectangular(eq) => (
                Some(eq.lon0.to_degrees()),
                None,
                None,
                Some(eq.false_easting * eq.unit),
                Some(eq.false_northing * eq.unit),
                None,
                None,
            ),
            CrsModel::ObliqueStereographic(os) => (
                Some(os.lon0.to_degrees()),
                None,
                Some(os.k0),
                Some(os.false_easting * os.unit),
                Some(os.false_northing * os.unit),
                None,
                None,
            ),
            CrsModel::SwissObliqueMercator(som) => (
                Some(som.lon0.to_degrees()),
                None,
                None,
                Some(som.false_easting * som.unit),
                Some(som.false_northing * som.unit),
                None,
                None,
            ),
            CrsModel::HotineObliqueMercator(hom) => (
                Some(hom.lon0.to_degrees()),
                None,
                None,
                Some(hom.false_easting * hom.unit),
                Some(hom.false_northing * hom.unit),
                None,
                None,
            ),
            _ => (None, None, None, None, None, None, None),
        };

        Self {
            is_geographic,
            datum,
            ellipsoid,
            allow_sphere,
            allow_earth_sphere: false,
            non_greenwich_pm_allowed,
            method,
            lon0_deg,
            lat0_deg,
            k0,
            standard_parallels: None,
            false_easting_m: fe,
            false_northing_m: fn_,
            linear_unit_m,
            satellite_height_m,
            sweep_axis,
        }
    }

    fn from_model(model: &CrsModel) -> Self {
        Self::from_epsg_and_model(0, model)
    }
}

// ---------------------------------------------------------------------------
// Classification helpers (datum, projection method, name normalization)
// ---------------------------------------------------------------------------

fn normalize_label(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = true;
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_space = false;
        } else if !prev_space {
            out.push(' ');
            prev_space = true;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

fn classify_datum_name(name: &str) -> Option<DeclaredDatum> {
    let norm = normalize_label(name);
    if norm.is_empty() {
        return None;
    }

    // Specific non-WGS84 historical datums (check before generic patterns!)
    if norm.contains("nad27")
        || norm.contains("nad 27")
        || norm.contains("nad 1927")
        || norm.contains("north american datum 1927")
    {
        return Some(DeclaredDatum::Known(ExpectedDatum::Nad27));
    }
    if norm.contains("osgb 1936")
        || norm.contains("osgb36")
        || norm.contains("ordnance survey of great britain 1936")
    {
        return Some(DeclaredDatum::Known(ExpectedDatum::Osgb36));
    }
    if norm.contains("amersfoort") {
        return Some(DeclaredDatum::Known(ExpectedDatum::Amersfoort));
    }
    if norm.contains("ch1903") || norm.contains("ch 1903") {
        return Some(DeclaredDatum::Known(ExpectedDatum::Ch1903));
    }
    if norm.contains("s jtsk")
        || norm.contains("sjtsk")
        || norm.contains("system of the unified trigonometrical cadastral network")
    {
        return Some(DeclaredDatum::Known(ExpectedDatum::Sjtsk));
    }
    if norm.contains("kertau") {
        return Some(DeclaredDatum::Known(ExpectedDatum::Kertau));
    }
    if norm.contains("tananarive") {
        return Some(DeclaredDatum::Known(ExpectedDatum::Tananarive));
    }

    // Well-known historical non-WGS84 datums not modelled as WGS84-like
    // More specific vintages must precede generic prefixes (e.g. ED50(1977) before ED50,
    // Pulkovo 1942(58)/(83) before Pulkovo 1942).
    for (pat, label, epsg) in [
        ("european datum 1950 1977", "ED50(1977)", Some(6154)),
        ("european datum 1950 1987", "ED50(1987)", Some(6231)),
        ("european datum 1950", "ED50", Some(6230)),
        ("ed50 1977", "ED50(1977)", Some(6154)),
        ("ed50 1987", "ED50(1987)", Some(6231)),
        ("ed50", "ED50", Some(6230)),
        ("ed 50", "ED50", Some(6230)),
        ("deutsches hauptdreiecksnetz", "DHDN", Some(6314)),
        ("dhdn", "DHDN", Some(6314)),
        ("potsdam", "Potsdam/DHDN", Some(6314)),
        ("tokyo", "Tokyo", Some(6301)),
        ("pulkovo 1942 58", "Pulkovo 1942(58)", Some(6179)),
        ("pulkovo 1942 83", "Pulkovo 1942(83)", Some(6178)),
        ("pulkovo 1942", "Pulkovo 1942", Some(6284)),
        ("pulkovo", "Pulkovo", None),
        ("south american datum 1969", "SAD69", Some(6618)),
        ("sad69", "SAD69", Some(6618)),
        ("australian geodetic datum 1966", "AGD66", Some(6202)),
        ("australian geodetic datum 1984", "AGD84", Some(6203)),
        ("agd66", "AGD66", Some(6202)),
        ("agd84", "AGD84", Some(6203)),
        ("australian geodetic datum", "AGD", None),
        ("new zealand geodetic datum 1949", "NZGD49", Some(6272)),
        ("nzgd49", "NZGD49", Some(6272)),
        ("rt90", "RT90", Some(6124)),
        ("indian 1975", "Indian 1975", Some(6240)),
        ("indian 1954", "Indian 1954", Some(6239)),
        ("nouvelle triangulation francaise", "NTF", Some(6275)),
        ("monte mario", "Monte Mario", Some(6265)),
        ("rome 1940", "Rome 1940", Some(6265)),
        ("militar geographisches institut", "MGI", Some(6312)),
    ] {
        if norm.contains(pat) {
            return Some(DeclaredDatum::OtherNonWgs84 {
                label: label.to_string(),
                epsg,
            });
        }
    }

    // Modern geocentric WGS84 / GRS80-like datums
    for pat in [
        "wgs 84",
        "wgs84",
        "wgs 1984",
        "world geodetic system 1984",
        "nad83",
        "nad 83",
        "north american datum 1983",
        "etrs89",
        "etrs 89",
        "european terrestrial reference system 1989",
        "gda94",
        "gda2020",
        "geocentric datum of australia",
        "nzgd2000",
        "new zealand geodetic datum 2000",
        "rgf93",
        "reseau geodesique francais 1993",
        "itrf",
        "jgd2000",
        "jgd2011",
        "japanese geodetic datum",
        "sirgas",
        "cgcs2000",
        "china geodetic coordinate system 2000",
        "hartebeesthoek94",
    ] {
        if norm.contains(pat) {
            return Some(DeclaredDatum::Known(ExpectedDatum::Wgs84Like));
        }
    }

    None
}

fn classify_datum_epsg(code: u16) -> Option<DeclaredDatum> {
    match code {
        6326 | 6269 | 6258 | 6283 | 6167 | 6171 | 6612 | 6668 | 6674 | 6148 => {
            Some(DeclaredDatum::Known(ExpectedDatum::Wgs84Like))
        }
        6267 => Some(DeclaredDatum::Known(ExpectedDatum::Nad27)),
        6277 => Some(DeclaredDatum::Known(ExpectedDatum::Osgb36)),
        6289 => Some(DeclaredDatum::Known(ExpectedDatum::Amersfoort)),
        6149 | 6150 => Some(DeclaredDatum::Known(ExpectedDatum::Ch1903)),
        6156 => Some(DeclaredDatum::Known(ExpectedDatum::Sjtsk)),
        6245 => Some(DeclaredDatum::Known(ExpectedDatum::Kertau)),
        6297 => Some(DeclaredDatum::Known(ExpectedDatum::Tananarive)),
        6230 => Some(DeclaredDatum::OtherNonWgs84 {
            label: "ED50".into(),
            epsg: Some(6230),
        }),
        6314 => Some(DeclaredDatum::OtherNonWgs84 {
            label: "DHDN".into(),
            epsg: Some(6314),
        }),
        6301 => Some(DeclaredDatum::OtherNonWgs84 {
            label: "Tokyo".into(),
            epsg: Some(6301),
        }),
        6284 => Some(DeclaredDatum::OtherNonWgs84 {
            label: "Pulkovo 1942".into(),
            epsg: Some(6284),
        }),
        6618 => Some(DeclaredDatum::OtherNonWgs84 {
            label: "SAD69".into(),
            epsg: Some(6618),
        }),
        6202 => Some(DeclaredDatum::OtherNonWgs84 {
            label: "AGD66".into(),
            epsg: Some(6202),
        }),
        6203 => Some(DeclaredDatum::OtherNonWgs84 {
            label: "AGD84".into(),
            epsg: Some(6203),
        }),
        6272 => Some(DeclaredDatum::OtherNonWgs84 {
            label: "NZGD49".into(),
            epsg: Some(6272),
        }),
        _ => None,
    }
}

fn classify_geog_epsg(code: u16) -> Option<DeclaredDatum> {
    match code {
        4230 => Some(DeclaredDatum::OtherNonWgs84 {
            label: "ED50".into(),
            epsg: Some(6230),
        }),
        4314 => Some(DeclaredDatum::OtherNonWgs84 {
            label: "DHDN".into(),
            epsg: Some(6314),
        }),
        4301 => Some(DeclaredDatum::OtherNonWgs84 {
            label: "Tokyo".into(),
            epsg: Some(6301),
        }),
        4284 => Some(DeclaredDatum::OtherNonWgs84 {
            label: "Pulkovo 1942".into(),
            epsg: Some(6284),
        }),
        4618 => Some(DeclaredDatum::OtherNonWgs84 {
            label: "SAD69".into(),
            epsg: Some(6618),
        }),
        4202 => Some(DeclaredDatum::OtherNonWgs84 {
            label: "AGD66".into(),
            epsg: Some(6202),
        }),
        4203 => Some(DeclaredDatum::OtherNonWgs84 {
            label: "AGD84".into(),
            epsg: Some(6203),
        }),
        4272 => Some(DeclaredDatum::OtherNonWgs84 {
            label: "NZGD49".into(),
            epsg: Some(6272),
        }),
        _ => None,
    }
}

fn classify_projection_method(name: &str) -> DeclaredMethod {
    let norm = normalize_label(name);
    if norm.contains("pseudo mercator") || norm.contains("mercator auxiliary sphere") {
        DeclaredMethod::PseudoMercator
    } else if norm.contains("transverse mercator") || norm == "tmerc" {
        DeclaredMethod::TransverseMercator
    } else if norm.contains("swiss oblique")
        || norm.contains("hotine oblique mercator azimuth center")
    {
        DeclaredMethod::SwissObliqueMercator
    } else if norm.contains("oblique mercator") || norm.contains("laborde") {
        DeclaredMethod::HotineObliqueMercator
    } else if norm == "mercator"
        || norm.starts_with("mercator ")
        || norm.contains("mercator variant")
    {
        DeclaredMethod::Mercator
    } else if norm.contains("lambert conformal conic") || norm.contains("lambert conic conformal") {
        DeclaredMethod::LambertConformalConic
    } else if norm.contains("albers") {
        DeclaredMethod::Albers
    } else if norm.contains("polar stereographic") {
        DeclaredMethod::PolarStereographic
    } else if norm.contains("oblique stereographic") {
        DeclaredMethod::ObliqueStereographic
    } else if norm.contains("lambert azimuthal equal area") {
        DeclaredMethod::Laea
    } else if norm.contains("sinusoidal") {
        DeclaredMethod::Sinusoidal
    } else if norm.contains("cylindrical equal area") {
        DeclaredMethod::CylindricalEqualArea
    } else if norm.contains("equal earth") {
        DeclaredMethod::EqualEarth
    } else if norm.contains("mollweide") || norm == "moll" {
        DeclaredMethod::Mollweide
    } else if norm.contains("equirectangular")
        || norm.contains("equidistant cylindrical")
        || norm.contains("plate carree")
    {
        DeclaredMethod::Equirectangular
    } else if norm.contains("krovak") {
        DeclaredMethod::Krovak
    } else if norm.contains("geostationary") {
        DeclaredMethod::Geostationary
    } else {
        DeclaredMethod::Other
    }
}

// ---------------------------------------------------------------------------
// WKT1 / WKT2 lightweight recursive-descent node parser
// ---------------------------------------------------------------------------

const MAX_WKT_DEPTH: usize = 64;

#[derive(Debug)]
pub(crate) struct WktNode<'a> {
    keyword: &'a str,
    args: Vec<WktArg<'a>>,
}

#[derive(Debug)]
enum WktArg<'a> {
    Str(String),
    Atom(&'a str),
    Node(WktNode<'a>),
}

impl<'a> WktNode<'a> {
    fn first_str(&self) -> Option<&str> {
        self.args.first().and_then(|a| match a {
            WktArg::Str(s) => Some(s.as_str()),
            _ => None,
        })
    }

    fn arg_f64(&self, idx: usize) -> Option<f64> {
        self.args.get(idx).and_then(|a| match a {
            WktArg::Atom(s) => s.parse::<f64>().ok().filter(|v| v.is_finite()),
            _ => None,
        })
    }

    fn children(&self) -> impl Iterator<Item = &WktNode<'a>> {
        self.args.iter().filter_map(|a| match a {
            WktArg::Node(n) => Some(n),
            _ => None,
        })
    }

    fn find_child(&self, keywords: &[&str]) -> Option<&WktNode<'a>> {
        self.children()
            .find(|n| keywords.iter().any(|kw| n.keyword.eq_ignore_ascii_case(kw)))
    }

    fn epsg_code(&self) -> Option<u16> {
        let mut last = None;
        for child in self.children() {
            if child.keyword.eq_ignore_ascii_case("AUTHORITY")
                || child.keyword.eq_ignore_ascii_case("ID")
            {
                let Some(auth) = child.first_str() else {
                    continue;
                };
                if !auth.eq_ignore_ascii_case("EPSG") {
                    continue;
                }
                let code = match child.args.get(1) {
                    Some(WktArg::Str(s)) => s.trim().parse::<u16>().ok(),
                    Some(WktArg::Atom(s)) => s.trim().parse::<u16>().ok(),
                    _ => None,
                };
                if let Some(c) = code.filter(|&c| c > 0) {
                    last = Some(c);
                }
            }
        }
        last
    }

    pub(crate) fn top_level_epsg_code(&self) -> Option<u16> {
        self.top_level_authority_code("EPSG")
    }

    pub(crate) fn top_level_esri_code(&self) -> Option<u16> {
        self.top_level_authority_code("ESRI")
    }

    fn top_level_authority_code(&self, authority: &str) -> Option<u16> {
        let mut last = None;
        for child in self.children() {
            if child.keyword.eq_ignore_ascii_case("AUTHORITY")
                || child.keyword.eq_ignore_ascii_case("ID")
            {
                let Some(auth) = child.first_str() else {
                    continue;
                };
                if !auth.eq_ignore_ascii_case(authority) {
                    continue;
                }
                let code = match child.args.get(1) {
                    Some(WktArg::Str(s)) => s.trim().parse::<u16>().ok(),
                    Some(WktArg::Atom(s)) => s.trim().parse::<u16>().ok(),
                    _ => None,
                };
                if let Some(c) = code.filter(|&c| c > 0 && !is_inner_epsg_component(c)) {
                    last = Some(c);
                }
            }
        }
        last
    }
}

/// Extract geostationary scan sweep axis from a WKT projection/method name
/// (e.g. `"Geostationary Satellite (Sweep X)"` or `"Geostationary_Satellite (Sweep Y)"`).
fn sweep_from_method_name(name: &str) -> Option<SweepAxis> {
    let norm = normalize_label(name);
    if norm.contains("sweep x") {
        Some(SweepAxis::X)
    } else if norm.contains("sweep y") {
        Some(SweepAxis::Y)
    } else {
        None
    }
}

#[derive(Debug, Default, Clone)]
struct Proj4ExtensionHints {
    proj: Option<String>,
    sweep: Option<SweepAxis>,
    h_m: Option<f64>,
    lon0_deg: Option<f64>,
    x0_m: Option<f64>,
    y0_m: Option<f64>,
}

/// Inspect `EXTENSION["PROJ4", "..."]` children of a WKT1 `PROJCS` node for geostationary
/// parameters that WKT1 lacks standard parameter names for (notably `+sweep=x|y`), and
/// cross-check `+proj`, `+h`, `+lon_0`, `+x_0`, `+y_0` for contradictions.
fn parse_proj4_extension(root: &WktNode<'_>) -> Result<Proj4ExtensionHints, String> {
    let mut hints = Proj4ExtensionHints::default();
    for child in root.children() {
        if !child.keyword.eq_ignore_ascii_case("EXTENSION") {
            continue;
        }
        let Some(ext_name) = child.first_str() else {
            continue;
        };
        if !ext_name.eq_ignore_ascii_case("PROJ4") {
            continue;
        }
        let Some(WktArg::Str(proj4)) = child.args.get(1) else {
            continue;
        };
        let lower = proj4.to_ascii_lowercase();
        for tok in lower
            .split_whitespace()
            .map(|t| t.trim_start_matches('+'))
            .filter(|t| !t.is_empty())
        {
            let Some((key, val)) = tok.split_once('=') else {
                continue;
            };
            match key {
                "proj" => {
                    if let Some(ref prev) = hints.proj
                        && prev != val
                    {
                        return Err(
                            "conflicting +proj parameters in EXTENSION[\"PROJ4\"]".to_string()
                        );
                    }
                    hints.proj = Some(val.to_string());
                }
                "sweep" => {
                    let parsed = match val {
                        "x" => SweepAxis::X,
                        "y" => SweepAxis::Y,
                        other => {
                            return Err(format!(
                                "unsupported '+sweep={other}' in EXTENSION[\"PROJ4\"] (expected 'x' or 'y')"
                            ));
                        }
                    };
                    if let Some(prev) = hints.sweep
                        && prev != parsed
                    {
                        return Err(
                            "conflicting +sweep parameters in EXTENSION[\"PROJ4\"]".to_string()
                        );
                    }
                    hints.sweep = Some(parsed);
                }
                "h" => {
                    let v = val.parse::<f64>().ok().filter(|v| v.is_finite()).ok_or_else(|| {
                        format!("invalid '+h={val}' in EXTENSION[\"PROJ4\"]")
                    })?;
                    if let Some(prev) = hints.h_m
                        && (prev - v).abs() > 1.0
                    {
                        return Err(
                            "conflicting +h parameters in EXTENSION[\"PROJ4\"]".to_string()
                        );
                    }
                    hints.h_m = Some(v);
                }
                "lon_0" => {
                    let v = val.parse::<f64>().ok().filter(|v| v.is_finite()).ok_or_else(|| {
                        format!("invalid '+lon_0={val}' in EXTENSION[\"PROJ4\"]")
                    })?;
                    if let Some(prev) = hints.lon0_deg
                        && angular_diff_deg(prev, v) > 1e-3
                    {
                        return Err(
                            "conflicting +lon_0 parameters in EXTENSION[\"PROJ4\"]".to_string()
                        );
                    }
                    hints.lon0_deg = Some(v);
                }
                "x_0" => {
                    let v = val.parse::<f64>().ok().filter(|v| v.is_finite()).ok_or_else(|| {
                        format!("invalid '+x_0={val}' in EXTENSION[\"PROJ4\"]")
                    })?;
                    if let Some(prev) = hints.x0_m
                        && (prev - v).abs() > 1.0
                    {
                        return Err(
                            "conflicting +x_0 parameters in EXTENSION[\"PROJ4\"]".to_string()
                        );
                    }
                    hints.x0_m = Some(v);
                }
                "y_0" => {
                    let v = val.parse::<f64>().ok().filter(|v| v.is_finite()).ok_or_else(|| {
                        format!("invalid '+y_0={val}' in EXTENSION[\"PROJ4\"]")
                    })?;
                    if let Some(prev) = hints.y0_m
                        && (prev - v).abs() > 1.0
                    {
                        return Err(
                            "conflicting +y_0 parameters in EXTENSION[\"PROJ4\"]".to_string()
                        );
                    }
                    hints.y0_m = Some(v);
                }
                _ => {}
            }
        }
    }
    Ok(hints)
}

/// Parse ESRI Geostationary `PARAMETER["Option", 0|1]` (`0` => sweep Y, `1` => sweep X).
fn parse_esri_geostationary_option(root: &WktNode<'_>) -> Result<Option<SweepAxis>, String> {
    let mut opt_sweep: Option<SweepAxis> = None;
    let check_param = |child: &WktNode<'_>, opt_sweep: &mut Option<SweepAxis>| -> Result<(), String> {
        if !child.keyword.eq_ignore_ascii_case("PARAMETER") {
            return Ok(());
        }
        let Some(name) = child.first_str() else {
            return Ok(());
        };
        if normalize_label(name) != "option" {
            return Ok(());
        }
        let Some(raw) = child.arg_f64(1) else {
            return Err("invalid non-numeric Geostationary Option parameter".to_string());
        };
        let parsed = if raw.abs() < 1e-9 {
            SweepAxis::Y
        } else if (raw - 1.0).abs() < 1e-9 {
            SweepAxis::X
        } else {
            return Err(format!(
                "unsupported ESRI Geostationary Option={raw} (expected 0 for sweep=y or 1 for sweep=x)"
            ));
        };
        if let Some(prev) = *opt_sweep
            && prev != parsed
        {
            return Err("conflicting Geostationary Option parameters".to_string());
        }
        *opt_sweep = Some(parsed);
        Ok(())
    };
    for child in root.children() {
        check_param(child, &mut opt_sweep)?;
    }
    if let Some(conv) = root.find_child(&["CONVERSION"]) {
        for child in conv.children() {
            check_param(child, &mut opt_sweep)?;
        }
    }
    Ok(opt_sweep)
}

/// Validate that an authority-free WKT projected CRS (such as Mollweide or Geostationary)
/// uses a WGS84-compatible ellipsoid/datum with no non-zero 7-parameter `TOWGS84` shift
/// and a Greenwich prime meridian.
fn validate_wgs84_compatible_wkt_params(
    params: &DeclaredCrsParams,
    proj_label: &str,
) -> Result<Ellipsoid, String> {
    // Resolve ellipsoid (WGS84/GRS80 or Earth-radius sphere).
    let is_sphere = matches!(params.ellipsoid, Some((_, rf)) if rf == 0.0);
    let ellip = if let Some((a, rf)) = params.ellipsoid {
        if !a.is_finite() || a <= 0.0 || !rf.is_finite() || rf < 0.0 {
            return Err(format!("invalid ellipsoid (a={a}, 1/f={rf})"));
        }
        if rf == 0.0 {
            if !(6.35e6..=6.40e6).contains(&a) {
                return Err(format!("sphere radius {a} m is outside Earth range"));
            }
            Ellipsoid::sphere(a)
        } else if (a - Ellipsoid::WGS84.a).abs() <= 1.0 && (rf - 298.257_223_563).abs() <= 0.01 {
            Ellipsoid::new(a, rf)
        } else {
            return Err(format!(
                "unsupported ellipsoid (a={a}, 1/f={rf}) for {proj_label} projection"
            ));
        }
    } else {
        Ellipsoid::WGS84
    };

    // Validate positive datum compatibility with WGS84: any named datum must be recognized as
    // WGS84-compatible, except explicit `"unknown"`/`"unnamed"` datums (or GDAL's writer-generated
    // `"Unknown based on WGS 84 ellipsoid"` / `"Unknown based on GRS 1980 ellipsoid"`) whose
    // ellipsoid has already been verified above as WGS84/GRS80 or an Earth-radius sphere.
    if let Some(ref datum_name) = params.datum_name {
        let norm = normalize_label(datum_name);
        let allow_unknown_compatible = matches!(
            norm.as_str(),
            "unknown"
                | "unnamed"
                | ""
                | "unknown based on wgs 84 ellipsoid"
                | "unknown based on wgs84 ellipsoid"
                | "unknown based on grs 1980 ellipsoid"
                | "unknown based on grs80 ellipsoid"
        ) && (is_sphere || params.ellipsoid.is_some());
        if !allow_unknown_compatible {
            match classify_datum_name(datum_name) {
                Some(declared_datum) if declared_datum.matches(ExpectedDatum::Wgs84Like) => {}
                Some(declared_datum) => {
                    return Err(format!(
                        "unsupported non-WGS84 datum '{}' ({}) for {proj_label} projection",
                        datum_name,
                        declared_datum.label()
                    ));
                }
                None => {
                    return Err(format!(
                        "unrecognized datum '{}' cannot be treated as WGS84 for {proj_label} projection",
                        datum_name
                    ));
                }
            }
        }
    }
    if let Some(datum_epsg) = params.datum_epsg {
        let wgs84_like = classify_datum_epsg(datum_epsg)
            .is_some_and(|d| d.matches(ExpectedDatum::Wgs84Like))
            || crate::epsg_table::WGS84_LIKE_DATUM
                .binary_search(&datum_epsg)
                .is_ok();
        if !wgs84_like {
            return Err(format!(
                "unsupported non-WGS84 datum EPSG:{datum_epsg} for {proj_label} projection"
            ));
        }
    }
    if let Some(base_geog) = params.base_geog_epsg {
        let declared_datum = if let Ok(geog_model) = CrsModel::from_epsg(base_geog) {
            Some(DeclaredDatum::from_expected(datum_from_model(
                base_geog,
                &geog_model,
            )))
        } else {
            classify_geog_epsg(base_geog)
        };
        if !declared_datum.is_some_and(|d| d.matches(ExpectedDatum::Wgs84Like)) {
            return Err(format!(
                "unsupported base geographic CRS EPSG:{base_geog} for {proj_label} projection"
            ));
        }
    }
    if let Some((dx, dy, dz)) = params.towgs84_xyz
        && (dx.abs() > 10.0 || dy.abs() > 10.0 || dz.abs() > 10.0)
    {
        return Err(format!(
            "unsupported non-zero TOWGS84[{dx}, {dy}, {dz}] datum shift for {proj_label} projection"
        ));
    }
    if let Some((rx, ry, rz, ds)) = params.towgs84_rot_scale
        && (rx.abs() > 1e-6 || ry.abs() > 1e-6 || rz.abs() > 1e-6 || ds.abs() > 1e-6)
    {
        return Err(format!(
            "unsupported non-zero TOWGS84 rotation/scale [{rx}, {ry}, {rz}, {ds}] for {proj_label} projection"
        ));
    }
    if let Some(pm_deg) = params.prime_meridian_deg
        && pm_deg.abs() > 1e-4
    {
        return Err(format!(
            "unsupported non-Greenwich prime meridian ({pm_deg}°) for {proj_label} projection"
        ));
    }

    Ok(ellip)
}

/// Construct a [`CrsModel`] directly from a parsed WKT node for projection methods
/// that commonly appear without an EPSG authority code (such as `PROJECTION["Mollweide"]`
/// / `METHOD["Mollweide"]` and `PROJECTION["Geostationary_Satellite"]` /
/// `METHOD["Geostationary Satellite (Sweep X|Y)"]` in GDAL's `ESRI PE String` or WKT1/WKT2).
///
/// Returns `Ok(None)` if the WKT is not a supported authority-free projection method,
/// `Err(reason)` if it is a recognized method (e.g. Mollweide or Geostationary) with invalid or
/// unsupported datum/ellipsoid/prime-meridian/unit/sweep parameters.
pub(crate) fn model_from_wkt_node(root: &WktNode<'_>) -> Result<Option<(CrsModel, u16)>, String> {
    let params = extract_params_from_wkt_node(root);
    if params.is_geographic != Some(false) {
        return Ok(None);
    }
    let Some(method_name) = params.projection_method.as_deref() else {
        return Ok(None);
    };
    match classify_projection_method(method_name) {
        DeclaredMethod::Mollweide => {
            let ellip = validate_wgs84_compatible_wkt_params(&params, "Mollweide")?;

            let unit = params.linear_unit_m.unwrap_or(1.0);
            if !unit.is_finite() || unit <= 0.0 {
                return Err(format!("invalid linear unit ({unit} m)"));
            }

            let lon0 = params.lon0_deg.unwrap_or(0.0);
            let fe_m = params.false_easting_m.unwrap_or(0.0);
            let fn_m = params.false_northing_m.unwrap_or(0.0);
            if !lon0.is_finite() || !fe_m.is_finite() || !fn_m.is_finite() {
                return Err("non-finite Mollweide projection parameter".to_string());
            }

            let mut m = Mollweide::new(ellip, lon0, fe_m / unit, fn_m / unit);
            m.unit = unit;
            let is_world_mollweide = (m.a - Ellipsoid::WGS84.a).abs() <= 1.0
                && lon0.abs() <= 1e-9
                && fe_m.abs() <= 1e-6
                && fn_m.abs() <= 1e-6
                && (unit - 1.0).abs() <= 1e-9;
            let code = if is_world_mollweide { 54009 } else { 0 };
            Ok(Some((CrsModel::Mollweide(m), code)))
        }
        DeclaredMethod::Geostationary => {
            let ellip = validate_wgs84_compatible_wkt_params(&params, "Geostationary")?;
            let ext = parse_proj4_extension(root)?;
            if let Some(ref ext_proj) = ext.proj
                && ext_proj != "geos"
            {
                return Err(format!(
                    "conflicting '+proj={ext_proj}' in EXTENSION[\"PROJ4\"] for Geostationary projection"
                ));
            }
            let option_sweep = parse_esri_geostationary_option(root)?;

            let method_sweep = sweep_from_method_name(method_name);
            let mut sweep_opt = method_sweep;
            for (source, candidate) in [
                ("EXTENSION[\"PROJ4\"]", ext.sweep),
                ("PARAMETER[\"Option\"]", option_sweep),
            ] {
                if let Some(cand) = candidate {
                    if let Some(prev) = sweep_opt
                        && prev != cand
                    {
                        return Err(format!(
                            "conflicting sweep axis ({prev:?}) and {source} ({cand:?}) for Geostationary projection"
                        ));
                    }
                    sweep_opt = Some(cand);
                }
            }
            let sweep = sweep_opt.unwrap_or(SweepAxis::Y);

            if let (Some(wh), Some(eh)) = (params.satellite_height_m, ext.h_m)
                && (wh - eh).abs() > 1.0
            {
                return Err(format!(
                    "conflicting satellite_height ({wh} m) and EXTENSION[\"PROJ4\"] +h={eh}"
                ));
            }
            if let (Some(wlon), Some(elon)) = (params.lon0_deg, ext.lon0_deg)
                && angular_diff_deg(wlon, elon) > 1e-3
            {
                return Err(format!(
                    "conflicting central meridian ({wlon}°) and EXTENSION[\"PROJ4\"] +lon_0={elon}"
                ));
            }
            if let (Some(wfe), Some(efe)) = (params.false_easting_m, ext.x0_m)
                && (wfe - efe).abs() > 1.0
            {
                return Err(format!(
                    "conflicting false_easting ({wfe} m) and EXTENSION[\"PROJ4\"] +x_0={efe}"
                ));
            }
            if let (Some(wfn), Some(efn)) = (params.false_northing_m, ext.y0_m)
                && (wfn - efn).abs() > 1.0
            {
                return Err(format!(
                    "conflicting false_northing ({wfn} m) and EXTENSION[\"PROJ4\"] +y_0={efn}"
                ));
            }

            let h = params
                .satellite_height_m
                .or(ext.h_m)
                .ok_or_else(|| "missing satellite_height parameter for Geostationary projection".to_string())?;
            if !h.is_finite() || h <= 0.0 {
                return Err(format!(
                    "invalid satellite_height ({h} m) for Geostationary projection (must be finite and > 0)"
                ));
            }

            let unit = params.linear_unit_m.unwrap_or(1.0);
            if !unit.is_finite() || unit <= 0.0 {
                return Err(format!("invalid linear unit ({unit} m)"));
            }

            let lon0 = params.lon0_deg.or(ext.lon0_deg).unwrap_or(0.0);
            let fe_m = params.false_easting_m.or(ext.x0_m).unwrap_or(0.0);
            let fn_m = params.false_northing_m.or(ext.y0_m).unwrap_or(0.0);
            if !lon0.is_finite() || !fe_m.is_finite() || !fn_m.is_finite() {
                return Err("non-finite Geostationary projection parameter".to_string());
            }

            let mut g = Geostationary::new(ellip, h, lon0, sweep, fe_m / unit, fn_m / unit);
            g.unit = unit;
            Ok(Some((CrsModel::Geostationary(g), 0)))
        }
        _ => Ok(None),
    }
}

fn is_inner_epsg_component(code: u16) -> bool {
    // Reject inner-only unit/ellipsoid/datum/prime-meridian codes if passed as a bare fragment
    // (6326=WGS84 datum, 7030=WGS84 ellip, 8901=Greenwich, 9001=metre, 9002=foot,
    // 9003=US survey foot, 9102=degree, 9122=degree).
    matches!(code, 6326 | 7030 | 8901 | 9001 | 9002 | 9003 | 9102 | 9122)
}

struct WktParser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> WktParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn parse_node(&mut self, depth: usize) -> Option<WktNode<'a>> {
        if depth > MAX_WKT_DEPTH {
            return None;
        }
        self.skip_ws();
        let kw_start = self.pos;
        while self.pos < self.bytes.len()
            && (self.bytes[self.pos].is_ascii_alphanumeric() || self.bytes[self.pos] == b'_')
        {
            self.pos += 1;
        }
        if self.pos == kw_start {
            return None;
        }
        let keyword = self.src.get(kw_start..self.pos)?;
        self.skip_ws();
        let close = match self.bytes.get(self.pos).copied()? {
            b'[' => b']',
            b'(' => b')',
            _ => return None,
        };
        self.pos += 1;

        let mut args = Vec::new();
        self.skip_ws();
        if self.pos >= self.bytes.len() {
            return None;
        }
        if self.bytes[self.pos] == close {
            self.pos += 1;
        } else {
            loop {
                let arg = self.parse_arg(depth + 1)?;
                args.push(arg);
                self.skip_ws();
                match self.bytes.get(self.pos).copied() {
                    Some(b',') => {
                        self.pos += 1;
                    }
                    Some(b) if b == close => {
                        self.pos += 1;
                        break;
                    }
                    _ => return None,
                }
            }
        }

        Some(WktNode { keyword, args })
    }

    fn parse_arg(&mut self, depth: usize) -> Option<WktArg<'a>> {
        self.skip_ws();
        let b = self.bytes.get(self.pos).copied()?;
        if b == b'"' {
            return self.parse_quoted_string().map(WktArg::Str);
        }

        // Look ahead to distinguish child node `IDENT[` / `IDENT(` from bare atom.
        let saved = self.pos;
        let mut scan = self.pos;
        while scan < self.bytes.len()
            && (self.bytes[scan].is_ascii_alphanumeric() || self.bytes[scan] == b'_')
        {
            scan += 1;
        }
        if scan > self.pos {
            let mut ws = scan;
            while ws < self.bytes.len() && self.bytes[ws].is_ascii_whitespace() {
                ws += 1;
            }
            if matches!(self.bytes.get(ws), Some(b'[' | b'(')) {
                return self.parse_node(depth).map(WktArg::Node);
            }
        }

        self.pos = saved;
        let start = self.pos;
        while self.pos < self.bytes.len()
            && !matches!(self.bytes[self.pos], b',' | b']' | b')')
        {
            if matches!(self.bytes[self.pos], b'[' | b'(' | b'"') {
                return None;
            }
            self.pos += 1;
        }
        let atom = self.src.get(start..self.pos)?.trim();
        if atom.is_empty() {
            return None;
        }
        Some(WktArg::Atom(atom))
    }

    fn parse_quoted_string(&mut self) -> Option<String> {
        if self.bytes.get(self.pos) != Some(&b'"') {
            return None;
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                // WKT2 escaped quote `""`
                if self.bytes.get(self.pos + 1) == Some(&b'"') {
                    out.push('"');
                    self.pos += 2;
                    continue;
                }
                self.pos += 1;
                return Some(out);
            }
            if b == b'\\' && self.pos + 1 < self.bytes.len() {
                let next_ch = self.src.get(self.pos + 1..)?.chars().next()?;
                out.push(next_ch);
                self.pos += 1 + next_ch.len_utf8();
                continue;
            }
            let ch = self.src.get(self.pos..)?.chars().next()?;
            out.push(ch);
            self.pos += ch.len_utf8();
        }
        None
    }
}

fn is_valid_wkt_crs_root_keyword(kw: &str) -> bool {
    const VALID_ROOTS: &[&str] = &[
        // WKT1
        "PROJCS",
        "GEOGCS",
        "GEOCCS",
        "VERT_CS",
        "COMPD_CS",
        "LOCAL_CS",
        "FITTED_CS",
        // WKT2 (ISO 19162:2015 / 2019)
        "PROJCRS",
        "PROJECTEDCRS",
        "GEOGCRS",
        "GEOGRAPHICCRS",
        "GEODCRS",
        "GEODETICCRS",
        "VERTCRS",
        "VERTICALCRS",
        "COMPOUNDCRS",
        "BOUNDCRS",
        "ENGCRS",
        "ENGINEERINGCRS",
        "PARAMETRICCRS",
        "TIMECRS",
    ];
    VALID_ROOTS.iter().any(|&v| kw.eq_ignore_ascii_case(v))
}

pub(crate) fn parse_wkt(wkt: &str) -> Result<WktNode<'_>, String> {
    let mut parser = WktParser::new(wkt);
    let root = parser
        .parse_node(0)
        .ok_or_else(|| "malformed or incomplete WKT node".to_string())?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err("unexpected trailing characters after WKT root node".to_string());
    }
    if !is_valid_wkt_crs_root_keyword(root.keyword) {
        return Err(format!(
            "unsupported or unrecognized WKT root keyword '{}'",
            root.keyword
        ));
    }
    Ok(root)
}

fn extract_params_from_wkt_node(root: &WktNode<'_>) -> DeclaredCrsParams {
    let mut out = DeclaredCrsParams::default();

    let kw = root.keyword;
    let is_proj = kw.eq_ignore_ascii_case("PROJCS")
        || kw.eq_ignore_ascii_case("PROJCRS")
        || kw.eq_ignore_ascii_case("PROJECTEDCRS");
    let is_geog = kw.eq_ignore_ascii_case("GEOGCS")
        || kw.eq_ignore_ascii_case("GEOGCRS")
        || kw.eq_ignore_ascii_case("GEOGRAPHICCRS")
        || kw.eq_ignore_ascii_case("GEODCRS");

    if is_proj {
        out.is_geographic = Some(false);
    } else if is_geog {
        out.is_geographic = Some(true);
    } else {
        return out;
    }

    // Geographic node: either the root itself (for GEOGCS/GEOGCRS) or nested GEOGCS/BASEGEOGCRS.
    let geog_node = if is_geog {
        Some(root)
    } else {
        root.find_child(&["GEOGCS", "BASEGEOGCRS", "BASEGEOGCS", "BASEGEODCRS"])
    };

    let mut geog_angle_to_deg = 1.0_f64;

    if let Some(geog) = geog_node {
        if is_proj {
            out.base_geog_epsg = geog.epsg_code();
        }
        if let Some(u) = geog.find_child(&["UNIT", "ANGLEUNIT"])
            && let Some(rad_per_unit) = u.arg_f64(1)
            && rad_per_unit > 0.0
        {
            geog_angle_to_deg = rad_per_unit.to_degrees();
        }
        if let Some(datum) = geog.find_child(&["DATUM", "ENSEMBLE", "TRF"]) {
            if let Some(name) = datum.first_str() {
                out.datum_name = Some(name.to_string());
            }
            out.datum_epsg = datum.epsg_code();
            if let Some(ellip) = datum.find_child(&["SPHEROID", "ELLIPSOID"]) {
                if let Some(ename) = ellip.first_str() {
                    out.ellipsoid_name = Some(ename.to_string());
                }
                if let (Some(a), Some(rf)) = (ellip.arg_f64(1), ellip.arg_f64(2)) {
                    let a_scale = ellip
                        .find_child(&["LENGTHUNIT", "UNIT"])
                        .and_then(|u| u.arg_f64(1))
                        .unwrap_or(1.0);
                    out.ellipsoid = Some((a * a_scale, rf));
                }
            }
            if let Some(tw) = datum.find_child(&["TOWGS84"])
                && let (Some(dx), Some(dy), Some(dz)) = (tw.arg_f64(0), tw.arg_f64(1), tw.arg_f64(2))
            {
                out.towgs84_xyz = Some((dx, dy, dz));
                let rx = tw.arg_f64(3).unwrap_or(0.0);
                let ry = tw.arg_f64(4).unwrap_or(0.0);
                let rz = tw.arg_f64(5).unwrap_or(0.0);
                let ds = tw.arg_f64(6).unwrap_or(0.0);
                if rx != 0.0 || ry != 0.0 || rz != 0.0 || ds != 0.0 {
                    out.towgs84_rot_scale = Some((rx, ry, rz, ds));
                }
            }
        }
        if let Some(pm) = geog.find_child(&["PRIMEM"])
            && let Some(val) = pm.arg_f64(1)
        {
            let scale_to_deg = pm
                .find_child(&["ANGLEUNIT", "UNIT"])
                .and_then(|u| u.arg_f64(1))
                .map(|r| r.to_degrees())
                .unwrap_or(geog_angle_to_deg);
            out.prime_meridian_deg = Some(val * scale_to_deg);
        }
    }

    if !is_proj {
        return out;
    }

    // Projected linear unit: direct UNIT/LENGTHUNIT child of PROJCS/PROJCRS, or AXIS/CS LENGTHUNIT.
    out.linear_unit_m = root
        .find_child(&["UNIT", "LENGTHUNIT"])
        .and_then(|u| u.arg_f64(1))
        .or_else(|| {
            root.children()
                .filter(|c| c.keyword.eq_ignore_ascii_case("AXIS") || c.keyword.eq_ignore_ascii_case("CS"))
                .find_map(|c| {
                    c.find_child(&["LENGTHUNIT", "UNIT"])
                        .and_then(|u| u.arg_f64(1))
                })
        });

    let crs_unit_m = out.linear_unit_m.unwrap_or(1.0);

    // WKT1: direct PROJECTION[...] and PARAMETER[...] children of PROJCS.
    if let Some(proj) = root.find_child(&["PROJECTION"])
        && let Some(name) = proj.first_str()
    {
        out.projection_method = Some(name.to_string());
    }
    for child in root.children() {
        if child.keyword.eq_ignore_ascii_case("PARAMETER") {
            apply_wkt_parameter(child, geog_angle_to_deg, crs_unit_m, &mut out);
        }
    }

    // WKT2: CONVERSION[..., METHOD[...], PARAMETER[...], ...]
    if let Some(conv) = root.find_child(&["CONVERSION"]) {
        if let Some(method) = conv.find_child(&["METHOD"])
            && let Some(name) = method.first_str()
        {
            out.projection_method = Some(name.to_string());
        }
        for child in conv.children() {
            if child.keyword.eq_ignore_ascii_case("PARAMETER") {
                apply_wkt_parameter(child, 1.0, crs_unit_m, &mut out);
            }
        }
    }

    // Geostationary sweep axis from WKT2 method name, WKT1 EXTENSION["PROJ4", ...], or ESRI Option
    let method_sweep = out
        .projection_method
        .as_deref()
        .and_then(sweep_from_method_name);
    let ext_sweep = parse_proj4_extension(root).ok().and_then(|h| h.sweep);
    let opt_sweep = if out
        .projection_method
        .as_deref()
        .is_some_and(|m| classify_projection_method(m) == DeclaredMethod::Geostationary)
    {
        parse_esri_geostationary_option(root).ok().flatten()
    } else {
        None
    };
    out.sweep_axis = method_sweep.or(ext_sweep).or(opt_sweep);

    out
}

fn apply_wkt_parameter(
    param: &WktNode<'_>,
    default_angle_to_deg: f64,
    default_len_to_m: f64,
    out: &mut DeclaredCrsParams,
) {
    let Some(name) = param.first_str() else {
        return;
    };
    let Some(raw_val) = param.arg_f64(1) else {
        return;
    };
    let norm = normalize_label(name);

    let angle_deg = || {
        let scale = param
            .find_child(&["ANGLEUNIT", "UNIT"])
            .and_then(|u| u.arg_f64(1))
            .map(|r| r.to_degrees())
            .unwrap_or(default_angle_to_deg);
        raw_val * scale
    };

    let len_m = || {
        let scale = param
            .find_child(&["LENGTHUNIT", "UNIT"])
            .and_then(|u| u.arg_f64(1))
            .unwrap_or(default_len_to_m);
        raw_val * scale
    };

    match norm.as_str() {
        "central meridian"
        | "longitude of natural origin"
        | "longitude of false origin"
        | "longitude of origin"
        | "longitude of projection centre"
        | "longitude of projection center"
        | "longitude of center" => out.lon0_deg = Some(angle_deg()),
        "latitude of origin"
        | "latitude of natural origin"
        | "latitude of false origin"
        | "latitude of projection centre"
        | "latitude of projection center"
        | "latitude of center" => out.lat0_deg = Some(angle_deg()),
        "scale factor"
        | "scale factor at natural origin"
        | "scale factor on initial line" => out.k0 = Some(raw_val),
        "standard parallel 1" | "latitude of 1st standard parallel" => {
            out.std_parallel_1_deg = Some(angle_deg());
        }
        "standard parallel 2" | "latitude of 2nd standard parallel" => {
            out.std_parallel_2_deg = Some(angle_deg());
        }
        "false easting"
        | "easting at false origin"
        | "easting at projection centre"
        | "easting at projection center" => out.false_easting_m = Some(len_m()),
        "false northing"
        | "northing at false origin"
        | "northing at projection centre"
        | "northing at projection center" => out.false_northing_m = Some(len_m()),
        "satellite height" | "perspective point height" | "height" => {
            out.satellite_height_m = Some(len_m());
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ellipsoid::{Geostationary, Sinusoidal, SweepAxis, TransverseMercator};

    fn assert_close(actual: Option<f64>, expected: f64, tol: f64) {
        let v = actual.expect("expected Some(f64)");
        assert!(
            (v - expected).abs() <= tol,
            "expected {expected} ± {tol}, got {v}"
        );
    }

    // -----------------------------------------------------------------------
    // 1. WKT1 GEOGCS: WGS84, NAD83, NAD27 + TOWGS84, non-degree UNIT, PRIMEM
    // -----------------------------------------------------------------------

    #[test]
    fn wkt1_geogcs_wgs84_nad83_nad27_extract_and_validate() {
        let wgs84_wkt = r#"
            GEOGCS["WGS 84",
                DATUM["WGS_1984",
                    SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]],
                    AUTHORITY["EPSG","6326"]],
                PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],
                UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],
                AUTHORITY["EPSG","4326"]]
        "#;
        let root = parse_wkt(wgs84_wkt).unwrap();
        assert_eq!(root.top_level_epsg_code(), Some(4326));
        let p = extract_params_from_wkt_node(&root);
        assert_eq!(p.is_geographic, Some(true));
        assert_eq!(p.datum_name.as_deref(), Some("WGS_1984"));
        assert_eq!(p.datum_epsg, Some(6326));
        assert_eq!(p.ellipsoid_name.as_deref(), Some("WGS 84"));
        assert_eq!(p.ellipsoid, Some((6_378_137.0, 298.257_223_563)));
        assert_close(p.prime_meridian_deg, 0.0, 1e-12);
        assert_eq!(p.towgs84_xyz, None);

        let m4326 = CrsModel::from_epsg(4326).unwrap();
        validate_wkt_against_epsg(wgs84_wkt, 4326, &m4326).unwrap();

        // NAD83 (GRS80 ellipsoid, WGS84-like datum)
        let nad83_wkt = r#"
            GEOGCS["NAD83",
                DATUM["North_American_Datum_1983",
                    SPHEROID["GRS 1980",6378137,298.257222101,AUTHORITY["EPSG","7019"]],
                    AUTHORITY["EPSG","6269"]],
                PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],
                UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],
                AUTHORITY["EPSG","4269"]]
        "#;
        let m4269 = CrsModel::from_epsg(4269).unwrap();
        validate_wkt_against_epsg(nad83_wkt, 4269, &m4269).unwrap();

        // NAD27 with TOWGS84 and Clarke 1866 ellipsoid
        let nad27_wkt = r#"
            GEOGCS["NAD27",
                DATUM["North_American_Datum_1927",
                    SPHEROID["Clarke 1866",6378206.4,294.978698213898,AUTHORITY["EPSG","7008"]],
                    TOWGS84[-8,160,176,0,0,0,0],
                    AUTHORITY["EPSG","6267"]],
                PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],
                UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],
                AUTHORITY["EPSG","4267"]]
        "#;
        let nad27_root = parse_wkt(nad27_wkt).unwrap();
        let nad27_p = extract_params_from_wkt_node(&nad27_root);
        assert_eq!(nad27_p.datum_epsg, Some(6267));
        assert_eq!(nad27_p.towgs84_xyz, Some((-8.0, 160.0, 176.0)));
        assert_eq!(nad27_p.ellipsoid, Some((6_378_206.4, 294.978_698_213_898)));

        let m4267 = CrsModel::from_epsg(4267).unwrap();
        validate_wkt_against_epsg(nad27_wkt, 4267, &m4267).unwrap();

        // NAD27 WKT must be rejected when validated against WGS84 (EPSG:4326)
        let err = validate_wkt_against_epsg(nad27_wkt, 4326, &m4326).unwrap_err();
        assert!(err.contains("NAD27") || err.contains("contradicts"), "{err}");
    }

    #[test]
    fn wkt1_geogcs_towgs84_large_shift_rejected_on_wgs84_but_small_shift_accepted() {
        let m4326 = CrsModel::from_epsg(4326).unwrap();

        let large_shift = r#"
            GEOGCS["WGS 84",
                DATUM["WGS_1984",
                    SPHEROID["WGS 84",6378137,298.257223563],
                    TOWGS84[50,0,0,0,0,0,0]],
                PRIMEM["Greenwich",0],
                UNIT["degree",0.0174532925199433]]
        "#;
        let err = validate_wkt_against_epsg(large_shift, 4326, &m4326).unwrap_err();
        assert!(err.contains("TOWGS84"), "{err}");

        let small_shift = r#"
            GEOGCS["WGS 84",
                DATUM["WGS_1984",
                    SPHEROID["WGS 84",6378137,298.257223563],
                    TOWGS84[0.5,-0.2,1.0,0,0,0,0]],
                PRIMEM["Greenwich",0],
                UNIT["degree",0.0174532925199433]]
        "#;
        validate_wkt_against_epsg(small_shift, 4326, &m4326).unwrap();
    }

    #[test]
    fn wkt1_geogcs_non_degree_unit_and_prime_meridian() {
        // Grads: 1 grad = pi / 200 rad = 0.9 deg. Paris PM = 2.5969213 grads ≈ 2.33722917 deg.
        let grad_rad = std::f64::consts::PI / 200.0;
        let paris_grad_wkt = format!(
            r#"
            GEOGCS["NTF (Paris)",
                DATUM["Nouvelle_Triangulation_Francaise_Paris",
                    SPHEROID["Clarke 1880 (IGN)",6378249.2,293.466021293627]],
                PRIMEM["Paris",2.5969213],
                UNIT["grad",{grad_rad}]]
            "#
        );
        let root = parse_wkt(&paris_grad_wkt).unwrap();
        let p = extract_params_from_wkt_node(&root);
        assert_close(p.prime_meridian_deg, 2.596_921_3 * 0.9, 1e-9);

        // Explicit child ANGLEUNIT on PRIMEM overrides the GEOGCS UNIT (radian = 1.0).
        let explicit_pm_unit_wkt = r#"
            GEOGCS["WGS 84",
                DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],
                PRIMEM["Paris",2.33722917,ANGLEUNIT["degree",0.0174532925199433]],
                UNIT["radian",1.0]]
        "#;
        let root2 = parse_wkt(explicit_pm_unit_wkt).unwrap();
        let p2 = extract_params_from_wkt_node(&root2);
        assert_close(p2.prime_meridian_deg, 2.337_229_17, 1e-6);

        // Non-Greenwich PM rejected on EPSG:4326
        let m4326 = CrsModel::from_epsg(4326).unwrap();
        let err = validate_wkt_against_epsg(explicit_pm_unit_wkt, 4326, &m4326).unwrap_err();
        assert!(err.contains("prime meridian"), "{err}");

        // Non-Greenwich PM allowed on EPSG:2065 (S-JTSK Ferro / Krovak)
        let m2065 = CrsModel::from_epsg(2065).unwrap();
        let krovak_ferro = r#"
            PROJCS["S-JTSK (Ferro) / Krovak",
                GEOGCS["S-JTSK (Ferro)",
                    DATUM["System_Jednotne_Trigonometricke_Site_Katastralni_Ferro",
                        SPHEROID["Bessel 1841",6377397.155,299.1528128]],
                    PRIMEM["Ferro",-17.66666666666667],
                    UNIT["degree",0.0174532925199433]],
                PROJECTION["Krovak"],
                UNIT["metre",1]]
        "#;
        validate_wkt_against_epsg(krovak_ferro, 2065, &m2065).unwrap();
    }

    // -----------------------------------------------------------------------
    // 2. WKT1 PROJCS: Major projection methods, linear units, authority fallback
    // -----------------------------------------------------------------------

    #[test]
    fn wkt1_projcs_transverse_mercator_utm_and_authority_fallback() {
        let m32632 = CrsModel::from_epsg(32632).unwrap();

        // Explicit full UTM 32N
        let utm32n = r#"
            PROJCS["WGS 84 / UTM zone 32N",
                GEOGCS["WGS 84",
                    DATUM["WGS_1984",
                        SPHEROID["WGS 84",6378137,298.257223563],
                        AUTHORITY["EPSG","6326"]],
                    PRIMEM["Greenwich",0],
                    UNIT["degree",0.0174532925199433],
                    AUTHORITY["EPSG","4326"]],
                PROJECTION["Transverse_Mercator"],
                PARAMETER["latitude_of_origin",0],
                PARAMETER["central_meridian",9],
                PARAMETER["scale_factor",0.9996],
                PARAMETER["false_easting",500000],
                PARAMETER["false_northing",0],
                UNIT["metre",1,AUTHORITY["EPSG","9001"]],
                AUTHORITY["EPSG","32632"]]
        "#;
        validate_wkt_against_epsg(utm32n, 32632, &m32632).unwrap();

        // Minimal AUTHORITY-only fallback (no explicit projection/parameters) is accepted
        let minimal = r#"PROJCS["WGS 84 / UTM zone 32N",AUTHORITY["EPSG","32632"]]"#;
        validate_wkt_against_epsg(minimal, 32632, &m32632).unwrap();

        // Contradicting central meridian is rejected even when AUTHORITY says 32632
        let bad_cm = utm32n.replace(
            r#"PARAMETER["central_meridian",9]"#,
            r#"PARAMETER["central_meridian",15]"#,
        );
        let err = validate_wkt_against_epsg(&bad_cm, 32632, &m32632).unwrap_err();
        assert!(err.contains("central meridian"), "{err}");

        // Contradicting scale factor is rejected
        let bad_k0 = utm32n.replace(
            r#"PARAMETER["scale_factor",0.9996]"#,
            r#"PARAMETER["scale_factor",1.0]"#,
        );
        let err = validate_wkt_against_epsg(&bad_k0, 32632, &m32632).unwrap_err();
        assert!(err.contains("scale factor"), "{err}");

        // Contradicting false easting / northing is rejected
        let bad_fe = utm32n.replace(
            r#"PARAMETER["false_easting",500000]"#,
            r#"PARAMETER["false_easting",0]"#,
        );
        let err = validate_wkt_against_epsg(&bad_fe, 32632, &m32632).unwrap_err();
        assert!(err.contains("false easting"), "{err}");

        let bad_fn = utm32n.replace(
            r#"PARAMETER["false_northing",0]"#,
            r#"PARAMETER["false_northing",10000000]"#,
        );
        let err = validate_wkt_against_epsg(&bad_fn, 32632, &m32632).unwrap_err();
        assert!(err.contains("false northing"), "{err}");
    }

    #[test]
    fn wkt1_projcs_web_mercator_and_world_mercator() {
        let m3857 = CrsModel::from_epsg(3857).unwrap();

        // EPSG:3857 allows spherical ellipsoid and both Mercator_1SP / Mercator_Auxiliary_Sphere
        let web_merc_sphere = r#"
            PROJCS["WGS 84 / Pseudo-Mercator",
                GEOGCS["WGS 84",
                    DATUM["WGS_1984",SPHEROID["WGS 84 Sphere",6378137,0]],
                    PRIMEM["Greenwich",0],
                    UNIT["degree",0.0174532925199433]],
                PROJECTION["Mercator_Auxiliary_Sphere"],
                PARAMETER["central_meridian",0],
                PARAMETER["false_easting",0],
                PARAMETER["false_northing",0],
                UNIT["metre",1],
                AUTHORITY["EPSG","3857"]]
        "#;
        validate_wkt_against_epsg(web_merc_sphere, 3857, &m3857).unwrap();

        let web_merc_1sp = web_merc_sphere.replace("Mercator_Auxiliary_Sphere", "Mercator_1SP");
        validate_wkt_against_epsg(&web_merc_1sp, 3857, &m3857).unwrap();

        // World Mercator (EPSG:3395) requires ellipsoidal WGS84 and Mercator (NOT Pseudo-Mercator)
        let m3395 = CrsModel::from_epsg(3395).unwrap();
        let world_merc = r#"
            PROJCS["WGS 84 / World Mercator",
                GEOGCS["WGS 84",
                    DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],
                    PRIMEM["Greenwich",0],
                    UNIT["degree",0.0174532925199433]],
                PROJECTION["Mercator_1SP"],
                PARAMETER["central_meridian",0],
                PARAMETER["scale_factor",1],
                PARAMETER["false_easting",0],
                PARAMETER["false_northing",0],
                UNIT["metre",1],
                AUTHORITY["EPSG","3395"]]
        "#;
        validate_wkt_against_epsg(world_merc, 3395, &m3395).unwrap();

        // Spherical ellipsoid rejected on EPSG:3395
        let err = validate_wkt_against_epsg(web_merc_sphere, 3395, &m3395).unwrap_err();
        assert!(err.contains("ellipsoid"), "{err}");

        // Pseudo-Mercator method rejected on EPSG:3395
        let pseudo_on_3395 =
            world_merc.replace("Mercator_1SP", "Popular Visualisation Pseudo Mercator");
        let err = validate_wkt_against_epsg(&pseudo_on_3395, 3395, &m3395).unwrap_err();
        assert!(err.contains("projection method"), "{err}");
    }

    #[test]
    fn wkt1_projcs_lcc_1sp_and_2sp_and_standard_parallels() {
        // LCC 2SP: EPSG:2154 (RGF93 / Lambert-93: sp1=49, sp2=44, lat0=46.5, lon0=3, fe=700000, fn=6600000)
        let m2154 = CrsModel::from_epsg(2154).unwrap();
        let lcc2sp = r#"
            PROJCS["RGF93 / Lambert-93",
                GEOGCS["RGF93",
                    DATUM["Reseau_Geodesique_Francais_1993",
                        SPHEROID["GRS 1980",6378137,298.257222101]],
                    PRIMEM["Greenwich",0],
                    UNIT["degree",0.0174532925199433]],
                PROJECTION["Lambert_Conformal_Conic_2SP"],
                PARAMETER["standard_parallel_1",49],
                PARAMETER["standard_parallel_2",44],
                PARAMETER["latitude_of_origin",46.5],
                PARAMETER["central_meridian",3],
                PARAMETER["false_easting",700000],
                PARAMETER["false_northing",6600000],
                UNIT["metre",1],
                AUTHORITY["EPSG","2154"]]
        "#;
        validate_wkt_against_epsg(lcc2sp, 2154, &m2154).unwrap();

        // Swapped standard parallel order (44, 49) is also accepted
        let swapped = lcc2sp
            .replace(r#"PARAMETER["standard_parallel_1",49]"#, r#"PARAMETER["standard_parallel_1",44]"#)
            .replace(r#"PARAMETER["standard_parallel_2",44]"#, r#"PARAMETER["standard_parallel_2",49]"#);
        validate_wkt_against_epsg(&swapped, 2154, &m2154).unwrap();

        // Wrong standard parallel is rejected
        let bad_sp = lcc2sp.replace(
            r#"PARAMETER["standard_parallel_2",44]"#,
            r#"PARAMETER["standard_parallel_2",40]"#,
        );
        let err = validate_wkt_against_epsg(&bad_sp, 2154, &m2154).unwrap_err();
        assert!(err.contains("standard parallel"), "{err}");

        // LCC 1SP: EPSG:3448 (JAD2001 / Jamaica Metric Grid)
        let m3448 = CrsModel::from_epsg(3448).unwrap();
        let def3448 = crate::epsg::lookup(3448).unwrap();
        let lcc1sp = format!(
            r#"
            PROJCS["JAD2001 / Jamaica Metric Grid",
                GEOGCS["JAD2001",
                    DATUM["Jamaica_2001",SPHEROID["WGS 84",{},{}]],
                    PRIMEM["Greenwich",0],
                    UNIT["degree",0.0174532925199433]],
                PROJECTION["Lambert_Conformal_Conic_1SP"],
                PARAMETER["latitude_of_origin",{}],
                PARAMETER["central_meridian",{}],
                PARAMETER["scale_factor",{}],
                PARAMETER["false_easting",{}],
                PARAMETER["false_northing",{}],
                UNIT["metre",1],
                AUTHORITY["EPSG","3448"]]
            "#,
            def3448.a, def3448.rf, def3448.p[0], def3448.p[1], def3448.p[2], def3448.p[3], def3448.p[4]
        );
        validate_wkt_against_epsg(&lcc1sp, 3448, &m3448).unwrap();
    }

    #[test]
    fn wkt1_projcs_albers_polar_oblique_laea_eqc_cea_equal_earth_hom_somerc() {
        // Albers Equal Area (EPSG:5070)
        let m5070 = CrsModel::from_epsg(5070).unwrap();
        let albers = r#"
            PROJCS["NAD83 / Conus Albers",
                GEOGCS["NAD83",
                    DATUM["North_American_Datum_1983",SPHEROID["GRS 1980",6378137,298.257222101]],
                    PRIMEM["Greenwich",0],
                    UNIT["degree",0.0174532925199433]],
                PROJECTION["Albers_Conic_Equal_Area"],
                PARAMETER["standard_parallel_1",29.5],
                PARAMETER["standard_parallel_2",45.5],
                PARAMETER["latitude_of_center",23],
                PARAMETER["longitude_of_center",-96],
                PARAMETER["false_easting",0],
                PARAMETER["false_northing",0],
                UNIT["metre",1],
                AUTHORITY["EPSG","5070"]]
        "#;
        validate_wkt_against_epsg(albers, 5070, &m5070).unwrap();

        // Polar Stereographic North (EPSG:3413) — accepts lat_ts=70 in latitude_of_origin
        let m3413 = CrsModel::from_epsg(3413).unwrap();
        let polar_n = r#"
            PROJCS["WGS 84 / NSIDC Sea Ice Polar Stereographic North",
                GEOGCS["WGS 84",
                    DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],
                    PRIMEM["Greenwich",0],
                    UNIT["degree",0.0174532925199433]],
                PROJECTION["Polar_Stereographic"],
                PARAMETER["latitude_of_origin",70],
                PARAMETER["central_meridian",-45],
                PARAMETER["false_easting",0],
                PARAMETER["false_northing",0],
                UNIT["metre",1],
                AUTHORITY["EPSG","3413"]]
        "#;
        validate_wkt_against_epsg(polar_n, 3413, &m3413).unwrap();

        // Wrong hemisphere on Polar Stereographic South (EPSG:3031) is rejected
        let m3031 = CrsModel::from_epsg(3031).unwrap();
        let polar_wrong_hemi = polar_n
            .replace(r#"PARAMETER["central_meridian",-45]"#, r#"PARAMETER["central_meridian",0]"#)
            .replace(r#"PARAMETER["latitude_of_origin",70]"#, r#"PARAMETER["latitude_of_origin",71]"#);
        let err = validate_wkt_against_epsg(&polar_wrong_hemi, 3031, &m3031).unwrap_err();
        assert!(err.contains("hemisphere"), "{err}");

        // Oblique Stereographic (EPSG:28992 Amersfoort / RD New)
        let m28992 = CrsModel::from_epsg(28992).unwrap();
        let rd_new = r#"
            PROJCS["Amersfoort / RD New",
                GEOGCS["Amersfoort",
                    DATUM["Amersfoort",
                        SPHEROID["Bessel 1841",6377397.155,299.1528128],
                        AUTHORITY["EPSG","6289"]],
                    PRIMEM["Greenwich",0],
                    UNIT["degree",0.0174532925199433]],
                PROJECTION["Oblique_Stereographic"],
                PARAMETER["latitude_of_origin",52.1561605555556],
                PARAMETER["central_meridian",5.38763888888889],
                PARAMETER["scale_factor",0.9999079],
                PARAMETER["false_easting",155000],
                PARAMETER["false_northing",463000],
                UNIT["metre",1],
                AUTHORITY["EPSG","28992"]]
        "#;
        validate_wkt_against_epsg(rd_new, 28992, &m28992).unwrap();

        // LAEA (EPSG:3035 ETRS89 / LAEA Europe)
        let m3035 = CrsModel::from_epsg(3035).unwrap();
        let laea = r#"
            PROJCS["ETRS89 / LAEA Europe",
                GEOGCS["ETRS89",
                    DATUM["European_Terrestrial_Reference_System_1989",
                        SPHEROID["GRS 1980",6378137,298.257222101]],
                    PRIMEM["Greenwich",0],
                    UNIT["degree",0.0174532925199433]],
                PROJECTION["Lambert_Azimuthal_Equal_Area"],
                PARAMETER["latitude_of_center",52],
                PARAMETER["longitude_of_center",10],
                PARAMETER["false_easting",4321000],
                PARAMETER["false_northing",3210000],
                UNIT["metre",1],
                AUTHORITY["EPSG","3035"]]
        "#;
        validate_wkt_against_epsg(laea, 3035, &m3035).unwrap();

        // Equirectangular / Plate Carree (EPSG:32662)
        let m32662 = CrsModel::from_epsg(32662).unwrap();
        let eqc = r#"
            PROJCS["WGS 84 / Plate Carree",
                GEOGCS["WGS 84",
                    DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],
                    PRIMEM["Greenwich",0],
                    UNIT["degree",0.0174532925199433]],
                PROJECTION["Equirectangular"],
                PARAMETER["latitude_of_origin",0],
                PARAMETER["central_meridian",0],
                PARAMETER["false_easting",0],
                PARAMETER["false_northing",0],
                UNIT["metre",1],
                AUTHORITY["EPSG","32662"]]
        "#;
        validate_wkt_against_epsg(eqc, 32662, &m32662).unwrap();

        // Cylindrical Equal Area (EPSG:6933)
        let m6933 = CrsModel::from_epsg(6933).unwrap();
        let cea = r#"
            PROJCS["WGS 84 / NSIDC EASE-Grid 2.0 Global",
                GEOGCS["WGS 84",
                    DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],
                    PRIMEM["Greenwich",0],
                    UNIT["degree",0.0174532925199433]],
                PROJECTION["Cylindrical_Equal_Area"],
                PARAMETER["central_meridian",0],
                PARAMETER["false_easting",0],
                PARAMETER["false_northing",0],
                UNIT["metre",1],
                AUTHORITY["EPSG","6933"]]
        "#;
        validate_wkt_against_epsg(cea, 6933, &m6933).unwrap();

        // Equal Earth (EPSG:8857)
        let m8857 = CrsModel::from_epsg(8857).unwrap();
        let eqearth = r#"
            PROJCS["WGS 84 / Equal Earth Greenwich",
                GEOGCS["WGS 84",
                    DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],
                    PRIMEM["Greenwich",0],
                    UNIT["degree",0.0174532925199433]],
                PROJECTION["Equal_Earth"],
                PARAMETER["central_meridian",0],
                PARAMETER["false_easting",0],
                PARAMETER["false_northing",0],
                UNIT["metre",1],
                AUTHORITY["EPSG","8857"]]
        "#;
        validate_wkt_against_epsg(eqearth, 8857, &m8857).unwrap();

        // Hotine Oblique Mercator (EPSG:3375)
        let m3375 = CrsModel::from_epsg(3375).unwrap();
        let def3375 = crate::epsg::lookup(3375).unwrap();
        let hom = format!(
            r#"
            PROJCS["GDM2000 / Peninsula RSO",
                GEOGCS["GDM2000",
                    DATUM["Geodetic_Datum_of_Malaysia_2000",SPHEROID["GRS 1980",{},{}]],
                    PRIMEM["Greenwich",0],
                    UNIT["degree",0.0174532925199433]],
                PROJECTION["Hotine_Oblique_Mercator"],
                PARAMETER["latitude_of_center",{}],
                PARAMETER["longitude_of_center",{}],
                PARAMETER["scale_factor",{}],
                PARAMETER["false_easting",{}],
                PARAMETER["false_northing",{}],
                UNIT["metre",1],
                AUTHORITY["EPSG","3375"]]
            "#,
            def3375.a, def3375.rf, def3375.p[0], def3375.p[1], def3375.p[4], def3375.p[5], def3375.p[6]
        );
        validate_wkt_against_epsg(&hom, 3375, &m3375).unwrap();

        // Swiss Oblique Cylindrical (EPSG:2056)
        let m2056 = CrsModel::from_epsg(2056).unwrap();
        let somerc = r#"
            PROJCS["CH1903+ / LV95",
                GEOGCS["CH1903+",
                    DATUM["CH1903+",SPHEROID["Bessel 1841",6377397.155,299.1528128]],
                    PRIMEM["Greenwich",0],
                    UNIT["degree",0.0174532925199433]],
                PROJECTION["Hotine_Oblique_Mercator_Azimuth_Center"],
                UNIT["metre",1],
                AUTHORITY["EPSG","2056"]]
        "#;
        validate_wkt_against_epsg(somerc, 2056, &m2056).unwrap();

        // Sinusoidal & Geostationary via validate_wkt_against_model
        let sinu_model = CrsModel::Sinusoidal(Sinusoidal::new(Ellipsoid::WGS84, 0.0, 0.0, 0.0));
        let sinu_wkt = r#"
            PROJCS["World Sinusoidal",
                GEOGCS["WGS 84",
                    DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],
                    PRIMEM["Greenwich",0],
                    UNIT["degree",0.0174532925199433]],
                PROJECTION["Sinusoidal"],
                PARAMETER["central_meridian",0],
                PARAMETER["false_easting",0],
                PARAMETER["false_northing",0],
                UNIT["metre",1]]
        "#;
        validate_wkt_against_model(sinu_wkt, "CF:sinusoidal", &sinu_model).unwrap();

        let geos_model = CrsModel::Geostationary(Geostationary::new(
            Ellipsoid::WGS84,
            -75.0,
            35_786_023.0,
            SweepAxis::X,
            0.0,
            0.0,
        ));
        let geos_wkt = r#"
            PROJCS["GOES-East Geostationary",
                GEOGCS["WGS 84",
                    DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],
                    PRIMEM["Greenwich",0],
                    UNIT["degree",0.0174532925199433]],
                PROJECTION["Geostationary_Satellite"],
                UNIT["metre",1]]
        "#;
        validate_wkt_against_model(geos_wkt, "CF:geostationary", &geos_model).unwrap();
    }

    #[test]
    fn wkt1_projcs_linear_units_metre_us_ft_intl_ft_and_km() {
        // US Survey Foot: EPSG:2229 (NAD83 / California zone 5 ftUS)
        let m2229 = CrsModel::from_epsg(2229).unwrap();
        let def2229 = crate::epsg::lookup(2229).unwrap();
        let us_ft = unit_metres(def2229.unit);
        assert!((us_ft - 0.304_800_609_601_219_2).abs() < 1e-12);
        let wkt_us_ft = format!(
            r#"
            PROJCS["NAD83 / California zone 5 (ftUS)",
                GEOGCS["NAD83",
                    DATUM["North_American_Datum_1983",SPHEROID["GRS 1980",{},{}]],
                    PRIMEM["Greenwich",0],
                    UNIT["degree",0.0174532925199433]],
                PROJECTION["Lambert_Conformal_Conic_2SP"],
                PARAMETER["standard_parallel_1",{}],
                PARAMETER["standard_parallel_2",{}],
                PARAMETER["latitude_of_origin",{}],
                PARAMETER["central_meridian",{}],
                PARAMETER["false_easting",{}],
                PARAMETER["false_northing",{}],
                UNIT["US survey foot",0.3048006096012192,AUTHORITY["EPSG","9003"]],
                AUTHORITY["EPSG","2229"]]
            "#,
            def2229.a,
            def2229.rf,
            def2229.p[0],
            def2229.p[1],
            def2229.p[2],
            def2229.p[3],
            def2229.p[4],
            def2229.p[5]
        );
        validate_wkt_against_epsg(&wkt_us_ft, 2229, &m2229).unwrap();

        // Substituting international foot (0.3048) fails because 0.3048 differs by ~2e-6 > 1e-6
        let wrong_ft = wkt_us_ft.replace("0.3048006096012192", "0.3048");
        let err = validate_wkt_against_epsg(&wrong_ft, 2229, &m2229).unwrap_err();
        assert!(err.contains("linear unit"), "{err}");

        // International Foot: EPSG:2992 (NAD83 / Oregon GIC Lambert ft)
        let m2992 = CrsModel::from_epsg(2992).unwrap();
        let def2992 = crate::epsg::lookup(2992).unwrap();
        let wkt_intl_ft = format!(
            r#"
            PROJCS["NAD83 / Oregon GIC Lambert (ft)",
                GEOGCS["NAD83",
                    DATUM["North_American_Datum_1983",SPHEROID["GRS 1980",{},{}]],
                    PRIMEM["Greenwich",0],
                    UNIT["degree",0.0174532925199433]],
                PROJECTION["Lambert_Conformal_Conic_2SP"],
                PARAMETER["standard_parallel_1",{}],
                PARAMETER["standard_parallel_2",{}],
                PARAMETER["latitude_of_origin",{}],
                PARAMETER["central_meridian",{}],
                PARAMETER["false_easting",{}],
                PARAMETER["false_northing",{}],
                UNIT["foot",0.3048,AUTHORITY["EPSG","9002"]],
                AUTHORITY["EPSG","2992"]]
            "#,
            def2992.a,
            def2992.rf,
            def2992.p[0],
            def2992.p[1],
            def2992.p[2],
            def2992.p[3],
            def2992.p[4],
            def2992.p[5]
        );
        validate_wkt_against_epsg(&wkt_intl_ft, 2992, &m2992).unwrap();

        // Kilometres (1000.0 m) on a custom TM model
        let mut tm_km = TransverseMercator::new(Ellipsoid::WGS84, 9.0, 0.0, 0.9996, 500.0, 0.0);
        tm_km.unit = 1000.0;
        let model_km = CrsModel::TransverseMercator(tm_km);
        let wkt_km = r#"
            PROJCS["UTM 32N km",
                GEOGCS["WGS 84",
                    DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],
                    PRIMEM["Greenwich",0],
                    UNIT["degree",0.0174532925199433]],
                PROJECTION["Transverse_Mercator"],
                PARAMETER["central_meridian",9],
                PARAMETER["scale_factor",0.9996],
                PARAMETER["false_easting",500],
                PARAMETER["false_northing",0],
                UNIT["kilometre",1000]]
        "#;
        let root_km = parse_wkt(wkt_km).unwrap();
        let p_km = extract_params_from_wkt_node(&root_km);
        assert_close(p_km.linear_unit_m, 1000.0, 1e-9);
        assert_close(p_km.false_easting_m, 500_000.0, 1e-6);
        validate_wkt_against_model(wkt_km, "custom:tm_km", &model_km).unwrap();
    }

    // -----------------------------------------------------------------------
    // 3. WKT2: PROJCRS, GEOGCRS, BOUNDCRS, ID, PARAMETER, LENGTHUNIT, ANGLEUNIT
    // -----------------------------------------------------------------------

    #[test]
    fn wkt2_geogcrs_projcrs_and_boundcrs() {
        // WKT2 GEOGCRS with ENSEMBLE, ELLIPSOID + LENGTHUNIT[kilometre], ANGLEUNIT, ID
        let geogcrs = r#"
            GEOGCRS["WGS 84",
                ENSEMBLE["World Geodetic System 1984 ensemble",
                    ELLIPSOID["WGS 84",6378.137,298.257223563,LENGTHUNIT["kilometre",1000]],
                    ID["EPSG",6326]],
                PRIMEM["Greenwich",0,ANGLEUNIT["degree",0.0174532925199433]],
                CS[ellipsoidal,2],
                AXIS["geodetic latitude (Lat)",north,ORDER[1],ANGLEUNIT["degree",0.0174532925199433]],
                AXIS["geodetic longitude (Lon)",east,ORDER[2],ANGLEUNIT["degree",0.0174532925199433]],
                ID["EPSG",4326]]
        "#;
        let root = parse_wkt(geogcrs).unwrap();
        assert_eq!(root.top_level_epsg_code(), Some(4326));
        let p = extract_params_from_wkt_node(&root);
        assert_eq!(p.is_geographic, Some(true));
        assert_eq!(p.datum_epsg, Some(6326));
        assert_close(p.ellipsoid.map(|e| e.0), 6_378_137.0, 1e-6);
        assert_close(p.ellipsoid.map(|e| e.1), 298.257_223_563, 1e-9);
        validate_wkt_against_epsg(geogcrs, 4326, &CrsModel::from_epsg(4326).unwrap()).unwrap();

        // WKT2 PROJCRS with BASEGEOGCRS, CONVERSION + METHOD + PARAMETER (with explicit units),
        // and LENGTHUNIT nested inside AXIS (no direct LENGTHUNIT child on PROJCRS)
        let projcrs = r#"
            PROJCRS["WGS 84 / UTM zone 32N",
                BASEGEOGCRS["WGS 84",
                    DATUM["World Geodetic System 1984",
                        ELLIPSOID["WGS 84",6378137,298.257223563,LENGTHUNIT["metre",1]]],
                    PRIMEM["Greenwich",0,ANGLEUNIT["degree",0.0174532925199433]],
                    ID["EPSG",4326]],
                CONVERSION["UTM zone 32N",
                    METHOD["Transverse Mercator",ID["EPSG",9807]],
                    PARAMETER["Latitude of natural origin",0,ANGLEUNIT["degree",0.0174532925199433]],
                    PARAMETER["Longitude of natural origin",9,ANGLEUNIT["degree",0.0174532925199433]],
                    PARAMETER["Scale factor at natural origin",0.9996,SCALEUNIT["unity",1]],
                    PARAMETER["False easting",500,LENGTHUNIT["kilometre",1000]],
                    PARAMETER["False northing",0,LENGTHUNIT["metre",1]]],
                CS[Cartesian,2],
                AXIS["(E)",east,ORDER[1],LENGTHUNIT["metre",1]],
                AXIS["(N)",north,ORDER[2],LENGTHUNIT["metre",1]],
                USAGE[SCOPE["Navigation and medium accuracy spatial referencing."],
                    AREA["Between 6°E and 12°E, northern hemisphere."],
                    BBOX[0,6,84,12]],
                ID["EPSG",32632]]
        "#;
        let proot = parse_wkt(projcrs).unwrap();
        assert_eq!(proot.top_level_epsg_code(), Some(32632));
        let pp = extract_params_from_wkt_node(&proot);
        assert_eq!(pp.is_geographic, Some(false));
        assert_eq!(pp.base_geog_epsg, Some(4326));
        assert_eq!(pp.projection_method.as_deref(), Some("Transverse Mercator"));
        assert_close(pp.lon0_deg, 9.0, 1e-9);
        assert_close(pp.lat0_deg, 0.0, 1e-9);
        assert_close(pp.k0, 0.9996, 1e-12);
        assert_close(pp.false_easting_m, 500_000.0, 1e-6);
        assert_close(pp.false_northing_m, 0.0, 1e-6);
        assert_close(pp.linear_unit_m, 1.0, 1e-12);
        validate_wkt_against_epsg(projcrs, 32632, &CrsModel::from_epsg(32632).unwrap()).unwrap();

        // WKT2 BOUNDCRS parses cleanly and does not trigger false validation errors
        let boundcrs = r#"
            BOUNDCRS[
                SOURCECRS[
                    GEOGCRS["NAD27",
                        DATUM["North American Datum 1927",
                            ELLIPSOID["Clarke 1866",6378206.4,294.978698213898,LENGTHUNIT["metre",1]]],
                        CS[ellipsoidal,2],
                        AXIS["latitude",north,ORDER[1],ANGLEUNIT["degree",0.0174532925199433]],
                        AXIS["longitude",east,ORDER[2],ANGLEUNIT["degree",0.0174532925199433]],
                        ID["EPSG",4267]]],
                TARGETCRS[
                    GEOGCRS["WGS 84",
                        DATUM["World Geodetic System 1984",
                            ELLIPSOID["WGS 84",6378137,298.257223563,LENGTHUNIT["metre",1]]],
                        CS[ellipsoidal,2],
                        AXIS["latitude",north,ORDER[1],ANGLEUNIT["degree",0.0174532925199433]],
                        AXIS["longitude",east,ORDER[2],ANGLEUNIT["degree",0.0174532925199433]],
                        ID["EPSG",4326]]],
                ABRIDGEDTRANSFORMATION["NAD27 to WGS 84",
                    METHOD["Geocentric translations (geog2D domain)",ID["EPSG",9603]],
                    PARAMETER["X-axis translation",-8,LENGTHUNIT["metre",1]],
                    PARAMETER["Y-axis translation",160,LENGTHUNIT["metre",1]],
                    PARAMETER["Z-axis translation",176,LENGTHUNIT["metre",1]]]]
        "#;
        let broot = parse_wkt(boundcrs).unwrap();
        assert_eq!(broot.keyword, "BOUNDCRS");
        assert_eq!(
            extract_params_from_wkt_node(&broot),
            DeclaredCrsParams::default()
        );
        validate_wkt_against_epsg(boundcrs, 4267, &CrsModel::from_epsg(4267).unwrap()).unwrap();
    }

    #[test]
    fn wkt2_angleunit_override_on_conversion_parameter() {
        // 10 grads = 9 degrees
        let grad_rad = std::f64::consts::PI / 200.0;
        let wkt = format!(
            r#"
            PROJECTEDCRS["UTM 32N grad param",
                BASEGEOGCRS["WGS 84",ID["EPSG",4326]],
                CONVERSION["UTM 32N",
                    METHOD["Transverse Mercator"],
                    PARAMETER["Longitude of natural origin",10,ANGLEUNIT["grad",{grad_rad}]]],
                CS[Cartesian,2,LENGTHUNIT["metre",1]]]
            "#
        );
        let root = parse_wkt(&wkt).unwrap();
        let p = extract_params_from_wkt_node(&root);
        assert_close(p.lon0_deg, 9.0, 1e-9);
        assert_close(p.linear_unit_m, 1.0, 1e-12);
        validate_wkt_against_epsg(&wkt, 32632, &CrsModel::from_epsg(32632).unwrap()).unwrap();
    }

    // -----------------------------------------------------------------------
    // 4. Edge cases, malformed inputs, case-insensitivity, extra nodes, NaN
    // -----------------------------------------------------------------------

    #[test]
    fn parse_wkt_rejects_empty_whitespace_unbalanced_and_malformed_inputs() {
        for bad in [
            "",
            "   \t\r\n  ",
            "GEOGCS",
            "GEOGCS[",
            r#"GEOGCS["WGS 84""#,
            r#"GEOGCS["WGS 84"]]"#,
            r#"GEOGCS["WGS 84")"#,
            r#"GEOGCS("WGS 84"]"#,
            r#"GEOGCS["unterminated]"#,
            r#"GEOGCS["unterminated escape\"#,
            r#"GEOGCS["WGS 84",]"#,
            r#"GEOGCS["A" "B"]"#,
            r#"GEOGCS["WGS 84"] trailing"#,
            r#"GEOGCS["A"] GEOGCS["B"]"#,
            r#"PROJCS["X", GEOGCS["Y"]"#,
            r#"UNKNOWN_CRS["X"]"#,
            r#"UNIT["metre",1]"#,
            r#"DATUM["WGS_1984"]"#,
            r#"GEOGCS[12.3[4]]"#,
            r#"GEOGCS[foo"bar"]"#,
        ] {
            assert!(
                parse_wkt(bad).is_err(),
                "expected parse_wkt to reject malformed input: {bad:?}"
            );
        }

        // Excessive nesting (> MAX_WKT_DEPTH) is rejected cleanly without overflowing the stack
        let mut deep = String::new();
        for _ in 0..=MAX_WKT_DEPTH + 2 {
            deep.push_str("PROJCS[");
        }
        deep.push_str("\"x\"");
        for _ in 0..=MAX_WKT_DEPTH + 2 {
            deep.push(']');
        }
        assert!(parse_wkt(&deep).is_err());
    }

    #[test]
    fn parse_wkt_handles_case_insensitivity_parens_escapes_and_extra_nodes() {
        // Mixed-case keywords, legacy parentheses syntax, escaped quotes ("" and \"),
        // non-ASCII UTF-8 text, and extra WKT2 REMARK / EXTENSION nodes.
        let wkt = r#"
            projcs ( "WGS 84 ""UTM"" \"32N\" — Zürich" ,
                geogcs ( "WGS 84",
                    datum ( "WGS_1984",
                        spheroid ( "WGS 84", 6378137, 298.257223563 ),
                        authority ( "epsg", "6326" ) ),
                    primem ( "Greenwich", 0 ),
                    unit ( "degree", 0.0174532925199433 ) ),
                projection ( "transverse_mercator" ),
                parameter ( "CENTRAL_MERIDIAN", 9 ),
                parameter ( "Scale_Factor", 0.9996 ),
                parameter ( "False_Easting", 500000 ),
                parameter ( "False_Northing", 0 ),
                unit ( "metre", 1 ),
                remark ( "nested comment / metadata note" ),
                extension ( "custom_tag", 42, nested_extra ( "ignored" ) ),
                id ( "epsg", 32632 ) )
        "#;
        let root = parse_wkt(wkt).unwrap();
        assert_eq!(root.top_level_epsg_code(), Some(32632));
        assert_eq!(root.first_str(), Some("WGS 84 \"UTM\" \"32N\" — Zürich"));
        let p = extract_params_from_wkt_node(&root);
        assert_eq!(p.is_geographic, Some(false));
        assert_close(p.lon0_deg, 9.0, 1e-12);
        assert_close(p.k0, 0.9996, 1e-12);
        assert_close(p.false_easting_m, 500_000.0, 1e-9);
        assert_close(p.linear_unit_m, 1.0, 1e-12);
        validate_wkt_against_epsg(wkt, 32632, &CrsModel::from_epsg(32632).unwrap()).unwrap();

        // Empty argument list is syntactically valid for a recognized root keyword
        let empty_args = parse_wkt("GEOGCS[]").unwrap();
        assert_eq!(empty_args.first_str(), None);
        assert_eq!(empty_args.top_level_epsg_code(), None);
    }

    #[test]
    fn non_numeric_and_non_finite_parameter_values_are_ignored() {
        let wkt = r#"
            PROJCS["Weird params",
                GEOGCS["WGS 84",
                    DATUM["WGS_1984",
                        SPHEROID["WGS 84",NaN,inf],
                        TOWGS84[NaN,0,0,0,0,0,0]],
                    PRIMEM["Greenwich",not_a_number],
                    UNIT["degree",NaN]],
                PROJECTION["Transverse_Mercator"],
                PARAMETER["central_meridian",NaN],
                PARAMETER["latitude_of_origin",Infinity],
                PARAMETER["scale_factor",-inf],
                PARAMETER["standard_parallel_1","quoted_not_atom"],
                PARAMETER["false_easting",abc],
                PARAMETER["false_northing"],
                PARAMETER[123, 456],
                UNIT["metre",NaN]]
        "#;
        let root = parse_wkt(wkt).unwrap();
        let p = extract_params_from_wkt_node(&root);
        assert_eq!(p.ellipsoid, None);
        assert_eq!(p.towgs84_xyz, None);
        assert_eq!(p.prime_meridian_deg, None);
        assert_eq!(p.lon0_deg, None);
        assert_eq!(p.lat0_deg, None);
        assert_eq!(p.k0, None);
        assert_eq!(p.std_parallel_1_deg, None);
        assert_eq!(p.false_easting_m, None);
        assert_eq!(p.false_northing_m, None);
        assert_eq!(p.linear_unit_m, None);
    }

    #[test]
    fn unknown_projection_method_and_kind_and_datum_mismatches_are_rejected() {
        let m32632 = CrsModel::from_epsg(32632).unwrap();
        let m4326 = CrsModel::from_epsg(4326).unwrap();

        // Unknown projection method fails validation against a known projected EPSG
        let unknown_proj = r#"
            PROJCS["Custom",
                PROJECTION["Van_der_Grinten_I"],
                UNIT["metre",1]]
        "#;
        let err = validate_wkt_against_epsg(unknown_proj, 32632, &m32632).unwrap_err();
        assert!(err.contains("projection method"), "{err}");

        // Geographic WKT against projected EPSG
        let geo_wkt = r#"GEOGCS["WGS 84"]"#;
        let err = validate_wkt_against_epsg(geo_wkt, 32632, &m32632).unwrap_err();
        assert!(err.contains("geographic CRS"), "{err}");

        // Projected WKT against geographic EPSG
        let proj_wkt = r#"PROJCS["WGS 84 / UTM zone 32N"]"#;
        let err = validate_wkt_against_epsg(proj_wkt, 4326, &m4326).unwrap_err();
        assert!(err.contains("projected CRS"), "{err}");

        // Contradicting base geographic CRS EPSG (ED50 4230 on WGS84 UTM 32632)
        let bad_base = r#"
            PROJCS["UTM 32N",
                GEOGCS["ED50",AUTHORITY["EPSG","4230"]],
                PROJECTION["Transverse_Mercator"],
                UNIT["metre",1]]
        "#;
        let err = validate_wkt_against_epsg(bad_base, 32632, &m32632).unwrap_err();
        assert!(err.contains("ED50") || err.contains("4230"), "{err}");

        // Contradicting datum EPSG on a shifted CRS (OSGB36 datum 6277 on NAD27 4267)
        let m4267 = CrsModel::from_epsg(4267).unwrap();
        let params = DeclaredCrsParams {
            is_geographic: Some(true),
            datum_epsg: Some(6277),
            ..DeclaredCrsParams::default()
        };
        let err = validate_crs_params_against_epsg(4267, &m4267, &params).unwrap_err();
        assert!(err.contains("6277") && err.contains("NAD27"), "{err}");
    }

    #[test]
    fn top_level_epsg_code_filters_inner_components_and_picks_last_valid_epsg() {
        // Inner-only component codes (6326, 7030, 8901, 9001, 9002, 9003, 9102, 9122) are ignored
        // by top_level_epsg_code, while epsg_code returns them.
        for inner in [6326_u16, 7030, 8901, 9001, 9002, 9003, 9102, 9122] {
            let wkt = format!(r#"GEOGCS["X",AUTHORITY["EPSG","{inner}"]]"#);
            let node = parse_wkt(&wkt).unwrap();
            assert_eq!(node.epsg_code(), Some(inner));
            assert_eq!(node.top_level_epsg_code(), None);
        }

        // Non-EPSG authorities and zero/invalid codes are skipped; last valid EPSG wins
        let wkt = r#"
            PROJCS["X",
                AUTHORITY["ESRI","102100"],
                AUTHORITY["EPSG","0"],
                AUTHORITY["EPSG","abc"],
                ID["EPSG",32632],
                AUTHORITY["OGC","CRS84"],
                AUTHORITY["EPSG","3857"]]
        "#;
        let node = parse_wkt(wkt).unwrap();
        assert_eq!(node.top_level_epsg_code(), Some(3857));
    }

    #[test]
    fn helper_functions_normalize_angular_diff_and_classifications() {
        assert_eq!(normalize_label("  NAD_83 / UTM-zone  32N! "), "nad 83 utm zone 32n");
        assert_eq!(normalize_label("---"), "");

        // Angular difference wraps across ±180°
        assert!((angular_diff_deg(179.0, -179.0) - 2.0).abs() < 1e-12);
        assert!((angular_diff_deg(-180.0, 180.0) - 0.0).abs() < 1e-12);
        assert!((angular_diff_deg(360.0, 0.0) - 0.0).abs() < 1e-12);
        assert!((angular_diff_deg(-10.0, 10.0) - 20.0).abs() < 1e-12);

        // Datum name classification precedence (specific vintages before generic)
        assert_eq!(
            classify_datum_name("European_Datum_1950_1977"),
            Some(DeclaredDatum::OtherNonWgs84 {
                label: "ED50(1977)".into(),
                epsg: Some(6154),
            })
        );
        assert_eq!(
            classify_datum_name("European Datum 1950"),
            Some(DeclaredDatum::OtherNonWgs84 {
                label: "ED50".into(),
                epsg: Some(6230),
            })
        );
        assert_eq!(
            classify_datum_name("Pulkovo 1942(58)"),
            Some(DeclaredDatum::OtherNonWgs84 {
                label: "Pulkovo 1942(58)".into(),
                epsg: Some(6179),
            })
        );
        assert_eq!(
            classify_datum_name("North_American_Datum_1927"),
            Some(DeclaredDatum::Known(ExpectedDatum::Nad27))
        );
        assert_eq!(
            classify_datum_name("WGS_1984"),
            Some(DeclaredDatum::Known(ExpectedDatum::Wgs84Like))
        );
        assert_eq!(classify_datum_name("Unrecognized Custom Datum"), None);

        // Projection method classification
        assert_eq!(
            classify_projection_method("Popular Visualisation Pseudo Mercator"),
            DeclaredMethod::PseudoMercator
        );
        assert_eq!(
            classify_projection_method("tmerc"),
            DeclaredMethod::TransverseMercator
        );
        assert_eq!(
            classify_projection_method("Mercator (variant A)"),
            DeclaredMethod::Mercator
        );
        assert_eq!(
            classify_projection_method("Lambert Conic Conformal (2SP)"),
            DeclaredMethod::LambertConformalConic
        );
        assert_eq!(
            classify_projection_method("Albers Equal Area"),
            DeclaredMethod::Albers
        );
        assert_eq!(
            classify_projection_method("Polar_Stereographic"),
            DeclaredMethod::PolarStereographic
        );
        assert_eq!(
            classify_projection_method("Oblique_Stereographic"),
            DeclaredMethod::ObliqueStereographic
        );
        assert_eq!(
            classify_projection_method("Lambert Azimuthal Equal Area"),
            DeclaredMethod::Laea
        );
        assert_eq!(
            classify_projection_method("Sinusoidal"),
            DeclaredMethod::Sinusoidal
        );
        assert_eq!(
            classify_projection_method("Plate_Carree"),
            DeclaredMethod::Equirectangular
        );
        assert_eq!(
            classify_projection_method("Equidistant_Cylindrical"),
            DeclaredMethod::Equirectangular
        );
        assert_eq!(
            classify_projection_method("Laborde_Madagascar"),
            DeclaredMethod::HotineObliqueMercator
        );
        assert_eq!(
            classify_projection_method("Swiss_Oblique_Cylindrical"),
            DeclaredMethod::SwissObliqueMercator
        );
        assert_eq!(classify_projection_method("Krovak"), DeclaredMethod::Krovak);
        assert_eq!(
            classify_projection_method("Geostationary_Satellite"),
            DeclaredMethod::Geostationary
        );
        assert_eq!(
            classify_projection_method("Mollweide"),
            DeclaredMethod::Mollweide
        );
        assert_eq!(
            classify_projection_method("Robinson"),
            DeclaredMethod::Other
        );
    }

    #[test]
    fn validate_wkt_against_model_with_explicit_sphere_ellipsoid() {
        let gfs_sphere_wkt = concat!(
            r#"GEOGCRS["unknown",DATUM["unknown","#,
            r#"ELLIPSOID["unknown",6371229,0,LENGTHUNIT["metre",1]]],"#,
            r#"CS[ellipsoidal,2],AXIS["lon",east,ORDER[1]],AXIS["lat",north,ORDER[2]]]"#,
        );
        let clarke_wkt = concat!(
            r#"GEOGCRS["unknown",DATUM["unknown","#,
            r#"ELLIPSOID["Clarke 1866",6378206.4,294.978698213898,LENGTHUNIT["metre",1]]],"#,
            r#"CS[ellipsoidal,2],AXIS["lon",east,ORDER[1]],AXIS["lat",north,ORDER[2]]]"#,
        );

        // Matching explicit sphere ellipsoid succeeds
        validate_wkt_against_model_with_ellipsoid(
            gfs_sphere_wkt,
            "EPSG:4326",
            &CrsModel::Geographic,
            Some(Ellipsoid::sphere(6_371_229.0)),
        )
        .expect("matching explicit sphere ellipsoid should succeed");

        // Explicit WGS84 rejects sphere WKT
        let err = validate_wkt_against_model_with_ellipsoid(
            gfs_sphere_wkt,
            "EPSG:4326",
            &CrsModel::Geographic,
            Some(Ellipsoid::WGS84),
        )
        .unwrap_err();
        assert!(err.contains("ellipsoid"), "{err}");

        // Explicit sphere rejects Clarke 1866 WKT
        let err = validate_wkt_against_model_with_ellipsoid(
            clarke_wkt,
            "EPSG:4326",
            &CrsModel::Geographic,
            Some(Ellipsoid::sphere(6_371_229.0)),
        )
        .unwrap_err();
        assert!(err.contains("ellipsoid"), "{err}");

        // Omitted ellipsoid on Geographic accepts Earth sphere, rejects Clarke 1866
        validate_wkt_against_model_with_ellipsoid(
            gfs_sphere_wkt,
            "EPSG:4326",
            &CrsModel::Geographic,
            None,
        )
        .expect("Earth sphere should be accepted when ellipsoid is omitted on Geographic");
        let err = validate_wkt_against_model_with_ellipsoid(
            clarke_wkt,
            "EPSG:4326",
            &CrsModel::Geographic,
            None,
        )
        .unwrap_err();
        assert!(err.contains("ellipsoid"), "{err}");

        // Explicit EPSG:4326 validation STILL rejects sphere WKT
        let epsg_err = validate_wkt_against_epsg(gfs_sphere_wkt, 4326, &CrsModel::Geographic)
            .unwrap_err();
        assert!(epsg_err.contains("ellipsoid"), "{epsg_err}");
    }
}
