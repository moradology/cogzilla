//! WKT1 / WKT2 parameter extraction and consistency validation against EPSG definitions (#1267).
//!
//! When a WKT or PROJJSON CRS definition carries both an EPSG authority code and explicit CRS
//! parameters (datum/ellipsoid, prime meridian, projection method, projection parameters, linear
//! units), this module validates that the declared parameters agree with the EPSG code's known
//! definition in `cogzilla-proj` rather than silently trusting the code alone.

use crate::crs::CrsModel;
use crate::ellipsoid::{Ellipsoid, HelmertTransform};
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
    let root = parse_wkt(wkt)?;
    let params = extract_params_from_wkt_node(&root);
    validate_crs_params_against_model(label, model, &params)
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
    let expected = ExpectedEpsgParams::from_model(model);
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
        let sphere_ok = expected.allow_sphere
            && wkt_rf == 0.0
            && (wkt_a - exp_a).abs() <= 1.0;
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
    non_greenwich_pm_allowed: bool,
    method: Option<ExpectedMethod>,
    lon0_deg: Option<f64>,
    lat0_deg: Option<f64>,
    k0: Option<f64>,
    standard_parallels: Option<(f64, f64)>,
    false_easting_m: Option<f64>,
    false_northing_m: Option<f64>,
    linear_unit_m: Option<f64>,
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
                non_greenwich_pm_allowed,
                method,
                lon0_deg,
                lat0_deg,
                k0,
                standard_parallels,
                false_easting_m: fe,
                false_northing_m: fn_,
                linear_unit_m,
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
                non_greenwich_pm_allowed,
                method,
                lon0_deg,
                lat0_deg,
                k0,
                standard_parallels,
                false_easting_m: fe,
                false_northing_m: fn_,
                linear_unit_m,
            };
        }

        // Special & geographic EPSG codes (or non-EPSG models when `code == 0`).
        let ellipsoid = match model {
            CrsModel::DatumShifted { helmert, .. } => Some(ellipsoid_to_a_rf(helmert.local_ellip)),
            CrsModel::Geographic | CrsModel::WorldMercator | CrsModel::Epsg3857 => {
                Some(ellipsoid_to_a_rf(Ellipsoid::WGS84))
            }
            _ if code != 0 => Some(ellipsoid_to_a_rf(Ellipsoid::WGS84)),
            _ => None,
        };
        let allow_sphere = matches!(model.unshifted(), CrsModel::Epsg3857);

        let (lon0_deg, lat0_deg, k0, fe, fn_) = match model.unshifted() {
            CrsModel::Epsg3857 | CrsModel::WorldMercator => {
                (Some(0.0), Some(0.0), Some(1.0), Some(0.0), Some(0.0))
            }
            CrsModel::TransverseMercator(tm) => (
                Some(tm.lon0.to_degrees()),
                None,
                Some(tm.k0),
                Some(tm.false_easting * tm.unit),
                Some(tm.false_northing * tm.unit),
            ),
            CrsModel::Mercator(m) => (
                Some(m.lon0.to_degrees()),
                None,
                None,
                Some(m.false_easting * m.unit),
                Some(m.false_northing * m.unit),
            ),
            CrsModel::Equirectangular(eq) => (
                Some(eq.lon0.to_degrees()),
                None,
                None,
                Some(eq.false_easting * eq.unit),
                Some(eq.false_northing * eq.unit),
            ),
            CrsModel::ObliqueStereographic(os) => (
                Some(os.lon0.to_degrees()),
                None,
                Some(os.k0),
                Some(os.false_easting * os.unit),
                Some(os.false_northing * os.unit),
            ),
            CrsModel::SwissObliqueMercator(som) => (
                Some(som.lon0.to_degrees()),
                None,
                None,
                Some(som.false_easting * som.unit),
                Some(som.false_northing * som.unit),
            ),
            CrsModel::HotineObliqueMercator(hom) => (
                Some(hom.lon0.to_degrees()),
                None,
                None,
                Some(hom.false_easting * hom.unit),
                Some(hom.false_northing * hom.unit),
            ),
            _ => (None, None, None, None, None),
        };

        Self {
            is_geographic,
            datum,
            ellipsoid,
            allow_sphere,
            non_greenwich_pm_allowed,
            method,
            lon0_deg,
            lat0_deg,
            k0,
            standard_parallels: None,
            false_easting_m: fe,
            false_northing_m: fn_,
            linear_unit_m,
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
                if let Some(c) = code.filter(|&c| c > 0 && !is_inner_epsg_component(c)) {
                    last = Some(c);
                }
            }
        }
        last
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
        _ => {}
    }
}
