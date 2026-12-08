//! WKT1 / WKT2 parameter extraction and consistency validation against EPSG definitions (#1267).
//!
//! When a WKT or PROJJSON CRS definition carries both an EPSG authority code and explicit CRS
//! parameters (datum/ellipsoid, prime meridian, projection method, projection parameters, linear
//! units), this module validates that the declared parameters agree with the EPSG code's known
//! definition in `cogzilla-proj` rather than silently trusting the code alone.

use crate::crs::CrsModel;
use crate::datum::{
    DeclaredDatum, ExpectedDatum, classify_datum_epsg, classify_datum_name, classify_geog_epsg,
    normalize_label,
};
use crate::ellipsoid::{Ellipsoid, HelmertTransform, SweepAxis};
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

impl DeclaredCrsParams {
    /// Apply a single named WKT/PROJJSON projection parameter to `self`.
    ///
    /// `normalized_name` must be lower-case, space-separated (e.g. `"central meridian"`,
    /// `"false easting"`). Angular values are scaled by `degrees_per_unit`; linear values (false
    /// easting/northing, satellite height) are scaled by `metres_per_unit`; dimensionless scale
    /// factors are stored as-is; unrecognized parameter names are ignored.
    pub fn apply_named_parameter(
        &mut self,
        normalized_name: &str,
        raw: f64,
        degrees_per_unit: f64,
        metres_per_unit: f64,
    ) {
        match normalized_name {
            "central meridian"
            | "longitude of natural origin"
            | "longitude of false origin"
            | "longitude of origin"
            | "longitude of projection centre"
            | "longitude of projection center"
            | "longitude of center" => self.lon0_deg = Some(raw * degrees_per_unit),
            "latitude of origin"
            | "latitude of natural origin"
            | "latitude of false origin"
            | "latitude of projection centre"
            | "latitude of projection center"
            | "latitude of center" => self.lat0_deg = Some(raw * degrees_per_unit),
            "scale factor"
            | "scale factor at natural origin"
            | "scale factor on initial line" => self.k0 = Some(raw),
            "standard parallel 1" | "latitude of 1st standard parallel" => {
                self.std_parallel_1_deg = Some(raw * degrees_per_unit);
            }
            "standard parallel 2" | "latitude of 2nd standard parallel" => {
                self.std_parallel_2_deg = Some(raw * degrees_per_unit);
            }
            "false easting"
            | "easting at false origin"
            | "easting at projection centre"
            | "easting at projection center" => self.false_easting_m = Some(raw * metres_per_unit),
            "false northing"
            | "northing at false origin"
            | "northing at projection centre"
            | "northing at projection center" => self.false_northing_m = Some(raw * metres_per_unit),
            "satellite height" | "perspective point height" | "height" => {
                self.satellite_height_m = Some(raw * metres_per_unit);
            }
            _ => {}
        }
    }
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

fn declared_base_geog_datum(code: u16) -> Option<DeclaredDatum> {
    if let Ok(geog_model) = CrsModel::from_epsg(code) {
        Some(DeclaredDatum::Known(datum_from_model(code, &geog_model)))
    } else {
        classify_geog_epsg(code)
    }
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
    if let Some(base_geog) = params.base_geog_epsg
        && let Some(d) = declared_base_geog_datum(base_geog)
        && !d.matches(expected.datum)
    {
        return Err(format!(
            "base geographic CRS EPSG:{base_geog} ({}) contradicts {target} ({})",
            d.label(),
            expected.datum.label()
        ));
    }

    // 4. Ellipsoid / Spheroid semi-major axis and inverse flattening
    if let (Some((wkt_a, wkt_rf)), Some((exp_a, exp_rf))) = (params.ellipsoid, expected.ellipsoid) {
        let sphere_ok = (expected.allow_sphere
            && wkt_rf == 0.0
            && (wkt_a - exp_a).abs() <= 1.0)
            || (expected.allow_earth_sphere
                && wkt_rf == 0.0
                && Ellipsoid::is_earth_sphere_radius(wkt_a));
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

    // 5. WKT1 TOWGS84 large datum shift on an unshifted WGS84-like CRS & 6. Prime meridian
    check_wgs84_towgs84_and_pm(
        params,
        expected.datum == ExpectedDatum::Wgs84Like,
        !expected.non_greenwich_pm_allowed,
        1e-6,
        &format!("contradicts {target}"),
        &format!("contradicts WGS84-like {target}"),
    )?;

    // 7. Projection method (projected CRSes)
    if let Some(ref method_name) = params.projection_method
        && let Some(expected_method) = expected.method
    {
        let declared_method = classify_projection_method(method_name);
        if !expected_method.matches(declared_method) {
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

    fn matches(self, declared: Option<Self>) -> bool {
        let Some(declared) = declared else {
            return false;
        };
        self == declared
            || matches!(
                (self, declared),
                (Self::PseudoMercator, Self::Mercator)
                    | (Self::SwissObliqueMercator, Self::HotineObliqueMercator)
                    | (Self::HotineObliqueMercator, Self::SwissObliqueMercator)
            )
    }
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
        // Grid-shifted models validate as the CRS they were attached to.
        let base = model.shift_grid().map(|_| model.without_shift_grid());
        let model = base.as_ref().unwrap_or(model);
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
            CrsModel::DatumShifted { .. } | CrsModel::GridShifted { .. } => None,
        };

        let linear_unit_m = if is_geographic {
            None
        } else {
            Some(model.linear_unit_metres())
        };

        // Fast path: table-driven projected EPSG codes (core or extended) carry exact ellipsoid
        // and projection parameters.
        let table_params = crate::epsg::lookup(code)
            .map(|def| (def.method, def.a, def.rf, def.p, def.unit))
            .or_else(|| crate::epsg_extended::lookup_proj_params(code));

        if let Some((ext_method, a, rf, p, unit)) = table_params {
            let u = unit_metres(unit);
            let (lon0_deg, lat0_deg, k0, standard_parallels, fe, fn_) = match ext_method {
                Method::Tm | Method::Lcc1sp | Method::ObliqueStere => (
                    Some(p[1]),
                    Some(p[0]),
                    Some(p[2]),
                    None,
                    Some(p[3] * u),
                    Some(p[4] * u),
                ),
                Method::Lcc2sp | Method::Albers => (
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
                Method::Laea | Method::Somerc => {
                    (Some(p[1]), Some(p[0]), None, None, Some(p[2] * u), Some(p[3] * u))
                }
                Method::Sinusoidal | Method::EqualEarth => {
                    (Some(p[0]), None, None, None, Some(p[1] * u), Some(p[2] * u))
                }
                Method::Cea | Method::Merc2sp => {
                    (Some(p[1]), None, None, None, Some(p[2] * u), Some(p[3] * u))
                }
                Method::Merc1sp => {
                    (Some(p[0]), None, Some(p[1]), None, Some(p[2] * u), Some(p[3] * u))
                }
                Method::Eqc => {
                    (Some(p[2]), Some(p[0]), None, None, Some(p[3] * u), Some(p[4] * u))
                }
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

        let proj_basic = |lon0: f64, fe: f64, fn_: f64, unit: f64, k0: Option<f64>| {
            (
                Some(lon0.to_degrees()),
                None,
                k0,
                Some(fe * unit),
                Some(fn_ * unit),
                None,
                None,
            )
        };
        let (lon0_deg, lat0_deg, k0, fe, fn_, satellite_height_m, sweep_axis) =
            match model.unshifted() {
                CrsModel::Epsg3857 | CrsModel::WorldMercator => {
                    (Some(0.0), Some(0.0), Some(1.0), Some(0.0), Some(0.0), None, None)
                }
                CrsModel::Mollweide(m) => proj_basic(m.lon0, m.false_easting, m.false_northing, m.unit, None),
                CrsModel::Geostationary(g) => (
                    Some(g.lon0.to_degrees()),
                    None,
                    None,
                    Some(g.false_easting * g.unit),
                    Some(g.false_northing * g.unit),
                    Some(g.h),
                    Some(g.sweep),
                ),
                CrsModel::TransverseMercator(tm) => {
                    proj_basic(tm.lon0, tm.false_easting, tm.false_northing, tm.unit, Some(tm.k0))
                }
                CrsModel::Mercator(m) => proj_basic(m.lon0, m.false_easting, m.false_northing, m.unit, None),
                CrsModel::Equirectangular(eq) => {
                    proj_basic(eq.lon0, eq.false_easting, eq.false_northing, eq.unit, None)
                }
                CrsModel::ObliqueStereographic(os) => {
                    proj_basic(os.lon0, os.false_easting, os.false_northing, os.unit, Some(os.k0))
                }
                CrsModel::SwissObliqueMercator(som) => {
                    proj_basic(som.lon0, som.false_easting, som.false_northing, som.unit, None)
                }
                CrsModel::HotineObliqueMercator(hom) => {
                    proj_basic(hom.lon0, hom.false_easting, hom.false_northing, hom.unit, None)
                }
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
// Classification helpers (projection method)
// ---------------------------------------------------------------------------

fn classify_projection_method(name: &str) -> Option<ExpectedMethod> {
    let norm = normalize_label(name);
    if norm.contains("pseudo mercator") || norm.contains("mercator auxiliary sphere") {
        Some(ExpectedMethod::PseudoMercator)
    } else if norm.contains("transverse mercator") || norm == "tmerc" {
        Some(ExpectedMethod::TransverseMercator)
    } else if norm.contains("swiss oblique")
        || norm.contains("hotine oblique mercator azimuth center")
    {
        Some(ExpectedMethod::SwissObliqueMercator)
    } else if norm.contains("oblique mercator") || norm.contains("laborde") {
        Some(ExpectedMethod::HotineObliqueMercator)
    } else if norm == "mercator"
        || norm.starts_with("mercator ")
        || norm.contains("mercator variant")
    {
        Some(ExpectedMethod::Mercator)
    } else if norm.contains("lambert conformal conic") || norm.contains("lambert conic conformal") {
        Some(ExpectedMethod::LambertConformalConic)
    } else if norm.contains("albers") {
        Some(ExpectedMethod::Albers)
    } else if norm.contains("polar stereographic") {
        Some(ExpectedMethod::PolarStereographic)
    } else if norm.contains("oblique stereographic") {
        Some(ExpectedMethod::ObliqueStereographic)
    } else if norm.contains("lambert azimuthal equal area") {
        Some(ExpectedMethod::Laea)
    } else if norm.contains("sinusoidal") {
        Some(ExpectedMethod::Sinusoidal)
    } else if norm.contains("cylindrical equal area") {
        Some(ExpectedMethod::CylindricalEqualArea)
    } else if norm.contains("equal earth") {
        Some(ExpectedMethod::EqualEarth)
    } else if norm.contains("mollweide") || norm == "moll" {
        Some(ExpectedMethod::Mollweide)
    } else if norm.contains("equirectangular")
        || norm.contains("equidistant cylindrical")
        || norm.contains("plate carree")
    {
        Some(ExpectedMethod::Equirectangular)
    } else if norm.contains("krovak") {
        Some(ExpectedMethod::Krovak)
    } else if norm.contains("geostationary") {
        Some(ExpectedMethod::Geostationary)
    } else {
        None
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

    fn authority_code(&self, authority: &str, exclude_inner: bool) -> Option<u16> {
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
                if let Some(c) =
                    code.filter(|&c| c > 0 && (!exclude_inner || !is_inner_epsg_component(c)))
                {
                    last = Some(c);
                }
            }
        }
        last
    }

    fn epsg_code(&self) -> Option<u16> {
        self.authority_code("EPSG", false)
    }

    pub(crate) fn top_level_epsg_code(&self) -> Option<u16> {
        self.authority_code("EPSG", true)
    }

    pub(crate) fn top_level_esri_code(&self) -> Option<u16> {
        self.authority_code("ESRI", true)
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
    let set_num = |slot: &mut Option<f64>,
                   key: &str,
                   val: &str,
                   diff: fn(f64, f64) -> f64,
                   tol: f64|
     -> Result<(), String> {
        let v = val
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .ok_or_else(|| format!("invalid '+{key}={val}' in EXTENSION[\"PROJ4\"]"))?;
        if let Some(prev) = *slot
            && diff(prev, v) > tol
        {
            return Err(format!(
                "conflicting +{key} parameters in EXTENSION[\"PROJ4\"]"
            ));
        }
        *slot = Some(v);
        Ok(())
    };
    let abs_diff = |a: f64, b: f64| (a - b).abs();

    for child in root.children() {
        if !child.keyword.eq_ignore_ascii_case("EXTENSION")
            || !child
                .first_str()
                .is_some_and(|n| n.eq_ignore_ascii_case("PROJ4"))
        {
            continue;
        }
        let Some(WktArg::Str(proj4)) = child.args.get(1) else {
            continue;
        };
        let lower = proj4.to_ascii_lowercase();
        for tok in crate::parse::iter_proj_tokens(&lower) {
            let Some((key, val)) = tok.split_once('=') else {
                continue;
            };
            match key {
                "proj" => {
                    if hints.proj.as_deref().is_some_and(|prev| prev != val) {
                        return Err(
                            "conflicting +proj parameters in EXTENSION[\"PROJ4\"]".to_string()
                        );
                    }
                    hints.proj = Some(val.to_string());
                }
                "sweep" => {
                    let parsed = crate::parse::parse_proj_sweep(val).ok_or_else(|| {
                        format!(
                            "unsupported '+sweep={val}' in EXTENSION[\"PROJ4\"] (expected 'x' or 'y')"
                        )
                    })?;
                    if hints.sweep.is_some_and(|prev| prev != parsed) {
                        return Err(
                            "conflicting +sweep parameters in EXTENSION[\"PROJ4\"]".to_string()
                        );
                    }
                    hints.sweep = Some(parsed);
                }
                "h" => set_num(&mut hints.h_m, "h", val, abs_diff, 1.0)?,
                "lon_0" => set_num(&mut hints.lon0_deg, "lon_0", val, angular_diff_deg, 1e-3)?,
                "x_0" => set_num(&mut hints.x0_m, "x_0", val, abs_diff, 1.0)?,
                "y_0" => set_num(&mut hints.y0_m, "y_0", val, abs_diff, 1.0)?,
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

fn check_wgs84_towgs84_and_pm(
    params: &DeclaredCrsParams,
    check_towgs84: bool,
    check_pm: bool,
    pm_tol: f64,
    pm_reason: &str,
    towgs_reason: &str,
) -> Result<(), String> {
    if check_towgs84 {
        if let Some((dx, dy, dz)) = params.towgs84_xyz
            && (dx.abs() > 10.0 || dy.abs() > 10.0 || dz.abs() > 10.0)
        {
            return Err(format!(
                "non-zero TOWGS84[{dx}, {dy}, {dz}] datum shift {towgs_reason}"
            ));
        }
        if let Some((rx, ry, rz, ds)) = params.towgs84_rot_scale
            && (rx.abs() > 1e-6 || ry.abs() > 1e-6 || rz.abs() > 1e-6 || ds.abs() > 1e-6)
        {
            return Err(format!(
                "non-zero TOWGS84 rotation/scale [{rx}, {ry}, {rz}, {ds}] {towgs_reason}"
            ));
        }
    }
    if check_pm
        && let Some(pm_deg) = params.prime_meridian_deg
        && pm_deg.abs() > pm_tol
    {
        return Err(format!(
            "non-Greenwich prime meridian ({pm_deg}°) {pm_reason}"
        ));
    }
    Ok(())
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
    let ellip = match params.ellipsoid {
        Some((a, rf)) => {
            Ellipsoid::resolve_wgs84_or_sphere(a, rf, &format!("{proj_label} projection"))?
        }
        None => Ellipsoid::WGS84,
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
    if let Some(base_geog) = params.base_geog_epsg
        && !declared_base_geog_datum(base_geog).is_some_and(|d| d.matches(ExpectedDatum::Wgs84Like))
    {
        return Err(format!(
            "unsupported base geographic CRS EPSG:{base_geog} for {proj_label} projection"
        ));
    }
    let reason = format!("for {proj_label} projection");
    check_wgs84_towgs84_and_pm(params, true, true, 1e-4, &reason, &reason)?;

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
        Some(ExpectedMethod::Mollweide) => {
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

            Ok(Some(crate::crs::build_mollweide_from_metres(
                ellip, lon0, fe_m, fn_m, unit,
            )))
        }
        Some(ExpectedMethod::Geostationary) => {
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

            Ok(Some(crate::crs::build_geostationary_from_metres(
                ellip, h, lon0, sweep, fe_m, fn_m, unit,
            )))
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
        .is_some_and(|m| classify_projection_method(m) == Some(ExpectedMethod::Geostationary))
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
    let angle_scale = param
        .find_child(&["ANGLEUNIT", "UNIT"])
        .and_then(|u| u.arg_f64(1))
        .map(|r| r.to_degrees())
        .unwrap_or(default_angle_to_deg);
    let len_scale = param
        .find_child(&["LENGTHUNIT", "UNIT"])
        .and_then(|u| u.arg_f64(1))
        .unwrap_or(default_len_to_m);
    let scale = param
        .find_child(&["SCALEUNIT"])
        .and_then(|u| u.arg_f64(1))
        .unwrap_or(1.0);
    out.apply_named_parameter(&norm, raw_val * scale, angle_scale, len_scale);
}

#[cfg(test)]
mod tests;
