//! CRS resolution for Zarr arrays (#368).
//!
//! Kept in one self-contained module so that as GeoZarr conventions settle (`geo-proj`, `spatial`)
//! they can move in one piece.
//!
//! Resolution priority:
//! 1. CF `grid_mapping` structured attributes (`grid_mapping_name` + projection parameters) mapped
//!    directly onto `cogzilla_proj::CrsModel`.
//! 2. Explicit EPSG code from GeoZarr `proj:code` / `proj:epsg`, an `epsg` / `epsg_code` / `crs`
//!    attribute (numeric or string), WKT `AUTHORITY["EPSG",...]` / `ID["EPSG",...]` from
//!    `spatial_ref` / `crs_wkt` / `proj:wkt2`, or PROJJSON `id` from `proj:projjson`.
//! 3. Default to `EPSG:4326` (`CrsModel::Geographic`) ONLY when the store declares no CRS at all
//!    (and coordinates look geographic when resolved via [`crate::resolve_geo`]).
//!    A CRS that is named/present but cannot be modelled returns `ZarrError::UnsupportedCrs`
//!    rather than silently falling back to `EPSG:4326`.

use std::collections::BTreeMap;

use cogzilla_proj::{
    AlbersEqualArea, CrsModel, CylindricalEqualArea, DeclaredCrsParams, Ellipsoid, EqualEarth,
    Geostationary, HotineObliqueMercator, Krovak, LambertAzimuthalEqualArea,
    LambertConformalConic, Mercator, PolarStereographic, RotatedPole, Sinusoidal, SweepAxis,
    TransverseMercator, validate_crs_params_against_epsg,
};
use serde_json::Value;

use crate::{ArrayMeta, GroupView, ZarrError};

/// Resolved CRS for a Zarr array.
#[derive(Debug, Clone)]
pub struct ZarrCrs {
    pub model: CrsModel,
    /// EPSG code when known (`Some(4326)` for default geographic or explicit EPSG).
    pub epsg: Option<u16>,
    /// Human-readable description (e.g. `"EPSG:3857"` or `"CF:transverse_mercator"`).
    pub description: String,
}

impl ZarrCrs {
    /// The CRS as an `info` document names it: the OGC URI of the EPSG code, as rio-tiler's
    /// `CRS_to_uri` writes one, or the description when the CRS has no EPSG code.
    pub fn info_label(&self) -> String {
        match self.epsg {
            Some(epsg) => format!("http://www.opengis.net/def/crs/EPSG/0/{epsg}"),
            None => self.description.clone(),
        }
    }
}

/// Resolve the CRS for `meta` inside `group`.
pub fn resolve_crs(group: &GroupView<'_>, meta: &ArrayMeta) -> Result<ZarrCrs, ZarrError> {
    resolve_crs_with_units(group, meta, None, None)
}

/// Resolve the CRS for `meta` inside `group`, incorporating optional 1-D coordinate axis
/// `units` metadata (e.g. `"rad"` vs `"m"` for CF `geostationary` scan angles).
pub fn resolve_crs_with_units(
    group: &GroupView<'_>,
    meta: &ArrayMeta,
    x_units: Option<&str>,
    y_units: Option<&str>,
) -> Result<ZarrCrs, ZarrError> {
    resolve_crs_with_units_inner(group, meta, x_units, y_units).map(|(crs, _)| crs)
}

/// Internal variant that also returns `true` when the CRS was defaulted to `EPSG:4326`
/// because no CRS metadata attribute was declared anywhere on the store.
pub(crate) fn resolve_crs_with_units_inner(
    group: &GroupView<'_>,
    meta: &ArrayMeta,
    x_units: Option<&str>,
    y_units: Option<&str>,
) -> Result<(ZarrCrs, bool), ZarrError> {
    // Locate the CF grid_mapping variable if declared on the array (or fallback `spatial_ref` / `crs`).
    let gm_name = meta
        .attributes
        .get("grid_mapping")
        .and_then(Value::as_str)
        .map(|s| {
            // CF extended grid_mapping syntax: "crs_name: x y" -> take first token before ':'
            s.split(':').next().unwrap_or(s).trim().to_string()
        });

    let gm_attrs: Option<&BTreeMap<String, Value>> = if let Some(ref name) = gm_name {
        group.array(name).map(|a| &a.attributes)
    } else {
        group
            .array("spatial_ref")
            .or_else(|| group.array("crs"))
            .map(|a| &a.attributes)
    };

    // 1. CF `grid_mapping_name` (structured JSON parameters -> CrsModel)
    if let Some(attrs) = gm_attrs
        && let Some(gm_proj) = attrs.get("grid_mapping_name").and_then(Value::as_str)
    {
        return crs_from_cf_grid_mapping(gm_proj, attrs, x_units, y_units).map(|c| (c, false));
    }

    // 2. Explicit EPSG / GeoZarr `proj:code` / `proj:epsg` / `crs` / WKT / PROJJSON on:
    //    (a) grid_mapping variable attributes, (b) array attributes, (c) group attributes.
    let attr_sources: [Option<&BTreeMap<String, Value>>; 3] =
        [gm_attrs, Some(&meta.attributes), Some(group.attributes())];

    for attrs in attr_sources.into_iter().flatten() {
        if let Some(crs) = try_crs_from_epsg_or_geozarr(attrs)? {
            return Ok((crs, false));
        }
    }

    let mut first_wkt_or_projjson_err: Option<ZarrError> = None;
    for attrs in attr_sources.into_iter().flatten() {
        for key in ["spatial_ref", "crs_wkt", "proj:wkt2"] {
            if let Some(val) = attrs.get(key)
                && !val.is_null()
            {
                match parse_wkt_attr_value(key, val) {
                    Ok(code) => return resolve_epsg(code).map(|c| (c, false)),
                    Err(e) => {
                        if first_wkt_or_projjson_err.is_none() {
                            first_wkt_or_projjson_err = Some(e);
                        }
                    }
                }
            }
        }
        if let Some(gp) = attrs.get("geo-proj").and_then(Value::as_object)
            && let Some(val) = gp.get("wkt2")
            && !val.is_null()
        {
            match parse_wkt_attr_value("geo-proj.wkt2", val) {
                Ok(code) => return resolve_epsg(code).map(|c| (c, false)),
                Err(e) => {
                    if first_wkt_or_projjson_err.is_none() {
                        first_wkt_or_projjson_err = Some(e);
                    }
                }
            }
        }
        if let Some(val) = attrs.get("proj:projjson")
            && !val.is_null()
        {
            match parse_projjson_attr_value("proj:projjson", val) {
                Ok(code) => return resolve_epsg(code).map(|c| (c, false)),
                Err(e) => {
                    if first_wkt_or_projjson_err.is_none() {
                        first_wkt_or_projjson_err = Some(e);
                    }
                }
            }
        }
        if let Some(gp) = attrs.get("geo-proj").and_then(Value::as_object)
            && let Some(val) = gp.get("projjson")
            && !val.is_null()
        {
            match parse_projjson_attr_value("geo-proj.projjson", val) {
                Ok(code) => return resolve_epsg(code).map(|c| (c, false)),
                Err(e) => {
                    if first_wkt_or_projjson_err.is_none() {
                        first_wkt_or_projjson_err = Some(e);
                    }
                }
            }
        }
    }
    if let Some(err) = first_wkt_or_projjson_err {
        return Err(err);
    }

    // If `grid_mapping` explicitly named a variable that does not exist in the group, refuse
    // rather than silently falling back to 4326.
    if let Some(name) = gm_name
        && gm_attrs.is_none()
    {
        return Err(ZarrError::UnsupportedCrs {
            crs: name,
            detail: "referenced CF grid_mapping variable was not found in group".into(),
        });
    }

    // 3. No CRS metadata declared anywhere -> default to EPSG:4326 (matching TiTiler).
    Ok((
        ZarrCrs {
            model: CrsModel::Geographic,
            epsg: Some(4326),
            description: "EPSG:4326".into(),
        },
        true,
    ))
}

fn crs_from_cf_grid_mapping(
    name: &str,
    attrs: &BTreeMap<String, Value>,
    x_units: Option<&str>,
    y_units: Option<&str>,
) -> Result<ZarrCrs, ZarrError> {
    // Check if an explicit EPSG code is also attached (for `epsg` reporting)
    let explicit_epsg = extract_explicit_epsg(attrs)
        .or_else(|| {
            attrs
                .get("spatial_ref")
                .or_else(|| attrs.get("crs_wkt"))
                .or_else(|| attrs.get("proj:wkt2"))
                .and_then(Value::as_str)
                .and_then(extract_epsg_from_wkt)
        })
        .or_else(|| {
            attrs
                .get("proj:projjson")
                .and_then(extract_epsg_from_projjson)
        });

    let ellip = parse_cf_ellipsoid(attrs);
    let fe = attr_f64(attrs, "false_easting").unwrap_or(0.0);
    let fn_ = attr_f64(attrs, "false_northing").unwrap_or(0.0);

    let model = match name {
        "latitude_longitude" => {
            return Ok(ZarrCrs {
                model: CrsModel::Geographic,
                epsg: Some(explicit_epsg.unwrap_or(4326)),
                description: format!("EPSG:{}", explicit_epsg.unwrap_or(4326)),
            });
        }
        "transverse_mercator" => {
            let lon0 = require_attr_f64(attrs, "longitude_of_central_meridian", name)?;
            let lat0 = attr_f64(attrs, "latitude_of_projection_origin").unwrap_or(0.0);
            let k0 = attr_f64(attrs, "scale_factor_at_central_meridian").unwrap_or(1.0);
            CrsModel::TransverseMercator(TransverseMercator::new(ellip, lon0, lat0, k0, fe, fn_))
        }
        "albers_conical_equal_area" => {
            let (lat1, lat2) = require_two_parallels(attrs, name)?;
            let lat0 = attr_f64(attrs, "latitude_of_projection_origin").unwrap_or(0.0);
            let lon0 = require_attr_f64(attrs, "longitude_of_central_meridian", name)?;
            CrsModel::Albers(AlbersEqualArea::new(ellip, lat1, lat2, lat0, lon0, fe, fn_))
        }
        "lambert_conformal_conic" => {
            let lat0 = attr_f64(attrs, "latitude_of_projection_origin").unwrap_or(0.0);
            let lon0 = require_attr_f64(attrs, "longitude_of_central_meridian", name)?;
            let parallels = attr_f64_list(attrs, "standard_parallel");
            if parallels.len() >= 2 {
                CrsModel::LambertConformalConic(LambertConformalConic::new_2sp(
                    ellip,
                    parallels[0],
                    parallels[1],
                    lat0,
                    lon0,
                    fe,
                    fn_,
                ))
            } else {
                let lat_sp = parallels.first().copied().unwrap_or(lat0);
                let k0 = attr_f64(attrs, "scale_factor_at_projection_origin").unwrap_or(1.0);
                CrsModel::LambertConformalConic(LambertConformalConic::new_1sp(
                    ellip, lat_sp, lon0, k0, fe, fn_,
                ))
            }
        }
        "polar_stereographic" => {
            let lon0 = attr_f64(attrs, "straight_vertical_longitude_from_pole")
                .or_else(|| attr_f64(attrs, "longitude_of_projection_origin"))
                .unwrap_or(0.0);
            if let Some(lat_ts) = attr_f64(attrs, "standard_parallel") {
                CrsModel::PolarStereographic(PolarStereographic::new(ellip, lat_ts, lon0, fe, fn_))
            } else {
                let lat0 = attr_f64(attrs, "latitude_of_projection_origin").unwrap_or(90.0);
                let k0 = attr_f64(attrs, "scale_factor_at_projection_origin").unwrap_or(1.0);
                CrsModel::PolarStereographic(PolarStereographic::new_pole_scale(
                    ellip,
                    lat0 >= 0.0,
                    lon0,
                    k0,
                    fe,
                    fn_,
                ))
            }
        }
        "lambert_azimuthal_equal_area" => {
            let lat0 = require_attr_f64(attrs, "latitude_of_projection_origin", name)?;
            let lon0 = require_attr_f64(attrs, "longitude_of_projection_origin", name)?;
            CrsModel::Laea(LambertAzimuthalEqualArea::new(ellip, lat0, lon0, fe, fn_))
        }
        "sinusoidal" => {
            let lon0 = attr_f64(attrs, "longitude_of_projection_origin")
                .or_else(|| attr_f64(attrs, "longitude_of_central_meridian"))
                .unwrap_or(0.0);
            CrsModel::Sinusoidal(Sinusoidal::new(ellip, lon0, fe, fn_))
        }
        "lambert_cylindrical_equal_area" => {
            let lat_ts = attr_f64(attrs, "standard_parallel").unwrap_or(0.0);
            let lon0 = attr_f64(attrs, "longitude_of_central_meridian").unwrap_or(0.0);
            CrsModel::CylindricalEqualArea(CylindricalEqualArea::new(ellip, lat_ts, lon0, fe, fn_))
        }
        "equal_earth" => {
            let lon0 = attr_f64(attrs, "longitude_of_central_meridian").unwrap_or(0.0);
            CrsModel::EqualEarth(EqualEarth::new(ellip, lon0, fe, fn_))
        }
        "mercator" => {
            let lon0 = attr_f64(attrs, "longitude_of_projection_origin")
                .or_else(|| attr_f64(attrs, "longitude_of_central_meridian"))
                .unwrap_or(0.0);
            if !lon0.is_finite() {
                return Err(ZarrError::UnsupportedCrs {
                    crs: name.to_string(),
                    detail: format!("invalid mercator longitude_of_projection_origin {lon0}"),
                });
            }
            let std_parallel = attr_f64_list(attrs, "standard_parallel").first().copied();
            let k0_attr = attr_f64(attrs, "scale_factor_at_projection_origin");
            let use_2sp =
                matches!(std_parallel, Some(lat_ts) if lat_ts.abs() > 1e-9 || k0_attr.is_none());
            let (merc, unit_scale) = if use_2sp {
                let lat_ts = std_parallel.unwrap_or(0.0);
                if !lat_ts.is_finite() || lat_ts.abs() >= 90.0 {
                    return Err(ZarrError::UnsupportedCrs {
                        crs: name.to_string(),
                        detail: format!("invalid mercator standard_parallel {lat_ts}"),
                    });
                }
                (
                    Mercator::new_2sp(ellip, lat_ts, lon0, fe, fn_),
                    lat_ts.abs() < 1e-9,
                )
            } else {
                let k0 = k0_attr.unwrap_or(1.0);
                if !k0.is_finite() || k0 <= 0.0 {
                    return Err(ZarrError::UnsupportedCrs {
                        crs: name.to_string(),
                        detail: format!("invalid mercator scale_factor_at_projection_origin {k0}"),
                    });
                }
                (
                    Mercator::new_1sp(ellip, lon0, k0, fe, fn_),
                    (k0 - 1.0).abs() < 1e-9,
                )
            };
            let canonical_origin =
                lon0.abs() < 1e-9 && unit_scale && fe.abs() < 1e-6 && fn_.abs() < 1e-6;
            let is_wgs84_a = (ellip.a - Ellipsoid::WGS84.a).abs() < 1e-3;
            let is_wgs84_ellip = is_wgs84_a && (ellip.f - Ellipsoid::WGS84.f).abs() < 1e-9;
            let is_3857_sphere = is_wgs84_a && ellip.f == 0.0;
            if canonical_origin
                && (is_3857_sphere || (explicit_epsg == Some(3857) && is_wgs84_ellip))
            {
                CrsModel::Epsg3857
            } else if canonical_origin && is_wgs84_ellip {
                CrsModel::WorldMercator
            } else {
                CrsModel::Mercator(merc)
            }
        }
        "geostationary" => {
            let h = require_attr_f64(attrs, "perspective_point_height", name)?;
            if !h.is_finite() || h <= 0.0 {
                return Err(ZarrError::UnsupportedCrs {
                    crs: name.to_string(),
                    detail: "geostationary perspective_point_height must be positive".into(),
                });
            }
            let lon0 = attr_f64(attrs, "longitude_of_projection_origin").unwrap_or(0.0);
            let sweep = if let Some(s) = attrs.get("sweep_angle_axis").and_then(Value::as_str) {
                match s.trim().to_ascii_lowercase().as_str() {
                    "x" => SweepAxis::X,
                    "y" => SweepAxis::Y,
                    other => {
                        return Err(ZarrError::UnsupportedCrs {
                            crs: name.to_string(),
                            detail: format!("unsupported geostationary sweep_angle_axis {other:?}"),
                        });
                    }
                }
            } else if let Some(f) = attrs.get("fixed_angle_axis").and_then(Value::as_str) {
                match f.trim().to_ascii_lowercase().as_str() {
                    "y" => SweepAxis::X,
                    "x" => SweepAxis::Y,
                    other => {
                        return Err(ZarrError::UnsupportedCrs {
                            crs: name.to_string(),
                            detail: format!("unsupported geostationary fixed_angle_axis {other:?}"),
                        });
                    }
                }
            } else {
                SweepAxis::Y
            };

            let parse_geos_unit = |u: Option<&str>| -> Result<Option<f64>, ZarrError> {
                let Some(raw) = u.map(str::trim).filter(|s| !s.is_empty()) else {
                    return Ok(None);
                };
                match raw.to_ascii_lowercase().as_str() {
                    "rad" | "radian" | "radians" => Ok(Some(h)),
                    "m" | "metre" | "meter" | "metres" | "meters" => Ok(Some(1.0)),
                    other => Err(ZarrError::UnsupportedCrs {
                        crs: name.to_string(),
                        detail: format!("unsupported geostationary coordinate units {other:?}"),
                    }),
                }
            };
            let ux = parse_geos_unit(x_units)?;
            let uy = parse_geos_unit(y_units)?;
            if let (Some(a), Some(b)) = (ux, uy)
                && (a - b).abs() > 1e-6
            {
                return Err(ZarrError::UnsupportedCrs {
                    crs: name.to_string(),
                    detail: "geostationary x and y coordinate arrays have mismatched units".into(),
                });
            }
            let unit = ux
                .or(uy)
                .or(parse_geos_unit(attrs.get("units").and_then(Value::as_str))?)
                .unwrap_or(1.0);

            let mut geos = Geostationary::new(ellip, h, lon0, sweep, fe, fn_);
            geos.unit = unit;
            CrsModel::Geostationary(geos)
        }
        "oblique_mercator" => {
            let lat0 = require_attr_f64(attrs, "latitude_of_projection_origin", name)?;
            let lonc = attr_f64(attrs, "longitude_of_projection_origin")
                .or_else(|| attr_f64(attrs, "longitude_of_projection_center"))
                .or_else(|| attr_f64(attrs, "longitude_of_central_meridian"))
                .ok_or_else(|| ZarrError::UnsupportedCrs {
                    crs: name.to_string(),
                    detail: "CF grid_mapping \"oblique_mercator\" is missing longitude_of_projection_origin".into(),
                })?;
            let alpha = require_attr_f64(attrs, "azimuth_of_central_line", name)?;
            let gamma = attr_f64(attrs, "rectified_grid_angle").unwrap_or(alpha);
            let k0 = attr_f64(attrs, "scale_factor_at_projection_origin").unwrap_or(1.0);
            let no_uoff = attrs.get("no_uoff").and_then(Value::as_bool).unwrap_or(false);
            CrsModel::HotineObliqueMercator(HotineObliqueMercator::new(
                ellip, lat0, lonc, alpha, gamma, k0, fe, fn_, no_uoff,
            ))
        }
        "rotated_latitude_longitude" => {
            let phi_p = require_attr_f64(attrs, "grid_north_pole_latitude", name)?;
            let lam_p = require_attr_f64(attrs, "grid_north_pole_longitude", name)?;
            let lam_r0 = attr_f64(attrs, "north_pole_grid_longitude").unwrap_or(0.0);
            CrsModel::RotatedPole(RotatedPole::new(phi_p, lam_p, lam_r0))
        }
        "krovak" => {
            if let Some(code) = explicit_epsg
                && matches!(code, 5514 | 5513 | 2065 | 5221)
            {
                CrsModel::from_epsg(code).map_err(|e| ZarrError::UnsupportedCrs {
                    crs: format!("EPSG:{code}"),
                    detail: e.to_string(),
                })?
            } else {
                let lat0 = attr_f64(attrs, "latitude_of_projection_origin")
                    .or_else(|| attr_f64(attrs, "latitude_of_center"))
                    .unwrap_or(49.5);
                let lon0 = attr_f64(attrs, "longitude_of_projection_origin")
                    .or_else(|| attr_f64(attrs, "longitude_of_center"))
                    .unwrap_or(24.0 + 50.0 / 60.0);
                let azimuth = attr_f64(attrs, "azimuth_of_central_line")
                    .or_else(|| attr_f64(attrs, "azimuth"))
                    .unwrap_or(30.288_139_752_777_78);
                let pseudo_std = attr_f64(attrs, "pseudo_standard_parallel_1").unwrap_or(78.5);
                let k0 = attr_f64(attrs, "scale_factor_at_projection_origin")
                    .or_else(|| attr_f64(attrs, "scale_factor"))
                    .unwrap_or(0.9999);
                let east_north = attrs
                    .get("east_north")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                CrsModel::Krovak(Krovak::new(
                    ellip, lat0, lon0, azimuth, pseudo_std, k0, fe, fn_, east_north,
                ))
            }
        }
        other => {
            return Err(ZarrError::UnsupportedCrs {
                crs: other.to_string(),
                detail: format!("CF grid_mapping_name {other:?} is not modelled by cogzilla-proj"),
            });
        }
    };

    let description = match explicit_epsg {
        Some(code) => format!("EPSG:{code}"),
        None => format!("CF:{name}"),
    };
    Ok(ZarrCrs {
        model,
        epsg: explicit_epsg,
        description,
    })
}

fn resolve_epsg(code: u16) -> Result<ZarrCrs, ZarrError> {
    let model = CrsModel::from_epsg(code).map_err(|e| ZarrError::UnsupportedCrs {
        crs: format!("EPSG:{code}"),
        detail: e.to_string(),
    })?;
    Ok(ZarrCrs {
        model,
        epsg: Some(code),
        description: format!("EPSG:{code}"),
    })
}

fn try_crs_from_epsg_or_geozarr(
    attrs: &BTreeMap<String, Value>,
) -> Result<Option<ZarrCrs>, ZarrError> {
    for key in ["proj:epsg", "epsg", "epsg_code"] {
        if let Some(val) = attrs.get(key)
            && !val.is_null()
        {
            let code = parse_epsg_code_value(key, val)?;
            return resolve_epsg(code).map(Some);
        }
    }

    if let Some(gp) = attrs.get("geo-proj").and_then(Value::as_object) {
        if let Some(val) = gp.get("epsg")
            && !val.is_null()
        {
            let code = parse_epsg_code_value("geo-proj.epsg", val)?;
            return resolve_epsg(code).map(Some);
        }
        if let Some(val) = gp.get("code")
            && !val.is_null()
        {
            let code = parse_proj_code_value("geo-proj.code", val)?;
            return resolve_epsg(code).map(Some);
        }
    }

    if let Some(val) = attrs.get("proj:code")
        && !val.is_null()
    {
        let code = parse_proj_code_value("proj:code", val)?;
        return resolve_epsg(code).map(Some);
    }

    if let Some(val) = attrs.get("crs")
        && !val.is_null()
    {
        let code = parse_crs_attr_value("crs", val)?;
        return resolve_epsg(code).map(Some);
    }

    Ok(None)
}

fn extract_explicit_epsg(attrs: &BTreeMap<String, Value>) -> Option<u16> {
    for key in ["proj:epsg", "epsg", "epsg_code"] {
        if let Some(val) = attrs.get(key)
            && !val.is_null()
            && let Ok(code) = parse_epsg_code_value(key, val)
        {
            return Some(code);
        }
    }
    if let Some(gp) = attrs.get("geo-proj").and_then(Value::as_object) {
        if let Some(val) = gp.get("epsg")
            && !val.is_null()
            && let Ok(code) = parse_epsg_code_value("geo-proj.epsg", val)
        {
            return Some(code);
        }
        if let Some(val) = gp.get("code")
            && !val.is_null()
            && let Ok(code) = parse_proj_code_value("geo-proj.code", val)
        {
            return Some(code);
        }
    }
    if let Some(val) = attrs.get("proj:code")
        && !val.is_null()
        && let Ok(code) = parse_proj_code_value("proj:code", val)
    {
        return Some(code);
    }
    if let Some(val) = attrs.get("crs")
        && !val.is_null()
        && let Ok(code) = parse_crs_attr_value("crs", val)
    {
        return Some(code);
    }
    None
}

fn crs_snippet(s: &str) -> String {
    s.chars().take(80).collect()
}

fn parse_epsg_code_value(attr: &str, val: &Value) -> Result<u16, ZarrError> {
    match val {
        Value::Number(n) => {
            if let Some(u) = n.as_u64()
                && let Ok(code) = u16::try_from(u)
                && code > 0
            {
                return Ok(code);
            }
            Err(ZarrError::UnsupportedCrs {
                crs: format!("{attr}={n}"),
                detail: format!("invalid {attr} attribute: expected positive EPSG integer code"),
            })
        }
        Value::String(s) => {
            let trimmed = s.trim();
            if let Some(code) = trimmed
                .parse::<u16>()
                .ok()
                .filter(|&c| c > 0)
                .or_else(|| parse_epsg_str(trimmed))
            {
                return Ok(code);
            }
            Err(ZarrError::UnsupportedCrs {
                crs: crs_snippet(trimmed),
                detail: format!(
                    "invalid {attr} attribute (expected numeric EPSG code or EPSG:<code>)"
                ),
            })
        }
        _ => Err(ZarrError::UnsupportedCrs {
            crs: attr.to_string(),
            detail: format!("invalid {attr} attribute: expected integer or string EPSG code"),
        }),
    }
}

fn parse_proj_code_value(attr: &str, val: &Value) -> Result<u16, ZarrError> {
    match val {
        Value::String(s) => {
            if let Some(code) = parse_epsg_str(s) {
                return Ok(code);
            }
            Err(ZarrError::UnsupportedCrs {
                crs: crs_snippet(s.trim()),
                detail: format!("unsupported {attr} authority (expected EPSG:<code>)"),
            })
        }
        _ => Err(ZarrError::UnsupportedCrs {
            crs: attr.to_string(),
            detail: format!("invalid {attr} attribute: expected string EPSG:<code>"),
        }),
    }
}

fn parse_crs_attr_value(attr: &str, val: &Value) -> Result<u16, ZarrError> {
    match val {
        Value::String(s) => {
            let trimmed = s.trim();
            if let Some(code) = parse_epsg_str(trimmed) {
                return Ok(code);
            }
            if !trimmed.is_empty() {
                match CrsModel::from_wkt(trimmed) {
                    Ok((_, code)) => return Ok(code),
                    Err(cogzilla_proj::ProjError::InvalidCrsString { reason, .. })
                        if reason.contains("contradict") =>
                    {
                        return Err(ZarrError::UnsupportedCrs {
                            crs: crs_snippet(trimmed),
                            detail: format!("{attr}: {reason}"),
                        });
                    }
                    Err(_) => {}
                }
            }
            Err(ZarrError::UnsupportedCrs {
                crs: crs_snippet(trimmed),
                detail: format!(
                    "unsupported {attr} attribute (expected EPSG:<code>, WKT with EPSG authority, or PROJJSON with EPSG id)"
                ),
            })
        }
        Value::Object(_) => {
            let code = extract_epsg_from_projjson(val).ok_or_else(|| ZarrError::UnsupportedCrs {
                crs: attr.to_string(),
                detail: format!(
                    "unsupported {attr} attribute: PROJJSON object has no recognized EPSG identifier"
                ),
            })?;
            validate_projjson_against_epsg(attr, val, code)?;
            Ok(code)
        }
        _ => Err(ZarrError::UnsupportedCrs {
            crs: attr.to_string(),
            detail: format!(
                "unsupported {attr} attribute: expected EPSG:<code> string, WKT string, or PROJJSON object"
            ),
        }),
    }
}

fn parse_wkt_attr_value(attr: &str, val: &Value) -> Result<u16, ZarrError> {
    match val {
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Err(ZarrError::UnsupportedCrs {
                    crs: attr.to_string(),
                    detail: format!("{attr} attribute is empty"),
                });
            }
            match CrsModel::from_wkt(trimmed) {
                Ok((_, code)) => Ok(code),
                Err(cogzilla_proj::ProjError::InvalidCrsString { reason, .. })
                    if reason.contains("contradict") =>
                {
                    Err(ZarrError::UnsupportedCrs {
                        crs: crs_snippet(trimmed),
                        detail: format!("{attr}: {reason}"),
                    })
                }
                Err(cogzilla_proj::ProjError::UnsupportedCrs { reason, .. }) => {
                    Err(ZarrError::UnsupportedCrs {
                        crs: crs_snippet(trimmed),
                        detail: format!("{attr}: {reason}"),
                    })
                }
                Err(_) => Err(ZarrError::UnsupportedCrs {
                    crs: crs_snippet(trimmed),
                    detail: format!("{attr} WKT CRS has no recognized trailing EPSG authority code"),
                }),
            }
        }
        _ => Err(ZarrError::UnsupportedCrs {
            crs: attr.to_string(),
            detail: format!("invalid {attr} attribute: expected WKT string"),
        }),
    }
}

fn parse_projjson_attr_value(attr: &str, val: &Value) -> Result<u16, ZarrError> {
    match val {
        Value::Object(_) => {
            let code = extract_epsg_from_projjson(val).ok_or_else(|| ZarrError::UnsupportedCrs {
                crs: attr.to_string(),
                detail: format!("{attr} PROJJSON has no recognized EPSG identifier"),
            })?;
            validate_projjson_against_epsg(attr, val, code)?;
            Ok(code)
        }
        Value::String(s) => {
            if let Ok(parsed) = serde_json::from_str::<Value>(s.trim())
                && let Some(code) = extract_epsg_from_projjson(&parsed)
            {
                validate_projjson_against_epsg(attr, &parsed, code)?;
                return Ok(code);
            }
            Err(ZarrError::UnsupportedCrs {
                crs: attr.to_string(),
                detail: format!("{attr} PROJJSON has no recognized EPSG identifier"),
            })
        }
        _ => Err(ZarrError::UnsupportedCrs {
            crs: attr.to_string(),
            detail: format!("invalid {attr} attribute: expected PROJJSON object"),
        }),
    }
}

fn validate_projjson_against_epsg(attr: &str, val: &Value, code: u16) -> Result<(), ZarrError> {
    let Ok(model) = CrsModel::from_epsg(code) else {
        return Ok(());
    };
    let params = extract_params_from_projjson(val);
    validate_crs_params_against_epsg(code, &model, &params).map_err(|detail| {
        ZarrError::UnsupportedCrs {
            crs: format!("EPSG:{code}"),
            detail: format!("{attr}: PROJJSON parameters contradict EPSG:{code}: {detail}"),
        }
    })
}

fn projjson_unit_to_metres(unit: Option<&Value>) -> Option<f64> {
    match unit? {
        Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
            "m" | "metre" | "meter" | "metres" | "meters" => Some(1.0),
            "km" | "kilometre" | "kilometer" => Some(1000.0),
            "foot" | "ft" | "international foot" => Some(0.3048),
            "us survey foot" | "ftus" => Some(1200.0 / 3937.0),
            _ => None,
        },
        Value::Object(obj) => obj
            .get("conversion_factor")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && *v > 0.0),
        _ => None,
    }
}

fn projjson_unit_to_degrees(unit: Option<&Value>) -> f64 {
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

fn extract_params_from_projjson(val: &Value) -> DeclaredCrsParams {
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
                let angle_deg = || raw * projjson_unit_to_degrees(pobj.get("unit"));
                let len_m = || raw * projjson_unit_to_metres(pobj.get("unit")).unwrap_or(crs_unit_m);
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
                    | "scale factor on initial line" => out.k0 = Some(raw),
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
        }
    }

    out
}

fn extract_epsg_from_projjson_id(id: &Value) -> Option<u16> {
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

fn extract_epsg_from_projjson(val: &Value) -> Option<u16> {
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

fn parse_epsg_str(s: &str) -> Option<u16> {
    let trimmed = s.trim();
    if trimmed.len() < 5 || !trimmed.is_char_boundary(5) || !trimmed[..5].eq_ignore_ascii_case("epsg:") {
        return None;
    }
    trimmed[5..].trim().parse::<u16>().ok().filter(|&c| c > 0)
}

/// Re-export canonical WKT EPSG extraction from `cogzilla-proj`.
pub use cogzilla_proj::extract_epsg_from_wkt;

fn parse_cf_ellipsoid(attrs: &BTreeMap<String, Value>) -> Ellipsoid {
    let semi_major = attr_f64(attrs, "semi_major_axis");
    let earth_radius = attr_f64(attrs, "earth_radius");
    let a = semi_major.or(earth_radius).unwrap_or(6_378_137.0);
    if let Some(inv_f) = attr_f64(attrs, "inverse_flattening") {
        return Ellipsoid::new(a, inv_f);
    }
    if let Some(b) = attr_f64(attrs, "semi_minor_axis") {
        if (a - b).abs() < 1e-9 {
            return Ellipsoid::new(a, 0.0);
        }
        let inv_f = a / (a - b);
        return Ellipsoid::new(a, inv_f);
    }
    if semi_major.is_none() && earth_radius.is_some() {
        return Ellipsoid::new(a, 0.0);
    }
    Ellipsoid::new(a, 298.257_223_563)
}

fn attr_f64(attrs: &BTreeMap<String, Value>, key: &str) -> Option<f64> {
    attrs.get(key).and_then(Value::as_f64)
}

fn require_attr_f64(
    attrs: &BTreeMap<String, Value>,
    key: &'static str,
    proj: &str,
) -> Result<f64, ZarrError> {
    attr_f64(attrs, key).ok_or_else(|| ZarrError::UnsupportedCrs {
        crs: proj.to_string(),
        detail: format!("CF grid_mapping {proj:?} is missing required parameter {key:?}"),
    })
}

fn attr_f64_list(attrs: &BTreeMap<String, Value>, key: &str) -> Vec<f64> {
    match attrs.get(key) {
        Some(Value::Array(arr)) => arr.iter().filter_map(Value::as_f64).collect(),
        Some(Value::Number(n)) => n.as_f64().into_iter().collect(),
        _ => Vec::new(),
    }
}

fn require_two_parallels(
    attrs: &BTreeMap<String, Value>,
    proj: &str,
) -> Result<(f64, f64), ZarrError> {
    let list = attr_f64_list(attrs, "standard_parallel");
    match list.as_slice() {
        [p1, p2, ..] => Ok((*p1, *p2)),
        [p1] => Ok((*p1, *p1)),
        [] => Err(ZarrError::UnsupportedCrs {
            crs: proj.to_string(),
            detail: format!("CF grid_mapping {proj:?} is missing standard_parallel"),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MemoryStore, ZarrHierarchy};

    #[test]
    fn extracts_epsg_from_wkt1_and_wkt2() {
        let wkt1 = r#"PROJCS["WGS 84 / Pseudo-Mercator",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]],AUTHORITY["EPSG","6326"]],UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],AUTHORITY["EPSG","4326"]],UNIT["metre",1,AUTHORITY["EPSG","9001"]],AUTHORITY["EPSG","3857"]]"#;
        assert_eq!(extract_epsg_from_wkt(wkt1), Some(3857));

        let wkt2 = r#"PROJCRS["WGS 84 / UTM zone 10N",ID["EPSG",32610]]"#;
        assert_eq!(extract_epsg_from_wkt(wkt2), Some(32610));

        // Inner-only unit authority must NOT be misread as CRS EPSG
        let no_outer = r#"PROJCS["Custom",UNIT["metre",1,AUTHORITY["EPSG","9001"]]]"#;
        assert_eq!(extract_epsg_from_wkt(no_outer), None);
    }

    #[tokio::test]
    async fn geozarr_proj_and_unmodellable_crs_are_handled_explicitly() {
        // 1. GeoZarr `proj:code`
        let mut s1 = MemoryStore::new();
        let root1 = serde_json::json!({
            "zarr_format": 3,
            "node_type": "group",
            "attributes": {},
            "consolidated_metadata": {
                "kind": "inline",
                "metadata": {
                    "band": {
                        "zarr_format": 3, "node_type": "array", "shape": [8, 8],
                        "data_type": "float32",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [8, 8]}},
                        "codecs": ["bytes"], "fill_value": "NaN",
                        "attributes": {"proj:code": "EPSG:32610"}
                    }
                }
            }
        });
        s1.insert("zarr.json", serde_json::to_vec(&root1).unwrap());
        let h1 = ZarrHierarchy::open(&s1).await.unwrap();
        let g1 = h1.group(None).unwrap();
        let crs1 = resolve_crs(&g1, g1.array("band").unwrap()).unwrap();
        assert_eq!(crs1.epsg, Some(32610));
        assert!(matches!(crs1.model, CrsModel::TransverseMercator(_)));

        // 2. Unmodellable CF grid_mapping must return UnsupportedCrs (never silent 4326!)
        let mut s2 = MemoryStore::new();
        let root2 = serde_json::json!({
            "zarr_format": 3,
            "node_type": "group",
            "attributes": {},
            "consolidated_metadata": {
                "kind": "inline",
                "metadata": {
                    "gm": {
                        "zarr_format": 3, "node_type": "array", "shape": [],
                        "data_type": "int32",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": []}},
                        "codecs": ["bytes"], "fill_value": 0,
                        "attributes": {"grid_mapping_name": "polyconic"}
                    },
                    "band": {
                        "zarr_format": 3, "node_type": "array", "shape": [8, 8],
                        "data_type": "float32",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [8, 8]}},
                        "codecs": ["bytes"], "fill_value": "NaN",
                        "attributes": {"grid_mapping": "gm"}
                    }
                }
            }
        });
        s2.insert("zarr.json", serde_json::to_vec(&root2).unwrap());
        let h2 = ZarrHierarchy::open(&s2).await.unwrap();
        let g2 = h2.group(None).unwrap();
        let err = resolve_crs(&g2, g2.array("band").unwrap()).unwrap_err();
        assert!(
            matches!(&err, ZarrError::UnsupportedCrs { crs, .. } if crs == "polyconic"),
            "{err}"
        );
    }

    #[tokio::test]
    async fn resolves_cf_geos_omerc_rotated_pole_and_krovak_with_units() {
        let mut s = MemoryStore::new();
        let root = serde_json::json!({
            "zarr_format": 3,
            "node_type": "group",
            "attributes": {},
            "consolidated_metadata": {
                "kind": "inline",
                "metadata": {
                    "gm_geos_x": {
                        "zarr_format": 3, "node_type": "array", "shape": [],
                        "data_type": "int32",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": []}},
                        "codecs": ["bytes"], "fill_value": 0,
                        "attributes": {
                            "grid_mapping_name": "geostationary",
                            "perspective_point_height": 35_786_023.0,
                            "longitude_of_projection_origin": -75.0,
                            "sweep_angle_axis": "x",
                            "semi_major_axis": 6_378_137.0,
                            "inverse_flattening": 298.257_222_101
                        }
                    },
                    "gm_geos_fixed": {
                        "zarr_format": 3, "node_type": "array", "shape": [],
                        "data_type": "int32",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": []}},
                        "codecs": ["bytes"], "fill_value": 0,
                        "attributes": {
                            "grid_mapping_name": "geostationary",
                            "perspective_point_height": 35_785_831.0,
                            "longitude_of_projection_origin": 0.0,
                            "fixed_angle_axis": "x"
                        }
                    },
                    "gm_omerc": {
                        "zarr_format": 3, "node_type": "array", "shape": [],
                        "data_type": "int32",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": []}},
                        "codecs": ["bytes"], "fill_value": 0,
                        "attributes": {
                            "grid_mapping_name": "oblique_mercator",
                            "latitude_of_projection_origin": 27.5,
                            "longitude_of_projection_origin": 52.6,
                            "azimuth_of_central_line": 10.0,
                            "scale_factor_at_projection_origin": 0.9998
                        }
                    },
                    "gm_rot": {
                        "zarr_format": 3, "node_type": "array", "shape": [],
                        "data_type": "int32",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": []}},
                        "codecs": ["bytes"], "fill_value": 0,
                        "attributes": {
                            "grid_mapping_name": "rotated_latitude_longitude",
                            "grid_north_pole_latitude": 39.25,
                            "grid_north_pole_longitude": -162.0,
                            "north_pole_grid_longitude": 0.0
                        }
                    },
                    "gm_krovak": {
                        "zarr_format": 3, "node_type": "array", "shape": [],
                        "data_type": "int32",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": []}},
                        "codecs": ["bytes"], "fill_value": 0,
                        "attributes": {
                            "grid_mapping_name": "krovak",
                            "crs_wkt": "PROJCRS[\"S-JTSK / Krovak East North\",ID[\"EPSG\",5514]]"
                        }
                    },
                    "b_geos": {
                        "zarr_format": 3, "node_type": "array", "shape": [8, 8],
                        "data_type": "float32",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [8, 8]}},
                        "codecs": ["bytes"], "fill_value": "NaN",
                        "attributes": {"grid_mapping": "gm_geos_x"}
                    },
                    "b_geos_fixed": {
                        "zarr_format": 3, "node_type": "array", "shape": [8, 8],
                        "data_type": "float32",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [8, 8]}},
                        "codecs": ["bytes"], "fill_value": "NaN",
                        "attributes": {"grid_mapping": "gm_geos_fixed"}
                    },
                    "b_omerc": {
                        "zarr_format": 3, "node_type": "array", "shape": [8, 8],
                        "data_type": "float32",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [8, 8]}},
                        "codecs": ["bytes"], "fill_value": "NaN",
                        "attributes": {"grid_mapping": "gm_omerc"}
                    },
                    "b_rot": {
                        "zarr_format": 3, "node_type": "array", "shape": [8, 8],
                        "data_type": "float32",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [8, 8]}},
                        "codecs": ["bytes"], "fill_value": "NaN",
                        "attributes": {"grid_mapping": "gm_rot"}
                    },
                    "b_krovak": {
                        "zarr_format": 3, "node_type": "array", "shape": [8, 8],
                        "data_type": "float32",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [8, 8]}},
                        "codecs": ["bytes"], "fill_value": "NaN",
                        "attributes": {"grid_mapping": "gm_krovak"}
                    }
                }
            }
        });
        s.insert("zarr.json", serde_json::to_vec(&root).unwrap());
        let h = ZarrHierarchy::open(&s).await.unwrap();
        let g = h.group(None).unwrap();

        let geos_rad = resolve_crs_with_units(&g, g.array("b_geos").unwrap(), Some("rad"), Some("rad")).unwrap();
        assert!((geos_rad.model.linear_unit_metres() - 35_786_023.0).abs() < 1e-6);
        let geos_m = resolve_crs_with_units(&g, g.array("b_geos").unwrap(), Some("m"), Some("m")).unwrap();
        assert!((geos_m.model.linear_unit_metres() - 1.0).abs() < 1e-9);
        assert!(resolve_crs_with_units(&g, g.array("b_geos").unwrap(), Some("rad"), Some("m")).is_err());

        let geos_fixed = resolve_crs(&g, g.array("b_geos_fixed").unwrap()).unwrap();
        assert!(matches!(geos_fixed.model, CrsModel::Geostationary(p) if p.sweep == SweepAxis::Y));

        let omerc = resolve_crs(&g, g.array("b_omerc").unwrap()).unwrap();
        assert!(matches!(omerc.model, CrsModel::HotineObliqueMercator(_)));

        let rot = resolve_crs(&g, g.array("b_rot").unwrap()).unwrap();
        assert!(matches!(rot.model, CrsModel::RotatedPole(_)));

        let krovak = resolve_crs(&g, g.array("b_krovak").unwrap()).unwrap();
        assert_eq!(krovak.epsg, Some(5514));
        assert!(matches!(krovak.model, CrsModel::DatumShifted { .. }));
    }

    async fn resolve_with_attrs(
        group_attrs: serde_json::Value,
        array_attrs: serde_json::Value,
    ) -> Result<ZarrCrs, ZarrError> {
        let mut s = MemoryStore::new();
        let root = serde_json::json!({
            "zarr_format": 3,
            "node_type": "group",
            "attributes": group_attrs,
            "consolidated_metadata": {
                "kind": "inline",
                "metadata": {
                    "band": {
                        "zarr_format": 3, "node_type": "array", "shape": [8, 8],
                        "data_type": "float32",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [8, 8]}},
                        "codecs": ["bytes"], "fill_value": "NaN",
                        "attributes": array_attrs
                    }
                }
            }
        });
        s.insert("zarr.json", serde_json::to_vec(&root).unwrap());
        let h = ZarrHierarchy::open(&s).await.unwrap();
        let g = h.group(None).unwrap();
        resolve_crs(&g, g.array("band").unwrap())
    }

    #[tokio::test]
    async fn resolves_crs_wkt2_projjson_and_string_codes_issue_1266() {
        let wkt2_utm11 = r#"PROJCRS["WGS 84 / UTM zone 11N",BASEGEOGCRS["WGS 84",DATUM["World Geodetic System 1984",ELLIPSOID["WGS 84",6378137,298.257223563,LENGTHUNIT["metre",1]]],PRIMEM["Greenwich",0,ANGLEUNIT["degree",0.0174532925199433]],ID["EPSG",4326]],CONVERSION["UTM zone 11N",METHOD["Transverse Mercator",ID["EPSG",9807]]],CS[Cartesian,2],AXIS["(E)",east,ORDER[1],LENGTHUNIT["metre",1]],AXIS["(N)",north,ORDER[2],LENGTHUNIT["metre",1]],ID["EPSG",32611]]"#;
        let projjson_utm11 = serde_json::json!({
            "$schema": "https://proj.org/schemas/v0.7/projjson.schema.json",
            "type": "ProjectedCRS",
            "name": "WGS 84 / UTM zone 11N",
            "base_crs": { "name": "WGS 84", "id": { "authority": "EPSG", "code": 4326 } },
            "id": { "authority": "EPSG", "code": 32611 }
        });

        // 1. Group attribute `crs: "EPSG:32611"`
        let c = resolve_with_attrs(
            serde_json::json!({"crs": "EPSG:32611"}),
            serde_json::json!({}),
        )
        .await
        .unwrap();
        assert_eq!(c.epsg, Some(32611));
        assert!(matches!(c.model, CrsModel::TransverseMercator(_)));

        // 1b. Array attribute `crs` as WKT2 and PROJJSON object
        let c = resolve_with_attrs(
            serde_json::json!({}),
            serde_json::json!({"crs": wkt2_utm11}),
        )
        .await
        .unwrap();
        assert_eq!(c.epsg, Some(32611));

        let c = resolve_with_attrs(
            serde_json::json!({}),
            serde_json::json!({"crs": projjson_utm11.clone()}),
        )
        .await
        .unwrap();
        assert_eq!(c.epsg, Some(32611));

        // 2. `proj:wkt2` only
        let c = resolve_with_attrs(
            serde_json::json!({"proj:wkt2": wkt2_utm11}),
            serde_json::json!({}),
        )
        .await
        .unwrap();
        assert_eq!(c.epsg, Some(32611));

        // 3. `proj:projjson` only (numeric code, string code, `ids` array, JSON-encoded string)
        let c = resolve_with_attrs(
            serde_json::json!({"proj:projjson": projjson_utm11}),
            serde_json::json!({}),
        )
        .await
        .unwrap();
        assert_eq!(c.epsg, Some(32611));

        let c = resolve_with_attrs(
            serde_json::json!({
                "proj:projjson": {
                    "type": "ProjectedCRS",
                    "id": { "authority": "epsg", "code": "32611" }
                }
            }),
            serde_json::json!({}),
        )
        .await
        .unwrap();
        assert_eq!(c.epsg, Some(32611));

        let c = resolve_with_attrs(
            serde_json::json!({
                "proj:projjson": {
                    "type": "ProjectedCRS",
                    "ids": [{ "authority": "EPSG", "code": 32611 }]
                }
            }),
            serde_json::json!({}),
        )
        .await
        .unwrap();
        assert_eq!(c.epsg, Some(32611));

        // 4. String-valued `proj:epsg` and `epsg` (both bare digits and `EPSG:n`)
        for (k, v) in [
            ("proj:epsg", "32611"),
            ("proj:epsg", "EPSG:32611"),
            ("epsg", "32611"),
            ("epsg", "epsg:32611"),
            ("epsg_code", "32611"),
        ] {
            let c = resolve_with_attrs(
                serde_json::json!({k: v}),
                serde_json::json!({}),
            )
            .await
            .unwrap();
            assert_eq!(c.epsg, Some(32611), "failed for {k}={v}");
        }

        // 5. Control: numeric `proj:epsg: 26711` resolves with datum shift
        let c = resolve_with_attrs(
            serde_json::json!({"proj:epsg": 26711}),
            serde_json::json!({}),
        )
        .await
        .unwrap();
        assert_eq!(c.epsg, Some(26711));
        assert!(matches!(c.model, CrsModel::DatumShifted { .. }));

        // 6. Combined `proj:wkt2` (no authority) + `proj:projjson` (with EPSG id) resolves
        let c = resolve_with_attrs(
            serde_json::json!({
                "proj:wkt2": r#"PROJCRS["Custom",CS[Cartesian,2]]"#,
                "proj:projjson": {
                    "type": "ProjectedCRS",
                    "id": { "authority": "EPSG", "code": 32611 }
                }
            }),
            serde_json::json!({}),
        )
        .await
        .unwrap();
        assert_eq!(c.epsg, Some(32611));
    }

    #[tokio::test]
    async fn refuses_uninterpretable_crs_attributes_naming_the_attribute_issue_1266() {
        let cases: &[(&str, serde_json::Value)] = &[
            // `proj:wkt2` without authority / unparseable / empty / wrong type
            (
                "proj:wkt2",
                serde_json::json!({"proj:wkt2": r#"PROJCRS["Custom",UNIT["metre",1,ID["EPSG",9001]]]"#}),
            ),
            ("proj:wkt2", serde_json::json!({"proj:wkt2": "not valid wkt"})),
            ("proj:wkt2", serde_json::json!({"proj:wkt2": ""})),
            ("proj:wkt2", serde_json::json!({"proj:wkt2": 42})),
            // `proj:projjson` without top-level EPSG id (must NOT fall back to base_crs.id = 4326!)
            (
                "proj:projjson",
                serde_json::json!({
                    "proj:projjson": {
                        "type": "ProjectedCRS",
                        "name": "Custom Local",
                        "base_crs": { "name": "WGS 84", "id": { "authority": "EPSG", "code": 4326 } }
                    }
                }),
            ),
            (
                "proj:projjson",
                serde_json::json!({
                    "proj:projjson": {
                        "type": "GeographicCRS",
                        "id": { "authority": "OGC", "code": "CRS84" }
                    }
                }),
            ),
            ("proj:projjson", serde_json::json!({"proj:projjson": 123})),
            // Invalid `proj:epsg`, `epsg`, `crs`
            ("proj:epsg", serde_json::json!({"proj:epsg": "not-a-code"})),
            ("proj:epsg", serde_json::json!({"proj:epsg": -1})),
            ("proj:epsg", serde_json::json!({"proj:epsg": true})),
            ("epsg", serde_json::json!({"epsg": "abc"})),
            ("crs", serde_json::json!({"crs": "urn:ogc:def:crs:EPSG::32611"})),
            ("crs", serde_json::json!({"crs": {"type": "ProjectedCRS", "name": "No ID"}})),
            ("crs", serde_json::json!({"crs": 32611})),
            // Controls: WKT without authority and non-EPSG `proj:code`
            (
                "crs_wkt",
                serde_json::json!({"crs_wkt": r#"PROJCS["Custom",UNIT["metre",1]]"#}),
            ),
            (
                "proj:code",
                serde_json::json!({"proj:code": "urn:ogc:def:crs:EPSG::32611"}),
            ),
        ];

        for (expected_attr, group_attrs) in cases {
            let err = resolve_with_attrs(group_attrs.clone(), serde_json::json!({}))
                .await
                .unwrap_err();
            assert!(
                matches!(err, ZarrError::UnsupportedCrs { .. }),
                "expected UnsupportedCrs for {expected_attr} ({group_attrs}), got {err:?}"
            );
            let msg = err.to_string();
            assert!(
                msg.contains(expected_attr),
                "error for {group_attrs} should name {expected_attr:?}, got: {msg}"
            );
        }
    }

    #[tokio::test]
    async fn default_epsg_4326_applies_only_for_no_crs_with_geographic_coords() {
        let make_store = |xs: &[f64], ys: &[f64], group_attrs: serde_json::Value| {
            let mut s = MemoryStore::new();
            let x_bytes: Vec<u8> = xs.iter().flat_map(|v| v.to_le_bytes()).collect();
            let y_bytes: Vec<u8> = ys.iter().flat_map(|v| v.to_le_bytes()).collect();
            let root = serde_json::json!({
                "zarr_format": 3,
                "node_type": "group",
                "attributes": group_attrs,
                "consolidated_metadata": {
                    "kind": "inline",
                    "metadata": {
                        "x": {
                            "zarr_format": 3, "node_type": "array", "shape": [xs.len()],
                            "data_type": "float64",
                            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [xs.len()]}},
                            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                            "fill_value": "NaN",
                            "dimension_names": ["x"],
                            "attributes": {}
                        },
                        "y": {
                            "zarr_format": 3, "node_type": "array", "shape": [ys.len()],
                            "data_type": "float64",
                            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [ys.len()]}},
                            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                            "fill_value": "NaN",
                            "dimension_names": ["y"],
                            "attributes": {}
                        },
                        "band": {
                            "zarr_format": 3, "node_type": "array", "shape": [ys.len(), xs.len()],
                            "data_type": "float32",
                            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [ys.len(), xs.len()]}},
                            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                            "fill_value": "NaN",
                            "dimension_names": ["y", "x"],
                            "attributes": {}
                        }
                    }
                }
            });
            s.insert("zarr.json", serde_json::to_vec(&root).unwrap());
            s.insert("x/c/0", x_bytes);
            s.insert("y/c/0", y_bytes);
            s
        };

        // Geographic coordinates with no CRS -> defaults to EPSG:4326
        let s_geo = make_store(
            &[-120.0, -119.0, -118.0, -117.0],
            &[35.0, 34.0, 33.0, 32.0],
            serde_json::json!({}),
        );
        let h_geo = ZarrHierarchy::open(&s_geo).await.unwrap();
        let g_geo = h_geo.group(None).unwrap();
        let geo = crate::resolve_geo(&s_geo, &g_geo, g_geo.array("band").unwrap())
            .await
            .unwrap();
        assert_eq!(geo.crs.epsg, Some(4326));
        assert!(geo.crs.model.is_geographic());

        // Projected UTM coordinates with NO CRS -> refused with UnsupportedCrs
        let s_utm_nocrs = make_store(
            &[400_000.0, 400_030.0, 400_060.0, 400_090.0],
            &[3_800_000.0, 3_799_970.0, 3_799_940.0, 3_799_910.0],
            serde_json::json!({}),
        );
        let h_utm = ZarrHierarchy::open(&s_utm_nocrs).await.unwrap();
        let g_utm = h_utm.group(None).unwrap();
        let err = crate::resolve_geo(&s_utm_nocrs, &g_utm, g_utm.array("band").unwrap())
            .await
            .unwrap_err();
        assert!(matches!(err, ZarrError::UnsupportedCrs { .. }), "{err:?}");

        // Same UTM coordinates WITH `crs: "EPSG:32611"` -> resolves cleanly
        let s_utm = make_store(
            &[400_000.0, 400_030.0, 400_060.0, 400_090.0],
            &[3_800_000.0, 3_799_970.0, 3_799_940.0, 3_799_910.0],
            serde_json::json!({"crs": "EPSG:32611"}),
        );
        let h_utm_ok = ZarrHierarchy::open(&s_utm).await.unwrap();
        let g_utm_ok = h_utm_ok.group(None).unwrap();
        let geo_utm = crate::resolve_geo(&s_utm, &g_utm_ok, g_utm_ok.array("band").unwrap())
            .await
            .unwrap();
        assert_eq!(geo_utm.crs.epsg, Some(32611));
        assert!(matches!(geo_utm.crs.model, CrsModel::TransverseMercator(_)));
    }

    #[tokio::test]
    async fn refuses_wkt_and_projjson_epsg_parameter_contradictions_issue_1267() {
        async fn resolve_with_group_attrs(attrs: Value) -> Result<ZarrCrs, ZarrError> {
            let mut store = MemoryStore::new();
            let root = serde_json::json!({
                "zarr_format": 3,
                "node_type": "group",
                "attributes": attrs,
                "consolidated_metadata": {
                    "kind": "inline",
                    "metadata": {
                        "band": {
                            "zarr_format": 3,
                            "node_type": "array",
                            "shape": [4, 4],
                            "data_type": "float32",
                            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 4]}},
                            "chunk_key_encoding": {"name": "default"},
                            "fill_value": 0.0,
                            "codecs": [{"name": "bytes"}],
                            "attributes": {}
                        }
                    }
                }
            });
            store.insert("zarr.json", serde_json::to_vec(&root).unwrap());
            let h = ZarrHierarchy::open(&store).await.unwrap();
            let g = h.group(None).unwrap();
            resolve_crs(&g, g.array("band").unwrap())
        }

        // NAD27 / Clarke 1866 UTM 11N WKT1 with contradicting AUTHORITY["EPSG","32611"]
        let nad27_as_32611_wkt1 = concat!(
            r#"PROJCS["NAD27 / UTM 11N",GEOGCS["NAD27",DATUM["North_American_Datum_1927","#,
            r#"SPHEROID["Clarke 1866",6378206.4,294.978698213898]],PRIMEM["Greenwich",0],"#,
            r#"UNIT["degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],"#,
            r#"PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",-117],"#,
            r#"PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",500000],"#,
            r#"PARAMETER["false_northing",0],UNIT["metre",1],AUTHORITY["EPSG","32611"]]"#,
        );
        // Same contradiction in WKT2
        let nad27_as_32611_wkt2 = concat!(
            r#"PROJCRS["NAD27 / UTM 11N",BASEGEOGCRS["NAD27","#,
            r#"DATUM["North American Datum 1927","#,
            r#"ELLIPSOID["Clarke 1866",6378206.4,294.978698213898,LENGTHUNIT["metre",1]]]],"#,
            r#"CONVERSION["UTM 11N",METHOD["Transverse Mercator"],"#,
            r#"PARAMETER["Longitude of natural origin",-117]],"#,
            r#"CS[Cartesian,2],AXIS["E",east,LENGTHUNIT["metre",1]],ID["EPSG",32611]]"#,
        );
        // Reverse: WGS84 UTM 11N WKT1 with contradicting AUTHORITY["EPSG","26711"] (NAD27)
        let wgs84_as_26711_wkt1 = concat!(
            r#"PROJCS["WGS 84 / UTM 11N",GEOGCS["WGS 84",DATUM["WGS_1984","#,
            r#"SPHEROID["WGS 84",6378137,298.257223563]]],PROJECTION["Transverse_Mercator"],"#,
            r#"PARAMETER["central_meridian",-117],PARAMETER["scale_factor",0.9996],"#,
            r#"PARAMETER["false_easting",500000],PARAMETER["false_northing",0],"#,
            r#"UNIT["metre",1],AUTHORITY["EPSG","26711"]]"#,
        );
        // Projection method mismatch (LCC with EPSG:32611)
        let lcc_as_32611 = concat!(
            r#"PROJCS["Custom LCC",GEOGCS["WGS 84",DATUM["WGS_1984","#,
            r#"SPHEROID["WGS 84",6378137,298.257223563]]],"#,
            r#"PROJECTION["Lambert_Conformal_Conic_2SP"],AUTHORITY["EPSG","32611"]]"#,
        );
        // Central meridian mismatch (UTM 10N -123 with EPSG:32611 = -117)
        let zone10_as_32611 = concat!(
            r#"PROJCS["UTM 10N",GEOGCS["WGS 84",DATUM["WGS_1984","#,
            r#"SPHEROID["WGS 84",6378137,298.257223563]]],PROJECTION["Transverse_Mercator"],"#,
            r#"PARAMETER["central_meridian",-123],AUTHORITY["EPSG","32611"]]"#,
        );
        // Contradicting PROJJSON (NAD27 datum / Clarke 1866 ellipsoid + id EPSG:32611)
        let nad27_as_32611_projjson = serde_json::json!({
            "type": "ProjectedCRS",
            "name": "NAD27 / UTM 11N",
            "base_crs": {
                "name": "NAD27",
                "datum": {
                    "name": "North American Datum 1927",
                    "ellipsoid": {
                        "name": "Clarke 1866",
                        "semi_major_axis": 6378206.4,
                        "inverse_flattening": 294.978698213898
                    }
                }
            },
            "conversion": {
                "method": {"name": "Transverse Mercator"},
                "parameters": [
                    {"name": "Longitude of natural origin", "value": -117.0, "unit": "degree"}
                ]
            },
            "id": {"authority": "EPSG", "code": 32611}
        });

        let bad_cases = [
            serde_json::json!({"crs_wkt": nad27_as_32611_wkt1}),
            serde_json::json!({"spatial_ref": nad27_as_32611_wkt1}),
            serde_json::json!({"proj:wkt2": nad27_as_32611_wkt2}),
            serde_json::json!({"crs": nad27_as_32611_wkt1}),
            serde_json::json!({"crs_wkt": wgs84_as_26711_wkt1}),
            serde_json::json!({"crs_wkt": lcc_as_32611}),
            serde_json::json!({"crs_wkt": zone10_as_32611}),
            serde_json::json!({"proj:projjson": nad27_as_32611_projjson}),
            serde_json::json!({"crs": nad27_as_32611_projjson}),
        ];
        for attrs in bad_cases {
            let err = resolve_with_group_attrs(attrs.clone()).await.unwrap_err();
            match &err {
                ZarrError::UnsupportedCrs { detail, .. } => {
                    assert!(
                        detail.contains("contradict"),
                        "expected mismatch detail for {attrs}, got: {detail}"
                    );
                }
                other => panic!("expected UnsupportedCrs for {attrs}, got {other:?}"),
            }
        }

        // Valid consistent WKTs still resolve cleanly
        let valid_wgs84_32611 = concat!(
            r#"PROJCS["WGS 84 / UTM 11N",GEOGCS["WGS 84",DATUM["WGS_1984","#,
            r#"SPHEROID["WGS 84",6378137,298.257223563]]],PROJECTION["Transverse_Mercator"],"#,
            r#"PARAMETER["central_meridian",-117],PARAMETER["scale_factor",0.9996],"#,
            r#"PARAMETER["false_easting",500000],PARAMETER["false_northing",0],"#,
            r#"UNIT["metre",1],AUTHORITY["EPSG","32611"]]"#,
        );
        let valid_nad27_26711 = concat!(
            r#"PROJCS["NAD27 / UTM 11N",GEOGCS["NAD27",DATUM["North_American_Datum_1927","#,
            r#"SPHEROID["Clarke 1866",6378206.4,294.978698213898]]],PROJECTION["Transverse_Mercator"],"#,
            r#"PARAMETER["central_meridian",-117],PARAMETER["scale_factor",0.9996],"#,
            r#"PARAMETER["false_easting",500000],PARAMETER["false_northing",0],"#,
            r#"UNIT["metre",1],AUTHORITY["EPSG","26711"]]"#,
        );
        let c1 = resolve_with_group_attrs(serde_json::json!({"crs_wkt": valid_wgs84_32611}))
            .await
            .unwrap();
        assert_eq!(c1.epsg, Some(32611));
        let c2 = resolve_with_group_attrs(serde_json::json!({"crs_wkt": valid_nad27_26711}))
            .await
            .unwrap();
        assert_eq!(c2.epsg, Some(26711));
    }

    async fn resolve_cf_grid_mapping(gm_attrs: Value) -> Result<ZarrCrs, ZarrError> {
        let mut s = MemoryStore::new();
        let root = serde_json::json!({
            "zarr_format": 3,
            "node_type": "group",
            "attributes": {},
            "consolidated_metadata": {
                "kind": "inline",
                "metadata": {
                    "spatial_ref": {
                        "zarr_format": 3, "node_type": "array", "shape": [],
                        "data_type": "int32",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": []}},
                        "codecs": ["bytes"], "fill_value": 0,
                        "attributes": gm_attrs
                    },
                    "band": {
                        "zarr_format": 3, "node_type": "array", "shape": [20, 36],
                        "data_type": "float32",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [20, 36]}},
                        "codecs": ["bytes"], "fill_value": "NaN",
                        "attributes": {"grid_mapping": "spatial_ref"}
                    }
                }
            }
        });
        s.insert("zarr.json", serde_json::to_vec(&root).unwrap());
        let h = ZarrHierarchy::open(&s).await.unwrap();
        let g = h.group(None).unwrap();
        resolve_crs(&g, g.array("band").unwrap())
    }

    #[tokio::test]
    async fn cf_mercator_uses_projection_parameters_issue_1255() {
        // 1. rioxarray EPSG:3832 (PDC Mercator: lon_0=150, k=1, x_0=0, y_0=0, WGS84)
        let crs_3832 = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "mercator",
            "longitude_of_projection_origin": 150.0,
            "scale_factor_at_projection_origin": 1.0,
            "false_easting": 0.0,
            "false_northing": 0.0,
            "semi_major_axis": 6_378_137.0,
            "inverse_flattening": 298.257_223_563,
            "crs_wkt": r#"PROJCRS["WGS 84 / PDC Mercator",ID["EPSG",3832]]"#
        }))
        .await
        .unwrap();
        assert_eq!(crs_3832.epsg, Some(3832));
        assert!(matches!(crs_3832.model, CrsModel::Mercator(_)));
        let ref_3832 = CrsModel::from_epsg(3832).unwrap();
        assert_eq!(crs_3832.model, ref_3832);
        // A point at (160.0°E, 10.0°N) must round-trip near 160°E (NOT 10°E!)
        let (x0, y0) = ref_3832.from_lonlat_deg(160.0, 10.0);
        let (lon_left, _) = crs_3832.model.to_lonlat_deg(x0 - 300.0, y0);
        let (lon_right, _) = crs_3832.model.to_lonlat_deg(x0 + 780.0, y0);
        assert!(
            (lon_left - 159.997_3).abs() < 1e-3 && (lon_right - 160.007_0).abs() < 1e-3,
            "EPSG:3832 lon range should be ~159.997..160.007, got {lon_left}..{lon_right}"
        );

        // 2. rioxarray EPSG:3994 (Mercator 41: standard_parallel=-41, lon_0=100, WGS84)
        let crs_3994 = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "mercator",
            "standard_parallel": -41.0,
            "longitude_of_projection_origin": 100.0,
            "false_easting": 0.0,
            "false_northing": 0.0,
            "semi_major_axis": 6_378_137.0,
            "inverse_flattening": 298.257_223_563,
            "crs_wkt": r#"PROJCRS["WGS 84 / Mercator 41",ID["EPSG",3994]]"#
        }))
        .await
        .unwrap();
        assert_eq!(crs_3994.epsg, Some(3994));
        assert!(matches!(crs_3994.model, CrsModel::Mercator(_)));
        let ref_3994 = CrsModel::from_epsg(3994).unwrap();
        assert_eq!(crs_3994.model, ref_3994);
        let (mx, my) = ref_3994.from_lonlat_deg(170.0, -45.0);
        let (rlon, rlat) = crs_3994.model.to_lonlat_deg(mx, my);
        assert!(
            (rlon - 170.0).abs() < 1e-9 && (rlat - (-45.0)).abs() < 1e-9,
            "EPSG:3994 point mismatch: ({rlon}, {rlat})"
        );

        // 3. CF-only 1SP (+proj=merc +lon_0=110 +k=0.997 +x_0=3900000 +y_0=900000)
        let crs_1sp = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "mercator",
            "longitude_of_projection_origin": 110.0,
            "scale_factor_at_projection_origin": 0.997,
            "false_easting": 3_900_000.0,
            "false_northing": 900_000.0,
            "semi_major_axis": 6_378_137.0,
            "inverse_flattening": 298.257_223_563
        }))
        .await
        .unwrap();
        assert_eq!(crs_1sp.epsg, None);
        let expected_1sp = CrsModel::Mercator(Mercator::new_1sp(
            Ellipsoid::WGS84,
            110.0,
            0.997,
            3_900_000.0,
            900_000.0,
        ));
        assert_eq!(crs_1sp.model, expected_1sp);
        // At origin (110°E, 0°N), easting/northing must equal false_easting/false_northing
        let (ox, oy) = crs_1sp.model.from_lonlat_deg(110.0, 0.0);
        assert!((ox - 3_900_000.0).abs() < 1e-6 && (oy - 900_000.0).abs() < 1e-6);
        // At (115°E, 5°N), verify inverse round-trip
        let (px, py) = crs_1sp.model.from_lonlat_deg(115.0, 5.0);
        let (lon, lat) = crs_1sp.model.to_lonlat_deg(px, py);
        assert!((lon - 115.0).abs() < 1e-9 && (lat - 5.0).abs() < 1e-9);

        // 4. CF-only 2SP (+lat_ts=-41 +lon_0=100)
        let crs_2sp = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "mercator",
            "standard_parallel": -41.0,
            "longitude_of_projection_origin": 100.0,
            "semi_major_axis": 6_378_137.0,
            "inverse_flattening": 298.257_223_563
        }))
        .await
        .unwrap();
        assert_eq!(crs_2sp.epsg, None);
        assert_eq!(crs_2sp.model, ref_3994);

        // 5. Controls: EPSG:3857 and EPSG:3395 reduce ONLY when all parameters match
        let crs_3857_sphere = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "mercator",
            "longitude_of_projection_origin": 0.0,
            "false_easting": 0.0,
            "false_northing": 0.0,
            "semi_major_axis": 6_378_137.0,
            "semi_minor_axis": 6_378_137.0
        }))
        .await
        .unwrap();
        assert_eq!(crs_3857_sphere.model, CrsModel::Epsg3857);

        let crs_3857_tagged = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "mercator",
            "longitude_of_projection_origin": 0.0,
            "scale_factor_at_projection_origin": 1.0,
            "false_easting": 0.0,
            "false_northing": 0.0,
            "semi_major_axis": 6_378_137.0,
            "inverse_flattening": 298.257_223_563,
            "crs_wkt": r#"PROJCRS["WGS 84 / Pseudo-Mercator",ID["EPSG",3857]]"#
        }))
        .await
        .unwrap();
        assert_eq!(crs_3857_tagged.model, CrsModel::Epsg3857);

        let crs_3395 = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "mercator",
            "longitude_of_projection_origin": 0.0,
            "scale_factor_at_projection_origin": 1.0,
            "false_easting": 0.0,
            "false_northing": 0.0,
            "semi_major_axis": 6_378_137.0,
            "inverse_flattening": 298.257_223_563
        }))
        .await
        .unwrap();
        assert_eq!(crs_3395.model, CrsModel::WorldMercator);

        // Non-canonical lon_0 with equal 6378137 axes must NOT collapse to EPSG:3857
        let crs_shifted_sphere = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "mercator",
            "longitude_of_projection_origin": 150.0,
            "semi_major_axis": 6_378_137.0,
            "semi_minor_axis": 6_378_137.0
        }))
        .await
        .unwrap();
        assert!(matches!(crs_shifted_sphere.model, CrsModel::Mercator(_)));

        // Custom earth_radius must NOT collapse to EPSG:3857
        let crs_custom_r = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "mercator",
            "earth_radius": 6_371_229.0
        }))
        .await
        .unwrap();
        assert_eq!(
            crs_custom_r.model,
            CrsModel::Mercator(Mercator::new_1sp(
                Ellipsoid::sphere(6_371_229.0),
                0.0,
                1.0,
                0.0,
                0.0,
            ))
        );
    }

    #[tokio::test]
    async fn cf_earth_radius_builds_spherical_ellipsoid_issue_1256() {
        // Direct unit check on parse_cf_ellipsoid
        let mut earth_only = BTreeMap::new();
        earth_only.insert("earth_radius".into(), serde_json::json!(6_371_229.0));
        let e_sphere = parse_cf_ellipsoid(&earth_only);
        assert_eq!(e_sphere.a, 6_371_229.0);
        assert_eq!(e_sphere.f, 0.0);
        assert_eq!(e_sphere.e, 0.0);

        // Control: semi_major_axis == semi_minor_axis also builds a sphere
        let mut equal_axes = BTreeMap::new();
        equal_axes.insert("semi_major_axis".into(), serde_json::json!(6_371_229.0));
        equal_axes.insert("semi_minor_axis".into(), serde_json::json!(6_371_229.0));
        assert_eq!(parse_cf_ellipsoid(&equal_axes), Ellipsoid::sphere(6_371_229.0));

        // Control: semi_major_axis alone (no earth_radius, no semi_minor_axis/inverse_flattening)
        // preserves WGS84 flattening
        let mut semi_major_only = BTreeMap::new();
        semi_major_only.insert("semi_major_axis".into(), serde_json::json!(6_378_137.0));
        assert_eq!(parse_cf_ellipsoid(&semi_major_only), Ellipsoid::WGS84);

        // 1. HRRR/WRF Lambert conformal conic (standard_parallel=38.5, lon_0=262.5, earth_radius=6371229)
        let lcc = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "lambert_conformal_conic",
            "standard_parallel": 38.5,
            "latitude_of_projection_origin": 38.5,
            "longitude_of_central_meridian": 262.5,
            "earth_radius": 6_371_229.0
        }))
        .await
        .unwrap();
        let expected_lcc = CrsModel::LambertConformalConic(LambertConformalConic::new_1sp(
            Ellipsoid::sphere(6_371_229.0),
            38.5,
            262.5,
            1.0,
            0.0,
            0.0,
        ));
        assert_eq!(lcc.model, expected_lcc);
        // Verify spherical vs buggy WGS84-flattened offset at a CONUS point (~1.7 km difference)
        let buggy_lcc = CrsModel::LambertConformalConic(LambertConformalConic::new_1sp(
            Ellipsoid::new(6_371_229.0, 298.257_223_563),
            38.5,
            262.5,
            1.0,
            0.0,
            0.0,
        ));
        let (sx, sy) = lcc.model.from_lonlat_deg(-105.0, 45.0);
        let (bx, by) = buggy_lcc.from_lonlat_deg(-105.0, 45.0);
        let lcc_diff = (sx - bx).hypot(sy - by);
        assert!(
            lcc_diff > 1_000.0,
            "spherical LCC should differ substantially from WGS84-flattened, diff={lcc_diff} m"
        );
        let (rlon, rlat) = lcc.model.to_lonlat_deg(sx, sy);
        let dlon = (rlon - (-105.0)).rem_euclid(360.0);
        let dlon_err = dlon.min(360.0 - dlon);
        assert!(
            dlon_err < 1e-8 && (rlat - 45.0).abs() < 1e-8,
            "spherical LCC round-trip mismatch: ({rlon}, {rlat})"
        );

        // 2. Polar stereographic with earth_radius=6371229
        let pstere = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "polar_stereographic",
            "standard_parallel": 60.0,
            "straight_vertical_longitude_from_pole": -105.0,
            "earth_radius": 6_371_229.0
        }))
        .await
        .unwrap();
        let expected_pstere = CrsModel::PolarStereographic(PolarStereographic::new(
            Ellipsoid::sphere(6_371_229.0),
            60.0,
            -105.0,
            0.0,
            0.0,
        ));
        assert_eq!(pstere.model, expected_pstere);
        let buggy_pstere = CrsModel::PolarStereographic(PolarStereographic::new(
            Ellipsoid::new(6_371_229.0, 298.257_223_563),
            60.0,
            -105.0,
            0.0,
            0.0,
        ));
        let (px, py) = pstere.model.from_lonlat_deg(-105.0, 45.0);
        let (bpx, bpy) = buggy_pstere.from_lonlat_deg(-105.0, 45.0);
        let pstere_diff = (px - bpx).hypot(py - bpy);
        assert!(
            pstere_diff > 5_000.0,
            "spherical polar stereographic should differ by km from WGS84-flattened, diff={pstere_diff} m"
        );

        // 3. Lambert azimuthal equal area with earth_radius=6370997
        let laea = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "lambert_azimuthal_equal_area",
            "latitude_of_projection_origin": 45.0,
            "longitude_of_projection_origin": -100.0,
            "earth_radius": 6_370_997.0
        }))
        .await
        .unwrap();
        let expected_laea = CrsModel::Laea(LambertAzimuthalEqualArea::new(
            Ellipsoid::sphere(6_370_997.0),
            45.0,
            -100.0,
            0.0,
            0.0,
        ));
        assert_eq!(laea.model, expected_laea);
        let buggy_laea = CrsModel::Laea(LambertAzimuthalEqualArea::new(
            Ellipsoid::new(6_370_997.0, 298.257_223_563),
            45.0,
            -100.0,
            0.0,
            0.0,
        ));
        let (lx, ly) = laea.model.from_lonlat_deg(-95.0, 50.0);
        let (blx, bly) = buggy_laea.from_lonlat_deg(-95.0, 50.0);
        let laea_diff = (lx - blx).hypot(ly - bly);
        assert!(
            laea_diff > 1_000.0,
            "spherical LAEA should differ substantially from WGS84-flattened, diff={laea_diff} m"
        );
    }
}
