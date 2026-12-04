//! CRS resolution for Zarr arrays (#368).
//!
//! Kept in one self-contained module so that as GeoZarr conventions settle (`geo-proj`, `spatial`)
//! they can move in one piece.
//!
//! Resolution priority:
//! 1. Explicit EPSG code from GeoZarr `proj:code` / `proj:epsg`, an `epsg` / `epsg_code` / `crs`
//!    attribute (numeric or string), WKT `AUTHORITY["EPSG",...]` / `ID["EPSG",...]` from
//!    `spatial_ref` / `crs_wkt` / `proj:wkt2`, or PROJJSON `id` from `proj:projjson`, validated
//!    against any accompanying WKT/PROJJSON/CF parameters so Helmert datum shifts, linear units,
//!    and the 2 m datum gate match the COG / `cogzilla-proj` path.
//! 2. CF `grid_mapping` structured attributes (`grid_mapping_name` + projection parameters) mapped
//!    directly onto `cogzilla_proj::CrsModel`, with the 2 m WGS84 datum/ellipsoid gate (or
//!    explicit `towgs84` Helmert shift) and projected coordinate linear `units` honoured.
//! 3. Default to `EPSG:4326` (`CrsModel::Geographic`) ONLY when the store declares no CRS at all
//!    (and coordinates look geographic when resolved via [`crate::resolve_geo`]).
//!    A CRS that is named/present but cannot be modelled returns `ZarrError::UnsupportedCrs`
//!    rather than silently falling back to `EPSG:4326`.

use std::collections::BTreeMap;

use cogzilla_proj::{
    AlbersEqualArea, CrsModel, CylindricalEqualArea, DeclaredCrsParams, Ellipsoid, EqualEarth,
    Geostationary, HelmertTransform, HotineObliqueMercator, HotineObliqueMercatorParams, Krovak,
    KrovakParams, LambertAzimuthalEqualArea, LambertConformalConic, Mercator, Mollweide,
    PolarStereographic, RotatedPole, Sinusoidal, SweepAxis, TransverseMercator, validate_crs_params_against_epsg,
    validate_crs_params_against_model_with_ellipsoid, validate_wkt_against_epsg,
    validate_wkt_against_model_with_ellipsoid,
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

    let cf_gm = gm_attrs.and_then(|attrs| {
        attrs
            .get("grid_mapping_name")
            .and_then(Value::as_str)
            .map(|name| (name, attrs))
    });

    // Resolve CRS by declaration scope before attribute spelling (#1700):
    //   1. Variable's CF `grid_mapping` (or implicit `spatial_ref` / `crs` variable),
    //   2. Variable/array attributes,
    //   3. Group-level attributes (inherited default).
    // Within each scope, simultaneous CRS declarations (e.g. EPSG + WKT/PROJJSON, or
    // authority-less WKT/PROJJSON + CF `grid_mapping_name`) are checked for agreement and return
    // an explicit conflict error if they disagree. An unresolved CRS declaration in a higher
    // scope surfaces its error immediately instead of silently inheriting a lower-scope default.

    // Scope 1: variable's grid_mapping
    if let Some(gm) = gm_attrs {
        let res = resolve_crs_in_scope("grid_mapping", gm)?;
        if let Some(mut crs) = res.crs {
            finalize_epsg_crs(&mut crs, cf_gm, x_units, y_units, gm_attrs)?;
            return Ok((crs, false));
        }
        // CF-only `grid_mapping_name` (or valid authority-less WKT/PROJJSON -> CF fallback) in
        // Scope 1. Hard errors from malformed WKT, parameter contradictions, or unsupported EPSG
        // codes have already been returned above.
        if let Some((gm_proj, attrs)) = cf_gm {
            let crs = crs_from_cf_grid_mapping(gm_proj, attrs, x_units, y_units)?;
            let cf_ellip = explicit_cf_ellipsoid_for_validation(&crs.model, attrs);
            for (wkt_attr, wkt) in res.authorityless_wkts {
                validate_wkt_against_model_with_ellipsoid(
                    wkt,
                    &crs.description,
                    &crs.model,
                    cf_ellip,
                )
                .map_err(|detail| ZarrError::UnsupportedCrs {
                    crs: crs.description.clone(),
                    detail: format!(
                        "conflicting CRS declarations in grid_mapping: {wkt_attr} contradicts CF grid_mapping ({}): {detail}",
                        crs.description
                    ),
                })?;
            }
            for (pj_attr, pj_val) in res.authorityless_projjsons {
                let params = extract_params_from_projjson(&pj_val);
                validate_crs_params_against_model_with_ellipsoid(
                    &crs.description,
                    &crs.model,
                    cf_ellip,
                    &params,
                )
                .map_err(|detail| ZarrError::UnsupportedCrs {
                    crs: crs.description.clone(),
                    detail: format!(
                        "conflicting CRS declarations in grid_mapping: {pj_attr} contradicts CF grid_mapping ({}): {detail}",
                        crs.description
                    ),
                })?;
            }
            return Ok((crs, false));
        }
        if let Some(err) = res.soft_err {
            return Err(err);
        }
    }

    // Scope 2: variable/array attributes
    {
        let res = resolve_crs_in_scope("array attributes", &meta.attributes)?;
        if let Some(mut crs) = res.crs {
            finalize_epsg_crs(&mut crs, None, x_units, y_units, gm_attrs)?;
            return Ok((crs, false));
        }
        if let Some(err) = res.soft_err {
            return Err(err);
        }
    }

    // Scope 3: group-level attributes (inherited default)
    {
        let res = resolve_crs_in_scope("group attributes", group.attributes())?;
        if let Some(mut crs) = res.crs {
            finalize_epsg_crs(&mut crs, None, x_units, y_units, gm_attrs)?;
            return Ok((crs, false));
        }
        if let Some(err) = res.soft_err {
            return Err(err);
        }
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

fn finalize_epsg_crs(
    crs: &mut ZarrCrs,
    cf_gm: Option<(&str, &BTreeMap<String, Value>)>,
    x_units: Option<&str>,
    y_units: Option<&str>,
    gm_attrs: Option<&BTreeMap<String, Value>>,
) -> Result<(), ZarrError> {
    let explicit_linear_unit = if crs.model.is_geographic()
        || matches!(crs.model.unshifted(), CrsModel::RotatedPole(_))
    {
        None
    } else if let CrsModel::Geostationary(geos) = crs.model.unshifted() {
        let h = geos.h;
        let parse_geos_unit = |u: Option<&str>| -> Result<Option<f64>, ZarrError> {
            let Some(raw) = u.map(str::trim).filter(|s| !s.is_empty()) else {
                return Ok(None);
            };
            match raw.to_ascii_lowercase().as_str() {
                "rad" | "radian" | "radians" => Ok(Some(h)),
                _ => parse_linear_unit_metres(raw).map(Some).ok_or_else(|| {
                    ZarrError::UnsupportedCrs {
                        crs: crs.description.clone(),
                        detail: format!("unsupported geostationary coordinate units {raw:?}"),
                    }
                }),
            }
        };
        let ux = parse_geos_unit(x_units)?;
        let uy = parse_geos_unit(y_units)?;
        if let (Some(a), Some(b)) = (ux, uy)
            && (a - b).abs() / a.max(b) > 1e-6
        {
            return Err(ZarrError::UnsupportedCrs {
                crs: crs.description.clone(),
                detail: "geostationary x and y coordinate arrays have mismatched units".into(),
            });
        }
        ux.or(uy)
            .or(parse_geos_unit(gm_attrs.and_then(|a| a.get("units")).and_then(Value::as_str))?)
    } else {
        let gm_units = gm_attrs.and_then(|a| a.get("units")).and_then(Value::as_str);
        resolve_projected_linear_unit(&crs.description, x_units, y_units, gm_units)?
    };

    if let Some((gm_proj, gm)) = cf_gm {
        let mut cf_params = extract_params_from_cf_attrs(gm_proj, gm, explicit_linear_unit);
        if gm_proj == "geostationary" {
            cf_params.sweep_axis = parse_cf_geostationary_sweep(gm, &crs.description)?;
        }
        if let Some(code) = crs.epsg {
            validate_crs_params_against_epsg(code, &crs.model, &cf_params).map_err(|detail| {
                ZarrError::UnsupportedCrs {
                    crs: format!("EPSG:{code}"),
                    detail: format!("CF grid_mapping parameters contradict EPSG:{code}: {detail}"),
                }
            })?;
        } else {
            validate_crs_params_against_model_with_ellipsoid(
                &crs.description,
                &crs.model,
                None,
                &cf_params,
            )
            .map_err(|detail| ZarrError::UnsupportedCrs {
                crs: crs.description.clone(),
                detail: format!(
                    "CF grid_mapping parameters contradict {}: {detail}",
                    crs.description
                ),
            })?;
        }
    }

    if let Some(target_unit) = explicit_linear_unit {
        let current_unit = crs.model.linear_unit_metres();
        if (target_unit - current_unit).abs() / current_unit.max(target_unit) > 1e-6 {
            crs.model = rescale_model_to_unit(crs.model.clone(), target_unit);
        }
    }
    Ok(())
}

fn crs_from_cf_grid_mapping(
    name: &str,
    attrs: &BTreeMap<String, Value>,
    x_units: Option<&str>,
    y_units: Option<&str>,
) -> Result<ZarrCrs, ZarrError> {
    check_cf_prime_meridian(name, attrs)?;
    let ellip = parse_cf_ellipsoid(attrs);
    if !ellip.a.is_finite() || ellip.a <= 0.0 || !ellip.f.is_finite() || ellip.f < 0.0 {
        return Err(ZarrError::UnsupportedCrs {
            crs: format!("CF:{name}"),
            detail: "invalid ellipsoid parameters in CF grid_mapping".into(),
        });
    }
    let helmert = check_cf_datum_and_ellipsoid(name, attrs, ellip)?;

    let fe = attr_f64(attrs, "false_easting").unwrap_or(0.0);
    let fn_ = attr_f64(attrs, "false_northing").unwrap_or(0.0);

    let is_angular = matches!(name, "latitude_longitude" | "rotated_latitude_longitude");
    let coord_unit = if is_angular || name == "geostationary" {
        1.0
    } else {
        let gm_units = attrs.get("units").and_then(Value::as_str);
        resolve_projected_linear_unit(&format!("CF:{name}"), x_units, y_units, gm_units)?
            .unwrap_or(1.0)
    };

    let base_model = match name {
        "latitude_longitude" => CrsModel::Geographic,
        "transverse_mercator" => {
            let lon0 = require_attr_f64(attrs, "longitude_of_central_meridian", name)?;
            let lat0 = attr_f64(attrs, "latitude_of_projection_origin").unwrap_or(0.0);
            let k0 = attr_f64(attrs, "scale_factor_at_central_meridian").unwrap_or(1.0);
            let mut tm = TransverseMercator::new(ellip, lon0, lat0, k0, fe, fn_);
            tm.unit = coord_unit;
            CrsModel::TransverseMercator(tm)
        }
        "albers_conical_equal_area" => {
            let (lat1, lat2) = require_two_parallels(attrs, name)?;
            let lat0 = attr_f64(attrs, "latitude_of_projection_origin").unwrap_or(0.0);
            let lon0 = require_attr_f64(attrs, "longitude_of_central_meridian", name)?;
            let mut alb = AlbersEqualArea::new(ellip, lat1, lat2, lat0, lon0, fe, fn_);
            alb.unit = coord_unit;
            CrsModel::Albers(alb)
        }
        "lambert_conformal_conic" => {
            let lat0 = attr_f64(attrs, "latitude_of_projection_origin").unwrap_or(0.0);
            let lon0 = require_attr_f64(attrs, "longitude_of_central_meridian", name)?;
            let parallels = attr_f64_list(attrs, "standard_parallel");
            let mut lcc = if parallels.len() >= 2 {
                LambertConformalConic::new_2sp(
                    ellip,
                    parallels[0],
                    parallels[1],
                    lat0,
                    lon0,
                    fe,
                    fn_,
                )
            } else {
                let lat_sp = parallels.first().copied().unwrap_or(lat0);
                let k0 = attr_f64(attrs, "scale_factor_at_projection_origin").unwrap_or(1.0);
                LambertConformalConic::new_1sp(ellip, lat_sp, lon0, k0, fe, fn_)
            };
            lcc.unit = coord_unit;
            CrsModel::LambertConformalConic(lcc)
        }
        "polar_stereographic" => {
            let lon0 = attr_f64(attrs, "straight_vertical_longitude_from_pole")
                .or_else(|| attr_f64(attrs, "longitude_of_projection_origin"))
                .unwrap_or(0.0);
            let mut ps = if let Some(lat_ts) = attr_f64(attrs, "standard_parallel")
                && lat_ts.abs() < 90.0 - 1e-9
            {
                PolarStereographic::new(ellip, lat_ts, lon0, fe, fn_)
            } else {
                let lat0 = attr_f64(attrs, "latitude_of_projection_origin")
                    .or_else(|| attr_f64(attrs, "standard_parallel"))
                    .unwrap_or(90.0);
                let k0 = attr_f64(attrs, "scale_factor_at_projection_origin").unwrap_or(1.0);
                PolarStereographic::new_pole_scale(ellip, lat0 < 0.0, k0, lon0, fe, fn_)
            };
            ps.unit = coord_unit;
            CrsModel::PolarStereographic(ps)
        }
        "lambert_azimuthal_equal_area" => {
            let lat0 = require_attr_f64(attrs, "latitude_of_projection_origin", name)?;
            let lon0 = require_attr_f64(attrs, "longitude_of_projection_origin", name)?;
            let mut laea = LambertAzimuthalEqualArea::new(ellip, lat0, lon0, fe, fn_);
            laea.unit = coord_unit;
            CrsModel::Laea(laea)
        }
        "sinusoidal" => {
            let lon0 = attr_f64(attrs, "longitude_of_projection_origin")
                .or_else(|| attr_f64(attrs, "longitude_of_central_meridian"))
                .unwrap_or(0.0);
            let mut sinu = Sinusoidal::new(ellip, lon0, fe, fn_);
            sinu.unit = coord_unit;
            CrsModel::Sinusoidal(sinu)
        }
        "lambert_cylindrical_equal_area" => {
            let lat_ts = attr_f64(attrs, "standard_parallel").unwrap_or(0.0);
            let lon0 = attr_f64(attrs, "longitude_of_central_meridian").unwrap_or(0.0);
            let mut cea = CylindricalEqualArea::new(ellip, lat_ts, lon0, fe, fn_);
            cea.unit = coord_unit;
            CrsModel::CylindricalEqualArea(cea)
        }
        "equal_earth" => {
            let lon0 = attr_f64(attrs, "longitude_of_central_meridian").unwrap_or(0.0);
            let mut ee = EqualEarth::new(ellip, lon0, fe, fn_);
            ee.unit = coord_unit;
            CrsModel::EqualEarth(ee)
        }
        "mollweide" => {
            let lon0 = attr_f64(attrs, "longitude_of_central_meridian")
                .or_else(|| attr_f64(attrs, "longitude_of_projection_origin"))
                .unwrap_or(0.0);
            let mut moll = Mollweide::new(ellip, lon0, fe, fn_);
            moll.unit = coord_unit;
            CrsModel::Mollweide(moll)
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
            let (mut merc, unit_scale) = if use_2sp {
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
            merc.unit = coord_unit;
            let canonical_origin = lon0.abs() < 1e-9
                && unit_scale
                && fe.abs() < 1e-6
                && fn_.abs() < 1e-6
                && (coord_unit - 1.0).abs() < 1e-9
                && helmert.is_none();
            let is_wgs84_a = (ellip.a - Ellipsoid::WGS84.a).abs() < 1e-3;
            let is_wgs84_ellip = is_wgs84_a && (ellip.f - Ellipsoid::WGS84.f).abs() < 1e-9;
            let is_3857_sphere = is_wgs84_a && ellip.f == 0.0;
            if canonical_origin && is_3857_sphere {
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
            let sweep = parse_cf_geostationary_sweep(attrs, name)?.unwrap_or(SweepAxis::Y);

            let parse_geos_unit = |u: Option<&str>| -> Result<Option<f64>, ZarrError> {
                let Some(raw) = u.map(str::trim).filter(|s| !s.is_empty()) else {
                    return Ok(None);
                };
                match raw.to_ascii_lowercase().as_str() {
                    "rad" | "radian" | "radians" => Ok(Some(h)),
                    _ => parse_linear_unit_metres(raw).map(Some).ok_or_else(|| {
                        ZarrError::UnsupportedCrs {
                            crs: name.to_string(),
                            detail: format!(
                                "unsupported geostationary coordinate units {raw:?}"
                            ),
                        }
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
            let mut hom = HotineObliqueMercator::new(HotineObliqueMercatorParams {
                ellip,
                lat0_deg: lat0,
                lonc_deg: lonc,
                alpha_deg: alpha,
                gamma_deg: gamma,
                k0,
                false_easting: fe,
                false_northing: fn_,
                no_uoff,
            });
            hom.unit = coord_unit;
            CrsModel::HotineObliqueMercator(hom)
        }
        "rotated_latitude_longitude" => {
            let phi_p = require_attr_f64(attrs, "grid_north_pole_latitude", name)?;
            let lam_p = require_attr_f64(attrs, "grid_north_pole_longitude", name)?;
            let lam_r0 = attr_f64(attrs, "north_pole_grid_longitude").unwrap_or(0.0);
            CrsModel::RotatedPole(RotatedPole::new(phi_p, lam_p, lam_r0))
        }
        "krovak" => {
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
            let mut kr = Krovak::new(KrovakParams {
                ellip,
                lat0_deg: lat0,
                lon0_deg: lon0,
                azimuth_deg: azimuth,
                pseudo_std_parallel_deg: pseudo_std,
                k0,
                false_easting: fe,
                false_northing: fn_,
                east_north,
            });
            kr.unit = coord_unit;
            CrsModel::Krovak(kr)
        }
        other => {
            return Err(ZarrError::UnsupportedCrs {
                crs: other.to_string(),
                detail: format!("CF grid_mapping_name {other:?} is not modelled by cogzilla-proj"),
            });
        }
    };

    let model = match helmert {
        Some(h) => CrsModel::DatumShifted {
            inner: Box::new(base_model),
            helmert: h,
        },
        None => base_model,
    };

    if name == "latitude_longitude" && matches!(model, CrsModel::Geographic) {
        return Ok(ZarrCrs {
            model,
            epsg: Some(4326),
            description: "EPSG:4326".into(),
        });
    }

    Ok(ZarrCrs {
        model,
        epsg: None,
        description: format!("CF:{name}"),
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

enum WktOrProjJsonOutcome {
    Found(ZarrCrs),
    HardErr(ZarrError),
    SoftErr(ZarrError),
}

struct ScopeResolution<'a> {
    crs: Option<ZarrCrs>,
    soft_err: Option<ZarrError>,
    authorityless_wkts: Vec<(&'static str, &'a str)>,
    authorityless_projjsons: Vec<(&'static str, Value)>,
}

fn resolve_crs_in_scope<'a>(
    scope_label: &str,
    attrs: &'a BTreeMap<String, Value>,
) -> Result<ScopeResolution<'a>, ZarrError> {
    let mut resolved: Option<(&'static str, ZarrCrs)> = None;
    let mut soft_err: Option<ZarrError> = None;
    let mut authorityless_wkts: Vec<(&'static str, &'a str)> = Vec::new();
    let mut authorityless_projjsons: Vec<(&'static str, Value)> = Vec::new();

    let mut record = |attr: &'static str, crs: ZarrCrs| -> Result<(), ZarrError> {
        if let Some((prev_attr, prev_crs)) = &resolved {
            if let (Some(prev_code), Some(new_code)) = (prev_crs.epsg, crs.epsg) {
                if prev_code != new_code {
                    return Err(ZarrError::UnsupportedCrs {
                        crs: format!("EPSG:{prev_code} vs EPSG:{new_code}"),
                        detail: format!(
                            "conflicting CRS declarations in {scope_label}: {prev_attr} declares EPSG:{prev_code} but {attr} declares EPSG:{new_code}"
                        ),
                    });
                }
            } else if !crs_models_compatible(&prev_crs.model, &crs.model) {
                return Err(ZarrError::UnsupportedCrs {
                    crs: format!("{} vs {}", prev_crs.description, crs.description),
                    detail: format!(
                        "conflicting CRS declarations in {scope_label}: {prev_attr} ({}) contradicts {attr} ({})",
                        prev_crs.description, crs.description
                    ),
                });
            }
        } else {
            resolved = Some((attr, crs));
        }
        Ok(())
    };

    // 1. Explicit EPSG / GeoZarr attributes in this scope.
    for key in ["proj:epsg", "epsg", "epsg_code"] {
        if let Some(val) = attrs.get(key)
            && !val.is_null()
        {
            let code = parse_epsg_code_value(key, val)?;
            record(key, resolve_epsg(code)?)?;
        }
    }

    if let Some(gp) = attrs.get("geo-proj").and_then(Value::as_object) {
        if let Some(val) = gp.get("epsg")
            && !val.is_null()
        {
            let code = parse_epsg_code_value("geo-proj.epsg", val)?;
            record("geo-proj.epsg", resolve_epsg(code)?)?;
        }
        if let Some(val) = gp.get("code")
            && !val.is_null()
        {
            let code = parse_proj_code_value("geo-proj.code", val)?;
            record("geo-proj.code", resolve_epsg(code)?)?;
        }
    }

    if let Some(val) = attrs.get("proj:code")
        && !val.is_null()
    {
        let code = parse_proj_code_value("proj:code", val)?;
        record("proj:code", resolve_epsg(code)?)?;
    }

    if let Some(val) = attrs.get("crs")
        && !val.is_null()
    {
        let code = parse_crs_attr_value("crs", val)?;
        record("crs", resolve_epsg(code)?)?;
    }

    // 2. WKT / PROJJSON attributes in this scope.
    let mut handle_wkt = |attr: &'static str, val: &'a Value| -> Result<(), ZarrError> {
        match parse_wkt_attr_outcome(attr, val) {
            WktOrProjJsonOutcome::Found(crs) => record(attr, crs)?,
            WktOrProjJsonOutcome::HardErr(err) => return Err(err),
            WktOrProjJsonOutcome::SoftErr(err) => {
                if soft_err.is_none() {
                    soft_err = Some(err);
                }
                if let Value::String(s) = val
                    && !s.trim().is_empty()
                {
                    authorityless_wkts.push((attr, s.trim()));
                }
            }
        }
        Ok(())
    };

    for key in ["spatial_ref", "crs_wkt", "proj:wkt2"] {
        if let Some(val) = attrs.get(key)
            && !val.is_null()
        {
            handle_wkt(key, val)?;
        }
    }
    if let Some(gp) = attrs.get("geo-proj").and_then(Value::as_object)
        && let Some(val) = gp.get("wkt2")
        && !val.is_null()
    {
        handle_wkt("geo-proj.wkt2", val)?;
    }

    let mut handle_projjson = |attr: &'static str, val: &Value| -> Result<(), ZarrError> {
        match parse_projjson_attr_outcome(attr, val) {
            WktOrProjJsonOutcome::Found(crs) => record(attr, crs)?,
            WktOrProjJsonOutcome::HardErr(err) => return Err(err),
            WktOrProjJsonOutcome::SoftErr(err) => {
                if soft_err.is_none() {
                    soft_err = Some(err);
                }
                if val.is_object() {
                    authorityless_projjsons.push((attr, val.clone()));
                } else if let Value::String(s) = val
                    && let Ok(v) = serde_json::from_str::<Value>(s.trim())
                    && v.is_object()
                {
                    authorityless_projjsons.push((attr, v));
                }
            }
        }
        Ok(())
    };

    if let Some(val) = attrs.get("proj:projjson")
        && !val.is_null()
    {
        handle_projjson("proj:projjson", val)?;
    }
    if let Some(gp) = attrs.get("geo-proj").and_then(Value::as_object)
        && let Some(val) = gp.get("projjson")
        && !val.is_null()
    {
        handle_projjson("geo-proj.projjson", val)?;
    }

    // 3. If an EPSG CRS was resolved in this scope, ensure any accompanying authority-less
    //    WKT or PROJJSON in the SAME scope does not contradict it.
    if let Some((resolved_attr, ref crs)) = resolved
        && let Some(code) = crs.epsg
    {
        for (wkt_attr, wkt) in &authorityless_wkts {
            validate_wkt_against_epsg(wkt, code, &crs.model).map_err(|detail| {
                ZarrError::UnsupportedCrs {
                    crs: format!("EPSG:{code}"),
                    detail: format!(
                        "conflicting CRS declarations in {scope_label}: {wkt_attr} contradicts {resolved_attr} (EPSG:{code}): {detail}"
                    ),
                }
            })?;
        }
        for (pj_attr, pj_val) in &authorityless_projjsons {
            validate_projjson_against_epsg(pj_attr, pj_val, code)?;
        }
    }

    Ok(ScopeResolution {
        crs: resolved.map(|(_, crs)| crs),
        soft_err,
        authorityless_wkts,
        authorityless_projjsons,
    })
}

fn parse_linear_unit_metres(raw: &str) -> Option<f64> {
    let norm = raw.trim().to_ascii_lowercase().replace(['_', '-'], " ");
    let norm: String = norm.split_whitespace().collect::<Vec<_>>().join(" ");
    match norm.as_str() {
        "m" | "meter" | "meters" | "metre" | "metres" => Some(1.0),
        "km" | "kilometer" | "kilometers" | "kilometre" | "kilometres" => Some(1000.0),
        "cm" | "centimeter" | "centimeters" | "centimetre" | "centimetres" => Some(0.01),
        "mm" | "millimeter" | "millimeters" | "millimetre" | "millimetres" => Some(0.001),
        "dm" | "decimeter" | "decimeters" | "decimetre" | "decimetres" => Some(0.1),
        "ft" | "foot" | "feet" | "international foot" | "international feet"
        | "foot international" => Some(0.3048),
        "ftus" | "us survey foot" | "us survey feet" | "survey foot" | "survey feet"
        | "foot us" | "us foot" | "us feet" | "us ft" | "ft us" => Some(1200.0 / 3937.0),
        "mi" | "mile" | "miles" | "statute mile" | "international mile" => Some(1609.344),
        "yd" | "yard" | "yards" | "international yard" => Some(0.9144),
        _ => None,
    }
}

fn resolve_projected_linear_unit(
    crs_label: &str,
    x_units: Option<&str>,
    y_units: Option<&str>,
    gm_units: Option<&str>,
) -> Result<Option<f64>, ZarrError> {
    let parse = |u: Option<&str>| -> Result<Option<f64>, ZarrError> {
        let Some(raw) = u.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(None);
        };
        parse_linear_unit_metres(raw)
            .map(Some)
            .ok_or_else(|| ZarrError::UnsupportedCrs {
                crs: crs_label.to_string(),
                detail: format!("unsupported projected coordinate linear units {raw:?}"),
            })
    };
    let ux = parse(x_units)?;
    let uy = parse(y_units)?;
    if let (Some(a), Some(b)) = (ux, uy)
        && (a - b).abs() / a.max(b) > 1e-6
    {
        return Err(ZarrError::UnsupportedCrs {
            crs: crs_label.to_string(),
            detail: format!(
                "projected x and y coordinate arrays have mismatched units ({:?} vs {:?})",
                x_units.unwrap_or(""),
                y_units.unwrap_or("")
            ),
        });
    }
    if let Some(u) = ux.or(uy) {
        return Ok(Some(u));
    }
    parse(gm_units)
}

fn rescale_model_to_unit(model: CrsModel, new_unit: f64) -> CrsModel {
    let scale_fe_fn = |fe: &mut f64, fn_: &mut f64, old_unit: &mut f64| {
        let ratio = *old_unit / new_unit;
        *fe *= ratio;
        *fn_ *= ratio;
        *old_unit = new_unit;
    };
    match model {
        CrsModel::Epsg3857 => {
            if (new_unit - 1.0).abs() < 1e-9 {
                CrsModel::Epsg3857
            } else {
                let mut m = Mercator::new_1sp(Ellipsoid::sphere(6_378_137.0), 0.0, 1.0, 0.0, 0.0);
                m.unit = new_unit;
                CrsModel::Mercator(m)
            }
        }
        CrsModel::WorldMercator => {
            if (new_unit - 1.0).abs() < 1e-9 {
                CrsModel::WorldMercator
            } else {
                let mut m = Mercator::new_1sp(Ellipsoid::WGS84, 0.0, 1.0, 0.0, 0.0);
                m.unit = new_unit;
                CrsModel::Mercator(m)
            }
        }
        CrsModel::Geographic | CrsModel::RotatedPole(_) => model,
        CrsModel::TransverseMercator(mut p) => {
            scale_fe_fn(&mut p.false_easting, &mut p.false_northing, &mut p.unit);
            CrsModel::TransverseMercator(p)
        }
        CrsModel::Albers(mut p) => {
            scale_fe_fn(&mut p.false_easting, &mut p.false_northing, &mut p.unit);
            CrsModel::Albers(p)
        }
        CrsModel::LambertConformalConic(mut p) => {
            scale_fe_fn(&mut p.false_easting, &mut p.false_northing, &mut p.unit);
            CrsModel::LambertConformalConic(p)
        }
        CrsModel::PolarStereographic(mut p) => {
            scale_fe_fn(&mut p.false_easting, &mut p.false_northing, &mut p.unit);
            CrsModel::PolarStereographic(p)
        }
        CrsModel::Laea(mut p) => {
            scale_fe_fn(&mut p.false_easting, &mut p.false_northing, &mut p.unit);
            CrsModel::Laea(p)
        }
        CrsModel::Sinusoidal(mut p) => {
            scale_fe_fn(&mut p.false_easting, &mut p.false_northing, &mut p.unit);
            CrsModel::Sinusoidal(p)
        }
        CrsModel::CylindricalEqualArea(mut p) => {
            scale_fe_fn(&mut p.false_easting, &mut p.false_northing, &mut p.unit);
            CrsModel::CylindricalEqualArea(p)
        }
        CrsModel::EqualEarth(mut p) => {
            scale_fe_fn(&mut p.false_easting, &mut p.false_northing, &mut p.unit);
            CrsModel::EqualEarth(p)
        }
        CrsModel::Mollweide(mut p) => {
            scale_fe_fn(&mut p.false_easting, &mut p.false_northing, &mut p.unit);
            CrsModel::Mollweide(p)
        }
        CrsModel::Equirectangular(mut p) => {
            scale_fe_fn(&mut p.false_easting, &mut p.false_northing, &mut p.unit);
            CrsModel::Equirectangular(p)
        }
        CrsModel::Mercator(mut p) => {
            scale_fe_fn(&mut p.false_easting, &mut p.false_northing, &mut p.unit);
            CrsModel::Mercator(p)
        }
        CrsModel::ObliqueStereographic(mut p) => {
            scale_fe_fn(&mut p.false_easting, &mut p.false_northing, &mut p.unit);
            CrsModel::ObliqueStereographic(p)
        }
        CrsModel::SwissObliqueMercator(mut p) => {
            scale_fe_fn(&mut p.false_easting, &mut p.false_northing, &mut p.unit);
            CrsModel::SwissObliqueMercator(p)
        }
        CrsModel::Geostationary(mut p) => {
            scale_fe_fn(&mut p.false_easting, &mut p.false_northing, &mut p.unit);
            CrsModel::Geostationary(p)
        }
        CrsModel::HotineObliqueMercator(mut p) => {
            scale_fe_fn(&mut p.false_easting, &mut p.false_northing, &mut p.unit);
            CrsModel::HotineObliqueMercator(p)
        }
        CrsModel::Krovak(mut p) => {
            scale_fe_fn(&mut p.false_easting, &mut p.false_northing, &mut p.unit);
            CrsModel::Krovak(p)
        }
        CrsModel::DatumShifted { inner, helmert } => CrsModel::DatumShifted {
            inner: Box::new(rescale_model_to_unit(*inner, new_unit)),
            helmert,
        },
    }
}

fn check_cf_prime_meridian(
    name: &str,
    attrs: &BTreeMap<String, Value>,
) -> Result<(), ZarrError> {
    if let Some(pm) = attr_f64(attrs, "longitude_of_prime_meridian")
        && (!pm.is_finite() || pm.abs() > 1e-6)
    {
        return Err(ZarrError::UnsupportedCrs {
            crs: format!("CF:{name}"),
            detail: format!("prime meridian other than Greenwich ({pm}°) is not supported"),
        });
    }
    Ok(())
}

fn normalize_cf_name(s: &str) -> String {
    let replaced = s.trim().to_ascii_lowercase().replace(['_', '-', '/'], " ");
    replaced.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn is_wgs84_like_datum_name(name: &str) -> bool {
    let norm = normalize_cf_name(name);
    // Empty or pyproj/GDAL's sentinel `"unknown"` / `"unnamed"` means no datum was named
    // (standard `pyproj.CRS.to_cf()` output for WGS84/sphere grids); the ellipsoid gate still
    // enforces WGS84/GRS80/sphere. Named unknown datums like `"Unknown Historical Datum"` stay
    // rejected below.
    if norm.is_empty() || matches!(norm.as_str(), "unknown" | "unnamed") {
        return true;
    }
    // Reject known historical non-WGS84 datums first.
    for pat in [
        "nad27",
        "nad 27",
        "nad 1927",
        "north american datum 1927",
        "osgb",
        "ordnance survey of great britain",
        "amersfoort",
        "ch1903",
        "ch 1903",
        "s jtsk",
        "sjtsk",
        "kertau",
        "tananarive",
        "european datum 1950",
        "ed50",
        "ed 50",
        "dhdn",
        "potsdam",
        "tokyo",
        "pulkovo",
        "sad69",
        "agd66",
        "agd84",
        "nzgd49",
        "indian 19",
        "monte mario",
        "rome 1940",
        "ntf",
        "mgi",
    ] {
        if norm.contains(pat) {
            return false;
        }
    }
    for pat in [
        "wgs 84",
        "wgs84",
        "wgs 1984",
        "world geodetic system 1984",
        "nad83",
        "nad 83",
        "nad 1983",
        "north american datum 1983",
        "etrs89",
        "etrs 89",
        "etrs 1989",
        "european terrestrial reference system 1989",
        "gda94",
        "gda 94",
        "gda2020",
        "geocentric datum of australia",
        "itrf",
        "jgd2000",
        "jgd2011",
        "sirgas",
        "nzgd2000",
        "cgcs2000",
        "rgf93",
        "grs 1980",
        "grs80",
        "hartebeesthoek",
        "magna",
        "posgar",
        "pz 90",
        "sphere",
        "spherical",
    ] {
        if norm.contains(pat) {
            return true;
        }
    }
    false
}

fn is_wgs84_like_ellipsoid_name(name: &str) -> bool {
    let norm = normalize_cf_name(name);
    if norm.is_empty() {
        return true;
    }
    for pat in [
        "wgs 84",
        "wgs84",
        "wgs 1984",
        "grs 1980",
        "grs80",
        "grs 80",
        "sphere",
        "spherical",
    ] {
        if norm.contains(pat) {
            return true;
        }
    }
    false
}

fn check_cf_datum_and_ellipsoid(
    name: &str,
    attrs: &BTreeMap<String, Value>,
    ellip: Ellipsoid,
) -> Result<Option<HelmertTransform>, ZarrError> {
    let is_wgs84_like_ellip = (ellip.a - 6_378_137.0).abs() < 0.5
        && ellip.f > 0.0
        && ((1.0 / ellip.f) - 298.257_22).abs() < 1e-3;
    let is_earth_sphere = ellip.f == 0.0 && (6.35e6..6.40e6).contains(&ellip.a);

    // Explicit `towgs84` (3 or 7 parameters) provides a known Helmert transform to WGS84.
    if attrs.contains_key("towgs84") {
        let vals = attr_f64_list(attrs, "towgs84");
        let (dx, dy, dz, rx, ry, rz, ds) = match vals.as_slice() {
            [dx, dy, dz] => (*dx, *dy, *dz, 0.0, 0.0, 0.0, 0.0),
            [dx, dy, dz, rx, ry, rz, ds] => (*dx, *dy, *dz, *rx, *ry, *rz, *ds),
            _ => {
                return Err(ZarrError::UnsupportedCrs {
                    crs: format!("CF:{name}"),
                    detail: "CF towgs84 attribute must contain 3 or 7 finite numeric parameters"
                        .into(),
                });
            }
        };
        if ![dx, dy, dz, rx, ry, rz, ds].iter().all(|v| v.is_finite()) {
            return Err(ZarrError::UnsupportedCrs {
                crs: format!("CF:{name}"),
                detail: "CF towgs84 parameters must be finite".into(),
            });
        }
        let is_zero = dx.abs() < 1e-6
            && dy.abs() < 1e-6
            && dz.abs() < 1e-6
            && rx.abs() < 1e-9
            && ry.abs() < 1e-9
            && rz.abs() < 1e-9
            && ds.abs() < 1e-9;
        if is_zero && (is_wgs84_like_ellip || is_earth_sphere) {
            return Ok(None);
        }
        return Ok(Some(HelmertTransform::position_vector(
            ellip,
            [dx, dy, dz],
            [rx, ry, rz],
            ds,
        )));
    }

    // No `towgs84` and no EPSG code: apply the same 2 m WGS84 datum/ellipsoid gate as
    // `cogzilla-proj` (accepting WGS84/GRS80 and spherical Earth models from #1256/#1354).
    if !is_wgs84_like_ellip && !is_earth_sphere {
        return Err(ZarrError::UnsupportedCrs {
            crs: format!("CF:{name}"),
            detail: "ellipsoid is not WGS84 or GRS80 (and no EPSG code or towgs84 datum shift was provided), so the datum shift is unknown".into(),
        });
    }

    if let Some(datum) = attrs.get("horizontal_datum_name").and_then(Value::as_str)
        && !is_wgs84_like_datum_name(datum)
    {
        return Err(ZarrError::UnsupportedCrs {
            crs: format!("CF:{name}"),
            detail: format!(
                "horizontal_datum_name {datum:?} is not WGS84 or one equivalent to it within about 2 m"
            ),
        });
    }

    let has_numeric_ellip = attrs.contains_key("semi_major_axis")
        || attrs.contains_key("earth_radius")
        || attrs.contains_key("inverse_flattening")
        || attrs.contains_key("semi_minor_axis");
    if !has_numeric_ellip
        && let Some(ename) = attrs.get("reference_ellipsoid_name").and_then(Value::as_str)
        && !is_wgs84_like_ellipsoid_name(ename)
    {
        return Err(ZarrError::UnsupportedCrs {
            crs: format!("CF:{name}"),
            detail: format!(
                "reference_ellipsoid_name {ename:?} is not WGS84 or GRS80, so the datum shift is unknown"
            ),
        });
    }

    Ok(None)
}

fn extract_params_from_cf_attrs(
    gm_proj: &str,
    attrs: &BTreeMap<String, Value>,
    explicit_linear_unit_m: Option<f64>,
) -> DeclaredCrsParams {
    let mut out = DeclaredCrsParams::default();
    if gm_proj == "latitude_longitude" {
        out.is_geographic = Some(true);
    } else if gm_proj != "rotated_latitude_longitude" {
        out.is_geographic = Some(false);
        let method_label = match gm_proj {
            "stereographic" => "oblique_stereographic",
            other => other,
        };
        out.projection_method = Some(method_label.to_string());
    }

    out.datum_name = attrs
        .get("horizontal_datum_name")
        .and_then(Value::as_str)
        .map(String::from);
    out.ellipsoid_name = attrs
        .get("reference_ellipsoid_name")
        .and_then(Value::as_str)
        .map(String::from);

    let semi_major = attr_f64(attrs, "semi_major_axis").filter(|v| v.is_finite());
    let earth_radius = attr_f64(attrs, "earth_radius").filter(|v| v.is_finite());
    if let Some(a) = semi_major.or(earth_radius) {
        if let Some(rf) = attr_f64(attrs, "inverse_flattening").filter(|v| v.is_finite()) {
            out.ellipsoid = Some((a, rf));
        } else if let Some(b) = attr_f64(attrs, "semi_minor_axis").filter(|v| v.is_finite()) {
            let rf = if (a - b).abs() < 1e-9 {
                0.0
            } else {
                a / (a - b)
            };
            out.ellipsoid = Some((a, rf));
        } else if semi_major.is_none() && earth_radius.is_some() {
            out.ellipsoid = Some((a, 0.0));
        }
    }

    let towgs = attr_f64_list(attrs, "towgs84");
    if towgs.len() >= 3 && towgs[..3].iter().all(|v| v.is_finite()) {
        out.towgs84_xyz = Some((towgs[0], towgs[1], towgs[2]));
    }

    out.prime_meridian_deg =
        attr_f64(attrs, "longitude_of_prime_meridian").filter(|v| v.is_finite());

    if out.is_geographic == Some(false) {
        out.lon0_deg = attr_f64(attrs, "longitude_of_central_meridian")
            .or_else(|| attr_f64(attrs, "straight_vertical_longitude_from_pole"))
            .or_else(|| attr_f64(attrs, "longitude_of_projection_origin"))
            .or_else(|| attr_f64(attrs, "longitude_of_projection_center"))
            .or_else(|| attr_f64(attrs, "longitude_of_center"))
            .filter(|v| v.is_finite());
        out.lat0_deg = attr_f64(attrs, "latitude_of_projection_origin")
            .or_else(|| attr_f64(attrs, "latitude_of_center"))
            .filter(|v| v.is_finite());
        out.k0 = attr_f64(attrs, "scale_factor_at_central_meridian")
            .or_else(|| attr_f64(attrs, "scale_factor_at_projection_origin"))
            .or_else(|| attr_f64(attrs, "scale_factor"))
            .filter(|v| v.is_finite());
        let parallels = attr_f64_list(attrs, "standard_parallel");
        if let Some(&p1) = parallels.first()
            && p1.is_finite()
        {
            out.std_parallel_1_deg = Some(p1);
        }
        if let Some(&p2) = parallels.get(1)
            && p2.is_finite()
        {
            out.std_parallel_2_deg = Some(p2);
        }
        if let Some(u) = explicit_linear_unit_m {
            if let Some(fe) = attr_f64(attrs, "false_easting").filter(|v| v.is_finite()) {
                out.false_easting_m = Some(fe * u);
            }
            if let Some(fn_) = attr_f64(attrs, "false_northing").filter(|v| v.is_finite()) {
                out.false_northing_m = Some(fn_ * u);
            }
        }
        if gm_proj == "geostationary" {
            out.satellite_height_m =
                attr_f64(attrs, "perspective_point_height").filter(|v| v.is_finite());
            out.sweep_axis = parse_cf_geostationary_sweep(attrs, gm_proj).ok().flatten();
        }
    }

    out
}

fn parse_cf_geostationary_sweep(
    attrs: &BTreeMap<String, Value>,
    crs_label: &str,
) -> Result<Option<SweepAxis>, ZarrError> {
    let from_sweep = match attrs.get("sweep_angle_axis") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
            "x" => Some(SweepAxis::X),
            "y" => Some(SweepAxis::Y),
            other => {
                return Err(ZarrError::UnsupportedCrs {
                    crs: crs_label.to_string(),
                    detail: format!("unsupported geostationary sweep_angle_axis {other:?}"),
                });
            }
        },
        Some(other) => {
            return Err(ZarrError::UnsupportedCrs {
                crs: crs_label.to_string(),
                detail: format!("invalid geostationary sweep_angle_axis {other}"),
            });
        }
    };
    let from_fixed = match attrs.get("fixed_angle_axis") {
        None | Some(Value::Null) => None,
        Some(Value::String(f)) => match f.trim().to_ascii_lowercase().as_str() {
            "y" => Some(SweepAxis::X),
            "x" => Some(SweepAxis::Y),
            other => {
                return Err(ZarrError::UnsupportedCrs {
                    crs: crs_label.to_string(),
                    detail: format!("unsupported geostationary fixed_angle_axis {other:?}"),
                });
            }
        },
        Some(other) => {
            return Err(ZarrError::UnsupportedCrs {
                crs: crs_label.to_string(),
                detail: format!("invalid geostationary fixed_angle_axis {other}"),
            });
        }
    };
    if let (Some(s), Some(f)) = (from_sweep, from_fixed)
        && s != f
    {
        return Err(ZarrError::UnsupportedCrs {
            crs: crs_label.to_string(),
            detail: format!(
                "conflicting geostationary sweep_angle_axis ({s:?}) and fixed_angle_axis ({f:?})"
            ),
        });
    }
    Ok(from_sweep.or(from_fixed))
}

fn crs_models_compatible(a: &CrsModel, b: &CrsModel) -> bool {
    if a == b {
        return true;
    }
    let ang_close = |r1: f64, r2: f64| {
        let mut d = (r1.to_degrees() - r2.to_degrees()) % 360.0;
        if d > 180.0 {
            d -= 360.0;
        } else if d < -180.0 {
            d += 360.0;
        }
        d.abs() <= 1e-3
    };
    match (a, b) {
        (CrsModel::Geostationary(ga), CrsModel::Geostationary(gb)) => {
            ga.sweep == gb.sweep
                && (ga.h - gb.h).abs() <= 1.0
                && (ga.a - gb.a).abs() <= 1.0
                && (ga.b - gb.b).abs() <= 1.0
                && ang_close(ga.lon0, gb.lon0)
                && (ga.false_easting * ga.unit - gb.false_easting * gb.unit).abs() <= 1.0
                && (ga.false_northing * ga.unit - gb.false_northing * gb.unit).abs() <= 1.0
                && (ga.unit - gb.unit).abs() / ga.unit.max(gb.unit) <= 1e-6
        }
        (CrsModel::Mollweide(ma), CrsModel::Mollweide(mb)) => {
            (ma.a - mb.a).abs() <= 1.0
                && ang_close(ma.lon0, mb.lon0)
                && (ma.false_easting * ma.unit - mb.false_easting * mb.unit).abs() <= 1.0
                && (ma.false_northing * ma.unit - mb.false_northing * mb.unit).abs() <= 1.0
                && (ma.unit - mb.unit).abs() / ma.unit.max(mb.unit) <= 1e-6
        }
        _ => false,
    }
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
                    Ok((model, code))
                        if code != 0 && !matches!(model, CrsModel::Mollweide(_)) =>
                    {
                        return Ok(code);
                    }
                    Ok(_) => {}
                    Err(cogzilla_proj::ProjError::InvalidCrsString { reason, .. })
                        if reason.contains("contradict")
                            || reason.contains("conflicting")
                            || reason.contains("invalid WKT syntax") =>
                    {
                        return Err(ZarrError::UnsupportedCrs {
                            crs: crs_snippet(trimmed),
                            detail: format!("{attr}: {reason}"),
                        });
                    }
                    Err(cogzilla_proj::ProjError::UnsupportedCrs { reason, .. }) => {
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

fn parse_wkt_attr_outcome(attr: &str, val: &Value) -> WktOrProjJsonOutcome {
    match val {
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return WktOrProjJsonOutcome::SoftErr(ZarrError::UnsupportedCrs {
                    crs: attr.to_string(),
                    detail: format!("{attr} attribute is empty"),
                });
            }
            match CrsModel::from_wkt(trimmed) {
                Ok((model, code)) => {
                    if code != 0 && !matches!(model, CrsModel::Mollweide(_)) {
                        WktOrProjJsonOutcome::Found(ZarrCrs {
                            model,
                            epsg: Some(code),
                            description: format!("EPSG:{code}"),
                        })
                    } else {
                        let description = if code == 54009 {
                            "ESRI:54009".to_string()
                        } else {
                            crs_snippet(trimmed)
                        };
                        WktOrProjJsonOutcome::Found(ZarrCrs {
                            model,
                            epsg: None,
                            description,
                        })
                    }
                }
                Err(cogzilla_proj::ProjError::InvalidCrsString { reason, .. })
                    if reason.contains("contradict")
                        || reason.contains("conflicting")
                        || reason.contains("invalid WKT syntax") =>
                {
                    WktOrProjJsonOutcome::HardErr(ZarrError::UnsupportedCrs {
                        crs: crs_snippet(trimmed),
                        detail: format!("{attr}: {reason}"),
                    })
                }
                Err(cogzilla_proj::ProjError::UnsupportedCrs { reason, .. }) => {
                    WktOrProjJsonOutcome::HardErr(ZarrError::UnsupportedCrs {
                        crs: crs_snippet(trimmed),
                        detail: format!("{attr}: {reason}"),
                    })
                }
                Err(_) => WktOrProjJsonOutcome::SoftErr(ZarrError::UnsupportedCrs {
                    crs: crs_snippet(trimmed),
                    detail: format!("{attr} WKT CRS has no recognized trailing EPSG authority code"),
                }),
            }
        }
        _ => WktOrProjJsonOutcome::SoftErr(ZarrError::UnsupportedCrs {
            crs: attr.to_string(),
            detail: format!("invalid {attr} attribute: expected WKT string"),
        }),
    }
}

fn parse_projjson_attr_outcome(attr: &str, val: &Value) -> WktOrProjJsonOutcome {
    let parsed_owned: Value;
    let obj_val = match val {
        Value::Object(_) => val,
        Value::String(s) => match serde_json::from_str::<Value>(s.trim()) {
            Ok(v) if v.is_object() => {
                parsed_owned = v;
                &parsed_owned
            }
            _ => {
                return WktOrProjJsonOutcome::SoftErr(ZarrError::UnsupportedCrs {
                    crs: attr.to_string(),
                    detail: format!("{attr} PROJJSON has no recognized EPSG identifier"),
                });
            }
        },
        _ => {
            return WktOrProjJsonOutcome::SoftErr(ZarrError::UnsupportedCrs {
                crs: attr.to_string(),
                detail: format!("invalid {attr} attribute: expected PROJJSON object"),
            });
        }
    };
    let Some(code) = extract_epsg_from_projjson(obj_val) else {
        return WktOrProjJsonOutcome::SoftErr(ZarrError::UnsupportedCrs {
            crs: attr.to_string(),
            detail: format!("{attr} PROJJSON has no recognized EPSG identifier"),
        });
    };
    if let Err(err) = validate_projjson_against_epsg(attr, obj_val, code) {
        return WktOrProjJsonOutcome::HardErr(err);
    }
    match resolve_epsg(code) {
        Ok(crs) => WktOrProjJsonOutcome::Found(crs),
        Err(err) => WktOrProjJsonOutcome::HardErr(err),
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

/// Returns the explicit CF-declared ellipsoid to validate accompanying authority-less WKT /
/// PROJJSON against, or `None` when CF omitted ellipsoid parameters (or when the resolved model is
/// `Epsg3857`, whose validator already accepts both WGS84 and the 6378137 m sphere).
fn explicit_cf_ellipsoid_for_validation(
    model: &CrsModel,
    attrs: &BTreeMap<String, Value>,
) -> Option<Ellipsoid> {
    if matches!(model.unshifted(), CrsModel::Epsg3857) {
        return None;
    }
    if attrs.contains_key("semi_major_axis")
        || attrs.contains_key("earth_radius")
        || attrs.contains_key("inverse_flattening")
        || attrs.contains_key("semi_minor_axis")
    {
        return Some(parse_cf_ellipsoid(attrs));
    }
    if attrs
        .get("reference_ellipsoid_name")
        .and_then(Value::as_str)
        .is_some_and(|name| {
            let norm = normalize_cf_name(name);
            !norm.is_empty() && !norm.contains("sphere") && !norm.contains("spherical")
        })
    {
        return Some(Ellipsoid::WGS84);
    }
    None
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
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}], "fill_value": "NaN",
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
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}], "fill_value": 0,
                        "attributes": {"grid_mapping_name": "polyconic"}
                    },
                    "band": {
                        "zarr_format": 3, "node_type": "array", "shape": [8, 8],
                        "data_type": "float32",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [8, 8]}},
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}], "fill_value": "NaN",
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
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}], "fill_value": 0,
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
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}], "fill_value": 0,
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
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}], "fill_value": 0,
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
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}], "fill_value": 0,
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
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}], "fill_value": 0,
                        "attributes": {
                            "grid_mapping_name": "krovak",
                            "crs_wkt": "PROJCRS[\"S-JTSK / Krovak East North\",ID[\"EPSG\",5514]]"
                        }
                    },
                    "b_geos": {
                        "zarr_format": 3, "node_type": "array", "shape": [8, 8],
                        "data_type": "float32",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [8, 8]}},
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}], "fill_value": "NaN",
                        "attributes": {"grid_mapping": "gm_geos_x"}
                    },
                    "b_geos_fixed": {
                        "zarr_format": 3, "node_type": "array", "shape": [8, 8],
                        "data_type": "float32",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [8, 8]}},
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}], "fill_value": "NaN",
                        "attributes": {"grid_mapping": "gm_geos_fixed"}
                    },
                    "b_omerc": {
                        "zarr_format": 3, "node_type": "array", "shape": [8, 8],
                        "data_type": "float32",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [8, 8]}},
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}], "fill_value": "NaN",
                        "attributes": {"grid_mapping": "gm_omerc"}
                    },
                    "b_rot": {
                        "zarr_format": 3, "node_type": "array", "shape": [8, 8],
                        "data_type": "float32",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [8, 8]}},
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}], "fill_value": "NaN",
                        "attributes": {"grid_mapping": "gm_rot"}
                    },
                    "b_krovak": {
                        "zarr_format": 3, "node_type": "array", "shape": [8, 8],
                        "data_type": "float32",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [8, 8]}},
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}], "fill_value": "NaN",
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
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}], "fill_value": "NaN",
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
                            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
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
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}], "fill_value": 0,
                        "attributes": gm_attrs
                    },
                    "band": {
                        "zarr_format": 3, "node_type": "array", "shape": [20, 36],
                        "data_type": "float32",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [20, 36]}},
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}], "fill_value": "NaN",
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

    async fn resolve_cf_grid_mapping_with_units(
        gm_attrs: Value,
        x_units: Option<&str>,
        y_units: Option<&str>,
    ) -> Result<ZarrCrs, ZarrError> {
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
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}], "fill_value": 0,
                        "attributes": gm_attrs
                    },
                    "band": {
                        "zarr_format": 3, "node_type": "array", "shape": [20, 36],
                        "data_type": "float32",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [20, 36]}},
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}], "fill_value": "NaN",
                        "attributes": {"grid_mapping": "spatial_ref"}
                    }
                }
            }
        });
        s.insert("zarr.json", serde_json::to_vec(&root).unwrap());
        let h = ZarrHierarchy::open(&s).await.unwrap();
        let g = h.group(None).unwrap();
        resolve_crs_with_units(&g, g.array("band").unwrap(), x_units, y_units)
    }

    #[tokio::test]
    async fn cf_polar_stereographic_variant_a_and_b_both_poles_issue_1166() {
        // 1. CF-only Variant A: UPS North (matches EPSG:32661 & EPSG:5041)
        let ups_n = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "polar_stereographic",
            "latitude_of_projection_origin": 90.0,
            "straight_vertical_longitude_from_pole": 0.0,
            "scale_factor_at_projection_origin": 0.994,
            "false_easting": 2_000_000.0,
            "false_northing": 2_000_000.0,
            "semi_major_axis": 6_378_137.0,
            "inverse_flattening": 298.257_223_563
        }))
        .await
        .unwrap();
        let ref_32661 = CrsModel::from_epsg(32661).unwrap();
        let ref_5041 = CrsModel::from_epsg(5041).unwrap();
        assert_eq!(ups_n.model, ref_32661);
        assert_eq!(ups_n.model, ref_5041);
        // Verify exact reference coordinates at (20°E, 80°N)
        let (x, y) = ups_n.model.from_lonlat_deg(20.0, 80.0);
        let (rx, ry) = ref_32661.from_lonlat_deg(20.0, 80.0);
        assert!((x - rx).abs() < 1e-6 && (y - ry).abs() < 1e-6);
        let (lon, lat) = ups_n.model.to_lonlat_deg(x, y);
        assert!((lon - 20.0).abs() < 1e-9 && (lat - 80.0).abs() < 1e-9);

        // 2. CF-only Variant A: UPS South (matches EPSG:32761)
        let ups_s = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "polar_stereographic",
            "latitude_of_projection_origin": -90.0,
            "straight_vertical_longitude_from_pole": 0.0,
            "scale_factor_at_projection_origin": 0.994,
            "false_easting": 2_000_000.0,
            "false_northing": 2_000_000.0,
            "semi_major_axis": 6_378_137.0,
            "inverse_flattening": 298.257_223_563
        }))
        .await
        .unwrap();
        let ref_32761 = CrsModel::from_epsg(32761).unwrap();
        assert_eq!(ups_s.model, ref_32761);
        let (xs, ys) = ups_s.model.from_lonlat_deg(20.0, -80.0);
        let (lons, lats) = ups_s.model.to_lonlat_deg(xs, ys);
        assert!((lons - 20.0).abs() < 1e-9 && (lats - (-80.0)).abs() < 1e-9);

        // 3. CF-only Variant A with non-zero central meridian (-45°), both poles
        let rot_n = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "polar_stereographic",
            "latitude_of_projection_origin": 90.0,
            "straight_vertical_longitude_from_pole": -45.0,
            "scale_factor_at_projection_origin": 0.994,
            "false_easting": 0.0,
            "false_northing": 0.0
        }))
        .await
        .unwrap();
        let expected_rot_n = CrsModel::PolarStereographic(PolarStereographic::new_pole_scale(
            Ellipsoid::WGS84,
            false,
            0.994,
            -45.0,
            0.0,
            0.0,
        ));
        assert_eq!(rot_n.model, expected_rot_n);
        let (rnx, rny) = rot_n.model.from_lonlat_deg(-45.0, 75.0);
        assert!(rnx.abs() < 1e-6 && rny < 0.0, "north pole along lon0=-45 should have x=0, y<0");
        let (rnlon, rnlat) = rot_n.model.to_lonlat_deg(rnx, rny);
        assert!((rnlon - (-45.0)).abs() < 1e-9 && (rnlat - 75.0).abs() < 1e-9);

        let rot_s = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "polar_stereographic",
            "latitude_of_projection_origin": -90.0,
            "straight_vertical_longitude_from_pole": -45.0,
            "scale_factor_at_projection_origin": 0.994,
            "false_easting": 0.0,
            "false_northing": 0.0
        }))
        .await
        .unwrap();
        let expected_rot_s = CrsModel::PolarStereographic(PolarStereographic::new_pole_scale(
            Ellipsoid::WGS84,
            true,
            0.994,
            -45.0,
            0.0,
            0.0,
        ));
        assert_eq!(rot_s.model, expected_rot_s);
        let (rsx, rsy) = rot_s.model.from_lonlat_deg(-45.0, -75.0);
        assert!(rsx.abs() < 1e-6 && rsy > 0.0, "south pole along lon0=-45 should have x=0, y>0");
        let (rslon, rslat) = rot_s.model.to_lonlat_deg(rsx, rsy);
        assert!((rslon - (-45.0)).abs() < 1e-9 && (rslat - (-75.0)).abs() < 1e-9);

        // 4. CF-only Variant B (`standard_parallel`), north (EPSG:3413) & south (EPSG:3031)
        let nsidc_n = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "polar_stereographic",
            "standard_parallel": 70.0,
            "straight_vertical_longitude_from_pole": -45.0,
            "false_easting": 0.0,
            "false_northing": 0.0
        }))
        .await
        .unwrap();
        assert_eq!(nsidc_n.model, CrsModel::from_epsg(3413).unwrap());

        let antarctic_s = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "polar_stereographic",
            "standard_parallel": -71.0,
            "straight_vertical_longitude_from_pole": 0.0,
            "false_easting": 0.0,
            "false_northing": 0.0
        }))
        .await
        .unwrap();
        assert_eq!(antarctic_s.model, CrsModel::from_epsg(3031).unwrap());

        // 5. rioxarray-style EPSG:32661 (both CF Variant A attrs and crs_wkt)
        let rio_32661 = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "polar_stereographic",
            "latitude_of_projection_origin": 90.0,
            "straight_vertical_longitude_from_pole": 0.0,
            "scale_factor_at_projection_origin": 0.994,
            "false_easting": 2_000_000.0,
            "false_northing": 2_000_000.0,
            "semi_major_axis": 6_378_137.0,
            "inverse_flattening": 298.257_223_563,
            "crs_wkt": r#"PROJCRS["WGS 84 / UPS North (E,N)",ID["EPSG",32661]]"#
        }))
        .await
        .unwrap();
        assert_eq!(rio_32661.epsg, Some(32661));
        assert_eq!(rio_32661.model, ref_32661);
    }

    #[tokio::test]
    async fn cf_grid_mapping_honors_epsg_datum_shifts_2m_gate_and_linear_units_issue_1165() {
        // 1. rioxarray EPSG:27700 (OSGB36 / BNG): must use DatumShifted with OSGB36 Helmert
        let bng = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "transverse_mercator",
            "latitude_of_projection_origin": 49.0,
            "longitude_of_central_meridian": -2.0,
            "scale_factor_at_central_meridian": 0.999_601_271_7,
            "false_easting": 400_000.0,
            "false_northing": -100_000.0,
            "semi_major_axis": 6_377_563.396,
            "inverse_flattening": 299.324_964_6,
            "crs_wkt": r#"PROJCRS["OSGB36 / British National Grid",ID["EPSG",27700]]"#
        }))
        .await
        .unwrap();
        assert_eq!(bng.epsg, Some(27700));
        assert_eq!(bng.model, CrsModel::from_epsg(27700).unwrap());
        assert!(matches!(bng.model, CrsModel::DatumShifted { .. }));

        // 2. rioxarray EPSG:4267 (NAD27 geographic): must use DatumShifted with NAD27 Helmert
        let nad27 = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "latitude_longitude",
            "semi_major_axis": 6_378_206.4,
            "inverse_flattening": 294.978_698_213_898,
            "crs_wkt": r#"GEOGCRS["NAD27",ID["EPSG",4267]]"#
        }))
        .await
        .unwrap();
        assert_eq!(nad27.epsg, Some(4267));
        assert_eq!(nad27.model, CrsModel::from_epsg(4267).unwrap());
        assert!(matches!(nad27.model, CrsModel::DatumShifted { .. }));

        // 3. rioxarray EPSG:2227 (CA State Plane Zone 3, US survey feet, no x/y units)
        let ca_ftus = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "lambert_conformal_conic",
            "standard_parallel": [37.066_666_666_666_67, 38.433_333_333_333_33],
            "latitude_of_projection_origin": 36.5,
            "longitude_of_central_meridian": -120.5,
            "false_easting": 6_561_666.666_666_667,
            "false_northing": 1_640_416.666_666_667,
            "semi_major_axis": 6_378_137.0,
            "inverse_flattening": 298.257_222_101,
            "crs_wkt": r#"PROJCRS["NAD83 / California zone 3 (ftUS)",ID["EPSG",2227]]"#
        }))
        .await
        .unwrap();
        assert_eq!(ca_ftus.epsg, Some(2227));
        assert_eq!(ca_ftus.model, CrsModel::from_epsg(2227).unwrap());
        assert!((ca_ftus.model.linear_unit_metres() - 1200.0 / 3937.0).abs() < 1e-12);

        // 4. Unsupported datum EPSG code (ED50 EPSG:23030) alongside CF grid_mapping_name
        //    must be refused (not fall back to unshifted CF!).
        let ed50_err = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "transverse_mercator",
            "latitude_of_projection_origin": 0.0,
            "longitude_of_central_meridian": -3.0,
            "scale_factor_at_central_meridian": 0.9996,
            "false_easting": 500_000.0,
            "false_northing": 0.0,
            "semi_major_axis": 6_378_388.0,
            "inverse_flattening": 297.0,
            "crs_wkt": r#"PROJCRS["ED50 / UTM zone 30N",ID["EPSG",23030]]"#
        }))
        .await
        .unwrap_err();
        assert!(matches!(ed50_err, ZarrError::UnsupportedCrs { .. }), "{ed50_err:?}");

        // 5. CF parameters contradicting accompanying EPSG code are refused (#1267/#1317)
        let contradict_err = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "transverse_mercator",
            "latitude_of_projection_origin": 0.0,
            "longitude_of_central_meridian": -123.0,
            "scale_factor_at_central_meridian": 0.9996,
            "false_easting": 500_000.0,
            "false_northing": 0.0,
            "crs_wkt": r#"PROJCRS["WGS 84 / UTM zone 11N",ID["EPSG",32611]]"#
        }))
        .await
        .unwrap_err();
        match &contradict_err {
            ZarrError::UnsupportedCrs { detail, .. } => {
                assert!(detail.contains("contradict"), "unexpected detail: {detail}");
            }
            other => panic!("expected UnsupportedCrs, got {other:?}"),
        }

        // 6. CF-only non-WGS84 ellipsoid (Airy 1830, no EPSG, no towgs84) must be refused
        let airy_err = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "transverse_mercator",
            "latitude_of_projection_origin": 49.0,
            "longitude_of_central_meridian": -2.0,
            "scale_factor_at_central_meridian": 0.999_601_271_7,
            "false_easting": 400_000.0,
            "false_northing": -100_000.0,
            "semi_major_axis": 6_377_563.396,
            "inverse_flattening": 299.324_964_6
        }))
        .await
        .unwrap_err();
        assert!(matches!(airy_err, ZarrError::UnsupportedCrs { .. }), "{airy_err:?}");

        // 7. CF-only non-WGS84 horizontal_datum_name must be refused
        let datum_err = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "latitude_longitude",
            "horizontal_datum_name": "European Datum 1950"
        }))
        .await
        .unwrap_err();
        assert!(matches!(datum_err, ZarrError::UnsupportedCrs { .. }), "{datum_err:?}");

        // 7b. pyproj.CRS.to_cf() sentinel `horizontal_datum_name: "unknown"` with WGS84/sphere
        //     ellipsoid must be accepted, while `"unknown"` with a non-WGS84 ellipsoid (Airy 1830)
        //     must still be refused.
        let unknown_wgs84 = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "latitude_longitude",
            "horizontal_datum_name": "unknown",
            "semi_major_axis": 6_378_137.0,
            "inverse_flattening": 298.257_223_563
        }))
        .await
        .expect("pyproj unknown datum on WGS84 ellipsoid must resolve");
        assert_eq!(unknown_wgs84.model, CrsModel::from_epsg(4326).unwrap());

        let unknown_airy = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "latitude_longitude",
            "horizontal_datum_name": "unknown",
            "semi_major_axis": 6_377_563.396,
            "inverse_flattening": 299.324_964_6
        }))
        .await
        .unwrap_err();
        assert!(matches!(unknown_airy, ZarrError::UnsupportedCrs { .. }), "{unknown_airy:?}");

        // 8. CF-only Airy 1830 WITH explicit 7-param towgs84 resolves to DatumShifted
        let airy_shifted = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "transverse_mercator",
            "latitude_of_projection_origin": 49.0,
            "longitude_of_central_meridian": -2.0,
            "scale_factor_at_central_meridian": 0.999_601_271_7,
            "false_easting": 400_000.0,
            "false_northing": -100_000.0,
            "semi_major_axis": 6_377_563.396,
            "inverse_flattening": 299.324_964_6,
            "towgs84": [446.448, -125.157, 542.060, 0.1502, 0.2470, 0.8421, -20.4894]
        }))
        .await
        .unwrap();
        assert!(matches!(airy_shifted.model, CrsModel::DatumShifted { .. }));
        let (ax, ay) = airy_shifted.model.from_lonlat_deg(-0.1276, 51.5072);
        let (bx, by) = bng.model.from_lonlat_deg(-0.1276, 51.5072);
        assert!((ax - bx).hypot(ay - by) < 1e-3);

        // 9. Hand-written CF transverse_mercator with x/y `units: "km"`
        let tm_km = resolve_cf_grid_mapping_with_units(
            serde_json::json!({
                "grid_mapping_name": "transverse_mercator",
                "latitude_of_projection_origin": 0.0,
                "longitude_of_central_meridian": -3.0,
                "scale_factor_at_central_meridian": 0.9996,
                "false_easting": 500.0,
                "false_northing": 0.0
            }),
            Some("km"),
            Some("km"),
        )
        .await
        .unwrap();
        assert!((tm_km.model.linear_unit_metres() - 1000.0).abs() < 1e-9);
        let utm30 = CrsModel::from_epsg(32630).unwrap();
        let (xm, ym) = utm30.from_lonlat_deg(-1.5, 52.0);
        let (xkm, ykm) = tm_km.model.from_lonlat_deg(-1.5, 52.0);
        assert!((xkm * 1000.0 - xm).abs() < 1e-4 && (ykm * 1000.0 - ym).abs() < 1e-4);

        // 10. Mismatched or unknown projected coordinate units are refused
        let mismatch_err = resolve_cf_grid_mapping_with_units(
            serde_json::json!({
                "grid_mapping_name": "transverse_mercator",
                "longitude_of_central_meridian": -3.0
            }),
            Some("km"),
            Some("m"),
        )
        .await
        .unwrap_err();
        assert!(matches!(mismatch_err, ZarrError::UnsupportedCrs { .. }));

        let bad_unit_err = resolve_cf_grid_mapping_with_units(
            serde_json::json!({
                "grid_mapping_name": "transverse_mercator",
                "longitude_of_central_meridian": -3.0
            }),
            Some("furlongs"),
            Some("furlongs"),
        )
        .await
        .unwrap_err();
        assert!(matches!(bad_unit_err, ZarrError::UnsupportedCrs { .. }));

        // 11. EPSG:32630 store with explicit `units: "km"` on x/y rescales false_easting to km
        let epsg_km = resolve_cf_grid_mapping_with_units(
            serde_json::json!({
                "grid_mapping_name": "transverse_mercator",
                "latitude_of_projection_origin": 0.0,
                "longitude_of_central_meridian": -3.0,
                "scale_factor_at_central_meridian": 0.9996,
                "false_easting": 500.0,
                "false_northing": 0.0,
                "crs_wkt": r#"PROJCRS["WGS 84 / UTM zone 30N",ID["EPSG",32630]]"#
            }),
            Some("km"),
            Some("km"),
        )
        .await
        .unwrap();
        assert_eq!(epsg_km.epsg, Some(32630));
        assert!((epsg_km.model.linear_unit_metres() - 1000.0).abs() < 1e-9);
        let (ekx, eky) = epsg_km.model.from_lonlat_deg(-1.5, 52.0);
        assert!((ekx * 1000.0 - xm).abs() < 1e-4 && (eky * 1000.0 - ym).abs() < 1e-4);
    }

    #[test]
    fn info_label_formats_epsg_uri_or_falls_back_to_description() {
        let with_epsg = ZarrCrs {
            model: CrsModel::Epsg3857,
            epsg: Some(3857),
            description: "EPSG:3857".into(),
        };
        assert_eq!(
            with_epsg.info_label(),
            "http://www.opengis.net/def/crs/EPSG/0/3857"
        );

        let custom = ZarrCrs {
            model: CrsModel::Geographic,
            epsg: None,
            description: "CF:albers_conical_equal_area".into(),
        };
        assert_eq!(custom.info_label(), "CF:albers_conical_equal_area");
    }

    #[test]
    fn pure_unit_epsg_datum_and_projjson_helpers_handle_edge_cases() {
        // parse_linear_unit_metres
        assert_eq!(parse_linear_unit_metres("m"), Some(1.0));
        assert_eq!(parse_linear_unit_metres("Metres"), Some(1.0));
        assert_eq!(parse_linear_unit_metres("km"), Some(1000.0));
        assert_eq!(parse_linear_unit_metres("cm"), Some(0.01));
        assert_eq!(parse_linear_unit_metres("mm"), Some(0.001));
        assert_eq!(parse_linear_unit_metres("dm"), Some(0.1));
        assert_eq!(parse_linear_unit_metres("international_foot"), Some(0.3048));
        assert_eq!(parse_linear_unit_metres("us-survey-foot"), Some(1200.0 / 3937.0));
        assert_eq!(parse_linear_unit_metres("mi"), Some(1609.344));
        assert_eq!(parse_linear_unit_metres("yd"), Some(0.9144));
        assert_eq!(parse_linear_unit_metres("degrees"), None);
        assert_eq!(parse_linear_unit_metres(""), None);

        // parse_epsg_str
        assert_eq!(parse_epsg_str("EPSG:4326"), Some(4326));
        assert_eq!(parse_epsg_str("  epsg: 32610 "), Some(32610));
        assert_eq!(parse_epsg_str("EPSG:0"), None);
        assert_eq!(parse_epsg_str("EPSG:99999"), None);
        assert_eq!(parse_epsg_str("OGC:CRS84"), None);
        assert_eq!(parse_epsg_str("4326"), None);
        assert_eq!(parse_epsg_str("épsg:4326"), None);

        // is_wgs84_like_datum_name & is_wgs84_like_ellipsoid_name
        assert!(is_wgs84_like_datum_name(""));
        assert!(is_wgs84_like_datum_name("unknown"));
        assert!(is_wgs84_like_datum_name("unnamed"));
        assert!(is_wgs84_like_datum_name("WGS_1984"));
        assert!(is_wgs84_like_datum_name("North American Datum 1983"));
        assert!(is_wgs84_like_datum_name("ETRS89"));
        assert!(is_wgs84_like_datum_name("GDA2020"));
        assert!(!is_wgs84_like_datum_name("North American Datum 1927"));
        assert!(!is_wgs84_like_datum_name("OSGB_1936"));
        assert!(!is_wgs84_like_datum_name("European Datum 1950"));
        assert!(!is_wgs84_like_datum_name("Unknown Historical Datum"));

        assert!(is_wgs84_like_ellipsoid_name(""));
        assert!(is_wgs84_like_ellipsoid_name("GRS 1980"));
        assert!(is_wgs84_like_ellipsoid_name("Sphere"));
        assert!(!is_wgs84_like_ellipsoid_name("Clarke 1866"));
        assert!(!is_wgs84_like_ellipsoid_name("Airy 1830"));

        // projjson_unit_to_metres & projjson_unit_to_degrees
        assert_eq!(projjson_unit_to_metres(Some(&serde_json::json!("km"))), Some(1000.0));
        assert_eq!(
            projjson_unit_to_metres(Some(&serde_json::json!({"conversion_factor": 0.3048}))),
            Some(0.3048)
        );
        assert_eq!(
            projjson_unit_to_metres(Some(&serde_json::json!({"conversion_factor": -1.0}))),
            None
        );
        assert!((projjson_unit_to_degrees(Some(&serde_json::json!("grad"))) - 0.9).abs() < 1e-12);
        assert!(
            (projjson_unit_to_degrees(Some(&serde_json::json!("radian")))
                - (180.0 / std::f64::consts::PI))
            .abs()
                < 1e-12
        );
        assert_eq!(projjson_unit_to_degrees(None), 1.0);

        // extract_epsg_from_projjson
        assert_eq!(
            extract_epsg_from_projjson(&serde_json::json!({"id": {"authority": "EPSG", "code": 0}})),
            None
        );
        assert_eq!(
            extract_epsg_from_projjson(&serde_json::json!({
                "ids": [
                    {"authority": "OGC", "code": "CRS84"},
                    {"authority": "EPSG", "code": "3857"}
                ]
            })),
            Some(3857)
        );
    }

    #[tokio::test]
    async fn resolves_extended_cf_grid_mapping_geoproj_and_additional_cf_projections() {
        // 1. GeoZarr `geo-proj` object with epsg and code
        let gp_epsg = resolve_with_attrs(
            serde_json::json!({"geo-proj": {"epsg": 3857}}),
            serde_json::json!({}),
        )
        .await
        .unwrap();
        assert_eq!(gp_epsg.epsg, Some(3857));
        assert_eq!(gp_epsg.model, CrsModel::Epsg3857);

        let gp_code = resolve_with_attrs(
            serde_json::json!({"geo-proj": {"code": "EPSG:4326"}}),
            serde_json::json!({}),
        )
        .await
        .unwrap();
        assert_eq!(gp_code.epsg, Some(4326));

        // 2. Missing referenced `grid_mapping` variable refuses instead of defaulting to 4326
        let missing_gm = resolve_with_attrs(
            serde_json::json!({}),
            serde_json::json!({"grid_mapping": "nonexistent_gm: x y"}),
        )
        .await
        .unwrap_err();
        assert!(matches!(missing_gm, ZarrError::UnsupportedCrs { ref crs, .. } if crs == "nonexistent_gm"));

        // 3. CF Albers (2 parallels & 1 parallel), Sinusoidal, Cylindrical Equal Area, Equal Earth
        let alb = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "albers_conical_equal_area",
            "standard_parallel": [29.5, 45.5],
            "latitude_of_projection_origin": 23.0,
            "longitude_of_central_meridian": -96.0
        }))
        .await
        .unwrap();
        assert!(matches!(alb.model, CrsModel::Albers(_)));

        let alb_missing = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "albers_conical_equal_area",
            "longitude_of_central_meridian": -96.0
        }))
        .await
        .unwrap_err();
        assert!(matches!(alb_missing, ZarrError::UnsupportedCrs { .. }));

        let sinu = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "sinusoidal",
            "longitude_of_central_meridian": 0.0
        }))
        .await
        .unwrap();
        assert!(matches!(sinu.model, CrsModel::Sinusoidal(_)));

        let cea = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "lambert_cylindrical_equal_area",
            "standard_parallel": 30.0,
            "longitude_of_central_meridian": 0.0
        }))
        .await
        .unwrap();
        assert!(matches!(cea.model, CrsModel::CylindricalEqualArea(_)));

        let ee = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "equal_earth",
            "longitude_of_central_meridian": 0.0
        }))
        .await
        .unwrap();
        assert!(matches!(ee.model, CrsModel::EqualEarth(_)));

        // 4. Non-Greenwich prime meridian and malformed towgs84 are rejected
        let paris_pm = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "latitude_longitude",
            "longitude_of_prime_meridian": 2.3372291667
        }))
        .await
        .unwrap_err();
        assert!(matches!(paris_pm, ZarrError::UnsupportedCrs { .. }));

        let bad_towgs = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "latitude_longitude",
            "towgs84": [1.0, 2.0, 3.0, 4.0, 5.0]
        }))
        .await
        .unwrap_err();
        assert!(matches!(bad_towgs, ZarrError::UnsupportedCrs { .. }));

        // 5. 3-param zero towgs84 on WGS84 keeps plain Geographic (not DatumShifted)
        let zero_towgs = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "latitude_longitude",
            "towgs84": [0.0, 0.0, 0.0]
        }))
        .await
        .unwrap();
        assert_eq!(zero_towgs.epsg, Some(4326));
        assert!(matches!(zero_towgs.model, CrsModel::Geographic));
    }

    #[tokio::test]
    async fn scope_first_crs_precedence_same_scope_conflict_and_cf_fallback_issue_1700() {
        async fn resolve_with_scopes(
            group_attrs: Value,
            array_attrs: Value,
            gm_attrs: Option<Value>,
        ) -> Result<ZarrCrs, ZarrError> {
            let mut store = MemoryStore::new();
            let mut metadata = serde_json::Map::new();
            let mut band_attrs = array_attrs.as_object().cloned().unwrap_or_default();
            if let Some(gm) = gm_attrs {
                band_attrs.insert("grid_mapping".into(), Value::String("gm".into()));
                metadata.insert(
                    "gm".into(),
                    serde_json::json!({
                        "zarr_format": 3,
                        "node_type": "array",
                        "shape": [],
                        "data_type": "int32",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": []}},
                        "chunk_key_encoding": {"name": "default"},
                        "fill_value": 0,
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                        "attributes": gm
                    }),
                );
            }
            metadata.insert(
                "band".into(),
                serde_json::json!({
                    "zarr_format": 3,
                    "node_type": "array",
                    "shape": [4, 4],
                    "data_type": "float32",
                    "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 4]}},
                    "chunk_key_encoding": {"name": "default"},
                    "fill_value": 0.0,
                    "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                    "attributes": Value::Object(band_attrs)
                }),
            );
            let root = serde_json::json!({
                "zarr_format": 3,
                "node_type": "group",
                "attributes": group_attrs,
                "consolidated_metadata": {
                    "kind": "inline",
                    "metadata": Value::Object(metadata)
                }
            });
            store.insert("zarr.json", serde_json::to_vec(&root).unwrap());
            let h = ZarrHierarchy::open(&store).await.unwrap();
            let g = h.group(None).unwrap();
            resolve_crs(&g, g.array("band").unwrap())
        }

        let wkt_3857 = r#"PROJCRS["WGS 84 / Pseudo-Mercator",ID["EPSG",3857]]"#;

        // 1. Group EPSG:4326 + variable grid_mapping WKT for EPSG:3857 -> EPSG:3857 wins!
        let local_gm_wins = resolve_with_scopes(
            serde_json::json!({"epsg": 4326}),
            serde_json::json!({}),
            Some(serde_json::json!({"crs_wkt": wkt_3857})),
        )
        .await
        .unwrap();
        assert_eq!(local_gm_wins.epsg, Some(3857));
        assert_eq!(local_gm_wins.model, CrsModel::Epsg3857);

        // 2. Group EPSG:4326 + array-level WKT for EPSG:3857 -> EPSG:3857 wins over group!
        let local_arr_wins = resolve_with_scopes(
            serde_json::json!({"proj:epsg": 4326}),
            serde_json::json!({"proj:wkt2": wkt_3857}),
            None,
        )
        .await
        .unwrap();
        assert_eq!(local_arr_wins.epsg, Some(3857));
        assert_eq!(local_arr_wins.model, CrsModel::Epsg3857);

        // 3. Conflicting EPSG:4326 and WKT for EPSG:3857 on the SAME grid mapping -> conflict error.
        let same_gm_conflict = resolve_with_scopes(
            serde_json::json!({}),
            serde_json::json!({}),
            Some(serde_json::json!({
                "epsg": 4326,
                "crs_wkt": wkt_3857
            })),
        )
        .await
        .unwrap_err();
        assert!(
            matches!(&same_gm_conflict, ZarrError::UnsupportedCrs { detail, .. } if detail.contains("conflicting")),
            "expected explicit conflict error, got: {same_gm_conflict:?}"
        );

        // 4. Conflicting EPSG:4326 and PROJJSON for EPSG:3857 on the SAME array -> conflict error.
        let same_arr_conflict = resolve_with_scopes(
            serde_json::json!({}),
            serde_json::json!({
                "proj:code": "EPSG:4326",
                "proj:projjson": {
                    "type": "ProjectedCRS",
                    "name": "WGS 84 / Pseudo-Mercator",
                    "id": {"authority": "EPSG", "code": 3857}
                }
            }),
            None,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(&same_arr_conflict, ZarrError::UnsupportedCrs { detail, .. } if detail.contains("conflicting")),
            "expected explicit conflict error, got: {same_arr_conflict:?}"
        );

        // 5. Agreeing EPSG:3857 + WKT for EPSG:3857 on the SAME grid mapping -> succeeds!
        let same_gm_agree = resolve_with_scopes(
            serde_json::json!({}),
            serde_json::json!({}),
            Some(serde_json::json!({
                "epsg": 3857,
                "crs_wkt": wkt_3857
            })),
        )
        .await
        .unwrap();
        assert_eq!(same_gm_agree.epsg, Some(3857));

        // 6. Valid authority-less WKT + CF grid_mapping_name falls back cleanly to CF
        //    (even when group has an inherited EPSG:4326 default!).
        let authorityless_wkt = concat!(
            r#"PROJCS["Custom TM",GEOGCS["WGS 84",DATUM["WGS_1984","#,
            r#"SPHEROID["WGS 84",6378137,298.257223563]]],PROJECTION["Transverse_Mercator"],"#,
            r#"PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",-123],"#,
            r#"PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",500000],"#,
            r#"PARAMETER["false_northing",0],UNIT["metre",1]]"#,
        );
        let cf_fallback = resolve_with_scopes(
            serde_json::json!({"epsg": 4326}),
            serde_json::json!({}),
            Some(serde_json::json!({
                "crs_wkt": authorityless_wkt,
                "grid_mapping_name": "transverse_mercator",
                "latitude_of_projection_origin": 0.0,
                "longitude_of_central_meridian": -123.0,
                "scale_factor_at_central_meridian": 0.9996,
                "false_easting": 500_000.0,
                "false_northing": 0.0
            })),
        )
        .await
        .unwrap();
        assert_eq!(cf_fallback.epsg, None);
        assert_eq!(cf_fallback.description, "CF:transverse_mercator");
        assert!(matches!(cf_fallback.model, CrsModel::TransverseMercator(_)));

        // 7. Malformed WKT (missing closing bracket) on grid_mapping MUST be rejected even if
        //    CF grid_mapping_name is also present (no silent fallback on syntax errors!).
        let malformed_wkt_err = resolve_with_scopes(
            serde_json::json!({}),
            serde_json::json!({}),
            Some(serde_json::json!({
                "crs_wkt": r#"PROJCRS["broken",ID["EPSG",4326]"#,
                "grid_mapping_name": "latitude_longitude"
            })),
        )
        .await
        .unwrap_err();
        assert!(
            matches!(&malformed_wkt_err, ZarrError::UnsupportedCrs { detail, .. } if detail.contains("invalid WKT syntax")),
            "expected invalid WKT syntax error, got: {malformed_wkt_err:?}"
        );

        // 8. Unresolved authority-less WKT in a higher scope (grid_mapping or array attributes)
        //    with NO CF projection attributes MUST surface its error instead of silently
        //    inheriting a lower-scope group default (EPSG:4326).
        let unresolved_gm_err = resolve_with_scopes(
            serde_json::json!({"epsg": 4326}),
            serde_json::json!({}),
            Some(serde_json::json!({"crs_wkt": authorityless_wkt})),
        )
        .await
        .unwrap_err();
        assert!(
            matches!(&unresolved_gm_err, ZarrError::UnsupportedCrs { detail, .. } if detail.contains("no recognized trailing EPSG")),
            "expected unresolved higher-scope WKT error instead of group 4326 fallback, got: {unresolved_gm_err:?}"
        );

        let unresolved_arr_err = resolve_with_scopes(
            serde_json::json!({"epsg": 4326}),
            serde_json::json!({"proj:wkt2": authorityless_wkt}),
            None,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(&unresolved_arr_err, ZarrError::UnsupportedCrs { detail, .. } if detail.contains("no recognized trailing EPSG")),
            "expected unresolved array-scope WKT error instead of group 4326 fallback, got: {unresolved_arr_err:?}"
        );

        // 9. Authority-less Transverse Mercator WKT + contradictory CF `latitude_longitude`
        //    in the same grid_mapping MUST return a conflict error instead of accepting CF.
        let wkt_vs_cf_conflict = resolve_with_scopes(
            serde_json::json!({}),
            serde_json::json!({}),
            Some(serde_json::json!({
                "crs_wkt": authorityless_wkt,
                "grid_mapping_name": "latitude_longitude"
            })),
        )
        .await
        .unwrap_err();
        assert!(
            matches!(&wkt_vs_cf_conflict, ZarrError::UnsupportedCrs { detail, .. } if detail.contains("conflicting")),
            "expected WKT vs CF conflict error, got: {wkt_vs_cf_conflict:?}"
        );
    }

    #[tokio::test]
    async fn cf_spherical_latitude_longitude_with_authorityless_spatial_ref_succeeds() {
        // Exact Dynamical.org / NOAA GFS / GEFS / ECMWF spherical-Earth WKT2 pattern
        let gfs_sphere_wkt = concat!(
            r#"GEOGCRS["unknown","#,
            r#"DATUM["unknown","#,
            r#"ELLIPSOID["unknown",6371229,0,LENGTHUNIT["metre",1,ID["EPSG",9001]]]],"#,
            r#"PRIMEM["Greenwich",0,ANGLEUNIT["degree",0.0174532925199433,ID["EPSG",9122]]],"#,
            r#"CS[ellipsoidal,2],"#,
            r#"AXIS["longitude",east,ORDER[1],ANGLEUNIT["degree",0.0174532925199433,ID["EPSG",9122]]],"#,
            r#"AXIS["latitude",north,ORDER[2],ANGLEUNIT["degree",0.0174532925199433,ID["EPSG",9122]]]]"#,
        );

        // 1. Dynamical.org / NOAA GFS: semi_major_axis = 6371229, inverse_flattening = 0,
        //    horizontal_datum_name = "unknown", plus matching spatial_ref & crs_wkt -> succeeds!
        let gfs_crs = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "latitude_longitude",
            "horizontal_datum_name": "unknown",
            "semi_major_axis": 6_371_229.0,
            "inverse_flattening": 0.0,
            "spatial_ref": gfs_sphere_wkt,
            "crs_wkt": gfs_sphere_wkt
        }))
        .await
        .expect("spherical-Earth GFS/Dynamical.org latitude_longitude + matching spatial_ref must succeed");
        assert_eq!(gfs_crs.model, CrsModel::Geographic);
        assert_eq!(gfs_crs.epsg, Some(4326));

        // 2. Same with `earth_radius = 6371229` + matching `spatial_ref` -> succeeds!
        let earth_radius_crs = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "latitude_longitude",
            "earth_radius": 6_371_229.0,
            "spatial_ref": gfs_sphere_wkt
        }))
        .await
        .expect("earth_radius=6371229 + matching spatial_ref must succeed");
        assert_eq!(earth_radius_crs.model, CrsModel::Geographic);

        // 3. Same with authority-less `proj:projjson` sphere -> succeeds!
        let projjson_sphere_crs = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "latitude_longitude",
            "semi_major_axis": 6_371_229.0,
            "inverse_flattening": 0.0,
            "proj:projjson": {
                "type": "GeographicCRS",
                "name": "unknown",
                "datum": {
                    "type": "GeodeticReferenceFrame",
                    "name": "unknown",
                    "ellipsoid": {
                        "name": "unknown",
                        "radius": 6_371_229.0
                    }
                }
            }
        }))
        .await
        .expect("spherical-Earth latitude_longitude + matching PROJJSON sphere must succeed");
        assert_eq!(projjson_sphere_crs.model, CrsModel::Geographic);

        // 4. CF `latitude_longitude` with NO ellipsoid attributes + authority-less Earth sphere
        //    `spatial_ref` -> succeeds (CF did not assert WGS84; Earth sphere is accepted).
        let omitted_ellip_crs = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "latitude_longitude",
            "spatial_ref": gfs_sphere_wkt
        }))
        .await
        .expect("CF latitude_longitude without ellipsoid attrs + Earth sphere spatial_ref must succeed");
        assert_eq!(omitted_ellip_crs.model, CrsModel::Geographic);

        // 5. Genuine contradiction: CF explicitly declares WGS84 (`semi_major_axis = 6378137`),
        //    while `spatial_ref` declares a 6371229 sphere -> MUST fail!
        let wgs84_vs_sphere = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "latitude_longitude",
            "semi_major_axis": 6_378_137.0,
            "inverse_flattening": 298.257_223_563,
            "spatial_ref": gfs_sphere_wkt
        }))
        .await
        .unwrap_err();
        assert!(
            matches!(&wgs84_vs_sphere, ZarrError::UnsupportedCrs { detail, .. } if detail.contains("conflicting") && detail.contains("ellipsoid")),
            "expected conflicting ellipsoid error for explicit WGS84 vs sphere, got: {wgs84_vs_sphere:?}"
        );

        // 6. Genuine contradiction: CF declares 6371229 sphere, while `spatial_ref` declares
        //    Clarke 1866 -> MUST fail!
        let clarke_wkt = concat!(
            r#"GEOGCRS["unknown","#,
            r#"DATUM["unknown","#,
            r#"ELLIPSOID["Clarke 1866",6378206.4,294.978698213898,LENGTHUNIT["metre",1]]],"#,
            r#"CS[ellipsoidal,2],AXIS["lon",east,ORDER[1]],AXIS["lat",north,ORDER[2]]]"#,
        );
        let sphere_vs_clarke = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "latitude_longitude",
            "semi_major_axis": 6_371_229.0,
            "inverse_flattening": 0.0,
            "spatial_ref": clarke_wkt
        }))
        .await
        .unwrap_err();
        assert!(
            matches!(&sphere_vs_clarke, ZarrError::UnsupportedCrs { detail, .. } if detail.contains("conflicting") && detail.contains("ellipsoid")),
            "expected conflicting ellipsoid error for sphere vs Clarke 1866, got: {sphere_vs_clarke:?}"
        );

        // 7. Genuine contradiction: CF declares 6371229 sphere, while `spatial_ref` declares
        //    WGS84 ellipsoid -> MUST fail!
        let wgs84_wkt = concat!(
            r#"GEOGCRS["unknown","#,
            r#"DATUM["unknown","#,
            r#"ELLIPSOID["WGS 84",6378137,298.257223563,LENGTHUNIT["metre",1]]],"#,
            r#"CS[ellipsoidal,2],AXIS["lon",east,ORDER[1]],AXIS["lat",north,ORDER[2]]]"#,
        );
        let sphere_vs_wgs84 = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "latitude_longitude",
            "semi_major_axis": 6_371_229.0,
            "inverse_flattening": 0.0,
            "spatial_ref": wgs84_wkt
        }))
        .await
        .unwrap_err();
        assert!(
            matches!(&sphere_vs_wgs84, ZarrError::UnsupportedCrs { detail, .. } if detail.contains("conflicting") && detail.contains("ellipsoid")),
            "expected conflicting ellipsoid error for sphere vs WGS84, got: {sphere_vs_wgs84:?}"
        );

        // 8. Genuine contradiction: CF `latitude_longitude` with NO ellipsoid attrs + Clarke 1866
        //    `spatial_ref` -> MUST still fail!
        let omitted_vs_clarke = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "latitude_longitude",
            "spatial_ref": clarke_wkt
        }))
        .await
        .unwrap_err();
        assert!(
            matches!(&omitted_vs_clarke, ZarrError::UnsupportedCrs { detail, .. } if detail.contains("conflicting") && detail.contains("ellipsoid")),
            "expected conflicting ellipsoid error for omitted CF ellipsoid vs Clarke 1866, got: {omitted_vs_clarke:?}"
        );
    }

    #[tokio::test]
    async fn geostationary_spatial_ref_wkt_never_leaks_epsg_zero_and_honors_rad_units() {
        let goes_wkt = r#"PROJCS["unnamed",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Geostationary_Satellite"],PARAMETER["central_meridian",-75],PARAMETER["satellite_height",35786023],PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1],EXTENSION["PROJ4","+proj=geos +h=35786023 +lon_0=-75 +sweep=x +datum=WGS84 +units=m +no_defs"]]"#;
        let mut store = MemoryStore::new();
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
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}], "fill_value": 0,
                        "attributes": {
                            "spatial_ref": goes_wkt,
                            "grid_mapping_name": "geostationary",
                            "perspective_point_height": 35_786_023.0,
                            "longitude_of_projection_origin": -75.0,
                            "sweep_angle_axis": "x"
                        }
                    },
                    "band": {
                        "zarr_format": 3, "node_type": "array", "shape": [4, 4],
                        "data_type": "float32",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 4]}},
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}], "fill_value": "NaN",
                        "attributes": { "grid_mapping": "spatial_ref" }
                    }
                }
            }
        });
        store.insert("zarr.json", serde_json::to_vec(&root).unwrap());
        let h = ZarrHierarchy::open(&store).await.unwrap();
        let g = h.group(None).unwrap();
        let meta = g.array("band").unwrap();

        let crs_m = resolve_crs(&g, meta).expect("Geostationary spatial_ref should resolve");
        assert_eq!(crs_m.epsg, None, "must never leak Some(0) into epsg");
        assert!(matches!(
            crs_m.model,
            CrsModel::Geostationary(p)
                if p.sweep == SweepAxis::X && (p.h - 35_786_023.0).abs() < 1e-6 && (p.unit - 1.0).abs() < 1e-12
        ));

        let crs_rad = resolve_crs_with_units(&g, meta, Some("rad"), Some("rad"))
            .expect("Geostationary spatial_ref with radian axis units should resolve");
        assert_eq!(crs_rad.epsg, None);
        assert!(matches!(
            crs_rad.model,
            CrsModel::Geostationary(p)
                if p.sweep == SweepAxis::X && (p.unit - 35_786_023.0).abs() < 1e-6
        ));

        // Same-scope conflict: epsg=3857 + Geostationary spatial_ref must error
        let err_epsg_vs_geos = resolve_cf_grid_mapping(serde_json::json!({
            "epsg": 3857,
            "spatial_ref": goes_wkt
        }))
        .await
        .unwrap_err();
        assert!(
            matches!(&err_epsg_vs_geos, ZarrError::UnsupportedCrs { detail, .. } if detail.contains("conflicting CRS declarations")),
            "expected conflict between epsg=3857 and geostationary spatial_ref, got: {err_epsg_vs_geos:?}"
        );

        // Same-scope conflict: sweep=x spatial_ref + sweep=y crs_wkt must error
        let met_wkt = r#"PROJCS["unnamed",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Geostationary_Satellite"],PARAMETER["central_meridian",-75],PARAMETER["satellite_height",35786023],PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1],EXTENSION["PROJ4","+proj=geos +h=35786023 +lon_0=-75 +sweep=y +datum=WGS84 +units=m +no_defs"]]"#;
        let err_sweep_vs_sweep = resolve_cf_grid_mapping(serde_json::json!({
            "spatial_ref": goes_wkt,
            "crs_wkt": met_wkt
        }))
        .await
        .unwrap_err();
        assert!(
            matches!(&err_sweep_vs_sweep, ZarrError::UnsupportedCrs { detail, .. } if detail.contains("conflicting CRS declarations")),
            "expected conflict between sweep=x and sweep=y WKTs, got: {err_sweep_vs_sweep:?}"
        );

        // Internal WKT conflict (central_meridian vs EXTENSION +lon_0) must be a hard error even with valid CF attrs
        let bad_wkt = r#"PROJCS["unnamed",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Geostationary_Satellite"],PARAMETER["central_meridian",-75],PARAMETER["satellite_height",35786023],UNIT["metre",1],EXTENSION["PROJ4","+proj=geos +h=35786023 +lon_0=-137 +sweep=x"]]"#;
        let err_wkt_conflict = resolve_cf_grid_mapping(serde_json::json!({
            "spatial_ref": bad_wkt,
            "grid_mapping_name": "geostationary",
            "perspective_point_height": 35_786_023.0,
            "longitude_of_projection_origin": -75.0,
            "sweep_angle_axis": "x"
        }))
        .await
        .unwrap_err();
        assert!(
            matches!(&err_wkt_conflict, ZarrError::UnsupportedCrs { detail, .. } if detail.contains("conflicting")),
            "expected hard error for conflicting WKT EXTENSION, got: {err_wkt_conflict:?}"
        );

        // Malformed CF sweep_angle_axis="z" and conflicting sweep_angle_axis + fixed_angle_axis must error
        let err_bad_sweep = resolve_cf_grid_mapping(serde_json::json!({
            "spatial_ref": goes_wkt,
            "grid_mapping_name": "geostationary",
            "perspective_point_height": 35_786_023.0,
            "longitude_of_projection_origin": -75.0,
            "sweep_angle_axis": "z"
        }))
        .await
        .unwrap_err();
        assert!(
            matches!(&err_bad_sweep, ZarrError::UnsupportedCrs { detail, .. } if detail.contains("sweep_angle_axis")),
            "expected error for malformed sweep_angle_axis, got: {err_bad_sweep:?}"
        );

        let err_conflicting_axes = resolve_cf_grid_mapping(serde_json::json!({
            "grid_mapping_name": "geostationary",
            "perspective_point_height": 35_786_023.0,
            "longitude_of_projection_origin": -75.0,
            "sweep_angle_axis": "x",
            "fixed_angle_axis": "x"
        }))
        .await
        .unwrap_err();
        assert!(
            matches!(&err_conflicting_axes, ZarrError::UnsupportedCrs { detail, .. } if detail.contains("conflicting")),
            "expected error for conflicting sweep_angle_axis and fixed_angle_axis, got: {err_conflicting_axes:?}"
        );
    }
}
