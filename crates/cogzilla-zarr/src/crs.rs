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
    CrsModel, DeclaredCrsParams, Ellipsoid, ProjectionMethod, ProjectionSpec, SweepAxis,
    datum::{CfDatumDeclaration, resolve_cf_datum},
    parse_linear_unit_metres, validate_crs_params_against_epsg,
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
        let gm_units = gm_attrs.and_then(|a| a.get("units")).and_then(Value::as_str);
        resolve_geostationary_linear_unit(&crs.description, geos.h, x_units, y_units, gm_units)?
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
            crs.model = crs.model.clone().with_linear_unit(target_unit);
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
    let towgs84_vals = match attrs.get("towgs84") {
        None => None,
        Some(Value::Array(arr)) => {
            let parsed: Option<Vec<f64>> = arr.iter().map(Value::as_f64).collect();
            Some(parsed.unwrap_or_default())
        }
        Some(_) => Some(Vec::new()),
    };
    let has_numeric_ellipsoid = attrs.contains_key("semi_major_axis")
        || attrs.contains_key("earth_radius")
        || attrs.contains_key("inverse_flattening")
        || attrs.contains_key("semi_minor_axis");
    let helmert = resolve_cf_datum(
        ellip,
        CfDatumDeclaration {
            horizontal_datum_name: attrs.get("horizontal_datum_name").and_then(Value::as_str),
            reference_ellipsoid_name: attrs
                .get("reference_ellipsoid_name")
                .and_then(Value::as_str),
            has_numeric_ellipsoid,
            towgs84: towgs84_vals.as_deref(),
        },
    )
    .map_err(|detail| ZarrError::UnsupportedCrs {
        crs: format!("CF:{name}"),
        detail,
    })?;

    let false_easting = attr_f64(attrs, "false_easting").unwrap_or(0.0);
    let false_northing = attr_f64(attrs, "false_northing").unwrap_or(0.0);

    let is_angular = matches!(name, "latitude_longitude" | "rotated_latitude_longitude");
    let mut metres_per_unit = if is_angular || name == "geostationary" {
        1.0
    } else {
        let gm_units = attrs.get("units").and_then(Value::as_str);
        resolve_projected_linear_unit(&format!("CF:{name}"), x_units, y_units, gm_units)?
            .unwrap_or(1.0)
    };

    let method = match name {
        "latitude_longitude" => ProjectionMethod::Geographic,
        "transverse_mercator" => ProjectionMethod::TransverseMercator {
            lon0_deg: require_attr_f64(attrs, "longitude_of_central_meridian", name)?,
            lat0_deg: attr_f64(attrs, "latitude_of_projection_origin").unwrap_or(0.0),
            k0: attr_f64(attrs, "scale_factor_at_central_meridian").unwrap_or(1.0),
        },
        "albers_conical_equal_area" => {
            let (lat1_deg, lat2_deg) = require_two_parallels(attrs, name)?;
            ProjectionMethod::Albers {
                lat1_deg,
                lat2_deg,
                lat0_deg: attr_f64(attrs, "latitude_of_projection_origin").unwrap_or(0.0),
                lon0_deg: require_attr_f64(attrs, "longitude_of_central_meridian", name)?,
            }
        }
        "lambert_conformal_conic" => {
            let lat0_deg = attr_f64(attrs, "latitude_of_projection_origin").unwrap_or(0.0);
            let lon0_deg = require_attr_f64(attrs, "longitude_of_central_meridian", name)?;
            let parallels = attr_f64_list(attrs, "standard_parallel");
            if parallels.len() >= 2 {
                ProjectionMethod::Lcc2sp {
                    lat1_deg: parallels[0],
                    lat2_deg: parallels[1],
                    lat0_deg,
                    lon0_deg,
                }
            } else {
                ProjectionMethod::Lcc1sp {
                    lat0_deg: parallels.first().copied().unwrap_or(lat0_deg),
                    lon0_deg,
                    k0: attr_f64(attrs, "scale_factor_at_projection_origin").unwrap_or(1.0),
                }
            }
        }
        "polar_stereographic" => {
            let lon0_deg = attr_f64(attrs, "straight_vertical_longitude_from_pole")
                .or_else(|| attr_f64(attrs, "longitude_of_projection_origin"))
                .unwrap_or(0.0);
            if let Some(lat_ts_deg) = attr_f64(attrs, "standard_parallel")
                && lat_ts_deg.abs() < 90.0 - 1e-9
            {
                ProjectionMethod::PolarStandardParallel {
                    lat_ts_deg,
                    lon0_deg,
                }
            } else {
                let lat0 = attr_f64(attrs, "latitude_of_projection_origin")
                    .or_else(|| attr_f64(attrs, "standard_parallel"))
                    .unwrap_or(90.0);
                ProjectionMethod::PolarPoleScale {
                    south: lat0 < 0.0,
                    k0: attr_f64(attrs, "scale_factor_at_projection_origin").unwrap_or(1.0),
                    lon0_deg,
                }
            }
        }
        "lambert_azimuthal_equal_area" => ProjectionMethod::LambertAzimuthalEqualArea {
            lat0_deg: require_attr_f64(attrs, "latitude_of_projection_origin", name)?,
            lon0_deg: require_attr_f64(attrs, "longitude_of_projection_origin", name)?,
        },
        "sinusoidal" => ProjectionMethod::Sinusoidal {
            lon0_deg: attr_f64(attrs, "longitude_of_projection_origin")
                .or_else(|| attr_f64(attrs, "longitude_of_central_meridian"))
                .unwrap_or(0.0),
        },
        "lambert_cylindrical_equal_area" => ProjectionMethod::CylindricalEqualArea {
            lat_ts_deg: attr_f64(attrs, "standard_parallel").unwrap_or(0.0),
            lon0_deg: attr_f64(attrs, "longitude_of_central_meridian").unwrap_or(0.0),
        },
        "equal_earth" => ProjectionMethod::EqualEarth {
            lon0_deg: attr_f64(attrs, "longitude_of_central_meridian").unwrap_or(0.0),
        },
        "mollweide" => ProjectionMethod::Mollweide {
            lon0_deg: attr_f64(attrs, "longitude_of_central_meridian")
                .or_else(|| attr_f64(attrs, "longitude_of_projection_origin"))
                .unwrap_or(0.0),
        },
        "mercator" => {
            let lon0_deg = attr_f64(attrs, "longitude_of_projection_origin")
                .or_else(|| attr_f64(attrs, "longitude_of_central_meridian"))
                .unwrap_or(0.0);
            if !lon0_deg.is_finite() {
                return Err(ZarrError::UnsupportedCrs {
                    crs: name.to_string(),
                    detail: format!("invalid mercator longitude_of_projection_origin {lon0_deg}"),
                });
            }
            let std_parallel = attr_f64_list(attrs, "standard_parallel").first().copied();
            let k0_attr = attr_f64(attrs, "scale_factor_at_projection_origin");
            let use_2sp =
                matches!(std_parallel, Some(lat_ts) if lat_ts.abs() > 1e-9 || k0_attr.is_none());
            if use_2sp {
                let lat_ts_deg = std_parallel.unwrap_or(0.0);
                if !lat_ts_deg.is_finite() || lat_ts_deg.abs() >= 90.0 {
                    return Err(ZarrError::UnsupportedCrs {
                        crs: name.to_string(),
                        detail: format!("invalid mercator standard_parallel {lat_ts_deg}"),
                    });
                }
                ProjectionMethod::Mercator2sp {
                    lat_ts_deg,
                    lon0_deg,
                }
            } else {
                let k0 = k0_attr.unwrap_or(1.0);
                if !k0.is_finite() || k0 <= 0.0 {
                    return Err(ZarrError::UnsupportedCrs {
                        crs: name.to_string(),
                        detail: format!("invalid mercator scale_factor_at_projection_origin {k0}"),
                    });
                }
                ProjectionMethod::Mercator1sp { lon0_deg, k0 }
            }
        }
        "geostationary" => {
            let height_m = require_attr_f64(attrs, "perspective_point_height", name)?;
            if !height_m.is_finite() || height_m <= 0.0 {
                return Err(ZarrError::UnsupportedCrs {
                    crs: name.to_string(),
                    detail: "geostationary perspective_point_height must be positive".into(),
                });
            }
            let lon0_deg = attr_f64(attrs, "longitude_of_projection_origin").unwrap_or(0.0);
            let sweep = parse_cf_geostationary_sweep(attrs, name)?.unwrap_or(SweepAxis::Y);

            let gm_units = attrs.get("units").and_then(Value::as_str);
            metres_per_unit = resolve_geostationary_linear_unit(
                name, height_m, x_units, y_units, gm_units,
            )?
            .unwrap_or(1.0);

            ProjectionMethod::Geostationary {
                height_m,
                lon0_deg,
                sweep,
            }
        }
        "oblique_mercator" => {
            let lat0_deg = require_attr_f64(attrs, "latitude_of_projection_origin", name)?;
            let lonc_deg = attr_f64(attrs, "longitude_of_projection_origin")
                .or_else(|| attr_f64(attrs, "longitude_of_projection_center"))
                .or_else(|| attr_f64(attrs, "longitude_of_central_meridian"))
                .ok_or_else(|| ZarrError::UnsupportedCrs {
                    crs: name.to_string(),
                    detail: "CF grid_mapping \"oblique_mercator\" is missing longitude_of_projection_origin".into(),
                })?;
            let alpha_deg = require_attr_f64(attrs, "azimuth_of_central_line", name)?;
            ProjectionMethod::HotineObliqueMercator {
                lat0_deg,
                lonc_deg,
                alpha_deg,
                gamma_deg: attr_f64(attrs, "rectified_grid_angle").unwrap_or(alpha_deg),
                k0: attr_f64(attrs, "scale_factor_at_projection_origin").unwrap_or(1.0),
                no_uoff: attrs.get("no_uoff").and_then(Value::as_bool).unwrap_or(false),
            }
        }
        "rotated_latitude_longitude" => ProjectionMethod::RotatedPole {
            pole_lat_deg: require_attr_f64(attrs, "grid_north_pole_latitude", name)?,
            pole_lon_deg: require_attr_f64(attrs, "grid_north_pole_longitude", name)?,
            north_pole_grid_lon_deg: attr_f64(attrs, "north_pole_grid_longitude").unwrap_or(0.0),
        },
        "krovak" => ProjectionMethod::Krovak {
            lat0_deg: attr_f64(attrs, "latitude_of_projection_origin")
                .or_else(|| attr_f64(attrs, "latitude_of_center"))
                .unwrap_or(49.5),
            lon0_deg: attr_f64(attrs, "longitude_of_projection_origin")
                .or_else(|| attr_f64(attrs, "longitude_of_center"))
                .unwrap_or(24.0 + 50.0 / 60.0),
            azimuth_deg: attr_f64(attrs, "azimuth_of_central_line")
                .or_else(|| attr_f64(attrs, "azimuth"))
                .unwrap_or(30.288_139_752_777_78),
            pseudo_std_parallel_deg: attr_f64(attrs, "pseudo_standard_parallel_1").unwrap_or(78.5),
            k0: attr_f64(attrs, "scale_factor_at_projection_origin")
                .or_else(|| attr_f64(attrs, "scale_factor"))
                .unwrap_or(0.9999),
            east_north: attrs
                .get("east_north")
                .and_then(Value::as_bool)
                .unwrap_or(true),
        },
        other => {
            return Err(ZarrError::UnsupportedCrs {
                crs: other.to_string(),
                detail: format!("CF grid_mapping_name {other:?} is not modelled by cogzilla-proj"),
            });
        }
    };

    let model = ProjectionSpec {
        method,
        ellipsoid: ellip,
        metres_per_unit,
        false_easting,
        false_northing,
    }
    .build(helmert);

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
            } else if !prev_crs.model.compatible_for_metadata(&crs.model) {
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

fn resolve_geostationary_linear_unit(
    crs_label: &str,
    height_m: f64,
    x_units: Option<&str>,
    y_units: Option<&str>,
    gm_units: Option<&str>,
) -> Result<Option<f64>, ZarrError> {
    let parse = |u: Option<&str>| -> Result<Option<f64>, ZarrError> {
        let Some(raw) = u.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(None);
        };
        match raw.to_ascii_lowercase().as_str() {
            "rad" | "radian" | "radians" => Ok(Some(height_m)),
            _ => parse_linear_unit_metres(raw).map(Some).ok_or_else(|| {
                ZarrError::UnsupportedCrs {
                    crs: crs_label.to_string(),
                    detail: format!("unsupported geostationary coordinate units {raw:?}"),
                }
            }),
        }
    };
    let ux = parse(x_units)?;
    let uy = parse(y_units)?;
    if let (Some(a), Some(b)) = (ux, uy)
        && (a - b).abs() / a.max(b) > 1e-6
    {
        return Err(ZarrError::UnsupportedCrs {
            crs: crs_label.to_string(),
            detail: "geostationary x and y coordinate arrays have mismatched units".into(),
        });
    }
    if let Some(u) = ux.or(uy) {
        return Ok(Some(u));
    }
    parse(gm_units)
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
        Value::String(s) => parse_linear_unit_metres(s),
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
                let deg_per_unit = projjson_unit_to_degrees(pobj.get("unit"));
                let m_per_unit = projjson_unit_to_metres(pobj.get("unit")).unwrap_or(crs_unit_m);
                out.apply_named_parameter(&norm, raw, deg_per_unit, m_per_unit);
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
            let lower = name.trim().to_ascii_lowercase();
            let has_non_sep = lower
                .chars()
                .any(|c| !c.is_whitespace() && !matches!(c, '_' | '-' | '/'));
            has_non_sep && !lower.contains("sphere") && !lower.contains("spherical")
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
mod tests;
