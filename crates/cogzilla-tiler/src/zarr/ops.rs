//! High-level Zarr request orchestration helpers shared by HTTP adapters and library callers:
//! render-spec validation, CRS/bbox resolution, tile/contours/point/profile orchestration,
//! and telemetry formatting.

use std::sync::Arc;

use cogzilla_kernel::{ColorFormula, CustomColormap};
use cogzilla_proj::CrsModel;
use cogzilla_raster::ComplexMode;
use cogzilla_zarr::{
    ArrayMeta, SelectedVariable, ZarrError, ZarrGeo, ZarrHierarchy, ZarrStore, select_variable,
};
use cogzilla_zonal::PolygonMask;
use serde_json::{Value, json};

use crate::algorithms::DemParams;
use crate::zarr::cache::{ZarrCacheStats, ZarrCaches};
use crate::zarr::render::{
    ZarrAlg, ZarrBandSelection, ZarrRenderSpec, ZarrSelectionParams, resolve_zarr_selection,
};

/// Parameters required to validate and compile a [`ZarrRenderSpec`].
#[derive(Debug)]
pub struct ZarrRenderSpecParams<'a> {
    pub buffer: f32,
    pub algorithm: Option<&'a str>,
    pub algorithm_error: Option<&'a str>,
    pub algorithm_params_unread: Option<&'a str>,
    pub complex_mode: Option<ComplexMode>,
    pub complex_mode_error: Option<&'a str>,
    pub tiff_error: Option<&'a str>,
    pub expression: Option<&'a str>,
    pub custom_colormap_json: Option<&'a str>,
    pub color_formula: Option<&'a str>,
    pub has_rescale: bool,
    pub is_percentile_rescale: bool,
    pub colormap_type_linear: bool,
    pub dem: DemParams,
    pub threshold: f32,
    pub speckle_window: u8,
    pub speckle_looks: f32,
    pub speckle_to_db: bool,
}

/// Validate query render parameters and compile a [`ZarrRenderSpec`].
pub fn build_zarr_render_spec(p: ZarrRenderSpecParams<'_>) -> Result<ZarrRenderSpec, ZarrError> {
    if !p.buffer.is_finite() || p.buffer < 0.0 || p.buffer > 256.0 {
        return Err(ZarrError::InvalidSelection {
            detail: format!("buffer {} out of range [0, 256]", p.buffer),
        });
    }
    if let Some(bad) = p.algorithm_params_unread {
        return Err(ZarrError::InvalidSelection {
            detail: format!("algorithm_params is not valid JSON: {bad}"),
        });
    }
    if let Some(msg) = p.algorithm_error {
        return Err(ZarrError::InvalidSelection {
            detail: msg.to_string(),
        });
    }
    if let Some(msg) = p.complex_mode_error {
        return Err(ZarrError::InvalidSelection {
            detail: msg.to_string(),
        });
    }
    if p.complex_mode == Some(ComplexMode::Coherence) {
        return Err(ZarrError::InvalidSelection {
            detail:
                "complex_mode=coherence requires 2 bands (use a 2-band complex COG with 'bidx')"
                    .into(),
        });
    }
    if let Some(msg) = p.tiff_error {
        return Err(ZarrError::InvalidSelection {
            detail: msg.to_string(),
        });
    }
    let expr = match p.expression {
        Some(s) => Some(ZarrRenderSpec::compile_single_band_expr(s)?),
        None => None,
    };
    let alg = match p.algorithm {
        Some(name) => {
            let parsed = ZarrAlg::from_name(
                name,
                &p.dem,
                p.threshold,
                p.speckle_window,
                p.speckle_looks,
                p.speckle_to_db,
            )?;
            if matches!(parsed, ZarrAlg::DemStencil { .. } | ZarrAlg::TerrainRgb(_))
                && p.is_percentile_rescale
            {
                return Err(ZarrError::InvalidSelection {
                    detail: format!(
                        "rescale=auto / percentile rescale is not supported with DEM algorithm '{name}'"
                    ),
                });
            }
            Some(parsed)
        }
        None => None,
    };
    if let Some(ref prog) = expr
        && prog.halo_pixels() > 0
        && matches!(alg, Some(ZarrAlg::Speckle(_)))
    {
        return Err(ZarrError::InvalidSelection {
            detail: format!(
                "spatial operator '{}' cannot be combined with speckle filtering on Zarr",
                prog.first_spatial_op_name().unwrap_or("focal")
            ),
        });
    }
    let custom_cmap = match p.custom_colormap_json {
        Some(j) => Some(
            CustomColormap::from_json_str_with_type(j, p.has_rescale, p.colormap_type_linear)
                .map_err(|e| ZarrError::InvalidSelection {
                    detail: format!("invalid colormap JSON: {e}"),
                })?,
        ),
        None => None,
    };
    let color_formula = match p.color_formula {
        Some(s) => Some(
            ColorFormula::parse(s).map_err(|e| ZarrError::InvalidSelection {
                detail: format!("invalid color_formula '{s}': {e}"),
            })?,
        ),
        None => None,
    };
    Ok(ZarrRenderSpec {
        expr,
        alg,
        custom_cmap,
        color_formula,
    })
}

/// Validate that a compiled [`ZarrRenderSpec`] is legal for single-point queries.
pub fn validate_point_query_spec(spec: &ZarrRenderSpec) -> Result<(), ZarrError> {
    if let Some(ZarrAlg::Vector(name)) = spec.alg {
        return Err(ZarrError::InvalidSelection {
            detail: format!(
                "algorithm '{name}' is only supported on vector outputs (.mvt, .pbf, .geojson, or /contours)"
            ),
        });
    }
    if let Some(ref prog) = spec.expr
        && prog.halo_pixels() > 0
    {
        return Err(ZarrError::InvalidSelection {
            detail: format!(
                "spatial operator '{}' requires a 2D neighborhood and cannot be evaluated on point queries",
                prog.first_spatial_op_name().unwrap_or("focal")
            ),
        });
    }
    Ok(())
}

/// Compile one or more semicolon-separated pointwise expressions for Zarr point/statistics queries.
///
/// Rejects syntax errors, empty expressions, >16 outputs, spatial operators (`halo_pixels() > 0`),
/// and references to bands beyond `available_bands`.
pub fn compile_zarr_pointwise_expressions(
    raw_expr: &str,
    available_bands: usize,
) -> Result<Vec<(String, cogzilla_kernel::ExprProgram)>, ZarrError> {
    let parts: Vec<&str> = crate::algorithm_math::expression_parts(raw_expr).collect();
    if parts.is_empty() {
        return Err(ZarrError::InvalidSelection {
            detail: "empty expression".into(),
        });
    }
    if parts.len() > 16 {
        return Err(ZarrError::InvalidSelection {
            detail: "expression exceeds max 16 semicolon-separated outputs".into(),
        });
    }
    let mut out = Vec::with_capacity(parts.len());
    for part in parts {
        let prog = crate::algorithm_math::compile_expr_or_preset(
            part,
            cogzilla_kernel::ExprProgram::MAX_OPS,
            &[],
        )
        .map_err(|e| ZarrError::InvalidSelection {
            detail: e.to_string(),
        })?;
        if prog.halo_pixels() > 0 {
            return Err(ZarrError::InvalidSelection {
                detail: format!(
                    "spatial operator '{}' requires a 2D neighborhood and cannot be evaluated on point/statistics queries",
                    prog.first_spatial_op_name().unwrap_or("focal")
                ),
            });
        }
        for &b in &prog.used_bands {
            if b == 0 || usize::from(b) > available_bands {
                let noun = if available_bands == 1 { "band" } else { "bands" };
                return Err(ZarrError::InvalidSelection {
                    detail: format!(
                        "expression references b{b} but query only has {available_bands} {noun}"
                    ),
                });
            }
        }
        out.push((part.to_string(), prog));
    }
    Ok(out)
}

/// Return the highest 1-based band index referenced by `raw_expr` (or `1` if none/invalid).
pub fn zarr_expression_max_band(raw_expr: &str) -> u16 {
    let mut max_b = 1u16;
    for part in crate::algorithm_math::expression_parts(raw_expr) {
        if let Ok(prog) = crate::algorithm_math::compile_expr_or_preset(
            part,
            cogzilla_kernel::ExprProgram::MAX_OPS,
            &[],
        ) {
            for &b in &prog.used_bands {
                max_b = max_b.max(b);
            }
        }
    }
    max_b
}

/// Evaluate a pointwise [`cogzilla_kernel::ExprProgram`] over one or more `f32` band planes.
pub fn eval_zarr_expr_plane(
    prog: &cogzilla_kernel::ExprProgram,
    band_planes: &[Vec<f32>],
    len: usize,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    let mut slot_vals = vec![0.0f32; prog.used_bands.len()];
    for i in 0..len {
        if prog.used_bands.is_empty() {
            let any_fin = band_planes
                .iter()
                .any(|p| p.get(i).is_some_and(|v| v.is_finite()));
            if !any_fin {
                out.push(f32::NAN);
            } else {
                let r = prog.eval(&[]);
                out.push(if r.is_finite() { r } else { f32::NAN });
            }
            continue;
        }
        let mut any_fin = false;
        for (slot, &b) in prog.used_bands.iter().enumerate() {
            let v = band_planes[usize::from(b - 1)][i];
            if v.is_finite() {
                any_fin = true;
                slot_vals[slot] = v;
            } else {
                slot_vals[slot] = f32::NAN;
            }
        }
        if !any_fin {
            out.push(f32::NAN);
        } else {
            let r = prog.eval(&slot_vals);
            out.push(if r.is_finite() { r } else { f32::NAN });
        }
    }
    out
}

/// Parse a `"{lon},{lat}"` path segment into finite `(x, y)` coordinates.
pub fn parse_lon_lat_pair(coords: &str, route_hint: &str) -> Result<(f64, f64), ZarrError> {
    let Some((xs, ys)) = coords.split_once(',') else {
        return Err(ZarrError::InvalidSelection {
            detail: format!("expected {route_hint}, got {coords:?}"),
        });
    };
    let (Ok(px), Ok(py)) = (xs.trim().parse::<f64>(), ys.trim().parse::<f64>()) else {
        return Err(ZarrError::InvalidSelection {
            detail: format!("invalid coordinates {coords:?}"),
        });
    };
    if !px.is_finite() || !py.is_finite() {
        return Err(ZarrError::InvalidSelection {
            detail: format!("coordinates must be finite, got {coords:?}"),
        });
    }
    Ok((px, py))
}

/// Reproject a bounding box from `src_crs` to WGS84 `[min_lon, min_lat, max_lon, max_lat]`.
pub fn zarr_bbox_to_wgs84(bbox: [f64; 4], crs: &CrsModel) -> Result<[f64; 4], ZarrError> {
    if crs.is_wgs84_degrees() {
        return Ok(bbox);
    }
    let [x0, y0, x1, y1] = bbox;
    let (mx, my) = (0.5 * (x0 + x1), 0.5 * (y0 + y1));
    let pts = [
        (x0, y0),
        (x1, y0),
        (x0, y1),
        (x1, y1),
        (mx, y0),
        (mx, y1),
        (x0, my),
        (x1, my),
    ];
    let (center_lon, center_lat) = crs.to_lonlat_deg(mx, my);
    let mut ref_lon = (center_lon.is_finite() && center_lat.is_finite()).then_some(center_lon);
    let (mut min_lon, mut min_lat) = (f64::INFINITY, f64::INFINITY);
    let (mut max_lon, mut max_lat) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    for (x, y) in pts {
        let (lo, la) = crs.to_lonlat_deg(x, y);
        if lo.is_finite() && la.is_finite() {
            let r = *ref_lon.get_or_insert(lo);
            let mut delta = lo - r;
            if delta > 180.0 {
                delta -= 360.0;
            } else if delta < -180.0 {
                delta += 360.0;
            }
            let unwrapped = r + delta;
            min_lon = min_lon.min(unwrapped);
            max_lon = max_lon.max(unwrapped);
            min_lat = min_lat.min(la);
            max_lat = max_lat.max(la);
        }
    }
    if min_lon < -180.0 {
        min_lon += 360.0;
        max_lon += 360.0;
    }
    let is_line_pole = crs.is_geographic()
        || crs.is_web_mercator()
        || matches!(
            crs,
            CrsModel::WorldMercator
                | CrsModel::CylindricalEqualArea(_)
                | CrsModel::EqualEarth(_)
        );
    if !is_line_pole {
        let (bx0, bx1) = (x0.min(x1), x0.max(x1));
        let (by0, by1) = (y0.min(y1), y0.max(y1));
        for pole_lat in [90.0_f64, -90.0_f64] {
            let (px, py) = crs.from_lonlat_deg(0.0, pole_lat);
            if px.is_finite()
                && py.is_finite()
                && px >= bx0
                && px <= bx1
                && py >= by0
                && py <= by1
            {
                min_lon = -180.0;
                max_lon = 180.0;
                if pole_lat > 0.0 {
                    max_lat = 90.0;
                } else {
                    min_lat = -90.0;
                }
            }
        }
    }
    if !min_lon.is_finite() || min_lon >= max_lon || min_lat >= max_lat {
        return Err(ZarrError::InvalidSelection {
            detail: "bbox coordinates could not be transformed to WGS84".into(),
        });
    }
    Ok([min_lon, min_lat, max_lon, max_lat])
}

/// Reproject a WGS84 bounding box into `dst`.
pub fn reproject_zarr_wgs84_bounds(wgs84: [f64; 4], dst: &CrsModel) -> Result<[f64; 4], ZarrError> {
    if dst.is_wgs84_degrees() {
        return Ok(wgs84);
    }
    let [w, mut s, e, mut n] = wgs84;
    if matches!(dst, CrsModel::TransverseMercator(_)) {
        const MAX_TM_LAT: f64 = 89.35;
        s = s.clamp(-MAX_TM_LAT, MAX_TM_LAT);
        n = n.clamp(-MAX_TM_LAT, MAX_TM_LAT);
        if s >= n {
            return Err(ZarrError::InvalidSelection {
                detail: "bounds could not be projected to target CRS".into(),
            });
        }
    }
    let antimeridian = e < w;
    let crosses_180 = antimeridian || e > 180.0;
    let lon_span = if antimeridian { (e + 360.0) - w } else { e - w };
    let wrap_lon = |lo: f64| if lo > 180.0 { lo - 360.0 } else { lo };
    let (mut min_x, mut min_y) = (f64::INFINITY, f64::INFINITY);
    let (mut max_x, mut max_y) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    let mut accum = |lo: f64, la: f64| {
        let (x, y) = dst.from_lonlat_deg(lo, la);
        if x.is_finite() && y.is_finite() {
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
    };
    const SAMPLES: usize = 16;
    for i in 0..=SAMPLES {
        let t = i as f64 / SAMPLES as f64;
        let lon = wrap_lon(w + lon_span * t);
        let lat = s + (n - s) * t;
        accum(lon, s);
        accum(lon, n);
        accum(wrap_lon(w), lat);
        accum(wrap_lon(e), lat);
        if crosses_180 {
            accum(180.0, lat);
            accum(-180.0, lat);
        }
    }
    const INTERIOR: usize = 8;
    for iy in 1..INTERIOR {
        let lat = s + (n - s) * (iy as f64 / INTERIOR as f64);
        for ix in 1..INTERIOR {
            let lon = wrap_lon(w + lon_span * (ix as f64 / INTERIOR as f64));
            accum(lon, lat);
        }
    }
    if !min_x.is_finite() || min_x >= max_x || min_y >= max_y {
        return Err(ZarrError::InvalidSelection {
            detail: "bounds could not be projected to target CRS".into(),
        });
    }
    Ok([min_x, min_y, max_x, max_y])
}

/// Reproject a bounding box from `src_crs` to `dst_crs` via WGS84.
pub fn reproject_bbox_between_crs(
    bbox: [f64; 4],
    src_crs: &CrsModel,
    dst_crs: &CrsModel,
) -> Result<[f64; 4], ZarrError> {
    let wgs_bbox = zarr_bbox_to_wgs84(bbox, src_crs)?;
    reproject_zarr_wgs84_bounds(wgs_bbox, dst_crs)
}

/// Parse `/zarr/bbox/{minx,miny,maxx,maxy}` and resolve `(dst_crs, dst_epsg, dst_bounds)`.
pub fn resolve_zarr_bbox_request(
    bbox_str: &str,
    coord_crs_epsg: Option<u16>,
    dst_crs_epsg: Option<u16>,
) -> Result<(CrsModel, u16, [f64; 4]), ZarrError> {
    let parts: Vec<f64> = bbox_str
        .split(',')
        .filter_map(|s| s.trim().parse::<f64>().ok())
        .collect();
    if parts.len() != 4 || parts.iter().any(|v| !v.is_finite()) {
        return Err(ZarrError::InvalidSelection {
            detail: format!("invalid bbox {bbox_str:?} (expected minx,miny,maxx,maxy)"),
        });
    }
    let (minx, miny, mut maxx, maxy) = (parts[0], parts[1], parts[2], parts[3]);
    let coord_epsg = coord_crs_epsg.unwrap_or(4326);
    let coord_crs = CrsModel::from_epsg(coord_epsg).map_err(|e| ZarrError::UnsupportedCrs {
        crs: format!("EPSG:{coord_epsg}"),
        detail: e.to_string(),
    })?;
    if coord_crs.is_geographic() && minx > maxx {
        maxx += 360.0;
    }
    if minx >= maxx || miny >= maxy {
        return Err(ZarrError::InvalidSelection {
            detail: format!("invalid bbox ordering ({minx},{miny},{maxx},{maxy})"),
        });
    }
    let dst_epsg = dst_crs_epsg.unwrap_or(coord_epsg);
    let dst_crs = if dst_epsg == coord_epsg {
        coord_crs.clone()
    } else {
        CrsModel::from_epsg(dst_epsg).map_err(|e| ZarrError::UnsupportedCrs {
            crs: format!("EPSG:{dst_epsg}"),
            detail: e.to_string(),
        })?
    };
    let dst_bounds = if dst_epsg == coord_epsg {
        [minx, miny, maxx, maxy]
    } else {
        reproject_bbox_between_crs([minx, miny, maxx, maxy], &coord_crs, &dst_crs)?
    };
    Ok((dst_crs, dst_epsg, dst_bounds))
}

/// Resolve `(dst_crs, dst_epsg, dst_bounds)` for `/zarr/contours`.
pub fn resolve_zarr_contours_bounds(
    geo: &ZarrGeo,
    bbox_param: Option<[f64; 4]>,
    bbox_crs: Option<&(CrsModel, u16)>,
    coord_crs_epsg: Option<u16>,
    dst_crs_epsg: Option<u16>,
) -> Result<(CrsModel, u16, [f64; 4]), ZarrError> {
    let dst_epsg = dst_crs_epsg.unwrap_or(4326);
    let dst_crs = CrsModel::from_epsg(dst_epsg).map_err(|e| ZarrError::UnsupportedCrs {
        crs: format!("EPSG:{dst_epsg}"),
        detail: e.to_string(),
    })?;
    let dst_bounds = if let Some(mut raw_bbox) = bbox_param {
        let (in_crs, in_epsg) = match bbox_crs {
            Some((c, e)) => (c.clone(), *e),
            None => match coord_crs_epsg {
                Some(code) => (
                    CrsModel::from_epsg(code).map_err(|e| ZarrError::UnsupportedCrs {
                        crs: format!("EPSG:{code}"),
                        detail: e.to_string(),
                    })?,
                    code,
                ),
                None => (CrsModel::Geographic, 4326),
            },
        };
        if !raw_bbox.iter().all(|v| v.is_finite()) || raw_bbox[1] >= raw_bbox[3] {
            return Err(ZarrError::InvalidSelection {
                detail: "invalid bbox".into(),
            });
        }
        if in_crs.is_geographic() && raw_bbox[0] > raw_bbox[2] {
            raw_bbox[2] += 360.0;
        }
        if raw_bbox[0] >= raw_bbox[2] {
            return Err(ZarrError::InvalidSelection {
                detail: "invalid bbox".into(),
            });
        }
        if in_epsg == dst_epsg {
            raw_bbox
        } else {
            reproject_bbox_between_crs(raw_bbox, &in_crs, &dst_crs)?
        }
    } else if dst_epsg == geo.crs.epsg.unwrap_or(4326)
        && ((dst_crs.is_wgs84_degrees() && geo.crs.model.is_wgs84_degrees())
            || (dst_crs.is_web_mercator() && geo.crs.model.is_web_mercator()))
    {
        geo.bounds
    } else {
        reproject_bbox_between_crs(geo.bounds, &geo.crs.model, &dst_crs)?
    };
    Ok((dst_crs, dst_epsg, dst_bounds))
}

/// Resolve `(dst_crs, dst_epsg, dst_bounds)` for `POST /zarr/feature`.
pub fn resolve_zarr_feature_bounds(
    mask: &PolygonMask,
    wgs_bbox: [f64; 4],
    coord_crs_epsg: Option<u16>,
    dst_crs_epsg: Option<u16>,
) -> Result<(CrsModel, u16, [f64; 4]), ZarrError> {
    let dst_epsg = dst_crs_epsg.or(coord_crs_epsg).unwrap_or(4326);
    let dst_crs = CrsModel::from_epsg(dst_epsg).map_err(|e| ZarrError::UnsupportedCrs {
        crs: format!("EPSG:{dst_epsg}"),
        detail: e.to_string(),
    })?;
    let dst_bounds = if coord_crs_epsg == Some(dst_epsg) {
        mask.raw_bbox
    } else if dst_crs.is_wgs84_degrees() {
        wgs_bbox
    } else if let Some(b) = mask.bbox_in_crs(&dst_crs) {
        b
    } else {
        reproject_zarr_wgs84_bounds(wgs_bbox, &dst_crs)?
    };
    Ok((dst_crs, dst_epsg, dst_bounds))
}

/// Evaluate an optional single-band expression on a scalar `f32` plane, returning `Vec<f64>`.
pub fn eval_scalar_plane_expr_f64(plane: Vec<f32>, spec: &ZarrRenderSpec) -> Vec<f64> {
    if let Some(prog) = spec.expr.as_ref() {
        plane
            .into_iter()
            .map(|v| {
                if v.is_finite() {
                    prog.eval(&[v]) as f64
                } else {
                    f64::NAN
                }
            })
            .collect()
    } else {
        plane.into_iter().map(f64::from).collect()
    }
}

/// Resolved multiscale Zarr variable target for `POST /zarr/profile`.
#[derive(Debug)]
pub struct ResolvedProfileTarget<'a> {
    pub store_prefix: String,
    pub meta: &'a ArrayMeta,
    pub x_axis: usize,
    pub y_axis: usize,
    pub geo: Arc<ZarrGeo>,
    pub band_idx: Option<u64>,
}

/// Select the coarsest multiscale Zarr pyramid level that still meets `ds_m` spacing, falling
/// back to the base variable if no pyramid or coarser level applies.
#[allow(clippy::too_many_arguments)]
pub async fn resolve_zarr_profile_target<'a, Z: ZarrStore>(
    caches: &ZarrCaches,
    url: Option<&str>,
    validator: &str,
    store: &Z,
    hierarchy: &'a ZarrHierarchy,
    explicit_group: Option<&str>,
    sel_var: &SelectedVariable<'a>,
    base_geo: Arc<ZarrGeo>,
    base_band: Option<u64>,
    sel: &[String],
    bidx: Option<u64>,
    decode_times: bool,
    temporal_op: Option<&str>,
    trend_unit: Option<&str>,
    threshold_explicit: Option<f64>,
    ds_m: Option<f64>,
) -> ResolvedProfileTarget<'a> {
    let mut out = ResolvedProfileTarget {
        store_prefix: sel_var.store_prefix.clone(),
        meta: sel_var.meta,
        x_axis: sel_var.dims.x_axis,
        y_axis: sel_var.dims.y_axis,
        geo: base_geo,
        band_idx: base_band,
    };

    if let Some(d) = ds_m
        && d > 0.0
        && let Some(lvl) =
            crate::profile::select_zarr_profile_level(&crate::profile::ZarrProfileLevelRequest {
                hierarchy,
                group_path: explicit_group,
                variable: Some(&sel_var.name),
                base_array_prefix: &sel_var.store_prefix,
                base_geo: &out.geo,
                ds_m: d,
            })
        && let Ok(lvl_var) =
            select_variable(hierarchy, Some(&lvl.group_path), Some(&lvl.variable))
        && let Ok(lvl_group) = hierarchy.group(Some(&lvl.group_path))
        && let Ok(lvl_geo) = caches
            .resolve_geo_cached(&crate::zarr::cache::ZarrGeoResolveParams {
                url,
                validator,
                store,
                group: &lvl_group,
                group_path: Some(&lvl.group_path),
                variable: &lvl_var.name,
                meta: lvl_var.meta,
            })
            .await
    {
        out.store_prefix = lvl_var.store_prefix.clone();
        out.meta = lvl_var.meta;
        out.x_axis = lvl_var.dims.x_axis;
        out.y_axis = lvl_var.dims.y_axis;
        out.geo = lvl_geo;
        if let Ok(sel_res @ ZarrBandSelection::Single(_)) =
            resolve_zarr_selection(&ZarrSelectionParams {
                store,
                hierarchy,
                group: &lvl_group,
                sel_var: &lvl_var,
                sel_params: sel,
                bidx_0based: bidx,
                decode_times,
                temporal_op,
                trend_unit,
                threshold_explicit,
            })
            .await
        {
            out.band_idx = sel_res.single_band_idx();
        }
    }
    out
}

/// Attach computed statistics JSON to a single GeoJSON `Feature` or wrap a bare Geometry.
pub fn wrap_feature_statistics(mut geojson: Value, stats: Value) -> Value {
    if geojson.get("type").and_then(Value::as_str) == Some("Feature") {
        if !geojson.get("properties").is_some_and(Value::is_object) {
            geojson["properties"] = json!({});
        }
        geojson["properties"]["statistics"] = stats;
        geojson
    } else {
        json!({
            "type": "Feature",
            "geometry": geojson,
            "properties": { "statistics": stats },
        })
    }
}

/// Format [`ZarrCacheStats`] as JSON for `GET /stats`.
pub fn format_zarr_stats_json(st: &ZarrCacheStats) -> Value {
    json!({
        "stores_opened": st.stores_opened,
        "chunks_fetched": st.chunks_fetched,
        "chunk_holes": st.chunk_holes,
        "bytes_decoded": st.bytes_decoded,
        "cap_refusals": st.cap_refusals,
        "hierarchy_cache_entries": st.hierarchy_cache_entries,
        "remote_chunk_cache_bytes": st.remote_chunk_cache_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn default_render_spec_params<'a>() -> ZarrRenderSpecParams<'a> {
        ZarrRenderSpecParams {
            buffer: 0.0,
            algorithm: None,
            algorithm_error: None,
            algorithm_params_unread: None,
            complex_mode: None,
            complex_mode_error: None,
            tiff_error: None,
            expression: None,
            custom_colormap_json: None,
            color_formula: None,
            has_rescale: false,
            is_percentile_rescale: false,
            colormap_type_linear: false,
            dem: DemParams::default(),
            threshold: 0.5,
            speckle_window: 5,
            speckle_looks: 1.0,
            speckle_to_db: false,
        }
    }

    #[test]
    fn build_zarr_render_spec_validates_buffers_and_error_fields() {
        let ok = build_zarr_render_spec(default_render_spec_params()).expect("default valid");
        assert!(ok.expr.is_none());
        assert!(ok.alg.is_none());
        assert!(ok.custom_cmap.is_none());
        assert!(ok.color_formula.is_none());

        // Boundary buffer values are accepted.
        let mut p = default_render_spec_params();
        p.buffer = 256.0;
        assert!(build_zarr_render_spec(p).is_ok());

        for bad_buf in [-0.1_f32, 256.1, f32::NAN, f32::INFINITY] {
            let mut p = default_render_spec_params();
            p.buffer = bad_buf;
            let err = build_zarr_render_spec(p).unwrap_err().to_string();
            assert!(err.contains("out of range"), "unexpected err: {err}");
        }

        let mut p = default_render_spec_params();
        p.algorithm_params_unread = Some("{bad");
        assert!(build_zarr_render_spec(p).unwrap_err().to_string().contains("not valid JSON"));

        let mut p = default_render_spec_params();
        p.algorithm_error = Some("bad alg param");
        assert!(build_zarr_render_spec(p).unwrap_err().to_string().contains("bad alg param"));

        let mut p = default_render_spec_params();
        p.complex_mode_error = Some("unknown complex mode");
        assert!(build_zarr_render_spec(p).unwrap_err().to_string().contains("unknown complex mode"));

        let mut p = default_render_spec_params();
        p.complex_mode = Some(ComplexMode::Coherence);
        assert!(build_zarr_render_spec(p).unwrap_err().to_string().contains("requires 2 bands"));

        let mut p = default_render_spec_params();
        p.complex_mode = Some(ComplexMode::Amplitude);
        assert!(build_zarr_render_spec(p).is_ok());

        let mut p = default_render_spec_params();
        p.tiff_error = Some("bad tiff option");
        assert!(build_zarr_render_spec(p).unwrap_err().to_string().contains("bad tiff option"));
    }

    #[test]
    fn build_zarr_render_spec_handles_algorithms_expressions_cmap_and_formula() {
        // DEM + percentile rescale rejected.
        for dem_alg in ["hillshade", "terrarium"] {
            let mut p = default_render_spec_params();
            p.algorithm = Some(dem_alg);
            p.is_percentile_rescale = true;
            let err = build_zarr_render_spec(p).unwrap_err().to_string();
            assert!(err.contains("percentile rescale"), "unexpected err: {err}");
        }

        // DEM without percentile rescale succeeds.
        let mut p = default_render_spec_params();
        p.algorithm = Some("hillshade");
        let spec = build_zarr_render_spec(p).expect("hillshade ok");
        assert!(spec.alg.is_some());

        // Spatial expression + speckle filter rejected.
        let mut p = default_render_spec_params();
        p.expression = Some("focal_mean(b1, 1)");
        p.algorithm = Some("lee");
        let err = build_zarr_render_spec(p).unwrap_err().to_string();
        assert!(err.contains("speckle filtering"), "unexpected err: {err}");

        // Valid custom colormap and color formula.
        let mut p = default_render_spec_params();
        p.expression = Some("b1 * 2.0 + 1.0");
        p.custom_colormap_json = Some(r#"{"0":[0,0,0,255],"255":[255,255,255,255]}"#);
        p.color_formula = Some("Gamma RGB 1.5");
        let spec = build_zarr_render_spec(p).expect("valid full spec");
        assert!(spec.expr.is_some());
        assert!(spec.custom_cmap.is_some());
        assert!(spec.color_formula.is_some());

        // Invalid custom colormap JSON rejected.
        let mut p = default_render_spec_params();
        p.custom_colormap_json = Some("not json");
        assert!(build_zarr_render_spec(p).unwrap_err().to_string().contains("invalid colormap JSON"));

        // Invalid color formula rejected.
        let mut p = default_render_spec_params();
        p.color_formula = Some("NotARealOp RGB 1.0");
        assert!(build_zarr_render_spec(p).unwrap_err().to_string().contains("invalid color_formula"));
    }

    #[test]
    fn validate_point_query_spec_rejects_vector_alg_and_spatial_expr() {
        let plain = build_zarr_render_spec(default_render_spec_params()).unwrap();
        assert!(validate_point_query_spec(&plain).is_ok());

        let vec_spec = ZarrRenderSpec {
            expr: None,
            alg: Some(ZarrAlg::Vector("isobands")),
            custom_cmap: None,
            color_formula: None,
        };
        let err = validate_point_query_spec(&vec_spec).unwrap_err().to_string();
        assert!(err.contains("vector outputs"), "unexpected err: {err}");

        let mut p = default_render_spec_params();
        p.expression = Some("focal_mean(b1, 1)");
        let spatial_spec = build_zarr_render_spec(p).unwrap();
        let err = validate_point_query_spec(&spatial_spec).unwrap_err().to_string();
        assert!(err.contains("2D neighborhood"), "unexpected err: {err}");
    }

    #[test]
    fn compile_zarr_pointwise_expressions_and_max_band() {
        assert!(compile_zarr_pointwise_expressions("   ;  ", 1)
            .unwrap_err()
            .to_string()
            .contains("empty expression"));

        let too_many = (0..17).map(|_| "b1").collect::<Vec<_>>().join(";");
        assert!(compile_zarr_pointwise_expressions(&too_many, 1)
            .unwrap_err()
            .to_string()
            .contains("max 16"));

        assert!(compile_zarr_pointwise_expressions("focal_mean(b1, 1)", 1)
            .unwrap_err()
            .to_string()
            .contains("2D neighborhood"));

        // Singular vs plural band error messages.
        let err1 = compile_zarr_pointwise_expressions("b2 + 1", 1)
            .unwrap_err()
            .to_string();
        assert!(err1.contains("only has 1 band") && !err1.contains("1 bands"));

        let err2 = compile_zarr_pointwise_expressions("b3", 2)
            .unwrap_err()
            .to_string();
        assert!(err2.contains("only has 2 bands"));

        let compiled = compile_zarr_pointwise_expressions("b1 + 1; b2 - b1", 2).unwrap();
        assert_eq!(compiled.len(), 2);
        assert_eq!(compiled[0].0, "b1 + 1");
        assert_eq!(compiled[1].0, "b2 - b1");

        assert_eq!(zarr_expression_max_band("b1 + b3; b2 * 2"), 3);
        assert_eq!(zarr_expression_max_band("42.0"), 1);
        assert_eq!(zarr_expression_max_band("???invalid"), 1);
    }

    #[test]
    fn eval_zarr_expr_plane_and_scalar_f64() {
        // Band expression: b1 + 2 * b2
        let progs = compile_zarr_pointwise_expressions("b1 + 2.0 * b2; 99.0; b1 / b2", 2).unwrap();
        let b1 = vec![1.0_f32, f32::NAN, 10.0, f32::NAN];
        let b2 = vec![3.0_f32, f32::NAN, 0.0, 5.0];

        let r0 = eval_zarr_expr_plane(&progs[0].1, &[b1.clone(), b2.clone()], 4);
        assert!((r0[0] - 7.0).abs() < 1e-5);
        assert!(r0[1].is_nan());
        assert!((r0[2] - 10.0).abs() < 1e-5);
        assert!(r0[3].is_nan());

        // Constant expression: finite wherever ANY input band is finite, NaN when all NaN.
        let r1 = eval_zarr_expr_plane(&progs[1].1, &[b1.clone(), b2.clone()], 4);
        assert!((r1[0] - 99.0).abs() < 1e-5);
        assert!(r1[1].is_nan());
        assert!((r1[2] - 99.0).abs() < 1e-5);
        assert!((r1[3] - 99.0).abs() < 1e-5);

        // Division by zero yields non-finite -> coerced to NaN.
        let r2 = eval_zarr_expr_plane(&progs[2].1, &[b1, b2], 4);
        assert!(r2[2].is_nan());

        // eval_scalar_plane_expr_f64 without expr vs with expr.
        let plain_spec = build_zarr_render_spec(default_render_spec_params()).unwrap();
        let out_plain = eval_scalar_plane_expr_f64(vec![1.5, f32::NAN, -2.0], &plain_spec);
        assert_eq!(out_plain[0], 1.5);
        assert!(out_plain[1].is_nan());
        assert_eq!(out_plain[2], -2.0);

        let mut p = default_render_spec_params();
        p.expression = Some("b1 * 3.0 + 1.0");
        let expr_spec = build_zarr_render_spec(p).unwrap();
        let out_expr = eval_scalar_plane_expr_f64(vec![2.0, f32::NAN, -1.0], &expr_spec);
        assert!((out_expr[0] - 7.0).abs() < 1e-5);
        assert!(out_expr[1].is_nan());
        assert!((out_expr[2] - (-2.0)).abs() < 1e-5);
    }

    #[test]
    fn parse_lon_lat_pair_handles_valid_and_invalid_inputs() {
        assert_eq!(parse_lon_lat_pair(" 12.5 , -34.25 ", "lon,lat").unwrap(), (12.5, -34.25));
        assert!(parse_lon_lat_pair("12.5", "lon,lat").unwrap_err().to_string().contains("lon,lat"));
        assert!(parse_lon_lat_pair("abc,10", "lon,lat").unwrap_err().to_string().contains("invalid coordinates"));
        assert!(parse_lon_lat_pair("NaN,10", "lon,lat").unwrap_err().to_string().contains("finite"));
        assert!(parse_lon_lat_pair("10,inf", "lon,lat").unwrap_err().to_string().contains("finite"));
    }

    #[test]
    fn bbox_reprojection_roundtrip_antimeridian_and_polar_cases() {
        let geo = CrsModel::Geographic;
        let wm = CrsModel::from_epsg(3857).expect("EPSG:3857");

        // Identity shortcut for WGS84.
        let b = [-10.0, 20.0, 30.0, 50.0];
        assert_eq!(zarr_bbox_to_wgs84(b, &geo).unwrap(), b);
        assert_eq!(reproject_zarr_wgs84_bounds(b, &geo).unwrap(), b);

        // WGS84 -> WebMercator -> WGS84 roundtrip.
        let wm_b = reproject_bbox_between_crs(b, &geo, &wm).unwrap();
        let back = zarr_bbox_to_wgs84(wm_b, &wm).unwrap();
        for i in 0..4 {
            assert!((back[i] - b[i]).abs() < 1e-4, "idx {i}: {} vs {}", back[i], b[i]);
        }

        // Antimeridian crossing in reproject_zarr_wgs84_bounds (e < w).
        let anti = reproject_zarr_wgs84_bounds([170.0, -10.0, -170.0, 10.0], &wm).unwrap();
        assert!(anti[0] < anti[2] && anti[1] < anti[3]);

        // TransverseMercator clamps latitudes beyond ±89.35 -> empty span errors.
        let tm = CrsModel::from_epsg(32633).expect("UTM 33N");
        assert!(reproject_zarr_wgs84_bounds([10.0, 89.5, 20.0, 89.9], &tm).is_err());

        // Polar stereographic containing the North Pole expands to full [-180, 180] and max_lat=90.
        let nps = CrsModel::from_epsg(3413).expect("NSIDC North Polar Stereographic");
        let pole_wgs = zarr_bbox_to_wgs84([-100_000.0, -100_000.0, 100_000.0, 100_000.0], &nps)
            .unwrap();
        assert_eq!(pole_wgs[0], -180.0);
        assert_eq!(pole_wgs[2], 180.0);
        assert_eq!(pole_wgs[3], 90.0);
    }

    #[test]
    fn resolve_zarr_bbox_request_parses_wraps_reprojects_and_rejects_bad() {
        let (crs, epsg, bounds) = resolve_zarr_bbox_request("10,20,30,40", None, None).unwrap();
        assert!(crs.is_wgs84_degrees());
        assert_eq!(epsg, 4326);
        assert_eq!(bounds, [10.0, 20.0, 30.0, 40.0]);

        // Geographic antimeridian wrap: minx > maxx adds 360 to maxx.
        let (_, _, wrapped) = resolve_zarr_bbox_request("170,-10,-170,10", Some(4326), None).unwrap();
        assert_eq!(wrapped, [170.0, -10.0, 190.0, 10.0]);

        // Reproject 4326 -> 3857.
        let (dst_crs, dst_epsg, wm_bounds) =
            resolve_zarr_bbox_request("0,0,10,10", Some(4326), Some(3857)).unwrap();
        assert!(dst_crs.is_web_mercator());
        assert_eq!(dst_epsg, 3857);
        assert!(wm_bounds[2] > 1_000_000.0 && wm_bounds[3] > 1_000_000.0);

        // Errors: wrong part count, NaN, reversed Y, non-geographic reversed X, unsupported EPSG.
        assert!(resolve_zarr_bbox_request("1,2,3", None, None).is_err());
        assert!(resolve_zarr_bbox_request("1,NaN,3,4", None, None).is_err());
        assert!(resolve_zarr_bbox_request("0,20,10,10", None, None).is_err());
        assert!(resolve_zarr_bbox_request("100,0,50,100", Some(3857), None).is_err());
        assert!(matches!(
            resolve_zarr_bbox_request("0,0,1,1", Some(1), None),
            Err(ZarrError::UnsupportedCrs { .. })
        ));
    }

    #[test]
    fn resolve_zarr_contours_and_feature_bounds() {
        let geo = ZarrGeo {
            crs: cogzilla_zarr::ZarrCrs {
                model: CrsModel::Geographic,
                epsg: Some(4326),
                description: "EPSG:4326".into(),
            },
            grid: cogzilla_zarr::ZarrGrid::Regular(cogzilla_zarr::Affine2D {
                a: 1.0,
                b: 0.0,
                c: 0.0,
                d: 0.0,
                e: -1.0,
                f: 4.0,
            }),
            width: 4,
            height: 4,
            bounds: [0.0, 0.0, 4.0, 4.0],
            x_dim: "x".into(),
            y_dim: "y".into(),
            lon_0_360: false,
            lon_wrap_shift: 0,
        };

        // Default (no bbox_param) in matching WGS84 CRS returns geo.bounds directly.
        let (crs, epsg, b) = resolve_zarr_contours_bounds(&geo, None, None, None, None).unwrap();
        assert!(crs.is_wgs84_degrees());
        assert_eq!(epsg, 4326);
        assert_eq!(b, [0.0, 0.0, 4.0, 4.0]);

        // Default (no bbox_param) reprojected to 3857.
        let (crs3857, epsg3857, b3857) =
            resolve_zarr_contours_bounds(&geo, None, None, None, Some(3857)).unwrap();
        assert!(crs3857.is_web_mercator());
        assert_eq!(epsg3857, 3857);
        assert!(b3857[2] > 400_000.0);

        // Explicit bbox with antimeridian wrap in geographic CRS.
        let (_, _, wrapped) = resolve_zarr_contours_bounds(
            &geo,
            Some([175.0, -5.0, -175.0, 5.0]),
            None,
            Some(4326),
            Some(4326),
        )
        .unwrap();
        assert_eq!(wrapped, [175.0, -5.0, 185.0, 5.0]);

        // Explicit invalid bbox (miny >= maxy) rejected.
        assert!(
            resolve_zarr_contours_bounds(&geo, Some([0.0, 5.0, 2.0, 5.0]), None, None, None)
                .is_err()
        );

        // Feature bounds resolution.
        let poly = json!({
            "type": "Polygon",
            "coordinates": [[[1.0, 2.0], [3.0, 2.0], [3.0, 4.0], [1.0, 4.0], [1.0, 2.0]]]
        });
        let (mask, wgs_bbox) = PolygonMask::from_geojson_in_crs(&poly, None).expect("mask");

        let (fcrs, fepsg, fb) =
            resolve_zarr_feature_bounds(&mask, wgs_bbox, Some(4326), Some(4326)).unwrap();
        assert!(fcrs.is_wgs84_degrees());
        assert_eq!(fepsg, 4326);
        assert_eq!(fb, mask.raw_bbox);

        let (fcrs_wm, fepsg_wm, fb_wm) =
            resolve_zarr_feature_bounds(&mask, wgs_bbox, None, Some(3857)).unwrap();
        assert!(fcrs_wm.is_web_mercator());
        assert_eq!(fepsg_wm, 3857);
        assert!(fb_wm[0] > 100_000.0 && fb_wm[2] > fb_wm[0]);
    }

    #[test]
    fn wrap_feature_statistics_and_format_zarr_stats_json() {
        let stats = json!({ "b1": { "mean": 42.0 } });

        // Bare geometry gets wrapped in a Feature.
        let geom = json!({ "type": "Point", "coordinates": [1.0, 2.0] });
        let wrapped = wrap_feature_statistics(geom.clone(), stats.clone());
        assert_eq!(wrapped["type"], "Feature");
        assert_eq!(wrapped["geometry"], geom);
        assert_eq!(wrapped["properties"]["statistics"], stats);

        // Feature with existing properties preserves them.
        let feat = json!({
            "type": "Feature",
            "geometry": geom,
            "properties": { "name": "zone-a" }
        });
        let wrapped_feat = wrap_feature_statistics(feat, stats.clone());
        assert_eq!(wrapped_feat["properties"]["name"], "zone-a");
        assert_eq!(wrapped_feat["properties"]["statistics"], stats);

        // Feature with null properties initializes an object.
        let null_props = json!({
            "type": "Feature",
            "geometry": geom,
            "properties": null
        });
        let wrapped_null = wrap_feature_statistics(null_props, stats.clone());
        assert_eq!(wrapped_null["properties"]["statistics"], stats);

        // format_zarr_stats_json maps all fields.
        let cache_stats = ZarrCacheStats {
            stores_opened: 3,
            chunks_fetched: 11,
            chunk_holes: 2,
            bytes_decoded: 4096,
            cap_refusals: 1,
            hierarchy_cache_entries: 5,
            remote_chunk_cache_bytes: 8192,
            ..Default::default()
        };
        let j = format_zarr_stats_json(&cache_stats);
        assert_eq!(j["stores_opened"], 3);
        assert_eq!(j["chunks_fetched"], 11);
        assert_eq!(j["chunk_holes"], 2);
        assert_eq!(j["bytes_decoded"], 4096);
        assert_eq!(j["cap_refusals"], 1);
        assert_eq!(j["hierarchy_cache_entries"], 5);
        assert_eq!(j["remote_chunk_cache_bytes"], 8192);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[tokio::test]
    async fn resolve_zarr_profile_target_falls_back_or_selects_coarser_pyramid_level() {
        use crate::zarr::store_open::open_store_and_hierarchy_url;
        use cogzilla_io::MemoryByteStore;

        fn f64_le(vals: &[f64]) -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        }

        let mem = MemoryByteStore::new();
        let base = "mem://pyr_profile.zarr";
        let zmeta = json!({
            "zarr_consolidated_format": 1,
            "metadata": {
                ".zgroup": { "zarr_format": 2 },
                ".zattrs": {
                    "multiscales": {
                        "layout": [
                            { "asset": "0" },
                            { "asset": "1" }
                        ]
                    }
                },
                "0/.zgroup": { "zarr_format": 2 },
                "0/.zattrs": {},
                "0/x/.zarray": {
                    "zarr_format": 2, "shape": [8], "chunks": [8],
                    "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                },
                "0/x/.zattrs": { "_ARRAY_DIMENSIONS": ["x"], "standard_name": "longitude" },
                "0/y/.zarray": {
                    "zarr_format": 2, "shape": [8], "chunks": [8],
                    "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                },
                "0/y/.zattrs": { "_ARRAY_DIMENSIONS": ["y"], "standard_name": "latitude" },
                "0/dem/.zarray": {
                    "zarr_format": 2, "shape": [8, 8], "chunks": [8, 8],
                    "dtype": "<f4", "compressor": null, "fill_value": "NaN", "order": "C", "filters": null
                },
                "0/dem/.zattrs": { "_ARRAY_DIMENSIONS": ["y", "x"] },
                "1/.zgroup": { "zarr_format": 2 },
                "1/.zattrs": {},
                "1/x/.zarray": {
                    "zarr_format": 2, "shape": [4], "chunks": [4],
                    "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                },
                "1/x/.zattrs": { "_ARRAY_DIMENSIONS": ["x"], "standard_name": "longitude" },
                "1/y/.zarray": {
                    "zarr_format": 2, "shape": [4], "chunks": [4],
                    "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                },
                "1/y/.zattrs": { "_ARRAY_DIMENSIONS": ["y"], "standard_name": "latitude" },
                "1/dem/.zarray": {
                    "zarr_format": 2, "shape": [4, 4], "chunks": [4, 4],
                    "dtype": "<f4", "compressor": null, "fill_value": "NaN", "order": "C", "filters": null
                },
                "1/dem/.zattrs": { "_ARRAY_DIMENSIONS": ["y", "x"] }
            }
        });
        mem.insert(format!("{base}/.zmetadata"), zmeta.to_string().into_bytes());
        mem.insert(format!("{base}/0/x/0"), f64_le(&[0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5]));
        mem.insert(format!("{base}/0/y/0"), f64_le(&[7.5, 6.5, 5.5, 4.5, 3.5, 2.5, 1.5, 0.5]));
        mem.insert(format!("{base}/1/x/0"), f64_le(&[1.0, 3.0, 5.0, 7.0]));
        mem.insert(format!("{base}/1/y/0"), f64_le(&[7.0, 5.0, 3.0, 1.0]));

        let caches = Arc::new(ZarrCaches::new());
        let (adapter, hierarchy, validator) =
            open_store_and_hierarchy_url(&mem, &caches, base).await.expect("open");
        let sel_var = select_variable(&hierarchy, Some("0"), Some("dem")).expect("sel_var");
        let grp0 = hierarchy.group(Some("0")).expect("grp0");
        let base_geo = caches
            .resolve_geo_cached(&crate::zarr::cache::ZarrGeoResolveParams {
                url: Some(base),
                validator: &validator,
                store: &adapter,
                group: &grp0,
                group_path: Some("0"),
                variable: "dem",
                meta: sel_var.meta,
            })
            .await
            .expect("base_geo");

        // Without ds_m, stays at base level "0/dem".
        let base_target = resolve_zarr_profile_target(
            &caches,
            Some(base),
            &validator,
            &adapter,
            &hierarchy,
            None,
            &sel_var,
            Arc::clone(&base_geo),
            None,
            &[],
            None,
            true,
            None,
            None,
            None,
            None,
        )
        .await;
        assert_eq!(base_target.store_prefix, "0/dem");
        assert_eq!(base_target.geo.width, 8);

        // With very coarse spacing (500 km > 2 deg ~ 222 km), selects level "1/dem".
        let coarse_target = resolve_zarr_profile_target(
            &caches,
            Some(base),
            &validator,
            &adapter,
            &hierarchy,
            None,
            &sel_var,
            base_geo,
            None,
            &[],
            None,
            true,
            None,
            None,
            None,
            Some(500_000.0),
        )
        .await;
        assert_eq!(coarse_target.store_prefix, "1/dem");
        assert_eq!(coarse_target.geo.width, 4);
    }
}
