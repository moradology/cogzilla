//! High-level Zarr request orchestration helpers shared by HTTP adapters and library callers:
//! render-spec validation, CRS/bbox resolution, tile/contours/point/profile orchestration,
//! and telemetry formatting.

#[cfg(feature = "zonal")]
use cogzilla_zonal::PolygonMaskCrsExt;
use std::sync::Arc;

#[cfg(feature = "zonal")]
use crate::PolygonMask;
use cogzilla_kernel::ColorFormula;
use cogzilla_proj::CrsModel;
use cogzilla_raster::ComplexMode;
use cogzilla_zarr::{
    ArrayMeta, SelectedVariable, ZarrError, ZarrGeo, ZarrHierarchy, ZarrStore, select_variable,
};
use serde_json::{Value, json};

use crate::algorithms::{DemParams, lookup_algorithm};
use crate::zarr::cache::{ZarrCacheStats, ZarrCaches};
use crate::zarr::render::{
    ZarrAlg, ZarrBandSelection, ZarrRenderSpec, ZarrSelectionParams, resolve_zarr_selection,
};

/// Parameters required to validate and compile a [`ZarrRenderSpec`].
#[derive(Debug)]
pub struct ZarrRenderSpecParams<'a> {
    pub buffer: f32,
    pub algorithm: Option<&'a str>,
    pub complex_mode: Option<ComplexMode>,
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
    // This is the effective margin, including omitted or fully cropped buffers.
    crate::HalfPixels::from_f64(p.buffer.into()).map_err(|msg| ZarrError::InvalidSelection {
        detail: format!("buffer {} out of range: {msg}", p.buffer),
    })?;
    if p.complex_mode == Some(ComplexMode::Coherence) {
        return Err(ZarrError::InvalidSelection {
            detail:
                "complex_mode=coherence requires 2 bands (use a 2-band complex COG with 'bidx')"
                    .into(),
        });
    }
    let expr = match p.expression {
        Some(s) => Some(ZarrRenderSpec::compile_single_band_expr(s)?),
        None => None,
    };
    let alg = match p.algorithm {
        Some(name) => {
            let def = lookup_algorithm(name).ok_or_else(|| ZarrError::InvalidSelection {
                detail: format!("unknown algorithm '{name}'"),
            })?;
            if p.is_percentile_rescale && def.rejects_percentile_rescale() {
                return Err(ZarrError::InvalidSelection {
                    detail: format!(
                        "rescale=auto / percentile rescale is not supported with DEM algorithm '{name}'"
                    ),
                });
            }
            Some(ZarrAlg::from_algorithm_id(
                def.id,
                name,
                &p.dem,
                p.threshold,
                p.speckle_window,
                p.speckle_looks,
                p.speckle_to_db,
            )?)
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
        Some(j) => crate::plan::dims::parse_custom_colormap(
            j,
            p.has_rescale,
            crate::plan::dims::colormap_json_kind(
                p.colormap_type_linear,
                cogzilla_kernel::ColormapSpace::Srgb,
            ),
        )
        .map_err(|e| ZarrError::InvalidSelection {
            detail: format!("invalid colormap JSON: {e}"),
        })?,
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
) -> Result<Vec<(String, crate::ExprProgram)>, ZarrError> {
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
        let prog =
            crate::algorithm_math::compile_expr_or_preset(part, crate::ExprProgram::MAX_OPS, &[])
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
                let noun = if available_bands == 1 {
                    "band"
                } else {
                    "bands"
                };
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
        if let Ok(prog) =
            crate::algorithm_math::compile_expr_or_preset(part, crate::ExprProgram::MAX_OPS, &[])
        {
            for &b in &prog.used_bands {
                max_b = max_b.max(b);
            }
        }
    }
    max_b
}

/// Evaluate a pointwise [`crate::ExprProgram`] over one or more `f32` band planes.
pub fn eval_zarr_expr_plane(
    prog: &crate::ExprProgram,
    band_planes: &[Vec<f32>],
    len: usize,
) -> Vec<f32> {
    // Direct callers may bypass compile_zarr_pointwise_expressions.
    if prog.used_bands.iter().any(|&b| {
        b == 0
            || band_planes
                .get(usize::from(b - 1))
                .is_none_or(|p| p.len() < len)
    }) {
        return vec![f32::NAN; len];
    }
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
    crate::geo::unproject_bbox_to_wgs84(bbox, crs).ok_or_else(|| ZarrError::InvalidSelection {
        detail: "bbox coordinates could not be transformed to WGS84".into(),
    })
}

/// Reproject a WGS84 bounding box into `dst`.
pub fn reproject_zarr_wgs84_bounds(wgs84: [f64; 4], dst: &CrsModel) -> Result<[f64; 4], ZarrError> {
    crate::geo::project_wgs84_bounds(wgs84, dst).ok_or_else(|| ZarrError::InvalidSelection {
        detail: "bounds could not be projected to target CRS".into(),
    })
}

/// Reproject a bounding box from `src_crs` to `dst_crs` directly when both are projected,
/// delegating to [`crate::geo::map_output_bbox`].
pub fn reproject_bbox_between_crs(
    bbox: [f64; 4],
    src_crs: &CrsModel,
    dst_crs: &CrsModel,
) -> Result<[f64; 4], ZarrError> {
    crate::geo::map_output_bbox(bbox, Some(src_crs), dst_crs).map_err(|e| {
        ZarrError::InvalidSelection {
            detail: e.to_string(),
        }
    })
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
    let coord_crs =
        CrsModel::from_epsg(u32::from(coord_epsg)).map_err(|e| ZarrError::UnsupportedCrs {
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
        CrsModel::from_epsg(u32::from(dst_epsg)).map_err(|e| ZarrError::UnsupportedCrs {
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
    let dst_crs =
        CrsModel::from_epsg(u32::from(dst_epsg)).map_err(|e| ZarrError::UnsupportedCrs {
            crs: format!("EPSG:{dst_epsg}"),
            detail: e.to_string(),
        })?;
    let dst_bounds = if let Some(mut raw_bbox) = bbox_param {
        let (in_crs, in_epsg) = match bbox_crs {
            Some((c, e)) => (c.clone(), *e),
            None => match coord_crs_epsg {
                Some(code) => (
                    CrsModel::from_epsg(u32::from(code)).map_err(|e| {
                        ZarrError::UnsupportedCrs {
                            crs: format!("EPSG:{code}"),
                            detail: e.to_string(),
                        }
                    })?,
                    code,
                ),
                None => (CrsModel::WGS84, 4326),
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
    } else if u32::from(dst_epsg) == geo.crs.epsg.unwrap_or(4326)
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
#[cfg(feature = "zonal")]
pub fn resolve_zarr_feature_bounds(
    mask: &PolygonMask,
    wgs_bbox: [f64; 4],
    coord_crs_epsg: Option<u16>,
    dst_crs_epsg: Option<u16>,
) -> Result<(CrsModel, u16, [f64; 4]), ZarrError> {
    let dst_epsg = dst_crs_epsg.or(coord_crs_epsg).unwrap_or(4326);
    let dst_crs =
        CrsModel::from_epsg(u32::from(dst_epsg)).map_err(|e| ZarrError::UnsupportedCrs {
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

/// Constants have no VM inputs, but still inherit the sampled plane's validity.
pub(super) fn eval_single_band_expr(plane: &mut [f32], prog: &crate::ExprProgram) {
    match prog.used_bands.as_slice() {
        [] => {
            let constant = prog.eval(&[]);
            for v in plane {
                *v = if v.is_finite() { constant } else { f32::NAN };
            }
        }
        [1] => {
            for v in plane {
                *v = if v.is_finite() {
                    prog.eval(&[*v])
                } else {
                    f32::NAN
                };
            }
        }
        // Infallible public plane helpers can receive an unchecked render spec.
        _ => plane.fill(f32::NAN),
    }
}

pub(super) fn eval_spatial_expr(
    prog: &crate::ExprProgram,
    plane: &[f32],
    w: usize,
    h: usize,
    out: &mut [f32],
) {
    if !prog.used_bands.is_empty() {
        prog.eval_plane_with_halo(&[plane], w, h, out);
        return;
    }
    prog.eval_plane_with_halo(&[], w, h, out);
    let halo = prog.halo_pixels();
    let core_w = w - 2 * halo;
    for (row, src) in out.chunks_mut(core_w).zip(plane.chunks_exact(w).skip(halo)) {
        for (v, sample) in row.iter_mut().zip(&src[halo..]) {
            if !sample.is_finite() {
                *v = f32::NAN;
            }
        }
    }
}

/// Evaluate an optional single-band expression on a scalar `f32` plane in place, returning `Vec<f32>`.
pub fn eval_scalar_plane_expr_f32(mut plane: Vec<f32>, spec: &ZarrRenderSpec) -> Vec<f32> {
    if let Some(prog) = spec.expr.as_ref() {
        eval_single_band_expr(&mut plane, prog);
    }
    plane
}

/// Evaluate an optional single-band expression on a scalar `f32` plane, returning `Vec<f64>`.
pub fn eval_scalar_plane_expr_f64(plane: Vec<f32>, spec: &ZarrRenderSpec) -> Vec<f64> {
    eval_scalar_plane_expr_f32(plane, spec)
        .into_iter()
        .map(f64::from)
        .collect()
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
    revision: &crate::zarr::cache::ZarrSourceRevision,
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
    let base = ResolvedProfileTarget {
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
                base_geo: &base.geo,
                ds_m: d,
            })
        && let Ok(lvl_var) = select_variable(hierarchy, Some(&lvl.group_path), Some(&lvl.variable))
        && let Ok(lvl_group) = hierarchy.group(Some(&lvl.group_path))
        && let Ok(lvl_geo) = caches
            .resolve_geo_cached(&crate::zarr::cache::ZarrGeoResolveParams {
                url,
                revision,
                store,
                group: &lvl_group,
                group_path: Some(&lvl.group_path),
                variable: &lvl_var.name,
                meta: lvl_var.meta,
            })
            .await
        && let Ok(sel_res @ ZarrBandSelection::Single(_)) =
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
        return ResolvedProfileTarget {
            store_prefix: lvl_var.store_prefix,
            meta: lvl_var.meta,
            x_axis: lvl_var.dims.x_axis,
            y_axis: lvl_var.dims.y_axis,
            geo: lvl_geo,
            band_idx: sel_res.single_band_idx(),
        };
    }
    base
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
mod tests;
