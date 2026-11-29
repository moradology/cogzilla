//! Zarr `/zarr/statistics` (GET/POST) and `/zarr/feature` (POST) handlers.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_kernel::sample_general;
use cogzilla_proj::CrsModel;
use cogzilla_zarr::{
    ArrayMeta, ArrangedDims, SelectedVariable, ZarrCaps, ZarrError, ZarrGeo, resolve_geo,
    select_variable,
};
use http_body_util::Full;
use hyper::header::{ACCESS_CONTROL_ALLOW_ORIGIN, CONTENT_TYPE, HeaderValue};
use hyper::{Method, Response, StatusCode};
use serde_json::{Value, json};

use crate::engine::{EngineError, TileEngine};
use crate::stats::{PolygonMask, compute_f32_band_stats};
use crate::zonal::{
    PixelAreaModel, ZonalGeomKind, compute_weighted_band_stats_with_geom,
    densify_ring_lonlat_to_pixel, rasterize_exact_coverage,
};

use super::{
    ServerZarrStore, ZarrBandSelection, ZarrQuery, ZarrRenderSpec, configure_band_source,
    encode_zarr_plane, open_store_and_hierarchy, parse_output_format, read_zarr_window_for_query,
    resolve_zarr_selection, zarr_err_to_engine_err,
};

#[derive(Clone)]
struct OwnedSelectedVariable {
    name: String,
    store_prefix: String,
    meta: ArrayMeta,
    dims: ArrangedDims,
    valid_min: Option<f64>,
    valid_max: Option<f64>,
}

impl OwnedSelectedVariable {
    fn from_selected(v: &SelectedVariable<'_>) -> Self {
        Self {
            name: v.name.clone(),
            store_prefix: v.store_prefix.clone(),
            meta: v.meta.clone(),
            dims: v.dims.clone(),
            valid_min: v.valid_min,
            valid_max: v.valid_max,
        }
    }

    fn as_selected(&self) -> SelectedVariable<'_> {
        SelectedVariable {
            name: self.name.clone(),
            store_prefix: self.store_prefix.clone(),
            meta: &self.meta,
            dims: self.dims.clone(),
            valid_min: self.valid_min,
            valid_max: self.valid_max,
        }
    }
}

fn resolve_eff_group(hierarchy: &cogzilla_zarr::ZarrHierarchy, q: &ZarrQuery) -> Option<String> {
    if q.group.is_none()
        && let Ok(root_g) = hierarchy.group(None)
        && let Ok(Some(pyr)) =
            cogzilla_zarr::MultiscalePyramid::discover(hierarchy, &root_g, q.variable.as_deref())
    {
        Some(pyr.levels[0].group_path.clone())
    } else {
        q.group.clone()
    }
}

pub(super) async fn handle_statistics(
    engine: &Arc<TileEngine>,
    method: &Method,
    q: &ZarrQuery,
    accept_hdr: Option<&str>,
    body_bytes: Bytes,
) -> Result<super::super::Resp, EngineError> {
    let ndjson = super::super::statistics::wants_ndjson(accept_hdr, q.format.as_deref());
    super::super::statistics::reject_zones_url_with_body(q.zones_url.as_deref(), &body_bytes)?;

    if let Some(name) = q.algorithm.as_deref()
        && let Some(def) = crate::algorithms::lookup_algorithm(name)
        && def.is_visual_only()
    {
        return Err(EngineError::BadRequest(format!(
            "algorithm '{}' produces visual colorized RGB and is not supported on /statistics",
            def.name
        )));
    }
    let spec = ZarrRenderSpec::from_query(q).map_err(zarr_err_to_engine_err)?;
    let _opts = q
        .stats_opts
        .as_ref()
        .map_err(|detail| EngineError::BadRequest(detail.clone()))?;

    let (store, hierarchy, _validator) = open_store_and_hierarchy(&engine.store, q)
        .await
        .map_err(zarr_err_to_engine_err)?;
    let eff_group = resolve_eff_group(&hierarchy, q);
    if let Some(super::ZarrAlg::VectorField { alg, .. }) = spec.alg {
        let kind = alg.kinematics_kind().ok_or_else(|| {
            EngineError::BadRequest(format!(
                "algorithm '{}' produces visual output and is not supported on /statistics",
                q.algorithm.as_deref().unwrap_or("vector")
            ))
        })?;
        let (u_var, _v_var, geo, _, _) =
            super::select_zarr_variable_pair(&store, &hierarchy, eff_group.as_deref(), q)
                .await
                .map_err(zarr_err_to_engine_err)?;
        let ifd_w = u_var.meta.shape[u_var.dims.x_axis] as u32;
        let ifd_h = u_var.meta.shape[u_var.dims.y_axis] as u32;
        let max_s = q.max_size.unwrap_or(1024);
        let (out_w, out_h) = if max_s == 0 || (ifd_w <= max_s && ifd_h <= max_s) {
            (ifd_w.min(2048), ifd_h.min(2048))
        } else {
            let scale = (max_s as f64) / (ifd_w.max(ifd_h) as f64);
            (
                ((ifd_w as f64 * scale).round() as u32).max(1),
                ((ifd_h as f64 * scale).round() as u32).max(1),
            )
        };
        let eval_kinematics_over_bounds = |dst_crs: CrsModel, bounds: [f64; 4], w: u32, h: u32, mask: Option<PolygonMask>| {
            let store_ref = &store;
            let hierarchy_ref = &hierarchy;
            let eff_group_ref = eff_group.clone();
            let alg_name = q.algorithm.clone().unwrap_or_else(|| "vector".into());
            async move {
                let (u_ring, v_ring, _, halo, _) = super::sample_zarr_vector_pair_planes(
                    store_ref,
                    hierarchy_ref,
                    eff_group_ref.as_deref(),
                    &dst_crs,
                    bounds,
                    w,
                    h,
                    alg,
                    q,
                )
                .await
                .map_err(zarr_err_to_engine_err)?;
                let metric_rows = dst_crs.geo_metric_rows(bounds, w as usize, h as usize);
                let mut plane = cogzilla_kernel::eval_vector_kinematics(
                    &u_ring,
                    &v_ring,
                    w as usize,
                    h as usize,
                    halo,
                    &metric_rows,
                    kind,
                );
                if let Some(m) = mask {
                    let keep = m.rasterize_all_touched(w as usize, h as usize, bounds, &dst_crs);
                    for (px, &ok) in plane.iter_mut().zip(keep.iter()) {
                        if !ok {
                            *px = f32::NAN;
                        }
                    }
                }
                Ok::<_, EngineError>(json!({
                    "b1": compute_f32_band_stats(&plane, &alg_name, _opts)
                }))
            }
        };
        if *method == Method::GET || body_bytes.is_empty() {
            let doc = eval_kinematics_over_bounds(geo.crs.model.clone(), geo.bounds, out_w, out_h, None).await?;
            return Ok(super::super::plain_resp(
                StatusCode::OK,
                Bytes::from(doc.to_string()),
                "application/json",
            ));
        }
        let mut geojson: Value = serde_json::from_slice(&body_bytes)
            .map_err(|e| EngineError::BadRequest(format!("invalid GeoJSON: {e}")))?;
        let coord_crs_model = match q.coord_crs {
            Some(code) => Some(CrsModel::from_epsg(code).map_err(|e| {
                EngineError::BadRequest(format!("unsupported coord_crs EPSG:{code}: {e}"))
            })?),
            None => None,
        };
        let (mask, wgs_bbox) = PolygonMask::from_geojson_in_crs(&geojson, coord_crs_model.as_ref())?;
        let (mw, mh) = super::super::aspect_preserving_dims(wgs_bbox, q.max_size.unwrap_or(512).clamp(1, 2048));
        let stats = eval_kinematics_over_bounds(CrsModel::Geographic, wgs_bbox, mw, mh, Some(mask)).await?;
        let out = if geojson.get("type").and_then(Value::as_str) == Some("Feature") {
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
        };
        return Ok(super::super::statistics::format_statistics_response(
            out,
            q.return_geometry,
            ndjson,
            None,
        ));
    }

    let sel_var = select_variable(&hierarchy, eff_group.as_deref(), q.variable.as_deref())
        .map_err(zarr_err_to_engine_err)?;
    let group = hierarchy
        .group(eff_group.as_deref())
        .map_err(zarr_err_to_engine_err)?;
    let selection = Arc::new(
        resolve_zarr_selection(&store, &hierarchy, &group, &sel_var, q)
            .await
            .map_err(zarr_err_to_engine_err)?,
    );
    let _opts = q
        .stats_opts
        .as_ref()
        .map_err(|detail| EngineError::BadRequest(detail.clone()))?;

    let ifd_w = sel_var.meta.shape[sel_var.dims.x_axis] as u32;
    let ifd_h = sel_var.meta.shape[sel_var.dims.y_axis] as u32;

    if let Some(zones_url) = q.zones_url.as_deref() {
        let geo = resolve_geo(&store, &group, sel_var.meta)
            .await
            .map_err(zarr_err_to_engine_err)?;
        let ds_bounds = super::metadata::wgs84_bounds_for_geo(&geo, ifd_w, ifd_h);
        let coord_crs_model = match q.coord_crs {
            Some(code) => Some(CrsModel::from_epsg(code).map_err(|e| {
                EngineError::BadRequest(format!("unsupported coord_crs EPSG:{code}: {e}"))
            })?),
            None => None,
        };
        let store = Arc::new(store);
        let owned_var = Arc::new(OwnedSelectedVariable::from_selected(&sel_var));
        let sel_c = Arc::clone(&selection);
        let q_owned = q.clone();
        return super::super::statistics::execute_fgb_zones_statistics(
            engine,
            zones_url,
            q.id_field.as_deref(),
            q.return_geometry,
            coord_crs_model.as_ref(),
            Some(ds_bounds),
            ndjson,
            move |mask, _| {
                let store_c = Arc::clone(&store);
                let var_c = Arc::clone(&owned_var);
                let geo_c = geo.clone();
                let sel_i = Arc::clone(&sel_c);
                let q_c = q_owned.clone();
                async move {
                    let sv = var_c.as_selected();
                    let st = compute_zarr_mask_stats(
                        &store_c,
                        &sv,
                        &geo_c,
                        &sel_i,
                        &mask,
                        &q_c,
                        true,
                    )
                    .await
                    .map_err(zarr_err_to_engine_err)?;
                    Ok((st, Vec::new()))
                }
            },
        )
        .await;
    }

    if *method == Method::GET || body_bytes.is_empty() {
        let caps = ZarrCaps::from_env();
        let wb = read_zarr_window_for_query(
            &store,
            &sel_var,
            &selection,
            0,
            0,
            ifd_w,
            ifd_h,
            16,
            &caps,
            q,
        )
        .await
        .map_err(zarr_err_to_engine_err)?;
        let refs = wb.block_refs();
        let src = configure_band_source(&wb, &refs, q, &selection);

        let mut pixels = Vec::with_capacity((ifd_w as usize) * (ifd_h as usize));
        for r in 0..ifd_h as i32 {
            for c in 0..ifd_w as i32 {
                pixels.push(src.sample_checked(c, r));
            }
        }
        let opts = q.stats_opts.as_ref().unwrap();
        let b1 = compute_f32_band_stats(&pixels, &sel_var.name, opts);
        return Ok(super::super::plain_resp(
            StatusCode::OK,
            Bytes::from(json!({ "b1": b1 }).to_string()),
            "application/json",
        ));
    }

    let geo = resolve_geo(&store, &group, sel_var.meta)
        .await
        .map_err(zarr_err_to_engine_err)?;
    let mut geojson: Value = serde_json::from_slice(&body_bytes)
        .map_err(|e| EngineError::BadRequest(format!("invalid GeoJSON: {e}")))?;
    let coord_crs_model = match q.coord_crs {
        Some(code) => Some(CrsModel::from_epsg(code).map_err(|e| {
            EngineError::BadRequest(format!("unsupported coord_crs EPSG:{code}: {e}"))
        })?),
        None => None,
    };

    if geojson.get("type").and_then(Value::as_str) == Some("FeatureCollection") {
        let store = Arc::new(store);
        let owned_var = Arc::new(OwnedSelectedVariable::from_selected(&sel_var));
        let sel_c = Arc::clone(&selection);
        let q_owned = q.clone();
        super::super::run_feature_collection_stats(
            &mut geojson,
            coord_crs_model.as_ref(),
            move |mask, _| {
                let store_c = Arc::clone(&store);
                let var_c = Arc::clone(&owned_var);
                let geo_c = geo.clone();
                let sel_i = Arc::clone(&sel_c);
                let q_c = q_owned.clone();
                async move {
                    let sv = var_c.as_selected();
                    let st = compute_zarr_mask_stats(
                        &store_c,
                        &sv,
                        &geo_c,
                        &sel_i,
                        &mask,
                        &q_c,
                        true,
                    )
                    .await
                    .map_err(zarr_err_to_engine_err)?;
                    Ok((st, ()))
                }
            },
        )
        .await?;
        return Ok(super::super::statistics::format_statistics_response(
            geojson,
            q.return_geometry,
            ndjson,
            None,
        ));
    }

    let (mask, _bbox) = PolygonMask::from_geojson_in_crs(&geojson, coord_crs_model.as_ref())?;
    let stats = compute_zarr_mask_stats(
        &store,
        &sel_var,
        &geo,
        &selection,
        &mask,
        q,
        false,
    )
    .await
    .map_err(zarr_err_to_engine_err)?;

    let out = if geojson.get("type").and_then(Value::as_str) == Some("Feature") {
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
    };
    Ok(super::super::statistics::format_statistics_response(
        out,
        q.return_geometry,
        ndjson,
        None,
    ))
}

pub(super) async fn handle_post_points(
    io: &Arc<cogzilla_io::CogStore>,
    q: &ZarrQuery,
    body: Bytes,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let (store, hierarchy, _validator) = open_store_and_hierarchy(io, q).await?;
    let eff_group = resolve_eff_group(&hierarchy, q);
    let sel_var = select_variable(&hierarchy, eff_group.as_deref(), q.variable.as_deref())?;
    let group = hierarchy.group(eff_group.as_deref())?;
    let geo = resolve_geo(&store, &group, sel_var.meta).await?;
    let band_idx = match resolve_zarr_selection(&store, &hierarchy, &group, &sel_var, q).await? {
        sel @ ZarrBandSelection::Single(_) => sel.single_band_idx(),
        ZarrBandSelection::Temporal(_) => {
            return Err(ZarrError::InvalidSelection {
                detail: "temporal reducers are not supported on POST /zarr/points".into(),
            });
        }
    };
    let coord_crs_model = match q.coord_crs {
        Some(code) => Some(CrsModel::from_epsg(code).map_err(|e| ZarrError::UnsupportedCrs {
            crs: format!("EPSG:{code}"),
            detail: e.to_string(),
        })?),
        None => None,
    };
    let doc = super::super::analytics::handle_zarr_points_from_parts(
        &store,
        &sel_var.store_prefix,
        sel_var.meta,
        sel_var.dims.x_axis,
        sel_var.dims.y_axis,
        &geo,
        band_idx,
        coord_crs_model.as_ref(),
        q.resample,
        q.unscale,
        q.nodata,
        q.expression.as_deref(),
        &body,
    )
    .await
    .map_err(|e| match e {
        crate::engine::EngineError::NotFound(k) => ZarrError::NotFound { key: k },
        other => ZarrError::InvalidSelection {
            detail: other.to_string(),
        },
    })?;
    Ok(super::json_ok(&doc, "application/json"))
}

pub(super) async fn handle_post_profile(
    io: &Arc<cogzilla_io::CogStore>,
    q: &ZarrQuery,
    raw_query: &str,
    body: Bytes,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let (store, hierarchy, _validator) = open_store_and_hierarchy(io, q).await?;
    let eff_group = resolve_eff_group(&hierarchy, q);
    let sel_var = select_variable(&hierarchy, eff_group.as_deref(), q.variable.as_deref())?;
    let group = hierarchy.group(eff_group.as_deref())?;
    let geo = resolve_geo(&store, &group, sel_var.meta).await?;
    let band_idx = match resolve_zarr_selection(&store, &hierarchy, &group, &sel_var, q).await? {
        sel @ ZarrBandSelection::Single(_) => sel.single_band_idx(),
        ZarrBandSelection::Temporal(_) => {
            return Err(ZarrError::InvalidSelection {
                detail: "temporal reducers are not supported on POST /zarr/profile".into(),
            });
        }
    };
    let coord_crs_model = match q.coord_crs {
        Some(code) => Some(CrsModel::from_epsg(code).map_err(|e| ZarrError::UnsupportedCrs {
            crs: format!("EPSG:{code}"),
            detail: e.to_string(),
        })?),
        None => None,
    };
    let base_w = sel_var.meta.shape[sel_var.dims.x_axis].min(u32::MAX as u64) as u32;
    let base_h = sel_var.meta.shape[sel_var.dims.y_axis].min(u32::MAX as u64) as u32;

    let map_engine_err = |e: crate::engine::EngineError| match e {
        crate::engine::EngineError::NotFound(k) => ZarrError::NotFound { key: k },
        other => ZarrError::InvalidSelection {
            detail: other.to_string(),
        },
    };

    let (prof, resample, ds_m) = super::super::analytics::prepare_zarr_profile(
        raw_query,
        q.resample,
        q.resample_explicit,
        coord_crs_model.as_ref(),
        &geo,
        base_w,
        base_h,
        &body,
    )
    .map_err(map_engine_err)?;

    let mut eff_prefix = sel_var.store_prefix.clone();
    let mut eff_meta = sel_var.meta;
    let mut eff_x_axis = sel_var.dims.x_axis;
    let mut eff_y_axis = sel_var.dims.y_axis;
    let mut eff_geo = geo;
    let mut eff_band = band_idx;

    if let Some(d) = ds_m
        && d > 0.0
        && let Some(lvl) = crate::stats::profile::select_zarr_profile_level(
            &hierarchy,
            q.group.as_deref(),
            Some(&sel_var.name),
            &sel_var.store_prefix,
            &eff_geo,
            base_w,
            base_h,
            d,
        )
        && let Ok(lvl_var) =
            select_variable(&hierarchy, Some(&lvl.group_path), Some(&lvl.variable))
        && let Ok(lvl_group) = hierarchy.group(Some(&lvl.group_path))
        && let Ok(lvl_geo) = resolve_geo(&store, &lvl_group, lvl_var.meta).await
    {
        eff_prefix = lvl_var.store_prefix.clone();
        eff_meta = lvl_var.meta;
        eff_x_axis = lvl_var.dims.x_axis;
        eff_y_axis = lvl_var.dims.y_axis;
        eff_geo = lvl_geo;
        if let Ok(sel @ ZarrBandSelection::Single(_)) =
            resolve_zarr_selection(&store, &hierarchy, &lvl_group, &lvl_var, q).await
        {
            eff_band = sel.single_band_idx();
        }
    }

    let doc = super::super::analytics::finish_zarr_profile(
        &store,
        &eff_prefix,
        eff_meta,
        eff_x_axis,
        eff_y_axis,
        &eff_geo,
        eff_band,
        &prof,
        resample,
        q.unscale,
        q.nodata,
        q.expression.as_deref(),
    )
    .await
    .map_err(map_engine_err)?;

    Ok(super::json_ok(&doc, "application/json"))
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn compute_zarr_mask_stats_for_asset(
    store: &ServerZarrStore,
    store_prefix: &str,
    var_name: &str,
    meta: &ArrayMeta,
    dims: &ArrangedDims,
    geo: &ZarrGeo,
    pinned: &[(usize, u64)],
    mask: &PolygonMask,
    area_weighted: bool,
    unscale: bool,
    nodata: Option<f32>,
    opts: &crate::stats::StatsOptions,
) -> Result<Value, ZarrError> {
    let sel_var = SelectedVariable {
        name: var_name.to_string(),
        store_prefix: store_prefix.to_string(),
        meta,
        dims: dims.clone(),
        valid_min: None,
        valid_max: None,
    };
    let selection = ZarrBandSelection::Single(pinned.to_vec());
    let mut q = ZarrQuery::from_parts(super::super::query::parse_query(None), Default::default());
    q.area_weighted = area_weighted;
    q.unscale = unscale;
    q.nodata = nodata;
    q.stats_opts = Ok(opts.clone());
    compute_zarr_mask_stats(store, &sel_var, geo, &selection, mask, &q, false).await
}

#[allow(clippy::too_many_arguments)]
async fn compute_zarr_mask_stats(
    store: &ServerZarrStore,
    sel_var: &SelectedVariable<'_>,
    geo: &ZarrGeo,
    selection: &ZarrBandSelection,
    mask: &PolygonMask,
    q: &ZarrQuery,
    empty_if_outside: bool,
) -> Result<Value, ZarrError> {
    let var_name = sel_var.name.as_str();
    let x_axis = sel_var.dims.x_axis;
    let y_axis = sel_var.dims.y_axis;
    let var_meta = sel_var.meta;
    let opts = q.stats_opts.as_ref().map_err(|detail| ZarrError::InvalidSelection {
        detail: detail.clone(),
    })?;
    let null_stats = || {
        let mut empty = compute_f32_band_stats(&[], var_name, opts);
        if let Some(o) = empty.as_object_mut() {
            o.insert("area".into(), Value::Null);
        }
        json!({ "b1": empty })
    };
    if mask.is_empty() {
        return Ok(null_stats());
    }
    let ifd_w = var_meta.shape[x_axis] as usize;
    let ifd_h = var_meta.shape[y_axis] as usize;
    let crs_to_pixel = geo.affine.invert().ok_or_else(|| ZarrError::IrregularGrid {
        dim: geo.x_dim.clone(),
        index: 0,
        detail: "singular affine transform".into(),
    })?;

    // Densify polygon rings and project lines/points into Zarr native pixel space.
    let is_geo = geo.crs.model.is_geographic();
    let mut px_polys: Vec<Vec<Vec<(f64, f64)>>> = Vec::new();
    let mut px_lines: Vec<Vec<(f64, f64)>> = Vec::new();
    let mut px_points: Vec<(f64, f64)> = Vec::new();
    let mut min_c = f64::INFINITY;
    let mut max_c = f64::NEG_INFINITY;
    let mut min_r = f64::INFINITY;
    let mut max_r = f64::NEG_INFINITY;
    let mut win_max_c = f64::NEG_INFINITY;
    let mut win_max_r = f64::NEG_INFINITY;
    let mut include_pt = |c: f64, r: f64, pad_cell: bool| {
        if c.is_finite() && r.is_finite() {
            min_c = min_c.min(c);
            max_c = max_c.max(c);
            min_r = min_r.min(r);
            max_r = max_r.max(r);
            win_max_c = win_max_c.max(if pad_cell { c.floor() + 1.0 } else { c });
            win_max_r = win_max_r.max(if pad_cell { r.floor() + 1.0 } else { r });
        }
    };
    for poly in &mask.polygons {
        let mut rings = Vec::with_capacity(poly.len());
        for ring in poly {
            let densified = densify_ring_lonlat_to_pixel(
                ring,
                &geo.crs.model,
                &crs_to_pixel,
                None,
                is_geo,
                !is_geo,
                0.0,
                ring.len(),
            );
            for &(c, r) in &densified {
                include_pt(c, r, false);
            }
            rings.push(densified);
        }
        px_polys.push(rings);
    }
    for line in &mask.lines {
        let densified = densify_ring_lonlat_to_pixel(
            line,
            &geo.crs.model,
            &crs_to_pixel,
            None,
            is_geo,
            !is_geo,
            0.0,
            line.len(),
        );
        for &(c, r) in &densified {
            include_pt(c, r, true);
        }
        if !densified.is_empty() {
            px_lines.push(densified);
        }
    }
    for &(lon, lat) in &mask.points {
        let (sx, sy) = geo.crs.model.from_lonlat_deg(lon, lat);
        let (c, r) = crs_to_pixel.forward(sx, sy);
        include_pt(c, r, true);
        px_points.push((c, r));
    }

    if !min_c.is_finite() || max_c < 0.0 || max_r < 0.0 || min_c >= ifd_w as f64 || min_r >= ifd_h as f64 {
        if empty_if_outside {
            return Ok(null_stats());
        }
        return Err(ZarrError::NotFound {
            key: "GeoJSON feature does not intersect Zarr dataset bounds".into(),
        });
    }

    let c0 = (min_c.floor().max(0.0) as usize).min(ifd_w.saturating_sub(1));
    let r0 = (min_r.floor().max(0.0) as usize).min(ifd_h.saturating_sub(1));
    let c1 = (win_max_c.ceil().max(0.0) as usize).min(ifd_w);
    let r1 = (win_max_r.ceil().max(0.0) as usize).min(ifd_h);
    let win_w = c1.saturating_sub(c0).max(1);
    let win_h = r1.saturating_sub(r0).max(1);

    let caps = ZarrCaps::from_env();
    let wb = read_zarr_window_for_query(
        store,
        sel_var,
        selection,
        c0 as u32,
        r0 as u32,
        (c0 + win_w) as u32,
        (r0 + win_h) as u32,
        16,
        &caps,
        q,
    )
    .await?;

    let refs = wb.block_refs();
    let src = configure_band_source(&wb, &refs, q, selection);

    let mut pixels = Vec::with_capacity(win_w * win_h);
    for r in r0..r0 + win_h {
        for c in c0..c0 + win_w {
            pixels.push(src.sample_checked(c as i32, r as i32));
        }
    }

    let cov = rasterize_exact_coverage(&px_polys, &px_lines, &px_points, c0, r0, win_w, win_h);
    let geom_kind = if !px_polys.is_empty() {
        ZonalGeomKind::Polygon
    } else if !px_lines.is_empty() {
        ZonalGeomKind::Line
    } else {
        ZonalGeomKind::Point
    };
    let area_model = PixelAreaModel::build(&geo.crs.model, &geo.affine, c0, r0, win_w, win_h);
    let b1 = compute_weighted_band_stats_with_geom(
        &pixels,
        &cov,
        win_w,
        win_h,
        &area_model,
        q.area_weighted,
        geom_kind,
        None,
        None,
        var_name,
        opts,
    );
    Ok(json!({ "b1": b1 }))
}

pub(super) async fn handle_post_feature(
    engine: &Arc<crate::engine::TileEngine>,
    q: &ZarrQuery,
    dims: Option<(u32, u32)>,
    ext: Option<&str>,
    body: Bytes,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let geojson: Value = serde_json::from_slice(&body)?;
    let coord_crs_model = match q.coord_crs {
        Some(code) => Some(CrsModel::from_epsg(code).map_err(|e| ZarrError::UnsupportedCrs {
            crs: format!("EPSG:{code}"),
            detail: e.to_string(),
        })?),
        None => None,
    };
    let (mask, wgs_bbox) =
        PolygonMask::from_geojson_in_crs(&geojson, coord_crs_model.as_ref()).map_err(|e| {
            ZarrError::InvalidSelection {
                detail: e.to_string(),
            }
        })?;

    let spec = ZarrRenderSpec::from_query(q)?;
    let (store, hierarchy, validator) = open_store_and_hierarchy(&engine.store, q).await?;
    if spec.is_vector_field() {
        let (out_w, out_h) = dims.unwrap_or((256, 256));
        let dst_epsg = q.dst_crs.or(q.coord_crs).unwrap_or(4326);
        let dst_crs = CrsModel::from_epsg(dst_epsg).map_err(|e| ZarrError::UnsupportedCrs {
            crs: format!("EPSG:{dst_epsg}"),
            detail: e.to_string(),
        })?;
        let dst_bounds = if q.coord_crs == Some(dst_epsg) {
            mask.raw_bbox
        } else if dst_crs.is_wgs84_degrees() {
            wgs_bbox
        } else if let Some(b) = mask.bbox_in_crs(&dst_crs) {
            b
        } else {
            super::super::geo::reproject_wgs84_bounds(wgs_bbox, &dst_crs).map_err(|e| {
                ZarrError::InvalidSelection {
                    detail: e.to_string(),
                }
            })?
        };
        let poly_mask = q.shape_mask.then(|| {
            mask.rasterize_all_touched(out_w as usize, out_h as usize, dst_bounds, &dst_crs)
        });
        let (fmt, content_type) = parse_output_format(ext, q.format.as_deref());
        let (encoded, hdrs) = super::render_zarr_vector_rect_with_headers(
            &store,
            &hierarchy,
            q.group.as_deref(),
            &dst_crs,
            dst_bounds,
            dst_epsg,
            out_w,
            out_h,
            poly_mask.as_deref(),
            q,
            &spec,
            fmt,
        )
        .await?;
        let _ = validator;
        let mut resp = Response::builder()
            .status(StatusCode::OK)
            .header(CONTENT_TYPE, HeaderValue::from_static(content_type))
            .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
            .body(Full::new(encoded))
            .unwrap();
        super::super::attach_extra_headers(&mut resp, hdrs.as_deref());
        super::super::attach_geo_headers(&mut resp, dst_bounds, Some(dst_epsg), false);
        return Ok(resp);
    }
    let sel_var = select_variable(&hierarchy, q.group.as_deref(), q.variable.as_deref())?;
    let group = hierarchy.group(q.group.as_deref())?;
    let geo = resolve_geo(&store, &group, sel_var.meta).await?;
    let selection = resolve_zarr_selection(&store, &hierarchy, &group, &sel_var, q).await?;
    let mut q_res = q.clone();
    let _ = match &selection {
        ZarrBandSelection::Single(_) => {
            crate::stats::auto_rescale::resolve_zarr_rescale(
                engine,
                &store,
                &hierarchy,
                &sel_var,
                q.group.as_deref(),
                q.variable.as_deref(),
                selection.single_band_idx(),
                &mut q_res.rescale,
                q.expression.as_deref(),
                q.algorithm.as_deref(),
                q.threshold,
                q.unscale,
                q.nodata,
                &validator,
            )
            .await?
        }
        ZarrBandSelection::Temporal(_) => {
            if q.rescale.as_ref().is_some_and(|r| r.is_percentile()) {
                return Err(ZarrError::InvalidSelection {
                    detail: "rescale=auto / percentile rescale is not supported with temporal_op".into(),
                });
            }
            None
        }
    };
    let q = &q_res;

    let (out_w, out_h) = dims.unwrap_or((256, 256));
    let dst_epsg = q.dst_crs.or(q.coord_crs).unwrap_or(4326);
    let dst_crs = CrsModel::from_epsg(dst_epsg).map_err(|e| ZarrError::UnsupportedCrs {
        crs: format!("EPSG:{dst_epsg}"),
        detail: e.to_string(),
    })?;
    let dst_bounds = if q.coord_crs == Some(dst_epsg) {
        mask.raw_bbox
    } else if dst_crs.is_wgs84_degrees() {
        wgs_bbox
    } else if let Some(b) = mask.bbox_in_crs(&dst_crs) {
        b
    } else {
        super::super::geo::reproject_wgs84_bounds(wgs_bbox, &dst_crs).map_err(|e| {
            ZarrError::InvalidSelection {
                detail: e.to_string(),
            }
        })?
    };
    let ifd_w = sel_var.meta.shape[sel_var.dims.x_axis] as u32;
    let ifd_h = sel_var.meta.shape[sel_var.dims.y_axis] as u32;
    let crs_to_pixel = geo.affine.invert().ok_or_else(|| ZarrError::IrregularGrid {
        dim: geo.x_dim.clone(),
        index: 0,
        detail: "singular affine transform".into(),
    })?;

    let [min_x, min_y, max_x, max_y] = dst_bounds;
    let step_x = (max_x - min_x) / (out_w as f64);
    let step_y = (max_y - min_y) / (out_h as f64);
    let same_3857 =
        matches!(dst_crs, CrsModel::Epsg3857) && matches!(geo.crs.model, CrsModel::Epsg3857);
    let same_geo = dst_crs.is_wgs84_degrees() && geo.crs.model.is_wgs84_degrees();
    let n_px = (out_w as usize) * (out_h as usize);
    let mut u_coords = vec![f32::NAN; n_px];
    let mut v_coords = vec![f32::NAN; n_px];
    let mut min_u = f32::INFINITY;
    let mut max_u = f32::NEG_INFINITY;
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    let mut any_in = false;
    let fw = ifd_w as f32;
    let fh = ifd_h as f32;

    for py in 0..out_h as usize {
        let dy = max_y - (py as f64 + 0.5) * step_y;
        let row_off = py * (out_w as usize);
        for px in 0..out_w as usize {
            let dx = min_x + (px as f64 + 0.5) * step_x;
            let (sx, sy) = if same_3857 || same_geo {
                (dx, dy)
            } else {
                let (lon, lat) = dst_crs.to_lonlat_deg(dx, dy);
                if !lon.is_finite() || !lat.is_finite() {
                    continue;
                }
                geo.crs.model.from_lonlat_deg(lon, lat)
            };
            if sx.is_finite() && sy.is_finite() {
                let (col, row) = crs_to_pixel.forward(sx, sy);
                let uu = (col - 0.5) as f32;
                let vv = (row - 0.5) as f32;
                u_coords[row_off + px] = uu;
                v_coords[row_off + px] = vv;
                if uu >= -1.0 && uu <= fw && vv >= -1.0 && vv <= fh {
                    any_in = true;
                    min_u = min_u.min(uu);
                    max_u = max_u.max(uu);
                    min_v = min_v.min(vv);
                    max_v = max_v.max(vv);
                }
            }
        }
    }
    if !any_in {
        return Err(ZarrError::NotFound {
            key: "GeoJSON feature does not intersect Zarr dataset bounds".into(),
        });
    }

    let pad = 2u32;
    let wx0 = (min_u.floor().max(0.0) as u32).saturating_sub(pad);
    let wy0 = (min_v.floor().max(0.0) as u32).saturating_sub(pad);
    let wx1 = ((max_u.ceil().max(0.0) as u32) + 1 + pad).min(ifd_w);
    let wy1 = ((max_v.ceil().max(0.0) as u32) + 1 + pad).min(ifd_h);

    let caps = ZarrCaps::from_env();
    let wb = read_zarr_window_for_query(
        &store,
        &sel_var,
        &selection,
        wx0,
        wy0,
        wx1,
        wy1,
        16,
        &caps,
        q,
    )
    .await?;
    let refs = wb.block_refs();
    let src = configure_band_source(&wb, &refs, q, &selection);

    let mode = q.resample_mode();
    let poly_mask = if q.shape_mask {
        Some(mask.rasterize_all_touched(out_w as usize, out_h as usize, dst_bounds, &dst_crs))
    } else {
        None
    };
    let mut plane = vec![f32::NAN; n_px];
    for i in 0..n_px {
        let keep = poly_mask.as_ref().is_none_or(|pm| pm[i]);
        if keep && u_coords[i].is_finite() && v_coords[i].is_finite() {
            plane[i] = sample_general(&src, u_coords[i], v_coords[i], mode);
        }
    }

    let (fmt, content_type) = parse_output_format(ext, q.format.as_deref());
    let encoded = encode_zarr_plane(&plane, out_w, out_h, dst_bounds, dst_epsg, q, &spec, fmt);
    let mut resp = Response::builder()
        .status(StatusCode::OK)
        .header(CONTENT_TYPE, HeaderValue::from_static(content_type))
        .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
        .body(Full::new(encoded))
        .unwrap();
    super::super::attach_geo_headers(&mut resp, dst_bounds, Some(dst_epsg), false);
    Ok(resp)
}
