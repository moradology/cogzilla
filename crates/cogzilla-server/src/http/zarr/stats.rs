//! Thin HTTP handlers for `/zarr/statistics` (GET/POST), `/zarr/points`, `/zarr/profile`,
//! and `/zarr/feature` (POST).

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_proj::CrsModel;
use cogzilla_tiler::zarr::ZarrBandSelection;
use cogzilla_zarr::{ArrayMeta, ArrangedDims, SelectedVariable, ZarrError, ZarrGeo, select_variable};
use http_body_util::Full;
use hyper::header::{ACCESS_CONTROL_ALLOW_ORIGIN, CONTENT_TYPE, HeaderValue};
use hyper::{Method, Response, StatusCode};
use serde_json::{Value, json};

use crate::engine::{EngineError, TileEngine};
// Keep transitional `crate::stats` re-exports live without editing `src/stats.rs` outside owned paths.
#[allow(unused_imports)]
use crate::stats::{PolygonMask, compute_f64_band_stats as _, gpu_band_stats_to_json as _};

use super::query::{
    ZarrQuery, open_store_and_hierarchy, parse_output_format, resolve_zarr_selection,
    zarr_render_spec_from_query,
};
use super::render::{render_zarr_coords_to_bytes, resolve_zarr_auto_rescale};
use super::routes::json_ok;
use super::{ServerZarrStore, resolve_geo_cached, server_zarr_caches, zarr_err_to_engine_err};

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

pub(super) async fn handle_statistics(
    engine: &Arc<TileEngine>,
    method: &Method,
    q: &ZarrQuery,
    accept_hdr: Option<&str>,
    body_bytes: Bytes,
) -> Result<super::super::Resp, EngineError> {
    let ndjson = super::super::statistics::wants_ndjson(accept_hdr, q.format.as_deref());
    super::super::statistics::reject_zones_url_with_body(q.zones_url.as_deref(), &body_bytes)?;

    let (store, hierarchy, validator) = open_store_and_hierarchy(&engine.store, q)
        .await
        .map_err(zarr_err_to_engine_err)?;
    let eff_group = cogzilla_tiler::zarr::resolve_default_multiscale_group(
        &hierarchy,
        q.group.as_deref(),
        q.variable.as_deref(),
    );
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
    let opts = q
        .stats_opts
        .as_ref()
        .map_err(|detail| EngineError::BadRequest(detail.clone()))?;

    if let Some(zones_url) = q.zones_url.as_deref() {
        let geo = resolve_geo_cached(
            q.url.as_deref(),
            &validator,
            &store,
            &group,
            eff_group.as_deref(),
            &sel_var.name,
            sel_var.meta,
        )
        .await
        .map_err(zarr_err_to_engine_err)?;
        let ds_bounds = geo.wgs84_bounds();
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
        let engine_c = Arc::clone(engine);
        return super::super::statistics::execute_zones_statistics(
            engine,
            zones_url,
            q.id_field.as_deref(),
            q.columns.as_deref(),
            q.return_geometry,
            coord_crs_model.as_ref(),
            Some(ds_bounds),
            q.bbox_param,
            q.bbox_crs.as_ref().map(|(c, _)| c),
            ndjson,
            move |mask, _| {
                let engine_i = Arc::clone(&engine_c);
                let store_c = Arc::clone(&store);
                let var_c = Arc::clone(&owned_var);
                let geo_c = geo.clone();
                let sel_i = Arc::clone(&sel_c);
                let q_c = q_owned.clone();
                async move {
                    let sv = var_c.as_selected();
                    let st = compute_zarr_mask_stats(
                        &engine_i,
                        &store_c,
                        &sv,
                        &geo_c,
                        &sel_i,
                        &mask,
                        &q_c,
                        true,
                        engine_i.gpu.as_deref().and_then(|g| g.temporal_cube_gpu()),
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
        let body = cogzilla_tiler::zarr::compute_zarr_whole_stats_json(
            engine.gpu.as_deref(),
            Some(&engine.stats),
            server_zarr_caches(),
            q.url.as_deref().unwrap_or(""),
            &validator,
            &store,
            &sel_var,
            &selection,
            q.unscale,
            q.nodata,
            opts,
        )
        .await
        .map_err(zarr_err_to_engine_err)?;
        return Ok(super::super::plain_resp(
            StatusCode::OK,
            Bytes::from(body.to_string()),
            "application/json",
        ));
    }

    let geo = resolve_geo_cached(
        q.url.as_deref(),
        &validator,
        &store,
        &group,
        eff_group.as_deref(),
        &sel_var.name,
        sel_var.meta,
    )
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
        let engine_c = Arc::clone(engine);
        super::super::run_feature_collection_stats(
            &mut geojson,
            coord_crs_model.as_ref(),
            move |mask, _| {
                let engine_i = Arc::clone(&engine_c);
                let store_c = Arc::clone(&store);
                let var_c = Arc::clone(&owned_var);
                let geo_c = geo.clone();
                let sel_i = Arc::clone(&sel_c);
                let q_c = q_owned.clone();
                async move {
                    let sv = var_c.as_selected();
                    let st = compute_zarr_mask_stats(
                        &engine_i,
                        &store_c,
                        &sv,
                        &geo_c,
                        &sel_i,
                        &mask,
                        &q_c,
                        true,
                        engine_i.gpu.as_deref().and_then(|g| g.temporal_cube_gpu()),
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
        engine,
        &store,
        &sel_var,
        &geo,
        &selection,
        &mask,
        q,
        false,
        engine.gpu.as_deref().and_then(|g| g.temporal_cube_gpu()),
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
    let (store, hierarchy, validator) = open_store_and_hierarchy(io, q).await?;
    let eff_group = cogzilla_tiler::zarr::resolve_default_multiscale_group(
        &hierarchy,
        q.group.as_deref(),
        q.variable.as_deref(),
    );
    let sel_var = select_variable(&hierarchy, eff_group.as_deref(), q.variable.as_deref())?;
    let group = hierarchy.group(eff_group.as_deref())?;
    let geo = resolve_geo_cached(
        q.url.as_deref(),
        &validator,
        &store,
        &group,
        eff_group.as_deref(),
        &sel_var.name,
        sel_var.meta,
    )
    .await?;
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
        EngineError::NotFound(k) => ZarrError::NotFound { key: k },
        other => ZarrError::InvalidSelection {
            detail: other.to_string(),
        },
    })?;
    Ok(json_ok(&doc, "application/json"))
}

pub(super) async fn handle_post_profile(
    io: &Arc<cogzilla_io::CogStore>,
    q: &ZarrQuery,
    raw_query: &str,
    body: Bytes,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let (store, hierarchy, validator) = open_store_and_hierarchy(io, q).await?;
    let eff_group = cogzilla_tiler::zarr::resolve_default_multiscale_group(
        &hierarchy,
        q.group.as_deref(),
        q.variable.as_deref(),
    );
    let sel_var = select_variable(&hierarchy, eff_group.as_deref(), q.variable.as_deref())?;
    let group = hierarchy.group(eff_group.as_deref())?;
    let geo = resolve_geo_cached(
        q.url.as_deref(),
        &validator,
        &store,
        &group,
        eff_group.as_deref(),
        &sel_var.name,
        sel_var.meta,
    )
    .await?;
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

    let map_engine_err = |e: EngineError| match e {
        EngineError::NotFound(k) => ZarrError::NotFound { key: k },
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
        && let Some(lvl) = cogzilla_tiler::profile::select_zarr_profile_level(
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
        && let Ok(lvl_geo) = resolve_geo_cached(
            q.url.as_deref(),
            &validator,
            &store,
            &lvl_group,
            Some(&lvl.group_path),
            &lvl_var.name,
            lvl_var.meta,
        )
        .await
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

    Ok(json_ok(&doc, "application/json"))
}

#[allow(clippy::too_many_arguments)]
async fn compute_zarr_mask_stats(
    engine: &TileEngine,
    store: &ServerZarrStore,
    sel_var: &SelectedVariable<'_>,
    geo: &ZarrGeo,
    selection: &ZarrBandSelection,
    mask: &PolygonMask,
    q: &ZarrQuery,
    empty_if_outside: bool,
    gpu: Option<&dyn cogzilla_zarr::TemporalCubeGpu>,
) -> Result<Value, ZarrError> {
    let opts = q
        .stats_opts
        .as_ref()
        .map_err(|detail| ZarrError::InvalidSelection {
            detail: detail.clone(),
        })?;
    cogzilla_tiler::zarr::zonal::compute_zarr_mask_stats(
        engine.gpu.as_deref(),
        Some(&engine.stats),
        server_zarr_caches(),
        store,
        sel_var,
        geo,
        selection,
        mask,
        q.area_weighted,
        q.unscale,
        q.nodata,
        opts,
        empty_if_outside,
        gpu,
    )
    .await
}

pub(super) async fn handle_post_feature(
    engine: &Arc<TileEngine>,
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

    let _spec = zarr_render_spec_from_query(q)?;
    let (store, hierarchy, validator) = open_store_and_hierarchy(&engine.store, q).await?;
    let sel_var = select_variable(&hierarchy, q.group.as_deref(), q.variable.as_deref())?;
    let group = hierarchy.group(q.group.as_deref())?;
    let geo = resolve_geo_cached(
        q.url.as_deref(),
        &validator,
        &store,
        &group,
        q.group.as_deref(),
        &sel_var.name,
        sel_var.meta,
    )
    .await?;
    let selection = resolve_zarr_selection(&store, &hierarchy, &group, &sel_var, q).await?;
    let (q_res, _) =
        resolve_zarr_auto_rescale(engine, &store, &hierarchy, &sel_var, &selection, q, &validator)
            .await?;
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
    let (fmt, content_type) = parse_output_format(ext, q.format.as_deref());
    let encoded = render_zarr_coords_to_bytes(
        engine,
        q.url.as_deref().unwrap_or(""),
        &validator,
        &store,
        &sel_var,
        &geo,
        &selection,
        &dst_crs,
        dst_bounds,
        dst_epsg,
        out_w,
        out_h,
        q.shape_mask.then_some(&mask),
        q,
        fmt,
    )
    .await?;
    let mut resp = Response::builder()
        .status(StatusCode::OK)
        .header(CONTENT_TYPE, HeaderValue::from_static(content_type))
        .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
        .body(Full::new(encoded))
        .unwrap();
    super::super::attach_geo_headers(&mut resp, dst_bounds, Some(dst_epsg), false);
    Ok(resp)
}
