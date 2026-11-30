//! Thin HTTP handlers for chunk-amortized `GET /zarr/timeseries/{lon},{lat}` and
//! `POST /zarr/timeseries` (#797), delegating execution and formatting to `cogzilla_tiler::zarr`.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_proj::CrsModel;
use cogzilla_tiler::zarr::{
    TimeseriesOutput, build_timeseries_plan, is_points_geojson, parse_lon_lat_pair,
    run_batch_points_timeseries, run_point_timeseries, run_zones_timeseries,
};
use cogzilla_zarr::ZarrStore;
use http_body_util::Full;
use hyper::header::{ACCESS_CONTROL_ALLOW_ORIGIN, CONTENT_TYPE, HeaderValue};
use hyper::{Response, StatusCode};
use serde_json::Value;

use crate::engine::{EngineError, TileEngine};
use cogzilla_tiler::point_batch::{PointResample, normalize_batch_coords};

use super::query::{ZarrQuery, open_zarr_ctx, resolve_temporal_axis_and_slices};
use super::{server_zarr_caches, zarr_err_to_engine_err};

fn validate_timeseries_query(q: &ZarrQuery) -> Result<(), EngineError> {
    if q.zp.temporal_op.is_some() {
        return Err(EngineError::BadRequest(
            "parameter 'temporal_op' is not supported on /zarr/timeseries (returns full per-timestep series)".into(),
        ));
    }
    if q.zp.trend_unit.is_some() {
        return Err(EngineError::BadRequest(
            "parameter 'trend_unit' is not supported on /zarr/timeseries".into(),
        ));
    }
    Ok(())
}

fn timeseries_output_to_resp(out: TimeseriesOutput) -> super::super::Resp {
    match out {
        TimeseriesOutput::Json { body, content_type } => Response::builder()
            .status(StatusCode::OK)
            .header(CONTENT_TYPE, HeaderValue::from_static(content_type))
            .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
            .body(super::super::RespBody::Full(Full::new(Bytes::from(body.to_string()))))
            .unwrap(),
        TimeseriesOutput::Ndjson(byte_stream) => Response::builder()
            .status(StatusCode::OK)
            .header(CONTENT_TYPE, HeaderValue::from_static("application/x-ndjson"))
            .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
            .body(super::super::RespBody::Stream(
                super::super::StreamBody::new(byte_stream).with_ignore_rtt(),
            ))
            .unwrap(),
    }
}

/// `GET /zarr/timeseries/{lon},{lat}`
pub(super) async fn handle_get_timeseries_point(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    coords: &str,
    accept_hdr: Option<&str>,
) -> Result<super::super::Resp, EngineError> {
    validate_timeseries_query(q)?;
    let ndjson = super::super::statistics::wants_ndjson(accept_hdr, q.common.format_param.as_deref());
    let (px, py) = parse_lon_lat_pair(coords, "/zarr/timeseries/{lon},{lat}").map_err(zarr_err_to_engine_err)?;
    let mode = PointResample::from_mode(q.zp.resample)?;

    let ctx = open_zarr_ctx(&engine.store, q, true).await.map_err(zarr_err_to_engine_err)?;
    let (store, hierarchy, geo, group_path) = (ctx.store, ctx.hierarchy, ctx.geo, ctx.group_path);
    let sel_var = cogzilla_zarr::select_variable(&hierarchy, group_path.as_deref(), q.zp.variable.as_deref())
        .map_err(zarr_err_to_engine_err)?;
    let group = hierarchy.group(group_path.as_deref()).map_err(zarr_err_to_engine_err)?;
    let resolved = resolve_temporal_axis_and_slices(&store, &hierarchy, &group, &sel_var, q, false)
        .await
        .map_err(zarr_err_to_engine_err)?;
    let plan = build_timeseries_plan(sel_var.meta, &sel_var.dims, &resolved, q.common.nodata, q.common.unscale)
        .map_err(zarr_err_to_engine_err)?;
    let store_arc: Arc<dyn ZarrStore> = Arc::new(store);
    let out = run_point_timeseries(
        Arc::clone(server_zarr_caches()), store_arc, &sel_var, &geo, plan,
        resolved.time_dim_name, resolved.time_labels, resolved.raw_slices.len(),
        px, py, q.coord_crs, mode, ndjson,
    )
    .await?;
    Ok(timeseries_output_to_resp(out))
}

/// `POST /zarr/timeseries`
pub(super) async fn handle_post_timeseries(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    accept_hdr: Option<&str>,
    body_bytes: Bytes,
) -> Result<super::super::Resp, EngineError> {
    validate_timeseries_query(q)?;
    let ndjson = super::super::statistics::wants_ndjson(accept_hdr, q.common.format_param.as_deref());
    if body_bytes.is_empty() {
        return Err(EngineError::BadRequest(
            "expected JSON body with GeoJSON Point/MultiPoint/Polygon/MultiPolygon/Feature/FeatureCollection or {\"coordinates\": [...]}".into(),
        ));
    }
    let body_json: Value = serde_json::from_slice(&body_bytes)
        .map_err(|e| EngineError::BadRequest(format!("invalid JSON body: {e}")))?;

    let ctx = open_zarr_ctx(&engine.store, q, true).await.map_err(zarr_err_to_engine_err)?;
    let (store, hierarchy, geo, group_path) = (ctx.store, ctx.hierarchy, ctx.geo, ctx.group_path);
    let sel_var = cogzilla_zarr::select_variable(&hierarchy, group_path.as_deref(), q.zp.variable.as_deref())
        .map_err(zarr_err_to_engine_err)?;
    let group = hierarchy.group(group_path.as_deref()).map_err(zarr_err_to_engine_err)?;
    let resolved = resolve_temporal_axis_and_slices(&store, &hierarchy, &group, &sel_var, q, false)
        .await
        .map_err(zarr_err_to_engine_err)?;
    let coord_crs_model = q
        .coord_crs
        .map(|code| {
            CrsModel::from_epsg(code)
                .map_err(|e| EngineError::BadRequest(format!("unsupported coord_crs EPSG:{code}: {e}")))
        })
        .transpose()?;
    let plan = build_timeseries_plan(sel_var.meta, &sel_var.dims, &resolved, q.common.nodata, q.common.unscale)
        .map_err(zarr_err_to_engine_err)?;
    let store_arc: Arc<dyn ZarrStore> = Arc::new(store);

    let out = if is_points_geojson(&body_json) {
        let mode = PointResample::from_mode(q.zp.resample)?;
        let (raw_coords, body_crs) = super::super::analytics::parse_points_body(&body_bytes)?;
        let lonlat_pts = normalize_batch_coords(
            &raw_coords, coord_crs_model.or(body_crs).as_ref(),
            crate::config::Config::global().max_batch_points,
        )?;
        run_batch_points_timeseries(
            Arc::clone(server_zarr_caches()), store_arc, &sel_var, &geo, plan,
            resolved.time_dim_name, resolved.time_labels, resolved.raw_slices.len(),
            raw_coords, &lonlat_pts, mode, ndjson,
        )
        .await?
    } else {
        run_zones_timeseries(
            Arc::clone(server_zarr_caches()), store_arc, &sel_var, &geo,
            coord_crs_model.as_ref(), plan, resolved.time_dim_name, resolved.time_labels,
            resolved.raw_slices.len(), body_json, q.area_weighted, q.common.return_geometry, ndjson,
        )
        .await?
    };
    Ok(timeseries_output_to_resp(out))
}
