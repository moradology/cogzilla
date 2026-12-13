//! Thin HTTP handlers for chunk-amortized `GET /zarr/timeseries/{lon},{lat}` and
//! `POST /zarr/timeseries` (#797), delegating execution and formatting to `cogzilla_tiler::zarr`.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_tiler::CrsModel;
use cogzilla_tiler::ZarrStore;
use cogzilla_tiler::zarr::{
    TimeseriesOutput, build_timeseries_plan, is_points_geojson, parse_lon_lat_pair,
    run_batch_points_timeseries, run_point_timeseries, run_zones_timeseries,
};
use http_body_util::Full;
use hyper::Response;
use hyper::header::{ACCESS_CONTROL_ALLOW_ORIGIN, CONTENT_TYPE, HeaderValue};
use serde_json::Value;

use crate::engine::TileEngine;
use cogzilla_tiler::TilerError;
use cogzilla_tiler::point_batch::{PointResample, normalize_batch_coords};

use super::query::{ZarrQuery, open_zarr_reader, resolve_temporal_axis_and_slices};

fn validate_timeseries_query(q: &ZarrQuery) -> Result<(), TilerError> {
    if q.zp.temporal_op.is_some() {
        return Err(TilerError::BadRequest(
            "parameter 'temporal_op' is not supported on /zarr/timeseries (returns full per-timestep series)".into(),
        ));
    }
    if q.zp.trend_unit.is_some() {
        return Err(TilerError::BadRequest(
            "parameter 'trend_unit' is not supported on /zarr/timeseries".into(),
        ));
    }
    Ok(())
}

fn timeseries_output_to_resp(out: TimeseriesOutput) -> super::super::Resp {
    let (body, ct) = match out {
        TimeseriesOutput::Json { body, content_type } => (
            super::super::RespBody::Full(Full::new(Bytes::from(body.to_string()))),
            content_type,
        ),
        TimeseriesOutput::Ndjson(byte_stream) => (
            super::super::RespBody::Stream(
                super::super::StreamBody::new(byte_stream).with_ignore_rtt(),
            ),
            "application/x-ndjson",
        ),
    };
    let mut resp = Response::new(body);
    resp.headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static(ct));
    resp.headers_mut()
        .insert(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
    resp
}

/// `GET /zarr/timeseries/{lon},{lat}`
pub(super) async fn handle_get_timeseries_point(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    coords: &str,
    accept_hdr: Option<&str>,
) -> Result<super::super::Resp, TilerError> {
    validate_timeseries_query(q)?;
    let ndjson =
        super::super::statistics::wants_ndjson(accept_hdr, q.common.format_param.as_deref());
    let (px, py) = parse_lon_lat_pair(coords, "/zarr/timeseries/{lon},{lat}")?;
    let mode = PointResample::from_mode(q.zp.resample)?;

    let reader = open_zarr_reader(engine, q, false, true).await?;
    let sel_var = reader.asset.selected_variable();
    let group = reader.group()?;
    let resolved = resolve_temporal_axis_and_slices(
        &reader.asset.store,
        &reader.hierarchy,
        &group,
        &sel_var,
        q,
        false,
    )
    .await?;
    let plan = build_timeseries_plan(
        sel_var.meta,
        &sel_var.dims,
        &resolved,
        q.common.nodata,
        q.common.unscale,
    )?;
    let store_arc: Arc<dyn ZarrStore> = Arc::new(reader.asset.store.clone());
    let out = run_point_timeseries(
        Arc::clone(&engine.tiler.zarr_caches),
        store_arc,
        &sel_var,
        &reader.asset.geo,
        plan,
        resolved.time_dim_name,
        resolved.time_labels,
        resolved.raw_slices.len(),
        px,
        py,
        q.coord_crs,
        mode,
        ndjson,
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
) -> Result<super::super::Resp, TilerError> {
    validate_timeseries_query(q)?;
    let ndjson =
        super::super::statistics::wants_ndjson(accept_hdr, q.common.format_param.as_deref());
    if body_bytes.is_empty() {
        return Err(TilerError::BadRequest(
            "expected JSON body with GeoJSON Point/MultiPoint/Polygon/MultiPolygon/Feature/FeatureCollection or {\"coordinates\": [...]}".into(),
        ));
    }
    let body_json: Value = serde_json::from_slice(&body_bytes)
        .map_err(|e| TilerError::BadRequest(format!("invalid JSON body: {e}")))?;

    let reader = open_zarr_reader(engine, q, false, true).await?;
    let sel_var = reader.asset.selected_variable();
    let group = reader.group()?;
    let resolved = resolve_temporal_axis_and_slices(
        &reader.asset.store,
        &reader.hierarchy,
        &group,
        &sel_var,
        q,
        false,
    )
    .await?;
    let coord_crs_model = q
        .coord_crs
        .map(|code| {
            CrsModel::from_epsg(u32::from(code)).map_err(|e| {
                TilerError::BadRequest(format!("unsupported coord_crs EPSG:{code}: {e}"))
            })
        })
        .transpose()?;
    let plan = build_timeseries_plan(
        sel_var.meta,
        &sel_var.dims,
        &resolved,
        q.common.nodata,
        q.common.unscale,
    )?;
    let store_arc: Arc<dyn ZarrStore> = Arc::new(reader.asset.store.clone());

    let out = if is_points_geojson(&body_json) {
        let mode = PointResample::from_mode(q.zp.resample)?;
        let (raw_coords, body_crs) = super::super::analytics::parse_points_body(&body_bytes)?;
        let lonlat_pts = normalize_batch_coords(
            &raw_coords,
            coord_crs_model.or(body_crs).as_ref(),
            crate::config::Config::global().max_batch_points,
        )?;
        run_batch_points_timeseries(
            Arc::clone(&engine.tiler.zarr_caches),
            store_arc,
            &sel_var,
            &reader.asset.geo,
            plan,
            resolved.time_dim_name,
            resolved.time_labels,
            resolved.raw_slices.len(),
            raw_coords,
            &lonlat_pts,
            mode,
            ndjson,
        )
        .await?
    } else {
        run_zones_timeseries(
            Arc::clone(&engine.tiler.zarr_caches),
            store_arc,
            &sel_var,
            &reader.asset.geo,
            coord_crs_model.as_ref(),
            plan,
            resolved.time_dim_name,
            resolved.time_labels,
            resolved.raw_slices.len(),
            body_json,
            q.area_weighted,
            q.common.return_geometry,
            ndjson,
        )
        .await?
    };
    Ok(timeseries_output_to_resp(out))
}
