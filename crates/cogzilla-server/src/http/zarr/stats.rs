//! Thin HTTP handlers for `/zarr/statistics` (GET/POST), `/zarr/points`, `/zarr/profile`,
//! and `/zarr/feature` (POST), backed by [`ZarrReader`](cogzilla_tiler::ZarrReader) (`DatasetReader`).

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_proj::CrsModel;
use cogzilla_tiler::DatasetReader;
use cogzilla_tiler::zarr::{
    ZarrBandSelection, resolve_zarr_feature_bounds, resolve_zarr_profile_target,
    wrap_feature_statistics,
};
use cogzilla_zarr::ZarrError;
use http_body_util::Full;
use hyper::header::{ACCESS_CONTROL_ALLOW_ORIGIN, CONTENT_TYPE, HeaderValue};
use hyper::{Method, Response, StatusCode};
use serde_json::Value;

use crate::engine::{EngineError, TileEngine};
use crate::stats::PolygonMask;

use super::query::{
    ZarrQuery, open_zarr_reader, parse_output_format, zarr_render_spec_from_query,
};
use super::render::{render_zarr_via_reader, resolve_zarr_auto_rescale};
use super::routes::json_ok;
use super::{ServerZarrReader, server_zarr_caches};

fn parse_coord_crs_opt(code: Option<u16>) -> Result<Option<CrsModel>, ZarrError> {
    code.map(|c| {
        CrsModel::from_epsg(c).map_err(|e| ZarrError::UnsupportedCrs {
            crs: format!("EPSG:{c}"),
            detail: e.to_string(),
        })
    })
    .transpose()
}

#[derive(Clone)]
struct ZarrMaskRunner {
    reader: Arc<ServerZarrReader>,
    q: ZarrQuery,
}

impl ZarrMaskRunner {
    async fn run(self, mask: Arc<PolygonMask>) -> Result<Value, EngineError> {
        let opts = self
            .q
            .stats_opts
            .as_ref()
            .map_err(|d| ZarrError::InvalidSelection { detail: d.clone() })?;
        Ok(self
            .reader
            .mask_statistics_json(
                &mask,
                self.q.area_weighted,
                self.q.common.unscale,
                self.q.common.nodata,
                opts,
                true,
            )
            .await?)
    }
}

pub(super) async fn handle_statistics(
    engine: &Arc<TileEngine>,
    method: &Method,
    q: &ZarrQuery,
    accept_hdr: Option<&str>,
    body_bytes: Bytes,
) -> Result<super::super::Resp, EngineError> {
    let ndjson = super::super::statistics::wants_ndjson(accept_hdr, q.common.format_param.as_deref());
    super::super::statistics::reject_zones_url_with_body(q.common.zones_url.as_deref(), &body_bytes)?;

    let reader = open_zarr_reader(&engine.store, Some(engine), q, true, true).await?;
    let opts = q.stats_opts.as_ref().map_err(|d| EngineError::BadRequest(d.clone()))?;

    if q.common.zones_url.is_none() && (*method == Method::GET || body_bytes.is_empty()) {
        let body = reader
            .whole_statistics_json(q.common.unscale, q.common.nodata, opts)
            .await?;
        return Ok(super::super::plain_resp(StatusCode::OK, Bytes::from(body.to_string()), "application/json"));
    }

    let coord_crs_model = parse_coord_crs_opt(q.coord_crs)?;

    if let Some(zones_url) = q.common.zones_url.as_deref() {
        let ds_bounds = reader.info().bounds_wgs84;
        let runner = ZarrMaskRunner {
            reader: Arc::clone(&reader),
            q: q.clone(),
        };
        return super::super::statistics::execute_zones_statistics(
            engine, zones_url, q.common.id_field.as_deref(), q.common.columns.as_deref(),
            q.common.return_geometry, coord_crs_model.as_ref(), Some(ds_bounds),
            q.common.bbox_param, q.common.bbox_crs.as_ref().map(|(c, _)| c), ndjson,
            move |mask, _| {
                let r = runner.clone();
                async move { Ok((r.run(mask).await?, Vec::new())) }
            },
        )
        .await;
    }

    let mut geojson: Value = serde_json::from_slice(&body_bytes)
        .map_err(|e| EngineError::BadRequest(format!("invalid GeoJSON: {e}")))?;
    if geojson.get("type").and_then(Value::as_str) == Some("FeatureCollection") {
        let runner = ZarrMaskRunner {
            reader: Arc::clone(&reader),
            q: q.clone(),
        };
        super::super::run_feature_collection_stats(
            &mut geojson,
            coord_crs_model.as_ref(),
            move |mask, _| {
                let r = runner.clone();
                async move { Ok((r.run(mask).await?, ())) }
            },
        )
        .await?;
        return Ok(super::super::statistics::format_statistics_response(
            geojson, q.common.return_geometry, ndjson, None,
        ));
    }

    let (mask, _) = PolygonMask::from_geojson_in_crs(&geojson, coord_crs_model.as_ref())?;
    let stats = reader
        .mask_statistics_json(&mask, q.area_weighted, q.common.unscale, q.common.nodata, opts, false)
        .await?;
    Ok(super::super::statistics::format_statistics_response(
        wrap_feature_statistics(geojson, stats), q.common.return_geometry, ndjson, None,
    ))
}

pub(super) async fn handle_post_points(
    io: &Arc<cogzilla_io::CogStore>,
    q: &ZarrQuery,
    body: Bytes,
) -> Result<super::super::Resp, EngineError> {
    let reader = open_zarr_reader(io, None, q, true, true).await?;
    let band_idx = match &reader.selection {
        sel @ ZarrBandSelection::Single(_) => sel.single_band_idx(),
        ZarrBandSelection::Temporal(_) => {
            return Err(ZarrError::InvalidSelection {
                detail: "temporal reducers are not supported on POST /zarr/points".into(),
            }
            .into());
        }
    };
    let coord_crs_model = parse_coord_crs_opt(q.coord_crs)?;
    let doc = super::super::analytics::handle_zarr_points_from_parts(
        &reader.asset.store, &reader.asset.store_prefix, &reader.asset.meta,
        reader.asset.dims.x_axis, reader.asset.dims.y_axis, &reader.asset.geo, band_idx,
        coord_crs_model.as_ref(), q.zp.resample, q.common.unscale, q.common.nodata,
        q.common.expr_raw.as_deref(), &body,
    )
    .await?;
    Ok(json_ok(&doc, "application/json").map(super::super::RespBody::Full))
}

pub(super) async fn handle_post_profile(
    io: &Arc<cogzilla_io::CogStore>,
    q: &ZarrQuery,
    raw_query: &str,
    body: Bytes,
) -> Result<super::super::Resp, EngineError> {
    let reader = open_zarr_reader(io, None, q, true, true).await?;
    let band_idx = match &reader.selection {
        sel @ ZarrBandSelection::Single(_) => sel.single_band_idx(),
        ZarrBandSelection::Temporal(_) => {
            return Err(ZarrError::InvalidSelection {
                detail: "temporal reducers are not supported on POST /zarr/profile".into(),
            }
            .into());
        }
    };
    let sel_var = reader.asset.selected_variable();
    let coord_crs_model = parse_coord_crs_opt(q.coord_crs)?;
    let (prof, resample, ds_m) = super::super::analytics::prepare_zarr_profile(
        raw_query, q.zp.resample, q.resample_explicit(), coord_crs_model.as_ref(),
        &reader.asset.geo,
        reader.asset.meta.shape[reader.asset.dims.x_axis].min(u32::MAX as u64) as u32,
        reader.asset.meta.shape[reader.asset.dims.y_axis].min(u32::MAX as u64) as u32,
        &body,
    )?;
    let target = resolve_zarr_profile_target(
        server_zarr_caches(), q.url(), &reader.asset.validator, &reader.asset.store,
        &reader.hierarchy, q.zp.group.as_deref(), &sel_var, Arc::clone(&reader.asset.geo),
        band_idx, &q.zp.sel, q.zp.bidx, q.zp.decode_times, q.zp.temporal_op.as_deref(),
        q.zp.trend_unit.as_deref(), q.zp.threshold_explicit, ds_m,
    )
    .await;
    let doc = super::super::analytics::finish_zarr_profile(
        &reader.asset.store, &target.store_prefix, target.meta, target.x_axis, target.y_axis,
        &target.geo, target.band_idx, &prof, resample, q.common.unscale, q.common.nodata,
        q.common.expr_raw.as_deref(),
    )
    .await?;
    Ok(json_ok(&doc, "application/json").map(super::super::RespBody::Full))
}

pub(super) async fn handle_post_feature(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    dims: Option<(u32, u32)>,
    ext: Option<&str>,
    body: Bytes,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let geojson: Value = serde_json::from_slice(&body)?;
    let coord_crs_model = parse_coord_crs_opt(q.coord_crs)?;
    let (mask, wgs_bbox) = PolygonMask::from_geojson_in_crs(&geojson, coord_crs_model.as_ref())
        .map_err(|e| ZarrError::InvalidSelection { detail: e.to_string() })?;
    let _spec = zarr_render_spec_from_query(q)?;
    let reader = open_zarr_reader(&engine.store, Some(engine), q, true, false).await?;
    let (q_res, _) = resolve_zarr_auto_rescale(engine, &reader, q).await?;
    let (out_w, out_h) = dims.unwrap_or((256, 256));
    let (dst_crs, dst_epsg, dst_bounds) =
        resolve_zarr_feature_bounds(&mask, wgs_bbox, q_res.coord_crs, q_res.dst_crs)?;
    let (fmt, content_type) = parse_output_format(ext, q_res.common.format_param.as_deref());
    let encoded = render_zarr_via_reader(
        &reader, &dst_crs, dst_bounds, dst_epsg, out_w, out_h, q_res.shape_mask.then_some(&mask),
        &q_res, fmt, content_type,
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
