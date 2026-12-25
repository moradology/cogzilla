//! Thin HTTP handlers for `/zarr/statistics` (GET/POST), `/zarr/points`, `/zarr/profile`,
//! and `/zarr/feature` (POST), backed by [`ZarrReader`](cogzilla_tiler::ZarrReader) (`DatasetReader`).

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_tiler::CrsModel;
use cogzilla_tiler::DatasetReader;
use cogzilla_tiler::ZarrError;
use cogzilla_tiler::zarr::{
    ZarrBandSelection, compile_zarr_pointwise_expressions, resolve_zarr_feature_bounds,
    resolve_zarr_profile_target,
};
use http_body_util::Full;
use hyper::header::{ACCESS_CONTROL_ALLOW_ORIGIN, CONTENT_TYPE, HeaderValue};
use hyper::{Method, Response, StatusCode};
use serde_json::Value;

use crate::engine::TileEngine;
use crate::stats::{PolygonMask, StatsOptions};
use cogzilla_tiler::TilerError;

use super::ServerZarrReader;
use super::query::{
    ZarrQuery, check_complex_mode, open_zarr_reader, parse_output_format,
    resolve_zarr_band_selections, zarr_render_spec_from_query,
};
use super::render::{ZarrRenderGrid, render_zarr_via_reader, resolve_zarr_auto_rescale};
use crate::http::responses::json_ok;

fn parse_coord_crs_opt(code: Option<u16>) -> Result<Option<CrsModel>, ZarrError> {
    code.map(|c| {
        CrsModel::from_epsg(u32::from(c)).map_err(|e| ZarrError::UnsupportedCrs {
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
    opts: Arc<StatsOptions>,
    bands: Arc<Vec<(String, ZarrBandSelection)>>,
}

impl ZarrMaskRunner {
    async fn run(mut self, mask: Arc<PolygonMask>) -> Result<Value, TilerError> {
        cogzilla_tiler::zarr::zonal::apply_mask_max_size(
            &self.reader.asset.geo,
            &mask,
            Arc::make_mut(&mut self.opts),
            self.q.max_size(),
        );
        Ok(self
            .reader
            .mask_statistics_bands_json_with_complex_mode(
                &mask,
                self.q.area_weighted,
                self.q.common.unscale,
                self.q.common.nodata_scalar(),
                &self.opts,
                true,
                &self.bands,
                self.q.common.expr_raw.as_deref(),
                self.q.common.complex_mode,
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
) -> Result<super::super::Resp, TilerError> {
    if let Some(ref alg) = q.common.algorithm {
        return Err(TilerError::BadRequest(format!(
            "algorithm '{alg}' is not supported on /zarr/statistics"
        )));
    }
    check_complex_mode(q, "/zarr/statistics")?;
    if let Some(raw_expr) = q.common.expr_raw.as_deref() {
        let _ = compile_zarr_pointwise_expressions(raw_expr, usize::MAX)?;
    }
    let ndjson =
        super::super::statistics::wants_ndjson(accept_hdr, q.common.format_param.as_deref());
    super::super::statistics::reject_zones_url_with_body(
        q.common.zones_url.as_deref(),
        &body_bytes,
    )?;

    let reader = open_zarr_reader(engine, q, true, true).await?;
    let bands = Arc::new(resolve_zarr_band_selections(&reader, q)?);
    if let Some(raw_expr) = q.common.expr_raw.as_deref() {
        let _ = compile_zarr_pointwise_expressions(raw_expr, bands.len())?;
    }
    let mut opts = crate::http::ogc::build_stats_options(&q.common, false)?;

    if q.common.zones_url.is_none() && (*method == Method::GET || body_bytes.is_empty()) {
        let body = reader
            .whole_statistics_bands_json_with_complex_mode(
                q.common.unscale,
                q.common.nodata_scalar(),
                &opts,
                &bands,
                q.common.expr_raw.as_deref(),
                q.max_size(),
                q.common.complex_mode,
            )
            .await?;
        return Ok(crate::http::request_helpers::plain_resp(
            StatusCode::OK,
            Bytes::from(body.to_string()),
            "application/json",
        ));
    }

    let coord_crs_model = parse_coord_crs_opt(q.coord_crs)?;

    opts.dst_crs = parse_coord_crs_opt(q.dst_crs)?;
    let wgs84 = CrsModel::WGS84;
    let stats_dst_crs = opts.dst_crs.as_ref().unwrap_or(&wgs84);
    opts.resample = q
        .resample_for(&reader.asset.geo.crs.model, stats_dst_crs, false)
        .0;
    let ds_bounds = reader.info().bounds_wgs84;
    let runner = ZarrMaskRunner {
        reader: Arc::clone(&reader),
        q: q.clone(),
        opts: Arc::new(opts),
        bands,
    };
    let compute_for_mask = Arc::new(move |mask: Arc<PolygonMask>, _: [f64; 4]| {
        let r = runner.clone();
        async move { Ok((r.run(mask).await?, Vec::new())) }
    });
    super::super::statistics::dispatch_zones_or_geojson_stats(
        engine,
        &q.common,
        &body_bytes,
        coord_crs_model.as_ref(),
        Some(ds_bounds),
        ndjson,
        false,
        None,
        compute_for_mask,
    )
    .await
}

pub(super) async fn handle_post_points(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    body: Bytes,
) -> Result<super::super::Resp, TilerError> {
    if let Some(ref alg) = q.common.algorithm {
        return Err(TilerError::BadRequest(format!(
            "algorithm '{alg}' is not supported on POST /zarr/points"
        )));
    }
    check_complex_mode(q, "POST /zarr/points")?;
    let reader = open_zarr_reader(engine, q, true, true).await?;
    if matches!(reader.selection, ZarrBandSelection::Temporal(_)) {
        return Err(ZarrError::InvalidSelection {
            detail: "temporal reducers are not supported on POST /zarr/points".into(),
        }
        .into());
    }
    let selections = resolve_zarr_band_selections(&reader, q)?;
    let bands: Vec<(String, Option<u64>)> = selections
        .into_iter()
        .map(|(label, sel)| (label, sel.single_band_idx()))
        .collect();
    let coord_crs_model = parse_coord_crs_opt(q.coord_crs)?;
    let doc = super::super::analytics::handle_zarr_points_from_parts(
        &super::super::analytics::ZarrSampleSource {
            store: &reader.asset.store,
            array_prefix: &reader.asset.store_prefix,
            meta: &reader.asset.meta,
            x_axis: reader.asset.dims.x_axis,
            y_axis: reader.asset.dims.y_axis,
            geo: &reader.asset.geo,
            bands: &bands,
            complex_mode: q.common.complex_mode,
        },
        coord_crs_model.as_ref(),
        q.zp.resample,
        q.common.unscale,
        q.common.nodata,
        q.common.expr_raw.as_deref(),
        &body,
    )
    .await?;
    Ok(json_ok(&doc, "application/json"))
}

pub(super) async fn handle_post_profile(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    body: Bytes,
) -> Result<super::super::Resp, TilerError> {
    if let Some(ref alg) = q.common.algorithm {
        return Err(TilerError::BadRequest(format!(
            "algorithm '{alg}' is not supported on POST /zarr/profile"
        )));
    }
    check_complex_mode(q, "POST /zarr/profile")?;
    let reader = open_zarr_reader(engine, q, true, true).await?;
    let band_idx = match &reader.selection {
        sel @ ZarrBandSelection::Single(_) => sel.single_band_idx(),
        ZarrBandSelection::Temporal(_) => {
            return Err(ZarrError::InvalidSelection {
                detail: "temporal reducers are not supported on POST /zarr/profile".into(),
            }
            .into());
        }
    };
    let selections = resolve_zarr_band_selections(&reader, q)?;
    let sel_var = reader.asset.selected_variable();
    let coord_crs_model = parse_coord_crs_opt(q.coord_crs)?;
    let params = crate::api::parsing::profile_params_from_pairs(
        q.zp.profile_pairs
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str())),
        q.zp.resample,
        q.resample_explicit(),
    )?;
    let (prof, resample, ds_m) = super::super::analytics::prepare_zarr_profile(
        params,
        coord_crs_model.as_ref(),
        &reader.asset.geo,
        reader.asset.meta.shape[reader.asset.dims.x_axis].min(u32::MAX as u64) as u32,
        reader.asset.meta.shape[reader.asset.dims.y_axis].min(u32::MAX as u64) as u32,
        &body,
    )?;
    let target = resolve_zarr_profile_target(
        &engine.tiler.zarr_caches,
        q.url(),
        &reader.asset.revision,
        &reader.asset.store,
        &reader.hierarchy,
        q.zp.group.as_deref(),
        &sel_var,
        Arc::clone(&reader.asset.geo),
        band_idx,
        &q.common.zarr_sel,
        q.zp.bidx.first().map(|&b| b - 1),
        q.zp.decode_times,
        q.zp.temporal_op.as_deref(),
        q.zp.trend_unit.as_deref(),
        q.zp.threshold_explicit,
        ds_m,
    )
    .await;
    let bands: Vec<(String, Option<u64>)> = if selections.len() == 1 {
        vec![(selections[0].0.clone(), target.band_idx)]
    } else {
        selections
            .into_iter()
            .map(|(label, sel)| (label, sel.single_band_idx()))
            .collect()
    };
    let doc = super::super::analytics::finish_zarr_profile(
        &super::super::analytics::ZarrSampleSource {
            store: &reader.asset.store,
            array_prefix: &target.store_prefix,
            meta: target.meta,
            x_axis: target.x_axis,
            y_axis: target.y_axis,
            geo: &target.geo,
            bands: &bands,
            complex_mode: q.common.complex_mode,
        },
        &prof,
        resample,
        q.common.unscale,
        q.common.nodata,
        q.common.expr_raw.as_deref(),
    )
    .await?;
    Ok(json_ok(&doc, "application/json"))
}

pub(super) async fn handle_post_feature(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    dims: Option<(u32, u32)>,
    ext: Option<&str>,
    body: Bytes,
) -> Result<Response<Full<Bytes>>, TilerError> {
    q.validate_single_band_bidx()?;
    let geojson: Value = serde_json::from_slice(&body).map_err(ZarrError::from)?;
    let coord_crs_model = parse_coord_crs_opt(q.coord_crs)?;
    let (mask, wgs_bbox) = PolygonMask::from_geojson_in_crs(&geojson, coord_crs_model.as_ref())?;
    let spec = zarr_render_spec_from_query(q)?;
    let (fmt, content_type) = parse_output_format(ext, q)?;
    let reader = open_zarr_reader(engine, q, true, false).await?;
    let (mut opts, _) = resolve_zarr_auto_rescale(engine, &reader, q, &spec).await?;
    let (dst_crs, dst_epsg, dst_bounds) =
        resolve_zarr_feature_bounds(&mask, wgs_bbox, q.coord_crs, q.dst_crs)?;
    let (out_w, out_h) = match dims {
        Some(dims) => dims,
        None => super::render::window_dims(q, &reader, &dst_crs, dst_bounds)?,
    };
    opts.resample = q
        .resample_for(&reader.asset.geo.crs.model, &dst_crs, false)
        .0;
    let encoded = render_zarr_via_reader(
        &reader,
        &ZarrRenderGrid {
            dst_crs: &dst_crs,
            dst_bounds,
            dst_epsg,
            out_w,
            out_h,
        },
        q.shape_mask.then_some(&mask),
        &opts,
        spec,
        fmt,
        content_type,
        q.common.custom_algorithm_invocation(),
    )
    .await?;
    let mut resp = Response::new(Full::new(encoded));
    resp.headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static(content_type));
    resp.headers_mut()
        .insert(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
    crate::http::responses::attach_geo_headers(&mut resp, dst_bounds, Some(dst_epsg), false);
    Ok(resp)
}

#[cfg(test)]
mod tests;
