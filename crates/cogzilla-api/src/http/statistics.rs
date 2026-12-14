//! Thin HTTP/NDJSON facade over [`crate::api::statistics`] and
//! [`cogzilla_tiler::zonal_ext::zones`].

use std::collections::HashSet;
use std::sync::Arc;

use crate::api::statistics as core_stats;
use bytes::Bytes;
use cogzilla_tiler::CrsModel;
use cogzilla_tiler::zonal_ext::ZoneStreamOptions;
use cogzilla_tiler::zonal_ext::zones as core_zones;
use hyper::header::{ACCESS_CONTROL_ALLOW_ORIGIN, CONTENT_TYPE, HeaderValue};
use hyper::{Method, Request, Response, StatusCode};

use crate::engine::TileEngine;
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::{fc_worker_count, plain_resp, read_limited_body};
use crate::stats::PolygonMask;
use cogzilla_tiler::TilerError;

use super::{Resp, RespBody, StreamBody};

pub(super) use core_stats::{reject_zones_url_with_body, wants_ndjson};
pub(super) use core_zones::intersect_dataset_and_query_bbox;

/// Distinct assets skipped as unreadable across every per-geometry statistics computation of
/// one request, in first-seen order, surfaced on the finished response as `X-Failed-Assets`
/// with `no-store`.
#[derive(Clone, Default)]
pub(super) struct FailedAssetSink(Arc<std::sync::Mutex<(Vec<String>, HashSet<String>)>>);

impl FailedAssetSink {
    pub(super) fn extend(&self, failed: Vec<String>) {
        if failed.is_empty() {
            return;
        }
        let mut guard = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (order, seen) = &mut *guard;
        for label in failed {
            if !seen.contains(&label) {
                seen.insert(label.clone());
                order.push(label);
            }
        }
    }

    pub(super) fn attach(&self, resp: &mut Resp) {
        let guard = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        crate::tile_cache::attach_failed_assets(resp, &guard.0);
    }
}

/// Parse `Accept` / `format` NDJSON negotiation, read the bounded POST body, and reject
/// conflicting `zones_url` + request body combinations.
pub(super) async fn prepare_statistics_request<B>(
    method: &Method,
    pq: &ParsedQuery,
    req: Request<B>,
) -> Result<(bool, Bytes), TilerError>
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let accept_hdr = req
        .headers()
        .get(hyper::header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let ndjson = wants_ndjson(accept_hdr.as_deref(), pq.format_param.as_deref());
    let body_bytes = if *method == Method::POST {
        read_limited_body(req.into_body()).await?
    } else {
        Bytes::new()
    };
    reject_zones_url_with_body(pq.zones_url.as_deref(), &body_bytes)?;
    Ok((ndjson, body_bytes))
}

/// Format a whole-dataset JSON statistics response with `X-Assets` and `X-Failed-Assets`.
pub(super) fn json_stats_with_assets_resp(
    json: &serde_json::Value,
    used: &[String],
    failed: &[String],
) -> Resp {
    let mut resp = plain_resp(
        StatusCode::OK,
        Bytes::from(json.to_string()),
        "application/json",
    );
    crate::http::array_resolve::attach_x_assets(&mut resp, used);
    crate::tile_cache::attach_failed_assets(&mut resp, failed);
    resp
}

/// Dispatch either `zones_url` streaming zonal statistics or inline POST GeoJSON statistics,
/// optionally attaching `FailedAssetSink` headers to the finished response.
#[allow(clippy::too_many_arguments)]
pub(super) async fn dispatch_zones_or_geojson_stats<F, Fut>(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    body_bytes: &[u8],
    coord_crs: Option<&CrsModel>,
    dataset_wgs84_bounds: Option<[f64; 4]>,
    ndjson: bool,
    attach_assets: bool,
    failed_sink: Option<&FailedAssetSink>,
    compute_for_mask: Arc<F>,
) -> Result<Resp, TilerError>
where
    F: Fn(Arc<PolygonMask>, [f64; 4]) -> Fut + Send + Sync + 'static,
    Fut: std::future::Future<Output = Result<(serde_json::Value, Vec<String>), TilerError>>
        + Send
        + 'static,
{
    if let Some(zones_url) = pq.zones_url.as_deref() {
        return execute_zones_statistics(
            engine,
            pq,
            zones_url,
            coord_crs,
            dataset_wgs84_bounds,
            ndjson,
            move |mask, bbox| compute_for_mask(mask, bbox),
        )
        .await;
    }
    let mut resp = dispatch_geojson_stats(
        body_bytes,
        coord_crs,
        pq.return_geometry,
        ndjson,
        attach_assets,
        compute_for_mask,
    )
    .await?;
    if let Some(sink) = failed_sink {
        sink.attach(&mut resp);
    }
    Ok(resp)
}

pub(super) fn format_statistics_response(
    geojson: serde_json::Value,
    return_geometry: bool,
    ndjson: bool,
    x_assets: Option<&[String]>,
) -> Resp {
    let (body, ct) = core_stats::format_statistics_payload(geojson, return_geometry, ndjson);
    let mut resp = Response::new(RespBody::Full(http_body_util::Full::new(body)));
    resp.headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static(ct));
    resp.headers_mut()
        .insert(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
    if let Some(assets) = x_assets {
        crate::http::array_resolve::attach_x_assets(&mut resp, assets);
    }
    resp
}

pub(super) async fn dispatch_geojson_stats<F, Fut>(
    body_bytes: &[u8],
    coord_crs: Option<&CrsModel>,
    return_geometry: bool,
    ndjson: bool,
    attach_assets: bool,
    compute_for_mask: Arc<F>,
) -> Result<Resp, TilerError>
where
    F: Fn(Arc<PolygonMask>, [f64; 4]) -> Fut + Send + Sync + 'static,
    Fut: std::future::Future<Output = Result<(serde_json::Value, Vec<String>), TilerError>>
        + Send
        + 'static,
{
    let mut geojson = super::request_helpers::parse_bounded_geojson(body_bytes)?;
    let fc_crs = match coord_crs {
        Some(c) => Some(c.clone()),
        None => crate::stats::extract_geojson_crs(&geojson)?,
    };
    if geojson.get("type").and_then(|v| v.as_str()) == Some("FeatureCollection") {
        let cfm = Arc::clone(&compute_for_mask);
        let used_batches = super::request_helpers::run_feature_collection_stats(
            &mut geojson,
            fc_crs.as_ref(),
            move |mask, bbox| cfm(mask, bbox),
        )
        .await?;
        let x_assets = attach_assets
            .then(|| cogzilla_tiler::mosaic::catalog_ops::flatten_grouped_hrefs(&used_batches));
        Ok(format_statistics_response(
            geojson,
            return_geometry,
            ndjson,
            x_assets.as_deref(),
        ))
    } else {
        let (mask, bbox) =
            super::request_helpers::parse_feature_mask_or_null(&geojson, fc_crs.as_ref())?;
        let (stats, used) = compute_for_mask(Arc::new(mask), bbox).await?;
        let feat = cogzilla_tiler::stac::server_render::attach_feature_statistics(geojson, stats);
        Ok(format_statistics_response(
            feat,
            return_geometry,
            ndjson,
            attach_assets.then_some(used.as_slice()),
        ))
    }
}

pub(super) async fn execute_zones_statistics<F, Fut>(
    engine: &Arc<TileEngine>,
    pq: &crate::http::query::ParsedQuery,
    zones_url: &str,
    explicit_coord_crs: Option<&CrsModel>,
    dataset_wgs84_bounds: Option<[f64; 4]>,
    ndjson: bool,
    compute: F,
) -> Result<Resp, TilerError>
where
    F: Fn(Arc<PolygonMask>, [f64; 4]) -> Fut + Send + Sync + 'static,
    Fut: std::future::Future<Output = Result<(serde_json::Value, Vec<String>), TilerError>>
        + Send
        + 'static,
{
    let source = engine.store.open_source(zones_url)?;
    let intersected_wgs84 = intersect_dataset_and_query_bbox(
        dataset_wgs84_bounds,
        pq.bbox_param,
        pq.bbox_crs.as_ref().map(|(c, _)| c),
    )?;
    let max_workers = fc_worker_count(64);
    let stream_opts = ZoneStreamOptions {
        id_field: pq.id_field.clone(),
        columns: pq.columns.clone(),
        return_geometry: pq.return_geometry,
        explicit_coord_crs: explicit_coord_crs.cloned(),
        wgs84_bounds: intersected_wgs84,
        max_zones_bytes: crate::config::Config::global().max_zones_bytes as u64,
        max_features: crate::http::request_helpers::max_statistics_features(),
        max_workers,
    };

    let (body, ct, x_assets) = match core_zones::execute_zones_statistics_core(
        source,
        zones_url,
        &stream_opts,
        ndjson,
        Arc::new(compute),
    )
    .await?
    {
        core_zones::ZonesStatsOutput::NdjsonStream { stream, x_assets } => (
            RespBody::Stream(StreamBody::new(stream)),
            "application/x-ndjson",
            x_assets,
        ),
        core_zones::ZonesStatsOutput::GeoJson { body, x_assets } => (
            RespBody::Full(http_body_util::Full::new(body)),
            "application/geo+json",
            x_assets,
        ),
    };
    let mut resp = Response::new(body);
    resp.headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static(ct));
    resp.headers_mut()
        .insert(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
    crate::http::array_resolve::attach_x_assets(&mut resp, &x_assets);
    Ok(resp)
}

#[cfg(test)]
mod tests;
