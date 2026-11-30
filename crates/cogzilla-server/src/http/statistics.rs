//! Thin HTTP/NDJSON facade over [`cogzilla_tiler::server_core::statistics`].

use std::sync::Arc;

use cogzilla_proj::CrsModel;
use cogzilla_tiler::TilerError;
use cogzilla_tiler::server_core::statistics as core_stats;
use cogzilla_tiler::zonal_ext::ZoneStreamOptions;
use hyper::header::{ACCESS_CONTROL_ALLOW_ORIGIN, CONTENT_TYPE, HeaderValue};
use hyper::{Response, StatusCode};

use crate::engine::{EngineError, TileEngine};
use crate::stats::PolygonMask;

use super::{Resp, RespBody, StreamBody, fc_worker_count};

pub(super) use core_stats::wants_ndjson;

pub(super) fn reject_zones_url_with_body(
    zones_url: Option<&str>,
    body: &[u8],
) -> Result<(), EngineError> {
    core_stats::reject_zones_url_with_body(zones_url, body).map_err(Into::into)
}

pub(super) fn format_statistics_response(
    geojson: serde_json::Value,
    return_geometry: bool,
    ndjson: bool,
    x_assets: Option<&[String]>,
) -> Resp {
    let (body, ct) = core_stats::format_statistics_payload(geojson, return_geometry, ndjson);
    let mut resp = Response::builder()
        .status(StatusCode::OK)
        .header(CONTENT_TYPE, HeaderValue::from_static(ct))
        .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
        .body(RespBody::Full(http_body_util::Full::new(body)))
        .unwrap();
    if let Some(assets) = x_assets {
        super::attach_x_assets(&mut resp, assets);
    }
    resp
}

pub(super) fn intersect_dataset_and_query_bbox(
    dataset_wgs84_bounds: Option<[f64; 4]>,
    bbox_param: Option<[f64; 4]>,
    bbox_crs: Option<&CrsModel>,
) -> Result<Option<[f64; 4]>, EngineError> {
    core_stats::intersect_dataset_and_query_bbox(dataset_wgs84_bounds, bbox_param, bbox_crs)
        .map_err(Into::into)
}

fn engine_err_to_tiler(err: EngineError) -> TilerError {
    match err {
        EngineError::Io(e) => TilerError::Io(e),
        EngineError::Proj(e) => TilerError::Proj(e),
        EngineError::BadRequest(m) => TilerError::BadRequest(m),
        EngineError::PayloadTooLarge(m) => TilerError::PayloadTooLarge(m),
        EngineError::RequestTimeout(m) => TilerError::RequestTimeout(m),
        EngineError::NotFound(m) => TilerError::NotFound(m),
        EngineError::NotImplemented(m) => TilerError::NotImplemented(m),
        EngineError::BadGateway(m) => TilerError::BadGateway(m),
        EngineError::NoContent => TilerError::NoContent,
        EngineError::MethodNotAllowed(m) => TilerError::MethodNotAllowed(m),
        EngineError::Shared(inner) => TilerError::BadGateway(inner.to_string()),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn execute_zones_statistics<F, Fut>(
    engine: &Arc<TileEngine>,
    zones_url: &str,
    id_field: Option<&str>,
    columns: Option<&[String]>,
    return_geometry: bool,
    explicit_coord_crs: Option<&CrsModel>,
    dataset_wgs84_bounds: Option<[f64; 4]>,
    bbox_param: Option<[f64; 4]>,
    bbox_crs: Option<&CrsModel>,
    ndjson: bool,
    compute: F,
) -> Result<Resp, EngineError>
where
    F: Fn(Arc<PolygonMask>, [f64; 4]) -> Fut + Send + Sync + 'static,
    Fut: std::future::Future<Output = Result<(serde_json::Value, Vec<String>), EngineError>>
        + Send
        + 'static,
{
    let source = engine.store.open_source(zones_url)?;
    let intersected_wgs84 =
        intersect_dataset_and_query_bbox(dataset_wgs84_bounds, bbox_param, bbox_crs)?;
    let max_workers = fc_worker_count(64);
    let stream_opts = ZoneStreamOptions {
        id_field: id_field.map(str::to_string),
        columns: columns.map(|c| c.to_vec()),
        return_geometry,
        explicit_coord_crs: explicit_coord_crs.cloned(),
        wgs84_bounds: intersected_wgs84,
        max_zones_bytes: crate::config::Config::global().max_zones_bytes as u64,
        max_features: super::max_statistics_features(),
        max_workers,
    };
    let compute = Arc::new(compute);
    let wrapped_compute = Arc::new(move |mask: Arc<PolygonMask>, bbox: [f64; 4]| {
        let compute = Arc::clone(&compute);
        async move { compute(mask, bbox).await.map_err(engine_err_to_tiler) }
    });

    match core_stats::execute_zones_statistics_core(
        source,
        zones_url,
        &stream_opts,
        ndjson,
        wrapped_compute,
    )
    .await
    .map_err(EngineError::from)?
    {
        core_stats::ZonesStatsOutput::NdjsonStream { stream, x_assets } => {
            let mut resp = Response::builder()
                .status(StatusCode::OK)
                .header(CONTENT_TYPE, HeaderValue::from_static("application/x-ndjson"))
                .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
                .body(RespBody::Stream(StreamBody::new(stream)))
                .unwrap();
            super::attach_x_assets(&mut resp, &x_assets);
            Ok(resp)
        }
        core_stats::ZonesStatsOutput::GeoJson { body, x_assets } => {
            let mut resp = Response::builder()
                .status(StatusCode::OK)
                .header(CONTENT_TYPE, HeaderValue::from_static("application/geo+json"))
                .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
                .body(RespBody::Full(http_body_util::Full::new(body)))
                .unwrap();
            super::attach_x_assets(&mut resp, &x_assets);
            Ok(resp)
        }
    }
}
