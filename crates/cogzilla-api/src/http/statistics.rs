//! Thin HTTP/NDJSON facade over [`crate::api::statistics`] and
//! [`cogzilla_tiler::zonal_ext::zones`].

use std::collections::HashSet;
use std::sync::Arc;

use cogzilla_tiler::deps::proj::CrsModel;
use crate::api::statistics as core_stats;
use cogzilla_tiler::zonal_ext::ZoneStreamOptions;
use cogzilla_tiler::zonal_ext::zones as core_zones;
use hyper::header::{ACCESS_CONTROL_ALLOW_ORIGIN, CONTENT_TYPE, HeaderValue};
use hyper::Response;

use crate::engine::{EngineError, TileEngine};
use crate::stats::PolygonMask;

use super::{Resp, RespBody, StreamBody};
use crate::http::request_helpers::fc_worker_count;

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
        let mut guard = self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let (order, seen) = &mut *guard;
        for label in failed {
            if !seen.contains(&label) {
                seen.insert(label.clone());
                order.push(label);
            }
        }
    }

    pub(super) fn attach(&self, resp: &mut Resp) {
        let guard = self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        crate::tile_cache::attach_failed_assets(resp, &guard.0);
    }
}

pub(super) fn format_statistics_response(
    geojson: serde_json::Value,
    return_geometry: bool,
    ndjson: bool,
    x_assets: Option<&[String]>,
) -> Resp {
    let (body, ct) = core_stats::format_statistics_payload(geojson, return_geometry, ndjson);
    let mut resp = Response::new(RespBody::Full(http_body_util::Full::new(body)));
    resp.headers_mut().insert(CONTENT_TYPE, HeaderValue::from_static(ct));
    resp.headers_mut().insert(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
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
) -> Result<Resp, EngineError>
where
    F: Fn(Arc<PolygonMask>, [f64; 4]) -> Fut + Send + Sync + 'static,
    Fut: std::future::Future<Output = Result<(serde_json::Value, Vec<String>), EngineError>>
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
        let used_batches =
            super::request_helpers::run_feature_collection_stats(&mut geojson, fc_crs.as_ref(), move |mask, bbox| cfm(mask, bbox)).await?;
        let x_assets = attach_assets.then(|| cogzilla_tiler::mosaic::catalog_ops::flatten_grouped_hrefs(&used_batches));
        Ok(format_statistics_response(geojson, return_geometry, ndjson, x_assets.as_deref()))
    } else {
        let (mask, bbox) = super::request_helpers::parse_feature_mask_or_null(&geojson, fc_crs.as_ref())?;
        let (stats, used) = compute_for_mask(Arc::new(mask), bbox).await?;
        let feat = cogzilla_tiler::stac::server_render::attach_feature_statistics(geojson, stats);
        Ok(format_statistics_response(feat, return_geometry, ndjson, attach_assets.then_some(used.as_slice())))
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
) -> Result<Resp, EngineError>
where
    F: Fn(Arc<PolygonMask>, [f64; 4]) -> Fut + Send + Sync + 'static,
    Fut: std::future::Future<Output = Result<(serde_json::Value, Vec<String>), EngineError>>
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

    match core_zones::execute_zones_statistics_core(
        source,
        zones_url,
        &stream_opts,
        ndjson,
        Arc::new(compute),
    )
    .await?
    {
        core_zones::ZonesStatsOutput::NdjsonStream { stream, x_assets } => {
            let mut resp = Response::new(RespBody::Stream(StreamBody::new(stream)));
            resp.headers_mut()
                .insert(CONTENT_TYPE, HeaderValue::from_static("application/x-ndjson"));
            resp.headers_mut()
                .insert(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
            crate::http::array_resolve::attach_x_assets(&mut resp, &x_assets);
            Ok(resp)
        }
        core_zones::ZonesStatsOutput::GeoJson { body, x_assets } => {
            let mut resp = Response::new(RespBody::Full(http_body_util::Full::new(body)));
            resp.headers_mut()
                .insert(CONTENT_TYPE, HeaderValue::from_static("application/geo+json"));
            resp.headers_mut()
                .insert(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
            crate::http::array_resolve::attach_x_assets(&mut resp, &x_assets);
            Ok(resp)
        }
    }
}

#[cfg(test)]
mod tests;
