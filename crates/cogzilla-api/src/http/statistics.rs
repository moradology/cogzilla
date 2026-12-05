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
mod tests {
    use super::*;
    use http_body_util::BodyExt;
    use serde_json::json;

    async fn read_body_string(resp: Resp) -> String {
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        String::from_utf8(bytes.to_vec()).unwrap()
    }

    fn unit_square_feature(id: &str) -> serde_json::Value {
        json!({
            "type": "Feature",
            "id": id,
            "properties": { "name": id },
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]]
            }
        })
    }

    #[tokio::test]
    async fn format_statistics_response_handles_geojson_ndjson_geometry_and_x_assets() {
        let fc = json!({
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "id": "z1",
                "properties": { "name": "zone-1", "statistics": { "b1": { "mean": 42.0 } } },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]]]
                }
            }]
        });

        let assets = vec!["s3://bucket/a.tif".to_string(), "s3://bucket/b.tif".to_string()];
        let resp = format_statistics_response(fc.clone(), false, false, Some(&assets));
        assert_eq!(resp.headers()[CONTENT_TYPE], "application/geo+json");
        assert_eq!(resp.headers()[ACCESS_CONTROL_ALLOW_ORIGIN], "*");
        assert_eq!(
            resp.headers().get("x-assets").and_then(|v| v.to_str().ok()),
            Some("s3://bucket/a.tif,s3://bucket/b.tif")
        );
        let parsed: serde_json::Value = serde_json::from_str(&read_body_string(resp).await).unwrap();
        assert!(parsed["features"][0]["geometry"].is_null());

        let ndjson_resp = format_statistics_response(fc, true, true, None);
        assert_eq!(ndjson_resp.headers()[CONTENT_TYPE], "application/x-ndjson");
        assert!(ndjson_resp.headers().get("x-assets").is_none());
        let body = read_body_string(ndjson_resp).await;
        let lines: Vec<&str> = body.lines().collect();
        assert_eq!(lines.len(), 1);
        let row: serde_json::Value = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(row["id"], "z1");
        assert_eq!(row["statistics"]["b1"]["mean"], 42.0);
        assert_eq!(row["geometry"]["type"], "Polygon");
    }

    #[tokio::test]
    async fn dispatch_geojson_stats_single_feature_and_invalid_json() {
        let err = dispatch_geojson_stats(
            b"{not-json",
            None,
            true,
            false,
            false,
            Arc::new(|_, _| async { Ok((json!({}), vec![])) }),
        )
        .await
        .unwrap_err();
        assert!(matches!(err, EngineError::BadRequest(msg) if msg.contains("invalid GeoJSON")));

        let body = serde_json::to_vec(&unit_square_feature("f1")).unwrap();
        let resp = dispatch_geojson_stats(
            &body,
            None,
            false,
            false,
            true,
            Arc::new(|_mask, bbox| async move {
                assert_eq!(bbox, [0.0, 0.0, 1.0, 1.0]);
                Ok((json!({"b1": {"min": 1.0, "max": 5.0}}), vec!["s3://b/one.tif".into()]))
            }),
        )
        .await
        .unwrap();

        assert_eq!(resp.headers()[CONTENT_TYPE], "application/geo+json");
        assert_eq!(
            resp.headers().get("x-assets").and_then(|v| v.to_str().ok()),
            Some("s3://b/one.tif")
        );
        let parsed: serde_json::Value = serde_json::from_str(&read_body_string(resp).await).unwrap();
        assert!(parsed["geometry"].is_null());
        assert_eq!(parsed["properties"]["statistics"]["b1"]["max"], 5.0);
    }

    #[tokio::test]
    async fn dispatch_geojson_stats_feature_collection_ndjson_and_error_propagation() {
        let fc = json!({
            "type": "FeatureCollection",
            "features": [unit_square_feature("a"), unit_square_feature("b")]
        });
        let body = serde_json::to_vec(&fc).unwrap();

        let resp = dispatch_geojson_stats(
            &body,
            Some(&CrsModel::Geographic),
            true,
            true,
            true,
            Arc::new(|_mask, _bbox| async {
                Ok((
                    json!({"b1": {"mean": 3.5}}),
                    vec!["s3://b/shared.tif".into(), "s3://b/extra.tif".into()],
                ))
            }),
        )
        .await
        .unwrap();

        assert_eq!(resp.headers()[CONTENT_TYPE], "application/x-ndjson");
        assert_eq!(
            resp.headers().get("x-assets").and_then(|v| v.to_str().ok()),
            Some("s3://b/shared.tif,s3://b/extra.tif")
        );
        let text = read_body_string(resp).await;
        let rows: Vec<serde_json::Value> = text
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["statistics"]["b1"]["mean"], 3.5);
        assert_eq!(rows[1]["statistics"]["b1"]["mean"], 3.5);

        // Compute callback error propagates cleanly
        let err = dispatch_geojson_stats(
            &body,
            None,
            true,
            false,
            false,
            Arc::new(|_, _| async { Err(EngineError::BadRequest("boom".into())) }),
        )
        .await
        .unwrap_err();
        assert!(matches!(err, EngineError::BadRequest(msg) if msg.contains("boom")));
    }

    #[test]
    fn reexported_ndjson_and_zones_url_guards_work() {
        assert!(wants_ndjson(Some("application/x-ndjson"), None));
        assert!(wants_ndjson(Some("text/plain, application/ndjson; charset=utf-8"), None));
        assert!(wants_ndjson(None, Some("NDJSON")));
        assert!(!wants_ndjson(Some("application/geo+json"), Some("geojson")));

        assert!(reject_zones_url_with_body(None, b"{}").is_ok());
        assert!(reject_zones_url_with_body(Some("s3://b/z.fgb"), b"").is_ok());
        assert!(reject_zones_url_with_body(Some("s3://b/z.fgb"), b"{}").is_err());
    }
}
