//! Thin HTTP/NDJSON facade for cloud-native zones (`?zones_url=` FlatGeobuf / GeoParquet),
//! `return_geometry=false`, and `Accept: application/x-ndjson` streaming across `/cog`, `/stac`,
//! `/mosaicjson`, and `/zarr` `/*/statistics` routes (#731, #856).
//!
//! Core `ZoneSource` CRS/bbox resolution and batch evaluation live in [`cogzilla_tiler::zonal_ext`].

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::zones::{ZoneCrsInfo, ZoneFeatureStream};
use cogzilla_proj::CrsModel;
use cogzilla_tiler::TilerError;
use cogzilla_tiler::zonal_ext::{
    ZoneStreamOptions, intersect_wgs84_bounds, open_zone_stream, process_zone_batch,
    resolve_zone_crs_and_bbox as tiler_resolve_zone_crs_and_bbox,
};
use futures_util::stream;
use hyper::header::{ACCESS_CONTROL_ALLOW_ORIGIN, CONTENT_TYPE, HeaderValue};
use hyper::{Response, StatusCode};

use crate::engine::{EngineError, TileEngine};
use crate::stats::PolygonMask;

use super::{Resp, RespBody, StreamBody, fc_worker_count};

/// Return `true` when the client requested Newline-Delimited JSON via `Accept` header
/// (`application/x-ndjson` or `application/ndjson`) or `?format=ndjson` / `?f=ndjson`.
pub(super) fn wants_ndjson(accept_header: Option<&str>, format_param: Option<&str>) -> bool {
    if format_param.is_some_and(|f| f.eq_ignore_ascii_case("ndjson")) {
        return true;
    }
    let Some(hdr) = accept_header else {
        return false;
    };
    hdr.split(',').any(|item| {
        let media = item.split(';').next().unwrap_or("").trim();
        media.eq_ignore_ascii_case("application/x-ndjson")
            || media.eq_ignore_ascii_case("application/ndjson")
    })
}

/// Reject ambiguous POST requests that provide both `?zones_url=` and a non-empty body.
pub(super) fn reject_zones_url_with_body(
    zones_url: Option<&str>,
    body: &[u8],
) -> Result<(), EngineError> {
    if zones_url.is_some() && !body.is_empty() {
        return Err(EngineError::BadRequest(
            "cannot specify both 'zones_url' query parameter and a POST GeoJSON body".into(),
        ));
    }
    Ok(())
}

/// Apply `return_geometry=false` or `Accept: application/x-ndjson` formatting to an existing
/// `POST /*/statistics` JSON result (`FeatureCollection` or single `Feature`).
pub(super) fn format_statistics_response(
    mut geojson: serde_json::Value,
    return_geometry: bool,
    ndjson: bool,
    x_assets: Option<&[String]>,
) -> Resp {
    let mut resp = if ndjson {
        let mut out = String::new();
        match geojson.get_mut("features").and_then(|v| v.as_array_mut()) {
            Some(feats) => {
                for feat in feats.drain(..) {
                    append_geojson_feature_ndjson(&mut out, feat, return_geometry);
                }
            }
            None => append_geojson_feature_ndjson(&mut out, geojson, return_geometry),
        }
        Response::builder()
            .status(StatusCode::OK)
            .header(CONTENT_TYPE, HeaderValue::from_static("application/x-ndjson"))
            .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
            .body(RespBody::Full(http_body_util::Full::new(Bytes::from(out))))
            .unwrap()
    } else {
        if !return_geometry {
            strip_geojson_geometry(&mut geojson);
        }
        Response::builder()
            .status(StatusCode::OK)
            .header(CONTENT_TYPE, HeaderValue::from_static("application/geo+json"))
            .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
            .body(RespBody::Full(http_body_util::Full::new(Bytes::from(
                geojson.to_string(),
            ))))
            .unwrap()
    };
    if let Some(assets) = x_assets {
        super::attach_x_assets(&mut resp, assets);
    }
    resp
}

fn strip_geojson_geometry(val: &mut serde_json::Value) {
    if let Some(feats) = val.get_mut("features").and_then(|v| v.as_array_mut()) {
        for f in feats {
            if let Some(obj) = f.as_object_mut() {
                obj.insert("geometry".into(), serde_json::Value::Null);
            }
        }
    } else if let Some(obj) = val.as_object_mut()
        && obj.contains_key("geometry")
    {
        obj.insert("geometry".into(), serde_json::Value::Null);
    }
}

fn append_geojson_feature_ndjson(
    out: &mut String,
    mut feat: serde_json::Value,
    return_geometry: bool,
) {
    let id = feat.get("id").cloned();
    let geom = if return_geometry {
        feat.get("geometry").cloned()
    } else {
        None
    };
    let mut stats = serde_json::Value::Null;
    let mut props_map = serde_json::Map::new();
    if let Some(props) = feat.get_mut("properties").and_then(|p| p.as_object_mut()) {
        if let Some(s) = props.remove("statistics") {
            stats = s;
        }
        props_map = std::mem::take(props);
    }
    let mut line = serde_json::Map::new();
    if let Some(id_val) = id
        && !id_val.is_null()
    {
        line.insert("id".into(), id_val);
    }
    if let Some(g) = geom {
        line.insert("geometry".into(), g);
    }
    line.insert("properties".into(), serde_json::Value::Object(props_map));
    line.insert("statistics".into(), stats);
    if let Ok(s) = serde_json::to_string(&serde_json::Value::Object(line)) {
        out.push_str(&s);
        out.push('\n');
    }
}

/// Intersect an optional dataset WGS84 footprint with an optional `?bbox=` (in `?bbox_crs=`,
/// defaulting to WGS84) query filter.
pub(super) fn intersect_dataset_and_query_bbox(
    dataset_wgs84_bounds: Option<[f64; 4]>,
    bbox_param: Option<[f64; 4]>,
    bbox_crs: Option<&CrsModel>,
) -> Result<Option<[f64; 4]>, EngineError> {
    let query_wgs = match bbox_param {
        Some(raw_bbox) => {
            let resolved = super::resolve_input_bbox(raw_bbox, bbox_crs)?;
            Some(super::bbox_to_wgs84(resolved, bbox_crs)?)
        }
        None => None,
    };
    Ok(intersect_wgs84_bounds(dataset_wgs84_bounds, query_wgs))
}

#[allow(dead_code)]
pub(super) fn resolve_zone_crs_and_bbox(
    explicit_coord_crs: Option<&CrsModel>,
    zone_crs: Option<&ZoneCrsInfo>,
    wgs84_bounds: Option<[f64; 4]>,
    zone_file_bbox: Option<[f64; 4]>,
) -> Result<(Option<CrsModel>, Option<[f64; 4]>), EngineError> {
    tiler_resolve_zone_crs_and_bbox(explicit_coord_crs, zone_crs, wgs84_bounds, zone_file_bbox)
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

struct NdjsonState<F> {
    first_chunk: Option<Bytes>,
    stream: ZoneFeatureStream,
    effective_crs: Option<CrsModel>,
    return_geometry: bool,
    max_workers: usize,
    compute: Arc<F>,
    finished: bool,
}

/// Read cloud-native zones from `?zones_url=` (FlatGeobuf `.fgb` with R-tree range pruning or
/// GeoParquet `.parquet` / `.geoparquet` with RowGroup/bbox pruning) and compute zonal statistics
/// across any route family, emitting GeoJSON `FeatureCollection` or streamed `application/x-ndjson`.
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
    let (mut zone_stream, effective_crs) = open_zone_stream(source, zones_url, &stream_opts)
        .await
        .map_err(EngineError::from)?;
    let compute = Arc::new(compute);
    let wrapped_compute = Arc::new(move |mask: Arc<PolygonMask>, bbox: [f64; 4]| {
        let compute = Arc::clone(&compute);
        async move { compute(mask, bbox).await.map_err(engine_err_to_tiler) }
    });

    if ndjson {
        let mut first_chunk: Option<Bytes> = None;
        let mut x_assets = Vec::new();
        while let Some(batch) = zone_stream.next_batch().await? {
            if batch.is_empty() {
                continue;
            }
            let (processed, used) = process_zone_batch(
                batch,
                effective_crs.as_ref(),
                return_geometry,
                max_workers,
                &wrapped_compute,
            )
            .await
            .map_err(EngineError::from)?;
            if x_assets.is_empty() && !used.is_empty() {
                x_assets = used;
            }
            let mut text = String::new();
            for pz in &processed {
                pz.append_ndjson_line(&mut text, return_geometry);
            }
            if !text.is_empty() {
                first_chunk = Some(Bytes::from(text));
                break;
            }
        }
        let state = NdjsonState {
            first_chunk,
            stream: zone_stream,
            effective_crs,
            return_geometry,
            max_workers,
            compute: wrapped_compute,
            finished: false,
        };
        let chunk_stream = stream::unfold(state, |mut st| async move {
            if st.finished {
                return None;
            }
            if let Some(chunk) = st.first_chunk.take() {
                return Some((Ok(chunk), st));
            }
            loop {
                match st.stream.next_batch().await {
                    Ok(Some(batch)) => {
                        if batch.is_empty() {
                            continue;
                        }
                        match process_zone_batch(
                            batch,
                            st.effective_crs.as_ref(),
                            st.return_geometry,
                            st.max_workers,
                            &st.compute,
                        )
                        .await
                        {
                            Ok((processed, _)) => {
                                let mut text = String::new();
                                for pz in &processed {
                                    pz.append_ndjson_line(&mut text, st.return_geometry);
                                }
                                if !text.is_empty() {
                                    return Some((Ok(Bytes::from(text)), st));
                                }
                            }
                            Err(e) => {
                                st.finished = true;
                                return Some((Err(std::io::Error::other(e.to_string())), st));
                            }
                        }
                    }
                    Ok(None) => return None,
                    Err(e) => {
                        st.finished = true;
                        return Some((Err(std::io::Error::other(e.to_string())), st));
                    }
                }
            }
        });
        let mut resp = Response::builder()
            .status(StatusCode::OK)
            .header(CONTENT_TYPE, HeaderValue::from_static("application/x-ndjson"))
            .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
            .body(RespBody::Stream(StreamBody::new(chunk_stream)))
            .unwrap();
        super::attach_x_assets(&mut resp, &x_assets);
        Ok(resp)
    } else {
        let mut features = Vec::new();
        let mut x_assets = Vec::new();
        while let Some(batch) = zone_stream.next_batch().await? {
            if batch.is_empty() {
                continue;
            }
            let (processed, used) = process_zone_batch(
                batch,
                effective_crs.as_ref(),
                return_geometry,
                max_workers,
                &wrapped_compute,
            )
            .await
            .map_err(EngineError::from)?;
            if x_assets.is_empty() && !used.is_empty() {
                x_assets = used;
            }
            for pz in processed {
                features.push(pz.into_geojson_feature(return_geometry));
            }
        }
        let fc = serde_json::json!({
            "type": "FeatureCollection",
            "features": features,
        });
        let mut resp = Response::builder()
            .status(StatusCode::OK)
            .header(CONTENT_TYPE, HeaderValue::from_static("application/geo+json"))
            .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
            .body(RespBody::Full(http_body_util::Full::new(Bytes::from(
                fc.to_string(),
            ))))
            .unwrap();
        super::attach_x_assets(&mut resp, &x_assets);
        Ok(resp)
    }
}
