//! HTTP route dispatcher and response/ETag helpers for `/zarr/*`.

use std::sync::atomic::Ordering;

use bytes::Bytes;
use cogzilla_tiler::zarr::{parse_dims_ext, split_bbox_ext};
use cogzilla_tiler::deps::zarr::ZarrError;
use http_body_util::Full;
use hyper::header::{ACCESS_CONTROL_ALLOW_ORIGIN, CACHE_CONTROL, CONTENT_TYPE, ETAG, HeaderValue};
use hyper::{Method, Request, Response, StatusCode};

use crate::http::parsing::percent_decode;
use super::metadata::{
    handle_bounds, handle_dataset_coordinate, handle_dataset_dict, handle_dataset_dimensions,
    handle_dataset_keys, handle_info, handle_map_html, handle_tilejson, handle_tileset,
    handle_tileset_list, handle_validate, handle_wmts,
};
use super::query::ZarrQuery;
use super::render::{ZarrTileReq, handle_bbox, handle_get_contours, handle_point, handle_preview, handle_tile};
use super::stats::{handle_post_feature, handle_post_points, handle_post_profile, handle_statistics};
use super::timeseries::{handle_get_timeseries_point, handle_post_timeseries};
use super::{record_zarr_cap_refusal, zarr_error_to_response_with_caches};

fn binary_ok_with_etag_hdr(
    body: Bytes,
    content_type: &'static str,
    etag_hdr: HeaderValue,
    if_none_match: Option<&str>,
) -> Response<Full<Bytes>> {
    let etag = etag_hdr.to_str().unwrap_or("");
    let cc = crate::config::Config::global().zarr_cache_control_header().clone();
    if let Some(inm) = if_none_match
        && crate::http::responses::etag_matches(inm, etag)
    {
        let mut resp = Response::new(Full::new(Bytes::new()));
        *resp.status_mut() = StatusCode::NOT_MODIFIED;
        resp.headers_mut().insert(ETAG, etag_hdr);
        resp.headers_mut().insert(CACHE_CONTROL, cc);
        resp.headers_mut().insert(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
        return resp;
    }
    let mut resp = Response::new(Full::new(body));
    resp.headers_mut().insert(CONTENT_TYPE, HeaderValue::from_static(content_type));
    resp.headers_mut().insert(ETAG, etag_hdr);
    resp.headers_mut().insert(CACHE_CONTROL, cc);
    resp.headers_mut().insert(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
    resp
}

pub(super) fn binary_ok_with_etag(
    body: Bytes,
    content_type: &'static str,
    etag_key: &str,
    if_none_match: Option<&str>,
) -> Response<Full<Bytes>> {
    let etag_hdr = crate::tile_cache::compute_tile_etag(Some(etag_key), &body);
    binary_ok_with_etag_hdr(body, content_type, etag_hdr, if_none_match)
}

pub(super) fn binary_ok_from_cached_tile(
    tile: crate::tile_cache::CachedTile,
    if_none_match: Option<&str>,
) -> Response<Full<Bytes>> {
    let etag_hdr = tile
        .etag
        .unwrap_or_else(|| crate::tile_cache::compute_tile_etag(None, &tile.bytes));
    binary_ok_with_etag_hdr(tile.bytes, tile.content_type, etag_hdr, if_none_match)
}

fn finish_head(mut resp: super::super::Resp, is_head: bool) -> super::super::Resp {
    use hyper::body::Body as _;
    if is_head {
        if let Some(len) = resp.body().size_hint().exact()
            && !resp.headers().contains_key(hyper::header::CONTENT_LENGTH)
        {
            resp.headers_mut()
                .insert(hyper::header::CONTENT_LENGTH, HeaderValue::from(len));
        }
        *resp.body_mut() = super::super::RespBody::empty();
    }
    resp
}

fn finish_engine_resp(
    caches: &cogzilla_tiler::zarr::ZarrCaches,
    res: Result<super::super::Resp, crate::engine::EngineError>,
    is_head: bool,
) -> super::super::Resp {
    let resp = res.unwrap_or_else(|e| {
        if let crate::engine::EngineError::Zarr(ref z) = e {
            record_zarr_cap_refusal(caches, z);
        }
        crate::http::responses::error_to_http_response(&e)
    });
    finish_head(resp, is_head)
}

/// Main dispatcher for all `/zarr/*` routes.
pub(in crate::http) async fn handle<B>(
    ctx: super::super::RequestCtx<'_>,
    method: Method,
    sub: &[&str],
    pq: super::super::query::RequestParams,
    zp: super::super::query::ZarrParams,
    req: Request<B>,
) -> super::super::Resp
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let super::super::RequestCtx {
        engine, path, raw_query, host, forwarded_prefix: _, if_none_match,
    } = ctx;
    let accept_hdr = req
        .headers()
        .get(hyper::header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let post_body = if method == Method::POST {
        match crate::http::request_helpers::read_limited_body(req.into_body()).await {
            Ok(b) => Some(b),
            Err(e) => return crate::http::responses::error_to_http_response(&e),
        }
    } else {
        None
    };
    let fut: std::pin::Pin<
        Box<dyn std::future::Future<Output = super::super::Resp> + Send + '_>,
    > = Box::pin(async move {
    let caches = &engine.tiler.zarr_caches;
    let is_head = method == Method::HEAD;
    let dm = if is_head { Method::GET } else { method };
    let q = ZarrQuery::from_parts(pq, zp);
    if let Err(err) = q.validate_resample() {
        return finish_head(
            zarr_error_to_response_with_caches(caches, &err).map(super::super::RespBody::Full),
            is_head,
        );
    }

    if (dm == Method::GET || dm == Method::POST) && sub == ["statistics"] {
        let r = handle_statistics(engine, &dm, &q, accept_hdr.as_deref(), post_body.unwrap_or_default()).await;
        return finish_engine_resp(caches, r, is_head);
    }
    if sub == ["timeseries"] {
        if dm != Method::POST {
            return crate::http::ogc::method_not_allowed_resp("POST");
        }
        let r = handle_post_timeseries(engine, &q, accept_hdr.as_deref(), post_body.unwrap_or_default()).await;
        return finish_engine_resp(caches, r, false);
    }
    if let ["timeseries", coords] = sub {
        if dm != Method::GET {
            return crate::http::ogc::method_not_allowed_resp("GET, HEAD");
        }
        let r = handle_get_timeseries_point(engine, &q, &percent_decode(coords), accept_hdr.as_deref()).await;
        return finish_engine_resp(caches, r, is_head);
    }

    let result: Result<Response<Full<Bytes>>, ZarrError> = match (dm, sub) {
        (Method::GET, ["info"]) => handle_info(engine, &q, false).await,
        (Method::GET, ["info.geojson"]) => handle_info(engine, &q, true).await,
        (Method::GET, ["bounds"]) => handle_bounds(engine, &q).await,
        (Method::GET, ["validate"]) => handle_validate(engine, &q).await,
        (Method::GET, ["dataset"]) | (Method::GET, ["dataset", "keys"]) => {
            handle_dataset_keys(engine, &q).await
        }
        (Method::GET, ["dataset", "dict"]) => handle_dataset_dict(engine, &q).await,
        (Method::GET, ["dataset", "dimensions"]) => handle_dataset_dimensions(engine, &q).await,
        (Method::GET, ["dataset", "coordinates", name]) => {
            handle_dataset_coordinate(engine, &q, &percent_decode(name)).await
        }
        (Method::GET, ["tiles"]) => handle_tileset_list(engine, &q, host, raw_query).await,
        (Method::GET, ["tiles", tms]) => handle_tileset(engine, &q, tms, host, raw_query).await,
        (Method::GET, ["tilejson.json"]) => {
            handle_tilejson(engine, &q, "WebMercatorQuad", host, raw_query).await
        }
        (Method::GET, [tms, "tilejson.json"]) => {
            handle_tilejson(engine, &q, tms, host, raw_query).await
        }
        (Method::GET, ["map.html"]) => handle_map_html("WebMercatorQuad", host, raw_query),
        (Method::GET, [tms, "map.html"]) => handle_map_html(tms, host, raw_query),
        (Method::GET, ["WMTSCapabilities.xml"]) => {
            handle_wmts(engine, &q, "WebMercatorQuad", host, raw_query).await
        }
        (Method::GET, [tms, "WMTSCapabilities.xml"]) => {
            handle_wmts(engine, &q, tms, host, raw_query).await
        }
        (Method::GET, ["tiles", tms, zs, xs, ys]) => {
            handle_tile(engine, &q, &ZarrTileReq { path, tms_id: tms, zs, xs, ys, raw_query, if_none_match }).await
        }
        (Method::GET, ["tiles", zs, xs, ys]) => {
            handle_tile(engine, &q, &ZarrTileReq { path, tms_id: "WebMercatorQuad", zs, xs, ys, raw_query, if_none_match }).await
        }
        (Method::GET, ["point", coords]) => handle_point(engine, &q, &percent_decode(coords)).await,
        (Method::GET, ["preview"]) => {
            handle_preview(engine, &q, None, None, raw_query, if_none_match).await
        }
        (Method::GET, [seg]) if seg.starts_with("preview.") => {
            handle_preview(engine, &q, None, seg.strip_prefix("preview."), raw_query, if_none_match).await
        }
        (Method::GET, ["preview", dims_seg]) => match parse_dims_ext(dims_seg) {
            Ok((dims, ext)) => handle_preview(engine, &q, Some(dims), ext, raw_query, if_none_match).await,
            Err(e) => Err(e),
        },
        (Method::GET, ["bbox", bbox_seg]) => {
            let (bbox_str, ext) = split_bbox_ext(&percent_decode(bbox_seg));
            handle_bbox(engine, &q, &bbox_str, None, ext.as_deref(), raw_query, if_none_match).await
        }
        (Method::GET, ["bbox", bbox_seg, dims_seg]) => match parse_dims_ext(dims_seg) {
            Ok((dims, ext)) => {
                handle_bbox(engine, &q, &percent_decode(bbox_seg), Some(dims), ext, raw_query, if_none_match).await
            }
            Err(e) => Err(e),
        },
        (Method::GET, ["contours"]) => handle_get_contours(engine, &q, raw_query, if_none_match).await,
        (Method::POST, ["points"]) => {
            return finish_engine_resp(caches, handle_post_points(engine, &q, post_body.unwrap_or_default()).await, false);
        }
        (_, ["points"]) => return crate::http::ogc::method_not_allowed_resp("POST"),
        (Method::POST, ["profile"]) => {
            return finish_engine_resp(caches, handle_post_profile(engine, &q, raw_query, post_body.unwrap_or_default()).await, false);
        }
        (_, ["profile"]) => return crate::http::ogc::method_not_allowed_resp("POST"),
        (Method::POST, ["feature"]) => {
            handle_post_feature(engine, &q, None, None, post_body.unwrap_or_default()).await
        }
        (Method::POST, [seg]) if seg.starts_with("feature.") => {
            handle_post_feature(engine, &q, None, seg.strip_prefix("feature."), post_body.unwrap_or_default()).await
        }
        (Method::POST, ["feature", dims_seg]) => match parse_dims_ext(dims_seg) {
            Ok((dims, ext)) => {
                handle_post_feature(engine, &q, Some(dims), ext, post_body.unwrap_or_default()).await
            }
            Err(e) => Err(e),
        },
        _ => {
            let mut resp = Response::new(super::super::RespBody::Full(Full::new(Bytes::from(
                r#"{"detail":"Zarr route not found"}"#,
            ))));
            *resp.status_mut() = StatusCode::NOT_FOUND;
            resp.headers_mut()
                .insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
            resp.headers_mut()
                .insert(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
            return resp;
        }
    };

    let resp = match result {
        Ok(resp) => resp.map(super::super::RespBody::Full),
        Err(err) => zarr_error_to_response_with_caches(caches, &err).map(super::super::RespBody::Full),
    };
    if resp.status() == StatusCode::NOT_MODIFIED {
        engine.stats.http_304_not_modified.fetch_add(1, Ordering::Relaxed);
    }
    finish_head(resp, is_head)
    });
    fut.await
}
