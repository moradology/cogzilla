//! HTTP route dispatcher and response/ETag helpers for `/zarr/*`.

use std::sync::atomic::Ordering;

use bytes::Bytes;
use cogzilla_zarr::ZarrError;
use http_body_util::Full;
use hyper::header::{ACCESS_CONTROL_ALLOW_ORIGIN, CACHE_CONTROL, CONTENT_TYPE, ETAG, HeaderValue};
use hyper::{Method, Request, Response, StatusCode};
use serde_json::Value;

use super::super::html::append_vary_accept;
use super::super::percent_decode;
use super::metadata::{
    handle_bounds, handle_dataset_coordinate, handle_dataset_dict, handle_dataset_dimensions,
    handle_dataset_keys, handle_info, handle_map_html, handle_tilejson, handle_tileset,
    handle_tileset_list, handle_validate, handle_wmts,
};
use super::query::{ZarrQuery, parse_dims_ext, split_bbox_ext};
use super::render::{handle_bbox, handle_get_contours, handle_point, handle_preview, handle_tile};
use super::stats::{handle_post_feature, handle_post_points, handle_post_profile, handle_statistics};
use super::timeseries::{handle_get_timeseries_point, handle_post_timeseries};
use super::zarr_error_to_response;

fn zarr_cache_control_header() -> &'static HeaderValue {
    crate::config::Config::global().zarr_cache_control_header()
}

pub(super) fn json_ok(val: &Value, content_type: &'static str) -> Response<Full<Bytes>> {
    let body = serde_json::to_vec(val).unwrap_or_default();
    let mut resp = super::super::plain_full_resp(StatusCode::OK, Bytes::from(body), content_type);
    append_vary_accept(resp.headers_mut());
    resp
}

pub(super) fn binary_ok_with_etag_hdr(
    body: Bytes,
    content_type: &'static str,
    etag_hdr: HeaderValue,
    if_none_match: Option<&str>,
) -> Response<Full<Bytes>> {
    let etag = etag_hdr.to_str().unwrap_or("");
    let cc = zarr_cache_control_header().clone();
    if let Some(inm) = if_none_match
        && super::super::etag_matches(inm, etag)
    {
        return Response::builder()
            .status(StatusCode::NOT_MODIFIED)
            .header(ETAG, etag_hdr)
            .header(CACHE_CONTROL, cc)
            .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
            .body(Full::new(Bytes::new()))
            .unwrap();
    }
    Response::builder()
        .status(StatusCode::OK)
        .header(CONTENT_TYPE, HeaderValue::from_static(content_type))
        .header(ETAG, etag_hdr)
        .header(CACHE_CONTROL, cc)
        .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
        .body(Full::new(body))
        .unwrap()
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

fn strip_head_body(resp: &mut super::super::Resp) {
    use hyper::body::Body as _;
    if let Some(len) = resp.body().size_hint().exact()
        && !resp.headers().contains_key(hyper::header::CONTENT_LENGTH)
    {
        resp.headers_mut()
            .insert(hyper::header::CONTENT_LENGTH, HeaderValue::from(len));
    }
    *resp.body_mut() = super::super::RespBody::empty();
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
        engine,
        path,
        raw_query,
        host,
        forwarded_prefix: _,
        if_none_match,
    } = ctx;
    let accept_hdr = req
        .headers()
        .get(hyper::header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let post_body = if method == Method::POST {
        match super::super::read_limited_body(req.into_body()).await {
            Ok(b) => Some(b),
            Err(e) => return super::super::error_to_http_response(&e),
        }
    } else {
        None
    };
    let io = &engine.store;
    let is_head = method == Method::HEAD;
    let dispatch_method = if is_head { Method::GET } else { method };
    let q = ZarrQuery::from_parts(pq, zp);

    if (dispatch_method == Method::GET || dispatch_method == Method::POST) && sub == ["statistics"]
    {
        let mut resp = match handle_statistics(
            engine,
            &dispatch_method,
            &q,
            accept_hdr.as_deref(),
            post_body.unwrap_or_default(),
        )
        .await
        {
            Ok(r) => r,
            Err(e) => super::super::error_to_http_response(&e),
        };
        if is_head {
            strip_head_body(&mut resp);
        }
        return resp;
    }
    if sub == ["timeseries"] {
        if dispatch_method != Method::POST {
            return super::super::method_not_allowed_resp("POST");
        }
        return match handle_post_timeseries(
            engine,
            &q,
            accept_hdr.as_deref(),
            post_body.unwrap_or_default(),
        )
        .await
        {
            Ok(r) => r,
            Err(e) => super::super::error_to_http_response(&e),
        };
    }
    if let ["timeseries", coords] = sub {
        if dispatch_method != Method::GET {
            return super::super::method_not_allowed_resp("GET, HEAD");
        }
        let mut resp = match handle_get_timeseries_point(
            engine,
            &q,
            &percent_decode(coords),
            accept_hdr.as_deref(),
        )
        .await
        {
            Ok(r) => r,
            Err(e) => super::super::error_to_http_response(&e),
        };
        if is_head {
            strip_head_body(&mut resp);
        }
        return resp;
    }

    let result: Result<Response<Full<Bytes>>, ZarrError> = match (dispatch_method, sub) {
        // Metadata & introspection family (#372)
        (Method::GET, ["info"]) => handle_info(io, &q, false).await,
        (Method::GET, ["info.geojson"]) => handle_info(io, &q, true).await,
        (Method::GET, ["bounds"]) => handle_bounds(io, &q).await,
        (Method::GET, ["validate"]) => handle_validate(io, &q).await,
        (Method::GET, ["dataset"]) | (Method::GET, ["dataset", "keys"]) => {
            handle_dataset_keys(io, &q).await
        }
        (Method::GET, ["dataset", "dict"]) => handle_dataset_dict(io, &q).await,
        (Method::GET, ["dataset", "dimensions"]) => handle_dataset_dimensions(io, &q).await,
        (Method::GET, ["dataset", "coordinates", name]) => {
            handle_dataset_coordinate(io, &q, &percent_decode(name)).await
        }

        // Raster family (#373): OGC Tilesets, TileJSON, Map HTML, WMTS, Tiles, Point, Preview, BBox
        (Method::GET, ["tiles"]) => handle_tileset_list(io, &q, host, raw_query).await,
        (Method::GET, ["tiles", tms]) => handle_tileset(io, &q, tms, host, raw_query).await,
        (Method::GET, ["tilejson.json"]) => {
            handle_tilejson(io, &q, "WebMercatorQuad", host, raw_query).await
        }
        (Method::GET, [tms, "tilejson.json"]) => {
            handle_tilejson(io, &q, tms, host, raw_query).await
        }
        (Method::GET, ["map.html"]) => handle_map_html("WebMercatorQuad", host, raw_query),
        (Method::GET, [tms, "map.html"]) => handle_map_html(tms, host, raw_query),
        (Method::GET, ["WMTSCapabilities.xml"]) => {
            handle_wmts(io, &q, "WebMercatorQuad", host, raw_query).await
        }
        (Method::GET, [tms, "WMTSCapabilities.xml"]) => {
            handle_wmts(io, &q, tms, host, raw_query).await
        }
        (Method::GET, ["tiles", tms, zs, xs, ys]) => {
            handle_tile(engine, &q, path, tms, zs, xs, ys, raw_query, if_none_match).await
        }
        (Method::GET, ["tiles", zs, xs, ys]) => {
            handle_tile(
                engine,
                &q,
                path,
                "WebMercatorQuad",
                zs,
                xs,
                ys,
                raw_query,
                if_none_match,
            )
            .await
        }
        (Method::GET, ["point", coords]) => handle_point(io, &q, &percent_decode(coords)).await,
        (Method::GET, ["preview"]) => {
            handle_preview(engine, &q, None, None, raw_query, if_none_match).await
        }
        (Method::GET, [seg]) if seg.starts_with("preview.") => {
            let ext = seg.strip_prefix("preview.");
            handle_preview(engine, &q, None, ext, raw_query, if_none_match).await
        }
        (Method::GET, ["preview", dims_seg]) => match parse_dims_ext(dims_seg) {
            Ok((dims, ext)) => {
                handle_preview(engine, &q, Some(dims), ext, raw_query, if_none_match).await
            }
            Err(e) => Err(e),
        },
        (Method::GET, ["bbox", bbox_seg]) => {
            let (bbox_str, ext) = split_bbox_ext(&percent_decode(bbox_seg));
            handle_bbox(
                engine,
                &q,
                &bbox_str,
                None,
                ext.as_deref(),
                raw_query,
                if_none_match,
            )
            .await
        }
        (Method::GET, ["bbox", bbox_seg, dims_seg]) => match parse_dims_ext(dims_seg) {
            Ok((dims, ext)) => {
                handle_bbox(
                    engine,
                    &q,
                    &percent_decode(bbox_seg),
                    Some(dims),
                    ext,
                    raw_query,
                    if_none_match,
                )
                .await
            }
            Err(e) => Err(e),
        },
        (Method::GET, ["contours"]) => {
            handle_get_contours(engine, &q, raw_query, if_none_match).await
        }
        // POST batch points (#733), profile, & feature route (#374)
        (Method::POST, ["points"]) => {
            handle_post_points(io, &q, post_body.unwrap_or_default()).await
        }
        (_, ["points"]) => {
            return super::super::method_not_allowed_resp("POST");
        }
        (Method::POST, ["profile"]) => {
            handle_post_profile(io, &q, raw_query, post_body.unwrap_or_default()).await
        }
        (_, ["profile"]) => {
            return super::super::method_not_allowed_resp("POST");
        }
        (Method::POST, ["feature"]) => {
            handle_post_feature(engine, &q, None, None, post_body.unwrap_or_default()).await
        }
        (Method::POST, [seg]) if seg.starts_with("feature.") => {
            let ext = seg.strip_prefix("feature.");
            handle_post_feature(engine, &q, None, ext, post_body.unwrap_or_default()).await
        }
        (Method::POST, ["feature", dims_seg]) => match parse_dims_ext(dims_seg) {
            Ok((dims, ext)) => {
                handle_post_feature(engine, &q, Some(dims), ext, post_body.unwrap_or_default())
                    .await
            }
            Err(e) => Err(e),
        },
        _ => {
            return Response::builder()
                .status(StatusCode::NOT_FOUND)
                .header(CONTENT_TYPE, HeaderValue::from_static("application/json"))
                .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
                .body(super::super::RespBody::Full(Full::new(Bytes::from(
                    r#"{"detail":"Zarr route not found"}"#,
                ))))
                .unwrap();
        }
    };

    let mut resp = match result {
        Ok(resp) => resp.map(super::super::RespBody::Full),
        Err(err) => zarr_error_to_response(&err).map(super::super::RespBody::Full),
    };
    if resp.status() == StatusCode::NOT_MODIFIED {
        engine
            .stats
            .http_304_not_modified
            .fetch_add(1, Ordering::Relaxed);
    }
    if is_head {
        strip_head_body(&mut resp);
    }
    resp
}
