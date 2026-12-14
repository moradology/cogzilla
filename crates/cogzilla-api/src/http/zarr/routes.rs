//! HTTP route dispatcher and response/ETag helpers for `/zarr/*`.

use bytes::Bytes;
use cogzilla_tiler::zarr::{parse_dims_ext, split_bbox_ext};
use http_body_util::Full;
use hyper::header::{ACCESS_CONTROL_ALLOW_ORIGIN, CONTENT_TYPE, HeaderValue};
use hyper::{Method, Request, Response, StatusCode};

use super::metadata::{
    handle_bounds, handle_dataset_coordinate, handle_dataset_dict, handle_dataset_dimensions,
    handle_dataset_keys, handle_info, handle_map_html, handle_tilejson, handle_tileset,
    handle_tileset_list, handle_validate, handle_wmts,
};
use super::query::ZarrQuery;
use super::record_zarr_cap_refusal;
use super::render::{
    ZarrTileReq, handle_bbox, handle_get_contours, handle_point, handle_preview, handle_tile,
};
use super::stats::{
    handle_post_feature, handle_post_points, handle_post_profile, handle_statistics,
};
use super::timeseries::{handle_get_timeseries_point, handle_post_timeseries};
use crate::http::parsing::percent_decode;
use cogzilla_tiler::TilerError;

fn record_engine_zarr_cap_refusal(caches: &cogzilla_tiler::zarr::ZarrCaches, err: &TilerError) {
    match err {
        TilerError::Zarr(z) => record_zarr_cap_refusal(caches, z),
        TilerError::Shared(inner) => record_engine_zarr_cap_refusal(caches, inner),
        _ => {}
    }
}

fn finish_engine_resp(
    caches: &cogzilla_tiler::zarr::ZarrCaches,
    res: Result<super::super::Resp, TilerError>,
) -> super::super::Resp {
    res.unwrap_or_else(|e| {
        record_engine_zarr_cap_refusal(caches, &e);
        let mut resp = crate::http::responses::error_to_http_response(&e);
        super::super::html::append_vary_accept(resp.headers_mut());
        resp
    })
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
        ..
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
    let fut: std::pin::Pin<Box<dyn std::future::Future<Output = super::super::Resp> + Send + '_>> =
        Box::pin(async move {
            let caches = &engine.tiler.zarr_caches;
            let q = ZarrQuery::from_parts(pq, zp);
            if let Err(err) = q.validate_resample() {
                return finish_engine_resp(caches, Err(err.into()));
            }

            if (method == Method::GET || method == Method::POST) && sub == ["statistics"] {
                let r = handle_statistics(
                    engine,
                    &method,
                    &q,
                    accept_hdr.as_deref(),
                    post_body.unwrap_or_default(),
                )
                .await;
                return finish_engine_resp(caches, r);
            }
            if sub == ["timeseries"] {
                if method != Method::POST {
                    return crate::http::ogc::method_not_allowed_resp("POST");
                }
                let r = handle_post_timeseries(
                    engine,
                    &q,
                    accept_hdr.as_deref(),
                    post_body.unwrap_or_default(),
                )
                .await;
                return finish_engine_resp(caches, r);
            }
            if let ["timeseries", coords] = sub {
                if method != Method::GET {
                    return crate::http::ogc::method_not_allowed_resp("GET, HEAD");
                }
                let r = handle_get_timeseries_point(
                    engine,
                    &q,
                    &percent_decode(coords),
                    accept_hdr.as_deref(),
                )
                .await;
                return finish_engine_resp(caches, r);
            }

            let result: Result<Response<Full<Bytes>>, TilerError> = match (method, sub) {
                (Method::GET, ["info"]) => handle_info(engine, &q, false).await.map_err(Into::into),
                (Method::GET, ["info.geojson"]) => {
                    handle_info(engine, &q, true).await.map_err(Into::into)
                }
                (Method::GET, ["bounds"]) => handle_bounds(engine, &q).await.map_err(Into::into),
                (Method::GET, ["validate"]) => {
                    handle_validate(engine, &q).await.map_err(Into::into)
                }
                (Method::GET, ["dataset"]) | (Method::GET, ["dataset", "keys"]) => {
                    handle_dataset_keys(engine, &q).await.map_err(Into::into)
                }
                (Method::GET, ["dataset", "dict"]) => {
                    handle_dataset_dict(engine, &q).await.map_err(Into::into)
                }
                (Method::GET, ["dataset", "dimensions"]) => handle_dataset_dimensions(engine, &q)
                    .await
                    .map_err(Into::into),
                (Method::GET, ["dataset", "coordinates", name]) => {
                    handle_dataset_coordinate(engine, &q, &percent_decode(name))
                        .await
                        .map_err(Into::into)
                }
                (Method::GET, ["tiles"]) => handle_tileset_list(engine, &q, host, raw_query)
                    .await
                    .map_err(Into::into),
                (Method::GET, ["tiles", tms]) => handle_tileset(engine, &q, tms, host, raw_query)
                    .await
                    .map_err(Into::into),
                (Method::GET, ["tilejson.json"]) => {
                    handle_tilejson(engine, &q, "WebMercatorQuad", host, raw_query)
                        .await
                        .map_err(Into::into)
                }
                (Method::GET, [tms, "tilejson.json"]) => {
                    handle_tilejson(engine, &q, tms, host, raw_query)
                        .await
                        .map_err(Into::into)
                }
                (Method::GET, ["map.html"]) => {
                    handle_map_html("WebMercatorQuad", host, raw_query).map_err(Into::into)
                }
                (Method::GET, [tms, "map.html"]) => {
                    handle_map_html(tms, host, raw_query).map_err(Into::into)
                }
                (Method::GET, ["WMTSCapabilities.xml"]) => {
                    handle_wmts(engine, &q, "WebMercatorQuad", host, raw_query)
                        .await
                        .map_err(Into::into)
                }
                (Method::GET, [tms, "WMTSCapabilities.xml"]) => {
                    handle_wmts(engine, &q, tms, host, raw_query)
                        .await
                        .map_err(Into::into)
                }
                (Method::GET, ["tiles", tms, zs, xs, ys]) => {
                    handle_tile(
                        engine,
                        &q,
                        &ZarrTileReq {
                            path,
                            tms_id: tms,
                            zs,
                            xs,
                            ys,
                            raw_query,
                            if_none_match,
                        },
                    )
                    .await
                }
                (Method::GET, ["tiles", zs, xs, ys]) => {
                    handle_tile(
                        engine,
                        &q,
                        &ZarrTileReq {
                            path,
                            tms_id: "WebMercatorQuad",
                            zs,
                            xs,
                            ys,
                            raw_query,
                            if_none_match,
                        },
                    )
                    .await
                }
                (Method::GET, ["point", coords]) => {
                    handle_point(engine, &q, &percent_decode(coords))
                        .await
                        .map_err(Into::into)
                }
                (Method::GET, ["preview"]) => {
                    handle_preview(engine, &q, None, None, raw_query, if_none_match).await
                }
                (Method::GET, [seg]) if seg.starts_with("preview.") => {
                    handle_preview(
                        engine,
                        &q,
                        None,
                        seg.strip_prefix("preview."),
                        raw_query,
                        if_none_match,
                    )
                    .await
                }
                (Method::GET, ["preview", dims_seg]) => match parse_dims_ext(dims_seg) {
                    Ok((dims, ext)) => {
                        handle_preview(engine, &q, Some(dims), ext, raw_query, if_none_match).await
                    }
                    Err(e) => Err(e.into()),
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
                    Err(e) => Err(e.into()),
                },
                (Method::GET, ["contours"]) => {
                    handle_get_contours(engine, &q, raw_query, if_none_match).await
                }
                (Method::POST, ["points"]) => {
                    return finish_engine_resp(
                        caches,
                        handle_post_points(engine, &q, post_body.unwrap_or_default()).await,
                    );
                }
                (_, ["points"]) => return crate::http::ogc::method_not_allowed_resp("POST"),
                (Method::POST, ["profile"]) => {
                    return finish_engine_resp(
                        caches,
                        handle_post_profile(engine, &q, post_body.unwrap_or_default()).await,
                    );
                }
                (_, ["profile"]) => return crate::http::ogc::method_not_allowed_resp("POST"),
                (Method::POST, ["feature"]) => {
                    handle_post_feature(engine, &q, None, None, post_body.unwrap_or_default()).await
                }
                (Method::POST, [seg]) if seg.starts_with("feature.") => {
                    handle_post_feature(
                        engine,
                        &q,
                        None,
                        seg.strip_prefix("feature."),
                        post_body.unwrap_or_default(),
                    )
                    .await
                }
                (Method::POST, ["feature", dims_seg]) => match parse_dims_ext(dims_seg) {
                    Ok((dims, ext)) => {
                        handle_post_feature(
                            engine,
                            &q,
                            Some(dims),
                            ext,
                            post_body.unwrap_or_default(),
                        )
                        .await
                    }
                    Err(e) => Err(e.into()),
                },
                _ => {
                    let mut resp = Response::new(super::super::RespBody::Full(Full::new(
                        Bytes::from(r#"{"detail":"Zarr route not found"}"#),
                    )));
                    *resp.status_mut() = StatusCode::NOT_FOUND;
                    resp.headers_mut()
                        .insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
                    resp.headers_mut()
                        .insert(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
                    return resp;
                }
            };

            finish_engine_resp(
                caches,
                result.map(|resp| resp.map(super::super::RespBody::Full)),
            )
        });
    fut.await
}

#[cfg(test)]
mod tests;
