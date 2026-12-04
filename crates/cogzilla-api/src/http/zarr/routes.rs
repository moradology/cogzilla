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
        if !matches!(resp.status(), StatusCode::NOT_MODIFIED | StatusCode::NO_CONTENT)
            && !resp.headers().contains_key(hyper::header::CONTENT_LENGTH)
            && let Some(len) = resp.body().size_hint().exact()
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{EngineError, TileEngine};
    use crate::http::query::{FamilyParams, parse_zarr_request};
    use crate::http::{RequestCtx, RespBody};
    use crate::tile_cache::CachedTile;
    use http_body_util::BodyExt;
    use hyper::header::{ALLOW, CONTENT_LENGTH};
    use serde_json::{Value, json};
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::sync::atomic::AtomicU64;

    struct TempDirGuard(PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn make_temp_dir(tag: &str) -> TempDirGuard {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "cogzilla_zarr_routes_test_{}_{}_{}",
            std::process::id(),
            tag,
            id
        ));
        std::fs::create_dir_all(&dir).unwrap();
        TempDirGuard(dir)
    }

    fn write_minimal_zarr_v3(dir: &std::path::Path) -> String {
        std::fs::create_dir_all(dir.join("x/c")).unwrap();
        std::fs::create_dir_all(dir.join("y/c")).unwrap();
        std::fs::create_dir_all(dir.join("band/c/0")).unwrap();
        let xs: [f64; 2] = [0.5, 1.5];
        let ys: [f64; 2] = [1.5, 0.5];
        let vals: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
        let root = json!({
            "zarr_format": 3,
            "node_type": "group",
            "attributes": {"crs": "EPSG:4326"},
            "consolidated_metadata": {
                "kind": "inline",
                "metadata": {
                    "x": {
                        "zarr_format": 3, "node_type": "array", "shape": [2],
                        "data_type": "float64",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}},
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                        "fill_value": "NaN",
                        "dimension_names": ["x"],
                        "attributes": {}
                    },
                    "y": {
                        "zarr_format": 3, "node_type": "array", "shape": [2],
                        "data_type": "float64",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}},
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                        "fill_value": "NaN",
                        "dimension_names": ["y"],
                        "attributes": {}
                    },
                    "band": {
                        "zarr_format": 3, "node_type": "array", "shape": [2, 2],
                        "data_type": "float32",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                        "fill_value": "NaN",
                        "dimension_names": ["y", "x"],
                        "attributes": {}
                    }
                }
            }
        });
        std::fs::write(dir.join("zarr.json"), serde_json::to_vec(&root).unwrap()).unwrap();
        std::fs::write(dir.join("x/c/0"), xs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        std::fs::write(dir.join("y/c/0"), ys.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        std::fs::write(dir.join("band/c/0/0"), vals.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        dir.to_string_lossy().to_string()
    }

    async fn dispatch_zarr(
        engine: &Arc<TileEngine>,
        method: Method,
        sub: &[&str],
        raw_query: &str,
        if_none_match: Option<&str>,
        body: Bytes,
    ) -> crate::http::Resp {
        let parsed = parse_zarr_request(raw_query);
        let FamilyParams::Zarr(zp) = parsed.family else {
            unreachable!("parse_zarr_request always returns FamilyParams::Zarr");
        };
        handle(
            RequestCtx {
                engine,
                path: "/zarr",
                raw_query,
                host: "http://localhost:8080",
                forwarded_prefix: "",
                if_none_match,
            },
            method,
            sub,
            parsed.common,
            *zp,
            Request::new(Full::new(body)),
        )
        .await
    }

    #[tokio::test]
    async fn binary_ok_with_etag_sets_headers_and_handles_if_none_match() {
        let body = Bytes::from_static(b"tile-payload");
        let resp = binary_ok_with_etag(body.clone(), "image/png", "key-a", None);
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers().get(CONTENT_TYPE).unwrap(), "image/png");
        assert_eq!(resp.headers().get(ACCESS_CONTROL_ALLOW_ORIGIN).unwrap(), "*");
        assert!(resp.headers().get(CACHE_CONTROL).is_some());
        let etag = resp.headers().get(ETAG).unwrap().to_str().unwrap().to_string();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(bytes, body);

        // Matching ETag -> 304 Not Modified with empty body.
        let resp_304 = binary_ok_with_etag(body.clone(), "image/png", "key-a", Some(&etag));
        assert_eq!(resp_304.status(), StatusCode::NOT_MODIFIED);
        assert_eq!(resp_304.headers().get(ETAG).unwrap().to_str().unwrap(), etag);
        assert_eq!(resp_304.headers().get(ACCESS_CONTROL_ALLOW_ORIGIN).unwrap(), "*");
        assert!(resp_304.into_body().collect().await.unwrap().to_bytes().is_empty());

        // Non-matching ETag -> 200 OK.
        let resp_miss = binary_ok_with_etag(body.clone(), "image/png", "key-a", Some("\"other\""));
        assert_eq!(resp_miss.status(), StatusCode::OK);

        // Different etag_key produces a distinct ETag.
        let resp_b = binary_ok_with_etag(body, "image/png", "key-b", None);
        assert_ne!(resp_b.headers().get(ETAG).unwrap().to_str().unwrap(), etag);
    }

    #[tokio::test]
    async fn binary_ok_from_cached_tile_uses_stored_or_computed_etag() {
        let tile_with_etag = CachedTile {
            bytes: Bytes::from_static(b"abc"),
            content_type: "image/png",
            etag: Some(HeaderValue::from_static("\"custom-etag\"")),
            has_failed_assets: false,
            extra_headers: Arc::from([]),
        };
        let resp_304 = binary_ok_from_cached_tile(tile_with_etag, Some("\"custom-etag\""));
        assert_eq!(resp_304.status(), StatusCode::NOT_MODIFIED);
        assert_eq!(resp_304.headers().get(ETAG).unwrap(), "\"custom-etag\"");

        let tile_no_etag = CachedTile {
            bytes: Bytes::from_static(b"xyz"),
            content_type: "image/webp",
            etag: None,
            has_failed_assets: false,
            extra_headers: Arc::from([]),
        };
        let resp_ok = binary_ok_from_cached_tile(tile_no_etag, None);
        assert_eq!(resp_ok.status(), StatusCode::OK);
        assert_eq!(resp_ok.headers().get(CONTENT_TYPE).unwrap(), "image/webp");
        assert!(resp_ok.headers().get(ETAG).is_some());
    }

    #[tokio::test]
    async fn finish_head_strips_body_and_sets_content_length_only_when_head() {
        let make_resp = || Response::new(RespBody::Full(Full::new(Bytes::from_static(b"hello world"))));

        // Non-HEAD leaves body intact.
        let r_get = finish_head(make_resp(), false);
        assert!(r_get.headers().get(CONTENT_LENGTH).is_none());
        assert_eq!(r_get.into_body().collect().await.unwrap().to_bytes(), Bytes::from_static(b"hello world"));

        // HEAD sets Content-Length to exact body length and empties body.
        let r_head = finish_head(make_resp(), true);
        assert_eq!(r_head.headers().get(CONTENT_LENGTH).unwrap(), "11");
        assert!(r_head.into_body().collect().await.unwrap().to_bytes().is_empty());

        // HEAD preserves an explicit pre-existing Content-Length.
        let mut preset = make_resp();
        preset.headers_mut().insert(CONTENT_LENGTH, HeaderValue::from_static("999"));
        let r_preset = finish_head(preset, true);
        assert_eq!(r_preset.headers().get(CONTENT_LENGTH).unwrap(), "999");
        assert!(r_preset.into_body().collect().await.unwrap().to_bytes().is_empty());

        // HEAD on 304 Not Modified and 204 No Content must not synthesize Content-Length: 0.
        for status in [StatusCode::NOT_MODIFIED, StatusCode::NO_CONTENT] {
            let mut empty = Response::new(RespBody::Full(Full::new(Bytes::new())));
            *empty.status_mut() = status;
            let r = finish_head(empty, true);
            assert_eq!(r.status(), status);
            assert!(
                r.headers().get(CONTENT_LENGTH).is_none(),
                "HEAD {status} must not attach Content-Length"
            );
            assert!(r.into_body().collect().await.unwrap().to_bytes().is_empty());
        }
    }

    #[tokio::test]
    async fn finish_engine_resp_maps_errors_records_cap_refusals_and_handles_head() {
        let engine = TileEngine::new(1024 * 1024);
        let caches = &engine.tiler.zarr_caches;

        let ok_r = finish_engine_resp(
            caches,
            Ok(Response::new(RespBody::Full(Full::new(Bytes::from_static(b"1234"))))),
            true,
        );
        assert_eq!(ok_r.status(), StatusCode::OK);
        assert_eq!(ok_r.headers().get(CONTENT_LENGTH).unwrap(), "4");
        assert!(ok_r.into_body().collect().await.unwrap().to_bytes().is_empty());

        let before = caches.metrics.cap_refusals.load(Ordering::Relaxed);
        let cap_err = EngineError::Zarr(ZarrError::CapExceeded {
            kind: "chunks",
            computed: 100,
            cap: 10,
        });
        let err_r = finish_engine_resp(caches, Err(cap_err), false);
        assert_eq!(err_r.status(), StatusCode::BAD_REQUEST);
        assert_eq!(caches.metrics.cap_refusals.load(Ordering::Relaxed), before + 1);
    }

    #[tokio::test]
    async fn handle_rejects_invalid_resampling_and_enforces_method_not_allowed_and_404() {
        let engine = Arc::new(TileEngine::new(1024 * 1024));

        // Invalid resampling method -> 400 (and HEAD strips body with Content-Length).
        let resp_resamp = dispatch_zarr(&engine, Method::HEAD, &["info"], "resampling=not_a_mode", None, Bytes::new()).await;
        assert_eq!(resp_resamp.status(), StatusCode::BAD_REQUEST);
        assert!(resp_resamp.headers().get(CONTENT_LENGTH).is_some());
        assert!(resp_resamp.into_body().collect().await.unwrap().to_bytes().is_empty());

        // 405 Method Not Allowed routes with exact Allow headers.
        let ts_get = dispatch_zarr(&engine, Method::GET, &["timeseries"], "", None, Bytes::new()).await;
        assert_eq!(ts_get.status(), StatusCode::METHOD_NOT_ALLOWED);
        assert_eq!(ts_get.headers().get(ALLOW).unwrap(), "POST");

        let ts_pt_post = dispatch_zarr(&engine, Method::POST, &["timeseries", "0,0"], "", None, Bytes::new()).await;
        assert_eq!(ts_pt_post.status(), StatusCode::METHOD_NOT_ALLOWED);
        assert_eq!(ts_pt_post.headers().get(ALLOW).unwrap(), "GET, HEAD");

        let pts_get = dispatch_zarr(&engine, Method::GET, &["points"], "", None, Bytes::new()).await;
        assert_eq!(pts_get.status(), StatusCode::METHOD_NOT_ALLOWED);
        assert_eq!(pts_get.headers().get(ALLOW).unwrap(), "POST");

        let prof_get = dispatch_zarr(&engine, Method::GET, &["profile"], "", None, Bytes::new()).await;
        assert_eq!(prof_get.status(), StatusCode::METHOD_NOT_ALLOWED);
        assert_eq!(prof_get.headers().get(ALLOW).unwrap(), "POST");

        // Unknown route -> 404 JSON with CORS header.
        let r_404 = dispatch_zarr(&engine, Method::GET, &["no-such-route"], "", None, Bytes::new()).await;
        assert_eq!(r_404.status(), StatusCode::NOT_FOUND);
        assert_eq!(r_404.headers().get(CONTENT_TYPE).unwrap(), "application/json");
        assert_eq!(r_404.headers().get(ACCESS_CONTROL_ALLOW_ORIGIN).unwrap(), "*");
        let body_404: Value = serde_json::from_slice(&r_404.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(body_404["detail"], "Zarr route not found");

        // Invalid dims_seg on preview, bbox, and feature -> 400 Bad Request.
        for (method, sub) in [
            (Method::GET, &["preview", "not-dims"][..]),
            (Method::GET, &["bbox", "0,0,1,1", "not-dims"][..]),
            (Method::POST, &["feature", "not-dims"][..]),
        ] {
            let r = dispatch_zarr(&engine, method, sub, "", None, Bytes::new()).await;
            assert_eq!(r.status(), StatusCode::BAD_REQUEST, "expected 400 for {sub:?}");
        }
    }

    #[tokio::test]
    async fn handle_dispatches_map_html_and_local_zarr_info_head_and_304_counter() {
        let engine = Arc::new(TileEngine::new(1024 * 1024));

        // GET and HEAD on /zarr/map.html succeed without a backing store.
        let map_get = dispatch_zarr(&engine, Method::GET, &["map.html"], "url=file:///tmp/x.zarr", None, Bytes::new()).await;
        assert_eq!(map_get.status(), StatusCode::OK);
        let map_bytes = map_get.into_body().collect().await.unwrap().to_bytes();
        assert!(!map_bytes.is_empty());

        let map_head = dispatch_zarr(&engine, Method::HEAD, &["WebMercatorQuad", "map.html"], "url=file:///tmp/x.zarr", None, Bytes::new()).await;
        assert_eq!(map_head.status(), StatusCode::OK);
        assert_eq!(
            map_head.headers().get(CONTENT_LENGTH).unwrap().to_str().unwrap().parse::<usize>().unwrap(),
            map_bytes.len()
        );
        assert!(map_head.into_body().collect().await.unwrap().to_bytes().is_empty());

        // Local Zarr v3 store: GET info, HEAD info, GET preview -> 200, then 304 increments stats counter.
        let tmp = make_temp_dir("dispatch");
        let store = write_minimal_zarr_v3(&tmp.0);
        let q = format!("url={store}&variable=band");

        let info_get = dispatch_zarr(&engine, Method::GET, &["info"], &q, None, Bytes::new()).await;
        assert_eq!(info_get.status(), StatusCode::OK);
        let info_body: Value = serde_json::from_slice(&info_get.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(info_body["width"], 2);
        assert_eq!(info_body["height"], 2);

        let info_head = dispatch_zarr(&engine, Method::HEAD, &["info"], &q, None, Bytes::new()).await;
        assert_eq!(info_head.status(), StatusCode::OK);
        assert!(info_head.headers().get(CONTENT_LENGTH).is_some());
        assert!(info_head.into_body().collect().await.unwrap().to_bytes().is_empty());

        let prev_200 = dispatch_zarr(&engine, Method::GET, &["preview.png"], &q, None, Bytes::new()).await;
        assert_eq!(prev_200.status(), StatusCode::OK);
        let etag = prev_200.headers().get(ETAG).unwrap().to_str().unwrap().to_string();

        let before_304 = engine.stats.http_304_not_modified.load(Ordering::Relaxed);
        let prev_304 = dispatch_zarr(&engine, Method::GET, &["preview.png"], &q, Some(&etag), Bytes::new()).await;
        assert_eq!(prev_304.status(), StatusCode::NOT_MODIFIED);
        assert_eq!(engine.stats.http_304_not_modified.load(Ordering::Relaxed), before_304 + 1);

        let prev_head_304 = dispatch_zarr(&engine, Method::HEAD, &["preview.png"], &q, Some(&etag), Bytes::new()).await;
        assert_eq!(prev_head_304.status(), StatusCode::NOT_MODIFIED);
        assert!(prev_head_304.headers().get(CONTENT_LENGTH).is_none());
        assert_eq!(engine.stats.http_304_not_modified.load(Ordering::Relaxed), before_304 + 2);
    }
}
