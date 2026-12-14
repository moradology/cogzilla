use super::super::test_fixtures::{make_temp_dir, write_geo_zarr_v3_grid};
use super::*;
use crate::engine::TileEngine;
use crate::http::query::{FamilyParams, parse_zarr_request};
use crate::http::{RequestCtx, RespBody, handle_request};
use cogzilla_tiler::TilerError;
use cogzilla_zarr::ZarrError;
use http_body_util::BodyExt;
use hyper::header::{ALLOW, CONTENT_LENGTH, ETAG};
use serde_json::Value;
use std::sync::Arc;
use std::sync::atomic::Ordering;

async fn send_router_zarr(
    engine: &Arc<TileEngine>,
    method: Method,
    path: &str,
    query: &str,
    if_none_match: Option<&str>,
) -> crate::http::Resp {
    let uri = if query.is_empty() {
        path.to_string()
    } else {
        format!("{path}?{query}")
    };
    let mut builder = Request::builder().method(method).uri(uri);
    if let Some(inm) = if_none_match {
        builder = builder.header(hyper::header::IF_NONE_MATCH, inm);
    }
    let req = builder.body(Full::new(Bytes::new())).unwrap();
    handle_request(Arc::clone(engine), req).await.unwrap()
}

fn write_minimal_zarr_v3(dir: &std::path::Path) -> String {
    write_geo_zarr_v3_grid(dir, &[0.5, 1.5], &[1.5, 0.5], &[1.0, 2.0, 3.0, 4.0])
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
            #[cfg(feature = "pgstac")]
            query_pairs: &[],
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
async fn finish_engine_resp_maps_errors_and_records_cap_refusals() {
    let engine = TileEngine::new(1024 * 1024);
    let caches = &engine.tiler.zarr_caches;

    let ok_r = finish_engine_resp(
        caches,
        Ok(Response::new(RespBody::Full(Full::new(
            Bytes::from_static(b"1234"),
        )))),
    );
    assert_eq!(ok_r.status(), StatusCode::OK);
    assert_eq!(
        ok_r.into_body().collect().await.unwrap().to_bytes(),
        Bytes::from_static(b"1234")
    );

    let before = caches.metrics.cap_refusals.load(Ordering::Relaxed);
    let cap_err = TilerError::Zarr(ZarrError::CapExceeded {
        kind: "chunks",
        computed: 100,
        cap: 10,
    });
    let err_r = finish_engine_resp(caches, Err(cap_err));
    assert_eq!(err_r.status(), StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(
        caches.metrics.cap_refusals.load(Ordering::Relaxed),
        before + 1
    );

    let shared_cap = TilerError::Shared(Arc::new(TilerError::Zarr(ZarrError::CapExceeded {
        kind: "chunks",
        computed: 100,
        cap: 10,
    })));
    assert_eq!(
        finish_engine_resp(caches, Err(shared_cap)).status(),
        StatusCode::PAYLOAD_TOO_LARGE
    );
    assert_eq!(
        caches.metrics.cap_refusals.load(Ordering::Relaxed),
        before + 2
    );

    let busy = || cogzilla_rt::WorkError::Busy {
        needed: 128,
        available: 64,
        limit: 256,
    };
    for err in [
        TilerError::Zarr(ZarrError::Work(busy())),
        TilerError::Shared(Arc::new(TilerError::Zarr(ZarrError::Work(busy())))),
        TilerError::Work(busy()),
    ] {
        let r = finish_engine_resp(caches, Err(err));
        assert_eq!(r.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(r.headers().get(hyper::header::RETRY_AFTER).unwrap(), "1");
    }
}

#[tokio::test]
async fn handle_rejects_invalid_resampling_and_enforces_method_not_allowed_and_404() {
    let engine = Arc::new(TileEngine::new(1024 * 1024));

    // Invalid resampling method -> 400 from zarr::handle directly, 422 via outer router (with HEAD stripping + Content-Length).
    let resp_resamp_inner = dispatch_zarr(
        &engine,
        Method::GET,
        &["info"],
        "resampling=not_a_mode",
        None,
        Bytes::new(),
    )
    .await;
    assert_eq!(resp_resamp_inner.status(), StatusCode::BAD_REQUEST);
    let resp_resamp_head = send_router_zarr(
        &engine,
        Method::HEAD,
        "/zarr/info",
        "resampling=not_a_mode",
        None,
    )
    .await;
    assert_eq!(resp_resamp_head.status(), StatusCode::UNPROCESSABLE_ENTITY);
    assert!(resp_resamp_head.headers().get(CONTENT_LENGTH).is_some());
    assert!(
        resp_resamp_head
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .is_empty()
    );

    // 405 Method Not Allowed routes with exact Allow headers.
    let ts_get = dispatch_zarr(
        &engine,
        Method::GET,
        &["timeseries"],
        "",
        None,
        Bytes::new(),
    )
    .await;
    assert_eq!(ts_get.status(), StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(ts_get.headers().get(ALLOW).unwrap(), "POST");

    let ts_pt_post = dispatch_zarr(
        &engine,
        Method::POST,
        &["timeseries", "0,0"],
        "",
        None,
        Bytes::new(),
    )
    .await;
    assert_eq!(ts_pt_post.status(), StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(ts_pt_post.headers().get(ALLOW).unwrap(), "GET, HEAD");

    let pts_get = dispatch_zarr(&engine, Method::GET, &["points"], "", None, Bytes::new()).await;
    assert_eq!(pts_get.status(), StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(pts_get.headers().get(ALLOW).unwrap(), "POST");

    let prof_get = dispatch_zarr(&engine, Method::GET, &["profile"], "", None, Bytes::new()).await;
    assert_eq!(prof_get.status(), StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(prof_get.headers().get(ALLOW).unwrap(), "POST");

    // Unknown route -> 404 JSON with CORS header.
    let r_404 = dispatch_zarr(
        &engine,
        Method::GET,
        &["no-such-route"],
        "",
        None,
        Bytes::new(),
    )
    .await;
    assert_eq!(r_404.status(), StatusCode::NOT_FOUND);
    assert_eq!(
        r_404.headers().get(CONTENT_TYPE).unwrap(),
        "application/json"
    );
    assert_eq!(
        r_404.headers().get(ACCESS_CONTROL_ALLOW_ORIGIN).unwrap(),
        "*"
    );
    let body_404: Value =
        serde_json::from_slice(&r_404.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(body_404["detail"], "Zarr route not found");

    // Invalid dims_seg on preview, bbox, and feature -> 400 Bad Request.
    for (method, sub) in [
        (Method::GET, &["preview", "not-dims"][..]),
        (Method::GET, &["bbox", "0,0,1,1", "not-dims"][..]),
        (Method::POST, &["feature", "not-dims"][..]),
    ] {
        let r = dispatch_zarr(&engine, method, sub, "", None, Bytes::new()).await;
        assert_eq!(
            r.status(),
            StatusCode::BAD_REQUEST,
            "expected 400 for {sub:?}"
        );
    }
}

#[tokio::test]
async fn handle_dispatches_map_html_and_local_zarr_info_head_and_304_counter() {
    let engine = Arc::new(TileEngine::new(1024 * 1024));

    // GET and HEAD on /zarr/map.html succeed without a backing store (HEAD stripped by router).
    let map_get = send_router_zarr(
        &engine,
        Method::GET,
        "/zarr/map.html",
        "url=file:///tmp/x.zarr",
        None,
    )
    .await;
    assert_eq!(map_get.status(), StatusCode::OK);
    let map_bytes = map_get.into_body().collect().await.unwrap().to_bytes();
    assert!(!map_bytes.is_empty());

    let map_head = send_router_zarr(
        &engine,
        Method::HEAD,
        "/zarr/WebMercatorQuad/map.html",
        "url=file:///tmp/x.zarr",
        None,
    )
    .await;
    assert_eq!(map_head.status(), StatusCode::OK);
    assert_eq!(
        map_head
            .headers()
            .get(CONTENT_LENGTH)
            .unwrap()
            .to_str()
            .unwrap()
            .parse::<usize>()
            .unwrap(),
        map_bytes.len()
    );
    assert!(
        map_head
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .is_empty()
    );

    // Local Zarr v3 store: GET info, HEAD info, GET preview -> 200, then 304 increments stats counter via router.
    let tmp = make_temp_dir("dispatch");
    let store = write_minimal_zarr_v3(&tmp.0);
    let q = format!("url={store}&variable=band");

    let info_get = send_router_zarr(&engine, Method::GET, "/zarr/info", &q, None).await;
    assert_eq!(info_get.status(), StatusCode::OK);
    let info_body: Value =
        serde_json::from_slice(&info_get.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(info_body["width"], 2);
    assert_eq!(info_body["height"], 2);

    let info_head = send_router_zarr(&engine, Method::HEAD, "/zarr/info", &q, None).await;
    assert_eq!(info_head.status(), StatusCode::OK);
    assert!(info_head.headers().get(CONTENT_LENGTH).is_some());
    assert!(
        info_head
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .is_empty()
    );

    let prev_200 = send_router_zarr(&engine, Method::GET, "/zarr/preview.png", &q, None).await;
    assert_eq!(prev_200.status(), StatusCode::OK);
    let etag = prev_200
        .headers()
        .get(ETAG)
        .unwrap()
        .to_str()
        .unwrap()
        .to_string();

    let before_304 = engine.stats.http_304_not_modified.load(Ordering::Relaxed);
    let prev_304 =
        send_router_zarr(&engine, Method::GET, "/zarr/preview.png", &q, Some(&etag)).await;
    assert_eq!(prev_304.status(), StatusCode::NOT_MODIFIED);
    assert_eq!(
        engine.stats.http_304_not_modified.load(Ordering::Relaxed),
        before_304 + 1
    );

    let prev_head_304 =
        send_router_zarr(&engine, Method::HEAD, "/zarr/preview.png", &q, Some(&etag)).await;
    assert_eq!(prev_head_304.status(), StatusCode::NOT_MODIFIED);
    assert!(prev_head_304.headers().get(CONTENT_LENGTH).is_none());
    assert_eq!(
        engine.stats.http_304_not_modified.load(Ordering::Relaxed),
        before_304 + 2
    );
}
