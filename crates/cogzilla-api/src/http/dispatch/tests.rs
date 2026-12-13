use super::*;
use hyper::header::{AUTHORIZATION, HeaderMap, WWW_AUTHENTICATE};

#[test]
fn admin_clear_cache_auth_enforces_token_and_stays_open_when_unset() {
    let engine = TileEngine::new(1024 * 1024);
    let dummy_item = Arc::new(cogzilla_tiler::stac_item_from_json(
        &serde_json::json!({"type": "Feature", "id": "sentinel", "assets": {}}),
        "/tmp/sentinel.json",
    ));

    // 1. Token configured: missing / wrong headers return 401 and leave caches intact.
    engine
        .stac_cache
        .insert("k".into(), Arc::clone(&dummy_item));
    let resp_missing = admin_clear_cache_response(&engine, &HeaderMap::new(), Some("s3cr3t"));
    assert_eq!(resp_missing.status(), StatusCode::UNAUTHORIZED);
    assert_eq!(
        resp_missing.headers().get(WWW_AUTHENTICATE).unwrap(),
        "Bearer"
    );
    assert_eq!(
        resp_missing.headers().get(CACHE_CONTROL).unwrap(),
        "no-store"
    );
    assert_eq!(
        engine.stac_cache.len(),
        1,
        "unauthorized request must not clear caches"
    );

    let mut wrong_hdrs = HeaderMap::new();
    wrong_hdrs.insert(AUTHORIZATION, HeaderValue::from_static("Bearer wrong"));
    let resp_wrong = admin_clear_cache_response(&engine, &wrong_hdrs, Some("s3cr3t"));
    assert_eq!(resp_wrong.status(), StatusCode::UNAUTHORIZED);
    assert_eq!(engine.stac_cache.len(), 1);

    let mut prefix_hdrs = HeaderMap::new();
    prefix_hdrs.insert(AUTHORIZATION, HeaderValue::from_static("Bearer s3cr3"));
    assert_eq!(
        admin_clear_cache_response(&engine, &prefix_hdrs, Some("s3cr3t")).status(),
        StatusCode::UNAUTHORIZED
    );

    // 2. Valid Authorization: Bearer <token> returns 200 and clears caches.
    let mut bearer_hdrs = HeaderMap::new();
    bearer_hdrs.insert(AUTHORIZATION, HeaderValue::from_static("Bearer s3cr3t"));
    let resp_bearer = admin_clear_cache_response(&engine, &bearer_hdrs, Some("s3cr3t"));
    assert_eq!(resp_bearer.status(), StatusCode::OK);
    assert!(engine.stac_cache.is_empty());

    // 3. Valid X-Admin-Token: <token> also returns 200 and clears caches.
    engine
        .stac_cache
        .insert("k".into(), Arc::clone(&dummy_item));
    let mut xtok_hdrs = HeaderMap::new();
    xtok_hdrs.insert("x-admin-token", HeaderValue::from_static("s3cr3t"));
    let resp_xtok = admin_clear_cache_response(&engine, &xtok_hdrs, Some("s3cr3t"));
    assert_eq!(resp_xtok.status(), StatusCode::OK);
    assert!(engine.stac_cache.is_empty());

    // 4. Unset token keeps endpoint open for local dev / differential oracle.
    engine.stac_cache.insert("k".into(), dummy_item);
    let resp_open = admin_clear_cache_response(&engine, &HeaderMap::new(), None);
    assert_eq!(resp_open.status(), StatusCode::OK);
    assert!(engine.stac_cache.is_empty());
}

#[tokio::test]
async fn validate_request_query_preserves_status_and_loc_across_message_rewording() {
    use crate::http::query::{QueryErrorKind, QueryParseError};
    use http_body_util::BodyExt;

    let mut pq = query::parse_query(None);
    pq.errors.push(QueryParseError::invalid_value(
        "width",
        "completely reworded diagnostic without any prefix",
    ));
    let resp = validate_request_query(
        &["cog", "preview.png"],
        &pq,
        query::QueryDialect::StandardCogzilla,
        false,
    )
    .unwrap();
    assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(
        body["detail"][0]["loc"],
        serde_json::json!(["query", "width"])
    );
    assert_eq!(
        body["detail"][0]["msg"],
        serde_json::json!("completely reworded diagnostic without any prefix")
    );

    // Unattributed errors (e.g. minzoom > maxzoom or unknown TMS) keep loc=["query"].
    let mut pq_range = query::parse_query(None);
    pq_range.errors.push(QueryParseError::unattributed(
        QueryErrorKind::InvalidRange,
        "reworded range failure",
    ));
    let resp_range = validate_request_query(
        &["cog", "WebMercatorQuad", "tilejson.json"],
        &pq_range,
        query::QueryDialect::StandardCogzilla,
        false,
    )
    .unwrap();
    assert_eq!(resp_range.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let bytes_range = resp_range.into_body().collect().await.unwrap().to_bytes();
    let body_range: serde_json::Value = serde_json::from_slice(&bytes_range).unwrap();
    assert_eq!(body_range["detail"][0]["loc"], serde_json::json!(["query"]));

    // pgSTAC item point route skips expression parameter errors regardless of message wording.
    let mut pq_expr = query::parse_query(None);
    pq_expr.errors.push(QueryParseError::with_kind(
        "expression",
        QueryErrorKind::UnsupportedParam,
        "reworded without the word in quotes",
    ));
    assert!(
        validate_request_query(
            &["stac", "point", "0,0"],
            &pq_expr,
            query::QueryDialect::StrictTiTilerPgStac,
            true
        )
        .is_none()
    );

    // Non-expression errors on pgSTAC item point route still return 400 Bad Request.
    let mut pq_other = query::parse_query(None);
    pq_other.errors.push(QueryParseError::invalid_value(
        "nodata",
        "contains 'expression' as a red herring",
    ));
    let resp_other = validate_request_query(
        &["stac", "point", "0,0"],
        &pq_other,
        query::QueryDialect::StrictTiTilerPgStac,
        true,
    )
    .unwrap();
    assert_eq!(resp_other.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn registered_tile_geotiff_propagates_nodata_tag() {
    use cogzilla_tiff::geotiff::{GeoTiffGridSpec, write_geotiff_typed_f64};
    use cogzilla_tiler::SampleType;
    use http_body_util::{BodyExt, Full};

    let path = std::env::temp_dir().join(format!(
        "cogzilla_dispatch_registered_nodata_{}.tif",
        std::process::id()
    ));
    let tif = write_geotiff_typed_f64(
        &[10.0, 20.0, 30.0, 40.0],
        1,
        SampleType::Int64,
        GeoTiffGridSpec::uncompressed(2, 2, [-10.0, -10.0, 10.0, 10.0], 4326, false),
    );
    std::fs::write(&path, tif.as_ref()).unwrap();

    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    engine.store.register_local("demo_nodata", &path).unwrap();

    let req = Request::builder()
        .method(Method::GET)
        .uri("/tiles/demo_nodata/0/0/0.tif?nodata=9007199254740993&return_mask=false")
        .body(Full::new(Bytes::new()))
        .unwrap();
    let resp = crate::http::router::handle_request(Arc::clone(&engine), req)
        .await
        .unwrap();
    let _ = std::fs::remove_file(&path);

    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers().get(hyper::header::CONTENT_TYPE).unwrap(),
        crate::http::format::GEOTIFF_CONTENT_TYPE
    );
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let idx = cogzilla_tiff::parse_cog(&bytes).expect("parse registered tile geotiff");
    assert_eq!(idx.nodata_i64, Some(9_007_199_254_740_993));
}

#[tokio::test]
async fn registered_and_url_tiles_share_nodata_ortho_and_vector_rendering() {
    use crate::http::test_support::{TempTestFile, send_req};
    use cogzilla_tiler::SampleType;

    let scene = TempTestFile::write_geotiff(
        "registered_parity",
        4326,
        [-180., -85., 180., 85.],
        1,
        SampleType::Uint8,
        &[10., 20., 30., 40.],
        2,
        2,
    );
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    engine.store.register_local("scene", &scene.path).unwrap();

    let mut baseline = Bytes::new();
    for (ext, query, status) in [
        ("png", "rescale=0,50", StatusCode::OK),
        ("png", "rescale=0,50&nodata=nan", StatusCode::OK),
        ("png", "rescale=0,50&nodata=10", StatusCode::OK),
        ("tif", "nodata=10&return_mask=false", StatusCode::OK),
        ("png", "rpc=true", StatusCode::BAD_REQUEST),
        (
            "geojson",
            "algorithm=contours&algorithm_params=%7B",
            StatusCode::UNPROCESSABLE_ENTITY,
        ),
        (
            "geojson",
            "algorithm=contours&increment=10&dst_crs=epsg:4326",
            StatusCode::OK,
        ),
    ] {
        let url = format!(
            "/cog/tiles/0/0/0.{ext}?url={}&{query}",
            scene.path.display()
        );
        let registered = format!("/tiles/scene/0/0/0.{ext}?{query}");
        let (url_status, url_headers, body) =
            Box::pin(send_req(&engine, Method::GET, &url, &[], Bytes::new())).await;
        let (reg_status, reg_headers, registered_body) = Box::pin(send_req(
            &engine,
            Method::GET,
            &registered,
            &[],
            Bytes::new(),
        ))
        .await;
        assert_eq!((url_status, reg_status), (status, status), "{query}");
        assert_eq!(
            url_headers.get("content-type"),
            reg_headers.get("content-type")
        );
        assert_eq!(
            url_headers.contains_key("etag"),
            reg_headers.contains_key("etag"),
            "{query}"
        );
        if url_headers.contains_key("etag") {
            for (uri, headers) in [(&url, url_headers), (&registered, reg_headers)] {
                let etag = headers["etag"].to_str().unwrap();
                let (status, _, _) = Box::pin(send_req(
                    &engine,
                    Method::GET,
                    uri,
                    &[("if-none-match", etag)],
                    Bytes::new(),
                ))
                .await;
                assert_eq!(status, StatusCode::NOT_MODIFIED, "{uri}");
            }
        }
        assert!(body == registered_body, "{query}");
        match query {
            "rescale=0,50" => baseline = body,
            "rescale=0,50&nodata=nan" => {
                assert!(body == baseline, "NaN on a COG without nodata is a no-op")
            }
            "rescale=0,50&nodata=10" => assert!(
                body != baseline,
                "the override must mask the pixels with value 10"
            ),
            "rpc=true" => {
                assert!(String::from_utf8_lossy(&body).contains("no valid RPC coefficients"))
            }
            _ => {}
        }
    }
}
