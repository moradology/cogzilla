use super::*;
use crate::http::query::parse_query;
use http_body_util::BodyExt;

async fn resp_json(resp: Resp) -> (StatusCode, Value) {
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let body: Value = serde_json::from_slice(&bytes).expect("response body should be valid JSON");
    (status, body)
}

#[test]
fn item_picture_validation_precedes_renderer_selection() {
    for (method, rest) in [
        (
            Method::GET,
            &["tiles", "WebMercatorQuad", "0", "0", "0.png"][..],
        ),
        (Method::GET, &["bbox", "0,0,1,1.jpeg"]),
        (Method::POST, &["feature.webp"]),
        (Method::GET, &["preview", "16x16.tif"]),
        (Method::GET, &["preview.npy"]),
    ] {
        for (raw, expected) in [
            ("resampling=max", Some(StatusCode::UNPROCESSABLE_ENTITY)),
            (
                "resampling=Bilinear",
                Some(StatusCode::UNPROCESSABLE_ENTITY),
            ),
            ("rescale=p2,p98", Some(StatusCode::BAD_REQUEST)),
            ("rescale=0,", Some(StatusCode::BAD_REQUEST)),
            ("resampling=bilinear&rescale=0,10;20,30", None),
        ] {
            let q = crate::http::query::parse_searches_request(raw);
            assert_eq!(
                item_path_error(&method, rest, &q.common, &q.pairs).map(|r| r.status()),
                expected,
                "{rest:?} {raw}"
            );
        }
    }
}

#[test]
fn item_wmts_validates_embedded_tile_parameters() {
    for (raw, expected) in [
        ("resampling=bogus", Some(StatusCode::BAD_REQUEST)),
        ("rescale=0,", Some(StatusCode::BAD_REQUEST)),
        ("return_mask=maybe", Some(StatusCode::BAD_REQUEST)),
        ("resampling=bilinear&rescale=0,10&return_mask=false", None),
    ] {
        let q = crate::http::query::parse_searches_request(raw);
        assert_eq!(
            item_path_error(&Method::GET, &["WMTSCapabilities.xml"], &q.common, &q.pairs)
                .map(|r| r.status()),
            expected,
            "{raw}"
        );
    }
}

#[test]
fn openapi_paths_contains_expected_pgstac_endpoints() {
    let paths = openapi_paths();
    let obj = paths
        .as_object()
        .expect("openapi_paths should return a JSON object");
    assert!(obj.contains_key("/searches/register"));
    assert!(obj.contains_key("/searches/list"));
    assert!(obj.contains_key("/searches/{search_id}/info"));
    assert!(obj.contains_key("/collections/{collection_id}/info"));
}

#[test]
fn route_method_classifies_post_get_and_unknown_routes() {
    for post_route in [
        &["statistics"][..],
        &["feature"][..],
        &["feature", "256x256.png"][..],
        &["feature.png"][..],
        &["feature.tif", "extra"][..],
    ] {
        assert_eq!(
            route_method(post_route),
            Some(Method::POST),
            "expected POST for {post_route:?}"
        );
    }

    for get_route in [
        &["info"][..],
        &["WMTSCapabilities.xml"][..],
        &["WebMercatorQuad", "tilejson.json"][..],
        &["WebMercatorQuad", "map.html"][..],
        &["tiles"][..],
        &["tiles", "WebMercatorQuad"][..],
        &["tiles", "WebMercatorQuad", "0", "0", "0"][..],
        &["tiles", "WebMercatorQuad", "0", "0", "0", "assets"][..],
        &["point", "0,0"][..],
        &["point", "0,0", "assets"][..],
        &["bbox", "0,0,1,1.png"][..],
        &["bbox", "0,0,1,1", "256x256.png"][..],
        &["bbox", "0,0,1,1", "assets"][..],
    ] {
        assert_eq!(
            route_method(get_route),
            Some(Method::GET),
            "expected GET for {get_route:?}"
        );
    }

    for unknown in [
        &[][..],
        &["unknown"][..],
        &["tiles", "WebMercatorQuad", "0"][..],
        &["tiles", "WebMercatorQuad", "0", "0"][..],
        &["tiles", "WebMercatorQuad", "0", "0", "0", "other"][..],
        &["point"][..],
        &["point", "0,0", "other"][..],
        &["bbox"][..],
        &["bbox", "0,0,1,1", "256x256", "extra"][..],
        &["statistics", "extra"][..],
        &["features"][..],
        &["WebMercatorQuad", "other.json"][..],
    ] {
        assert_eq!(route_method(unknown), None, "expected None for {unknown:?}");
    }
}

#[test]
fn is_temporal_mosaic_route_matches_data_routes_and_excludes_metadata_and_assets() {
    for temporal in [
        &["tiles", "WebMercatorQuad", "0", "0", "0"][..],
        &["bbox", "0,0,1,1.png"][..],
        &["bbox", "0,0,1,1", "256x256.png"][..],
        &["point", "0,0"][..],
        &["statistics"][..],
        &["feature"][..],
        &["feature", "256x256.png"][..],
        &["feature.png"][..],
    ] {
        assert!(
            is_temporal_mosaic_route(temporal),
            "expected temporal=true for {temporal:?}"
        );
    }

    for non_temporal in [
        &["bbox", "0,0,1,1", "assets"][..],
        &["point", "0,0", "assets"][..],
        &["tiles", "WebMercatorQuad", "0", "0", "0", "assets"][..],
        &["tiles"][..],
        &["tiles", "WebMercatorQuad"][..],
        &["info"][..],
        &["WMTSCapabilities.xml"][..],
        &["WebMercatorQuad", "tilejson.json"][..],
        &["WebMercatorQuad", "map.html"][..],
        &["feature.png", "extra"][..],
        &["features"][..],
    ] {
        assert!(
            !is_temporal_mosaic_route(non_temporal),
            "expected temporal=false for {non_temporal:?}"
        );
    }
}

#[tokio::test]
async fn check_algorithm_params_handles_unread_json_and_algorithm_errors() {
    let mut pq = parse_query(None);
    assert!(check_algorithm_params(&["tiles", "WebMercatorQuad", "0", "0", "0"], &pq).is_none());

    // Unread JSON on WMTSCapabilities.xml -> 400 Bad Request
    pq.algorithm_params_unread = Some("{not-json".to_string());
    pq.algorithm_error = Some("should be shadowed".to_string());
    let resp = check_algorithm_params(&["WMTSCapabilities.xml"], &pq)
        .expect("WMTS should reject unread algorithm_params");
    let (status, body) = resp_json(resp).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["detail"], "invalid JSON content in algorithm_params");

    // Unread JSON on other routes -> 422 Unprocessable Entity with structured detail
    let resp = check_algorithm_params(&["tiles", "WebMercatorQuad", "0", "0", "0"], &pq)
        .expect("tile route should reject unread algorithm_params");
    let (status, body) = resp_json(resp).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(body["detail"][0]["type"], "value_error");
    assert_eq!(
        body["detail"][0]["loc"],
        json!(["query", "algorithm_params"])
    );
    assert_eq!(body["detail"][0]["input"], "{not-json");

    // Only algorithm_error set -> 400 Bad Request with error message
    pq.algorithm_params_unread = None;
    pq.algorithm_error = Some("unknown algorithm 'nope'".to_string());
    let resp = check_algorithm_params(&["tiles", "WebMercatorQuad", "0", "0", "0"], &pq)
        .expect("algorithm_error should produce 400");
    let (status, body) = resp_json(resp).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["detail"], "unknown algorithm 'nope'");
}

#[tokio::test]
async fn item_path_error_checks_method_path_validation_and_algorithm_params() {
    let pq = parse_query(None);

    // Unknown item route returns None
    assert!(item_path_error(&Method::GET, &["not-a-route"], &pq, &[]).is_none());

    // Valid GET on info returns None
    assert!(item_path_error(&Method::GET, &["info"], &pq, &[]).is_none());

    // Wrong method on GET-only route -> 405 with Allow: GET
    let resp =
        item_path_error(&Method::POST, &["info"], &pq, &[]).expect("POST on info should be 405");
    assert_eq!(resp.status(), StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(
        resp.headers().get("allow").and_then(|v| v.to_str().ok()),
        Some("GET")
    );

    // Wrong method on POST-only route -> 405 with Allow: POST
    let resp = item_path_error(&Method::GET, &["feature"], &pq, &[])
        .expect("GET on feature should be 405");
    assert_eq!(resp.status(), StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(
        resp.headers().get("allow").and_then(|v| v.to_str().ok()),
        Some("POST")
    );

    // Invalid TMS in tile path -> 422
    let pairs = vec![("assets".to_string(), "visual".to_string())];
    let resp = item_path_error(
        &Method::GET,
        &["tiles", "NotATms", "0", "0", "0"],
        &pq,
        &pairs,
    )
    .expect("invalid TMS should return param error");
    assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);

    // Invalid y coordinate in tile path -> 422
    let resp = item_path_error(
        &Method::GET,
        &["tiles", "WebMercatorQuad", "0", "0", "bad_y"],
        &pq,
        &pairs,
    )
    .expect("invalid y should return param error");
    assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);

    // Algorithm params error applies to rendering routes, not metadata routes like info
    let mut pq_bad_alg = parse_query(None);
    pq_bad_alg.algorithm_params_unread = Some("{bad".to_string());
    assert!(item_path_error(&Method::GET, &["info"], &pq_bad_alg, &[]).is_none());

    let resp = item_path_error(
        &Method::GET,
        &["tiles", "WebMercatorQuad", "0", "0", "0"],
        &pq_bad_alg,
        &pairs,
    )
    .expect("tile route should check algorithm params");
    let (status, body) = resp_json(resp).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(
        body["detail"][0]["loc"],
        json!(["query", "algorithm_params"])
    );
}

#[test]
fn posted_in_degrees_reprojects_3857_geojson_and_rejects_invalid_json() {
    let merc_point = Bytes::from_static(br#"{"type":"Point","coordinates":[0.0,0.0]}"#);
    let turned = posted_in_degrees(&merc_point).expect("valid 3857 Point should convert");
    let parsed: Value = serde_json::from_slice(&turned).unwrap();
    assert_eq!(parsed["type"], "Point");
    let coords = parsed["coordinates"].as_array().unwrap();
    assert!(coords[0].as_f64().unwrap().abs() < 1e-6);
    assert!(coords[1].as_f64().unwrap().abs() < 1e-6);

    // ~ (10.0 deg E, 10.0 deg N) in EPSG:3857
    let (mx, my) = cogzilla_proj::lonlat_deg_to_mercator(10.0, 10.0);
    let feature = Bytes::from(
        json!({
            "type": "Feature",
            "geometry": { "type": "Point", "coordinates": [mx, my] },
            "properties": {}
        })
        .to_string(),
    );
    let turned = posted_in_degrees(&feature).expect("valid 3857 Feature should convert");
    let parsed: Value = serde_json::from_slice(&turned).unwrap();
    let coords = parsed["geometry"]["coordinates"].as_array().unwrap();
    assert!((coords[0].as_f64().unwrap() - 10.0).abs() < 1e-5);
    assert!((coords[1].as_f64().unwrap() - 10.0).abs() < 1e-5);

    // Invalid JSON returns None
    assert!(posted_in_degrees(&Bytes::from_static(b"not json")).is_none());
}
