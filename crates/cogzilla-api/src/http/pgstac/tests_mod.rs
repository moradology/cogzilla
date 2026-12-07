use super::*;
use cogzilla_tiler::deps::kernel::ResampleMode;
use cogzilla_tiler::deps::kernel::pixel_selection::Selection;
use cogzilla_tiler::deps::raster::SampleType;
use cogzilla_tiler::pgstac_ops::{PlanesTile, Window};
use http_body_util::BodyExt;

async fn read_body_json(resp: Resp) -> (StatusCode, hyper::HeaderMap, Value) {
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let val = if bytes.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&bytes).unwrap()
    };
    (status, headers, val)
}

fn sample_search_record(hash: &str) -> SearchRecord {
    SearchRecord {
        hash: hash.to_string(),
        search: json!({ "collections": ["sentinel-2-l2a"] }),
        where_clause: None,
        orderby: None,
        lastused: None,
        usecount: Some(1),
        metadata: json!({ "type": "mosaic" }),
    }
}

#[test]
fn per_window_scene_cap_handles_zero_and_clamps_to_at_least_one() {
    assert_eq!(per_window_scene_cap(256, 0), 256);
    assert_eq!(per_window_scene_cap(256, 1), 256);
    assert_eq!(per_window_scene_cap(256, 4), 64);
    assert_eq!(per_window_scene_cap(16, 4), 4);
    assert_eq!(per_window_scene_cap(2, 10), 1);
    assert_eq!(per_window_scene_cap(0, 0), 1);
    assert_eq!(per_window_scene_cap(0, 3), 1);
}

#[test]
fn mosaic_source_record_returns_underlying_reference_for_both_variants() {
    let rec = sample_search_record("abc123");
    let reg = MosaicSource::Registered(&rec);
    let eph = MosaicSource::Ephemeral(&rec);
    assert!(std::ptr::eq(reg.record(), &rec));
    assert!(std::ptr::eq(eph.record(), &rec));
    assert_eq!(reg.record().hash, "abc123");
    assert_eq!(eph.record().hash, "abc123");
}

#[tokio::test]
async fn param_error_maps_every_variant_to_expected_status_and_shape() {
    // Missing -> 422 Pydantic missing error
    let (st, _, doc) = read_body_json(param_error(ParamError::Missing("assets"))).await;
    assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(
        doc,
        json!({ "detail": [{ "type": "missing", "loc": ["query", "assets"], "msg": "Field required", "input": null }] })
    );

    // Invalid -> 422 Pydantic value_error
    let (st, _, doc) = read_body_json(param_error(ParamError::Invalid {
        loc: "path",
        name: "z",
        msg: "must be non-negative".into(),
    }))
    .await;
    assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(
        doc,
        json!({ "detail": [{ "type": "value_error", "loc": ["path", "z"], "msg": "must be non-negative" }] })
    );

    // Literal with expected -> includes ctx.expected
    let (st, _, doc) = read_body_json(param_error(ParamError::Literal {
        loc: "query",
        name: "pixel_selection",
        msg: "Input should be 'first' or 'highest'".into(),
        input: "bogus".into(),
        expected: Some("'first' or 'highest'"),
    }))
    .await;
    assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(doc["detail"][0]["type"], json!("literal_error"));
    assert_eq!(doc["detail"][0]["ctx"]["expected"], json!("'first' or 'highest'"));

    // Literal without expected -> omits ctx
    let (st, _, doc) = read_body_json(param_error(ParamError::Literal {
        loc: "query",
        name: "format",
        msg: "bad format".into(),
        input: "bmp".into(),
        expected: None,
    }))
    .await;
    assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(doc["detail"][0].get("ctx").is_none());

    // BadRequest -> 400
    let (st, _, doc) = read_body_json(param_error(ParamError::BadRequest("bad bbox".into()))).await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert_eq!(doc["detail"], json!("bad bbox"));

    // Forbidden -> 403
    let (st, _, doc) = read_body_json(param_error(ParamError::Forbidden("local href denied".into()))).await;
    assert_eq!(st, StatusCode::FORBIDDEN);
    assert_eq!(doc["detail"], json!("local href denied"));

    // NotFound -> 404 default message
    let (st, _, doc) = read_body_json(param_error(ParamError::NotFound)).await;
    assert_eq!(st, StatusCode::NOT_FOUND);
    assert_eq!(doc["detail"], json!("Not Found"));

    // NotFoundMsg -> 404 custom message
    let (st, _, doc) = read_body_json(param_error(ParamError::NotFoundMsg("search missing".into()))).await;
    assert_eq!(st, StatusCode::NOT_FOUND);
    assert_eq!(doc["detail"], json!("search missing"));
}

#[tokio::test]
async fn db_error_maps_readonly_unavailable_config_and_fallback_variants() {
    let (st, _, doc) = read_body_json(db_error(&PgStacError::ReadOnly)).await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert!(doc["detail"].as_str().unwrap().contains("read-only"));

    // Unavailable and Config must both return 503 with the sanitized message (no internal leakage).
    for err in [
        PgStacError::Unavailable("connection refused to secret-host:5432".into()),
        PgStacError::Config("bad dsn postgresql://u:pw@host/db".into()),
    ] {
        let (st, _, doc) = read_body_json(db_error(&err)).await;
        assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(doc["detail"], json!("pgSTAC database is unavailable"));
    }

    // Other variants fall back to 500 with generic message when server_message() is None.
    let (st, _, doc) = read_body_json(db_error(&PgStacError::Shape("bad row".into()))).await;
    assert_eq!(st, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(doc["detail"], json!("pgSTAC query failed"));
}

#[tokio::test]
async fn engine_error_and_response_helpers() {
    // MethodNotAllowed with GET -> 405 Allow: GET
    let (st, hdrs, _) = read_body_json(engine_error(&EngineError::MethodNotAllowed("GET, HEAD"))).await;
    assert_eq!(st, StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(hdrs.get("allow").and_then(|v| v.to_str().ok()), Some("GET"));

    // MethodNotAllowed with POST -> 405 Allow: POST
    let (st, hdrs, _) = read_body_json(engine_error(&EngineError::MethodNotAllowed("POST"))).await;
    assert_eq!(st, StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(hdrs.get("allow").and_then(|v| v.to_str().ok()), Some("POST"));

    // EngineError::Shared unwraps recursively
    let shared = EngineError::Shared(Arc::new(EngineError::MethodNotAllowed("GET")));
    let (st, hdrs, _) = read_body_json(engine_error(&shared)).await;
    assert_eq!(st, StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(hdrs.get("allow").and_then(|v| v.to_str().ok()), Some("GET"));

    // no_content -> 204
    assert_eq!(no_content().status(), StatusCode::NO_CONTENT);

    // bad_request -> 400 with JSON detail
    let (st, _, doc) = read_body_json(bad_request("invalid tile".into())).await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert_eq!(doc["detail"], json!("invalid tile"));

    // method_not_allowed(None) -> 405 without Allow header
    let resp = method_not_allowed(None);
    assert_eq!(resp.status(), StatusCode::METHOD_NOT_ALLOWED);
    assert!(resp.headers().get("allow").is_none());
}

#[test]
fn placed_and_placed_as_set_ogc_bbox_and_crs_headers_only_on_200_ok() {
    let ok_resp = || {
        Response::builder()
            .status(StatusCode::OK)
            .body(super::super::RespBody::empty())
            .unwrap()
    };

    // Default EPSG URI on 200 OK
    let resp = placed(ok_resp(), [-180.0, -85.0, 180.0, 85.0], 3857);
    assert_eq!(
        resp.headers().get("content-bbox").and_then(|v| v.to_str().ok()),
        Some("-180.0,-85.0,180.0,85.0"),
    );
    assert_eq!(
        resp.headers().get("content-crs").and_then(|v| v.to_str().ok()),
        Some("<http://www.opengis.net/def/crs/EPSG/0/3857>"),
    );

    // EPSG:4326 with CRS84 spelling -> OGC CRS84 URI (case-insensitive)
    let resp = placed_as(ok_resp(), [0.0, 10.0, 20.0, 30.0], 4326, Some("OGC:CRS84"));
    assert_eq!(
        resp.headers().get("content-crs").and_then(|v| v.to_str().ok()),
        Some("<http://www.opengis.net/def/crs/OGC/0/CRS84>"),
    );

    // Non-4326 EPSG ignores CRS84 spelling and keeps EPSG URI
    let resp = placed_as(ok_resp(), [0.0, 10.0, 20.0, 30.0], 3857, Some("OGC:CRS84"));
    assert_eq!(
        resp.headers().get("content-crs").and_then(|v| v.to_str().ok()),
        Some("<http://www.opengis.net/def/crs/EPSG/0/3857>"),
    );

    // Non-200 responses must not receive content-bbox or content-crs headers
    let not_found = Response::builder()
        .status(StatusCode::NOT_FOUND)
        .body(super::super::RespBody::empty())
        .unwrap();
    let resp = placed(not_found, [0.0, 0.0, 1.0, 1.0], 4326);
    assert!(resp.headers().get("content-bbox").is_none());
    assert!(resp.headers().get("content-crs").is_none());
}

#[test]
fn source_identity_is_deterministic_and_distinguishes_inputs() {
    let a1 = source_identity(&("collection-a", 1u32));
    let a2 = source_identity(&("collection-a", 1u32));
    let b = source_identity(&("collection-b", 1u32));
    assert_eq!(a1, a2);
    assert_ne!(a1, b);
}

#[test]
fn resolve_planes_kind_respects_math_expressions_and_unscale() {
    let make_job = |expr: Option<&str>, unscale: bool| PlanesTile {
        assets: vec![AssetSpec {
            name: "red".into(),
            indexes: None,
            expression: None,
        }],
        as_band: false,
        expression: expr.map(str::to_string),
        selection: Selection::First,
        quality_expr: None,
        resampling: ResampleMode::Nearest,
        reproject: ResampleMode::Nearest,
        window: Window::Part {
            bbox: [0.0, 0.0, 1.0, 1.0],
            mercator: false,
            width: 8,
            height: 8,
            size: PartSize::Exact(8, 8),
            mask: None,
            burn_mask: |_, _, _, _| Ok(Vec::new()),
            unscale,
        },
        nodata: None,
        array: false,
        pool: false,
        index: false,
    };

    // Without math or unscale, preserves widest integer sample type.
    let plain = make_job(None, false);
    assert_eq!(plain.array_kind(SampleType::Uint16, false), SampleType::Uint16);

    // With unscale, promotes integer to Float32.
    let unscaled = make_job(None, true);
    assert_eq!(unscaled.array_kind(SampleType::Uint16, false), SampleType::Float32);

    // With division expression and math=true, promotes to float.
    let with_expr = make_job(Some("b1/2"), false);
    let kind_with_math = with_expr.array_kind(SampleType::Uint8, true);
    assert_eq!(kind_with_math, SampleType::Float64);
    // When math=false, expression is ignored and widest is kept.
    assert_eq!(with_expr.array_kind(SampleType::Uint8, false), SampleType::Uint8);
}

#[test]
fn band_algorithm_parse_ext_validates_params() {
    // Unknown algorithm returns Ok(None).
    assert!(BandAlgorithm::parse("definitely_not_a_real_alg", None).unwrap().is_none());

    // Known algorithm with valid params parses cleanly.
    let parsed = BandAlgorithm::parse("hillshade", Some(r#"{"azimuth": 315}"#)).unwrap();
    assert!(parsed.is_some());

    // Known algorithm with malformed/invalid params fails with BadRequest.
    let err = BandAlgorithm::parse("hillshade", Some(r#"{"azimuth": "not_a_number"}"#)).unwrap_err();
    assert!(matches!(err, EngineError::BadRequest(_)));
}
