use super::*;
use cogzilla_tiler::ResampleMode;
use cogzilla_tiler::SampleType;
use cogzilla_tiler::Selection;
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
    assert_eq!(
        doc["detail"][0]["ctx"]["expected"],
        json!("'first' or 'highest'")
    );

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
    let (st, _, doc) = read_body_json(param_error(ParamError::Forbidden(
        "local href denied".into(),
    )))
    .await;
    assert_eq!(st, StatusCode::FORBIDDEN);
    assert_eq!(doc["detail"], json!("local href denied"));

    // NotFound -> 404 default message
    let (st, _, doc) = read_body_json(param_error(ParamError::NotFound)).await;
    assert_eq!(st, StatusCode::NOT_FOUND);
    assert_eq!(doc["detail"], json!("Not Found"));

    // NotFoundMsg -> 404 custom message
    let (st, _, doc) = read_body_json(param_error(ParamError::NotFoundMsg(
        "search missing".into(),
    )))
    .await;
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
        resp.headers()
            .get("content-bbox")
            .and_then(|v| v.to_str().ok()),
        Some("-180.0,-85.0,180.0,85.0"),
    );
    assert_eq!(
        resp.headers()
            .get("content-crs")
            .and_then(|v| v.to_str().ok()),
        Some("<http://www.opengis.net/def/crs/EPSG/0/3857>"),
    );

    // EPSG:4326 with CRS84 spelling -> OGC CRS84 URI (case-insensitive)
    let resp = placed_as(ok_resp(), [0.0, 10.0, 20.0, 30.0], 4326, Some("OGC:CRS84"));
    assert_eq!(
        resp.headers()
            .get("content-crs")
            .and_then(|v| v.to_str().ok()),
        Some("<http://www.opengis.net/def/crs/OGC/0/CRS84>"),
    );

    // Non-4326 EPSG ignores CRS84 spelling and keeps EPSG URI
    let resp = placed_as(ok_resp(), [0.0, 10.0, 20.0, 30.0], 3857, Some("OGC:CRS84"));
    assert_eq!(
        resp.headers()
            .get("content-crs")
            .and_then(|v| v.to_str().ok()),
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
    assert_eq!(
        plain.array_kind(SampleType::Uint16, false),
        SampleType::Uint16
    );

    // With unscale, promotes integer to Float32.
    let unscaled = make_job(None, true);
    assert_eq!(
        unscaled.array_kind(SampleType::Uint16, false),
        SampleType::Float32
    );

    // With division expression and math=true, promotes to float.
    let with_expr = make_job(Some("b1/2"), false);
    let kind_with_math = with_expr.array_kind(SampleType::Uint8, true);
    assert_eq!(kind_with_math, SampleType::Float64);
    // When math=false, expression is ignored and widest is kept.
    assert_eq!(
        with_expr.array_kind(SampleType::Uint8, false),
        SampleType::Uint8
    );
}

#[test]
fn band_algorithm_parse_ext_validates_params() {
    // Unknown algorithm returns Ok(None).
    assert!(
        BandAlgorithm::parse("definitely_not_a_real_alg", None)
            .unwrap()
            .is_none()
    );

    // Known algorithm with valid params parses cleanly.
    let parsed = BandAlgorithm::parse("hillshade", Some(r#"{"azimuth": 315}"#)).unwrap();
    assert!(parsed.is_some());

    // Known algorithm with malformed/invalid params fails with BadRequest.
    let err =
        BandAlgorithm::parse("hillshade", Some(r#"{"azimuth": "not_a_number"}"#)).unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(_)));
}

/// A Postgres that accepts connections and never answers, and a client for it. A connection is
/// handed over on the channel so the caller can close it.
async fn stalled_pgstac() -> (
    Arc<PgStac>,
    tokio::sync::mpsc::UnboundedReceiver<tokio::net::TcpStream>,
) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    tokio::spawn(async move {
        while let Ok((conn, _)) = listener.accept().await {
            if tx.send(conn).is_err() {
                break;
            }
        }
    });
    let cfg = cogzilla_pgstac::PgStacConfig::from_connection_string(&format!(
        "postgresql://u:p@127.0.0.1:{port}/db"
    ))
    .unwrap();
    (Arc::new(PgStac::new(cfg).unwrap()), rx)
}

#[tokio::test]
async fn requests_blocked_on_postgres_are_waiting_not_running_3479() {
    use crate::aimd::{AimdLimiter, WorkloadClass};
    use crate::http::test_support::send;

    let (pg, mut conns) = stalled_pgstac().await;
    let engine = Arc::new(
        TileEngine::new(8 * 1024 * 1024).with_aimd(AimdLimiter::new(true, 16, 4, 32, 150)),
    );
    engine.set_pgstac(pg);
    for (method, uri, body) in [
        (
            Method::GET,
            "/searches/abc/tiles/WebMercatorQuad/0/0/0.png?assets=red",
            "",
        ),
        (
            Method::GET,
            "/collections/c/tiles/WebMercatorQuad/0/0/0.png?assets=red",
            "",
        ),
        (Method::GET, "/collections/c/items/i/info?assets=red", ""),
        (
            Method::POST,
            "/searches/register",
            r#"{"collections":["c"]}"#,
        ),
    ] {
        let request = send(&engine, method, uri, &[], body);
        let mut request = std::pin::pin!(request);
        let conn = tokio::select! {
            resp = &mut request => panic!("{uri} answered without Postgres: {resp:?}"),
            conn = conns.recv() => conn.unwrap(),
        };
        let class = WorkloadClass::classify_path(uri.split('?').next().unwrap());
        let snap = engine.aimd.snapshot_class(class);
        assert_eq!((snap.in_flight, snap.waiting), (1, 1), "{uri}");

        // Postgres goes away: the error leaves no wait open and gives no latency sample.
        drop(conn);
        let resp = tokio::select! {
            resp = &mut request => resp,
            () = async { while conns.recv().await.is_some() {} } => unreachable!(),
        };
        assert!(resp.status().is_server_error(), "{uri}: {resp:?}");
        let snap = engine.aimd.snapshot_class(class);
        assert_eq!((snap.in_flight, snap.waiting), (0, 0), "{uri}");
        assert_eq!(engine.aimd.rtt_sample_count(class), 0, "{uri}");
    }
}

#[tokio::test]
async fn postgres_wait_is_not_local_work_3479() {
    use crate::aimd::{AimdLimiter, WorkloadClass};
    use crate::pgstac_http::mosaic_meta::{
        TemporalWindowQuery, query_temporal_window_items, register_temporal_windows,
    };
    use std::time::{Duration, Instant};

    let rec = Arc::new(sample_search_record("abc"));
    let geometry = bbox_polygon([0.0, 0.0, 1.0, 1.0]);
    let names = ["red".to_string()];
    let windows = [(Arc::clone(&rec), true)];
    let engine = Arc::new(TileEngine::new(1024 * 1024));
    let ctx = Ctx {
        engine: &engine,
        host: "http://localhost:8080",
        forwarded_prefix: "",
        path: "/searches",
        raw_query: "",
        query_pairs: &[],
        if_none_match: None,
        only: None,
    };
    let limits = crate::http::pgstac::validation::parse_limits(&[]).unwrap();
    let (pg, mut conns) = stalled_pgstac().await;
    let pixels = |source| PixelItemsQuery {
        geometry: &geometry,
        source,
        limits,
        names: &names,
        grid: None,
        lookup: Lookup::Lean,
    };
    let registered = pixels(MosaicSource::Registered(&rec));
    let ephemeral = pixels(MosaicSource::Ephemeral(&rec));
    let temporal = TemporalWindowQuery {
        windows: &windows,
        geometry: &geometry,
        base_limits: limits,
        asset_names: &names,
        grid: None,
        lookup: Lookup::Lean,
        is_intersection: false,
        referenced_epochs: &[1],
    };
    // Each call resolves to whether it failed, as it must once Postgres hangs up.
    let calls: [(&str, futures_util::future::LocalBoxFuture<'_, bool>); 5] = [
        (
            "registered items",
            Box::pin(async { registered.fetch(&pg).await.is_err() }),
        ),
        (
            "compiled items",
            Box::pin(async { ephemeral.fetch(&pg).await.is_err() }),
        ),
        (
            "window items",
            Box::pin(async { query_temporal_window_items(&pg, &temporal).await.is_err() }),
        ),
        (
            "window searches",
            Box::pin(async {
                register_temporal_windows(&pg, &rec, &["2024-01-01/2024-01-31"])
                    .await
                    .is_err()
            }),
        ),
        (
            "search list",
            Box::pin(async {
                crate::http::pgstac::search::list(&ctx, &pg, &[])
                    .await
                    .status()
                    .is_server_error()
            }),
        ),
    ];
    for (name, call) in calls {
        let lim = AimdLimiter::new(true, 16, 4, 32, 150);
        let started = Instant::now();
        let mut permit = lim.try_acquire_class(WorkloadClass::Tile).unwrap();
        let tracker = permit.track_upstream_waits();
        let mut call = std::pin::pin!(cogzilla_tiler::scope_upstream_wait(
            Arc::clone(&tracker),
            call
        ));
        let conn = tokio::select! {
            _ = &mut call => panic!("{name} answered without Postgres"),
            conn = conns.recv() => conn.unwrap(),
        };
        assert_eq!(lim.snapshot().waiting, 1, "{name}");
        tokio::time::sleep(Duration::from_millis(60)).await;
        drop(conn);
        let failed = tokio::select! {
            failed = &mut call => failed,
            () = async { while conns.recv().await.is_some() {} } => unreachable!(),
        };
        assert!(failed, "{name}");
        assert_eq!(lim.snapshot().waiting, 0, "{name}");

        let waited = tracker.elapsed();
        assert!(waited >= Duration::from_millis(30), "{name}: {waited:?}");
        drop(permit);
        let local_work =
            Duration::from_micros(lim.latency_snapshot_class(WorkloadClass::Tile).0.sum);
        assert_eq!(lim.rtt_sample_count(WorkloadClass::Tile), 1, "{name}");
        assert!(
            local_work < waited && waited + local_work <= started.elapsed(),
            "{name}: waited {waited:?}, local work {local_work:?}"
        );
    }
}
