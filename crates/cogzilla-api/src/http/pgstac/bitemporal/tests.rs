use super::*;
use cogzilla_pgstac::PgStacConfig;
use http_body_util::BodyExt;
use std::collections::BTreeMap;

fn lazy_pgstac() -> PgStac {
    let cfg =
        PgStacConfig::from_connection_string("postgres://user:pass@127.0.0.1:1/pgstac").unwrap();
    PgStac::new(cfg).unwrap()
}

fn dummy_search_record(hash: &str) -> SearchRecord {
    SearchRecord {
        hash: hash.to_string(),
        search: json!({"collections": ["test-col"]}),
        where_clause: None,
        orderby: None,
        lastused: None,
        usecount: None,
        metadata: json!({"type": "mosaic"}),
    }
}

fn make_item(id: &str, assets: &[(&str, &str)], self_href: Option<&str>) -> MosaicItem {
    let mut map = BTreeMap::new();
    for (k, href) in assets {
        map.insert((*k).to_string(), json!({"href": href}));
    }
    MosaicItem {
        id: id.to_string(),
        collection: Some("col".to_string()),
        bbox: Some([0.0, 0.0, 1.0, 1.0]),
        assets: map,
        self_href: self_href.map(str::to_string),
    }
}

fn make_plan(dt: &str, selection: Selection) -> WindowPlan {
    WindowPlan {
        range: DatetimeRange::parse(dt).unwrap(),
        selection,
        search: Arc::new(dummy_search_record("h")),
    }
}

async fn resp_body_string(resp: Resp) -> String {
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    String::from_utf8_lossy(&bytes).into_owned()
}

#[test]
fn build_window_scenes_preserves_selections_caps_items_and_handles_strict_and_forbidden() {
    let plans = vec![
        make_plan(
            "2024-01-01T00:00:00Z/2024-01-31T00:00:00Z",
            Selection::First,
        ),
        make_plan(
            "2024-06-01T00:00:00Z/2024-06-30T00:00:00Z",
            Selection::Median,
        ),
    ];
    let w1 = Arc::new(vec![
        make_item("i1", &[("red", "https://example.com/r1.tif")], None),
        make_item("i2", &[("red", "https://example.com/r2.tif")], None),
        make_item("i3", &[("red", "https://example.com/r3.tif")], None),
    ]);
    let w2 = Arc::new(vec![
        make_item("j1", &[("red", "https://example.com/j1.tif")], None),
        make_item("j2", &[("blue", "https://example.com/j2.tif")], None),
    ]);
    let assets = vec!["red".to_string()];

    // Non-strict mode skips items missing the requested asset and caps each window to per_win_cap.
    let scenes = build_window_scenes(
        &plans,
        &[Arc::clone(&w1), Arc::clone(&w2)],
        &assets,
        2,
        false,
    )
    .unwrap();
    assert_eq!(scenes.len(), 2);
    assert_eq!(scenes[0].selection, Selection::First);
    assert_eq!(scenes[0].scenes.len(), 2);
    assert_eq!(scenes[0].scenes[0].0, "col/i1");
    assert_eq!(scenes[0].scenes[1].0, "col/i2");
    assert_eq!(scenes[1].selection, Selection::Median);
    assert_eq!(scenes[1].scenes.len(), 1);
    assert_eq!(scenes[1].scenes[0].0, "col/j1");

    // Strict mode fails with BadRequest when an item lacks the requested asset.
    let err_strict = build_window_scenes(&plans, &[w1, w2], &assets, 5, true).unwrap_err();
    assert!(
        matches!(err_strict, TilerError::BadRequest(ref msg) if msg.contains("missing requested asset")),
        "expected BadRequest for missing asset, got {err_strict:?}"
    );

    // Remote self_href with local file:// asset href triggers Forbidden -> TilerError::Io(Forbidden).
    let forbidden_item = Arc::new(vec![make_item(
        "bad",
        &[("red", "file:///etc/passwd")],
        Some("https://example.com/stac/item.json"),
    )]);
    let err_forbidden =
        build_window_scenes(&plans[..1], &[forbidden_item], &assets, 5, false).unwrap_err();
    assert!(
        matches!(
            err_forbidden,
            TilerError::Io(cogzilla_tiler::IoError::Forbidden(_))
        ),
        "expected IoError::Forbidden, got {err_forbidden:?}"
    );
}

#[tokio::test]
async fn resolve_pg_windows_validates_rescale_quality_expr_and_expression_before_db() {
    let pg = lazy_pgstac();
    let rec = dummy_search_record("abc123");

    // 1. Percentile / auto rescale is rejected before any DB query.
    let raw = "datetime_a=2024-01-01/2024-01-31&datetime_b=2024-06-01/2024-06-30&assets=red&expression=t2_b1-t1_b1&rescale=auto";
    let pq = crate::http::query::parse_query(Some(raw));
    let pairs = super::super::query_pairs(raw);
    let resp = resolve_pg_windows(&pg, &rec, &pq, &pairs)
        .await
        .err()
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    assert!(resp_body_string(resp).await.contains("rescale=auto"));

    // 2. Per-window quality_high without quality_expr is rejected.
    let raw = "datetime_a=2024-01-01/2024-01-31&datetime_b=2024-06-01/2024-06-30&assets=red&expression=t2_b1-t1_b1&pixel_selection_b=quality_high";
    let pq = crate::http::query::parse_query(Some(raw));
    let pairs = super::super::query_pairs(raw);
    let resp = resolve_pg_windows(&pg, &rec, &pq, &pairs)
        .await
        .err()
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    assert!(resp_body_string(resp).await.contains("quality_expr"));

    // 3. Missing ?expression= is rejected.
    let raw = "datetime_a=2024-01-01/2024-01-31&datetime_b=2024-06-01/2024-06-30&assets=red";
    let pq = crate::http::query::parse_query(Some(raw));
    let pairs = super::super::query_pairs(raw);
    let resp = resolve_pg_windows(&pg, &rec, &pq, &pairs)
        .await
        .err()
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    assert!(
        resp_body_string(resp)
            .await
            .contains("requires ?expression=")
    );

    // 4. Out-of-range epoch reference in expression (t3_b1 with only 2 windows) is rejected.
    let raw = "datetime_a=2024-01-01/2024-01-31&datetime_b=2024-06-01/2024-06-30&assets=red&expression=t3_b1-t1_b1";
    let pq = crate::http::query::parse_query(Some(raw));
    let pairs = super::super::query_pairs(raw);
    let resp = resolve_pg_windows(&pg, &rec, &pq, &pairs)
        .await
        .err()
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn handle_pgstac_temporal_mosaic_validates_routes_and_params_offline() {
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let pg = Arc::new(lazy_pgstac());
    let rec = dummy_search_record("abc123");

    let dispatch = |rest: &[&str], raw_query: &str, body: Option<&Bytes>| {
        let engine = Arc::clone(&engine);
        let pg = Arc::clone(&pg);
        let rec = rec.clone();
        let rest_owned: Vec<String> = rest.iter().map(|s| (*s).to_string()).collect();
        let raw_owned = raw_query.to_string();
        let body_owned = body.cloned();
        async move {
            let pairs = super::super::query_pairs(&raw_owned);
            let ctx = Ctx {
                engine: &engine,
                host: "http://localhost:8080",
                forwarded_prefix: "",
                path: "/searches/abc123",
                raw_query: &raw_owned,
                query_pairs: &pairs,
                if_none_match: None,
                only: None,
            };
            let rest_refs: Vec<&str> = rest_owned.iter().map(String::as_str).collect();
            let pq = crate::http::query::parse_query(Some(&raw_owned));
            handle_pgstac_temporal_mosaic(
                &ctx,
                &pg,
                &PgTemporalMosaicReq {
                    base: "/searches/abc123",
                    rec: &rec,
                    rest: &rest_refs,
                    body: body_owned.as_ref(),
                    as_posted: body_owned.as_ref(),
                },
                pq,
                &pairs,
            )
            .await
        }
    };

    // Unknown subroute -> 404.
    let r = dispatch(&["unknown"], "", None).await;
    assert_eq!(r.status(), StatusCode::NOT_FOUND);

    // Point route: missing comma -> 404; non-numeric coordinates -> 422; bad resampling -> 422.
    let r = dispatch(&["point", "not_a_coord"], "", None).await;
    assert_eq!(r.status(), StatusCode::NOT_FOUND);

    let r = dispatch(&["point", "abc,def"], "", None).await;
    assert_eq!(r.status(), StatusCode::UNPROCESSABLE_ENTITY);

    let r = dispatch(&["point", "10.0,20.0"], "resampling=not_a_kernel", None).await;
    assert_eq!(r.status(), StatusCode::UNPROCESSABLE_ENTITY);

    // Tile route: unknown TMS -> 422; bad y -> 422; unsupported ext -> 422; bad z -> 422; out-of-bounds -> 204.
    let r = dispatch(&["tiles", "NoSuchTMS", "0", "0", "0.png"], "", None).await;
    assert_eq!(r.status(), StatusCode::UNPROCESSABLE_ENTITY);

    let r = dispatch(&["tiles", "WebMercatorQuad", "0", "0", "bad.png"], "", None).await;
    assert_eq!(r.status(), StatusCode::UNPROCESSABLE_ENTITY);

    let r = dispatch(&["tiles", "WebMercatorQuad", "0", "0", "0.gif"], "", None).await;
    assert_eq!(r.status(), StatusCode::UNPROCESSABLE_ENTITY);

    let r = dispatch(
        &["tiles", "WebMercatorQuad", "badz", "0", "0.png"],
        "",
        None,
    )
    .await;
    assert_eq!(r.status(), StatusCode::UNPROCESSABLE_ENTITY);

    let r = dispatch(&["tiles", "WebMercatorQuad", "0", "99", "0.png"], "", None).await;
    assert_eq!(r.status(), StatusCode::NO_CONTENT);

    // BBox route: malformed bbox -> 404; missing format extension -> 422; unsupported format -> 422.
    let r = dispatch(&["bbox", "not_a_bbox"], "", None).await;
    assert_eq!(r.status(), StatusCode::NOT_FOUND);

    let r = dispatch(&["bbox", "0,0,1,1"], "", None).await;
    assert_eq!(r.status(), StatusCode::UNPROCESSABLE_ENTITY);

    let r = dispatch(&["bbox", "0,0,1,1.gif"], "", None).await;
    assert_eq!(r.status(), StatusCode::UNPROCESSABLE_ENTITY);

    // Feature route: missing body -> 422.
    let r = dispatch(&["feature.png"], "", None).await;
    assert_eq!(r.status(), StatusCode::UNPROCESSABLE_ENTITY);

    // Statistics route: non-4326 coord_crs -> 400; rescale=auto with colormap_name stripped -> 400.
    let r = dispatch(&["statistics"], "coord_crs=epsg:3857", None).await;
    assert_eq!(r.status(), StatusCode::BAD_REQUEST);
    assert!(
        resp_body_string(r)
            .await
            .contains("not supported on pgSTAC mosaic routes")
    );

    let r = dispatch(
        &["statistics"],
        "datetime_a=2024-01-01/2024-01-31&datetime_b=2024-06-01/2024-06-30&assets=red&expression=t2_b1-t1_b1&colormap_name=viridis&rescale=auto",
        None,
    )
    .await;
    assert_eq!(r.status(), StatusCode::BAD_REQUEST);
    assert!(resp_body_string(r).await.contains("rescale=auto"));
}

#[tokio::test]
async fn handle_pgstac_temporal_mosaic_rejects_algorithm_offline() {
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let pg = lazy_pgstac();
    let rec = dummy_search_record("abc123");
    let raw_query = "datetime_a=2024-01-01/2024-01-31&datetime_b=2024-06-01/2024-06-30&assets=red&expression=t2_b1-t1_b1&algorithm=hillshade";
    let pairs = super::super::query_pairs(raw_query);
    let ctx = Ctx {
        engine: &engine,
        host: "http://localhost:8080",
        forwarded_prefix: "",
        path: "/searches/abc123",
        raw_query,
        query_pairs: &pairs,
        if_none_match: None,
        only: None,
    };
    let pq = crate::http::query::parse_query(Some(raw_query));
    let resp = handle_pgstac_temporal_mosaic(
        &ctx,
        &pg,
        &PgTemporalMosaicReq {
            base: "/searches/abc123",
            rec: &rec,
            rest: &["tiles", "WebMercatorQuad", "0", "0", "0.png"],
            body: None,
            as_posted: None,
        },
        pq,
        &pairs,
    )
    .await;
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    assert!(
        resp_body_string(resp)
            .await
            .contains("algorithm is not supported")
    );
}

#[test]
fn temporal_tile_cache_key_salts_negotiated_format() {
    use crate::http::accept::Negotiation;
    let rest = ["tiles", "WebMercatorQuad", "1", "2", "3"];
    let key = |n: Negotiation| temporal_tile_cache_key("abc", &rest, "q=1", &n, "sig");
    assert_eq!(
        key(Negotiation::Off),
        "pgstac_twin:abc:tiles/WebMercatorQuad/1/2/3?q=1|[sig]"
    );
    assert_eq!(
        key(Negotiation::Off),
        key(Negotiation::NoMatch {
            explicit_auto: false
        })
    );
    assert_ne!(
        key(Negotiation::Chosen { fmt: "webp" }),
        key(Negotiation::Chosen { fmt: "png" })
    );
    assert_ne!(
        key(Negotiation::Chosen { fmt: "png" }),
        key(Negotiation::Off)
    );
}

/// #2772: an item that keeps its collection, ID, datetime and selection but whose asset moves from
/// `A.tif` to `B.tif` must miss the cached `A.tif` composite, conditionally and unconditionally.
#[tokio::test]
async fn temporal_tile_moved_asset_href_misses_stale_composite() {
    use crate::http::accept::Negotiation;
    let engine = crate::engine::TileEngine::with_store_and_tile_cache(
        Arc::new(cogzilla_tiler::CogStore::new(1 << 20)),
        1 << 20,
    );
    let plans = [make_plan("2023-01-01/2023-01-31", Selection::First)];
    let names = ["data".to_string()];
    let rest = ["tiles", "WebMercatorQuad", "1", "0", "0"];
    let key_for = |href: &str| {
        let per_win = [Arc::new(vec![make_item("i1", &[("data", href)], None)])];
        let sig = temporal_tile_sig(&plans, &per_win, &names);
        temporal_tile_cache_key("abc", &rest, "expression=t1_data", &Negotiation::Off, &sig)
    };
    let render = |body: &'static [u8]| async move {
        Ok::<_, TilerError>((Bytes::from_static(body), "image/png", TileHeaders::new()))
    };

    let a = engine
        .tile_cache
        .get_or_render(key_for("s3://b/A.tif"), || render(b"A-pixels"))
        .await
        .unwrap();
    let old_etag = to_http_response_cached(&engine, Ok(a), None)
        .headers()
        .get(axum::http::header::ETAG)
        .unwrap()
        .to_str()
        .unwrap()
        .to_owned();

    for inm in [Some(old_etag.as_str()), None] {
        let b = engine
            .tile_cache
            .get_or_render(key_for("s3://b/B.tif"), || render(b"B-pixels"))
            .await;
        let resp = to_http_response_cached(&engine, b, inm);
        assert_eq!(resp.status(), StatusCode::OK);
        assert_ne!(
            resp.headers()[axum::http::header::ETAG].to_str().unwrap(),
            old_etag
        );
        assert_eq!(resp_body_string(resp).await, "B-pixels");
    }
}
