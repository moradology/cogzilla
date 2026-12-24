use super::*;
use crate::http::handle_bytes_request;
use crate::http::query::parse_query;
use crate::http::test_support::TempTestFile;
use bytes::Bytes;
use cogzilla_catalog::catalog::MosaicJsonCatalog;
use hyper::header::ALLOW;

fn temp_json(contents: &str) -> TempTestFile {
    TempTestFile::write_bytes("mosaicjson_mod", "json", contents.as_bytes())
}

const SAMPLE_MOSAICJSON: &str = r#"{"mosaicjson":"0.0.3","version":"1.0.0","minzoom":0,"maxzoom":4,"quadkey_zoom":0,"bounds":[-180,-85,180,85],"tiles":{"":["https://example.com/a.tif"]}}"#;

fn engine_with_catalog(name: &str) -> Arc<TileEngine> {
    let engine = Arc::new(TileEngine::new(1024 * 1024));
    let cat = Arc::new(
        MosaicJsonCatalog::from_json_str(SAMPLE_MOSAICJSON).expect("valid sample MosaicJSON"),
    );
    engine.register_catalog(name, cat);
    engine
}

async fn send_req(
    engine: &Arc<TileEngine>,
    method: Method,
    uri: &str,
    body: Bytes,
) -> (StatusCode, hyper::HeaderMap, Bytes) {
    crate::http::test_support::send_req(engine, method, uri, &[], body).await
}

#[test]
fn mosaic_query_from_pq_maps_default_and_populated_fields() {
    let empty = parse_query(None);
    let q_default = mosaic_query_from_pq(&empty);
    assert!(q_default.cql2_filter.is_none());
    assert!(q_default.cql2_filter_lang.is_none());
    assert!(q_default.datetime.is_none());
    assert!(q_default.collections.is_empty());
    assert!(q_default.assets.is_empty());
    assert!(q_default.quality_expr.is_none());
    assert!(q_default.scan_limit.is_none());

    let populated = parse_query(Some(
        "filter=eo:cloud_cover<10&filter-lang=cql2-text&datetime=2024-01-01/2024-06-01&collections=s2-l2a,l8&assets=red,nir&pixel_selection=highest&quality_expr=b1&scan_limit=25&sort_by_datetime=asc",
    ));
    let q = mosaic_query_from_pq(&populated);
    assert_eq!(q.cql2_filter.as_deref(), Some("eo:cloud_cover<10"));
    assert_eq!(q.cql2_filter_lang.as_deref(), Some("cql2-text"));
    assert_eq!(q.datetime.as_deref(), Some("2024-01-01/2024-06-01"));
    assert_eq!(q.collections, vec!["s2-l2a", "l8"]);
    assert_eq!(q.assets, vec!["red", "nir"]);
    assert_eq!(q.pixel_selection, populated.pixel_selection);
    assert_eq!(q.quality_expr.as_deref(), Some("b1"));
    assert_eq!(q.scan_limit, Some(25));
    assert_eq!(q.sort_by_datetime, populated.sort_by_datetime);
}

#[test]
fn mosaic_endpoint_prefix_empty_tile_and_wmts_title() {
    let mj = MosaicEndpoint::MosaicJson {
        url: Some("a.json".into()),
    };
    assert_eq!(mj.prefix(), "mosaicjson");
    assert!(!mj.empty_tile_as_200());
    assert_eq!(mj.wmts_title(), "MosaicJSON");

    let named = MosaicEndpoint::NamedCatalog {
        name: "landsat".into(),
    };
    assert_eq!(named.prefix(), "mosaic/landsat");
    assert!(named.empty_tile_as_200());
    assert_eq!(named.wmts_title(), "landsat");

    let gp = MosaicEndpoint::StatelessGeoParquet {
        url: "scenes.parquet".into(),
    };
    assert_eq!(gp.prefix(), "mosaic");
    assert!(gp.empty_tile_as_200());
    assert_eq!(gp.wmts_title(), "GeoParquet Mosaic");
}

#[tokio::test]
async fn mosaic_endpoint_resolve_and_source_id_paths() {
    let engine = engine_with_catalog("demo");

    // MosaicJson without url: resolve fails with BadRequest, resolve_optional returns Ok(None).
    let mj_missing = MosaicEndpoint::MosaicJson { url: None };
    let err = mj_missing
        .resolve_with_source_id(&engine)
        .await
        .err()
        .unwrap();
    assert!(matches!(err, TilerError::BadRequest(ref msg) if msg.contains("missing ?url=")));
    assert!(
        mj_missing
            .resolve_optional(&engine)
            .await
            .unwrap()
            .is_none()
    );

    // MosaicJson with local file: resolves with deterministic #mj=<16-hex> source id.
    let tmp = temp_json(SAMPLE_MOSAICJSON);
    let mj_local = MosaicEndpoint::MosaicJson {
        url: Some(tmp.path_str()),
    };
    let (resolved, sid, _) = mj_local.resolve_with_source_id(&engine).await.unwrap();
    assert!(matches!(resolved, ResolvedMosaic::MosaicJson(_)));
    assert!(
        sid.starts_with("#mj=") && sid.len() == 20,
        "unexpected source id: {sid}"
    );
    assert!(mj_local.resolve_optional(&engine).await.unwrap().is_some());

    // NamedCatalog: unknown returns NotFound; registered returns #cat=<ptr>:g<gen>.
    let unknown = MosaicEndpoint::NamedCatalog {
        name: "nope".into(),
    };
    assert!(matches!(
        unknown.resolve_with_source_id(&engine).await.err(),
        Some(TilerError::NotFound(_))
    ));
    assert!(matches!(
        unknown.resolve_optional(&engine).await.err(),
        Some(TilerError::NotFound(_))
    ));

    let known = MosaicEndpoint::NamedCatalog {
        name: "demo".into(),
    };
    let (resolved, sid, _) = known.resolve_with_source_id(&engine).await.unwrap();
    assert!(matches!(resolved, ResolvedMosaic::Catalog { .. }));
    assert!(
        sid.starts_with("#cat=") && sid.contains(":g"),
        "unexpected source id: {sid}"
    );
    assert!(known.resolve_optional(&engine).await.unwrap().is_some());
}

#[test]
fn is_temporal_mosaic_route_matrix() {
    assert!(is_temporal_mosaic_route(
        &Method::GET,
        &["mosaicjson", "tiles", "0", "0", "0.png"]
    ));
    assert!(is_temporal_mosaic_route(
        &Method::GET,
        &[
            "mosaicjson",
            "tiles",
            "WebMercatorQuad",
            "2",
            "1",
            "1@2x.webp"
        ]
    ));
    assert!(is_temporal_mosaic_route(
        &Method::GET,
        &["mosaic", "tiles", "0", "0", "0.png"]
    ));
    assert!(is_temporal_mosaic_route(
        &Method::GET,
        &["mosaic", "demo", "tiles", "0", "0", "0.png"]
    ));
    assert!(is_temporal_mosaic_route(
        &Method::GET,
        &[
            "mosaic",
            "demo",
            "tiles",
            "WorldCRS84Quad",
            "1",
            "0",
            "0.png"
        ]
    ));

    // Invalid tile coordinates, reserved catalog names, unmatched prefixes, and unsupported methods.
    assert!(!is_temporal_mosaic_route(
        &Method::GET,
        &["mosaicjson", "tiles", "badz", "0", "0.png"]
    ));
    assert!(!is_temporal_mosaic_route(
        &Method::GET,
        &["mosaic", "register", "tiles", "0", "0", "0.png"]
    ));
    assert!(!is_temporal_mosaic_route(
        &Method::GET,
        &["cog", "tiles", "0", "0", "0.png"]
    ));
    assert!(!is_temporal_mosaic_route(
        &Method::DELETE,
        &["mosaic", "demo", "tiles", "0", "0", "0.png"]
    ));
}

#[test]
fn method_not_allowed_for_sub_sets_expected_allow_header() {
    let named = MosaicEndpoint::NamedCatalog {
        name: "demo".into(),
    };
    let mj = MosaicEndpoint::MosaicJson { url: None };

    for sub in [
        &["validate"][..],
        &["feature"][..],
        &["feature", "128x128.png"][..],
        &["points"][..],
        &["profile"][..],
    ] {
        let resp = method_not_allowed_for_sub(&named, sub);
        assert_eq!(resp.status(), StatusCode::METHOD_NOT_ALLOWED);
        assert_eq!(resp.headers().get(ALLOW).unwrap(), "POST");
    }

    let stats = method_not_allowed_for_sub(&named, &["statistics"]);
    assert_eq!(stats.status(), StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(stats.headers().get(ALLOW).unwrap(), "GET, POST, HEAD");

    let root_named = method_not_allowed_for_sub(&named, &[]);
    assert_eq!(root_named.status(), StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(
        root_named.headers().get(ALLOW).unwrap(),
        "GET, HEAD, DELETE"
    );

    let root_mj = method_not_allowed_for_sub(&mj, &[]);
    assert_eq!(root_mj.status(), StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(root_mj.headers().get(ALLOW).unwrap(), "GET, HEAD");

    let info = method_not_allowed_for_sub(&named, &["info"]);
    assert_eq!(info.status(), StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(info.headers().get(ALLOW).unwrap(), "GET, HEAD");
}

#[tokio::test]
async fn handle_rejects_percentile_rescale_and_temporal_error_paths() {
    let engine = engine_with_catalog("demo");

    // Percentile / auto rescale is rejected on mosaic routes before any I/O.
    for uri in [
        "/mosaic/demo/info?rescale=auto",
        "/mosaicjson/info?rescale=p2,p98",
    ] {
        let (st, _, body) = send_req(&engine, Method::GET, uri, Bytes::new()).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "uri={uri}");
        let text = String::from_utf8_lossy(&body);
        assert!(
            text.contains("rescale=auto") || text.contains("percentile rescale"),
            "unexpected body for {uri}: {text}"
        );
    }

    // Temporal mosaic: missing ?url= on /mosaicjson -> 400.
    let (st, _, body) = send_req(
        &engine,
        Method::GET,
        "/mosaicjson/tiles/0/0/0.png?datetime_a=2024-01-01/2024-02-01&datetime_b=2024-03-01/2024-04-01&expression=t2_b1-t1_b1",
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert!(
        String::from_utf8_lossy(&body).contains("missing ?url="),
        "unexpected body: {}",
        String::from_utf8_lossy(&body)
    );

    // Temporal mosaic: /mosaic/tiles with 0 or 2 ?url= -> 400.
    for uri in [
        "/mosaic/tiles/0/0/0.png?datetime_a=2024-01-01/2024-02-01&datetime_b=2024-03-01/2024-04-01&expression=t2_b1-t1_b1",
        "/mosaic/tiles/0/0/0.png?url=a.json&url=b.json&datetime_a=2024-01-01/2024-02-01&datetime_b=2024-03-01/2024-04-01&expression=t2_b1-t1_b1",
    ] {
        let (st, _, body) = send_req(&engine, Method::GET, uri, Bytes::new()).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "uri={uri}");
        assert!(
            String::from_utf8_lossy(&body).contains("single ?url= catalog"),
            "unexpected body for {uri}: {}",
            String::from_utf8_lossy(&body)
        );
    }

    // Temporal mosaic: unknown named catalog -> 404.
    let (st, _, _) = send_req(
        &engine,
        Method::GET,
        "/mosaic/missing/tiles/0/0/0.png?datetime_a=2024-01-01/2024-02-01&datetime_b=2024-03-01/2024-04-01&expression=t2_b1-t1_b1",
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::NOT_FOUND);

    // Temporal mosaic: missing ?expression= or invalid window spec -> 422.
    let (st, _, _) = send_req(
        &engine,
        Method::GET,
        "/mosaic/demo/tiles/0/0/0.png?datetime_a=not-a-date&datetime_b=2024-03-01/2024-04-01",
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY);
}

#[tokio::test]
async fn handle_dispatch_404_and_405_paths() {
    let engine = engine_with_catalog("demo");

    // Unmatched / reserved routes -> 404.
    for (method, uri) in [
        (Method::GET, "/mosaic"),
        (Method::GET, "/mosaic/register"),
        (Method::DELETE, "/mosaic/register"),
        (Method::DELETE, "/mosaic/tiles"),
    ] {
        let (st, _, _) = send_req(&engine, method.clone(), uri, Bytes::new()).await;
        assert_eq!(st, StatusCode::NOT_FOUND, "{method} {uri}");
    }

    // POST-only subroutes called with GET -> 405 with Allow: POST.
    for uri in [
        "/mosaic/demo/validate",
        "/mosaic/demo/points",
        "/mosaic/demo/profile",
        "/mosaic/demo/feature",
        "/mosaicjson/validate",
    ] {
        let (st, hdrs, _) = send_req(&engine, Method::GET, uri, Bytes::new()).await;
        assert_eq!(st, StatusCode::METHOD_NOT_ALLOWED, "GET {uri}");
        assert_eq!(hdrs.get(ALLOW).unwrap(), "POST");
    }

    // GET-only subroutes called with POST -> 405 with Allow: GET, HEAD.
    for uri in [
        "/mosaic/demo/info",
        "/mosaic/demo/bounds",
        "/mosaic/demo/tilejson.json",
    ] {
        let (st, hdrs, _) = send_req(&engine, Method::POST, uri, Bytes::new()).await;
        assert_eq!(st, StatusCode::METHOD_NOT_ALLOWED, "POST {uri}");
        assert_eq!(hdrs.get(ALLOW).unwrap(), "GET, HEAD");
    }

    // Statistics with PUT -> 405 with Allow: GET, POST, HEAD.
    let (st, hdrs, _) = send_req(
        &engine,
        Method::PUT,
        "/mosaic/demo/statistics",
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(hdrs.get(ALLOW).unwrap(), "GET, POST, HEAD");

    // Root named catalog with PUT -> 405 with Allow: GET, HEAD, DELETE.
    let (st, hdrs, _) = send_req(&engine, Method::PUT, "/mosaic/demo", Bytes::new()).await;
    assert_eq!(st, StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(hdrs.get(ALLOW).unwrap(), "GET, HEAD, DELETE");

    // Root mosaicjson with PUT -> 405 with Allow: GET, HEAD.
    let (st, hdrs, _) = send_req(&engine, Method::PUT, "/mosaicjson", Bytes::new()).await;
    assert_eq!(st, StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(hdrs.get(ALLOW).unwrap(), "GET, HEAD");
}

#[tokio::test]
async fn two_engines_serving_different_mosaicjson_revisions_produce_distinct_tile_cache_keys_1631()
{
    use std::sync::atomic::{AtomicUsize, Ordering};

    let make_tif = |val: f64| -> Vec<u8> {
        cogzilla_tiff::geotiff::write_geotiff_typed_f64(
            &[val; 16],
            1,
            cogzilla_tiler::SampleType::Uint8,
            cogzilla_tiff::geotiff::GeoTiffGridSpec::uncompressed(
                4,
                4,
                [-180.0, -85.0, 180.0, 85.0],
                4326,
                false,
            ),
        )
        .to_vec()
    };
    let tif_a = Arc::new(make_tif(20.0));
    let tif_b = Arc::new(make_tif(220.0));

    let mosaic_hits = Arc::new(AtomicUsize::new(0));
    let server = {
        let mosaic_hits = Arc::clone(&mosaic_hits);
        let tif_a = Arc::clone(&tif_a);
        let tif_b = Arc::clone(&tif_b);
        cogzilla_io::test_http::MockHttpServer::spawn_with_addr(move |addr| {
            let body_a = format!(
                r#"{{"mosaicjson":"0.0.2","version":"1.0.0","minzoom":0,"maxzoom":4,"quadkey_zoom":0,"bounds":[-180,-85,180,85],"tiles":{{"":["http://{addr}/rev_a.tif"]}}}}"#
            );
            let body_b = format!(
                r#"{{"mosaicjson":"0.0.2","version":"1.0.0","minzoom":0,"maxzoom":4,"quadkey_zoom":0,"bounds":[-180,-85,180,85],"tiles":{{"":["http://{addr}/rev_b.tif"]}}}}"#
            );
            move |req| {
                use cogzilla_io::test_http::MockResponse;
                let (ct, payload): (&str, Vec<u8>) = match req.path.as_str() {
                    "/shared-mosaic.json" => {
                        let hit = mosaic_hits.fetch_add(1, Ordering::AcqRel);
                        let body = if hit == 0 { &body_a } else { &body_b };
                        ("application/json", body.as_bytes().to_vec())
                    }
                    "/rev_a.tif" => ("image/tiff", tif_a.as_ref().clone()),
                    "/rev_b.tif" => ("image/tiff", tif_b.as_ref().clone()),
                    _ => return MockResponse::status(404, ""),
                };
                let resp = if let Some((s, e)) = req.range_span(payload.len()) {
                    MockResponse::partial(&payload[s..=e], s, e, payload.len())
                } else {
                    MockResponse::ok(payload)
                };
                resp.header("Content-Type", ct)
                    .header("Accept-Ranges", "bytes")
            }
        })
        .await
    };
    let uri = format!("{}/shared-mosaic.json", server.url());

    let engine_a = Arc::new(TileEngine::with_store_and_tile_cache(
        Arc::new(cogzilla_tiler::CogStore::new(1024 * 1024)),
        1024 * 1024,
    ));
    let engine_b = Arc::new(TileEngine::with_store_and_tile_cache(
        Arc::new(cogzilla_tiler::CogStore::new(1024 * 1024)),
        1024 * 1024,
    ));

    let tile_req = format!("/mosaicjson/tiles/WebMercatorQuad/0/0/0.png?url={uri}");
    let (st_a, _, tile_a) = send_req(&engine_a, Method::GET, &tile_req, Bytes::new()).await;
    let (st_b, _, tile_b) = send_req(&engine_b, Method::GET, &tile_req, Bytes::new()).await;
    assert_eq!(st_a, StatusCode::OK);
    assert_eq!(st_b, StatusCode::OK);
    assert_ne!(
        tile_a, tile_b,
        "two TileEngine instances serving different revisions of the same MosaicJSON URI must render distinct tile bytes"
    );

    let hash_a = engine_a
        .mosaicjson_source_hash(&uri)
        .expect("engine_a must cache its MosaicJSON revision hash");
    let hash_b = engine_b
        .mosaicjson_source_hash(&uri)
        .expect("engine_b must cache its MosaicJSON revision hash");
    assert_ne!(
        hash_a, hash_b,
        "two TileEngine instances serving different revisions must record distinct source hashes"
    );

    let key_a = format!("{tile_req}#mj={hash_a:016x}");
    let key_b = format!("{tile_req}#mj={hash_b:016x}");
    assert_ne!(key_a, key_b);
    assert!(
        engine_a.tile_cache.get(&key_a).is_some() && engine_a.tile_cache.get(&key_b).is_none(),
        "engine_a tile cache must hold only its own revision key"
    );
    assert!(
        engine_b.tile_cache.get(&key_b).is_some() && engine_b.tile_cache.get(&key_a).is_none(),
        "engine_b tile cache must hold only its own revision key"
    );

    // Repeated requests hit each engine's own warm tile cache with no cross-engine contamination.
    let (st_a2, _, tile_a2) = send_req(&engine_a, Method::GET, &tile_req, Bytes::new()).await;
    let (st_b2, _, tile_b2) = send_req(&engine_b, Method::GET, &tile_req, Bytes::new()).await;
    assert_eq!(st_a2, StatusCode::OK);
    assert_eq!(st_b2, StatusCode::OK);
    assert_eq!(tile_a2, tile_a);
    assert_eq!(tile_b2, tile_b);
    assert_eq!(mosaic_hits.load(Ordering::Acquire), 2);

    server.abort();
}

#[tokio::test]
async fn mosaic_partial_results_surface_failed_assets_and_disable_caching_2030() {
    use hyper::header::{CACHE_CONTROL, ETAG, IF_NONE_MATCH};

    let tif_bytes = cogzilla_tiff::geotiff::write_geotiff_typed_f64(
        &[120.0; 16],
        1,
        cogzilla_tiler::SampleType::Uint8,
        cogzilla_tiff::geotiff::GeoTiffGridSpec::uncompressed(
            4,
            4,
            [-10.0, -10.0, 10.0, 10.0],
            4326,
            false,
        ),
    );
    let _valid_guard = TempTestFile::write_bytes("mosaicjson_valid", "tif", &tif_bytes);
    let valid_str = _valid_guard.url();

    let missing_path = std::env::temp_dir().join(format!(
        "cogzilla_api_mosaicjson_missing_{}.tif",
        std::process::id(),
    ));
    let missing_str = missing_path.to_string_lossy().into_owned();

    // A readable COG on a different grid (so the exact same-grid polygon fast path declines)
    // and a copy whose pixel data is cut off (opens, then fails at block read).
    let extra_tif = |tag: &str, bytes: &[u8]| TempTestFile::write_bytes(tag, "tif", bytes);
    let other_grid_tif = extra_tif(
        "other_grid",
        &cogzilla_tiff::geotiff::write_geotiff_typed_f64(
            &[60.0; 64],
            1,
            cogzilla_tiler::SampleType::Uint8,
            cogzilla_tiff::geotiff::GeoTiffGridSpec::uncompressed(
                8,
                8,
                [-10.0, -10.0, 10.0, 10.0],
                4326,
                false,
            ),
        ),
    );
    let truncated_tif = extra_tif("truncated", &tif_bytes[..tif_bytes.len() - 16]);
    let truncated_str = truncated_tif.path_str();

    let partial_mj = serde_json::json!({
        "mosaicjson": "0.0.2",
        "version": "1.0.0",
        "minzoom": 0,
        "maxzoom": 4,
        "quadkey_zoom": 0,
        "bounds": [-10.0, -10.0, 10.0, 10.0],
        "tiles": { "": [&missing_str, &valid_str] }
    })
    .to_string();
    let partial_mj_file = temp_json(&partial_mj);
    let mut hetero_mj: serde_json::Value = serde_json::from_str(&partial_mj).unwrap();
    hetero_mj["tiles"][""] =
        serde_json::json!([&valid_str, &missing_str, other_grid_tif.path_str()]);
    let hetero_mj_file = temp_json(&hetero_mj.to_string());

    let clean_mj = serde_json::json!({
        "mosaicjson": "0.0.2",
        "version": "1.0.0",
        "minzoom": 0,
        "maxzoom": 4,
        "quadkey_zoom": 0,
        "bounds": [-10.0, -10.0, 10.0, 10.0],
        "tiles": { "": [&valid_str] }
    })
    .to_string();
    let clean_mj_file = temp_json(&clean_mj);

    let engine = Arc::new(TileEngine::new(1024 * 1024));
    let feature_body = Bytes::from(
        serde_json::json!({
            "type": "Feature",
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [-10.0, -10.0],
                    [10.0, -10.0],
                    [10.0, 10.0],
                    [-10.0, 10.0],
                    [-10.0, -10.0]
                ]]
            },
            "properties": {}
        })
        .to_string(),
    );

    // 1. GET /mosaicjson/bbox with one valid COG and one missing file.
    let partial_bbox_uri = format!(
        "/mosaicjson/bbox/-10,-10,10,10/64x64.png?url={}",
        partial_mj_file.path_str()
    );
    let (st, hdrs, body) = send_req(&engine, Method::GET, &partial_bbox_uri, Bytes::new()).await;
    assert_eq!(
        st,
        StatusCode::OK,
        "body: {}",
        String::from_utf8_lossy(&body)
    );
    assert_eq!(
        hdrs.get(CACHE_CONTROL).and_then(|v| v.to_str().ok()),
        Some("no-store")
    );
    assert!(
        hdrs.get(ETAG).is_none(),
        "partial bbox response must omit ETag"
    );
    let failed_hdr = hdrs
        .get("x-failed-assets")
        .expect("partial bbox response must include X-Failed-Assets")
        .to_str()
        .unwrap();
    assert!(
        failed_hdr.contains(&missing_str),
        "X-Failed-Assets ({failed_hdr}) must contain missing path ({missing_str})"
    );
    assert!(
        hdrs.contains_key("x-assets"),
        "partial bbox response must still include X-Assets"
    );
    assert!(
        hdrs.contains_key("content-bbox"),
        "partial bbox response must still include Content-Bbox"
    );

    // Even with `If-None-Match: *`, partial bbox must return 200 OK (never 304) with no-store and no ETag.
    let req_inm = Request::builder()
        .method(Method::GET)
        .uri(&partial_bbox_uri)
        .header(IF_NONE_MATCH, "*")
        .body(Bytes::new())
        .unwrap();
    let resp_inm = handle_bytes_request(Arc::clone(&engine), req_inm).await;
    assert_eq!(resp_inm.status(), StatusCode::OK);
    assert_eq!(
        resp_inm
            .headers()
            .get(CACHE_CONTROL)
            .and_then(|v| v.to_str().ok()),
        Some("no-store")
    );
    assert!(resp_inm.headers().get(ETAG).is_none());
    assert!(resp_inm.headers().contains_key("x-failed-assets"));

    // 2. POST /mosaicjson/feature with the same partial MosaicJSON.
    let partial_feat_uri = format!(
        "/mosaicjson/feature/64x64.png?url={}",
        partial_mj_file.path_str()
    );
    let (st, hdrs, body) = send_req(
        &engine,
        Method::POST,
        &partial_feat_uri,
        feature_body.clone(),
    )
    .await;
    assert_eq!(
        st,
        StatusCode::OK,
        "body: {}",
        String::from_utf8_lossy(&body)
    );
    assert_eq!(
        hdrs.get(CACHE_CONTROL).and_then(|v| v.to_str().ok()),
        Some("no-store")
    );
    assert!(
        hdrs.get(ETAG).is_none(),
        "partial feature response must omit ETag"
    );
    let failed_hdr = hdrs
        .get("x-failed-assets")
        .expect("partial feature response must include X-Failed-Assets")
        .to_str()
        .unwrap();
    assert!(
        failed_hdr.contains(&missing_str),
        "X-Failed-Assets ({failed_hdr}) must contain missing path ({missing_str})"
    );
    assert!(
        hdrs.contains_key("x-assets"),
        "partial feature response must still include X-Assets"
    );

    // 3. Clean MosaicJSON (no failed assets): ETag present, Cache-Control != no-store, X-Failed-Assets absent.
    let clean_bbox_uri = format!(
        "/mosaicjson/bbox/-10,-10,10,10/64x64.png?url={}",
        clean_mj_file.path_str()
    );
    let (st, hdrs, body) = send_req(&engine, Method::GET, &clean_bbox_uri, Bytes::new()).await;
    assert_eq!(
        st,
        StatusCode::OK,
        "body: {}",
        String::from_utf8_lossy(&body)
    );
    assert!(hdrs.get("x-failed-assets").is_none());
    assert!(
        hdrs.get(ETAG).is_some(),
        "clean bbox response must include ETag"
    );
    assert_ne!(
        hdrs.get(CACHE_CONTROL).and_then(|v| v.to_str().ok()),
        Some("no-store"),
        "clean bbox response must remain cacheable"
    );

    let clean_feat_uri = format!(
        "/mosaicjson/feature/64x64.png?url={}",
        clean_mj_file.path_str()
    );
    let (st, hdrs, body) =
        send_req(&engine, Method::POST, &clean_feat_uri, feature_body.clone()).await;
    assert_eq!(
        st,
        StatusCode::OK,
        "body: {}",
        String::from_utf8_lossy(&body)
    );
    assert!(hdrs.get("x-failed-assets").is_none());
    assert_ne!(
        hdrs.get(CACHE_CONTROL).and_then(|v| v.to_str().ok()),
        Some("no-store"),
        "clean feature response must not emit no-store"
    );

    // 4. Statistics over the partial MosaicJSON, and every dual-window route over a catalog
    //    whose first window lists the missing file ahead of the readable one.
    let features = [
        ["t1_missing", "2024-01-15T00:00:00Z", missing_str.as_str()],
        ["t1", "2024-01-15T00:00:00Z", valid_str.as_str()],
        [
            "t1_truncated",
            "2024-01-15T00:00:00Z",
            truncated_str.as_str(),
        ],
        ["t2", "2024-06-15T00:00:00Z", valid_str.as_str()],
    ]
    .map(|[id, dt, href]| {
        serde_json::json!({
            "type": "Feature",
            "id": id,
            "bbox": [-10.0, -10.0, 10.0, 10.0],
            "properties": { "datetime": dt },
            "assets": { "visual": { "href": href } }
        })
    });
    let catalog =
        serde_json::json!({ "type": "FeatureCollection", "features": features }).to_string();
    let catalog_file = temp_json(&catalog);
    let partial = partial_mj_file.path_str();
    let hetero = hetero_mj_file.path_str();
    let feature = String::from_utf8_lossy(&feature_body);
    let two_features =
        format!(r#"{{"type":"FeatureCollection","features":[{feature},{feature}]}}"#);
    let dt_q = format!(
        "url={}&datetime_a=2024-01-01/2024-01-31&datetime_b=2024-06-01/2024-06-30&pixel_selection=mean&expression=t2_b1-t1_b1",
        catalog_file.path_str()
    );
    for (method, uri, body) in [
        (
            Method::GET,
            format!("/mosaicjson/statistics?url={partial}"),
            Bytes::new(),
        ),
        (
            Method::POST,
            format!("/mosaicjson/statistics?url={partial}"),
            feature_body.clone(),
        ),
        (
            Method::POST,
            format!("/mosaicjson/statistics?url={partial}"),
            Bytes::from(two_features),
        ),
        (
            Method::POST,
            format!("/mosaicjson/statistics?url={hetero}"),
            feature_body.clone(),
        ),
        (
            Method::GET,
            format!("/mosaicjson/tiles/0/0/0.png?{dt_q}"),
            Bytes::new(),
        ),
        (
            Method::GET,
            format!("/mosaicjson/bbox/-10,-10,10,10/64x64.png?{dt_q}"),
            Bytes::new(),
        ),
        (
            Method::POST,
            format!("/mosaicjson/feature/64x64.png?{dt_q}"),
            feature_body.clone(),
        ),
        (
            Method::GET,
            format!("/mosaicjson/point/0,0?{dt_q}"),
            Bytes::new(),
        ),
        (
            Method::POST,
            format!("/mosaicjson/points?{dt_q}"),
            Bytes::from_static(br#"{"coordinates":[[0,0]]}"#),
        ),
        (
            Method::GET,
            format!("/mosaicjson/statistics?{dt_q}"),
            Bytes::new(),
        ),
        (
            Method::POST,
            format!("/mosaicjson/statistics?{dt_q}"),
            feature_body.clone(),
        ),
    ] {
        let label = format!("{method} {uri}");
        let (st, hdrs, body) = send_req(&engine, method, &uri, body).await;
        assert_eq!(
            st,
            StatusCode::OK,
            "{label}: {}",
            String::from_utf8_lossy(&body)
        );
        assert_eq!(
            hdrs.get(CACHE_CONTROL).and_then(|v| v.to_str().ok()),
            Some("no-store"),
            "{label}"
        );
        assert!(hdrs.get(ETAG).is_none(), "{label} must omit ETag");
        let failed_hdr = hdrs
            .get("x-failed-assets")
            .and_then(|v| v.to_str().ok())
            .unwrap_or_default();
        assert_eq!(
            failed_hdr.matches(&missing_str).count(),
            1,
            "{label}: X-Failed-Assets ({failed_hdr}) must name {missing_str} once"
        );
    }
}

#[tokio::test]
async fn mosaics_apply_colormap_space_and_registered_colormaps_3478() {
    let tif = TempTestFile::write_bytes(
        "mosaicjson_colormap",
        "tif",
        &cogzilla_tiff::geotiff::write_geotiff_typed_f64(
            &[128.0; 64],
            1,
            cogzilla_tiler::SampleType::Uint8,
            cogzilla_tiff::geotiff::GeoTiffGridSpec::uncompressed(
                8,
                8,
                [-10.0, -10.0, 10.0, 10.0],
                4326,
                false,
            ),
        ),
    );
    let mj = temp_json(
        &serde_json::json!({
            "mosaicjson": "0.0.3",
            "version": "1.0.0",
            "minzoom": 0,
            "maxzoom": 8,
            "quadkey_zoom": 0,
            "bounds": [-10.0, -10.0, 10.0, 10.0],
            "tiles": { "": [tif.path_str()] }
        })
        .to_string(),
    );
    let engine = Arc::new(TileEngine::new(1024 * 1024));
    engine.register_colormap("brand", [[10, 20, 30, 255]; 256]);
    let linear = "colormap=%7B%220%22%3A%5B255%2C0%2C0%2C255%5D%2C%22255%22%3A%5B0%2C255%2C0%2C255%5D%7D&colormap_type=linear&colormap_space=oklab";
    let mosaic = mj.path_str();
    let mut wrong = Vec::new();
    for (query, expected) in [
        (linear, [208, 169, 0, 255]),
        ("colormap_name=brand", [10, 20, 30, 255]),
        // A registered name wins over inline JSON.
        (&format!("{linear}&colormap_name=brand"), [10, 20, 30, 255]),
    ] {
        // `first` and `mean` take different render paths.
        for route in [
            format!("/cog/bbox/-5,-5,5,5/8x8.png?url={}", tif.path_str()),
            format!("/mosaicjson/bbox/-5,-5,5,5/8x8.png?url={mosaic}"),
            format!("/mosaicjson/bbox/-5,-5,5,5/8x8.png?url={mosaic}&pixel_selection=mean"),
            format!("/mosaicjson/tiles/6/32/31.png?url={mosaic}"),
            format!("/mosaicjson/tiles/6/32/31.png?url={mosaic}&pixel_selection=mean"),
        ] {
            let uri = format!("{route}&{query}");
            let (status, _, body) = send_req(&engine, Method::GET, &uri, Bytes::new()).await;
            assert_eq!(status, StatusCode::OK, "{uri}: {body:?}");
            let (_, _, rgba) = cogzilla_codec::decode_png_rgba(&body).unwrap();
            if rgba[..4] != expected {
                wrong.push(format!("{uri}: got {:?}, want {expected:?}", &rgba[..4]));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// #3484: a failing STAC API is an upstream fault, a rejected search is still the client's.
#[tokio::test]
async fn register_from_stac_api_keeps_upstream_status_3484() {
    use cogzilla_io::test_http::{MockHttpServer, MockResponse};
    let srv = MockHttpServer::spawn(|req| match req.path.as_str() {
        "/down" => MockResponse::status(503, ""),
        "/slow" => MockResponse::status(504, ""),
        "/denied" => MockResponse::status(403, ""),
        "/rejected" => MockResponse::status(400, ""),
        _ => MockResponse::ok(b"not json".to_vec()),
    })
    .await;
    let engine = Arc::new(TileEngine::new(1024 * 1024));
    let base = format!("http://user:secret@{}", srv.addr());
    for (url, expected) in [
        (format!("{base}/down?token=secret"), StatusCode::BAD_GATEWAY),
        (format!("{base}/slow"), StatusCode::GATEWAY_TIMEOUT),
        (format!("{base}/denied?token=secret"), StatusCode::FORBIDDEN),
        (format!("{base}/rejected"), StatusCode::BAD_REQUEST),
        (format!("{base}/garbage"), StatusCode::BAD_REQUEST),
        ("not a url".to_string(), StatusCode::BAD_REQUEST),
    ] {
        let body = serde_json::json!({"name": "s", "stac_api_url": url}).to_string();
        let (status, _, resp) = crate::http::test_support::send_req(
            &engine,
            Method::POST,
            "/mosaic/register",
            &[("content-type", "application/json")],
            body,
        )
        .await;
        let resp = String::from_utf8_lossy(&resp);
        assert_eq!(status, expected, "{url}: {resp}");
        assert!(!resp.contains("secret"), "{url}: {resp}");
    }
}

#[tokio::test]
async fn mosaicjson_point_and_wms_feature_info_surface_failed_assets_3536() {
    use hyper::header::{CACHE_CONTROL, ETAG, IF_NONE_MATCH};

    let tif = TempTestFile::write_bytes(
        "mosaicjson_point_3536",
        "tif",
        &cogzilla_tiff::geotiff::write_geotiff_typed_f64(
            &[120.0; 16],
            1,
            cogzilla_tiler::SampleType::Uint8,
            cogzilla_tiff::geotiff::GeoTiffGridSpec::uncompressed(
                4,
                4,
                [-10.0, -10.0, 10.0, 10.0],
                4326,
                false,
            ),
        ),
    );
    let valid = tif.path_str();
    let missing = format!("{valid}.missing.tif");
    let mosaic = |assets: &[&str]| {
        serde_json::json!({
            "mosaicjson": "0.0.3",
            "version": "1.0.0",
            "minzoom": 0,
            "maxzoom": 4,
            "quadkey_zoom": 0,
            "bounds": [-10.0, -10.0, 10.0, 10.0],
            "tiles": { "": assets }
        })
        .to_string()
    };
    let partial_json = mosaic(&[&missing, &valid]);
    let partial = temp_json(&partial_json);
    let clean = temp_json(&mosaic(&[&valid]));
    let all_failed = temp_json(&mosaic(&[&missing]));

    let engine = Arc::new(TileEngine::new(1024 * 1024));
    engine.register_catalog(
        "partial3536",
        Arc::new(MosaicJsonCatalog::from_json_str(&partial_json).expect("valid MosaicJSON")),
    );

    let wms = "SERVICE=WMS&VERSION=1.3.0&REQUEST=GetFeatureInfo&LAYERS=mosaicjson&\
               QUERY_LAYERS=mosaicjson&STYLES=&CRS=CRS:84&BBOX=-10,-10,10,10&WIDTH=4&HEIGHT=4&\
               FORMAT=image/png&INFO_FORMAT=application/json&I=1&J=1";
    let uris = |file: &TempTestFile| {
        let url = file.path_str();
        [
            format!("/mosaicjson/point/0,0?url={url}"),
            format!("/mosaicjson/wms?url={url}&{wms}"),
        ]
    };

    for uri in uris(&partial)
        .into_iter()
        .chain(["/mosaic/partial3536/point/0,0".to_string()])
    {
        for if_none_match in [None, Some("*")] {
            let mut req = Request::builder().method(Method::GET).uri(&uri);
            if let Some(value) = if_none_match {
                req = req.header(IF_NONE_MATCH, value);
            }
            let resp =
                handle_bytes_request(Arc::clone(&engine), req.body(Bytes::new()).unwrap()).await;
            let (parts, body) = resp.into_parts();
            let body = String::from_utf8_lossy(&body);
            assert_eq!(parts.status, StatusCode::OK, "{uri}: {body}");
            assert!(body.contains("120"), "{uri}: {body}");
            assert_eq!(
                parts
                    .headers
                    .get("x-failed-assets")
                    .and_then(|v| v.to_str().ok()),
                crate::api::format_redacted_asset_header(std::slice::from_ref(&missing)).as_deref(),
                "{uri}: {:?}",
                parts.headers
            );
            assert_eq!(
                parts
                    .headers
                    .get(CACHE_CONTROL)
                    .and_then(|v| v.to_str().ok()),
                Some("no-store"),
                "{uri}"
            );
            assert!(parts.headers.get(ETAG).is_none(), "{uri}");
        }
    }

    for uri in uris(&clean) {
        let (st, hdrs, body) = send_req(&engine, Method::GET, &uri, Bytes::new()).await;
        assert_eq!(
            st,
            StatusCode::OK,
            "{uri}: {}",
            String::from_utf8_lossy(&body)
        );
        assert!(hdrs.get("x-failed-assets").is_none(), "{uri}");
        assert!(
            hdrs.get(CACHE_CONTROL)
                .and_then(|v| v.to_str().ok())
                .is_some_and(|v| v.starts_with("public")),
            "{uri}: {hdrs:?}"
        );
    }

    // With no readable candidate the request fails; it is not a partial result.
    for uri in uris(&all_failed) {
        let (st, hdrs, body) = send_req(&engine, Method::GET, &uri, Bytes::new()).await;
        assert!(
            !st.is_success(),
            "{uri}: {st} {}",
            String::from_utf8_lossy(&body)
        );
        assert!(hdrs.get("x-failed-assets").is_none(), "{uri}");
        assert!(hdrs.get(CACHE_CONTROL).is_none(), "{uri}: {hdrs:?}");
    }
}

#[tokio::test]
async fn mosaic_zoom_range_applies_to_web_mercator_quad_only_3339() {
    const DOC: &str = r#"{"mosaicjson":"0.0.3","version":"1.0.0","minzoom":3,"maxzoom":8,"quadkey_zoom":0,"bounds":[-10,35,20,60],"tiles":{"":["https://example.com/a.tif"]}}"#;
    const EXPECTED: [(&str, u8, u8); 4] = [
        ("WebMercatorQuad", 3, 8),
        ("WorldCRS84Quad", 0, 23),
        ("EuropeanETRS89_LAEAQuad", 0, 15),
        ("NZTM2000Quad", 0, 21),
    ];

    // Lowest and highest `<TileMatrix>` advertised by the layer linking to `tms`.
    fn wmts_range(xml: &str, tms: &str) -> (u8, u8) {
        let link = xml
            .split("<TileMatrixSetLink>")
            .skip(1)
            .filter_map(|s| s.split("</TileMatrixSetLink>").next())
            .find(|s| s.contains(&format!("<TileMatrixSet>{tms}</TileMatrixSet>")))
            .unwrap_or_else(|| panic!("no TileMatrixSetLink for {tms}"));
        let zooms: Vec<u8> = link
            .split("<TileMatrix>")
            .skip(1)
            .filter_map(|s| s.split('<').next()?.parse().ok())
            .collect();
        (*zooms.iter().min().unwrap(), *zooms.iter().max().unwrap())
    }

    async fn body_of(engine: &Arc<TileEngine>, uri: &str) -> String {
        let (st, _, body) = send_req(engine, Method::GET, uri, Bytes::new()).await;
        let body = String::from_utf8_lossy(&body).into_owned();
        assert_eq!(st, StatusCode::OK, "{uri}: {body}");
        body
    }

    let doc = temp_json(DOC);
    let engine = Arc::new(TileEngine::new(1024 * 1024));
    engine.register_catalog(
        "zooms",
        Arc::new(MosaicJsonCatalog::from_json_str(DOC).expect("valid MosaicJSON")),
    );
    let url = format!("url={}", doc.path_str());
    let mut wrong = Vec::new();
    let mut check = |got: (u8, u8), want: (u8, u8), what: String| {
        if got != want {
            wrong.push(format!("{what}: got {got:?}, want {want:?}"));
        }
    };

    for (prefix, query) in [("/mosaicjson", url.as_str()), ("/mosaic/zooms", "")] {
        let all_tms = body_of(&engine, &format!("{prefix}/WMTSCapabilities.xml?{query}")).await;
        for (tms, minz, maxz) in EXPECTED {
            // (query override, expected range)
            for (extra, want) in [
                ("", (minz, maxz)),
                ("&minzoom=4", (4, maxz)),
                ("&maxzoom=6", (minz, 6)),
                ("&minzoom=4&maxzoom=6", (4, 6)),
            ] {
                let uri = format!("{prefix}/{tms}/tilejson.json?{query}{extra}");
                let tj: serde_json::Value =
                    serde_json::from_str(&body_of(&engine, &uri).await).unwrap();
                let zoom = |v: &serde_json::Value| u8::try_from(v.as_u64().unwrap()).unwrap();
                check(
                    (zoom(&tj["minzoom"]), zoom(&tj["maxzoom"])),
                    want,
                    uri.clone(),
                );
                assert_eq!(tj["center"][2], tj["minzoom"], "{uri}");

                let uri = format!("{prefix}/{tms}/WMTSCapabilities.xml?{query}{extra}");
                check(wmts_range(&body_of(&engine, &uri).await, tms), want, uri);

                let uri = format!("{prefix}/tiles/{tms}?{query}{extra}");
                let set: serde_json::Value =
                    serde_json::from_str(&body_of(&engine, &uri).await).unwrap();
                let zooms: Vec<u8> = set["tileMatrixSetLimits"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|l| l["tileMatrix"].as_str().unwrap().parse().unwrap())
                    .collect();
                let got = (*zooms.iter().min().unwrap(), *zooms.iter().max().unwrap());
                check(got, want, uri);
            }
            let what = format!("{prefix} multi-TMS {tms}");
            check(wmts_range(&all_tms, tms), (minz, maxz), what);
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Both ways `/mosaicjson/tiles` resolves resampling per scene, the composite and the dual-window
/// difference, warp an `EPSG:4326` source on `WorldCRS84Quad` (#3289).
// x=31: the dual-window route bounds-checks tile coordinates against `WebMercatorQuad`.
#[tokio::test]
async fn mosaicjson_tiles_apply_reproject_on_world_crs84_quad_3289() {
    let scene = |scale: f64| {
        let values: Vec<f64> = (0..16).map(|v| scale * f64::from(v * v)).collect();
        TempTestFile::write_geotiff(
            "crs84",
            4326,
            [-4.0, 0.0, 0.0, 4.0],
            1,
            cogzilla_tiler::SampleType::Float32,
            &values,
            4,
            4,
        )
    };
    let (a, b) = (scene(1.0), scene(3.0));
    let mosaic = temp_json(
        &serde_json::json!({
            "mosaicjson":"0.0.3", "version":"1.0.0", "minzoom":0, "maxzoom":8,
            "quadkey_zoom":0, "bounds":[-4.0, 0.0, 0.0, 4.0],
            "tiles":{"":[a.url(), b.url()]}
        })
        .to_string(),
    );
    let feature = |id: &str, datetime: &str, href: String| {
        serde_json::json!({
            "type":"Feature", "id":id, "bbox":[-4.0, 0.0, 0.0, 4.0],
            "properties":{"datetime":datetime}, "assets":{"visual":{"href":href}}
        })
    };
    let items = temp_json(
        &serde_json::json!({"type":"FeatureCollection", "features":[
            feature("t1", "2024-01-15T00:00:00Z", a.url()),
            feature("t2", "2024-06-15T00:00:00Z", b.url()),
        ]})
        .to_string(),
    );
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    for source in [
        format!("url={}&pixel_selection=mean", mosaic.url()),
        format!(
            "url={}&datetime_a=2024-01-01/2024-01-31&datetime_b=2024-06-01/2024-06-30&expression=t2_b1-t1_b1",
            items.url()
        ),
    ] {
        for (tms, warps) in [("WorldCRS84Quad", true), ("WGS1984Quad", false)] {
            let get = async |query: &str| {
                let uri = format!("/mosaicjson/tiles/{tms}/5/31/15.npy?{source}&{query}");
                let (status, _, body) = send_req(&engine, Method::GET, &uri, Bytes::new()).await;
                let msg = String::from_utf8_lossy(&body);
                assert_eq!(status, StatusCode::OK, "{uri}: {msg}");
                body
            };
            let nearest = get("resampling=nearest&reproject=nearest").await;
            let bilinear = get("resampling=bilinear&reproject=bilinear").await;
            assert_ne!(nearest, bilinear, "{tms} {source}: modes look alike");
            let want = if warps { &bilinear } else { &nearest };
            for query in [
                "reproject=bilinear&resampling=nearest",
                "resampling=nearest&reproject=bilinear",
            ] {
                assert!(get(query).await == *want, "{tms} {source}&{query}");
            }
        }
    }
}
