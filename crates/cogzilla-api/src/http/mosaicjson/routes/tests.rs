use super::*;

use cogzilla_catalog::catalog::MosaicJsonCatalog;
use hyper::Method;
use hyper::header::{AUTHORIZATION, CONTENT_TYPE, WWW_AUTHENTICATE};

fn sample_mosaic_payload(name: &str) -> Bytes {
    Bytes::from(
        serde_json::json!({
            "name": name,
            "catalog": {
                "mosaicjson": "0.0.3",
                "version": "1.0.0",
                "minzoom": 0,
                "maxzoom": 4,
                "quadkey_zoom": 0,
                "bounds": [-180.0, -85.0, 180.0, 85.0],
                "tiles": { "0": ["https://example.com/a.tif"] }
            }
        })
        .to_string(),
    )
}

fn dummy_startup_catalog() -> Arc<dyn cogzilla_catalog::catalog::SceneCatalog> {
    Arc::new(
        MosaicJsonCatalog::from_json_str(
            r#"{"mosaicjson":"0.0.2","version":"1.0.0","minzoom":0,"maxzoom":4,"quadkey_zoom":0,"bounds":[-180,-85,180,85],"tiles":{"0":["https://example.com/startup.tif"]}}"#,
        )
        .expect("valid startup MosaicJSON"),
    )
}

use crate::http::test_support::send_req;

#[tokio::test]
async fn mosaic_register_and_delete_enforce_admin_token_and_json_content_type() {
    let engine = Arc::new(TileEngine::new(1024 * 1024).with_admin_token(Some("s3cr3t".into())));

    // 1. Missing token -> 401 Unauthorized.
    let (st, hdrs, _) = send_req(
        &engine,
        Method::POST,
        "/mosaic/register",
        &[("content-type", "application/json")],
        sample_mosaic_payload("m1"),
    )
    .await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);
    assert_eq!(hdrs.get(WWW_AUTHENTICATE).unwrap(), "Bearer");
    assert!(engine.get_catalog("m1").is_none());

    // 2. Wrong token -> 401 Unauthorized.
    let (st, _, _) = send_req(
        &engine,
        Method::POST,
        "/mosaic/register",
        &[
            ("authorization", "Bearer wrong"),
            ("content-type", "application/json"),
        ],
        sample_mosaic_payload("m1"),
    )
    .await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);

    // 3. Valid token + text/plain (CSRF simple request) -> 415 Unsupported Media Type.
    let (st, _, _) = send_req(
        &engine,
        Method::POST,
        "/mosaic/register",
        &[
            ("authorization", "Bearer s3cr3t"),
            ("content-type", "text/plain"),
        ],
        sample_mosaic_payload("m1"),
    )
    .await;
    assert_eq!(st, StatusCode::UNSUPPORTED_MEDIA_TYPE);
    assert!(engine.get_catalog("m1").is_none());

    // 4. Valid token + missing Content-Type -> 415 Unsupported Media Type.
    let (st, _, _) = send_req(
        &engine,
        Method::POST,
        "/mosaic/register",
        &[("authorization", "Bearer s3cr3t")],
        sample_mosaic_payload("m1"),
    )
    .await;
    assert_eq!(st, StatusCode::UNSUPPORTED_MEDIA_TYPE);

    // 5. Valid Bearer token + application/json -> 200 OK.
    let (st, _, body) = send_req(
        &engine,
        Method::POST,
        "/mosaic/register",
        &[
            (AUTHORIZATION.as_str(), "Bearer s3cr3t"),
            (CONTENT_TYPE.as_str(), "application/json"),
        ],
        sample_mosaic_payload("m1"),
    )
    .await;
    assert_eq!(
        st,
        StatusCode::OK,
        "body: {}",
        String::from_utf8_lossy(&body)
    );
    assert!(engine.get_catalog("m1").is_some());

    // 6. Valid X-Admin-Token + application/json; charset=utf-8 -> 200 OK.
    let (st, _, _) = send_req(
        &engine,
        Method::POST,
        "/mosaic/register",
        &[
            ("x-admin-token", "s3cr3t"),
            ("content-type", "application/json; charset=utf-8"),
        ],
        sample_mosaic_payload("m2"),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(engine.get_catalog("m2").is_some());

    // 7. DELETE without token -> 401 Unauthorized (catalog stays).
    let (st, _, _) = send_req(&engine, Method::DELETE, "/mosaic/m1", &[], Bytes::new()).await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);
    assert!(engine.get_catalog("m1").is_some());

    // 8. DELETE with valid token -> 200 OK, catalog removed; second DELETE -> 404.
    let (st, _, _) = send_req(
        &engine,
        Method::DELETE,
        "/mosaic/m1",
        &[("x-admin-token", "s3cr3t")],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(engine.get_catalog("m1").is_none());

    let (st, _, _) = send_req(
        &engine,
        Method::DELETE,
        "/mosaic/m1",
        &[("x-admin-token", "s3cr3t")],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn startup_mosaic_is_protected_unless_explicitly_opted_in() {
    let engine = Arc::new(TileEngine::new(1024 * 1024));
    engine.register_catalog("boot_cat", dummy_startup_catalog());
    assert!(engine.is_startup_mosaic("boot_cat"));

    // Overwrite attempt over HTTP -> 403 Forbidden.
    let (st, _, _) = send_req(
        &engine,
        Method::POST,
        "/mosaic/register",
        &[("content-type", "application/json")],
        sample_mosaic_payload("boot_cat"),
    )
    .await;
    assert_eq!(st, StatusCode::FORBIDDEN);

    // Delete attempt over HTTP -> 403 Forbidden, catalog remains intact.
    let (st, _, _) = send_req(
        &engine,
        Method::DELETE,
        "/mosaic/boot_cat",
        &[],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::FORBIDDEN);
    assert!(engine.get_catalog("boot_cat").is_some());

    // Opt-in engine allows overwriting and deleting startup catalogs.
    let opt_in = Arc::new(TileEngine::new(1024 * 1024).with_allow_overwrite_startup_mosaics(true));
    opt_in.register_catalog("boot_cat", dummy_startup_catalog());

    let (st, _, _) = send_req(
        &opt_in,
        Method::POST,
        "/mosaic/register",
        &[("content-type", "application/json")],
        sample_mosaic_payload("boot_cat"),
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    let (st, _, _) = send_req(
        &opt_in,
        Method::DELETE,
        "/mosaic/boot_cat",
        &[],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(opt_in.get_catalog("boot_cat").is_none());
}

#[tokio::test]
async fn registering_new_mosaic_preserves_tile_cache_while_replace_clears_it() {
    let engine = Arc::new(TileEngine::with_store_and_tile_cache(
        Arc::new(cogzilla_tiler::CogStore::new(1024 * 1024)),
        1024 * 1024,
    ));
    engine.tile_cache.insert(
        "/cog/tiles/WebMercatorQuad/0/0/0.png?url=a.tif".into(),
        Bytes::from_static(b"cached-tile"),
        "image/png",
    );
    assert!(
        engine
            .tile_cache
            .get("/cog/tiles/WebMercatorQuad/0/0/0.png?url=a.tif")
            .is_some()
    );

    // Registering a brand-new mosaic must NOT flush tile_cache.
    let (st, _, _) = send_req(
        &engine,
        Method::POST,
        "/mosaic/register",
        &[("content-type", "application/json")],
        sample_mosaic_payload("fresh_cat"),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(
        engine
            .tile_cache
            .get("/cog/tiles/WebMercatorQuad/0/0/0.png?url=a.tif")
            .is_some(),
        "registering a new mosaic must not wipe existing tile_cache entries"
    );

    // Replacing an existing dynamic mosaic clears tile_cache to avoid serving stale tiles.
    let (st, _, _) = send_req(
        &engine,
        Method::POST,
        "/mosaic/register",
        &[("content-type", "application/json")],
        sample_mosaic_payload("fresh_cat"),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(
        engine
            .tile_cache
            .get("/cog/tiles/WebMercatorQuad/0/0/0.png?url=a.tif")
            .is_none(),
        "replacing an existing mosaic should invalidate cached tiles"
    );
}

#[tokio::test]
async fn dynamic_mosaic_registry_enforces_byte_budget_and_reclaims_on_delete() {
    let payload = sample_mosaic_payload("cat_a");
    let budget = (payload.len() as u64).max(256) + 128;
    let engine = Arc::new(TileEngine::new(1024 * 1024).with_max_registered_mosaic_bytes(budget));

    // First registration fits within budget.
    let (st, _, _) = send_req(
        &engine,
        Method::POST,
        "/mosaic/register",
        &[("content-type", "application/json")],
        payload,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let used = engine.registered_mosaic_bytes();
    assert!(used > 0 && used <= budget);

    // Second distinct catalog pushes total over budget -> 507 Insufficient Storage.
    let (st, _, _) = send_req(
        &engine,
        Method::POST,
        "/mosaic/register",
        &[("content-type", "application/json")],
        sample_mosaic_payload("cat_b"),
    )
    .await;
    assert_eq!(st, StatusCode::INSUFFICIENT_STORAGE);
    assert!(engine.get_catalog("cat_b").is_none());
    assert_eq!(engine.registered_mosaic_bytes(), used);

    // Replacing cat_a in place reuses its own budget slice -> 200 OK.
    let (st, _, _) = send_req(
        &engine,
        Method::POST,
        "/mosaic/register",
        &[("content-type", "application/json")],
        sample_mosaic_payload("cat_a"),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(engine.registered_mosaic_bytes(), used);

    // Deleting cat_a frees its bytes so cat_b can now register.
    let (st, _, _) = send_req(&engine, Method::DELETE, "/mosaic/cat_a", &[], Bytes::new()).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(engine.registered_mosaic_bytes(), 0);

    let (st, _, _) = send_req(
        &engine,
        Method::POST,
        "/mosaic/register",
        &[("content-type", "application/json")],
        sample_mosaic_payload("cat_b"),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(engine.get_catalog("cat_b").is_some());
}

#[test]
fn build_mosaic_tilejson_schema_and_fields() {
    let bounds = [-122.5, 37.5, -121.5, 38.5];
    let tj = build_mosaic_tilejson("1.2.3", bounds, 4, 14);

    assert_eq!(tj["tilejson"], "3.0.0");
    assert_eq!(tj["version"], "1.2.3");
    assert_eq!(tj["scheme"], "xyz");
    assert_eq!(tj["tiles"], serde_json::json!([]));
    assert_eq!(tj["minzoom"], 4);
    assert_eq!(tj["maxzoom"], 14);
    assert_eq!(
        tj["bounds"],
        serde_json::json!([-122.5, 37.5, -121.5, 38.5])
    );
    assert_eq!(tj["center"], serde_json::json!([-122.0, 38.0, 4]));
    assert_eq!(tj["raster_layers"], serde_json::json!({}));
}

#[test]
fn build_mosaic_tilejson_center_uses_midpoint_and_minzoom() {
    let bounds = [-180.0, -85.0, 180.0, 85.0];
    let tj = build_mosaic_tilejson("0.0.1", bounds, 0, 22);

    assert_eq!(tj["tilejson"], "3.0.0");
    assert_eq!(tj["version"], "0.0.1");
    assert_eq!(tj["minzoom"], 0);
    assert_eq!(tj["maxzoom"], 22);
    assert_eq!(tj["center"], serde_json::json!([0.0, 0.0, 0]));

    let asym = build_mosaic_tilejson("2.0.0", [10.0, -20.0, 30.0, 40.0], 6, 12);
    assert_eq!(asym["center"], serde_json::json!([20.0, 10.0, 6]));
}

fn engine_with_demo_catalog() -> Arc<TileEngine> {
    let engine = Arc::new(TileEngine::new(1024 * 1024).with_trust_proxy_headers(true));
    let cat = Arc::new(
        MosaicJsonCatalog::from_json_str(
            r#"{"mosaicjson":"0.0.3","version":"1.0.0","minzoom":1,"maxzoom":6,"quadkey_zoom":0,"bounds":[-10.0,-5.0,10.0,5.0],"tiles":{"":["https://example.com/demo.tif"]}}"#,
        )
        .expect("valid demo MosaicJSON"),
    );
    engine.register_catalog("demo", cat);
    engine
}

#[test]
fn has_json_content_type_handles_case_parameters_and_missing_headers() {
    let mut hdrs = hyper::HeaderMap::new();
    assert!(!has_json_content_type(&hdrs));

    hdrs.insert(
        CONTENT_TYPE,
        hyper::header::HeaderValue::from_static("application/json"),
    );
    assert!(has_json_content_type(&hdrs));

    hdrs.insert(
        CONTENT_TYPE,
        hyper::header::HeaderValue::from_static("APPLICATION/JSON; charset=utf-8"),
    );
    assert!(has_json_content_type(&hdrs));

    hdrs.insert(
        CONTENT_TYPE,
        hyper::header::HeaderValue::from_static("text/plain"),
    );
    assert!(!has_json_content_type(&hdrs));
}

#[tokio::test]
async fn register_validation_errors_and_response_shape() {
    let engine = Arc::new(TileEngine::new(1024 * 1024).with_trust_proxy_headers(true));

    // Invalid JSON body -> 400 Bad Request.
    let (st, _, _) = send_req(
        &engine,
        Method::POST,
        "/mosaic/register",
        &[("content-type", "application/json")],
        Bytes::from_static(b"{not-json"),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    // Missing or invalid catalog names -> 400 Bad Request.
    for bad_body in [
        serde_json::json!({}),
        serde_json::json!({"name": "../escape"}),
        serde_json::json!({"name": "register"}),
        serde_json::json!({"name": "tiles"}),
    ] {
        let (st, _, _) = send_req(
            &engine,
            Method::POST,
            "/mosaic/register",
            &[("content-type", "application/json")],
            Bytes::from(bad_body.to_string()),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "body={bad_body}");
    }

    // Valid registration respects X-Forwarded-Prefix when proxy headers are trusted.
    let (st, hdrs, body) = send_req(
        &engine,
        Method::POST,
        "/mosaic/register",
        &[
            ("content-type", "application/json"),
            ("x-forwarded-prefix", "/proxy"),
        ],
        sample_mosaic_payload("reg_ok"),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(hdrs.get(CONTENT_TYPE).unwrap(), "application/json");
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["name"], "reg_ok");
    assert!(v.to_string().contains("/proxy/mosaic/reg_ok"));

    // DELETE returns Cache-Control: no-store and deleted=true JSON body.
    let (st, hdrs, body) =
        send_req(&engine, Method::DELETE, "/mosaic/reg_ok", &[], Bytes::new()).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(hdrs.get(hyper::header::CACHE_CONTROL).unwrap(), "no-store");
    let del: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(
        del,
        serde_json::json!({ "name": "reg_ok", "deleted": true })
    );
}

#[tokio::test]
async fn validate_endpoint_accepts_valid_mosaicjson_and_rejects_invalid_payloads() {
    let engine = engine_with_demo_catalog();
    let valid_with_null = Bytes::from(
        serde_json::json!({
            "mosaicjson": "0.0.3",
            "name": null,
            "version": "1.0.0",
            "minzoom": 0,
            "maxzoom": 4,
            "quadkey_zoom": 0,
            "bounds": [-180.0, -85.0, 180.0, 85.0],
            "tiles": { "0": ["https://example.com/a.tif"] }
        })
        .to_string(),
    );

    for uri in ["/mosaicjson/validate", "/mosaic/demo/validate"] {
        let (st, hdrs, body) = send_req(
            &engine,
            Method::POST,
            uri,
            &[("content-type", "application/json")],
            valid_with_null.clone(),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "uri={uri}");
        assert_eq!(hdrs.get(CONTENT_TYPE).unwrap(), "application/json");
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["mosaicjson"], "0.0.3");
        assert!(v.get("name").is_none(), "null fields should be stripped");
    }

    // Invalid JSON -> 400.
    let (st, _, _) = send_req(
        &engine,
        Method::POST,
        "/mosaicjson/validate",
        &[("content-type", "application/json")],
        Bytes::from_static(b"not json"),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    // Missing required MosaicJSON fields -> 400.
    let (st, _, _) = send_req(
        &engine,
        Method::POST,
        "/mosaicjson/validate",
        &[("content-type", "application/json")],
        Bytes::from_static(br#"{"hello":"world"}"#),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    // GET /mosaicjson/validate -> 405 Method Not Allowed with Allow: POST.
    let (st, hdrs, _) = send_req(
        &engine,
        Method::GET,
        "/mosaicjson/validate",
        &[],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(hdrs.get(hyper::header::ALLOW).unwrap(), "POST");
}

#[tokio::test]
async fn info_root_and_info_geojson_routes_offline() {
    let engine = engine_with_demo_catalog();

    // Root catalog endpoint.
    let (st, hdrs, body) = send_req(&engine, Method::GET, "/mosaic/demo", &[], Bytes::new()).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(hdrs.get(CONTENT_TYPE).unwrap(), "application/json");
    let root: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(root["bounds"], serde_json::json!([-10.0, -5.0, 10.0, 5.0]));

    // /info default WGS84.
    let (st, _, body) =
        send_req(&engine, Method::GET, "/mosaic/demo/info", &[], Bytes::new()).await;
    assert_eq!(st, StatusCode::OK);
    let info: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(info["minzoom"], 1);
    assert_eq!(info["maxzoom"], 6);
    assert_eq!(info["bounds"], serde_json::json!([-10.0, -5.0, 10.0, 5.0]));

    // /info with crs=EPSG:3857 reprojects bounds.
    let (st, _, body) = send_req(
        &engine,
        Method::GET,
        "/mosaic/demo/info?crs=EPSG:3857",
        &[],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let info_3857: serde_json::Value = serde_json::from_slice(&body).unwrap();
    let b = info_3857["bounds"].as_array().unwrap();
    assert!(b[0].as_f64().unwrap() < -1_000_000.0);
    assert!(b[2].as_f64().unwrap() > 1_000_000.0);

    // /info.geojson returns GeoJSON Feature with Polygon geometry.
    let (st, hdrs, body) = send_req(
        &engine,
        Method::GET,
        "/mosaic/demo/info.geojson",
        &[],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(hdrs.get(CONTENT_TYPE).unwrap(), "application/geo+json");
    let gj: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(gj["type"], "Feature");
    assert_eq!(gj["geometry"]["type"], "Polygon");
    assert_eq!(gj["properties"]["minzoom"], 1);

    // Missing catalog -> 404; /mosaicjson/info without ?url= -> 400.
    let (st, _, _) = send_req(
        &engine,
        Method::GET,
        "/mosaic/missing/info",
        &[],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::NOT_FOUND);
    let (st, _, _) = send_req(&engine, Method::GET, "/mosaicjson/info", &[], Bytes::new()).await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn bounds_route_default_and_custom_crs_and_404() {
    let engine = engine_with_demo_catalog();

    let (st, hdrs, body) = send_req(
        &engine,
        Method::GET,
        "/mosaic/demo/bounds",
        &[],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(hdrs.get(CONTENT_TYPE).unwrap(), "application/json");
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["bounds"], serde_json::json!([-10.0, -5.0, 10.0, 5.0]));

    let (st, _, body) = send_req(
        &engine,
        Method::GET,
        "/mosaic/demo/bounds?crs=EPSG:3857",
        &[],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let v3857: serde_json::Value = serde_json::from_slice(&body).unwrap();
    let b = v3857["bounds"].as_array().unwrap();
    assert!(b[0].as_f64().unwrap() < -1_000_000.0);
    assert!(b[2].as_f64().unwrap() > 1_000_000.0);

    let (st, _, _) = send_req(
        &engine,
        Method::GET,
        "/mosaic/missing/bounds",
        &[],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn tilejson_routes_default_explicit_tms_overrides_and_404() {
    let engine = engine_with_demo_catalog();

    let (st, hdrs, body) = send_req(
        &engine,
        Method::GET,
        "/mosaic/demo/tilejson.json",
        &[("host", "tiles.test")],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(hdrs.get(CONTENT_TYPE).unwrap(), "application/json");
    let tj: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(tj["tilejson"], "3.0.0");
    assert_eq!(tj["minzoom"], 1);
    assert_eq!(tj["maxzoom"], 6);
    assert!(
        tj["tiles"][0]
            .as_str()
            .unwrap()
            .contains("/mosaic/demo/tiles/WebMercatorQuad/{z}/{x}/{y}")
    );

    let (st, _, body) = send_req(
        &engine,
        Method::GET,
        "/mosaic/demo/WorldCRS84Quad/tilejson.json?minzoom=2&maxzoom=5",
        &[("host", "tiles.test")],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let tj_crs84: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(tj_crs84["minzoom"], 2);
    assert_eq!(tj_crs84["maxzoom"], 5);
    assert!(
        tj_crs84["tiles"][0]
            .as_str()
            .unwrap()
            .contains("/mosaic/demo/tiles/WorldCRS84Quad/{z}/{x}/{y}")
    );

    let (st, _, _) = send_req(
        &engine,
        Method::GET,
        "/mosaic/missing/tilejson.json",
        &[],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn wmts_capabilities_routes_multi_tms_explicit_tms_and_errors() {
    let engine = engine_with_demo_catalog();

    let (st, hdrs, body) = send_req(
        &engine,
        Method::GET,
        "/mosaic/demo/WMTSCapabilities.xml",
        &[("host", "tiles.test")],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(hdrs.get(CONTENT_TYPE).unwrap(), "application/xml");
    let xml = String::from_utf8_lossy(&body);
    assert!(xml.contains("<Capabilities"));
    assert!(xml.contains("demo"));

    let (st, hdrs, body) = send_req(
        &engine,
        Method::GET,
        "/mosaic/demo/WebMercatorQuad/WMTSCapabilities.xml",
        &[("host", "tiles.test")],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(hdrs.get(CONTENT_TYPE).unwrap(), "application/xml");
    let xml = String::from_utf8_lossy(&body);
    assert!(xml.contains("WebMercatorQuad"));
    assert!(xml.contains("demo"));

    let (st, _, _) = send_req(
        &engine,
        Method::GET,
        "/mosaic/demo/UnknownTMS/WMTSCapabilities.xml",
        &[],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY);

    let (st, _, _) = send_req(
        &engine,
        Method::GET,
        "/mosaic/missing/WMTSCapabilities.xml",
        &[],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn map_html_and_viewer_routes_and_missing_catalog_404() {
    let engine = engine_with_demo_catalog();

    for uri in ["/mosaic/demo/map.html", "/mosaic/demo/viewer"] {
        let (st, hdrs, body) = send_req(&engine, Method::GET, uri, &[], Bytes::new()).await;
        assert_eq!(st, StatusCode::OK, "uri={uri}");
        assert_eq!(hdrs.get(CONTENT_TYPE).unwrap(), "text/html; charset=utf-8");
        let html = String::from_utf8_lossy(&body);
        assert!(html.contains("/mosaic/demo/WebMercatorQuad/tilejson.json"));
    }

    let (st, _, body) = send_req(
        &engine,
        Method::GET,
        "/mosaic/demo/WorldCRS84Quad/map.html?bidx=1",
        &[("x-forwarded-prefix", "/app")],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let html = String::from_utf8_lossy(&body);
    assert!(html.contains("/app/mosaic/demo/WorldCRS84Quad/tilejson.json?bidx=1"));

    // Unknown named catalog -> 404.
    let (st, _, _) = send_req(
        &engine,
        Method::GET,
        "/mosaic/missing/map.html",
        &[],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::NOT_FOUND);

    // /mosaicjson/map.html works without ?url= (renders viewer pointing at tilejson).
    let (st, _, body) = send_req(
        &engine,
        Method::GET,
        "/mosaicjson/map.html",
        &[],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(String::from_utf8_lossy(&body).contains("/mosaicjson/WebMercatorQuad/tilejson.json"));
}

#[tokio::test]
async fn ogc_tilesets_list_and_single_tms_routes() {
    let engine = engine_with_demo_catalog();

    let (st, hdrs, body) = send_req(
        &engine,
        Method::GET,
        "/mosaic/demo/tiles",
        &[],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(hdrs.get(CONTENT_TYPE).unwrap(), "application/json");
    let list: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert!(list["tilesets"].as_array().is_some_and(|a| !a.is_empty()));

    let (st, _, body) = send_req(
        &engine,
        Method::GET,
        "/mosaic/demo/tiles/WebMercatorQuad?minzoom=8",
        &[],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let ts: serde_json::Value = serde_json::from_slice(&body).unwrap();
    let limits = ts["tileMatrixSetLimits"].as_array().unwrap();
    assert_eq!(limits.len(), 1);
    assert_eq!(limits[0]["tileMatrix"], "8");
    assert!(ts.get("tileMatrixSetURI").is_some() || ts.get("crs").is_some());

    let (st, _, _) = send_req(
        &engine,
        Method::GET,
        "/mosaic/demo/tiles/NoSuchTms",
        &[],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY);

    // /mosaicjson/tiles and /mosaicjson/tiles/{tms} tolerate missing ?url= via resolve_optional.
    let (st, _, body) =
        send_req(&engine, Method::GET, "/mosaicjson/tiles", &[], Bytes::new()).await;
    assert_eq!(st, StatusCode::OK);
    let mj_list: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert!(
        mj_list["tilesets"]
            .as_array()
            .is_some_and(|a| !a.is_empty())
    );

    let (st, _, _) = send_req(
        &engine,
        Method::GET,
        "/mosaicjson/tiles/WebMercatorQuad",
        &[],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
}

#[tokio::test]
async fn asset_listing_and_query_error_routes_offline() {
    let engine = engine_with_demo_catalog();

    for uri in [
        "/mosaic/demo/assets",
        "/mosaic/demo/assets?bbox=-10,-5,10,5",
        "/mosaic/demo/bbox/-10,-5,10,5/assets",
        "/mosaic/demo/point/0,0/assets",
        "/mosaic/demo/tiles/0/0/0/assets",
        "/mosaic/demo/tiles/WebMercatorQuad/0/0/0/assets",
        "/mosaic/demo/0/0/0/assets",
    ] {
        let (st, hdrs, body) = send_req(&engine, Method::GET, uri, &[], Bytes::new()).await;
        assert_eq!(
            st,
            StatusCode::OK,
            "uri={uri}, body={}",
            String::from_utf8_lossy(&body)
        );
        assert_eq!(hdrs.get(CONTENT_TYPE).unwrap(), "application/json");
        let arr: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(
            arr,
            serde_json::json!(["https://example.com/demo.tif"]),
            "uri={uri}"
        );
    }

    for bad_uri in [
        "/mosaic/demo/bbox/not_a_bbox/assets",
        "/mosaic/demo/point/not_a_coord/assets",
        "/mosaic/demo/tiles/badz/0/0/assets",
    ] {
        let (st, _, _) = send_req(&engine, Method::GET, bad_uri, &[], Bytes::new()).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "bad_uri={bad_uri}");
    }
}

#[tokio::test]
async fn route_error_404_405_and_dynamic_tiles_validation_paths() {
    let engine = engine_with_demo_catalog();

    // Unknown subroute -> 404.
    let (st, _, _) = send_req(
        &engine,
        Method::GET,
        "/mosaic/demo/no_such_route",
        &[],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::NOT_FOUND);

    // Malformed point/bbox coordinates and invalid feature JSON -> 400.
    let (st, _, _) = send_req(
        &engine,
        Method::GET,
        "/mosaic/demo/point/bad_coord",
        &[],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    let (st, _, _) = send_req(
        &engine,
        Method::GET,
        "/mosaic/demo/bbox/bad_bbox",
        &[],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    let (st, _, _) = send_req(
        &engine,
        Method::POST,
        "/mosaic/demo/feature",
        &[("content-type", "application/json")],
        Bytes::from_static(b"{invalid-geojson"),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    // Dynamic /mosaic/tiles coordinate and missing-url validation -> 400.
    let (st, _, _) = send_req(
        &engine,
        Method::GET,
        "/mosaic/tiles/bad/path",
        &[],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    let (st, _, _) = send_req(
        &engine,
        Method::GET,
        "/mosaic/tiles/0/0/0.png",
        &[],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    // Wrong HTTP method on GET route -> 405 with Allow header.
    let (st, hdrs, _) = send_req(
        &engine,
        Method::POST,
        "/mosaic/demo/bounds",
        &[],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(hdrs.get(hyper::header::ALLOW).unwrap(), "GET, HEAD");
}

#[tokio::test]
async fn geoparquet_polar_mosaic_geographic_endpoints_and_polar_tms_1884() {
    use cogzilla_catalog::geoparquet::test_fixtures::build_custom_stac_geoparquet;
    use cogzilla_tiff::geotiff::{GeoTiffGridSpec, write_geotiff_typed_f64};
    use cogzilla_tiler::SampleType;

    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "cogzilla-polar-mosaic-1884-{}-{nanos}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();

    let make_tif = |path: &std::path::Path, bbox: [f64; 4], fill: f64| {
        let vals = vec![fill; 16 * 16];
        let bytes = write_geotiff_typed_f64(
            &vals,
            1,
            SampleType::Uint8,
            GeoTiffGridSpec::uncompressed(16, 16, bbox, 4326, false),
        );
        std::fs::write(path, bytes).unwrap();
        path.to_str().unwrap().to_string()
    };

    let north_tif = make_tif(&dir.join("north.tif"), [-20.0, 86.0, 20.0, 88.0], 117.0);
    let south_tif = make_tif(&dir.join("south.tif"), [-20.0, -88.0, 20.0, -86.0], 42.0);
    let mid_tif = make_tif(&dir.join("mid.tif"), [-10.0, 40.0, 10.0, 45.0], 77.0);
    let dl_east_tif = make_tif(&dir.join("dl_east.tif"), [172.0, 86.0, 179.0, 88.0], 91.0);
    let dl_west_tif = make_tif(&dir.join("dl_west.tif"), [-179.0, 86.0, -172.0, 88.0], 92.0);

    let (gp_bytes, _) = build_custom_stac_geoparquet(&[
        ([-20.0, 86.0, 20.0, 88.0], north_tif.as_str()),
        ([-20.0, -88.0, 20.0, -86.0], south_tif.as_str()),
        ([-10.0, 40.0, 10.0, 45.0], mid_tif.as_str()),
        ([172.0, 86.0, 179.0, 88.0], dl_east_tif.as_str()),
        ([-179.0, 86.0, -172.0, 88.0], dl_west_tif.as_str()),
    ]);
    let gp_path = dir.join("polar.parquet");
    std::fs::write(&gp_path, gp_bytes).unwrap();

    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let reg_body = Bytes::from(
        serde_json::json!({
            "name": "polar",
            "geoparquet_url": gp_path.to_str().unwrap(),
            "assets": ["visual"],
        })
        .to_string(),
    );
    let (st, _, body) = send_req(
        &engine,
        Method::POST,
        "/mosaic/register",
        &[("content-type", "application/json")],
        reg_body,
    )
    .await;
    assert_eq!(
        st,
        StatusCode::OK,
        "register failed: {}",
        String::from_utf8_lossy(&body)
    );

    // 1. North polar point sample -> 200, sample 117 (exact #1884 repro)
    let (st, _, body) = send_req(
        &engine,
        Method::GET,
        "/mosaic/polar/point/0,87?assets=visual",
        &[],
        Bytes::new(),
    )
    .await;
    assert_eq!(
        st,
        StatusCode::OK,
        "north point failed: {}",
        String::from_utf8_lossy(&body)
    );
    let pt_json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(pt_json["assets"][0]["values"][0], serde_json::json!(117.0));

    // 2. North polar point/assets -> 200, contains north TIFF href
    let (st, _, body) = send_req(
        &engine,
        Method::GET,
        "/mosaic/polar/point/0,87/assets?assets=visual",
        &[],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let pt_assets: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(pt_assets, serde_json::json!([north_tif]));

    // 3. North polar bbox/assets -> 200, contains north TIFF href
    let (st, _, body) = send_req(
        &engine,
        Method::GET,
        "/mosaic/polar/bbox/-10,86.5,10,87.5/assets?assets=visual",
        &[],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let bbox_assets: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(bbox_assets, serde_json::json!([north_tif]));

    // 4. North polar bbox .npy -> 200, 64 samples of 117 + full valid mask
    let (st, _, body) = send_req(
        &engine,
        Method::GET,
        "/mosaic/polar/bbox/-10,86.5,10,87.5.npy?assets=visual&width=8&height=8",
        &[],
        Bytes::new(),
    )
    .await;
    assert_eq!(
        st,
        StatusCode::OK,
        "north bbox npy failed: {}",
        String::from_utf8_lossy(&body)
    );
    assert!(body.starts_with(b"\x93NUMPY"), "expected NPY magic header");
    // Parse header length for NPY v1.0 (magic 6B + ver 2B + hdr_len u16 LE)
    let hdr_len = u16::from_le_bytes([body[8], body[9]]) as usize;
    let payload = &body[10 + hdr_len..];
    // Data plane (1x8x8 UInt8 = 64 bytes) + validity mask plane (1x8x8 UInt8 = 64 bytes)
    assert_eq!(
        payload.len(),
        128,
        "expected 64 data + 64 mask bytes, got {}",
        payload.len()
    );
    assert!(
        payload[..64].iter().all(|&v| v == 117),
        "all 64 north polar samples should equal 117, got {:?}",
        &payload[..64]
    );
    assert!(
        payload[64..128].iter().all(|&m| m == 255),
        "all 64 north polar mask pixels should be valid (255), got {:?}",
        &payload[64..128]
    );

    // 5. South polar point & bbox/assets -> 200, value 42 & south TIFF href
    let (st, _, body) = send_req(
        &engine,
        Method::GET,
        "/mosaic/polar/point/0,-87?assets=visual",
        &[],
        Bytes::new(),
    )
    .await;
    assert_eq!(
        st,
        StatusCode::OK,
        "south point failed: {}",
        String::from_utf8_lossy(&body)
    );
    let south_pt: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(south_pt["assets"][0]["values"][0], serde_json::json!(42.0));

    let (st, _, body) = send_req(
        &engine,
        Method::GET,
        "/mosaic/polar/bbox/-10,-87.5,10,-86.5/assets?assets=visual",
        &[],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&body).unwrap(),
        serde_json::json!([south_tif])
    );

    // 6. Mid-latitude control -> 200, value 77
    let (st, _, body) = send_req(
        &engine,
        Method::GET,
        "/mosaic/polar/point/0,42?assets=visual",
        &[],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let mid_pt: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(mid_pt["assets"][0]["values"][0], serde_json::json!(77.0));

    // 7. Non-intersecting polar queries return 204 / [] / 404
    let (st, _, _) = send_req(
        &engine,
        Method::GET,
        "/mosaic/polar/point/50,87?assets=visual",
        &[],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::NO_CONTENT);

    let (st, _, body) = send_req(
        &engine,
        Method::GET,
        "/mosaic/polar/bbox/50,86.5,60,87.5/assets?assets=visual",
        &[],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&body).unwrap(),
        serde_json::json!([])
    );

    let (st, _, _) = send_req(
        &engine,
        Method::GET,
        "/mosaic/polar/bbox/50,86.5,60,87.5.npy?assets=visual&width=8&height=8",
        &[],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::NOT_FOUND);

    // 8. Dateline-crossing polar bboxes (`e > 180` and `w > e`) return both dateline scenes
    for dl_bbox in ["170,86.5,190,87.5", "170,86.5,-170,87.5"] {
        let (st, _, body) = send_req(
            &engine,
            Method::GET,
            &format!("/mosaic/polar/bbox/{dl_bbox}/assets?assets=visual"),
            &[],
            Bytes::new(),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "dateline bbox {dl_bbox} failed");
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&body).unwrap(),
            serde_json::json!([dl_east_tif, dl_west_tif]),
            "dateline bbox {dl_bbox}"
        );
    }

    // 9. Polar TMS tile asset lookup (`UPSArcticWGS84Quad`)
    let (st, _, body) = send_req(
        &engine,
        Method::GET,
        "/mosaic/polar/tiles/UPSArcticWGS84Quad/0/0/0/assets?assets=visual",
        &[],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let tms_assets: Vec<String> = serde_json::from_slice(&body).unwrap();
    assert!(
        tms_assets.contains(&north_tif),
        "UPSArcticWGS84Quad/0/0/0/assets must contain north polar TIFF, got {tms_assets:?}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn geoparquet_first_valid_preserves_rear_scene_when_return_mask_false_1883() {
    use cogzilla_catalog::geoparquet::test_fixtures::build_custom_stac_geoparquet;
    use cogzilla_codec::decode_png_rgba;
    use cogzilla_tiff::geotiff::{
        GeoTiffGridSpec, write_geotiff_typed_f64_with_nodata_and_options,
    };
    use cogzilla_tiler::SampleType;

    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "cogzilla-first-return-mask-1883-{}-{nanos}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();

    let bbox = [-2.0, -2.0, 48.0, 44.0];
    let write_scene = |path: &std::path::Path, kind: SampleType, vals: &[f64]| {
        let bytes = write_geotiff_typed_f64_with_nodata_and_options(
            vals,
            1,
            kind,
            Some(0.0),
            GeoTiffGridSpec::uncompressed(256, 256, bbox, 4326, false),
        );
        std::fs::write(path, bytes).unwrap();
        path.to_str().unwrap().to_string()
    };

    // Top half = 17, bottom half = nodata (NaN -> encoded as 0 with GDAL_NODATA=0).
    let mut half_vals = vec![17.0f64; 256 * 256];
    for v in &mut half_vals[128 * 256..] {
        *v = f64::NAN;
    }
    let full_a_vals = vec![17.0f64; 256 * 256];
    let rear_b_vals = vec![93.0f64; 256 * 256];

    // 1. Float32 catalog: A (half nodata) over B (all 93), one scene per row group.
    let f32_a = write_scene(&dir.join("f32_a.tif"), SampleType::Float32, &half_vals);
    let f32_b = write_scene(&dir.join("f32_b.tif"), SampleType::Float32, &rear_b_vals);
    let (gp_f32_bytes, _) =
        build_custom_stac_geoparquet(&[(bbox, f32_a.as_str()), (bbox, f32_b.as_str())]);
    let gp_f32_path = dir.join("f32.parquet");
    std::fs::write(&gp_f32_path, gp_f32_bytes).unwrap();

    // 2. UInt32 catalog: A (half nodata) over B (all 93), one scene per row group.
    let u32_a = write_scene(&dir.join("u32_a.tif"), SampleType::Uint32, &half_vals);
    let u32_b = write_scene(&dir.join("u32_b.tif"), SampleType::Uint32, &rear_b_vals);
    let (gp_u32_bytes, _) =
        build_custom_stac_geoparquet(&[(bbox, u32_a.as_str()), (bbox, u32_b.as_str())]);
    let gp_u32_path = dir.join("u32.parquet");
    std::fs::write(&gp_u32_path, gp_u32_bytes).unwrap();

    // 3. Positive controls: fully valid front scene A (all 17) over rear scene B (all 93).
    let f32_full_a = write_scene(
        &dir.join("f32_full_a.tif"),
        SampleType::Float32,
        &full_a_vals,
    );
    let (gp_f32_full_bytes, _) =
        build_custom_stac_geoparquet(&[(bbox, f32_full_a.as_str()), (bbox, f32_b.as_str())]);
    let gp_f32_full_path = dir.join("f32_full.parquet");
    std::fs::write(&gp_f32_full_path, gp_f32_full_bytes).unwrap();

    let u32_full_a = write_scene(
        &dir.join("u32_full_a.tif"),
        SampleType::Uint32,
        &full_a_vals,
    );
    let (gp_u32_full_bytes, _) =
        build_custom_stac_geoparquet(&[(bbox, u32_full_a.as_str()), (bbox, u32_b.as_str())]);
    let gp_u32_full_path = dir.join("u32_full.parquet");
    std::fs::write(&gp_u32_full_path, gp_u32_full_bytes).unwrap();

    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    for (name, gp_path) in [
        ("f32_1883", &gp_f32_path),
        ("u32_1883", &gp_u32_path),
        ("f32_full_1883", &gp_f32_full_path),
        ("u32_full_1883", &gp_u32_full_path),
    ] {
        let reg_body = Bytes::from(
            serde_json::json!({
                "name": name,
                "geoparquet_url": gp_path.to_str().unwrap(),
                "assets": ["visual"],
            })
            .to_string(),
        );
        let (st, _, body) = send_req(
            &engine,
            Method::POST,
            "/mosaic/register",
            &[("content-type", "application/json")],
            reg_body,
        )
        .await;
        assert_eq!(
            st,
            StatusCode::OK,
            "register {name} failed: {}",
            String::from_utf8_lossy(&body)
        );
    }

    let parse_x_assets = |hdrs: &hyper::HeaderMap| -> Vec<String> {
        hdrs.get("x-assets")
            .and_then(|v| v.to_str().ok())
            .map(|s| {
                s.split(',')
                    .map(|p| p.trim().to_string())
                    .filter(|p| !p.is_empty())
                    .collect()
            })
            .unwrap_or_default()
    };

    let parse_npy_u32 = |body: &[u8]| -> (String, Vec<u32>) {
        assert!(body.starts_with(b"\x93NUMPY"), "expected NPY magic header");
        let hdr_len = u16::from_le_bytes([body[8], body[9]]) as usize;
        let hdr = std::str::from_utf8(&body[10..10 + hdr_len])
            .unwrap()
            .to_string();
        let payload = &body[10 + hdr_len..];
        assert_eq!(payload.len() % 4, 0);
        let vals: Vec<u32> = payload
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        (hdr, vals)
    };

    // --- Case 1: Float32 PNG with return_mask=true AND return_mask=false ---
    for return_mask in [true, false] {
        let uri = format!(
            "/mosaic/f32_1883/tiles/WebMercatorQuad/3/4/3.png?assets=visual&pixel_selection=first&resampling=nearest&rescale=0,255&return_mask={return_mask}"
        );
        let (st, hdrs, body) = send_req(&engine, Method::GET, &uri, &[], Bytes::new()).await;
        assert_eq!(
            st,
            StatusCode::OK,
            "f32 PNG return_mask={return_mask} failed"
        );
        let assets = parse_x_assets(&hdrs);
        assert!(
            assets.contains(&f32_a) && assets.contains(&f32_b),
            "f32 PNG return_mask={return_mask} X-Assets must contain both A and B, got {assets:?}"
        );
        let (w, h, rgba) = decode_png_rgba(&body).expect("valid PNG");
        assert_eq!((w, h), (256, 256));
        let count_17 = rgba
            .chunks_exact(4)
            .filter(|p| p[0] == 17 && p[1] == 17 && p[2] == 17)
            .count();
        let count_93 = rgba
            .chunks_exact(4)
            .filter(|p| p[0] == 93 && p[1] == 93 && p[2] == 93)
            .count();
        assert!(
            count_17 > 0 && count_93 > 0,
            "return_mask={return_mask}: expected both 17 and 93 pixels, got 17={count_17}, 93={count_93}"
        );
        assert_eq!(
            count_17 + count_93,
            256 * 256,
            "return_mask={return_mask}: no black/nodata pixels should remain (17={count_17}, 93={count_93})"
        );
    }

    // --- Case 2: UInt32 NPY with return_mask=true AND return_mask=false ---
    for return_mask in [true, false] {
        let uri = format!(
            "/mosaic/u32_1883/tiles/WebMercatorQuad/3/4/3.npy?assets=visual&pixel_selection=first&resampling=nearest&return_mask={return_mask}"
        );
        let (st, hdrs, body) = send_req(&engine, Method::GET, &uri, &[], Bytes::new()).await;
        assert_eq!(
            st,
            StatusCode::OK,
            "u32 NPY return_mask={return_mask} failed"
        );
        let assets = parse_x_assets(&hdrs);
        assert!(
            assets.contains(&u32_a) && assets.contains(&u32_b),
            "u32 NPY return_mask={return_mask} X-Assets must contain both A and B, got {assets:?}"
        );
        let (hdr, vals) = parse_npy_u32(&body);
        assert!(hdr.contains("<u4"), "expected <u4 dtype, got {hdr}");
        let expected_planes = if return_mask { 2 } else { 1 };
        assert_eq!(
            vals.len(),
            expected_planes * 256 * 256,
            "return_mask={return_mask}: unexpected NPY length for header {hdr}"
        );
        let data = &vals[..256 * 256];
        let count_17 = data.iter().filter(|&&v| v == 17).count();
        let count_93 = data.iter().filter(|&&v| v == 93).count();
        assert!(
            count_17 > 0 && count_93 > 0,
            "return_mask={return_mask}: expected both 17 and 93 values, got 17={count_17}, 93={count_93}"
        );
        assert_eq!(
            count_17 + count_93,
            256 * 256,
            "return_mask={return_mask}: no 0/nodata values should remain (17={count_17}, 93={count_93})"
        );
        if return_mask {
            assert!(
                vals[256 * 256..].iter().all(|&m| m == u32::MAX),
                "all mask values should be valid"
            );
        }
    }

    // --- Case 3: Positive control — fully valid front scene A avoids reading rear scene B ---
    let (st, hdrs, body) = send_req(
        &engine,
        Method::GET,
        "/mosaic/f32_full_1883/tiles/WebMercatorQuad/3/4/3.png?assets=visual&pixel_selection=first&resampling=nearest&rescale=0,255&return_mask=false",
        &[],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let assets = parse_x_assets(&hdrs);
    assert_eq!(
        assets,
        vec![f32_full_a.clone()],
        "fully valid front scene (PNG, return_mask=false) must NOT read rear scene B"
    );
    let (_, _, rgba) = decode_png_rgba(&body).expect("valid PNG");
    assert!(
        rgba.chunks_exact(4)
            .all(|p| p[0] == 17 && p[1] == 17 && p[2] == 17)
    );

    let (st, hdrs, body) = send_req(
        &engine,
        Method::GET,
        "/mosaic/u32_full_1883/tiles/WebMercatorQuad/3/4/3.npy?assets=visual&pixel_selection=first&resampling=nearest&return_mask=false",
        &[],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let assets = parse_x_assets(&hdrs);
    assert_eq!(
        assets,
        vec![u32_full_a.clone()],
        "fully valid front scene (NPY, return_mask=false) must NOT read rear scene B"
    );
    let (hdr, vals) = parse_npy_u32(&body);
    assert!(hdr.contains("<u4"), "expected <u4 dtype, got {hdr}");
    assert_eq!(vals.len(), 256 * 256);
    assert!(vals.iter().all(|&v| v == 17));

    let _ = std::fs::remove_dir_all(&dir);
}
