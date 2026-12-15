use super::*;
use std::path::PathBuf;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../benches/fixtures")
        .join(name)
}

#[tokio::test]
async fn lambda_handler_serves_healthz_and_metrics() {
    let engine = Arc::new(TileEngine::new(16 * 1024 * 1024));
    let req = lambda_http::http::Request::builder()
        .method("GET")
        .uri("/healthz")
        .body(Body::Empty)
        .unwrap();
    let resp = lambda_handler(engine.clone(), req).await.unwrap();
    assert_eq!(resp.status(), 200);
    assert_eq!(resp.body(), &Body::Text("ok".to_string()));

    let mreq = lambda_http::http::Request::builder()
        .method("GET")
        .uri("/metrics")
        .body(Body::Empty)
        .unwrap();
    let mresp = lambda_handler(engine, mreq).await.unwrap();
    assert_eq!(mresp.status(), 200);
    match mresp.body() {
        Body::Text(s) => assert!(s.contains("cogzilla_tiles_served_total")),
        other => panic!("expected Body::Text for /metrics, got {other:?}"),
    }
}

fn require_fixture(name: &str) -> Option<PathBuf> {
    let path = fixture(name);
    if path.exists() {
        return Some(path);
    }
    let is_ci = matches!(
        std::env::var("CI").ok().as_deref(),
        Some("true" | "1" | "TRUE")
    );
    let allow_missing = matches!(
        std::env::var("COGZILLA_ALLOW_MISSING_FIXTURES")
            .ok()
            .as_deref(),
        Some("true" | "1" | "TRUE")
    );
    if is_ci && !allow_missing {
        panic!(
            "CI is set, but required fixture {} is missing (generate with benches/generate_fixtures.py)",
            path.display()
        );
    }
    eprintln!("skipping: fixture {} not generated", path.display());
    None
}

#[tokio::test]
async fn lambda_handler_serves_binary_png_tile_and_304_not_modified() {
    let Some(merc_path) = require_fixture("mercator_4k_zstd_p3.tif") else {
        return;
    };
    let merc_url = merc_path
        .canonicalize()
        .unwrap()
        .to_string_lossy()
        .to_string();
    let engine = Arc::new(TileEngine::new(32 * 1024 * 1024));

    let uri = format!(
        "/cog/tiles/WebMercatorQuad/12/655/1583.png?url={merc_url}&algorithm=hillshade&resampling=cubic"
    );
    let req = lambda_http::http::Request::builder()
        .method("GET")
        .uri(&uri)
        .body(Body::Empty)
        .unwrap();
    let resp = lambda_handler(engine.clone(), req).await.unwrap();
    assert_eq!(resp.status(), 200);
    let etag = resp
        .headers()
        .get("etag")
        .expect("ETag missing")
        .to_str()
        .unwrap()
        .to_string();
    match resp.body() {
        Body::Binary(b) => {
            assert!(b.len() > 100);
            assert_eq!(&b[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        }
        other => panic!("expected Body::Binary for PNG tile, got {other:?}"),
    }

    // Conditional GET with If-None-Match -> 304 Not Modified with Body::Empty
    let req304 = lambda_http::http::Request::builder()
        .method("GET")
        .uri(&uri)
        .header("if-none-match", etag)
        .body(Body::Empty)
        .unwrap();
    let resp304 = lambda_handler(engine, req304).await.unwrap();
    assert_eq!(resp304.status(), 304);
    assert_eq!(resp304.body(), &Body::Empty);
}

fn apigw_v1_event_json(path: &str, query: &str, stage: &str, context_path: &str) -> String {
    format!(
        r#"{{
            "resource": "/{{proxy+}}",
            "path": "{path}",
            "httpMethod": "GET",
            "headers": {{"Host": "api-id.execute-api.us-east-1.amazonaws.com"}},
            "multiValueHeaders": {{"Host": ["api-id.execute-api.us-east-1.amazonaws.com"]}},
            "queryStringParameters": {query},
            "multiValueQueryStringParameters": null,
            "pathParameters": null,
            "stageVariables": null,
            "requestContext": {{
                "accountId": "123456789012",
                "resourceId": "abc123",
                "stage": "{stage}",
                "requestId": "req-1",
                "path": "{context_path}",
                "resourcePath": "/{{proxy+}}",
                "httpMethod": "GET",
                "apiId": "api-id",
                "protocol": "HTTP/1.1",
                "domainName": "api-id.execute-api.us-east-1.amazonaws.com",
                "identity": {{"sourceIp": "127.0.0.1"}}
            }},
            "body": null,
            "isBase64Encoded": false
        }}"#
    )
}

fn routed(req: Request) -> (String, Option<String>) {
    let (parts, _) = apply_stage_routing(req);
    let pq = parts.uri.path_and_query().map(|pq| pq.to_string());
    let prefix = parts
        .extensions
        .get::<TrustedPathPrefix>()
        .map(|prefix| prefix.0.clone());
    (pq.unwrap(), prefix)
}

/// Independent oracle: AWS API Gateway documents v1 `event.path` as stage-relative and
/// `requestContext.path` as the public path (with `/{stage}` only on the execute-api domain);
/// v2 `rawPath` carries `/{stage}` only on the execute-api domain for named stages.
#[test]
fn stage_routing_matches_aws_api_gateway_oracle() {
    let null = "null";
    let q = r#"{"url":"s3://b/k.tif","bidx":"1"}"#;
    let v1_cases = [
        // (event.path, query, stage, requestContext.path, routed path+query, prefix)
        (
            "/colorMaps/viridis",
            null,
            "colorMaps",
            "/colorMaps/colorMaps/viridis",
            "/colorMaps/viridis",
            Some("/colorMaps"),
        ),
        (
            "/colorMaps/viridis",
            null,
            "colorMaps",
            "/colorMaps/viridis",
            "/colorMaps/viridis",
            None,
        ),
        (
            "/colorMaps",
            null,
            "colorMaps",
            "/colorMaps/colorMaps",
            "/colorMaps",
            Some("/colorMaps"),
        ),
        (
            "/cog/info",
            null,
            "prod",
            "/prod/cog/info",
            "/cog/info",
            Some("/prod"),
        ),
        ("/cog/info", null, "prod", "/cog/info", "/cog/info", None),
        ("/", null, "prod", "/prod", "/", Some("/prod")),
        ("/", null, "prod", "/prod/", "/", Some("/prod")),
        (
            "/prod/x",
            null,
            "prod",
            "/prod/prod/x",
            "/prod/x",
            Some("/prod"),
        ),
        (
            "/cog/info",
            q,
            "prod",
            "/prod/cog/info",
            "/cog/info?url=s3%3A%2F%2Fb%2Fk.tif&bidx=1",
            Some("/prod"),
        ),
        (
            "/cog/info",
            null,
            "$default",
            "/cog/info",
            "/cog/info",
            None,
        ),
        ("/cog/info", null, "", "/cog/info", "/cog/info", None),
    ];
    for (path, query, stage, ctx_path, want, want_prefix) in v1_cases {
        let json = apigw_v1_event_json(path, query, stage, ctx_path);
        let req = fixture_request(&json);
        let (got, prefix) = routed(req);
        if query == null {
            assert_eq!(got, want, "v1 {stage} {path} {ctx_path}");
        } else {
            // QueryMap ordering is not guaranteed: compare the path and the parameter set.
            let (gp, gq) = got.split_once('?').unwrap();
            let (wp, wq) = want.split_once('?').unwrap();
            assert_eq!(gp, wp);
            let mut gq: Vec<_> = gq.split('&').collect();
            let mut wq: Vec<_> = wq.split('&').collect();
            gq.sort_unstable();
            wq.sort_unstable();
            assert_eq!(gq, wq, "v1 query preserved");
        }
        assert_eq!(
            prefix.as_deref(),
            want_prefix,
            "v1 prefix {stage} {path} {ctx_path}"
        );
    }

    let v2 = |raw: &str, query: &str, stage: &str, domain: &str| {
        let json = apigw_v2_event_json(
            "GET",
            raw,
            query,
            stage,
            r#"{"host":"h.example.com"}"#,
            None,
        )
        .replace("api-id.execute-api.us-east-1.amazonaws.com", domain);
        routed(fixture_request(&json))
    };
    let exec = "api-id.execute-api.us-east-1.amazonaws.com";
    let custom = "maps.example.com";
    let v2_cases = [
        // (rawPath, rawQueryString, stage, domainName, routed path+query, prefix)
        (
            "/cog/info",
            "url=a.tif&bidx=1",
            "$default",
            exec,
            "/cog/info?url=a.tif&bidx=1",
            None,
        ),
        (
            "/prod/cog/info",
            "url=a.tif&bidx=1",
            "prod",
            exec,
            "/cog/info?url=a.tif&bidx=1",
            Some("/prod"),
        ),
        ("/prod", "", "prod", exec, "/", Some("/prod")),
        ("/prod/", "", "prod", exec, "/", Some("/prod")),
        (
            "/colorMaps/colorMaps/viridis",
            "",
            "colorMaps",
            exec,
            "/colorMaps/viridis",
            Some("/colorMaps"),
        ),
        (
            "/colorMaps/viridis",
            "",
            "colorMaps",
            custom,
            "/colorMaps/viridis",
            None,
        ),
        ("/colorMaps", "", "colorMaps", custom, "/colorMaps", None),
        (
            "/colorMaps/viridis",
            "",
            "colorMaps",
            "maps.execute-api.example.com",
            "/colorMaps/viridis",
            None,
        ),
        (
            "/colorMaps/viridis",
            "f=json",
            "$default",
            "abc123.lambda-url.us-east-1.on.aws",
            "/colorMaps/viridis?f=json",
            None,
        ),
        ("/", "f=json", "prod", custom, "/?f=json", None),
    ];
    for (raw, query, stage, domain, want, want_prefix) in v2_cases {
        let (got, prefix) = v2(raw, query, stage, domain);
        assert_eq!(got, want, "v2 {stage} {raw} {domain}");
        assert_eq!(
            prefix.as_deref(),
            want_prefix,
            "v2 prefix {stage} {raw} {domain}"
        );
    }

    // v1 missing `requestContext.path`: fall back to execute-api domain detection.
    let v1_no_ctx_path_exec = apigw_v1_event_json("/colorMaps", null, "prod", "/prod/colorMaps")
        .replace(r#""path": "/prod/colorMaps","#, "");
    let req = fixture_request(&v1_no_ctx_path_exec);
    assert_eq!(
        routed(req),
        ("/colorMaps".to_string(), Some("/prod".to_string()))
    );
    let v1_no_ctx_path_custom =
        v1_no_ctx_path_exec.replace("api-id.execute-api.us-east-1.amazonaws.com", custom);
    let req = fixture_request(&v1_no_ctx_path_custom);
    assert_eq!(routed(req), ("/colorMaps".to_string(), None));

    // ALB: no stage concept, path and query forwarded unchanged.
    let alb = r#"{
        "requestContext": {"elb": {"targetGroupArn": "arn:aws:elasticloadbalancing:us-east-1:123456789012:targetgroup/tg/abc"}},
        "httpMethod": "GET",
        "path": "/prod/colorMaps/viridis",
        "queryStringParameters": {"f": "json"},
        "headers": {"host": "alb.example.com"},
        "body": "",
        "isBase64Encoded": false
    }"#;
    let req = fixture_request(alb);
    assert_eq!(
        routed(req),
        ("/prod/colorMaps/viridis?f=json".to_string(), None)
    );

    // Bare request without RequestContext: pass-through.
    let bare = lambda_http::http::Request::builder()
        .uri("/colorMaps/viridis?f=json")
        .body(Body::Empty)
        .unwrap();
    assert_eq!(
        routed(bare),
        ("/colorMaps/viridis?f=json".to_string(), None)
    );
}

#[test]
fn binary_vs_text_content_type_classification() {
    for binary_ct in [
        "image/png",
        "image/jpeg",
        "image/tiff",
        "image/webp",
        "image/avif",
        "image/jxl",
        "image/png; charset=binary",
        "application/octet-stream",
        "application/x-binary",
        "application/x-npy",
        "application/vnd.mapbox-vector-tile",
        "application/x-protobuf",
        " application/octet-stream ; foo=bar ",
    ] {
        assert!(
            is_binary_content_type(binary_ct),
            "expected binary content-type: {binary_ct}"
        );
    }

    for text_ct in [
        "application/json",
        "application/json; charset=utf-8",
        "text/html",
        "text/html; charset=utf-8",
        "text/plain",
        "application/xml",
        "application/geo+json",
        "application/vnd.oai.openapi+json",
        "",
    ] {
        assert!(
            !is_binary_content_type(text_ct),
            "expected text content-type: {text_ct}"
        );
    }
}

fn apigw_v2_event_json(
    method: &str,
    raw_path: &str,
    raw_query: &str,
    stage: &str,
    headers_json: &str,
    body_json: Option<(&str, bool)>,
) -> String {
    let body_fields = match body_json {
        Some((body, is_b64)) => format!(r#","body":"{body}","isBase64Encoded":{is_b64}"#),
        None => r#","isBase64Encoded":false"#.to_string(),
    };
    format!(
        r#"{{
                "version": "2.0",
                "routeKey": "$default",
                "rawPath": "{raw_path}",
                "rawQueryString": "{raw_query}",
                "headers": {headers_json},
                "requestContext": {{
                    "accountId": "123456789012",
                    "apiId": "api-id",
                    "domainName": "api-id.execute-api.us-east-1.amazonaws.com",
                    "domainPrefix": "api-id",
                    "http": {{
                        "method": "{method}",
                        "path": "{raw_path}",
                        "protocol": "HTTP/1.1",
                        "sourceIp": "127.0.0.1",
                        "userAgent": "cogzilla-test"
                    }},
                    "requestId": "req-1",
                    "routeKey": "$default",
                    "stage": "{stage}",
                    "time": "01/Jan/2026:00:00:00 +0000",
                    "timeEpoch": 1767225600000
                }}
                {body_fields}
            }}"#
    )
}

#[tokio::test]
async fn apigw_v2_named_stage_routes_and_restores_landing_links_by_default() {
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    let json = apigw_v2_event_json(
        "GET",
        "/prod/colorMaps",
        "",
        "prod",
        r#"{"host":"api.example.com","x-forwarded-proto":"https"}"#,
        None,
    );
    let req = fixture_request(&json);
    let resp = lambda_handler(engine.clone(), req).await.unwrap();
    assert_eq!(resp.status(), 200);
    assert_eq!(
        resp.headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok()),
        Some("application/json")
    );
    match resp.body() {
        Body::Text(body) => {
            assert!(
                body.contains("viridis"),
                "expected viridis in colorMaps: {body}"
            );
        }
        other => panic!("expected Body::Text for /colorMaps, got {other:?}"),
    }

    // Landing links use the public stage even without proxy trust.
    let root_json = apigw_v2_event_json(
        "GET",
        "/prod",
        "f=json",
        "prod",
        r#"{"host":"api.example.com","x-forwarded-proto":"https"}"#,
        None,
    );
    let root_req = fixture_request(&root_json);
    let root_resp = lambda_handler(engine, root_req).await.unwrap();
    assert_eq!(root_resp.status(), 200);
    match root_resp.body() {
        Body::Text(body) => {
            assert!(
                body.contains("https://api.example.com/prod/"),
                "expected /prod stage prefix in landing links, got: {body}"
            );
        }
        other => panic!("expected Body::Text for landing JSON, got {other:?}"),
    }
}

#[tokio::test]
async fn apigw_v2_default_stage_and_custom_domain_do_not_inject_stage_prefix() {
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024).with_trust_proxy_headers(true));

    // $default stage -> no prefix injection
    let default_json = apigw_v2_event_json(
        "GET",
        "/",
        "f=json",
        "$default",
        r#"{"host":"default.example.com","x-forwarded-proto":"https"}"#,
        None,
    );
    let req = fixture_request(&default_json);
    let resp = lambda_handler(engine.clone(), req).await.unwrap();
    assert_eq!(resp.status(), 200);
    match resp.body() {
        Body::Text(body) => {
            assert!(body.contains("https://default.example.com/"));
            assert!(!body.contains("$default"));
        }
        other => panic!("expected Body::Text, got {other:?}"),
    }

    // Custom domain mapped to named stage: rawPath is "/" (no /prod), stage is "prod".
    // Handler strips any /prod that lambda_http prepended, but must NOT inject x-forwarded-prefix: /prod.
    let custom_json = apigw_v2_event_json(
        "GET",
        "/",
        "f=json",
        "prod",
        r#"{"host":"maps.example.com","x-forwarded-proto":"https"}"#,
        None,
    );
    let custom_req = fixture_request(&custom_json);
    let custom_resp = lambda_handler(engine, custom_req).await.unwrap();
    assert_eq!(custom_resp.status(), 200);
    match custom_resp.body() {
        Body::Text(body) => {
            assert!(body.contains("https://maps.example.com/"));
            assert!(
                !body.contains("/prod/"),
                "custom domain must not inject stage prefix, got: {body}"
            );
        }
        other => panic!("expected Body::Text, got {other:?}"),
    }
}

async fn event_text(engine: &Arc<TileEngine>, json: &str) -> String {
    let event = LambdaEvent::new(serde_json::from_str(json).unwrap(), Default::default());
    let resp = handle_event(engine.clone(), event).await.unwrap();
    assert_eq!(resp.status(), 200, "{:?}", resp.body());
    let Body::Text(body) = resp.into_body() else {
        panic!("expected a text response");
    };
    body
}

#[tokio::test]
async fn public_stage_wins_in_tilejson_and_docs_with_or_without_proxy_trust() {
    let (defaults, _) = Config::from_lookup(&|_| None);
    let engine = boot_engine(Some(defaults.engine_boot_config()), &[], false)
        .await
        .unwrap();
    assert!(!engine.trust_proxy_headers());
    let trusted = Arc::new(TileEngine::new(8 * 1024 * 1024).with_trust_proxy_headers(true));
    // Checked-in georeferenced TIFF keeps this regression independent of generated fixtures.
    let cog = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fuzz/seeds/http_file/deflate_uint8_p1_1.tif")
        .canonicalize()
        .unwrap();
    let query = url::form_urlencoded::Serializer::new(String::new())
        .append_pair("url", &cog.to_string_lossy())
        .finish();
    let forwarded = r#"{"host":"api.example.com","x-forwarded-prefix":"/fake","x-forwarded-host":"edge.example.com","x-forwarded-proto":"http"}"#;
    for (engine, headers, origin) in [
        (
            &engine,
            r#"{"host":"api.example.com"}"#,
            "https://api.example.com",
        ),
        (&engine, forwarded, "https://api.example.com"),
        (&trusted, forwarded, "http://edge.example.com"),
    ] {
        let event = apigw_v2_event_json(
            "GET",
            "/prod/cog/WebMercatorQuad/tilejson.json",
            &query,
            "prod",
            headers,
            None,
        );
        let body = event_text(engine, &event).await;
        let tilejson: serde_json::Value = serde_json::from_str(&body).unwrap();
        let tile = tilejson["tiles"][0].as_str().unwrap();
        assert!(
            tile.starts_with(&format!("{origin}/prod/cog/tiles/WebMercatorQuad/")),
            "{tile}"
        );

        let event = apigw_v2_event_json("GET", "/prod/docs", "", "prod", headers, None);
        let docs = event_text(engine, &event).await;
        assert!(docs.contains(r#"url:"/prod/openapi.json""#), "{docs}");
    }
    let v1 = apigw_v1_event_json("/docs", "{}", "prod", "/prod/docs");
    assert!(
        event_text(&engine, &v1)
            .await
            .contains(r#"url:"/prod/openapi.json""#)
    );
}

#[tokio::test]
async fn proxy_prefix_requires_trust_and_a_public_url_can_include_both_paths() {
    let headers = r#"{"host":"api.example.com","x-forwarded-prefix":"/tiles"}"#;
    let event = apigw_v2_event_json("GET", "/docs", "", "$default", headers, None);
    for (trust, prefix) in [(false, ""), (true, "/tiles")] {
        let engine = Arc::new(TileEngine::new(1024).with_trust_proxy_headers(trust));
        let docs = event_text(&engine, &event).await;
        assert!(
            docs.contains(&format!(r#"url:"{prefix}/openapi.json""#)),
            "{docs}"
        );
    }

    let engine = Arc::new(
        TileEngine::new(1024).with_public_url(Some("https://maps.example.com/tiles/prod".into())),
    );
    let event = apigw_v2_event_json("GET", "/prod/docs", "", "prod", headers, None);
    let docs = event_text(&engine, &event).await;
    assert!(docs.contains(r#"url:"/tiles/prod/openapi.json""#), "{docs}");
}

#[tokio::test]
async fn apigw_v2_base64_and_text_post_bodies_forward_to_mosaicjson_validate() {
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    // Valid MosaicJSON: {"mosaicjson":"0.0.3","minzoom":0,"maxzoom":4,"quadkey_zoom":0,"tiles":{"":["a.tif"]}}
    // Base64 of that exact JSON string:
    let b64_valid = "eyJtb3NhaWNqc29uIjoiMC4wLjMiLCJtaW56b29tIjowLCJtYXh6b29tIjo0LCJxdWFka2V5X3pvb20iOjAsInRpbGVzIjp7IiI6WyJhLnRpZiJdfX0=";
    let ev_b64 = apigw_v2_event_json(
        "POST",
        "/mosaicjson/validate",
        "",
        "$default",
        r#"{"content-type":"application/json"}"#,
        Some((b64_valid, true)),
    );
    let req_b64 = fixture_request(&ev_b64);
    assert!(matches!(req_b64.body(), Body::Binary(_)));
    let resp_b64 = lambda_handler(engine.clone(), req_b64).await.unwrap();
    assert_eq!(resp_b64.status(), 200);
    match resp_b64.body() {
        Body::Text(s) => assert!(s.contains(r#""mosaicjson":"0.0.3""#)),
        other => panic!("expected Body::Text for validate response, got {other:?}"),
    }

    // Plain text POST body with invalid JSON -> 400 Bad Request
    let ev_bad = apigw_v2_event_json(
        "POST",
        "/mosaicjson/validate",
        "",
        "$default",
        r#"{"content-type":"application/json"}"#,
        Some(("not-json", false)),
    );
    let req_bad = fixture_request(&ev_bad);
    assert!(matches!(req_bad.body(), Body::Text(_)));
    let resp_bad = lambda_handler(engine, req_bad).await.unwrap();
    assert_eq!(resp_bad.status(), 400);
    assert!(matches!(resp_bad.body(), Body::Text(_)));
}

#[tokio::test]
async fn apigw_v1_rest_event_strips_stage_forwards_query_and_returns_binary_png() {
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024).with_trust_proxy_headers(true));
    let v1_json = r#"{
            "resource": "/{proxy+}",
            "path": "/colorMaps/viridis",
            "httpMethod": "GET",
            "headers": {
                "Host": "rest.example.com",
                "X-Forwarded-Proto": "https"
            },
            "multiValueHeaders": {
                "Host": ["rest.example.com"],
                "X-Forwarded-Proto": ["https"]
            },
            "queryStringParameters": {
                "f": "png"
            },
            "multiValueQueryStringParameters": {
                "f": ["png"]
            },
            "pathParameters": {
                "proxy": "colorMaps/viridis"
            },
            "stageVariables": null,
            "requestContext": {
                "resourceId": "res-1",
                "resourcePath": "/{proxy+}",
                "httpMethod": "GET",
                "path": "/v1/colorMaps/viridis",
                "accountId": "123456789012",
                "protocol": "HTTP/1.1",
                "stage": "v1",
                "requestId": "req-v1",
                "identity": {
                    "sourceIp": "127.0.0.1"
                },
                "apiId": "rest-api-1"
            },
            "body": null,
            "isBase64Encoded": false
        }"#;
    let req = fixture_request(v1_json);
    let resp = lambda_handler(engine, req).await.unwrap();
    assert_eq!(resp.status(), 200);
    assert_eq!(
        resp.headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok()),
        Some("image/png")
    );
    match resp.body() {
        Body::Binary(bytes) => {
            assert!(bytes.len() > 8);
            assert_eq!(&bytes[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        }
        other => panic!("expected Body::Binary for PNG colormap, got {other:?}"),
    }
}

#[tokio::test]
async fn alb_event_forwards_query_headers_and_base64_body() {
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024).with_trust_proxy_headers(true));
    let alb_get = r#"{
            "requestContext": {
                "elb": {
                    "targetGroupArn": "arn:aws:elasticloadbalancing:us-east-1:123456789012:targetgroup/tg/abc"
                }
            },
            "httpMethod": "GET",
            "path": "/",
            "queryStringParameters": {
                "f": "json"
            },
            "headers": {
                "host": "alb.internal",
                "x-forwarded-host": "public.example.com",
                "x-forwarded-proto": "https",
                "x-forwarded-prefix": "/tiles",
                "accept": "application/json"
            },
            "body": "",
            "isBase64Encoded": false
        }"#;
    let req = fixture_request(alb_get);
    let resp = lambda_handler(engine.clone(), req).await.unwrap();
    assert_eq!(resp.status(), 200);
    match resp.body() {
        Body::Text(body) => {
            assert!(
                body.contains("https://public.example.com/tiles/"),
                "ALB x-forwarded-* headers should be forwarded, got: {body}"
            );
        }
        other => panic!("expected Body::Text for ALB landing JSON, got {other:?}"),
    }

    // ALB base64-encoded POST body
    let alb_post = r#"{
            "requestContext": {
                "elb": {
                    "targetGroupArn": "arn:aws:elasticloadbalancing:us-east-1:123456789012:targetgroup/tg/abc"
                }
            },
            "httpMethod": "POST",
            "path": "/mosaicjson/validate",
            "queryStringParameters": {},
            "headers": {
                "content-type": "application/json"
            },
            "body": "eyJtb3NhaWNqc29uIjoiMC4wLjMiLCJtaW56b29tIjowLCJtYXh6b29tIjo0LCJxdWFka2V5X3pvb20iOjAsInRpbGVzIjp7IiI6WyJhLnRpZiJdfX0=",
            "isBase64Encoded": true
        }"#;
    let post_req = fixture_request(alb_post);
    let post_resp = lambda_handler(engine, post_req).await.unwrap();
    assert_eq!(post_resp.status(), 200);
    assert!(matches!(post_resp.body(), Body::Text(s) if s.contains("0.0.3")));
}

#[tokio::test]
async fn response_encoding_binary_text_empty_and_gzip_non_utf8_fallback() {
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));

    // image/png -> Body::Binary with PNG signature
    let png_req = lambda_http::http::Request::builder()
        .method("GET")
        .uri("/colorMaps/viridis?f=png")
        .body(Body::Empty)
        .unwrap();
    let png_resp = lambda_handler(engine.clone(), png_req).await.unwrap();
    assert_eq!(png_resp.status(), 200);
    assert_eq!(png_resp.headers().get("content-type").unwrap(), "image/png");
    assert!(matches!(
        png_resp.body(),
        Body::Binary(b) if b.starts_with(&[137, 80, 78, 71, 13, 10, 26, 10])
    ));

    // image/jpeg -> Body::Binary with JPEG SOI marker
    let jpg_req = lambda_http::http::Request::builder()
        .method("GET")
        .uri("/colorMaps/viridis?f=jpeg")
        .body(Body::Empty)
        .unwrap();
    let jpg_resp = lambda_handler(engine.clone(), jpg_req).await.unwrap();
    assert_eq!(jpg_resp.status(), 200);
    assert_eq!(
        jpg_resp.headers().get("content-type").unwrap(),
        "image/jpeg"
    );
    assert!(matches!(
        jpg_resp.body(),
        Body::Binary(b) if b.starts_with(&[0xFF, 0xD8, 0xFF])
    ));

    // application/x-binary (npy) -> Body::Binary with NumPy magic
    let npy_req = lambda_http::http::Request::builder()
        .method("GET")
        .uri("/colorMaps/viridis?f=npy")
        .body(Body::Empty)
        .unwrap();
    let npy_resp = lambda_handler(engine.clone(), npy_req).await.unwrap();
    assert_eq!(npy_resp.status(), 200);
    assert_eq!(
        npy_resp.headers().get("content-type").unwrap(),
        "application/x-binary"
    );
    assert!(matches!(
        npy_resp.body(),
        Body::Binary(b) if b.starts_with(b"\x93NUMPY")
    ));

    // application/json -> Body::Text
    let json_req = lambda_http::http::Request::builder()
        .method("GET")
        .uri("/colorMaps/viridis")
        .body(Body::Empty)
        .unwrap();
    let json_resp = lambda_handler(engine.clone(), json_req).await.unwrap();
    assert_eq!(json_resp.status(), 200);
    assert_eq!(
        json_resp.headers().get("content-type").unwrap(),
        "application/json"
    );
    assert!(matches!(json_resp.body(), Body::Text(s) if s.starts_with('{')));

    // text/html -> Body::Text
    let html_req = lambda_http::http::Request::builder()
        .method("GET")
        .uri("/")
        .header("accept", "text/html")
        .body(Body::Empty)
        .unwrap();
    let html_resp = lambda_handler(engine.clone(), html_req).await.unwrap();
    assert_eq!(html_resp.status(), 200);
    assert!(
        html_resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|ct| ct.starts_with("text/html"))
    );
    assert!(matches!(html_resp.body(), Body::Text(s) if s.contains("<html")));

    // Gzip-compressed JSON has a text content-type but non-UTF-8 bytes -> Body::Binary fallback
    let gzip_req = lambda_http::http::Request::builder()
        .method("GET")
        .uri("/openapi.json")
        .header("accept-encoding", "gzip")
        .body(Body::Empty)
        .unwrap();
    let gzip_resp = lambda_handler(engine, gzip_req).await.unwrap();
    assert_eq!(gzip_resp.status(), 200);
    assert_eq!(gzip_resp.headers().get("content-encoding").unwrap(), "gzip");
    assert!(matches!(
        gzip_resp.body(),
        Body::Binary(b) if b.starts_with(&[0x1F, 0x8B])
    ));
}

#[tokio::test]
async fn error_status_handling_400_404_405_and_options_head() {
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));

    // 400 Bad Request: /cog/info missing required url query param
    let req_400_info = lambda_http::http::Request::builder()
        .method("GET")
        .uri("/cog/info")
        .body(Body::Empty)
        .unwrap();
    let resp_400_info = lambda_handler(engine.clone(), req_400_info).await.unwrap();
    assert_eq!(resp_400_info.status(), 400);
    assert_eq!(
        resp_400_info.headers().get("content-type").unwrap(),
        "application/json"
    );
    assert!(matches!(resp_400_info.body(), Body::Text(s) if s.contains("url")));

    // 400 Bad Request: /cog/preview.png missing required url query param
    let req_400_preview = lambda_http::http::Request::builder()
        .method("GET")
        .uri("/cog/preview.png")
        .body(Body::Empty)
        .unwrap();
    let resp_400_preview = lambda_handler(engine.clone(), req_400_preview)
        .await
        .unwrap();
    assert_eq!(resp_400_preview.status(), 400);
    assert!(matches!(resp_400_preview.body(), Body::Text(_)));

    // 404 Not Found: unknown route
    let req_404 = lambda_http::http::Request::builder()
        .method("GET")
        .uri("/definitely/not/a/route")
        .body(Body::Empty)
        .unwrap();
    let resp_404 = lambda_handler(engine.clone(), req_404).await.unwrap();
    assert_eq!(resp_404.status(), 404);
    assert!(matches!(resp_404.body(), Body::Text(_)));

    // 405 Method Not Allowed: DELETE /healthz
    let req_405 = lambda_http::http::Request::builder()
        .method("DELETE")
        .uri("/healthz")
        .body(Body::Empty)
        .unwrap();
    let resp_405 = lambda_handler(engine.clone(), req_405).await.unwrap();
    assert_eq!(resp_405.status(), 405);
    assert!(resp_405.headers().get("allow").is_some());

    // OPTIONS CORS preflight -> 204 No Content with Body::Empty
    let req_opt = lambda_http::http::Request::builder()
        .method("OPTIONS")
        .uri("/cog/info")
        .body(Body::Empty)
        .unwrap();
    let resp_opt = lambda_handler(engine.clone(), req_opt).await.unwrap();
    assert_eq!(resp_opt.status(), 204);
    assert_eq!(resp_opt.body(), &Body::Empty);
    assert!(
        resp_opt
            .headers()
            .get("access-control-allow-methods")
            .is_some()
    );

    // HEAD /healthz -> 200 OK with Body::Empty
    let req_head = lambda_http::http::Request::builder()
        .method("HEAD")
        .uri("/healthz")
        .body(Body::Empty)
        .unwrap();
    let resp_head = lambda_handler(engine, req_head).await.unwrap();
    assert_eq!(resp_head.status(), 200);
    assert_eq!(resp_head.body(), &Body::Empty);
}

#[tokio::test]
async fn header_forwarding_accept_if_none_match_cache_control_and_proxy_trust() {
    // 1. Accept header negotiation on /colorMaps/viridis (image/png vs application/json)
    let untrusted = Arc::new(TileEngine::new(8 * 1024 * 1024));
    let png_via_accept = lambda_http::http::Request::builder()
        .method("GET")
        .uri("/colorMaps/viridis")
        .header("accept", "image/png")
        .body(Body::Empty)
        .unwrap();
    let png_resp = lambda_handler(untrusted.clone(), png_via_accept)
        .await
        .unwrap();
    assert_eq!(png_resp.status(), 200);
    assert_eq!(png_resp.headers().get("content-type").unwrap(), "image/png");
    assert!(
        png_resp.headers().get("cache-control").is_some(),
        "cacheable colormap response should include cache-control"
    );
    let etag = png_resp
        .headers()
        .get("etag")
        .expect("colormap PNG should include ETag")
        .to_str()
        .unwrap()
        .to_string();
    assert!(matches!(png_resp.body(), Body::Binary(_)));

    // 2. If-None-Match matching -> 304 Not Modified with Body::Empty
    let req_304 = lambda_http::http::Request::builder()
        .method("GET")
        .uri("/colorMaps/viridis")
        .header("accept", "image/png")
        .header("if-none-match", &etag)
        .body(Body::Empty)
        .unwrap();
    let resp_304 = lambda_handler(untrusted.clone(), req_304).await.unwrap();
    assert_eq!(resp_304.status(), 304);
    assert_eq!(resp_304.body(), &Body::Empty);

    // 3. If-None-Match mismatch -> 200 OK with Body::Binary
    let req_miss = lambda_http::http::Request::builder()
        .method("GET")
        .uri("/colorMaps/viridis")
        .header("accept", "image/png")
        .header("if-none-match", r#"W/"different-etag""#)
        .body(Body::Empty)
        .unwrap();
    let resp_miss = lambda_handler(untrusted.clone(), req_miss).await.unwrap();
    assert_eq!(resp_miss.status(), 200);
    assert!(matches!(resp_miss.body(), Body::Binary(_)));

    // 4. Cache-Control: no-store on /readyz
    let req_readyz = lambda_http::http::Request::builder()
        .method("GET")
        .uri("/readyz")
        .body(Body::Empty)
        .unwrap();
    let resp_readyz = lambda_handler(untrusted.clone(), req_readyz).await.unwrap();
    assert_eq!(resp_readyz.status(), 200);
    assert_eq!(
        resp_readyz
            .headers()
            .get("cache-control")
            .and_then(|v| v.to_str().ok()),
        Some("no-store")
    );

    // 5. Untrusted engine ignores x-forwarded-* headers
    let forged_req = lambda_http::http::Request::builder()
        .method("GET")
        .uri("/?f=json")
        .header("host", "origin.local")
        .header("x-forwarded-host", "evil.example.com")
        .header("x-forwarded-proto", "https")
        .header("x-forwarded-prefix", "/forged")
        .body(Body::Empty)
        .unwrap();
    let forged_resp = lambda_handler(untrusted, forged_req).await.unwrap();
    assert_eq!(forged_resp.status(), 200);
    match forged_resp.body() {
        Body::Text(body) => {
            assert!(body.contains("http://origin.local/"));
            assert!(!body.contains("evil.example.com"));
            assert!(!body.contains("/forged"));
        }
        other => panic!("expected Body::Text, got {other:?}"),
    }
}

// Run the differential check for every fixture used by the handler and routing tests.
fn fixture_request(json: &str) -> Request {
    let event = serde_json::from_str(json).unwrap();
    assert!(event_is_convertible(&event));
    std::panic::catch_unwind(|| Request::from(event)).expect("pre-checked conversion panicked")
}

#[test]
fn conversion_precheck_matches_adapter_edges() {
    let large = "a".repeat(65_535);
    for (path, query, headers, body, valid) in [
        ("/", "", r#"{"host":"bad host"}"#, None, false),
        ("/", "", r#"{"host":"[::1]:443"}"#, None, true),
        (
            "/",
            "",
            r#"{"x-forwarded-proto":"https,http"}"#,
            None,
            false,
        ),
        ("relative", "", "{}", None, false),
        ("/a b/é", "q=%20", "{}", Some(("YQ==", true)), true),
        ("/", "q=bad query", "{}", None, false),
        ("/", large.as_str(), "{}", None, false),
        ("/", "", "{}", Some(("!", true)), false),
        ("/", "", "{}", Some(("!", false)), true),
    ] {
        let json = apigw_v2_event_json("POST", path, query, "prod", headers, body);
        if valid {
            fixture_request(&json);
        } else {
            assert!(!event_is_convertible(&serde_json::from_str(&json).unwrap()));
        }
    }
    let v1 = apigw_v1_event_json("/", "{}", "prod", "/prod/");
    let alb = r#"{"requestContext":{"elb":{}},"httpMethod":"GET","path":"/"}"#;
    for json in [&v1[..], alb] {
        let mut event: serde_json::Value = serde_json::from_str(json).unwrap();
        for (values, valid) in [
            (vec!["%20", "a+b"], true),
            (vec![], false),
            (vec![&large[..22_000]], false),
        ] {
            event["multiValueQueryStringParameters"] = serde_json::json!({"x": values});
            let input = event.to_string();
            if valid {
                fixture_request(&input);
            } else {
                assert!(!event_is_convertible(
                    &serde_json::from_str(&input).unwrap()
                ));
            }
        }
    }
}

#[tokio::test]
async fn alb_multi_value_scheme_and_query() {
    for trusted in [false, true] {
        let engine = Arc::new(TileEngine::new(8 * 1024 * 1024).with_trust_proxy_headers(trusted));
        for (proto, scheme) in [
            ("https", "https"),
            ("http", "http"),
            ("https,http", "https"),
        ] {
            let json = serde_json::json!({
                "requestContext": {"elb": {"targetGroupArn": "arn:aws:elasticloadbalancing:us-east-1:123456789012:targetgroup/tg/abc"}},
                "httpMethod": "GET", "path": "/",
                "multiValueHeaders": {"host": ["alb.example.com"], "x-forwarded-proto": [proto], "accept": ["application/json"]},
                "multiValueQueryStringParameters": {"tag": ["one", "two"]}
            }).to_string();
            let (parts, _) = apply_stage_routing(fixture_request(&json));
            assert_eq!(parts.uri.query(), Some("tag=one&tag=two"));
            let response = lambda_handler(engine.clone(), fixture_request(&json))
                .await
                .unwrap();
            let Body::Text(body) = response.body() else {
                panic!("expected landing JSON")
            };
            assert!(
                body.contains(&format!("{scheme}://alb.example.com/")),
                "{body}"
            );
        }
    }
}

async fn serialized_len(response: &Response<Body>, origin: &RequestOrigin) -> usize {
    let envelope = transform(origin.clone(), response.clone()).await.unwrap();
    serde_json::to_vec(&envelope).unwrap().len()
}

async fn guarded(response: Response<Body>, origin: RequestOrigin) -> serde_json::Value {
    serde_json::to_value(guard_response(response, origin).await.unwrap()).unwrap()
}

#[tokio::test]
async fn alb_accepts_newline_heavy_text() {
    let response = Response::builder()
        .header("content-type", "text/plain")
        .body(Body::Text("\n".repeat(200_000)))
        .unwrap();
    assert!(serialized_len(&response, &RequestOrigin::Alb).await < 1_048_576);
    let result = guarded(response, RequestOrigin::Alb).await;
    assert_eq!(result["statusCode"], 200);
    assert_eq!(result["body"], "\n".repeat(200_000));
}

#[tokio::test]
async fn envelope_limits_include_headers_and_encoded_body() {
    for (origin, limit) in [
        (RequestOrigin::Alb, 1_048_576),
        (RequestOrigin::ApiGatewayV1, 6_291_456),
        (RequestOrigin::ApiGatewayV2, 6_291_456),
    ] {
        let text = |n| {
            Response::builder()
                .header("content-type", "text/plain")
                .header("x-escaped", "\"\\".repeat(1024))
                .header("x-escaped", "second\\\"")
                .body(Body::Text(format!(
                    "{}\"\\\x01\n\t\r\x08\x0c",
                    "x".repeat(n)
                )))
                .unwrap()
        };
        let binary = |n| {
            Response::builder()
                .header("content-type", "image/png")
                .body(Body::Binary(vec![0; n]))
                .unwrap()
        };
        let text_room = limit - serialized_len(&text(0), &origin).await;
        // Three binary bytes occupy one base64 quartet.
        let binary_room = 3 + (limit - serialized_len(&binary(3), &origin).await) / 4 * 3;
        for extra in [0, 1] {
            let expected = if extra == 0 { 200 } else { 413 };
            let response = text(text_room + extra);
            assert_eq!(serialized_len(&response, &origin).await, limit + extra);
            assert_eq!(
                guarded(response, origin.clone()).await["statusCode"],
                expected
            );
            let response = binary(binary_room + extra);
            assert_eq!(
                serialized_len(&response, &origin).await <= limit,
                extra == 0
            );
            assert_eq!(
                guarded(response, origin.clone()).await["statusCode"],
                expected
            );
        }
    }
}

#[tokio::test]
async fn gzip_json_counts_as_base64_and_413_retains_cors_only() {
    let response = Response::builder()
        .header("content-type", "application/json")
        .header("content-encoding", "gzip")
        .header("etag", "old")
        .header("access-control-allow-origin", "*")
        .header("vary", "Origin")
        .body(Body::Binary(vec![b'a'; 800_000]))
        .unwrap();
    let error = guarded(response, RequestOrigin::Alb).await;
    assert_eq!(error["statusCode"], 413);
    let headers = &error["headers"];
    assert_eq!(headers.as_object().unwrap().len(), 4);
    assert_eq!(headers["content-type"], "application/json");
    assert_eq!(headers["cache-control"], "no-store");
    assert_eq!(headers["access-control-allow-origin"], "*");
    assert_eq!(headers["vary"], "Origin");
    assert!(serde_json::from_str::<serde_json::Value>(error["body"].as_str().unwrap()).unwrap()["detail"].is_string());
}

#[tokio::test]
async fn malformed_event_returns_json_bad_request() {
    let input = apigw_v2_event_json("GET", "/", "bad query", "$default", "{}", None);
    let ev = LambdaEvent::new(serde_json::from_str(&input).unwrap(), Default::default());
    let response = handle_event(Arc::new(TileEngine::new(1024)), ev)
        .await
        .unwrap();
    assert_eq!(response.status(), 400);
    assert_eq!(response.headers()["content-type"], "application/json");
    assert!(
        serde_json::from_slice::<serde_json::Value>(response.body().as_ref()).unwrap()["detail"]
            .is_string()
    );
}

#[tokio::test]
async fn head_and_304_count_only_the_transmitted_body() {
    for status in [200, 304] {
        let response = Response::builder()
            .status(status)
            .header("content-length", "9999999")
            .header("etag", "original")
            .body(Body::Empty)
            .unwrap();
        let result = guarded(response, RequestOrigin::Alb).await;
        assert_eq!(result["statusCode"], status);
        assert_eq!(result["headers"]["etag"], "original");
        assert_eq!(result["body"], "");
    }
}
