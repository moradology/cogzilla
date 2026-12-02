#![forbid(unsafe_code)]

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_api::{Config, TileEngine, boot_engine, handle_bytes_request, is_binary_content_type};
use lambda_http::{
    Body, Error, Request, RequestExt, Response, request::RequestContext, run, service_fn,
};

/// Strip a leading `/{stage}` prefix added by API Gateway v1 (REST) or API Gateway v2 named stages
/// (anything other than `$default`), preserving any query string and mapping `/{stage}` -> `/`.
/// Returns `(rewritten_uri, Some("/{stage}"))` when a stage prefix was stripped so downstream
/// URL builders (TileJSON, `/docs`, `/colorMaps`, etc.) preserve the public stage prefix.
fn strip_stage_prefix(
    uri: &lambda_http::http::Uri,
    stage: Option<&str>,
) -> (lambda_http::http::Uri, Option<String>) {
    let Some(s) = stage.filter(|s| !s.is_empty() && *s != "$default") else {
        return (uri.clone(), None);
    };
    let path = uri.path();
    let prefix = format!("/{s}");
    let stripped = if let Some(rest) = path.strip_prefix(&prefix) {
        if rest.is_empty() {
            "/"
        } else if rest.starts_with('/') {
            rest
        } else {
            return (uri.clone(), None);
        }
    } else {
        return (uri.clone(), None);
    };
    let new_pq = match uri.query() {
        Some(q) => format!("{stripped}?{q}"),
        None => stripped.to_string(),
    };
    let mut parts = uri.clone().into_parts();
    if let Ok(pq) = new_pq.parse() {
        parts.path_and_query = Some(pq);
        if let Ok(u) = lambda_http::http::Uri::from_parts(parts) {
            return (u, Some(prefix));
        }
    }
    (uri.clone(), None)
}

/// Core AWS Lambda HTTP handler: translates `lambda_http::Request` into `cogzilla-api`'s
/// shared `handle_bytes_request` and encodes binary image/raster payloads as `Body::Binary`
/// (automatic `isBase64Encoded: true` for Function URLs, API Gateway v1/v2, and ALB).
async fn lambda_handler(engine: Arc<TileEngine>, event: Request) -> Result<Response<Body>, Error> {
    let (stage, public_path) = match event.request_context_ref() {
        Some(RequestContext::ApiGatewayV1(c)) => (c.stage.clone(), c.path.clone()),
        Some(RequestContext::ApiGatewayV2(c)) => (c.stage.clone(), c.http.path.clone()),
        _ => (None, None),
    };
    let (mut parts, body) = event.into_parts();
    let (mut new_uri, stage_prefix) = strip_stage_prefix(&parts.uri, stage.as_deref());
    // API GW v2 stage root without trailing slash (`rawPath == "/{stage}"`): `lambda_http`
    // prepends `/{stage}` to produce `/{stage}/{stage}`, so strip the second copy cleanly.
    if let Some(ref prefix) = stage_prefix
        && public_path.as_deref() == Some(prefix.as_str()) && new_uri.path() == prefix.as_str() {
            let (norm_uri, _) = strip_stage_prefix(&new_uri, stage.as_deref());
            new_uri = norm_uri;
        }
    parts.uri = new_uri;
    // Only inject `x-forwarded-prefix: /{stage}` when the public request path actually begins
    // with `/{stage}` (avoids breaking custom domains mapped to a named stage).
    if let Some(prefix) = stage_prefix {
        let public_has_stage = match public_path.as_deref() {
            Some(p) => {
                p == prefix.as_str()
                    || p.strip_prefix(prefix.as_str())
                        .is_some_and(|rest| rest.starts_with('/'))
            }
            None => true,
        };
        if public_has_stage && !parts.headers.contains_key("x-forwarded-prefix")
            && let Ok(hv) = lambda_http::http::HeaderValue::from_str(&prefix) {
                parts.headers.insert("x-forwarded-prefix", hv);
            }
    }
    let req_bytes = match body {
        Body::Empty => Bytes::new(),
        Body::Text(s) => Bytes::from(s),
        Body::Binary(b) => Bytes::from(b),
    };
    let req = lambda_http::http::Request::from_parts(parts, req_bytes);
    let resp = handle_bytes_request(engine, req).await;

    let (rparts, rbytes) = resp.into_parts();
    let ct = rparts
        .headers
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");

    let out_body = if rbytes.is_empty() {
        Body::Empty
    } else if is_binary_content_type(ct) {
        Body::Binary(Vec::from(rbytes))
    } else {
        match String::from_utf8(Vec::from(rbytes)) {
            Ok(s) => Body::Text(s),
            Err(e) => Body::Binary(e.into_bytes()),
        }
    };

    Ok(Response::from_parts(rparts, out_body))
}

#[tokio::main]
async fn main() -> Result<(), Error> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .without_time()
        .init();

    let engine = boot_engine(None, &[], false)
        .await
        .expect("non-strict Lambda boot cannot fail");
    tracing::info!(
        cache_mb = Config::global().cache_mb,
        "cogzilla-lambda initialized"
    );

    run(service_fn(move |event: Request| {
        let eng = engine.clone();
        async move { lambda_handler(eng, event).await }
    }))
    .await
}

#[cfg(test)]
mod tests {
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
            std::env::var("COGZILLA_ALLOW_MISSING_FIXTURES").ok().as_deref(),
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
        let merc_url = merc_path.canonicalize().unwrap().to_string_lossy().to_string();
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

    #[test]
    fn strip_stage_prefix_handles_apigw_named_stages_and_default() {
        let u1: lambda_http::http::Uri = "/prod/cog/info?url=s3://b/k.tif".parse().unwrap();
        let (r1, p1) = strip_stage_prefix(&u1, Some("prod"));
        assert_eq!(r1.to_string(), "/cog/info?url=s3://b/k.tif");
        assert_eq!(p1.as_deref(), Some("/prod"));
        // $default stage must NOT strip
        let (r2, p2) = strip_stage_prefix(&u1, Some("$default"));
        assert_eq!(r2.to_string(), "/prod/cog/info?url=s3://b/k.tif");
        assert_eq!(p2, None);
        // Exact /{stage} maps to /
        let u2: lambda_http::http::Uri = "/v1".parse().unwrap();
        let (r3, p3) = strip_stage_prefix(&u2, Some("v1"));
        assert_eq!(r3.to_string(), "/");
        assert_eq!(p3.as_deref(), Some("/v1"));
        // Partial prefix match (/v10 vs stage v1) must NOT strip
        let u3: lambda_http::http::Uri = "/v10/healthz".parse().unwrap();
        let (r4, p4) = strip_stage_prefix(&u3, Some("v1"));
        assert_eq!(r4.to_string(), "/v10/healthz");
        assert_eq!(p4, None);
    }

    #[test]
    fn strip_stage_prefix_edge_cases_and_query_preservation() {
        // None and empty stage are no-ops
        let u: lambda_http::http::Uri = "/prod/cog/info?url=a.tif&bidx=1".parse().unwrap();
        assert_eq!(strip_stage_prefix(&u, None), (u.clone(), None));
        assert_eq!(strip_stage_prefix(&u, Some("")), (u.clone(), None));

        // Exact /{stage}?query maps to /?query
        let u_root_q: lambda_http::http::Uri = "/staging?f=json&foo=bar".parse().unwrap();
        let (r_root_q, p_root_q) = strip_stage_prefix(&u_root_q, Some("staging"));
        assert_eq!(r_root_q.to_string(), "/?f=json&foo=bar");
        assert_eq!(p_root_q.as_deref(), Some("/staging"));

        // Trailing slash /{stage}/ maps to /
        let u_slash: lambda_http::http::Uri = "/staging/".parse().unwrap();
        let (r_slash, p_slash) = strip_stage_prefix(&u_slash, Some("staging"));
        assert_eq!(r_slash.to_string(), "/");
        assert_eq!(p_slash.as_deref(), Some("/staging"));

        // Unrelated path with a named stage does not strip
        let u_other: lambda_http::http::Uri = "/healthz".parse().unwrap();
        assert_eq!(strip_stage_prefix(&u_other, Some("prod")), (u_other, None));

        // Scheme and authority are preserved when stripping stage prefix
        let u_full: lambda_http::http::Uri =
            "https://tiles.example.com/prod/colorMaps/viridis?f=png"
                .parse()
                .unwrap();
        let (r_full, p_full) = strip_stage_prefix(&u_full, Some("prod"));
        assert_eq!(
            r_full.to_string(),
            "https://tiles.example.com/colorMaps/viridis?f=png"
        );
        assert_eq!(p_full.as_deref(), Some("/prod"));
    }

    #[test]
    fn binary_vs_text_content_type_classification() {
        for binary_ct in [
            "image/png",
            "image/jpeg",
            "image/tiff",
            "image/webp",
            "image/avif",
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
    async fn apigw_v2_named_stage_strips_prefix_and_injects_forwarded_prefix() {
        let engine = Arc::new(TileEngine::new(8 * 1024 * 1024).with_trust_proxy_headers(true));
        let json = apigw_v2_event_json(
            "GET",
            "/prod/colorMaps",
            "",
            "prod",
            r#"{"host":"api.example.com","x-forwarded-proto":"https"}"#,
            None,
        );
        let req = lambda_http::request::from_str(&json).expect("valid API GW v2 event");
        let resp = lambda_handler(engine, req).await.unwrap();
        assert_eq!(resp.status(), 200);
        assert_eq!(
            resp.headers()
                .get("content-type")
                .and_then(|v| v.to_str().ok()),
            Some("application/json")
        );
        match resp.body() {
            Body::Text(body) => {
                assert!(body.contains("viridis"), "expected viridis in colorMaps: {body}");
            }
            other => panic!("expected Body::Text for /colorMaps, got {other:?}"),
        }

        // Also verify landing page links include injected /prod prefix
        let engine2 = Arc::new(TileEngine::new(8 * 1024 * 1024).with_trust_proxy_headers(true));
        let root_json = apigw_v2_event_json(
            "GET",
            "/prod",
            "f=json",
            "prod",
            r#"{"host":"api.example.com","x-forwarded-proto":"https"}"#,
            None,
        );
        let root_req = lambda_http::request::from_str(&root_json).expect("valid API GW v2 root");
        let root_resp = lambda_handler(engine2, root_req).await.unwrap();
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
        let req = lambda_http::request::from_str(&default_json).expect("valid $default event");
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
        let custom_req =
            lambda_http::request::from_str(&custom_json).expect("valid custom domain event");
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

    #[tokio::test]
    async fn apigw_v2_preserves_existing_x_forwarded_prefix() {
        let engine = Arc::new(TileEngine::new(8 * 1024 * 1024).with_trust_proxy_headers(true));
        let json = apigw_v2_event_json(
            "GET",
            "/prod",
            "f=json",
            "prod",
            r#"{"host":"edge.example.com","x-forwarded-proto":"https","x-forwarded-prefix":"/custom"}"#,
            None,
        );
        let req = lambda_http::request::from_str(&json).expect("valid API GW v2 event");
        let resp = lambda_handler(engine, req).await.unwrap();
        assert_eq!(resp.status(), 200);
        match resp.body() {
            Body::Text(body) => {
                assert!(
                    body.contains("https://edge.example.com/custom/"),
                    "caller x-forwarded-prefix must be preserved, got: {body}"
                );
                assert!(!body.contains("/prod/"));
            }
            other => panic!("expected Body::Text, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn apigw_v2_base64_and_text_post_bodies_forward_to_mosaicjson_validate() {
        let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
        // Valid MosaicJSON: {"mosaicjson":"0.0.3","minzoom":0,"maxzoom":4,"quadkey_zoom":0,"tiles":{"0":["a.tif"]}}
        // Base64 of that exact JSON string:
        let b64_valid = "eyJtb3NhaWNqc29uIjoiMC4wLjMiLCJtaW56b29tIjowLCJtYXh6b29tIjo0LCJxdWFka2V5X3pvb20iOjAsInRpbGVzIjp7IjAiOlsiYS50aWYiXX19";
        let ev_b64 = apigw_v2_event_json(
            "POST",
            "/mosaicjson/validate",
            "",
            "$default",
            r#"{"content-type":"application/json"}"#,
            Some((b64_valid, true)),
        );
        let req_b64 = lambda_http::request::from_str(&ev_b64).expect("valid base64 POST event");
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
        let req_bad = lambda_http::request::from_str(&ev_bad).expect("valid text POST event");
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
        let req = lambda_http::request::from_str(v1_json).expect("valid API GW v1 event");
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
        let req = lambda_http::request::from_str(alb_get).expect("valid ALB GET event");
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
            "body": "eyJtb3NhaWNqc29uIjoiMC4wLjMiLCJtaW56b29tIjowLCJtYXh6b29tIjo0LCJxdWFka2V5X3pvb20iOjAsInRpbGVzIjp7IjAiOlsiYS50aWYiXX19",
            "isBase64Encoded": true
        }"#;
        let post_req = lambda_http::request::from_str(alb_post).expect("valid ALB POST event");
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
        assert_eq!(jpg_resp.headers().get("content-type").unwrap(), "image/jpeg");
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
        assert!(resp_opt.headers().get("access-control-allow-methods").is_some());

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
}
