use super::*;
use crate::http::test_support::send;
use hyper::header::{CONTENT_ENCODING, CONTENT_LENGTH, VARY};

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn blocking_compression_and_head_content_length_consistency() {
    let engine = Arc::new(TileEngine::new(1024 * 1024));

    // Uncompressed baseline: /openapi.json is well over BLOCKING_COMPRESS_THRESHOLD (16 KiB).
    let get_raw = send(&engine, Method::GET, "/openapi.json", &[], "").await;
    assert_eq!(get_raw.status(), StatusCode::OK);
    assert!(
        get_raw.body().len() >= BLOCKING_COMPRESS_THRESHOLD,
        "expected /openapi.json ({} bytes) >= {BLOCKING_COMPRESS_THRESHOLD} to exercise spawn_blocking",
        get_raw.body().len()
    );
    assert!(get_raw.headers().get(CONTENT_ENCODING).is_none());

    let head_raw = send(&engine, Method::HEAD, "/openapi.json", &[], "").await;
    assert_eq!(head_raw.status(), StatusCode::OK);
    assert!(head_raw.body().is_empty());
    assert!(head_raw.headers().get(CONTENT_ENCODING).is_none());
    assert_eq!(
        head_raw
            .headers()
            .get(CONTENT_LENGTH)
            .unwrap()
            .to_str()
            .unwrap(),
        get_raw.body().len().to_string()
    );

    // Negotiated gzip and br: GET and HEAD must agree on Content-Encoding, Vary, and Content-Length.
    for (accept_enc, expected_ce) in [("gzip", "gzip"), ("br", "br")] {
        let get_enc = send(
            &engine,
            Method::GET,
            "/openapi.json",
            &[("accept-encoding", accept_enc)],
            "",
        )
        .await;
        assert_eq!(get_enc.status(), StatusCode::OK);
        assert_eq!(
            get_enc.headers().get(CONTENT_ENCODING).unwrap(),
            expected_ce
        );
        assert!(
            get_enc
                .headers()
                .get(VARY)
                .unwrap()
                .to_str()
                .unwrap()
                .to_ascii_lowercase()
                .contains("accept-encoding")
        );
        let get_cl = get_enc
            .headers()
            .get(CONTENT_LENGTH)
            .unwrap()
            .to_str()
            .unwrap();
        assert_eq!(get_cl, get_enc.body().len().to_string());
        assert!(get_enc.body().len() < get_raw.body().len());

        let head_enc = send(
            &engine,
            Method::HEAD,
            "/openapi.json",
            &[("accept-encoding", accept_enc)],
            "",
        )
        .await;
        assert_eq!(head_enc.status(), StatusCode::OK);
        assert!(head_enc.body().is_empty());
        assert_eq!(
            head_enc.headers().get(CONTENT_ENCODING).unwrap(),
            expected_ce
        );
        assert_eq!(
            head_enc
                .headers()
                .get(CONTENT_LENGTH)
                .unwrap()
                .to_str()
                .unwrap(),
            get_cl,
            "HEAD Content-Length must match GET Content-Length for {expected_ce}"
        );
    }
}

#[test]
fn negotiate_encoding_preferences_quality_wildcards_and_invalid_q() {
    assert_eq!(
        negotiate_encoding(std::iter::empty::<&str>()),
        PreferredEncoding::None
    );
    assert_eq!(
        negotiate_encoding(["deflate, zstd"]),
        PreferredEncoding::None
    );
    assert_eq!(negotiate_encoding(["br, gzip"]), PreferredEncoding::Brotli);
    assert_eq!(negotiate_encoding(["gzip, br"]), PreferredEncoding::Brotli);
    assert_eq!(negotiate_encoding(["x-gzip"]), PreferredEncoding::Gzip);
    assert_eq!(
        negotiate_encoding(["BR;Q=0.5, GZIP;q=0.9"]),
        PreferredEncoding::Gzip
    );
    assert_eq!(
        negotiate_encoding(["br;q=0, gzip;q=0.5"]),
        PreferredEncoding::Gzip
    );
    assert_eq!(
        negotiate_encoding(["br;q=0, gzip;q=0, *"]),
        PreferredEncoding::None
    );
    assert_eq!(negotiate_encoding(["*"]), PreferredEncoding::Gzip);
    assert_eq!(negotiate_encoding(["br;q=0, *"]), PreferredEncoding::Gzip);
    assert_eq!(
        negotiate_encoding(["gzip;q=0.5, identity;q=0.8"]),
        PreferredEncoding::None
    );
    assert_eq!(
        negotiate_encoding(["gzip;q=0.5, identity;q=0.5"]),
        PreferredEncoding::Gzip
    );
    // Invalid q-values are ignored rather than defaulting to 1.0.
    assert_eq!(
        negotiate_encoding(["br;q=1.5, gzip;q=0.4"]),
        PreferredEncoding::Gzip
    );
    assert_eq!(
        negotiate_encoding(["br;q=-0.1, br;q=NaN, br;q=abc"]),
        PreferredEncoding::None
    );
    // Multiple header values combine using max quality per encoding.
    assert_eq!(
        negotiate_encoding(["gzip;q=0.6", "br;q=0.2, br;q=0.8"]),
        PreferredEncoding::Brotli
    );
}

#[test]
fn is_compressible_content_type_matches_media_types_and_ignores_params() {
    for ct in [
        "text/plain",
        "text/html; charset=utf-8",
        "application/json",
        "APPLICATION/JSON; charset=UTF-8",
        "application/geo+json",
        "application/vnd.mapbox-vector-tile",
        "application/xml",
        "application/vnd.oai.openapi+json",
        "application/x-binary",
        "application/octet-stream",
        "image/tiff; application=geotiff",
        "image/svg+xml",
    ] {
        assert!(
            is_compressible_content_type(ct),
            "expected {ct} to be compressible"
        );
    }
    for ct in [
        "image/png",
        "image/jpeg",
        "image/webp",
        "application/pdf",
        "",
    ] {
        assert!(
            !is_compressible_content_type(ct),
            "expected {ct} not to be compressible"
        );
    }
}

#[test]
fn resolve_request_id_echoes_valid_and_replaces_invalid_or_missing() {
    let mut hdrs = hyper::HeaderMap::new();
    let gen1 = resolve_request_id(&hdrs);
    let gen2 = resolve_request_id(&hdrs);
    let s1 = gen1.to_str().unwrap();
    let s2 = gen2.to_str().unwrap();
    assert_eq!(s1.len(), 21);
    assert_eq!(s1.as_bytes()[8], b'-');
    assert!(s1[..8].bytes().all(|b| b.is_ascii_hexdigit()));
    assert!(s1[9..].bytes().all(|b| b.is_ascii_hexdigit()));
    assert_ne!(s1, s2);

    // Valid printable ASCII up to 128 bytes is echoed verbatim.
    let valid = "req-abc_123.XYZ/42";
    hdrs.insert(X_REQUEST_ID, HeaderValue::from_static(valid));
    assert_eq!(resolve_request_id(&hdrs).to_str().unwrap(), valid);

    let max_len = "a".repeat(128);
    hdrs.insert(X_REQUEST_ID, HeaderValue::from_str(&max_len).unwrap());
    assert_eq!(resolve_request_id(&hdrs).to_str().unwrap(), max_len);

    // Empty, overlong (>128), or whitespace-containing values are replaced.
    for bad in ["", &"a".repeat(129), "bad id with space"] {
        hdrs.insert(X_REQUEST_ID, HeaderValue::from_str(bad).unwrap());
        let resolved = resolve_request_id(&hdrs);
        let rs = resolved.to_str().unwrap();
        assert_ne!(rs, bad);
        assert_eq!(rs.len(), 21);
    }
}

#[test]
fn append_vary_accept_encoding_adds_once_case_insensitively() {
    let mut hdrs = hyper::HeaderMap::new();
    append_vary_accept_encoding(&mut hdrs);
    assert_eq!(hdrs.get(VARY).unwrap(), "Accept-Encoding");

    // Idempotent when already present.
    append_vary_accept_encoding(&mut hdrs);
    assert_eq!(hdrs.get(VARY).unwrap(), "Accept-Encoding");

    // Appends to existing Vary tokens without clobbering.
    hdrs.insert(VARY, HeaderValue::from_static("Accept"));
    append_vary_accept_encoding(&mut hdrs);
    assert_eq!(hdrs.get(VARY).unwrap(), "Accept, Accept-Encoding");

    // Case-insensitive dedup.
    hdrs.insert(VARY, HeaderValue::from_static("Origin, accept-encoding"));
    append_vary_accept_encoding(&mut hdrs);
    assert_eq!(hdrs.get(VARY).unwrap(), "Origin, accept-encoding");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compress_body_sync_and_async_respect_encoding_and_threshold() {
    let store = cogzilla_tiler::CogStore::new(1024 * 1024);
    let small = Bytes::from(vec![b'a'; 1024]);
    assert!(compress_body_sync(&small, PreferredEncoding::None).is_none());
    let (gz, gz_name) = compress_body(
        &store,
        small.clone(),
        PreferredEncoding::Gzip,
        None,
        None,
        None,
    )
    .await
    .0
    .unwrap();
    assert_eq!(gz_name, "gzip");
    assert!(gz.len() < small.len());

    let large = Bytes::from(vec![b'b'; BLOCKING_COMPRESS_THRESHOLD + 256]);
    let (br, br_name) = compress_body(
        &store,
        large.clone(),
        PreferredEncoding::Brotli,
        None,
        None,
        None,
    )
    .await
    .0
    .unwrap();
    assert_eq!(br_name, "br");
    assert!(br.len() < large.len());
}

#[tokio::test]
async fn handle_request_attaches_standard_headers_and_skips_small_compression() {
    let engine = Arc::new(TileEngine::new(1024 * 1024));
    let resp = send(
        &engine,
        Method::GET,
        "/healthz",
        &[("x-request-id", "trace-12345"), ("accept-encoding", "gzip")],
        "",
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers().get(X_REQUEST_ID).unwrap(), "trace-12345");
    assert!(
        resp.headers()
            .get("server-timing")
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with("total;dur=")
    );
    assert!(
        resp.headers()
            .get(hyper::header::ACCESS_CONTROL_EXPOSE_HEADERS)
            .is_some()
    );
    // /healthz is a small (<500B) JSON payload: not compressed, but Vary: Accept-Encoding is set.
    assert!(resp.body().len() < 500);
    assert!(resp.headers().get(CONTENT_ENCODING).is_none());
    assert!(
        resp.headers()
            .get(VARY)
            .unwrap()
            .to_str()
            .unwrap()
            .to_ascii_lowercase()
            .contains("accept-encoding")
    );
    // /healthz does not get the router's default Cache-Control.
    assert!(resp.headers().get(CACHE_CONTROL).is_none());

    // /openapi.json gets default Cache-Control on GET.
    let spec = send(&engine, Method::GET, "/openapi.json", &[], "").await;
    assert_eq!(spec.status(), StatusCode::OK);
    assert!(spec.headers().get(CACHE_CONTROL).is_some());
}

#[tokio::test]
async fn handle_request_overload_returns_429_with_aimd_headers_and_bypasses_control_plane() {
    use crate::aimd::WorkloadClass;

    let engine = Arc::new(
        TileEngine::new(1024 * 1024).with_aimd(crate::AimdLimiter::new(true, 4, 1, 16, 500)),
    );
    let limit = engine.aimd.current_limit_for(WorkloadClass::Metadata);
    assert!(limit > 0);
    let mut held = Vec::with_capacity(limit);
    for _ in 0..limit {
        if let Some(p) = engine.aimd.try_acquire_class(WorkloadClass::Metadata) {
            held.push(p);
        }
    }
    assert!(
        engine
            .aimd
            .try_acquire_class(WorkloadClass::Metadata)
            .is_none()
    );

    // Normal metadata route sheds with 429 + AIMD headers.
    let get_429 = send(
        &engine,
        Method::GET,
        "/openapi.json",
        &[("x-request-id", "overload-get")],
        "",
    )
    .await;
    assert_eq!(get_429.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        get_429.headers().get(hyper::header::RETRY_AFTER).unwrap(),
        "1"
    );
    assert_eq!(
        get_429.headers().get("x-cogzilla-aimd-limit").unwrap(),
        &limit.to_string()
    );
    assert_eq!(
        get_429.headers().get("x-cogzilla-aimd-class").unwrap(),
        "metadata"
    );
    assert_eq!(get_429.headers().get(X_REQUEST_ID).unwrap(), "overload-get");
    assert!(
        get_429
            .headers()
            .get(hyper::header::ACCESS_CONTROL_EXPOSE_HEADERS)
            .unwrap()
            .to_str()
            .unwrap()
            .contains("Retry-After")
    );
    assert!(!get_429.body().is_empty());

    // HEAD 429 returns an empty body.
    let head_429 = send(&engine, Method::HEAD, "/openapi.json", &[], "").await;
    assert_eq!(head_429.status(), StatusCode::TOO_MANY_REQUESTS);
    assert!(head_429.body().is_empty());

    // Control-plane (/healthz) and OPTIONS bypass AIMD admission even while saturated.
    let health = send(&engine, Method::GET, "/healthz", &[], "").await;
    assert_eq!(health.status(), StatusCode::OK);

    let opts = send(&engine, Method::OPTIONS, "/openapi.json", &[], "").await;
    assert_ne!(opts.status(), StatusCode::TOO_MANY_REQUESTS);

    drop(held);
}

#[tokio::test]
async fn handle_request_html_security_headers_and_disable_html_ui_policy() {
    let enabled = Arc::new(TileEngine::new(1024 * 1024));
    let html_resp = send(&enabled, Method::GET, "/conformance?f=html", &[], "").await;
    assert_eq!(html_resp.status(), StatusCode::OK);
    assert!(
        html_resp
            .headers()
            .get(CONTENT_TYPE)
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with("text/html")
    );
    assert!(html_resp.headers().get("content-security-policy").is_some());
    assert_eq!(
        html_resp.headers().get("x-content-type-options").unwrap(),
        "nosniff"
    );
    assert_eq!(
        html_resp.headers().get("x-frame-options").unwrap(),
        "SAMEORIGIN"
    );
    assert!(
        html_resp
            .headers()
            .get(VARY)
            .unwrap()
            .to_str()
            .unwrap()
            .split(',')
            .any(|token| token.trim().eq_ignore_ascii_case("accept"))
    );

    let disabled = Arc::new(TileEngine::new(1024 * 1024).with_disable_html_ui(true));
    let docs_resp = send(&disabled, Method::GET, "/docs", &[], "").await;
    assert_eq!(docs_resp.status(), StatusCode::NOT_FOUND);

    // With HTML UI disabled, ?f=html returns 404 while JSON /conformance remains 200.
    let conf_html_disabled = send(&disabled, Method::GET, "/conformance?f=html", &[], "").await;
    assert_eq!(conf_html_disabled.status(), StatusCode::NOT_FOUND);

    let conf_json = send(&disabled, Method::GET, "/conformance", &[], "").await;
    assert_eq!(conf_json.status(), StatusCode::OK);
    assert!(
        conf_json
            .headers()
            .get(CONTENT_TYPE)
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with("application/json")
    );
}

#[tokio::test]
async fn search_register_respects_metadata_aimd_while_healthz_stays_exempt_1691() {
    use crate::aimd::{AimdLimiter, WorkloadClass};
    let engine =
        Arc::new(TileEngine::new(1024 * 1024).with_aimd(AimdLimiter::new(true, 1, 1, 1, 150)));
    // Saturate the Metadata lane.
    let _held = engine
        .aimd
        .try_acquire_class(WorkloadClass::Metadata)
        .expect("acquire single metadata permit");

    // `/searches/register` must shed with 429 before reading its body.
    let resp = handle_bytes_request(
        Arc::clone(&engine),
        Request::builder()
            .method(Method::POST)
            .uri("/searches/register")
            .body(Bytes::from_static(b"{}"))
            .unwrap(),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);

    // `/healthz` stays exempt.
    let hz = send(&engine, Method::GET, "/healthz", &[], "").await;
    assert_eq!(hz.status(), StatusCode::OK);
}

#[test]
fn negotiate_encoding_additional_edge_cases() {
    // Explicit zero quality for br/gzip leaves identity acceptable; wildcard q=0 or identity;q=0
    // with no acceptable coding yields NotAcceptable (RFC 9110 §12.5.3 -> 406).
    assert_eq!(
        negotiate_encoding(["br;q=0, gzip;q=0"]),
        PreferredEncoding::None
    );
    assert_eq!(
        negotiate_encoding(["*;q=0"]),
        PreferredEncoding::NotAcceptable
    );
    assert_eq!(
        negotiate_encoding(["identity;q=0, gzip;q=0, br;q=0"]),
        PreferredEncoding::NotAcceptable
    );
    assert_eq!(
        negotiate_encoding(["identity;q=0"]),
        PreferredEncoding::NotAcceptable
    );
    assert_eq!(
        negotiate_encoding(["identity;q=1, *;q=0"]),
        PreferredEncoding::None
    );
    // Wildcard fallback selects the non-zero encoding when the other is explicitly disabled.
    assert_eq!(
        negotiate_encoding(["br;q=0.0, *;q=0.5"]),
        PreferredEncoding::Gzip
    );
    assert_eq!(
        negotiate_encoding(["gzip;q=0.0, *;q=0.5"]),
        PreferredEncoding::Brotli
    );
    // Non-finite q-values are rejected.
    assert_eq!(
        negotiate_encoding(["br;q=inf, gzip;q=-inf"]),
        PreferredEncoding::None
    );
    // identity;q=0 does not suppress valid compression.
    assert_eq!(
        negotiate_encoding(["identity;q=0, gzip;q=0.5"]),
        PreferredEncoding::Gzip
    );
    // Extra non-q parameters are ignored without invalidating the token.
    assert_eq!(
        negotiate_encoding(["br;level=4;q=0.7, gzip;q=0.6"]),
        PreferredEncoding::Brotli
    );
}

#[test]
fn resolve_request_id_boundary_printable_and_control_bytes() {
    let mut hdrs = hyper::HeaderMap::new();
    // Boundary printable ASCII (0x21 '!' through 0x7E '~') is echoed verbatim.
    let boundary = "!~-09azAZ_./:";
    hdrs.insert(X_REQUEST_ID, HeaderValue::from_static(boundary));
    assert_eq!(resolve_request_id(&hdrs).to_str().unwrap(), boundary);

    // Tab (0x09) and non-ASCII bytes are rejected and replaced with a generated ID.
    for bad in [&b"abc\tdef"[..], &[0x80, b'a', b'b'][..]] {
        hdrs.insert(X_REQUEST_ID, HeaderValue::from_bytes(bad).unwrap());
        let resolved = resolve_request_id(&hdrs);
        let rs = resolved.to_str().unwrap();
        assert_eq!(rs.len(), 21);
        assert_eq!(rs.as_bytes()[8], b'-');
        assert!(rs[..8].bytes().all(|b| b.is_ascii_hexdigit()));
        assert!(rs[9..].bytes().all(|b| b.is_ascii_hexdigit()));
    }
}

#[tokio::test]
async fn handle_request_method_dispatch_405_404_and_options_headers() {
    let engine = Arc::new(TileEngine::new(1024 * 1024));

    // OPTIONS preflight succeeds with standard router headers.
    let opts = send(
        &engine,
        Method::OPTIONS,
        "/openapi.json",
        &[("x-request-id", "opts-1")],
        "",
    )
    .await;
    assert_eq!(opts.status(), StatusCode::NO_CONTENT);
    assert!(opts.body().is_empty());
    assert_eq!(opts.headers().get(X_REQUEST_ID).unwrap(), "opts-1");
    assert!(opts.headers().get("server-timing").is_some());
    assert!(
        opts.headers()
            .get(hyper::header::ACCESS_CONTROL_EXPOSE_HEADERS)
            .is_some()
    );

    // Unsupported methods on known routes return 405 Method Not Allowed with Allow header.
    for (method, uri, expected_allow) in [
        (Method::PUT, "/healthz", "GET, HEAD"),
        (Method::DELETE, "/openapi.json", "GET, HEAD"),
        (Method::PATCH, "/conformance", "GET, HEAD"),
        (Method::GET, "/mosaicjson/validate", "POST"),
    ] {
        let resp = send(&engine, method.clone(), uri, &[], "").await;
        assert_eq!(
            resp.status(),
            StatusCode::METHOD_NOT_ALLOWED,
            "{method} {uri}"
        );
        assert_eq!(
            resp.headers()
                .get(hyper::header::ALLOW)
                .unwrap()
                .to_str()
                .unwrap(),
            expected_allow,
            "Allow header mismatch for {method} {uri}"
        );
        assert!(resp.headers().get(CACHE_CONTROL).is_none());
        assert!(resp.headers().get(X_REQUEST_ID).is_some());
    }

    // Unknown path returns 404 for GET and HEAD; HEAD has empty body and matching Content-Length.
    let get_404 = send(&engine, Method::GET, "/definitely/not/a/route", &[], "").await;
    assert_eq!(get_404.status(), StatusCode::NOT_FOUND);
    assert!(get_404.headers().get(CACHE_CONTROL).is_none());
    assert!(!get_404.body().is_empty());

    let head_404 = send(&engine, Method::HEAD, "/definitely/not/a/route", &[], "").await;
    assert_eq!(head_404.status(), StatusCode::NOT_FOUND);
    assert!(head_404.body().is_empty());
    assert_eq!(
        head_404
            .headers()
            .get(CONTENT_LENGTH)
            .unwrap()
            .to_str()
            .unwrap(),
        get_404.body().len().to_string()
    );
}

#[tokio::test]
async fn handle_request_post_strips_cache_control_and_etag() {
    let engine = Arc::new(TileEngine::new(1024 * 1024));

    let clear = send(
        &engine,
        Method::POST,
        "/admin/clear-cache",
        &[("x-request-id", "post-clear")],
        "",
    )
    .await;
    assert_eq!(clear.status(), StatusCode::OK);
    assert_eq!(clear.headers().get(X_REQUEST_ID).unwrap(), "post-clear");
    assert!(clear.headers().get(CACHE_CONTROL).is_none());
    assert!(clear.headers().get(ETAG).is_none());

    let valid_mosaic = serde_json::json!({
        "mosaicjson": "0.0.3",
        "version": "1.0.0",
        "minzoom": 0,
        "maxzoom": 4,
        "quadkey_zoom": 0,
        "bounds": [-180.0, -85.0, 180.0, 85.0],
        "tiles": { "": ["https://example.com/a.tif"] }
    });
    let validate = handle_bytes_request(
        Arc::clone(&engine),
        Request::builder()
            .method(Method::POST)
            .uri("/mosaicjson/validate")
            .header(CONTENT_TYPE, "application/json")
            .body(Bytes::from(valid_mosaic.to_string()))
            .unwrap(),
    )
    .await;
    assert_eq!(validate.status(), StatusCode::OK);
    assert!(validate.headers().get(CACHE_CONTROL).is_none());
    assert!(validate.headers().get(ETAG).is_none());
}

#[tokio::test]
async fn handle_request_colormap_negotiation_and_etag_304_semantics() {
    let engine = Arc::new(TileEngine::new(1024 * 1024));

    // 1. Default JSON response on /colorMaps/viridis carries Vary: Accept.
    let json_resp = send(&engine, Method::GET, "/colorMaps/viridis", &[], "").await;
    assert_eq!(json_resp.status(), StatusCode::OK);
    assert!(
        json_resp
            .headers()
            .get(CONTENT_TYPE)
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with("application/json")
    );
    assert!(
        json_resp
            .headers()
            .get(VARY)
            .unwrap()
            .to_str()
            .unwrap()
            .to_ascii_lowercase()
            .contains("accept")
    );

    // 2. Accept: image/png on /colorMaps/{id} prefers image over HTML wrapper, skips compression, and sets ETag.
    let png_resp = send(
        &engine,
        Method::GET,
        "/colorMaps/viridis",
        &[("accept", "image/png"), ("accept-encoding", "gzip")],
        "",
    )
    .await;
    assert_eq!(png_resp.status(), StatusCode::OK);
    assert_eq!(png_resp.headers().get(CONTENT_TYPE).unwrap(), "image/png");
    assert!(png_resp.headers().get(CONTENT_ENCODING).is_none());
    assert!(png_resp.body().starts_with(b"\x89PNG\r\n\x1a\n"));
    assert_eq!(
        png_resp
            .headers()
            .get(hyper::header::ACCESS_CONTROL_EXPOSE_HEADERS)
            .and_then(|v| v.to_str().ok()),
        Some("X-Request-Id, ETag")
    );
    let etag = png_resp
        .headers()
        .get(ETAG)
        .expect("binary colormap PNG should have ETag")
        .to_str()
        .unwrap()
        .to_string();

    // 3. Re-requesting with matching If-None-Match yields 304 without body; HEAD 304 omits Content-Length.
    let not_mod = send(
        &engine,
        Method::GET,
        "/colorMaps/viridis",
        &[("accept", "image/png"), ("if-none-match", &etag)],
        "",
    )
    .await;
    assert_eq!(not_mod.status(), StatusCode::NOT_MODIFIED);
    assert!(not_mod.body().is_empty());
    assert_eq!(
        not_mod
            .headers()
            .get(hyper::header::ACCESS_CONTROL_EXPOSE_HEADERS)
            .and_then(|v| v.to_str().ok()),
        Some("X-Request-Id, ETag")
    );

    let head_not_mod = send(
        &engine,
        Method::HEAD,
        "/colorMaps/viridis",
        &[("accept", "image/png"), ("if-none-match", &etag)],
        "",
    )
    .await;
    assert_eq!(head_not_mod.status(), StatusCode::NOT_MODIFIED);
    assert!(head_not_mod.body().is_empty());
    assert!(head_not_mod.headers().get(CONTENT_LENGTH).is_none());

    // 4. Explicit ?f=html overrides Accept: image/png and strips If-None-Match so HTML is rendered fresh.
    let html_resp = send(
        &engine,
        Method::GET,
        "/colorMaps/viridis?f=html",
        &[("accept", "image/png"), ("if-none-match", &etag)],
        "",
    )
    .await;
    assert_eq!(html_resp.status(), StatusCode::OK);
    assert!(
        html_resp
            .headers()
            .get(CONTENT_TYPE)
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with("text/html")
    );
    assert!(html_resp.headers().get(ETAG).is_none());
    assert!(html_resp.headers().get("content-security-policy").is_some());
}

#[tokio::test]
async fn handle_request_control_plane_routes_omit_default_cache_control_and_normalize_trailing_slash()
 {
    let engine = Arc::new(TileEngine::new(1024 * 1024));

    for path in ["/healthz", "/metrics", "/stats"] {
        let resp = send(&engine, Method::GET, path, &[], "").await;
        assert_eq!(resp.status(), StatusCode::OK, "expected 200 for {path}");
        assert!(
            resp.headers().get(CACHE_CONTROL).is_none(),
            "control-plane route {path} should not receive default Cache-Control"
        );
    }

    // Trailing slash on /conformance/ matches /conformance.
    let no_slash = send(&engine, Method::GET, "/conformance", &[], "").await;
    let with_slash = send(&engine, Method::GET, "/conformance/", &[], "").await;
    assert_eq!(no_slash.status(), StatusCode::OK);
    assert_eq!(with_slash.status(), StatusCode::OK);
    assert_eq!(no_slash.body(), with_slash.body());
}

#[tokio::test]
async fn stream_guard_distinguishes_eof_error_and_drop() {
    use crate::http::StreamBody;
    use cogzilla_rt::work::CancelTrigger;
    let stream = |items| {
        let guard = CancelTrigger::default();
        let probe = guard.probe();
        let mut body = StreamBody::new(futures_util::stream::iter(items));
        body.cancel = Some(guard);
        (RespBody::Stream(body), probe)
    };
    let chunk = || Ok(Bytes::from_static(b"first"));
    let (body, probe) = stream(vec![chunk()]);
    assert_eq!(body.collect().await.unwrap().to_bytes(), "first");
    probe.check().unwrap();

    let (mut body, probe) = stream(vec![chunk(), chunk()]);
    body.frame().await.unwrap().unwrap();
    drop(body);
    assert_eq!(probe.check(), Err(cogzilla_tiler::WorkError::Cancelled));

    let failed = || stream(vec![chunk(), Err(std::io::Error::other("producer failed"))]);
    let (mut body, probe) = failed();
    body.frame().await.unwrap().unwrap();
    assert!(body.frame().await.unwrap().is_err());
    assert_eq!(probe.check(), Err(cogzilla_tiler::WorkError::Cancelled));
    assert!(body.frame().await.is_none());

    let (body, probe) = failed();
    let response = collect_response(Response::new(body)).await;
    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(probe.check(), Err(cogzilla_tiler::WorkError::Cancelled));
}

#[tokio::test]
async fn aimd_unsettled_permit_cancelled_records_zero_rtt_and_stream_holds_slot() {
    use crate::aimd::WorkloadClass;
    use crate::http::StreamBody;

    let engine = Arc::new(TileEngine::new(1024 * 1024));
    assert!(
        engine.aimd.snapshot().enabled,
        "default TileEngine AIMD is enabled"
    );
    let before = engine.aimd.rtt_sample_count(WorkloadClass::Tile);

    // 1. Unsettled permit dropped early (simulating request cancellation mid-handler):
    // must release its in-flight slot cleanly with ZERO RTT sample delta.
    {
        let permit = engine
            .aimd
            .try_acquire_class_unsettled(WorkloadClass::Tile)
            .expect("acquire unsettled tile permit");
        assert_eq!(engine.aimd.snapshot_class(WorkloadClass::Tile).in_flight, 1);
        drop(permit);
    }
    assert_eq!(engine.aimd.snapshot_class(WorkloadClass::Tile).in_flight, 0);
    assert_eq!(
        engine.aimd.rtt_sample_count(WorkloadClass::Tile),
        before,
        "cancelled/unsettled permit must not record an AIMD RTT sample"
    );

    // 2. Settled permit records exactly 1 RTT sample on drop.
    {
        let mut permit = engine
            .aimd
            .try_acquire_class_unsettled(WorkloadClass::Tile)
            .expect("acquire unsettled tile permit");
        permit.record_rtt();
        drop(permit);
    }
    assert_eq!(engine.aimd.snapshot_class(WorkloadClass::Tile).in_flight, 0);
    assert_eq!(
        engine.aimd.rtt_sample_count(WorkloadClass::Tile),
        before + 1,
        "settled permit must record an AIMD RTT sample"
    );

    // 3. Consumer-paced stream (`with_ignore_rtt`) holds the slot through EOF/drop without
    // polluting RTT samples.
    let permit = engine
        .aimd
        .try_acquire_class_unsettled(WorkloadClass::Heavy)
        .expect("acquire unsettled heavy permit");
    let heavy_before = engine.aimd.rtt_sample_count(WorkloadClass::Heavy);
    let mut sb = StreamBody::new(futures_util::stream::iter(vec![
        Ok::<_, std::io::Error>(Bytes::from_static(b"line1\n")),
        Ok(Bytes::from_static(b"line2\n")),
    ]))
    .with_ignore_rtt();
    sb.attach_permit(permit.into_owned(Arc::clone(&engine)));
    assert_eq!(
        engine.aimd.snapshot_class(WorkloadClass::Heavy).in_flight,
        1
    );

    let collected = RespBody::Stream(sb).collect().await.unwrap().to_bytes();
    assert_eq!(&collected[..], b"line1\nline2\n");
    assert_eq!(
        engine.aimd.snapshot_class(WorkloadClass::Heavy).in_flight,
        0
    );
    assert_eq!(
        engine.aimd.rtt_sample_count(WorkloadClass::Heavy),
        heavy_before,
        "consumer-paced ignore_rtt stream must not pollute AIMD RTT samples"
    );
}

#[test]
fn negotiate_encoding_reports_identity_allowed() {
    let id = |v: &'static str| negotiate_encoding_with_identity([v]).1;
    assert!(id("gzip"));
    assert!(id(""));
    assert!(id("gzip, identity;q=0.5"));
    assert!(!id("gzip, identity;q=0"));
    assert!(!id("*;q=0"));
    assert!(id("*;q=0, identity"));
    assert_eq!(
        negotiate_encoding_with_identity(["gzip, identity;q=0"]),
        (PreferredEncoding::Gzip, false)
    );
}

#[test]
fn finish_unencoded_sets_vary_and_rejects_forbidden_identity() {
    // Uncompressed TIFF (no Accept-Encoding sent): Vary must still be present.
    let mut h = hyper::HeaderMap::new();
    assert!(finish_unencoded(&mut h, true, false));
    assert_eq!(h.get(VARY).unwrap(), "Accept-Encoding");
    // Already-compressed TIFF never varies by encoding.
    let mut h = hyper::HeaderMap::new();
    assert!(finish_unencoded(&mut h, true, true));
    assert!(h.get(VARY).is_none());
    // identity;q=0 with nothing to compress -> caller must answer 406.
    let mut h = hyper::HeaderMap::new();
    assert!(!finish_unencoded(&mut h, false, false));
    let r = not_acceptable_encoding_resp(&h);
    assert_eq!(r.status(), StatusCode::NOT_ACCEPTABLE);
    assert!(r.headers().get(VARY).is_some());
}

#[tokio::test]
async fn colormap_varies_on_accept_without_html_ui() {
    let engine = Arc::new(TileEngine::new(1024 * 1024).with_disable_html_ui(true));
    for accept in ["application/json", "image/png"] {
        let request = || {
            Request::builder()
                .uri("/colorMaps/viridis")
                .header(hyper::header::ACCEPT, accept)
        };
        let resp =
            handle_bytes_request(Arc::clone(&engine), request().body(Bytes::new()).unwrap()).await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(
            resp.headers()[CONTENT_TYPE]
                .to_str()
                .unwrap()
                .starts_with(accept)
        );
        let cached = handle_bytes_request(
            Arc::clone(&engine),
            request()
                .header(IF_NONE_MATCH, &resp.headers()[ETAG])
                .body(Bytes::new())
                .unwrap(),
        )
        .await;
        assert_eq!(cached.status(), StatusCode::NOT_MODIFIED);
        for response in [&resp, &cached] {
            assert!(response.headers().get_all(VARY).iter().any(|value| {
                value
                    .to_str()
                    .unwrap()
                    .split(',')
                    .any(|token| token.trim().eq_ignore_ascii_case("Accept"))
            }));
        }
    }
}

#[tokio::test]
async fn colormap_png_rejects_forbidden_identity() {
    let resp = send(
        &Arc::new(TileEngine::new(1024 * 1024)),
        Method::GET,
        "/colorMaps/viridis?format=png",
        &[("accept-encoding", "gzip, identity;q=0")],
        "",
    )
    .await;
    assert_eq!(resp.status(), StatusCode::NOT_ACCEPTABLE);
    assert!(
        resp.headers()[VARY]
            .to_str()
            .unwrap()
            .split(',')
            .any(|token| token.trim().eq_ignore_ascii_case("Accept-Encoding"))
    );
    assert!(resp.headers().contains_key(X_REQUEST_ID));
}

#[test]
fn vary_merges_all_lines_and_wildcard_dominates() {
    let mut h = hyper::HeaderMap::new();
    h.append(VARY, HeaderValue::from_static("Origin, X-Accept-Encoding"));
    h.append(VARY, HeaderValue::from_static("Accept, origin"));
    append_vary_accept_encoding(&mut h);
    finalize::append_vary_accept(&mut h);
    assert_eq!(h.get_all(VARY).iter().count(), 1);
    assert_eq!(
        h[VARY],
        "Origin, X-Accept-Encoding, Accept, Accept-Encoding"
    );
    h.append(VARY, HeaderValue::from_static("Cookie, *"));
    append_vary_accept_encoding(&mut h);
    assert_eq!(h[VARY], "*");
    assert_eq!(h.get_all(VARY).iter().count(), 1);
}

#[tokio::test]
async fn preflight_timing_multiline_accept_and_post_route_encoding() {
    use crate::http::test_support::send_req;
    let engine = Arc::new(TileEngine::new(1024 * 1024));
    let (status, headers, body) = send_req(
        &engine,
        Method::OPTIONS,
        "/cog/info",
        &[("accept-encoding", "identity;q=0")],
        Bytes::new(),
    )
    .await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    assert!(body.is_empty() && !headers.contains_key(CONTENT_TYPE));
    assert_eq!(headers["access-control-max-age"], "86400");
    assert!(
        headers["access-control-allow-headers"]
            .to_str()
            .unwrap()
            .split(',')
            .any(|t| t.trim() == "Accept")
    );
    for (path, accept, expected) in [
        ("/colorMaps", "text/html", "text/html"),
        ("/colorMaps/viridis", "image/png", "image/png"),
        ("/", "application/json", "application/json"),
    ] {
        let (status, h, _) = send_req(
            &engine,
            Method::GET,
            path,
            &[("accept", "text/plain"), ("accept", accept)],
            Bytes::new(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(
            h[CONTENT_TYPE].to_str().unwrap().starts_with(expected),
            "{path} {h:?}"
        );
    }
    for (uri, expected) in [
        ("/no-such-route", StatusCode::NOT_FOUND),
        ("/colorMaps", StatusCode::NOT_ACCEPTABLE),
        ("/colorMaps/viridis?format=png", StatusCode::NOT_ACCEPTABLE),
        ("/colorMaps/viridis?format=jpeg", StatusCode::NOT_ACCEPTABLE),
        ("/colorMaps/viridis?format=webp", StatusCode::NOT_ACCEPTABLE),
    ] {
        let (status, h, _) = send_req(
            &engine,
            Method::GET,
            uri,
            &[("accept-encoding", "identity;q=0")],
            Bytes::new(),
        )
        .await;
        assert_eq!(status, expected, "{uri}");
        assert!(h.contains_key("server-timing") && h.contains_key("x-request-id"));
        assert_eq!(h["timing-allow-origin"], "*");
    }
    let (status, h, _) = send_req(
        &engine,
        Method::GET,
        "/healthz",
        &[("accept-encoding", "gzip, identity;q=0")],
        Bytes::new(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(h[CONTENT_ENCODING], "gzip");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compressed_responses_give_one_latency_sample_like_identity_3479() {
    use crate::aimd::{AimdLimiter, WorkloadClass};

    let engine =
        Arc::new(TileEngine::new(1024 * 1024).with_aimd(AimdLimiter::new(true, 16, 4, 32, 60_000)));
    let etag = send(&engine, Method::GET, "/colorMaps/viridis", &[], "")
        .await
        .headers()[ETAG]
        .to_str()
        .unwrap()
        .to_string();
    let etag = etag.as_str();
    let (get, head, ok) = (Method::GET, Method::HEAD, StatusCode::OK);
    // `/openapi.json` compresses on the blocking pool, `/conformance` inline.
    for (method, uri, headers, status, encoding, samples) in [
        (
            &get,
            "/openapi.json",
            &[("accept-encoding", "identity")][..],
            ok,
            None,
            1,
        ),
        (
            &get,
            "/openapi.json",
            &[("accept-encoding", "gzip")],
            ok,
            Some("gzip"),
            1,
        ),
        (
            &get,
            "/openapi.json",
            &[("accept-encoding", "br")],
            ok,
            Some("br"),
            1,
        ),
        (
            &head,
            "/openapi.json",
            &[("accept-encoding", "gzip")],
            ok,
            Some("gzip"),
            1,
        ),
        (
            &get,
            "/conformance",
            &[("accept-encoding", "gzip")],
            ok,
            Some("gzip"),
            1,
        ),
        (
            &get,
            "/colorMaps/viridis",
            &[("accept-encoding", "gzip"), ("if-none-match", etag)],
            StatusCode::NOT_MODIFIED,
            None,
            0,
        ),
        (
            &get,
            "/colorMaps/no-such-map",
            &[("accept-encoding", "gzip")],
            StatusCode::NOT_FOUND,
            None,
            0,
        ),
        (
            &get,
            "/openapi.json",
            &[("accept-encoding", "identity;q=0")],
            StatusCode::NOT_ACCEPTABLE,
            None,
            0,
        ),
    ] {
        let sampled = || {
            let hist = engine
                .aimd
                .latency_snapshot_class(WorkloadClass::Metadata)
                .0;
            hist.bins.iter().sum::<u64>() + hist.overflow
        };
        let before = sampled();
        let resp = send(&engine, method.clone(), uri, headers, "").await;
        let case = format!("{method} {uri} {headers:?}");
        assert_eq!(resp.status(), status, "{case}");
        let got = resp.headers().get(CONTENT_ENCODING);
        assert_eq!(got.map(|v| v.to_str().unwrap()), encoding, "{case}");
        assert_eq!(sampled() - before, samples, "{case}");
        assert_eq!(engine.aimd.snapshot().in_flight, 0, "{case}");
    }
}

#[tokio::test]
async fn body_that_does_not_compress_is_sent_raw_and_sampled_3479() {
    use crate::aimd::WorkloadClass;
    use crate::http::test_support::TempTestFile;

    // Noise: gzip can only store it, and its framing outweighs what the NPY header saves.
    let mut seed = 1u32;
    let noise: Vec<f64> = (0..40 * 40)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            f64::from(seed >> 24)
        })
        .collect();
    let bounds = [0.0, 0.0, 1.0, 1.0];
    let u8s = cogzilla_tiler::SampleType::Uint8;
    let tif = TempTestFile::write_geotiff("noise_3479", 4326, bounds, 1, u8s, &noise, 40, 40);
    let uri = format!("/cog/preview.npy?url={}&return_mask=false", tif.url());
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    let class = WorkloadClass::classify_path("/cog/preview.npy");
    let gzip = [("accept-encoding", "gzip")];
    let resp = send(&engine, Method::GET, &uri, &gzip, "").await;
    assert_eq!(resp.status(), StatusCode::OK, "{resp:?}");
    let ct = resp.headers()[CONTENT_TYPE].to_str().unwrap();
    assert!(is_compressible_content_type(ct), "{ct}");
    let raw = resp.body();
    let (gz, _) = compress_body_sync(raw, PreferredEncoding::Gzip).unwrap();
    assert!(
        raw.len() >= 500 && gz.len() >= raw.len(),
        "{} -> {}",
        raw.len(),
        gz.len()
    );
    assert!(resp.headers().get(CONTENT_ENCODING).is_none());
    assert_eq!(engine.aimd.rtt_sample_count(class), 1);
    assert_eq!(engine.aimd.snapshot().in_flight, 0);
}

#[test]
fn request_cancelled_during_blocking_compression_keeps_its_slot_and_gives_no_sample_3479() {
    use crate::aimd::WorkloadClass;

    // One blocking thread, held by `gate`, so compression is queued until the test lets it run.
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .max_blocking_threads(1)
        .build()
        .unwrap();
    rt.block_on(async {
        let engine = Arc::new(TileEngine::new(1024 * 1024));
        let (release, gate) = std::sync::mpsc::channel::<()>();
        let held = tokio::task::spawn_blocking(move || gate.recv());
        let request = Request::builder()
            .uri("/openapi.json")
            .header("accept-encoding", "gzip")
            .body(Bytes::new())
            .unwrap();
        let mut request = Box::pin(handle_bytes_request(Arc::clone(&engine), request));
        assert!(futures_util::FutureExt::now_or_never(request.as_mut()).is_none());
        drop(request);
        // Only the compression task can still hold the slot of the dropped request.
        assert_eq!(engine.aimd.snapshot().in_flight, 1);

        release.send(()).unwrap();
        held.await.unwrap().unwrap();
        // Runs after the compression task, which was queued first.
        tokio::task::spawn_blocking(|| ()).await.unwrap();
        assert_eq!(engine.aimd.snapshot().in_flight, 0);
        assert_eq!(engine.aimd.rtt_sample_count(WorkloadClass::Metadata), 0);
    });
}

#[test]
fn decode_unreserved_leaves_reserved_and_malformed_escapes_alone() {
    for (path, want) in [
        ("/cog/%69nfo%2Ejson/%2d%5F%7E%30", "/cog/info.json/-_~0"),
        (
            "/a%2Fb%2f+%20%2B%2C%40%3F%23",
            "/a%2Fb%2f+%20%2B%2C%40%3F%23",
        ),
        ("/%C3%A9%FF%00", "/%C3%A9%FF%00"),
        // One pass only: an encoded `%` stays encoded.
        ("/%2541", "/%2541"),
        // Malformed escapes are kept, and decoding never assembles a new one.
        ("/%/%4/%zz/%+1", "/%/%4/%zz/%+1"),
        ("/%%34%31/%4%31", "/%%341/%4%31"),
        ("/é%41%", "/éA%"),
    ] {
        assert_eq!(decode_unreserved(path), want, "{path}");
    }
    assert!(matches!(
        decode_unreserved("/cog/tiles/WebMercatorQuad/0/0/0.png"),
        std::borrow::Cow::Borrowed(_)
    ));
}

fn world_cog() -> crate::http::test_support::TempTestFile {
    let file = crate::http::test_support::TempTestFile::reserve("path_3270", "tif");
    let raw: Vec<u8> = (0..64 * 64).flat_map(|_| 1.0f32.to_le_bytes()).collect();
    crate::http::test_support::write_f32_3857(&file, 64, 64, &raw);
    file
}

#[tokio::test]
async fn percent_encoded_unreserved_path_characters_route_3270() {
    let engine = Arc::new(TileEngine::new(1024 * 1024));
    let cog = world_cog();
    let url = cog.url();
    for (encoded, literal) in [
        (
            "/cog/tiles/WebMercator%51uad/0/0/0.png",
            "/cog/tiles/WebMercatorQuad/0/0/0.png",
        ),
        (
            "/cog/tiles/WebMercatorQuad/0/0/0%2Epng",
            "/cog/tiles/WebMercatorQuad/0/0/0.png",
        ),
        ("/cog/%69nfo", "/cog/info"),
        ("/%63og/%69nfo", "/cog/info"),
    ] {
        let want = send(
            &engine,
            Method::GET,
            &format!("{literal}?url={url}"),
            &[],
            "",
        )
        .await;
        let got = send(
            &engine,
            Method::GET,
            &format!("{encoded}?url={url}"),
            &[],
            "",
        )
        .await;
        assert_eq!(want.status(), StatusCode::OK, "{literal}");
        assert_eq!(got.status(), StatusCode::OK, "{encoded}");
        assert_eq!(got.body(), want.body(), "{encoded}");
        assert_eq!(
            got.headers().get(ETAG),
            want.headers().get(ETAG),
            "{encoded}"
        );
    }
    let health = send(&engine, Method::GET, "/%68ealthz", &[], "").await;
    assert_eq!(health.status(), StatusCode::OK);
    // An encoded slash is data within one segment, not a separator.
    let slash = send(
        &engine,
        Method::GET,
        &format!("/cog%2Finfo?url={url}"),
        &[],
        "",
    )
    .await;
    assert_eq!(slash.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn valueless_query_keys_read_as_empty_values_3270() {
    let engine = Arc::new(TileEngine::new(1024 * 1024));
    let cog = world_cog();
    let base = format!("/cog/info?url={}", cog.url());
    for key in [
        "bidx",
        "unscale",
        "resampling",
        "return_mask",
        "algorithm_params",
    ] {
        let bare = send(&engine, Method::GET, &format!("{base}&{key}"), &[], "").await;
        let empty = send(&engine, Method::GET, &format!("{base}&{key}="), &[], "").await;
        assert_eq!(bare.status(), empty.status(), "{key}");
        assert_eq!(bare.body(), empty.body(), "{key}");
    }
    for key in ["bidx", "unscale"] {
        let resp = send(&engine, Method::GET, &format!("{base}&{key}"), &[], "").await;
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY, "{key}");
    }
    let unknown = send(
        &engine,
        Method::GET,
        &format!("{base}&not_a_parameter"),
        &[],
        "",
    )
    .await;
    assert_eq!(unknown.status(), StatusCode::OK);
}
