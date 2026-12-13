//! Integration tests for GitHub issue #1218:
//! - Pinned third-party CDN versions with real SHA-384 Subresource Integrity hashes
//!   and `crossorigin="anonymous"` on all HTML pages (`/`, `/docs`, `/cog/viewer`,
//!   `/cog/WebMercatorQuad/map.html`, OGC HTML pages).
//! - Restrictive `Content-Security-Policy`, `X-Content-Type-Options: nosniff`, and
//!   `X-Frame-Options: SAMEORIGIN` headers on all HTML responses.
//! - Operator toggle (`disable_html_ui = true` / `--disable-html-ui` /
//!   `COGZILLA_DISABLE_HTML_UI=true`) returning `404 Not Found` on HTML UI pages
//!   while keeping `/openapi.json`, `/healthz`, and JSON/API routes working.

use std::sync::Arc;

use cogzilla_server::{TileEngine, serve_listener};
use tokio::net::TcpListener;

struct TestServer {
    base: String,
    client: reqwest::Client,
    task: tokio::task::JoinHandle<()>,
}

impl TestServer {
    async fn start(engine: Arc<TileEngine>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            let _ = serve_listener(engine, listener).await;
        });
        Self {
            base: format!("http://{addr}"),
            client: reqwest::Client::new(),
            task,
        }
    }
}

impl Drop for TestServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

fn assert_html_security_headers(headers: &reqwest::header::HeaderMap, path: &str) {
    let ct = headers
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(
        ct.starts_with("text/html"),
        "{path}: expected text/html, got {ct}"
    );

    assert_eq!(
        headers
            .get("x-content-type-options")
            .and_then(|v| v.to_str().ok()),
        Some("nosniff"),
        "{path}: expected X-Content-Type-Options: nosniff"
    );
    assert_eq!(
        headers.get("x-frame-options").and_then(|v| v.to_str().ok()),
        Some("SAMEORIGIN"),
        "{path}: expected X-Frame-Options: SAMEORIGIN"
    );
    let csp = headers
        .get("content-security-policy")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_else(|| panic!("{path}: missing Content-Security-Policy header"));
    assert!(
        csp.contains("default-src 'self'"),
        "{path}: CSP missing default-src 'self': {csp}"
    );
    assert!(
        csp.contains("frame-ancestors 'self'"),
        "{path}: CSP missing frame-ancestors 'self': {csp}"
    );
    assert!(
        csp.contains("object-src 'none'"),
        "{path}: CSP missing object-src 'none': {csp}"
    );
    assert!(
        !csp.contains("script-src *"),
        "{path}: CSP must not use wildcard script-src: {csp}"
    );
}

#[tokio::test]
async fn html_pages_have_pinned_sri_and_security_headers() {
    let srv = TestServer::start(Arc::new(TileEngine::new(8 * 1024 * 1024))).await;

    // 1. /docs & /api.html: pinned swagger-ui-dist@5.36.0 (no floating @5/), SHA-384 SRI, crossorigin, CSP.
    for path in ["/docs", "/api.html"] {
        let resp = srv
            .client
            .get(format!("{}{path}", srv.base))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::OK, "{path}");
        assert_html_security_headers(resp.headers(), path);
        let csp = resp.headers()["content-security-policy"].to_str().unwrap();
        assert!(
            csp.contains("https://unpkg.com"),
            "{path}: CSP must allow https://unpkg.com: {csp}"
        );

        let body = resp.text().await.unwrap();
        assert!(
            !body.contains("swagger-ui-dist@5/"),
            "{path}: floating @5/ tag found"
        );
        assert!(
            body.contains("https://unpkg.com/swagger-ui-dist@5.36.0/swagger-ui.css"),
            "{path}"
        );
        assert!(
            body.contains("https://unpkg.com/swagger-ui-dist@5.36.0/swagger-ui-bundle.js"),
            "{path}"
        );
        assert_eq!(
            body.matches("integrity=\"sha384-").count(),
            2,
            "{path}: expected 2 SHA-384 SRI hashes"
        );
        assert_eq!(
            body.matches("crossorigin=\"anonymous\"").count(),
            2,
            "{path}: expected 2 crossorigin attrs"
        );
    }

    // 2. /, /cog/viewer, and /cog/WebMercatorQuad/map.html: pinned maplibre-gl@4.7.1, SHA-384 SRI, crossorigin, CSP.
    for path in [
        "/",
        "/cog/viewer?url=https://example.com/sample.tif",
        "/cog/WebMercatorQuad/map.html?url=https://example.com/sample.tif",
    ] {
        let resp = srv
            .client
            .get(format!("{}{path}", srv.base))
            .header(
                reqwest::header::ACCEPT,
                "text/html,application/xhtml+xml,*/*;q=0.8",
            )
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::OK, "{path}");
        assert_html_security_headers(resp.headers(), path);
        let csp = resp.headers()["content-security-policy"].to_str().unwrap();
        assert!(
            csp.contains("https://unpkg.com"),
            "{path}: CSP must allow https://unpkg.com: {csp}"
        );

        let body = resp.text().await.unwrap();
        assert!(
            body.contains("https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.css"),
            "{path}"
        );
        assert!(
            body.contains("https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.js"),
            "{path}"
        );
        assert_eq!(
            body.matches("integrity=\"sha384-").count(),
            2,
            "{path}: expected 2 SHA-384 SRI hashes"
        );
        assert_eq!(
            body.matches("crossorigin=\"anonymous\"").count(),
            2,
            "{path}: expected 2 crossorigin attrs"
        );
    }
}

#[tokio::test]
async fn disable_html_ui_returns_404_on_html_pages_and_keeps_api_routes_200() {
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024).with_disable_html_ui(true));
    let srv = TestServer::start(engine).await;

    for disabled_path in [
        "/",
        "/index.html",
        "/docs",
        "/api.html",
        "/cog/viewer?url=https://example.com/sample.tif",
        "/cog/WebMercatorQuad/map.html?url=https://example.com/sample.tif",
        "/cog/map.html?url=https://example.com/sample.tif",
        "/conformance?f=html",
    ] {
        let resp = srv
            .client
            .get(format!("{}{disabled_path}", srv.base))
            .header(reqwest::header::ACCEPT, "text/html,*/*;q=0.8")
            .send()
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            reqwest::StatusCode::NOT_FOUND,
            "expected 404 for {disabled_path} with disable_html_ui=true"
        );
    }

    // Core API and health routes remain 200 OK.
    for api_path in ["/healthz", "/openapi.json", "/?f=json", "/conformance"] {
        let resp = srv
            .client
            .get(format!("{}{api_path}", srv.base))
            .send()
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            reqwest::StatusCode::OK,
            "expected 200 for {api_path} with disable_html_ui=true"
        );
    }
}
