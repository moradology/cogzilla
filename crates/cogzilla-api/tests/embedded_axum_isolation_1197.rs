//! Embedded Axum/Tower integration and multi-service policy isolation tests (Part of #1197).
//!
//! Verifies that:
//! 1. [`cogzilla_api::Api`] mounts cleanly alongside host-owned routes and serves
//!    `GET /healthz`, `GET /cog/info`, and `GET /cog/preview.png` against a real GeoTIFF.
//! 2. Two distinct embedded services in the same process enforce independent request
//!    and administration policies (`admin_token`, `disable_html_ui`, `trust_proxy_headers`,
//!    `public_url`, and per-engine catalog state) without cross-talk.
//! 3. When the `tower` feature is enabled, [`cogzilla_api::Api`] satisfies the exact
//!    `axum::Router::fallback_service` trait bounds (including a `!Sync` request body
//!    mirroring `axum::body::Body`) and enforces the same isolation over
//!    `tower_service::Service::poll_ready` + `call`.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use cogzilla_api::{Api, ApiBody, TileEngine};
use cogzilla_tiler::deps::raster::SampleType;
use cogzilla_tiler::deps::tiff::geotiff::{GeoTiffGridSpec, write_geotiff_typed_f64};
use http_body_util::{BodyExt, Full};
use hyper::header::{AUTHORIZATION, CONTENT_TYPE, HOST, VARY};
use hyper::{Method, Request, Response, StatusCode};

static FIXTURE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Minimal RAII GeoTIFF fixture written to the OS temp directory and removed on drop.
struct TempGeoTiff {
    path: PathBuf,
}

impl TempGeoTiff {
    fn create_uint8_wgs84() -> Self {
        let id = FIXTURE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "cogzilla_embedded_isolation_1197_{}_{}.tif",
            std::process::id(),
            id
        ));
        let width = 16u32;
        let height = 16u32;
        let mut pixels = Vec::with_capacity((width * height) as usize);
        for y in 0..height {
            for x in 0..width {
                pixels.push(((x * 16 + y) % 255 + 1) as f64);
            }
        }
        let tif_bytes = write_geotiff_typed_f64(
            &pixels,
            1,
            SampleType::Uint8,
            GeoTiffGridSpec::uncompressed(width, height, [-10.0, 40.0, -9.0, 41.0], 4326, false),
        );
        std::fs::write(&path, tif_bytes.as_ref()).expect("write temp GeoTIFF fixture");
        Self { path }
    }

    fn url(&self) -> String {
        self.path.to_string_lossy().into_owned()
    }
}

impl Drop for TempGeoTiff {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

async fn collect_body(resp: Response<ApiBody>) -> Bytes {
    resp.into_body()
        .collect()
        .await
        .expect("collect response body")
        .to_bytes()
}

fn vary_tokens(resp: &Response<ApiBody>) -> Vec<String> {
    resp.headers()
        .get_all(VARY)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|s| s.split(','))
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect()
}

/// Minimal host router that serves a host-owned `/app/ping` endpoint and falls back to `Api`.
struct DirectEmbeddedRouter {
    fallback: Api,
}

impl DirectEmbeddedRouter {
    fn fallback_service(fallback: Api) -> Self {
        Self { fallback }
    }

    async fn oneshot(&self, req: Request<Full<Bytes>>) -> Response<ApiBody> {
        if req.method() == Method::GET && req.uri().path() == "/app/ping" {
            return Response::builder()
                .status(StatusCode::OK)
                .header(CONTENT_TYPE, "text/plain; charset=utf-8")
                .body(ApiBody::Full(Full::new(Bytes::from_static(b"host-ok"))))
                .expect("build host response");
        }
        self.fallback.handle(req).await
    }
}

fn build_service_a_engine() -> Arc<TileEngine> {
    Arc::new(
        TileEngine::new(4 * 1024 * 1024)
            .with_admin_token(Some("tenant-a-admin-secret".into()))
            .with_disable_html_ui(true)
            .with_trust_proxy_headers(true)
            .with_public_url(None),
    )
}

fn build_service_b_engine() -> Arc<TileEngine> {
    Arc::new(
        TileEngine::new(4 * 1024 * 1024)
            .with_admin_token(Some("tenant-b-admin-secret".into()))
            .with_disable_html_ui(false)
            .with_trust_proxy_headers(false)
            .with_public_url(Some("https://tiles-b.example.com/v1".into())),
    )
}

#[tokio::test]
async fn embedded_api_serves_health_info_and_cog_preview() {
    let fixture = TempGeoTiff::create_uint8_wgs84();
    let url = fixture.url();
    let router = DirectEmbeddedRouter::fallback_service(Api::new(Arc::new(TileEngine::new(
        4 * 1024 * 1024,
    ))));

    // 1. Host-owned route coexists with the mounted Cogzilla fallback service.
    let ping = router
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/app/ping")
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await;
    assert_eq!(ping.status(), StatusCode::OK);
    assert_eq!(collect_body(ping).await, Bytes::from_static(b"host-ok"));

    // 2. Cogzilla health check.
    let health = router
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/healthz")
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await;
    assert_eq!(health.status(), StatusCode::OK);
    assert!(!collect_body(health).await.is_empty());

    // 3. Real COG metadata lookup.
    let info_resp = router
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri(format!("/cog/info?url={url}"))
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await;
    assert_eq!(info_resp.status(), StatusCode::OK);
    let info_json: serde_json::Value =
        serde_json::from_slice(&collect_body(info_resp).await).expect("valid /cog/info JSON");
    assert_eq!(info_json["width"], 16);
    assert_eq!(info_json["height"], 16);

    // 4. Real COG preview PNG render.
    let preview_resp = router
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri(format!("/cog/preview.png?url={url}&max_size=16"))
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await;
    assert_eq!(preview_resp.status(), StatusCode::OK);
    assert_eq!(
        preview_resp
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok()),
        Some("image/png")
    );
    let png = collect_body(preview_resp).await;
    assert!(
        png.starts_with(b"\x89PNG\r\n\x1a\n"),
        "expected PNG magic header, got {} bytes",
        png.len()
    );
}

#[tokio::test]
async fn two_embedded_services_isolate_request_and_admin_policies() {
    let fixture = TempGeoTiff::create_uint8_wgs84();
    let url = fixture.url();

    let engine_a = build_service_a_engine();
    let engine_b = build_service_b_engine();
    let router_a = DirectEmbeddedRouter::fallback_service(Api::from(Arc::clone(&engine_a)));
    let router_b = DirectEmbeddedRouter::fallback_service(Api::from(Arc::clone(&engine_b)));

    // --- 1. Administration policy isolation: distinct admin tokens on POST /admin/clear-cache ---
    let unauth_a = router_a
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/admin/clear-cache")
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await;
    assert_eq!(unauth_a.status(), StatusCode::UNAUTHORIZED);

    let wrong_token_a = router_a
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/admin/clear-cache")
                .header(AUTHORIZATION, "Bearer tenant-b-admin-secret")
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await;
    assert_eq!(
        wrong_token_a.status(),
        StatusCode::UNAUTHORIZED,
        "Service A must reject Service B's admin token"
    );

    let ok_a = router_a
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/admin/clear-cache")
                .header(AUTHORIZATION, "Bearer tenant-a-admin-secret")
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await;
    assert_eq!(ok_a.status(), StatusCode::OK);

    let wrong_token_b = router_b
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/admin/clear-cache")
                .header("x-admin-token", "tenant-a-admin-secret")
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await;
    assert_eq!(
        wrong_token_b.status(),
        StatusCode::UNAUTHORIZED,
        "Service B must reject Service A's admin token"
    );

    let ok_b = router_b
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/admin/clear-cache")
                .header("x-admin-token", "tenant-b-admin-secret")
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await;
    assert_eq!(ok_b.status(), StatusCode::OK);

    // --- 2. Request policy isolation: disable_html_ui (Service A disabled, Service B enabled) ---
    for html_path in ["/", "/docs"] {
        let resp_a = router_a
            .oneshot(
                Request::builder()
                    .method(Method::GET)
                    .uri(html_path)
                    .body(Full::new(Bytes::new()))
                    .unwrap(),
            )
            .await;
        assert_eq!(
            resp_a.status(),
            StatusCode::NOT_FOUND,
            "Service A has disable_html_ui=true so {html_path} must return 404"
        );

        let resp_b = router_b
            .oneshot(
                Request::builder()
                    .method(Method::GET)
                    .uri(html_path)
                    .body(Full::new(Bytes::new()))
                    .unwrap(),
            )
            .await;
        assert_eq!(
            resp_b.status(),
            StatusCode::OK,
            "Service B has disable_html_ui=false so {html_path} must return 200"
        );
    }

    // API/raster routes remain enabled on Service A despite disable_html_ui=true.
    let preview_a = router_a
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri(format!("/cog/preview.png?url={url}&max_size=16"))
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await;
    assert_eq!(preview_a.status(), StatusCode::OK);

    // --- 3. Proxy header & public URL policy isolation on TileJSON ---
    let tilejson_uri = format!("/cog/WebMercatorQuad/tilejson.json?url={url}");
    let tj_a = router_a
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri(&tilejson_uri)
                .header(HOST, "internal.local")
                .header("x-forwarded-host", "tenant-a.example.com")
                .header("x-forwarded-proto", "https")
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await;
    assert_eq!(tj_a.status(), StatusCode::OK);
    let vary_a = vary_tokens(&tj_a);
    assert!(
        vary_a.iter().any(|t| t == "x-forwarded-host"),
        "Service A (trust_proxy_headers=true) should vary on x-forwarded-host: {vary_a:?}"
    );
    let tj_a_json: serde_json::Value =
        serde_json::from_slice(&collect_body(tj_a).await).expect("valid TileJSON A");
    let tile_url_a = tj_a_json["tiles"][0].as_str().expect("tile URL A");
    assert!(
        tile_url_a.starts_with("https://tenant-a.example.com/cog/tiles/"),
        "Service A should honor forwarded proxy headers, got: {tile_url_a}"
    );

    let tj_b = router_b
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri(&tilejson_uri)
                .header(HOST, "internal.local")
                .header("x-forwarded-host", "evil.example.com")
                .header("x-forwarded-proto", "http")
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await;
    assert_eq!(tj_b.status(), StatusCode::OK);
    let vary_b = vary_tokens(&tj_b);
    assert!(
        !vary_b
            .iter()
            .any(|t| t == "host" || t == "x-forwarded-host"),
        "Service B (fixed public_url) should not vary on host/x-forwarded-host: {vary_b:?}"
    );
    let tj_b_json: serde_json::Value =
        serde_json::from_slice(&collect_body(tj_b).await).expect("valid TileJSON B");
    let tile_url_b = tj_b_json["tiles"][0].as_str().expect("tile URL B");
    assert!(
        tile_url_b.starts_with("https://tiles-b.example.com/v1/cog/tiles/"),
        "Service B should use fixed public_url and ignore forged proxy headers, got: {tile_url_b}"
    );
}

#[cfg(feature = "tower")]
mod tower_axum_adapter {
    use super::*;
    use std::cell::Cell;
    use std::convert::Infallible;
    use std::future::poll_fn;
    use std::marker::PhantomData;
    use std::pin::Pin;
    use std::task::{Context, Poll};
    use tower_service::Service;

    /// Request body mirroring `axum::body::Body`: `Send + Unpin + 'static`, but `!Sync`.
    struct NonSyncBody {
        inner: Full<Bytes>,
        _not_sync: PhantomData<Cell<()>>,
    }

    impl NonSyncBody {
        fn empty() -> Self {
            Self {
                inner: Full::new(Bytes::new()),
                _not_sync: PhantomData,
            }
        }
    }

    impl hyper::body::Body for NonSyncBody {
        type Data = Bytes;
        type Error = Infallible;

        fn poll_frame(
            mut self: Pin<&mut Self>,
            cx: &mut Context<'_>,
        ) -> Poll<Option<Result<hyper::body::Frame<Self::Data>, Self::Error>>> {
            Pin::new(&mut self.inner).poll_frame(cx)
        }

        fn is_end_stream(&self) -> bool {
            self.inner.is_end_stream()
        }

        fn size_hint(&self) -> hyper::body::SizeHint {
            self.inner.size_hint()
        }
    }

    /// Minimal Axum-compatible router enforcing the exact `axum::Router::fallback_service`
    /// trait bounds on `S` and `NonSyncBody`, with a `tower::ServiceExt::oneshot`-equivalent
    /// driver (`poll_ready` followed by `call`).
    struct AxumLikeRouter<S> {
        fallback: S,
    }

    impl<S> AxumLikeRouter<S>
    where
        S: Service<Request<NonSyncBody>, Response = Response<ApiBody>, Error = Infallible>
            + Clone
            + Send
            + Sync
            + 'static,
        S::Future: Send + 'static,
    {
        fn fallback_service(fallback: S) -> Self {
            Self { fallback }
        }

        async fn oneshot(&self, req: Request<NonSyncBody>) -> Response<ApiBody> {
            let mut svc = self.fallback.clone();
            poll_fn(|cx| svc.poll_ready(cx))
                .await
                .expect("infallible poll_ready");
            svc.call(req).await.expect("infallible service call")
        }
    }

    #[tokio::test]
    async fn tower_axum_mounted_health_preview_and_multi_service_isolation() {
        let fixture = TempGeoTiff::create_uint8_wgs84();
        let url = fixture.url();

        let router_a = AxumLikeRouter::fallback_service(Api::from(build_service_a_engine()));
        let router_b = AxumLikeRouter::fallback_service(Api::from(build_service_b_engine()));

        // 1. Health check and COG preview through the Tower/Axum fallback service adapter.
        let health = router_a
            .oneshot(
                Request::builder()
                    .method(Method::GET)
                    .uri("/healthz")
                    .body(NonSyncBody::empty())
                    .unwrap(),
            )
            .await;
        assert_eq!(health.status(), StatusCode::OK);

        let preview = router_a
            .oneshot(
                Request::builder()
                    .method(Method::GET)
                    .uri(format!("/cog/preview.png?url={url}&max_size=16"))
                    .body(NonSyncBody::empty())
                    .unwrap(),
            )
            .await;
        assert_eq!(preview.status(), StatusCode::OK);
        let png = collect_body(preview).await;
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));

        // 2. Admin token isolation across the two Tower-mounted services.
        let cross_token = router_a
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/admin/clear-cache")
                    .header(AUTHORIZATION, "Bearer tenant-b-admin-secret")
                    .body(NonSyncBody::empty())
                    .unwrap(),
            )
            .await;
        assert_eq!(cross_token.status(), StatusCode::UNAUTHORIZED);

        let own_token_b = router_b
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/admin/clear-cache")
                    .header(AUTHORIZATION, "Bearer tenant-b-admin-secret")
                    .body(NonSyncBody::empty())
                    .unwrap(),
            )
            .await;
        assert_eq!(own_token_b.status(), StatusCode::OK);

        // 3. Request policy isolation (HTML UI + public_url / proxy headers).
        let docs_a = router_a
            .oneshot(
                Request::builder()
                    .method(Method::GET)
                    .uri("/docs")
                    .body(NonSyncBody::empty())
                    .unwrap(),
            )
            .await;
        assert_eq!(docs_a.status(), StatusCode::NOT_FOUND);

        let docs_b = router_b
            .oneshot(
                Request::builder()
                    .method(Method::GET)
                    .uri("/docs")
                    .body(NonSyncBody::empty())
                    .unwrap(),
            )
            .await;
        assert_eq!(docs_b.status(), StatusCode::OK);

        let tj_uri = format!("/cog/WebMercatorQuad/tilejson.json?url={url}");
        let tj_a = router_a
            .oneshot(
                Request::builder()
                    .method(Method::GET)
                    .uri(&tj_uri)
                    .header(HOST, "internal.local")
                    .header("x-forwarded-host", "tenant-a.example.com")
                    .header("x-forwarded-proto", "https")
                    .body(NonSyncBody::empty())
                    .unwrap(),
            )
            .await;
        assert_eq!(tj_a.status(), StatusCode::OK);
        let tj_a_json: serde_json::Value =
            serde_json::from_slice(&collect_body(tj_a).await).expect("valid TileJSON A");
        assert!(
            tj_a_json["tiles"][0]
                .as_str()
                .unwrap()
                .starts_with("https://tenant-a.example.com/cog/tiles/")
        );

        let tj_b = router_b
            .oneshot(
                Request::builder()
                    .method(Method::GET)
                    .uri(&tj_uri)
                    .header(HOST, "internal.local")
                    .header("x-forwarded-host", "evil.example.com")
                    .header("x-forwarded-proto", "http")
                    .body(NonSyncBody::empty())
                    .unwrap(),
            )
            .await;
        assert_eq!(tj_b.status(), StatusCode::OK);
        let tj_b_json: serde_json::Value =
            serde_json::from_slice(&collect_body(tj_b).await).expect("valid TileJSON B");
        assert!(
            tj_b_json["tiles"][0]
                .as_str()
                .unwrap()
                .starts_with("https://tiles-b.example.com/v1/cog/tiles/")
        );
    }
}
