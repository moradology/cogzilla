//! Embedder-friendly HTTP API facade and optional `tower_service::Service` adapter.
//!
//! [`Api`] wraps an `Arc<TileEngine>` so callers can invoke Cogzilla's HTTP surface
//! directly via [`Api::handle`] or mount it as a fallback service inside any `axum` or
//! `tower` application when the `tower` feature is enabled.

use std::sync::Arc;

use crate::engine::TileEngine;

/// Response body returned by [`Api::handle`] and the `tower` `Service` implementation.
pub type ApiBody = crate::http::RespBody;

/// Embeddable TiTiler-compatible HTTP API facade backed by a shared [`TileEngine`].
#[derive(Clone, Debug)]
pub struct Api {
    engine: Arc<TileEngine>,
}

impl Api {
    /// Wrap a [`TileEngine`] in the embeddable HTTP API facade.
    pub fn new(engine: Arc<TileEngine>) -> Self {
        Self { engine }
    }

    /// Borrow the underlying [`TileEngine`].
    pub fn engine(&self) -> &Arc<TileEngine> {
        &self.engine
    }

    /// Dispatch an HTTP request directly to Cogzilla's router with zero extra overhead.
    pub async fn handle<B>(&self, req: hyper::Request<B>) -> hyper::Response<ApiBody>
    where
        B: hyper::body::Body,
        B::Error: std::fmt::Display,
    {
        let Ok(resp) = crate::http::handle_request(Arc::clone(&self.engine), req).await;
        resp
    }
}

impl From<Arc<TileEngine>> for Api {
    fn from(engine: Arc<TileEngine>) -> Self {
        Self::new(engine)
    }
}

#[cfg(feature = "tower")]
impl<B> tower_service::Service<hyper::Request<B>> for Api
where
    B: hyper::body::Body + Send + 'static,
    B::Data: Send,
    B::Error: std::fmt::Display,
{
    type Response = hyper::Response<ApiBody>;
    type Error = std::convert::Infallible;
    type Future = std::pin::Pin<
        Box<dyn std::future::Future<Output = Result<Self::Response, Self::Error>> + Send>,
    >;

    fn poll_ready(
        &mut self,
        _cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Result<(), Self::Error>> {
        std::task::Poll::Ready(Ok(()))
    }

    fn call(&mut self, req: hyper::Request<B>) -> Self::Future {
        let engine = Arc::clone(&self.engine);
        Box::pin(crate::http::handle_request(engine, req))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytes::Bytes;
    use http_body_util::{BodyExt, Full};
    use hyper::{Method, Request, StatusCode};

    #[tokio::test]
    async fn api_handle_healthz() {
        let engine = Arc::new(TileEngine::new(1024 * 1024));
        let api = Api::new(Arc::clone(&engine));
        assert!(Arc::ptr_eq(api.engine(), &engine));

        let req = Request::builder()
            .method(Method::GET)
            .uri("/healthz")
            .body(Full::new(Bytes::new()))
            .unwrap();
        let resp = api.handle(req).await;
        assert_eq!(resp.status(), StatusCode::OK);

        let body = resp.into_body().collect().await.unwrap().to_bytes();
        assert!(!body.is_empty());
    }

    #[cfg(feature = "tower")]
    #[tokio::test]
    async fn api_tower_service_healthz() {
        use std::future::poll_fn;
        use tower_service::Service;

        let engine = Arc::new(TileEngine::new(1024 * 1024));
        let mut api = Api::from(engine);

        poll_fn(|cx| Service::<Request<Full<Bytes>>>::poll_ready(&mut api, cx))
            .await
            .unwrap();

        let req = Request::builder()
            .method(Method::GET)
            .uri("/healthz")
            .body(Full::new(Bytes::new()))
            .unwrap();
        let fut = api.call(req);
        let resp = fut.await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let body = resp.into_body().collect().await.unwrap().to_bytes();
        assert!(!body.is_empty());
    }

    #[cfg(feature = "tower")]
    #[tokio::test]
    async fn api_tower_service_accepts_non_sync_body() {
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

        // Compile-time check matching `axum::Router::fallback_service` bounds on `S`
        // and `axum::body::Body` bounds on `B` (`Send + Unpin + 'static`, without `Sync`).
        fn assert_tower_service_accepts_non_sync_body<S, B>(_: &S)
        where
            B: hyper::body::Body<Data = Bytes> + Send + Unpin + 'static,
            S: Service<Request<B>, Error = Infallible> + Clone + Send + Sync + 'static,
            S::Future: Send + 'static,
        {
        }

        let engine = Arc::new(TileEngine::new(1024 * 1024));
        let mut api = Api::from(engine);
        assert_tower_service_accepts_non_sync_body::<Api, NonSyncBody>(&api);

        poll_fn(|cx| Service::<Request<NonSyncBody>>::poll_ready(&mut api, cx))
            .await
            .unwrap();

        let req = Request::builder()
            .method(Method::GET)
            .uri("/healthz")
            .body(NonSyncBody::empty())
            .unwrap();
        let resp = api.call(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let body = resp.into_body().collect().await.unwrap().to_bytes();
        assert!(!body.is_empty());
    }

    #[test]
    fn api_clone_from_and_debug_share_engine_handle() {
        let engine = Arc::new(TileEngine::new(1024 * 1024));
        let api1 = Api::from(Arc::clone(&engine));
        let api2 = api1.clone();
        assert!(Arc::ptr_eq(api1.engine(), &engine));
        assert!(Arc::ptr_eq(api2.engine(), &engine));
        assert!(format!("{api1:?}").contains("Api"));
    }

    #[tokio::test]
    async fn api_handle_head_options_404_405_and_request_id_echo() {
        use hyper::header::{ALLOW, CONTENT_LENGTH};

        let api = Api::new(Arc::new(TileEngine::new(1024 * 1024)));

        // HEAD returns empty body with Content-Length and echoes X-Request-Id.
        let head = api
            .handle(
                Request::builder()
                    .method(Method::HEAD)
                    .uri("/healthz")
                    .header("x-request-id", "svc-head-1")
                    .body(Full::new(Bytes::new()))
                    .unwrap(),
            )
            .await;
        assert_eq!(head.status(), StatusCode::OK);
        assert_eq!(head.headers().get("x-request-id").unwrap(), "svc-head-1");
        let cl: usize = head.headers().get(CONTENT_LENGTH).unwrap().to_str().unwrap().parse().unwrap();
        assert!(cl > 0);
        assert!(head.into_body().collect().await.unwrap().to_bytes().is_empty());

        // Unknown route returns 404 Not Found.
        let not_found = api
            .handle(
                Request::builder()
                    .method(Method::GET)
                    .uri("/definitely-not-a-route")
                    .body(Full::new(Bytes::new()))
                    .unwrap(),
            )
            .await;
        assert_eq!(not_found.status(), StatusCode::NOT_FOUND);

        // Disallowed method on a known route returns 405 Method Not Allowed with Allow.
        let not_allowed = api
            .handle(
                Request::builder()
                    .method(Method::DELETE)
                    .uri("/healthz")
                    .body(Full::new(Bytes::new()))
                    .unwrap(),
            )
            .await;
        assert_eq!(not_allowed.status(), StatusCode::METHOD_NOT_ALLOWED);
        assert!(not_allowed.headers().get(ALLOW).is_some());

        // OPTIONS preflight succeeds.
        let options = api
            .handle(
                Request::builder()
                    .method(Method::OPTIONS)
                    .uri("/healthz")
                    .body(Full::new(Bytes::new()))
                    .unwrap(),
            )
            .await;
        assert!(options.status().is_success());
    }

    #[tokio::test]
    async fn api_instances_isolate_engine_policies() {
        use hyper::header::CONTENT_TYPE;

        let html_enabled = Api::new(Arc::new(TileEngine::new(1024 * 1024)));
        let html_disabled = Api::new(Arc::new(TileEngine::new(1024 * 1024).with_disable_html_ui(true)));

        let docs_enabled = html_enabled
            .handle(Request::builder().method(Method::GET).uri("/docs").body(Full::new(Bytes::new())).unwrap())
            .await;
        assert_eq!(docs_enabled.status(), StatusCode::OK);
        assert!(docs_enabled.headers().get(CONTENT_TYPE).unwrap().to_str().unwrap().starts_with("text/html"));

        let docs_disabled = html_disabled
            .handle(Request::builder().method(Method::GET).uri("/docs").body(Full::new(Bytes::new())).unwrap())
            .await;
        assert_eq!(docs_disabled.status(), StatusCode::NOT_FOUND);

        // With HTML UI disabled, ?f=html returns 404 while JSON /conformance stays 200.
        let conf_html_disabled = html_disabled
            .handle(
                Request::builder()
                    .method(Method::GET)
                    .uri("/conformance?f=html")
                    .body(Full::new(Bytes::new()))
                    .unwrap(),
            )
            .await;
        assert_eq!(conf_html_disabled.status(), StatusCode::NOT_FOUND);

        let conf_json_disabled = html_disabled
            .handle(
                Request::builder()
                    .method(Method::GET)
                    .uri("/conformance")
                    .body(Full::new(Bytes::new()))
                    .unwrap(),
            )
            .await;
        assert_eq!(conf_json_disabled.status(), StatusCode::OK);
        assert!(conf_json_disabled.headers().get(CONTENT_TYPE).unwrap().to_str().unwrap().starts_with("application/json"));
    }

    #[cfg(feature = "tower")]
    #[tokio::test]
    async fn api_tower_service_clone_and_policy_isolation() {
        use std::future::poll_fn;
        use tower_service::Service;

        let mut svc_enabled = Api::new(Arc::new(TileEngine::new(1024 * 1024)));
        let mut svc_cloned = svc_enabled.clone();
        let mut svc_disabled = Api::new(Arc::new(TileEngine::new(1024 * 1024).with_disable_html_ui(true)));

        assert!(Arc::ptr_eq(svc_enabled.engine(), svc_cloned.engine()));
        assert!(!Arc::ptr_eq(svc_enabled.engine(), svc_disabled.engine()));

        for svc in [&mut svc_enabled, &mut svc_cloned, &mut svc_disabled] {
            poll_fn(|cx| Service::<Request<Full<Bytes>>>::poll_ready(svc, cx)).await.unwrap();
        }

        let r1 = svc_cloned
            .call(
                Request::builder()
                    .method(Method::GET)
                    .uri("/docs")
                    .header("x-request-id", "tower-enabled")
                    .body(Full::new(Bytes::new()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r1.status(), StatusCode::OK);
        assert_eq!(r1.headers().get("x-request-id").unwrap(), "tower-enabled");

        let r2 = svc_disabled
            .call(
                Request::builder()
                    .method(Method::GET)
                    .uri("/docs")
                    .header("x-request-id", "tower-disabled")
                    .body(Full::new(Bytes::new()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r2.status(), StatusCode::NOT_FOUND);
        assert_eq!(r2.headers().get("x-request-id").unwrap(), "tower-disabled");
    }
}
