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
}
