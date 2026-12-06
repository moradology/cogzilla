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
mod tests;
