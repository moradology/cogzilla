//! Self-contained `cogzilla-api` embedded service example:
//! constructs an in-process [`cogzilla_api::Api`] backed by a local/in-memory [`TileEngine`]
//! and dispatches a `GET /healthz` request cleanly without opening a network socket.
//!
//! Compiles and runs under both default features (`gpu`, `pgstac`, `avif-encode`, `jxl-encode`)
//! and `--no-default-features`.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_api::{Api, TileEngine};
use http_body_util::{BodyExt, Empty};
use hyper::{Method, Request, StatusCode};

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 16 MiB in-memory block cache; no network listener or external database required.
    let engine = Arc::new(TileEngine::new(16 * 1024 * 1024));
    let api = Api::new(engine);

    let req = Request::builder()
        .method(Method::GET)
        .uri("/healthz")
        .body(Empty::<Bytes>::new())?;

    let resp = api.handle(req).await;
    let status = resp.status();
    let body = resp.into_body().collect().await?.to_bytes();
    let body_text = String::from_utf8_lossy(&body);

    println!(
        "GET /healthz -> {status} ({} bytes): {body_text}",
        body.len()
    );
    assert_eq!(status, StatusCode::OK);

    Ok(())
}
