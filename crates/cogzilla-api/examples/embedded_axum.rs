//! Mount two independent Cogzilla engines and exercise their routes without a listener.
use std::sync::Arc;

use axum::{
    Router,
    body::Body,
    extract::State,
    http::{Request, StatusCode},
};
use cogzilla_api::{Api as CogzillaApi, TileEngine};
use cogzilla_tiff::geotiff::{GeoTiffGridSpec, write_geotiff_typed_f64};
use cogzilla_tiler::SampleType;
use http_body_util::BodyExt;
use tower::ServiceExt;

fn router(disable_html_ui: bool) -> Router {
    let engine = TileEngine::new(4 << 20).with_disable_html_ui(disable_html_ui);
    Router::new()
        .fallback(
            |State(api): State<CogzillaApi>, request: Request<Body>| async move {
                api.handle(request).await
            },
        )
        .with_state(CogzillaApi::new(Arc::new(engine)))
}

fn get(uri: &str) -> Request<Body> {
    Request::get(uri).body(Body::empty()).unwrap()
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let app = router(false);
    let private = router(true);
    assert_eq!(
        app.clone().oneshot(get("/healthz")).await?.status(),
        StatusCode::OK
    );
    assert_eq!(
        app.clone().oneshot(get("/docs")).await?.status(),
        StatusCode::OK
    );
    assert_eq!(
        private.oneshot(get("/docs")).await?.status(),
        StatusCode::NOT_FOUND
    );

    let dir = tempfile::tempdir()?;
    let path = dir.path().join("scene.tif");
    let grid = GeoTiffGridSpec::uncompressed(16, 16, [-10., 40., -9., 41.], 4326, false);
    std::fs::write(
        &path,
        write_geotiff_typed_f64(&[42.; 256], 1, SampleType::Uint8, grid),
    )?;
    let uri = format!(
        "/cog/tiles/WebMercatorQuad/10/484/385.png?url={}",
        cogzilla_tiler::text::percent_encode_component(&path.to_string_lossy())
    );
    let response = app.oneshot(get(&uri)).await?;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()["content-type"], "image/png");
    let bytes = response.into_body().collect().await?.to_bytes();
    assert!(bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
    println!(
        "GET /healthz returned 200 and the tile route returned a {}-byte PNG",
        bytes.len()
    );
    Ok(())
}
