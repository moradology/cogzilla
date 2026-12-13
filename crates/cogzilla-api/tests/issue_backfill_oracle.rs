//! Ignored differential oracle cases surfacing #2838 and #2839 (`cogzilla-api`).

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_api::{Api, TileEngine};
use cogzilla_tiff::geotiff::encode_geotiff_f32;
use http_body_util::Full;
use hyper::header::{ACCEPT, ACCEPT_ENCODING, CONTENT_TYPE, ETAG, IF_NONE_MATCH};
use hyper::{Method, Request, StatusCode};

struct TempCog(std::path::PathBuf);

impl TempCog {
    fn new(tag: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "cogzilla_api_oracle_{tag}_{}.tif",
            std::process::id()
        ));
        let raw: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let tif = encode_geotiff_f32(2, 2, &raw, [-10.0, -10.0, 10.0, 10.0], 4326, false);
        std::fs::write(&path, tif.as_ref()).unwrap();
        Self(path)
    }
}

impl Drop for TempCog {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[tokio::test]
#[ignore = "tracks #2838: OGC Coverages Accept uses raw substring matching and ignores q=0 exclusions"]
async fn coverages_accept_respects_q_zero_exclusion_2838() {
    let cog = TempCog::new("2838_accept");
    let url = cog.0.to_string_lossy();
    let api = Api::new(Arc::new(TileEngine::new(8 * 1024 * 1024)));
    let req = Request::builder()
        .method(Method::GET)
        .uri(format!("/cog/coverage?url={url}&bbox=-10,-10,10,10"))
        .header("host", "localhost:8080")
        .header(ACCEPT, "image/tiff;q=0, image/png")
        .body(Full::new(Bytes::new()))
        .unwrap();
    let resp = api.handle(req).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let ct = resp
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(
        ct.contains("image/png"),
        "Accept: image/tiff;q=0, image/png must serve image/png, got Content-Type: {ct:?}"
    );
}

#[tokio::test]
#[ignore = "tracks #2838: OGC Coverages Accept substring match falsely treats image/apng as image/png"]
async fn coverages_accept_does_not_match_apng_as_png_2838() {
    let cog = TempCog::new("2838_apng");
    let url = cog.0.to_string_lossy();
    let api = Api::new(Arc::new(TileEngine::new(8 * 1024 * 1024)));
    let req = Request::builder()
        .method(Method::GET)
        .uri(format!("/cog/coverage?url={url}&bbox=-10,-10,10,10"))
        .header("host", "localhost:8080")
        .header(ACCEPT, "image/apng")
        .body(Full::new(Bytes::new()))
        .unwrap();
    let resp = api.handle(req).await;
    let status = resp.status();
    let ct = resp
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(
        status == http::StatusCode::NOT_ACCEPTABLE
            || (status == http::StatusCode::OK && ct.contains("image/tiff")),
        "Accept: image/apng must either return 406 or default to 200 image/tiff, got status={status} ct={ct:?}"
    );
}

#[tokio::test]
#[ignore = "tracks #2839: HTTP compression serves identity even when Accept-Encoding forbids identity;q=0"]
async fn accept_encoding_forbidding_all_returns_406_2839() {
    let api = Api::new(Arc::new(TileEngine::new(8 * 1024 * 1024)));
    let req = Request::builder()
        .method(Method::GET)
        .uri("/colorMaps")
        .header("host", "localhost:8080")
        .header(ACCEPT_ENCODING, "identity;q=0, gzip;q=0, br;q=0")
        .body(Full::new(Bytes::new()))
        .unwrap();
    let resp = api.handle(req).await;
    assert_eq!(
        resp.status(),
        StatusCode::NOT_ACCEPTABLE,
        "Accept-Encoding: identity;q=0, gzip;q=0, br;q=0 must return 406 Not Acceptable, got {}",
        resp.status()
    );
}

#[tokio::test]
#[ignore = "tracks #2839: repeated If-None-Match headers only check the first header line"]
async fn repeated_if_none_match_headers_return_304_2839() {
    let api = Api::new(Arc::new(TileEngine::new(8 * 1024 * 1024)));
    let first = Request::builder()
        .method(Method::GET)
        .uri("/colorMaps")
        .header("host", "localhost:8080")
        .body(Full::new(Bytes::new()))
        .unwrap();
    let first_resp = api.handle(first).await;
    assert_eq!(first_resp.status(), StatusCode::OK);
    let etag = first_resp
        .headers()
        .get(ETAG)
        .expect("/colorMaps must emit ETag")
        .to_str()
        .unwrap()
        .to_string();

    let second = Request::builder()
        .method(Method::GET)
        .uri("/colorMaps")
        .header("host", "localhost:8080")
        .header(IF_NONE_MATCH, "\"other-etag\"")
        .header(IF_NONE_MATCH, etag.as_str())
        .body(Full::new(Bytes::new()))
        .unwrap();
    let second_resp = api.handle(second).await;
    assert_eq!(
        second_resp.status(),
        StatusCode::NOT_MODIFIED,
        "matching ETag in second If-None-Match header line must return 304, got {}",
        second_resp.status()
    );
}
