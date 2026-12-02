//! Integration test suite verifying consistent `ErrorKind` -> HTTP status code and
//! structured JSON error-body mapping across `cogzilla-api` (Part of #976).
//!
//! Covers:
//! 1. End-to-end `Api::handle` HTTP error mapping (no live sockets):
//!    - `InvalidInput` -> `400 Bad Request`
//!    - `Forbidden` (allowlist refusal, remote + local + Zarr, with credential/token redaction) -> `403 Forbidden`
//!    - `NotFound` (missing dataset, unknown TMS, unknown route, unknown catalog, missing Zarr) -> `404 Not Found`
//!    - `Unsupported` (unsupported format/algorithm/CRS -> `400`, unsupported TIFF compression / Zarr codec -> `501`)
//!    - `LimitExceeded` (oversized tile scale -> `400`, oversized POST body -> `413 Payload Too Large`)
//!    - `MethodNotAllowed` (wrong HTTP method on GET-only / POST-only routes) -> `405 Method Not Allowed` with `Allow`
//! 2. Cross-crate `ErrorKind` alignment matrix across `cogzilla-io`, `cogzilla-tiler`,
//!    `cogzilla-zarr`, `cogzilla-catalog`, `cogzilla-zonal`, `cogzilla-tms`, `cogzilla-pmtiles`,
//!    and (when the `pgstac` feature is enabled) `cogzilla-pgstac`.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use cogzilla_api::{Api, ApiBody, EngineError, TileEngine};
use cogzilla_tiler::deps::catalog::CatalogError;
use cogzilla_tiler::deps::codec::CodecError;
use cogzilla_tiler::deps::io::{CogStore, ErrorKind as IoErrorKind, IoError, UrlAllowlist};
use cogzilla_tiler::deps::pmtiles::{Compression as PmTilesCompression, ErrorKind as PmTilesErrorKind, PmTilesError};
use cogzilla_tiler::deps::proj::ProjError;
use cogzilla_tiler::deps::raster::SampleType;
use cogzilla_tiler::deps::tiff::TiffError;
use cogzilla_tiler::deps::tiff::geotiff::{GeoTiffGridSpec, write_geotiff_typed_f64};
use cogzilla_tiler::deps::tms::{ErrorKind as TmsErrorKind, TmsError};
use cogzilla_tiler::deps::zarr::{ZarrError, ZarrErrorKind};
use cogzilla_tiler::deps::zonal::{ErrorKind as ZonalErrorKind, ZonalError};
use cogzilla_tiler::{ErrorKind as TilerErrorKind, TilerError};
use http_body_util::{BodyExt, Full};
use hyper::header::{ALLOW, CONTENT_TYPE};
use hyper::{HeaderMap, Method, Request, Response, StatusCode};

static FIXTURE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Minimal RAII GeoTIFF fixture written to the OS temp directory and removed on drop.
struct TempGeoTiff {
    path: PathBuf,
}

impl TempGeoTiff {
    fn create_uint8_wgs84() -> Self {
        let tif_bytes = Self::build_uint8_wgs84_bytes();
        Self::write_bytes("valid", tif_bytes.as_ref())
    }

    /// Creates a valid GeoTIFF whose TIFF Compression tag (259) is patched to `34712` (JPEG2000),
    /// triggering `TiffError::UnsupportedCompression(34712)` -> `501 Not Implemented` on read.
    fn create_unsupported_compression_j2k() -> Self {
        let mut bytes = Self::build_uint8_wgs84_bytes().to_vec();
        patch_tiff_compression_tag(&mut bytes, 34712);
        Self::write_bytes("unsupported_j2k", &bytes)
    }

    fn build_uint8_wgs84_bytes() -> Bytes {
        let width = 16u32;
        let height = 16u32;
        let mut pixels = Vec::with_capacity((width * height) as usize);
        for y in 0..height {
            for x in 0..width {
                pixels.push(((x * 16 + y) % 255 + 1) as f64);
            }
        }
        write_geotiff_typed_f64(
            &pixels,
            1,
            SampleType::Uint8,
            GeoTiffGridSpec::uncompressed(width, height, [-10.0, 40.0, -9.0, 41.0], 4326, false),
        )
    }

    fn write_bytes(label: &str, bytes: &[u8]) -> Self {
        let id = FIXTURE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "cogzilla_error_mapping_976_{label}_{}_{}.tif",
            std::process::id(),
            id
        ));
        std::fs::write(&path, bytes).expect("write temp GeoTIFF fixture");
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

/// Patch the TIFF Compression tag (259) in a little-endian classic TIFF buffer.
fn patch_tiff_compression_tag(bytes: &mut [u8], new_compression: u16) {
    assert!(bytes.len() >= 16 && &bytes[0..2] == b"II" && u16::from_le_bytes([bytes[2], bytes[3]]) == 42);
    let ifd_offset = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    let entry_count = u16::from_le_bytes([bytes[ifd_offset], bytes[ifd_offset + 1]]) as usize;
    let mut patched = false;
    for i in 0..entry_count {
        let pos = ifd_offset + 2 + i * 12;
        let tag = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
        if tag == 259 {
            let val_bytes = new_compression.to_le_bytes();
            bytes[pos + 8] = val_bytes[0];
            bytes[pos + 9] = val_bytes[1];
            patched = true;
            break;
        }
    }
    assert!(patched, "expected Compression tag (259) in generated GeoTIFF IFD");
}

/// Minimal RAII temp directory fixture for Zarr stores.
struct TempDirFixture {
    path: PathBuf,
}

impl TempDirFixture {
    fn create_zarr_v2_unsupported_codec() -> Self {
        let id = FIXTURE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "cogzilla_error_mapping_976_zarr_{}_{}",
            std::process::id(),
            id
        ));
        std::fs::create_dir_all(path.join("var")).expect("create zarr var dir");
        std::fs::create_dir_all(path.join("x")).expect("create zarr x dir");
        std::fs::create_dir_all(path.join("y")).expect("create zarr y dir");

        std::fs::write(path.join(".zgroup"), r#"{"zarr_format":2}"#).expect("write .zgroup");
        std::fs::write(path.join(".zattrs"), r#"{}"#).expect("write root .zattrs");

        // 1D coordinate arrays (uncompressed f64).
        let x_coords: Vec<u8> = [-10.0f64, -9.5, -9.0, -8.5]
            .into_iter()
            .flat_map(f64::to_le_bytes)
            .collect();
        let y_coords: Vec<u8> = [41.5f64, 41.0, 40.5, 40.0]
            .into_iter()
            .flat_map(f64::to_le_bytes)
            .collect();

        std::fs::write(
            path.join("x/.zarray"),
            r#"{"zarr_format":2,"shape":[4],"chunks":[4],"dtype":"<f8","compressor":null,"fill_value":null,"order":"C","filters":null}"#,
        )
        .expect("write x/.zarray");
        std::fs::write(path.join("x/.zattrs"), r#"{"_ARRAY_DIMENSIONS":["x"]}"#).expect("write x/.zattrs");
        std::fs::write(path.join("x/0"), &x_coords).expect("write x/0");

        std::fs::write(
            path.join("y/.zarray"),
            r#"{"zarr_format":2,"shape":[4],"chunks":[4],"dtype":"<f8","compressor":null,"fill_value":null,"order":"C","filters":null}"#,
        )
        .expect("write y/.zarray");
        std::fs::write(path.join("y/.zattrs"), r#"{"_ARRAY_DIMENSIONS":["y"]}"#).expect("write y/.zattrs");
        std::fs::write(path.join("y/0"), &y_coords).expect("write y/0");

        // 2D data variable with an unsupported compressor codec.
        std::fs::write(
            path.join("var/.zarray"),
            r#"{"zarr_format":2,"shape":[4,4],"chunks":[4,4],"dtype":"<f4","compressor":{"id":"unsupported_codec_976"},"fill_value":0.0,"order":"C","filters":null}"#,
        )
        .expect("write var/.zarray");
        std::fs::write(path.join("var/.zattrs"), r#"{"_ARRAY_DIMENSIONS":["y","x"]}"#).expect("write var/.zattrs");
        std::fs::write(path.join("var/0.0"), vec![0u8; 64]).expect("write var/0.0");

        Self { path }
    }

    fn url(&self) -> String {
        self.path.to_string_lossy().into_owned()
    }
}

impl Drop for TempDirFixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn default_api() -> Api {
    Api::new(Arc::new(TileEngine::new(4 * 1024 * 1024)))
}

async fn send_json_error(
    api: &Api,
    method: Method,
    uri: &str,
    body: Bytes,
) -> (StatusCode, HeaderMap, serde_json::Value) {
    let req = Request::builder()
        .method(method)
        .uri(uri)
        .body(Full::new(body))
        .expect("build request");
    let resp: Response<ApiBody> = api.handle(req).await;
    let status = resp.status();
    let headers = resp.headers().clone();
    let content_type = headers
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(
        content_type.starts_with("application/json"),
        "expected JSON error Content-Type for {uri}, got {content_type:?} (status {status})"
    );
    let raw = resp
        .into_body()
        .collect()
        .await
        .expect("collect response body")
        .to_bytes();
    let json: serde_json::Value = serde_json::from_slice(&raw).unwrap_or_else(|e| {
        panic!(
            "expected valid JSON error body for {uri} (status {status}), parse error {e}, body={:?}",
            String::from_utf8_lossy(&raw)
        )
    });
    let detail = json
        .get("detail")
        .unwrap_or_else(|| panic!("expected 'detail' field in error JSON for {uri}, got {json}"));
    match detail {
        serde_json::Value::String(s) => assert!(
            !s.trim().is_empty(),
            "expected non-empty string 'detail' message for {uri}, got {json}"
        ),
        serde_json::Value::Array(items) => {
            assert!(
                !items.is_empty(),
                "expected non-empty array 'detail' for {uri}, got {json}"
            );
            for item in items {
                let msg = item
                    .get("msg")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or_else(|| panic!("expected 'msg' string in validation item for {uri}, got {json}"));
                assert!(
                    !msg.trim().is_empty(),
                    "expected non-empty 'msg' in validation item for {uri}, got {json}"
                );
            }
        }
        other => panic!("expected string or validation-array 'detail' for {uri}, got {other}"),
    }
    (status, headers, json)
}

fn percent_encode_query_val(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for b in raw.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

// ============================================================================
// 1. End-to-end `Api::handle` HTTP error mapping tests
// ============================================================================

#[tokio::test]
async fn invalid_input_maps_to_400_bad_request() {
    let fixture = TempGeoTiff::create_uint8_wgs84();
    let url = percent_encode_query_val(&fixture.url());
    let api = default_api();

    // Domain/route-level invalid inputs map to 400 Bad Request with string `detail`.
    let bad_request_cases = [
        ("missing url param", "/cog/info".to_string()),
        (
            "invalid bbox numbers",
            format!("/cog/bbox/bad,40,-9,41.png?url={url}"),
        ),
        (
            "reversed bbox min > max",
            format!("/cog/bbox/-9,41,-10,40.png?url={url}"),
        ),
        (
            "non-numeric point coords",
            format!("/cog/point/not_lon,40.5?url={url}"),
        ),
    ];

    for (label, uri) in bad_request_cases {
        let (status, _headers, body) = send_json_error(&api, Method::GET, &uri, Bytes::new()).await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "{label}: expected 400 Bad Request, got {status} with body {body}"
        );
    }

    // TiTiler/FastAPI query-parameter validation errors map to 422 Unprocessable Entity
    // with structured `{"detail": [{"loc": ..., "msg": ..., "type": ...}]}`.
    let validation_cases = [
        ("malformed bidx", format!("/cog/preview.png?url={url}&bidx=not_a_number")),
        ("malformed rescale", format!("/cog/preview.png?url={url}&rescale=not_a_range")),
        (
            "inverted zoom bounds",
            format!("/cog/WebMercatorQuad/tilejson.json?url={url}&minzoom=14&maxzoom=4"),
        ),
        (
            "invalid dst_crs string",
            format!("/cog/preview.png?url={url}&dst_crs=EPSG:not_a_crs"),
        ),
    ];

    for (label, uri) in validation_cases {
        let (status, _headers, body) = send_json_error(&api, Method::GET, &uri, Bytes::new()).await;
        assert_eq!(
            status,
            StatusCode::UNPROCESSABLE_ENTITY,
            "{label}: expected 422 Unprocessable Entity, got {status} with body {body}"
        );
        assert!(
            body["detail"].is_array(),
            "{label}: expected FastAPI validation error array in 'detail', got {body}"
        );
    }
}

#[tokio::test]
async fn forbidden_allowlist_maps_to_403_and_redacts_credentials() {
    let fixture = TempGeoTiff::create_uint8_wgs84();
    let allowlist = UrlAllowlist::new(vec!["https://allowed.example.com/public/".into()], false);
    let store = CogStore::new(4 * 1024 * 1024).with_allowlist(allowlist);
    let api = Api::new(Arc::new(TileEngine::with_store(Arc::new(store))));

    // 1. Disallowed remote COG URL with embedded credentials + signed query token.
    let secret_user = "alice_secret_user";
    let secret_pass = "super_secret_password_976";
    let secret_sig = "deadbeef_amz_sig_976";
    let secret_tok = "tok_private_976";
    let disallowed_remote = format!(
        "https://{secret_user}:{secret_pass}@blocked.example.com/private/scene.tif?X-Amz-Signature={secret_sig}&token={secret_tok}"
    );
    let uri = format!("/cog/info?url={}", percent_encode_query_val(&disallowed_remote));
    let (status, _headers, body) = send_json_error(&api, Method::GET, &uri, Bytes::new()).await;
    assert_eq!(status, StatusCode::FORBIDDEN, "disallowed remote COG must return 403, body={body}");
    let detail = body["detail"].as_str().unwrap();
    for secret in [secret_user, secret_pass, secret_sig, secret_tok] {
        assert!(
            !detail.contains(secret),
            "403 error detail leaked secret {secret:?}: {detail}"
        );
    }

    // 2. Disallowed local filesystem path under remote-only allowlist.
    let local_uri = format!("/cog/info?url={}", percent_encode_query_val(&fixture.url()));
    let (status, _headers, body) = send_json_error(&api, Method::GET, &local_uri, Bytes::new()).await;
    assert_eq!(status, StatusCode::FORBIDDEN, "disallowed local path must return 403, body={body}");

    // 3. Disallowed remote Zarr URL with embedded credentials + signed query token.
    let disallowed_zarr = format!(
        "https://{secret_user}:{secret_pass}@blocked.example.com/private/cube.zarr?X-Amz-Signature={secret_sig}&token={secret_tok}"
    );
    let zarr_uri = format!("/zarr/info?url={}", percent_encode_query_val(&disallowed_zarr));
    let (status, _headers, body) = send_json_error(&api, Method::GET, &zarr_uri, Bytes::new()).await;
    assert_eq!(status, StatusCode::FORBIDDEN, "disallowed remote Zarr must return 403, body={body}");
    let zarr_detail = body["detail"].as_str().unwrap();
    for secret in [secret_user, secret_pass, secret_sig, secret_tok] {
        assert!(
            !zarr_detail.contains(secret),
            "Zarr 403 error detail leaked secret {secret:?}: {zarr_detail}"
        );
    }
}

#[tokio::test]
async fn not_found_maps_to_404_not_found() {
    let fixture = TempGeoTiff::create_uint8_wgs84();
    let valid_url = percent_encode_query_val(&fixture.url());
    let missing_tif = percent_encode_query_val(
        &std::env::temp_dir()
            .join(format!("cogzilla_missing_dataset_976_{}.tif", std::process::id()))
            .to_string_lossy(),
    );
    let missing_zarr = percent_encode_query_val(
        &std::env::temp_dir()
            .join(format!("cogzilla_missing_zarr_976_{}.zarr", std::process::id()))
            .to_string_lossy(),
    );
    let api = default_api();

    let cases = [
        ("missing COG dataset", format!("/cog/info?url={missing_tif}")),
        ("unknown TMS metadata", "/tileMatrixSets/NoSuchTms976".to_string()),
        ("unknown route", "/does-not-exist-976".to_string()),
        (
            "unknown named mosaic catalog",
            "/mosaic/nonexistent_catalog_976/info".to_string(),
        ),
        ("missing Zarr store", format!("/zarr/info?url={missing_zarr}")),
        (
            "missing tile on unknown TMS tilejson",
            format!("/cog/NoSuchTms976/tilejson.json?url={valid_url}"),
        ),
    ];

    for (label, uri) in cases {
        let (status, _headers, body) = send_json_error(&api, Method::GET, &uri, Bytes::new()).await;
        assert!(
            status == StatusCode::NOT_FOUND || status == StatusCode::UNPROCESSABLE_ENTITY,
            "{label}: expected 404 Not Found (or 422 for validated TMS path), got {status} with body {body}"
        );
        if label != "missing tile on unknown TMS tilejson" {
            assert_eq!(
                status,
                StatusCode::NOT_FOUND,
                "{label}: expected 404 Not Found, got {status} with body {body}"
            );
        }
    }
}

#[tokio::test]
async fn unsupported_maps_to_400_or_501_per_contract() {
    let valid_fixture = TempGeoTiff::create_uint8_wgs84();
    let valid_url = percent_encode_query_val(&valid_fixture.url());
    let unsupported_tif = TempGeoTiff::create_unsupported_compression_j2k();
    let unsupported_tif_url = percent_encode_query_val(&unsupported_tif.url());
    let unsupported_zarr = TempDirFixture::create_zarr_v2_unsupported_codec();
    let unsupported_zarr_url = percent_encode_query_val(&unsupported_zarr.url());
    let api = default_api();

    // Client-supplied unsupported parameters -> 400 Bad Request (or 422 for FastAPI query validation).
    for (label, uri, expected) in [
        ("unsupported output format", format!("/cog/preview.bmp?url={valid_url}"), StatusCode::BAD_REQUEST),
        (
            "unsupported algorithm",
            format!("/cog/preview.png?url={valid_url}&algorithm=unknown_algo_976"),
            StatusCode::UNPROCESSABLE_ENTITY,
        ),
        (
            "unsupported CRS code",
            format!("/cog/preview.png?url={valid_url}&dst_crs=EPSG:999999"),
            StatusCode::UNPROCESSABLE_ENTITY,
        ),
    ] {
        let (status, _headers, body) = send_json_error(&api, Method::GET, &uri, Bytes::new()).await;
        assert_eq!(
            status,
            expected,
            "{label}: expected {expected}, got {status} with body {body}"
        );
    }

    // Unsupported TIFF compression (JPEG2000 = 34712) -> 501 Not Implemented.
    let (status, _headers, body) = send_json_error(
        &api,
        Method::GET,
        &format!("/cog/preview.png?url={unsupported_tif_url}"),
        Bytes::new(),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::NOT_IMPLEMENTED,
        "unsupported TIFF compression must return 501 Not Implemented, body={body}"
    );

    // Unknown Zarr v2 compressor id in `.zarray` metadata -> 501 Not Implemented
    // (`UnsupportedCodecId`): the store is well formed, this build lacks the codec.
    let (status, _headers, body) = send_json_error(
        &api,
        Method::GET,
        &format!("/zarr/preview.png?url={unsupported_zarr_url}&variable=var"),
        Bytes::new(),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::NOT_IMPLEMENTED,
        "unknown Zarr v2 compressor id must return 501 Not Implemented, body={body}"
    );
}

#[tokio::test]
async fn limit_exceeded_maps_to_400_or_413_payload_too_large() {
    let fixture = TempGeoTiff::create_uint8_wgs84();
    let url = percent_encode_query_val(&fixture.url());
    let api = default_api();

    // 1. Oversized tile scale (`@99x` exceeds configured max tile size) -> 400 Bad Request.
    let (status, _headers, body) = send_json_error(
        &api,
        Method::GET,
        &format!("/cog/tiles/WebMercatorQuad/0/0/0@99x.png?url={url}"),
        Bytes::new(),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "oversized tile scale must return 400 Bad Request, body={body}"
    );

    // 2. Oversized POST body (> 16 MiB `MAX_POST_BODY_BYTES`) -> 413 Payload Too Large.
    let oversized_body = Bytes::from(vec![b' '; 16 * 1024 * 1024 + 1024]);
    let (status, _headers, body) = send_json_error(
        &api,
        Method::POST,
        &format!("/cog/feature?url={url}"),
        oversized_body,
    )
    .await;
    assert_eq!(
        status,
        StatusCode::PAYLOAD_TOO_LARGE,
        "oversized POST body must return 413 Payload Too Large, body={body}"
    );

    // 3. `IoError::LimitExceeded` and `EngineError::PayloadTooLarge` classify as `LimitExceeded`.
    let io_limit = IoError::LimitExceeded {
        what: "source blocks per operation",
        limit: 512,
        actual: 513,
    };
    assert_eq!(io_limit.kind(), IoErrorKind::LimitExceeded);
    assert_eq!(EngineError::Io(io_limit).kind(), TilerErrorKind::LimitExceeded);
    assert_eq!(
        EngineError::PayloadTooLarge("exceeded pixel budget".into()).kind(),
        TilerErrorKind::LimitExceeded
    );
}

#[tokio::test]
async fn method_not_allowed_maps_to_405_with_allow_header() {
    let fixture = TempGeoTiff::create_uint8_wgs84();
    let url = percent_encode_query_val(&fixture.url());
    let api = default_api();

    let cases = [
        ("POST on GET-only /healthz", Method::POST, "/healthz".to_string(), "GET"),
        (
            "POST on GET-only /cog/info",
            Method::POST,
            format!("/cog/info?url={url}"),
            "GET",
        ),
        (
            "DELETE on GET-only tile route",
            Method::DELETE,
            format!("/cog/tiles/WebMercatorQuad/0/0/0.png?url={url}"),
            "GET",
        ),
        (
            "GET on POST-only /cog/feature",
            Method::GET,
            format!("/cog/feature?url={url}"),
            "POST",
        ),
        (
            "POST on GET-only /tileMatrixSets",
            Method::POST,
            "/tileMatrixSets".to_string(),
            "GET",
        ),
    ];

    for (label, method, uri, expected_allow_token) in cases {
        let (status, headers, body) = send_json_error(&api, method, &uri, Bytes::new()).await;
        assert_eq!(
            status,
            StatusCode::METHOD_NOT_ALLOWED,
            "{label}: expected 405 Method Not Allowed, got {status} with body {body}"
        );
        let allow = headers
            .get(ALLOW)
            .and_then(|v| v.to_str().ok())
            .unwrap_or_else(|| panic!("{label}: 405 response missing Allow header"));
        assert!(
            allow.contains(expected_allow_token),
            "{label}: expected Allow header to contain {expected_allow_token:?}, got {allow:?}"
        );
    }
}

// ============================================================================
// 2. Cross-crate `ErrorKind` alignment matrix test
// ============================================================================

/// Canonical semantic error-kind taxonomy shared across all Cogzilla library crates (#976).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SemanticKind {
    InvalidInput,
    NotFound,
    OutOfBounds,
    Forbidden,
    Unsupported,
    LimitExceeded,
    Upstream,
    Timeout,
    Corrupt,
    Io,
    Internal,
}

fn from_io_kind(k: IoErrorKind) -> SemanticKind {
    match k {
        IoErrorKind::InvalidInput => SemanticKind::InvalidInput,
        IoErrorKind::NotFound => SemanticKind::NotFound,
        IoErrorKind::OutOfBounds => SemanticKind::OutOfBounds,
        IoErrorKind::Forbidden => SemanticKind::Forbidden,
        IoErrorKind::Unsupported => SemanticKind::Unsupported,
        IoErrorKind::LimitExceeded => SemanticKind::LimitExceeded,
        IoErrorKind::Upstream => SemanticKind::Upstream,
        IoErrorKind::Timeout => SemanticKind::Timeout,
        IoErrorKind::Corrupt => SemanticKind::Corrupt,
        IoErrorKind::Io => SemanticKind::Io,
        IoErrorKind::Internal => SemanticKind::Internal,
        _ => panic!("unhandled IoErrorKind variant: {k:?}"),
    }
}

fn from_zarr_kind(k: ZarrErrorKind) -> SemanticKind {
    match k {
        ZarrErrorKind::InvalidInput => SemanticKind::InvalidInput,
        ZarrErrorKind::NotFound => SemanticKind::NotFound,
        ZarrErrorKind::OutOfBounds => SemanticKind::OutOfBounds,
        ZarrErrorKind::Forbidden => SemanticKind::Forbidden,
        ZarrErrorKind::Unsupported => SemanticKind::Unsupported,
        ZarrErrorKind::LimitExceeded => SemanticKind::LimitExceeded,
        ZarrErrorKind::Upstream => SemanticKind::Upstream,
        ZarrErrorKind::Timeout => SemanticKind::Timeout,
        ZarrErrorKind::Corrupt => SemanticKind::Corrupt,
        ZarrErrorKind::Io => SemanticKind::Io,
        ZarrErrorKind::Internal => SemanticKind::Internal,
        _ => panic!("unhandled ZarrErrorKind variant: {k:?}"),
    }
}

fn from_tms_kind(k: TmsErrorKind) -> SemanticKind {
    match k {
        TmsErrorKind::InvalidInput => SemanticKind::InvalidInput,
        TmsErrorKind::NotFound => SemanticKind::NotFound,
        TmsErrorKind::OutOfBounds => SemanticKind::OutOfBounds,
        TmsErrorKind::Forbidden => SemanticKind::Forbidden,
        TmsErrorKind::Unsupported => SemanticKind::Unsupported,
        TmsErrorKind::LimitExceeded => SemanticKind::LimitExceeded,
        TmsErrorKind::Upstream => SemanticKind::Upstream,
        TmsErrorKind::Timeout => SemanticKind::Timeout,
        TmsErrorKind::Corrupt => SemanticKind::Corrupt,
        TmsErrorKind::Io => SemanticKind::Io,
        TmsErrorKind::Internal => SemanticKind::Internal,
        _ => panic!("unhandled TmsErrorKind variant: {k:?}"),
    }
}

fn from_pmtiles_kind(k: PmTilesErrorKind) -> SemanticKind {
    match k {
        PmTilesErrorKind::InvalidInput => SemanticKind::InvalidInput,
        PmTilesErrorKind::NotFound => SemanticKind::NotFound,
        PmTilesErrorKind::OutOfBounds => SemanticKind::OutOfBounds,
        PmTilesErrorKind::Forbidden => SemanticKind::Forbidden,
        PmTilesErrorKind::Unsupported => SemanticKind::Unsupported,
        PmTilesErrorKind::LimitExceeded => SemanticKind::LimitExceeded,
        PmTilesErrorKind::Upstream => SemanticKind::Upstream,
        PmTilesErrorKind::Timeout => SemanticKind::Timeout,
        PmTilesErrorKind::Corrupt => SemanticKind::Corrupt,
        PmTilesErrorKind::Io => SemanticKind::Io,
        PmTilesErrorKind::Internal => SemanticKind::Internal,
        _ => panic!("unhandled PmTilesErrorKind variant: {k:?}"),
    }
}

#[cfg(feature = "pgstac")]
fn from_pgstac_kind(k: cogzilla_pgstac::ErrorKind) -> SemanticKind {
    use cogzilla_pgstac::ErrorKind as PgKind;
    match k {
        PgKind::InvalidInput => SemanticKind::InvalidInput,
        PgKind::NotFound => SemanticKind::NotFound,
        PgKind::OutOfBounds => SemanticKind::OutOfBounds,
        PgKind::Forbidden => SemanticKind::Forbidden,
        PgKind::Unsupported => SemanticKind::Unsupported,
        PgKind::LimitExceeded => SemanticKind::LimitExceeded,
        PgKind::Upstream => SemanticKind::Upstream,
        PgKind::Timeout => SemanticKind::Timeout,
        PgKind::Corrupt => SemanticKind::Corrupt,
        PgKind::Io => SemanticKind::Io,
        PgKind::Internal => SemanticKind::Internal,
        _ => panic!("unhandled cogzilla_pgstac::ErrorKind variant: {k:?}"),
    }
}

#[test]
fn error_kind_alignment_matrix_across_crates() {
    // 1. Type identity: tiler, catalog, and zonal re-export `cogzilla_io::ErrorKind` directly.
    let _: TilerErrorKind = IoErrorKind::InvalidInput;
    let _: cogzilla_tiler::deps::catalog::ErrorKind = IoErrorKind::NotFound;
    let _: ZonalErrorKind = IoErrorKind::LimitExceeded;

    // 2. InvalidInput alignment across crates.
    assert_eq!(from_io_kind(IoError::InvalidUri("bad://".into()).kind()), SemanticKind::InvalidInput);
    assert_eq!(from_io_kind(TilerError::BadRequest("bad".into()).kind()), SemanticKind::InvalidInput);
    assert_eq!(
        from_zarr_kind(ZarrError::InvalidSelection { detail: "bad".into() }.kind()),
        SemanticKind::InvalidInput
    );
    assert_eq!(
        from_io_kind(CatalogError::InvalidCql2("bad filter".into()).kind()),
        SemanticKind::InvalidInput
    );
    assert_eq!(from_io_kind(ZonalError::SingularTransform.kind()), SemanticKind::InvalidInput);
    assert_eq!(
        from_tms_kind(TmsError::InvalidGeoBox("degenerate".into()).kind()),
        SemanticKind::InvalidInput
    );
    #[cfg(feature = "pgstac")]
    assert_eq!(
        from_pgstac_kind(cogzilla_pgstac::PgStacError::Config("bad dsn".into()).kind()),
        SemanticKind::InvalidInput
    );

    // 3. NotFound alignment across crates.
    assert_eq!(
        from_io_kind(
            IoError::HttpStatus {
                status: 404,
                url: "https://example.com/missing.tif".into(),
            }
            .kind()
        ),
        SemanticKind::NotFound
    );
    assert_eq!(from_io_kind(TilerError::NotFound("missing".into()).kind()), SemanticKind::NotFound);
    assert_eq!(
        from_zarr_kind(ZarrError::NotFound { key: "missing".into() }.kind()),
        SemanticKind::NotFound
    );
    assert_eq!(
        from_io_kind(CatalogError::NotFound("missing".into()).kind()),
        SemanticKind::NotFound
    );
    assert_eq!(
        from_io_kind(
            ZonalError::Io(IoError::Fs(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "missing"
            )))
            .kind()
        ),
        SemanticKind::NotFound
    );
    assert_eq!(
        from_tms_kind(TmsError::UnknownTileMatrixSet("UnknownGrid".into()).kind()),
        SemanticKind::NotFound
    );

    // 4. OutOfBounds alignment across crates.
    assert_eq!(
        from_io_kind(
            IoError::Tiff(TiffError::TileOutOfRange {
                tx: 99,
                ty: 99,
                band: 0,
                tiles_across: 1,
                tiles_down: 1,
                bands: 1,
            })
            .kind()
        ),
        SemanticKind::OutOfBounds
    );
    assert_eq!(from_io_kind(TilerError::NoContent.kind()), SemanticKind::OutOfBounds);
    assert_eq!(
        from_zarr_kind(ZarrError::OutOfBounds { detail: "outside".into() }.kind()),
        SemanticKind::OutOfBounds
    );
    assert_eq!(
        from_tms_kind(
            TmsError::InvalidTileCoord {
                tms: "WebMercatorQuad".into(),
                z: 0,
                x: 5,
                y: 5,
            }
            .kind()
        ),
        SemanticKind::OutOfBounds
    );
    assert_eq!(
        from_pmtiles_kind(PmTilesError::InvalidTileCoord("z=99".into()).kind()),
        SemanticKind::OutOfBounds
    );

    // 5. Forbidden alignment across crates.
    assert_eq!(
        from_io_kind(IoError::Forbidden("https://blocked.example/a.tif".into()).kind()),
        SemanticKind::Forbidden
    );
    assert_eq!(
        from_io_kind(TilerError::Io(IoError::Forbidden("https://blocked.example/a.tif".into())).kind()),
        SemanticKind::Forbidden
    );
    assert_eq!(
        from_zarr_kind(ZarrError::Forbidden("blocked".into()).kind()),
        SemanticKind::Forbidden
    );
    assert_eq!(
        from_io_kind(CatalogError::Io(IoError::Forbidden("blocked".into())).kind()),
        SemanticKind::Forbidden
    );
    assert_eq!(
        from_io_kind(ZonalError::Io(IoError::Forbidden("blocked".into())).kind()),
        SemanticKind::Forbidden
    );
    #[cfg(feature = "pgstac")]
    assert_eq!(
        from_pgstac_kind(cogzilla_pgstac::PgStacError::ReadOnly.kind()),
        SemanticKind::Forbidden
    );

    // 6. Unsupported alignment across crates.
    assert_eq!(
        from_io_kind(IoError::Tiff(TiffError::UnsupportedCompression(34712)).kind()),
        SemanticKind::Unsupported
    );
    assert_eq!(
        from_io_kind(TilerError::NotImplemented("todo".into()).kind()),
        SemanticKind::Unsupported
    );
    assert_eq!(
        from_zarr_kind(
            ZarrError::UnsupportedCodec {
                codec: "j2k".into(),
                chunk_key: "0.0".into(),
                supported: "gzip, zstd",
            }
            .kind()
        ),
        SemanticKind::Unsupported
    );
    assert_eq!(
        from_io_kind(CatalogError::Codec(CodecError::Unsupported("brotli".into())).kind()),
        SemanticKind::Unsupported
    );
    assert_eq!(
        from_io_kind(
            ZonalError::UnsupportedGeometry {
                kind: "Point",
                mode: "FractionalCoverage",
            }
            .kind()
        ),
        SemanticKind::Unsupported
    );
    assert_eq!(
        from_tms_kind(
            TmsError::UnsupportedCrs {
                epsg: 9999,
                source: ProjError::UnsupportedCrs {
                    reason: "unsupported".into(),
                    projected: Some(9999),
                    geographic: None,
                    coord_trans: None,
                },
            }
            .kind()
        ),
        SemanticKind::Unsupported
    );
    assert_eq!(
        from_pmtiles_kind(PmTilesError::UnsupportedCompression(PmTilesCompression::Brotli).kind()),
        SemanticKind::Unsupported
    );

    // 7. LimitExceeded alignment across crates.
    assert_eq!(
        from_io_kind(
            IoError::LimitExceeded {
                what: "blocks",
                limit: 512,
                actual: 513,
            }
            .kind()
        ),
        SemanticKind::LimitExceeded
    );
    assert_eq!(
        from_io_kind(TilerError::PayloadTooLarge("too big".into()).kind()),
        SemanticKind::LimitExceeded
    );
    assert_eq!(
        from_zarr_kind(
            ZarrError::CapExceeded {
                kind: "pixels",
                computed: 2048,
                cap: 1024,
            }
            .kind()
        ),
        SemanticKind::LimitExceeded
    );
    assert_eq!(
        from_io_kind(
            CatalogError::Codec(CodecError::OutputLimitExceeded { limit: 1024 }).kind()
        ),
        SemanticKind::LimitExceeded
    );
    assert_eq!(
        from_io_kind(
            ZonalError::AllocationLimitExceeded {
                requested_bytes: 2048,
                max_bytes: 1024,
            }
            .kind()
        ),
        SemanticKind::LimitExceeded
    );
    assert_eq!(
        from_pmtiles_kind(PmTilesError::SizeCapExceeded { limit: 1024, actual: 2048 }.kind()),
        SemanticKind::LimitExceeded
    );

    // 8. Upstream alignment across crates.
    assert_eq!(
        from_io_kind(
            IoError::HttpStatus {
                status: 503,
                url: "https://example.com/a.tif".into(),
            }
            .kind()
        ),
        SemanticKind::Upstream
    );
    assert_eq!(from_io_kind(TilerError::BadGateway("502".into()).kind()), SemanticKind::Upstream);
    assert_eq!(
        from_zarr_kind(
            ZarrError::UpstreamError {
                key: "0.0".into(),
                detail: "503".into(),
            }
            .kind()
        ),
        SemanticKind::Upstream
    );
    #[cfg(feature = "pgstac")]
    assert_eq!(
        from_pgstac_kind(cogzilla_pgstac::PgStacError::Unavailable("pool closed".into()).kind()),
        SemanticKind::Upstream
    );

    // 9. Timeout alignment across crates.
    assert_eq!(
        from_io_kind(IoError::UpstreamTimeout("5s".into()).kind()),
        SemanticKind::Timeout
    );
    assert_eq!(
        from_io_kind(TilerError::RequestTimeout("5s".into()).kind()),
        SemanticKind::Timeout
    );
    assert_eq!(
        from_zarr_kind(
            ZarrError::UpstreamTimeout {
                key: "0.0".into(),
                detail: "5s".into(),
            }
            .kind()
        ),
        SemanticKind::Timeout
    );
    assert_eq!(
        from_io_kind(ZonalError::Io(IoError::UpstreamTimeout("5s".into())).kind()),
        SemanticKind::Timeout
    );

    // 10. Corrupt alignment across crates.
    assert_eq!(
        from_io_kind(IoError::Tiff(TiffError::InvalidHeader).kind()),
        SemanticKind::Corrupt
    );
    assert_eq!(
        from_io_kind(TilerError::Io(IoError::Tiff(TiffError::InvalidHeader)).kind()),
        SemanticKind::Corrupt
    );
    assert_eq!(
        from_zarr_kind(ZarrError::MissingField { field: "shape" }.kind()),
        SemanticKind::Corrupt
    );
    assert_eq!(
        from_pmtiles_kind(PmTilesError::InvalidHeader("bad magic".into()).kind()),
        SemanticKind::Corrupt
    );
    #[cfg(feature = "pgstac")]
    assert_eq!(
        from_pgstac_kind(cogzilla_pgstac::PgStacError::Shape("missing column".into()).kind()),
        SemanticKind::Corrupt
    );

    // 11. `From` conversions into `EngineError` (`TilerError`) preserve semantic `ErrorKind`.
    let from_zonal_limit: EngineError = ZonalError::AllocationLimitExceeded {
        requested_bytes: 4096,
        max_bytes: 1024,
    }
    .into();
    assert_eq!(from_zonal_limit.kind(), TilerErrorKind::LimitExceeded);

    let from_catalog_not_found: EngineError = CatalogError::NotFound("no scene".into()).into();
    assert_eq!(from_catalog_not_found.kind(), TilerErrorKind::NotFound);

    let from_tms_unknown: EngineError = TmsError::UnknownTileMatrixSet("GhostGrid".into()).into();
    assert_eq!(from_tms_unknown.kind(), TilerErrorKind::NotFound);

    let from_zarr_forbidden: EngineError = ZarrError::Forbidden("denied".into()).into();
    assert_eq!(from_zarr_forbidden.kind(), TilerErrorKind::Forbidden);
    assert!(from_zarr_forbidden.is_fatal());
}
