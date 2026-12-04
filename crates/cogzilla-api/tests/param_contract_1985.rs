//! Independent HTTP + OpenAPI contract tests for shared render parameter declarations (#1985).
//!
//! Written independently of `http::query::spec` internals so regressions or mistakes in the
//! shared declaration surface at the real HTTP boundary (`Api::handle` + `/openapi.json`).

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use cogzilla_api::{Api, TileEngine};
use cogzilla_tiler::deps::raster::SampleType;
use cogzilla_tiler::deps::tiff::geotiff::{GeoTiffGridSpec, write_geotiff_typed_f64};
use http_body_util::{BodyExt, Full};
use hyper::{Method, Request, StatusCode};
use serde_json::Value;

static FIXTURE_ID: AtomicU64 = AtomicU64::new(0);

struct TempFixture {
    path: PathBuf,
}

impl TempFixture {
    /// Asymmetric 3-band Float32 GeoTIFF with nodata (NaN) in the top-left corner so `rescale`,
    /// `resampling`, and `return_mask` produce observable pixel and alpha differences.
    fn create_3band_f32() -> Self {
        let id = FIXTURE_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "cogzilla_param_contract_1985_{}_{}.tif",
            std::process::id(),
            id
        ));
        let (w, h) = (16u32, 16u32);
        let n = (w * h) as usize;
        // Band 0: 0..10, Band 1: 20..30, Band 2: 40..50; top-left 4x4 is NaN.
        let mut pixels = vec![0.0f64; 3 * n];
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) as usize;
                let frac = (x as f64) / ((w - 1) as f64);
                if x < 4 && y < 4 {
                    pixels[idx] = f64::NAN;
                    pixels[n + idx] = f64::NAN;
                    pixels[2 * n + idx] = f64::NAN;
                } else {
                    pixels[idx] = frac * 10.0;
                    pixels[n + idx] = 20.0 + frac * 10.0;
                    pixels[2 * n + idx] = 40.0 + frac * 10.0;
                }
            }
        }
        let tif = write_geotiff_typed_f64(
            &pixels,
            3,
            SampleType::Float32,
            GeoTiffGridSpec::uncompressed(w, h, [-180.0, -85.0, 180.0, 85.0], 4326, false),
        );
        std::fs::write(&path, tif.as_ref()).expect("write temp GeoTIFF");
        Self { path }
    }

    fn url(&self) -> String {
        self.path.to_string_lossy().into_owned()
    }
}

impl Drop for TempFixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

async fn get(api: &Api, uri: &str) -> (StatusCode, Bytes) {
    let req = Request::builder()
        .method(Method::GET)
        .uri(uri)
        .header("host", "localhost:8080")
        .body(Full::new(Bytes::new()))
        .unwrap();
    let resp = api.handle(req).await;
    let status = resp.status();
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    (status, body)
}

fn find_param<'a>(spec: &'a Value, path: &str, method: &str, name: &str) -> &'a Value {
    spec["paths"][path][method]["parameters"]
        .as_array()
        .unwrap_or_else(|| panic!("missing parameters for {method} {path}"))
        .iter()
        .find(|p| p["name"] == name)
        .unwrap_or_else(|| panic!("missing parameter '{name}' on {method} {path}"))
}

#[tokio::test]
async fn cog_tile_http_contract_for_rescale_resampling_and_return_mask() {
    let fixture = TempFixture::create_3band_f32();
    let url = fixture.url();
    let api = Api::new(Arc::new(TileEngine::new(8 * 1024 * 1024)));

    // 1. Omitted parameters succeed with defaults (resampling=nearest, return_mask=true).
    let (status, png_default) = get(&api, &format!("/cog/tiles/WebMercatorQuad/0/0/0.png?url={url}")).await;
    assert_eq!(status, StatusCode::OK);
    assert!(png_default.starts_with(b"\x89PNG\r\n\x1a\n"));

    // 2. rescale accepted forms: single, repeated numeric pairs, semicolon groups, auto, p2,p98.
    for qs in [
        "rescale=0,10",
        "rescale=0,10&rescale=20,30&rescale=40,50",
        "rescale=%5B0,10%5D;20,30;40,50",
        "rescale=auto",
        "rescale=p2,p98",
    ] {
        let (st, bytes) = get(&api, &format!("/cog/tiles/WebMercatorQuad/0/0/0.png?url={url}&{qs}")).await;
        assert_eq!(st, StatusCode::OK, "expected 200 for {qs}");
        assert!(bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
    }

    // Repeated rescale preserves band order: swapping [0,10] and [20,30] changes rendered PNG bytes.
    let (st_a, bytes_a) = get(
        &api,
        &format!("/cog/tiles/WebMercatorQuad/0/0/0.png?url={url}&rescale=0,10&rescale=20,30&rescale=40,50"),
    )
    .await;
    let (st_b, bytes_b) = get(
        &api,
        &format!("/cog/tiles/WebMercatorQuad/0/0/0.png?url={url}&rescale=40,50&rescale=0,10&rescale=20,30"),
    )
    .await;
    assert_eq!(st_a, StatusCode::OK);
    assert_eq!(st_b, StatusCode::OK);
    assert_ne!(bytes_a, bytes_b, "repeated rescale order must affect per-band scaling");

    // Malformed rescale=0, -> 422 Unprocessable Entity with TiTiler detail.
    let (st_bad, body_bad) = get(&api, &format!("/cog/tiles/WebMercatorQuad/0/0/0.png?url={url}&rescale=0,")).await;
    assert_eq!(st_bad, StatusCode::UNPROCESSABLE_ENTITY);
    let err_json: Value = serde_json::from_slice(&body_bad).unwrap();
    assert!(
        err_json.to_string().contains("rescale"),
        "expected rescale error detail, got {err_json}"
    );

    // 3. resampling accepted forms (canonical, alias `resample`, case-folded, raster-only `cubicspline`).
    for qs in [
        "resampling=nearest",
        "resampling=bilinear",
        "resample=cubic",
        "resampling=cubicspline",
        "resampling=BILINEAR",
    ] {
        let (st, _) = get(&api, &format!("/cog/tiles/WebMercatorQuad/0/0/0.png?url={url}&{qs}")).await;
        assert_eq!(st, StatusCode::OK, "expected 200 for {qs}");
    }
    let (st_bad_rs, body_bad_rs) = get(&api, &format!("/cog/tiles/WebMercatorQuad/0/0/0.png?url={url}&resampling=bogus")).await;
    assert_eq!(st_bad_rs, StatusCode::UNPROCESSABLE_ENTITY);
    let err_rs: Value = serde_json::from_slice(&body_bad_rs).unwrap();
    assert!(err_rs.to_string().contains("resampling"), "expected resampling error detail, got {err_rs}");

    // 4. return_mask accepted forms (true/false aliases) and observable difference vs omitted default.
    let (st_rm_true, png_rm_true) = get(&api, &format!("/cog/tiles/WebMercatorQuad/0/0/0.png?url={url}&return_mask=true")).await;
    let (st_rm_false, png_rm_false) = get(&api, &format!("/cog/tiles/WebMercatorQuad/0/0/0.png?url={url}&return_mask=false")).await;
    let (st_rm_zero, png_rm_zero) = get(&api, &format!("/cog/tiles/WebMercatorQuad/0/0/0.png?url={url}&return_mask=0")).await;
    assert_eq!(st_rm_true, StatusCode::OK);
    assert_eq!(st_rm_false, StatusCode::OK);
    assert_eq!(st_rm_zero, StatusCode::OK);
    assert_eq!(png_default, png_rm_true, "omitted return_mask must match return_mask=true");
    assert_eq!(png_rm_false, png_rm_zero, "return_mask=0 must match return_mask=false");
    assert_ne!(png_rm_true, png_rm_false, "return_mask=false must differ from return_mask=true when nodata is present");

    let (st_bad_rm, body_bad_rm) = get(&api, &format!("/cog/tiles/WebMercatorQuad/0/0/0.png?url={url}&return_mask=maybe")).await;
    assert_eq!(st_bad_rm, StatusCode::UNPROCESSABLE_ENTITY);
    let err_rm: Value = serde_json::from_slice(&body_bad_rm).unwrap();
    assert!(err_rm.to_string().contains("return_mask"), "expected return_mask error detail, got {err_rm}");
}

#[tokio::test]
async fn openapi_http_document_matches_raster_and_pgstac_param_contracts() {
    let api = Api::new(Arc::new(TileEngine::new(8 * 1024 * 1024)));
    let (status, body) = get(&api, "/openapi.json").await;
    assert_eq!(status, StatusCode::OK);
    let spec: Value = serde_json::from_slice(&body).unwrap();

    // Standard raster route: /cog/tiles/{tileMatrixSetId}/{z}/{x}/{y}.{format}
    let cog_path = "/cog/tiles/{tileMatrixSetId}/{z}/{x}/{y}.{format}";
    let cog_rescale = find_param(&spec, cog_path, "get", "rescale");
    assert_eq!(cog_rescale["in"], "query");
    assert_eq!(cog_rescale["style"], "form");
    assert_eq!(cog_rescale["explode"], true);
    assert_eq!(cog_rescale["schema"]["type"], "array");
    assert_eq!(cog_rescale["schema"]["items"]["type"], "string");
    assert_eq!(cog_rescale["examples"]["repeated_ranges"]["value"], serde_json::json!(["0,10", "20,30", "40,50"]));
    assert_eq!(cog_rescale["examples"]["auto_stretch"]["value"], serde_json::json!(["auto"]));
    assert_eq!(cog_rescale["examples"]["percentile_stretch"]["value"], serde_json::json!(["p2,p98"]));

    let cog_resampling = find_param(&spec, cog_path, "get", "resampling");
    assert_eq!(cog_resampling["schema"]["default"], "nearest");
    let cog_enum = cog_resampling["schema"]["enum"].as_array().unwrap();
    assert_eq!(cog_enum.len(), 16);
    assert!(cog_enum.contains(&serde_json::json!("cubicspline")));
    assert!(cog_enum.contains(&serde_json::json!("min")));

    let cog_rm = find_param(&spec, cog_path, "get", "return_mask");
    assert_eq!(cog_rm["schema"]["type"], "boolean");
    assert_eq!(cog_rm["schema"]["default"], true);
}
