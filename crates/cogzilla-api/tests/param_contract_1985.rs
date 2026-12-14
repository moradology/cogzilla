//! The `resampling`, `rescale`, and `return_mask` parameters each raster route advertises in
//! `/openapi.json` match what the route accepts and defaults to over HTTP (#1985).

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_api::{Api, TileEngine};
use cogzilla_tiff::geotiff::{GeoTiffGridSpec, write_geotiff_typed_f64};
use cogzilla_tiler::SampleType;
use http_body_util::{BodyExt, Full};
use hyper::{Method, Request, StatusCode};
use serde_json::{Value, json};

/// Every name some route accepts, a case variant, and a name none accepts.
const RESAMPLING_CANDIDATES: &[&str] = &[
    "nearest",
    "bilinear",
    "cubic",
    "cubic_spline",
    "cubicspline",
    "lanczos",
    "average",
    "mode",
    "gauss",
    "rms",
    "min",
    "max",
    "med",
    "q1",
    "q3",
    "sum",
    "BILINEAR",
    "bogus",
];

/// 512x512 Float32 GeoTIFF of high-frequency values 0..10 with a NaN nodata corner, so
/// resampling (on downsampled reads and between pixel centres), rescale, and the mask each
/// change the output.
struct Fixture(std::path::PathBuf);

impl Fixture {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "cogzilla_param_contract_1985_{}.tif",
            std::process::id()
        ));
        let side = 512u32;
        let px: Vec<f64> = (0..side)
            .flat_map(|y| {
                (0..side).map(move |x| {
                    if x < 64 && y < 64 {
                        f64::NAN
                    } else {
                        f64::from((x * 7 + y * 13) % 11)
                    }
                })
            })
            .collect();
        let tif = write_geotiff_typed_f64(
            &px,
            1,
            SampleType::Float32,
            GeoTiffGridSpec::uncompressed(side, side, [-180.0, -85.0, 180.0, 85.0], 4326, false),
        );
        std::fs::write(&path, tif.as_ref()).unwrap();
        Self(path)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

async fn call(api: &Api, method: Method, uri: String, body: &Value) -> (StatusCode, Bytes) {
    let body = if body.is_null() {
        Bytes::new()
    } else {
        Bytes::from(body.to_string())
    };
    let req = Request::builder()
        .method(method)
        .uri(uri.as_str())
        .header("host", "localhost:8080")
        .header("content-type", "application/json")
        .body(Full::new(body))
        .unwrap();
    let resp = api.handle(req).await;
    let status = resp.status();
    (status, resp.into_body().collect().await.unwrap().to_bytes())
}

fn param<'a>(spec: &'a Value, path: &str, method: &str, name: &str) -> &'a Value {
    spec["paths"][path][method]["parameters"]
        .as_array()
        .and_then(|ps| ps.iter().find(|p| p["name"] == name))
        .unwrap_or_else(|| panic!("{method} {path} does not advertise {name}"))
}

#[tokio::test]
async fn raster_routes_accept_exactly_what_openapi_advertises() {
    let tif = Fixture::new();
    let url = tif.0.to_string_lossy().into_owned();
    let api = Api::new(Arc::new(TileEngine::new(8 * 1024 * 1024)));
    let (_, doc) = call(&api, Method::GET, "/openapi.json".into(), &Value::Null).await;
    let spec: Value = serde_json::from_slice(&doc).unwrap();

    let line = json!({ "type": "LineString", "coordinates": [[-170.0, 0.0], [170.0, 0.0]] });
    let points = json!({ "type": "MultiPoint", "coordinates": [[3.0, 0.0], [-100.0, 10.0]] });
    let routes = [
        (
            "/cog/tiles/{tileMatrixSetId}/{z}/{x}/{y}.{format}",
            "get",
            "/cog/tiles/WebMercatorQuad/0/0/0.png?",
            Value::Null,
        ),
        (
            "/cog/point/{lon},{lat}",
            "get",
            "/cog/point/3,0?",
            Value::Null,
        ),
        ("/cog/points", "post", "/cog/points?", points),
        ("/cog/profile", "post", "/cog/profile?samples=8&", line),
        (
            "/cog/contours",
            "get",
            "/cog/contours?increment=2&max_size=64&",
            Value::Null,
        ),
    ];
    for (path, method, uri, body) in &routes {
        let method = if *method == "get" {
            Method::GET
        } else {
            Method::POST
        };
        let send =
            |query: String| call(&api, method.clone(), format!("{uri}url={url}{query}"), body);
        let resampling = param(
            &spec,
            path,
            method.as_str().to_lowercase().as_str(),
            "resampling",
        );
        let advertised = resampling["schema"]["enum"].as_array().unwrap();
        for name in RESAMPLING_CANDIDATES {
            let (status, out) = send(format!("&resampling={name}")).await;
            let listed = advertised.contains(&json!(name.to_ascii_lowercase()));
            assert_eq!(
                status.is_success(),
                listed,
                "{path} resampling={name}: {status} {}",
                String::from_utf8_lossy(&out)
            );
        }
        // Contours describe their default instead: bilinear, or nearest with algorithm=polygonize.
        let default = resampling["schema"]["default"]
            .as_str()
            .unwrap_or("bilinear");
        let other = if default == "nearest" {
            "bilinear"
        } else {
            "nearest"
        };
        let (omitted, as_default, as_other) = (
            send(String::new()).await.1,
            send(format!("&resampling={default}")).await.1,
            send(format!("&resampling={other}")).await.1,
        );
        assert!(
            omitted == as_default,
            "{path}: omitted resampling must behave as the advertised default {default}"
        );
        // Tiles resample on reads from overviews, which this fixture has none of, and a single
        // point returns its pixel as rio-tiler does: only batch points and profiles interpolate.
        let interpolates =
            path.ends_with("/points") || path.ends_with("/profile") || path.ends_with("/contours");
        assert!(
            !interpolates || omitted != as_other,
            "{path}: the fixture must tell {default} from {other}"
        );
    }

    let tile = "/cog/tiles/{tileMatrixSetId}/{z}/{x}/{y}.{format}";
    let png = |query: &str| {
        call(
            &api,
            Method::GET,
            format!("/cog/tiles/WebMercatorQuad/0/0/0.png?url={url}{query}"),
            &Value::Null,
        )
    };
    for (name, example) in param(&spec, tile, "get", "rescale")["examples"]
        .as_object()
        .unwrap()
    {
        // Three bands, so a range per RGB band applies.
        let query: String = example["value"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| format!("&rescale={}", v.as_str().unwrap()))
            .collect();
        let query = format!("&bidx=1&bidx=1&bidx=1{query}");
        assert_eq!(
            png(&query).await.0,
            StatusCode::OK,
            "rescale example {name}"
        );
    }
    assert_eq!(png("&rescale=0,").await.0, StatusCode::UNPROCESSABLE_ENTITY);

    let mask = param(&spec, tile, "get", "return_mask");
    assert_eq!(mask["schema"]["type"], "boolean");
    let default = mask["schema"]["default"].as_bool().unwrap();
    let (omitted, as_default, flipped) = (
        png("").await.1,
        png(&format!("&return_mask={default}")).await.1,
        png(&format!("&return_mask={}", !default)).await.1,
    );
    assert!(
        omitted == as_default,
        "omitted return_mask must behave as the advertised default"
    );
    assert!(omitted != flipped, "the fixture must show the mask");
    assert_eq!(
        png("&return_mask=maybe").await.0,
        StatusCode::UNPROCESSABLE_ENTITY
    );

    let ts_post_resampling = param(&spec, "/zarr/timeseries", "post", "resampling");
    assert!(
        ts_post_resampling["description"]
            .as_str()
            .unwrap()
            .contains("Applies only to Point/MultiPoint inputs"),
        "POST /zarr/timeseries must document that resampling applies only to point inputs"
    );
}
