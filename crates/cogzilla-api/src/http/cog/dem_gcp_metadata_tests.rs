//! #3166: metadata extents follow `dem_url=` terrain and nonlinear GCP warps.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_tiff::fixture::RawTiffBuilder;
use cogzilla_tiff::geotiff::{GeoTiffGridSpec, write_geotiff_typed_f64};
use cogzilla_tiler::SampleType;
use http_body_util::{BodyExt, Full};
use hyper::{Method, Request, StatusCode};
use serde_json::{Value, json};

use crate::engine::TileEngine;
use crate::http::handle_request;

/// Footprint of the fixture at 350 m, with the sensor model's subpixel margin.
const AT_350: [f64; 4] = [0.969_687_5, 0.979_687_5, 1.010_312_5, 1.020_312_5];
/// Footprint at `HEIGHT_OFF` (100 m), where `dem_url` was previously ignored.
const AT_HEIGHT_OFF: [f64; 4] = [0.979_687_5, 0.979_687_5, 1.020_312_5, 1.020_312_5];

async fn get(engine: &Arc<TileEngine>, uri: &str) -> (StatusCode, Bytes) {
    let req = Request::builder()
        .method(Method::GET)
        .uri(uri)
        .body(Full::new(Bytes::new()))
        .unwrap();
    let resp = handle_request(Arc::clone(engine), req).await.unwrap();
    let status = resp.status();
    (status, resp.into_body().collect().await.unwrap().to_bytes())
}

async fn get_json(engine: &Arc<TileEngine>, uri: &str) -> Value {
    let (status, body) = get(engine, uri).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "GET {uri}: {}",
        String::from_utf8_lossy(&body)
    );
    serde_json::from_slice(&body).unwrap()
}

fn assert_bounds(actual: &Value, expected: [f64; 4], what: &str) {
    let got: Vec<f64> = actual
        .as_array()
        .unwrap_or_else(|| panic!("{what}: no bounds in {actual}"))
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    assert!(
        got.len() == 4 && got.iter().zip(expected).all(|(g, e)| (g - e).abs() < 1e-7),
        "{what}: got {got:?}, expected {expected:?}"
    );
}

/// 4x4 image whose ground track shifts 0.01 degrees west between 100 m and 350 m.
fn rpc_tif() -> Vec<u8> {
    let mut rpc = vec![0.0; 92];
    // line_off, samp_off, lat_off, long_off, height_off
    rpc[2..7].copy_from_slice(&[1.5, 1.5, 1.0, 1.0, 100.0]);
    // line_scale, samp_scale, lat_scale, long_scale, height_scale
    rpc[7..12].copy_from_slice(&[2.0, 2.0, 0.02, 0.02, 250.0]);
    rpc[12 + 2] = -1.0; // line = -P
    rpc[32] = 1.0;
    rpc[52 + 1] = 1.0; // samp = L + 0.5 H
    rpc[52 + 3] = 0.5;
    rpc[72] = 1.0;
    RawTiffBuilder::new(4, 4)
        .rpc(rpc)
        .pixels_u8(&[1; 16])
        .build()
}

fn dem_tif(bbox: [f64; 4], height: f64) -> Bytes {
    write_geotiff_typed_f64(
        &[height; 64],
        1,
        SampleType::Float32,
        GeoTiffGridSpec::uncompressed(8, 8, bbox, 4326, false),
    )
}

struct Files {
    dir: std::path::PathBuf,
}

impl Files {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("cogzilla_3166_{name}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Self { dir }
    }

    fn put(&self, name: &str, bytes: &[u8]) -> String {
        let path = self.dir.join(name);
        std::fs::write(&path, bytes).unwrap();
        path.to_string_lossy().into_owned()
    }

    fn stac_item(&self, href: &str) -> String {
        let item = json!({
            "type": "Feature",
            "stac_version": "1.0.0",
            "id": "scene",
            "geometry": null,
            "properties": {"datetime": "2020-01-01T00:00:00Z"},
            "links": [],
            "assets": {"data": {"href": href, "type": "image/tiff; application=geotiff"}},
        });
        self.put("item.json", item.to_string().as_bytes())
    }
}

impl Drop for Files {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

#[tokio::test]
async fn rpc_metadata_routes_follow_dem_terrain() {
    let files = Files::new("rpc");
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    let url = files.put("rpc.tif", &rpc_tif());
    let dem = files.put("dem.tif", &dem_tif([0.9, 0.9, 1.1, 1.1], 350.0));
    let q = format!("url={url}&dem_url={dem}");

    let fixed = get_json(&engine, &format!("/cog/bounds?url={url}&rpc_height=350")).await;
    assert_bounds(&fixed["bounds"], AT_350, "rpc_height");

    let info = get_json(&engine, &format!("/cog/info?{q}")).await;
    assert_bounds(&info["bounds"], AT_350, "/cog/info bounds");
    assert_bounds(&info["wgs84_bounds"], AT_350, "/cog/info wgs84_bounds");
    for (route, pointer) in [
        ("bounds", "/bounds"),
        ("info.geojson", "/bbox"),
        ("tilejson.json", "/bounds"),
        ("WebMercatorQuad/tilejson.json", "/bounds"),
    ] {
        let v = get_json(&engine, &format!("/cog/{route}?{q}")).await;
        let got = v.pointer(pointer).cloned().unwrap_or(Value::Null);
        assert_bounds(&got, AT_350, route);
    }
    let validate = get_json(&engine, &format!("/cog/validate?{q}")).await;
    assert_bounds(&validate["GEO"]["BoundingBox"], AT_350, "/cog/validate");

    let item = files.stac_item(&url);
    let q = format!("url={item}&assets=data&dem_url={dem}");
    let info = get_json(&engine, &format!("/stac/info?{q}")).await;
    assert_bounds(&info["data"]["bounds"], AT_350, "/stac/info");
    for route in ["bounds", "WebMercatorQuad/tilejson.json"] {
        let v = get_json(&engine, &format!("/stac/{route}?{q}")).await;
        assert_bounds(&v["bounds"], AT_350, route);
    }

    // A point the DEM-assisted point route answers lies inside the advertised extent.
    let point = get_json(
        &engine,
        &format!("/cog/point/0.975,1.015?url={url}&dem_url={dem}"),
    )
    .await;
    assert_eq!(point["values"], json!([1.0]));
}

#[tokio::test]
async fn rpc_dem_gaps_fall_back_to_rpc_height_and_replacement_is_seen() {
    let files = Files::new("gaps");
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    let url = files.put("rpc.tif", &rpc_tif());

    let elsewhere = files.put("far.tif", &dem_tif([20.0, 20.0, 21.0, 21.0], 900.0));
    let nodata = RawTiffBuilder::new(4, 4)
        .geo_4326(0.9, 1.1, 0.05)
        .nodata("-9999")
        .pixels_f32(&[-9999.0; 16])
        .build();
    let nodata = files.put("nodata.tif", &nodata);
    for dem in [&elsewhere, &nodata] {
        let v = get_json(&engine, &format!("/cog/bounds?url={url}&dem_url={dem}")).await;
        assert_bounds(&v["bounds"], AT_HEIGHT_OFF, "default height fallback");
        let v = get_json(
            &engine,
            &format!("/cog/bounds?url={url}&dem_url={dem}&rpc_height=350"),
        )
        .await;
        assert_bounds(&v["bounds"], AT_350, "rpc_height fallback");
    }

    let dem = files.put("swap.tif", &dem_tif([0.9, 0.9, 1.1, 1.1], 100.0));
    let uri = format!("/cog/bounds?url={url}&dem_url={dem}");
    assert_bounds(
        &get_json(&engine, &uri).await["bounds"],
        AT_HEIGHT_OFF,
        "before",
    );
    files.put("swap.tif", &dem_tif([0.8, 0.8, 1.2, 1.2], 350.0));
    assert_bounds(&get_json(&engine, &uri).await["bounds"], AT_350, "after");

    let missing = files.dir.join("missing.tif");
    let missing = missing.to_string_lossy();
    let (tile_status, _) = get(
        &engine,
        &format!("/cog/point/0.99,1.0?url={url}&dem_url={missing}"),
    )
    .await;
    assert!(!tile_status.is_success());
    for route in [
        "info",
        "bounds",
        "validate",
        "tilejson.json",
        "WebMercatorQuad",
    ] {
        let prefix = if route == "WebMercatorQuad" {
            "tiles/"
        } else {
            ""
        };
        let (status, _) = get(
            &engine,
            &format!("/cog/{prefix}{route}?url={url}&dem_url={missing}"),
        )
        .await;
        assert_eq!(status, tile_status, "{route}");
    }
}

#[tokio::test]
async fn nonlinear_gcp_metadata_reports_warped_native_bounds() {
    let files = Files::new("gcp");
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    // x bows west to 1.0 midway down the left edge; the affine fit only spans [1.02, 1.06].
    let gcps: Vec<[f64; 6]> = [0.0, 2.0, 4.0]
        .iter()
        .flat_map(|&r: &f64| {
            [0.0, 2.0, 4.0].map(|c: f64| {
                let x = 1.0 + 0.01 * c + 0.0075 * (r - 2.0).powi(2);
                [c, r, 0.0, x, 1.04 - 0.01 * r, 0.0]
            })
        })
        .collect();
    let tif = RawTiffBuilder::new(4, 4)
        .gcps_4326(&gcps)
        .pixels_u8(&[1; 16])
        .build();
    let url = files.put("gcp.tif", &tif);
    let expected = [1.0, 1.0, 1.07, 1.04];

    let info = get_json(&engine, &format!("/cog/info?url={url}")).await;
    assert_bounds(&info["bounds"], expected, "/cog/info bounds");
    assert_bounds(&info["wgs84_bounds"], expected, "/cog/info wgs84_bounds");
    let feature = get_json(&engine, &format!("/cog/info.geojson?url={url}")).await;
    assert_bounds(&feature["properties"]["bounds"], expected, "info.geojson");
    let v = get_json(&engine, &format!("/cog/bounds?url={url}")).await;
    assert_bounds(&v["bounds"], expected, "/cog/bounds");

    let item = files.stac_item(&url);
    let info = get_json(&engine, &format!("/stac/info?url={item}&assets=data")).await;
    assert_bounds(&info["data"]["bounds"], expected, "/stac/info");
}

/// 3x3 GCPs over a 4x4 image whose x is given by `x(col, row)`.
fn gcp_tif(x: impl Fn(f64, f64) -> f64) -> Vec<u8> {
    let gcps: Vec<[f64; 6]> = [0.0, 2.0, 4.0]
        .iter()
        .flat_map(|&r: &f64| {
            [0.0, 2.0, 4.0].map(|c: f64| [c, r, 0.0, x(c, r), 1.04 - 0.01 * r, 0.0])
        })
        .collect();
    RawTiffBuilder::new(4, 4)
        .gcps_4326(&gcps)
        .pixels_u8(&[1; 16])
        .build()
}

#[tokio::test]
async fn gcp_bounds_agree_for_off_centre_bulges_and_across_the_dateline() {
    let files = Files::new("gcp_extrema");
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    // Both side edges peak at row 1.25, away from the corners and the image centre. (A peak
    // strictly inside would need a folded warp, which the GCP fit rejects.)
    let bulge = files.put(
        "bulge.tif",
        &gcp_tif(|c, r| 1.0 + 0.01 * c - 0.005 * (r - 1.25).powi(2)),
    );
    let dateline = files.put(
        "dateline.tif",
        &gcp_tif(|c, r| 179.98 + 0.01 * c + 0.0025 * (r - 2.0).powi(2)),
    );
    for (url, expected) in [
        (bulge, [0.962_187_5, 1.0, 1.04, 1.04]),
        (dateline, [179.98, 1.0, 180.03, 1.04]),
    ] {
        let info = get_json(&engine, &format!("/cog/info?url={url}")).await;
        assert_bounds(&info["bounds"], expected, "info bounds");
        assert_bounds(&info["wgs84_bounds"], expected, "info wgs84_bounds");
        let v = get_json(&engine, &format!("/cog/bounds?url={url}")).await;
        assert_bounds(&v["bounds"], expected, "/cog/bounds");
        let v = get_json(&engine, &format!("/cog/info.geojson?url={url}")).await;
        assert_bounds(&v["properties"]["bounds"], expected, "geojson bounds");
        assert_bounds(&v["properties"]["wgs84_bounds"], expected, "geojson wgs84");
    }
}

#[tokio::test]
async fn stac_geojson_and_tilesets_follow_the_dem_over_stored_footprints() {
    let files = Files::new("stac_dem");
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    let url = files.put("rpc.tif", &rpc_tif());
    let dem = files.put("dem.tif", &dem_tif([0.9, 0.9, 1.1, 1.1], 350.0));
    let stale = |id: &str, datetime: &str| {
        let item = json!({
            "type": "Feature",
            "stac_version": "1.0.0",
            "id": id,
            "bbox": [0.0, 0.0, 0.5, 0.5],
            "geometry": {"type": "Polygon", "coordinates":
                [[[0.0, 0.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5], [0.0, 0.0]]]},
            "properties": {"datetime": datetime},
            "links": [],
            "assets": {"data": {"href": url, "type": "image/tiff; application=geotiff"}},
        });
        files.put(&format!("{id}.json"), item.to_string().as_bytes())
    };
    let first = stale("first", "2020-01-01T00:00:00Z");
    let second = stale("second", "2021-01-01T00:00:00Z");
    let missing = files.dir.join("missing.tif");
    let missing = missing.to_string_lossy();

    for items in [format!("url={first}"), format!("url={first}&url={second}")] {
        let q = format!("{items}&assets=data&dem_url={dem}");
        let v = get_json(&engine, &format!("/stac/info.geojson?{q}")).await;
        assert_bounds(&v["bbox"], AT_350, "/stac/info.geojson");
        let v = get_json(&engine, &format!("/stac/tiles/WebMercatorQuad?{q}")).await;
        let corners: Vec<Value> = ["lowerLeft", "upperRight"]
            .iter()
            .flat_map(|k| v["boundingBox"][k].as_array().cloned().unwrap_or_default())
            .collect();
        assert_bounds(&Value::Array(corners), AT_350, "/stac tileset");

        for route in ["info.geojson", "tiles", "tiles/WebMercatorQuad"] {
            let (status, _) = get(
                &engine,
                &format!("/stac/{route}?{items}&assets=data&dem_url={missing}"),
            )
            .await;
            assert!(!status.is_success(), "{route} {items}: {status}");
        }
    }

    // Without ortho options the item's own footprint stands.
    let v = get_json(
        &engine,
        &format!("/stac/info.geojson?url={first}&assets=data"),
    )
    .await;
    assert_bounds(&v["bbox"], [0.0, 0.0, 0.5, 0.5], "stored footprint");
}

#[tokio::test]
async fn stac_bounds_open_only_the_selected_assets_of_each_epoch() {
    let files = Files::new("stac_select");
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    let rpc = files.put("rpc.tif", &rpc_tif());
    let dem = files.put("dem.tif", &dem_tif([0.9, 0.9, 1.1, 1.1], 350.0));
    // No sensor model, and nowhere near `data`.
    let affine = RawTiffBuilder::new(4, 4)
        .geo_4326(20.0, 21.0, 0.25)
        .pixels_u8(&[1; 16])
        .build();
    let affine = files.put("affine.tif", &affine);
    let item = |id: &str, datetime: &str| {
        let kind = "image/tiff; application=geotiff";
        let item = json!({
            "type": "Feature",
            "stac_version": "1.0.0",
            "id": id,
            "geometry": null,
            "properties": {"datetime": datetime},
            "links": [],
            "assets": {
                "data": {"href": rpc, "type": kind},
                "quality": {"href": affine, "type": kind},
            },
        });
        files.put(&format!("{id}.json"), item.to_string().as_bytes())
    };
    let first = item("first", "2020-01-01T00:00:00Z");
    let second = item("second", "2021-01-01T00:00:00Z");
    let both = format!("url={first}&url={second}");

    for items in [format!("url={first}"), both.clone()] {
        let q = format!("{items}&assets=data&dem_url={dem}");
        let v = get_json(&engine, &format!("/stac/bounds?{q}")).await;
        assert_bounds(&v["bounds"], AT_350, "/stac/bounds");
        let v = get_json(&engine, &format!("/stac/info.geojson?{q}")).await;
        assert_bounds(&v["bbox"], AT_350, "/stac/info.geojson");
        let v = get_json(&engine, &format!("/stac/tiles/WebMercatorQuad?{q}")).await;
        let corners: Vec<Value> = ["lowerLeft", "upperRight"]
            .iter()
            .flat_map(|k| v["boundingBox"][k].as_array().cloned().unwrap_or_default())
            .collect();
        assert_bounds(&Value::Array(corners), AT_350, "/stac tileset");
    }
    let v = get_json(
        &engine,
        &format!("/stac/bounds?{both}&expression=t1_data%2Bt2_data&dem_url={dem}"),
    )
    .await;
    assert_bounds(&v["bounds"], AT_350, "expression selection");
}
