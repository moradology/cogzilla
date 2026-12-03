//! Regression tests for GitHub issue #1157:
//! `POST /cog/statistics?area_weighted=false&resampling=nearest` must not narrow wide samples
//! (`uint32`, `int32`, `float64`) to `f32` or misclassify valid pixels as nodata when they collide
//! with nodata in `f32` precision, and must agree with `GET /cog/statistics` and exact source values.

use crate::common;
use std::fs;
use std::path::Path;

use cogzilla_tiff::geotiff::{
    GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec, write_geotiff,
};
use common::{TempDir, get, post_json, test_engine};
use hyper::StatusCode;
use serde_json::{Value, json};

fn write_epsg4326_geotiff(
    path: &Path,
    width: u32,
    height: u32,
    sample: GeoTiffSample,
    layout: GeoTiffLayout,
    nodata: Option<&str>,
    raw: &[u8],
) {
    let bytes = write_geotiff(
        &GeoTiffSpec {
            width,
            height,
            bands: 1,
            sample,
            sample_format_tag: true,
            layout,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[],
            nodata,
            bbox: [0.0, 0.0, f64::from(width), f64::from(height)],
            epsg: 4326,
        },
        |buf| buf.extend_from_slice(raw),
    );
    fs::write(path, bytes).expect("write geotiff");
}

fn full_footprint_feature(width: u32, height: u32) -> Value {
    let w = f64::from(width);
    let h = f64::from(height);
    json!({
        "type": "Feature",
        "properties": {},
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[0.0, 0.0], [w, 0.0], [w, h], [0.0, h], [0.0, 0.0]]]
        }
    })
}

async fn get_and_post_b1(
    engine: &std::sync::Arc<cogzilla_api::TileEngine>,
    path: &Path,
    width: u32,
    height: u32,
) -> (Value, Value) {
    let url = path.to_string_lossy();
    let get_resp = get(engine, &format!("/cog/statistics?url={url}")).await;
    assert_eq!(get_resp.status, StatusCode::OK, "GET /cog/statistics failed");
    let get_json: Value = serde_json::from_slice(&get_resp.body).expect("GET json");

    let (post_status, post_json_body) = post_json(
        engine,
        &format!("/cog/statistics?url={url}&area_weighted=false&resampling=nearest"),
        &full_footprint_feature(width, height),
    )
    .await;
    assert_eq!(
        post_status, StatusCode::OK,
        "POST /cog/statistics failed: {post_json_body}"
    );
    (
        get_json["b1"].clone(),
        post_json_body["properties"]["statistics"]["b1"].clone(),
    )
}

#[tokio::test]
async fn post_cog_statistics_uint32_exact_nodata_and_sum_1157() {
    let dir = TempDir::new("post_cog_stats_u32_1157");
    let pixels: [u32; 6] = [16_777_217, 16_777_216, 16_777_219, 0, 17, 2_147_483_651];
    let raw: Vec<u8> = pixels.iter().flat_map(|v| v.to_le_bytes()).collect();
    let engine = test_engine();

    for (name, layout) in [
        ("u32_chunky.tif", GeoTiffLayout::Chunky),
        ("u32_planar.tif", GeoTiffLayout::Planar),
    ] {
        let path = dir.path().join(name);
        write_epsg4326_geotiff(
            &path,
            3,
            2,
            GeoTiffSample::U32,
            layout,
            Some("16777216"),
            &raw,
        );

        let (get_b1, post_b1) = get_and_post_b1(&engine, &path, 3, 2).await;
        for (label, b1) in [("GET", &get_b1), ("POST", &post_b1)] {
            assert_eq!(b1["count"].as_f64(), Some(5.0), "{name} {label} count: {b1}");
            assert_eq!(
                b1["masked_pixels"].as_f64(),
                Some(1.0),
                "{name} {label} masked_pixels: {b1}"
            );
            assert_eq!(b1["min"].as_f64(), Some(0.0), "{name} {label} min: {b1}");
            assert_eq!(
                b1["max"].as_f64(),
                Some(2_147_483_651.0),
                "{name} {label} max: {b1}"
            );
            assert_eq!(
                b1["sum"].as_f64(),
                Some(2_181_038_104.0),
                "{name} {label} sum: {b1}"
            );
        }
        for key in ["count", "masked_pixels", "min", "max", "sum"] {
            assert_eq!(
                post_b1[key].as_f64(),
                get_b1[key].as_f64(),
                "{name}: POST and GET disagree on {key}"
            );
        }
    }
}

#[tokio::test]
async fn post_cog_statistics_int32_exact_max_and_sum_1157() {
    let dir = TempDir::new("post_cog_stats_i32_1157");
    let pixels: [i32; 4] = [-100, 0, 16_777_217, 2_147_483_627];
    let raw: Vec<u8> = pixels.iter().flat_map(|v| v.to_le_bytes()).collect();
    let engine = test_engine();

    for (name, layout) in [
        ("i32_chunky.tif", GeoTiffLayout::Chunky),
        ("i32_planar.tif", GeoTiffLayout::Planar),
    ] {
        let path = dir.path().join(name);
        write_epsg4326_geotiff(&path, 2, 2, GeoTiffSample::I32, layout, None, &raw);

        let (get_b1, post_b1) = get_and_post_b1(&engine, &path, 2, 2).await;
        for (label, b1) in [("GET", &get_b1), ("POST", &post_b1)] {
            assert_eq!(b1["count"].as_f64(), Some(4.0), "{name} {label} count: {b1}");
            assert_eq!(
                b1["masked_pixels"].as_f64(),
                Some(0.0),
                "{name} {label} masked_pixels: {b1}"
            );
            assert_eq!(b1["min"].as_f64(), Some(-100.0), "{name} {label} min: {b1}");
            assert_eq!(
                b1["max"].as_f64(),
                Some(2_147_483_627.0),
                "{name} {label} max must not round to 2147483648: {b1}"
            );
            assert_eq!(
                b1["sum"].as_f64(),
                Some(2_164_260_744.0),
                "{name} {label} sum: {b1}"
            );
        }
        for key in ["count", "masked_pixels", "min", "max", "sum"] {
            assert_eq!(
                post_b1[key].as_f64(),
                get_b1[key].as_f64(),
                "{name}: POST and GET disagree on {key}"
            );
        }
    }
}

#[tokio::test]
async fn post_cog_statistics_float64_sub_f32_precision_1157() {
    let dir = TempDir::new("post_cog_stats_f64_1157");
    let pixels: [f64; 4] = [
        1_000_000.000_1,
        1_000_000.000_2,
        1_000_000.000_3,
        1_000_000.000_4,
    ];
    let raw: Vec<u8> = pixels.iter().flat_map(|v| v.to_le_bytes()).collect();
    let expected_sum: f64 = pixels.iter().sum();
    let engine = test_engine();

    for (name, layout) in [
        ("f64_chunky.tif", GeoTiffLayout::Chunky),
        ("f64_planar.tif", GeoTiffLayout::Planar),
    ] {
        let path = dir.path().join(name);
        write_epsg4326_geotiff(&path, 2, 2, GeoTiffSample::F64, layout, None, &raw);

        let (get_b1, post_b1) = get_and_post_b1(&engine, &path, 2, 2).await;
        for (label, b1) in [("GET", &get_b1), ("POST", &post_b1)] {
            assert_eq!(b1["count"].as_f64(), Some(4.0), "{name} {label} count: {b1}");
            assert_eq!(
                b1["masked_pixels"].as_f64(),
                Some(0.0),
                "{name} {label} masked_pixels: {b1}"
            );
            assert_eq!(
                b1["min"].as_f64(),
                Some(1_000_000.000_1),
                "{name} {label} min: {b1}"
            );
            assert_eq!(
                b1["max"].as_f64(),
                Some(1_000_000.000_4),
                "{name} {label} max: {b1}"
            );
            let sum = b1["sum"].as_f64().expect("sum f64");
            assert!(
                (sum - expected_sum).abs() < 1e-9,
                "{name} {label} sum {sum} != {expected_sum}"
            );
        }
        for key in ["count", "masked_pixels", "min", "max"] {
            assert_eq!(
                post_b1[key].as_f64(),
                get_b1[key].as_f64(),
                "{name}: POST and GET disagree on {key}"
            );
        }
        assert!(
            (post_b1["sum"].as_f64().unwrap() - get_b1["sum"].as_f64().unwrap()).abs() < 1e-9,
            "{name}: POST and GET disagree on sum"
        );
    }
}
