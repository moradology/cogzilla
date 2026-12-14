//! HTTP regression tests for issue #1285:
//! `POST /mosaic/register` must derive `bbox` from GeoJSON `geometry` when absent,
//! reject unusable FeatureCollection features with their index and `id`, refuse
//! zero-scene catalogs, and prefer raster assets over thumbnails/metadata.

use crate::common;
use common::{get_ok_json, post_json, test_engine};
use hyper::StatusCode;
use serde_json::json;

#[tokio::test]
async fn mosaic_register_derives_bbox_from_geometry_when_bbox_absent() {
    let engine = test_engine();
    let payload = json!({
        "name": "geom_only_cat",
        "catalog": {
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "id": "poly-scene",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[
                        [-122.5, 37.5],
                        [-122.1, 37.5],
                        [-122.1, 37.9],
                        [-122.5, 37.9],
                        [-122.5, 37.5]
                    ]]
                },
                "assets": {
                    "data": {
                        "href": "https://cdn.example/scene.tif",
                        "type": "image/tiff; application=geotiff; profile=cloud-optimized",
                        "roles": ["data"]
                    }
                }
            }]
        }
    });

    let (st, body) = post_json(&engine, "/mosaic/register", &payload).await;
    assert_eq!(st, StatusCode::OK, "expected 200 OK, got {st}: {body}");
    assert_eq!(body["scenes"], 1);
    let bounds = body["bounds"].as_array().expect("derived bounds array");
    assert_eq!(bounds.len(), 4);
    assert!((bounds[0].as_f64().unwrap() - (-122.5)).abs() < 1e-4);
    assert!((bounds[1].as_f64().unwrap() - 37.5).abs() < 1e-4);
    assert!((bounds[2].as_f64().unwrap() - (-122.1)).abs() < 1e-4);
    assert!((bounds[3].as_f64().unwrap() - 37.9).abs() < 1e-4);
}

#[tokio::test]
async fn mosaic_register_rejects_unusable_features_with_index_and_id() {
    let engine = test_engine();

    // 1. Feature with string bbox -> 400 naming index & id.
    let (st, body) = post_json(
        &engine,
        "/mosaic/register",
        &json!({
            "name": "bad_bbox_cat",
            "catalog": {
                "type": "FeatureCollection",
                "features": [{
                    "type": "Feature",
                    "id": "scene-str-bbox",
                    "bbox": ["-122.5", "37.5", "-122.1", "37.9"],
                    "assets": {
                        "data": { "href": "https://cdn.example/a.tif", "type": "image/tiff; application=geotiff" }
                    }
                }]
            }
        }),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "body: {body}");
    let detail = body.to_string();
    assert!(detail.contains("feature 0"), "missing index: {detail}");
    assert!(detail.contains("scene-str-bbox"), "missing id: {detail}");
    assert!(engine.get_catalog("bad_bbox_cat").is_none());

    // 2. Feature with empty assets: {} -> 400 naming index & id.
    let (st, body) = post_json(
        &engine,
        "/mosaic/register",
        &json!({
            "name": "empty_assets_cat",
            "catalog": {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "id": "good-0",
                        "bbox": [-122.5, 37.5, -122.1, 37.9],
                        "assets": { "visual": { "href": "https://cdn.example/good.tif" } }
                    },
                    {
                        "type": "Feature",
                        "id": "empty-1",
                        "bbox": [-122.5, 37.5, -122.1, 37.9],
                        "assets": {}
                    }
                ]
            }
        }),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "body: {body}");
    let detail = body.to_string();
    assert!(detail.contains("feature 1"), "missing index: {detail}");
    assert!(detail.contains("empty-1"), "missing id: {detail}");
    assert!(engine.get_catalog("empty_assets_cat").is_none());

    // 3. Bare string in features -> 400 naming index.
    let (st, body) = post_json(
        &engine,
        "/mosaic/register",
        &json!({
            "name": "bare_string_cat",
            "catalog": {
                "type": "FeatureCollection",
                "features": ["not-a-feature"]
            }
        }),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "body: {body}");
    let detail = body.to_string();
    assert!(detail.contains("feature 0"), "missing index: {detail}");
    assert!(engine.get_catalog("bare_string_cat").is_none());
}

#[tokio::test]
async fn mosaic_register_refuses_zero_scene_catalogs() {
    let engine = test_engine();

    for (name, catalog) in [
        (
            "empty_fc",
            json!({ "type": "FeatureCollection", "features": [] }),
        ),
        ("empty_arr", json!([])),
        (
            "empty_mj",
            json!({
                "mosaicjson": "0.0.3",
                "minzoom": 0,
                "maxzoom": 4,
                "tiles": {}
            }),
        ),
    ] {
        let (st, body) = post_json(
            &engine,
            "/mosaic/register",
            &json!({ "name": name, "catalog": catalog }),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{name}: {body}");
        assert!(engine.get_catalog(name).is_none());
    }
}

#[tokio::test]
async fn mosaic_register_rejects_thumbnail_only_and_prefers_geotiff_over_thumbnail() {
    let engine = test_engine();

    // 1. Thumbnail-only feature -> 400 naming index & id.
    let (st, body) = post_json(
        &engine,
        "/mosaic/register",
        &json!({
            "name": "thumb_only_cat",
            "catalog": {
                "type": "FeatureCollection",
                "features": [{
                    "type": "Feature",
                    "id": "png-only-scene",
                    "bbox": [-122.5, 37.5, -122.1, 37.9],
                    "assets": {
                        "thumbnail": {
                            "href": "https://cdn.example/thumb.png",
                            "type": "image/png",
                            "roles": ["thumbnail"]
                        }
                    }
                }]
            }
        }),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "body: {body}");
    let detail = body.to_string();
    assert!(detail.contains("feature 0"), "missing index: {detail}");
    assert!(detail.contains("png-only-scene"), "missing id: {detail}");
    assert!(engine.get_catalog("thumb_only_cat").is_none());

    // 2. Thumbnail + GeoTIFF -> 200 OK and selects the GeoTIFF asset.
    let (st, body) = post_json(
        &engine,
        "/mosaic/register",
        &json!({
            "name": "thumb_plus_cog_cat",
            "catalog": {
                "type": "FeatureCollection",
                "features": [{
                    "type": "Feature",
                    "id": "mixed-scene",
                    "bbox": [-122.5, 37.5, -122.1, 37.9],
                    "assets": {
                        "thumbnail": {
                            "href": "https://cdn.example/thumb.png",
                            "type": "image/png",
                            "roles": ["thumbnail"]
                        },
                        "analytic": {
                            "href": "https://cdn.example/analytic.tif",
                            "type": "image/tiff; application=geotiff; profile=cloud-optimized",
                            "roles": ["data"]
                        }
                    }
                }]
            }
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "body: {body}");
    assert_eq!(body["scenes"], 1);

    let assets = get_ok_json(
        &engine,
        "/mosaic/thumb_plus_cog_cat/point/-122.3,37.7/assets",
    )
    .await;
    assert_eq!(assets, json!(["https://cdn.example/analytic.tif"]));
}
