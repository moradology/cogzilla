//! HTTP E2E parity tests for issue #1188:
//! GeoParquet mosaics must only enable coverage-based early exit / scene skipping for
//! `pixel_selection=first`, returning all overlapping scenes (matching STAC FeatureCollection)
//! for `count`, `mean`, `highest`, `lowest`, etc., with no query-cache collisions when `first`
//! is queried before folding selections on the same tile or bbox.

use crate::common;
use std::sync::Arc;

use cogzilla_catalog::geoparquet::test_fixtures::build_custom_stac_geoparquet;
use common::{MockHttpRangeServer, get, get_ok_json, post_json, post_json_raw};
use hyper::StatusCode;
use serde_json::json;

fn mk_constant_f32_tif(bbox: [f64; 4], w: u32, h: u32, val: f32) -> Vec<u8> {
    common::GeoTiffBuilder::new(w, h)
        .geo_4326_bbox(bbox)
        .pixels_f32(&vec![val; (w as usize) * (h as usize)])
        .build()
}

fn decode_f32_le(bytes: &[u8]) -> Vec<f32> {
    assert_eq!(
        bytes.len() % 4,
        0,
        "expected f32 buffer, got {} bytes",
        bytes.len()
    );
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn assert_all_finite_approx(vals: &[f32], expected: f32, tol: f32, label: &str) {
    assert!(!vals.is_empty(), "{label}: empty pixel buffer");
    for (i, &v) in vals.iter().enumerate() {
        assert!(
            v.is_finite() && (v - expected).abs() <= tol,
            "{label}: pixel {i} expected {expected} (±{tol}), got {v}"
        );
    }
}

fn run_on_large_stack<F>(f: F)
where
    F: std::future::Future<Output = ()> + Send + 'static,
{
    let handle = std::thread::Builder::new()
        .stack_size(8 * 1024 * 1024)
        .spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            rt.block_on(f);
        })
        .unwrap();
    handle.join().unwrap();
}

#[test]
fn geoparquet_pixel_selection_matches_feature_collection_1188() {
    run_on_large_stack(geoparquet_pixel_selection_matches_feature_collection_1188_impl());
}

async fn geoparquet_pixel_selection_matches_feature_collection_1188_impl() {
    let srv = MockHttpRangeServer::start().await;

    // 6 identical overlapping COGs covering WebMercatorQuad tile 3/4/3 (lon 0..45, lat 0..40.98)
    // and bbox [5, 5, 20, 20]: 5 with value 5.0 and 1 (last) with value 9.0.
    let scene_bbox = [-2.0, -2.0, 48.0, 44.0];
    let scene_vals: [f32; 6] = [5.0, 5.0, 5.0, 5.0, 5.0, 9.0];
    let mut urls = Vec::with_capacity(6);
    for (i, &val) in scene_vals.iter().enumerate() {
        let path = format!("/scene{i}.tif");
        let url = srv
            .put(
                &path,
                mk_constant_f32_tif(scene_bbox, 64, 64, val),
                "\"v1\"",
            )
            .await;
        urls.push(url);
    }

    let gp_specs: Vec<([f64; 4], &str)> = urls.iter().map(|u| (scene_bbox, u.as_str())).collect();
    let (pfile, _) = build_custom_stac_geoparquet(&gp_specs);
    let cat_url = srv.put("/overlap.parquet", pfile, "\"gp-1\"").await;

    let fc_features: Vec<serde_json::Value> = urls
        .iter()
        .enumerate()
        .map(|(i, u)| {
            json!({
                "type": "Feature",
                "id": format!("scene{i}"),
                "bbox": scene_bbox,
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[
                        [scene_bbox[0], scene_bbox[1]],
                        [scene_bbox[2], scene_bbox[1]],
                        [scene_bbox[2], scene_bbox[3]],
                        [scene_bbox[0], scene_bbox[3]],
                        [scene_bbox[0], scene_bbox[1]]
                    ]]
                },
                "properties": {},
                "assets": {
                    "visual": { "href": u, "type": "image/tiff; application=geotiff" }
                }
            })
        })
        .collect();

    let engine = Arc::new(cogzilla_server::TileEngine::new(8 * 1024 * 1024));

    let (st_gp, reg_gp) = Box::pin(post_json(
        &engine,
        "/mosaic/register",
        &json!({
            "name": "gp_overlap",
            "geoparquet_url": cat_url,
            "assets": ["visual"],
        }),
    ))
    .await;
    assert_eq!(st_gp, StatusCode::OK);
    assert_eq!(reg_gp["scenes"], 6);

    let (st_fc, reg_fc) = Box::pin(post_json(
        &engine,
        "/mosaic/register",
        &json!({
            "name": "fc_overlap",
            "catalog": {
                "type": "FeatureCollection",
                "features": fc_features,
            },
        }),
    ))
    .await;
    assert_eq!(st_fc, StatusCode::OK);
    assert_eq!(reg_fc["scenes"], 6);

    let expected_mean = (5.0_f32 * 5.0 + 9.0) / 6.0;

    // -------------------------------------------------------------------------
    // 1. /mosaic/{name}/tiles: query `first` BEFORE `count`, `mean`, `highest`,
    //    `lowest` on the exact same tile to verify no query-cache collision.
    // -------------------------------------------------------------------------
    let tile_cases: &[(&str, f32, bool)] = &[
        ("first", 5.0, true),
        ("count", 6.0, false),
        ("mean", expected_mean, false),
        ("highest", 9.0, false),
        ("lowest", 5.0, false),
    ];

    for &(ps, expected, expect_pruned_gp) in tile_cases {
        let gp_uri = format!(
            "/mosaic/gp_overlap/tiles/WebMercatorQuad/3/4/3.f32?return_mask=false&pixel_selection={ps}"
        );
        let fc_uri = format!(
            "/mosaic/fc_overlap/tiles/WebMercatorQuad/3/4/3.f32?return_mask=false&pixel_selection={ps}"
        );

        let r_gp = Box::pin(get(&engine, &gp_uri)).await;
        let r_fc = Box::pin(get(&engine, &fc_uri)).await;
        assert_eq!(r_gp.status, StatusCode::OK, "gp tile {ps}");
        assert_eq!(r_fc.status, StatusCode::OK, "fc tile {ps}");

        let gp_vals = decode_f32_le(&r_gp.body);
        let fc_vals = decode_f32_le(&r_fc.body);
        assert_eq!(
            gp_vals.len(),
            fc_vals.len(),
            "tile pixel count mismatch for {ps}"
        );
        assert_all_finite_approx(&gp_vals, expected, 1e-3, &format!("gp tile {ps}"));
        assert_all_finite_approx(&fc_vals, expected, 1e-3, &format!("fc tile {ps}"));

        let gp_assets = r_gp.header("x-assets").unwrap_or("");
        if expect_pruned_gp {
            assert!(
                gp_assets.contains("scene0.tif") && !gp_assets.contains("scene5.tif"),
                "expected coverage-pruned x-assets for first, got: {gp_assets}"
            );
        } else {
            for i in 0..6 {
                let needle = format!("scene{i}.tif");
                assert!(
                    gp_assets.contains(&needle),
                    "tile {ps}: missing {needle} in GeoParquet x-assets: {gp_assets}"
                );
            }
        }
    }

    // Stateless /mosaic/tiles?url=... also respects pixel_selection=count / highest.
    let r_stateless_count = Box::pin(get(
        &engine,
        &format!(
            "/mosaic/tiles/WebMercatorQuad/3/4/3.f32?url={cat_url}&assets=visual&return_mask=false&pixel_selection=count"
        ),
    ))
    .await;
    assert_eq!(r_stateless_count.status, StatusCode::OK);
    assert_all_finite_approx(
        &decode_f32_le(&r_stateless_count.body),
        6.0,
        1e-3,
        "stateless tile count",
    );

    // -------------------------------------------------------------------------
    // 2. /mosaic/{name}/bbox: query `first` BEFORE `count`, `mean`, `highest`,
    //    `lowest` on the exact same bbox to verify no query-cache collision.
    // -------------------------------------------------------------------------
    for &(ps, expected, _) in tile_cases {
        let gp_uri = format!(
            "/mosaic/gp_overlap/bbox/5,5,20,20/16x16.f32?return_mask=false&pixel_selection={ps}"
        );
        let fc_uri = format!(
            "/mosaic/fc_overlap/bbox/5,5,20,20/16x16.f32?return_mask=false&pixel_selection={ps}"
        );

        let r_gp = Box::pin(get(&engine, &gp_uri)).await;
        let r_fc = Box::pin(get(&engine, &fc_uri)).await;
        assert_eq!(r_gp.status, StatusCode::OK, "gp bbox {ps}");
        assert_eq!(r_fc.status, StatusCode::OK, "fc bbox {ps}");

        let gp_vals = decode_f32_le(&r_gp.body);
        let fc_vals = decode_f32_le(&r_fc.body);
        assert_all_finite_approx(&gp_vals, expected, 1e-3, &format!("gp bbox {ps}"));
        assert_all_finite_approx(&fc_vals, expected, 1e-3, &format!("fc bbox {ps}"));
    }

    // -------------------------------------------------------------------------
    // 3. /mosaic/{name}/feature: `first` before `count` & `highest`.
    // -------------------------------------------------------------------------
    let poly = json!({
        "type": "Feature",
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[5.0, 5.0], [20.0, 5.0], [20.0, 20.0], [5.0, 20.0], [5.0, 5.0]]]
        },
        "properties": {}
    });
    for &(ps, expected) in &[
        ("first", 5.0),
        ("count", 6.0),
        ("highest", 9.0),
        ("mean", expected_mean),
    ] {
        let r_gp = Box::pin(post_json_raw(
            &engine,
            &format!("/mosaic/gp_overlap/feature/16x16.f32?return_mask=false&pixel_selection={ps}"),
            &poly,
        ))
        .await;
        assert_eq!(r_gp.status, StatusCode::OK, "gp feature {ps}");
        assert_all_finite_approx(
            &decode_f32_le(&r_gp.body),
            expected,
            1e-3,
            &format!("gp feature {ps}"),
        );
    }

    // -------------------------------------------------------------------------
    // 4. /mosaic/{name}/statistics: `first` before `highest` and `mean`.
    // -------------------------------------------------------------------------
    let gp_stats_first = Box::pin(get_ok_json(
        &engine,
        "/mosaic/gp_overlap/statistics?pixel_selection=first&max_size=32",
    ))
    .await;
    assert!((gp_stats_first["b1"]["mean"].as_f64().unwrap() - 5.0).abs() < 1e-3);

    let gp_stats_highest = Box::pin(get_ok_json(
        &engine,
        "/mosaic/gp_overlap/statistics?pixel_selection=highest&max_size=32",
    ))
    .await;
    assert!((gp_stats_highest["b1"]["mean"].as_f64().unwrap() - 9.0).abs() < 1e-3);

    let gp_stats_mean = Box::pin(get_ok_json(
        &engine,
        "/mosaic/gp_overlap/statistics?pixel_selection=mean&max_size=32",
    ))
    .await;
    assert!(
        (gp_stats_mean["b1"]["mean"].as_f64().unwrap() - f64::from(expected_mean)).abs() < 1e-3
    );

    // -------------------------------------------------------------------------
    // 5. /mosaic/{name}/point and /assets return all 6 intersecting scenes.
    // -------------------------------------------------------------------------
    let gp_pt = Box::pin(get_ok_json(&engine, "/mosaic/gp_overlap/point/10,10")).await;
    assert_eq!(gp_pt["assets"].as_array().unwrap().len(), 6);

    let gp_tile_assets = Box::pin(get_ok_json(
        &engine,
        "/mosaic/gp_overlap/tiles/WebMercatorQuad/3/4/3/assets",
    ))
    .await;
    assert_eq!(gp_tile_assets.as_array().unwrap().len(), 6);

    srv.abort();
}
