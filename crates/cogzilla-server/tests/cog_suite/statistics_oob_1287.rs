//! Regression tests for #1287: a statistics FeatureCollection containing a polygon outside
//! the dataset/mosaic (or a single outside Feature) must return `200 OK` with empty statistics
//! in place across every route family (`/cog`, `/stac`, `/zarr`, `/mosaicjson`, `/mosaic/{name}`
//! for both JSON and GeoParquet catalogs).

use crate::common;
use cogzilla_catalog::geoparquet::test_fixtures::build_custom_stac_geoparquet;
use common::{
    GeoTiffBuilder, Grid4326, MockHttpRangeServer, TempDir, post_json, test_engine,
    write_zarr_v3_f32_4326,
};
use hyper::StatusCode;
use serde_json::{Value, json};

fn rect_feature(id: &str, bbox: [f64; 4]) -> Value {
    let [w, s, e, n] = bbox;
    json!({
        "type": "Feature",
        "id": id,
        "properties": { "name": id },
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]
        }
    })
}

fn three_polygon_fc() -> Value {
    json!({
        "type": "FeatureCollection",
        "features": [
            rect_feature("inside-1", [0.1, 0.1, 0.4, 0.4]),
            rect_feature("outside", [10.0, 10.0, 10.5, 10.5]),
            rect_feature("inside-2", [0.5, 0.5, 0.9, 0.9]),
        ]
    })
}

fn assert_empty_band(band: &Value, ctx: &str) {
    assert_eq!(
        band["count"].as_f64(),
        Some(0.0),
        "{ctx}: count must be 0: {band}"
    );
    assert_eq!(
        band["valid_percent"].as_f64(),
        Some(0.0),
        "{ctx}: valid_percent must be 0.0: {band}"
    );
    assert_eq!(
        band["valid_pixels"].as_f64(),
        Some(0.0),
        "{ctx}: valid_pixels must be 0: {band}"
    );
    assert!(band["min"].is_null(), "{ctx}: min must be null: {band}");
    assert!(band["max"].is_null(), "{ctx}: max must be null: {band}");
    assert!(band["mean"].is_null(), "{ctx}: mean must be null: {band}");
}

fn assert_fc_and_single_parity(
    fc_body: &Value,
    single_body: &Value,
    expected_bands: &[&str],
    route: &str,
) {
    assert_eq!(
        fc_body["type"], "FeatureCollection",
        "{route}: expected FeatureCollection"
    );
    let feats = fc_body["features"].as_array().expect("features array");
    assert_eq!(feats.len(), 3, "{route}: expected 3 features");

    for band in expected_bands {
        let c0 = feats[0]["properties"]["statistics"][band]["count"]
            .as_f64()
            .unwrap_or(0.0);
        let c2 = feats[2]["properties"]["statistics"][band]["count"]
            .as_f64()
            .unwrap_or(0.0);
        assert!(
            c0 > 0.0,
            "{route}: feature 0 {band} count should be > 0, got {c0}"
        );
        assert!(
            c2 > 0.0,
            "{route}: feature 2 {band} count should be > 0, got {c2}"
        );
        assert_empty_band(
            &feats[1]["properties"]["statistics"][band],
            &format!("{route} fc[1].{band}"),
        );
    }

    assert_eq!(
        single_body["type"], "Feature",
        "{route}: single outside must return Feature"
    );
    let single_stats = &single_body["properties"]["statistics"];
    let fc_outside_stats = &feats[1]["properties"]["statistics"];
    assert_eq!(
        single_stats, fc_outside_stats,
        "{route}: single outside Feature statistics must match its FeatureCollection entry"
    );
    for band in expected_bands {
        assert_empty_band(&single_stats[band], &format!("{route} single.{band}"));
    }
}

fn mk_rgb_cog(bbox: [f64; 4], w: u32, h: u32) -> Vec<u8> {
    let n = (w as usize) * (h as usize);
    let mut rgb = Vec::with_capacity(n * 3);
    for i in 0..n {
        rgb.push(((i % 200) + 10) as u8);
        rgb.push((((i * 3) % 200) + 20) as u8);
        rgb.push((((i * 7) % 200) + 30) as u8);
    }
    GeoTiffBuilder::new(w, h)
        .bands(3)
        .photometric(2)
        .geo_4326_bbox(bbox)
        .pixels_u8(&rgb)
        .build()
}

#[tokio::test]
async fn statistics_oob_polygon_returns_empty_stats_across_all_route_families() {
    let tmp = TempDir::new("stats_oob_1287");
    let cog_path = tmp.join("scene.tif");
    std::fs::write(&cog_path, mk_rgb_cog([0.0, 0.0, 1.0, 1.0], 64, 64)).unwrap();
    let cog_url = cog_path.to_string_lossy().to_string();

    // STAC item pointing at the 3-band COG.
    let stac_path = tmp.join("item.json");
    let stac_item = json!({
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": "item-1",
        "bbox": [0.0, 0.0, 1.0, 1.0],
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]]
        },
        "properties": { "datetime": "2025-01-01T00:00:00Z" },
        "assets": {
            "data": { "href": cog_url, "type": "image/tiff; application=geotiff" }
        }
    });
    std::fs::write(&stac_path, serde_json::to_vec(&stac_item).unwrap()).unwrap();
    let stac_url = stac_path.to_string_lossy().to_string();

    // Zarr v3 store covering [0.0, 0.0, 1.0, 1.0].
    let zarr_dir = tmp.join("grid.zarr");
    write_zarr_v3_f32_4326(
        &zarr_dir,
        "temp",
        Grid4326 {
            width: 64,
            height: 64,
            origin_lon: 0.0,
            origin_lat: 1.0,
            px_w: 1.0 / 64.0,
            px_h: 1.0 / 64.0,
        },
        (32, 32),
        |gx, gy| 10.0 + gx as f32 + gy as f32,
    );
    let zarr_url = zarr_dir.to_string_lossy().to_string();

    // MosaicJSON pointing at the COG (quadkey "122222" covers [0, 0]..[1.40625, 1.40625] at z=6,
    // wait: at z=0 quadkey "" covers the whole world, or z=1 quadkey "1" covers [0..180, 0..85]).
    // Use z=6 quadkey covering [0.0, 0.0, 1.0, 1.0] ONLY so [10.0, 10.0, 10.5, 10.5] hits zero scenes!
    let mj_path = tmp.join("mosaic.json");
    let mj = json!({
        "mosaicjson": "0.0.3",
        "version": "1.0.0",
        "minzoom": 6,
        "maxzoom": 12,
        "quadkey_zoom": 6,
        "bounds": [0.0, 0.0, 1.0, 1.0],
        "tiles": {
            "122222": [cog_url]
        }
    });
    std::fs::write(&mj_path, serde_json::to_vec(&mj).unwrap()).unwrap();
    let mj_url = mj_path.to_string_lossy().to_string();

    // GeoParquet catalog served over MockHttpRangeServer.
    let srv = MockHttpRangeServer::start().await;
    let http_cog_url = srv
        .put(
            "/scene.tif",
            mk_rgb_cog([0.0, 0.0, 1.0, 1.0], 64, 64),
            "\"e1\"",
        )
        .await;
    let (gp_bytes, _) = build_custom_stac_geoparquet(&[([0.0, 0.0, 1.0, 1.0], &http_cog_url)]);
    let gp_url = srv.put("/catalog.parquet", gp_bytes, "\"e1\"").await;

    let engine = test_engine();
    let fc = three_polygon_fc();
    let single_outside = rect_feature("outside", [10.0, 10.0, 10.5, 10.5]);

    // Register both JSON catalog and GeoParquet catalog under /mosaic/{name}.
    let (st, reg_json) = post_json(
        &engine,
        "/mosaic/register",
        &json!({
            "name": "json_cat_1287",
            "catalog": {
                "type": "FeatureCollection",
                "features": [stac_item]
            }
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "register json catalog: {reg_json}");

    let (st, _) = post_json(
        &engine,
        "/mosaic/register",
        &json!({
            "name": "gp_cat_1287",
            "geoparquet_url": gp_url,
            "assets": ["visual"]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    // 1. /cog/statistics
    let (st_fc, fc_resp) = post_json(&engine, &format!("/cog/statistics?url={cog_url}"), &fc).await;
    assert_eq!(st_fc, StatusCode::OK, "cog fc: {fc_resp}");
    let (st_s, s_resp) = post_json(
        &engine,
        &format!("/cog/statistics?url={cog_url}"),
        &single_outside,
    )
    .await;
    assert_eq!(st_s, StatusCode::OK, "cog single: {s_resp}");
    assert_fc_and_single_parity(&fc_resp, &s_resp, &["b1", "b2", "b3"], "/cog/statistics");

    // 2. /stac/statistics
    let (st_fc, fc_resp) = post_json(
        &engine,
        &format!("/stac/statistics?url={stac_url}&assets=data"),
        &fc,
    )
    .await;
    assert_eq!(st_fc, StatusCode::OK, "stac fc: {fc_resp}");
    let (st_s, s_resp) = post_json(
        &engine,
        &format!("/stac/statistics?url={stac_url}&assets=data"),
        &single_outside,
    )
    .await;
    assert_eq!(st_s, StatusCode::OK, "stac single: {s_resp}");
    assert_fc_and_single_parity(&fc_resp, &s_resp, &["b1", "b2", "b3"], "/stac/statistics");

    // 3. /zarr/statistics + /zarr/feature OOB message check
    let (st_fc, fc_resp) =
        post_json(&engine, &format!("/zarr/statistics?url={zarr_url}"), &fc).await;
    assert_eq!(st_fc, StatusCode::OK, "zarr fc: {fc_resp}");
    let (st_s, s_resp) = post_json(
        &engine,
        &format!("/zarr/statistics?url={zarr_url}"),
        &single_outside,
    )
    .await;
    assert_eq!(st_s, StatusCode::OK, "zarr single: {s_resp}");
    assert_fc_and_single_parity(&fc_resp, &s_resp, &["b1"], "/zarr/statistics");

    // On /zarr/feature (image crop), OOB still returns 404 with a clean geometry message (not a
    // storage "store or key ... not found at origin" wrapper).
    let (st_feat, feat_resp) = post_json(
        &engine,
        &format!("/zarr/feature.png?url={zarr_url}"),
        &single_outside,
    )
    .await;
    assert_eq!(
        st_feat,
        StatusCode::NOT_FOUND,
        "zarr feature oob: {feat_resp}"
    );
    let detail = feat_resp["detail"].as_str().unwrap_or("");
    assert!(
        detail.contains("does not intersect Zarr dataset bounds"),
        "expected geometry message, got: {detail}"
    );
    assert!(
        !detail.contains("store or key"),
        "must not wrap geometry error in storage template: {detail}"
    );

    // 4. /mosaicjson/statistics (MosaicJSON)
    let (st_fc, fc_resp) = post_json(
        &engine,
        &format!("/mosaicjson/statistics?url={mj_url}"),
        &fc,
    )
    .await;
    assert_eq!(st_fc, StatusCode::OK, "mosaicjson fc: {fc_resp}");
    let (st_s, s_resp) = post_json(
        &engine,
        &format!("/mosaicjson/statistics?url={mj_url}"),
        &single_outside,
    )
    .await;
    assert_eq!(st_s, StatusCode::OK, "mosaicjson single: {s_resp}");
    assert_fc_and_single_parity(
        &fc_resp,
        &s_resp,
        &["b1", "b2", "b3"],
        "/mosaicjson/statistics",
    );

    // Invalid band index must still fail with 400 even when the feature is outside the mosaic.
    let (st_bad, bad_resp) = post_json(
        &engine,
        &format!("/mosaicjson/statistics?url={mj_url}&bidx=99"),
        &single_outside,
    )
    .await;
    assert_eq!(
        st_bad,
        StatusCode::BAD_REQUEST,
        "mosaicjson bad bidx: {bad_resp}"
    );

    // 5. /mosaic/{name}/statistics (registered JSON catalog)
    let (st_fc, fc_resp) = post_json(&engine, "/mosaic/json_cat_1287/statistics", &fc).await;
    assert_eq!(st_fc, StatusCode::OK, "mosaic json cat fc: {fc_resp}");
    let (st_s, s_resp) =
        post_json(&engine, "/mosaic/json_cat_1287/statistics", &single_outside).await;
    assert_eq!(st_s, StatusCode::OK, "mosaic json cat single: {s_resp}");
    assert_fc_and_single_parity(
        &fc_resp,
        &s_resp,
        &["b1", "b2", "b3"],
        "/mosaic/json_cat_1287/statistics",
    );

    // 6. /mosaic/{name}/statistics (registered GeoParquet catalog)
    let (st_fc, fc_resp) = post_json(&engine, "/mosaic/gp_cat_1287/statistics", &fc).await;
    assert_eq!(st_fc, StatusCode::OK, "mosaic gp cat fc: {fc_resp}");
    let (st_s, s_resp) =
        post_json(&engine, "/mosaic/gp_cat_1287/statistics", &single_outside).await;
    assert_eq!(st_s, StatusCode::OK, "mosaic gp cat single: {s_resp}");
    assert_fc_and_single_parity(
        &fc_resp,
        &s_resp,
        &["b1", "b2", "b3"],
        "/mosaic/gp_cat_1287/statistics",
    );

    // 7. /mosaicjson/statistics with pixel_selection=count (single "b1" count band)
    let (st_fc, fc_resp) = post_json(
        &engine,
        &format!("/mosaicjson/statistics?url={mj_url}&pixel_selection=count"),
        &fc,
    )
    .await;
    assert_eq!(st_fc, StatusCode::OK, "mosaicjson count fc: {fc_resp}");
    let (st_s, s_resp) = post_json(
        &engine,
        &format!("/mosaicjson/statistics?url={mj_url}&pixel_selection=count"),
        &single_outside,
    )
    .await;
    assert_eq!(st_s, StatusCode::OK, "mosaicjson count single: {s_resp}");
    assert_fc_and_single_parity(
        &fc_resp,
        &s_resp,
        &["b1"],
        "/mosaicjson/statistics (pixel_selection=count)",
    );
}

#[tokio::test]
async fn disjoint_cog_bbox_still_reports_out_of_bounds() {
    let tmp = TempDir::new("bbox_oob_3228");
    let path = tmp.join("scene.tif");
    std::fs::write(&path, mk_rgb_cog([10., 10., 12., 12.], 2, 2)).unwrap();
    let engine = test_engine();
    let (status, body) = common::get_json(
        &engine,
        &format!("/cog/bbox/13,10,15,12/2x2.png?url={}", path.display()),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
    assert!(
        body["detail"]
            .as_str()
            .unwrap()
            .contains("outside dataset bounds"),
        "{body}"
    );
}
