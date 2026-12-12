//! Relocated HTTP E2E tests for STAC-GeoParquet mosaic registration, stateless queries,
//! SSRF protection, multi-asset route parity, and CQL2 pruning (#853).

use crate::common;
use std::sync::Arc;

use cogzilla_catalog::cql2::parse_rfc3339_to_utc_ns;
use cogzilla_catalog::geoparquet::test_fixtures::{
    RichStacRow, build_custom_stac_geoparquet, build_rich_stac_geoparquet,
};
use common::{MockHttpRangeServer, get, get_ok_json, post_json, post_json_raw};
use hyper::StatusCode;
use serde_json::json;

fn mk_synthetic_scene_tif(bbox: [f64; 4], w: u32, h: u32, west_cool: bool) -> Vec<u8> {
    let pixels = (w as usize) * (h as usize);
    let mut rgba = vec![255u8; 4 * pixels];
    for r in 0..h as usize {
        for c in 0..w as usize {
            let u = c as f64 / (w.saturating_sub(1).max(1) as f64);
            let v = r as f64 / (h.saturating_sub(1).max(1) as f64);
            let wave = ((u * 8.0).sin() * (v * 6.0).cos()) * 20.0;
            let idx = (r * (w as usize) + c) * 4;
            if west_cool {
                rgba[idx] = (30.0 + 60.0 * u + wave).clamp(0.0, 255.0) as u8;
                rgba[idx + 1] = (95.0 + 95.0 * (1.0 - v) + wave * 0.6).clamp(0.0, 255.0) as u8;
                rgba[idx + 2] = (155.0 + 75.0 * v).clamp(0.0, 255.0) as u8;
            } else {
                rgba[idx] = (175.0 + 65.0 * u + wave * 0.5).clamp(0.0, 255.0) as u8;
                rgba[idx + 1] = (110.0 + 80.0 * (1.0 - v) + wave * 0.8).clamp(0.0, 255.0) as u8;
                rgba[idx + 2] = (45.0 + 40.0 * (1.0 - u)).clamp(0.0, 255.0) as u8;
            }
        }
    }
    common::GeoTiffBuilder::new(w, h)
        .bands(4)
        .photometric(2)
        .extra_samples(2)
        .geo_4326_bbox(bbox)
        .pixels_u8(&rgba)
        .build()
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
fn geoparquet_http_mosaic_register_stateless_and_ssrf_e2e() {
    run_on_large_stack(geoparquet_http_mosaic_register_stateless_and_ssrf_e2e_impl());
}

async fn geoparquet_http_mosaic_register_stateless_and_ssrf_e2e_impl() {
    let srv = MockHttpRangeServer::start().await;
    let base = srv.base_url.clone();

    let (u0, u1, u2, u3) = (
        format!("{base}/scene0.tif"),
        format!("{base}/scene1.tif"),
        format!("{base}/scene2.tif"),
        format!("{base}/scene3.tif"),
    );
    let (pfile, spans) = build_custom_stac_geoparquet(&[
        ([-100.0, -20.0, -50.0, 20.0], &u0),
        ([-2.0, -2.0, 25.0, 44.0], &u1),
        ([22.0, -2.0, 48.0, 44.0], &u2),
        ([-2.0, -2.0, 48.0, 44.0], &u3),
    ]);
    let (ssrf_pfile, _) =
        build_custom_stac_geoparquet(&[([-2.0, -2.0, 48.0, 44.0], "file:///etc/passwd")]);

    let (rg0_span, rg3_span) = (spans[0], spans[3]);
    let cat_url = srv.put("/catalog.parquet", pfile, "\"gp-1\"").await;
    srv.put("/ssrf.parquet", ssrf_pfile, "\"gp-1\"").await;
    srv.put(
        "/scene0.tif",
        mk_synthetic_scene_tif([-100.0, -20.0, -50.0, 20.0], 64, 64, true),
        "\"gp-1\"",
    )
    .await;
    srv.put(
        "/scene1.tif",
        mk_synthetic_scene_tif([-2.0, -2.0, 25.0, 44.0], 128, 128, true),
        "\"gp-1\"",
    )
    .await;
    srv.put(
        "/scene2.tif",
        mk_synthetic_scene_tif([22.0, -2.0, 48.0, 44.0], 128, 128, false),
        "\"gp-1\"",
    )
    .await;
    srv.put(
        "/scene3.tif",
        mk_synthetic_scene_tif([-2.0, -2.0, 48.0, 44.0], 64, 64, false),
        "\"gp-1\"",
    )
    .await;

    let engine = Arc::new(cogzilla_server::TileEngine::new(8 * 1024 * 1024));

    let (st, reg_json) = Box::pin(post_json(
        &engine,
        "/mosaic/register",
        &json!({ "name": "s2_med", "geoparquet_url": cat_url, "assets": ["visual"] }),
    ))
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(reg_json["scenes"], 4);
    assert_eq!(reg_json["bounds"], json!([-100.0, -20.0, 48.0, 44.0]));
    assert_eq!(
        Box::pin(get(&engine, "/mosaic/s2_med/bounds")).await.status,
        StatusCode::OK
    );

    let r_tile = Box::pin(get(
        &engine,
        "/mosaic/s2_med/tiles/WebMercatorQuad/3/4/3.png",
    ))
    .await;
    assert_eq!(r_tile.status, StatusCode::OK);
    let x_assets = r_tile.header("x-assets").unwrap_or("");
    assert!(
        x_assets.contains("scene1.tif") && x_assets.contains("scene2.tif"),
        "unexpected X-Assets: {x_assets}"
    );
    assert!(
        !x_assets.contains("scene0.tif") && !x_assets.contains("scene3.tif"),
        "pruned/skipped assets leaked: {x_assets}"
    );
    assert!(r_tile.body.starts_with(b"\x89PNG"));
    assert_eq!(
        (
            srv.stats
                .count_range_overlaps("/catalog.parquet", rg0_span, None),
            srv.stats
                .count_range_overlaps("/catalog.parquet", rg3_span, None),
            srv.stats.count_path_hits("/scene0.tif"),
            srv.stats.count_path_hits("/scene3.tif"),
        ),
        (0, 0, 0, 0)
    );

    let r_stateless = Box::pin(get(
        &engine,
        &format!("/mosaic/tiles/WebMercatorQuad/3/4/3.png?url={cat_url}&assets=visual"),
    ))
    .await;
    assert_eq!(r_stateless.status, StatusCode::OK);
    assert_eq!(r_stateless.body, r_tile.body);

    assert_eq!(
        Box::pin(get(
            &engine,
            &format!(
                "/mosaic/tiles/WebMercatorQuad/3/4/3.png?url={base}/ssrf.parquet&assets=visual"
            )
        ))
        .await
        .status,
        StatusCode::FORBIDDEN
    );

    if let Ok(path) = std::env::var("COGZILLA_WRITE_GEOPARQUET_PREVIEW")
        && !path.is_empty()
    {
        std::fs::write(&path, &r_tile.body).unwrap();
    }
    srv.abort();
}

fn mk_single_band_tif(bbox: [f64; 4], w: u32, h: u32, val: f64) -> Vec<u8> {
    common::GeoTiffBuilder::new(w, h)
        .geo_4326_bbox(bbox)
        .pixels_f32(&vec![val as f32; (w as usize) * (h as usize)])
        .build()
}

#[test]
fn partitioned_mosaic_full_route_parity_multi_asset_and_cql2_e2e() {
    run_on_large_stack(partitioned_mosaic_full_route_parity_multi_asset_and_cql2_e2e_impl());
}

async fn partitioned_mosaic_full_route_parity_multi_asset_and_cql2_e2e_impl() {
    let ts_may = parse_rfc3339_to_utc_ns("2024-05-10T12:00:00Z").unwrap().0 / 1_000_000;
    let ts_jun1 = parse_rfc3339_to_utc_ns("2024-06-10T12:00:00Z").unwrap().0 / 1_000_000;
    let ts_jun2 = parse_rfc3339_to_utc_ns("2024-06-15T12:00:00Z").unwrap().0 / 1_000_000;

    let srv = MockHttpRangeServer::start().await;
    let base = srv.base_url.clone();

    let (part_may, _) = build_rich_stac_geoparquet(
        &[vec![RichStacRow {
            id: "may_item",
            collection: "s2",
            bbox: [-8.0, -8.0, 8.0, 8.0],
            datetime_ms: ts_may as i64,
            cloud_cover: 2.0,
            platform: "sentinel-2b",
            red_href: &format!("{base}/may_red.tif"),
            nir_href: &format!("{base}/may_nir.tif"),
        }]],
        false,
    );
    let (part_jun, jun_spans) = build_rich_stac_geoparquet(
        &[
            vec![RichStacRow {
                id: "jun_cloudy",
                collection: "s2",
                bbox: [-8.0, -8.0, 8.0, 8.0],
                datetime_ms: ts_jun1 as i64,
                cloud_cover: 60.0,
                platform: "sentinel-2b",
                red_href: &format!("{base}/cloudy_red.tif"),
                nir_href: &format!("{base}/cloudy_nir.tif"),
            }],
            vec![
                RichStacRow {
                    id: "jun_clear_1",
                    collection: "s2",
                    bbox: [-8.0, -8.0, 8.0, 8.0],
                    datetime_ms: ts_jun2 as i64,
                    cloud_cover: 5.0,
                    platform: "sentinel-2b",
                    red_href: &format!("{base}/clear_red.tif"),
                    nir_href: &format!("{base}/clear_nir.tif"),
                },
                RichStacRow {
                    id: "jun_clear_2",
                    collection: "s2",
                    bbox: [-8.0, -8.0, 8.0, 8.0],
                    datetime_ms: ts_jun2 as i64,
                    cloud_cover: 9.0,
                    platform: "sentinel-2b",
                    red_href: &format!("{base}/clear2_red.tif"),
                    nir_href: &format!("{base}/clear2_nir.tif"),
                },
            ],
        ],
        true,
    );

    let manifest = json!({
        "assets": ["red", "nir"],
        "partitions": [
            { "uri": "part_may.parquet", "bbox": [-8.0, -8.0, 8.0, 8.0], "datetime": "2024-05-01T00:00:00Z/2024-05-31T23:59:59Z",
              "collection": "s2", "properties_bounds": { "eo:cloud_cover": { "min": 0.0, "max": 5.0 } }, "num_rows": 1 },
            { "uri": "part_jun.parquet", "bbox": [-8.0, -8.0, 8.0, 8.0], "datetime": "2024-06-01T00:00:00Z/2024-06-30T23:59:59Z",
              "collection": "s2", "properties_bounds": { "eo:cloud_cover": { "min": 5.0, "max": 60.0 } }, "num_rows": 3 }
        ]
    }).to_string().into_bytes();

    let (rg0_span, jun_footer_start) = (jun_spans[0], part_jun.len() - 4096);
    srv.put("/manifest.json", manifest, "\"gp-1\"").await;
    srv.put("/part_may.parquet", part_may, "\"gp-1\"").await;
    srv.put("/part_jun.parquet", part_jun, "\"gp-1\"").await;
    srv.put(
        "/may_red.tif",
        mk_single_band_tif([-8.0, -8.0, 8.0, 8.0], 32, 32, 100.0),
        "\"gp-1\"",
    )
    .await;
    srv.put(
        "/may_nir.tif",
        mk_single_band_tif([-8.0, -8.0, 8.0, 8.0], 32, 32, 100.0),
        "\"gp-1\"",
    )
    .await;
    srv.put(
        "/cloudy_red.tif",
        mk_single_band_tif([-8.0, -8.0, 8.0, 8.0], 32, 32, 200.0),
        "\"gp-1\"",
    )
    .await;
    srv.put(
        "/cloudy_nir.tif",
        mk_single_band_tif([-8.0, -8.0, 8.0, 8.0], 32, 32, 200.0),
        "\"gp-1\"",
    )
    .await;
    srv.put(
        "/clear_red.tif",
        mk_single_band_tif([-8.0, -8.0, 8.0, 8.0], 64, 64, 20.0),
        "\"gp-1\"",
    )
    .await;
    srv.put(
        "/clear_nir.tif",
        mk_single_band_tif([-8.0, -8.0, 8.0, 8.0], 64, 64, 60.0),
        "\"gp-1\"",
    )
    .await;
    srv.put(
        "/clear2_red.tif",
        mk_single_band_tif([-8.0, -8.0, 8.0, 8.0], 64, 64, 20.0),
        "\"gp-1\"",
    )
    .await;
    srv.put(
        "/clear2_nir.tif",
        mk_single_band_tif([-8.0, -8.0, 8.0, 8.0], 64, 64, 60.0),
        "\"gp-1\"",
    )
    .await;

    let engine = Arc::new(cogzilla_server::engine::TileEngine::new(16 * 1024 * 1024));
    assert_eq!(
        Box::pin(post_json(
            &engine,
            "/mosaic/register",
            &json!({ "name": "part_s2", "geoparquet_url": format!("{base}/manifest.json") })
        ))
        .await
        .0,
        StatusCode::OK
    );

    let filter_qs =
        "assets=red&assets=nir&datetime=2024-06-01/2024-06-30&filter=eo:cloud_cover%20%3C%3D%2015";

    // Metadata, TileJSON, WMTS, map.html, assets
    let info = Box::pin(get_ok_json(&engine, "/mosaic/part_s2/info")).await;
    assert_eq!(
        (&info["backend"], &info["partitions"]),
        (&json!("geoparquet-manifest"), &json!(2))
    );
    assert_eq!(
        Box::pin(get_ok_json(&engine, "/mosaic/part_s2/info.geojson")).await["type"],
        "Feature"
    );

    let a_str = Box::pin(get_ok_json(
        &engine,
        &format!("/mosaic/part_s2/assets?{filter_qs}"),
    ))
    .await
    .to_string();
    assert!(
        a_str.contains("clear_red.tif")
            && a_str.contains("clear_nir.tif")
            && !a_str.contains("may_")
            && !a_str.contains("cloudy_"),
        "{a_str}"
    );

    let tj = Box::pin(get_ok_json(
        &engine,
        &format!("/mosaic/part_s2/tilejson.json?{filter_qs}&expression=ndvi"),
    ))
    .await;
    assert!(
        tj["tiles"][0]
            .as_str()
            .unwrap()
            .contains("/mosaic/part_s2/tiles/WebMercatorQuad/")
    );
    let wmts = Box::pin(get(
        &engine,
        &format!("/mosaic/part_s2/WMTSCapabilities.xml?{filter_qs}"),
    ))
    .await;
    assert_eq!(wmts.status, StatusCode::OK);
    assert!(String::from_utf8_lossy(&wmts.body).contains("<Capabilities"));
    assert_eq!(
        Box::pin(get(
            &engine,
            &format!("/mosaic/part_s2/map.html?{filter_qs}")
        ))
        .await
        .status,
        StatusCode::OK
    );

    // Tiles & BBox PNGs
    let r_tile = Box::pin(get(&engine, &format!("/mosaic/part_s2/tiles/WebMercatorQuad/5/16/16.png?{filter_qs}&expression=ndvi&colormap_name=viridis&rescale=-1,1"))).await;
    assert_eq!(r_tile.status, StatusCode::OK);
    assert!(r_tile.body.starts_with(b"\x89PNG"));
    let xa = r_tile.header("x-assets").unwrap_or("");
    assert!(
        xa.contains("clear_red.tif") && xa.contains("clear_nir.tif"),
        "unexpected x-assets: {xa}"
    );

    for png_uri in [
        format!(
            "/mosaic/part_s2/tiles/WorldCRS84Quad/3/8/4.png?{filter_qs}&expression=ndvi&colormap_name=viridis&rescale=-1,1"
        ),
        format!(
            "/mosaic/part_s2/tiles/WebMercatorQuad/5/16/16.png?{filter_qs}&expression=(nir-red)/(nir%2Bred)&pixel_selection=medoid&colormap_name=viridis&rescale=-1,1"
        ),
        "/mosaic/part_s2/tiles/WebMercatorQuad/10/0/0.png".to_string(),
        format!(
            "/mosaic/part_s2/bbox/-2,-2,2,2/32x32.png?{filter_qs}&expression=ndvi&colormap_name=viridis&rescale=-1,1"
        ),
    ] {
        let r = Box::pin(get(&engine, &png_uri)).await;
        assert_eq!(r.status, StatusCode::OK, "{png_uri}");
        assert!(r.body.starts_with(b"\x89PNG"), "{png_uri}");
    }

    // Point, POST points, POST profile, Feature, GET/POST statistics
    let pt_json = Box::pin(get_ok_json(
        &engine,
        &format!("/mosaic/part_s2/point/0,0?{filter_qs}&expression=ndvi"),
    ))
    .await;
    assert!((pt_json["assets"][0]["values"][0].as_f64().unwrap() - (-0.5)).abs() < 1e-4);

    let (st, pts_json) = Box::pin(post_json(
        &engine,
        &format!("/mosaic/part_s2/points?{filter_qs}&expression=ndvi"),
        &json!({ "coordinates": [[0.0, 0.0], [1.0, 1.0]] }),
    ))
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!((pts_json["values"][0][0].as_f64().unwrap() - (-0.5)).abs() < 1e-4);

    let (st, prof_json) = Box::pin(post_json(
        &engine,
        &format!("/mosaic/part_s2/profile?{filter_qs}&expression=(nir-red)/(nir%2Bred)&samples=4"),
        &json!({ "type": "LineString", "coordinates": [[-1.0, 0.0], [1.0, 0.0]] }),
    ))
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!((prof_json["values"][0][0].as_f64().unwrap() - 0.5).abs() < 1e-4);

    let poly = json!({ "type": "Feature", "geometry": { "type": "Polygon", "coordinates": [[[-2.0, -2.0], [2.0, -2.0], [2.0, 2.0], [-2.0, 2.0], [-2.0, -2.0]]] }, "properties": {} });
    let r_feat = Box::pin(post_json_raw(&engine, &format!("/mosaic/part_s2/feature/32x32.png?{filter_qs}&expression=ndvi&colormap_name=viridis&rescale=-1,1"), &poly)).await;
    assert_eq!(r_feat.status, StatusCode::OK);
    assert!(r_feat.body.starts_with(b"\x89PNG"));

    let stats_get = Box::pin(get_ok_json(
        &engine,
        &format!("/mosaic/part_s2/statistics?{filter_qs}&expression=ndvi&max_size=64"),
    ))
    .await;
    assert!((stats_get["b1"]["mean"].as_f64().unwrap() - (-0.5)).abs() < 1e-4);

    let (st, stats_post) = Box::pin(post_json(
        &engine,
        &format!(
            "/mosaic/part_s2/statistics?{filter_qs}&expression=(nir-red)/(nir%2Bred)&max_size=64"
        ),
        &poly,
    ))
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(
        (stats_post["properties"]["statistics"]["b1"]["mean"]
            .as_f64()
            .unwrap()
            - 0.5)
            .abs()
            < 1e-4
    );

    assert_eq!(
        srv.stats.count_path_hits("/part_may.parquet"),
        0,
        "May partition must be pruned across all HTTP routes"
    );
    assert_eq!(
        srv.stats
            .count_range_overlaps("/part_jun.parquet", rg0_span, Some(jun_footer_start)),
        0,
        "Cloudy June RG0 must be pruned by CQL2 ColumnStats"
    );
    srv.abort();
}

fn center_f32_pixel(body: &[u8]) -> f32 {
    assert!(
        body.len() >= 256 * 256 * 4,
        "expected at least 256x256 f32 pixels, got {} bytes",
        body.len()
    );
    let idx = (128 * 256 + 128) * 4;
    f32::from_le_bytes([body[idx], body[idx + 1], body[idx + 2], body[idx + 3]])
}

#[test]
fn local_hive_geoparquet_revalidation_and_clear_cache_e2e() {
    run_on_large_stack(local_hive_geoparquet_revalidation_and_clear_cache_e2e_impl());
}

async fn local_hive_geoparquet_revalidation_and_clear_cache_e2e_impl() {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root = std::env::temp_dir().join(format!(
        "cogzilla-hive-e2e-1299-{}-{nanos}",
        std::process::id()
    ));
    let hive_dir = root.join("hive");
    let part1_dir = hive_dir.join("part=1");
    std::fs::create_dir_all(&part1_dir).unwrap();

    // Write 3 constant-valued single-band f32 COGs:
    //   v1 (10.0) & v2 (200.0) cover WebMercatorQuad 3/4/3 ([0..45, 0..41])
    //   v3 (77.0) covers WebMercatorQuad 3/3/3 ([-45..0, 0..41])
    let cog_v1 = root.join("v1.tif");
    let cog_v2 = root.join("v2.tif");
    let cog_v3 = root.join("v3.tif");
    std::fs::write(
        &cog_v1,
        mk_single_band_tif([0.0, 0.0, 45.0, 45.0], 64, 64, 10.0),
    )
    .unwrap();
    std::fs::write(
        &cog_v2,
        mk_single_band_tif([0.0, 0.0, 45.0, 45.0], 64, 64, 200.0),
    )
    .unwrap();
    std::fs::write(
        &cog_v3,
        mk_single_band_tif([-45.0, 0.0, -1.0, 45.0], 64, 64, 77.0),
    )
    .unwrap();

    let p1_path = part1_dir.join("p1.parquet");
    let (p1_v1_bytes, _) =
        build_custom_stac_geoparquet(&[([0.0, 0.0, 45.0, 45.0], cog_v1.to_str().unwrap())]);
    std::fs::write(&p1_path, p1_v1_bytes).unwrap();

    let hive_url = format!("{}/", hive_dir.to_str().unwrap());
    let store = Arc::new(cogzilla_io::CogStore::new(8 * 1024 * 1024));
    let engine = Arc::new(cogzilla_server::TileEngine::with_store_and_tile_cache(
        store,
        4 * 1024 * 1024,
    ));

    // Register the local Hive directory via POST /mosaic/register as well.
    let (reg_st, _) = Box::pin(post_json(
        &engine,
        "/mosaic/register",
        &json!({ "name": "hive_reg", "geoparquet_url": hive_url, "assets": ["visual"] }),
    ))
    .await;
    assert_eq!(reg_st, StatusCode::OK);

    // 1. Before mutation: both stateless and registered routes return 10.0 for 3/4/3, and empty for 3/3/3.
    let stateless_p1_uri = format!(
        "/mosaic/tiles/WebMercatorQuad/3/4/3.f32?url={hive_url}&assets=visual&return_mask=false"
    );
    let stateless_p2_uri = format!(
        "/mosaic/tiles/WebMercatorQuad/3/3/3.f32?url={hive_url}&assets=visual&return_mask=false"
    );
    let reg_p1_uri = "/mosaic/hive_reg/tiles/WebMercatorQuad/3/4/3.f32?return_mask=false";
    let reg_p2_uri = "/mosaic/hive_reg/tiles/WebMercatorQuad/3/3/3.f32?return_mask=false";

    let r1 = Box::pin(get(&engine, &stateless_p1_uri)).await;
    assert_eq!(r1.status, StatusCode::OK);
    assert!((center_f32_pixel(&r1.body) - 10.0).abs() < 1e-3);
    let etag_v1 = r1.header("etag").map(str::to_string);

    let r1_empty = Box::pin(get(&engine, &stateless_p2_uri)).await;
    assert_eq!(r1_empty.status, StatusCode::OK);
    assert!(r1_empty.header("x-assets").is_none());

    let r1_reg = Box::pin(get(&engine, reg_p1_uri)).await;
    assert_eq!(r1_reg.status, StatusCode::OK);
    assert!((center_f32_pixel(&r1_reg.body) - 10.0).abs() < 1e-3);

    // 2. Replace part=1/p1.parquet (pointing to v2 = 200.0) and add part=2/p2.parquet (pointing to v3 = 77.0).
    let (p1_v2_bytes, _) =
        build_custom_stac_geoparquet(&[([0.0, 0.0, 45.0, 45.0], cog_v2.to_str().unwrap())]);
    let p1_tmp = part1_dir.join("p1.parquet.tmp");
    std::fs::write(&p1_tmp, p1_v2_bytes).unwrap();
    std::fs::rename(&p1_tmp, &p1_path).unwrap();

    let part2_dir = hive_dir.join("part=2");
    std::fs::create_dir_all(&part2_dir).unwrap();
    let (p2_v3_bytes, _) =
        build_custom_stac_geoparquet(&[([-45.0, 0.0, -1.0, 45.0], cog_v3.to_str().unwrap())]);
    std::fs::write(part2_dir.join("p2.parquet"), p2_v3_bytes).unwrap();

    // 3. Next request immediately sees v2 (200.0) on previously seen 3/4/3 AND v3 (77.0) on new part=2 3/3/3
    //    for both stateless ?url= and registered /mosaic/hive_reg routes.
    let r2 = Box::pin(get(&engine, &stateless_p1_uri)).await;
    assert_eq!(r2.status, StatusCode::OK);
    assert!(
        (center_f32_pixel(&r2.body) - 200.0).abs() < 1e-3,
        "expected updated partition value 200.0, got {}",
        center_f32_pixel(&r2.body)
    );
    assert_ne!(
        etag_v1.as_deref(),
        r2.header("etag"),
        "ETag must change after partition update"
    );

    let r2_p2 = Box::pin(get(&engine, &stateless_p2_uri)).await;
    assert_eq!(r2_p2.status, StatusCode::OK);
    assert!(
        (center_f32_pixel(&r2_p2.body) - 77.0).abs() < 1e-3,
        "expected newly added part=2 value 77.0, got {}",
        center_f32_pixel(&r2_p2.body)
    );

    let r2_reg_p1 = Box::pin(get(&engine, reg_p1_uri)).await;
    assert_eq!(r2_reg_p1.status, StatusCode::OK);
    assert!(
        (center_f32_pixel(&r2_reg_p1.body) - 200.0).abs() < 1e-3,
        "registered GeoParquet catalog must see updated partition value 200.0, got {}",
        center_f32_pixel(&r2_reg_p1.body)
    );

    let r2_reg_p2 = Box::pin(get(&engine, reg_p2_uri)).await;
    assert_eq!(r2_reg_p2.status, StatusCode::OK);
    assert!(
        (center_f32_pixel(&r2_reg_p2.body) - 77.0).abs() < 1e-3,
        "registered GeoParquet catalog must see newly added part=2 value 77.0, got {}",
        center_f32_pixel(&r2_reg_p2.body)
    );

    // 4. POST /admin/clear-cache must clear engine.geoparquet_cache (and tiler catalog caches + tile cache).
    assert!(
        !engine.geoparquet_cache.is_empty(),
        "geoparquet_cache should be warm before clear-cache"
    );
    let clear_resp = Box::pin(common::send(
        &engine,
        "POST",
        "/admin/clear-cache",
        &[],
        None,
    ))
    .await;
    assert_eq!(clear_resp.status, StatusCode::OK);
    assert!(
        engine.geoparquet_cache.is_empty(),
        "POST /admin/clear-cache must clear engine.geoparquet_cache"
    );
    assert!(
        engine.tiler.catalog_caches.geoparquet_cache.is_empty(),
        "POST /admin/clear-cache must clear tiler.catalog_caches.geoparquet_cache"
    );
    assert_eq!(
        engine.tile_cache.current_bytes(),
        0,
        "POST /admin/clear-cache must clear tile_cache"
    );

    let _ = std::fs::remove_dir_all(&root);
}
