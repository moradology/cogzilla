use super::*;
use cogzilla_proj::{TileCoord, tile_bounds_3857};
use std::time::Instant;

#[test]
fn spatial_index_prunes_100k_scenes_in_microseconds_and_preserves_priority() {
    // Generate 100,000 scenes scattered uniformly across the globe (~20km x 20km footprints)
    // plus 3 overlapping target scenes at SF Bay with distinct priorities.
    let mut entries = Vec::with_capacity(100_003);
    let mut seed: u64 = 0x1234_5678_9abc_def0;
    let next_f64 = |s: &mut u64| -> f64 {
        *s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*s >> 11) as f64) / ((1u64 << 53) as f64)
    };
    for i in 0..100_000usize {
        let x = (next_f64(&mut seed) * 2.0 - 1.0) * (ORIGIN_SHIFT * 0.95);
        let y = (next_f64(&mut seed) * 2.0 - 1.0) * (ORIGIN_SHIFT * 0.95);
        entries.push(SceneEntry {
            uri: format!("s3://bucket/scene_{i}.tif"),
            bbox_3857: [x, y, x + 20_000.0, y + 20_000.0],
            priority: i as i64,
        });
    }
    // SF Bay tile z=12, x=655, y=1583
    let target_tile = TileCoord::new(12, 655, 1583);
    let [tx0, ty0, tx1, ty1] = tile_bounds_3857(target_tile).to_array();
    entries.push(SceneEntry {
        uri: "s3://bucket/sf_low.tif".into(),
        bbox_3857: [tx0 - 1000.0, ty0 - 1000.0, tx1 + 1000.0, ty1 + 1000.0],
        priority: 1_000_000,
    });
    entries.push(SceneEntry {
        uri: "s3://bucket/sf_high.tif".into(),
        bbox_3857: [tx0 - 500.0, ty0 - 500.0, tx1 + 500.0, ty1 + 500.0],
        priority: 3_000_000,
    });
    entries.push(SceneEntry {
        uri: "s3://bucket/sf_mid.tif".into(),
        bbox_3857: [tx0 - 2000.0, ty0 - 2000.0, tx1 + 2000.0, ty1 + 2000.0],
        priority: 2_000_000,
    });

    let cat = InMemoryCatalog::new(entries);
    assert_eq!(cat.len(), 100_003);

    let hits = cat.query_bbox_3857(tx0, ty0, tx1, ty1);
    assert!(hits.len() >= 3);
    assert_eq!(hits[0], "s3://bucket/sf_high.tif");
    assert_eq!(hits[1], "s3://bucket/sf_mid.tif");
    assert_eq!(hits[2], "s3://bucket/sf_low.tif");

    // Measure 1,000 queries to verify sub-microsecond / single-digit-microsecond latency.
    let t0 = Instant::now();
    let mut total_hits = 0usize;
    for _ in 0..1_000 {
        total_hits += cat.query_bbox_3857(tx0, ty0, tx1, ty1).len();
    }
    let elapsed = t0.elapsed();
    assert!(total_hits >= 3_000);
    let avg_us = elapsed.as_secs_f64() * 1e6 / 1_000.0;
    eprintln!("InMemoryCatalog 100k-scene query avg: {avg_us:.3} µs");
    assert!(
        avg_us < 50.0,
        "expected fast spatial query, got {avg_us:.2} µs"
    );
}

#[test]
fn loads_stac_feature_collection_and_orders_by_datetime() {
    let json = r#"{
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "bbox": [-122.6, 37.6, -122.2, 37.9],
                    "properties": { "datetime": "2024-01-15T10:00:00Z" },
                    "assets": { "visual": { "href": "/old.tif" } }
                },
                {
                    "type": "Feature",
                    "bbox": [-122.6, 37.6, -122.2, 37.9],
                    "properties": { "datetime": "2025-06-20T18:30:00Z" },
                    "assets": { "visual": { "href": "/new.tif" } }
                }
            ]
        }"#;
    let cat = InMemoryCatalog::from_json_str(json).unwrap();
    assert_eq!(cat.len(), 2);
    let bb = wgs84_bbox_to_3857([-122.45, 37.75, -122.40, 37.78]);
    let hits = cat.query_bbox_3857(bb[0], bb[1], bb[2], bb[3]);
    assert_eq!(hits, vec!["/new.tif".to_string(), "/old.tif".to_string()]);
}

#[test]
fn mosaicjson_quadkey_lookup_and_autodetect() {
    let tile = TileCoord::new(12, 655, 1583);
    let qk = tile_to_quadkey(12, 655, 1583);
    assert_eq!(qk.len(), 12);
    let json = serde_json::json!({
        "mosaicjson": "0.0.3",
        "minzoom": 10,
        "maxzoom": 16,
        "quadkey_zoom": 12,
        "bounds": [-123.0, 37.0, -122.0, 38.0],
        "tiles": {
            qk: ["/front.tif", "/back.tif"]
        }
    })
    .to_string();

    let cat = load_catalog_json_str(&json).unwrap();
    assert_eq!(cat.len(), 1);
    // Exact z=12 match
    let [x0, y0, x1, y1] = tile_bounds_3857(tile).to_array();
    assert_eq!(
        cat.query_bbox_3857(x0, y0, x1, y1),
        vec!["/front.tif".to_string(), "/back.tif".to_string()]
    );
    // Child z=13 tile inside z=12 quadkey also hits!
    let [cx0, cy0, cx1, cy1] = tile_bounds_3857(TileCoord::new(13, 655 * 2, 1583 * 2)).to_array();
    assert_eq!(
        cat.query_bbox_3857(cx0, cy0, cx1, cy1),
        vec!["/front.tif".to_string(), "/back.tif".to_string()]
    );
    // Unrelated tile returns empty
    let [ox0, oy0, ox1, oy1] = tile_bounds_3857(TileCoord::new(12, 10, 10)).to_array();
    assert!(cat.query_bbox_3857(ox0, oy0, ox1, oy1).is_empty());

    // Global z=0 MosaicJSON must still match degenerate point queries on +180° / -85.0511° edges
    let global_json = serde_json::json!({
        "mosaicjson": "0.0.3",
        "minzoom": 0,
        "maxzoom": 4,
        "quadkey_zoom": 0,
        "bounds": [-180.0, -85.05112878, 180.0, 85.05112878],
        "tiles": { "": ["/world.tif"] }
    })
    .to_string();
    let gcat = MosaicJsonCatalog::from_json_str(&global_json).unwrap();
    assert_eq!(
        gcat.query_bbox_3857(ORIGIN_SHIFT, 0.0, ORIGIN_SHIFT, 0.0),
        vec!["/world.tif".to_string()]
    );
    assert_eq!(
        gcat.query_bbox_3857(0.0, -ORIGIN_SHIFT, 0.0, -ORIGIN_SHIFT),
        vec!["/world.tif".to_string()]
    );

    // Audit #70 #3: wholly-shifted 0..360 regional bbox (CONUS [235, 25, 295, 50]) must
    // normalize to [-125, 25, -65, 50] instead of expanding to full-world [-ORIGIN_SHIFT, +ORIGIN_SHIFT].
    let conus = wgs84_bbox_to_3857([235.0, 25.0, 295.0, 50.0]);
    let conus_norm = wgs84_bbox_to_3857([-125.0, 25.0, -65.0, 50.0]);
    for i in 0..4 {
        assert!((conus[i] - conus_norm[i]).abs() < 1e-6);
    }

    // Audit #70 #8: signed GeoTIFF URL with query string beats non-raster .xml/.png assets
    let feat = serde_json::json!({
        "type": "Feature",
        "assets": {
            "a_metadata": { "href": "https://example.com/meta.xml", "type": "application/xml" },
            "z_band": {
                "href": "https://pc.example.com/B08.tif?se=2026-01-01&sig=abc",
                "type": "image/tiff; application=geotiff; profile=cloud-optimized"
            }
        }
    });
    assert_eq!(
        extract_stac_feature_uri(&feat).as_deref(),
        Some("https://pc.example.com/B08.tif?se=2026-01-01&sig=abc")
    );

    // Audit #102: strict MosaicJSON schema validation rejects invalid zooms, bounds, and tiles
    for bad in [
        r#"{"mosaicjson":"0.0.3","maxzoom":5,"tiles":{}}"#,
        r#"{"mosaicjson":"0.0.3","minzoom":256,"maxzoom":5,"tiles":{}}"#,
        r#"{"mosaicjson":"0.0.3","minzoom":8,"maxzoom":4,"tiles":{}}"#,
        r#"{"mosaicjson":"0.0.3","minzoom":0,"maxzoom":5,"bounds":"bad","tiles":{}}"#,
        r#"{"mosaicjson":"0.0.3","minzoom":0,"maxzoom":5,"tiles":{"xyz":["/a.tif"]}}"#,
        r#"{"mosaicjson":"0.0.3","minzoom":0,"maxzoom":5,"tiles":{"0123":123}}"#,
    ] {
        assert!(
            MosaicJsonCatalog::from_json_str(bad).is_err(),
            "expected invalid MosaicJSON to be rejected: {bad}"
        );
    }
}

#[test]
fn catalog_bounds_wgs84_returns_union_for_in_memory_and_mosaicjson() {
    let empty = InMemoryCatalog::new(vec![]);
    assert_eq!(empty.bounds_wgs84(), None);

    let cat = InMemoryCatalog::new(vec![
        SceneEntry {
            uri: "a.tif".into(),
            bbox_3857: wgs84_bbox_to_3857([-122.5, 37.5, -122.1, 38.0]),
            priority: 1,
        },
        SceneEntry {
            uri: "b.tif".into(),
            bbox_3857: wgs84_bbox_to_3857([-122.4, 37.4, -122.0, 37.9]),
            priority: 2,
        },
    ]);
    let b = cat
        .bounds_wgs84()
        .expect("non-empty catalog must return bounds");
    assert!((b[0] - (-122.5)).abs() < 1e-5);
    assert!((b[1] - 37.4).abs() < 1e-5);
    assert!((b[2] - (-122.0)).abs() < 1e-5);
    assert!((b[3] - 38.0).abs() < 1e-5);

    let mj = MosaicJsonCatalog::from_json_str(
        r#"{"mosaicjson":"0.0.3","minzoom":8,"maxzoom":12,"bounds":[-122.5,37.5,-122.0,38.0],"tiles":{"02301020":["a.tif"]}}"#,
    )
    .unwrap();
    assert_eq!(mj.bounds_wgs84(), Some([-122.5, 37.5, -122.0, 38.0]));
}

#[tokio::test]
async fn datetime_range_and_in_memory_catalog_temporal_filtering() {
    // Closed/open intervals, timezone offsets, and leap-day boundaries
    let r_june = DatetimeRange::parse("2024-06-01/2024-06-30").unwrap();
    let r_utc_equiv =
        DatetimeRange::parse("2024-06-01T00:00:00Z/2024-06-30T23:59:59.999999999Z").unwrap();
    assert_eq!(r_june.normalized_key(), r_utc_equiv.normalized_key());

    let t_tz = parse_iso_datetime_bounds_ns("2024-06-01T02:00:00+02:00").unwrap();
    let t_z = parse_iso_datetime_bounds_ns("2024-06-01T00:00:00Z").unwrap();
    assert_eq!(t_tz, t_z);

    let r_open_end = DatetimeRange::parse("2024-08-01/..").unwrap();
    assert!(r_open_end.start_ns.is_some() && r_open_end.end_ns.is_none());
    assert!(DatetimeRange::parse("../..").is_err());

    let fc = r#"{
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "bbox": [-122.5, 37.5, -122.1, 37.9],
                    "properties": { "datetime": "2024-06-15T12:00:00Z" },
                    "assets": { "visual": { "href": "/june.tif" } }
                },
                {
                    "type": "Feature",
                    "bbox": [-122.5, 37.5, -122.1, 37.9],
                    "properties": { "datetime": "2024-09-15T12:00:00Z" },
                    "assets": { "visual": { "href": "/sept.tif" } }
                }
            ]
        }"#;
    let cat = InMemoryCatalog::from_json_str(fc).unwrap();
    let bb = wgs84_bbox_to_3857([-122.4, 37.6, -122.2, 37.8]);
    let hits_june = cat
        .query_bbox_3857_in_datetime_async(bb[0], bb[1], bb[2], bb[3], &r_june, None)
        .await
        .unwrap();
    assert_eq!(hits_june, vec!["/june.tif".to_string()]);
    let hits_open = cat
        .query_bbox_3857_in_datetime_async(bb[0], bb[1], bb[2], bb[3], &r_open_end, None)
        .await
        .unwrap();
    assert_eq!(hits_open, vec!["/sept.tif".to_string()]);

    // MosaicJSON lacks per-scene timestamps and must fail loud
    let mj = MosaicJsonCatalog::from_json_str(
        r#"{"mosaicjson":"0.0.3","minzoom":8,"maxzoom":12,"bounds":[-122.5,37.5,-122.0,38.0],"tiles":{"02301020":["a.tif"]}}"#,
    )
    .unwrap();
    assert!(
        mj.query_bbox_3857_in_datetime_async(bb[0], bb[1], bb[2], bb[3], &r_june, None)
            .await
            .is_err()
    );
}

#[tokio::test]
async fn query_scenes_rejects_unsupported_filters_and_applies_datetime() {
    let fc = r#"{
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "bbox": [-122.5, 37.5, -122.1, 37.9],
                    "properties": { "datetime": "2024-06-15T12:00:00Z" },
                    "assets": { "visual": { "href": "/june.tif" } }
                },
                {
                    "type": "Feature",
                    "bbox": [-122.5, 37.5, -122.1, 37.9],
                    "properties": { "datetime": "2024-09-15T12:00:00Z" },
                    "assets": { "visual": { "href": "/sept.tif" } }
                }
            ]
        }"#;
    let mem_cat = InMemoryCatalog::from_json_str(fc).unwrap();
    let mj_cat = MosaicJsonCatalog::from_json_str(
        r#"{"mosaicjson":"0.0.3","minzoom":8,"maxzoom":12,"bounds":[-122.5,37.5,-122.0,38.0],"tiles":{"02301020":["a.tif"]}}"#,
    )
    .unwrap();
    let bb = wgs84_bbox_to_3857([-122.4, 37.6, -122.2, 37.8]);

    // CQL2 filter must fail loudly instead of silently returning all scenes
    let q_cql2 = CatalogQuery {
        bbox_3857: bb,
        filter: Some("eo:cloud_cover < 10".into()),
        ..Default::default()
    };
    assert!(matches!(
        mem_cat.query_scenes_3857_async(&q_cql2).await,
        Err(crate::CatalogError::BadRequest(_))
    ));
    assert!(matches!(
        mj_cat.query_scenes_3857_async(&q_cql2).await,
        Err(crate::CatalogError::BadRequest(_))
    ));

    // Collection filter must fail loudly instead of silently returning all scenes
    let q_col = CatalogQuery {
        bbox_3857: bb,
        collections: vec!["sentinel-2-l2a".into()],
        ..Default::default()
    };
    assert!(matches!(
        mem_cat.query_scenes_3857_async(&q_col).await,
        Err(crate::CatalogError::BadRequest(_))
    ));
    assert!(matches!(
        mj_cat.query_scenes_3857_async(&q_col).await,
        Err(crate::CatalogError::BadRequest(_))
    ));

    // Datetime filter on InMemoryCatalog filters by scene timestamp instead of being ignored
    let q_dt = CatalogQuery {
        bbox_3857: bb,
        datetime: Some("2024-06-01/2024-06-30".into()),
        ..Default::default()
    };
    let june_scenes = mem_cat.query_scenes_3857_async(&q_dt).await.unwrap();
    assert_eq!(june_scenes.len(), 1);
    assert_eq!(june_scenes[0].primary_href(), Some("/june.tif"));

    // Datetime filter on MosaicJsonCatalog fails loudly
    assert!(matches!(
        mj_cat.query_scenes_3857_async(&q_dt).await,
        Err(crate::CatalogError::BadRequest(_))
    ));
}

#[test]
fn catalogs_implement_debug() {
    let mem_cat = InMemoryCatalog::new(vec![SceneEntry {
        uri: "/scene.tif".into(),
        bbox_3857: [-100.0, -100.0, 100.0, 100.0],
        priority: 1,
    }]);
    let mem_dbg = format!("{mem_cat:?}");
    assert!(mem_dbg.contains("InMemoryCatalog"));
    assert!(mem_dbg.contains("scene_count: 1"));

    let mj_json = r#"{
            "mosaicjson": "0.0.3",
            "version": "1.0.0",
            "name": "test-mosaic",
            "minzoom": 0,
            "maxzoom": 12,
            "quadkey_zoom": 4,
            "bounds": [-180.0, -85.0, 180.0, 85.0],
            "tiles": { "0000": ["/scene.tif"] }
        }"#;
    let mj_cat = MosaicJsonCatalog::from_json_str(mj_json).unwrap();
    let mj_dbg = format!("{mj_cat:?}");
    assert!(mj_dbg.contains("MosaicJsonCatalog"));
    assert!(mj_dbg.contains("test-mosaic"));
    assert!(mj_dbg.contains("tile_count: 1"));
}

#[test]
fn remote_mosaicjson_and_catalog_reject_local_file_targets() {
    let mj_local_scene = r#"{
            "mosaicjson": "0.0.3",
            "minzoom": 0,
            "maxzoom": 12,
            "quadkey_zoom": 4,
            "tiles": { "0000": ["file:///data/private.tif"] }
        }"#;
    let err = load_catalog_json_str_for_uri(mj_local_scene, "https://evil.example/mosaic.json")
        .err()
        .expect("remote MosaicJSON pointing at file:// must fail");
    assert!(
        matches!(
            err,
            crate::CatalogError::Io(cogzilla_io::IoError::Forbidden(_))
        ),
        "{err:?}"
    );
    // Same MosaicJSON loaded from a local file is allowed.
    load_catalog_json_str_for_uri(mj_local_scene, "/data/mosaic.json").unwrap();

    // Remote MosaicJSON using local asset_prefix is rejected.
    let mj_local_prefix = r#"{
            "mosaicjson": "0.0.3",
            "minzoom": 0,
            "maxzoom": 12,
            "quadkey_zoom": 4,
            "asset_prefix": "/data/private",
            "tiles": { "0000": ["secret.tif"] }
        }"#;
    let err = load_catalog_json_str_for_uri(mj_local_prefix, "s3://bucket/mosaic.json")
        .err()
        .expect("remote MosaicJSON with local asset_prefix must fail");
    assert!(
        matches!(
            err,
            crate::CatalogError::Io(cogzilla_io::IoError::Forbidden(_))
        ),
        "{err:?}"
    );

    // Remote STAC FeatureCollection catalog pointing at file:// is rejected.
    let fc_local = r#"{
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "bbox": [-10.0, -10.0, 10.0, 10.0],
                "assets": { "visual": { "href": "file:///data/private.tif" } }
            }]
        }"#;
    let err = load_catalog_json_str_for_uri(fc_local, "https://stac.example/search")
        .err()
        .expect("remote STAC FeatureCollection pointing at file:// must fail");
    assert!(
        matches!(
            err,
            crate::CatalogError::Io(cogzilla_io::IoError::Forbidden(_))
        ),
        "{err:?}"
    );
    // Local catalog pointing at local file is allowed.
    load_catalog_json_str_for_uri(fc_local, "/data/catalog.json").unwrap();

    // Remote catalog pointing at remote assets succeeds.
    let fc_remote = r#"{
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "bbox": [-10.0, -10.0, 10.0, 10.0],
                "assets": { "visual": { "href": "https://cdn.example/scene.tif" } }
            }]
        }"#;
    load_catalog_json_str_for_uri(fc_remote, "https://stac.example/search").unwrap();
}

#[test]
fn feature_collection_derives_bbox_from_all_geojson_geometry_types() {
    let cases: &[(&str, serde_json::Value, [f64; 4])] = &[
        (
            "point",
            serde_json::json!({ "type": "Point", "coordinates": [-122.4, 37.8, 15.0] }),
            [-122.4, 37.8, -122.4, 37.8],
        ),
        (
            "multipoint",
            serde_json::json!({ "type": "MultiPoint", "coordinates": [[-122.5, 37.5], [-122.1, 37.9]] }),
            [-122.5, 37.5, -122.1, 37.9],
        ),
        (
            "linestring",
            serde_json::json!({ "type": "LineString", "coordinates": [[-122.6, 37.4], [-122.0, 38.0]] }),
            [-122.6, 37.4, -122.0, 38.0],
        ),
        (
            "multilinestring",
            serde_json::json!({
                "type": "MultiLineString",
                "coordinates": [[[-123.0, 37.0], [-122.5, 37.5]], [[-122.2, 37.8], [-121.8, 38.2]]]
            }),
            [-123.0, 37.0, -121.8, 38.2],
        ),
        (
            "polygon",
            serde_json::json!({
                "type": "Polygon",
                "coordinates": [[[-122.5, 37.5], [-122.1, 37.5], [-122.1, 37.9], [-122.5, 37.9], [-122.5, 37.5]]]
            }),
            [-122.5, 37.5, -122.1, 37.9],
        ),
        (
            "multipolygon",
            serde_json::json!({
                "type": "MultiPolygon",
                "coordinates": [
                    [[[-122.5, 37.5], [-122.3, 37.5], [-122.3, 37.7], [-122.5, 37.5]]],
                    [[[-122.2, 37.8], [-121.9, 37.8], [-121.9, 38.1], [-122.2, 37.8]]]
                ]
            }),
            [-122.5, 37.5, -121.9, 38.1],
        ),
        (
            "geometrycollection",
            serde_json::json!({
                "type": "GeometryCollection",
                "geometries": [
                    { "type": "Point", "coordinates": [-123.5, 36.5] },
                    {
                        "type": "Polygon",
                        "coordinates": [[[-122.5, 37.5], [-122.0, 37.5], [-122.0, 38.5], [-122.5, 37.5]]]
                    }
                ]
            }),
            [-123.5, 36.5, -122.0, 38.5],
        ),
    ];

    for (name, geom, expected_wgs84) in cases {
        let fc = serde_json::json!({
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "id": name,
                "geometry": geom,
                "assets": {
                    "data": {
                        "href": format!("https://cdn.example/{name}.tif"),
                        "type": "image/tiff; application=geotiff"
                    }
                }
            }]
        })
        .to_string();
        let cat = InMemoryCatalog::from_json_str(&fc)
            .unwrap_or_else(|e| panic!("geometry '{name}' should derive bbox: {e}"));
        assert_eq!(cat.len(), 1);
        let b = cat.bounds_wgs84().expect("derived bounds");
        for i in 0..4 {
            assert!(
                (b[i] - expected_wgs84[i]).abs() < 1e-4,
                "{name}: axis {i} expected {} got {}",
                expected_wgs84[i],
                b[i]
            );
        }
    }

    // Explicit null bbox also falls back to geometry.
    let fc_null_bbox = serde_json::json!({
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "id": "null-bbox",
            "bbox": null,
            "geometry": { "type": "Point", "coordinates": [-122.4, 37.8] },
            "assets": { "visual": { "href": "/scene.tif" } }
        }]
    })
    .to_string();
    assert_eq!(
        InMemoryCatalog::from_json_str(&fc_null_bbox).unwrap().len(),
        1
    );
}

#[test]
fn feature_collection_rejects_unusable_features_and_empty_catalogs() {
    // 1. Malformed string bbox -> error naming index and id (even if geometry is present).
    let bad_bbox = serde_json::json!({
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "id": "bad-bbox-scene",
            "bbox": ["-122.5", "37.5", "-122.1", "37.9"],
            "geometry": { "type": "Point", "coordinates": [-122.3, 37.7] },
            "assets": { "data": { "href": "/a.tif" } }
        }]
    })
    .to_string();
    let err = InMemoryCatalog::from_json_str(&bad_bbox)
        .unwrap_err()
        .to_string();
    assert!(err.contains("feature 0"), "missing index: {err}");
    assert!(err.contains("bad-bbox-scene"), "missing id: {err}");

    // 2. Empty assets: {} -> error naming index and id.
    let empty_assets = serde_json::json!({
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "id": "ok-0",
                "bbox": [-122.5, 37.5, -122.1, 37.9],
                "assets": { "visual": { "href": "/ok.tif" } }
            },
            {
                "type": "Feature",
                "id": "empty-assets-1",
                "bbox": [-122.5, 37.5, -122.1, 37.9],
                "assets": {}
            }
        ]
    })
    .to_string();
    let err = InMemoryCatalog::from_json_str(&empty_assets)
        .unwrap_err()
        .to_string();
    assert!(err.contains("feature 1"), "missing index: {err}");
    assert!(err.contains("empty-assets-1"), "missing id: {err}");

    // 3. Bare string in features -> error naming index.
    let bare_str = r#"{"type":"FeatureCollection","features":["not-a-feature"]}"#;
    let err = InMemoryCatalog::from_json_str(bare_str)
        .unwrap_err()
        .to_string();
    assert!(err.contains("feature 0"), "missing index: {err}");

    // 4. Missing both bbox and geometry -> error naming index and id.
    let no_spatial = serde_json::json!({
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "id": "no-geom",
            "assets": { "data": { "href": "/a.tif" } }
        }]
    })
    .to_string();
    let err = InMemoryCatalog::from_json_str(&no_spatial)
        .unwrap_err()
        .to_string();
    assert!(err.contains("feature 0"), "missing index: {err}");
    assert!(err.contains("no-geom"), "missing id: {err}");

    // 5. Empty FeatureCollection and empty array -> refused as zero-scene catalog.
    let err = InMemoryCatalog::from_json_str(r#"{"type":"FeatureCollection","features":[]}"#)
        .unwrap_err()
        .to_string();
    assert!(err.contains("no scenes"), "unexpected error: {err}");

    let err = InMemoryCatalog::from_json_str("[]")
        .unwrap_err()
        .to_string();
    assert!(err.contains("no scenes"), "unexpected error: {err}");
}

#[test]
fn feature_collection_asset_selection_prefers_rasters_and_rejects_thumbnail_only() {
    // 1. PNG thumbnail only -> rejected with index and id.
    let thumb_only = serde_json::json!({
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "id": "thumb-only-scene",
            "bbox": [-122.5, 37.5, -122.1, 37.9],
            "assets": {
                "thumbnail": {
                    "href": "https://cdn.example/thumb.png",
                    "type": "image/png",
                    "roles": ["thumbnail"]
                }
            }
        }]
    })
    .to_string();
    let err = InMemoryCatalog::from_json_str(&thumb_only)
        .unwrap_err()
        .to_string();
    assert!(err.contains("feature 0"), "missing index: {err}");
    assert!(err.contains("thumb-only-scene"), "missing id: {err}");

    // 2. Thumbnail + GeoTIFF -> picks GeoTIFF (even when thumbnail sorts alphabetically first).
    let mixed = serde_json::json!({
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "id": "mixed-scene",
            "bbox": [-122.5, 37.5, -122.1, 37.9],
            "assets": {
                "a_thumbnail": {
                    "href": "https://cdn.example/thumb.png",
                    "type": "image/png",
                    "roles": ["thumbnail"]
                },
                "b_metadata": {
                    "href": "https://cdn.example/meta.xml",
                    "type": "application/xml",
                    "roles": ["metadata"]
                },
                "c_overview": {
                    "href": "https://cdn.example/overview.tif",
                    "type": "image/tiff",
                    "roles": ["overview"]
                },
                "z_analytic": {
                    "href": "https://cdn.example/analytic.tif",
                    "type": "image/tiff; application=geotiff; profile=cloud-optimized",
                    "roles": ["data"]
                }
            }
        }]
    })
    .to_string();
    let cat = InMemoryCatalog::from_json_str(&mixed).unwrap();
    let bb = wgs84_bbox_to_3857([-122.4, 37.6, -122.2, 37.8]);
    assert_eq!(
        cat.query_bbox_3857(bb[0], bb[1], bb[2], bb[3]),
        vec!["https://cdn.example/analytic.tif".to_string()]
    );

    // 3. Key named "visual" that is actually a PNG must NOT beat a real GeoTIFF asset.
    let png_visual = serde_json::json!({
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "id": "png-visual",
            "bbox": [-122.5, 37.5, -122.1, 37.9],
            "assets": {
                "visual": {
                    "href": "https://cdn.example/visual.png",
                    "type": "image/png"
                },
                "band1": {
                    "href": "https://cdn.example/band1.tif",
                    "type": "image/tiff; application=geotiff"
                }
            }
        }]
    })
    .to_string();
    let cat = InMemoryCatalog::from_json_str(&png_visual).unwrap();
    assert_eq!(
        cat.query_bbox_3857(bb[0], bb[1], bb[2], bb[3]),
        vec!["https://cdn.example/band1.tif".to_string()]
    );
}

#[test]
fn mosaicjson_quadkey_roundtrip_zoom_bounds_and_validation() {
    // Quadkey encode/decode roundtrip across zoom levels.
    assert_eq!(tile_to_quadkey(0, 0, 0), "");
    assert_eq!(quadkey_to_tile(""), Some((0, 0)));
    for (z, x, y) in [
        (1, 1, 0),
        (1, 0, 1),
        (4, 9, 6),
        (12, 655, 1583),
        (16, 12345, 54321),
    ] {
        let qk = tile_to_quadkey(z, x, y);
        assert_eq!(qk.len(), z as usize);
        assert_eq!(quadkey_to_tile(&qk), Some((x, y)), "z={z} x={x} y={y}");
    }
    assert_eq!(quadkey_to_tile("0124"), None);
    assert_eq!(quadkey_to_tile(&"0".repeat(31)), None);

    // Empty tiles object is valid, uses minzoom for quadkey_zoom, and reports empty.
    let empty_mj = MosaicJsonCatalog::from_json_str(
        r#"{"mosaicjson":"0.0.3","version":"2.1.0","minzoom":6,"maxzoom":14,"tiles":{}}"#,
    )
    .unwrap();
    assert!(empty_mj.is_empty());
    assert_eq!(empty_mj.len(), 0);
    assert_eq!(empty_mj.quadkey_zoom, 6);
    assert_eq!(empty_mj.minzoom(), 6);
    assert_eq!(empty_mj.maxzoom(), 14);
    assert_eq!(empty_mj.doc_version(), "2.1.0");
    assert_eq!(empty_mj.first_asset(), None);
    assert!(empty_mj.bounds_wgs84().is_some());

    // Explicit quadkey_zoom and default doc_version ("1.0.0") when version is omitted.
    let minimal = MosaicJsonCatalog::from_json_str(
        r#"{"mosaicjson":"0.0.2","minzoom":4,"maxzoom":30,"quadkey_zoom":4,"tiles":{"0123":["a.tif"]}}"#,
    )
    .unwrap();
    assert_eq!(minimal.quadkey_zoom, 4);
    assert_eq!(minimal.doc_version(), "1.0.0");
    assert_eq!(minimal.first_asset(), Some("a.tif"));

    // Invalid MosaicJSON documents rejected.
    for bad in [
        r#"{"minzoom":0,"maxzoom":5,"tiles":{}}"#,
        r#"{"mosaicjson":"0.0.3","minzoom":0,"tiles":{}}"#,
        r#"{"mosaicjson":"0.0.3","minzoom":31,"maxzoom":31,"tiles":{}}"#,
        r#"{"mosaicjson":"0.0.3","minzoom":0,"maxzoom":31,"tiles":{}}"#,
        r#"{"mosaicjson":"0.0.3","minzoom":0,"maxzoom":5,"quadkey_zoom":31,"tiles":{}}"#,
        r#"{"mosaicjson":"0.0.3","minzoom":-1,"maxzoom":5,"tiles":{}}"#,
        r#"{"mosaicjson":"0.0.3","minzoom":0,"maxzoom":5,"bounds":[10,0,-10,10],"tiles":{}}"#,
        r#"{"mosaicjson":"0.0.3","minzoom":0,"maxzoom":5}"#,
        r#"{"mosaicjson":"0.0.3","minzoom":0,"maxzoom":5,"tiles":{"01":[42]}}"#,
        r#"not-json"#,
    ] {
        assert!(
            matches!(
                MosaicJsonCatalog::from_json_str(bad),
                Err(crate::CatalogError::InvalidJson(_))
            ),
            "expected InvalidJson for: {bad}"
        );
    }
}

#[test]
fn mosaicjson_asset_prefix_multi_tile_dedup_and_deterministic_order() {
    // Asset prefix with trailing slash applies to relative paths and preserves scheme URIs.
    let mj = MosaicJsonCatalog::from_json_str(
        r#"{
                "mosaicjson": "0.0.3",
                "name": "prefixed",
                "minzoom": 0,
                "maxzoom": 10,
                "quadkey_zoom": 1,
                "asset_prefix": "s3://bucket/scenes/",
                "tiles": {
                    "0": ["shared.tif", "nw.tif"],
                    "1": ["shared.tif", "https://cdn.example/ne.tif"],
                    "2": ["sw.tif"],
                    "3": []
                }
            }"#,
    )
    .unwrap();
    // Empty asset list for quadkey "3" is dropped.
    assert_eq!(mj.len(), 3);

    // Full world bbox at z=1 scans (ty=0,tx=0)->"0", (ty=0,tx=1)->"1", (ty=1,tx=0)->"2"
    // in deterministic row-major order, deduplicating shared.tif.
    let hits = mj.query_bbox_3857(-ORIGIN_SHIFT, -ORIGIN_SHIFT, ORIGIN_SHIFT, ORIGIN_SHIFT);
    assert_eq!(
        hits,
        vec![
            "s3://bucket/scenes/shared.tif".to_string(),
            "s3://bucket/scenes/nw.tif".to_string(),
            "https://cdn.example/ne.tif".to_string(),
            "s3://bucket/scenes/sw.tif".to_string(),
        ]
    );

    // Trailing slash in asset_prefix does not double-slash.
    let mj_slash = MosaicJsonCatalog::from_json_str(
        r#"{
                "mosaicjson": "0.0.3",
                "minzoom": 0,
                "maxzoom": 2,
                "quadkey_zoom": 0,
                "asset_prefix": "s3://bucket/scenes/",
                "tiles": { "": ["a.tif"] }
            }"#,
    )
    .unwrap();
    assert_eq!(mj_slash.first_asset(), Some("s3://bucket/scenes/a.tif"));

    // Invalid / inverted / non-finite query bboxes return empty.
    assert!(mj.query_bbox_3857(100.0, 0.0, 50.0, 100.0).is_empty());
    assert!(mj.query_bbox_3857(0.0, 100.0, 100.0, 50.0).is_empty());
    assert!(mj.query_bbox_3857(f64::NAN, 0.0, 10.0, 10.0).is_empty());
    assert!(
        mj.query_bbox_3857(f64::NEG_INFINITY, 0.0, 10.0, 10.0)
            .is_empty()
    );

    // Very zoomed-out span (> 4096 tiles at quadkey_zoom=10) iterates indexed quadkeys
    // in deterministic lexicographic order, filtering out-of-bbox quadkeys and deduplicating.
    let qk_nw = tile_to_quadkey(10, 10, 10); // starts with "0..."
    let qk_ne = tile_to_quadkey(10, 900, 10); // starts with "1..."
    let qk_sw = tile_to_quadkey(10, 10, 900); // starts with "2..."
    let zoomed_out_json = serde_json::json!({
        "mosaicjson": "0.0.3",
        "minzoom": 0,
        "maxzoom": 12,
        "quadkey_zoom": 10,
        "tiles": {
            qk_sw.clone(): ["sw.tif"],
            qk_ne.clone(): ["shared.tif", "ne.tif"],
            qk_nw.clone(): ["shared.tif", "nw.tif"]
        }
    })
    .to_string();
    let zo = MosaicJsonCatalog::from_json_str(&zoomed_out_json).unwrap();
    // Query northern hemisphere (spans 1024 * 512 > 4096 tiles): excludes qk_sw, sorts qk_nw < qk_ne.
    let north_hits = zo.query_bbox_3857(-ORIGIN_SHIFT, 0.0, ORIGIN_SHIFT, ORIGIN_SHIFT);
    assert_eq!(
        north_hits,
        vec![
            "shared.tif".to_string(),
            "nw.tif".to_string(),
            "ne.tif".to_string(),
        ]
    );

    // info_json sorts quadkeys deterministically.
    let info = mj.info_json();
    assert_eq!(info["name"], "prefixed");
    assert_eq!(info["tiles_count"], 3);
    assert_eq!(info["quadkeys"], serde_json::json!(["0", "1", "2"]));
}

#[test]
fn mosaicjson_asset_prefix_joining_quadkey_zoom_inference_and_null_bounds() {
    // Direct asset_prefix joining rules: with/without trailing slash, empty prefix,
    // leading-slash absolute paths, and scheme URIs.
    assert_eq!(
        apply_asset_prefix("s3://bucket/scenes", "sub/tile.tif"),
        "s3://bucket/scenes/sub/tile.tif"
    );
    assert_eq!(
        apply_asset_prefix("s3://bucket/scenes/", "sub/tile.tif"),
        "s3://bucket/scenes/sub/tile.tif"
    );
    assert_eq!(
        apply_asset_prefix("s3://bucket/scenes", "/abs/local.tif"),
        "/abs/local.tif"
    );
    assert_eq!(
        apply_asset_prefix("s3://bucket/scenes/", "https://cdn.example/ne.tif"),
        "https://cdn.example/ne.tif"
    );
    assert_eq!(
        apply_asset_prefix("s3://bucket/scenes", "s3://other/b.tif"),
        "s3://other/b.tif"
    );
    assert_eq!(apply_asset_prefix("", "rel.tif"), "rel.tif");

    // End-to-end MosaicJSON parsing with prefix lacking a trailing slash, mixed relative,
    // absolute, and scheme asset URIs.
    let mj_no_slash = MosaicJsonCatalog::from_json_str(
        r#"{
                "mosaicjson": "0.0.3",
                "minzoom": 0,
                "maxzoom": 10,
                "quadkey_zoom": 1,
                "asset_prefix": "s3://bucket/scenes",
                "tiles": {
                    "0": ["rel.tif"],
                    "1": ["https://cdn.example/ne.tif"],
                    "2": ["/abs/sw.tif"]
                }
            }"#,
    )
    .unwrap();
    let hits =
        mj_no_slash.query_bbox_3857(-ORIGIN_SHIFT, -ORIGIN_SHIFT, ORIGIN_SHIFT, ORIGIN_SHIFT);
    assert_eq!(
        hits,
        vec![
            "s3://bucket/scenes/rel.tif".to_string(),
            "https://cdn.example/ne.tif".to_string(),
            "/abs/sw.tif".to_string(),
        ]
    );

    // quadkey_zoom inference from tile key length when omitted or explicitly null.
    let inferred_omitted = MosaicJsonCatalog::from_json_str(
        r#"{"mosaicjson":"0.0.2","minzoom":0,"maxzoom":30,"tiles":{"0123":["a.tif"]}}"#,
    )
    .unwrap();
    assert_eq!(inferred_omitted.quadkey_zoom, 4);

    let inferred_null = MosaicJsonCatalog::from_json_str(
        r#"{"mosaicjson":"0.0.3","minzoom":0,"maxzoom":12,"quadkey_zoom":null,"tiles":{"012":["a.tif"]}}"#,
    )
    .unwrap();
    assert_eq!(inferred_null.quadkey_zoom, 3);

    let inferred_zoom0 = MosaicJsonCatalog::from_json_str(
        r#"{"mosaicjson":"0.0.3","minzoom":2,"maxzoom":10,"tiles":{"":["world.tif"]}}"#,
    )
    .unwrap();
    assert_eq!(inferred_zoom0.quadkey_zoom, 0);

    let null_qk_empty_tiles = MosaicJsonCatalog::from_json_str(
        r#"{"mosaicjson":"0.0.3","minzoom":6,"maxzoom":14,"quadkey_zoom":null,"tiles":{}}"#,
    )
    .unwrap();
    assert_eq!(null_qk_empty_tiles.quadkey_zoom, 6);

    // Explicit `bounds: null` and omitted `bounds` both default to Web Mercator WGS84 bounds.
    let default_bounds = [-180.0, -WEB_MERCATOR_MAX_LAT, 180.0, WEB_MERCATOR_MAX_LAT];
    let null_bounds = MosaicJsonCatalog::from_json_str(
        r#"{"mosaicjson":"0.0.3","minzoom":0,"maxzoom":5,"bounds":null,"tiles":{}}"#,
    )
    .unwrap();
    assert_eq!(null_bounds.bounds_wgs84(), Some(default_bounds));
    assert_eq!(inferred_omitted.bounds_wgs84(), Some(default_bounds));

    let explicit_bounds = MosaicJsonCatalog::from_json_str(
        r#"{"mosaicjson":"0.0.3","minzoom":0,"maxzoom":5,"bounds":[-10.0,20.0,30.0,40.0],"tiles":{}}"#,
    )
    .unwrap();
    assert_eq!(
        explicit_bounds.bounds_wgs84(),
        Some([-10.0, 20.0, 30.0, 40.0])
    );
}

#[test]
fn in_memory_catalog_tiers_priority_ties_and_json_array_format() {
    // Combine fine-grid scene, coarse-grid scene, overflow (global) scene,
    // inverted bbox, and equal-priority ties.
    let cat = InMemoryCatalog::new(vec![
        SceneEntry {
            uri: "fine_tie_a.tif".into(),
            bbox_3857: [-1_000.0, -1_000.0, 1_000.0, 1_000.0],
            priority: 10,
        },
        SceneEntry {
            uri: "fine_tie_b.tif".into(),
            // Inverted bbox coordinates are normalized at construction.
            bbox_3857: [1_000.0, 1_000.0, -1_000.0, -1_000.0],
            priority: 10,
        },
        SceneEntry {
            uri: "coarse_mid.tif".into(),
            bbox_3857: [-2_000_000.0, -2_000_000.0, 2_000_000.0, 2_000_000.0],
            priority: 20,
        },
        SceneEntry {
            uri: "overflow_top.tif".into(),
            bbox_3857: [-ORIGIN_SHIFT, -ORIGIN_SHIFT, ORIGIN_SHIFT, ORIGIN_SHIFT],
            priority: 30,
        },
    ]);
    let hits = cat.query_bbox_3857(-500.0, -500.0, 500.0, 500.0);
    assert_eq!(
        hits,
        vec![
            "overflow_top.tif".to_string(),
            "coarse_mid.tif".to_string(),
            "fine_tie_a.tif".to_string(),
            "fine_tie_b.tif".to_string(),
        ]
    );

    // Distinct instances get distinct cache generations.
    let cat2 = InMemoryCatalog::new(vec![]);
    assert_ne!(cat.cache_generation(), cat2.cache_generation());

    // JSON array format supports url/uri/href, bbox_3857, and explicit priority.
    let arr_json = r#"[
            {"url": "/a.tif", "bbox_3857": [-100, -100, 100, 100], "priority": 5},
            {"uri": "/b.tif", "bbox": [-0.01, -0.01, 0.01, 0.01], "priority": 15},
            {"href": "/c.tif", "bbox_3857": [-100, -100, 100, 100], "datetime": "2024-05-01T00:00:00Z"}
        ]"#;
    let arr_cat = InMemoryCatalog::from_json_str(arr_json).unwrap();
    assert_eq!(arr_cat.len(), 3);
    let arr_hits = arr_cat.query_bbox_3857(-50.0, -50.0, 50.0, 50.0);
    // /c.tif derives nanosecond timestamp priority (> 15), then /b.tif (15), then /a.tif (5).
    assert_eq!(
        arr_hits,
        vec![
            "/c.tif".to_string(),
            "/b.tif".to_string(),
            "/a.tif".to_string()
        ]
    );

    // Malformed array entries and unknown top-level objects are rejected.
    for bad in [
        r#"["not-an-object"]"#,
        r#"[{"bbox": [0, 0, 1, 1]}]"#,
        r#"[{"url": "/a.tif", "bbox_3857": [1, 2]}]"#,
        r#"{"unexpected": true}"#,
    ] {
        assert!(
            matches!(
                InMemoryCatalog::from_json_str(bad),
                Err(crate::CatalogError::InvalidJson(_))
            ),
            "expected InvalidJson for: {bad}"
        );
    }
}

#[test]
fn catalog_scene_asset_selection_and_resolve_hrefs() {
    // CatalogScene::resolve_hrefs with multi-asset scene.
    let mut assets = BTreeMap::new();
    assets.insert("B04".into(), "s3://b/red.tif".into());
    assets.insert("B08".into(), "s3://b/nir.tif".into());
    assets.insert("visual".into(), "s3://b/vis.tif".into());
    let scene = CatalogScene {
        id: Some("s1".into()),
        collection: Some("s2".into()),
        bbox_wgs84: None,
        assets,
    };
    assert_eq!(scene.primary_href(), Some("s3://b/vis.tif"));
    assert_eq!(
        scene.resolve_hrefs(&[], false),
        Some(vec!["s3://b/vis.tif".into()])
    );
    assert_eq!(
        scene.resolve_hrefs(&["B08".into(), "B04".into()], false),
        Some(vec!["s3://b/nir.tif".into(), "s3://b/red.tif".into()])
    );
    assert_eq!(
        scene.resolve_hrefs(&["B04".into(), "missing".into()], false),
        None
    );

    // Single-URI scene respects allow_flat_fallback.
    let flat = CatalogScene::from_single_uri("s3://b/single.tif".into());
    assert_eq!(
        flat.resolve_hrefs(&["B04".into()], true),
        Some(vec!["s3://b/single.tif".into()])
    );
    assert_eq!(flat.resolve_hrefs(&["B04".into()], false), None);

    // select_primary_asset_href fallback chain: raster tiff > rendered_preview > first non-empty.
    assert_eq!(
        select_primary_asset_href(&[
            ("rendered_preview", "https://ex/prev.png", Some("image/png")),
            ("band_a", "https://ex/a.tif", Some("image/tiff")),
        ]),
        Some("https://ex/a.tif")
    );
    assert_eq!(
        select_primary_asset_href(&[
            ("meta", "https://ex/meta.xml", Some("application/xml")),
            ("rendered_preview", "https://ex/prev.png", Some("image/png")),
        ]),
        Some("https://ex/prev.png")
    );
    assert_eq!(
        select_primary_asset_href(&[("empty", "", None), ("other", "https://ex/raw.bin", None)]),
        Some("https://ex/raw.bin")
    );
    assert_eq!(select_primary_asset_href(&[("empty", "", None)]), None);
}

#[test]
fn wgs84_bbox_to_3857_antimeridian_shifted_and_polar_bounds() {
    // Antimeridian crossing (west > east) conservatively covers full WebMercator X span.
    let anti = wgs84_bbox_to_3857([170.0, -10.0, -170.0, 10.0]);
    assert!((anti[0] - (-ORIGIN_SHIFT)).abs() < 1e-6);
    assert!((anti[2] - ORIGIN_SHIFT).abs() < 1e-6);
    assert!(anti[1] < 0.0 && anti[3] > 0.0);

    // Wholly west-shifted regional bbox (<-180°) normalizes by +360°.
    let west_shifted = wgs84_bbox_to_3857([-300.0, 10.0, -250.0, 20.0]);
    let normal = wgs84_bbox_to_3857([60.0, 10.0, 110.0, 20.0]);
    for i in 0..4 {
        assert!((west_shifted[i] - normal[i]).abs() < 1e-6, "axis {i}");
    }

    // Polar latitudes clamp cleanly to WebMercator bounds without NaN/Inf.
    let polar = wgs84_bbox_to_3857([-10.0, -90.0, 10.0, 90.0]);
    assert!(polar.iter().all(|v| v.is_finite()));
    assert!((polar[1] - (-ORIGIN_SHIFT)).abs() < 1.0);
    assert!((polar[3] - ORIGIN_SHIFT).abs() < 1.0);

    // Inverted latitude order normalizes so min_y <= max_y.
    let inv_lat = wgs84_bbox_to_3857([0.0, 40.0, 10.0, 20.0]);
    assert!(inv_lat[1] < inv_lat[3]);
}

#[tokio::test]
async fn query_scenes_applies_scan_limit() {
    let mem = InMemoryCatalog::new(vec![
        SceneEntry {
            uri: "/low.tif".into(),
            bbox_3857: [-100.0, -100.0, 100.0, 100.0],
            priority: 1,
        },
        SceneEntry {
            uri: "/high.tif".into(),
            bbox_3857: [-100.0, -100.0, 100.0, 100.0],
            priority: 2,
        },
    ]);
    let q = CatalogQuery {
        bbox_3857: [-50.0, -50.0, 50.0, 50.0],
        scan_limit: Some(1),
        ..Default::default()
    };
    let scenes = mem.query_scenes_3857_async(&q).await.unwrap();
    assert_eq!(scenes.len(), 1);
    assert_eq!(scenes[0].primary_href(), Some("/high.tif"));
}

#[tokio::test]
async fn query_scenes_preserves_default_asset_selection_and_filters_disallowed_remote_assets() {
    let fc = serde_json::json!({
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "bbox": [0.0, 0.0, 1.0, 1.0],
                "properties": { "priority": 3 },
                "assets": {
                    "a_thumb": { "href": "https://example.com/thumb.tif", "roles": ["thumbnail"] },
                    "main": { "href": "https://example.com/main.tif", "roles": ["data"] }
                }
            },
            {
                "type": "Feature",
                "bbox": [0.0, 0.0, 1.0, 1.0],
                "url": "https://example.com/explicit.tif",
                "properties": { "priority": 2 },
                "assets": {
                    "visual": { "href": "https://example.com/visual.tif" }
                }
            },
            {
                "type": "Feature",
                "bbox": [0.0, 0.0, 1.0, 1.0],
                "properties": { "priority": 1 },
                "assets": {
                    "a_png": { "href": "https://example.com/p.png", "type": "image/png" },
                    "cog": { "href": "https://example.com/signed-object", "type": "image/tiff; application=geotiff" },
                    "local_thumb": { "href": "./thumb.png" }
                }
            }
        ]
    })
    .to_string();

    // Remote catalog loads cleanly despite the unused relative `./thumb.png` asset.
    let cat = load_catalog_json_str_for_uri(&fc, "https://example.com/catalog.json")
        .expect("remote catalog with relative unused thumbnail should load");
    let bbox_3857 = wgs84_bbox_to_3857([0.2, 0.2, 0.8, 0.8]);

    // With empty q.assets, default asset selection matches roles/url/MIME exactly.
    let default_scenes = cat
        .query_scenes_3857_async(&CatalogQuery {
            bbox_3857,
            ..Default::default()
        })
        .await
        .unwrap();
    let default_hrefs: Vec<Option<&str>> =
        default_scenes.iter().map(|s| s.primary_href()).collect();
    assert_eq!(
        default_hrefs,
        vec![
            Some("https://example.com/main.tif"),
            Some("https://example.com/explicit.tif"),
            Some("https://example.com/signed-object"),
        ]
    );

    // Allowed named asset is reachable via ?assets=visual.
    let vis_scenes = cat
        .query_scenes_3857_async(&CatalogQuery {
            bbox_3857,
            assets: vec!["visual".into()],
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(vis_scenes.len(), 1);
    assert_eq!(
        vis_scenes[0].resolve_hrefs(&["visual".into()], true),
        Some(vec!["https://example.com/visual.tif".into()])
    );

    // Disallowed relative asset `./thumb.png` was stripped and is unreachable via ?assets=.
    let thumb_scenes = cat
        .query_scenes_3857_async(&CatalogQuery {
            bbox_3857,
            assets: vec!["local_thumb".into()],
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(thumb_scenes.is_empty());
}

#[test]
fn geojson_geometry_bbox_enforces_depth_limit_and_strict_siblings() {
    let mut at_32 = serde_json::json!({"type": "Point", "coordinates": [2.0, 3.0]});
    for _ in 0..32 {
        at_32 = serde_json::json!({"type": "GeometryCollection", "geometries": [at_32]});
    }
    assert_eq!(geojson_geometry_bbox(&at_32), Some([2.0, 3.0, 2.0, 3.0]));
    let at_33 = serde_json::json!({"type": "GeometryCollection", "geometries": [at_32]});
    assert_eq!(geojson_geometry_bbox(&at_33), None);

    let mixed = serde_json::json!({
        "type": "GeometryCollection",
        "geometries": [
            {"type": "Polygon", "coordinates": []},
            {"type": "Point", "coordinates": [1.0, 2.0]},
            {"type": "Point", "coordinates": ["bad", 2.0]}
        ]
    });
    assert_eq!(geojson_geometry_bbox(&mixed), None);
}

#[test]
fn tile_to_quadkey_handles_zoom_above_32_without_overflow() {
    let qk33 = tile_to_quadkey(33, 0, 0);
    assert_eq!(qk33.len(), 33);
    assert!(qk33.bytes().all(|b| b == b'0'));

    let qk34 = tile_to_quadkey(34, 1, 2);
    assert_eq!(qk34.len(), 34);
    assert!(qk34.starts_with("00"));
    assert_eq!(&qk34[2..], tile_to_quadkey(32, 1, 2));
}

#[test]
fn mosaicjson_rejects_mismatched_quadkey_lengths() {
    for bad in [
        // Shorter than explicit quadkey_zoom
        r#"{"mosaicjson":"0.0.3","minzoom":0,"maxzoom":4,"quadkey_zoom":2,"tiles":{"0":["a.tif"]}}"#,
        // Longer than explicit quadkey_zoom
        r#"{"mosaicjson":"0.0.3","minzoom":0,"maxzoom":4,"quadkey_zoom":2,"tiles":{"012":["a.tif"]}}"#,
        // Empty URI array still checked against quadkey_zoom
        r#"{"mosaicjson":"0.0.3","minzoom":0,"maxzoom":4,"quadkey_zoom":2,"tiles":{"0":[]}}"#,
        // Mixed lengths when quadkey_zoom is inferred
        r#"{"mosaicjson":"0.0.3","minzoom":0,"maxzoom":4,"tiles":{"0":["a.tif"],"01":["b.tif"]}}"#,
    ] {
        assert!(
            matches!(
                MosaicJsonCatalog::from_json_str(bad),
                Err(crate::CatalogError::InvalidJson(_))
            ),
            "expected InvalidJson for mismatched quadkey length: {bad}"
        );
    }
}

#[tokio::test]
async fn in_memory_sort_by_datetime_orders_newest_first_before_scan_limit() {
    let day = |y: i32| -> Option<(i128, i128)> {
        let (lo, hi) = parse_iso_datetime_bounds_ns(&format!("{y}-01-01T00:00:00Z")).unwrap();
        Some((lo, hi))
    };
    // (uri, priority, datetime): priority order A, B, C, D conflicts with datetime order.
    let spec = [
        ("/a.tif", 100, day(2020)),
        ("/b.tif", 1, day(2025)),
        ("/c.tif", 50, day(2025)),
        ("/d.tif", 200, None),
    ];
    let bbox = [-100.0, -100.0, 100.0, 100.0];
    let mem = InMemoryCatalog::new_with_datetimes(
        spec.iter()
            .map(|&(uri, priority, dt)| {
                let entry = SceneEntry {
                    uri: uri.into(),
                    bbox_3857: bbox,
                    priority,
                };
                (entry, dt)
            })
            .collect(),
    );

    for sort in [None, Some(false), Some(true)] {
        // Oracle: priority-descending, or (newest start, undated last, higher priority) when sorting.
        let mut oracle: Vec<_> = spec.to_vec();
        if sort == Some(true) {
            oracle.sort_by_key(|&(_, p, dt)| (std::cmp::Reverse(dt.map(|(lo, _)| lo)), -p));
        } else {
            oracle.sort_by_key(|&(_, p, _)| -p);
        }
        for limit in [Some(0), Some(1), Some(2), Some(3), None] {
            let q = CatalogQuery {
                bbox_3857: [-50.0, -50.0, 50.0, 50.0],
                scan_limit: limit,
                sort_by_datetime: sort,
                ..Default::default()
            };
            let want: Vec<&str> = oracle
                .iter()
                .take(limit.unwrap_or(usize::MAX))
                .map(|&(u, _, _)| u)
                .collect();
            let scenes = mem.query_scenes_3857_async(&q).await.unwrap();
            let scene_uris: Vec<&str> = scenes.iter().map(|s| s.primary_href().unwrap()).collect();
            let uris = mem.query_scene_uris_3857_sync(&q).unwrap();
            let uri_only: Vec<&str> = uris.iter().map(|u| u.as_slice()[0].as_ref()).collect();
            assert_eq!(scene_uris, want, "scenes sort={sort:?} limit={limit:?}");
            assert_eq!(uri_only, want, "uris sort={sort:?} limit={limit:?}");
        }
    }

    let newest = CatalogQuery {
        bbox_3857: [-50.0, -50.0, 50.0, 50.0],
        scan_limit: Some(1),
        sort_by_datetime: Some(true),
        ..Default::default()
    };
    let scenes = mem.query_scenes_3857_async(&newest).await.unwrap();
    assert_eq!(scenes[0].primary_href(), Some("/c.tif"));
}

#[test]
fn mosaicjson_wide_query_preserves_meter_overlap() {
    let cat = load_catalog_json_str(r#"{"mosaicjson":"0.0.3","minzoom":1,"maxzoom":1,"quadkey_zoom":1,"tiles":{"0":["/west.tif"]}}"#).unwrap();
    // Key 0 is west of x=0 and north of y=0. Touching alone is insufficient.
    for west in [0., -1.] {
        let hits = cat.query_bbox_3857(west, 1_000_000., 10_000_000., 11_000_000.);
        assert_eq!(hits.len(), usize::from(west < 0.), "west={west}");
    }
}

#[test]
fn mosaicjson_half_open_bounds_preserve_submeter_overlaps() {
    let cat = load_catalog_json_str(
        r#"{
        "mosaicjson":"0.0.3","minzoom":1,"maxzoom":1,"quadkey_zoom":1,
        "tiles":{"0":["/west.tif"],"1":["/east.tif"],"3":["/south.tif"]}
    }"#,
    )
    .unwrap();
    for delta in [1e-8, 1e-12] {
        assert_eq!(
            cat.query_bbox_3857(-delta, 1., delta, 2.),
            ["/west.tif", "/east.tif"]
        );
        assert_eq!(
            cat.query_bbox_3857(1., -delta, 2., delta),
            ["/east.tif", "/south.tif"]
        );
        assert_eq!(cat.query_bbox_3857(-delta, 1., 0., 2.), ["/west.tif"]);
        assert_eq!(cat.query_bbox_3857(0., 1., delta, 2.), ["/east.tif"]);
    }
    for east in [0.5, 0.000_000_5] {
        assert_eq!(
            cat.query_bbox_3857(-1_000_000.0, 100.0, east, 1_000_100.0),
            ["/west.tif", "/east.tif"]
        );
    }
    assert_eq!(cat.query_bbox_3857(-100., 0., 0., 100.), ["/west.tif"]);
    assert_eq!(cat.query_bbox_3857(0., 0., 100., 100.), ["/east.tif"]);
    assert_eq!(cat.query_bbox_3857(0., 0., 0., 0.), ["/south.tif"]);
    assert_eq!(
        cat.query_bbox_3857(0., -0.5, 100., 100.),
        ["/east.tif", "/south.tif"]
    );
}

#[test]
fn json_priority_requires_a_signed_integer_or_null() {
    use serde_json::json;
    for priority in [
        json!(5.0),
        json!("5"),
        json!(true),
        json!({}),
        json!([]),
        json!(u64::MAX),
        json!(null),
        json!(-5),
        json!(i64::MAX),
    ] {
        let scene = json!([{"url":"a.tif","bbox":[0,0,1,1],"priority":priority}]);
        let mut feature = json!({"bbox":[0,0,1,1],"assets":{"data":{"href":"a.tif"}},
            "properties":{"priority":priority}});
        let stac = json!({"features":[feature]});
        feature["properties"] = json!({});
        feature["priority"] = priority.clone();
        for input in [scene, stac, json!({"features":[feature]})] {
            let result = InMemoryCatalog::from_json_value(&input);
            if priority.is_null() || priority.is_i64() {
                result.unwrap();
            } else {
                assert!(
                    matches!(result,Err(crate::CatalogError::InvalidJson(msg)) if msg.contains("priority")),
                    "{input}"
                );
            }
        }
    }
}

#[test]
fn stac_priority_prefers_properties_then_feature_then_datetime() {
    let json = serde_json::json!({"features": [
        {"bbox":[0,0,1,1], "properties":{"priority":null,"datetime":"1970-01-01T00:00:00Z"}, "assets":{"data":{"href":"dated.tif"}}},
        {"bbox":[0,0,1,1], "priority":5, "properties":{"priority":null}, "assets":{"data":{"href":"feature.tif"}}},
        {"bbox":[0,0,1,1], "priority":-1, "properties":{"priority":10}, "assets":{"data":{"href":"properties.tif"}}},
        {"bbox":[0,0,1,1], "assets":{"data":{"href":"undated.tif"}}}
    ]});
    let catalog = InMemoryCatalog::from_json_value(&json).unwrap();
    assert_eq!(
        catalog.query_bbox_3857(10., 10., 20., 20.),
        ["properties.tif", "feature.tif", "dated.tif", "undated.tif"]
    );
}

#[test]
fn mosaicjson_bounds_require_exactly_four_finite_numbers() {
    for bounds in [
        r#"[0,0,null,1,1,"bad"]"#,
        "[0,0,0,1,1,1]",
        "[0,0,null,1]",
        r#"[0,0,"1",1]"#,
        "[0,0,true,1]",
        "[0,0,1]",
        "[0,0,1,1,2]",
        "[0,0,NaN,1]",
        "[0,0,1e999,1]",
    ] {
        let doc = format!(
            r#"{{"mosaicjson":"0.0.3","minzoom":0,"maxzoom":2,"bounds":{bounds},"tiles":{{}}}}"#
        );
        assert!(MosaicJsonCatalog::from_json_str(&doc).is_err(), "{bounds}");
        assert!(load_catalog_json_str(&doc).is_err(), "{bounds}");
    }
}

#[test]
fn mosaicjson_single_key_deduplicates_before_limit_like_overviews() {
    let catalog = MosaicJsonCatalog::from_json_str(
        r#"{"mosaicjson":"0.0.3","minzoom":0,"maxzoom":2,"tiles":{"0":["a","a","b","a","c"]}}"#,
    )
    .unwrap();
    for z in 0..=2 {
        let [w, s, e, n] = tile_bounds_3857(TileCoord::new(z, 0, 0)).to_array();
        assert_eq!(catalog.query_bbox_3857(w, s, e, n), ["a", "b", "c"]);
        for limit in 0..=4 {
            let hits = catalog.query_uris_into(w, s, e, n, limit, |uri| uri.to_string());
            assert_eq!(
                hits,
                &["a", "b", "c"][..limit.min(3)],
                "z={z}, limit={limit}"
            );
        }
    }
}
