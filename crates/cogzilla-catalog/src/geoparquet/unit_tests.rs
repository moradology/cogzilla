use super::test_fixtures::{RichStacRow, build_custom_stac_geoparquet, build_rich_stac_geoparquet};
use super::*;
use crate::catalog::{CatalogQuery, DatetimeRange, wgs84_bbox_to_3857};
use crate::datetime::parse_rfc3339_to_utc_ns;
use cogzilla_io::MemoryByteStore;

#[test]
fn is_geoparquet_catalog_uri_classifies_supported_and_unsupported_uris() {
    // Direct parquet / geoparquet paths (case-insensitive, with query/fragment/whitespace)
    assert!(is_geoparquet_catalog_uri("s3://bucket/items.parquet"));
    assert!(is_geoparquet_catalog_uri(
        "https://example.com/items.geoparquet?sig=abc#frag"
    ));
    assert!(is_geoparquet_catalog_uri("  /data/ITEMS.PARQUET  "));

    // Hive directory prefixes (trailing slash)
    assert!(is_geoparquet_catalog_uri("s3://bucket/hive/"));
    assert!(is_geoparquet_catalog_uri("mem://hive/?list-type=2"));
    assert!(is_geoparquet_catalog_uri("/var/data/partitions/"));

    // Iceberg metadata.json
    assert!(is_geoparquet_catalog_uri("metadata.json"));
    assert!(is_geoparquet_catalog_uri(
        "s3://bucket/table/metadata/metadata.json"
    ));
    assert!(is_geoparquet_catalog_uri(
        "https://example.com/iceberg/METADATA.JSON?v=2#top"
    ));

    // Unsupported / non-geoparquet URIs
    assert!(!is_geoparquet_catalog_uri(""));
    assert!(!is_geoparquet_catalog_uri("s3://bucket/catalog.json"));
    assert!(!is_geoparquet_catalog_uri("s3://bucket/stac-metadata.json"));
    assert!(!is_geoparquet_catalog_uri("s3://bucket/scene.tif"));
    assert!(!is_geoparquet_catalog_uri("s3://bucket/hive"));
}

#[test]
fn geoparquet_options_default_values() {
    let opts = GeoparquetOptions::default();
    assert!(opts.assets.is_empty());
    assert_eq!(opts.scan_limit, DEFAULT_SCAN_LIMIT);
    assert!(!opts.sort_by_datetime);
    assert!(opts.collections.is_empty());
}

#[tokio::test]
async fn open_clamps_scan_limit_and_reports_single_file_metadata_and_debug() {
    let ts = parse_rfc3339_to_utc_ns("2025-02-01T00:00:00Z").unwrap().0 / 1_000_000;
    let (pfile, _) = build_rich_stac_geoparquet(
        &[
            vec![RichStacRow {
                id: "a",
                collection: "s2",
                bbox: [-10.0, -5.0, 10.0, 5.0],
                datetime_ms: ts as i64,
                cloud_cover: 1.0,
                platform: "s2a",
                red_href: "https://cdn.example/a_red.tif",
                nir_href: "https://cdn.example/a_nir.tif",
            }],
            vec![RichStacRow {
                id: "b",
                collection: "s2",
                bbox: [20.0, 10.0, 30.0, 20.0],
                datetime_ms: ts as i64,
                cloud_cover: 2.0,
                platform: "s2b",
                red_href: "https://cdn.example/b_red.tif",
                nir_href: "https://cdn.example/b_nir.tif",
            }],
        ],
        false,
    );
    let store = Arc::new(MemoryByteStore::new());
    store.insert("mem://single/items.parquet", pfile);

    let cat_low = GeoparquetCatalog::open(
        Arc::clone(&store),
        "mem://single/items.parquet",
        GeoparquetOptions {
            scan_limit: 0,
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert_eq!(cat_low.opts.scan_limit, 1);

    let cat_high = GeoparquetCatalog::open(
        Arc::clone(&store),
        "mem://single/items.parquet",
        GeoparquetOptions {
            scan_limit: MAX_SCAN_LIMIT + 500,
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert_eq!(cat_high.opts.scan_limit, MAX_SCAN_LIMIT);

    assert_eq!(cat_high.uri(), "mem://single/items.parquet");
    assert_eq!(cat_high.partition_count(), 1);
    assert_eq!(cat_high.len(), 2);
    assert_eq!(cat_high.bounds_wgs84(), Some([-10.0, -5.0, 30.0, 20.0]));
    assert_eq!(
        cat_high.asset_names(),
        vec!["red".to_string(), "nir".to_string()]
    );
    assert!(cat_high.supports_named_assets());

    // Sync stub always returns empty vec
    assert!(cat_high.query_bbox_3857(0.0, 0.0, 100.0, 100.0).is_empty());

    // info_json reflects single-file backend, bounds, partitions, scenes, and assets
    let info = cat_high.info_json();
    assert_eq!(info["backend"], "geoparquet");
    assert_eq!(info["partitions"], 1);
    assert_eq!(info["scenes"], 2);
    assert_eq!(info["assets"], serde_json::json!(["red", "nir"]));
    assert_eq!(info["bounds"], serde_json::json!([-10.0, -5.0, 30.0, 20.0]));

    // Distinct instances have distinct cache generations; invalidate allocates a fresh generation
    let g_low = cat_low.cache_generation();
    let g_high = cat_high.cache_generation();
    assert_ne!(g_low, g_high);
    cat_high.invalidate();
    assert_ne!(cat_high.cache_generation(), g_high);
    assert_ne!(cat_high.cache_generation(), g_low);

    // Debug representation includes struct name and key fields
    let dbg = format!("{cat_high:?}");
    assert!(dbg.contains("GeoparquetCatalog"));
    assert!(dbg.contains("mem://single/items.parquet"));
    assert!(dbg.contains("partition_count"));
}

#[tokio::test]
async fn open_rejects_invalid_and_unrecognized_manifest_json() {
    let store = Arc::new(MemoryByteStore::new());
    store.insert("mem://bad/corrupt.json", b"{not valid json".to_vec());
    store.insert("mem://bad/unknown.json", br#"{"hello": "world"}"#.to_vec());

    let err_corrupt = GeoparquetCatalog::open(
        Arc::clone(&store),
        "mem://bad/corrupt.json",
        GeoparquetOptions::default(),
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err_corrupt, CatalogError::BadRequest(ref msg) if msg.contains("invalid GeoParquet manifest JSON")),
        "unexpected error: {err_corrupt:?}"
    );

    let err_unknown = GeoparquetCatalog::open(
        Arc::clone(&store),
        "mem://bad/unknown.json",
        GeoparquetOptions::default(),
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err_unknown, CatalogError::BadRequest(ref msg) if msg.contains("unrecognized GeoParquet catalog format")),
        "unexpected error: {err_unknown:?}"
    );
}

#[tokio::test]
async fn info_json_and_metadata_for_manifest_hive_and_iceberg_backends() {
    let (pfile, _) =
        build_custom_stac_geoparquet(&[([-2.0, -2.0, 2.0, 2.0], "https://cdn.example/tile.tif")]);
    let store = Arc::new(MemoryByteStore::new());
    store.insert("mem://cat/p0.parquet", pfile.clone());
    store.insert("mem://cat/p1.parquet", pfile.clone());

    // 1. JSON manifest: unions partition bounds, sums num_rows, omits assets when empty,
    //    and surviving_row_group_indices is empty before lazy open.
    let manifest = serde_json::json!({
        "partitions": [
            { "href": "p0.parquet", "bbox": [-10.0, -5.0, 0.0, 5.0], "num_rows": 3 },
            { "href": "p1.parquet", "bbox": [5.0, 0.0, 20.0, 15.0], "num_rows": 7 }
        ]
    });
    store.insert(
        "mem://cat/manifest.json",
        serde_json::to_vec(&manifest).unwrap(),
    );

    let m_cat = GeoparquetCatalog::open(
        Arc::clone(&store),
        "mem://cat/manifest.json",
        GeoparquetOptions::default(),
    )
    .await
    .unwrap();
    assert_eq!(m_cat.partition_count(), 2);
    assert_eq!(m_cat.len(), 10);
    assert_eq!(m_cat.bounds_wgs84(), Some([-10.0, -5.0, 20.0, 15.0]));
    assert!(m_cat.asset_names().is_empty());
    assert!(
        m_cat
            .surviving_row_group_indices([-5.0, -5.0, 5.0, 5.0])
            .is_empty(),
        "lazy unopened manifest partition has no opened row groups yet"
    );
    let m_info = m_cat.info_json();
    assert_eq!(m_info["backend"], "geoparquet-manifest");
    assert_eq!(m_info["partitions"], 2);
    assert_eq!(m_info["scenes"], 10);
    assert!(m_info.get("assets").is_none());

    // 2. Hive prefix: ignores non-parquet files, reports geoparquet-hive backend,
    //    and falls back to partition_count() for len() when total_rows is None.
    store.insert("mem://hive/year=2025/_SUCCESS", Vec::new());
    store.insert("mem://hive/year=2025/README.txt", b"ignore me".to_vec());
    store.insert("mem://hive/year=2025/part-0.parquet", pfile.clone());
    store.insert("mem://hive/year=2026/part-1.geoparquet", pfile);

    let h_cat = GeoparquetCatalog::open(
        Arc::clone(&store),
        "mem://hive/",
        GeoparquetOptions::default(),
    )
    .await
    .unwrap();
    assert_eq!(h_cat.partition_count(), 2);
    assert_eq!(h_cat.len(), 2);
    assert_eq!(h_cat.bounds_wgs84(), None);
    let h_info = h_cat.info_json();
    assert_eq!(h_info["backend"], "geoparquet-hive");
    assert_eq!(h_info["partitions"], 2);
    assert_eq!(h_info["scenes"], 2);

    // 3. Iceberg metadata.json (empty table with no snapshots -> 0 partitions, iceberg backend)
    let iceberg_meta = serde_json::json!({
        "format-version": 2,
        "location": "mem://iceberg",
        "snapshots": []
    });
    store.insert(
        "mem://iceberg/metadata/metadata.json",
        serde_json::to_vec(&iceberg_meta).unwrap(),
    );
    let i_cat = GeoparquetCatalog::open(
        Arc::clone(&store),
        "mem://iceberg/metadata/metadata.json",
        GeoparquetOptions::default(),
    )
    .await
    .unwrap();
    assert_eq!(i_cat.partition_count(), 0);
    assert_eq!(i_cat.len(), 0);
    assert_eq!(i_cat.info_json()["backend"], "iceberg-geoparquet");
}

#[tokio::test]
async fn scene_catalog_3857_async_methods_convert_bbox_and_handle_open_datetime_range() {
    let ts_jan = parse_rfc3339_to_utc_ns("2025-01-15T12:00:00Z").unwrap().0 / 1_000_000;
    let ts_jul = parse_rfc3339_to_utc_ns("2025-07-15T12:00:00Z").unwrap().0 / 1_000_000;

    let (pfile, _) = build_rich_stac_geoparquet(
        &[vec![
            RichStacRow {
                id: "jan_scene",
                collection: "s2",
                bbox: [0.0, 0.0, 5.0, 5.0],
                datetime_ms: ts_jan as i64,
                cloud_cover: 5.0,
                platform: "s2a",
                red_href: "https://cdn.example/jan_red.tif",
                nir_href: "https://cdn.example/jan_nir.tif",
            },
            RichStacRow {
                id: "jul_scene",
                collection: "s2",
                bbox: [0.0, 0.0, 5.0, 5.0],
                datetime_ms: ts_jul as i64,
                cloud_cover: 5.0,
                platform: "s2b",
                red_href: "https://cdn.example/jul_red.tif",
                nir_href: "https://cdn.example/jul_nir.tif",
            },
        ]],
        false,
    );
    let store = Arc::new(MemoryByteStore::new());
    store.insert("mem://s3857/items.parquet", pfile);

    let cat = GeoparquetCatalog::open(
        Arc::clone(&store),
        "mem://s3857/items.parquet",
        GeoparquetOptions {
            assets: vec!["red".into()],
            ..Default::default()
        },
    )
    .await
    .unwrap();

    let bbox_3857 = wgs84_bbox_to_3857([1.0, 1.0, 4.0, 4.0]);

    // query_bbox_3857_async returns both scenes without coverage grid
    let hrefs = cat
        .query_bbox_3857_async(bbox_3857[0], bbox_3857[1], bbox_3857[2], bbox_3857[3], None)
        .await
        .unwrap();
    assert_eq!(
        hrefs,
        vec![
            "https://cdn.example/jan_red.tif",
            "https://cdn.example/jul_red.tif"
        ]
    );

    // query_scenes_3857_async returns full CatalogScene records
    let scenes = cat
        .query_scenes_3857_async(&CatalogQuery {
            bbox_3857,
            assets: vec!["nir".into()],
            ..Default::default()
        })
        .await
        .unwrap();
    let ids: Vec<_> = scenes.iter().filter_map(|s| s.id.as_deref()).collect();
    assert_eq!(ids, vec!["jan_scene", "jul_scene"]);
    assert_eq!(
        scenes[0].assets.get("nir").map(String::as_str),
        Some("https://cdn.example/jan_nir.tif")
    );

    // query_bbox_3857_in_datetime_async with unbounded range returns all matching scenes
    let open_range = DatetimeRange {
        start_ns: None,
        end_ns: None,
    };
    let all_dt = cat
        .query_bbox_3857_in_datetime_async(
            bbox_3857[0],
            bbox_3857[1],
            bbox_3857[2],
            bbox_3857[3],
            &open_range,
            None,
        )
        .await
        .unwrap();
    assert_eq!(all_dt.len(), 2);

    // Bounded range restricts to July scene only
    let jul_only = DatetimeRange::parse("2025-06-01T00:00:00Z/2025-08-01T00:00:00Z").unwrap();
    let filtered = cat
        .query_bbox_3857_in_datetime_async(
            bbox_3857[0],
            bbox_3857[1],
            bbox_3857[2],
            bbox_3857[3],
            &jul_only,
            None,
        )
        .await
        .unwrap();
    assert_eq!(filtered.len(), 1);
    assert!(filtered[0].contains("jul_"));
}

#[tokio::test]
async fn query_scenes_3857_async_honors_wgs84_bbox_for_polar_scenes_1884() {
    let (pfile, _) = build_custom_stac_geoparquet(&[
        (
            [-20.0, 86.0, 20.0, 88.0],
            "https://cdn.example/north_polar.tif",
        ),
        (
            [-20.0, -88.0, 20.0, -86.0],
            "https://cdn.example/south_polar.tif",
        ),
        ([-10.0, 40.0, 10.0, 45.0], "https://cdn.example/mid_lat.tif"),
    ]);
    let store = Arc::new(MemoryByteStore::new());
    store.insert("mem://polar/items.parquet", pfile);

    let cat = GeoparquetCatalog::open(
        Arc::clone(&store),
        "mem://polar/items.parquet",
        GeoparquetOptions {
            assets: vec!["visual".into()],
            ..Default::default()
        },
    )
    .await
    .unwrap();

    // Without wgs84_bbox, Web Mercator clamping at ±85.051129° misses polar scenes.
    let clamped_north = cat
        .query_scenes_3857_async(&CatalogQuery {
            bbox_3857: wgs84_bbox_to_3857([0.0, 87.0, 0.0, 87.0]),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(clamped_north.is_empty());

    // With wgs84_bbox set, north and south polar point & bbox queries hit cleanly.
    let north_pt = cat
        .query_scenes_3857_async(&CatalogQuery {
            bbox_3857: wgs84_bbox_to_3857([0.0, 87.0, 0.0, 87.0]),
            wgs84_bbox: Some([0.0, 87.0, 0.0, 87.0]),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(north_pt.len(), 1);
    assert_eq!(
        north_pt[0].assets.get("visual").map(String::as_str),
        Some("https://cdn.example/north_polar.tif")
    );

    let south_box = cat
        .query_scenes_3857_async(&CatalogQuery {
            bbox_3857: wgs84_bbox_to_3857([-10.0, -87.5, 10.0, -86.5]),
            wgs84_bbox: Some([-10.0, -87.5, 10.0, -86.5]),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(south_box.len(), 1);
    assert_eq!(
        south_box[0].assets.get("visual").map(String::as_str),
        Some("https://cdn.example/south_polar.tif")
    );

    // Mid-latitude control
    let mid = cat
        .query_scenes_3857_async(&CatalogQuery {
            bbox_3857: wgs84_bbox_to_3857([0.0, 42.0, 0.0, 42.0]),
            wgs84_bbox: Some([0.0, 42.0, 0.0, 42.0]),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(mid.len(), 1);
    assert_eq!(
        mid[0].assets.get("visual").map(String::as_str),
        Some("https://cdn.example/mid_lat.tif")
    );

    // Non-intersecting polar query returns empty.
    let miss = cat
        .query_scenes_3857_async(&CatalogQuery {
            bbox_3857: wgs84_bbox_to_3857([50.0, 86.5, 60.0, 87.5]),
            wgs84_bbox: Some([50.0, 86.5, 60.0, 87.5]),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(miss.is_empty());
}
