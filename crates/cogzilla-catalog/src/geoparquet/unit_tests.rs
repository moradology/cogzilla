use super::test_fixtures::{
    StacFixtureRow, build_custom_stac_geoparquet, build_rich_stac_geoparquet,
};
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
            vec![StacFixtureRow {
                id: "a",
                collection: "s2",
                bbox: [-10.0, -5.0, 10.0, 5.0],
                datetime_ms: Some(ts as i64),
                cloud_cover: Some(1.0),
                platform: Some("s2a"),
                red_href: "https://cdn.example/a_red.tif",
                nir_href: "https://cdn.example/a_nir.tif",
            }],
            vec![StacFixtureRow {
                id: "b",
                collection: "s2",
                bbox: [20.0, 10.0, 30.0, 20.0],
                datetime_ms: Some(ts as i64),
                cloud_cover: Some(2.0),
                platform: Some("s2b"),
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
            StacFixtureRow {
                id: "jan_scene",
                collection: "s2",
                bbox: [0.0, 0.0, 5.0, 5.0],
                datetime_ms: Some(ts_jan as i64),
                cloud_cover: Some(5.0),
                platform: Some("s2a"),
                red_href: "https://cdn.example/jan_red.tif",
                nir_href: "https://cdn.example/jan_nir.tif",
            },
            StacFixtureRow {
                id: "jul_scene",
                collection: "s2",
                bbox: [0.0, 0.0, 5.0, 5.0],
                datetime_ms: Some(ts_jul as i64),
                cloud_cover: Some(5.0),
                platform: Some("s2b"),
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

#[tokio::test]
async fn pacific_queries_match_closed_rectangle_union() {
    let row = |id, bbox, day: i64, cloud_cover| StacFixtureRow {
        id,
        bbox,
        collection: "s2",
        platform: Some("s2a"),
        datetime_ms: Some((day - 1) * 86_400_000),
        cloud_cover: Some(cloud_cover),
        red_href: "https://example.com/red.tif",
        nir_href: "https://example.com/nir.tif",
    };
    let groups = [
        vec![row("west", [-176., -1., -174., 1.], 3, 5.)],
        vec![row("unrelated", [62., -1., 67., 1.], 6, 1.)],
        vec![
            row("both", [-180., -10., 180., 10.], 1, 2.),
            row("middle", [0., 0., 1., 1.], 7, 1.),
        ],
        vec![
            row("east", [175., -1., 177., 1.], 4, 30.),
            row("near", [166., -1., 168., 1.], 2, 4.),
        ],
        vec![row("north", [175., 40., 177., 41.], 5, 1.)],
    ];
    let store = Arc::new(MemoryByteStore::new());
    let uri = "mem://pacific/items.parquet";
    store.insert(uri, build_rich_stac_geoparquet(&groups, false).0);
    let cat = GeoparquetCatalog::open(
        store.clone(),
        uri,
        GeoparquetOptions {
            assets: vec!["red".into()],
            ..Default::default()
        },
    )
    .await
    .unwrap();
    let crossing = [174.66, -34.14, -160.81, 4.75];
    let east = [174.66, -34.14, 180., 4.75];
    let west = [-180., -34.14, -160.81, 4.75];
    let q = CatalogQuery::default();
    // Independent oracle: intersect the original rows with explicit, planar rectangles.
    for (bbox, intervals) in [
        (crossing, vec![(174.66, 180.), (-180., -160.81)]),
        (
            [164.4, -53.1, 189.4, 28.5],
            vec![(164.4, 180.), (-180., -170.6)],
        ),
        (
            [-195., -10., -170., 10.],
            vec![(165., 180.), (-180., -170.)],
        ),
        ([184., -10., 187., 10.], vec![(-176., -173.)]),
        ([-195., -10., 165., 10.], vec![(-180., 180.)]),
        ([0., -10., 720., 10.], vec![(-180., 180.)]),
    ] {
        let expected: Vec<_> = groups
            .iter()
            .flatten()
            .filter(|r| {
                let [w, s, e, n] = r.bbox;
                s <= bbox[3] && n >= bbox[1] && intervals.iter().any(|&(a, b)| w <= b && e >= a)
            })
            .map(|r| r.id)
            .collect();
        let scenes = cat
            .query_scenes_wgs84_with_opts(bbox, None, &q)
            .await
            .unwrap();
        assert_eq!(scene_ids(&scenes), expected, "{bbox:?}");
        let extents = query_geoparquet_extents(store.as_ref(), uri, Some(bbox), None)
            .await
            .unwrap();
        assert_eq!(
            extents.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(),
            expected
        );
        assert_eq!(
            cat.query_wgs84(bbox, None).await.unwrap().len(),
            expected.len()
        );
    }
    assert_eq!(
        cat.surviving_row_group_indices([164.4, -53.1, 189.4, 28.5]),
        [0, 2, 3]
    );
    let mut union = std::collections::BTreeSet::new();
    for half in [east, west] {
        let hits = cat
            .query_scenes_wgs84_with_opts(half, None, &q)
            .await
            .unwrap();
        union.extend(scene_ids(&hits).into_iter().map(str::to_owned));
    }
    let mut actual = cat
        .query_scenes_wgs84_with_opts(crossing, None, &q)
        .await
        .unwrap();
    actual.sort_by(|a, b| a.id.cmp(&b.id));
    assert_eq!(scene_ids(&actual), union.into_iter().collect::<Vec<_>>());

    for (sorted, limit, expected) in [
        (false, 0, vec![]),
        (false, 2, vec!["west", "both"]),
        (true, 2, vec!["east", "west"]),
    ] {
        let opts = CatalogQuery {
            wgs84_bbox: Some(crossing),
            sort_by_datetime: Some(sorted),
            scan_limit: Some(limit),
            allow_coverage_pruning: true,
            ..Default::default()
        };
        assert_eq!(
            scene_ids(&cat.query_scenes_3857_async(&opts).await.unwrap()),
            expected
        );
    }
    let filtered = CatalogQuery {
        datetime: Some("1970-01-02/1970-01-04".into()),
        filter: Some(r#"{"op":"<","args":[{"property":"eo:cloud_cover"},10]}"#.into()),
        filter_lang: Some("cql2-json".into()),
        ..Default::default()
    };
    assert_eq!(
        scene_ids(
            &cat.query_scenes_wgs84_with_opts(crossing, None, &filtered)
                .await
                .unwrap()
        ),
        ["west"]
    );
    for invalid in [
        [0., 1., 2., -1.],
        [f64::NAN, 0., 1., 2.],
        [0., 0., f64::INFINITY, 1.],
        [0., 91., 2., 95.],
    ] {
        assert!(cat.query_wgs84(invalid, None).await.unwrap().is_empty());
    }
}

fn scene_ids(scenes: &[CatalogScene]) -> Vec<&str> {
    scenes.iter().map(|s| s.id.as_deref().unwrap()).collect()
}
