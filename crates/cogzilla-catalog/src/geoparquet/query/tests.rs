use super::super::GeoparquetOptions;
use super::super::test_fixtures::{
    StacFixtureRow, build_custom_stac_geoparquet, build_rich_stac_geoparquet,
    build_rich_stac_geoparquet_with_datetime_null_counts,
};
use super::*;
use crate::datetime::parse_rfc3339_to_utc_ns;
use cogzilla_io::MemoryByteStore;

fn dummy_scene(id: &str) -> CatalogScene {
    CatalogScene {
        id: Some(id.to_string()),
        collection: None,
        bbox_wgs84: None,
        assets: std::collections::BTreeMap::new(),
    }
}

fn cache_key_with_id(id: i64) -> QueryCacheKey {
    QueryCacheKey {
        min_x_bits: (id as f64).to_bits(),
        min_y_bits: 0.0f64.to_bits(),
        max_x_bits: ((id + 1) as f64).to_bits(),
        max_y_bits: 1.0f64.to_bits(),
        coverage_grid: None,
        assets: Vec::new(),
        datetime: None,
        collections: Vec::new(),
        filter_canonical: None,
        scan_limit: 200,
        sort_by_datetime: false,
    }
}

fn empty_partition_source() -> PartitionSource {
    PartitionSource {
        uri: "mem://p.parquet".to_string(),
        bbox_wgs84: parqour::geoparquet::SpatialBoundEvidence::Unknown,
        datetime_ns: None,
        collections: None,
        properties_bounds: HashMap::new(),
        num_rows: None,
    }
}

#[test]
fn sorted_scene_candidate_orders_newest_first_then_seq_and_none_last() {
    let candidates = vec![
        SortedSceneCandidate {
            ts_ns: None,
            seq: 0,
            scene: dummy_scene("none_0"),
            polys: None,
        },
        SortedSceneCandidate {
            ts_ns: Some(100),
            seq: 1,
            scene: dummy_scene("ts100_seq1"),
            polys: None,
        },
        SortedSceneCandidate {
            ts_ns: Some(200),
            seq: 2,
            scene: dummy_scene("ts200_seq2"),
            polys: None,
        },
        SortedSceneCandidate {
            ts_ns: Some(200),
            seq: 0,
            scene: dummy_scene("ts200_seq0"),
            polys: None,
        },
        SortedSceneCandidate {
            ts_ns: None,
            seq: 3,
            scene: dummy_scene("none_3"),
            polys: None,
        },
    ];

    // Simulate bounded top-K heap with cap = 3 (mirrors query.rs sorted path)
    let cap = 3;
    let mut heap: BinaryHeap<SortedSceneCandidate> = BinaryHeap::with_capacity(cap);
    for cand in candidates {
        if heap.len() < cap {
            heap.push(cand);
        } else if let Some(mut worst) = heap.peek_mut()
            && cand < *worst
        {
            *worst = cand;
        }
    }
    let ids: Vec<String> = heap
        .into_sorted_vec()
        .into_iter()
        .filter_map(|c| c.scene.id)
        .collect();
    assert_eq!(ids, vec!["ts200_seq0", "ts200_seq2", "ts100_seq1"]);
}

#[test]
fn bounded_query_cache_handles_hit_miss_update_and_fifo_eviction() {
    let mut cache = BoundedQueryCache::new();
    let k0 = cache_key_with_id(0);
    assert!(cache.get(&k0).is_none());

    cache.insert(k0.clone(), vec![dummy_scene("v1")]);
    assert_eq!(cache.get(&k0).unwrap()[0].id.as_deref(), Some("v1"));

    // Overwriting an existing key updates in-place without duplicating queue entries
    cache.insert(k0.clone(), vec![dummy_scene("v2")]);
    assert_eq!(cache.get(&k0).unwrap()[0].id.as_deref(), Some("v2"));
    assert_eq!(cache.order.len(), 1);
    assert_eq!(cache.map.len(), 1);

    // Fill up to QUERY_CACHE_CAP and insert one more -> k0 (oldest) is evicted
    for i in 1..=(QUERY_CACHE_CAP as i64) {
        cache.insert(cache_key_with_id(i), vec![dummy_scene(&format!("s{i}"))]);
    }
    assert_eq!(cache.map.len(), QUERY_CACHE_CAP);
    assert_eq!(cache.order.len(), QUERY_CACHE_CAP);
    assert!(cache.get(&k0).is_none(), "oldest key should be evicted");
    assert!(
        cache.get(&cache_key_with_id(1)).is_some(),
        "second-oldest key should remain"
    );
    assert!(
        cache
            .get(&cache_key_with_id(QUERY_CACHE_CAP as i64))
            .is_some(),
        "newest key should be present"
    );
}

#[test]
fn partition_matches_prunes_by_bbox_datetime_collections_and_cql2() {
    let mut part = empty_partition_source();
    // No metadata -> cannot prune
    assert!(partition_matches(
        &part,
        [0.0, 0.0, 10.0, 10.0],
        None,
        &[],
        None
    ));

    // Bbox pruning (all 4 disjoint directions + touching edge)
    part.bbox_wgs84 =
        parqour::geoparquet::SpatialBoundEvidence::KnownOuterBound([10.0, 20.0, 30.0, 40.0]);
    assert!(!partition_matches(
        &part,
        [31.0, 20.0, 40.0, 40.0],
        None,
        &[],
        None
    )); // east
    assert!(!partition_matches(
        &part,
        [0.0, 20.0, 9.0, 40.0],
        None,
        &[],
        None
    )); // west
    assert!(!partition_matches(
        &part,
        [10.0, 41.0, 30.0, 50.0],
        None,
        &[],
        None
    )); // north
    assert!(!partition_matches(
        &part,
        [10.0, 0.0, 30.0, 19.0],
        None,
        &[],
        None
    )); // south
    assert!(partition_matches(
        &part,
        [30.0, 40.0, 35.0, 45.0],
        None,
        &[],
        None
    )); // touching corner

    // Datetime pruning
    let (t1, _) = parse_rfc3339_to_utc_ns("2025-05-01T00:00:00Z").unwrap();
    let (t2, _) = parse_rfc3339_to_utc_ns("2025-05-31T23:59:59Z").unwrap();
    part.datetime_ns = Some((t1, t2));
    let june = DatetimeRange::parse("2025-06-01T00:00:00Z/2025-06-30T23:59:59Z").unwrap();
    let may = DatetimeRange::parse("2025-05-15T00:00:00Z/2025-05-16T00:00:00Z").unwrap();
    assert!(!partition_matches(
        &part,
        [10.0, 20.0, 30.0, 40.0],
        Some(june),
        &[],
        None
    ));
    assert!(partition_matches(
        &part,
        [10.0, 20.0, 30.0, 40.0],
        Some(may),
        &[],
        None
    ));

    // Collection pruning
    part.collections = Some(vec!["s2-l2a".into(), "landsat".into()]);
    assert!(!partition_matches(
        &part,
        [10.0, 20.0, 30.0, 40.0],
        None,
        &["naip".into()],
        None
    ));
    assert!(partition_matches(
        &part,
        [10.0, 20.0, 30.0, 40.0],
        None,
        &["naip".into(), "landsat".into()],
        None
    ));

    // CQL2 pruning via properties_bounds (both bare and "properties."-prefixed)
    part.num_rows = Some(10);
    part.properties_bounds.insert(
        "eo:cloud_cover".into(),
        ColumnStatSummary {
            bound: Some(PropertyBound::Float(40.0, 80.0)),
            null_count: Some(0),
            num_rows: Some(10),
        },
    );
    let f_cloud_miss = Cql2Filter::parse("eo:cloud_cover < 20", None).unwrap();
    let f_cloud_prefixed_miss = Cql2Filter::parse("properties.eo:cloud_cover < 20", None).unwrap();
    let f_cloud_hit = Cql2Filter::parse("eo:cloud_cover <= 50", None).unwrap();
    assert!(!partition_matches(
        &part,
        [10.0, 20.0, 30.0, 40.0],
        None,
        &[],
        Some(&f_cloud_miss)
    ));
    assert!(!partition_matches(
        &part,
        [10.0, 20.0, 30.0, 40.0],
        None,
        &[],
        Some(&f_cloud_prefixed_miss)
    ));
    assert!(partition_matches(
        &part,
        [10.0, 20.0, 30.0, 40.0],
        None,
        &[],
        Some(&f_cloud_hit)
    ));

    // CQL2 pruning via synthetic datetime stat from part.datetime_ns
    let f_dt_miss =
        Cql2Filter::parse("datetime > TIMESTAMP('2025-07-01T00:00:00Z')", None).unwrap();
    assert!(!partition_matches(
        &part,
        [10.0, 20.0, 30.0, 40.0],
        None,
        &[],
        Some(&f_dt_miss)
    ));

    // CQL2 pruning via synthetic collection stat from part.collections
    let f_col_miss = Cql2Filter::parse("collection = 'naip'", None).unwrap();
    let f_col_hit = Cql2Filter::parse("collection = 's2-l2a'", None).unwrap();
    assert!(!partition_matches(
        &part,
        [10.0, 20.0, 30.0, 40.0],
        None,
        &[],
        Some(&f_col_miss)
    ));
    assert!(partition_matches(
        &part,
        [10.0, 20.0, 30.0, 40.0],
        None,
        &[],
        Some(&f_col_hit)
    ));

    // Unknown property -> cannot prune (PossibleMatch)
    let f_unknown = Cql2Filter::parse("sun_elevation > 45", None).unwrap();
    assert!(partition_matches(
        &part,
        [10.0, 20.0, 30.0, 40.0],
        None,
        &[],
        Some(&f_unknown)
    ));
}

#[tokio::test]
async fn surviving_rgs_respects_fallback_datetime_null_guard_and_collection_and_cql2_stats() {
    let ts_may = parse_rfc3339_to_utc_ns("2025-05-10T12:00:00Z").unwrap().0 / 1_000_000;
    let ts_aug = parse_rfc3339_to_utc_ns("2025-08-10T12:00:00Z").unwrap().0 / 1_000_000;

    let rows = [
        vec![StacFixtureRow {
            id: "r0",
            collection: "alpha",
            bbox: [-10.0, -10.0, 0.0, 0.0],
            datetime_ms: Some(ts_may as i64),
            cloud_cover: Some(10.0),
            platform: Some("p1"),
            red_href: "https://cdn.example/r0_red.tif",
            nir_href: "https://cdn.example/r0_nir.tif",
        }],
        vec![StacFixtureRow {
            id: "r1",
            collection: "zeta",
            bbox: [10.0, 10.0, 20.0, 20.0],
            datetime_ms: Some(ts_aug as i64),
            cloud_cover: Some(75.0),
            platform: Some("p2"),
            red_href: "https://cdn.example/r1_red.tif",
            nir_href: "https://cdn.example/r1_nir.tif",
        }],
    ];
    let (pfile, _) = build_rich_stac_geoparquet(&rows, false);
    let store = Arc::new(MemoryByteStore::new());
    store.insert("mem://rg/items.parquet", pfile);
    let cat = GeoparquetCatalog::open(
        Arc::clone(&store),
        "mem://rg/items.parquet",
        GeoparquetOptions::default(),
    )
    .await
    .unwrap();
    let epoch = cat.current_epoch();
    let opened = epoch.opened_partitions[0].get().unwrap().clone();
    let opened = opened.as_ref();

    // Collection stat pruning
    assert_eq!(
        surviving_rgs_in_partition(
            opened,
            [-20.0, -20.0, 30.0, 30.0],
            None,
            &["alpha".into()],
            None
        ),
        vec![0]
    );
    assert_eq!(
        surviving_rgs_in_partition(
            opened,
            [-20.0, -20.0, 30.0, 30.0],
            None,
            &["middle".into()],
            None
        ),
        Vec::<usize>::new()
    );

    // Datetime pruning when datetime has no nulls
    let aug_range = DatetimeRange::parse("2025-08-01T00:00:00Z/2025-08-31T23:59:59Z").unwrap();
    assert_eq!(
        surviving_rgs_in_partition(
            opened,
            [-20.0, -20.0, 30.0, 30.0],
            Some(aug_range),
            &[],
            None
        ),
        vec![1]
    );

    // CQL2 row-group pruning
    let low_cloud = Cql2Filter::parse("eo:cloud_cover <= 20", None).unwrap();
    assert_eq!(
        surviving_rgs_in_partition(
            opened,
            [-20.0, -20.0, 30.0, 30.0],
            None,
            &[],
            Some(&low_cloud)
        ),
        vec![0]
    );

    // Fallback datetime guard: if start_datetime_leaf is present AND datetime column has nulls
    // (null_count != Some(0)), RG must NOT be pruned by datetime stats.
    let (pfile_nulls, _) =
        build_rich_stac_geoparquet_with_datetime_null_counts(&rows, false, &[Some(1)]);
    store.insert("mem://rg/items_nulls.parquet", pfile_nulls);
    let cat_nulls = GeoparquetCatalog::open(
        Arc::clone(&store),
        "mem://rg/items_nulls.parquet",
        GeoparquetOptions::default(),
    )
    .await
    .unwrap();
    let epoch_nulls = cat_nulls.current_epoch();
    let opened_nulls = epoch_nulls.opened_partitions[0].get().unwrap().clone();
    let dl = opened.datetime_leaf.unwrap();
    assert_eq!(opened_nulls.datetime_leaf, Some(dl));
    assert_ne!(
        opened_nulls.meta().row_groups()[0].columns()[dl]
            .meta_data()
            .and_then(|cm| cm.statistics())
            .and_then(|st| st.null_count()),
        Some(0)
    );
    let opened_with_fallback = OpenedPartition {
        tail: opened_nulls.tail.clone(),
        file: opened_nulls.file.clone(),
        bbox_cols: opened.bbox_cols,
        rg_bounds: opened.rg_bounds.clone(),
        geometry_leaf: opened.geometry_leaf,
        datetime_leaf: opened.datetime_leaf,
        start_datetime_leaf: Some(dl),
        end_datetime_leaf: None,
        collection_leaf: opened.collection_leaf,
        id_leaf: opened.id_leaf,
        asset_schema: opened.asset_schema.clone(),
        bounds_wgs84: opened.bounds_wgs84,
        spherical_edges: opened.spherical_edges,
        filter_columns: opened.filter_columns.clone(),
    };
    assert_eq!(
        surviving_rgs_in_partition(
            &opened_with_fallback,
            [-20.0, -20.0, 30.0, 30.0],
            Some(aug_range),
            &[],
            None,
        ),
        vec![0, 1],
        "RG0 has datetime nulls with fallback start_datetime column so it must not be pruned"
    );
}

#[tokio::test]
async fn query_rejects_degenerate_bboxes_without_io_and_handles_missing_asset_error() {
    let ts = parse_rfc3339_to_utc_ns("2025-02-01T00:00:00Z").unwrap().0 / 1_000_000;
    let (pfile, _) = build_rich_stac_geoparquet(
        &[vec![StacFixtureRow {
            id: "s0",
            collection: "c",
            bbox: [-5.0, -5.0, 5.0, 5.0],
            datetime_ms: Some(ts as i64),
            cloud_cover: Some(1.0),
            platform: Some("p"),
            red_href: "https://cdn.example/scene_red.tif",
            nir_href: "https://cdn.example/scene_nir.tif",
        }]],
        false,
    );
    let store = Arc::new(MemoryByteStore::new());
    store.insert("mem://deg/items.parquet", pfile);

    let cat = GeoparquetCatalog::open(
        Arc::clone(&store),
        "mem://deg/items.parquet",
        GeoparquetOptions::default(),
    )
    .await
    .unwrap();
    let reqs_after_open = store.requests();

    for bad_bbox in [
        [-5.0, -95.0, 5.0, -91.0],  // entirely south of the pole
        [-5.0, 5.0, 5.0, -5.0],     // south > north
        [f64::NAN, -1.0, 1.0, 1.0], // NaN
        [f64::NEG_INFINITY, -1.0, 1.0, 1.0],
        [-1.0, -1.0, f64::INFINITY, 1.0],
    ] {
        let hits = cat.query_wgs84(bad_bbox, None).await.unwrap();
        assert!(hits.is_empty(), "expected empty result for {bad_bbox:?}");
    }
    assert_eq!(
        store.requests(),
        reqs_after_open,
        "degenerate bboxes must short-circuit before any store I/O"
    );

    // A crossing query touches this scene at both closed endpoints.
    let hits = cat.query_wgs84([5.0, -5.0, -5.0, 5.0], None).await.unwrap();
    assert_eq!(hits.len(), 1);

    // Requesting an asset not present in the StructHrefs schema yields BadRequest
    let err = cat
        .query_scenes_wgs84_with_opts(
            [-1.0, -1.0, 1.0, 1.0],
            None,
            &CatalogQuery {
                assets: vec!["nonexistent_band".into()],
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
    assert!(
        matches!(err, CatalogError::BadRequest(ref msg) if msg.contains("nonexistent_band")),
        "unexpected error: {err:?}"
    );
}

#[tokio::test]
async fn scan_limit_and_sort_by_datetime_and_cache_invalidation_work_across_paths() {
    let ts1 = parse_rfc3339_to_utc_ns("2025-01-01T00:00:00Z").unwrap().0 / 1_000_000;
    let ts2 = parse_rfc3339_to_utc_ns("2025-03-01T00:00:00Z").unwrap().0 / 1_000_000;
    let ts3 = parse_rfc3339_to_utc_ns("2025-06-01T00:00:00Z").unwrap().0 / 1_000_000;
    let ts4 = parse_rfc3339_to_utc_ns("2025-09-01T00:00:00Z").unwrap().0 / 1_000_000;

    let (pfile, _) = build_rich_stac_geoparquet(
        &[vec![
            StacFixtureRow {
                id: "s_jan",
                collection: "c",
                bbox: [0.0, 0.0, 2.0, 2.0],
                datetime_ms: Some(ts1 as i64),
                cloud_cover: Some(1.0),
                platform: Some("p"),
                red_href: "https://cdn.example/1.tif",
                nir_href: "https://cdn.example/1n.tif",
            },
            StacFixtureRow {
                id: "s_sep",
                collection: "c",
                bbox: [2.0, 0.0, 4.0, 2.0],
                datetime_ms: Some(ts4 as i64),
                cloud_cover: Some(1.0),
                platform: Some("p"),
                red_href: "https://cdn.example/4.tif",
                nir_href: "https://cdn.example/4n.tif",
            },
            StacFixtureRow {
                id: "s_mar",
                collection: "c",
                bbox: [4.0, 0.0, 6.0, 2.0],
                datetime_ms: Some(ts2 as i64),
                cloud_cover: Some(1.0),
                platform: Some("p"),
                red_href: "https://cdn.example/2.tif",
                nir_href: "https://cdn.example/2n.tif",
            },
            StacFixtureRow {
                id: "s_jun",
                collection: "c",
                bbox: [6.0, 0.0, 8.0, 2.0],
                datetime_ms: Some(ts3 as i64),
                cloud_cover: Some(1.0),
                platform: Some("p"),
                red_href: "https://cdn.example/3.tif",
                nir_href: "https://cdn.example/3n.tif",
            },
        ]],
        false,
    );
    let store = Arc::new(MemoryByteStore::new());
    store.insert("mem://lim/items.parquet", pfile);

    let cat = GeoparquetCatalog::open(
        Arc::clone(&store),
        "mem://lim/items.parquet",
        GeoparquetOptions {
            assets: vec!["red".into()],
            ..Default::default()
        },
    )
    .await
    .unwrap();

    // 1. Unsorted non-coverage path respects scan_limit
    let unsorted = cat
        .query_scenes_wgs84_with_opts(
            [0.0, 0.0, 8.0, 2.0],
            None,
            &CatalogQuery {
                scan_limit: Some(2),
                sort_by_datetime: Some(false),
                allow_coverage_pruning: false,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let unsorted_ids: Vec<_> = unsorted.iter().filter_map(|s| s.id.as_deref()).collect();
    assert_eq!(unsorted_ids, vec!["s_jan", "s_sep"]);

    // 2. Early-exit coverage path respects scan_limit even before full coverage
    let early = cat
        .query_scenes_wgs84_with_opts(
            [0.0, 0.0, 8.0, 2.0],
            SampleGrid::for_image(32, 32, false),
            &CatalogQuery {
                scan_limit: Some(2),
                sort_by_datetime: Some(false),
                allow_coverage_pruning: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(early.len(), 2);

    // 3. Sorted path with scan_limit=2 picks the 2 newest scenes (Sep, Jun)
    let sorted = cat
        .query_scenes_wgs84_with_opts(
            [0.0, 0.0, 8.0, 2.0],
            None,
            &CatalogQuery {
                scan_limit: Some(2),
                sort_by_datetime: Some(true),
                allow_coverage_pruning: false,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let sorted_ids: Vec<_> = sorted.iter().filter_map(|s| s.id.as_deref()).collect();
    assert_eq!(sorted_ids, vec!["s_sep", "s_jun"]);

    // 4. Query cache hit avoids additional store requests; invalidate() forces a fresh scan
    let reqs_before_hit = store.requests();
    let cached = cat
        .query_scenes_wgs84_with_opts(
            [0.0, 0.0, 8.0, 2.0],
            None,
            &CatalogQuery {
                scan_limit: Some(2),
                sort_by_datetime: Some(true),
                allow_coverage_pruning: false,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(cached.len(), 2);
    assert_eq!(
        store.requests(),
        reqs_before_hit,
        "cache hit should do 0 I/O"
    );

    cat.invalidate();
    let after_inv = cat
        .query_scenes_wgs84_with_opts(
            [0.0, 0.0, 8.0, 2.0],
            None,
            &CatalogQuery {
                scan_limit: Some(2),
                sort_by_datetime: Some(true),
                allow_coverage_pruning: false,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(after_inv.len(), 2);
    assert!(
        store.requests() > reqs_before_hit,
        "invalidate() must bump epoch and bypass stale cache entry"
    );
}

#[tokio::test]
async fn open_partitions_bounded_preserves_order_above_concurrency_limit() {
    let count = MAX_CONCURRENT_FOOTER_OPENS + 4;
    let store = Arc::new(MemoryByteStore::new());
    let mut part_entries = Vec::with_capacity(count);
    for i in 0..count {
        let x0 = (i as f64) * 2.0;
        let href = format!("https://cdn.example/p{i}.tif");
        let (pfile, _) = build_custom_stac_geoparquet(&[([x0, 0.0, x0 + 1.5, 1.5], &href)]);
        let name = format!("p{i}.parquet");
        store.insert(format!("mem://many/{name}"), pfile);
        part_entries.push(serde_json::json!({
            "href": name,
            "bbox": [x0, 0.0, x0 + 1.5, 1.5],
            "num_rows": 1
        }));
    }
    let manifest = serde_json::json!({ "partitions": part_entries });
    store.insert(
        "mem://many/manifest.json",
        serde_json::to_vec(&manifest).unwrap(),
    );

    let cat = GeoparquetCatalog::open(
        Arc::clone(&store),
        "mem://many/manifest.json",
        GeoparquetOptions {
            assets: vec!["visual".into()],
            ..Default::default()
        },
    )
    .await
    .unwrap();

    let scenes = cat
        .query_scenes_wgs84_with_opts(
            [0.0, 0.0, (count as f64) * 2.0, 2.0],
            None,
            &CatalogQuery {
                allow_coverage_pruning: false,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(scenes.len(), count);
    for (i, scene) in scenes.iter().enumerate() {
        let expected = format!("https://cdn.example/p{i}.tif");
        assert_eq!(
            scene.assets.get("visual").map(String::as_str),
            Some(expected.as_str()),
            "partition {i} out of order"
        );
    }
}

#[test]
fn geographic_pruning_corrects_only_world_edge_roundoff() {
    let outside = 180.0_f64.next_up();
    for sign in [-1.0, 1.0] {
        assert_eq!(world_edge_longitude(sign * outside), sign * 180.0);
        for lon in [180.0_f64.next_down(), outside.next_up(), 181.0, 360.0] {
            assert_eq!(world_edge_longitude(sign * lon), sign * lon);
        }
    }
}

#[tokio::test]
async fn iceberg_date_datetime_bounds_cover_the_whole_upper_day() {
    // Independent oracle: days `[a, b]` cover `[a * 86400s, (b + 1) * 86400s - 1ns]`.
    const DAY_NS: i128 = 86_400 * 1_000_000_000;
    let store = MemoryByteStore::new();
    for (a, b) in [
        (19_875i64, 19_875i64),
        (19_870, 19_875),
        (0, 0),
        (-3, -3),
        (-10, -2),
        (-1, 1),
    ] {
        let meta = serde_json::json!({
            "format-version": 2,
            "location": "mem://wh/stac",
            "current-schema-id": 1,
            "schemas": [{
                "schema-id": 1,
                "fields": [{"id": 1, "name": "datetime", "type": "date"}]
            }],
            "refs": {"main": {"snapshot-id": 1}},
            "snapshots": [{
                "snapshot-id": 1,
                "data-files": [{
                    "file_path": "data/p0.parquet",
                    "record_count": 3,
                    "null_value_counts": {"1": 0},
                    "lower_bounds": {"1": a},
                    "upper_bounds": {"1": b}
                }]
            }]
        });
        let parts = super::super::partitions::parse_iceberg_metadata(
            &store,
            "mem://wh/stac/metadata/v1.metadata.json",
            false,
            &meta,
        )
        .await
        .unwrap();
        assert_eq!(parts.len(), 1);
        let part = &parts[0];

        let lo = i128::from(a) * DAY_NS;
        let hi = (i128::from(b) + 1) * DAY_NS - 1;
        assert_eq!(part.datetime_ns, Some((lo, hi)), "days [{a}, {b}]");
        assert!(matches!(
            part.properties_bounds.get("datetime").and_then(|s| s.bound.as_ref()),
            Some(PropertyBound::TimestampNs(x, y)) if (*x, *y) == (lo, hi)
        ));

        let end_day = i128::from(b) * DAY_NS;
        for (instant, label) in [
            (lo - 1, "1ns before start_day"),
            (lo, "start_day T00:00:00Z"),
            (end_day, "end_day T00:00:00Z"),
            (end_day + DAY_NS / 2, "end_day T12:00:00Z"),
            (end_day + DAY_NS - 1, "end_day T23:59:59.999999999Z"),
            (end_day + DAY_NS, "(end_day + 1) T00:00:00Z"),
        ] {
            let q_dt = DatetimeRange {
                start_ns: Some(instant),
                end_ns: Some(instant),
            };
            assert_eq!(
                partition_matches(part, [-180.0, -90.0, 180.0, 90.0], Some(q_dt), &[], None),
                (lo..=hi).contains(&instant),
                "days [{a}, {b}] queried at {label}"
            );
        }
    }
}

fn four_scene_catalog_rows() -> Vec<StacFixtureRow<'static>> {
    [
        ("s0", [0.0, 0.0, 2.0, 2.0], "https://cdn.example/0.tif"),
        ("s1", [2.5, 0.0, 4.5, 2.0], "https://cdn.example/1.tif"),
        ("s2", [5.0, 0.0, 7.0, 2.0], "https://cdn.example/2.tif"),
        ("s3", [7.5, 0.0, 9.5, 2.0], "https://cdn.example/3.tif"),
    ]
    .into_iter()
    .map(|(id, bbox, red_href)| StacFixtureRow {
        id,
        collection: "sentinel-2-l2a",
        bbox,
        datetime_ms: Some(1_735_689_600_000),
        cloud_cover: Some(1.0),
        platform: Some("p"),
        red_href,
        nir_href: "https://cdn.example/nir.tif",
    })
    .collect()
}

async fn open_four_scene_catalog(
    rg_rows: &[Vec<StacFixtureRow<'_>>],
) -> (
    Arc<MemoryByteStore>,
    Arc<GeoparquetCatalog<MemoryByteStore>>,
) {
    let (pfile, _) = build_rich_stac_geoparquet(rg_rows, false);
    let store = Arc::new(MemoryByteStore::new());
    store.insert("mem://four/items.parquet", pfile);
    let cat = GeoparquetCatalog::open(
        Arc::clone(&store),
        "mem://four/items.parquet",
        GeoparquetOptions {
            assets: vec!["red".into()],
            ..Default::default()
        },
    )
    .await
    .unwrap();
    (store, cat)
}

#[tokio::test]
async fn unfiltered_query_reports_the_same_collection_as_a_collection_filter() {
    let mut rows = four_scene_catalog_rows();
    let second_rg = rows.split_off(2);
    let (_, cat) = open_four_scene_catalog(&[rows, second_rg]).await;

    let mut results = Vec::new();
    for collections in [Vec::new(), vec!["sentinel-2-l2a".to_string()]] {
        let scenes = cat
            .query_scenes_wgs84_with_opts(
                [0.0, 0.0, 10.0, 2.0],
                None,
                &CatalogQuery {
                    collections,
                    allow_coverage_pruning: false,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(scenes.len(), 4);
        for scene in &scenes {
            assert_eq!(scene.collection.as_deref(), Some("sentinel-2-l2a"));
        }
        results.push(scenes);
    }
    assert_eq!(results[0], results[1]);
}

#[tokio::test]
async fn scan_limit_zero_matches_in_memory_catalog_and_stays_out_of_the_cache() {
    use crate::catalog::{InMemoryCatalog, SceneCatalog, SceneEntry, wgs84_bbox_to_3857};

    let rows = four_scene_catalog_rows();
    // Descending priority keeps the in-memory order equal to the file's row order.
    let mem = InMemoryCatalog::new(
        rows.iter()
            .enumerate()
            .map(|(i, r)| SceneEntry {
                uri: r.red_href.to_string(),
                bbox_3857: wgs84_bbox_to_3857(r.bbox),
                priority: -(i as i64),
            })
            .collect(),
    );
    let (store, cat) = open_four_scene_catalog(&[rows]).await;
    let cache_len = || {
        let epoch = cat.current_epoch();
        let cache = epoch.query_cache.lock().unwrap();
        cache.map.len()
    };

    let wgs84_bbox = [0.0, 0.0, 10.0, 2.0];
    // `Some(0)` runs before and after `Some(1)` so neither order can alias in the cache.
    for (scan_limit, want) in [
        (Some(0), 0),
        (Some(1), 1),
        (Some(0), 0),
        (Some(1), 1),
        (Some(2), 2),
        (None, 4),
    ] {
        let q = CatalogQuery {
            bbox_3857: wgs84_bbox_to_3857(wgs84_bbox),
            wgs84_bbox: Some(wgs84_bbox),
            scan_limit,
            allow_coverage_pruning: false,
            ..Default::default()
        };
        let hrefs = |scenes: Vec<CatalogScene>| -> Vec<String> {
            scenes
                .iter()
                .filter_map(|s| s.primary_href().map(str::to_string))
                .collect()
        };
        let (cache_before, reqs_before) = (cache_len(), store.requests());
        let got = hrefs(cat.query_scenes_3857_async(&q).await.unwrap());
        let oracle = hrefs(mem.query_scenes_3857_async(&q).await.unwrap());
        assert_eq!(got, oracle, "scan_limit {scan_limit:?}");
        assert_eq!(got.len(), want, "scan_limit {scan_limit:?}");
        if scan_limit == Some(0) {
            assert_eq!(
                cache_len(),
                cache_before,
                "Some(0) must not touch the cache"
            );
            assert_eq!(store.requests(), reqs_before, "Some(0) must do no I/O");
        }
    }
    // One entry each for `Some(1)`, `Some(2)` and the default limit; none for `Some(0)`.
    assert_eq!(cache_len(), 3);
}

#[tokio::test]
async fn row_group_scan_preserves_parquet_column_errors() {
    let (_, cat) = open_four_scene_catalog(&[four_scene_catalog_rows()]).await;
    // Simulate a catalog whose ID column is numeric instead of a string.
    {
        let mut state = cat.state.write().unwrap();
        let epoch = Arc::get_mut(&mut state.current_epoch).unwrap();
        let part = Arc::get_mut(epoch.opened_partitions[0].get_mut().unwrap()).unwrap();
        part.id_leaf = Some(part.datetime_leaf.unwrap());
    }
    let err = cat
        .query_scenes_wgs84_with_opts([0., 0., 10., 2.], None, &CatalogQuery::default())
        .await
        .unwrap_err();
    assert_eq!(err.kind(), crate::ErrorKind::InvalidInput);
    assert!(
        matches!(
            err,
            CatalogError::Parquet(parqour::ParquetError::InvalidInput(_))
        ),
        "{err:?}"
    );
}

#[tokio::test]
async fn iceberg_only_identity_is_an_exact_partition_value() {
    let store = MemoryByteStore::new();
    let filter = Cql2Filter::parse("cloud_cover = 27", None).unwrap();
    let mut survivors = Vec::new();
    for (transform, value) in [
        ("identity", 20),
        ("identity", 27),
        ("truncate[10]", 20),
        ("bucket[16]", 20),
        ("bucket[16]", 3),
        ("void", 20),
    ] {
        let meta = serde_json::json!({
            "format-version": 2, "location":"mem://wh/stac",
            "schema":{"fields":[{"id":1,"name":"cloud_cover","type":"int"}]},
            "partition-spec":[{"name":"cloud_cover","source-id":1,"transform":transform}],
            "current-snapshot-id":1,
            "snapshots":[{"snapshot-id":1,"data-files":[{
                "file_path":"items.parquet","record_count":1,"partition":{"cloud_cover":value}
            }]}]
        });
        let parts = super::super::partitions::parse_iceberg_metadata(
            &store,
            "mem://wh/stac/metadata.json",
            false,
            &meta,
        )
        .await
        .unwrap();
        if partition_matches(&parts[0], [0., 0., 1., 1.], None, &[], Some(&filter)) {
            survivors.push((transform, value));
        }
    }
    // Only the identity partition with value 20 rules out the source value 27.
    assert_eq!(
        survivors,
        [
            ("identity", 27),
            ("truncate[10]", 20),
            ("bucket[16]", 20),
            ("bucket[16]", 3),
            ("void", 20)
        ]
    );
}

#[tokio::test]
async fn partition_level_collection_applies_when_parquet_has_no_collection_column() {
    let store = Arc::new(MemoryByteStore::new());
    let (pfile, _) =
        build_custom_stac_geoparquet(&[([0.0, 0.0, 1.5, 1.5], "https://cdn.example/p.tif")]);
    store.insert("mem://nocol/p.parquet", pfile);
    let manifest = serde_json::json!({ "partitions": [{
        "href": "p.parquet",
        "bbox": [0.0, 0.0, 1.5, 1.5],
        "collections": ["s2"],
        "num_rows": 1
    }]});
    store.insert(
        "mem://nocol/manifest.json",
        serde_json::to_vec(&manifest).unwrap(),
    );
    let cat = GeoparquetCatalog::open(
        Arc::clone(&store),
        "mem://nocol/manifest.json",
        GeoparquetOptions {
            assets: vec!["visual".into()],
            ..Default::default()
        },
    )
    .await
    .unwrap();
    for (want, expected) in [("s2", 1usize), ("other", 0)] {
        let scenes = cat
            .query_scenes_wgs84_with_opts(
                [0.0, 0.0, 2.0, 2.0],
                None,
                &CatalogQuery {
                    collections: vec![want.to_string()],
                    allow_coverage_pruning: false,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(scenes.len(), expected, "collection {want}");
        for s in &scenes {
            assert_eq!(s.collection.as_deref(), Some("s2"));
        }
    }
}
