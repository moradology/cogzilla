use super::*;
use cogzilla_catalog::parquet_fixture::{FixtureSchema, ParquetFixtureBuilder};
use mini_parquet::{PhysicalType, Repetition};

#[cfg(feature = "parquet")]
fn build_minimal_stac_geoparquet(bbox: [f64; 4]) -> Vec<u8> {
    let mut fb = ParquetFixtureBuilder::new();
    fb.set_schema(vec![
        FixtureSchema::group("schema", Repetition::Required, 2),
        FixtureSchema::group("bbox", Repetition::Required, 4),
        FixtureSchema::leaf("xmin", PhysicalType::Double, Repetition::Required),
        FixtureSchema::leaf("ymin", PhysicalType::Double, Repetition::Required),
        FixtureSchema::leaf("xmax", PhysicalType::Double, Repetition::Required),
        FixtureSchema::leaf("ymax", PhysicalType::Double, Repetition::Required),
        FixtureSchema::group("assets", Repetition::Optional, 1),
        FixtureSchema::group("key_value", Repetition::Repeated, 2),
        FixtureSchema::leaf("key", PhysicalType::ByteArray, Repetition::Required),
        FixtureSchema::group("value", Repetition::Optional, 1),
        FixtureSchema::leaf("href", PhysicalType::ByteArray, Repetition::Required),
    ]);
    fb.add_kv(
        "geo",
        json!({
            "version": "1.1.0",
            "primary_column": "geometry",
            "columns": {
                "geometry": {
                    "encoding": "WKB",
                    "geometry_types": ["Polygon"],
                    "crs": { "id": { "authority": "OGC", "code": "CRS84" }, "name": "WGS 84 (CRS84)" },
                    "bbox": bbox
                }
            }
        })
        .to_string(),
    );
    fb.finish().0
}

#[cfg(feature = "parquet")]
#[tokio::test]
async fn bounded_geoparquet_cache_evicts_lru_without_clear_all_storm() {
    let store = Arc::new(cogzilla_io::MemoryByteStore::new());
    let cache: BoundedGeoparquetCache<cogzilla_io::MemoryByteStore> =
        BoundedGeoparquetCache::default();

    for i in 0..=MAX_GEOPARQUET_CACHE_ENTRIES {
        let uri = format!("https://example.com/catalogs/cat-{i}.parquet");
        let blob = build_minimal_stac_geoparquet([i as f64, 0.0, (i + 1) as f64, 1.0]);
        store.insert(&uri, blob);
    }

    // Fill cache to exact capacity (64).
    for i in 0..MAX_GEOPARQUET_CACHE_ENTRIES {
        let uri = format!("https://example.com/catalogs/cat-{i}.parquet");
        resolve_geoparquet_catalog_cached(&cache, &store, &uri, GeoparquetOptions::default())
            .await
            .unwrap();
    }
    assert_eq!(cache.len(), MAX_GEOPARQUET_CACHE_ENTRIES);

    // Touch entry 0 so entry 1 becomes least-recently-used.
    let key0 = "https://example.com/catalogs/cat-0.parquet";
    let key1 = "https://example.com/catalogs/cat-1.parquet";
    let hit0 =
        resolve_geoparquet_catalog_cached(&cache, &store, key0, GeoparquetOptions::default())
            .await
            .unwrap();
    assert_eq!(hit0.bounds_wgs84(), Some([0.0, 0.0, 1.0, 1.0]));

    // Insert 65th catalog: only entry 1 should be evicted, leaving all other 63 + new warm.
    let key_new = format!(
        "https://example.com/catalogs/cat-{MAX_GEOPARQUET_CACHE_ENTRIES}.parquet"
    );
    resolve_geoparquet_catalog_cached(&cache, &store, &key_new, GeoparquetOptions::default())
        .await
        .unwrap();

    assert_eq!(cache.len(), MAX_GEOPARQUET_CACHE_ENTRIES);
    assert!(cache.contains_key(key0), "recently accessed catalog must stay cached");
    assert!(cache.has_validator(key0));
    assert!(!cache.contains_key(key1), "LRU catalog must be evicted");
    assert!(!cache.has_validator(key1), "evicted catalog validator must be removed");
    assert!(cache.contains_key(&key_new), "newly inserted catalog must be cached");
    assert!(cache.has_validator(&key_new));
    for i in 2..MAX_GEOPARQUET_CACHE_ENTRIES {
        let k = format!("https://example.com/catalogs/cat-{i}.parquet");
        assert!(cache.contains_key(&k), "warm catalog {k} must not be cleared");
    }
}

#[cfg(feature = "parquet")]
#[tokio::test]
async fn geoparquet_cache_and_validators_are_isolated_per_tiler_context_and_cleared_together() {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!(
        "cogzilla-gp-iso-{}-{nanos}.parquet",
        std::process::id()
    ));
    let uri = path.to_str().unwrap();
    std::fs::write(&path, build_minimal_stac_geoparquet([1.0, 2.0, 3.0, 4.0])).unwrap();

    let store_a = Arc::new(cogzilla_io::CogStore::new(1024 * 1024));
    let store_b = Arc::new(cogzilla_io::CogStore::new(1024 * 1024));
    let ctx_a = TilerContext::from_cog_store((*store_a).clone());
    let ctx_b = TilerContext::from_cog_store((*store_b).clone());

    let cat_a = resolve_geoparquet_catalog_cached(
        &ctx_a.catalog_caches.geoparquet_cache,
        &store_a,
        uri,
        GeoparquetOptions::default(),
    )
    .await
    .unwrap();
    let cat_b = resolve_geoparquet_catalog_cached(
        &ctx_b.catalog_caches.geoparquet_cache,
        &store_b,
        uri,
        GeoparquetOptions::default(),
    )
    .await
    .unwrap();

    assert!(!Arc::ptr_eq(&cat_a, &cat_b));
    assert_eq!(cat_a.bounds_wgs84(), Some([1.0, 2.0, 3.0, 4.0]));
    assert_eq!(cat_b.bounds_wgs84(), Some([1.0, 2.0, 3.0, 4.0]));
    assert!(ctx_a.catalog_caches.geoparquet_cache.has_validator(uri));
    assert!(ctx_b.catalog_caches.geoparquet_cache.has_validator(uri));

    // Clearing ctx_a must clear its geoparquet cache + validator without affecting ctx_b.
    ctx_a.catalog_caches.clear();
    assert!(ctx_a.catalog_caches.geoparquet_cache.is_empty());
    assert!(!ctx_a.catalog_caches.geoparquet_cache.has_validator(uri));
    assert_eq!(ctx_b.catalog_caches.geoparquet_cache.len(), 1);
    assert!(ctx_b.catalog_caches.geoparquet_cache.has_validator(uri));

    // Modifying the local file on disk must invalidate ctx_b's cached entry via its validator.
    std::fs::write(
        &path,
        build_minimal_stac_geoparquet([10.0, 20.0, 30.0, 40.0]),
    )
    .unwrap();
    let cat_b_updated = resolve_geoparquet_catalog_cached(
        &ctx_b.catalog_caches.geoparquet_cache,
        &store_b,
        uri,
        GeoparquetOptions::default(),
    )
    .await
    .unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(cat_b_updated.bounds_wgs84(), Some([10.0, 20.0, 30.0, 40.0]));
}

#[cfg(feature = "parquet")]
#[tokio::test]
async fn local_hive_directory_validator_revalidates_on_partition_replace_and_add() {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root = std::env::temp_dir().join(format!(
        "cogzilla-hive-reval-{}-{nanos}",
        std::process::id()
    ));
    let part1_dir = root.join("part=1");
    std::fs::create_dir_all(&part1_dir).unwrap();
    let p1_path = part1_dir.join("p1.parquet");
    std::fs::write(&p1_path, build_minimal_stac_geoparquet([1.0, 2.0, 3.0, 4.0])).unwrap();

    let dir_uri = format!("{}/", root.to_str().unwrap());
    let store = Arc::new(cogzilla_io::CogStore::new(1024 * 1024));
    let cache: BoundedGeoparquetCache = BoundedGeoparquetCache::default();

    // First open: 1 partition.
    let cat1 = resolve_geoparquet_catalog_cached(
        &cache,
        &store,
        &dir_uri,
        GeoparquetOptions::default(),
    )
    .await
    .unwrap();
    assert_eq!(cat1.partition_count(), 1);

    // Unchanged directory must hit the cache.
    let cat1_again = resolve_geoparquet_catalog_cached(
        &cache,
        &store,
        &dir_uri,
        GeoparquetOptions::default(),
    )
    .await
    .unwrap();
    assert!(Arc::ptr_eq(&cat1, &cat1_again));

    // Replace part=1/p1.parquet in place (via rename to guarantee inode/mtime change) ->
    // directory validator must detect the change and reopen a fresh GeoparquetCatalog.
    let p1_tmp = part1_dir.join("p1.parquet.tmp");
    std::fs::write(&p1_tmp, build_minimal_stac_geoparquet([10.0, 10.0, 15.0, 15.0])).unwrap();
    std::fs::rename(&p1_tmp, &p1_path).unwrap();

    let cat2 = resolve_geoparquet_catalog_cached(
        &cache,
        &store,
        &dir_uri,
        GeoparquetOptions::default(),
    )
    .await
    .unwrap();
    assert!(!Arc::ptr_eq(&cat1, &cat2));
    assert_ne!(cat1.cache_generation(), cat2.cache_generation());
    assert_eq!(cat2.partition_count(), 1);

    // Add part=2/p2.parquet: must invalidate and discover the new partition immediately.
    let part2_dir = root.join("part=2");
    std::fs::create_dir_all(&part2_dir).unwrap();
    std::fs::write(
        part2_dir.join("p2.parquet"),
        build_minimal_stac_geoparquet([20.0, 20.0, 25.0, 25.0]),
    )
    .unwrap();

    let cat3 = resolve_geoparquet_catalog_cached(
        &cache,
        &store,
        &dir_uri,
        GeoparquetOptions::default(),
    )
    .await
    .unwrap();
    assert!(!Arc::ptr_eq(&cat2, &cat3));
    assert_ne!(cat2.cache_generation(), cat3.cache_generation());
    assert_eq!(cat3.partition_count(), 2);

    let _ = std::fs::remove_dir_all(&root);
}

#[tokio::test]
async fn geoparquet_polar_and_dateline_geographic_queries_1884() {
    use std::collections::BTreeMap;

    struct Wgs84Catalog(Vec<([f64; 4], &'static str)>);

    impl SceneCatalog for Wgs84Catalog {
        fn query_bbox_3857(&self, _: f64, _: f64, _: f64, _: f64) -> Vec<String> {
            Vec::new()
        }

        fn query_scenes_3857_async<'a>(
            &'a self,
            q: &'a CatalogQuery,
        ) -> std::pin::Pin<
            Box<
                dyn std::future::Future<
                        Output = Result<Vec<CatalogScene>, cogzilla_catalog::CatalogError>,
                    > + Send
                    + 'a,
            >,
        > {
            Box::pin(async move {
                let q_wgs = q
                    .wgs84_bbox
                    .expect("geographic query must populate CatalogQuery::wgs84_bbox");
                let out = self
                    .0
                    .iter()
                    .filter(|(bb, _)| {
                        bb[0] <= q_wgs[2]
                            && bb[2] >= q_wgs[0]
                            && bb[1] <= q_wgs[3]
                            && bb[3] >= q_wgs[1]
                    })
                    .map(|(bb, href)| {
                        let mut assets = BTreeMap::new();
                        assets.insert("visual".to_string(), (*href).to_string());
                        CatalogScene {
                            id: None,
                            collection: None,
                            bbox_wgs84: Some(*bb),
                            assets,
                        }
                    })
                    .collect();
                Ok(out)
            })
        }

        fn supports_named_assets(&self) -> bool {
            true
        }

        fn len(&self) -> usize {
            self.0.len()
        }
    }

    let cat = Arc::new(Wgs84Catalog(vec![
        ([-20.0, 86.0, 20.0, 88.0], "https://example.com/north_polar.tif"),
        ([-20.0, -88.0, 20.0, -86.0], "https://example.com/south_polar.tif"),
        ([-10.0, 40.0, 10.0, 45.0], "https://example.com/mid_lat.tif"),
        ([172.0, 86.0, 179.0, 88.0], "https://example.com/dateline_east_polar.tif"),
        ([-179.0, 86.0, -172.0, 88.0], "https://example.com/dateline_west_polar.tif"),
    ]));
    let mosaic = ResolvedMosaic::Catalog {
        catalog: cat as Arc<dyn SceneCatalog>,
    };
    let params = CatalogFilterParams {
        assets: vec!["visual".into()],
        ..Default::default()
    };

    // North polar bbox & point
    let (_, north_grouped) = query_scenes_wgs84(&mosaic, [-10.0, 86.5, 10.0, 87.5], &params, None)
        .await
        .unwrap();
    assert_eq!(
        flatten_grouped_hrefs(&north_grouped),
        vec!["https://example.com/north_polar.tif"]
    );
    assert_eq!(
        query_mosaic_point_assets(&mosaic, 0.0, 87.0, &params)
            .await
            .unwrap(),
        vec!["https://example.com/north_polar.tif"]
    );

    // South polar bbox & point
    let (_, south_grouped) = query_scenes_wgs84(&mosaic, [-10.0, -87.5, 10.0, -86.5], &params, None)
        .await
        .unwrap();
    assert_eq!(
        flatten_grouped_hrefs(&south_grouped),
        vec!["https://example.com/south_polar.tif"]
    );
    assert_eq!(
        query_mosaic_point_assets(&mosaic, 0.0, -87.0, &params)
            .await
            .unwrap(),
        vec!["https://example.com/south_polar.tif"]
    );

    // Ordinary mid-latitude geographic control
    let (_, mid_grouped) = query_scenes_wgs84(&mosaic, [-5.0, 41.0, 5.0, 44.0], &params, None)
        .await
        .unwrap();
    assert_eq!(
        flatten_grouped_hrefs(&mid_grouped),
        vec!["https://example.com/mid_lat.tif"]
    );

    // Dateline-crossing polar bbox (e > 180, w > e, and w < -180 forms)
    for dl_bbox in [
        [170.0, 86.5, 190.0, 87.5],
        [170.0, 86.5, -170.0, 87.5],
        [-190.0, 86.5, -170.0, 87.5],
    ] {
        let (_, dl_grouped) = query_scenes_wgs84(&mosaic, dl_bbox, &params, None)
            .await
            .unwrap();
        let hrefs = flatten_grouped_hrefs(&dl_grouped);
        assert_eq!(
            hrefs,
            vec![
                "https://example.com/dateline_east_polar.tif",
                "https://example.com/dateline_west_polar.tif",
            ],
            "dateline bbox {dl_bbox:?}"
        );
    }

    // Non-intersecting polar point & bbox return empty
    let (_, miss_grouped) = query_scenes_wgs84(&mosaic, [50.0, 86.5, 60.0, 87.5], &params, None)
        .await
        .unwrap();
    assert!(miss_grouped.is_empty());
    assert!(
        query_mosaic_point_assets(&mosaic, 50.0, 87.0, &params)
            .await
            .unwrap()
            .is_empty()
    );

    // Polar TileMatrixSets (`WGS1984Quad` and `UPSArcticWGS84Quad`) find the north polar scene
    let wgs_tile_assets =
        query_mosaic_tile_assets(&mosaic, "WGS1984Quad", 0, 0, 0, 0.0, 256, &params)
            .await
            .unwrap();
    assert!(
        wgs_tile_assets.contains(&"https://example.com/north_polar.tif".to_string()),
        "WGS1984Quad/0/0/0 should include north polar scene, got {wgs_tile_assets:?}"
    );
    let ups_tile_assets =
        query_mosaic_tile_assets(&mosaic, "UPSArcticWGS84Quad", 0, 0, 0, 0.0, 256, &params)
            .await
            .unwrap();
    assert!(
        ups_tile_assets.contains(&"https://example.com/north_polar.tif".to_string()),
        "UPSArcticWGS84Quad/0/0/0 should include north polar scene, got {ups_tile_assets:?}"
    );
}
