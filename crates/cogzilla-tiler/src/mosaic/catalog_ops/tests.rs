use super::*;

#[cfg(feature = "parquet")]
fn build_minimal_stac_geoparquet(bbox: [f64; 4]) -> Vec<u8> {
    fn write_uvarint(out: &mut Vec<u8>, mut v: u64) {
        loop {
            let mut b = (v & 0x7f) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            out.push(b);
            if v == 0 {
                break;
            }
        }
    }
    fn write_zigzag(out: &mut Vec<u8>, v: i64) {
        write_uvarint(out, ((v << 1) ^ (v >> 63)) as u64);
    }
    fn write_hdr(out: &mut Vec<u8>, last: &mut i16, id: i16, ty: u8) {
        let delta = id - *last;
        if (1..=15).contains(&delta) {
            out.push(((delta as u8) << 4) | ty);
        } else {
            out.push(ty);
            write_zigzag(out, i64::from(id));
        }
        *last = id;
    }
    fn write_i32(out: &mut Vec<u8>, last: &mut i16, id: i16, v: i32) {
        write_hdr(out, last, id, 5);
        write_zigzag(out, i64::from(v));
    }
    fn write_str(out: &mut Vec<u8>, last: &mut i16, id: i16, s: &str) {
        write_hdr(out, last, id, 8);
        write_uvarint(out, s.len() as u64);
        out.extend_from_slice(s.as_bytes());
    }
    fn push_group(out: &mut Vec<u8>, name: &str, rep: i32, num_children: i32) {
        let mut l = 0i16;
        write_i32(out, &mut l, 3, rep);
        write_str(out, &mut l, 4, name);
        write_i32(out, &mut l, 5, num_children);
        out.push(0);
    }
    fn push_leaf(out: &mut Vec<u8>, name: &str, pt: i32, rep: i32) {
        let mut l = 0i16;
        write_i32(out, &mut l, 1, pt);
        write_i32(out, &mut l, 3, rep);
        write_str(out, &mut l, 4, name);
        out.push(0);
    }

    let geo = json!({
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
    .to_string();

    let mut fmd = Vec::new();
    let mut fl = 0i16;
    write_i32(&mut fmd, &mut fl, 1, 2); // version
    // Field 2: schema (11 SchemaElements)
    write_hdr(&mut fmd, &mut fl, 2, 9);
    fmd.push((11u8 << 4) | 12);
    push_group(&mut fmd, "schema", 0, 2);
    push_group(&mut fmd, "bbox", 0, 4);
    for axis in ["xmin", "ymin", "xmax", "ymax"] {
        push_leaf(&mut fmd, axis, 5, 0); // DOUBLE, REQUIRED
    }
    push_group(&mut fmd, "assets", 1, 1); // OPTIONAL
    push_group(&mut fmd, "key_value", 2, 2); // REPEATED
    push_leaf(&mut fmd, "key", 6, 0); // BYTE_ARRAY, REQUIRED
    push_group(&mut fmd, "value", 1, 1); // OPTIONAL
    push_leaf(&mut fmd, "href", 6, 0); // BYTE_ARRAY, REQUIRED
    // Field 3: num_rows = 0
    write_hdr(&mut fmd, &mut fl, 3, 6);
    write_zigzag(&mut fmd, 0);
    // Field 4: row_groups = []
    write_hdr(&mut fmd, &mut fl, 4, 9);
    fmd.push(12); // len 0, Struct
    // Field 5: key_value_metadata = [("geo", geo)]
    write_hdr(&mut fmd, &mut fl, 5, 9);
    fmd.push((1u8 << 4) | 12);
    {
        let mut kl = 0i16;
        write_str(&mut fmd, &mut kl, 1, "geo");
        write_str(&mut fmd, &mut kl, 2, &geo);
        fmd.push(0);
    }
    fmd.push(0);

    let mut out = Vec::with_capacity(8 + fmd.len() + 4);
    out.extend_from_slice(b"PAR1");
    out.extend_from_slice(&fmd);
    out.extend_from_slice(&(fmd.len() as u32).to_le_bytes());
    out.extend_from_slice(b"PAR1");
    out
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
    let key_new =
        format!("https://example.com/catalogs/cat-{MAX_GEOPARQUET_CACHE_ENTRIES}.parquet");
    resolve_geoparquet_catalog_cached(&cache, &store, &key_new, GeoparquetOptions::default())
        .await
        .unwrap();

    assert_eq!(cache.len(), MAX_GEOPARQUET_CACHE_ENTRIES);
    assert!(
        cache.contains_key(key0),
        "recently accessed catalog must stay cached"
    );
    assert!(cache.has_validator(key0));
    assert!(!cache.contains_key(key1), "LRU catalog must be evicted");
    assert!(
        !cache.has_validator(key1),
        "evicted catalog validator must be removed"
    );
    assert!(
        cache.contains_key(&key_new),
        "newly inserted catalog must be cached"
    );
    assert!(cache.has_validator(&key_new));
    for i in 2..MAX_GEOPARQUET_CACHE_ENTRIES {
        let k = format!("https://example.com/catalogs/cat-{i}.parquet");
        assert!(
            cache.contains_key(&k),
            "warm catalog {k} must not be cleared"
        );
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
    let ctx_a = crate::TilerContext::new((*store_a).clone(), 0);
    let ctx_b = crate::TilerContext::new((*store_b).clone(), 0);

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
    std::fs::write(
        &p1_path,
        build_minimal_stac_geoparquet([1.0, 2.0, 3.0, 4.0]),
    )
    .unwrap();

    let dir_uri = format!("{}/", root.to_str().unwrap());
    let store = Arc::new(cogzilla_io::CogStore::new(1024 * 1024));
    let cache: BoundedGeoparquetCache = BoundedGeoparquetCache::default();

    // First open: 1 partition.
    let cat1 =
        resolve_geoparquet_catalog_cached(&cache, &store, &dir_uri, GeoparquetOptions::default())
            .await
            .unwrap();
    assert_eq!(cat1.partition_count(), 1);

    // Unchanged directory must hit the cache.
    let cat1_again =
        resolve_geoparquet_catalog_cached(&cache, &store, &dir_uri, GeoparquetOptions::default())
            .await
            .unwrap();
    assert!(Arc::ptr_eq(&cat1, &cat1_again));

    // Replace part=1/p1.parquet in place (via rename to guarantee inode/mtime change) ->
    // directory validator must detect the change and reopen a fresh GeoparquetCatalog.
    let p1_tmp = part1_dir.join("p1.parquet.tmp");
    std::fs::write(
        &p1_tmp,
        build_minimal_stac_geoparquet([10.0, 10.0, 15.0, 15.0]),
    )
    .unwrap();
    std::fs::rename(&p1_tmp, &p1_path).unwrap();

    let cat2 =
        resolve_geoparquet_catalog_cached(&cache, &store, &dir_uri, GeoparquetOptions::default())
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

    let cat3 =
        resolve_geoparquet_catalog_cached(&cache, &store, &dir_uri, GeoparquetOptions::default())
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
        (
            [-20.0, 86.0, 20.0, 88.0],
            "https://example.com/north_polar.tif",
        ),
        (
            [-20.0, -88.0, 20.0, -86.0],
            "https://example.com/south_polar.tif",
        ),
        ([-10.0, 40.0, 10.0, 45.0], "https://example.com/mid_lat.tif"),
        (
            [172.0, 86.0, 179.0, 88.0],
            "https://example.com/dateline_east_polar.tif",
        ),
        (
            [-179.0, 86.0, -172.0, 88.0],
            "https://example.com/dateline_west_polar.tif",
        ),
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
    let (_, south_grouped) =
        query_scenes_wgs84(&mosaic, [-10.0, -87.5, 10.0, -86.5], &params, None)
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

fn dateline_mosaic() -> ResolvedMosaic {
    let catalog = MosaicJsonCatalog::from_json_str(
        r#"{"mosaicjson":"0.0.3","minzoom":0,"maxzoom":3,
            "tiles":{"02":["shared","W","extra"],"03":["middle"],"13":["E","shared"]}}"#,
    )
    .unwrap();
    ResolvedMosaic::MosaicJson(Arc::new(catalog))
}

#[tokio::test]
async fn dateline_crossings_share_one_limit_after_deduplication() {
    let mosaic = dateline_mosaic();
    let expected = ["E", "shared", "W", "extra"];
    for (west, east) in [(170., -170.), (170., 190.), (-190., -170.)] {
        for limit in 0..=5 {
            let params = CatalogFilterParams {
                scan_limit: Some(limit),
                ..Default::default()
            };
            let (scenes, grouped) =
                query_scenes_wgs84(&mosaic, [west, 1., east, 2.], &params, None)
                    .await
                    .unwrap();
            let want = &expected[..limit.min(expected.len())];
            assert_eq!(
                grouped,
                want.iter().map(|href| vec![*href]).collect::<Vec<_>>(),
                "{west}..{east}, limit={limit}"
            );
            assert_eq!(scenes.len(), want.len());
        }
    }
}

#[tokio::test]
async fn dateline_wrapped_intervals_only_select_intersecting_tiles() {
    let mosaic = dateline_mosaic();
    let west = &["shared", "W", "extra"][..];
    let east = &["E", "shared"][..];
    let globe = &["shared", "W", "extra", "middle", "E"][..];
    for (w, e, expected) in [
        (190., 200., west),
        (-200., -190., east),
        (180., 200., west),
        (-200., -180., east),
        (550., 560., west),
        (-560., -550., east),
        (190., 550., globe),
        (-400., 10., globe),
        (-180., 180., globe),
    ] {
        let (_, grouped) = query_scenes_wgs84(
            &mosaic,
            [w, 1., e, 2.],
            &CatalogFilterParams::default(),
            None,
        )
        .await
        .unwrap();
        assert_eq!(
            grouped,
            expected.iter().map(|href| vec![*href]).collect::<Vec<_>>(),
            "{w}..{e}"
        );
    }
}

#[tokio::test]
async fn dateline_limit_respects_wrapped_catalog_priority() {
    let catalog = cogzilla_catalog::InMemoryCatalog::from_json_str(
        r#"[{"url":"E","bbox":[178,0,180,3],"priority":1},
            {"url":"W","bbox":[-180,0,-178,3],"priority":2}]"#,
    )
    .unwrap();
    let mosaic = ResolvedMosaic::Catalog {
        catalog: Arc::new(catalog),
    };
    let params = CatalogFilterParams {
        scan_limit: Some(1),
        ..Default::default()
    };
    let (_, grouped) = query_scenes_wgs84(&mosaic, [170., 1., 190., 2.], &params, None)
        .await
        .unwrap();
    assert_eq!(grouped, [vec!["W"]]);
}

#[cfg(feature = "parquet")]
#[test]
fn geoparquet_cache_key_distinguishes_comma_containing_entries_3400() {
    let single = GeoparquetOptions {
        assets: vec!["a,b".to_string()],
        ..Default::default()
    };
    let split = GeoparquetOptions {
        assets: vec!["a".to_string(), "b".to_string()],
        ..Default::default()
    };
    assert_ne!(
        geoparquet_cache_key("https://example.com/cat.parquet", &single),
        geoparquet_cache_key("https://example.com/cat.parquet", &split),
    );
}

/// #3189: a tile that only touches the mosaic bounds is outside them, not empty within them.
#[test]
fn empty_mosaic_tile_touching_bounds_is_out_of_bounds_3189() {
    let catalog = MosaicJsonCatalog::from_json_str(
        r#"{"mosaicjson":"0.0.3","version":"1.0.0","minzoom":0,"maxzoom":4,"quadkey_zoom":0,"bounds":[0,0,10,10],"tiles":{}}"#,
    )
    .unwrap();
    let mosaic = ResolvedMosaic::MosaicJson(Arc::new(catalog));
    let classify =
        |tile_wgs| empty_mosaic_tile_error(&mosaic, "WebMercatorQuad", 5, 0, 0, tile_wgs);
    for touching in [
        [-11.25, 0.0, 0.0, 10.0],
        [10.0, 0.0, 21.25, 10.0],
        [0.0, 10.0, 10.0, 20.0],
        [-11.25, -11.25, 0.0, 0.0],
    ] {
        assert!(
            matches!(classify(touching), TilerError::OutOfBounds(_)),
            "{touching:?}"
        );
    }
    assert!(matches!(
        classify([-11.25, 0.0, 0.001, 10.0]),
        TilerError::Empty
    ));
}
