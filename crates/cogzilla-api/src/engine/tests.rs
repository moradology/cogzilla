use super::*;

fn dummy_stac_item() -> Arc<crate::stac::StacItem> {
    let val = serde_json::json!({
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": "test-item",
        "geometry": null,
        "properties": {},
        "assets": {}
    });
    Arc::new(crate::stac::stac_item_from_json(
        &val,
        "https://example.com/item.json",
    ))
}

fn dummy_mosaicjson() -> Arc<MosaicJsonCatalog> {
    Arc::new(
        MosaicJsonCatalog::from_json_str(
            r#"{"mosaicjson":"0.0.2","version":"1.0.0","minzoom":0,"maxzoom":4,"quadkey_zoom":0,"bounds":[-180,-85,180,85],"tiles":{"":["a.tif"]}}"#,
        )
        .expect("valid dummy MosaicJSON"),
    )
}

#[test]
fn bounded_doc_cache_evicts_cold_entries_without_wiping_hot_entries() {
    let cache = BoundedDocCache::<u32>::new(400);

    cache.insert("k1".into(), 1, 100);
    cache.insert("k2".into(), 2, 100);
    cache.insert("k3".into(), 3, 100);
    cache.insert("k4".into(), 4, 100);
    assert_eq!(cache.len(), 4);
    assert_eq!(cache.current_bytes(), 400);

    // Touch k1 so it is hotter than k2/k3/k4 before triggering eviction.
    assert_eq!(cache.get("k1"), Some(1));

    // Inserting k5 exceeds the 400-byte budget and must evict cold entries (not wipe all).
    cache.insert("k5".into(), 5, 100);
    assert!(
        cache.current_bytes() <= cache.max_bytes(),
        "cache exceeded budget: {} > {}",
        cache.current_bytes(),
        cache.max_bytes()
    );
    assert!(cache.len() >= 2, "eviction must not wipe the entire cache");
    assert_eq!(
        cache.get("k1"),
        Some(1),
        "hot entry k1 should survive eviction"
    );
    assert_eq!(
        cache.get("k5"),
        Some(5),
        "newly inserted entry k5 should survive"
    );
    assert_eq!(cache.get("k2"), None, "coldest entry k2 should be evicted");

    // Overwriting an existing key adjusts byte accounting cleanly.
    let bytes_before = cache.current_bytes();
    cache.insert("k1".into(), 11, 150);
    assert_eq!(cache.get("k1"), Some(11));
    assert!(cache.current_bytes() <= cache.max_bytes());
    assert_ne!(bytes_before, 0);

    // Inserting a single entry larger than max_bytes removes stale key and keeps accounting valid.
    cache.insert("k1".into(), 99, 500);
    assert_eq!(cache.get("k1"), None);
    assert!(cache.current_bytes() <= cache.max_bytes());

    // Clear resets length and byte accounting to zero.
    cache.clear();
    assert!(cache.is_empty());
    assert_eq!(cache.current_bytes(), 0);
}

#[test]
fn tile_engine_clear_caches_clears_all_caches_including_zarr_and_resets_accounting() {
    let engine =
        TileEngine::with_store_and_tile_cache(Arc::new(CogStore::new(1024 * 1024)), 1024 * 1024);

    let item = dummy_stac_item();
    let mj = dummy_mosaicjson();
    let mj_uri = "file:///tmp/test-clear-caches-mosaic.json";

    engine.stac_cache.insert("stac-1".into(), Arc::clone(&item));
    engine
        .tiler
        .catalog_caches
        .stac_cache
        .insert("tiler-stac-1".into(), Arc::clone(&item));
    engine
        .tiler
        .catalog_caches
        .mosaicjson_cache
        .insert("tiler-mj-1".into(), Arc::clone(&mj));
    engine.mosaicjson_cache.insert(
        mj_uri.into(),
        MosaicJsonCacheEntry {
            catalog: Arc::clone(&mj),
            validator: MosaicJsonValidator::Remote {
                fetched_at: Instant::now(),
            },
            content_hash: 0xdead_beef,
        },
        256,
    );
    engine
        .tiler
        .zarr_caches
        .refs
        .insert("ref-key".into(), "snap-1".into(), true);
    engine.tiler.zarr_caches.remote_chunks.put(
        Arc::from("s3://bucket/chunk0"),
        bytes::Bytes::from_static(b"0123456789abcdef"),
    );
    engine.tiler.zarr_caches.shard_indexes.put(
        Arc::from("s3://bucket/shard0"),
        bytes::Bytes::from_static(b"shard-index-bytes"),
        1024,
    );

    assert_eq!(engine.stac_cache.len(), 1);
    assert_eq!(engine.mosaicjson_cache.len(), 1);
    assert_eq!(engine.mosaicjson_cache.current_bytes(), 256);
    assert_eq!(engine.mosaicjson_source_hash(mj_uri), Some(0xdead_beef));
    assert_eq!(engine.tiler.catalog_caches.stac_cache.len(), 1);
    assert_eq!(engine.tiler.catalog_caches.mosaicjson_cache.len(), 1);
    assert!(engine.tiler.zarr_caches.stats().remote_chunk_cache_bytes > 0);
    assert!(engine.tiler.zarr_caches.stats().shard_index_cache_bytes > 0);

    engine.clear_caches();

    assert!(engine.stac_cache.is_empty());
    assert!(engine.mosaicjson_cache.is_empty());
    assert_eq!(engine.mosaicjson_cache.current_bytes(), 0);
    assert_eq!(engine.mosaicjson_source_hash(mj_uri), None);
    assert!(engine.geoparquet_cache.is_empty());
    assert!(engine.tiler.catalog_caches.stac_cache.is_empty());
    assert!(engine.tiler.catalog_caches.mosaicjson_cache.is_empty());
    assert!(engine.tiler.catalog_caches.geoparquet_cache.is_empty());
    assert_eq!(engine.tile_cache.current_bytes(), 0);
    let zstats = engine.tiler.zarr_caches.stats();
    assert_eq!(zstats.hierarchy_cache_entries, 0);
    assert_eq!(zstats.remote_chunk_cache_bytes, 0);
    assert_eq!(zstats.shard_index_cache_bytes, 0);
}

#[tokio::test]
async fn two_tile_engines_sharing_one_store_keep_independent_zarr_caches() {
    let tmp = std::env::temp_dir().join(format!("cogzilla_two_engine_zarr_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let zarr_dir = tmp.join("sample.zarr");
    std::fs::create_dir_all(&zarr_dir).unwrap();
    std::fs::write(zarr_dir.join(".zgroup"), r#"{"zarr_format":2}"#).unwrap();
    let url = zarr_dir.to_string_lossy().into_owned();

    let shared_store = Arc::new(CogStore::new(1024 * 1024));
    let engine_a = TileEngine::with_store(Arc::clone(&shared_store));
    let engine_b = TileEngine::with_store(Arc::clone(&shared_store));

    // Each engine owns its own ZarrCaches instance; creating or dropping one engine
    // must not clobber or clear the other's caches even when they share a CogStore.
    assert!(!Arc::ptr_eq(
        &engine_a.tiler.zarr_caches,
        &engine_b.tiler.zarr_caches
    ));

    let caches_b = Arc::clone(&engine_b.tiler.zarr_caches);
    let urls = std::slice::from_ref(&url);
    let res_a =
        crate::http::zarr::zarr_validators_hash(&engine_a.store, &engine_a.tiler.zarr_caches, urls)
            .await;
    assert!(
        res_a.is_some(),
        "expected local Zarr validator for engine A"
    );

    let res_b_before =
        crate::http::zarr::zarr_validators_hash(&engine_b.store, &engine_b.tiler.zarr_caches, urls)
            .await;
    assert!(
        res_b_before.is_some(),
        "expected local Zarr validator for engine B"
    );
    let hits_before = engine_b.tiler.zarr_caches.stats().hierarchy_cache_entries;
    assert!(
        hits_before >= 1,
        "engine B's ZarrCaches must retain the opened hierarchy entry"
    );

    drop(engine_a);

    assert_eq!(
        engine_b.tiler.zarr_caches.stats().hierarchy_cache_entries,
        hits_before,
        "dropping engine A must not evict engine B's cached Zarr hierarchy"
    );
    let res_b_after =
        crate::http::zarr::zarr_validators_hash(&engine_b.store, &engine_b.tiler.zarr_caches, urls)
            .await;
    assert_eq!(res_b_after, res_b_before);
    assert!(Arc::ptr_eq(&engine_b.tiler.zarr_caches, &caches_b));

    let _ = std::fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn async_catalog_refresh_does_not_resurrect_deleted_or_overwrite_replaced_1631() {
    use std::time::Duration;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::sync::Notify;

    let body_v1 = r#"{"mosaicjson":"0.0.2","version":"1.0.0","minzoom":0,"maxzoom":4,"quadkey_zoom":0,"bounds":[-180,-85,180,85],"tiles":{"":["https://example.com/v1.tif"]}}"#;
    let body_v2 = r#"{"mosaicjson":"0.0.2","version":"1.0.0","minzoom":0,"maxzoom":4,"quadkey_zoom":0,"bounds":[-180,-85,180,85],"tiles":{"":["https://example.com/v2.tif"]}}"#;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let uri = format!("http://{addr}/catalog.json");

    let pause_next = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let fetch_started = Arc::new(Notify::new());
    let release_fetch = Arc::new(Notify::new());
    let serve_v2 = Arc::new(std::sync::atomic::AtomicBool::new(false));

    let server = {
        let pause_next = Arc::clone(&pause_next);
        let fetch_started = Arc::clone(&fetch_started);
        let release_fetch = Arc::clone(&release_fetch);
        let serve_v2 = Arc::clone(&serve_v2);
        tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf).await;
                if pause_next.swap(false, Ordering::AcqRel) {
                    fetch_started.notify_one();
                    release_fetch.notified().await;
                }
                let body = if serve_v2.load(Ordering::Acquire) {
                    body_v2
                } else {
                    body_v1
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes()).await;
                let _ = stream.shutdown().await;
            }
        })
    };

    let engine = Arc::new(TileEngine::new(1024 * 1024).with_allow_overwrite_startup_mosaics(true));

    // Case 1: Deleting a catalog while an async refresh is in flight must not resurrect it.
    engine
        .register_startup_json_catalog("live", uri.clone())
        .await
        .unwrap();
    assert!(engine.get_catalog("live").is_some());
    assert!(engine.is_startup_mosaic("live"));

    engine.clear_caches();
    serve_v2.store(true, Ordering::Release);
    pause_next.store(true, Ordering::Release);

    let refresh_task = {
        let eng = Arc::clone(&engine);
        tokio::spawn(async move { eng.resolve_catalog("live").await })
    };
    tokio::time::timeout(Duration::from_secs(10), fetch_started.notified())
        .await
        .expect("refresh fetch did not start within 10s");

    assert!(engine.unregister_dynamic_catalog("live").unwrap());
    assert!(engine.get_catalog("live").is_none());
    assert!(!engine.is_startup_mosaic("live"));

    release_fetch.notify_one();
    let _ = refresh_task.await.unwrap().unwrap();

    assert!(
        engine.get_catalog("live").is_none(),
        "in-flight async refresh must not resurrect a deleted catalog"
    );
    assert!(engine.resolve_catalog("live").await.unwrap().is_none());
    assert_eq!(engine.catalogs.len(), 0);

    // Case 2: Replacing a catalog while an async refresh is in flight must not overwrite the
    // newer registration.
    serve_v2.store(false, Ordering::Release);
    engine
        .register_startup_json_catalog("live", uri.clone())
        .await
        .unwrap();
    engine.clear_caches();
    serve_v2.store(true, Ordering::Release);
    pause_next.store(true, Ordering::Release);

    let refresh_task = {
        let eng = Arc::clone(&engine);
        tokio::spawn(async move { eng.resolve_catalog("live").await })
    };
    tokio::time::timeout(Duration::from_secs(10), fetch_started.notified())
        .await
        .expect("replacement refresh fetch did not start within 10s");

    let replacement: Arc<dyn SceneCatalog> = dummy_mosaicjson();
    assert!(
        engine
            .register_dynamic_catalog_with_dtype(
                "live".into(),
                Arc::clone(&replacement),
                128,
                None,
                None
            )
            .unwrap()
    );
    assert_eq!(engine.registered_mosaic_bytes(), 128);

    release_fetch.notify_one();
    let _ = refresh_task.await.unwrap().unwrap();

    let current = engine
        .get_catalog("live")
        .expect("replacement must remain registered");
    assert!(
        Arc::ptr_eq(&current, &replacement),
        "in-flight async refresh must not overwrite a concurrently replaced catalog"
    );
    let resolved = engine
        .resolve_catalog("live")
        .await
        .unwrap()
        .expect("replacement must remain resolvable");
    assert!(Arc::ptr_eq(&resolved, &replacement));
    assert_eq!(engine.registered_mosaic_bytes(), 128);

    server.abort();
}
