use super::*;

/// A client for a host no test contacts.
fn offline_pg() -> PgStac {
    let cfg = PgStacConfig::from_lookup(&|k| match k {
        "PGHOST" => Some("127.0.0.1".into()),
        _ => None,
    });
    PgStac::new(cfg.unwrap().unwrap()).unwrap()
}

#[test]
fn features_become_items() {
    let f = serde_json::json!({
        "id": "S2B_31TGJ_20241231_0_L2A",
        "collection": "sentinel-2-l2a",
        "bbox": [6.8, 44.1, 7.9, 45.1],
        "assets": {
            "visual": { "href": "https://example.test/TCI.tif", "type": "image/tiff" },
            "thumbnail": { "href": "https://example.test/t.jpg" }
        }
    });
    let item = MosaicItem::from_feature(&f).unwrap();
    assert_eq!(item.id, "S2B_31TGJ_20241231_0_L2A");
    assert_eq!(item.bbox, Some([6.8, 44.1, 7.9, 45.1]));
    assert_eq!(
        item.asset_href("visual").as_deref(),
        Some("https://example.test/TCI.tif")
    );
    assert_eq!(item.asset_href("missing"), None);
    // A relative href is relative to the item's own address, and to nothing without one.
    let mut relative = item.clone();
    relative.assets.insert(
        "visual".into(),
        serde_json::json!({ "href": "./data/TCI.tif" }),
    );
    assert_eq!(relative.asset_href("visual"), None);
    relative.self_href = Some("https://example.test/c/items/i.json?x=1".into());
    assert_eq!(
        relative.asset_href("visual").as_deref(),
        Some("https://example.test/c/items/data/TCI.tif")
    );
    relative.assets.insert(
        "visual".into(),
        serde_json::json!({ "href": "/data/TCI.tif" }),
    );
    assert_eq!(
        relative.asset_href("visual").as_deref(),
        Some("https://example.test/data/TCI.tif")
    );
    let back = item.to_json();
    assert_eq!(back["collection"], "sentinel-2-l2a");
    assert_eq!(back["assets"]["visual"]["type"], "image/tiff");
}

#[test]
fn three_dimensional_bbox_keeps_the_horizontal_extent() {
    let f = serde_json::json!({ "id": "a", "bbox": [1.0, 2.0, 0.0, 3.0, 4.0, 100.0] });
    assert_eq!(
        MosaicItem::from_feature(&f).unwrap().bbox,
        Some([1.0, 2.0, 3.0, 4.0])
    );
    let f = serde_json::json!({ "id": "a", "bbox": [1.0, 2.0] });
    assert_eq!(MosaicItem::from_feature(&f).unwrap().bbox, None);
    assert!(MosaicItem::from_feature(&serde_json::json!({ "bbox": [] })).is_none());
}

#[test]
fn item_cache_expires_and_stays_bounded() {
    let cache = TtlCache::<String, _, ()>::new(Duration::from_millis(30), 2).unwrap();
    let v: Arc<Vec<MosaicItem>> = Arc::new(Vec::new());
    cache.put("a".into(), v.clone());
    cache.put("b".into(), v.clone());
    // Touch "a" so "b" becomes the least-recently-used entry.
    assert!(cache.get("a").is_some());
    cache.put("c".into(), v.clone());
    assert_eq!(cache.len(), 2);
    assert!(
        cache.get("a").is_some(),
        "hot entry must survive LRU eviction"
    );
    assert!(cache.get("b").is_none(), "LRU entry must be evicted");
    assert!(cache.get("c").is_some());
    std::thread::sleep(Duration::from_millis(40));
    assert!(cache.get("c").is_none());
}

#[test]
fn keys_sort_like_jsonb() {
    let mut keys: Vec<String> = ["visual", "red", "aot-jp2", "nir", "blue", "aot"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    jsonb_key_order(&mut keys);
    assert_eq!(keys, ["aot", "nir", "red", "blue", "visual", "aot-jp2"]);
}

#[test]
fn lean_lookup_is_on_for_the_lines_it_was_run_on() {
    for version in ["0.9.0", "0.9.11", "0.10.2"] {
        assert!(lean_checked_version(version), "{version}");
    }
    // Not 0.8, not what comes after 0.10, and not a version that merely starts alike.
    for version in [
        "0.8.6",
        "0.11.0",
        "0.90.1",
        "0.100.0",
        "1.0.0",
        "",
        "unreleased",
    ] {
        assert!(!lean_checked_version(version), "{version}");
    }
}

#[test]
fn default_limits_match_titiler_pgstac() {
    let l = SearchLimits::default();
    assert_eq!(
        (l.scan_limit, l.items_limit, l.time_limit_secs),
        (10_000, 100, 5)
    );
    assert!(l.exitwhenfull && l.skipcovered);
}

#[test]
fn ttl_cache_clear_and_len() {
    let pg = offline_pg();
    let snap_a = pg.cache_snapshot().unwrap();
    assert_eq!(snap_a.collections.len(), 0);
    snap_a
        .collections
        .put("k1".into(), Arc::new(serde_json::json!(1)));
    snap_a
        .collections
        .put("k2".into(), Arc::new(serde_json::json!(2)));
    assert_eq!(pg.stats().cache_collections, 2);
    pg.clear_caches();
    assert_eq!(pg.stats().cache_collections, 0);
    assert!(pg.cache_snapshot().unwrap().collections.get("k1").is_none());
}

#[test]
fn ttl_cache_lru_preserves_hot_working_set_above_capacity() {
    let cache = TtlCache::<String, _, ()>::new(Duration::from_secs(60), 512).unwrap();
    for i in 0..512 {
        cache.put(format!("tile-{i}"), i);
    }
    // Touch tile-0 so tile-1 is the LRU entry.
    assert_eq!(cache.get("tile-0"), Some(0));
    // Inserting the 513th live entry must evict only 1 entry (tile-1), not wipe all 512!
    cache.put("tile-512".into(), 512);
    assert_eq!(cache.len(), 512);
    assert_eq!(cache.get("tile-0"), Some(0));
    assert_eq!(cache.get("tile-1"), None);
    let survived = (2..512)
        .filter(|i| cache.get(&format!("tile-{i}")).is_some())
        .count();
    assert_eq!(
        survived, 510,
        "all 510 other live entries must remain cached"
    );
}

#[tokio::test]
async fn ttl_cache_singleflight_coalesces_concurrent_misses_and_handles_leader_cancel() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let cache = Arc::new(TtlCache::<String, usize, ()>::new(Duration::from_secs(60), 64).unwrap());
    let loads = Arc::new(AtomicUsize::new(0));

    // 1. 64 concurrent misses on the same key must execute only 1 loader call.
    let mut handles = Vec::with_capacity(64);
    for _ in 0..64 {
        let c = Arc::clone(&cache);
        let l = Arc::clone(&loads);
        handles.push(tokio::spawn(async move {
            c.get_or_try_init("hot-key".into(), || {
                let l = Arc::clone(&l);
                async move {
                    l.fetch_add(1, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(25)).await;
                    Ok(42)
                }
            })
            .await
            .unwrap()
        }));
    }
    for h in handles {
        assert_eq!(h.await.unwrap(), 42);
    }
    assert_eq!(
        loads.load(Ordering::SeqCst),
        1,
        "64 concurrent misses must coalesce into 1 load"
    );

    // 2. Cancelling the leader mid-flight must wake the follower so it promotes and succeeds.
    let started = Arc::new(tokio::sync::Notify::new());
    let c1 = Arc::clone(&cache);
    let s1 = Arc::clone(&started);
    let leader = tokio::spawn(async move {
        c1.get_or_try_init("cancel-key".into(), || {
            let s1 = Arc::clone(&s1);
            async move {
                s1.notify_waiters();
                tokio::time::sleep(Duration::from_secs(10)).await;
                Ok(1)
            }
        })
        .await
    });
    started.notified().await;
    let c2 = Arc::clone(&cache);
    let follower = tokio::spawn(async move {
        c2.get_or_try_init("cancel-key".into(), || async { Ok(99) })
            .await
            .unwrap()
    });
    tokio::time::sleep(Duration::from_millis(10)).await;
    leader.abort();
    let _ = leader.await;
    assert_eq!(follower.await.unwrap(), 99);
}

#[tokio::test]
async fn ttl_cache_singleflight_shares_errors_and_none_without_caching() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    // 1. Concurrent callers on a failing key share the leader's error in one round-trip
    //    instead of serializing N sequential timeouts, and errors are not cached.
    let err_cache =
        Arc::new(TtlCache::<String, usize, String>::new(Duration::from_secs(60), 16).unwrap());
    let err_loads = Arc::new(AtomicUsize::new(0));
    let mut err_handles = Vec::with_capacity(16);
    for _ in 0..16 {
        let c = Arc::clone(&err_cache);
        let l = Arc::clone(&err_loads);
        err_handles.push(tokio::spawn(async move {
            c.get_or_try_init("fail-key".into(), || {
                let l = Arc::clone(&l);
                async move {
                    l.fetch_add(1, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(20)).await;
                    Err("db timeout".to_string())
                }
            })
            .await
        }));
    }
    for h in err_handles {
        assert_eq!(h.await.unwrap(), Err("db timeout".to_string()));
    }
    assert_eq!(
        err_loads.load(Ordering::SeqCst),
        1,
        "16 concurrent failures must share 1 load"
    );
    assert_eq!(err_cache.len(), 0, "errors must not be cached");

    // 2. Concurrent callers on a None miss in get_or_try_init_opt share None without caching.
    let opt_cache =
        Arc::new(TtlCache::<String, usize, String>::new(Duration::from_secs(60), 16).unwrap());
    let opt_loads = Arc::new(AtomicUsize::new(0));
    let mut opt_handles = Vec::with_capacity(16);
    for _ in 0..16 {
        let c = Arc::clone(&opt_cache);
        let l = Arc::clone(&opt_loads);
        opt_handles.push(tokio::spawn(async move {
            c.get_or_try_init_opt("missing-key".into(), || {
                let l = Arc::clone(&l);
                async move {
                    l.fetch_add(1, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(20)).await;
                    Ok(None)
                }
            })
            .await
        }));
    }
    for h in opt_handles {
        assert_eq!(h.await.unwrap(), Ok(None));
    }
    assert_eq!(
        opt_loads.load(Ordering::SeqCst),
        1,
        "16 concurrent None misses must share 1 load"
    );
    assert_eq!(opt_cache.len(), 0, "None misses must not be cached");

    // A subsequent request after the flight finishes must execute a fresh load.
    let next = opt_cache
        .get_or_try_init_opt("missing-key".into(), || {
            let l = Arc::clone(&opt_loads);
            async move {
                l.fetch_add(1, Ordering::SeqCst);
                Ok(Some(7))
            }
        })
        .await;
    assert_eq!(next, Ok(Some(7)));
    assert_eq!(opt_loads.load(Ordering::SeqCst), 2);
}

#[test]
fn remote_pgstac_item_rejects_local_file_asset_href() {
    let remote_evil = MosaicItem::from_feature(&serde_json::json!({
        "id": "evil",
        "links": [{ "rel": "self", "href": "https://stac.example/collections/c/items/evil" }],
        "assets": { "visual": { "href": "file:///data/private.tif" } }
    }))
    .unwrap();
    let href = remote_evil.asset_href("visual").unwrap();
    assert!(remote_evil.check_asset_href_remote_policy(&href).is_err());

    // Local/no-self item referencing a local file continues to work.
    let local_item = MosaicItem::from_feature(&serde_json::json!({
        "id": "local",
        "assets": { "visual": { "href": "file:///data/local.tif" } }
    }))
    .unwrap();
    let href = local_item.asset_href("visual").unwrap();
    assert!(local_item.check_asset_href_remote_policy(&href).is_ok());

    // Remote item referencing a remote asset succeeds.
    let remote_ok = MosaicItem::from_feature(&serde_json::json!({
        "id": "ok",
        "links": [{ "rel": "self", "href": "https://stac.example/collections/c/items/ok" }],
        "assets": { "visual": { "href": "https://cdn.example/ok.tif" } }
    }))
    .unwrap();
    let href = remote_ok.asset_href("visual").unwrap();
    assert!(remote_ok.check_asset_href_remote_policy(&href).is_ok());
}

#[test]
fn ttl_cache_from_config_honors_ttl_capacity_and_disable() {
    let lookup = |pairs: &[(&str, &str)]| {
        let map: std::collections::HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        move |k: &str| map.get(k).cloned()
    };

    let cfg = PgStacConfig::from_lookup(&lookup(&[
        ("PGHOST", "127.0.0.1"),
        ("TITILER_PGSTAC_CACHE_TTL", "12"),
        ("TITILER_PGSTAC_CACHE_MAXSIZE", "3"),
    ]))
    .unwrap()
    .unwrap();
    let cache = TtlCache::<String, usize>::from_config(&cfg).expect("cache should be enabled");
    assert_eq!(cache.ttl, Duration::from_secs(12));
    assert_eq!(cache.max_entries, 3);
    cache.put("k1".into(), 1);
    cache.put("k2".into(), 2);
    cache.put("k3".into(), 3);
    assert_eq!(cache.len(), 3);
    assert_eq!(cache.get("k1"), Some(1));
    // Inserting past capacity evicts/clears and stays bounded.
    cache.put("k4".into(), 4);
    assert!(cache.len() <= 3);
    assert_eq!(cache.get("k4"), Some(4));

    // Disabled via flag, zero TTL, or zero capacity produces None.
    let mut disabled = cfg.clone();
    disabled.cache_disabled = true;
    assert!(TtlCache::<String, usize>::from_config(&disabled).is_none());

    let mut zero_ttl = cfg.clone();
    zero_ttl.cache_ttl_secs = 0;
    assert!(TtlCache::<String, usize>::from_config(&zero_ttl).is_none());

    let mut zero_cap = cfg.clone();
    zero_cap.cache_max_entries = 0;
    assert!(TtlCache::<String, usize>::from_config(&zero_cap).is_none());

    // PgStac::new wires cache settings from PgStacConfig directly.
    let pg_enabled = PgStac::new(cfg).unwrap();
    let enabled_caches = pg_enabled
        .cache_snapshot()
        .expect("caches should be enabled");
    assert_eq!(enabled_caches.items.ttl, Duration::from_secs(12));
    assert_eq!(enabled_caches.items.max_entries, 3);

    let pg_disabled = PgStac::new(disabled).unwrap();
    assert!(pg_disabled.cache_snapshot().is_none());
}

#[test]
fn pgstac_error_kind_classifies_every_variant() {
    assert_eq!(
        PgStacError::Config("invalid connection string".into()).kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        PgStacError::Unavailable("pool closed".into()).kind(),
        ErrorKind::Upstream
    );
    let db_err = "port=notanumber"
        .parse::<tokio_postgres::Config>()
        .unwrap_err();
    assert_eq!(PgStacError::Db(db_err).kind(), ErrorKind::Upstream);
    assert_eq!(PgStacError::ReadOnly.kind(), ErrorKind::Forbidden);
    assert_eq!(
        PgStacError::Shape("missing column".into()).kind(),
        ErrorKind::Corrupt
    );
    assert_eq!(
        PgStacError::ForbiddenLocalAsset("file:///etc/passwd".into()).kind(),
        ErrorKind::Forbidden
    );
}

#[test]
fn classify_sql_state_maps_postgres_codes() {
    use tokio_postgres::error::SqlState;

    assert_eq!(
        classify_sql_state(&SqlState::QUERY_CANCELED),
        ErrorKind::Timeout
    );
    assert_eq!(
        classify_sql_state(&SqlState::INSUFFICIENT_PRIVILEGE),
        ErrorKind::Forbidden
    );
    assert_eq!(
        classify_sql_state(&SqlState::INVALID_AUTHORIZATION_SPECIFICATION),
        ErrorKind::Forbidden
    );
    assert_eq!(
        classify_sql_state(&SqlState::INVALID_PASSWORD),
        ErrorKind::Forbidden
    );
    assert_eq!(
        classify_sql_state(&SqlState::INVALID_TEXT_REPRESENTATION),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        classify_sql_state(&SqlState::SYNTAX_ERROR),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        classify_sql_state(&SqlState::UNDEFINED_COLUMN),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        classify_sql_state(&SqlState::CONNECTION_FAILURE),
        ErrorKind::Upstream
    );
    assert_eq!(
        classify_sql_state(&SqlState::INTERNAL_ERROR),
        ErrorKind::Upstream
    );
}

#[test]
fn is_remote_uri_accepts_remote_schemes_case_insensitively_and_rejects_local_or_disallowed() {
    for remote in [
        "http://example.test/a.tif",
        "https://example.test/a.tif",
        "HTTP://example.test/a.tif",
        "Https://example.test/a.tif",
        "HTTPS://example.test/a.tif",
        "  https://example.test/trimmed.tif  ",
        "s3://bucket/key.tif",
        "S3://bucket/key.tif",
        "gs://bucket/key.tif",
        "GS://bucket/key.tif",
        "az://container/blob.tif",
        "AZ://container/blob.tif",
        "abfs://container/blob.tif",
        "abfss://container/blob.tif",
        "/vsicurl/http://example.test/a.tif",
        "/vsicurl/https://example.test/a.tif",
        "/vsicurl/HTTP://example.test/a.tif",
        "/vsicurl/Https://example.test/a.tif",
        "/vsis3/bucket/key.tif",
        "/vsigs/bucket/key.tif",
        "/vsiaz/container/blob.tif",
    ] {
        assert!(is_remote_uri(remote), "expected remote: {remote:?}");
    }

    for non_remote in [
        "",
        "   ",
        "relative/path.tif",
        "./local.tif",
        "../parent.tif",
        "/etc/passwd",
        "file:///etc/passwd",
        "FILE:///etc/passwd",
        "ftp://example.test/a.tif",
        "FTP://example.test/a.tif",
        "data:image/png;base64,AAAA",
        "/vsicurl/ftp://example.test/a.tif",
        "/vsicurl//etc/passwd",
        "/vsizip//tmp/archive.zip/a.tif",
        "/vsimem/a.tif",
    ] {
        assert!(
            !is_remote_uri(non_remote),
            "expected non-remote: {non_remote:?}"
        );
    }
}

#[test]
fn mosaic_item_asset_href_and_remote_policy_edge_cases() {
    // Without self_href: absolute URLs, /vsi*, and root paths work; relative paths return None.
    let mut item = MosaicItem {
        id: "item-1".into(),
        collection: None,
        bbox: None,
        assets: BTreeMap::from([
            (
                "https".into(),
                serde_json::json!({ "href": "https://cdn.test/a.tif" }),
            ),
            (
                "vsi".into(),
                serde_json::json!({ "href": "/vsis3/b/k.tif" }),
            ),
            (
                "file".into(),
                serde_json::json!({ "href": "file:///data/a.tif" }),
            ),
            (
                "root_local".into(),
                serde_json::json!({ "href": "/data/a.tif" }),
            ),
            (
                "rel_dot".into(),
                serde_json::json!({ "href": "./sub/a.tif" }),
            ),
            (
                "rel_plain".into(),
                serde_json::json!({ "href": "sub/a.tif" }),
            ),
            (
                "no_href".into(),
                serde_json::json!({ "type": "image/tiff" }),
            ),
            ("non_str_href".into(), serde_json::json!({ "href": 123 })),
        ]),
        self_href: None,
    };
    assert_eq!(
        item.asset_href("https").as_deref(),
        Some("https://cdn.test/a.tif")
    );
    assert_eq!(item.asset_href("vsi").as_deref(), Some("/vsis3/b/k.tif"));
    assert_eq!(
        item.asset_href("file").as_deref(),
        Some("file:///data/a.tif")
    );
    assert_eq!(
        item.asset_href("root_local").as_deref(),
        Some("/data/a.tif")
    );
    assert_eq!(item.asset_href("rel_dot"), None);
    assert_eq!(item.asset_href("rel_plain"), None);
    assert_eq!(item.asset_href("no_href"), None);
    assert_eq!(item.asset_href("non_str_href"), None);
    // No self_href => local policy allows local paths.
    assert!(item.check_asset_href_remote_policy("/data/a.tif").is_ok());
    assert!(
        item.check_asset_href_remote_policy("file:///data/a.tif")
            .is_ok()
    );

    // With remote self_href carrying query + fragment: stripped before resolving relative paths.
    item.self_href = Some("https://stac.test/col/items/item-1.json?token=abc#frag".into());
    assert_eq!(
        item.asset_href("rel_dot").as_deref(),
        Some("https://stac.test/col/items/sub/a.tif")
    );
    assert_eq!(
        item.asset_href("rel_plain").as_deref(),
        Some("https://stac.test/col/items/sub/a.tif")
    );
    assert_eq!(
        item.asset_href("root_local").as_deref(),
        Some("https://stac.test/data/a.tif")
    );

    // Origin-only self_href (no path slash after host) still resolves root-relative href.
    let mut origin_only = item.clone();
    origin_only.self_href = Some("https://stac.test".into());
    assert_eq!(
        origin_only.asset_href("root_local").as_deref(),
        Some("https://stac.test/data/a.tif")
    );

    // Remote policy rejects local, file://, and disallowed schemes when self_href is remote.
    for forbidden in [
        "file:///etc/passwd",
        "FILE:///etc/passwd",
        "/etc/passwd",
        "./local.tif",
        "ftp://example.test/a.tif",
    ] {
        let err = item.check_asset_href_remote_policy(forbidden).unwrap_err();
        assert!(matches!(err, PgStacError::ForbiddenLocalAsset(ref h) if h == forbidden));
        assert_eq!(err.kind(), ErrorKind::Forbidden);
    }
    // Remote policy allows supported remote hrefs (case-insensitive schemes).
    for allowed in [
        "https://cdn.test/a.tif",
        "HTTPS://cdn.test/a.tif",
        "HTTP://cdn.test/a.tif",
        "s3://bucket/a.tif",
        "S3://bucket/a.tif",
        "/vsicurl/https://cdn.test/a.tif",
        "/vsis3/bucket/a.tif",
    ] {
        assert!(
            item.check_asset_href_remote_policy(allowed).is_ok(),
            "{allowed}"
        );
    }

    // Local self_href (file://) does NOT trigger remote policy rejection.
    let mut local_self = item;
    local_self.self_href = Some("file:///catalog/items/item-1.json".into());
    assert!(
        local_self
            .check_asset_href_remote_policy("file:///data/a.tif")
            .is_ok()
    );
    assert!(
        local_self
            .check_asset_href_remote_policy("/data/a.tif")
            .is_ok()
    );
}

#[test]
fn mosaic_item_from_feature_links_bbox_and_to_json_edge_cases() {
    // Non-string id -> None.
    assert!(MosaicItem::from_feature(&serde_json::json!({ "id": 42 })).is_none());

    // Relative self link is ignored; non-self links are ignored; optional fields omitted in to_json.
    let item = MosaicItem::from_feature(&serde_json::json!({
        "id": "minimal",
        "bbox": [1.0, 2.0, "bad", 4.0],
        "links": [
            { "rel": "collection", "href": "https://stac.test/col" },
            { "rel": "self", "href": "./items/minimal.json" }
        ]
    }))
    .unwrap();
    assert_eq!(item.collection, None);
    assert_eq!(item.bbox, None);
    assert_eq!(item.self_href, None);
    assert!(item.assets.is_empty());
    let j = item.to_json();
    assert_eq!(j["id"], "minimal");
    assert!(j.get("bbox").is_none());
    assert!(j.get("collection").is_none());
    assert_eq!(j["assets"], serde_json::json!({}));

    // Absolute self link is captured.
    let with_self = MosaicItem::from_feature(&serde_json::json!({
        "id": "abs",
        "links": [
            { "rel": "parent", "href": "https://stac.test/col" },
            { "rel": "self", "href": "s3://bucket/items/abs.json" }
        ]
    }))
    .unwrap();
    assert_eq!(
        with_self.self_href.as_deref(),
        Some("s3://bucket/items/abs.json")
    );
}

#[test]
fn sample_grid_for_image_and_jsonb_key_order_edge_cases() {
    // Zero dimensions return None.
    assert!(SampleGrid::for_image(0, 256, true).is_none());
    assert!(SampleGrid::for_image(256, 0, false).is_none());
    assert!(SampleGrid::for_image(0, 0, true).is_none());

    // Oversampling factor thresholds: 5x (<=819), 3x (<=1365), 1x (<=4096), None (>4096).
    assert_eq!(
        SampleGrid::for_image(1, 1, false),
        Some(SampleGrid {
            cols: 5,
            rows: 5,
            mercator_rows: false
        })
    );
    assert_eq!(
        SampleGrid::for_image(819, 100, true),
        Some(SampleGrid {
            cols: 4095,
            rows: 500,
            mercator_rows: true
        })
    );
    assert_eq!(
        SampleGrid::for_image(820, 100, true),
        Some(SampleGrid {
            cols: 2460,
            rows: 300,
            mercator_rows: true
        })
    );
    assert_eq!(
        SampleGrid::for_image(1365, 200, false),
        Some(SampleGrid {
            cols: 4095,
            rows: 600,
            mercator_rows: false
        })
    );
    assert_eq!(
        SampleGrid::for_image(1366, 200, false),
        Some(SampleGrid {
            cols: 1366,
            rows: 200,
            mercator_rows: false
        })
    );
    assert_eq!(
        SampleGrid::for_image(SampleGrid::MAX_SIDE, SampleGrid::MAX_SIDE, true),
        Some(SampleGrid {
            cols: SampleGrid::MAX_SIDE,
            rows: SampleGrid::MAX_SIDE,
            mercator_rows: true,
        })
    );
    assert!(SampleGrid::for_image(SampleGrid::MAX_SIDE + 1, 256, true).is_none());
    assert!(SampleGrid::for_image(256, SampleGrid::MAX_SIDE + 1, false).is_none());

    // jsonb_key_order edge cases: empty, single, equal-length bytewise, UTF-8 byte length, duplicates.
    let mut empty: Vec<String> = Vec::new();
    jsonb_key_order(&mut empty);
    assert!(empty.is_empty());

    let mut single = vec!["only".to_string()];
    jsonb_key_order(&mut single);
    assert_eq!(single, ["only"]);

    let mut mixed: Vec<String> = ["b", "a", "B", "aa", "a", "é", "zz"]
        .into_iter()
        .map(str::to_string)
        .collect();
    jsonb_key_order(&mut mixed);
    // Byte lengths: "B"(1), "a"(1), "a"(1), "b"(1), "aa"(2), "zz"(2), "é"(2 bytes: 0xC3 0xA9 > 'z'=0x7A)
    assert_eq!(mixed, ["B", "a", "a", "b", "aa", "zz", "é"]);
}

#[test]
fn search_types_stats_debug_and_server_message() {
    let ord = SearchOrder {
        field: SearchField::Metadata("name".into()),
        descending: true,
    };
    assert_eq!(ord.clone(), ord);
    assert_eq!(Lookup::default(), Lookup::Configured);

    let stats = PgStacStats {
        pool_size: 4,
        pool_available: 3,
        pool_waiting: 1,
        cache_items: 2,
        cache_searches: 3,
        cache_collections: 5,
        cache_item_docs: 7,
        cache_plans: 11,
        cache_partitions: 2,
    };
    assert_eq!(stats.total_cache_entries(), 30);

    let cfg = PgStacConfig::from_lookup(&|k| match k {
        "PGHOST" => Some("127.0.0.1".into()),
        "PGPASSWORD" => Some("never-logged-pw".into()),
        _ => None,
    })
    .unwrap()
    .unwrap();
    let client = PgStac::new(cfg).unwrap();
    let dbg = format!("{client:?}");
    assert!(dbg.contains("PgStac"), "{dbg}");
    assert!(!dbg.contains("never-logged-pw"), "{dbg}");
    assert_eq!(client.stats().total_cache_entries(), 0);
    client.clear_caches();
    assert_eq!(client.stats().total_cache_entries(), 0);

    // server_message is None for non-server errors.
    assert_eq!(PgStacError::ReadOnly.server_message(), None);
    assert_eq!(PgStacError::Config("x".into()).server_message(), None);
    assert_eq!(PgStacError::Unavailable("x".into()).server_message(), None);
    assert_eq!(PgStacError::Shape("x".into()).server_message(), None);
    assert_eq!(
        PgStacError::ForbiddenLocalAsset("x".into()).server_message(),
        None
    );
    let parse_err = "port=bad".parse::<tokio_postgres::Config>().unwrap_err();
    assert_eq!(PgStacError::Db(parse_err).server_message(), None);
}

#[tokio::test]
async fn issue_1704_ttl_cache_epoch_gates_singleflight_and_direct_fills_across_clear() {
    let pg = offline_pg();

    // 1. Singleflight path: pause loader A on pre-clear snapshot, clear_caches(), run B on
    //    post-clear snapshot, release A last. Fresh snapshot must see B, never stale A.
    let snap_a = pg.cache_snapshot().unwrap();
    let a_started = Arc::new(tokio::sync::Notify::new());
    let release_a = Arc::new(tokio::sync::Notify::new());

    let c_a = Arc::clone(&snap_a);
    let s_a = Arc::clone(&a_started);
    let r_a = Arc::clone(&release_a);
    let task_a = tokio::spawn(async move {
        c_a.collections
            .get_or_try_init("k".into(), || {
                let s = Arc::clone(&s_a);
                let r = Arc::clone(&r_a);
                async move {
                    s.notify_one();
                    r.notified().await;
                    Ok(Arc::new(serde_json::json!("A")))
                }
            })
            .await
            .unwrap()
    });

    a_started.notified().await;
    // Swapping CacheSet isolates A's in-flight slot and publishes an empty fresh set.
    pg.clear_caches();
    let snap_b = pg.cache_snapshot().unwrap();

    // Post-clear loader B must NOT coalesce onto A and must publish B into snap_b.
    let b_res = snap_b
        .collections
        .get_or_try_init("k".into(), || async {
            Ok(Arc::new(serde_json::json!("B")))
        })
        .await
        .unwrap();
    assert_eq!(*b_res, serde_json::json!("B"));
    assert_eq!(
        snap_b.collections.get("k").as_deref(),
        Some(&serde_json::json!("B"))
    );

    // Release pre-clear loader A last: A completes for its own caller, but cannot overwrite B.
    release_a.notify_one();
    assert_eq!(*task_a.await.unwrap(), serde_json::json!("A"));
    assert_eq!(
        snap_b.collections.get("k").as_deref(),
        Some(&serde_json::json!("B"))
    );

    // 2. Direct fill path: hold snapshot A, clear_caches(), publish through A, verify fresh
    //    snapshot B does not observe A's write.
    let direct_a = pg.cache_snapshot().unwrap();
    pg.clear_caches();
    let direct_b = pg.cache_snapshot().unwrap();
    direct_a
        .collections
        .put("direct".into(), Arc::new(serde_json::json!("A")));
    assert!(direct_b.collections.get("direct").is_none());
}

#[test]
fn issue_1704_typed_search_and_item_cache_namespaces_cannot_collide() {
    let pg = offline_pg();
    let caches = pg.cache_snapshot().unwrap();
    let searches = &caches.searches;
    let items = &caches.items;

    let rec_a = Arc::new(SearchRecord {
        hash: "compiled-hash".into(),
        search: serde_json::json!({ "collections": ["col-a"] }),
        where_clause: None,
        orderby: None,
        lastused: None,
        usecount: None,
        metadata: serde_json::json!({ "bounds": [-10.0, -10.0, 10.0, 10.0] }),
    });

    // 1. Lookup of "compile|k" as registered hash gives the same result (None) before and
    //    after warming compiled key "k".
    let reg_key = SearchCacheKey::RegisteredHash("compile|k".into());
    assert!(searches.get(&reg_key).is_none());

    let comp_key = SearchCacheKey::Compiled {
        key: "k".into(),
        canonical_search: canonical_json(&rec_a.search),
        canonical_metadata: canonical_json(&rec_a.metadata),
    };
    searches.put(comp_key.clone(), Arc::clone(&rec_a));
    assert_eq!(searches.get(&comp_key).as_deref(), Some(rec_a.as_ref()));
    assert!(
        searches.get(&reg_key).is_none(),
        "warming compiled key `k` must not populate registered hash `compile|k`"
    );

    // 2. Changing only metadata (e.g. bounds or render defaults) with the same caller key
    //    produces a distinct compiled SearchCacheKey.
    let meta_changed = serde_json::json!({ "bounds": [-20.0, -20.0, 20.0, 20.0] });
    let comp_key_bounds_changed = SearchCacheKey::Compiled {
        key: "k".into(),
        canonical_search: canonical_json(&rec_a.search),
        canonical_metadata: canonical_json(&meta_changed),
    };
    assert_ne!(comp_key, comp_key_bounds_changed);
    assert!(searches.get(&comp_key_bounds_changed).is_none());

    // 3. items_for_pixels (RegisteredPixels) and items_for_search_pixels (CompiledPixels)
    //    with identical hash, limits, grid, assets, and geometry cannot collide.
    let geom = serde_json::json!({
        "type": "Polygon",
        "coordinates": [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]]
    });
    let limits = SearchLimits::default();
    let grid = SampleGrid::for_image(256, 256, true);
    let assets = vec!["visual".to_string()];

    let same_hash_rec = SearchRecord {
        hash: "same-hash".into(),
        search: serde_json::json!({ "collections": ["col-a"] }),
        where_clause: Some("collection = 'col-a'".into()),
        orderby: Some("datetime DESC, id DESC".into()),
        lastused: None,
        usecount: None,
        metadata: serde_json::json!({}),
    };
    let reg_pixels_key = ItemCacheKey::for_registered(
        ItemCacheNamespace::RegisteredPixels,
        "same-hash",
        limits,
        grid,
        &assets,
        &geom,
    );
    let comp_pixels_key = ItemCacheKey::for_compiled(
        ItemCacheNamespace::CompiledPixels,
        &same_hash_rec,
        limits,
        grid,
        &assets,
        &geom,
    );
    assert_ne!(reg_pixels_key, comp_pixels_key);

    let reg_items = Arc::new(vec![MosaicItem {
        id: "from-registered".into(),
        collection: None,
        bbox: None,
        assets: Default::default(),
        self_href: None,
    }]);
    let comp_items = Arc::new(vec![MosaicItem {
        id: "from-compiled".into(),
        collection: None,
        bbox: None,
        assets: Default::default(),
        self_href: None,
    }]);
    items.put(reg_pixels_key.clone(), Arc::clone(&reg_items));
    items.put(comp_pixels_key.clone(), Arc::clone(&comp_items));
    assert_eq!(items.get(&reg_pixels_key).unwrap()[0].id, "from-registered");
    assert_eq!(items.get(&comp_pixels_key).unwrap()[0].id, "from-compiled");

    // RegisteredGeometry and CompiledGeometry also stay disjoint even with a "ref|" prefix.
    let reg_geom_key = ItemCacheKey::for_registered(
        ItemCacheNamespace::RegisteredGeometry,
        "ref|same-hash",
        limits,
        None,
        &[],
        &geom,
    );
    let comp_geom_key = ItemCacheKey::for_compiled(
        ItemCacheNamespace::CompiledGeometry,
        &same_hash_rec,
        limits,
        None,
        &[],
        &geom,
    );
    assert_ne!(reg_geom_key, comp_geom_key);
}

#[test]
fn issue_1704_w2_compiled_item_cache_keys_include_where_clause_and_orderby() {
    let pg = offline_pg();
    let caches = pg.cache_snapshot().unwrap();
    let items = &caches.items;

    let geom = serde_json::json!({
        "type": "Polygon",
        "coordinates": [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]]
    });
    let limits = SearchLimits::default();
    let grid = SampleGrid::for_image(256, 256, true);
    let assets = vec!["visual".to_string()];

    let rec_desc = SearchRecord {
        hash: "shared-hash".into(),
        search: serde_json::json!({ "collections": ["col-a"] }),
        where_clause: Some("collection = 'col-a'".into()),
        orderby: Some("datetime DESC, id DESC".into()),
        lastused: None,
        usecount: None,
        metadata: serde_json::json!({}),
    };
    let rec_asc = SearchRecord {
        orderby: Some("datetime ASC, id ASC".into()),
        ..rec_desc.clone()
    };
    let rec_other_where = SearchRecord {
        where_clause: Some("collection = 'col-b'".into()),
        ..rec_desc.clone()
    };

    // CompiledGeometry: same hash with different orderby or where_clause produce distinct keys.
    let geom_desc = ItemCacheKey::for_compiled(
        ItemCacheNamespace::CompiledGeometry,
        &rec_desc,
        limits,
        None,
        &[],
        &geom,
    );
    let geom_asc = ItemCacheKey::for_compiled(
        ItemCacheNamespace::CompiledGeometry,
        &rec_asc,
        limits,
        None,
        &[],
        &geom,
    );
    let geom_where = ItemCacheKey::for_compiled(
        ItemCacheNamespace::CompiledGeometry,
        &rec_other_where,
        limits,
        None,
        &[],
        &geom,
    );
    assert_ne!(geom_desc, geom_asc);
    assert_ne!(geom_desc, geom_where);
    assert_ne!(geom_asc, geom_where);

    // CompiledPixels: same hash with different orderby or where_clause produce distinct keys.
    let pix_desc = ItemCacheKey::for_compiled(
        ItemCacheNamespace::CompiledPixels,
        &rec_desc,
        limits,
        grid,
        &assets,
        &geom,
    );
    let pix_asc = ItemCacheKey::for_compiled(
        ItemCacheNamespace::CompiledPixels,
        &rec_asc,
        limits,
        grid,
        &assets,
        &geom,
    );
    let pix_where = ItemCacheKey::for_compiled(
        ItemCacheNamespace::CompiledPixels,
        &rec_other_where,
        limits,
        grid,
        &assets,
        &geom,
    );
    assert_ne!(pix_desc, pix_asc);
    assert_ne!(pix_desc, pix_where);
    assert_ne!(pix_asc, pix_where);

    let make_rows = |ids: &[&str]| {
        Arc::new(
            ids.iter()
                .map(|id| MosaicItem {
                    id: (*id).into(),
                    collection: None,
                    bbox: None,
                    assets: Default::default(),
                    self_href: None,
                })
                .collect::<Vec<_>>(),
        )
    };

    items.put(geom_desc.clone(), make_rows(&["new", "old"]));
    items.put(geom_asc.clone(), make_rows(&["old", "new"]));
    items.put(geom_where.clone(), make_rows(&["col-b-1"]));
    assert_eq!(
        items
            .get(&geom_desc)
            .unwrap()
            .iter()
            .map(|i| i.id.as_str())
            .collect::<Vec<_>>(),
        vec!["new", "old"]
    );
    assert_eq!(
        items
            .get(&geom_asc)
            .unwrap()
            .iter()
            .map(|i| i.id.as_str())
            .collect::<Vec<_>>(),
        vec!["old", "new"]
    );
    assert_eq!(
        items
            .get(&geom_where)
            .unwrap()
            .iter()
            .map(|i| i.id.as_str())
            .collect::<Vec<_>>(),
        vec!["col-b-1"]
    );

    items.put(pix_desc.clone(), make_rows(&["p-new", "p-old"]));
    items.put(pix_asc.clone(), make_rows(&["p-old", "p-new"]));
    items.put(pix_where.clone(), make_rows(&["p-col-b-1"]));
    assert_eq!(
        items
            .get(&pix_desc)
            .unwrap()
            .iter()
            .map(|i| i.id.as_str())
            .collect::<Vec<_>>(),
        vec!["p-new", "p-old"]
    );
    assert_eq!(
        items
            .get(&pix_asc)
            .unwrap()
            .iter()
            .map(|i| i.id.as_str())
            .collect::<Vec<_>>(),
        vec!["p-old", "p-new"]
    );
    assert_eq!(
        items
            .get(&pix_where)
            .unwrap()
            .iter()
            .map(|i| i.id.as_str())
            .collect::<Vec<_>>(),
        vec!["p-col-b-1"]
    );
}

#[tokio::test]
async fn issue_1704_lean_checked_recovers_from_transient_sql_errors_and_latches_permanent() {
    use tokio_postgres::error::SqlState;

    // 1. Transient server & transport errors must NOT permanently latch lean_checked = false.
    let pg = offline_pg();
    for transient in [
        SqlState::QUERY_CANCELED,
        SqlState::ADMIN_SHUTDOWN,
        SqlState::CRASH_SHUTDOWN,
        SqlState::CANNOT_CONNECT_NOW,
        SqlState::T_R_SERIALIZATION_FAILURE,
        SqlState::T_R_DEADLOCK_DETECTED,
        SqlState::TOO_MANY_CONNECTIONS,
        SqlState::CONNECTION_FAILURE,
    ] {
        assert!(
            !lean_version_sql_state_is_permanent(&transient),
            "{transient:?}"
        );
        assert!(
            !pg.apply_lean_version_probe(Err(LeanProbeFailure::SqlState(&transient)))
                .await
        );
        assert_eq!(
            pg.lean_checked.get(),
            None,
            "{transient:?} must not latch lean_checked"
        );
    }
    assert!(
        !pg.apply_lean_version_probe(Err(LeanProbeFailure::Transient))
            .await
    );
    assert_eq!(pg.lean_checked.get(), None);

    // Once the transient failure clears, a valid pgSTAC version enables and latches lean path.
    assert!(pg.apply_lean_version_probe(Ok("0.10.0")).await);
    assert_eq!(pg.lean_checked.get(), Some(&true));

    // 2. Permanent server errors (missing function/object/schema, insufficient privilege, etc.)
    // MUST latch false.
    for permanent in [
        SqlState::INSUFFICIENT_PRIVILEGE,
        SqlState::UNDEFINED_FUNCTION,
        SqlState::UNDEFINED_TABLE,
        SqlState::UNDEFINED_COLUMN,
        SqlState::UNDEFINED_OBJECT,
        SqlState::INVALID_SCHEMA_NAME,
    ] {
        assert!(
            lean_version_sql_state_is_permanent(&permanent),
            "{permanent:?}"
        );
        let pg_perm = offline_pg();
        assert!(
            !pg_perm
                .apply_lean_version_probe(Err(LeanProbeFailure::SqlState(&permanent)))
                .await
        );
        assert_eq!(
            pg_perm.lean_checked.get(),
            Some(&false),
            "{permanent:?} must permanently latch lean_checked = false"
        );
        // Subsequent probe stays latched false.
        assert!(!pg_perm.apply_lean_version_probe(Ok("0.10.0")).await);
    }

    // Shape error also latches false.
    let pg_shape = offline_pg();
    assert!(
        !pg_shape
            .apply_lean_version_probe(Err(LeanProbeFailure::Shape))
            .await
    );
    assert_eq!(pg_shape.lean_checked.get(), Some(&false));
}

#[test]
fn issue_1704_asset_href_resolves_host_only_nested_root_object_store_and_local_bases() {
    let make = |self_href: Option<&str>, href: &str| MosaicItem {
        id: "i1".into(),
        collection: None,
        bbox: None,
        assets: BTreeMap::from([("a".into(), serde_json::json!({ "href": href }))]),
        self_href: self_href.map(str::to_string),
    };

    // 1. Host-only HTTP(S) URL: must NOT corrupt into "https://tile.tif".
    assert_eq!(
        make(Some("https://catalog.example"), "tile.tif")
            .asset_href("a")
            .as_deref(),
        Some("https://catalog.example/tile.tif")
    );
    assert_eq!(
        make(Some("https://catalog.example"), "./sub/tile.tif")
            .asset_href("a")
            .as_deref(),
        Some("https://catalog.example/sub/tile.tif")
    );
    assert_eq!(
        make(Some("https://catalog.example/"), "tile.tif")
            .asset_href("a")
            .as_deref(),
        Some("https://catalog.example/tile.tif")
    );

    // 2. Nested HTTP(S) URL with ../ and query/fragment preservation.
    assert_eq!(
        make(
            Some("https://catalog.example/a/b/item.json?sig=old"),
            "../c/tile.tif?v=2#f"
        )
        .asset_href("a")
        .as_deref(),
        Some("https://catalog.example/a/c/tile.tif?v=2#f")
    );
    assert_eq!(
        make(
            Some("https://catalog.example/a/item.json"),
            "../../../../tile.tif"
        )
        .asset_href("a")
        .as_deref(),
        Some("https://catalog.example/tile.tif")
    );

    // 3. Root-relative href against HTTP(S) base.
    assert_eq!(
        make(
            Some("https://catalog.example/a/b/item.json"),
            "/x/y/../z.tif"
        )
        .asset_href("a")
        .as_deref(),
        Some("https://catalog.example/x/z.tif")
    );

    // 4. Object-store URIs (s3://, gs://, az://): nested, bucket-only, ../, and root-relative.
    assert_eq!(
        make(Some("s3://bucket/dir/sub/item.json"), "../tile.tif")
            .asset_href("a")
            .as_deref(),
        Some("s3://bucket/dir/tile.tif")
    );
    assert_eq!(
        make(Some("s3://bucket"), "tile.tif")
            .asset_href("a")
            .as_deref(),
        Some("s3://bucket/tile.tif")
    );
    assert_eq!(
        make(Some("gs://bucket/prefix/item.json"), "/top/tile.tif")
            .asset_href("a")
            .as_deref(),
        Some("gs://bucket/top/tile.tif")
    );
    assert_eq!(
        make(Some("az://container/a/b/item.json"), "../../c.tif")
            .asset_href("a")
            .as_deref(),
        Some("az://container/c.tif")
    );

    // 5. Local filesystem base (both plain absolute path and file:// URI).
    assert_eq!(
        make(Some("/mnt/stac/col/item.json"), "../data/tile.tif")
            .asset_href("a")
            .as_deref(),
        Some("/mnt/stac/data/tile.tif")
    );
    assert_eq!(
        make(Some("/mnt/stac/col/item.json"), "/abs/tile.tif")
            .asset_href("a")
            .as_deref(),
        Some("/abs/tile.tif")
    );
    assert_eq!(
        make(Some("file:///mnt/stac/col/item.json"), "../data/tile.tif")
            .asset_href("a")
            .as_deref(),
        Some("file:///mnt/stac/data/tile.tif")
    );
    assert_eq!(
        make(Some("file:///mnt/stac/col/item.json"), "/abs/tile.tif")
            .asset_href("a")
            .as_deref(),
        Some("file:///abs/tile.tif")
    );
}

#[test]
fn issue_1704_w2_malformed_remote_self_link_fails_closed_and_mixed_case_enforces_policy() {
    // 1. Malformed remote `self` links must NOT be discarded as `None` (which would let
    //    the no-base branch accept a root-relative asset like `/etc/passwd` as local).
    for bad_remote in [
        "https:///bad/item.json",
        "HTTP:///bad/item.json",
        "Https://",
        "s3:///missing-bucket/item.json",
        "S3://",
        "/vsicurl/https://example.com/item.json",
    ] {
        let item = MosaicItem::from_feature(&serde_json::json!({
            "id": "malformed-remote",
            "links": [{ "rel": "self", "href": bad_remote }],
            "assets": {
                "root_rel": { "href": "/etc/passwd" },
                "rel": { "href": "tile.tif" },
                "file_abs": { "href": "file:///etc/passwd" }
            }
        }))
        .unwrap();
        assert_eq!(
            item.self_href.as_deref(),
            Some(bad_remote),
            "malformed remote self link must be preserved: {bad_remote}"
        );
        assert!(
            matches!(item.self_href_state(), SelfHrefState::InvalidRemote(_)),
            "expected InvalidRemote for {bad_remote}"
        );
        assert_eq!(
            item.asset_href("root_rel"),
            None,
            "root-relative asset must fail closed on malformed remote self link {bad_remote}"
        );
        assert_eq!(
            item.asset_href("rel"),
            None,
            "relative asset must fail closed on malformed remote self link {bad_remote}"
        );
        assert!(
            matches!(
                item.check_asset_href_remote_policy("/etc/passwd"),
                Err(PgStacError::ForbiddenLocalAsset(_))
            ),
            "malformed remote self link {bad_remote} must reject local path"
        );
        let file_abs = item.asset_href("file_abs").unwrap();
        assert!(
            matches!(
                item.check_asset_href_remote_policy(&file_abs),
                Err(PgStacError::ForbiddenLocalAsset(_))
            ),
            "malformed remote self link {bad_remote} must reject file:// asset"
        );
    }

    // 2. Mixed-case `HTTP://example.com/...` and `Https://example.com/...` use the same
    //    case-insensitive scheme classifier for both base resolution and remote SSRF policy.
    for mixed_base in [
        "HTTP://example.com/stac/col/items/item-1.json",
        "Https://example.com/stac/col/items/item-1.json",
    ] {
        let item = MosaicItem::from_feature(&serde_json::json!({
            "id": "mixed-case",
            "links": [{ "rel": "self", "href": mixed_base }],
            "assets": {
                "root_rel": { "href": "/tiles/1.tif" },
                "rel": { "href": "band.tif" },
                "local_file": { "href": "file:///etc/passwd" }
            }
        }))
        .unwrap();
        let resolved_root = item.asset_href("root_rel").unwrap();
        assert!(
            resolved_root.ends_with("://example.com/tiles/1.tif"),
            "{resolved_root}"
        );
        assert!(item.check_asset_href_remote_policy(&resolved_root).is_ok());

        let resolved_rel = item.asset_href("rel").unwrap();
        assert!(
            resolved_rel.ends_with("://example.com/stac/col/items/band.tif"),
            "{resolved_rel}"
        );
        assert!(item.check_asset_href_remote_policy(&resolved_rel).is_ok());

        assert!(matches!(
            item.check_asset_href_remote_policy("file:///etc/passwd"),
            Err(PgStacError::ForbiddenLocalAsset(_))
        ));
        assert!(matches!(
            item.check_asset_href_remote_policy("/etc/passwd"),
            Err(PgStacError::ForbiddenLocalAsset(_))
        ));
    }
}

#[test]
fn issue_1704_w2_uri_resolution_preserves_empty_segments_and_query_only_refs() {
    let make = |self_href: &str, href: &str| MosaicItem {
        id: "i1".into(),
        collection: None,
        bbox: None,
        assets: BTreeMap::from([("a".into(), serde_json::json!({ "href": href }))]),
        self_href: Some(self_href.into()),
    };

    // Empty path segments are significant (e.g. S3/GCS/HTTP keys with `//`) and must not be dropped.
    assert_eq!(
        make("https://catalog.example/a/b/item.json", "qa//mask.tif")
            .asset_href("a")
            .as_deref(),
        Some("https://catalog.example/a/b/qa//mask.tif")
    );
    assert_eq!(
        make("https://catalog.example/a/b/item.json", "/qa//mask.tif")
            .asset_href("a")
            .as_deref(),
        Some("https://catalog.example/qa//mask.tif")
    );
    assert_eq!(
        make("s3://bucket/a//b/item.json", "qa//mask.tif")
            .asset_href("a")
            .as_deref(),
        Some("s3://bucket/a//b/qa//mask.tif")
    );
    assert_eq!(
        make("/mnt/stac/a/item.json", "qa//mask.tif")
            .asset_href("a")
            .as_deref(),
        Some("/mnt/stac/a/qa//mask.tif")
    );

    // Query-only references (`?token=1`) resolve against the base resource itself (RFC 3986
    // Section 5.2.2), NOT against the enclosing directory.
    assert_eq!(
        make("https://catalog.example/a/b/item.json", "?token=1")
            .asset_href("a")
            .as_deref(),
        Some("https://catalog.example/a/b/item.json?token=1")
    );
    assert_eq!(
        make(
            "https://catalog.example/a/b/item.json?old=0#oldfrag",
            "?token=1"
        )
        .asset_href("a")
        .as_deref(),
        Some("https://catalog.example/a/b/item.json?token=1")
    );
    assert_eq!(
        make("s3://bucket/dir/item.json", "?token=1")
            .asset_href("a")
            .as_deref(),
        Some("s3://bucket/dir/item.json?token=1")
    );
    assert_eq!(
        make("/mnt/stac/col/item.json", "?token=1")
            .asset_href("a")
            .as_deref(),
        Some("/mnt/stac/col/item.json?token=1")
    );
    // Fragment-only reference preserves base path and base query.
    assert_eq!(
        make("https://catalog.example/a/b/item.json?sig=abc", "#band1")
            .asset_href("a")
            .as_deref(),
        Some("https://catalog.example/a/b/item.json?sig=abc#band1")
    );
}

#[tokio::test]
async fn ttl_cache_clear_detaches_inflight_and_blocks_stale_v1_publish_1663() {
    let pg = offline_pg();
    let snap_v1 = pg.cache_snapshot().unwrap();
    let v1_started = Arc::new(tokio::sync::Notify::new());
    let v1_release = Arc::new(tokio::sync::Notify::new());

    let c1 = Arc::clone(&snap_v1);
    let s1 = Arc::clone(&v1_started);
    let r1 = Arc::clone(&v1_release);
    let h_v1 = tokio::spawn(async move {
        c1.collections
            .get_or_try_init_opt("k".into(), move || {
                let s1 = Arc::clone(&s1);
                let r1 = Arc::clone(&r1);
                async move {
                    s1.notify_one();
                    r1.notified().await;
                    Ok(Some(Arc::new(serde_json::json!("v1"))))
                }
            })
            .await
            .unwrap()
    });

    v1_started.notified().await;
    // Pre-clear follower enrolls on v1's flight.
    let c_wait = Arc::clone(&snap_v1);
    let h_wait = tokio::spawn(async move {
        c_wait
            .collections
            .get_or_try_init_opt("k".into(), || async {
                Ok(Some(Arc::new(serde_json::json!("unexpected"))))
            })
            .await
            .unwrap()
    });
    tokio::task::yield_now().await;

    // Swapping CacheSet isolates v1's flight; post-clear v2 must NOT join v1 and publishes v2.
    pg.clear_caches();
    let snap_v2 = pg.cache_snapshot().unwrap();
    let v2 = snap_v2
        .collections
        .get_or_try_init_opt("k".into(), || async {
            Ok(Some(Arc::new(serde_json::json!("v2"))))
        })
        .await
        .unwrap();
    assert_eq!(v2.as_deref(), Some(&serde_json::json!("v2")));

    // Release v1 last: both v1 and its pre-clear waiter receive v1 without hanging,
    // and the post-clear CacheSet value remains v2.
    v1_release.notify_one();
    assert_eq!(
        h_v1.await.unwrap().as_deref(),
        Some(&serde_json::json!("v1"))
    );
    assert_eq!(
        tokio::time::timeout(Duration::from_millis(200), h_wait)
            .await
            .expect("pre-clear waiter must wake")
            .unwrap()
            .as_deref(),
        Some(&serde_json::json!("v1"))
    );
    assert_eq!(
        snap_v2.collections.get("k").as_deref(),
        Some(&serde_json::json!("v2"))
    );
}

#[tokio::test]
async fn cancel_aware_manager_retires_abandoned_connection_and_reuses_clean_one() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::{Context, Poll, Waker};

    #[derive(Default)]
    struct FakeManager {
        created: AtomicUsize,
        recycled: AtomicUsize,
        detached: AtomicUsize,
    }

    impl deadpool::managed::Manager for FakeManager {
        type Type = usize;
        type Error = std::convert::Infallible;

        async fn create(&self) -> Result<usize, Self::Error> {
            Ok(self.created.fetch_add(1, Ordering::Relaxed) + 1)
        }

        async fn recycle(
            &self,
            _obj: &mut usize,
            _metrics: &deadpool::managed::Metrics,
        ) -> deadpool::managed::RecycleResult<Self::Error> {
            self.recycled.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }

        fn detach(&self, _obj: &mut usize) {
            self.detached.fetch_add(1, Ordering::Relaxed);
        }
    }

    let pool: deadpool::managed::Pool<CancelAwareManager<FakeManager>> =
        deadpool::managed::Pool::builder(CancelAwareManager::new(FakeManager::default()))
            .max_size(1)
            .runtime(Runtime::Tokio1)
            .build()
            .unwrap();

    // Simulate a request that checks out conn #1, marks it in-flight, and is dropped
    // mid-await before calling `mark_clean()`.
    let pool_c = pool.clone();
    let mut fut = Box::pin(async move {
        let mut conn = pool_c.get().await.unwrap();
        conn.abandoned = true;
        assert_eq!(**conn, 1);
        std::future::pending::<()>().await;
        conn.mark_clean();
    });
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
    drop(fut);

    // Next borrower must NOT receive conn #1; `CancelAwareManager::recycle` rejects it,
    // invokes `detach` on the inner manager, and opens fresh conn #2.
    {
        let mut conn = pool.get().await.unwrap();
        conn.abandoned = true;
        assert_eq!(**conn, 2);
        assert_eq!(pool.manager().inner.detached.load(Ordering::Relaxed), 1);
        assert_eq!(pool.manager().inner.recycled.load(Ordering::Relaxed), 0);
        conn.mark_clean();
    }

    // Clean checkout returns conn #2 to the pool and reuses it via inner `recycle`.
    {
        let mut conn = pool.get().await.unwrap();
        conn.abandoned = true;
        assert_eq!(**conn, 2);
        assert_eq!(pool.manager().inner.created.load(Ordering::Relaxed), 2);
        assert_eq!(pool.manager().inner.detached.load(Ordering::Relaxed), 1);
        assert_eq!(pool.manager().inner.recycled.load(Ordering::Relaxed), 1);
        // Simulate an ordinary SQL error returning from the query block: `mark_clean()`
        // still runs so the healthy connection is NOT retired on normal errors.
        let res: Result<(), &'static str> = async { Err("bad cql") }.await;
        conn.mark_clean();
        assert!(res.is_err());
    }

    // Next checkout still reuses conn #2 after the ordinary error return.
    {
        let conn = pool.get().await.unwrap();
        assert_eq!(**conn, 2);
        assert_eq!(pool.manager().inner.created.load(Ordering::Relaxed), 2);
        assert_eq!(pool.manager().inner.detached.load(Ordering::Relaxed), 1);
        assert_eq!(pool.manager().inner.recycled.load(Ordering::Relaxed), 2);
    }
}

impl ShareableError for () {
    fn share_for_waiter(&self) -> Self {}
}

impl ShareableError for String {
    fn share_for_waiter(&self) -> Self {
        self.clone()
    }
}

/// A real [`tokio_postgres::Error`] carrying a server error: a fake server answers the
/// startup message with an `ErrorResponse` of `code` and `message`.
async fn server_error(code: &str, message: &str) -> tokio_postgres::Error {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let (stream, mut socket) = tokio::io::duplex(8192);
    let mut body = Vec::new();
    for (field, value) in [(b'S', "ERROR"), (b'C', code), (b'M', message)] {
        body.push(field);
        body.extend_from_slice(value.as_bytes());
        body.push(0);
    }
    body.push(0);
    let server = tokio::spawn(async move {
        let len = socket.read_u32().await.unwrap();
        let mut startup = vec![0; len as usize - 4];
        socket.read_exact(&mut startup).await.unwrap();
        socket.write_u8(b'E').await.unwrap();
        socket.write_u32(body.len() as u32 + 4).await.unwrap();
        socket.write_all(&body).await.unwrap();
        socket.flush().await.unwrap();
    });
    let config: tokio_postgres::Config = "user=u sslmode=disable".parse().unwrap();
    let err = config
        .connect_raw(stream, tokio_postgres::NoTls)
        .await
        .err()
        .expect("the fake server refuses every connection");
    server.await.unwrap();
    err
}

#[tokio::test]
async fn issue_2827_coalesced_waiters_keep_the_leaders_db_error() {
    for (code, message, kind) in [
        (
            "57014",
            "canceling statement due to statement timeout",
            ErrorKind::Timeout,
        ),
        (
            "42501",
            "permission denied for table items",
            ErrorKind::Forbidden,
        ),
        (
            "22P02",
            "invalid input syntax for type json",
            ErrorKind::InvalidInput,
        ),
        (
            "42703",
            "column \"nope\" does not exist",
            ErrorKind::InvalidInput,
        ),
        ("XX000", "internal error", ErrorKind::Upstream),
    ] {
        let cache = Arc::new(
            TtlCache::<String, usize, PgStacError>::new(Duration::from_secs(60), 16).unwrap(),
        );
        let (release, released) = tokio::sync::watch::channel(false);
        let mut callers = Vec::new();
        for _ in 0..8 {
            let cache = Arc::clone(&cache);
            let released = released.clone();
            callers.push(tokio::spawn(async move {
                cache
                    .get_or_try_init("key".into(), || {
                        let mut released = released.clone();
                        async move {
                            released.wait_for(|r| *r).await.unwrap();
                            Err(PgStacError::Db(server_error(code, message).await))
                        }
                    })
                    .await
                    .unwrap_err()
            }));
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
        release.send(true).unwrap();
        let mut errors = Vec::new();
        for caller in callers {
            errors.push(caller.await.unwrap());
        }
        for err in &errors {
            assert_eq!(err.kind(), kind, "{code}: {err:?}");
            assert_eq!(err.server_message(), Some(message), "{code}");
            assert_eq!(err.to_string(), errors[0].to_string(), "{code}");
            let source = std::error::Error::source(err).expect("the Postgres error");
            let db = source
                .downcast_ref::<Arc<tokio_postgres::Error>>()
                .map(AsRef::as_ref)
                .or_else(|| source.downcast_ref::<tokio_postgres::Error>())
                .expect("a tokio_postgres error");
            assert_eq!(db.code().map(|c| c.code()), Some(code));
        }
        // A lone, uncoalesced error reads the same.
        let plain = PgStacError::Db(server_error(code, message).await);
        assert_eq!(plain.kind(), kind);
        assert_eq!(plain.to_string(), errors[0].to_string());
    }
}

#[test]
fn issue_2827_search_pages_end_in_a_hash_tie_breaker() {
    let by = |field, descending| SearchOrder { field, descending };
    assert_eq!(searches_order_by(&[], 0), "ORDER BY hash ASC");
    assert_eq!(
        searches_order_by(&[by(SearchField::LastUsed, true)], 0),
        "ORDER BY lastused DESC, hash ASC"
    );
    assert_eq!(
        searches_order_by(&[by(SearchField::UseCount, false)], 0),
        "ORDER BY usecount ASC, hash ASC"
    );
    // Metadata keys are numbered after the parameters the filter already uses, including
    // a metadata key named "hash", which is not the primary key.
    assert_eq!(
        searches_order_by(
            &[
                by(SearchField::Metadata("name".into()), false),
                by(SearchField::UseCount, true),
                by(SearchField::Metadata("hash".into()), true),
            ],
            2,
        ),
        "ORDER BY metadata->>($3::text) ASC, usecount DESC, metadata->>($4::text) DESC, hash ASC"
    );
}

#[tokio::test]
async fn issue_2955_deployment_faults_are_upstream_and_hide_their_text() {
    for (code, message, kind) in [
        (
            "42P01",
            "relation \"items\" does not exist",
            ErrorKind::Upstream,
        ),
        (
            "42883",
            "function chunker(text) does not exist",
            ErrorKind::Upstream,
        ),
        (
            "42704",
            "type \"pgstac.x\" does not exist",
            ErrorKind::Upstream,
        ),
        (
            "3F000",
            "no schema has been selected to create in",
            ErrorKind::Upstream,
        ),
        (
            "42601",
            "syntax error at or near \"(\"",
            ErrorKind::InvalidInput,
        ),
        (
            "42703",
            "column \"nope\" does not exist",
            ErrorKind::InvalidInput,
        ),
        (
            "22P02",
            "invalid input syntax for type json",
            ErrorKind::InvalidInput,
        ),
        (
            "42501",
            "permission denied for table items",
            ErrorKind::Forbidden,
        ),
        (
            "57014",
            "canceling statement due to statement timeout",
            ErrorKind::Timeout,
        ),
    ] {
        let exposed = (kind != ErrorKind::Upstream).then_some(message);
        for err in [
            PgStacError::Db(server_error(code, message).await),
            PgStacError::SharedDb(Arc::new(server_error(code, message).await)),
        ] {
            assert_eq!(err.kind(), kind, "{code}: {err:?}");
            assert_eq!(err.server_message(), exposed, "{code}");
        }
    }
}

#[test]
fn pool_backend_error_is_unavailable_without_leaking_detail() {
    let e = "port=bad".parse::<tokio_postgres::Config>().unwrap_err();
    let msg = e.to_string();
    let mapped = map_pool_error(deadpool::managed::PoolError::Backend(e));
    match mapped {
        PgStacError::Unavailable(m) => assert!(!m.contains(&msg)),
        other => panic!("expected Unavailable, got {other:?}"),
    }
}

#[test]
fn lean_transport_and_timeout_failures_skip_fallback() {
    let transport = "port=bad".parse::<tokio_postgres::Config>().unwrap_err();
    assert!(!lean_failure_allows_fallback(&PgStacError::Db(transport)));
    assert!(lean_failure_allows_fallback(&PgStacError::Shape(
        "x".into()
    )));
}

#[test]
fn only_missing_readonly_function_allows_registration_after_probe_error() {
    use tokio_postgres::error::SqlState;
    assert!(missing_readonly_function(Some(
        &SqlState::UNDEFINED_FUNCTION
    )));
    for code in [
        None,
        Some(&SqlState::QUERY_CANCELED),
        Some(&SqlState::INSUFFICIENT_PRIVILEGE),
        Some(&SqlState::UNDEFINED_TABLE),
    ] {
        assert!(!missing_readonly_function(code));
    }
}

#[test]
fn integer_and_float_bboxes_reach_pgstac_identically() {
    let wire = |v: serde_json::Value| serde_json::to_string(with_float_bbox(&v).as_ref()).unwrap();
    for (ints, floats) in [
        ("[0,0,1,1]", "[0.0,0.0,1.0,1.0]"),
        ("[-1,-2,0,1,2,5]", "[-1.0,-2.0,0.0,1.0,2.0,5.0]"),
    ] {
        let search = |bbox: &str| serde_json::from_str(&format!(r#"{{"bbox":{bbox}}}"#)).unwrap();
        assert_eq!(wire(search(ints)), format!(r#"{{"bbox":{floats}}}"#));
        assert_eq!(wire(search(floats)), format!(r#"{{"bbox":{floats}}}"#));
    }
    // Anything that is not a list of numbers is pgSTAC's to judge.
    for untouched in [
        serde_json::json!({}),
        serde_json::json!({ "bbox": "0,0,1,1" }),
        serde_json::json!({ "bbox": [0, "a"] }),
        serde_json::json!([1]),
    ] {
        assert_eq!(*with_float_bbox(&untouched), untouched);
    }
}
