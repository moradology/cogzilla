use super::*;
use cogzilla_io::IoError;

#[test]
fn remote_stac_item_rejects_local_file_asset_and_sidecar() {
    let doc = serde_json::json!({
        "type": "Feature",
        "id": "evil-item",
        "assets": {
            "visual": { "href": "file:///data/private.tif", "type": "image/tiff; application=geotiff" }
        }
    });
    let item = stac_item_from_json(&doc, "https://evil.example/item.json");
    let err = validate_stac_item_hrefs(&item, "https://evil.example/item.json").unwrap_err();
    assert!(
        matches!(err, TilerError::Io(IoError::Forbidden(_))),
        "{err:?}"
    );

    // Same STAC item loaded from a local path is allowed.
    let local_item = stac_item_from_json(&doc, "/data/item.json");
    validate_stac_item_hrefs(&local_item, "/data/item.json").unwrap();

    // Remote STAC item with remote asset + local .rpb sidecar must also be rejected.
    let sidecar_doc = serde_json::json!({
        "type": "Feature",
        "id": "evil-rpb",
        "assets": {
            "visual": { "href": "https://cdn.example/a.tif", "type": "image/tiff; application=geotiff" },
            "rpc": { "href": "file:///etc/passwd" }
        }
    });
    let sidecar_item = stac_item_from_json(&sidecar_doc, "s3://bucket/item.json");
    let err = validate_stac_item_hrefs(&sidecar_item, "s3://bucket/item.json").unwrap_err();
    assert!(
        matches!(err, TilerError::Io(IoError::Forbidden(_))),
        "{err:?}"
    );

    // Remote STAC item with relative asset resolves to remote origin and succeeds.
    let rel_doc = serde_json::json!({
        "type": "Feature",
        "id": "good-item",
        "assets": {
            "visual": { "href": "band.tif", "type": "image/tiff; application=geotiff" }
        }
    });
    let good_item = stac_item_from_json(&rel_doc, "https://cdn.example/items/1.json");
    assert_eq!(
        good_item.asset_href("visual"),
        Some("https://cdn.example/items/band.tif")
    );
    validate_stac_item_hrefs(&good_item, "https://cdn.example/items/1.json").unwrap();
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[tokio::test]
async fn load_stac_item_revalidates_local_file_on_inplace_modification() {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!(
        "cogzilla-stac-reval-{}-{nanos}.json",
        std::process::id()
    ));
    let uri = path.to_str().unwrap();

    let v1 = serde_json::json!({
        "type": "Feature",
        "id": "stac-v1",
        "assets": {
            "visual": { "href": "a.tif", "type": "image/tiff; application=geotiff" }
        }
    });
    std::fs::write(&path, v1.to_string()).unwrap();

    let ctx = TilerContext::new(cogzilla_io::CogStore::new(1024 * 1024), 0);
    let item1 = load_stac_item(&ctx, uri).await.unwrap();
    assert_eq!(item1.id, "stac-v1");
    assert!(item1.asset_href("visual").unwrap().ends_with("a.tif"));
    assert!(
        ctx.catalog_caches.stac_cache.has_validator(uri),
        "cached STAC item must retain a freshness validator"
    );

    let v2 = serde_json::json!({
        "type": "Feature",
        "id": "stac-v2-modified",
        "assets": {
            "visual": { "href": "b_updated.tif", "type": "image/tiff; application=geotiff" }
        }
    });
    std::fs::write(&path, v2.to_string()).unwrap();

    let item2 = load_stac_item(&ctx, uri).await.unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(item2.id, "stac-v2-modified");
    assert!(
        item2
            .asset_href("visual")
            .unwrap()
            .ends_with("b_updated.tif")
    );
}

#[tokio::test]
async fn load_stac_item_with_cache_evicts_lru_without_clearing_warm_entries() {
    let cache = BoundedStacCache::new(4);
    let store = cogzilla_io::MemoryByteStore::new();
    for i in 0..5 {
        let uri = format!("https://example.com/native/{i}.json");
        let doc =
            serde_json::json!({ "type": "Feature", "id": format!("native-{i}"), "assets": {} });
        store.insert(&uri, doc.to_string().into_bytes());
    }

    for i in 0..4 {
        let uri = format!("https://example.com/native/{i}.json");
        let item = load_stac_item_with_cache(&cache, &store, &uri)
            .await
            .unwrap();
        assert_eq!(item.id, format!("native-{i}"));
    }
    assert_eq!(cache.len(), 4);

    // Refresh entry 0 so entry 1 becomes LRU.
    let hit0 = load_stac_item_with_cache(&cache, &store, "https://example.com/native/0.json")
        .await
        .unwrap();
    assert_eq!(hit0.id, "native-0");

    // Loading the 5th entry must evict only entry 1.
    let item4 = load_stac_item_with_cache(&cache, &store, "https://example.com/native/4.json")
        .await
        .unwrap();
    assert_eq!(item4.id, "native-4");
    assert_eq!(cache.len(), 4);
    assert!(cache.contains_key("https://example.com/native/0.json"));
    assert!(!cache.contains_key("https://example.com/native/1.json"));
    assert!(cache.contains_key("https://example.com/native/2.json"));
    assert!(cache.contains_key("https://example.com/native/3.json"));
    assert!(cache.contains_key("https://example.com/native/4.json"));
}

#[test]
fn bounded_stac_cache_evicts_lru_without_clear_all_storm() {
    let cache = BoundedStacCache::new(MAX_STAC_CACHE_ENTRIES);
    for i in 0..MAX_STAC_CACHE_ENTRIES {
        let doc = serde_json::json!({ "type": "Feature", "id": format!("item-{i}"), "assets": {} });
        let uri = format!("https://example.com/items/{i}.json");
        let item = Arc::new(stac_item_from_json(&doc, &uri));
        cache.insert(uri, item);
    }
    assert_eq!(cache.len(), MAX_STAC_CACHE_ENTRIES);

    // Touch item 0 so item 1 becomes least-recently-used.
    let key0 = "https://example.com/items/0.json";
    let key1 = "https://example.com/items/1.json";
    assert_eq!(cache.get(key0).unwrap().id, "item-0");

    // Insert 1025th entry: only item 1 should be evicted, leaving 1024 entries warm.
    let key_new = format!("https://example.com/items/{MAX_STAC_CACHE_ENTRIES}.json");
    let doc_new = serde_json::json!({ "type": "Feature", "id": "item-new", "assets": {} });
    cache.insert(
        key_new.clone(),
        Arc::new(stac_item_from_json(&doc_new, &key_new)),
    );

    assert_eq!(cache.len(), MAX_STAC_CACHE_ENTRIES);
    assert!(
        cache.contains_key(key0),
        "recently accessed item must stay cached"
    );
    assert!(!cache.contains_key(key1), "LRU item must be evicted");
    assert!(
        cache.contains_key(&key_new),
        "newly inserted item must be cached"
    );
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[tokio::test]
async fn stac_cache_and_validators_are_isolated_per_tiler_context_and_cleared_together() {
    let store_a = cogzilla_io::MemoryByteStore::new();
    let store_b = cogzilla_io::MemoryByteStore::new();
    let uri = "https://example.com/isolated/item.json";
    let doc_a = serde_json::json!({ "type": "Feature", "id": "from-ctx-a", "assets": {} });
    let doc_b = serde_json::json!({ "type": "Feature", "id": "from-ctx-b", "assets": {} });
    store_a.insert(uri, doc_a.to_string().into_bytes());
    store_b.insert(uri, doc_b.to_string().into_bytes());

    let ctx_a = TilerContext::new(store_a, 1024 * 1024);
    let ctx_b = TilerContext::new(store_b, 1024 * 1024);

    let a = load_stac_item(&ctx_a, uri).await.unwrap();
    let b = load_stac_item(&ctx_b, uri).await.unwrap();
    assert_eq!(a.id, "from-ctx-a");
    assert_eq!(b.id, "from-ctx-b");
    assert!(ctx_a.catalog_caches.stac_cache.has_validator(uri));
    assert!(ctx_b.catalog_caches.stac_cache.has_validator(uri));

    // Clearing ctx_a must clear its STAC cache and validator without affecting ctx_b.
    ctx_a.catalog_caches.clear();
    assert!(ctx_a.catalog_caches.stac_cache.is_empty());
    assert!(!ctx_a.catalog_caches.stac_cache.has_validator(uri));
    assert_eq!(ctx_b.catalog_caches.stac_cache.len(), 1);
    assert!(ctx_b.catalog_caches.stac_cache.has_validator(uri));
}

#[test]
fn all_assets_excludes_tiff_sidecars() {
    let doc = serde_json::json!({"assets": {
        "red": {"href": "red.TIF?token=1#part"},
        "sidecar": {"href": "red.tif.aux.xml", "roles": ["metadata"]},
        "overview": {"href": "red.tif.ovr"},
        "info": {"href": "info.tiff", "roles": ["metadata"]},
        "aux": {"href": "aux.cog", "roles": ["auxiliary"]},
        "explicit": {"href": "download", "roles": ["metadata"], "type": "image/tiff"}
    }});
    let item = stac_item_from_json(&doc, "/data/item.json");
    assert_eq!(
        select_stac_asset_names(&item, &[":all:".into()], None).unwrap(),
        ["explicit", "red"]
    );
}

#[test]
fn stac_named_band_precedence_and_positions() {
    let names = asset_band_names(
        &serde_json::json!({"bands":[{},{"name":"b04"},{"name":"b08","common_name":"other","eo:common_name":"nir"}],"eo:bands":[{"name":"legacy"}]}),
    );
    assert_eq!(
        resolve_band_names("B", &names, "nir,b04,nir").unwrap(),
        [3, 2, 3]
    );
    for name in ["b08", "other", "legacy", "bogus", ""] {
        assert!(matches!(
            resolve_band_names("B", &names, name),
            Err(TilerError::BadRequest(_))
        ));
    }
}
