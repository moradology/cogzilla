use super::*;

#[test]
fn prefix_matching_respects_path_boundaries() {
    let p = normalize_reload_prefix("https://example.test/a.zarr/").unwrap();
    assert_eq!(p, "https://example.test/a.zarr");
    assert!(uri_matches_prefix("https://example.test/a.zarr", &p));
    assert!(uri_matches_prefix(
        "https://example.test/a.zarr/zarr.json",
        &p
    ));
    assert!(uri_matches_prefix(
        "https://example.test/a.zarr/temperature_2m/c/1/0/0?sig=abc",
        &p
    ));
    assert!(uri_matches_prefix(
        "https://example.test/a.zarr?sig=abc",
        &p
    ));
    assert!(!uri_matches_prefix(
        "https://example.test/a.zarr2/temperature_2m/c/1/0/0",
        &p
    ));
    assert!(!uri_matches_prefix(
        "https://example.test/a.zarr_backup/zarr.json",
        &p
    ));

    // Signed base URL normalizes cleanly to its path prefix.
    let p_signed = normalize_reload_prefix("https://example.test/a.zarr?sig=1").unwrap();
    assert_eq!(p_signed, "https://example.test/a.zarr");
}

#[test]
fn prefix_reload_state_handles_rollover_races_and_bounds() {
    let mut state = PrefixReloadState::default();
    let base = "https://example.test/live.zarr";
    let chunk = "https://example.test/live.zarr/temperature_2m/c/1/0/0";

    state.mark_prefix(base);
    let t1 = state
        .check_needs_reload(chunk, chunk)
        .expect("first rollover must require reload");

    // Second rollover arrives before the first fetch completes.
    state.mark_prefix(base);
    // Completing the stale ticket must NOT suppress reload for the newer revision.
    state.mark_revalidated(chunk, &t1);
    let t2 = state
        .check_needs_reload(chunk, chunk)
        .expect("newer revision must still require reload");
    state.mark_revalidated(chunk, &t2);
    assert!(
        state.check_needs_reload(chunk, chunk).is_none(),
        "current revision must stop reloading once revalidated"
    );

    // Prefix count is strictly bounded.
    for i in 0..(MAX_RELOAD_PREFIXES + 16) {
        state.mark_prefix(&format!("https://example.test/store-{i}.zarr"));
    }
    assert!(state.prefixes.len() <= MAX_RELOAD_PREFIXES);
}

#[tokio::test]
async fn wasm_byte_store_reload_once_semantics_and_transient_error_retry() {
    let store = WasmByteStore::new();
    let base = "https://example.test/a.zarr";
    let chunk = format!("{base}/temperature_2m/c/1/0/0");
    let sibling = "https://example.test/a.zarr2/temperature_2m/c/1/0/0".to_string();
    store.insert_remote(&sibling, Bytes::from_static(b"sibling"));

    store.mark_prefix_needs_reload(base);

    // Sibling prefix `a.zarr2` must NOT reload.
    let got = store.get_bytes_capped(&sibling, 1024).await.unwrap();
    assert_eq!(got, Bytes::from_static(b"sibling"));
    assert!(store.reload_uris().is_empty());

    // Missing chunk fails transiently -> must NOT be marked revalidated.
    assert!(store.get_bytes_capped(&chunk, 1024).await.is_err());
    assert_eq!(store.reload_uris(), vec![chunk.clone()]);
    store.clear_reload_uris();

    // Once the object is available, the next fetch STILL reloads once, then caches.
    store.insert_remote(&chunk, Bytes::from_static(b"v2"));
    let got = store.get_bytes_capped(&chunk, 1024).await.unwrap();
    assert_eq!(got, Bytes::from_static(b"v2"));
    assert_eq!(store.reload_uris(), vec![chunk.clone()]);
    store.clear_reload_uris();

    // Subsequent fetch in the same revision returns to normal cached mode.
    let got2 = store.get_bytes_capped(&chunk, 1024).await.unwrap();
    assert_eq!(got2, Bytes::from_static(b"v2"));
    assert!(store.reload_uris().is_empty());

    // Marking the prefix again triggers one more reload.
    store.mark_prefix_needs_reload(base);
    let _ = store.get_bytes_capped(&chunk, 1024).await.unwrap();
    assert_eq!(store.reload_uris(), vec![chunk.clone()]);
    store.clear_reload_uris();

    // `clear_reload_prefixes` clears any pending reload state.
    store.mark_prefix_needs_reload(base);
    store.clear_reload_prefixes();
    let _ = store.get_bytes_capped(&chunk, 1024).await.unwrap();
    assert!(store.reload_uris().is_empty());
}

#[tokio::test]
async fn invalidation_reaches_the_transport_hook_from_every_entry_point_3513() {
    let store = WasmByteStore::new();
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let log = Arc::clone(&seen);
    // Clones made before the hook is installed share it too.
    let early_clone = store.without_prefix_reload();
    store.set_invalidation_hook(Some(Arc::new(move |what: Invalidation<'_>| {
        log.lock().unwrap().push(match what {
            Invalidation::Uri(uri) => format!("uri {uri}"),
            Invalidation::Prefix(prefix) => format!("prefix {prefix}"),
            Invalidation::All => "all".to_string(),
        });
    })));
    let take = || std::mem::take(&mut *seen.lock().unwrap());

    store.invalidate_uri("https://example.test/a.tif?sig=1");
    early_clone.invalidate_source("https://example.test/b.tif");
    store
        .with_cache_reload()
        .invalidate_uri("https://example.test/c.tif");
    assert_eq!(
        take(),
        [
            "uri https://example.test/a.tif?sig=1",
            "uri https://example.test/b.tif",
            "uri https://example.test/c.tif",
        ]
    );

    store.invalidate_all();
    ByteStore::invalidate_all_sources(&store);
    assert_eq!(take(), ["all", "all"]);

    store.mark_prefix_needs_reload("https://example.test/live.zarr/?sig=1");
    assert_eq!(take(), ["prefix https://example.test/live.zarr"]);

    // Reads are not invalidations.
    store.insert_remote("https://example.test/a.tif", Bytes::from_static(b"abcd"));
    let _ = store
        .get_range("https://example.test/a.tif", 0, 4)
        .await
        .unwrap();
    assert!(take().is_empty());

    store.set_invalidation_hook(None);
    store.invalidate_all();
    assert!(take().is_empty());
}

#[test]
fn invalidation_hook_follows_its_transport_3513() {
    let store = WasmByteStore::new();
    let count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let install = || {
        let count = Arc::clone(&count);
        store.set_invalidation_hook(Some(Arc::new(move |_: Invalidation<'_>| {
            count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        })));
    };
    let seen = || count.swap(0, std::sync::atomic::Ordering::Relaxed);

    // `clear_caches()` swaps in this store: same transport, same hook.
    store.set_fetch(Some(FetchFn));
    install();
    let next = store.fresh_with_same_config();
    assert_eq!(next.custom_fetch(), Some(FetchFn));
    next.invalidate_all();
    assert_eq!(seen(), 1);

    // Replacing or clearing the transport drops the old hook and releases its closure.
    for fetch in [Some(FetchFn), None] {
        install();
        store.set_fetch(fetch);
        assert!(store.invalidation_hook().is_none());
        store.invalidate_all();
        assert_eq!(seen(), 0);
    }
    drop(next);
    assert_eq!(Arc::strong_count(&count), 1);
}
