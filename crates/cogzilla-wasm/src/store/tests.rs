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
