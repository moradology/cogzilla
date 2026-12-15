use super::*;

fn mk_resp(data: &[u8], etag: Option<&str>) -> RangeResponse {
    RangeResponse {
        bytes: Bytes::copy_from_slice(data),
        etag: etag.map(str::to_string),
        last_modified: None,
        total_size: Some(10_000),
    }
}

fn mk_resp_full(
    data: &[u8],
    etag: Option<&str>,
    last_modified: Option<&str>,
    total_size: Option<u64>,
) -> RangeResponse {
    RangeResponse {
        bytes: Bytes::copy_from_slice(data),
        etag: etag.map(str::to_string),
        last_modified: last_modified.map(str::to_string),
        total_size,
    }
}

#[test]
fn default_cache_starts_empty_with_16mib_budget() {
    let cache = CompressedRangeCache::default();
    assert_eq!(cache.max_bytes(), DEFAULT_COMPRESSED_RANGE_CACHE_BYTES);
    assert_eq!(cache.used_bytes(), 0);
    assert_eq!(cache.hits(), 0);
    assert_eq!(cache.evictions(), 0);
    assert_eq!(cache.invalidations(), 0);
}

#[test]
fn covering_subrange_slice_returns_exact_bytes() {
    let mut cache = CompressedRangeCache::new(1024);
    let span: Vec<u8> = (0..100u8).collect();
    cache.insert("https://ex/a.tif", 500, &mk_resp(&span, Some("\"v1\"")));

    let sub = cache
        .get(
            "https://ex/a.tif",
            520,
            10,
            Some(&RemoteValidator {
                etag: Some("\"v1\"".into()),
                last_modified: None,
            }),
        )
        .expect("subrange hit");
    assert_eq!(&sub.bytes[..], &span[20..30]);
    assert_eq!(sub.etag.as_deref(), Some("\"v1\""));
    assert_eq!(sub.total_size, Some(10_000));
    assert_eq!(cache.hits(), 1);
}

#[test]
fn exact_prefix_suffix_and_out_of_bounds_subrange_semantics() {
    let mut cache = CompressedRangeCache::new(1024);
    let data: Vec<u8> = (10..60u8).collect(); // len 50 at [100, 150)
    cache.insert("u", 100, &mk_resp(&data, None));

    // Exact full range
    let full = cache.get("u", 100, 50, None).unwrap();
    assert_eq!(&full.bytes[..], &data[..]);

    // Prefix, suffix, single-byte interior
    assert_eq!(&cache.get("u", 100, 1, None).unwrap().bytes[..], &[10]);
    assert_eq!(&cache.get("u", 149, 1, None).unwrap().bytes[..], &[59]);
    assert_eq!(
        &cache.get("u", 125, 5, None).unwrap().bytes[..],
        &data[25..30]
    );
    assert_eq!(cache.hits(), 4);

    // Misses: 1 byte before start, 1 byte past end, unknown URI, zero len, overflow
    assert!(cache.get("u", 99, 10, None).is_none());
    assert!(cache.get("u", 145, 6, None).is_none());
    assert!(cache.get("u", 100, 51, None).is_none());
    assert!(cache.get("other", 100, 10, None).is_none());
    assert!(cache.get("u", 100, 0, None).is_none());
    assert!(cache.get("u", u64::MAX, 1, None).is_none());
    assert_eq!(cache.hits(), 4);
}

#[test]
fn zero_capacity_empty_oversized_and_overflow_inserts_are_noops() {
    let mut zero = CompressedRangeCache::new(0);
    zero.insert("u", 0, &mk_resp(&[1, 2, 3, 4], None));
    assert_eq!(zero.used_bytes(), 0);
    assert!(zero.get("u", 0, 4, None).is_none());

    let mut cache = CompressedRangeCache::new(16);
    cache.insert("u", 0, &mk_resp(&[7; 8], None));
    assert_eq!(cache.used_bytes(), 8);

    // Empty insert ignored
    cache.insert("u", 8, &mk_resp(&[], None));
    assert_eq!(cache.used_bytes(), 8);

    // Oversized insert (> max_bytes) rejected without evicting existing entry
    cache.insert("u", 100, &mk_resp(&[9; 17], None));
    assert_eq!(cache.used_bytes(), 8);
    assert_eq!(cache.evictions(), 0);
    assert!(cache.get("u", 0, 8, None).is_some());

    // Start + len overflow ignored
    cache.insert("u", u64::MAX - 2, &mk_resp(&[5; 4], None));
    assert_eq!(cache.used_bytes(), 8);

    // Exact max_bytes insert succeeds and evicts prior entry
    cache.insert("u", 200, &mk_resp(&[3; 16], None));
    assert_eq!(cache.used_bytes(), 16);
    assert_eq!(cache.evictions(), 1);
    assert!(cache.get("u", 0, 8, None).is_none());
    assert_eq!(&cache.get("u", 200, 16, None).unwrap().bytes[..], &[3; 16]);
}

#[test]
fn etag_change_invalidates_stale_spans_for_that_uri_only() {
    let mut cache = CompressedRangeCache::new(1024);
    cache.insert(
        "https://ex/a.tif",
        0,
        &mk_resp(&[1, 2, 3, 4], Some("\"v1\"")),
    );
    cache.insert(
        "https://ex/b.tif",
        0,
        &mk_resp(&[9, 8, 7, 6], Some("\"b1\"")),
    );

    cache.insert(
        "https://ex/a.tif",
        10,
        &mk_resp(&[5, 6, 7, 8], Some("\"v2\"")),
    );
    assert!(cache.get("https://ex/a.tif", 0, 4, None).is_none());
    assert_eq!(
        &cache.get("https://ex/a.tif", 10, 4, None).unwrap().bytes[..],
        &[5, 6, 7, 8]
    );
    assert_eq!(
        &cache.get("https://ex/b.tif", 0, 4, None).unwrap().bytes[..],
        &[9, 8, 7, 6]
    );
    assert_eq!(cache.invalidations(), 1);
}

#[test]
fn last_modified_and_validator_matching_semantics() {
    let mut cache = CompressedRangeCache::new(1024);
    cache.insert(
        "u",
        0,
        &mk_resp_full(
            &[1, 2, 3, 4],
            Some("\"e1\""),
            Some("Mon, 01 Jan 2026 00:00:00 GMT"),
            Some(500),
        ),
    );
    cache.insert(
        "u",
        10,
        &mk_resp_full(
            &[5, 6, 7, 8],
            Some("\"e1\""),
            Some("Mon, 01 Jan 2026 00:00:00 GMT"),
            Some(500),
        ),
    );

    // Both etag and last_modified match
    let both_ok = RemoteValidator {
        etag: Some("\"e1\"".into()),
        last_modified: Some("Mon, 01 Jan 2026 00:00:00 GMT".into()),
    };
    let hit = cache.get("u", 0, 4, Some(&both_ok)).unwrap();
    assert_eq!(
        hit.last_modified.as_deref(),
        Some("Mon, 01 Jan 2026 00:00:00 GMT")
    );

    // Mismatched etag or mismatched last_modified misses
    let bad_etag = RemoteValidator {
        etag: Some("\"e2\"".into()),
        last_modified: Some("Mon, 01 Jan 2026 00:00:00 GMT".into()),
    };
    assert!(cache.get("u", 0, 4, Some(&bad_etag)).is_none());

    let bad_lm = RemoteValidator {
        etag: Some("\"e1\"".into()),
        last_modified: Some("Tue, 02 Jan 2026 00:00:00 GMT".into()),
    };
    assert!(cache.get("u", 0, 4, Some(&bad_lm)).is_none());

    // Changing last_modified on insert invalidates both prior spans for "u"
    cache.insert(
        "u",
        20,
        &mk_resp_full(
            &[9, 9, 9, 9],
            Some("\"e1\""),
            Some("Tue, 02 Jan 2026 00:00:00 GMT"),
            Some(500),
        ),
    );
    assert_eq!(cache.invalidations(), 2);
    assert_eq!(cache.used_bytes(), 4);
    assert!(cache.get("u", 0, 4, None).is_none());
    assert!(cache.get("u", 10, 4, None).is_none());
    assert!(cache.get("u", 20, 4, None).is_some());

    // Cached span without etag does not match request requiring an etag
    cache.insert("no_val", 0, &mk_resp(&[1, 2], None));
    let want_etag = RemoteValidator {
        etag: Some("\"e1\"".into()),
        last_modified: None,
    };
    assert!(cache.get("no_val", 0, 2, Some(&want_etag)).is_none());
    assert!(cache.get("no_val", 0, 2, None).is_some());
}

#[test]
fn lru_eviction_bounds_memory_usage() {
    let mut cache = CompressedRangeCache::new(100);
    cache.insert("u", 0, &mk_resp(&[1u8; 40], None));
    cache.insert("u", 40, &mk_resp(&[2u8; 40], None));
    cache.insert("u", 80, &mk_resp(&[3u8; 40], None)); // evicts 0..40

    assert_eq!(cache.used_bytes(), 80);
    assert_eq!(cache.evictions(), 1);
    assert!(cache.get("u", 0, 40, None).is_none());
    assert!(cache.get("u", 40, 40, None).is_some());
    assert!(cache.get("u", 80, 40, None).is_some());
}

#[test]
fn lru_eviction_respects_recency_and_multi_entry_eviction() {
    let mut cache = CompressedRangeCache::new(100);
    cache.insert("a", 0, &mk_resp(&[1u8; 30], None));
    cache.insert("b", 0, &mk_resp(&[2u8; 30], None));
    cache.insert("c", 0, &mk_resp(&[3u8; 30], None));
    assert_eq!(cache.used_bytes(), 90);

    // Touch "a" so order from LRU -> MRU becomes: b, c, a.
    assert!(cache.get("a", 0, 30, None).is_some());

    // Inserting 30 bytes requires evicting 1 entry; true LRU must evict "b" (not "a").
    cache.insert("d", 0, &mk_resp(&[4u8; 30], None));
    assert_eq!(cache.used_bytes(), 90);
    assert_eq!(cache.evictions(), 1);
    assert!(cache.get("b", 0, 30, None).is_none());
    assert!(cache.get("c", 0, 30, None).is_some());
    assert!(cache.get("a", 0, 30, None).is_some());
    assert!(cache.get("d", 0, 30, None).is_some());

    // Order from LRU -> MRU is now: c, a, d. Inserting 70 bytes must evict "c" and "a",
    // leaving only "d" (30 B) + "e" (70 B) = 100 B.
    cache.insert("e", 0, &mk_resp(&[5u8; 70], None));
    assert_eq!(cache.used_bytes(), 100);
    assert_eq!(cache.evictions(), 3);
    assert!(cache.get("c", 0, 30, None).is_none());
    assert!(cache.get("a", 0, 30, None).is_none());
    assert!(cache.get("d", 0, 30, None).is_some());
    assert!(cache.get("e", 0, 70, None).is_some());

    // Repeated hot reads must compact stale markers so the LRU queue stays bounded.
    for _ in 0..500 {
        assert!(cache.get("e", 0, 70, None).is_some());
    }
    assert!(
        cache.lru.len() <= 256,
        "stale LRU markers were not compacted: {}",
        cache.lru.len()
    );
}

#[test]
fn duplicate_span_insert_is_ignored_without_double_counting_bytes() {
    let mut cache = CompressedRangeCache::new(100);
    cache.insert("u", 10, &mk_resp(&[1, 2, 3, 4], None));
    assert_eq!(cache.used_bytes(), 4);

    // Same (uri, start, end) is deduplicated; original bytes remain
    cache.insert("u", 10, &mk_resp(&[9, 9, 9, 9], None));
    assert_eq!(cache.used_bytes(), 4);
    assert_eq!(
        &cache.get("u", 10, 4, None).unwrap().bytes[..],
        &[1, 2, 3, 4]
    );

    // Different span on the same URI is stored alongside
    cache.insert("u", 10, &mk_resp(&[5, 6, 7, 8, 9, 10], None));
    assert_eq!(cache.used_bytes(), 10);
    assert_eq!(
        &cache.get("u", 10, 6, None).unwrap().bytes[..],
        &[5, 6, 7, 8, 9, 10]
    );
}

#[test]
fn invalidate_uri_fences_pre_invalidation_inflight_insert_1820() {
    let mut cache = CompressedRangeCache::new(128);
    let stale_handle = cache.begin_fetch("u1");
    cache.invalidate_uri("u1");
    cache.insert_for_fetch(
        "u1",
        0,
        &mk_resp(&[0xAA; 10], Some("\"v1\"")),
        &stale_handle,
    );
    assert!(
        cache.get("u1", 0, 10, None).is_none(),
        "stale pre-invalidation fetch must not repopulate u1"
    );
    let fresh_handle = cache.begin_fetch("u1");
    cache.insert_for_fetch(
        "u1",
        0,
        &mk_resp(&[0xBB; 10], Some("\"v2\"")),
        &fresh_handle,
    );
    assert_eq!(
        cache.get("u1", 0, 10, None).unwrap().bytes.as_ref(),
        &[0xBB; 10]
    );
}

#[test]
fn set_max_bytes_clear_and_invalidate_uri_maintain_accounting() {
    let mut cache = CompressedRangeCache::new(120);
    cache.insert("u1", 0, &mk_resp(&[1; 40], Some("\"v1\"")));
    cache.insert("u1", 40, &mk_resp(&[2; 40], Some("\"v1\"")));
    cache.insert("u2", 0, &mk_resp(&[3; 40], Some("\"v2\"")));
    assert_eq!(cache.used_bytes(), 120);

    // Shrink budget to 80 -> evicts 1 span (40 bytes)
    cache.set_max_bytes(80);
    assert_eq!(cache.max_bytes(), 80);
    assert_eq!(cache.used_bytes(), 80);
    assert_eq!(cache.evictions(), 1);

    // Explicit invalidate_uri on u1
    cache.invalidate_uri("u1");
    assert_eq!(cache.used_bytes(), 40);
    assert_eq!(cache.invalidations(), 1);
    assert!(cache.get("u1", 40, 40, None).is_none());
    assert!(cache.get("u2", 0, 40, None).is_some());

    // Invalidating unknown URI is a no-op
    cache.invalidate_uri("nonexistent");
    assert_eq!(cache.invalidations(), 1);
    assert_eq!(cache.used_bytes(), 40);

    // Grow budget retains existing spans
    cache.set_max_bytes(200);
    assert_eq!(cache.max_bytes(), 200);
    assert_eq!(cache.used_bytes(), 40);
    assert!(cache.get("u2", 0, 40, None).is_some());

    // set_max_bytes(0) clears everything
    cache.set_max_bytes(0);
    assert_eq!(cache.max_bytes(), 0);
    assert_eq!(cache.used_bytes(), 0);
    assert!(cache.get("u2", 0, 40, None).is_none());

    // Re-enable and verify clear()
    cache.set_max_bytes(100);
    cache.insert("u3", 0, &mk_resp(&[7; 20], None));
    assert_eq!(cache.used_bytes(), 20);
    cache.clear();
    assert_eq!(cache.used_bytes(), 0);
    assert!(cache.get("u3", 0, 20, None).is_none());
}

#[test]
fn oversized_response_with_new_etag_invalidates_stale_spans() {
    let mut cache = CompressedRangeCache::new(8);
    cache.insert(
        "https://ex/a.tif",
        0,
        &mk_resp(&[1, 2, 3, 4], Some("\"v1\"")),
    );
    assert!(cache.get("https://ex/a.tif", 0, 4, None).is_some());

    // 9-byte response exceeds 8-byte budget, but still carries ETag "v2" -> must invalidate "v1".
    cache.insert("https://ex/a.tif", 0, &mk_resp(&[9u8; 9], Some("\"v2\"")));
    assert!(cache.get("https://ex/a.tif", 0, 4, None).is_none());
    assert_eq!(cache.used_bytes(), 0);
    assert_eq!(cache.invalidations(), 1);
}

#[test]
fn etag_churn_and_eviction_keep_bookkeeping_bounded() {
    let mut cache = CompressedRangeCache::new(1);
    for i in 0..50 {
        let tag = format!("\"v{i}\"");
        cache.insert("https://ex/rot.tif", 0, &mk_resp(&[i as u8], Some(&tag)));
    }
    assert_eq!(cache.used_bytes(), 1);
    assert_eq!(cache.lru.len(), 1);

    for i in 0..50 {
        let uri = format!("https://ex/{i}.tif");
        cache.insert(&uri, 0, &mk_resp(&[i as u8], Some("\"v1\"")));
    }
    assert_eq!(cache.used_bytes(), 1);
    assert_eq!(cache.by_uri.len(), 1);
}

#[test]
fn exact_capacity_eviction_preserves_version_and_invalidates_on_v2() {
    // Reproduces #1623: 1-span cache with A(v1) -> B(v1) -> B(v2) on one URI.
    let mut cache = CompressedRangeCache::new(4);
    let uri = "https://ex/gen.tif";
    cache.insert(uri, 0, &mk_resp(&[1, 1, 1, 1], Some("\"v1\"")));
    // Evicts A(v1) and inserts B(v1) at exact capacity.
    cache.insert(uri, 4, &mk_resp(&[2, 2, 2, 2], Some("\"v1\"")));
    assert_eq!(cache.used_bytes(), 4);
    assert_eq!(
        cache.get(uri, 4, 4, None).unwrap().bytes.as_ref(),
        &[2, 2, 2, 2]
    );

    // Now B(v2) arrives for the exact same offset: must invalidate B(v1) and store B(v2).
    cache.insert(uri, 4, &mk_resp(&[9, 9, 9, 9], Some("\"v2\"")));
    assert_eq!(cache.used_bytes(), 4);
    assert_eq!(
        cache.get(uri, 4, 4, None).unwrap().bytes.as_ref(),
        &[9, 9, 9, 9]
    );
    let v2 = RemoteValidator {
        etag: Some("\"v2\"".to_string()),
        last_modified: None,
    };
    assert_eq!(
        cache.get(uri, 4, 4, Some(&v2)).unwrap().bytes.as_ref(),
        &[9, 9, 9, 9]
    );
    let v1 = RemoteValidator {
        etag: Some("\"v1\"".to_string()),
        last_modified: None,
    };
    assert!(cache.get(uri, 4, 4, Some(&v1)).is_none());
}

#[test]
fn tagged_and_untagged_transitions_invalidate_overlapping_spans_in_both_orders() {
    let mut cache = CompressedRangeCache::new(32);
    let uri = "https://ex/mix.tif";

    // Tagged -> untagged overlapping span must invalidate tagged span.
    cache.insert(uri, 0, &mk_resp(&[1, 2, 3, 4, 5, 6, 7, 8], Some("\"v1\"")));
    cache.insert(uri, 2, &mk_resp(&[9, 9, 9, 9], None));
    assert!(cache.get(uri, 0, 2, None).is_none());
    assert_eq!(
        cache.get(uri, 2, 4, None).unwrap().bytes.as_ref(),
        &[9, 9, 9, 9]
    );

    // Untagged -> tagged overlapping span must invalidate untagged span.
    cache.insert(uri, 4, &mk_resp(&[7, 7, 7, 7], Some("\"v2\"")));
    assert!(cache.get(uri, 2, 2, None).is_none());
    assert_eq!(
        cache.get(uri, 4, 4, None).unwrap().bytes.as_ref(),
        &[7, 7, 7, 7]
    );
}

#[test]
fn late_older_fetch_cannot_clobber_newer_generation_1626() {
    let mut cache = CompressedRangeCache::new(64);
    let uri = "https://ex/race.tif";

    let ep_old = cache.begin_fetch(uri);
    let ep_new = cache.begin_fetch(uri);

    // Newer fetch finishes first and publishes v2.
    cache.insert_for_fetch(uri, 0, &mk_resp(&[2, 2, 2, 2], Some("\"v2\"")), &ep_new);
    assert_eq!(
        cache.get(uri, 0, 4, None).unwrap().bytes.as_ref(),
        &[2, 2, 2, 2]
    );

    // Older fetch finishes last with v1: must NOT overwrite v2 or move unpinned lookups back!
    cache.insert_for_fetch(uri, 0, &mk_resp(&[1, 1, 1, 1], Some("\"v1\"")), &ep_old);
    assert_eq!(
        cache.get(uri, 0, 4, None).unwrap().bytes.as_ref(),
        &[2, 2, 2, 2]
    );
    let v1 = RemoteValidator {
        etag: Some("\"v1\"".to_string()),
        last_modified: None,
    };
    assert!(cache.get(uri, 0, 4, Some(&v1)).is_none());

    // A duplicate, empty, or oversized response still confirms the resident generation (#2375).
    for confirmation in [&[2][..], &[], &[2; 5]] {
        let mut cache = CompressedRangeCache::new(4);
        cache.insert(uri, 0, &mk_resp(&[2], Some("v2")));
        let stale = cache.begin_fetch(uri);
        cache.insert(uri, 0, &mk_resp(confirmation, Some("v2")));
        cache.insert_for_fetch(uri, 0, &mk_resp(&[1], Some("v1")), &stale);
        assert_eq!(cache.get(uri, 0, 1, None).unwrap().bytes.as_ref(), &[2]);
    }

    // An empty response with a new ETag also fences out older in-flight v1 responses.
    let mut cache = CompressedRangeCache::new(4);
    let stale = cache.begin_fetch(uri);
    cache.insert(uri, 0, &mk_resp(&[], Some("v2")));
    cache.insert_for_fetch(uri, 0, &mk_resp(&[1], Some("v1")), &stale);
    assert!(cache.get(uri, 0, 1, None).is_none());
}

#[test]
fn clear_rejects_late_pre_clear_insert_for_fetch_1665() {
    let mut cache = CompressedRangeCache::new(64);
    let uri = "https://ex/cleared.tif";

    let ep_pre = cache.begin_fetch(uri);
    cache.clear();
    // Late response from pre-clear fetch must be ignored; cache stays empty.
    cache.insert_for_fetch(uri, 0, &mk_resp(&[1, 2, 3, 4], Some("\"v1\"")), &ep_pre);
    assert_eq!(cache.used_bytes(), 0);
    assert!(cache.get(uri, 0, 4, None).is_none());

    // Post-clear fetch succeeds cleanly.
    let ep_post = cache.begin_fetch(uri);
    cache.insert_for_fetch(uri, 0, &mk_resp(&[5, 6, 7, 8], Some("\"v2\"")), &ep_post);
    assert_eq!(cache.used_bytes(), 4);
    assert_eq!(
        cache.get(uri, 0, 4, None).unwrap().bytes.as_ref(),
        &[5, 6, 7, 8]
    );
}

#[test]
fn insert_for_fetch_overflow_is_noop_and_preserves_state_1665() {
    let mut cache = CompressedRangeCache::new(64);
    let uri = "https://ex/overflow.tif";

    let ep_seed = cache.begin_fetch(uri);
    cache.insert_for_fetch(uri, 0, &mk_resp(&[1, 2, 3, 4], Some("\"v1\"")), &ep_seed);
    assert_eq!(cache.used_bytes(), 4);

    // Overflowing range ends on insert_for_fetch and get must neither panic nor corrupt state.
    let ep_ovf = cache.begin_fetch(uri);
    cache.insert_for_fetch(uri, u64::MAX, &mk_resp(&[9], Some("\"v2\"")), &ep_ovf);
    cache.insert_for_fetch(
        uri,
        u64::MAX - 2,
        &mk_resp(&[9, 9, 9, 9], Some("\"v1\"")),
        &ep_ovf,
    );

    assert_eq!(cache.used_bytes(), 4);
    assert!(cache.get(uri, u64::MAX, 1, None).is_none());
    assert!(cache.get(uri, 1, u64::MAX, None).is_none());
    assert_eq!(
        cache.get(uri, 0, 4, None).unwrap().bytes.as_ref(),
        &[1, 2, 3, 4]
    );
}

#[test]
fn multiple_clears_reject_all_pre_clear_fetches_1665() {
    let mut cache = CompressedRangeCache::new(64);
    let uri = "https://ex/multi-clear.tif";

    let ep0 = cache.begin_fetch(uri);
    cache.clear();
    let ep1 = cache.begin_fetch(uri);
    cache.clear();
    let ep2 = cache.begin_fetch(uri);

    cache.insert_for_fetch(uri, 0, &mk_resp(&[1, 1], Some("\"v0\"")), &ep0);
    cache.insert_for_fetch(uri, 0, &mk_resp(&[2, 2], Some("\"v1\"")), &ep1);
    assert_eq!(cache.used_bytes(), 0);
    assert!(cache.get(uri, 0, 2, None).is_none());

    cache.insert_for_fetch(uri, 0, &mk_resp(&[3, 3], Some("\"v2\"")), &ep2);
    assert_eq!(cache.used_bytes(), 2);
    assert_eq!(cache.get(uri, 0, 2, None).unwrap().bytes.as_ref(), &[3, 3]);
}

/// #2965: capacity churn and invalidation across >128 distinct URIs must never restore a retired
/// in-flight fetch's authority to publish, while unrelated URIs stay warm.
#[test]
fn retired_inflight_fetch_cannot_publish_after_128_uri_churn_2965() {
    // Budget fits the unrelated warm URI (4 B) + target URI (4 B) + 4 churn URIs (16 B) = 24 B,
    // so churning 160 distinct URIs overflows resident capacity many times over.
    let mut cache = CompressedRangeCache::new(24);
    let target = "https://ex/target.tif";
    let warm = "https://ex/unrelated-warm.tif";

    cache.insert(warm, 0, &mk_resp(&[0x77; 4], Some("\"warm\"")));
    assert_eq!(
        cache.get(warm, 0, 4, None).unwrap().bytes.as_ref(),
        &[0x77; 4]
    );

    // 1. Pause an earlier fetch for `target`.
    let paused_old = cache.begin_fetch(target);

    // 2. Invalidate `target` (must not evict `warm`).
    cache.invalidate_uri(target);
    assert_eq!(
        cache.get(warm, 0, 4, None).unwrap().bytes.as_ref(),
        &[0x77; 4]
    );

    // 3. Churn 160 (>128) distinct URIs past cache capacity and invalidate them too,
    //    touching `warm` periodically so it stays LRU-hot.
    for i in 0..160u32 {
        let churn_uri = format!("https://ex/churn-{i}.tif");
        let h = cache.begin_fetch(&churn_uri);
        cache.insert_for_fetch(
            &churn_uri,
            0,
            &mk_resp(&[i as u8; 4], Some(&format!("\"c{i}\""))),
            &h,
        );
        cache.invalidate_uri(&churn_uri);
        // Keep `warm` hot so capacity eviction only touches churn entries.
        assert_eq!(
            cache.get(warm, 0, 4, None).unwrap().bytes.as_ref(),
            &[0x77; 4]
        );
    }

    // 4. Complete a newer fetch for `target` with v2.
    let newer = cache.begin_fetch(target);
    cache.insert_for_fetch(target, 0, &mk_resp(&[0x22; 4], Some("\"v2\"")), &newer);
    assert_eq!(
        cache.get(target, 0, 4, None).unwrap().bytes.as_ref(),
        &[0x22; 4]
    );

    // 5. Release the paused older fetch with stale v1 -> must be rejected!
    cache.insert_for_fetch(target, 0, &mk_resp(&[0x11; 4], Some("\"v1\"")), &paused_old);
    assert_eq!(
        cache.get(target, 0, 4, None).unwrap().bytes.as_ref(),
        &[0x22; 4],
        "newer generation must remain authoritative after late older completion"
    );
    assert_eq!(
        cache.get(warm, 0, 4, None).unwrap().bytes.as_ref(),
        &[0x77; 4],
        "unrelated warm URI must stay warm"
    );

    // 6. Also verify capacity eviction alone (without invalidate_uri) still fences out an older
    //    in-flight fetch even after the newer generation is evicted by >128 URIs of churn.
    let mut cache2 = CompressedRangeCache::new(16);
    let old_h = cache2.begin_fetch(target);
    let new_h = cache2.begin_fetch(target);
    cache2.insert_for_fetch(target, 0, &mk_resp(&[0x22; 4], Some("\"v2\"")), &new_h);
    for i in 0..160u32 {
        let churn_uri = format!("https://ex/evict-{i}.tif");
        cache2.insert(&churn_uri, 0, &mk_resp(&[i as u8; 4], Some("\"x\"")));
    }
    assert!(
        cache2.get(target, 0, 4, None).is_none(),
        "target v2 should have been evicted by capacity churn"
    );
    // Releasing `old_h` must NOT repopulate stale v1!
    cache2.insert_for_fetch(target, 0, &mk_resp(&[0x11; 4], Some("\"v1\"")), &old_h);
    assert!(
        cache2.get(target, 0, 4, None).is_none(),
        "capacity eviction must never restore a retired fetch's authority to publish"
    );

    // 7. Handles from one cache instance must never be accepted by another cache instance.
    let mut foreign = CompressedRangeCache::new(64);
    let foreign_handle = foreign.begin_fetch(target);
    cache2.insert_for_fetch(
        target,
        0,
        &mk_resp(&[0x99; 4], Some("\"foreign\"")),
        &foreign_handle,
    );
    assert!(
        cache2.get(target, 0, 4, None).is_none(),
        "handle from a different SourceEpochGate must be rejected"
    );
}
