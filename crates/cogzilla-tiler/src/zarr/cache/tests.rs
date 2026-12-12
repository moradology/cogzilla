use super::*;

fn empty_v3_hierarchy() -> Arc<ZarrHierarchy> {
    Arc::new(ZarrHierarchy {
        version: cogzilla_zarr::ZarrVersion::V3,
        open_mode: cogzilla_zarr::OpenMode::V3Consolidated,
        nodes: std::collections::BTreeMap::new(),
        unlistable_groups: std::collections::BTreeSet::new(),
    })
}

fn test_cached_store(
    hierarchy: Arc<ZarrHierarchy>,
    revision: ZarrSourceRevision,
    stamp: u64,
) -> CachedZarrStore {
    let source = match revision {
        ZarrSourceRevision::Icechunk {
            snapshot_id,
            config_digest,
        } => CachedSource::Icechunk {
            store: Arc::new(cogzilla_zarr::MemoryStore::new()),
            snapshot_id,
            config_digest,
        },
        ZarrSourceRevision::Mutable {
            root,
            data_generation,
        } => CachedSource::Mutable {
            root,
            data_generation,
        },
        ZarrSourceRevision::Root(root) => CachedSource::LocalRoot(root),
        other => unimplemented!("test_cached_store: {other:?}"),
    };
    CachedZarrStore::new(hierarchy, source, stamp)
}

struct FakeRevalidator(std::sync::atomic::AtomicU64);

impl ParquetRefsRevalidator for FakeRevalidator {
    fn revalidate_refs<'a>(&'a self) -> BoxFuture<'a, bool> {
        Box::pin(async { true })
    }
    fn refs_generation(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }
}

fn remote_root(v: &str) -> ZarrRootRevision {
    ZarrRootRevision::Remote {
        object: RootObject::ZarrJson,
        validator: Arc::from(v),
    }
}

#[test]
fn on_ttl_expiry_rotates_geo_cache_only_for_mutable_sources() {
    let mut mutable = test_cached_store(
        empty_v3_hierarchy(),
        ZarrSourceRevision::Mutable {
            root: remote_root("v1"),
            data_generation: DataGeneration(next_store_generation()),
        },
        1,
    );
    let (rev0, geo0) = (mutable.revision(), Arc::clone(mutable.geo_cache()));
    assert!(mutable.on_ttl_expiry());
    assert_ne!(mutable.revision(), rev0);
    assert_eq!(mutable.root(), rev0.root());
    assert!(!Arc::ptr_eq(mutable.geo_cache(), &geo0));

    let mut local = test_cached_store(
        empty_v3_hierarchy(),
        ZarrSourceRevision::Root(ZarrRootRevision::Local {
            validator: Arc::from("fs:1"),
        }),
        1,
    );
    let (rev0, geo0) = (local.revision(), Arc::clone(local.geo_cache()));
    assert!(!local.on_ttl_expiry());
    assert_eq!(local.revision(), rev0);
    assert!(Arc::ptr_eq(local.geo_cache(), &geo0));
}

#[test]
fn on_refs_revalidated_rotates_geo_cache_iff_refs_generation_moves() {
    let fake = Arc::new(FakeRevalidator(std::sync::atomic::AtomicU64::new(1)));
    let reval: Arc<dyn ParquetRefsRevalidator> = fake.clone();
    let store: Arc<dyn cogzilla_zarr::ZarrStore> = Arc::new(cogzilla_zarr::MemoryStore::new());
    let mut entry = CachedZarrStore::new(
        empty_v3_hierarchy(),
        CachedSource::virtual_over_root(store, Some(Arc::clone(&reval)), remote_root("v1")),
        1,
    );
    let geo0 = Arc::clone(entry.geo_cache());
    assert!(
        !entry.on_refs_revalidated(&reval),
        "unchanged generation must not rotate"
    );
    assert!(Arc::ptr_eq(entry.geo_cache(), &geo0));

    let other: Arc<dyn ParquetRefsRevalidator> =
        Arc::new(FakeRevalidator(std::sync::atomic::AtomicU64::new(9)));
    assert!(
        !entry.on_refs_revalidated(&other),
        "foreign revalidator must be ignored"
    );
    assert!(Arc::ptr_eq(entry.geo_cache(), &geo0));

    fake.0.store(2, Ordering::Relaxed);
    assert!(entry.on_refs_revalidated(&reval));
    assert_eq!(
        entry.revision(),
        ZarrSourceRevision::ParquetRefs {
            root: remote_root("v1"),
            refs_generation: cogzilla_zarr::RefsGeneration(2),
        }
    );
    assert!(!Arc::ptr_eq(entry.geo_cache(), &geo0));
    assert!(
        !entry.on_ttl_expiry(),
        "TTL renewal never moves a Parquet revision"
    );
}

#[test]
fn hierarchy_cache_evicts_coldest_entry_instead_of_clearing_all() {
    let cache = ZarrHierarchyCache::new();
    let max_open = 3usize;
    let dummy = empty_v3_hierarchy();
    let mk = |stamp: u64| {
        test_cached_store(
            Arc::clone(&dummy),
            ZarrSourceRevision::Mutable {
                root: ZarrRootRevision::Remote {
                    object: RootObject::ZarrJson,
                    validator: Arc::from("v1"),
                },
                data_generation: DataGeneration(1),
            },
            stamp,
        )
    };

    for name in ["store_a", "store_b", "store_c"] {
        let stamp = cache.next_stamp();
        cache.insert_and_evict(name.into(), mk(stamp), max_open);
    }
    assert_eq!(cache.len(), max_open);

    // Touch store_a so store_b becomes the coldest entry.
    cache.get_if("store_a", |entry| {
        cache.touch(entry);
        Some(())
    });

    // Inserting the (max_open + 1)-th store evicts only the coldest entry (store_b).
    let stamp_d = cache.next_stamp();
    cache.insert_and_evict("store_d".into(), mk(stamp_d), max_open);
    assert_eq!(cache.len(), max_open);
    assert!(cache.get_if("store_b", |_| Some(())).is_none());
    assert!(cache.get_if("store_a", |_| Some(())).is_some());
    assert!(cache.get_if("store_c", |_| Some(())).is_some());
    assert!(cache.get_if("store_d", |_| Some(())).is_some());

    cache.insert_and_evict("store_e".into(), mk(cache.next_stamp()), 0);
    assert!(
        cache.is_empty(),
        "a zero store limit drains all retained entries"
    );

    cache.clear();
    assert_eq!(cache.len(), 0);
    assert!(cache.is_empty());
}

#[test]
fn ref_cache_evicts_cold_entries_and_preserves_hot_entries() {
    let cache = ZarrRefCache::with_capacity(4);
    let ttl = Duration::from_secs(60);

    for name in ["ref_a", "ref_b", "ref_c", "ref_d"] {
        cache.insert(name.into(), format!("snap_{name}"), true);
    }
    assert_eq!(cache.len(), 4);

    // Touch ref_a so ref_b becomes the coldest entry.
    assert_eq!(
        cache.get_fresh("ref_a", false, ttl).as_deref(),
        Some("snap_ref_a")
    );

    // Inserting past capacity evicts ref_b without wiping the cache.
    cache.insert("ref_e".into(), "snap_ref_e".into(), true);
    assert!(cache.len() <= 4);
    assert!(cache.get_fresh("ref_b", false, ttl).is_none());
    assert_eq!(
        cache.get_fresh("ref_a", false, ttl).as_deref(),
        Some("snap_ref_a")
    );
    assert_eq!(
        cache.get_fresh("ref_e", false, ttl).as_deref(),
        Some("snap_ref_e")
    );

    cache.clear();
    assert_eq!(cache.len(), 0);
    assert!(cache.is_empty());
}

#[test]
fn geo_cache_evicts_cold_entries_and_preserves_hot_entries() {
    let cache = ZarrGeoCache::with_capacity(4);
    let mk_geo = || {
        Arc::new(ZarrGeo {
            crs: cogzilla_zarr::ZarrCrs {
                model: cogzilla_proj::CrsModel::WGS84,
                epsg: Some(4326),
                description: "EPSG:4326".into(),
            },
            grid: cogzilla_zarr::ZarrGrid::Regular(cogzilla_raster::Affine2D::from_gdal([
                0.0, 1.0, 0.0, 0.0, 0.0, -1.0,
            ])),
            width: 16,
            height: 16,
            bounds: [0.0, -16.0, 16.0, 0.0],
            x_dim: "x".into(),
            y_dim: "y".into(),
            lon_0_360: false,
            lon_wrap_shift: 0,
        })
    };

    for var in ["var_a", "var_b", "var_c", "var_d"] {
        cache.insert(("".into(), var.into()), mk_geo());
    }
    assert_eq!(cache.len(), 4);

    // Touch var_a so var_b becomes the coldest entry.
    let key_a = ("".to_string(), "var_a".to_string());
    let key_b = ("".to_string(), "var_b".to_string());
    let key_e = ("".to_string(), "var_e".to_string());
    assert!(cache.get(&key_a).is_some());

    // Inserting past capacity evicts var_b while preserving hot var_a and new var_e.
    cache.insert(key_e.clone(), mk_geo());
    assert!(cache.len() <= 4);
    assert!(cache.get(&key_b).is_none());
    assert!(cache.get(&key_a).is_some());
    assert!(cache.get(&key_e).is_some());

    cache.clear();
    assert_eq!(cache.len(), 0);
    assert!(cache.is_empty());
}

#[test]
fn remote_chunk_and_size_caches_evict_cold_entries_and_clear_resets_accounting() {
    let cache = ZarrRemoteChunkCache::with_size_cache_capacity(256, 4);

    // Byte-budgeted chunk cache: 4 x 64-byte chunks fill the 256-byte budget.
    for name in ["c_a", "c_b", "c_c", "c_d"] {
        cache.put(Arc::from(name), Bytes::from(vec![1u8; 64]));
    }
    assert_eq!(cache.current_bytes(), 256);
    assert_eq!(cache.len(), 4);

    // Touch c_a so c_b is coldest.
    assert!(cache.get("c_a").is_some());

    // Insert past budget: c_b evicts while c_a and c_e remain.
    cache.put(Arc::from("c_e"), Bytes::from(vec![2u8; 64]));
    assert!(cache.current_bytes() <= 256);
    assert!(cache.get("c_b").is_none());
    assert!(cache.get("c_a").is_some());
    assert!(cache.get("c_e").is_some());

    // Size cache: 4 entries fill the cap of 4.
    for (i, name) in ["sz_a", "sz_b", "sz_c", "sz_d"].into_iter().enumerate() {
        cache.record_size(name, Some((i as u64) + 10));
    }
    assert_eq!(cache.size_cache.len(), 4);
    assert_eq!(cache.size_cache.get("sz_a"), Some(Some(10)));

    // Insert past cap: sz_b evicts while hot sz_a and new sz_e survive.
    cache.record_size("sz_e", Some(99));
    assert!(cache.size_cache.len() <= 4);
    assert!(cache.size_cache.get("sz_b").is_none());
    assert_eq!(cache.size_cache.get("sz_a"), Some(Some(10)));
    assert_eq!(cache.size_cache.get("sz_e"), Some(Some(99)));

    cache.clear();
    assert_eq!(cache.current_bytes(), 0);
    assert_eq!(cache.len(), 0);
    assert_eq!(cache.size_cache.len(), 0);
    assert_eq!(cache.size_cache.current_bytes(), 0);
}

#[test]
fn shard_index_cache_evicts_cold_entries_and_clear_resets_accounting() {
    let cache = ZarrShardIndexCache::new(256);
    for name in ["s_a", "s_b", "s_c", "s_d"] {
        cache.put(Arc::from(name), Bytes::from(vec![7u8; 64]), 1024);
    }
    assert_eq!(cache.current_bytes(), 256);
    assert_eq!(cache.len(), 4);

    assert!(cache.get("s_a").is_some());
    cache.put(Arc::from("s_e"), Bytes::from(vec![8u8; 64]), 2048);
    assert!(cache.current_bytes() <= 256);
    assert!(cache.get("s_b").is_none());
    assert!(cache.get("s_a").is_some());
    assert!(cache.get("s_e").is_some());

    cache.clear();
    assert_eq!(cache.current_bytes(), 0);
    assert_eq!(cache.len(), 0);
    assert!(cache.is_empty());
}

#[test]
fn decoded_chunk_cache_evicts_cold_entries_and_clear_resets_accounting() {
    use cogzilla_zarr::ValidatedChunkEntry;

    let cache = ZarrDecodedChunkCache::new(256);
    for name in ["c_a", "c_b", "c_c", "c_d"] {
        cache.put(
            Arc::from(name),
            Arc::new(ValidatedChunkEntry::unvalidated(vec![3u8; 64])),
        );
    }
    assert_eq!(cache.current_bytes(), 256);
    assert_eq!(cache.len(), 4);

    // Touch c_a so c_b is evicted when c_e (with validator byte weight) is inserted.
    assert!(cache.get("c_a").is_some());
    cache.put(
        Arc::from("c_e"),
        Arc::new(ValidatedChunkEntry::new(
            vec![4u8; 56],
            Some("etag-123".into()),
        )),
    );
    assert_eq!(cache.current_bytes(), 256);
    assert!(cache.get("c_b").is_none());
    assert!(cache.get("c_a").is_some());
    assert_eq!(
        cache
            .get("c_e")
            .as_deref()
            .and_then(|e| e.validator.as_deref()),
        Some("etag-123")
    );

    // Entries larger than the per-entry cap (16 MiB) are skipped without evicting warm items.
    cache.put(
        Arc::from("huge"),
        Arc::new(ValidatedChunkEntry::unvalidated(vec![
            0u8;
            16 * 1024 * 1024 + 1
        ])),
    );
    assert!(cache.get("huge").is_none());
    assert!(cache.get("c_a").is_some());

    cache.clear();
    assert_eq!(cache.current_bytes(), 0);
    assert_eq!(cache.len(), 0);
    assert!(cache.is_empty());
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[test]
fn range_flight_clear_epoch_prevents_stale_loader_from_republishing_after_clear() {
    let cache = ZarrRemoteChunkCache::new(1024);
    let uri = "https://example.test/shard/c/0/0";
    let key: Arc<str> = Arc::from("https://example.test/shard/c/0/0#r:0-16");

    // 1. Loader A claims ownership of `key` and pauses before finishing.
    let mut claims_a = cache.claim_many(uri, std::slice::from_ref(&key));
    let flight_a = match claims_a.pop().unwrap() {
        RangeClaim::Owner(f) => f,
        _ => panic!("expected loader A to own initial cold range flight"),
    };
    assert_eq!(cache.inflight_len(), 1);

    let Some(RangeClaim::Follower(old_reader)) =
        cache.claim_many(uri, std::slice::from_ref(&key)).pop()
    else {
        panic!("expected reader to join pre-clear flight");
    };

    // 2. `clear()` advances the invalidation epoch and detaches A's in-flight slot.
    cache.clear();
    assert_eq!(cache.inflight_len(), 0);

    // 3. Post-clear loader B claims the same key: must become a fresh Owner, NOT a Follower of A.
    let mut claims_b = cache.claim_many(uri, std::slice::from_ref(&key));
    let flight_b = match claims_b.pop().unwrap() {
        RangeClaim::Owner(f) => f,
        RangeClaim::Follower(_) => {
            panic!("post-clear loader B must not join detached pre-clear flight A")
        }
        RangeClaim::Hit(_) => panic!("unexpected hit immediately after clear()"),
    };

    // 4. Loader B completes and publishes fresh data B.
    flight_b.finish_ok(Bytes::from_static(b"FRESH_B"));
    assert_eq!(cache.get(&key), Some(Bytes::from_static(b"FRESH_B")));

    // 5. Stale pre-clear loader A finishes LAST: must NOT overwrite B in ready cache.
    flight_a.finish_ok(Bytes::from_static(b"STALE_A"));
    assert!(matches!(
        &*old_reader.borrow(),
        Some(Ok(Some(bytes))) if bytes.as_ref() == b"STALE_A"
    ));
    assert_eq!(
        cache.get(&key),
        Some(Bytes::from_static(b"FRESH_B")),
        "stale pre-clear loader A must not clobber post-clear data B"
    );

    // 6. Subsequent post-clear caller hits B in ready cache.
    let mut claims_c = cache.claim_many(uri, std::slice::from_ref(&key));
    match claims_c.pop().unwrap() {
        RangeClaim::Hit(bytes) => assert_eq!(bytes, Bytes::from_static(b"FRESH_B")),
        _ => panic!("expected post-clear caller to hit FRESH_B"),
    }
    assert_eq!(cache.inflight_len(), 0);
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[tokio::test]
async fn zarr_hierarchy_and_geo_inflight_drop_prunes_registry_1661() {
    use std::future::Future;
    use std::task::{Context, Poll, Waker};

    let mut cx = Context::from_waker(Waker::noop());

    // 1. ZarrHierarchyCache: leader + unpolled follower drop prunes inflight to 0.
    let hc = ZarrHierarchyCache::new();
    let g1 = hc.lock_inflight("https://example.com/a.zarr").await;
    assert_eq!(hc.inflight_len(), 1);
    let mut f2 = Box::pin(hc.lock_inflight("https://example.com/a.zarr"));
    assert!(matches!(f2.as_mut().poll(&mut cx), Poll::Pending));
    drop(g1);
    assert_eq!(hc.inflight_len(), 1);
    drop(f2);
    assert_eq!(hc.inflight_len(), 0);

    // 2. ZarrGeoCache: leader + unpolled follower drop prunes inflight to 0.
    let gc = ZarrGeoCache::new();
    let geo_key: (String, String) = ("".into(), "temp".into());
    let g_geo = gc.epoch_gate.lock_flight(&geo_key).await;
    assert_eq!(gc.inflight_len(), 1);
    let mut f_geo = Box::pin(gc.epoch_gate.lock_flight(&geo_key));
    assert!(matches!(f_geo.as_mut().poll(&mut cx), Poll::Pending));
    drop(g_geo);
    assert_eq!(gc.inflight_len(), 1);
    drop(f_geo);
    assert_eq!(gc.inflight_len(), 0);
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[test]
fn hierarchy_cache_pre_clear_insert_if_epoch_cannot_overwrite_v2_1663() {
    let hc = ZarrHierarchyCache::new();
    let mk_rev = |val: &str| ZarrSourceRevision::Mutable {
        root: ZarrRootRevision::Remote {
            object: RootObject::ZarrJson,
            validator: Arc::from(val),
        },
        data_generation: DataGeneration(1),
    };
    let mk_entry = |val: &str| test_cached_store(empty_v3_hierarchy(), mk_rev(val), 1);

    let epoch_v1 = hc.clear_epoch();
    hc.clear();
    let epoch_v2 = hc.clear_epoch();
    assert_ne!(epoch_v1, epoch_v2);

    // v2 publishes in the new epoch.
    assert!(hc.insert_if_epoch(
        epoch_v2,
        "https://example.com/a.zarr".into(),
        mk_entry("v2"),
        16
    ));
    // Late v1 attempts to publish with its stale epoch -> rejected, v2 preserved.
    assert!(!hc.insert_if_epoch(
        epoch_v1,
        "https://example.com/a.zarr".into(),
        mk_entry("v1"),
        16
    ));
    let got = hc
        .get_if("https://example.com/a.zarr", |e| Some(e.revision()))
        .unwrap();
    assert_eq!(got, mk_rev("v2"));
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[test]
fn range_cache_detached_leader_finish_ok_cannot_overwrite_post_clear_entry() {
    let cache = ZarrRemoteChunkCache::new(1024 * 1024);
    let uri = "https://example.com/a.zarr/c/0/0";
    let key: Arc<str> = Arc::from("https://example.com/a.zarr/c/0/0@0..16");

    // Leader 1 claims the range key before a cache clear.
    let mut claims_1 = cache.claim_many(uri, std::slice::from_ref(&key));
    let leader_1 = match claims_1.pop().unwrap() {
        RangeClaim::Owner(owner) => owner,
        other => panic!(
            "expected Owner for leader 1, got {}",
            matches!(other, RangeClaim::Hit(_))
        ),
    };

    // Cache is cleared while leader 1 is still in flight.
    cache.clear();

    // Leader 2 claims the same key in the new epoch and publishes fresh bytes.
    let mut claims_2 = cache.claim_many(uri, std::slice::from_ref(&key));
    let leader_2 = match claims_2.pop().unwrap() {
        RangeClaim::Owner(owner) => owner,
        _ => panic!("expected Owner for leader 2 after clear"),
    };
    leader_2.finish_ok(Bytes::from_static(b"fresh_v2"));
    assert_eq!(cache.get(&key), Some(Bytes::from_static(b"fresh_v2")));

    // Stale detached leader 1 finishes late — must NOT overwrite fresh_v2!
    leader_1.finish_ok(Bytes::from_static(b"stale_v1"));
    assert_eq!(
        cache.get(&key),
        Some(Bytes::from_static(b"fresh_v2")),
        "detached pre-clear leader must not overwrite post-clear cached bytes"
    );
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[test]
fn remote_chunk_cache_clear_epoch_gates_put_if_epoch() {
    let cache = ZarrRemoteChunkCache::new(1024 * 1024);
    let key: Arc<str> = Arc::from("https://example.com/a.zarr/c/0/0#tail");

    let epoch_0 = cache.clear_epoch();
    assert_eq!(epoch_0, cache.inner.clear_epoch());

    // `clear()` advances the single authoritative epoch on `self.inner` and rejects stale
    // `put_if_epoch` writes carrying `epoch_0`.
    cache.clear();
    let epoch_1 = cache.clear_epoch();
    assert_eq!(epoch_1, epoch_0 + 1);
    assert_eq!(epoch_1, cache.inner.clear_epoch());

    cache.put_if_epoch(Arc::clone(&key), Bytes::from_static(b"stale_v0"), epoch_0);
    assert_eq!(cache.get(&key), None);

    cache.put_if_epoch(Arc::clone(&key), Bytes::from_static(b"fresh_v1"), epoch_1);
    assert_eq!(cache.get(&key), Some(Bytes::from_static(b"fresh_v1")));

    // Subsequent `clear()` advances `clear_epoch()` again and rejects writes carrying `epoch_1`.
    cache.clear();
    let epoch_2 = cache.clear_epoch();
    assert_eq!(epoch_2, epoch_1 + 1);
    cache.put_if_epoch(Arc::clone(&key), Bytes::from_static(b"stale_v1"), epoch_1);
    assert_eq!(cache.get(&key), None);
    cache.put_if_epoch(Arc::clone(&key), Bytes::from_static(b"fresh_v2"), epoch_2);
    assert_eq!(cache.get(&key), Some(Bytes::from_static(b"fresh_v2")));
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[test]
fn shard_index_cache_detached_leader_put_index_if_fresh_cannot_overwrite() {
    let cache = ZarrShardIndexCache::new(1024 * 1024);
    let key: Arc<str> = Arc::from("https://example.com/a.zarr/c/0/0");

    // 1. Pre-clear leader 1 claims ownership of the shard tail flight.
    let leader_1 = match cache.claim_tail_flight(&key) {
        TailClaim::Owner(owner) => owner,
        TailClaim::Follower(_) => panic!("expected Owner for leader 1"),
    };
    assert_eq!(cache.inflight_len(), 1);

    // 2. `clear()` advances epoch and detaches leader 1 from its stripe.
    cache.clear();
    assert_eq!(cache.inflight_len(), 0);

    // 3. Post-clear leader 2 claims the same key and publishes fresh_v2.
    let leader_2 = match cache.claim_tail_flight(&key) {
        TailClaim::Owner(owner) => owner,
        TailClaim::Follower(_) => panic!("expected Owner for leader 2 after clear"),
    };
    leader_2.put_index_if_fresh(
        Arc::clone(&key),
        Bytes::from_static(b"fresh_v2"),
        100,
        Some("v2".to_string()),
    );
    leader_2.finish(Ok(None));
    assert_eq!(
        cache.get_with_validator(&key),
        Some((Bytes::from_static(b"fresh_v2"), 100, Some("v2".to_string())))
    );

    // 4. Stale pre-clear leader 1 attempts `put_index_if_fresh` — must NOT overwrite fresh_v2.
    leader_1.put_index_if_fresh(
        Arc::clone(&key),
        Bytes::from_static(b"stale_v1"),
        50,
        Some("v1".to_string()),
    );
    assert_eq!(
        cache.get_with_validator(&key),
        Some((Bytes::from_static(b"fresh_v2"), 100, Some("v2".to_string()))),
        "pre-clear detached leader must not overwrite post-clear shard index"
    );
    leader_1.finish(Ok(None));

    // 5. Same-epoch detachment check: verify `Arc::ptr_eq` active-leader identity guard
    //    independently of `clear_epoch` by detaching leader 3 via `tail_flights.clear_all()`
    //    without bumping `clear_epoch`, then letting replacement leader 4 publish.
    let leader_3 = match cache.claim_tail_flight(&key) {
        TailClaim::Owner(owner) => owner,
        TailClaim::Follower(_) => panic!("expected Owner for leader 3"),
    };
    cache.tail_flights.clear_all();
    assert_eq!(cache.inflight_len(), 0);

    let leader_4 = match cache.claim_tail_flight(&key) {
        TailClaim::Owner(owner) => owner,
        TailClaim::Follower(_) => panic!("expected Owner for leader 4 after detachment"),
    };
    leader_4.put_index_if_fresh(
        Arc::clone(&key),
        Bytes::from_static(b"fresh_v4"),
        200,
        Some("v4".to_string()),
    );
    // Detached leader 3 still has the same `start_epoch`, but fails `Arc::ptr_eq`.
    leader_3.put_index_if_fresh(
        Arc::clone(&key),
        Bytes::from_static(b"detached_v3"),
        150,
        Some("v3".to_string()),
    );
    assert_eq!(
        cache.get_with_validator(&key),
        Some((Bytes::from_static(b"fresh_v4"), 200, Some("v4".to_string()))),
        "same-epoch detached leader must fail active-leader identity check"
    );
    leader_4.finish(Ok(None));
    leader_3.finish(Ok(None));
    assert_eq!(cache.inflight_len(), 0);
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[test]
fn shard_index_cache_set_max_bytes_zero_detaches_tail_flights() {
    let cache = ZarrShardIndexCache::new(1024 * 1024);
    let key: Arc<str> = Arc::from("https://example.com/a.zarr/c/0/0");
    cache.put(Arc::clone(&key), Bytes::from_static(b"cached"), 64);
    let leader = match cache.claim_tail_flight(&key) {
        TailClaim::Owner(owner) => owner,
        TailClaim::Follower(_) => panic!("expected Owner for leader"),
    };
    assert_eq!(cache.inflight_len(), 1);
    assert_eq!(cache.len(), 1);

    cache.set_max_bytes(0);
    assert_eq!(cache.max_bytes(), 0);
    assert_eq!(cache.len(), 0);
    assert_eq!(cache.inflight_len(), 0);

    // Detached leader cannot publish even if budget is raised back later.
    cache.set_max_bytes(1024);
    leader.put_index_if_fresh(Arc::clone(&key), Bytes::from_static(b"stale"), 64, None);
    assert!(cache.get(&key).is_none());
    leader.finish(Ok(None));
}

#[test]
fn source_revision_encoding_and_icechunk_geo_cache_isolation_1986() {
    let root_with_marker = ZarrRootRevision::Remote {
        object: RootObject::ZarrJson,
        validator: Arc::from("\"etag#mgen:1|cfg:0\0\""),
    };
    let rev_g1 = ZarrSourceRevision::Mutable {
        root: root_with_marker.clone(),
        data_generation: DataGeneration(1),
    };
    let rev_g2 = ZarrSourceRevision::Mutable {
        root: root_with_marker.clone(),
        data_generation: DataGeneration(2),
    };
    assert_eq!(rev_g1.root_scope_key(), rev_g2.root_scope_key());
    assert_eq!(rev_g1.stable_etag_token(), rev_g2.stable_etag_token());
    assert_ne!(rev_g1.cache_scope_key(), rev_g2.cache_scope_key());
    assert_ne!(
        rev_g1.root_scope_key(),
        ZarrSourceRevision::Root(root_with_marker).root_scope_key()
    );

    let hc = ZarrHierarchyCache::new();
    let ice_cfg1 = ZarrSourceRevision::Icechunk {
        snapshot_id: Arc::from("snap-1"),
        config_digest: Some(Arc::from("cfg:1")),
    };
    let ice_cfg2 = ZarrSourceRevision::Icechunk {
        snapshot_id: Arc::from("snap-1"),
        config_digest: Some(Arc::from("cfg:2")),
    };
    let ice_none = ZarrSourceRevision::Icechunk {
        snapshot_id: Arc::from("snap-1"),
        config_digest: None,
    };
    hc.insert_and_evict(
        "https://example.com/repo#snap:snap-1".into(),
        test_cached_store(empty_v3_hierarchy(), ice_cfg1.clone(), 1),
        8,
    );
    assert!(
        hc.geo_cache_for("https://example.com/repo", &ice_cfg1)
            .is_some()
    );
    assert!(
        hc.geo_cache_for("https://example.com/repo", &ice_cfg2)
            .is_none()
    );
    assert!(
        hc.geo_cache_for("https://example.com/repo", &ice_none)
            .is_none()
    );
}

#[test]
fn zarr_geo_cache_clear_blocks_stale_geo_and_multiscale_publish() {
    let gc = ZarrGeoCache::new();
    let start_epoch = gc.clear_epoch();
    gc.clear();
    assert_ne!(gc.clear_epoch(), start_epoch);

    let dummy_geo = Arc::new(ZarrGeo {
        crs: cogzilla_zarr::ZarrCrs {
            model: cogzilla_proj::CrsModel::WGS84,
            epsg: Some(4326),
            description: "EPSG:4326".into(),
        },
        grid: cogzilla_zarr::ZarrGrid::Regular(cogzilla_raster::Affine2D::from_gdal([
            0.0, 1.0, 0.0, 0.0, 0.0, -1.0,
        ])),
        width: 16,
        height: 16,
        bounds: [0.0, -16.0, 16.0, 0.0],
        x_dim: "x".into(),
        y_dim: "y".into(),
        lon_0_360: false,
        lon_wrap_shift: 0,
    });
    assert!(!gc.insert_if_epoch(start_epoch, ("".into(), "var".into()), dummy_geo));
    assert!(gc.is_empty());

    gc.insert_multiscale_if_epoch(start_epoch, "var".into(), None);
    assert!(gc.multiscales.is_empty());
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[tokio::test]
async fn decoded_chunk_cache_claim_many_coalesces_and_respects_clear() {
    use cogzilla_zarr::{DecodedChunkClaim, DecodedFlightResult, ValidatedChunkEntry};

    let cache = ZarrDecodedChunkCache::new(1024 * 1024);
    let epoch = cache.clear_epoch();
    let key: Arc<str> = Arc::from("https://example.com/a.zarr/c/0/0#p:2,3;0=0,1=0");

    // 1. First caller owns the flight; second caller joins as follower.
    let mut c1 = cache
        .claim_many("grp", std::slice::from_ref(&key), epoch)
        .unwrap();
    let owner = match c1.pop().unwrap() {
        DecodedChunkClaim::Owner(leader) => leader,
        _ => panic!("expected Owner for first caller"),
    };
    let mut c2 = cache
        .claim_many("grp", std::slice::from_ref(&key), epoch)
        .unwrap();
    let follower_fut = match c2.pop().unwrap() {
        DecodedChunkClaim::Follower(fut) => fut,
        _ => panic!("expected Follower for concurrent caller"),
    };

    let entry = Arc::new(ValidatedChunkEntry::new(
        vec![7u8; 64],
        Some("etag-1".into()),
    ));
    owner.finish(DecodedFlightResult::Ready(Arc::clone(&entry)));

    match follower_fut.await {
        Some(DecodedFlightResult::Ready(got)) => {
            assert_eq!(got.payload, entry.payload);
            assert_eq!(got.validator, entry.validator);
        }
        _ => panic!("follower did not receive published decoded entry"),
    }

    // 2. Subsequent caller gets an immediate cache hit.
    let mut c3 = cache
        .claim_many("grp", std::slice::from_ref(&key), epoch)
        .unwrap();
    match c3.pop().unwrap() {
        DecodedChunkClaim::Hit(got) => assert_eq!(got.payload, entry.payload),
        _ => panic!("expected Hit after leader publication"),
    }

    // 3. Stale leader detached by `clear()` cannot overwrite post-clear entry.
    cache.clear();
    let epoch2 = cache.clear_epoch();
    assert!(
        cache
            .claim_many("grp", std::slice::from_ref(&key), epoch)
            .is_none()
    );
    let mut c_old = cache
        .claim_many("grp", std::slice::from_ref(&key), epoch2)
        .unwrap();
    let old_owner = match c_old.pop().unwrap() {
        DecodedChunkClaim::Owner(leader) => leader,
        _ => panic!("expected Owner after clear"),
    };
    cache.clear();
    let epoch3 = cache.clear_epoch();
    let fresh = Arc::new(ValidatedChunkEntry::unvalidated(vec![9u8; 64]));
    cache.put_if_epoch(Arc::clone(&key), Arc::clone(&fresh), epoch3);
    old_owner.finish(DecodedFlightResult::Ready(Arc::new(
        ValidatedChunkEntry::unvalidated(vec![1u8; 64]),
    )));
    assert_eq!(cache.get(&key).unwrap().payload, fresh.payload);
}
