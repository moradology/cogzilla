use super::*;
use cogzilla_codec::{AlignedF32Slab, BandData, BlockStats};
use cogzilla_pmtiles::{Compression, TileType};

struct DummyRangeReader;

impl PmTilesRangeReader for DummyRangeReader {
    fn fetch_range_validated<'a>(
        &'a self,
        _start: u64,
        _end: u64,
        _validator: Option<&'a RemoteValidator>,
    ) -> Pin<Box<dyn Future<Output = Result<RangeResponse, IoError>> + Send + 'a>> {
        Box::pin(async { Err(IoError::Transport("dummy".into())) })
    }
}

fn dummy_header() -> PmTilesHeader {
    PmTilesHeader {
        root_dir_offset: 127,
        root_dir_bytes: 0,
        json_metadata_offset: 0,
        json_metadata_bytes: 0,
        leaf_dirs_offset: 0,
        leaf_dirs_bytes: 0,
        tile_data_offset: 127,
        tile_data_bytes: 0,
        addressed_tiles_count: 0,
        tile_entries_count: 0,
        tile_contents_count: 0,
        clustered: true,
        internal_compression: Compression::None,
        tile_compression: Compression::None,
        tile_type: TileType::Png,
        min_zoom: 0,
        max_zoom: 0,
        min_lon_e7: -180_0000000,
        min_lat_e7: -85_0000000,
        max_lon_e7: 180_0000000,
        max_lat_e7: 85_0000000,
        center_zoom: 0,
        center_lon_e7: 0,
        center_lat_e7: 0,
    }
}

fn dummy_opened(store_id: u64, url: &str, stamp: u64) -> Arc<OpenedPmTiles> {
    Arc::new(OpenedPmTiles {
        store_id,
        url: url.to_string(),
        cache_url: url.to_string(),
        backend: PmTilesBackend::Generic(Arc::new(DummyRangeReader)),
        header: dummy_header(),
        root_dir: Vec::new(),
        metadata: tokio::sync::OnceCell::new(),
        validator: "v1".to_string(),
        remote_validator: None,
        freshness: PmTilesFreshness::Immutable,
        last_used: AtomicU64::new(stamp),
    })
}

#[test]
fn archive_cache_evicts_cold_entries_and_preserves_hot_entries() {
    let cache = PmTilesArchiveCache::new();
    let max_entries = 4usize;

    for url in ["a.pmtiles", "b.pmtiles", "c.pmtiles", "d.pmtiles"] {
        let stamp = cache.budget.touch();
        cache.insert_and_evict(
            archive_cache_key(1, url),
            dummy_opened(1, url, stamp),
            max_entries,
        );
    }
    assert_eq!(cache.len(), max_entries);

    // Touch a.pmtiles so b.pmtiles becomes the coldest entry.
    let entry_a = cache.get_entry(1, "a.pmtiles").expect("a.pmtiles present");
    cache.touch(&entry_a);

    // Insert past capacity: only cold b.pmtiles is evicted; hot a.pmtiles survives.
    let stamp_e = cache.budget.touch();
    cache.insert_and_evict(
        archive_cache_key(1, "e.pmtiles"),
        dummy_opened(1, "e.pmtiles", stamp_e),
        max_entries,
    );
    assert_eq!(cache.len(), max_entries);
    assert!(cache.get_entry(1, "b.pmtiles").is_none());
    assert!(cache.get_entry(1, "a.pmtiles").is_some());
    assert!(cache.get_entry(1, "c.pmtiles").is_some());
    assert!(cache.get_entry(1, "d.pmtiles").is_some());
    assert!(cache.get_entry(1, "e.pmtiles").is_some());

    let url = "f.pmtiles";
    cache.insert_and_evict(
        archive_cache_key(1, url),
        dummy_opened(1, url, cache.budget.touch()),
        0,
    );
    assert!(
        cache.is_empty(),
        "a zero store limit drains all retained entries"
    );

    cache.clear();
    assert_eq!(cache.len(), 0);
    assert!(cache.is_empty());
}

#[test]
fn leaf_dir_cache_evicts_cold_entries_and_clear_resets_accounting() {
    let entry_size = (4 * std::mem::size_of::<DirEntry>() + "leaf_a".len() + 64) as u64;
    let max_bytes = entry_size * 4;
    let cache = PmTilesLeafDirCache::new(max_bytes);
    let mk_dir = || {
        Arc::new(vec![
            DirEntry {
                tile_id: 0,
                offset: 0,
                length: 10,
                run_length: 1,
            };
            4
        ])
    };

    for key in ["leaf_a", "leaf_b", "leaf_c", "leaf_d"] {
        cache.put(Arc::from(key), mk_dir());
    }
    assert_eq!(cache.current_bytes(), max_bytes);

    // Touch leaf_a so leaf_b is coldest.
    assert!(cache.get("leaf_a").is_some());

    // Insert past budget: cold leaf_b evicts while hot leaf_a and new leaf_e survive.
    cache.put(Arc::from("leaf_e"), mk_dir());
    assert!(cache.current_bytes() <= max_bytes);
    assert!(cache.get("leaf_b").is_none());
    assert!(cache.get("leaf_a").is_some());
    assert!(cache.get("leaf_e").is_some());

    cache.clear();
    assert_eq!(cache.current_bytes(), 0);
    assert!(cache.get("leaf_a").is_none());
}

#[test]
fn decoded_tile_cache_evicts_cold_entries_and_clear_resets_accounting() {
    let mk_tile = || {
        let mut slab = AlignedF32Slab::new_uninit(64);
        slab.as_mut_slice().fill(1.0);
        Some(CachedDecodedTile::Elevation(Arc::new(DecodedBand {
            width: 8,
            height: 8,
            data: BandData::F32(slab),
            stats: BlockStats {
                all_nodata: false,
                no_nodata: true,
                min: 1.0,
                max: 1.0,
            },
        })))
    };
    let entry_size = (64 * std::mem::size_of::<f32>() + "tile_a".len() + 64) as u64;
    let max_bytes = entry_size * 4;
    let cache = PmTilesDecodedTileCache::new(max_bytes);

    for key in ["tile_a", "tile_b", "tile_c", "tile_d"] {
        cache.put(Arc::from(key), mk_tile());
    }
    assert_eq!(cache.current_bytes(), max_bytes);

    // Touch tile_a so tile_b is coldest.
    assert!(cache.get("tile_a").is_some());

    // Insert past budget: cold tile_b evicts while hot tile_a and new tile_e survive.
    cache.put(Arc::from("tile_e"), mk_tile());
    assert!(cache.current_bytes() <= max_bytes);
    assert!(cache.get("tile_b").is_none());
    assert!(cache.get("tile_a").is_some());
    assert!(cache.get("tile_e").is_some());

    cache.clear();
    assert_eq!(cache.current_bytes(), 0);
    assert!(cache.get("tile_a").is_none());
}

#[tokio::test]
async fn pmtiles_instance_scoped_eviction_preserves_newer_entry() {
    use cogzilla_io::MemoryByteStore;

    struct ConstValidatorReader {
        etag: Arc<std::sync::RwLock<Option<String>>>,
    }

    impl PmTilesRangeReader for ConstValidatorReader {
        fn fetch_range_validated<'a>(
            &'a self,
            _start: u64,
            _end: u64,
            validator: Option<&'a RemoteValidator>,
        ) -> Pin<Box<dyn Future<Output = Result<RangeResponse, IoError>> + Send + 'a>> {
            let current = self.etag.read().unwrap().clone();
            let expected = validator.and_then(|v| v.etag.clone());
            Box::pin(async move {
                if let Some(exp) = expected
                    && current.as_deref() != Some(exp.as_str())
                {
                    return Err(IoError::SourceChanged {
                        url: "mem://evict.pmtiles".into(),
                    });
                }
                Ok(RangeResponse {
                    bytes: Bytes::from_static(b"x"),
                    total_size: Some(1),
                    etag: current,
                    last_modified: None,
                })
            })
        }
    }

    let store = MemoryByteStore::new();
    let pmtiles = PmTilesState::new();
    let uri = "mem://evict.pmtiles";

    let live_etag = Arc::new(std::sync::RwLock::new(Some("\"v1\"".to_string())));
    let rv = RemoteValidator {
        etag: Some("\"v1\"".to_string()),
        last_modified: None,
    };
    let remote_a = Arc::new(OpenedPmTiles {
        store_id: store.store_id(),
        url: uri.to_string(),
        cache_url: uri.to_string(),
        backend: PmTilesBackend::Generic(Arc::new(ConstValidatorReader {
            etag: Arc::clone(&live_etag),
        })),
        header: dummy_header(),
        root_dir: Vec::new(),
        metadata: tokio::sync::OnceCell::new(),
        validator: "http:\"v1\"::1".to_string(),
        remote_validator: Some(rv.clone()),
        freshness: PmTilesFreshness::Revalidatable {
            validator: rv,
            opened_at: Instant::now(),
            last_checked_ms: AtomicU64::new(0),
            revalidate_lock: tokio::sync::Mutex::new(()),
        },
        last_used: AtomicU64::new(1),
    });
    pmtiles.archive_cache.insert_and_evict(
        archive_cache_key(store.store_id(), uri),
        Arc::clone(&remote_a),
        16,
    );
    assert!(
        is_cached_archive_fresh(&store, &pmtiles, &remote_a)
            .await
            .expect("Revalidatable freshness check matches v1")
    );
    assert!(
        pmtiles
            .archive_cache
            .get_entry(store.store_id(), uri)
            .is_some()
    );

    // Instance-scoped eviction: install B, then trigger SourceChanged on late A -> B stays!
    *live_etag.write().unwrap() = Some("\"v2\"".to_string());
    let remote_b = dummy_opened(store.store_id(), uri, 2);
    pmtiles.archive_cache.insert_and_evict(
        archive_cache_key(store.store_id(), uri),
        Arc::clone(&remote_b),
        16,
    );

    let late_err = remote_a.fetch_range(&pmtiles, 0, 1).await.unwrap_err();
    assert!(matches!(late_err.root(), IoError::SourceChanged { .. }));
    let still_cached = pmtiles
        .archive_cache
        .get_entry(store.store_id(), uri)
        .expect("late SourceChanged on A must not evict already-installed B");
    assert!(Arc::ptr_eq(&still_cached, &remote_b));

    // Freshness check on stale A also must not evict already-installed B.
    assert!(
        !is_cached_archive_fresh(&store, &pmtiles, &remote_a)
            .await
            .expect("Revalidatable freshness check detects v1 -> v2 change")
    );
    let still_cached_after_freshness = pmtiles
        .archive_cache
        .get_entry(store.store_id(), uri)
        .expect("stale freshness check on A must not evict B");
    assert!(Arc::ptr_eq(&still_cached_after_freshness, &remote_b));

    // Evicting B itself succeeds.
    assert!(
        pmtiles
            .archive_cache
            .remove_if_same(store.store_id(), uri, &remote_b)
    );
    assert!(
        pmtiles
            .archive_cache
            .get_entry(store.store_id(), uri)
            .is_none()
    );
}

#[tokio::test]
async fn generic_revalidate_requires_all_pinned_validators_to_match() {
    struct DualValidatorReader {
        etag: Option<String>,
        last_modified: Option<String>,
    }
    impl PmTilesRangeReader for DualValidatorReader {
        fn fetch_range_validated<'a>(
            &'a self,
            _start: u64,
            _end: u64,
            _validator: Option<&'a RemoteValidator>,
        ) -> Pin<Box<dyn Future<Output = Result<RangeResponse, IoError>> + Send + 'a>> {
            let etag = self.etag.clone();
            let last_modified = self.last_modified.clone();
            Box::pin(async move {
                Ok(RangeResponse {
                    bytes: Bytes::from_static(b"x"),
                    etag,
                    last_modified,
                    total_size: Some(1),
                })
            })
        }
    }

    let pinned = RemoteValidator {
        etag: Some("\"v1\"".to_string()),
        last_modified: Some("Mon, 01 Jan 2025 00:00:00 GMT".to_string()),
    };

    // Both match -> Fresh (true).
    let matching = DualValidatorReader {
        etag: Some("\"v1\"".to_string()),
        last_modified: Some("Mon, 01 Jan 2025 00:00:00 GMT".to_string()),
    };
    assert!(matching.revalidate(&pinned).await.unwrap());

    // Same-second replacement: Last-Modified matches, ETag changed -> Changed (false).
    let same_second_replaced = DualValidatorReader {
        etag: Some("\"v2\"".to_string()),
        last_modified: Some("Mon, 01 Jan 2025 00:00:00 GMT".to_string()),
    };
    assert!(!same_second_replaced.revalidate(&pinned).await.unwrap());

    // ETag matches, Last-Modified changed -> Changed (false).
    let lm_changed = DualValidatorReader {
        etag: Some("\"v1\"".to_string()),
        last_modified: Some("Mon, 01 Jan 2025 00:00:01 GMT".to_string()),
    };
    assert!(!lm_changed.revalidate(&pinned).await.unwrap());
}
