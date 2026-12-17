use super::*;

#[test]
fn gpu_slab_cache_lru_eviction_and_stats() {
    let Some(ctx) = crate::context::test_gpu_context("gpu_slab_cache_lru_eviction_and_stats")
    else {
        return;
    };
    // Each 512x512 f32 slab is 1 MiB; cap at 2 MiB so 3rd insert evicts LRU.
    let cache = GpuSlabCache::new(2 * 1024 * 1024);
    let data = vec![1.0f32; 512 * 512];

    let k0 = SlabKey {
        domain: SlabKey::DOMAIN_COG,
        owner_id: 1,
        dataset_id: 1,
        ifd_idx: 0,
        decode_mask: DecodeMask::Apply,
        band: 0,
        tx: 0,
        ty: 0,
        grid_w: 1,
        grid_h: 1,
    };
    let k1 = SlabKey {
        domain: SlabKey::DOMAIN_COG,
        owner_id: 1,
        dataset_id: 1,
        ifd_idx: 0,
        decode_mask: DecodeMask::Apply,
        band: 0,
        tx: 1,
        ty: 0,
        grid_w: 1,
        grid_h: 1,
    };
    let k2 = SlabKey {
        domain: SlabKey::DOMAIN_COG,
        owner_id: 1,
        dataset_id: 1,
        ifd_idx: 0,
        decode_mask: DecodeMask::Apply,
        band: 0,
        tx: 2,
        ty: 0,
        grid_w: 1,
        grid_h: 1,
    };

    let _ = cache
        .get_or_upload(k0, &data, 512, 512, 512, &ctx.device)
        .unwrap();
    let _ = cache
        .get_or_upload(k1, &data, 512, 512, 512, &ctx.device)
        .unwrap();
    // Touch k0 so k1 becomes LRU
    assert!(cache.get(&k0).is_some());
    let _ = cache
        .get_or_upload(k2, &data, 512, 512, 512, &ctx.device)
        .unwrap();

    let st = cache.stats();
    assert_eq!(st.entries, 2);
    assert_eq!(st.evictions, 1);
    assert_eq!(st.hits, 1);
    assert_eq!(st.misses, 3);
    assert!(cache.get(&k0).is_some());
    assert!(cache.get(&k1).is_none());
    assert!(cache.get(&k2).is_some());
}

#[test]
fn slab_key_domain_constants_and_field_distinctness() {
    use std::collections::HashSet;

    assert_ne!(SlabKey::DOMAIN_COG, SlabKey::DOMAIN_ZARR);

    let base = SlabKey {
        domain: SlabKey::DOMAIN_COG,
        owner_id: 42,
        dataset_id: 42,
        ifd_idx: 1,
        decode_mask: DecodeMask::Apply,
        band: 2,
        tx: 10,
        ty: 20,
        grid_w: 4,
        grid_h: 4,
    };
    let variants = [
        base,
        SlabKey {
            domain: SlabKey::DOMAIN_ZARR,
            ..base
        },
        SlabKey {
            dataset_id: u64::MAX,
            ..base
        },
        SlabKey {
            ifd_idx: u16::MAX,
            ..base
        },
        SlabKey {
            decode_mask: DecodeMask::Bypass,
            ..base
        },
        SlabKey {
            band: u16::MAX,
            ..base
        },
        SlabKey {
            tx: u32::MAX,
            ..base
        },
        SlabKey {
            ty: u32::MAX,
            ..base
        },
        SlabKey {
            grid_w: u32::MAX,
            ..base
        },
        SlabKey {
            grid_h: u32::MAX,
            ..base
        },
    ];

    let set: HashSet<SlabKey> = variants.into_iter().collect();
    assert_eq!(set.len(), variants.len());
}

#[test]
fn multi_band_slab_key_distinctness_and_band_order_sensitivity() {
    use std::collections::HashSet;

    let base = MultiBandSlabKey {
        domain: SlabKey::DOMAIN_COG,
        owner_id: 7,
        dataset_id: 7,
        ifd_idx: 0,
        decode_mask: DecodeMask::Apply,
        num_bands: 3,
        bands: [1, 2, 3, 0, 0, 0, 0, 0],
        tx: 0,
        ty: 0,
        grid_w: 2,
        grid_h: 2,
    };
    let reordered_bands = MultiBandSlabKey {
        bands: [3, 2, 1, 0, 0, 0, 0, 0],
        ..base
    };
    let different_count = MultiBandSlabKey {
        num_bands: 4,
        ..base
    };
    let different_domain = MultiBandSlabKey {
        domain: SlabKey::DOMAIN_ZARR,
        ..base
    };
    let different_mask = MultiBandSlabKey {
        decode_mask: DecodeMask::Bypass,
        ..base
    };

    let set: HashSet<MultiBandSlabKey> = [
        base,
        reordered_bands,
        different_count,
        different_domain,
        different_mask,
    ]
    .into_iter()
    .collect();
    assert_eq!(set.len(), 5);
}

#[test]
fn lru_byte_cache_enforces_min_capacity_and_rejects_oversized_entries() {
    let default_stats = GpuCacheStats::default();
    assert_eq!(default_stats.entries, 0);
    assert_eq!(default_stats.used_bytes, 0);
    assert_eq!(default_stats.max_bytes, 0);
    assert_eq!(default_stats.hits, 0);
    assert_eq!(default_stats.misses, 0);
    assert_eq!(default_stats.evictions, 0);

    // Capacities below 1 MiB clamp up to 1 MiB.
    let cache: LruByteCache<SlabKey, u32> = LruByteCache::new(0);
    assert_eq!(cache.stats().max_bytes, 1024 * 1024);

    let k_fit = SlabKey {
        domain: SlabKey::DOMAIN_COG,
        owner_id: 1,
        dataset_id: 1,
        ifd_idx: 0,
        decode_mask: DecodeMask::Apply,
        band: 0,
        tx: 0,
        ty: 0,
        grid_w: 1,
        grid_h: 1,
    };
    let k_huge = SlabKey { tx: 1, ..k_fit };

    cache.insert(k_fit, Arc::new(10), 512 * 1024);
    // Oversized entry (> 1 MiB) is ignored and must not evict existing entries.
    cache.insert(k_huge, Arc::new(99), 1024 * 1024 + 1);

    let st = cache.stats();
    assert_eq!(st.entries, 1);
    assert_eq!(st.used_bytes, 512 * 1024);
    assert_eq!(st.evictions, 0);
    assert_eq!(cache.get(&k_fit).as_deref(), Some(&10));
    assert!(cache.get(&k_huge).is_none());
}

#[test]
fn lru_byte_cache_eviction_replacement_clear_and_retain_keys() {
    let mib = 1024 * 1024;
    let cache: LruByteCache<SlabKey, u32> = LruByteCache::new(2 * mib);

    let mk = |dataset_id, tx| SlabKey {
        domain: SlabKey::DOMAIN_COG,
        owner_id: dataset_id,
        dataset_id,
        ifd_idx: 0,
        decode_mask: DecodeMask::Apply,
        band: 0,
        tx,
        ty: 0,
        grid_w: 1,
        grid_h: 1,
    };
    let k0 = mk(1, 0);
    let k1 = mk(1, 1);
    let k2 = mk(2, 0);

    cache.insert(k0, Arc::new(100), mib);
    cache.insert(k1, Arc::new(200), mib);
    // Replacing an existing key updates bytes without counting as an eviction.
    cache.insert(k0, Arc::new(101), mib / 2);
    assert_eq!(cache.stats().used_bytes, mib + mib / 2);
    assert_eq!(cache.stats().evictions, 0);
    assert_eq!(cache.get(&k0).as_deref(), Some(&101));

    // Inserting k2 (1 MiB) exceeds 2 MiB -> evicts LRU (k1, since k0 was just hit).
    cache.insert(k2, Arc::new(300), mib);
    assert_eq!(cache.stats().evictions, 1);
    assert!(cache.get(&k1).is_none());
    assert_eq!(cache.get(&k0).as_deref(), Some(&101));
    assert_eq!(cache.get(&k2).as_deref(), Some(&300));

    // retain_keys evicts only dataset 1, keeping dataset 2 and adjusting used_bytes.
    cache.retain_keys(|k| k.dataset_id != 1);
    assert_eq!(cache.stats().entries, 1);
    assert_eq!(cache.stats().used_bytes, mib);
    assert!(cache.get(&k0).is_none());
    assert_eq!(cache.get(&k2).as_deref(), Some(&300));

    // clear resets entries and used_bytes while preserving cumulative counters.
    let before_clear = cache.stats();
    cache.clear();
    let after_clear = cache.stats();
    assert_eq!(after_clear.entries, 0);
    assert_eq!(after_clear.used_bytes, 0);
    assert_eq!(after_clear.hits, before_clear.hits);
    assert_eq!(after_clear.misses, before_clear.misses);
    assert_eq!(after_clear.evictions, before_clear.evictions);
}

#[test]
fn evict_cog_dataset_removes_override_folded_slabs_without_touching_zarr_3358() {
    let mib = 1024 * 1024;
    let cache: LruByteCache<SlabKey, u32> = LruByteCache::new(8 * mib);

    let cog10_base = SlabKey {
        domain: SlabKey::DOMAIN_COG,
        owner_id: 10,
        dataset_id: 10,
        ifd_idx: 0,
        decode_mask: DecodeMask::Apply,
        band: 0,
        tx: 0,
        ty: 0,
        grid_w: 1,
        grid_h: 1,
    };
    let cog10_override = SlabKey {
        dataset_id: 0xDEAD_BEEF_1234_5678,
        ..cog10_base
    };
    let cog20 = SlabKey {
        owner_id: 20,
        dataset_id: 20,
        ..cog10_base
    };
    let zarr10 = SlabKey {
        domain: SlabKey::DOMAIN_ZARR,
        owner_id: 10,
        dataset_id: 10,
        ..cog10_base
    };

    cache.insert(cog10_base, Arc::new(1), mib);
    cache.insert(cog10_override, Arc::new(2), mib);
    cache.insert(cog20, Arc::new(3), mib);
    cache.insert(zarr10, Arc::new(4), mib);

    cache.retain_keys(|k| {
        !(k.domain == SlabKey::DOMAIN_COG && (k.owner_id == 10 || k.dataset_id == 10))
    });

    assert!(cache.get(&cog10_base).is_none());
    assert!(cache.get(&cog10_override).is_none());
    assert_eq!(cache.get(&cog20).as_deref(), Some(&3));
    assert_eq!(cache.get(&zarr10).as_deref(), Some(&4));
}
