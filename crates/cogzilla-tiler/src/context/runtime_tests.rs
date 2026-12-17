#[cfg(feature = "pmtiles")]
use std::sync::atomic::Ordering;

use super::*;
use cogzilla_io::MemoryByteStore;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn run_heavy_cpu_inside_local_set_does_not_panic() {
    let ctx = TilerContext::new(MemoryByteStore::new(), 1024 * 1024);
    let local = tokio::task::LocalSet::new();
    let out = local
        .run_until(async {
            let direct = ctx.run_heavy_cpu(|| 42u32).await;
            let spawned =
                tokio::task::spawn_local(async move { ctx.run_heavy_cpu(|| 100u32).await })
                    .await
                    .expect("spawn_local task must not panic");
            direct + spawned
        })
        .await;
    assert_eq!(out, 142);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn block_in_place_propagates_closure_panic() {
    let res = std::panic::catch_unwind(|| {
        block_in_place_if_multithread(true, || -> u32 {
            panic!("inner closure panic");
        })
    });
    assert!(res.is_err(), "panic inside closure must still propagate");
}

#[tokio::test]
async fn distinct_tiler_contexts_isolate_cpu_semaphore_and_pmtiles_state() {
    let ctx_a = TilerContext::new(MemoryByteStore::new(), 1024 * 1024).with_cpu_render_permits(1);
    let ctx_b = TilerContext::new(MemoryByteStore::new(), 1024 * 1024).with_cpu_render_permits(3);

    assert_eq!(ctx_a.cpu_render_semaphore().available_permits(), 1);
    assert_eq!(ctx_b.cpu_render_semaphore().available_permits(), 3);
    assert!(!Arc::ptr_eq(
        ctx_a.cpu_render_semaphore(),
        ctx_b.cpu_render_semaphore()
    ));

    // Exhausting ctx_a's permit must not block ctx_b's heavy render.
    let _held = ctx_a
        .cpu_render_semaphore()
        .acquire()
        .await
        .expect("acquire ctx_a permit");
    assert_eq!(ctx_a.cpu_render_semaphore().available_permits(), 0);
    let val = ctx_b
        .run_cpu_render(512, ResampleMode::Cubic, || 77u32)
        .await;
    assert_eq!(val, 77);
    assert_eq!(ctx_b.cpu_render_semaphore().available_permits(), 3);

    // `run_heavy_cpu_render` unconditionally acquires a permit from `cpu_render_semaphore`
    // so heavy `256x256` renders (such as `expr_vm`) cannot bypass gating or starve Tokio workers.
    let available_during_heavy = ctx_b
        .run_heavy_cpu_render(|| ctx_b.cpu_render_semaphore().available_permits())
        .await;
    assert_eq!(available_during_heavy, 2);
    assert_eq!(ctx_b.cpu_render_semaphore().available_permits(), 3);

    // PMTiles state is also independent per TilerContext.
    #[cfg(feature = "pmtiles")]
    {
        assert!(!Arc::ptr_eq(&ctx_a.pmtiles, &ctx_b.pmtiles));
        ctx_a
            .pmtiles
            .metrics
            .tiles_fetched
            .fetch_add(5, Ordering::Relaxed);
        assert_eq!(
            ctx_a.pmtiles.metrics.tiles_fetched.load(Ordering::Relaxed),
            5
        );
        assert_eq!(
            ctx_b.pmtiles.metrics.tiles_fetched.load(Ordering::Relaxed),
            0
        );
    }
}

#[cfg(feature = "mosaic")]
#[test]
fn catalog_caches_mosaicjson_cache_evicts_lru_without_clear_all() {
    let caches = CatalogCaches::new();
    let mj = Arc::new(
        cogzilla_catalog::MosaicJsonCatalog::from_json_str(
            r#"{"mosaicjson":"0.0.2","minzoom":0,"maxzoom":1,"bounds":[-180,-85,180,85],"quadkey_zoom":1,"tiles":{"0":["https://example.com/a.tif"]}}"#,
        )
        .expect("valid minimal mosaicjson"),
    );

    for i in 0..MAX_MOSAICJSON_CACHE_ENTRIES {
        caches
            .mosaicjson_cache
            .insert(format!("mosaic-{i}"), Arc::clone(&mj));
    }
    assert_eq!(caches.mosaicjson_cache.len(), MAX_MOSAICJSON_CACHE_ENTRIES);

    // Touch mosaic-0 so mosaic-1 becomes the coldest entry.
    assert!(caches.mosaicjson_cache.get("mosaic-0").is_some());

    // Inserting the (N+1)th distinct entry must evict only mosaic-1 (coldest), keeping
    // mosaic-0 and all other warm entries intact.
    let extra = format!("mosaic-{MAX_MOSAICJSON_CACHE_ENTRIES}");
    caches
        .mosaicjson_cache
        .insert(extra.clone(), Arc::clone(&mj));
    assert_eq!(caches.mosaicjson_cache.len(), MAX_MOSAICJSON_CACHE_ENTRIES);
    assert!(caches.mosaicjson_cache.contains_key("mosaic-0"));
    assert!(!caches.mosaicjson_cache.contains_key("mosaic-1"));
    assert!(caches.mosaicjson_cache.contains_key("mosaic-2"));
    assert!(caches.mosaicjson_cache.contains_key(&extra));

    #[cfg(not(target_arch = "wasm32"))]
    {
        let cache: BoundedValidatedCache<&'static str, 8> = BoundedValidatedCache::new(8);
        let stale = CacheValidator::Local(LocalStamp::AlwaysStale);
        let fresh = CacheValidator::Remote {
            fetched_at: std::time::Instant::now(),
        };
        cache.insert_with_validator("k".into(), Arc::new("v0"), stale.clone());
        assert!(cache.get_fresh("k", "https://example.invalid/k").is_none());
        assert!(!cache.contains_key("k"));

        cache.insert_with_validator("k".into(), Arc::new("v1-stale"), stale);
        let mut checks = 0usize;
        let hit = cache.get_fresh_with("k", |v| {
            checks += 1;
            if checks == 1 {
                cache.insert_with_validator("k".into(), Arc::new("v2-fresh"), fresh.clone());
            }
            v.is_fresh("https://example.invalid/k")
        });
        assert_eq!(hit.as_deref(), Some(&"v2-fresh"));
        assert_eq!(checks, 2);
        assert_eq!(
            cache.get_fresh("k", "https://example.invalid/k").as_deref(),
            Some(&"v2-fresh")
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn two_lane_compute_scheduling_keeps_full_tile_permits_and_caps_heavy_lane() {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let store = cogzilla_io::CogStore::builder()
        .cache_mb(4)
        .working_mem(Arc::new(cogzilla_rt::WorkingMemoryBudget::new(
            4 * 1024 * 1024,
        )))
        .build();
    let ctx = TilerContext::new(store, 0);
    assert!(
        Arc::ptr_eq(&ctx.heavy_lane_sem, &ctx.store.heavy_cpu_sem),
        "TilerContext and CogStore must share one authoritative heavy-lane semaphore (#1625)"
    );
    let (_, store_wm, store_wm_configured) = ctx
        .store
        .native_execution_resources()
        .expect("CogStore exposes native execution resources");
    assert!(store_wm_configured);
    assert!(ctx.working_mem_configured);
    assert!(
        Arc::ptr_eq(&ctx.working_mem, &store_wm),
        "TilerContext::new(CogStore, 0) must inherit store's working_mem"
    );
    #[cfg(feature = "zarr")]
    assert!(
        Arc::ptr_eq(&ctx.zarr_caches.working_mem, &store_wm),
        "TilerContext::new(CogStore, 0) must propagate working_mem to zarr_caches"
    );
    #[cfg(feature = "pmtiles")]
    assert!(
        Arc::ptr_eq(&ctx.pmtiles.working_mem.read().unwrap(), &store_wm),
        "TilerContext::new(CogStore, 0) must propagate working_mem to pmtiles"
    );
    // Explicitly unlimited (0 MiB) keeps working_mem_configured = true, while default keeps false.
    let explicit_unlimited = TilerContext::new(
        cogzilla_io::CogStore::builder()
            .working_mem(Arc::new(cogzilla_rt::WorkingMemoryBudget::unlimited()))
            .build(),
        0,
    );
    assert!(explicit_unlimited.working_mem_configured);
    let implicit_unlimited = TilerContext::new(cogzilla_io::CogStore::builder().build(), 0);
    assert!(!implicit_unlimited.working_mem_configured);
    assert_eq!(ctx.cpu_render_semaphore().available_permits(), cores);
    assert_eq!(
        ctx.heavy_lane_sem.available_permits(),
        cogzilla_io::internal::heavy_lane_permits(cores)
    );

    let two_core =
        TilerContext::new(MemoryByteStore::new(), 1024 * 1024).with_cpu_render_permits(2);
    assert_eq!(two_core.cpu_render_semaphore().available_permits(), 2);
    assert_eq!(two_core.heavy_lane_sem.available_permits(), 2);

    let bounded =
        Arc::new(TilerContext::new(MemoryByteStore::new(), 1024 * 1024).with_cpu_render_permits(4));
    assert_eq!(bounded.cpu_render_semaphore().available_permits(), 4);
    assert_eq!(bounded.heavy_lane_sem.available_permits(), 3);

    // Exercise `run_heavy_cpu` directly and verify it runs behind `heavy_lane_sem`.
    assert_eq!(bounded.run_heavy_cpu(|| 42u32).await, 42);

    // Saturate the 3-permit heavy lane and verify 1 CPU permit remains free for interactive renders.
    let _h1 = bounded.heavy_lane_sem.acquire().await.unwrap();
    let _h2 = bounded.heavy_lane_sem.acquire().await.unwrap();
    let _h3 = bounded.heavy_lane_sem.acquire().await.unwrap();
    assert!(bounded.heavy_lane_sem.try_acquire().is_err());
    let val = bounded
        .run_cpu_render(512, ResampleMode::Cubic, || 99u32)
        .await;
    assert_eq!(val, 99);
}

#[test]
fn attach_lease_to_bytes_retains_output_charge_until_last_clone_drops_1755() {
    let budget = Arc::new(cogzilla_rt::WorkingMemoryBudget::new(4096));
    let lease = budget.try_acquire(2048).unwrap();
    assert_eq!(budget.live_bytes(), 2048);

    let bytes = attach_lease_to_bytes(Bytes::from(vec![7u8; 512]), lease);
    assert_eq!(bytes.len(), 512);
    // Shrunk immediately from 2048 B peak to 512 B output size.
    assert_eq!(budget.live_bytes(), 512);

    let clone = bytes.clone();
    drop(bytes);
    assert_eq!(
        budget.live_bytes(),
        512,
        "charge stays live while clone exists"
    );
    drop(clone);
    assert_eq!(
        budget.live_bytes(),
        0,
        "charge releases when last clone drops"
    );
}

#[tokio::test]
async fn dropped_request_keeps_cpu_and_memory_admission_until_worker_exits() {
    let ctx = Arc::new(TilerContext::new(MemoryByteStore::new(), 1024).with_cpu_render_permits(1));
    let lease = ctx.working_mem.try_acquire(64).unwrap();
    let (started, running) = tokio::sync::oneshot::channel();
    let (release, wait) = std::sync::mpsc::channel();
    let (finished, outcome) = tokio::sync::oneshot::channel();
    let worker = ctx.clone();
    let task = tokio::spawn(crate::work::cancellation::request(async move {
        worker
            .run_heavy_cpu_owned(move |probe| {
                let _lease = lease;
                started.send(()).unwrap();
                wait.recv().unwrap();
                finished.send(probe.check()).unwrap();
                Ok(())
            })
            .await
    }));
    running.await.unwrap();
    task.abort();
    assert!(task.await.unwrap_err().is_cancelled());
    assert_eq!(ctx.cpu_render_sem.available_permits(), 0);
    assert_eq!(ctx.working_mem.live_bytes(), 64);
    release.send(()).unwrap();
    assert_eq!(
        outcome.await.unwrap(),
        Err(cogzilla_rt::WorkError::Cancelled)
    );
    let _permit = ctx.cpu_render_sem.acquire().await.unwrap();
    assert_eq!(ctx.working_mem.live_bytes(), 0);
}

#[test]
fn bulk_limits_preserve_explicit_zero_and_ignore_malformed_values() {
    for key in ["COGZILLA_BULK_BUF_POOL", "COGZILLA_MAX_BULK_EXPORTS"] {
        assert_eq!(parse_bulk_limit(key, Some(" 0 ")), Some(0));
        assert_eq!(parse_bulk_limit(key, Some("3")), Some(3));
        for raw in [None, Some(""), Some("-1"), Some("junk")] {
            assert_eq!(parse_bulk_limit(key, raw), None);
        }
    }
}
