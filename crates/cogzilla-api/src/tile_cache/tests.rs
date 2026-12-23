use super::*;
use std::sync::atomic::AtomicUsize;
use std::time::Duration;
use tokio::sync::Notify;

#[test]
fn binary_content_type_includes_npy_mvt_and_images() {
    assert!(is_binary_content_type("application/x-npy"));
    assert!(is_binary_content_type("application/x-npy; charset=binary"));
    assert!(is_binary_content_type("application/vnd.mapbox-vector-tile"));
    assert!(is_binary_content_type(
        "application/vnd.mapbox-vector-tile; charset=binary"
    ));
    assert!(is_binary_content_type("application/x-protobuf"));
    assert!(is_binary_content_type("image/png"));
    assert!(is_binary_content_type("image/webp"));
    assert!(is_binary_content_type("application/octet-stream"));
    assert!(is_binary_content_type("application/x-binary"));
    assert!(!is_binary_content_type("application/json"));
    assert!(!is_binary_content_type("application/geo+json"));
    assert!(!is_binary_content_type("text/plain; charset=utf-8"));
}

#[tokio::test]
async fn singleflight_collapses_32_concurrent_renders_into_one() {
    let cache = Arc::new(TileCache::new(0)); // singleflight only, no retention
    let calls = Arc::new(AtomicUsize::new(0));
    let mut handles = Vec::new();
    for _ in 0..32 {
        let c = cache.clone();
        let n = calls.clone();
        handles.push(tokio::spawn(async move {
            c.get_or_render("tile_k".into(), || async move {
                n.fetch_add(1, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(25)).await;
                Ok((Bytes::from_static(b"PNG_DATA"), "image/png"))
            })
            .await
            .unwrap()
        }));
    }
    for h in handles {
        let res = h.await.unwrap();
        assert_eq!(res.bytes.as_ref(), b"PNG_DATA");
        assert_eq!(res.content_type, "image/png");
    }
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(cache.coalesced.load(Ordering::Relaxed), 31);
}

#[tokio::test]
async fn cancelled_owner_wakes_waiter_and_never_deadlocks() {
    let cache = Arc::new(TileCache::new(0));
    let c1 = cache.clone();
    let owner = tokio::spawn(async move {
        let _ = c1
            .get_or_render("cancel_k".into(), || async move {
                tokio::time::sleep(Duration::from_secs(10)).await;
                Ok((Bytes::from_static(b"NEVER"), "image/png"))
            })
            .await;
    });
    tokio::time::sleep(Duration::from_millis(10)).await;
    let c2 = cache.clone();
    let waiter = tokio::spawn(async move {
        c2.get_or_render("cancel_k".into(), || async move {
            Ok((Bytes::from_static(b"RECOVERED"), "image/png"))
        })
        .await
        .unwrap()
    });
    tokio::time::sleep(Duration::from_millis(10)).await;
    owner.abort();
    let res = tokio::time::timeout(Duration::from_secs(2), waiter)
        .await
        .expect("waiter should not deadlock")
        .unwrap();
    assert_eq!(res.bytes.as_ref(), b"RECOVERED");
}

#[tokio::test]
async fn lru_micro_cache_hits_and_enforces_byte_cap() {
    let cache = TileCache::new(1024);
    let calls = Arc::new(AtomicUsize::new(0));
    for _ in 0..5 {
        let n = calls.clone();
        let res = cache
            .get_or_render("k1".into(), || async move {
                n.fetch_add(1, Ordering::SeqCst);
                Ok((Bytes::from(vec![7u8; 256]), "image/png"))
            })
            .await
            .unwrap();
        assert_eq!(res.bytes.len(), 256);
    }
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(cache.hits.load(Ordering::Relaxed), 4);

    // Insert 10 more entries of 256 bytes each -> cap 1024 must be enforced
    for i in 0..10 {
        let _ = cache
            .get_or_render(format!("overflow_{i}"), || async move {
                Ok((Bytes::from(vec![1u8; 256]), "image/png"))
            })
            .await
            .unwrap();
    }
    assert!(cache.current_bytes() <= 1024);
}

#[tokio::test]
async fn clear_during_inflight_render_does_not_poison_ready_cache() {
    let cache = Arc::new(TileCache::new(64 * 1024));
    let started = Arc::new(Notify::new());
    let proceed = Arc::new(Notify::new());

    let c1 = cache.clone();
    let s1 = started.clone();
    let p1 = proceed.clone();
    let h1 = tokio::spawn(async move {
        c1.get_or_render("tile_k".into(), || async move {
            s1.notify_one();
            p1.notified().await;
            Ok((Bytes::from_static(b"STALE_V1"), "image/png"))
        })
        .await
        .unwrap()
    });

    started.notified().await;
    // Source changed / admin clear fires while v1 render is still in flight.
    cache.clear();
    proceed.notify_one();

    let v1 = h1.await.unwrap();
    assert_eq!(v1.bytes.as_ref(), b"STALE_V1");
    // Subsequent request must NOT get cached STALE_V1; it must render FRESH_V2.
    let v2 = cache
        .get_or_render("tile_k".into(), || async move {
            Ok((Bytes::from_static(b"FRESH_V2"), "image/png"))
        })
        .await
        .unwrap();
    assert_eq!(v2.bytes.as_ref(), b"FRESH_V2");
}

#[tokio::test]
async fn hot_tile_survives_churn_and_concurrent_herd_stays_bounded() {
    // 1. Hot entry survives repeated churn under two-pass cold-first eviction.
    let cap = 1024usize;
    let cache = Arc::new(TileCache::new(cap));
    cache.insert("hot".into(), Bytes::from(vec![9u8; 160]), "image/png");
    for round in 0..40 {
        assert!(
            cache.get("hot").is_some(),
            "hot tile evicted at round {round}"
        );
        cache.insert(
            format!("cold_{round}"),
            Bytes::from(vec![1u8; 160]),
            "image/png",
        );
    }
    assert!(cache.get("hot").is_some());
    assert!(cache.current_bytes() <= cap);

    // 2. Concurrent thundering herd of readers + writers stays strictly bounded and exact.
    let herd_cap = 4096usize;
    let herd = Arc::new(TileCache::new(herd_cap));
    let mut tasks = Vec::new();
    for t in 0..16usize {
        let c = herd.clone();
        tasks.push(tokio::spawn(async move {
            for i in 0..64usize {
                let key = format!("k_{}_{}", t, i);
                c.insert(
                    key.clone(),
                    Bytes::from(vec![(i & 0xff) as u8; 200]),
                    "image/png",
                );
                let _ = c.get(&format!("k_{}_{}", t, i.saturating_sub(1)));
            }
        }));
    }
    for h in tasks {
        h.await.unwrap();
    }
    let mut exact = 0usize;
    herd.ready.for_each(|_, e| exact += e.byte_len);
    assert_eq!(
        herd.current_bytes(),
        exact,
        "byte accounting drifted under concurrent herd"
    );
    assert!(
        herd.current_bytes() <= herd_cap,
        "current_bytes {} exceeded cap {}",
        herd.current_bytes(),
        herd_cap
    );
}

#[tokio::test]
async fn singleflight_and_warm_hit_preserve_leader_response_headers() {
    let cache = Arc::new(TileCache::new(64 * 1024));
    let calls = Arc::new(AtomicUsize::new(0));
    let mut expected_headers = TileHeaders::new();
    expected_headers.push_assets(&["scene_a.tif".to_string(), "scene_b.tif".to_string()]);
    assert_eq!(expected_headers.headers.len(), 1);
    assert!(!expected_headers.has_failed_assets);

    let mut handles = Vec::new();
    for _ in 0..8 {
        let c = cache.clone();
        let n = calls.clone();
        let hdrs = expected_headers.clone();
        handles.push(tokio::spawn(async move {
            c.get_or_render("mosaic_tile_k".into(), || async move {
                n.fetch_add(1, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(25)).await;
                Ok((Bytes::from_static(b"PNG_TILE"), "image/png", hdrs))
            })
            .await
            .unwrap()
        }));
    }

    for h in handles {
        let tile = h.await.unwrap();
        assert_eq!(tile.bytes.as_ref(), b"PNG_TILE");
        assert_eq!(tile.content_type, "image/png");
        assert!(tile.etag.is_some());
        assert!(!tile.has_failed_assets());
        assert_eq!(
            tile.extra_headers.as_ref(),
            expected_headers.headers.as_slice()
        );
    }
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(cache.coalesced.load(Ordering::Relaxed), 7);

    // Warm cache hit must return the exact same extra headers without re-running render_fn.
    let warm = cache
        .get_or_render::<_, _, (Bytes, &'static str)>("mosaic_tile_k".into(), || async move {
            panic!("warm hit must not invoke render_fn");
        })
        .await
        .unwrap();
    assert_eq!(warm.bytes.as_ref(), b"PNG_TILE");
    assert!(warm.etag.is_some());
    assert_eq!(
        warm.extra_headers.as_ref(),
        expected_headers.headers.as_slice()
    );
    assert_eq!(cache.hits.load(Ordering::Relaxed), 1);
}

#[test]
fn tile_key_affected_by_uris_decodes_percent_escaped_keys() {
    let d = ["d.tif"];
    for key in [
        "/cog/tiles/WebMercatorQuad/1/0/0.png?url=a.tif&dem_url=d.tif",
        "/cog/tiles/WebMercatorQuad/1/0/0.png?url=a.tif&dem%5Furl=d.tif",
        "/cog/tiles/WebMercatorQuad/1/0/0.png?%75rl=d.tif&foo_url=x",
    ] {
        assert!(tile_key_affected_by_uris(key, &d), "{key}");
    }
    // An unrelated source still leaves the tile cached.
    assert!(!tile_key_affected_by_uris(
        "/cog/tiles/WebMercatorQuad/1/0/0.png?url=a.tif&dem%5Furl=d.tif",
        &["other.tif"]
    ));
}

#[tokio::test]
async fn failed_assets_tile_coalesces_singleflight_but_is_not_cached() {
    let cache = Arc::new(TileCache::new(64 * 1024));
    let calls = Arc::new(AtomicUsize::new(0));
    let mut partial_headers = TileHeaders::new();
    partial_headers.push_assets(&["scene_ok.tif".to_string()]);
    partial_headers.push_failed_assets(&["scene_bad.tif".to_string()]);
    assert_eq!(partial_headers.headers.len(), 2);
    assert!(partial_headers.has_failed_assets);

    // 1. Concurrent requests still coalesce via singleflight and receive the partial tile.
    let mut handles = Vec::new();
    for _ in 0..8 {
        let c = cache.clone();
        let n = calls.clone();
        let hdrs = partial_headers.clone();
        handles.push(tokio::spawn(async move {
            c.get_or_render("partial_tile_k".into(), || async move {
                n.fetch_add(1, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(25)).await;
                Ok((Bytes::from_static(b"HOLED_PNG"), "image/png", hdrs))
            })
            .await
            .unwrap()
        }));
    }
    for h in handles {
        let tile = h.await.unwrap();
        assert_eq!(tile.bytes.as_ref(), b"HOLED_PNG");
        assert!(tile.has_failed_assets());
        assert!(tile.etag.is_none(), "partial tile must not carry an ETag");
        assert_eq!(
            tile.extra_headers.as_ref(),
            partial_headers.headers.as_slice()
        );
    }
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(cache.coalesced.load(Ordering::Relaxed), 7);

    // 2. Partial tile must NOT be stored in the warm TileCache.
    assert!(cache.get("partial_tile_k").is_none());
    assert_eq!(cache.current_bytes(), 0);

    // 3. Once the upstream scene recovers, the next request re-renders and caches the complete tile.
    let mut complete_headers = TileHeaders::new();
    complete_headers.push_assets(&["scene_ok.tif".to_string(), "scene_bad.tif".to_string()]);
    let recovered = cache
        .get_or_render("partial_tile_k".into(), || {
            let n = calls.clone();
            let hdrs = complete_headers.clone();
            async move {
                n.fetch_add(1, Ordering::SeqCst);
                Ok((Bytes::from_static(b"COMPLETE_PNG"), "image/png", hdrs))
            }
        })
        .await
        .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert_eq!(recovered.bytes.as_ref(), b"COMPLETE_PNG");
    assert!(!recovered.has_failed_assets());
    assert!(recovered.etag.is_some());

    // 4. Subsequent request hits the warm cache with the complete tile.
    let warm = cache
        .get_or_render::<_, _, (Bytes, &'static str)>("partial_tile_k".into(), || async move {
            panic!("recovered complete tile must be served from warm cache");
        })
        .await
        .unwrap();
    assert_eq!(warm.bytes.as_ref(), b"COMPLETE_PNG");
    assert_eq!(
        warm.extra_headers.as_ref(),
        complete_headers.headers.as_slice()
    );
    assert_eq!(cache.hits.load(Ordering::Relaxed), 1);
}

#[tokio::test]
async fn has_failed_assets_flag_controls_cacheability_without_header_parsing_1631() {
    let cache = TileCache::new(64 * 1024);

    // Explicit `has_failed_assets: true` skips caching and omits ETag even with no headers.
    let tile = cache
        .get_or_render("flag_only_failed".into(), || async {
            Ok((
                Bytes::from_static(b"PARTIAL"),
                "image/png",
                TileHeaders {
                    headers: Vec::new(),
                    has_failed_assets: true,
                },
            ))
        })
        .await
        .unwrap();
    assert!(tile.has_failed_assets());
    assert!(tile.etag.is_none());
    assert!(cache.get("flag_only_failed").is_none());
}

#[tokio::test]
async fn evict_uris_keeps_unrelated_cog_tiles_and_evicts_matching_1224() {
    let cache = TileCache::new(64 * 1024);
    let key_a_raw = "/cog/tiles/WebMercatorQuad/0/0/0.png?url=http://origin-a/a.tif";
    let key_a_enc = "/cog/tiles/WebMercatorQuad/1/0/0.png?url=http%3A%2F%2Forigin-a%2Fa.tif";
    let key_a_dem = "/cog/tiles/WebMercatorQuad/1/0/1.png?url=http://origin-b/b.tif&dem_url=http://origin-a/a.tif";
    let key_b = "/cog/tiles/WebMercatorQuad/0/0/0.png?url=http%3A%2F%2Forigin-b%2Fb.tif";
    let key_mosaic = "/mosaicjson/tiles/WebMercatorQuad/0/0/0.png?url=http://origin-b/m.json";

    for k in [key_a_raw, key_a_enc, key_a_dem, key_b, key_mosaic] {
        cache
            .get_or_render(k.to_string(), || async {
                Ok((Bytes::from_static(b"PNG_DATA"), "image/png"))
            })
            .await
            .unwrap();
    }
    assert!(cache.current_bytes() > 0);

    // Invalidating origin-a/a.tif must evict A's tiles (raw, percent-encoded, dem_url) and
    // conservatively evict non-/cog/ entries, while keeping origin-b/b.tif cached!
    cache.evict_uris(&["http://origin-a/a.tif"]);

    let hits_before = cache.hits.load(Ordering::Relaxed);
    let b_tile = cache
        .get_or_render::<_, _, (Bytes, &'static str)>(key_b.to_string(), || async {
            panic!("unrelated COG B tile must remain cached after A invalidation");
        })
        .await
        .unwrap();
    assert_eq!(b_tile.bytes.as_ref(), b"PNG_DATA");
    assert_eq!(cache.hits.load(Ordering::Relaxed), hits_before + 1);

    // A's tiles must have been evicted (miss -> re-render).
    for evicted_key in [key_a_raw, key_a_enc, key_a_dem, key_mosaic] {
        let mut rendered = false;
        cache
            .get_or_render(evicted_key.to_string(), || {
                rendered = true;
                async { Ok((Bytes::from_static(b"FRESH_PNG"), "image/png")) }
            })
            .await
            .unwrap();
        assert!(rendered, "{evicted_key} must be evicted on A invalidation");
    }
}

#[test]
fn tile_key_affected_by_uris_decodes_plus_percent_utf8_and_malformed() {
    // `+` and `%20` both decode to ASCII space in query values.
    assert!(tile_key_affected_by_uris(
        "/cog/tiles/WebMercatorQuad/0/0/0.png?url=http://origin-a/my+scene%20v1.tif",
        &["http://origin-a/my scene v1.tif"],
    ));
    assert!(!tile_key_affected_by_uris(
        "/cog/tiles/WebMercatorQuad/0/0/0.png?url=http://origin-a/my+scene%20v1.tif",
        &["http://origin-a/other.tif"],
    ));

    // Multi-byte UTF-8 percent-encoded sequences decode losslessly.
    assert!(tile_key_affected_by_uris(
        "/cog/tiles/WebMercatorQuad/0/0/0.png?url=http%3A%2F%2Forigin-a%2Fcaf%C3%A9.tif",
        &["http://origin-a/café.tif"],
    ));

    // Malformed `%ZZ` and truncated `%2` sequences pass through literally without panicking.
    assert!(tile_key_affected_by_uris(
        "/cog/tiles/WebMercatorQuad/0/0/0.png?url=http%3A%2F%2Forigin-a%2Fbad%ZZ%2",
        &["http://origin-a/bad%ZZ%2"],
    ));
    assert!(!tile_key_affected_by_uris(
        "/cog/tiles/WebMercatorQuad/0/0/0.png?url=http%3A%2F%2Forigin-a%2Fbad%ZZ%2",
        &["http://origin-a/other.tif"],
    ));

    // Invalid UTF-8 bytes are decoded lossily to U+FFFD.
    assert!(tile_key_affected_by_uris(
        "/cog/tiles/WebMercatorQuad/0/0/0.png?url=http%3A%2F%2Forigin-a%2F%FF.tif",
        &["http://origin-a/\u{FFFD}.tif"],
    ));
}

#[tokio::test]
async fn dependency_validation_only_applies_to_the_entry_it_checked() {
    let uri = "https://origin.test/a.tif";
    let key = "/collections/first/tiles/0/0/0.png";
    let sources = |source_id| {
        Some(vec![CogSourceVersion {
            uri: uri.into(),
            source_id,
        }])
    };
    let always_fresh: &SourceValidator<'_> = &|_| Box::pin(async { true });

    for old_is_fresh in [true, false] {
        let cache = TileCache::new(64 * 1024);
        cache
            .get_or_render_with_sources(key.into(), always_fresh, || async {
                Ok(((Bytes::from_static(b"old"), "image/png").into(), sources(1)))
            })
            .await
            .unwrap();

        let started = Notify::new();
        let release = Notify::new();
        let checked = std::sync::Mutex::new(Vec::new());
        let validate: &SourceValidator<'_> = &|versions| {
            let (started, release, checked) = (&started, &release, &checked);
            Box::pin(async move {
                let source_id = versions[0].source_id;
                checked.lock().unwrap().push(source_id);
                if source_id == 1 {
                    started.notify_one();
                    release.notified().await;
                    old_is_fresh
                } else {
                    true
                }
            })
        };

        let request = cache.get_or_render_with_sources(key.into(), validate, || async {
            panic!("the replacement tile should be a cache hit")
        });
        tokio::pin!(request);
        tokio::select! {
            _ = started.notified() => {}
            _ = &mut request => panic!("the first validation should wait for release"),
        }

        cache.evict_uris(&[uri]);
        cache
            .get_or_render_with_sources(key.into(), always_fresh, || async {
                Ok(((Bytes::from_static(b"new"), "image/png").into(), sources(2)))
            })
            .await
            .unwrap();

        release.notify_one();
        assert_eq!(&request.await.unwrap().bytes[..], b"new");
        assert_eq!(*checked.lock().unwrap(), [1, 2]);
    }
}

#[tokio::test]
async fn invalidated_source_render_cannot_replace_new_ready_tile() {
    let cache = TileCache::new(64 * 1024);
    let uri = "https://origin.test/a.tif";
    let key = "/collections/first/tiles/0/0/0.png";
    let validate: &SourceValidator<'_> = &|_| Box::pin(async { true });
    let sources = |source_id| {
        Some(vec![CogSourceVersion {
            uri: uri.into(),
            source_id,
        }])
    };
    let started = Notify::new();
    let release = Notify::new();
    let old = cache.get_or_render_with_sources(key.into(), validate, || async {
        started.notify_one();
        release.notified().await;
        Ok(((Bytes::from_static(b"old"), "image/png").into(), sources(1)))
    });
    tokio::pin!(old);
    tokio::select! {
        _ = started.notified() => {}
        _ = &mut old => panic!("the old render should wait for release"),
    }

    cache.evict_uris(&[uri]);
    let new = cache
        .get_or_render_with_sources(key.into(), validate, || async {
            Ok(((Bytes::from_static(b"new"), "image/png").into(), sources(2)))
        })
        .await
        .unwrap();
    assert_eq!(&new.bytes[..], b"new");
    release.notify_one();
    let _ = old.await.unwrap();

    let ready = cache
        .get_or_render_with_sources(key.into(), validate, || async {
            panic!("the new render should still be cached")
        })
        .await
        .unwrap();
    assert_eq!(&ready.bytes[..], b"new");
}

#[tokio::test]
async fn source_checked_render_without_a_complete_trace_is_not_retained() {
    let cache = TileCache::new(64 * 1024);
    let key = "/collections/first/tiles/0/0/0.png";
    let validate: &SourceValidator<'_> =
        &|_| Box::pin(async { panic!("an incomplete trace must never become a ready entry") });
    for (bytes, sources) in [(b"one", None), (b"two", Some(Vec::new()))] {
        let tile = cache
            .get_or_render_with_sources(key.into(), validate, || async {
                Ok(((Bytes::from_static(bytes), "image/png").into(), sources))
            })
            .await
            .unwrap();
        assert_eq!(&tile.bytes[..], bytes);
    }
    assert_eq!(cache.current_bytes(), 0);
}

#[tokio::test]
async fn evict_uris_detaches_inflight_so_stale_completion_never_clobbers_fresh_tile_1626() {
    let cache = Arc::new(TileCache::new(1024 * 1024));
    let uri = "http://origin-a/scene.tif";
    let key = format!("/cog/tiles/WebMercatorQuad/0/0/0.png?url={uri}");

    let started_a = Arc::new(tokio::sync::Notify::new());
    let release_a = Arc::new(tokio::sync::Notify::new());

    let c_a = Arc::clone(&cache);
    let k_a = key.clone();
    let s_a = Arc::clone(&started_a);
    let r_a = Arc::clone(&release_a);
    let task_a = tokio::spawn(async move {
        c_a.get_or_render(k_a, || async move {
            s_a.notify_one();
            r_a.notified().await;
            Ok((Bytes::from_static(b"OLD_A"), "image/png"))
        })
        .await
        .unwrap()
    });

    started_a.notified().await;

    // Source is replaced while A is in flight -> evict_uris detaches A's inflight slot.
    cache.evict_uris(&[uri]);

    // New caller B arrives after invalidation: must NOT join stale A, must render B.
    let tile_b = cache
        .get_or_render(key.clone(), || async {
            Ok((Bytes::from_static(b"NEW_B"), "image/png"))
        })
        .await
        .unwrap();
    assert_eq!(tile_b.bytes.as_ref(), b"NEW_B");

    // Now let stale A finish LAST: it returns OLD_A to its own caller, but must NOT
    // overwrite NEW_B in `ready`.
    release_a.notify_one();
    let tile_a = task_a.await.unwrap();
    assert_eq!(tile_a.bytes.as_ref(), b"OLD_A");

    // Subsequent warm lookup must serve NEW_B (and its ETag), never OLD_A.
    let warm = cache
        .get_or_render::<_, _, (Bytes, &'static str)>(key, || async {
            panic!("expected warm hit for NEW_B, not a re-render");
        })
        .await
        .unwrap();
    assert_eq!(warm.bytes.as_ref(), b"NEW_B");
    assert_eq!(warm.etag, tile_b.etag);
    assert_ne!(warm.etag, tile_a.etag);
}

#[tokio::test]
async fn uncached_local_render_bypasses_singleflight_on_inflight_chunk_rewrite_1703() {
    use std::sync::atomic::AtomicU8;

    let cache = Arc::new(TileCache::new(1024 * 1024));
    let key = "/zarr/tiles/WebMercatorQuad/0/0/0.png?url=/tmp/local.zarr#fs:zarr.json:1:100:42"
        .to_string();
    let chunk_version = Arc::new(AtomicU8::new(1));

    let entered_a = Arc::new(tokio::sync::Notify::new());
    let release_a = Arc::new(tokio::sync::Notify::new());

    // Start in-flight render A for a mutable local Zarr store (`CachePolicy::Bypass`).
    let c_a = Arc::clone(&cache);
    let k_a = key.clone();
    let v_a = Arc::clone(&chunk_version);
    let e_a = Arc::clone(&entered_a);
    let r_a = Arc::clone(&release_a);
    let task_a = tokio::spawn(async move {
        c_a.get_or_render_with_policy(k_a, CachePolicy::Bypass, || async move {
            let seen = v_a.load(Ordering::SeqCst);
            e_a.notify_one();
            r_a.notified().await;
            Ok((Bytes::from(format!("CHUNK_V{seen}")), "image/png"))
        })
        .await
        .unwrap()
    });

    entered_a.notified().await;

    // Chunk-only rewrite happens in place while render A is still in flight (metadata
    // validator / `key` is unchanged).
    chunk_version.store(2, Ordering::SeqCst);

    // Post-rewrite request B arrives while A is paused: must NOT coalesce onto stale A,
    // and must complete immediately with CHUNK_V2.
    let v_b = Arc::clone(&chunk_version);
    let tile_b = cache
        .get_or_render_with_policy(key, CachePolicy::Bypass, || async move {
            let seen = v_b.load(Ordering::SeqCst);
            Ok((Bytes::from(format!("CHUNK_V{seen}")), "image/png"))
        })
        .await
        .unwrap();
    assert_eq!(tile_b.bytes.as_ref(), b"CHUNK_V2");
    assert_eq!(
        cache.coalesced.load(Ordering::Relaxed),
        0,
        "mutable local render must not coalesce onto pre-rewrite in-flight render"
    );

    release_a.notify_one();
    let tile_a = task_a.await.unwrap();
    assert_eq!(tile_a.bytes.as_ref(), b"CHUNK_V1");
    assert_eq!(cache.ready.len(), 0);
}

#[tokio::test]
async fn maybe_cached_false_coalesces_concurrent_renders_without_retaining_ready_1703() {
    let cache = Arc::new(TileCache::new(1024 * 1024));
    let key = "/tiles/coalesce-only/0/0/0.png".to_string();
    let render_calls = Arc::new(AtomicUsize::new(0));
    let entered = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());

    let c1 = Arc::clone(&cache);
    let k1 = key.clone();
    let calls1 = Arc::clone(&render_calls);
    let e1 = Arc::clone(&entered);
    let r1 = Arc::clone(&release);
    let t1 = tokio::spawn(async move {
        c1.get_or_render_with_policy(k1, CachePolicy::CoalesceOnly, || async move {
            calls1.fetch_add(1, Ordering::SeqCst);
            e1.notify_one();
            r1.notified().await;
            Ok((Bytes::from_static(b"COALESCED_V1"), "image/png"))
        })
        .await
        .unwrap()
    });

    entered.notified().await;

    let c2 = Arc::clone(&cache);
    let k2 = key.clone();
    let calls2 = Arc::clone(&render_calls);
    let t2 = tokio::spawn(async move {
        c2.get_or_render_with_policy(k2, CachePolicy::CoalesceOnly, || async move {
            calls2.fetch_add(1, Ordering::SeqCst);
            Ok((Bytes::from_static(b"SHOULD_NOT_RUN"), "image/png"))
        })
        .await
        .unwrap()
    });

    // Wait until t2 registers as a coalesced follower before releasing t1.
    for _ in 0..100 {
        if cache.coalesced.load(Ordering::Relaxed) >= 1 {
            break;
        }
        tokio::task::yield_now().await;
    }
    release.notify_one();

    let res1 = t1.await.unwrap();
    let res2 = t2.await.unwrap();
    assert_eq!(res1.bytes.as_ref(), b"COALESCED_V1");
    assert_eq!(res2.bytes.as_ref(), b"COALESCED_V1");
    assert_eq!(render_calls.load(Ordering::SeqCst), 1);
    assert_eq!(cache.coalesced.load(Ordering::Relaxed), 1);
    assert_eq!(
        cache.ready.len(),
        0,
        "coalescing-only mode must not retain result in warm ready cache"
    );

    // Subsequent sequential call must re-render because ready map was not populated.
    let calls3 = Arc::clone(&render_calls);
    let res3 = cache
        .get_or_render_with_policy(key, CachePolicy::CoalesceOnly, || async move {
            calls3.fetch_add(1, Ordering::SeqCst);
            Ok((Bytes::from_static(b"FRESH_V2"), "image/png"))
        })
        .await
        .unwrap();
    assert_eq!(res3.bytes.as_ref(), b"FRESH_V2");
    assert_eq!(render_calls.load(Ordering::SeqCst), 2);
    assert_eq!(cache.ready.len(), 0);
}

#[tokio::test]
async fn cached_tile_render_releases_working_memory_budget_1759() {
    let budget = Arc::new(cogzilla_rt::WorkingMemoryBudget::new(64 * 1024 * 1024));
    let cache = TileCache::new(4 * 1024 * 1024);
    let budget_c = Arc::clone(&budget);
    let tile = cache
        .get_or_render(
            "/cog/tiles/0/0/0.npy?url=mem://test.tif".to_string(),
            || async move {
                let _lease = budget_c.try_acquire(16 * 1024 * 1024)?;
                Ok((
                    Bytes::from(vec![42u8; 64 * 1024]),
                    "application/x-npy",
                    None,
                ))
            },
        )
        .await
        .expect("cached tile render succeeds");
    assert_eq!(tile.bytes.len(), 64 * 1024);
    assert_eq!(cache.ready.len(), 1, "rendered tile must remain cached");
    assert_eq!(budget.peak_bytes(), 16 * 1024 * 1024);
    assert_eq!(
        budget.live_bytes(),
        0,
        "live_bytes must return to 0 while tile stays resident in TileCache"
    );
}

#[tokio::test]
async fn cooperative_owner_cancellation_allows_subscriber_takeover() {
    use futures_util::FutureExt;
    let cache = TileCache::new(1024);
    let (release, wait) = tokio::sync::oneshot::channel();
    let mut owner = Box::pin(cache.get_or_render("key".into(), || async {
        wait.await.unwrap();
        Err::<(Bytes, &'static str), _>(TilerError::Work(cogzilla_tiler::WorkError::Cancelled))
    }));
    assert!(owner.as_mut().now_or_never().is_none());
    let mut subscriber = Box::pin(cache.get_or_render("key".into(), || async {
        Ok((Bytes::from_static(b"replacement"), "image/png"))
    }));
    assert!(subscriber.as_mut().now_or_never().is_none());
    release.send(()).unwrap();
    assert!(matches!(
        owner.await,
        Err(TilerError::Work(cogzilla_tiler::WorkError::Cancelled))
    ));
    assert_eq!(subscriber.await.unwrap().bytes, "replacement");
}

#[tokio::test]
async fn publish_permit_unique_authority_and_epoch_fencing_3358() {
    let cache = TileCache::new(64 * 1024);
    let key: Arc<str> = Arc::from("/tiles/x/0/0/0.png");

    // 1. First claim acquires the unique PublishPermit; second claim gets a read-only Follow.
    let permit = match cache.claim(Arc::clone(&key), true) {
        TileClaim::Lead(p) => p,
        other => panic!("expected Lead, got {other:?}"),
    };
    let sub = match cache.claim(Arc::clone(&key), true) {
        TileClaim::Follow(s) => s,
        other => panic!("expected Follow, got {other:?}"),
    };

    // Dropping the permit auto-aborts and wakes the follower with None so it can re-claim.
    drop(permit);
    assert!(sub.wait().await.is_none());

    // 2. A permit captured before `clear()` cannot publish into the post-clear ready cache.
    let stale_permit = match cache.claim(Arc::clone(&key), true) {
        TileClaim::Lead(p) => p,
        other => panic!("expected Lead, got {other:?}"),
    };
    let ep_before = cache.epoch();
    cache.clear();
    assert_eq!(cache.epoch(), ep_before + 1);
    stale_permit.publish(
        CachedTile {
            bytes: Bytes::from_static(b"stale-A"),
            content_type: "image/png",
            etag: None,
            has_failed_assets: false,
            extra_headers: Arc::from([]),
        },
        true,
        None,
    );
    assert!(
        cache.try_get_fast(&key).is_none(),
        "pre-clear PublishPermit must never populate post-clear ready cache"
    );

    // 3. Fresh permit after clear publishes and serves lock-free warm Hit.
    let fresh_permit = match cache.claim(Arc::clone(&key), true) {
        TileClaim::Lead(p) => p,
        other => panic!("expected Lead, got {other:?}"),
    };
    fresh_permit.publish(
        CachedTile {
            bytes: Bytes::from_static(b"fresh-B"),
            content_type: "image/png",
            etag: None,
            has_failed_assets: false,
            extra_headers: Arc::from([]),
        },
        true,
        None,
    );
    match cache.claim(Arc::clone(&key), true) {
        TileClaim::Hit(tile) => assert_eq!(tile.bytes, Bytes::from_static(b"fresh-B")),
        other => panic!("expected warm Hit, got {other:?}"),
    }
}

#[tokio::test]
async fn evict_for_unverified_uris_preserves_live_non_cog_flights_while_evict_uris_detaches_3401() {
    let cache = TileCache::new(1024 * 1024);
    let stac_a: Arc<str> = Arc::from("/stac/tiles/0/0/0.png?url=https://stac.test/item-a.json");
    let TileClaim::Lead(permit_a) = cache.claim(Arc::clone(&stac_a), true) else {
        panic!("expected Lead for cold STAC item A");
    };

    // Cold-URI uncertainty (`evict_for_unverified_uris`) for an unrelated asset must NOT detach
    // live non-COG flight A: a second request for A must follow A, and A must still retain!
    cache.evict_for_unverified_uris(&["https://assets.test/item-b-band1.tif"]);
    let TileClaim::Follow(sub_a) = cache.claim(Arc::clone(&stac_a), true) else {
        panic!("evict_for_unverified_uris must not detach unrelated live STAC flight");
    };

    permit_a.publish(
        CachedTile {
            bytes: Bytes::from_static(b"stac-A-v1"),
            content_type: "image/png",
            etag: Some(hyper::header::HeaderValue::from_static("\"a1\"")),
            extra_headers: Arc::from([]),
            has_failed_assets: false,
        },
        true,
        None,
    );
    let followed = sub_a.wait().await.expect("broadcast").expect("ok");
    assert_eq!(followed.bytes, Bytes::from_static(b"stac-A-v1"));
    match cache.claim(Arc::clone(&stac_a), true) {
        TileClaim::Hit(hit) => assert_eq!(hit.bytes, Bytes::from_static(b"stac-A-v1")),
        other => panic!("expected retained Hit after publish, got {other:?}"),
    }

    // Conversely, an observed invalidation (`evict_uris`) MUST detach a live non-COG flight.
    let stac_c: Arc<str> = Arc::from("/stac/tiles/0/0/1.png?url=https://stac.test/item-c.json");
    let TileClaim::Lead(permit_c) = cache.claim(Arc::clone(&stac_c), true) else {
        panic!("expected Lead for STAC item C");
    };
    cache.evict_uris(&["https://assets.test/item-c-band1.tif"]);
    match cache.claim(Arc::clone(&stac_c), true) {
        TileClaim::Lead(replacement) => replacement.abort(),
        other => panic!("evict_uris must detach live flight so fresh caller leads, got {other:?}"),
    }
    permit_c.abort();
}

#[tokio::test]
async fn publication_outcomes_distinguish_epoch_mismatch_stale_slot_oversize_and_abandoned() {
    let cache = TileCache::new(1024);
    let mk_tile = |bytes: &'static [u8]| CachedTile {
        bytes: Bytes::from_static(bytes),
        content_type: "image/png",
        etag: None,
        has_failed_assets: false,
        extra_headers: Arc::from([]),
    };

    // 1. Full clear during flight -> EpochMismatch (NOT StaleSlot).
    let k1: Arc<str> = Arc::from("/cog/tiles/0/0/0.png?url=https://a.test/1.tif");
    let TileClaim::Lead(p1) = cache.claim(Arc::clone(&k1), true) else {
        panic!("expected Lead");
    };
    cache.clear();
    p1.publish(mk_tile(b"v1"), true, None);

    // 2. Scoped evict_uris during flight -> StaleSlot.
    let k2: Arc<str> = Arc::from("/cog/tiles/0/0/1.png?url=https://a.test/2.tif");
    let TileClaim::Lead(p2) = cache.claim(Arc::clone(&k2), true) else {
        panic!("expected Lead");
    };
    cache.evict_uris(&["https://a.test/2.tif"]);
    p2.publish(mk_tile(b"v2"), true, None);

    // 3. Oversize tile -> Oversize.
    let k3: Arc<str> = Arc::from("/cog/tiles/0/0/2.png?url=https://a.test/3.tif");
    let TileClaim::Lead(p3) = cache.claim(Arc::clone(&k3), true) else {
        panic!("expected Lead");
    };
    p3.publish(
        CachedTile {
            bytes: Bytes::from(vec![0u8; 2048]),
            content_type: "image/png",
            etag: None,
            has_failed_assets: false,
            extra_headers: Arc::from([]),
        },
        true,
        None,
    );

    // 4. Dropped permit -> Abandoned.
    let k4: Arc<str> = Arc::from("/cog/tiles/0/0/3.png?url=https://a.test/4.tif");
    let TileClaim::Lead(p4) = cache.claim(Arc::clone(&k4), true) else {
        panic!("expected Lead");
    };
    p4.abort();

    let snap = cache.telemetry_snapshot();
    assert_eq!(snap.claims[CacheClaim::Lead.index()], 4);
    assert_eq!(
        snap.publications[PublicationResult::EpochMismatch.index()],
        1
    );
    assert_eq!(snap.publications[PublicationResult::StaleSlot.index()], 1);
    assert_eq!(snap.publications[PublicationResult::Oversize.index()], 1);
    assert_eq!(snap.publications[PublicationResult::Abandoned.index()], 1);
    assert_eq!(snap.publications[PublicationResult::Inserted.index()], 0);
}

/// Issue #3480: a known source list scopes both ready tiles and in-flight renders; an unknown or
/// empty one is always affected.
#[tokio::test]
async fn evict_uris_scopes_tiles_and_flights_by_their_source_uris_3480() {
    const ITEM: &str = "https://x.test/item.json?sig=a%2Bb";
    const ASSET: &str = "https://x.test/a.tif";
    // The item URL is escaped in the key, as a client would send it.
    let key = "/stac/tiles/0/0/0.png?url=https%3A%2F%2Fx.test%2Fitem.json%3Fsig%3Da%252Bb";
    let scoped = |uris: &[&str]| {
        let uris: Vec<String> = uris.iter().map(|uri| uri.to_string()).collect();
        TileKey::scoped(key.into(), &uris)
    };

    for (tile_key, evicted, retained) in [
        (scoped(&[ITEM, ASSET]), "https://x.test/b.tif", true),
        (scoped(&[ITEM, ASSET]), ASSET, false),
        (scoped(&[ITEM, ASSET]), ITEM, false),
        // The key alone still ties the tile to its `url=`.
        (scoped(&[ASSET]), ITEM, false),
        (key.to_string().into(), "https://x.test/b.tif", false),
        (scoped(&[]), "https://x.test/b.tif", false),
    ] {
        let case = format!("{tile_key:?} after evicting {evicted}");
        for in_flight in [true, false] {
            let cache = TileCache::new(1024 * 1024);
            cache
                .get_or_render_keyed(tile_key.clone(), CachePolicy::CacheAndCoalesce, || async {
                    if in_flight {
                        cache.evict_uris(&[evicted]);
                        assert_eq!(cache.inflight.contains_key(key), retained, "{case}");
                    }
                    Ok((Bytes::from_static(b"PNG"), "image/png"))
                })
                .await
                .unwrap();
            if !in_flight {
                assert!(cache.get(key).is_some(), "{case}");
                cache.evict_uris(&[evicted]);
            }
            assert_eq!(cache.get(key).is_some(), retained, "{case}");
            assert_eq!(cache.current_bytes() > 0, retained, "{case}");
        }
    }
}

/// Issue #3480: an unverified URI evicts the ready tiles whose source list names it, but neither
/// unrelated tiles nor live flights (#3401).
#[tokio::test]
async fn evict_for_unverified_uris_matches_source_lists_of_ready_tiles_only_3480() {
    const ASSET: &str = "https://x.test/a.tif";
    let cache = TileCache::new(1024 * 1024);
    let scoped = |item: &str, asset: &str| {
        let uris = [format!("https://x.test/{item}.json"), asset.to_string()];
        TileKey::scoped(format!("/stac/tiles/0/0/0.png?url={}", uris[0]), &uris)
    };
    let (reads_asset, unrelated) = (scoped("a", ASSET), scoped("b", "https://x.test/b.tif"));
    let render = || async { Ok((Bytes::from_static(b"PNG"), "image/png")) };
    for key in [&reads_asset, &unrelated] {
        cache
            .get_or_render_keyed(key.clone(), CachePolicy::CacheAndCoalesce, render)
            .await
            .unwrap();
    }

    let live = scoped("live", ASSET);
    cache
        .get_or_render_keyed(live.clone(), CachePolicy::CacheAndCoalesce, || async {
            cache.evict_for_unverified_uris(&[ASSET]);
            assert!(cache.inflight.contains_key(&live.key));
            render().await
        })
        .await
        .unwrap();

    assert!(cache.get(&reads_asset.key).is_none());
    assert!(cache.get(&unrelated.key).is_some());
    assert!(cache.get(&live.key).is_some(), "the live flight publishes");
}

/// Issue #3480: a tile with recorded COG versions still depends on the rest of its source list.
/// Only an observed invalidation evicts it; it checks its own COGs on lookup.
#[tokio::test]
async fn evict_uris_matches_source_lists_of_versioned_tiles_3480() {
    const MANIFEST: &str = "https://x.test/mosaic.json";
    const ASSET: &str = "https://x.test/a.tif";
    let cache = TileCache::new(1024 * 1024);
    let key = "/collections/first/tiles/0/0/0.png";
    let uris = [MANIFEST.to_string(), ASSET.to_string()];
    let fresh: &SourceValidator<'_> = &|_| Box::pin(async { true });
    cache
        .get_or_render_with_sources_and_disposition(
            TileKey::scoped(key.into(), &uris),
            fresh,
            || async {
                let sources = vec![CogSourceVersion {
                    uri: ASSET.into(),
                    source_id: 1,
                }];
                Ok((
                    (Bytes::from_static(b"PNG"), "image/png").into(),
                    Some(sources),
                ))
            },
        )
        .await
        .unwrap();

    cache.evict_uris(&["https://x.test/other.tif"]);
    cache.evict_for_unverified_uris(&[MANIFEST, ASSET]);
    assert!(cache.ready.contains_key(key));
    cache.evict_uris(&[MANIFEST]);
    assert!(!cache.ready.contains_key(key));
    assert_eq!(cache.current_bytes(), 0);
}
