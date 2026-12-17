use std::collections::{HashMap, HashSet};

use super::*;

struct ParsedExposition {
    helps: HashSet<String>,
    types: HashMap<String, String>,
    sample_families: HashSet<String>,
    series_count: usize,
    raw_series: HashMap<String, f64>,
}

fn parse_and_validate_prometheus(text: &str) -> ParsedExposition {
    let mut helps = HashSet::new();
    let mut types: HashMap<String, String> = HashMap::new();
    let mut sample_families = HashSet::new();
    let mut raw_series = HashMap::new();
    // Track histogram buckets/counts per (family, non-le-labels).
    let mut hist_buckets: HashMap<(String, String), Vec<(String, f64)>> = HashMap::new();
    let mut hist_counts: HashMap<(String, String), f64> = HashMap::new();
    let mut hist_sums: HashMap<(String, String), f64> = HashMap::new();
    let mut series_count = 0usize;

    for line in text.lines().filter(|l| !l.is_empty()) {
        if let Some(rest) = line.strip_prefix("# HELP ") {
            let mut parts = rest.splitn(2, ' ');
            let name = parts.next().unwrap();
            let desc = parts.next().unwrap_or("").trim();
            assert!(!desc.is_empty(), "empty # HELP description for {name}");
            assert!(
                helps.insert(name.to_string()),
                "duplicate # HELP for {name}"
            );
        } else if let Some(rest) = line.strip_prefix("# TYPE ") {
            let mut parts = rest.split_whitespace();
            let name = parts.next().unwrap();
            let kind = parts.next().unwrap();
            assert!(parts.next().is_none(), "trailing tokens in # TYPE `{line}`");
            match kind {
                "counter" => assert!(
                    name.ends_with("_total"),
                    "counter `{name}` should end in _total"
                ),
                "gauge" => assert!(
                    !name.ends_with("_total"),
                    "gauge `{name}` should not end in _total"
                ),
                "histogram" => assert!(
                    !name.ends_with("_total"),
                    "histogram `{name}` should not end in _total"
                ),
                other => panic!("unexpected TYPE `{other}` for {name}"),
            }
            assert!(
                types.insert(name.to_string(), kind.to_string()).is_none(),
                "duplicate # TYPE for {name}"
            );
        } else {
            let mut parts = line.split_whitespace();
            let series = parts.next().unwrap();
            let val_str = parts.next().unwrap();
            assert!(parts.next().is_none(), "trailing tokens in sample `{line}`");
            let val = val_str
                .parse::<f64>()
                .expect("sample value must parse as finite f64");
            assert!(val.is_finite(), "non-finite sample `{line}`");
            assert!(
                raw_series.insert(series.to_string(), val).is_none(),
                "duplicate series `{series}`"
            );
            series_count += 1;

            let (metric_name, labels_str) = match series.split_once('{') {
                Some((m, rest)) => (m, rest.strip_suffix('}').expect("closing brace")),
                None => (series, ""),
            };

            if let Some(base) = metric_name.strip_suffix("_bucket")
                && types.get(base).map(String::as_str) == Some("histogram")
            {
                sample_families.insert(base.to_string());
                let mut le = String::new();
                let mut other_labels = Vec::new();
                for kv in labels_str.split(',').filter(|s| !s.is_empty()) {
                    if let Some(v) = kv.strip_prefix("le=\"") {
                        le = v.strip_suffix('"').expect("closing quote").to_string();
                    } else {
                        other_labels.push(kv);
                    }
                }
                assert!(!le.is_empty(), "missing le label on `{line}`");
                hist_buckets
                    .entry((base.to_string(), other_labels.join(",")))
                    .or_default()
                    .push((le, val));
            } else if let Some(base) = metric_name.strip_suffix("_sum")
                && types.get(base).map(String::as_str) == Some("histogram")
            {
                sample_families.insert(base.to_string());
                hist_sums.insert((base.to_string(), labels_str.to_string()), val);
            } else if let Some(base) = metric_name.strip_suffix("_count")
                && types.get(base).map(String::as_str) == Some("histogram")
            {
                sample_families.insert(base.to_string());
                hist_counts.insert((base.to_string(), labels_str.to_string()), val);
            } else {
                sample_families.insert(metric_name.to_string());
            }
        }
    }

    let type_names: HashSet<String> = types.keys().cloned().collect();
    assert_eq!(
        helps, type_names,
        "every Prometheus metric must have both # HELP and # TYPE"
    );
    assert_eq!(
        type_names, sample_families,
        "every Prometheus metric must have matching sample lines"
    );

    // Validate every histogram's bucket monotonicity, +Inf == _count, and _sum presence.
    for (key, buckets) in &hist_buckets {
        assert!(
            buckets.len() >= 2,
            "histogram {:?} must have finite buckets plus +Inf",
            key
        );
        assert_eq!(
            buckets.last().unwrap().0,
            "+Inf",
            "histogram {:?} must end with +Inf bucket",
            key
        );
        let mut prev = 0.0f64;
        for (le, count) in buckets {
            assert!(
                *count >= prev,
                "non-monotone bucket le={le} ({count} < {prev}) in {:?}",
                key
            );
            prev = *count;
        }
        let inf_count = buckets.last().unwrap().1;
        let total_count = hist_counts
            .get(key)
            .unwrap_or_else(|| panic!("missing _count for histogram {:?}", key));
        assert_eq!(
            inf_count, *total_count,
            "+Inf bucket must equal _count for {:?}",
            key
        );
        assert!(
            hist_sums.contains_key(key),
            "missing _sum for histogram {:?}",
            key
        );
    }

    ParsedExposition {
        helps,
        types,
        sample_families,
        series_count,
        raw_series,
    }
}

#[test]
fn stats_json_and_prometheus_metrics_have_valid_structure_and_parity() {
    let engine = TileEngine::new(8 * 1024 * 1024);

    let stats: serde_json::Value =
        serde_json::from_str(&render_stats_json(&engine)).expect("valid /stats JSON");
    for key in [
        "tiles_served",
        "cache_hits",
        "tile_cache_hits",
        "upstream_limit",
        "remote_range_requests",
        "aimd",
        "zarr",
    ] {
        assert!(stats.get(key).is_some(), "missing /stats key `{key}`");
    }
    assert!(stats["aimd"]["limit"].is_u64());
    assert!(stats["aimd"]["in_flight"].is_u64());
    assert!(stats["aimd"]["rejected_429"].is_u64());
    assert!(stats["zarr"]["stores_opened"].is_u64());
    assert!(stats["zarr"]["hierarchy_cache_entries"].is_u64());
    assert!(stats["zarr"]["remote_chunk_cache_bytes"].is_u64());
    assert!(stats["pmtiles"]["archives_opened"].is_u64());
    assert!(stats["pmtiles"]["leaf_dir_cache_bytes"].is_u64());
    assert!(stats["pmtiles"]["decoded_tile_cache_bytes"].is_u64());

    let text = render_prometheus_metrics(&engine);
    let parsed = parse_and_validate_prometheus(&text);
    assert!(parsed.sample_families.contains("cogzilla_aimd_limit"));
    assert!(
        parsed
            .sample_families
            .contains("cogzilla_zarr_hierarchy_cache_entries")
    );
    assert!(
        parsed
            .sample_families
            .contains("cogzilla_zarr_remote_chunk_cache_bytes")
    );
    assert!(
        parsed
            .sample_families
            .contains("cogzilla_pmtiles_archives_opened_total")
    );
    assert!(
        parsed
            .sample_families
            .contains("cogzilla_pmtiles_decoded_tile_cache_bytes")
    );

    // An engine without an initialized GPU must omit all GPU metric families.
    let mut cpu_engine = TileEngine::new(8 * 1024 * 1024);
    cpu_engine.gpu = cogzilla_tiler::GpuSlot::none();
    let cpu_parsed = parse_and_validate_prometheus(&render_prometheus_metrics(&cpu_engine));
    assert!(!cpu_parsed.sample_families.contains("cogzilla_gpu_healthy"));
    assert!(
        !cpu_parsed
            .sample_families
            .contains("cogzilla_gpu_coalescer_batch_size")
    );
    assert!(
        !cpu_parsed
            .sample_families
            .contains("cogzilla_gpu_fallbacks_total")
    );
    // All non-GPU extended families (HTTP, AIMD, working memory, origin, Zarr) must be present on CPU-only too.
    for fam in [
        "cogzilla_http_handler_duration_seconds",
        "cogzilla_http_probe_duration_seconds",
        "cogzilla_aimd_local_work_duration_seconds",
        "cogzilla_aimd_local_work_target_seconds",
        "cogzilla_working_memory_reservation_denials_total",
        "cogzilla_working_memory_optional_denials_total",
        "cogzilla_upstream_permit_wait_seconds",
        "cogzilla_upstream_permit_waiters",
        "cogzilla_upstream_permit_timeouts_total",
        "cogzilla_zarr_decoded_chunk_cache_bytes",
        "cogzilla_zarr_shard_index_cache_bytes",
        "cogzilla_zarr_decoded_chunk_cache_max_bytes",
        "cogzilla_zarr_shard_index_cache_max_bytes",
    ] {
        assert!(
            cpu_parsed.sample_families.contains(fam),
            "missing extended metric family `{fam}`"
        );
    }
    let _ = (
        &parsed.helps,
        &parsed.types,
        parsed.series_count,
        &parsed.raw_series,
    );
}

#[tokio::test]
async fn http_telemetry_records_classes_outcomes_probes_bypass_and_compression_denials() {
    use bytes::Bytes;
    use hyper::{Method, Request, StatusCode};
    use std::sync::Arc;

    let engine = Arc::new(TileEngine::new(1024 * 1024));

    // 1. Metadata 2xx (GET + HEAD)
    let r_get = crate::http::handle_bytes_request(
        Arc::clone(&engine),
        Request::builder()
            .method(Method::GET)
            .uri("/conformance")
            .body(Bytes::new())
            .unwrap(),
    )
    .await;
    assert_eq!(r_get.status(), StatusCode::OK);
    let r_head = crate::http::handle_bytes_request(
        Arc::clone(&engine),
        Request::builder()
            .method(Method::HEAD)
            .uri("/conformance")
            .body(Bytes::new())
            .unwrap(),
    )
    .await;
    assert_eq!(r_head.status(), StatusCode::OK);

    // 2. Client error 404 (classified as tile class)
    let r_err = crate::http::handle_bytes_request(
        Arc::clone(&engine),
        Request::builder()
            .method(Method::GET)
            .uri("/no-such-route-xyz")
            .body(Bytes::new())
            .unwrap(),
    )
    .await;
    assert_eq!(r_err.status(), StatusCode::NOT_FOUND);

    // 3. Probe (/healthz) and control-plane scrape bypass (/metrics)
    let r_probe = crate::http::handle_bytes_request(
        Arc::clone(&engine),
        Request::builder()
            .method(Method::GET)
            .uri("/healthz")
            .body(Bytes::new())
            .unwrap(),
    )
    .await;
    assert_eq!(r_probe.status(), StatusCode::OK);
    let r_scrape = crate::http::handle_bytes_request(
        Arc::clone(&engine),
        Request::builder()
            .method(Method::GET)
            .uri("/metrics")
            .body(Bytes::new())
            .unwrap(),
    )
    .await;
    assert_eq!(r_scrape.status(), StatusCode::OK);

    // 4. Optional compression denial under tight working memory: uncompressed response served,
    //    only optional denial increments (mandatory working-memory denials stay 0).
    let tight_store = Arc::new(
        cogzilla_tiler::CogStore::new(1024 * 1024)
            .with_working_mem(Arc::new(cogzilla_rt::WorkingMemoryBudget::new(1024))),
    );
    let tight_engine = Arc::new(TileEngine::with_store(tight_store));
    let r_comp = crate::http::handle_bytes_request(
        Arc::clone(&tight_engine),
        Request::builder()
            .method(Method::GET)
            .uri("/openapi.json")
            .header(hyper::header::ACCEPT_ENCODING, "gzip")
            .body(Bytes::new())
            .unwrap(),
    )
    .await;
    assert_eq!(r_comp.status(), StatusCode::OK);
    assert!(
        r_comp
            .headers()
            .get(hyper::header::CONTENT_ENCODING)
            .is_none()
    );
    let tight_parsed = parse_and_validate_prometheus(&render_prometheus_metrics(&tight_engine));
    assert_eq!(
        tight_parsed.raw_series.get(
            "cogzilla_working_memory_optional_denials_total{site=\"response_compression\",reason=\"too_large\"}"
        ),
        Some(&1.0)
    );
    assert_eq!(
        tight_parsed
            .raw_series
            .get("cogzilla_working_memory_rejected_too_large_total"),
        Some(&0.0)
    );

    let parsed = parse_and_validate_prometheus(&render_prometheus_metrics(&engine));
    assert_eq!(
        parsed.raw_series.get(
            "cogzilla_http_handler_duration_seconds_count{class=\"metadata\",outcome=\"2xx\"}"
        ),
        Some(&2.0)
    );
    assert_eq!(
        parsed
            .raw_series
            .get("cogzilla_http_handler_duration_seconds_count{class=\"tile\",outcome=\"4xx\"}"),
        Some(&1.0)
    );
    assert_eq!(
        parsed
            .raw_series
            .get("cogzilla_http_handler_duration_seconds_count{class=\"tile\",outcome=\"5xx\"}"),
        Some(&0.0)
    );
    assert_eq!(
        parsed
            .raw_series
            .get("cogzilla_http_probe_duration_seconds_count"),
        Some(&1.0)
    );
}

#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
#[test]
fn gpu_extended_prometheus_metrics_emit_all_families_when_gpu_initialized() {
    let Some(gpu) = cogzilla_tiler::GpuBackend::try_init(16 * 1024 * 1024) else {
        return;
    };
    let mut engine = TileEngine::new(8 * 1024 * 1024);
    engine.gpu = cogzilla_tiler::GpuSlot::ready(gpu);
    let text = render_prometheus_metrics(&engine);
    let parsed = parse_and_validate_prometheus(&text);
    for fam in [
        "cogzilla_gpu_coalescer_batch_size",
        "cogzilla_gpu_coalescer_queue_wait_seconds",
        "cogzilla_gpu_coalescer_readback_seconds",
        "cogzilla_gpu_coalescer_cancelled_before_submit_total",
        "cogzilla_gpu_coalescer_rejections_total",
        "cogzilla_gpu_coalescer_staging_splits_total",
        "cogzilla_gpu_coalescer_ring_full_waits_total",
        "cogzilla_gpu_coalescer_staging_events_total",
        "cogzilla_gpu_coalescer_readback_failures_total",
        "cogzilla_gpu_coalescer_pending_jobs",
        "cogzilla_gpu_coalescer_pending_limit_jobs",
        "cogzilla_gpu_coalescer_ring_depth",
        "cogzilla_gpu_coalescer_ring_in_flight",
        "cogzilla_gpu_coalescer_staging_bytes",
        "cogzilla_gpu_coalescer_staging_peak_bytes",
        "cogzilla_gpu_coalescer_batch_staging_limit_bytes",
        "cogzilla_gpu_coalescer_window_seconds",
        "cogzilla_gpu_healthy",
        "cogzilla_gpu_policy_declines_total",
        "cogzilla_gpu_fallbacks_total",
        "cogzilla_gpu_slab_cache_evictions_total",
        "cogzilla_gpu_multi_slab_cache_evictions_total",
        "cogzilla_gpu_slab_cache_max_bytes",
        "cogzilla_gpu_multi_slab_cache_max_bytes",
    ] {
        assert!(
            parsed.sample_families.contains(fam),
            "missing GPU metric family `{fam}`"
        );
    }
    assert_eq!(parsed.raw_series.get("cogzilla_gpu_healthy"), Some(&1.0));
    // Startup ring frames should have allocated initial staging buffers.
    assert!(
        *parsed
            .raw_series
            .get("cogzilla_gpu_coalescer_staging_bytes")
            .unwrap_or(&0.0)
            > 0.0
    );
}

#[test]
fn zarr_and_pmtiles_prometheus_text_matches_exact_exposition_format() {
    let zarr = cogzilla_tiler::zarr::ZarrCaches::new();
    zarr.metrics.stores_opened.store(2, Ordering::Relaxed);
    zarr.metrics.chunks_fetched.store(5, Ordering::Relaxed);
    zarr.metrics.chunk_holes.store(1, Ordering::Relaxed);
    zarr.metrics.bytes_decoded.store(4096, Ordering::Relaxed);
    zarr.metrics.cap_refusals.store(3, Ordering::Relaxed);

    let mut zarr_out = String::new();
    append_zarr_metrics(&zarr, &mut zarr_out);
    assert_eq!(
        zarr_out,
        concat!(
            "# HELP cogzilla_zarr_stores_opened_total Total Zarr hierarchies opened.\n",
            "# TYPE cogzilla_zarr_stores_opened_total counter\n",
            "cogzilla_zarr_stores_opened_total 2\n",
            "# HELP cogzilla_zarr_chunks_fetched_total Total Zarr chunks decoded.\n",
            "# TYPE cogzilla_zarr_chunks_fetched_total counter\n",
            "cogzilla_zarr_chunks_fetched_total 5\n",
            "# HELP cogzilla_zarr_chunk_holes_total Unwritten Zarr chunk holes short-circuited.\n",
            "# TYPE cogzilla_zarr_chunk_holes_total counter\n",
            "cogzilla_zarr_chunk_holes_total 1\n",
            "# HELP cogzilla_zarr_bytes_decoded_total Resident bytes decoded from Zarr chunks.\n",
            "# TYPE cogzilla_zarr_bytes_decoded_total counter\n",
            "cogzilla_zarr_bytes_decoded_total 4096\n",
            "# HELP cogzilla_zarr_cap_refusals_total Zarr requests refused by fan-out or decode caps.\n",
            "# TYPE cogzilla_zarr_cap_refusals_total counter\n",
            "cogzilla_zarr_cap_refusals_total 3\n",
            "# HELP cogzilla_zarr_hierarchy_cache_entries Cached Zarr store hierarchies.\n",
            "# TYPE cogzilla_zarr_hierarchy_cache_entries gauge\n",
            "cogzilla_zarr_hierarchy_cache_entries 0\n",
            "# HELP cogzilla_zarr_remote_chunk_cache_bytes Resident bytes in the Zarr remote chunk cache.\n",
            "# TYPE cogzilla_zarr_remote_chunk_cache_bytes gauge\n",
            "cogzilla_zarr_remote_chunk_cache_bytes 0\n",
        )
    );

    let pmtiles = cogzilla_tiler::pmtiles::PmTilesState::new();
    pmtiles.metrics.archives_opened.store(1, Ordering::Relaxed);
    pmtiles.metrics.leaf_dir_fetches.store(4, Ordering::Relaxed);
    pmtiles.metrics.tiles_fetched.store(12, Ordering::Relaxed);
    pmtiles.metrics.passthrough_hits.store(7, Ordering::Relaxed);
    pmtiles.metrics.tile_holes.store(2, Ordering::Relaxed);
    pmtiles.metrics.bytes_decoded.store(8192, Ordering::Relaxed);

    let mut pmtiles_out = String::new();
    append_pmtiles_metrics(&pmtiles, &mut pmtiles_out);
    assert_eq!(
        pmtiles_out,
        concat!(
            "# HELP cogzilla_pmtiles_archives_opened_total Total PMTiles archives opened.\n",
            "# TYPE cogzilla_pmtiles_archives_opened_total counter\n",
            "cogzilla_pmtiles_archives_opened_total 1\n",
            "# HELP cogzilla_pmtiles_leaf_dir_fetches_total Total PMTiles leaf directory fetches.\n",
            "# TYPE cogzilla_pmtiles_leaf_dir_fetches_total counter\n",
            "cogzilla_pmtiles_leaf_dir_fetches_total 4\n",
            "# HELP cogzilla_pmtiles_tiles_fetched_total Total PMTiles tiles fetched.\n",
            "# TYPE cogzilla_pmtiles_tiles_fetched_total counter\n",
            "cogzilla_pmtiles_tiles_fetched_total 12\n",
            "# HELP cogzilla_pmtiles_passthrough_hits_total Zero-decode PMTiles pass-through tiles.\n",
            "# TYPE cogzilla_pmtiles_passthrough_hits_total counter\n",
            "cogzilla_pmtiles_passthrough_hits_total 7\n",
            "# HELP cogzilla_pmtiles_tile_holes_total Missing sparse interior PMTiles tiles (204).\n",
            "# TYPE cogzilla_pmtiles_tile_holes_total counter\n",
            "cogzilla_pmtiles_tile_holes_total 2\n",
            "# HELP cogzilla_pmtiles_bytes_decoded_total Resident bytes decoded from PMTiles tiles.\n",
            "# TYPE cogzilla_pmtiles_bytes_decoded_total counter\n",
            "cogzilla_pmtiles_bytes_decoded_total 8192\n",
            "# HELP cogzilla_pmtiles_archive_cache_entries Cached opened PMTiles archives.\n",
            "# TYPE cogzilla_pmtiles_archive_cache_entries gauge\n",
            "cogzilla_pmtiles_archive_cache_entries 0\n",
            "# HELP cogzilla_pmtiles_leaf_dir_cache_bytes Resident bytes in the PMTiles leaf directory cache.\n",
            "# TYPE cogzilla_pmtiles_leaf_dir_cache_bytes gauge\n",
            "cogzilla_pmtiles_leaf_dir_cache_bytes 0\n",
            "# HELP cogzilla_pmtiles_decoded_tile_cache_bytes Resident bytes in the PMTiles decoded tile cache.\n",
            "# TYPE cogzilla_pmtiles_decoded_tile_cache_bytes gauge\n",
            "cogzilla_pmtiles_decoded_tile_cache_bytes 0\n",
        )
    );
}

#[test]
fn working_memory_busy_burst_and_site_denials_render_on_metrics_and_stats() {
    let store = std::sync::Arc::new(cogzilla_tiler::CogStore::new(1024 * 1024).with_working_mem(
        std::sync::Arc::new(cogzilla_rt::WorkingMemoryBudget::new(1024)),
    ));
    let engine = TileEngine::with_store(store);
    let budget = std::sync::Arc::clone(&engine.tiler.working_mem);
    let limit = budget.limit_bytes();
    let held = budget.try_acquire(limit).unwrap();
    budget
        .try_acquire_at(cogzilla_rt::WorkingMemorySite::BboxRender, 1)
        .unwrap_err();
    budget.reject_too_large_at(cogzilla_rt::WorkingMemorySite::NativeZonal, limit + 1);

    let open = parse_and_validate_prometheus(&render_prometheus_metrics(&engine));
    let get = |p: &ParsedExposition, k: &str| p.raw_series.get(k).copied();
    assert_eq!(get(&open, "cogzilla_working_memory_busy_active"), Some(1.0));
    assert_eq!(
        get(&open, "cogzilla_working_memory_busy_bursts_total"),
        Some(0.0)
    );
    assert_eq!(
        get(&open, "cogzilla_working_memory_rejected_busy_total"),
        Some(1.0)
    );
    assert_eq!(
        get(
            &open,
            "cogzilla_working_memory_reservation_denials_total{site=\"bbox_render\",reason=\"busy\"}"
        ),
        Some(1.0)
    );
    assert_eq!(
        get(
            &open,
            "cogzilla_working_memory_reservation_denials_total{site=\"native_zonal\",reason=\"too_large\"}"
        ),
        Some(1.0)
    );

    std::thread::sleep(std::time::Duration::from_millis(5));
    drop(held);
    let closed = parse_and_validate_prometheus(&render_prometheus_metrics(&engine));
    assert_eq!(
        get(&closed, "cogzilla_working_memory_busy_active"),
        Some(0.0)
    );
    assert_eq!(
        get(&closed, "cogzilla_working_memory_busy_bursts_total"),
        Some(1.0)
    );
    assert!(
        get(
            &closed,
            "cogzilla_working_memory_busy_burst_duration_seconds_total"
        )
        .unwrap()
            >= 0.005
    );
    assert!(
        get(
            &closed,
            "cogzilla_working_memory_busy_burst_duration_seconds_max"
        )
        .unwrap()
            >= 0.005
    );
    let stats: serde_json::Value = serde_json::from_str(&render_stats_json(&engine)).unwrap();
    assert_eq!(stats["working_memory"]["busy_bursts"], 1);
    assert_eq!(stats["working_memory"]["busy_active"], 0);
    assert!(
        stats["working_memory"]["busy_burst_duration_seconds_total"]
            .as_f64()
            .unwrap()
            >= 0.005
    );
}

#[tokio::test]
async fn owner_observability_33_request_accounting_and_opt_in_diagnostics() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use bytes::Bytes;
    use http_body_util::BodyExt;
    use hyper::header::{ACCESS_CONTROL_EXPOSE_HEADERS, ETAG, HeaderValue};
    use hyper::{HeaderMap, Response, StatusCode};
    use tokio::sync::Notify;

    let engine = Arc::new(
        TileEngine::with_store_and_tile_cache(
            Arc::new(cogzilla_tiler::CogStore::new(4 * 1024 * 1024)),
            4 * 1024 * 1024,
        )
        .with_diagnostics_headers(true),
    );

    let key = "cog:tile:accounting-33".to_string();
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let renders = Arc::new(AtomicUsize::new(0));

    // 1. Cold leader held long enough to enroll 31 followers.
    let leader_eng = Arc::clone(&engine);
    let leader_key = key.clone();
    let entered_c = Arc::clone(&entered);
    let release_c = Arc::clone(&release);
    let renders_c = Arc::clone(&renders);
    let leader_task = tokio::spawn(async move {
        let leader_stats = Arc::clone(&leader_eng.stats);
        leader_eng
            .tile_cache
            .get_or_render_with_disposition(leader_key, || async move {
                renders_c.fetch_add(1, Ordering::SeqCst);
                entered_c.notify_one();
                release_c.notified().await;
                let receipt = cogzilla_tiler::ExecutionReceipt::fused_cpu(
                    cogzilla_tiler::GpuDecision::NotAttempted,
                );
                leader_stats.record_receipt(receipt);
                Ok((Bytes::from_static(b"png-bytes"), "image/png"))
            })
            .await
            .unwrap()
    });

    entered.notified().await;

    // 2. Enroll 31 concurrent followers on the exact same key.
    let mut follower_tasks = Vec::with_capacity(31);
    for _ in 0..31 {
        let eng = Arc::clone(&engine);
        let k = key.clone();
        let r = Arc::clone(&renders);
        follower_tasks.push(tokio::spawn(async move {
            eng.tile_cache
                .get_or_render_with_disposition(k, || async move {
                    r.fetch_add(1, Ordering::SeqCst);
                    Ok((Bytes::from_static(b"unexpected"), "image/png"))
                })
                .await
                .unwrap()
        }));
    }
    while engine.tile_cache.coalesced.load(Ordering::Relaxed) < 31 {
        tokio::task::yield_now().await;
    }

    // Release the leader; 1 leader + 31 followers complete.
    release.notify_one();
    let (leader_tile, leader_disp) = leader_task.await.unwrap();
    assert_eq!(leader_disp.claim, crate::tile_cache::CacheClaim::Lead);
    let mut follow_disps = Vec::with_capacity(31);
    for t in follower_tasks {
        let (tile, disp) = t.await.unwrap();
        assert_eq!(tile.bytes, leader_tile.bytes);
        assert_eq!(disp.claim, crate::tile_cache::CacheClaim::Follow);
        follow_disps.push(disp);
    }
    assert_eq!(renders.load(Ordering::SeqCst), 1, "only 1 actual render");

    // 3. Issue 1 warm conditional request (If-None-Match matches leader's ETag -> 304).
    let (hit_tile, hit_disp) = engine
        .tile_cache
        .get_or_render_with_disposition(key.clone(), || async {
            renders.fetch_add(1, Ordering::SeqCst);
            Ok((Bytes::from_static(b"unexpected"), "image/png"))
        })
        .await
        .unwrap();
    assert_eq!(hit_disp.claim, crate::tile_cache::CacheClaim::Hit);
    let etag = hit_tile.etag.as_ref().expect("binary tile has ETag");
    assert_eq!(Some(etag), leader_tile.etag.as_ref());
    engine
        .stats
        .http_304_not_modified
        .fetch_add(1, Ordering::Relaxed);

    // 4. Exercise stream completion outcomes (Eof, Error, Dropped).
    let make_stream = |items: Vec<Result<Bytes, std::io::Error>>| {
        let permit = engine
            .aimd
            .try_acquire_class(crate::aimd::WorkloadClass::Heavy)
            .unwrap();
        let mut sb = crate::http::StreamBody::new(futures_util::stream::iter(items));
        sb.attach_permit(permit.into_owned(Arc::clone(&engine)));
        crate::http::RespBody::Stream(sb)
    };
    let _ = make_stream(vec![Ok(Bytes::from_static(b"ok"))])
        .collect()
        .await
        .unwrap();
    let _ = make_stream(vec![Err(std::io::Error::other("boom"))])
        .collect()
        .await
        .unwrap_err();
    drop(make_stream(vec![Ok(Bytes::from_static(b"unpolled"))]));

    // 5. Reconcile across JSON /stats AND Prometheus /metrics.
    let stats: serde_json::Value = serde_json::from_str(&render_stats_json(&engine)).unwrap();
    assert_eq!(stats["http_304_not_modified"], 1);
    assert_eq!(stats["owner_telemetry"]["tile_cache_claims"]["lead"], 1);
    assert_eq!(stats["owner_telemetry"]["tile_cache_claims"]["follow"], 31);
    assert_eq!(stats["owner_telemetry"]["tile_cache_claims"]["hit"], 1);
    assert_eq!(stats["owner_telemetry"]["tile_cache_claims"]["bypass"], 0);
    assert_eq!(stats["owner_telemetry"]["tile_publications"]["inserted"], 1);
    assert_eq!(
        stats["owner_telemetry"]["render_outputs"]["fused_cpu"]["not_attempted"],
        1
    );
    assert_eq!(stats["owner_telemetry"]["stream_completions"]["eof"], 1);
    assert_eq!(stats["owner_telemetry"]["stream_completions"]["error"], 1);
    assert_eq!(stats["owner_telemetry"]["stream_completions"]["dropped"], 1);

    let prom_text = render_prometheus_metrics(&engine);
    let prom = parse_and_validate_prometheus(&prom_text);
    assert_eq!(
        prom.raw_series
            .get("cogzilla_tile_cache_claims_total{claim=\"lead\"}"),
        Some(&1.0)
    );
    assert_eq!(
        prom.raw_series
            .get("cogzilla_tile_cache_claims_total{claim=\"follow\"}"),
        Some(&31.0)
    );
    assert_eq!(
        prom.raw_series
            .get("cogzilla_tile_cache_claims_total{claim=\"hit\"}"),
        Some(&1.0)
    );
    assert_eq!(
        prom.raw_series
            .get("cogzilla_tile_publications_total{result=\"inserted\"}"),
        Some(&1.0)
    );
    assert_eq!(
        prom.raw_series
            .get("cogzilla_render_outputs_total{path=\"fused_cpu\",gpu=\"not_attempted\"}"),
        Some(&1.0)
    );
    assert_eq!(
        prom.raw_series
            .get("cogzilla_stream_completions_total{outcome=\"eof\"}"),
        Some(&1.0)
    );
    assert_eq!(
        prom.raw_series
            .get("cogzilla_stream_completions_total{outcome=\"error\"}"),
        Some(&1.0)
    );
    assert_eq!(
        prom.raw_series
            .get("cogzilla_stream_completions_total{outcome=\"dropped\"}"),
        Some(&1.0)
    );

    // 6. Verify opt-in HTTP diagnostics & case-insensitive CORS exposure merging.
    let mut leader_resp = Response::new(crate::http::RespBody::empty());
    leader_resp.headers_mut().insert(ETAG, etag.clone());
    leader_resp.headers_mut().insert(
        ACCESS_CONTROL_EXPOSE_HEADERS,
        HeaderValue::from_static("x-request-id, ETag"),
    );
    crate::http::finalize::headers_with_diagnostics(
        &mut leader_resp,
        12.5,
        false,
        true,
        Some(crate::http::finalize::RequestDiagnostics {
            cache: Some(leader_disp),
            leader_receipt: Some(cogzilla_tiler::ExecutionReceipt::fused_cpu(
                cogzilla_tiler::GpuDecision::NotAttempted,
            )),
        }),
    );
    assert_eq!(
        leader_resp.headers().get("x-cogzilla-cache").unwrap(),
        "lead"
    );
    assert_eq!(
        leader_resp.headers().get("x-cogzilla-render").unwrap(),
        "fused_cpu"
    );
    assert_eq!(
        leader_resp.headers().get("x-cogzilla-gpu").unwrap(),
        "not_attempted"
    );
    let exposed = leader_resp
        .headers()
        .get(ACCESS_CONTROL_EXPOSE_HEADERS)
        .unwrap()
        .to_str()
        .unwrap();
    assert!(exposed.contains("ETag") && exposed.contains("X-Cogzilla-Cache"));
    assert!(exposed.contains("X-Cogzilla-Render") && exposed.contains("X-Cogzilla-GPU"));

    // Follower gets X-Cogzilla-Cache: follow + flight;dur=... and NO fabricated render/GPU headers.
    let mut follow_resp = Response::new(crate::http::RespBody::empty());
    crate::http::finalize::headers_with_diagnostics(
        &mut follow_resp,
        21.4,
        false,
        true,
        Some(crate::http::finalize::RequestDiagnostics {
            cache: Some(crate::tile_cache::TileCacheDisposition {
                claim: crate::tile_cache::CacheClaim::Follow,
                flight_wait: Duration::from_millis(18),
            }),
            leader_receipt: Some(cogzilla_tiler::ExecutionReceipt::gpu()),
        }),
    );
    assert_eq!(
        follow_resp.headers().get("x-cogzilla-cache").unwrap(),
        "follow"
    );
    assert!(follow_resp.headers().get("x-cogzilla-render").is_none());
    assert!(follow_resp.headers().get("x-cogzilla-gpu").is_none());
    let st = follow_resp
        .headers()
        .get("server-timing")
        .unwrap()
        .to_str()
        .unwrap();
    assert!(st.contains("total;dur=21.40") && st.contains("flight;dur=18.00"));

    // Sanity check unused imports.
    let _ = (StatusCode::OK, HeaderMap::new());
}

#[tokio::test]
async fn end_to_end_http_33_request_accounting_with_real_router_and_304() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    use bytes::Bytes;
    use cogzilla_tiler::ByteStore;
    use http_body_util::{BodyExt, Full};
    use hyper::Request;
    use hyper::header::{CACHE_CONTROL, ETAG, IF_NONE_MATCH};
    use tokio::sync::Notify;

    // Build a valid tiny 64x64 EPSG:3857 GeoTIFF in memory.
    let f32_bytes: Vec<u8> = std::iter::repeat_n(128.0f32.to_le_bytes(), 64 * 64)
        .flatten()
        .collect();
    let tif_bytes = cogzilla_tiff::geotiff::encode_geotiff_f32(
        64,
        64,
        &f32_bytes,
        [-20_037_508.34, -20_037_508.34, 20_037_508.34, 20_037_508.34],
        3857,
        false,
    );

    // Custom ByteStore that pauses the FIRST tile-data read (after header open) on a barrier so
    // 31 concurrent HTTP requests deterministically enroll as singleflight followers.
    #[derive(Clone)]
    struct GateStore {
        mem: cogzilla_tiler::MemoryByteStore,
        gate_armed: Arc<AtomicBool>,
        entered_flag: Arc<AtomicBool>,
        entered: Arc<Notify>,
        released: Arc<AtomicBool>,
        release: Arc<Notify>,
    }

    impl ByteStore for GateStore {
        fn store_id(&self) -> u64 {
            888_033
        }

        async fn get_range(
            &self,
            uri: &str,
            offset: u64,
            len: u64,
        ) -> Result<cogzilla_tiler::RangeResponse, cogzilla_tiler::IoError> {
            if self.gate_armed.load(Ordering::Acquire) {
                self.entered_flag.store(true, Ordering::Release);
                self.entered.notify_waiters();
                while !self.released.load(Ordering::Acquire) {
                    let fut = self.release.notified();
                    if self.released.load(Ordering::Acquire) {
                        break;
                    }
                    fut.await;
                }
            }
            self.mem.get_range(uri, offset, len).await
        }

        async fn get_suffix(
            &self,
            uri: &str,
            suffix_len: u64,
        ) -> Result<Option<cogzilla_tiler::RangeResponse>, cogzilla_tiler::IoError> {
            self.mem.get_suffix(uri, suffix_len).await
        }

        async fn get_size(&self, uri: &str) -> Result<Option<u64>, cogzilla_tiler::IoError> {
            self.mem.get_size(uri).await
        }

        async fn get_bytes_capped(
            &self,
            uri: &str,
            max_bytes: usize,
        ) -> Result<Bytes, cogzilla_tiler::IoError> {
            self.mem.get_bytes_capped(uri, max_bytes).await
        }
    }

    let uri = "acct://scene.tif";
    let mem = cogzilla_tiler::MemoryByteStore::new();
    mem.insert(uri, tif_bytes);
    let gate_armed = Arc::new(AtomicBool::new(false));
    let entered_flag = Arc::new(AtomicBool::new(false));
    let entered = Arc::new(Notify::new());
    let released = Arc::new(AtomicBool::new(false));
    let release = Arc::new(Notify::new());

    // Disable block cache (`cache_mb(0)`) so `open_cog` warms only metadata while the
    // tile-data read deterministically hits `GateStore::get_range` and pauses on the barrier.
    let store = cogzilla_tiler::CogStore::builder()
        .cache_mb(0)
        .register_scheme_store(
            "acct",
            GateStore {
                mem,
                gate_armed: Arc::clone(&gate_armed),
                entered_flag: Arc::clone(&entered_flag),
                entered: Arc::clone(&entered),
                released: Arc::clone(&released),
                release: Arc::clone(&release),
            },
        )
        .expect("register acct scheme")
        .build();
    let engine = Arc::new(
        TileEngine::with_store_and_tile_cache(Arc::new(store), 4 * 1024 * 1024)
            .with_aimd(crate::aimd::AimdLimiter::new(false, 64, 64, 64, 5_000))
            .with_diagnostics_headers(true),
    );

    // Pre-warm only the opened COG header metadata (encoded tile cache remains empty).
    let _ = engine.tiler.open_cog(uri).await.expect("warm COG metadata");
    gate_armed.store(true, Ordering::Release);

    let req_uri = "/cog/tiles/WebMercatorQuad/0/0/0.png?url=acct://scene.tif";

    // 1. Fire cold leader HTTP request and wait until it enters the gated block read.
    let leader_eng = Arc::clone(&engine);
    let leader_task = tokio::spawn(async move {
        let req = Request::get(req_uri).body(Full::new(Bytes::new())).unwrap();
        crate::http::handle_request(leader_eng, req).await.unwrap()
    });
    tokio::time::timeout(Duration::from_secs(10), async {
        while !entered_flag.load(Ordering::Acquire) {
            let fut = entered.notified();
            if entered_flag.load(Ordering::Acquire) {
                break;
            }
            fut.await;
        }
    })
    .await
    .expect("leader should reach GateStore::get_range within 10s");

    // 2. Fire 31 concurrent follower HTTP requests on the exact same URL.
    let mut follower_tasks = Vec::with_capacity(31);
    for _ in 0..31 {
        let eng = Arc::clone(&engine);
        follower_tasks.push(tokio::spawn(async move {
            let req = Request::get(req_uri).body(Full::new(Bytes::new())).unwrap();
            crate::http::handle_request(eng, req).await.unwrap()
        }));
    }
    tokio::time::timeout(Duration::from_secs(10), async {
        while engine.tile_cache.coalesced.load(Ordering::Relaxed) < 31 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("all 31 followers should enroll in singleflight within 10s");

    // 3. Release the leader and verify all 32 HTTP responses.
    released.store(true, Ordering::Release);
    release.notify_waiters();

    let leader_resp = tokio::time::timeout(Duration::from_secs(10), leader_task)
        .await
        .expect("leader response should complete within 10s")
        .unwrap();
    assert_eq!(leader_resp.status(), hyper::StatusCode::OK);
    assert_eq!(
        leader_resp.headers().get("x-cogzilla-cache").unwrap(),
        "lead"
    );
    assert!(
        leader_resp.headers().get("x-cogzilla-render").is_some(),
        "cold leader with diagnostics enabled must emit X-Cogzilla-Render"
    );
    assert!(
        leader_resp.headers().get("x-cogzilla-gpu").is_some(),
        "cold leader with diagnostics enabled must emit X-Cogzilla-GPU"
    );
    assert_eq!(
        leader_resp.headers().get(CACHE_CONTROL).unwrap(),
        "no-store",
        "opt-in per-request diagnostics must set Cache-Control: no-store for CDN safety"
    );
    let etag = leader_resp
        .headers()
        .get(ETAG)
        .expect("leader tile has ETag")
        .clone();
    let leader_body = leader_resp.into_body().collect().await.unwrap().to_bytes();
    assert!(!leader_body.is_empty());

    for ft in follower_tasks {
        let resp = tokio::time::timeout(Duration::from_secs(10), ft)
            .await
            .expect("follower response should complete within 10s")
            .unwrap();
        assert_eq!(resp.status(), hyper::StatusCode::OK);
        assert_eq!(resp.headers().get("x-cogzilla-cache").unwrap(), "follow");
        assert!(
            resp.headers().get("x-cogzilla-render").is_none(),
            "follower must never fabricate X-Cogzilla-Render"
        );
        assert!(
            resp.headers().get("x-cogzilla-gpu").is_none(),
            "follower must never fabricate X-Cogzilla-GPU"
        );
        assert_eq!(resp.headers().get(CACHE_CONTROL).unwrap(), "no-store");
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(body, leader_body);
    }

    // 4. Issue 1 real conditional warm HTTP request (If-None-Match -> 304 Not Modified).
    let cond_req = Request::get(req_uri)
        .header(IF_NONE_MATCH, etag)
        .body(Full::new(Bytes::new()))
        .unwrap();
    let cond_resp = crate::http::handle_request(Arc::clone(&engine), cond_req)
        .await
        .unwrap();
    assert_eq!(cond_resp.status(), hyper::StatusCode::NOT_MODIFIED);
    assert_eq!(cond_resp.headers().get("x-cogzilla-cache").unwrap(), "hit");
    assert_eq!(
        cond_resp.headers().get(CACHE_CONTROL).unwrap(),
        "no-store",
        "conditional 304 with opt-in diagnostics must also force Cache-Control: no-store"
    );
    assert!(cond_resp.headers().get("x-cogzilla-render").is_none());
    assert!(cond_resp.headers().get("x-cogzilla-gpu").is_none());

    // 5. Reconcile all 33 real HTTP requests across /stats JSON and /metrics Prometheus.
    let stats: serde_json::Value = serde_json::from_str(&render_stats_json(&engine)).unwrap();
    assert_eq!(stats["http_304_not_modified"], 1);
    assert_eq!(stats["owner_telemetry"]["tile_cache_claims"]["lead"], 1);
    assert_eq!(stats["owner_telemetry"]["tile_cache_claims"]["follow"], 31);
    assert_eq!(stats["owner_telemetry"]["tile_cache_claims"]["hit"], 1);
    assert_eq!(stats["owner_telemetry"]["tile_publications"]["inserted"], 1);

    let prom_text = render_prometheus_metrics(&engine);
    let prom = parse_and_validate_prometheus(&prom_text);
    assert_eq!(
        prom.raw_series
            .get("cogzilla_tile_cache_claims_total{claim=\"lead\"}"),
        Some(&1.0)
    );
    assert_eq!(
        prom.raw_series
            .get("cogzilla_tile_cache_claims_total{claim=\"follow\"}"),
        Some(&31.0)
    );
    assert_eq!(
        prom.raw_series
            .get("cogzilla_tile_cache_claims_total{claim=\"hit\"}"),
        Some(&1.0)
    );
    assert_eq!(
        prom.raw_series
            .get("cogzilla_tile_publications_total{result=\"inserted\"}"),
        Some(&1.0)
    );
    assert_eq!(
        prom.raw_series.get("cogzilla_http_304_not_modified_total"),
        Some(&1.0)
    );
}

#[test]
fn invalidation_telemetry_projects_store_events_engine_applications_and_lag() {
    let engine = TileEngine::new(16 * 1024 * 1024);

    // Trigger one scoped invalidation on the store before syncing the engine.
    engine.store.invalidate_uri("mem://a.tif", None);
    assert_eq!(engine.invalidation_cursor_lag(), 1);

    let before_sync_stats: serde_json::Value =
        serde_json::from_str(&render_stats_json(&engine)).unwrap();
    assert_eq!(
        before_sync_stats["owner_telemetry"]["invalidations"]["store_scoped"],
        1
    );
    assert_eq!(
        before_sync_stats["owner_telemetry"]["invalidations"]["cursor_lag"],
        1
    );

    // Syncing applies the scoped invalidation and brings lag back to 0.
    engine.sync_tile_cache_epoch();
    assert_eq!(engine.invalidation_cursor_lag(), 0);

    // Trigger a full clear and sync again.
    engine.store.clear_open_uris();
    assert_eq!(engine.invalidation_cursor_lag(), 1);
    engine.sync_tile_cache_epoch();
    assert_eq!(engine.invalidation_cursor_lag(), 0);

    let stats: serde_json::Value = serde_json::from_str(&render_stats_json(&engine)).unwrap();
    let inv = &stats["owner_telemetry"]["invalidations"];
    assert_eq!(inv["store_scoped"], 1);
    assert_eq!(inv["store_full_clear"], 1);
    assert_eq!(inv["store_log_overflow"], 0);
    assert_eq!(inv["engine_applied_scoped"], 1);
    assert_eq!(inv["engine_applied_full"], 1);
    assert_eq!(inv["cursor_lag"], 0);

    let prom_text = render_prometheus_metrics(&engine);
    let prom = parse_and_validate_prometheus(&prom_text);
    assert_eq!(
        prom.raw_series
            .get("cogzilla_store_invalidations_total{reason=\"scoped\"}"),
        Some(&1.0)
    );
    assert_eq!(
        prom.raw_series
            .get("cogzilla_store_invalidations_total{reason=\"full_clear\"}"),
        Some(&1.0)
    );
    assert_eq!(
        prom.raw_series
            .get("cogzilla_engine_invalidation_applications_total{scope=\"scoped\"}"),
        Some(&1.0)
    );
    assert_eq!(
        prom.raw_series
            .get("cogzilla_engine_invalidation_applications_total{scope=\"full\"}"),
        Some(&1.0)
    );
    assert_eq!(
        prom.raw_series
            .get("cogzilla_engine_invalidation_cursor_lag"),
        Some(&0.0)
    );

    // Overflow the bounded invalidation log (cap = 1024) and verify store_log_overflow increments
    // once per evicted log entry in both JSON and Prometheus.
    for i in 0..1030 {
        engine
            .store
            .invalidate_uri(&format!("mem://burst-{i}.tif"), None);
    }
    engine.sync_tile_cache_epoch();
    let overflow_stats: serde_json::Value =
        serde_json::from_str(&render_stats_json(&engine)).unwrap();
    let overflow_count = overflow_stats["owner_telemetry"]["invalidations"]["store_log_overflow"]
        .as_u64()
        .unwrap();
    assert!(
        overflow_count > 0,
        "exceeding bounded invalidation log cap must record store_log_overflow"
    );
    let overflow_prom = parse_and_validate_prometheus(&render_prometheus_metrics(&engine));
    assert_eq!(
        overflow_prom
            .raw_series
            .get("cogzilla_store_invalidations_total{reason=\"overflow\"}"),
        Some(&(overflow_count as f64))
    );
}
