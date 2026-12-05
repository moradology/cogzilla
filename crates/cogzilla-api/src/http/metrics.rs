//! JSON `/stats` and Prometheus `/metrics` exposition for [`TileEngine`].
//!
//! Both formats render from a single [`MetricsSnapshot`] and shared [`MetricEntry`] descriptor
//! tables so `/stats` JSON keys and `/metrics` Prometheus series stay in lockstep.

use std::fmt::Write;
use std::sync::atomic::Ordering;

use crate::engine::TileEngine;

#[derive(Clone, Copy)]
enum MetricKind {
    Counter,
    Gauge,
}

impl MetricKind {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Counter => "counter",
            Self::Gauge => "gauge",
        }
    }
}

struct MetricEntry {
    json_key: &'static str,
    prom_name: &'static str,
    kind: MetricKind,
    help: &'static str,
    value: u64,
}

impl MetricEntry {
    const fn counter(
        json_key: &'static str,
        prom_name: &'static str,
        help: &'static str,
        value: u64,
    ) -> Self {
        Self { json_key, prom_name, kind: MetricKind::Counter, help, value }
    }

    const fn gauge(
        json_key: &'static str,
        prom_name: &'static str,
        help: &'static str,
        value: u64,
    ) -> Self {
        Self { json_key, prom_name, kind: MetricKind::Gauge, help, value }
    }
}

struct DiskCacheSnapshot {
    entries: [MetricEntry; 6],
    max_bytes: u64,
}

struct GpuSnapshot {
    top: [MetricEntry; 2],
    slab_entries: [MetricEntry; 3],
    slab_max_bytes: u64,
    multi_slab_entries: [MetricEntry; 3],
    multi_slab_max_bytes: u64,
    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    healthy: bool,
    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    slab_evictions: u64,
    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    multi_slab_evictions: u64,
    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    coalescer: cogzilla_tiler::deps::gpu::CoalescerTelemetrySnapshot,
    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    fallback: cogzilla_tiler::GpuFallbackSnapshot,
}

struct MetricsSnapshot {
    core: [MetricEntry; 17],
    aimd: [MetricEntry; 13],
    working_memory: [MetricEntry; 5],
    disk_cache: Option<DiskCacheSnapshot>,
    gpu: Option<GpuSnapshot>,
    #[cfg(feature = "pgstac")]
    pgstac: Option<cogzilla_pgstac::PgStacStats>,
}

impl MetricsSnapshot {
    fn capture(engine: &TileEngine) -> Self {
        let aimd = engine.aimd.snapshot();
        let aimd_tile = engine.aimd.snapshot_class(crate::aimd::WorkloadClass::Tile);
        let aimd_meta = engine.aimd.snapshot_class(crate::aimd::WorkloadClass::Metadata);
        let aimd_heavy = engine.aimd.snapshot_class(crate::aimd::WorkloadClass::Heavy);
        let core = [
            MetricEntry::counter(
                "tiles_served",
                "cogzilla_tiles_served_total",
                "Total tiles rendered or served.",
                engine.stats.tiles_served.load(Ordering::Relaxed),
            ),
            MetricEntry::counter(
                "empty_short_circuits",
                "cogzilla_empty_short_circuits_total",
                "Empty/nodata tiles short-circuited.",
                engine.stats.empty_short_circuits.load(Ordering::Relaxed),
            ),
            MetricEntry::counter(
                "passthrough_hits",
                "cogzilla_passthrough_hits_total",
                "Zero-decode JPEG/WebP pass-through tiles.",
                engine.stats.passthrough_hits.load(Ordering::Relaxed),
            ),
            MetricEntry::counter(
                "http_304_not_modified",
                "cogzilla_http_304_not_modified_total",
                "Conditional GET 304 Not Modified responses.",
                engine.stats.http_304_not_modified.load(Ordering::Relaxed),
            ),
            MetricEntry::counter(
                "cache_hits",
                "cogzilla_block_cache_hits_total",
                "Decoded block cache hits.",
                engine.store.cache.hits.load(Ordering::Relaxed),
            ),
            MetricEntry::counter(
                "cache_misses",
                "cogzilla_block_cache_misses_total",
                "Decoded block cache misses.",
                engine.store.cache.misses.load(Ordering::Relaxed),
            ),
            MetricEntry::counter(
                "singleflight_coalesced",
                "cogzilla_block_cache_coalesced_total",
                "Single-flight coalesced block cache waiters.",
                engine.store.cache.coalesced_waiters.load(Ordering::Relaxed),
            ),
            MetricEntry::gauge(
                "cache_bytes",
                "cogzilla_block_cache_bytes",
                "Resident bytes in the decoded block cache.",
                engine.store.cache.current_bytes() as u64,
            ),
            MetricEntry::counter(
                "tile_cache_hits",
                "cogzilla_tile_cache_hits_total",
                "Encoded tile micro-cache hits.",
                engine.tile_cache.hits.load(Ordering::Relaxed),
            ),
            MetricEntry::counter(
                "tile_cache_misses",
                "cogzilla_tile_cache_misses_total",
                "Encoded tile micro-cache misses.",
                engine.tile_cache.misses.load(Ordering::Relaxed),
            ),
            MetricEntry::counter(
                "tile_cache_coalesced",
                "cogzilla_tile_cache_coalesced_total",
                "Single-flight coalesced tile renders.",
                engine.tile_cache.coalesced.load(Ordering::Relaxed),
            ),
            MetricEntry::gauge(
                "tile_cache_bytes",
                "cogzilla_tile_cache_bytes",
                "Resident bytes in the encoded tile micro-cache.",
                engine.tile_cache.current_bytes() as u64,
            ),
            MetricEntry::gauge(
                "upstream_limit",
                "cogzilla_upstream_limit",
                "Current adaptive upstream I/O concurrency limit.",
                engine.store.upstream_limiter.current_limit() as u64,
            ),
            MetricEntry::gauge(
                "upstream_in_flight",
                "cogzilla_upstream_in_flight",
                "Current in-flight upstream range requests.",
                engine.store.upstream_limiter.in_flight() as u64,
            ),
            MetricEntry::counter(
                "upstream_throttles",
                "cogzilla_upstream_throttles_total",
                "Total upstream 429/503 throttle events.",
                engine.store.upstream_limiter.throttle_events(),
            ),
            MetricEntry::counter(
                "remote_range_requests",
                "cogzilla_remote_range_requests_total",
                "Total remote HTTP/S3/GCS/Azure range requests.",
                engine.store.metrics.remote_range_requests.load(Ordering::Relaxed),
            ),
            MetricEntry::counter(
                "remote_bytes_fetched",
                "cogzilla_remote_bytes_fetched_total",
                "Total remote bytes fetched.",
                engine.store.metrics.remote_bytes_fetched.load(Ordering::Relaxed),
            ),
        ];

        let aimd_entries = [
            MetricEntry::gauge(
                "limit",
                "cogzilla_aimd_limit",
                "Current adaptive AIMD concurrency limit.",
                aimd.limit as u64,
            ),
            MetricEntry::gauge(
                "in_flight",
                "cogzilla_aimd_in_flight",
                "Current in-flight HTTP requests admitted by AIMD.",
                aimd.in_flight as u64,
            ),
            MetricEntry::gauge(
                "waiting",
                "cogzilla_aimd_waiting",
                "Admitted requests that are only waiting on an origin or on another request's fetch.",
                aimd.waiting as u64,
            ),
            MetricEntry::counter(
                "rejected_429",
                "cogzilla_aimd_rejected_429_total",
                "Total HTTP requests shed with 429 Too Many Requests by AIMD.",
                aimd.rejected_429,
            ),
            MetricEntry::gauge(
                "tile_limit",
                "cogzilla_aimd_tile_limit",
                "Current adaptive AIMD concurrency limit for Tile lane.",
                aimd_tile.limit as u64,
            ),
            MetricEntry::gauge(
                "tile_in_flight",
                "cogzilla_aimd_tile_in_flight",
                "Current in-flight Tile lane HTTP requests.",
                aimd_tile.in_flight as u64,
            ),
            MetricEntry::counter(
                "tile_rejected_429",
                "cogzilla_aimd_tile_rejected_429_total",
                "Total Tile lane HTTP requests shed with 429.",
                aimd_tile.rejected_429,
            ),
            MetricEntry::gauge(
                "metadata_limit",
                "cogzilla_aimd_metadata_limit",
                "Current adaptive AIMD concurrency limit for Metadata lane.",
                aimd_meta.limit as u64,
            ),
            MetricEntry::gauge(
                "metadata_in_flight",
                "cogzilla_aimd_metadata_in_flight",
                "Current in-flight Metadata lane HTTP requests.",
                aimd_meta.in_flight as u64,
            ),
            MetricEntry::counter(
                "metadata_rejected_429",
                "cogzilla_aimd_metadata_rejected_429_total",
                "Total Metadata lane HTTP requests shed with 429.",
                aimd_meta.rejected_429,
            ),
            MetricEntry::gauge(
                "heavy_limit",
                "cogzilla_aimd_heavy_limit",
                "Current adaptive AIMD concurrency limit for Heavy lane.",
                aimd_heavy.limit as u64,
            ),
            MetricEntry::gauge(
                "heavy_in_flight",
                "cogzilla_aimd_heavy_in_flight",
                "Current in-flight Heavy lane HTTP requests.",
                aimd_heavy.in_flight as u64,
            ),
            MetricEntry::counter(
                "heavy_rejected_429",
                "cogzilla_aimd_heavy_rejected_429_total",
                "Total Heavy lane HTTP requests shed with 429.",
                aimd_heavy.rejected_429,
            ),
        ];

        let wm = engine.tiler.working_mem.snapshot();
        let working_memory = [
            MetricEntry::gauge(
                "limit_bytes",
                "cogzilla_working_memory_limit_bytes",
                "Configured process-wide transient working-memory budget in bytes.",
                if wm.limit_bytes == u64::MAX { 0 } else { wm.limit_bytes },
            ),
            MetricEntry::gauge(
                "live_bytes",
                "cogzilla_working_memory_live_bytes",
                "Currently leased transient working-memory bytes.",
                wm.live_bytes,
            ),
            MetricEntry::gauge(
                "peak_bytes",
                "cogzilla_working_memory_peak_bytes",
                "High-water mark of leased transient working-memory bytes.",
                wm.peak_bytes,
            ),
            MetricEntry::counter(
                "rejected_busy",
                "cogzilla_working_memory_rejected_busy_total",
                "Total working-memory reservation attempts denied due to transient budget pressure.",
                wm.rejected_busy,
            ),
            MetricEntry::counter(
                "rejected_too_large",
                "cogzilla_working_memory_rejected_too_large_total",
                "Total working-memory reservation attempts denied because demand exceeded the budget limit.",
                wm.rejected_too_large,
            ),
        ];

        let disk_cache = engine.store.disk_cache.as_ref().map(|dc| {
            let s = dc.stats();
            DiskCacheSnapshot {
                entries: [
                    MetricEntry::counter("hits", "cogzilla_disk_cache_hits_total", "Local NVMe disk cache hits.", s.hits),
                    MetricEntry::counter("misses", "cogzilla_disk_cache_misses_total", "Local NVMe disk cache misses.", s.misses),
                    MetricEntry::gauge("bytes_used", "cogzilla_disk_cache_bytes", "Resident bytes in the local NVMe disk cache.", s.bytes_used),
                    MetricEntry::counter("evictions", "cogzilla_disk_cache_evictions_total", "Total disk cache LRU evictions.", s.evictions),
                    MetricEntry::counter("write_errors", "cogzilla_disk_cache_write_errors_total", "Total disk cache write errors.", s.write_errors),
                    MetricEntry::counter("read_errors", "cogzilla_disk_cache_read_errors_total", "Total disk cache read errors.", s.read_errors),
                ],
                max_bytes: s.max_bytes,
            }
        });

        let gpu = engine.accelerated().map(|gpu| {
            let s = gpu.slab_cache.stats();
            let ms = gpu.multi_slab_cache.stats();
            GpuSnapshot {
                top: [
                    MetricEntry::counter(
                        "dispatches",
                        "cogzilla_gpu_dispatches_total",
                        "Total GPU compute dispatches.",
                        engine.stats.gpu_dispatches.load(Ordering::Relaxed),
                    ),
                    MetricEntry::gauge(
                        "in_flight",
                        "cogzilla_gpu_in_flight",
                        "Current in-flight GPU operations.",
                        gpu.in_flight() as u64,
                    ),
                ],
                slab_entries: [
                    MetricEntry::counter("hits", "cogzilla_gpu_slab_cache_hits_total", "GPU single-band slab cache hits.", s.hits),
                    MetricEntry::counter("misses", "cogzilla_gpu_slab_cache_misses_total", "GPU single-band slab cache misses.", s.misses),
                    MetricEntry::gauge("bytes_used", "cogzilla_gpu_slab_cache_bytes", "Resident VRAM bytes in GPU single-band slab cache.", s.used_bytes as u64),
                ],
                slab_max_bytes: s.max_bytes as u64,
                multi_slab_entries: [
                    MetricEntry::counter("hits", "cogzilla_gpu_multi_slab_cache_hits_total", "GPU multi-band slab cache hits.", ms.hits),
                    MetricEntry::counter("misses", "cogzilla_gpu_multi_slab_cache_misses_total", "GPU multi-band slab cache misses.", ms.misses),
                    MetricEntry::gauge("bytes_used", "cogzilla_gpu_multi_slab_cache_bytes", "Resident VRAM bytes in GPU multi-band slab cache.", ms.used_bytes as u64),
                ],
                multi_slab_max_bytes: ms.max_bytes as u64,
                #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
                healthy: gpu.is_healthy(),
                #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
                slab_evictions: s.evictions,
                #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
                multi_slab_evictions: ms.evictions,
                #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
                coalescer: gpu.coalescer.telemetry_snapshot(),
                #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
                fallback: gpu.fallback_snapshot(),
            }
        });

        #[cfg(feature = "pgstac")]
        let pgstac = engine.pgstac().map(|pg| pg.stats());

        Self {
            core,
            aimd: aimd_entries,
            working_memory,
            disk_cache,
            gpu,
            #[cfg(feature = "pgstac")]
            pgstac,
        }
    }
}

fn entries_to_json_map(entries: &[MetricEntry]) -> serde_json::Map<String, serde_json::Value> {
    let mut map = serde_json::Map::with_capacity(entries.len());
    for e in entries {
        map.insert(e.json_key.to_string(), serde_json::Value::from(e.value));
    }
    map
}

fn write_prom_entries(out: &mut String, entries: &[MetricEntry]) {
    for e in entries {
        let _ = writeln!(out, "# HELP {} {}", e.prom_name, e.help);
        let _ = writeln!(out, "# TYPE {} {}", e.prom_name, e.kind.as_str());
        let _ = writeln!(out, "{} {}", e.prom_name, e.value);
    }
}

fn format_us_as_seconds(us: u64) -> String {
    let whole = us / 1_000_000;
    let frac = us % 1_000_000;
    if frac == 0 {
        return whole.to_string();
    }
    let frac_str = format!("{frac:06}");
    let trimmed = frac_str.trim_end_matches('0');
    format!("{whole}.{trimmed}")
}

fn write_prom_scalar_u64(
    out: &mut String,
    name: &str,
    kind: MetricKind,
    help: &str,
    value: u64,
) {
    let _ = writeln!(out, "# HELP {name} {help}");
    let _ = writeln!(out, "# TYPE {name} {}", kind.as_str());
    let _ = writeln!(out, "{name} {value}");
}

#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
fn write_prom_gauge_f64(out: &mut String, name: &str, help: &str, value: f64) {
    let _ = writeln!(out, "# HELP {name} {help}");
    let _ = writeln!(out, "# TYPE {name} gauge");
    let _ = writeln!(out, "{name} {value}");
}

fn write_prom_labeled_counter(
    out: &mut String,
    name: &str,
    help: &str,
    label_key: &str,
    samples: &[(&str, u64)],
) {
    let _ = writeln!(out, "# HELP {name} {help}");
    let _ = writeln!(out, "# TYPE {name} counter");
    for &(label_val, val) in samples {
        let _ = writeln!(out, "{name}{{{label_key}=\"{label_val}\"}} {val}");
    }
}

#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
fn write_prom_histogram_u64<const N: usize>(
    out: &mut String,
    name: &str,
    help: &str,
    bounds: &[u64; N],
    snap: &cogzilla_tiler::deps::raster::telemetry::HistogramSnapshot<N>,
) {
    let _ = writeln!(out, "# HELP {name} {help}");
    let _ = writeln!(out, "# TYPE {name} histogram");
    let cumulative = snap.cumulative_bins();
    let total = snap.total_count();
    for (bound, count) in bounds.iter().zip(cumulative.iter()) {
        let _ = writeln!(out, "{name}_bucket{{le=\"{bound}\"}} {count}");
    }
    let _ = writeln!(out, "{name}_bucket{{le=\"+Inf\"}} {total}");
    let _ = writeln!(out, "{name}_sum {}", snap.sum);
    let _ = writeln!(out, "{name}_count {total}");
}

fn write_prom_histogram_us_series<const N: usize>(
    out: &mut String,
    name: &str,
    extra_labels: &str,
    bounds_us: &[u64; N],
    snap: &cogzilla_tiler::deps::raster::telemetry::HistogramSnapshot<N>,
) {
    let cumulative = snap.cumulative_bins();
    let total = snap.total_count();
    let prefix = if extra_labels.is_empty() {
        String::new()
    } else {
        format!("{extra_labels},")
    };
    for (&bound_us, &count) in bounds_us.iter().zip(cumulative.iter()) {
        let le = format_us_as_seconds(bound_us);
        let _ = writeln!(out, "{name}_bucket{{{prefix}le=\"{le}\"}} {count}");
    }
    let _ = writeln!(out, "{name}_bucket{{{prefix}le=\"+Inf\"}} {total}");
    let sum_s = format_us_as_seconds(snap.sum);
    if extra_labels.is_empty() {
        let _ = writeln!(out, "{name}_sum {sum_s}");
        let _ = writeln!(out, "{name}_count {total}");
    } else {
        let _ = writeln!(out, "{name}_sum{{{extra_labels}}} {sum_s}");
        let _ = writeln!(out, "{name}_count{{{extra_labels}}} {total}");
    }
}

fn write_prom_histogram_us<const N: usize>(
    out: &mut String,
    name: &str,
    help: &str,
    bounds_us: &[u64; N],
    snap: &cogzilla_tiler::deps::raster::telemetry::HistogramSnapshot<N>,
) {
    let _ = writeln!(out, "# HELP {name} {help}");
    let _ = writeln!(out, "# TYPE {name} histogram");
    write_prom_histogram_us_series(out, name, "", bounds_us, snap);
}

fn append_http_budget_origin_zarr_metrics(
    engine: &TileEngine,
    zarr_stats: &cogzilla_tiler::zarr::ZarrCacheStats,
    out: &mut String,
) {
    use crate::aimd::{HTTP_DURATION_US_BOUNDS, WorkloadClass};
    use crate::engine::{HttpOutcome, OptionalDenialReason};
    use cogzilla_tiler::deps::io::{
        UPSTREAM_PERMIT_WAIT_US_BOUNDS, UpstreamPermitTimeoutPhase, UpstreamPermitWaitOutcome,
    };
    use cogzilla_tiler::deps::raster::WorkingMemorySite;

    let http = engine.http_telemetry.snapshot();
    let _ = writeln!(
        out,
        "# HELP cogzilla_http_handler_duration_seconds HTTP request handler duration (through response headers for streamed bodies) by workload class and outcome."
    );
    let _ = writeln!(out, "# TYPE cogzilla_http_handler_duration_seconds histogram");
    for class in WorkloadClass::ALL {
        for outcome in HttpOutcome::ALL {
            let labels = format!("class=\"{}\",outcome=\"{}\"", class.as_str(), outcome.as_str());
            write_prom_histogram_us_series(
                out,
                "cogzilla_http_handler_duration_seconds",
                &labels,
                &HTTP_DURATION_US_BOUNDS,
                &http.handler[class.index()][outcome.index()],
            );
        }
    }

    write_prom_histogram_us(
        out,
        "cogzilla_http_probe_duration_seconds",
        "Duration of /healthz and /readyz probe responses.",
        &HTTP_DURATION_US_BOUNDS,
        &http.probe,
    );

    let aimd_lat: [(cogzilla_tiler::deps::raster::telemetry::HistogramSnapshot<20>, u64); 3] =
        std::array::from_fn(|i| engine.aimd.latency_snapshot_class(WorkloadClass::ALL[i]));
    let _ = writeln!(
        out,
        "# HELP cogzilla_aimd_local_work_duration_seconds Upstream-adjusted local server work duration observed by AIMD feedback."
    );
    let _ = writeln!(out, "# TYPE cogzilla_aimd_local_work_duration_seconds histogram");
    for (i, class) in WorkloadClass::ALL.iter().enumerate() {
        let labels = format!("class=\"{}\"", class.as_str());
        write_prom_histogram_us_series(
            out,
            "cogzilla_aimd_local_work_duration_seconds",
            &labels,
            &HTTP_DURATION_US_BOUNDS,
            &aimd_lat[i].0,
        );
    }

    let _ = writeln!(
        out,
        "# HELP cogzilla_aimd_local_work_target_seconds Effective AIMD local-work latency target per workload class."
    );
    let _ = writeln!(out, "# TYPE cogzilla_aimd_local_work_target_seconds gauge");
    for (i, class) in WorkloadClass::ALL.iter().enumerate() {
        let target_s = format_us_as_seconds(aimd_lat[i].1);
        let _ = writeln!(
            out,
            "cogzilla_aimd_local_work_target_seconds{{class=\"{}\"}} {target_s}",
            class.as_str()
        );
    }

    let wm_denials = engine.tiler.working_mem.denial_snapshot();
    let _ = writeln!(
        out,
        "# HELP cogzilla_working_memory_reservation_denials_total Working-memory reservation denials by call site and reason."
    );
    let _ = writeln!(out, "# TYPE cogzilla_working_memory_reservation_denials_total counter");
    for site in WorkingMemorySite::ALL {
        let d = wm_denials.sites[site.index()];
        let _ = writeln!(
            out,
            "cogzilla_working_memory_reservation_denials_total{{site=\"{}\",reason=\"busy\"}} {}",
            site.as_str(),
            d.busy
        );
        let _ = writeln!(
            out,
            "cogzilla_working_memory_reservation_denials_total{{site=\"{}\",reason=\"too_large\"}} {}",
            site.as_str(),
            d.too_large
        );
    }

    let _ = writeln!(
        out,
        "# HELP cogzilla_working_memory_optional_denials_total Optional working-memory reservation denials (graceful fallbacks)."
    );
    let _ = writeln!(out, "# TYPE cogzilla_working_memory_optional_denials_total counter");
    for reason in OptionalDenialReason::ALL {
        let _ = writeln!(
            out,
            "cogzilla_working_memory_optional_denials_total{{site=\"response_compression\",reason=\"{}\"}} {}",
            reason.as_str(),
            http.compression_denials[reason.index()]
        );
    }

    let origin = engine.store.upstream_limiter.permit_wait_snapshot();
    let _ = writeln!(
        out,
        "# HELP cogzilla_upstream_permit_wait_seconds Time spent queued in the FIFO upstream origin concurrency limiter."
    );
    let _ = writeln!(out, "# TYPE cogzilla_upstream_permit_wait_seconds histogram");
    for outcome in UpstreamPermitWaitOutcome::ALL {
        let labels = format!("outcome=\"{}\"", outcome.as_str());
        write_prom_histogram_us_series(
            out,
            "cogzilla_upstream_permit_wait_seconds",
            &labels,
            &UPSTREAM_PERMIT_WAIT_US_BOUNDS,
            &origin.wait[outcome.index()],
        );
    }
    write_prom_scalar_u64(
        out,
        "cogzilla_upstream_permit_waiters",
        MetricKind::Gauge,
        "Current futures waiting in the FIFO upstream origin concurrency limiter.",
        origin.waiters as u64,
    );
    let timeout_samples: [(&str, u64); 3] = std::array::from_fn(|i| {
        let p = UpstreamPermitTimeoutPhase::ALL[i];
        (p.as_str(), origin.timeouts[p.index()])
    });
    write_prom_labeled_counter(
        out,
        "cogzilla_upstream_permit_timeouts_total",
        "Upstream origin concurrency permit timeouts by acquisition phase.",
        "phase",
        &timeout_samples,
    );

    write_prom_scalar_u64(
        out,
        "cogzilla_zarr_decoded_chunk_cache_bytes",
        MetricKind::Gauge,
        "Resident bytes in the Zarr decoded chunk cache.",
        zarr_stats.decoded_chunk_cache_bytes,
    );
    write_prom_scalar_u64(
        out,
        "cogzilla_zarr_shard_index_cache_bytes",
        MetricKind::Gauge,
        "Resident bytes in the Zarr shard index cache.",
        zarr_stats.shard_index_cache_bytes,
    );
    write_prom_scalar_u64(
        out,
        "cogzilla_zarr_decoded_chunk_cache_max_bytes",
        MetricKind::Gauge,
        "Configured byte budget for the Zarr decoded chunk cache.",
        engine.tiler.zarr_caches.decoded_chunks.max_bytes(),
    );
    write_prom_scalar_u64(
        out,
        "cogzilla_zarr_shard_index_cache_max_bytes",
        MetricKind::Gauge,
        "Configured byte budget for the Zarr shard index cache.",
        engine.tiler.zarr_caches.shard_indexes.max_bytes(),
    );
}

#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
fn append_gpu_extended_metrics(gpu: &GpuSnapshot, out: &mut String) {
    use cogzilla_tiler::deps::gpu::{
        COALESCER_BATCH_SIZE_BOUNDS, COALESCER_QUEUE_WAIT_US_BOUNDS, COALESCER_READBACK_US_BOUNDS,
        CoalescerRejectionReason, ReadbackFailureReason, StagingEvent,
    };
    use cogzilla_tiler::{GpuFallbackReason, GpuPolicyDeclineReason};

    let c = &gpu.coalescer;
    write_prom_histogram_u64(
        out,
        "cogzilla_gpu_coalescer_batch_size",
        "Number of prepared jobs submitted in a single GPU coalescer queue.submit call.",
        &COALESCER_BATCH_SIZE_BOUNDS,
        &c.batch_size,
    );
    write_prom_histogram_us(
        out,
        "cogzilla_gpu_coalescer_queue_wait_seconds",
        "Time spent by a coalesced GPU job waiting from enqueue to pre-encode dispatch.",
        &COALESCER_QUEUE_WAIT_US_BOUNDS,
        &c.queue_wait_us,
    );
    write_prom_histogram_us(
        out,
        "cogzilla_gpu_coalescer_readback_seconds",
        "Worker-observed successful GPU staging map_async readback duration per submitted frame (excludes failed/timed-out readbacks).",
        &COALESCER_READBACK_US_BOUNDS,
        &c.readback_us,
    );
    write_prom_scalar_u64(
        out,
        "cogzilla_gpu_coalescer_cancelled_before_submit_total",
        MetricKind::Counter,
        "Coalesced GPU jobs discarded by pre-encode cancellation checks.",
        c.cancelled_before_submit,
    );
    let rejections: [(&str, u64); 4] = std::array::from_fn(|i| {
        let r = CoalescerRejectionReason::ALL[i];
        (r.as_str(), c.rejections[r.index()])
    });
    write_prom_labeled_counter(
        out,
        "cogzilla_gpu_coalescer_rejections_total",
        "Coalesced GPU jobs rejected at admission by reason.",
        "reason",
        &rejections,
    );
    write_prom_scalar_u64(
        out,
        "cogzilla_gpu_coalescer_staging_splits_total",
        MetricKind::Counter,
        "Coalesced GPU jobs deferred to a subsequent batch due to batch staging byte cap.",
        c.staging_splits,
    );
    write_prom_scalar_u64(
        out,
        "cogzilla_gpu_coalescer_ring_full_waits_total",
        MetricKind::Counter,
        "Blocking ring drains triggered because no free or immediately ready ring frame was available.",
        c.ring_full_waits,
    );
    let staging_events: [(&str, u64); 5] = std::array::from_fn(|i| {
        let ev = StagingEvent::ALL[i];
        (ev.as_str(), c.staging_events[ev.index()])
    });
    write_prom_labeled_counter(
        out,
        "cogzilla_gpu_coalescer_staging_events_total",
        "GPU coalescer staging buffer lifecycle transitions.",
        "event",
        &staging_events,
    );
    let readback_failures: [(&str, u64); 4] = std::array::from_fn(|i| {
        let r = ReadbackFailureReason::ALL[i];
        (r.as_str(), c.readback_failures[r.index()])
    });
    write_prom_labeled_counter(
        out,
        "cogzilla_gpu_coalescer_readback_failures_total",
        "GPU coalescer staging readback failures by classified reason.",
        "reason",
        &readback_failures,
    );
    write_prom_scalar_u64(
        out,
        "cogzilla_gpu_coalescer_pending_jobs",
        MetricKind::Gauge,
        "Current reserved jobs in the GPU coalescer including in-flight work through reply.",
        c.pending_jobs as u64,
    );
    write_prom_scalar_u64(
        out,
        "cogzilla_gpu_coalescer_pending_limit_jobs",
        MetricKind::Gauge,
        "Configured pending-job admission cap for the GPU coalescer.",
        c.pending_limit_jobs as u64,
    );
    write_prom_scalar_u64(
        out,
        "cogzilla_gpu_coalescer_ring_depth",
        MetricKind::Gauge,
        "Effective GPU coalescer ring depth after clamping.",
        c.ring_depth as u64,
    );
    write_prom_scalar_u64(
        out,
        "cogzilla_gpu_coalescer_ring_in_flight",
        MetricKind::Gauge,
        "Currently submitted GPU coalescer ring frames awaiting worker retirement.",
        c.ring_in_flight as u64,
    );
    write_prom_scalar_u64(
        out,
        "cogzilla_gpu_coalescer_staging_bytes",
        MetricKind::Gauge,
        "Total allocated staging buffer capacity across GPU coalescer ring frames.",
        c.staging_bytes,
    );
    write_prom_scalar_u64(
        out,
        "cogzilla_gpu_coalescer_staging_peak_bytes",
        MetricKind::Gauge,
        "High-water mark of total allocated GPU coalescer staging buffer capacity.",
        c.staging_peak_bytes,
    );
    write_prom_scalar_u64(
        out,
        "cogzilla_gpu_coalescer_batch_staging_limit_bytes",
        MetricKind::Gauge,
        "Per-batch staging byte limit used for GPU coalescer admission and splitting.",
        c.batch_staging_limit_bytes,
    );
    write_prom_gauge_f64(
        out,
        "cogzilla_gpu_coalescer_window_seconds",
        "Effective GPU coalescer micro-batching window in seconds.",
        c.window_seconds,
    );
    write_prom_scalar_u64(
        out,
        "cogzilla_gpu_healthy",
        MetricKind::Gauge,
        "Whether the initialized GPU context is healthy (1) or marked unhealthy (0).",
        u64::from(gpu.healthy),
    );
    let policy_declines: [(&str, u64); 3] = std::array::from_fn(|i| {
        let r = GpuPolicyDeclineReason::ALL[i];
        (r.as_str(), gpu.fallback.policy_declines[r.index()])
    });
    write_prom_labeled_counter(
        out,
        "cogzilla_gpu_policy_declines_total",
        "GPU offload requests declined by the dispatch cost policy.",
        "reason",
        &policy_declines,
    );
    let fallbacks: [(&str, u64); 12] = std::array::from_fn(|i| {
        let r = GpuFallbackReason::ALL[i];
        (r.as_str(), gpu.fallback.fallbacks[r.index()])
    });
    write_prom_labeled_counter(
        out,
        "cogzilla_gpu_fallbacks_total",
        "GPU backend attempt exits that fell back to CPU by classified reason (one request may attempt multiple GPU paths).",
        "reason",
        &fallbacks,
    );
    write_prom_scalar_u64(
        out,
        "cogzilla_gpu_slab_cache_evictions_total",
        MetricKind::Counter,
        "Total LRU evictions from the GPU single-band slab cache.",
        gpu.slab_evictions,
    );
    write_prom_scalar_u64(
        out,
        "cogzilla_gpu_multi_slab_cache_evictions_total",
        MetricKind::Counter,
        "Total LRU evictions from the GPU multi-band slab cache.",
        gpu.multi_slab_evictions,
    );
    write_prom_scalar_u64(
        out,
        "cogzilla_gpu_slab_cache_max_bytes",
        MetricKind::Gauge,
        "Configured VRAM byte budget for the GPU single-band slab cache.",
        gpu.slab_max_bytes,
    );
    write_prom_scalar_u64(
        out,
        "cogzilla_gpu_multi_slab_cache_max_bytes",
        MetricKind::Gauge,
        "Configured VRAM byte budget for the GPU multi-band slab cache.",
        gpu.multi_slab_max_bytes,
    );
}

fn append_zarr_metrics(
    caches: &cogzilla_tiler::zarr::ZarrCaches,
    out: &mut String,
) -> cogzilla_tiler::zarr::ZarrCacheStats {
    let st = caches.stats();
    let entries = [
        MetricEntry::counter(
            "stores_opened",
            "cogzilla_zarr_stores_opened_total",
            "Total Zarr hierarchies opened.",
            st.stores_opened,
        ),
        MetricEntry::counter(
            "chunks_fetched",
            "cogzilla_zarr_chunks_fetched_total",
            "Total Zarr chunks decoded.",
            st.chunks_fetched,
        ),
        MetricEntry::counter(
            "chunk_holes",
            "cogzilla_zarr_chunk_holes_total",
            "Unwritten Zarr chunk holes short-circuited.",
            st.chunk_holes,
        ),
        MetricEntry::counter(
            "bytes_decoded",
            "cogzilla_zarr_bytes_decoded_total",
            "Resident bytes decoded from Zarr chunks.",
            st.bytes_decoded,
        ),
        MetricEntry::counter(
            "cap_refusals",
            "cogzilla_zarr_cap_refusals_total",
            "Zarr requests refused by fan-out or decode caps.",
            st.cap_refusals,
        ),
        MetricEntry::gauge(
            "hierarchy_cache_entries",
            "cogzilla_zarr_hierarchy_cache_entries",
            "Cached Zarr store hierarchies.",
            st.hierarchy_cache_entries as u64,
        ),
        MetricEntry::gauge(
            "remote_chunk_cache_bytes",
            "cogzilla_zarr_remote_chunk_cache_bytes",
            "Resident bytes in the Zarr remote chunk cache.",
            st.remote_chunk_cache_bytes,
        ),
    ];
    write_prom_entries(out, &entries);
    st
}

fn append_pmtiles_metrics(state: &cogzilla_tiler::pmtiles::PmTilesState, out: &mut String) {
    let st = state.stats();
    let entries = [
        MetricEntry::counter(
            "archives_opened",
            "cogzilla_pmtiles_archives_opened_total",
            "Total PMTiles archives opened.",
            st.archives_opened,
        ),
        MetricEntry::counter(
            "leaf_dir_fetches",
            "cogzilla_pmtiles_leaf_dir_fetches_total",
            "Total PMTiles leaf directory fetches.",
            st.leaf_dir_fetches,
        ),
        MetricEntry::counter(
            "tiles_fetched",
            "cogzilla_pmtiles_tiles_fetched_total",
            "Total PMTiles tiles fetched.",
            st.tiles_fetched,
        ),
        MetricEntry::counter(
            "passthrough_hits",
            "cogzilla_pmtiles_passthrough_hits_total",
            "Zero-decode PMTiles pass-through tiles.",
            st.passthrough_hits,
        ),
        MetricEntry::counter(
            "tile_holes",
            "cogzilla_pmtiles_tile_holes_total",
            "Missing sparse interior PMTiles tiles (204).",
            st.tile_holes,
        ),
        MetricEntry::counter(
            "bytes_decoded",
            "cogzilla_pmtiles_bytes_decoded_total",
            "Resident bytes decoded from PMTiles tiles.",
            st.bytes_decoded,
        ),
        MetricEntry::gauge(
            "archive_cache_entries",
            "cogzilla_pmtiles_archive_cache_entries",
            "Cached opened PMTiles archives.",
            st.archive_cache_entries as u64,
        ),
        MetricEntry::gauge(
            "leaf_dir_cache_bytes",
            "cogzilla_pmtiles_leaf_dir_cache_bytes",
            "Resident bytes in the PMTiles leaf directory cache.",
            st.leaf_dir_cache_bytes,
        ),
        MetricEntry::gauge(
            "decoded_tile_cache_bytes",
            "cogzilla_pmtiles_decoded_tile_cache_bytes",
            "Resident bytes in the PMTiles decoded tile cache.",
            st.decoded_tile_cache_bytes,
        ),
    ];
    write_prom_entries(out, &entries);
}

/// Serialize runtime counters and cache/pool telemetry as JSON for `GET /stats`.
pub(super) fn render_stats_json(engine: &TileEngine) -> String {
    let snap = MetricsSnapshot::capture(engine);
    let mut root = serde_json::Map::new();
    root.insert("version".into(), serde_json::Value::from(env!("CARGO_PKG_VERSION")));
    root.insert("git_sha".into(), serde_json::json!(super::build_git_sha()));
    for e in &snap.core {
        root.insert(e.json_key.to_string(), serde_json::Value::from(e.value));
    }
    root.insert("aimd".into(), serde_json::Value::Object(entries_to_json_map(&snap.aimd)));
    root.insert(
        "working_memory".into(),
        serde_json::Value::Object(entries_to_json_map(&snap.working_memory)),
    );

    let disk = snap.disk_cache.map(|dc| {
        let mut m = entries_to_json_map(&dc.entries);
        m.insert("max_bytes".into(), serde_json::Value::from(dc.max_bytes));
        serde_json::Value::Object(m)
    });
    root.insert("disk_cache".into(), disk.unwrap_or(serde_json::Value::Null));

    let gpu = snap.gpu.map(|g| {
        let mut m = entries_to_json_map(&g.top);
        let mut slab = entries_to_json_map(&g.slab_entries);
        slab.insert("max_bytes".into(), serde_json::Value::from(g.slab_max_bytes));
        let mut multi_slab = entries_to_json_map(&g.multi_slab_entries);
        multi_slab.insert("max_bytes".into(), serde_json::Value::from(g.multi_slab_max_bytes));
        m.insert("slab_cache".into(), serde_json::Value::Object(slab));
        m.insert("multi_slab_cache".into(), serde_json::Value::Object(multi_slab));
        serde_json::Value::Object(m)
    });
    root.insert("gpu".into(), gpu.unwrap_or(serde_json::Value::Null));

    #[cfg(feature = "pgstac")]
    let pgstac_val = snap.pgstac.map_or(serde_json::Value::Null, |s| {
        serde_json::json!({
            "pool_size": s.pool_size,
            "pool_available": s.pool_available,
            "pool_waiting": s.pool_waiting,
            "cache_items": s.cache_items,
            "cache_searches": s.cache_searches,
            "cache_collections": s.cache_collections,
            "cache_item_docs": s.cache_item_docs,
            "cache_plans": s.cache_plans,
        })
    });
    #[cfg(not(feature = "pgstac"))]
    let pgstac_val = serde_json::Value::Null;
    root.insert("pgstac".into(), pgstac_val);
    root.insert("zarr".into(), super::zarr::zarr_stats_json(&engine.tiler.zarr_caches));
    root.insert("pmtiles".into(), super::pmtiles::pmtiles_stats_json(&engine.tiler.pmtiles));

    serde_json::Value::Object(root).to_string()
}

/// Format Prometheus text exposition (`text/plain; version=0.0.4`) for `GET /metrics`.
pub(super) fn render_prometheus_metrics(engine: &TileEngine) -> String {
    let snap = MetricsSnapshot::capture(engine);
    let mut out = String::with_capacity(3072);
    write_prom_entries(&mut out, &snap.core);
    write_prom_entries(&mut out, &snap.aimd);
    write_prom_entries(&mut out, &snap.working_memory);

    if let Some(dc) = &snap.disk_cache {
        write_prom_entries(&mut out, &dc.entries);
    }
    if let Some(gpu) = &snap.gpu {
        write_prom_entries(&mut out, &gpu.top);
        write_prom_entries(&mut out, &gpu.slab_entries);
        write_prom_entries(&mut out, &gpu.multi_slab_entries);
    }
    #[cfg(feature = "pgstac")]
    if let Some(s) = &snap.pgstac {
        let pg_entries = [
            MetricEntry::gauge("pool_size", "cogzilla_pgstac_pool_size", "Current pgSTAC connection pool size.", s.pool_size as u64),
            MetricEntry::gauge("pool_available", "cogzilla_pgstac_pool_available", "Available idle pgSTAC connections.", s.pool_available as u64),
            MetricEntry::gauge("pool_waiting", "cogzilla_pgstac_pool_waiting", "Tasks waiting for a pgSTAC connection.", s.pool_waiting as u64),
            MetricEntry::gauge("cache_entries", "cogzilla_pgstac_cache_entries", "Total entries across pgSTAC TTL caches.", s.total_cache_entries() as u64),
        ];
        write_prom_entries(&mut out, &pg_entries);
    }
    let zarr_stats = append_zarr_metrics(&engine.tiler.zarr_caches, &mut out);
    append_pmtiles_metrics(&engine.tiler.pmtiles, &mut out);
    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    if let Some(gpu) = &snap.gpu {
        append_gpu_extended_metrics(gpu, &mut out);
    }
    append_http_budget_origin_zarr_metrics(engine, &zarr_stats, &mut out);
    out
}

#[cfg(test)]
mod tests {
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
                assert!(helps.insert(name.to_string()), "duplicate # HELP for {name}");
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
        assert!(parsed.sample_families.contains("cogzilla_zarr_hierarchy_cache_entries"));
        assert!(parsed.sample_families.contains("cogzilla_zarr_remote_chunk_cache_bytes"));
        assert!(parsed.sample_families.contains("cogzilla_pmtiles_archives_opened_total"));
        assert!(parsed.sample_families.contains("cogzilla_pmtiles_decoded_tile_cache_bytes"));

        // An engine without an initialized GPU must omit all GPU metric families.
        let mut cpu_engine = TileEngine::new(8 * 1024 * 1024);
        cpu_engine.gpu = cogzilla_tiler::GpuSlot::none();
        let cpu_parsed = parse_and_validate_prometheus(&render_prometheus_metrics(&cpu_engine));
        assert!(!cpu_parsed.sample_families.contains("cogzilla_gpu_healthy"));
        assert!(!cpu_parsed.sample_families.contains("cogzilla_gpu_coalescer_batch_size"));
        assert!(!cpu_parsed.sample_families.contains("cogzilla_gpu_fallbacks_total"));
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
        let _ = (&parsed.helps, &parsed.types, parsed.series_count, &parsed.raw_series);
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
            cogzilla_tiler::deps::io::CogStore::new(1024 * 1024).with_working_mem(Arc::new(
                cogzilla_tiler::deps::raster::WorkingMemoryBudget::new(1024),
            )),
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
        assert!(r_comp.headers().get(hyper::header::CONTENT_ENCODING).is_none());
        let tight_parsed = parse_and_validate_prometheus(&render_prometheus_metrics(&tight_engine));
        assert_eq!(
            tight_parsed.raw_series.get(
                "cogzilla_working_memory_optional_denials_total{site=\"response_compression\",reason=\"too_large\"}"
            ),
            Some(&1.0)
        );
        assert_eq!(
            tight_parsed.raw_series.get("cogzilla_working_memory_rejected_too_large_total"),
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
            parsed.raw_series.get(
                "cogzilla_http_handler_duration_seconds_count{class=\"tile\",outcome=\"4xx\"}"
            ),
            Some(&1.0)
        );
        assert_eq!(
            parsed.raw_series.get(
                "cogzilla_http_handler_duration_seconds_count{class=\"tile\",outcome=\"5xx\"}"
            ),
            Some(&0.0)
        );
        assert_eq!(
            parsed.raw_series.get("cogzilla_http_probe_duration_seconds_count"),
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
}
