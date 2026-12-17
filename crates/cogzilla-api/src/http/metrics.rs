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
    /// `value` is nanoseconds and is emitted as fractional seconds.
    ns_as_seconds: bool,
}

impl MetricEntry {
    const fn counter(
        json_key: &'static str,
        prom_name: &'static str,
        help: &'static str,
        value: u64,
    ) -> Self {
        Self {
            json_key,
            prom_name,
            kind: MetricKind::Counter,
            help,
            value,
            ns_as_seconds: false,
        }
    }

    const fn gauge(
        json_key: &'static str,
        prom_name: &'static str,
        help: &'static str,
        value: u64,
    ) -> Self {
        Self {
            json_key,
            prom_name,
            kind: MetricKind::Gauge,
            help,
            value,
            ns_as_seconds: false,
        }
    }

    const fn counter_seconds(
        json_key: &'static str,
        prom_name: &'static str,
        help: &'static str,
        ns: u64,
    ) -> Self {
        Self {
            json_key,
            prom_name,
            kind: MetricKind::Counter,
            help,
            value: ns,
            ns_as_seconds: true,
        }
    }

    const fn gauge_seconds(
        json_key: &'static str,
        prom_name: &'static str,
        help: &'static str,
        ns: u64,
    ) -> Self {
        Self {
            json_key,
            prom_name,
            kind: MetricKind::Gauge,
            help,
            value: ns,
            ns_as_seconds: true,
        }
    }

    fn json_value(&self) -> serde_json::Value {
        if self.ns_as_seconds {
            serde_json::Value::from(self.value as f64 / 1e9)
        } else {
            serde_json::Value::from(self.value)
        }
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
    coalescer: cogzilla_tiler::gpu::CoalescerTelemetrySnapshot,
    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    fallback: cogzilla_tiler::GpuFallbackSnapshot,
}

struct MetricsSnapshot {
    core: [MetricEntry; 17],
    aimd: [MetricEntry; 13],
    working_memory: [MetricEntry; 9],
    tile_cache_telemetry: crate::tile_cache::TileCacheTelemetrySnapshot,
    render_outputs: [[u64; 3]; 5],
    stream_completions: [u64; 3],
    store_invalidations: [u64; 3],
    engine_invalidation_apps: [u64; 2],
    invalidation_cursor_lag: u64,
    disk_cache: Option<DiskCacheSnapshot>,
    gpu: Option<GpuSnapshot>,
    #[cfg(feature = "pgstac")]
    pgstac: Option<cogzilla_pgstac::PgStacStats>,
}

impl MetricsSnapshot {
    fn capture(engine: &TileEngine) -> Self {
        let aimd = engine.aimd.snapshot();
        let aimd_tile = engine.aimd.snapshot_class(crate::aimd::WorkloadClass::Tile);
        let aimd_meta = engine
            .aimd
            .snapshot_class(crate::aimd::WorkloadClass::Metadata);
        let aimd_heavy = engine
            .aimd
            .snapshot_class(crate::aimd::WorkloadClass::Heavy);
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
                "Current in-flight upstream requests.",
                engine.store.upstream_limiter.in_flight() as u64,
            ),
            MetricEntry::counter(
                "upstream_throttles",
                "cogzilla_upstream_throttles_total",
                "Total upstream throttle events (429/503 and timeouts).",
                engine.store.upstream_limiter.throttle_events(),
            ),
            MetricEntry::counter(
                "remote_range_requests",
                "cogzilla_remote_range_requests_total",
                "Total remote HTTP/S3/GCS/Azure upstream request attempts.",
                engine
                    .store
                    .metrics
                    .remote_range_requests
                    .load(Ordering::Relaxed),
            ),
            MetricEntry::counter(
                "remote_bytes_fetched",
                "cogzilla_remote_bytes_fetched_total",
                "Total remote bytes fetched.",
                engine
                    .store
                    .metrics
                    .remote_bytes_fetched
                    .load(Ordering::Relaxed),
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
                if wm.limit_bytes == u64::MAX {
                    0
                } else {
                    wm.limit_bytes
                },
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
            MetricEntry::counter(
                "busy_bursts",
                "cogzilla_working_memory_busy_bursts_total",
                "Completed busy bursts: first Busy rejection until released headroom fits the rejected request.",
                wm.busy_bursts,
            ),
            MetricEntry::counter_seconds(
                "busy_burst_duration_seconds_total",
                "cogzilla_working_memory_busy_burst_duration_seconds_total",
                "Cumulative duration of completed working-memory busy bursts in seconds.",
                wm.busy_burst_total_ns,
            ),
            MetricEntry::gauge_seconds(
                "busy_burst_duration_seconds_max",
                "cogzilla_working_memory_busy_burst_duration_seconds_max",
                "Longest completed working-memory busy burst in seconds.",
                wm.busy_burst_max_ns,
            ),
            MetricEntry::gauge(
                "busy_active",
                "cogzilla_working_memory_busy_active",
                "1 while a busy burst is open (rejected, no release since), else 0.",
                u64::from(wm.busy_active),
            ),
        ];

        let disk_cache = engine.store.disk_cache.as_ref().map(|dc| {
            let s = dc.stats();
            DiskCacheSnapshot {
                entries: [
                    MetricEntry::counter(
                        "hits",
                        "cogzilla_disk_cache_hits_total",
                        "Local NVMe disk cache hits.",
                        s.hits,
                    ),
                    MetricEntry::counter(
                        "misses",
                        "cogzilla_disk_cache_misses_total",
                        "Local NVMe disk cache misses.",
                        s.misses,
                    ),
                    MetricEntry::gauge(
                        "bytes_used",
                        "cogzilla_disk_cache_bytes",
                        "Resident bytes in the local NVMe disk cache.",
                        s.bytes_used,
                    ),
                    MetricEntry::counter(
                        "evictions",
                        "cogzilla_disk_cache_evictions_total",
                        "Total disk cache LRU evictions.",
                        s.evictions,
                    ),
                    MetricEntry::counter(
                        "write_errors",
                        "cogzilla_disk_cache_write_errors_total",
                        "Total disk cache write errors.",
                        s.write_errors,
                    ),
                    MetricEntry::counter(
                        "read_errors",
                        "cogzilla_disk_cache_read_errors_total",
                        "Total disk cache read errors.",
                        s.read_errors,
                    ),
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
                    MetricEntry::counter(
                        "hits",
                        "cogzilla_gpu_slab_cache_hits_total",
                        "GPU single-band slab cache hits.",
                        s.hits,
                    ),
                    MetricEntry::counter(
                        "misses",
                        "cogzilla_gpu_slab_cache_misses_total",
                        "GPU single-band slab cache misses.",
                        s.misses,
                    ),
                    MetricEntry::gauge(
                        "bytes_used",
                        "cogzilla_gpu_slab_cache_bytes",
                        "Resident VRAM bytes in GPU single-band slab cache.",
                        s.used_bytes as u64,
                    ),
                ],
                slab_max_bytes: s.max_bytes as u64,
                multi_slab_entries: [
                    MetricEntry::counter(
                        "hits",
                        "cogzilla_gpu_multi_slab_cache_hits_total",
                        "GPU multi-band slab cache hits.",
                        ms.hits,
                    ),
                    MetricEntry::counter(
                        "misses",
                        "cogzilla_gpu_multi_slab_cache_misses_total",
                        "GPU multi-band slab cache misses.",
                        ms.misses,
                    ),
                    MetricEntry::gauge(
                        "bytes_used",
                        "cogzilla_gpu_multi_slab_cache_bytes",
                        "Resident VRAM bytes in GPU multi-band slab cache.",
                        ms.used_bytes as u64,
                    ),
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

        let http_snap = engine.http_telemetry.snapshot();
        Self {
            core,
            aimd: aimd_entries,
            working_memory,
            tile_cache_telemetry: engine.tile_cache.telemetry_snapshot(),
            render_outputs: engine.stats.render_outputs_snapshot(),
            stream_completions: http_snap.stream_completions,
            store_invalidations: [
                engine
                    .store
                    .metrics
                    .invalidations_scoped
                    .load(Ordering::Relaxed),
                engine
                    .store
                    .metrics
                    .invalidations_full_clear
                    .load(Ordering::Relaxed),
                engine
                    .store
                    .metrics
                    .invalidations_log_overflow
                    .load(Ordering::Relaxed),
            ],
            engine_invalidation_apps: [
                http_snap.invalidation_applications_scoped,
                http_snap.invalidation_applications_full,
            ],
            invalidation_cursor_lag: engine.invalidation_cursor_lag(),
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
        map.insert(e.json_key.to_string(), e.json_value());
    }
    map
}

fn write_prom_entries(out: &mut String, entries: &[MetricEntry]) {
    for e in entries {
        let _ = writeln!(out, "# HELP {} {}", e.prom_name, e.help);
        let _ = writeln!(out, "# TYPE {} {}", e.prom_name, e.kind.as_str());
        if e.ns_as_seconds {
            let _ = writeln!(out, "{} {}", e.prom_name, e.value as f64 / 1e9);
        } else {
            let _ = writeln!(out, "{} {}", e.prom_name, e.value);
        }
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

fn write_prom_header(out: &mut String, name: &str, help: &str, ty: &str) {
    let _ = writeln!(out, "# HELP {name} {help}");
    let _ = writeln!(out, "# TYPE {name} {ty}");
}

fn write_prom_scalar_u64(out: &mut String, name: &str, kind: MetricKind, help: &str, value: u64) {
    write_prom_header(out, name, help, kind.as_str());
    let _ = writeln!(out, "{name} {value}");
}

fn write_prom_scalars(out: &mut String, entries: &[(&str, MetricKind, &str, u64)]) {
    for &(name, kind, help, value) in entries {
        write_prom_scalar_u64(out, name, kind, help, value);
    }
}

#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
fn write_prom_gauge_f64(out: &mut String, name: &str, help: &str, value: f64) {
    write_prom_header(out, name, help, "gauge");
    let _ = writeln!(out, "{name} {value}");
}

fn write_prom_enum_counter<T: Copy>(
    out: &mut String,
    name: &str,
    help: &str,
    label_key: &str,
    all: &[T],
    mut sample: impl FnMut(T) -> (&'static str, u64),
) {
    write_prom_header(out, name, help, "counter");
    for &item in all {
        let (label_val, count) = sample(item);
        let _ = writeln!(out, "{name}{{{label_key}=\"{label_val}\"}} {count}");
    }
}

#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
fn write_prom_histogram_u64<const N: usize>(
    out: &mut String,
    name: &str,
    help: &str,
    bounds: &[u64; N],
    snap: &cogzilla_tiler::telemetry::HistogramSnapshot<N>,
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
    snap: &cogzilla_tiler::telemetry::HistogramSnapshot<N>,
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
    snap: &cogzilla_tiler::telemetry::HistogramSnapshot<N>,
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
    use cogzilla_tiler::WorkingMemorySite;
    use cogzilla_tiler::{
        UPSTREAM_PERMIT_WAIT_US_BOUNDS, UpstreamPermitTimeoutPhase, UpstreamPermitWaitOutcome,
    };

    let http = engine.http_telemetry.snapshot();
    write_prom_header(
        out,
        "cogzilla_http_handler_duration_seconds",
        "HTTP request handler duration (through response headers for streamed bodies) by workload class and outcome.",
        "histogram",
    );
    for class in WorkloadClass::ALL {
        for outcome in HttpOutcome::ALL {
            let labels = format!(
                "class=\"{}\",outcome=\"{}\"",
                class.as_str(),
                outcome.as_str()
            );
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

    let aimd_lat: [(cogzilla_tiler::telemetry::HistogramSnapshot<20>, u64); 3] =
        std::array::from_fn(|i| engine.aimd.latency_snapshot_class(WorkloadClass::ALL[i]));
    write_prom_header(
        out,
        "cogzilla_aimd_local_work_duration_seconds",
        "Upstream-adjusted local server work duration observed by AIMD feedback.",
        "histogram",
    );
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

    write_prom_header(
        out,
        "cogzilla_aimd_local_work_target_seconds",
        "Effective AIMD local-work latency target per workload class.",
        "gauge",
    );
    for (i, class) in WorkloadClass::ALL.iter().enumerate() {
        let _ = writeln!(
            out,
            "cogzilla_aimd_local_work_target_seconds{{class=\"{}\"}} {}",
            class.as_str(),
            format_us_as_seconds(aimd_lat[i].1),
        );
    }

    let wm_denials = engine.tiler.working_mem.denial_snapshot();
    write_prom_header(
        out,
        "cogzilla_working_memory_reservation_denials_total",
        "Working-memory reservation denials by call site and reason.",
        "counter",
    );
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

    write_prom_header(
        out,
        "cogzilla_working_memory_optional_denials_total",
        "Optional working-memory reservation denials (graceful fallbacks).",
        "counter",
    );
    for reason in OptionalDenialReason::ALL {
        let _ = writeln!(
            out,
            "cogzilla_working_memory_optional_denials_total{{site=\"response_compression\",reason=\"{}\"}} {}",
            reason.as_str(),
            http.compression_denials[reason.index()]
        );
    }

    let origin = engine.store.upstream_limiter.permit_wait_snapshot();
    write_prom_header(
        out,
        "cogzilla_upstream_permit_wait_seconds",
        "Time spent queued in the FIFO upstream origin concurrency limiter.",
        "histogram",
    );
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
    write_prom_enum_counter(
        out,
        "cogzilla_upstream_permit_timeouts_total",
        "Upstream origin concurrency permit timeouts by acquisition phase.",
        "phase",
        &UpstreamPermitTimeoutPhase::ALL,
        |p| (p.as_str(), origin.timeouts[p.index()]),
    );
    write_prom_scalars(
        out,
        &[
            (
                "cogzilla_zarr_decoded_chunk_cache_bytes",
                MetricKind::Gauge,
                "Resident bytes in the Zarr decoded chunk cache.",
                zarr_stats.decoded_chunk_cache_bytes,
            ),
            (
                "cogzilla_zarr_shard_index_cache_bytes",
                MetricKind::Gauge,
                "Resident bytes in the Zarr shard index cache.",
                zarr_stats.shard_index_cache_bytes,
            ),
            (
                "cogzilla_zarr_decoded_chunk_cache_max_bytes",
                MetricKind::Gauge,
                "Configured byte budget for the Zarr decoded chunk cache.",
                engine.tiler.zarr_caches.decoded_chunks.max_bytes(),
            ),
            (
                "cogzilla_zarr_shard_index_cache_max_bytes",
                MetricKind::Gauge,
                "Configured byte budget for the Zarr shard index cache.",
                engine.tiler.zarr_caches.shard_indexes.max_bytes(),
            ),
        ],
    );
}

#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
fn append_gpu_extended_metrics(gpu: &GpuSnapshot, out: &mut String) {
    use cogzilla_tiler::gpu::{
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
    write_prom_enum_counter(
        out,
        "cogzilla_gpu_coalescer_rejections_total",
        "Coalesced GPU jobs rejected at admission by reason.",
        "reason",
        &CoalescerRejectionReason::ALL,
        |r| (r.as_str(), c.rejections[r.index()]),
    );
    write_prom_scalars(
        out,
        &[
            (
                "cogzilla_gpu_coalescer_staging_splits_total",
                MetricKind::Counter,
                "Coalesced GPU jobs deferred to a subsequent batch due to batch staging byte cap.",
                c.staging_splits,
            ),
            (
                "cogzilla_gpu_coalescer_ring_full_waits_total",
                MetricKind::Counter,
                "Blocking ring drains triggered because no free or immediately ready ring frame was available.",
                c.ring_full_waits,
            ),
        ],
    );
    write_prom_enum_counter(
        out,
        "cogzilla_gpu_coalescer_staging_events_total",
        "GPU coalescer staging buffer lifecycle transitions.",
        "event",
        &StagingEvent::ALL,
        |ev| (ev.as_str(), c.staging_events[ev.index()]),
    );
    write_prom_enum_counter(
        out,
        "cogzilla_gpu_coalescer_readback_failures_total",
        "GPU coalescer staging readback failures by classified reason.",
        "reason",
        &ReadbackFailureReason::ALL,
        |r| (r.as_str(), c.readback_failures[r.index()]),
    );
    write_prom_scalars(
        out,
        &[
            (
                "cogzilla_gpu_coalescer_pending_jobs",
                MetricKind::Gauge,
                "Current reserved jobs in the GPU coalescer including in-flight work through reply.",
                c.pending_jobs as u64,
            ),
            (
                "cogzilla_gpu_coalescer_pending_limit_jobs",
                MetricKind::Gauge,
                "Configured pending-job admission cap for the GPU coalescer.",
                c.pending_limit_jobs as u64,
            ),
            (
                "cogzilla_gpu_coalescer_ring_depth",
                MetricKind::Gauge,
                "Effective GPU coalescer ring depth after clamping.",
                c.ring_depth as u64,
            ),
            (
                "cogzilla_gpu_coalescer_ring_in_flight",
                MetricKind::Gauge,
                "Currently submitted GPU coalescer ring frames awaiting worker retirement.",
                c.ring_in_flight as u64,
            ),
            (
                "cogzilla_gpu_coalescer_staging_bytes",
                MetricKind::Gauge,
                "Total allocated staging buffer capacity across GPU coalescer ring frames.",
                c.staging_bytes,
            ),
            (
                "cogzilla_gpu_coalescer_staging_peak_bytes",
                MetricKind::Gauge,
                "High-water mark of total allocated GPU coalescer staging buffer capacity.",
                c.staging_peak_bytes,
            ),
            (
                "cogzilla_gpu_coalescer_batch_staging_limit_bytes",
                MetricKind::Gauge,
                "Per-batch staging byte limit used for GPU coalescer admission and splitting.",
                c.batch_staging_limit_bytes,
            ),
        ],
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
    write_prom_enum_counter(
        out,
        "cogzilla_gpu_policy_declines_total",
        "GPU offload requests declined by the dispatch cost policy.",
        "reason",
        &GpuPolicyDeclineReason::ALL,
        |r| (r.as_str(), gpu.fallback.policy_declines[r.index()]),
    );
    write_prom_enum_counter(
        out,
        "cogzilla_gpu_fallbacks_total",
        "GPU backend attempt exits that fell back to CPU by classified reason (one request may attempt multiple GPU paths).",
        "reason",
        &GpuFallbackReason::ALL,
        |r| (r.as_str(), gpu.fallback.fallbacks[r.index()]),
    );
    write_prom_scalars(
        out,
        &[
            (
                "cogzilla_gpu_slab_cache_evictions_total",
                MetricKind::Counter,
                "Total LRU evictions from the GPU single-band slab cache.",
                gpu.slab_evictions,
            ),
            (
                "cogzilla_gpu_multi_slab_cache_evictions_total",
                MetricKind::Counter,
                "Total LRU evictions from the GPU multi-band slab cache.",
                gpu.multi_slab_evictions,
            ),
            (
                "cogzilla_gpu_slab_cache_max_bytes",
                MetricKind::Gauge,
                "Configured VRAM byte budget for the GPU single-band slab cache.",
                gpu.slab_max_bytes,
            ),
            (
                "cogzilla_gpu_multi_slab_cache_max_bytes",
                MetricKind::Gauge,
                "Configured VRAM byte budget for the GPU multi-band slab cache.",
                gpu.multi_slab_max_bytes,
            ),
        ],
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
    root.insert(
        "version".into(),
        serde_json::Value::from(env!("CARGO_PKG_VERSION")),
    );
    root.insert("git_sha".into(), serde_json::json!(super::build_git_sha()));
    for e in &snap.core {
        root.insert(e.json_key.to_string(), e.json_value());
    }
    root.insert(
        "aimd".into(),
        serde_json::Value::Object(entries_to_json_map(&snap.aimd)),
    );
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
        slab.insert(
            "max_bytes".into(),
            serde_json::Value::from(g.slab_max_bytes),
        );
        let mut multi_slab = entries_to_json_map(&g.multi_slab_entries);
        multi_slab.insert(
            "max_bytes".into(),
            serde_json::Value::from(g.multi_slab_max_bytes),
        );
        m.insert("slab_cache".into(), serde_json::Value::Object(slab));
        m.insert(
            "multi_slab_cache".into(),
            serde_json::Value::Object(multi_slab),
        );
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
    root.insert(
        "zarr".into(),
        super::zarr::zarr_stats_json(&engine.tiler.zarr_caches),
    );
    root.insert(
        "pmtiles".into(),
        super::pmtiles::pmtiles_stats_json(&engine.tiler.pmtiles),
    );
    {
        let mut claims = serde_json::Map::new();
        for claim in crate::tile_cache::CacheClaim::ALL {
            claims.insert(
                claim.as_str().into(),
                serde_json::Value::from(snap.tile_cache_telemetry.claims[claim.index()]),
            );
        }
        let mut pubs = serde_json::Map::new();
        for res in crate::tile_cache::PublicationResult::ALL {
            pubs.insert(
                res.as_str().into(),
                serde_json::Value::from(snap.tile_cache_telemetry.publications[res.index()]),
            );
        }
        let mut streams = serde_json::Map::new();
        for outcome in crate::engine::StreamCompletionOutcome::ALL {
            streams.insert(
                outcome.as_str().into(),
                serde_json::Value::from(snap.stream_completions[outcome.index()]),
            );
        }
        let mut renders = serde_json::Map::new();
        for path in cogzilla_tiler::PathChoice::ALL {
            let mut by_gpu = serde_json::Map::new();
            for gpu in cogzilla_tiler::GpuDecision::ALL {
                by_gpu.insert(
                    gpu.as_str().into(),
                    serde_json::Value::from(snap.render_outputs[path.index()][gpu.index()]),
                );
            }
            renders.insert(path.as_str().into(), serde_json::Value::Object(by_gpu));
        }
        root.insert(
            "owner_telemetry".into(),
            serde_json::json!({
                "tile_cache_claims": claims,
                "tile_publications": pubs,
                "render_outputs": renders,
                "stream_completions": streams,
                "invalidations": {
                    "store_scoped": snap.store_invalidations[0],
                    "store_full_clear": snap.store_invalidations[1],
                    "store_log_overflow": snap.store_invalidations[2],
                    "engine_applied_scoped": snap.engine_invalidation_apps[0],
                    "engine_applied_full": snap.engine_invalidation_apps[1],
                    "cursor_lag": snap.invalidation_cursor_lag,
                },
            }),
        );
    }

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
            MetricEntry::gauge(
                "pool_size",
                "cogzilla_pgstac_pool_size",
                "Current pgSTAC connection pool size.",
                s.pool_size as u64,
            ),
            MetricEntry::gauge(
                "pool_available",
                "cogzilla_pgstac_pool_available",
                "Available idle pgSTAC connections.",
                s.pool_available as u64,
            ),
            MetricEntry::gauge(
                "pool_waiting",
                "cogzilla_pgstac_pool_waiting",
                "Tasks waiting for a pgSTAC connection.",
                s.pool_waiting as u64,
            ),
            MetricEntry::gauge(
                "cache_entries",
                "cogzilla_pgstac_cache_entries",
                "Total entries across pgSTAC TTL caches.",
                s.total_cache_entries() as u64,
            ),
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
    append_owner_transition_metrics(&snap, &mut out);
    out
}

fn append_owner_transition_metrics(snap: &MetricsSnapshot, out: &mut String) {
    use std::fmt::Write;
    out.push_str("# HELP cogzilla_tile_cache_claims_total Tile cache singleflight/warm-cache claims by disposition.\n");
    out.push_str("# TYPE cogzilla_tile_cache_claims_total counter\n");
    for claim in crate::tile_cache::CacheClaim::ALL {
        let _ = writeln!(
            out,
            "cogzilla_tile_cache_claims_total{{claim=\"{}\"}} {}",
            claim.as_str(),
            snap.tile_cache_telemetry.claims[claim.index()]
        );
    }
    out.push_str(
        "# HELP cogzilla_tile_publications_total Terminal outcomes of tile cache PublishPermits.\n",
    );
    out.push_str("# TYPE cogzilla_tile_publications_total counter\n");
    for res in crate::tile_cache::PublicationResult::ALL {
        let _ = writeln!(
            out,
            "cogzilla_tile_publications_total{{result=\"{}\"}} {}",
            res.as_str(),
            snap.tile_cache_telemetry.publications[res.index()]
        );
    }
    out.push_str("# HELP cogzilla_render_outputs_total Completed render outputs by execution path and GPU decision.\n");
    out.push_str("# TYPE cogzilla_render_outputs_total counter\n");
    for path in cogzilla_tiler::PathChoice::ALL {
        for gpu in cogzilla_tiler::GpuDecision::ALL {
            let _ = writeln!(
                out,
                "cogzilla_render_outputs_total{{path=\"{}\",gpu=\"{}\"}} {}",
                path.as_str(),
                gpu.as_str(),
                snap.render_outputs[path.index()][gpu.index()]
            );
        }
    }
    out.push_str("# HELP cogzilla_stream_completions_total Streaming HTTP response body completions by terminal outcome.\n");
    out.push_str("# TYPE cogzilla_stream_completions_total counter\n");
    for outcome in crate::engine::StreamCompletionOutcome::ALL {
        let _ = writeln!(
            out,
            "cogzilla_stream_completions_total{{outcome=\"{}\"}} {}",
            outcome.as_str(),
            snap.stream_completions[outcome.index()]
        );
    }
    out.push_str(
        "# HELP cogzilla_store_invalidations_total Store-level invalidation events recorded by reason (overflow counts bounded log evictions).\n",
    );
    out.push_str("# TYPE cogzilla_store_invalidations_total counter\n");
    for (reason, val) in [
        ("scoped", snap.store_invalidations[0]),
        ("full_clear", snap.store_invalidations[1]),
        ("overflow", snap.store_invalidations[2]),
    ] {
        let _ = writeln!(
            out,
            "cogzilla_store_invalidations_total{{reason=\"{reason}\"}} {val}"
        );
    }
    out.push_str("# HELP cogzilla_engine_invalidation_applications_total Invalidation deltas applied by this engine.\n");
    out.push_str("# TYPE cogzilla_engine_invalidation_applications_total counter\n");
    let _ = writeln!(
        out,
        "cogzilla_engine_invalidation_applications_total{{scope=\"scoped\"}} {}",
        snap.engine_invalidation_apps[0]
    );
    let _ = writeln!(
        out,
        "cogzilla_engine_invalidation_applications_total{{scope=\"full\"}} {}",
        snap.engine_invalidation_apps[1]
    );
    out.push_str("# HELP cogzilla_engine_invalidation_cursor_lag Approximate lazy epoch lag between store invalidations and this engine's last request-path tile cache sync.\n");
    out.push_str("# TYPE cogzilla_engine_invalidation_cursor_lag gauge\n");
    let _ = writeln!(
        out,
        "cogzilla_engine_invalidation_cursor_lag {}",
        snap.invalidation_cursor_lag
    );
}

#[cfg(test)]
mod tests;
