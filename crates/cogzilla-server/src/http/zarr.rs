//! `/zarr/*` HTTP routes, unified failure-to-HTTP-status table (#388), and `cogzilla-io`-backed
//! Zarr store adapter.

use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant, UNIX_EPOCH};

use bytes::Bytes;
use cogzilla_kernel::{
    ColorFormula, ColormapName, CustomColormap, DemAlgorithm, DemStencil3x3, ExprProgram,
    OutputFormat, ResampleMode, SingleBandStyle, encode_npy_typed, encode_npy_typed_f64,
    encode_terrain_pixel, eval_dem_stencil, eval_tpi_windowed, render_single_band,
    sample_f64_general, sample_general,
};
use cogzilla_io::{ByteBudget, EvictTarget};
use cogzilla_proj::{CoordPlan, CrsModel, TileCoord, normalize_geographic_lon};
use cogzilla_raster::SampleType;
use cogzilla_zarr::hierarchy::BoxFuture;
use cogzilla_zarr::{
    CfTimeUnits, CoordValues, FsStore, IcechunkRef, IcechunkStore, MAX_THEIL_SEN_SLICES,
    MultiscalePyramid, TemporalCubeGpu, TemporalOp, TemporalParams, TemporalSlice, ZarrCaps,
    ZarrError, ZarrGeo, ZarrHierarchy, ZarrStore, ZarrWindowBlocks, harmonic_angular_freq,
    normalize_temporal_slices, parse_sel_params, parse_temporal_op,
    read_chunk_window_with_slices_and_caps, read_coord_1d_values,
    read_temporal_window_nd_with_caps_and_gpu, resolve_geo, resolve_sel_indices,
    resolve_sel_indices_values, resolve_sel_range_indices, resolve_trend_unit, select_variable,
};
use dashmap::DashMap;
use http_body_util::Full;
use hyper::header::{ACCESS_CONTROL_ALLOW_ORIGIN, CACHE_CONTROL, CONTENT_TYPE, ETAG, HeaderValue};
use hyper::{Method, Request, Response, StatusCode};
use serde_json::{Value, json};

use crate::engine::TileEngine;
use crate::geotiff::{
    GeoTiffWriteOptions, encode_geotiff_f32_with_options, encode_geotiff_rgba_with_options,
    write_geotiff_typed_f32_chw_with_options,
};
use crate::stats::encode_rgba_output;
use super::html::append_vary_accept;
use super::{parse_u8_like, parse_u32_like, parse_y_scale_ext, percent_decode};

mod metadata;
mod stats;
mod timeseries;
use self::metadata::{
    handle_bounds, handle_dataset_coordinate, handle_dataset_dict, handle_dataset_dimensions,
    handle_dataset_keys, handle_info, handle_map_html, handle_tilejson, handle_tileset,
    handle_tileset_list, handle_validate, handle_wmts, require_tms,
};
use self::stats::{handle_post_feature, handle_post_points, handle_post_profile};

/// Global observability counters for `/zarr/*` exposed on `/metrics` (#386).
struct ZarrMetrics {
    stores_opened: AtomicU64,
    chunks_fetched: AtomicU64,
    chunk_holes: AtomicU64,
    bytes_decoded: AtomicU64,
    cap_refusals: AtomicU64,
}

static ZARR_METRICS: ZarrMetrics = ZarrMetrics {
    stores_opened: AtomicU64::new(0),
    chunks_fetched: AtomicU64::new(0),
    chunk_holes: AtomicU64::new(0),
    bytes_decoded: AtomicU64::new(0),
    cap_refusals: AtomicU64::new(0),
};

/// Append Prometheus `/metrics` lines for Zarr reads, holes, decoded bytes, and cap refusals (#386).
pub(crate) fn append_zarr_metrics(out: &mut String) {
    let _ = writeln!(out, "# HELP cogzilla_zarr_stores_opened_total Total Zarr hierarchies opened.");
    let _ = writeln!(out, "# TYPE cogzilla_zarr_stores_opened_total counter");
    let _ = writeln!(
        out,
        "cogzilla_zarr_stores_opened_total {}",
        ZARR_METRICS.stores_opened.load(Ordering::Relaxed)
    );
    let _ = writeln!(out, "# HELP cogzilla_zarr_chunks_fetched_total Total Zarr chunks decoded.");
    let _ = writeln!(out, "# TYPE cogzilla_zarr_chunks_fetched_total counter");
    let _ = writeln!(
        out,
        "cogzilla_zarr_chunks_fetched_total {}",
        ZARR_METRICS.chunks_fetched.load(Ordering::Relaxed)
    );
    let _ = writeln!(out, "# HELP cogzilla_zarr_chunk_holes_total Unwritten Zarr chunk holes short-circuited.");
    let _ = writeln!(out, "# TYPE cogzilla_zarr_chunk_holes_total counter");
    let _ = writeln!(
        out,
        "cogzilla_zarr_chunk_holes_total {}",
        ZARR_METRICS.chunk_holes.load(Ordering::Relaxed)
    );
    let _ = writeln!(out, "# HELP cogzilla_zarr_bytes_decoded_total Resident bytes decoded from Zarr chunks.");
    let _ = writeln!(out, "# TYPE cogzilla_zarr_bytes_decoded_total counter");
    let _ = writeln!(
        out,
        "cogzilla_zarr_bytes_decoded_total {}",
        ZARR_METRICS.bytes_decoded.load(Ordering::Relaxed)
    );
    let _ = writeln!(out, "# HELP cogzilla_zarr_cap_refusals_total Zarr requests refused by fan-out or decode caps.");
    let _ = writeln!(out, "# TYPE cogzilla_zarr_cap_refusals_total counter");
    let _ = writeln!(
        out,
        "cogzilla_zarr_cap_refusals_total {}",
        ZARR_METRICS.cap_refusals.load(Ordering::Relaxed)
    );
    let _ = writeln!(out, "# HELP cogzilla_zarr_hierarchy_cache_entries Cached Zarr store hierarchies.");
    let _ = writeln!(out, "# TYPE cogzilla_zarr_hierarchy_cache_entries gauge");
    let _ = writeln!(
        out,
        "cogzilla_zarr_hierarchy_cache_entries {}",
        zarr_hierarchy_cache().len()
    );
    let _ = writeln!(out, "# HELP cogzilla_zarr_remote_chunk_cache_bytes Resident bytes in the Zarr remote chunk cache.");
    let _ = writeln!(out, "# TYPE cogzilla_zarr_remote_chunk_cache_bytes gauge");
    let _ = writeln!(
        out,
        "cogzilla_zarr_remote_chunk_cache_bytes {}",
        zarr_remote_chunk_cache().current_bytes()
    );
}

/// Snapshot of Zarr telemetry and cache occupancy for `GET /stats`.
pub(crate) fn zarr_stats_json() -> Value {
    json!({
        "stores_opened": ZARR_METRICS.stores_opened.load(Ordering::Relaxed),
        "chunks_fetched": ZARR_METRICS.chunks_fetched.load(Ordering::Relaxed),
        "chunk_holes": ZARR_METRICS.chunk_holes.load(Ordering::Relaxed),
        "bytes_decoded": ZARR_METRICS.bytes_decoded.load(Ordering::Relaxed),
        "cap_refusals": ZARR_METRICS.cap_refusals.load(Ordering::Relaxed),
        "hierarchy_cache_entries": zarr_hierarchy_cache().len(),
        "remote_chunk_cache_bytes": zarr_remote_chunk_cache().current_bytes(),
    })
}

struct CachedZarrStore {
    hierarchy: Arc<ZarrHierarchy>,
    /// Pre-opened layered virtual store (Kerchunk JSON/Parquet, Icechunk) cached alongside
    /// `hierarchy` so subsequent chunk/tile/point requests avoid re-parsing the manifest.
    virtual_store: Option<Arc<dyn ZarrStore>>,
    /// Store freshness validator (local `mtime_ns:size`, remote `ETag`/`Last-Modified`, or
    /// `icechunk:<snapshot_id>`).
    validator: String,
    fetched_at: Instant,
    last_used: AtomicU64,
}

#[derive(Clone)]
struct CachedZarrRef {
    snapshot_id: String,
    fetched_at: Instant,
    immutable: bool,
}

fn zarr_ref_cache() -> &'static DashMap<String, CachedZarrRef, ahash::RandomState> {
    static REFS: OnceLock<DashMap<String, CachedZarrRef, ahash::RandomState>> = OnceLock::new();
    REFS.get_or_init(|| DashMap::with_hasher(ahash::RandomState::new()))
}

struct ZarrHierarchyCache {
    map: DashMap<String, CachedZarrStore>,
    /// Per-URL singleflight locks preventing 16 concurrent cold tiles from issuing 16× duplicate
    /// HEAD + metadata GETs when opening a remote Zarr store.
    inflight: DashMap<String, Arc<tokio::sync::Mutex<()>>>,
    budget: cogzilla_io::ByteBudget,
}

impl ZarrHierarchyCache {
    fn new() -> Self {
        Self {
            map: DashMap::new(),
            inflight: DashMap::new(),
            budget: cogzilla_io::ByteBudget::new(1024),
        }
    }

    #[inline(always)]
    fn len(&self) -> usize {
        self.map.len()
    }

    #[inline(always)]
    fn clear(&self) {
        self.map.clear();
        self.inflight.clear();
    }

    fn acquire_lock(&self, url: &str) -> Arc<tokio::sync::Mutex<()>> {
        self.inflight
            .entry(url.to_string())
            .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(())))
            .clone()
    }

    fn release_lock(&self, url: &str, lock: &Arc<tokio::sync::Mutex<()>>) {
        self.inflight
            .remove_if(url, |_, v| Arc::ptr_eq(v, lock) && Arc::strong_count(v) <= 2);
    }

    #[inline(always)]
    fn touch(&self, entry: &CachedZarrStore) {
        entry.last_used.store(self.budget.touch(), Ordering::Relaxed);
    }

    fn insert_and_evict(&self, key: String, entry: CachedZarrStore, max_entries: usize) {
        self.map.insert(key, entry);
        let limit = max_entries.max(1) as u64;
        if self.map.len() as u64 > limit {
            self.budget.evict_to_limit(self, limit);
        }
    }
}

impl cogzilla_io::EvictTarget for ZarrHierarchyCache {
    type Key = String;

    fn current_usage(&self) -> Option<u64> {
        Some(self.map.len() as u64)
    }

    fn candidates(&self) -> Vec<(u64, Self::Key)> {
        self.map
            .iter()
            .map(|item| (item.value().last_used.load(Ordering::Relaxed), item.key().clone()))
            .collect()
    }

    fn remove_if_cold(&self, key: &Self::Key, expected_stamp: u64) -> Option<u64> {
        self.map
            .remove_if(key, |_, v| v.last_used.load(Ordering::Relaxed) == expected_stamp)
            .map(|_| 1)
    }

    fn remove_now(&self, key: &Self::Key) -> Option<u64> {
        self.map.remove(key).map(|_| 1)
    }
}

fn zarr_hierarchy_cache() -> &'static ZarrHierarchyCache {
    static CACHE: OnceLock<ZarrHierarchyCache> = OnceLock::new();
    CACHE.get_or_init(ZarrHierarchyCache::new)
}

const MAX_ZARR_REMOTE_CHUNK_CACHE_BYTES: u64 = 128 * 1024 * 1024;

struct ZarrChunkEntry {
    bytes: Bytes,
    last_used: AtomicU64,
}

/// Bounded LRU remote Zarr chunk & shard-range cache backed by [`ByteBudget`] with per-key
/// singleflight deduplication (eliminates both 100% cache-clear cliffs on overflow and N×
/// thundering herds on cold Zarr v2 chunks & Zarr v3 sharded ranges/sizes).
struct ZarrRemoteChunkCache {
    map: DashMap<Arc<str>, ZarrChunkEntry, ahash::RandomState>,
    inflight: DashMap<Arc<str>, Arc<tokio::sync::Mutex<()>>, ahash::RandomState>,
    size_cache: DashMap<Arc<str>, Option<u64>, ahash::RandomState>,
    budget: ByteBudget,
}

impl ZarrRemoteChunkCache {
    fn new(max_bytes: u64) -> Self {
        Self {
            map: DashMap::with_hasher(ahash::RandomState::new()),
            inflight: DashMap::with_hasher(ahash::RandomState::new()),
            size_cache: DashMap::with_hasher(ahash::RandomState::new()),
            budget: ByteBudget::new(max_bytes),
        }
    }

    fn get(&self, uri: &str) -> Option<Bytes> {
        let entry = self.map.get(uri)?;
        self.budget.touch_hit(&entry.last_used);
        Some(entry.bytes.clone())
    }

    fn acquire_lock(&self, key: &Arc<str>) -> Arc<tokio::sync::Mutex<()>> {
        self.inflight
            .entry(key.clone())
            .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(())))
            .clone()
    }

    fn release_lock(&self, key: &Arc<str>, lock: &Arc<tokio::sync::Mutex<()>>) {
        self.inflight
            .remove_if(key, |_, v| Arc::ptr_eq(v, lock) && Arc::strong_count(v) <= 2);
    }

    /// Singleflight cache lookup or fetch for a remote Zarr chunk or byte-range key.
    /// Cancel-safe: if the owning task is dropped mid-fetch, the per-key mutex releases
    /// automatically and the next waiter takes over.
    async fn get_or_fetch<F, Fut>(&self, key: &str, fetch: F) -> Result<Option<Vec<u8>>, ZarrError>
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = Result<Option<Bytes>, ZarrError>>,
    {
        if let Some(cached) = self.get(key) {
            return Ok(Some(cached.to_vec()));
        }
        let arc_key: Arc<str> = Arc::from(key);
        let lock = self.acquire_lock(&arc_key);
        let _guard = lock.lock().await;
        if let Some(cached) = self.get(key) {
            drop(_guard);
            self.release_lock(&arc_key, &lock);
            return Ok(Some(cached.to_vec()));
        }
        let res = fetch().await;
        let out = match res {
            Ok(Some(bytes)) => {
                let vec = bytes.to_vec();
                self.put(arc_key.clone(), bytes);
                Ok(Some(vec))
            }
            Ok(None) => Ok(None),
            Err(e) => Err(e),
        };
        drop(_guard);
        self.release_lock(&arc_key, &lock);
        out
    }

    /// Singleflight cached `HEAD` size lookup (used by Zarr v3 sharded stores to locate shard footers).
    async fn get_or_fetch_size<F, Fut>(&self, uri: &str, fetch: F) -> Result<Option<u64>, ZarrError>
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = Result<Option<u64>, ZarrError>>,
    {
        if let Some(sz) = self.size_cache.get(uri) {
            return Ok(*sz);
        }
        let arc_key: Arc<str> = Arc::from(format!("sz:{uri}"));
        let lock = self.acquire_lock(&arc_key);
        let _guard = lock.lock().await;
        if let Some(sz) = self.size_cache.get(uri) {
            drop(_guard);
            self.release_lock(&arc_key, &lock);
            return Ok(*sz);
        }
        let res = fetch().await;
        if let Ok(sz) = &res {
            self.record_size(uri, *sz);
        }
        drop(_guard);
        self.release_lock(&arc_key, &lock);
        res
    }

    fn record_size(&self, uri: &str, sz: Option<u64>) {
        if self.size_cache.len() >= 8192 {
            self.size_cache.clear();
        }
        self.size_cache.insert(Arc::from(uri), sz);
    }

    fn put(&self, uri: Arc<str>, bytes: Bytes) {
        let len = bytes.len() as u64;
        if len == 0 || len > 16 * 1024 * 1024 || len > self.budget.max_bytes() {
            return;
        }
        let mut now = self.budget.add(len);
        let stamp = self.budget.touch();
        if let Some(old) = self.map.insert(
            uri,
            ZarrChunkEntry {
                bytes,
                last_used: AtomicU64::new(stamp),
            },
        ) {
            now = self.budget.sub(old.bytes.len() as u64);
        }
        if now > self.budget.max_bytes() {
            self.budget.evict_to_budget(self);
        }
    }

    fn clear(&self) {
        let mut removed = 0u64;
        self.map.retain(|_, entry| {
            removed = removed.saturating_add(entry.bytes.len() as u64);
            false
        });
        if removed > 0 {
            self.budget.sub(removed);
        }
        self.size_cache.clear();
    }

    fn current_bytes(&self) -> u64 {
        self.budget.current_bytes_acquire()
    }
}

impl EvictTarget for ZarrRemoteChunkCache {
    type Key = Arc<str>;

    fn candidates(&self) -> Vec<(u64, Arc<str>)> {
        self.map
            .iter()
            .map(|e| (e.value().last_used.load(Ordering::Relaxed), e.key().clone()))
            .collect()
    }

    fn remove_if_cold(&self, key: &Arc<str>, expected_stamp: u64) -> Option<u64> {
        self.map
            .remove_if(key, |_, v| v.last_used.load(Ordering::Relaxed) == expected_stamp)
            .map(|(_, v)| v.bytes.len() as u64)
    }

    fn remove_now(&self, key: &Arc<str>) -> Option<u64> {
        self.map.remove(key).map(|(_, v)| v.bytes.len() as u64)
    }
}

fn zarr_remote_chunk_cache() -> &'static ZarrRemoteChunkCache {
    static CACHE: OnceLock<ZarrRemoteChunkCache> = OnceLock::new();
    CACHE.get_or_init(|| ZarrRemoteChunkCache::new(MAX_ZARR_REMOTE_CHUNK_CACHE_BYTES))
}

const MAX_ZARR_SHARD_INDEX_CACHE_BYTES: u64 = 16 * 1024 * 1024;

struct ZarrShardIndexEntry {
    bytes: Bytes,
    total_size: u64,
    last_used: AtomicU64,
}

/// Dedicated bounded LRU cache for Zarr v3 `sharding_indexed` footer bytes + shard sizes,
/// separated from [`ZarrRemoteChunkCache`] so large inner-chunk reads under memory pressure can
/// never evict tiny shard indexes (TensorStore / `zarrs` `ArrayShardedReadableExtCache` pattern).
struct ZarrShardIndexCache {
    map: DashMap<Arc<str>, ZarrShardIndexEntry, ahash::RandomState>,
    inflight: DashMap<Arc<str>, Arc<tokio::sync::Mutex<()>>, ahash::RandomState>,
    budget: ByteBudget,
}

impl ZarrShardIndexCache {
    fn new(max_bytes: u64) -> Self {
        Self {
            map: DashMap::with_hasher(ahash::RandomState::new()),
            inflight: DashMap::with_hasher(ahash::RandomState::new()),
            budget: ByteBudget::new(max_bytes),
        }
    }

    fn get(&self, key: &str) -> Option<(Bytes, u64)> {
        let entry = self.map.get(key)?;
        self.budget.touch_hit(&entry.last_used);
        Some((entry.bytes.clone(), entry.total_size))
    }

    fn acquire_lock(&self, key: &Arc<str>) -> Arc<tokio::sync::Mutex<()>> {
        self.inflight
            .entry(key.clone())
            .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(())))
            .clone()
    }

    fn release_lock(&self, key: &Arc<str>, lock: &Arc<tokio::sync::Mutex<()>>) {
        self.inflight
            .remove_if(key, |_, v| Arc::ptr_eq(v, lock) && Arc::strong_count(v) <= 2);
    }

    fn put(&self, key: Arc<str>, bytes: Bytes, total_size: u64) {
        let len = bytes.len() as u64;
        if len == 0 || len > self.budget.max_bytes() {
            return;
        }
        let mut now = self.budget.add(len);
        let stamp = self.budget.touch();
        if let Some(old) = self.map.insert(
            key,
            ZarrShardIndexEntry {
                bytes,
                total_size,
                last_used: AtomicU64::new(stamp),
            },
        ) {
            now = self.budget.sub(old.bytes.len() as u64);
        }
        if now > self.budget.max_bytes() {
            self.budget.evict_to_limit(self, self.budget.max_bytes());
        }
    }

    async fn get_or_fetch<F, Fut>(
        &self,
        key: &str,
        fetch: F,
    ) -> Result<Option<(Vec<u8>, u64)>, ZarrError>
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = Result<Option<(Bytes, u64)>, ZarrError>>,
    {
        if let Some((bytes, total_size)) = self.get(key) {
            return Ok(Some((bytes.to_vec(), total_size)));
        }
        let key_arc: Arc<str> = Arc::from(key);
        let lock = self.acquire_lock(&key_arc);
        let _guard = lock.lock().await;
        if let Some((bytes, total_size)) = self.get(key) {
            drop(_guard);
            self.release_lock(&key_arc, &lock);
            return Ok(Some((bytes.to_vec(), total_size)));
        }
        let res = fetch().await;
        let out = match res {
            Ok(Some((bytes, total_size))) => {
                let vec = bytes.to_vec();
                self.put(key_arc.clone(), bytes, total_size);
                Ok(Some((vec, total_size)))
            }
            Ok(None) => Ok(None),
            Err(e) => Err(e),
        };
        drop(_guard);
        self.release_lock(&key_arc, &lock);
        out
    }

    fn clear(&self) {
        let mut removed = 0u64;
        self.map.retain(|_, entry| {
            removed = removed.saturating_add(entry.bytes.len() as u64);
            false
        });
        if removed > 0 {
            self.budget.sub(removed);
        }
    }
}

impl cogzilla_io::EvictTarget for ZarrShardIndexCache {
    type Key = Arc<str>;

    fn current_usage(&self) -> Option<u64> {
        None
    }

    fn candidates(&self) -> Vec<(u64, Arc<str>)> {
        self.map
            .iter()
            .map(|e| (e.value().last_used.load(Ordering::Relaxed), e.key().clone()))
            .collect()
    }

    fn remove_if_cold(&self, key: &Arc<str>, expected_stamp: u64) -> Option<u64> {
        self.map
            .remove_if(key, |_, v| v.last_used.load(Ordering::Relaxed) == expected_stamp)
            .map(|(_, v)| v.bytes.len() as u64)
    }

    fn remove_now(&self, key: &Arc<str>) -> Option<u64> {
        self.map.remove(key).map(|(_, v)| v.bytes.len() as u64)
    }
}

fn zarr_shard_index_cache() -> &'static ZarrShardIndexCache {
    static CACHE: OnceLock<ZarrShardIndexCache> = OnceLock::new();
    CACHE.get_or_init(|| ZarrShardIndexCache::new(MAX_ZARR_SHARD_INDEX_CACHE_BYTES))
}

/// Flush all cached Zarr store hierarchies and remote chunks (called by `POST /admin/clear-cache`, #387).
pub(crate) fn clear_zarr_cache() {
    zarr_ref_cache().clear();
    zarr_hierarchy_cache().clear();
    zarr_remote_chunk_cache().clear();
    zarr_shard_index_cache().clear();
}

/// Collect current freshness validators (`mtime_ns:size` or ETag) for cached/live Zarr store URIs.
pub(crate) async fn zarr_validators_hash(
    io: &Arc<cogzilla_io::CogStore>,
    urls: &[String],
) -> Option<String> {
    if urls.is_empty() {
        return None;
    }
    let mut parts = Vec::with_capacity(urls.len());
    for u in urls {
        if let Ok((_, _, validator)) = open_store_and_hierarchy_url(io, u).await {
            parts.push(validator);
        }
    }
    (!parts.is_empty()).then(|| parts.join(","))
}

fn zarr_cache_control_header() -> &'static HeaderValue {
    crate::config::Config::global().zarr_cache_control_header()
}

fn local_file_validator(path: &std::path::Path) -> String {
    if let Ok(meta) = std::fs::metadata(path) {
        let mtime_ns = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        return format!("fs:file:{}:{mtime_ns}", meta.len());
    }
    "fs:none".into()
}

fn local_store_validator(root: &std::path::Path) -> String {
    // Hash mtime + len of whichever root metadata file exists (plus root dir mtime if present).
    for name in ["zarr.json", ".zmetadata", ".zgroup", ".zarray"] {
        let p = root.join(name);
        if let Ok(meta) = std::fs::metadata(&p) {
            let mtime_ns = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            return format!("fs:{name}:{}:{mtime_ns}", meta.len());
        }
    }
    "fs:none".into()
}

fn record_window_metrics(wb: &cogzilla_zarr::ZarrWindowBlocks) {
    let mut fetched = 0u64;
    let mut holes = 0u64;
    let mut bytes = 0u64;
    for blk in &wb.blocks {
        match blk {
            Some(b) => {
                fetched += 1;
                bytes += b.data.byte_len() as u64;
            }
            None => holes += 1,
        }
    }
    ZARR_METRICS.chunks_fetched.fetch_add(fetched, Ordering::Relaxed);
    ZARR_METRICS.chunk_holes.fetch_add(holes, Ordering::Relaxed);
    ZARR_METRICS.bytes_decoded.fetch_add(bytes, Ordering::Relaxed);
}

fn record_timeseries_slab_metrics(slab: &cogzilla_zarr::TimeseriesTzSlab) {
    let mut fetched = 0u64;
    let mut holes = 0u64;
    let mut bytes = 0u64;
    for blk in &slab.chunks {
        match blk {
            Some(b) => {
                fetched += 1;
                bytes += b.len() as u64;
            }
            None => holes += 1,
        }
    }
    ZARR_METRICS.chunks_fetched.fetch_add(fetched, Ordering::Relaxed);
    ZARR_METRICS.chunk_holes.fetch_add(holes, Ordering::Relaxed);
    ZARR_METRICS.bytes_decoded.fetch_add(bytes, Ordering::Relaxed);
}

/// Unified failure -> HTTP status table for every `/zarr/*` route (#388), delegating to the
/// server-wide [`super::HttpErrorClass`] rule.
///
/// - Every error message names the offending thing (keys looked for, available variables,
///   available range, rank, dimension + index, CRS, codec + supported list, chunk key, or cap).
/// - No `/zarr/*` route constructs an error status inline; all errors pass through this mapping.
pub(crate) fn classify_zarr_error(err: &ZarrError) -> super::HttpErrorClass {
    match err {
        ZarrError::NotAZarrStore { .. }
        | ZarrError::GroupNotFound { .. }
        | ZarrError::VariableNotFound { .. }
        | ZarrError::AmbiguousVariable { .. }
        | ZarrError::InvalidSel { .. }
        | ZarrError::SelOutOfRange { .. }
        | ZarrError::UnsupportedCalendar { .. }
        | ZarrError::UnsupportedRank(_)
        | ZarrError::UnsupportedSampleType(_)
        | ZarrError::UnsupportedVersion(_)
        | ZarrError::IrregularGrid { .. }
        | ZarrError::UnsupportedCrs { .. }
        | ZarrError::InvalidSelection { .. }
        | ZarrError::CapExceeded { .. }
        | ZarrError::ChunkTooLarge { .. }
        | ZarrError::MissingField { .. }
        | ZarrError::BadField { .. }
        | ZarrError::Json(_) => super::HttpErrorClass::ClientFault,

        ZarrError::NotFound { .. } => super::HttpErrorClass::NotFound,
        ZarrError::UpstreamRefused { .. } => super::HttpErrorClass::Forbidden,
        ZarrError::UpstreamTimeout { .. } => super::HttpErrorClass::UpstreamTimeout,

        ZarrError::UnsupportedCodec { .. } | ZarrError::UnsupportedOperation { .. } => {
            super::HttpErrorClass::NotImplemented
        }

        ZarrError::MissingChunk { .. }
        | ZarrError::Codec { .. }
        | ZarrError::UpstreamError { .. }
        | ZarrError::Io { .. } => super::HttpErrorClass::UpstreamFault,
    }
}

pub fn zarr_error_status(err: &ZarrError) -> StatusCode {
    classify_zarr_error(err).status()
}

/// Convert any [`ZarrError`] into a JSON HTTP error response using [`zarr_error_status`].
pub fn zarr_error_to_response(err: &ZarrError) -> Response<Full<Bytes>> {
    if matches!(err, ZarrError::CapExceeded { .. } | ZarrError::ChunkTooLarge { .. }) {
        ZARR_METRICS.cap_refusals.fetch_add(1, Ordering::Relaxed);
    }
    let status = zarr_error_status(err);
    let body = serde_json::to_vec(&json!({ "detail": err.to_string() })).unwrap_or_default();
    let mut resp = super::plain_full_resp(status, Bytes::from(body), "application/json");
    append_vary_accept(resp.headers_mut());
    resp
}

fn json_ok(val: &Value, content_type: &'static str) -> Response<Full<Bytes>> {
    let body = serde_json::to_vec(val).unwrap_or_default();
    let mut resp = super::plain_full_resp(StatusCode::OK, Bytes::from(body), content_type);
    append_vary_accept(resp.headers_mut());
    resp
}

/// Store adapter bridging local filesystem paths (`file://` or bare path) and any remote URI
/// supported by `cogzilla-io` (`http://`, `https://`, `s3://`, `gs://`, `az://`, `abfs://`,
/// `abfss://`, `/vsi*`) into [`ZarrStore`] using the shared [`cogzilla_io::CogStore`] client pool,
/// cloud credential chain, allowlist, AIMD concurrency limiter, and `IoMetrics`.
pub enum ServerZarrStore {
    Local {
        fs: FsStore,
        io: Arc<cogzilla_io::CogStore>,
        single_file: Option<PathBuf>,
    },
    Remote {
        base_uri: String,
        io: Arc<cogzilla_io::CogStore>,
    },
    Virtual(Arc<dyn ZarrStore>),
}

impl Clone for ServerZarrStore {
    fn clone(&self) -> Self {
        match self {
            Self::Local {
                fs,
                io,
                single_file,
            } => Self::Local {
                fs: FsStore::new(fs.root()),
                io: Arc::clone(io),
                single_file: single_file.clone(),
            },
            Self::Remote { base_uri, io } => Self::Remote {
                base_uri: base_uri.clone(),
                io: Arc::clone(io),
            },
            Self::Virtual(vs) => Self::Virtual(Arc::clone(vs)),
        }
    }
}

fn is_remote_zarr_uri(uri: &str) -> bool {
    uri.starts_with("http://")
        || uri.starts_with("https://")
        || uri.starts_with("s3://")
        || uri.starts_with("gs://")
        || uri.starts_with("az://")
        || uri.starts_with("abfs://")
        || uri.starts_with("abfss://")
        || uri.starts_with("/vsicurl/")
        || uri.starts_with("/vsis3/")
        || uri.starts_with("/vsigs/")
        || uri.starts_with("/vsiaz/")
}

fn map_io_err<T>(key: String, err: cogzilla_io::IoError) -> Result<Option<T>, ZarrError> {
    match err.root() {
        cogzilla_io::IoError::HttpStatus { status: 404, .. } => Ok(None),
        cogzilla_io::IoError::HttpStatus {
            status: status @ (401 | 403),
            ..
        } => Err(ZarrError::UpstreamRefused {
            key,
            status: *status,
        }),
        cogzilla_io::IoError::Forbidden(_) => Err(ZarrError::UpstreamRefused { key, status: 403 }),
        cogzilla_io::IoError::Unsupported(detail) => Err(ZarrError::UnsupportedOperation {
            detail: detail.clone(),
        }),
        cogzilla_io::IoError::ResponseTooLarge { limit, actual } => Err(ZarrError::CapExceeded {
            kind: "remote_response_bytes",
            computed: actual
                .and_then(|n| usize::try_from(n).ok())
                .unwrap_or_else(|| limit.saturating_add(1)),
            cap: *limit,
        }),
        cogzilla_io::IoError::Http(e) if e.is_timeout() => Err(ZarrError::UpstreamTimeout {
            key,
            detail: e.to_string(),
        }),
        cogzilla_io::IoError::Fs(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        other => Err(ZarrError::UpstreamError {
            key,
            detail: other.to_string(),
        }),
    }
}

async fn remote_get_ranges(
    io: &cogzilla_io::CogStore,
    uri: &str,
    ranges: &[(u64, u64)],
) -> Result<Vec<Option<Vec<u8>>>, ZarrError> {
    if ranges.is_empty() {
        return Ok(Vec::new());
    }
    let mut out: Vec<Option<Vec<u8>>> = vec![None; ranges.len()];
    let mut misses: Vec<(usize, u64, u64)> = Vec::new();
    for (idx, &(start, len)) in ranges.iter().enumerate() {
        if len == 0 {
            out[idx] = Some(Vec::new());
            continue;
        }
        let end = start.checked_add(len).ok_or_else(|| ZarrError::Codec {
            codec: "byte_range".into(),
            chunk_key: uri.to_string(),
            detail: format!("byte range {start}+{len} overflows u64"),
        })?;
        let cache_key = format!("{uri}#r:{start}-{end}");
        if let Some(hit) = zarr_remote_chunk_cache().get(&cache_key) {
            out[idx] = Some(hit.to_vec());
        } else {
            misses.push((idx, start, len));
        }
    }
    if !misses.is_empty() {
        let reqs: Vec<(u64, u64)> = misses.iter().map(|&(_, s, l)| (s, l)).collect();
        match io.fetch_uri_ranges(uri, &reqs).await {
            Ok(fetched) => {
                for ((idx, start, len), data) in misses.into_iter().zip(fetched) {
                    let end = start + len;
                    let cache_key = format!("{uri}#r:{start}-{end}");
                    zarr_remote_chunk_cache().put(Arc::from(cache_key), data.clone());
                    out[idx] = Some(data.to_vec());
                }
            }
            Err(err) => match map_io_err::<Vec<u8>>(uri.to_string(), err) {
                Ok(None) => return Ok(vec![None; ranges.len()]),
                Err(e) => return Err(e),
                Ok(Some(_)) => unreachable!(),
            },
        }
    }
    Ok(out)
}

async fn remote_get_object(
    io: &cogzilla_io::CogStore,
    uri: &str,
    max_bytes: usize,
) -> Result<Option<Vec<u8>>, ZarrError> {
    zarr_remote_chunk_cache()
        .get_or_fetch(uri, || async {
            match io.fetch_uri_bytes(uri, max_bytes).await {
                Ok(bytes) => Ok(Some(bytes)),
                Err(err) => map_io_err(uri.to_string(), err),
            }
        })
        .await
}

impl ServerZarrStore {
    pub fn from_url(raw_url: &str, io: Arc<cogzilla_io::CogStore>) -> Result<Self, ZarrError> {
        let trimmed = raw_url.trim();
        if trimmed.is_empty() {
            return Err(ZarrError::InvalidSelection {
                detail: "missing required query parameter 'url'".into(),
            });
        }
        // Honour COGZILLA_ALLOWED_URL_PREFIXES allowlist consistently with /cog/*.
        if cogzilla_io::check_uri_allowed(trimmed).is_err() {
            return Err(ZarrError::UpstreamRefused {
                key: trimmed.to_string(),
                status: 403,
            });
        }
        if is_remote_zarr_uri(trimmed) {
            return Ok(Self::Remote {
                base_uri: trimmed.trim_end_matches('/').to_string(),
                io,
            });
        }
        if let Some(scheme_pos) = trimmed.find("://") {
            let scheme = &trimmed[..scheme_pos];
            if scheme != "file" {
                return Err(ZarrError::InvalidSelection {
                    detail: format!("unsupported Zarr URL scheme '{scheme}://'"),
                });
            }
        }
        let local_path = match cogzilla_io::strip_file_uri_prefix(trimmed) {
            Ok(Some(p)) => p,
            Ok(None) => trimmed,
            Err(()) => {
                return Err(ZarrError::InvalidSelection {
                    detail: format!("invalid file:// URI {trimmed:?}"),
                });
            }
        };
        let p = PathBuf::from(local_path);
        if !p.exists() {
            return Err(ZarrError::NotFound {
                key: trimmed.to_string(),
            });
        }
        if p.is_file() {
            let root = p
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
                .unwrap_or_else(|| std::path::Path::new("."));
            return Ok(Self::Local {
                fs: FsStore::new(root),
                io,
                single_file: Some(p),
            });
        }
        Ok(Self::Local {
            fs: FsStore::new(p),
            io,
            single_file: None,
        })
    }
}

impl ZarrStore for ServerZarrStore {
    fn get<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        match self {
            Self::Local { fs, .. } => fs.get(key),
            Self::Remote { base_uri, io } => {
                let uri = format!("{base_uri}/{}", key.trim_start_matches('/'));
                let io = Arc::clone(io);
                let key_owned = key.to_string();
                Box::pin(async move {
                    zarr_remote_chunk_cache()
                        .get_or_fetch(&uri, || async {
                            match io
                                .fetch_uri_bytes(&uri, cogzilla_zarr::MAX_DECODED_CHUNK_BYTES)
                                .await
                            {
                                Ok(bytes) => Ok(Some(bytes)),
                                Err(err) => map_io_err(key_owned, err),
                            }
                        })
                        .await
                })
            }
            Self::Virtual(vs) => vs.get(key),
        }
    }

    fn get_range<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        match self {
            Self::Local { fs, .. } => fs.get_range(key, start, end),
            Self::Remote { base_uri, io } => {
                let uri = format!("{base_uri}/{}", key.trim_start_matches('/'));
                let io = Arc::clone(io);
                let key_owned = key.to_string();
                Box::pin(async move {
                    if start >= end {
                        return Ok(Some(Vec::new()));
                    }
                    let cache_key = format!("{uri}#r:{start}-{end}");
                    zarr_remote_chunk_cache()
                        .get_or_fetch(&cache_key, || async {
                            match io.fetch_uri_range(&uri, start, end).await {
                                Ok(bytes) => Ok(Some(bytes)),
                                Err(err) => map_io_err(key_owned, err),
                            }
                        })
                        .await
                })
            }
            Self::Virtual(vs) => vs.get_range(key, start, end),
        }
    }

    fn size<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<u64>, ZarrError>> {
        match self {
            Self::Local { fs, .. } => fs.size(key),
            Self::Remote { base_uri, io } => {
                let uri = format!("{base_uri}/{}", key.trim_start_matches('/'));
                let io = Arc::clone(io);
                let key_owned = key.to_string();
                Box::pin(async move {
                    zarr_remote_chunk_cache()
                        .get_or_fetch_size(&uri, || async {
                            match io.fetch_uri_size(&uri).await {
                                Ok(size) => Ok(size),
                                Err(err) => map_io_err(key_owned, err),
                            }
                        })
                        .await
                })
            }
            Self::Virtual(vs) => vs.size(key),
        }
    }

    fn get_suffix_with_size<'a>(
        &'a self,
        key: &'a str,
        suffix_bytes: u64,
    ) -> BoxFuture<'a, Result<Option<(Vec<u8>, u64)>, ZarrError>> {
        match self {
            Self::Local { fs, .. } => fs.get_suffix_with_size(key, suffix_bytes),
            Self::Remote { base_uri, io } => {
                let uri = format!("{base_uri}/{}", key.trim_start_matches('/'));
                let io = Arc::clone(io);
                let key_owned = key.to_string();
                Box::pin(async move {
                    let cache_key = format!("{uri}#suffix:{suffix_bytes}");
                    zarr_shard_index_cache()
                        .get_or_fetch(&cache_key, || async {
                            // Fast path: 1-RTT HTTP/S3 `Range: bytes=-{suffix_bytes}` returning
                            // both the footer bytes and `total_size` from `Content-Range`.
                            match io.fetch_uri_suffix_with_size(&uri, suffix_bytes).await {
                                Ok(Some((bytes, total_size))) => {
                                    zarr_remote_chunk_cache().record_size(&uri, Some(total_size));
                                    return Ok(Some((bytes, total_size)));
                                }
                                Ok(None) => {}
                                Err(err) => return map_io_err(key_owned.clone(), err),
                            }
                            // Fallback for backends/origins without suffix-range support (e.g.
                            // GCS/Azure or origins omitting `Content-Range` total length):
                            // `HEAD` size + explicit byte-range GET.
                            let Some(total_size) = zarr_remote_chunk_cache()
                                .get_or_fetch_size(&uri, || async {
                                    match io.fetch_uri_size(&uri).await {
                                        Ok(sz) => Ok(sz),
                                        Err(err) => map_io_err(key_owned.clone(), err),
                                    }
                                })
                                .await?
                            else {
                                return Ok(None);
                            };
                            let start = total_size.saturating_sub(suffix_bytes);
                            match io.fetch_uri_range(&uri, start, total_size).await {
                                Ok(bytes) => Ok(Some((bytes, total_size))),
                                Err(err) => map_io_err(key_owned, err),
                            }
                        })
                        .await
                })
            }
            Self::Virtual(vs) => vs.get_suffix_with_size(key, suffix_bytes),
        }
    }

    fn get_ranges_for_key<'a>(
        &'a self,
        key: &'a str,
        ranges: &'a [(u64, u64)],
    ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
        match self {
            Self::Local { fs, .. } => fs.get_ranges_for_key(key, ranges),
            Self::Remote { base_uri, io } => {
                let uri = format!("{base_uri}/{}", key.trim_start_matches('/'));
                let io = Arc::clone(io);
                Box::pin(async move { remote_get_ranges(&io, &uri, ranges).await })
            }
            Self::Virtual(vs) => vs.get_ranges_for_key(key, ranges),
        }
    }

    fn list_dir<'a>(
        &'a self,
        prefix: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<String>>, ZarrError>> {
        match self {
            Self::Local { fs, .. } => fs.list_dir(prefix),
            Self::Remote { .. } => Box::pin(async { Ok(None) }),
            Self::Virtual(vs) => vs.list_dir(prefix),
        }
    }

    fn list_prefix_objects<'a>(
        &'a self,
        prefix: &'a str,
        max_keys: usize,
    ) -> BoxFuture<'a, Result<Option<Vec<String>>, ZarrError>> {
        match self {
            Self::Virtual(s) => s.list_prefix_objects(prefix, max_keys),
            Self::Local { fs, .. } => fs.list_prefix_objects(prefix, max_keys),
            Self::Remote { base_uri, io } => {
                let p = prefix.trim_start_matches('/');
                let uri_prefix = if p.is_empty() {
                    format!("{base_uri}/")
                } else {
                    format!("{base_uri}/{p}")
                };
                let io = Arc::clone(io);
                Box::pin(async move {
                    match io.list_uri_prefix(&uri_prefix, max_keys).await {
                        Ok(list) => Ok(Some(list)),
                        Err(cogzilla_io::IoError::Unsupported(d)) => {
                            Err(ZarrError::UnsupportedOperation { detail: d })
                        }
                        Err(e) => map_io_err(uri_prefix, e),
                    }
                })
            }
        }
    }

    fn virtual_resolver(&self) -> Option<&dyn cogzilla_zarr::VirtualChunkResolver> {
        match self {
            Self::Virtual(vs) => vs.virtual_resolver(),
            _ => None,
        }
    }

    fn is_remote_store(&self) -> bool {
        match self {
            Self::Remote { .. } => true,
            Self::Local { .. } => false,
            Self::Virtual(vs) => vs.is_remote_store(),
        }
    }

    fn check_external_uri(&self, uri: &str) -> Result<(), ZarrError> {
        if self.is_remote_store() && cogzilla_zarr::is_local_or_non_remote_uri(uri) {
            return Err(ZarrError::UpstreamRefused {
                key: uri.to_string(),
                status: 403,
            });
        }
        if cogzilla_io::check_uri_allowed(uri).is_err() {
            return Err(ZarrError::UpstreamRefused {
                key: uri.to_string(),
                status: 403,
            });
        }
        Ok(())
    }

    fn get_external_ranges<'a>(
        &'a self,
        uri: &'a str,
        ranges: &'a [(u64, u64)],
    ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
        match self {
            Self::Local { fs, io, .. } => {
                let io = Arc::clone(io);
                Box::pin(async move {
                    self.check_external_uri(uri)?;
                    if is_remote_zarr_uri(uri) {
                        remote_get_ranges(&io, uri, ranges).await
                    } else {
                        fs.get_external_ranges(uri, ranges).await
                    }
                })
            }
            Self::Remote { io, .. } => {
                let io = Arc::clone(io);
                Box::pin(async move {
                    self.check_external_uri(uri)?;
                    remote_get_ranges(&io, uri, ranges).await
                })
            }
            Self::Virtual(vs) => vs.get_external_ranges(uri, ranges),
        }
    }

    fn get_external_object<'a>(
        &'a self,
        uri: &'a str,
        max_bytes: usize,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        match self {
            Self::Local { fs, io, .. } => {
                let io = Arc::clone(io);
                Box::pin(async move {
                    self.check_external_uri(uri)?;
                    if is_remote_zarr_uri(uri) {
                        remote_get_object(&io, uri, max_bytes).await
                    } else {
                        fs.get_external_object(uri, max_bytes).await
                    }
                })
            }
            Self::Remote { io, .. } => {
                let io = Arc::clone(io);
                Box::pin(async move {
                    self.check_external_uri(uri)?;
                    remote_get_object(&io, uri, max_bytes).await
                })
            }
            Self::Virtual(vs) => vs.get_external_object(uri, max_bytes),
        }
    }
}

/// Parsed `/zarr/*` query parameters, projected from the shared [`super::query::parse_zarr_request`]
/// parser so all 12 common parameters follow the exact same rules as `/cog`, `/stac`,
/// `/mosaicjson`, and `/searches`.
#[derive(Clone, Debug)]
struct ZarrQuery {
    url: Option<String>,
    variable: Option<String>,
    group: Option<String>,
    sel: Vec<String>,
    snapshot: Option<String>,
    branch: Option<String>,
    tag: Option<String>,
    bidx: Option<u64>,
    decode_times: bool,
    show_times: bool,
    temporal_op: Option<String>,
    trend_unit: Option<String>,
    threshold_explicit: Option<f64>,
    rescale: Option<super::query::RescaleSpec>,
    colormap: ColormapName,
    resample: ResampleMode,
    resample_explicit: bool,
    nodata: Option<f32>,
    unscale: bool,
    return_mask: bool,
    max_size: Option<u32>,
    width: Option<u32>,
    height: Option<u32>,
    bbox_param: Option<[f64; 4]>,
    bbox_crs: Option<(CrsModel, u16)>,
    tilesize: Option<u32>,
    format: Option<String>,
    coord_crs: Option<u16>,
    dst_crs: Option<u16>,
    shape_mask: bool,
    area_weighted: bool,
    stats_opts: Result<crate::stats::StatsOptions, String>,
    algorithm: Option<String>,
    algorithm_error: Option<String>,
    algorithm_params_unread: Option<String>,
    azimuth: f32,
    azimuth_param: Option<f32>,
    altitude: Option<f32>,
    z_factor: f32,
    blend_intensity: f32,
    multidirectional: bool,
    minz_opt: Option<f32>,
    maxz_opt: Option<f32>,
    curvature_kind: cogzilla_raster::CurvatureKind,
    openness_kind: cogzilla_raster::OpennessKind,
    radius: Option<u8>,
    tpi_radius_m: Option<f32>,
    dem_normalize: bool,
    directions: u8,
    penumbra_deg: f32,
    cast_shadows: bool,
    ambient_svf: f32,
    shadow_radius: u8,
    threshold: f32,
    contour_increment: f32,
    contour_thickness: u32,
    contour_minz: f32,
    contour_maxz: f32,
    speckle_window: u8,
    speckle_looks: f32,
    speckle_to_db: bool,
    contour_increment_f64: Option<f64>,
    contour_minz_f64: Option<f64>,
    contour_maxz_f64: Option<f64>,
    expression: Option<String>,
    color_formula: Option<String>,
    custom_colormap_json: Option<String>,
    colormap_explicit: bool,
    colormap_type_linear: bool,
    buffer: f32,
    zones_url: Option<String>,
    id_field: Option<String>,
    columns: Option<Vec<String>>,
    return_geometry: bool,
    tiff_options: GeoTiffWriteOptions,
    tiff_error: Option<String>,
}

impl ZarrQuery {
    fn from_parts(common: super::query::RequestParams, zp: super::query::ZarrParams) -> Self {
        let has_key = |names: &[&str]| common.keys.iter().any(|k| names.contains(&k.as_str()));
        let stats_opts = super::build_stats_options(&common, false).map_err(|e| e.to_string());
        let area_weighted = common.area_weighted;
        let tiff_options = common.geotiff_write_options();
        let tiff_error = common
            .errors
            .iter()
            .find(|e| e.starts_with("invalid tiff_"))
            .cloned();
        Self {
            url: common.urls.last().cloned(),
            variable: zp.variable,
            group: zp.group,
            sel: zp.sel,
            snapshot: zp.snapshot,
            branch: zp.branch,
            tag: zp.tag,
            bidx: zp.bidx,
            decode_times: zp.decode_times,
            show_times: zp.show_times,
            temporal_op: zp.temporal_op,
            trend_unit: zp.trend_unit,
            threshold_explicit: zp.threshold_explicit,
            rescale: common.rescale.last().copied(),
            colormap: common.colormap,
            resample: zp.resample,
            resample_explicit: has_key(&["resample", "resampling", "reproject"]),
            nodata: common.nodata,
            unscale: common.unscale,
            return_mask: common.return_mask,
            max_size: has_key(&["max_size"])
                .then_some(if common.max_size_zero { 0 } else { common.max_size }),
            width: common.width,
            height: common.height,
            bbox_param: common.bbox_param,
            bbox_crs: common.bbox_crs,
            tilesize: zp.tilesize,
            format: common.format_param,
            coord_crs: zp.coord_crs_raw_epsg,
            dst_crs: zp.dst_crs_raw_epsg.or_else(|| common.dst_crs.map(|(_, epsg)| epsg)),
            shape_mask: common.shape_mask,
            area_weighted,
            stats_opts,
            algorithm: common.algorithm,
            algorithm_error: common.algorithm_error,
            algorithm_params_unread: common.algorithm_params_unread,
            azimuth: common.azimuth,
            azimuth_param: common.azimuth_param,
            altitude: common.altitude,
            z_factor: common.z_factor,
            blend_intensity: common.blend_intensity,
            multidirectional: common.multidirectional,
            minz_opt: common.minz_opt,
            maxz_opt: common.maxz_opt,
            curvature_kind: common.curvature_kind,
            openness_kind: common.openness_kind,
            radius: common.radius,
            tpi_radius_m: common.tpi_radius_m,
            dem_normalize: common.dem_normalize,
            directions: common.directions,
            penumbra_deg: common.penumbra_deg,
            cast_shadows: common.cast_shadows,
            ambient_svf: common.ambient_svf,
            shadow_radius: common.shadow_radius,
            threshold: common.threshold,
            contour_increment: common.contour_increment,
            contour_thickness: common.contour_thickness,
            contour_minz: common.contour_minz,
            contour_maxz: common.contour_maxz,
            speckle_window: common.speckle_window,
            speckle_looks: common.speckle_looks,
            speckle_to_db: common.speckle_to_db,
            contour_increment_f64: common.contour_increment_f64,
            contour_minz_f64: common.contour_minz_f64,
            contour_maxz_f64: common.contour_maxz_f64,
            expression: common.expr_raw,
            color_formula: common.color_formula,
            custom_colormap_json: common.custom_colormap_json,
            colormap_explicit: common.colormap_explicit,
            colormap_type_linear: common.colormap_type_linear,
            buffer: common.buffer,
            zones_url: common.zones_url,
            id_field: common.id_field,
            columns: common.columns,
            return_geometry: common.return_geometry,
            tiff_options,
            tiff_error,
        }
    }

    fn needs_general_render(&self) -> bool {
        self.algorithm.is_some()
            || self.expression.is_some()
            || self.color_formula.is_some()
            || self.custom_colormap_json.is_some()
            || self.buffer > 0.0
            || !self.return_mask
    }

    fn resample_mode(&self) -> ResampleMode {
        self.resample
    }

    fn colormap(&self) -> ColormapName {
        self.colormap
    }

    fn numeric_rescale(&self) -> Option<(f32, f32)> {
        self.rescale.and_then(|r| r.as_numeric())
    }
}

enum ZarrAlg {
    DemStencil { alg: DemAlgorithm, default_rescale: (f32, f32), default_cmap: Option<ColormapName> },
    ShadedRelief { alg: DemAlgorithm, default_rescale: (f32, f32) },
    TerrainRgb(DemAlgorithm),
    Ceil,
    Floor,
    Bitonal { threshold: f32 },
    Speckle(cogzilla_kernel::SpeckleAlgorithm),
}

struct ZarrRenderSpec {
    expr: Option<ExprProgram>,
    alg: Option<ZarrAlg>,
    custom_cmap: Option<CustomColormap>,
    color_formula: Option<ColorFormula>,
}

impl ZarrRenderSpec {
    fn from_query(q: &ZarrQuery) -> Result<Self, ZarrError> {
        if !q.buffer.is_finite() || q.buffer < 0.0 || q.buffer > 256.0 {
            return Err(ZarrError::InvalidSelection {
                detail: format!("buffer {} out of range [0, 256]", q.buffer),
            });
        }
        if let Some(ref bad) = q.algorithm_params_unread {
            return Err(ZarrError::InvalidSelection {
                detail: format!("algorithm_params is not valid JSON: {bad}"),
            });
        }
        if let Some(ref msg) = q.algorithm_error {
            return Err(ZarrError::InvalidSelection { detail: msg.clone() });
        }
        if let Some(ref msg) = q.tiff_error {
            return Err(ZarrError::InvalidSelection { detail: msg.clone() });
        }
        let expr = match q.expression.as_deref() {
            Some(s) => {
                let prog = if let Some(preset) = cogzilla_kernel::SpectralExpr::from_str_opt(s) {
                    let req_bands = preset.required_bands();
                    if req_bands != 1 {
                        return Err(ZarrError::InvalidSelection {
                            detail: format!("Zarr single-band expression '{s}' requires {req_bands} bands (only b1 supported)"),
                        });
                    }
                    let ops = preset.to_ops().ok_or_else(|| ZarrError::InvalidSelection {
                        detail: format!("expression '{s}' is not single-output"),
                    })?;
                    ExprProgram::from_pointwise_ops(ops.to_vec(), vec![1], 8)
                } else {
                    ExprProgram::compile(s).map_err(|e| ZarrError::InvalidSelection {
                        detail: format!("invalid expression '{s}': {e}"),
                    })?
                };
                if prog.used_bands.iter().any(|&b| b > 1) {
                    return Err(ZarrError::InvalidSelection {
                        detail: format!("Zarr single-band expression '{s}' only supports band b1"),
                    });
                }
                Some(prog)
            }
            None => None,
        };
        let alg = match q.algorithm.as_deref() {
            Some(name) => {
                let def = crate::algorithms::lookup_algorithm(name).ok_or_else(|| {
                    ZarrError::InvalidSelection {
                        detail: format!("unknown algorithm '{name}'"),
                    }
                })?;
                use crate::algorithms::AlgorithmId;
                let parsed = match def.id {
                    AlgorithmId::Hillshade => ZarrAlg::DemStencil {
                        alg: DemAlgorithm::Hillshade {
                            azimuth_deg: q.azimuth,
                            altitude_deg: q.altitude.unwrap_or(45.0),
                            z_factor: q.z_factor,
                        },
                        default_rescale: (0.0, 255.0),
                        default_cmap: Some(
                            ColormapName::from_str_opt("gray").unwrap_or(ColormapName::Grayscale),
                        ),
                    },
                    AlgorithmId::MultidirectionalHillshade => ZarrAlg::DemStencil {
                        alg: DemAlgorithm::MultidirectionalHillshade {
                            altitude_deg: q.altitude.unwrap_or(30.0).clamp(0.0, 90.0),
                            z_factor: q.z_factor,
                        },
                        default_rescale: (0.0, 255.0),
                        default_cmap: Some(
                            ColormapName::from_str_opt("gray").unwrap_or(ColormapName::Grayscale),
                        ),
                    },
                    AlgorithmId::ShadedRelief => ZarrAlg::ShadedRelief {
                        alg: DemAlgorithm::ShadedRelief {
                            azimuth_deg: q.azimuth,
                            altitude_deg: q.altitude.unwrap_or(45.0),
                            z_factor: q.z_factor,
                            blend_intensity: q.blend_intensity,
                            multidirectional: q.multidirectional,
                            cast_shadows: q.cast_shadows,
                            ambient_svf: q.ambient_svf,
                            shadow_radius: q.shadow_radius,
                            penumbra_deg: q.penumbra_deg,
                        },
                        default_rescale: (q.minz_opt.unwrap_or(0.0), q.maxz_opt.unwrap_or(4000.0)),
                    },
                    AlgorithmId::Slope => ZarrAlg::DemStencil {
                        alg: DemAlgorithm::Slope { z_factor: q.z_factor },
                        default_rescale: (0.0, 90.0),
                        default_cmap: None,
                    },
                    AlgorithmId::Aspect => ZarrAlg::DemStencil {
                        alg: DemAlgorithm::Aspect,
                        default_rescale: (0.0, 360.0),
                        default_cmap: None,
                    },
                    AlgorithmId::Curvature => ZarrAlg::DemStencil {
                        alg: DemAlgorithm::Curvature {
                            kind: q.curvature_kind,
                            z_factor: q.z_factor,
                        },
                        default_rescale: (-0.05, 0.05),
                        default_cmap: Some(
                            ColormapName::from_str_opt("rdbu_r").unwrap_or(ColormapName::Viridis),
                        ),
                    },
                    AlgorithmId::Tri => ZarrAlg::DemStencil {
                        alg: DemAlgorithm::Tri {
                            normalize: q.dem_normalize,
                        },
                        default_rescale: if q.dem_normalize { (0.0, 2.5) } else { (0.0, 50.0) },
                        default_cmap: None,
                    },
                    AlgorithmId::Roughness => ZarrAlg::DemStencil {
                        alg: DemAlgorithm::Roughness {
                            normalize: q.dem_normalize,
                        },
                        default_rescale: if q.dem_normalize { (0.0, 2.5) } else { (0.0, 50.0) },
                        default_cmap: None,
                    },
                    AlgorithmId::Tpi => ZarrAlg::DemStencil {
                        alg: DemAlgorithm::Tpi {
                            radius: q.radius.unwrap_or(1).clamp(1, 32),
                            radius_m: q.tpi_radius_m,
                            normalize: q.dem_normalize,
                        },
                        default_rescale: if q.dem_normalize { (-0.2, 0.2) } else { (-20.0, 20.0) },
                        default_cmap: Some(
                            ColormapName::from_str_opt("rdbu_r").unwrap_or(ColormapName::Viridis),
                        ),
                    },
                    AlgorithmId::Svf => ZarrAlg::DemStencil {
                        alg: DemAlgorithm::Svf {
                            radius: q.radius.unwrap_or(32).clamp(8, 64),
                            directions: q.directions.clamp(4, 32),
                            z_factor: q.z_factor,
                        },
                        default_rescale: (0.0, 1.0),
                        default_cmap: None,
                    },
                    AlgorithmId::Openness => ZarrAlg::DemStencil {
                        alg: DemAlgorithm::Openness {
                            kind: q.openness_kind,
                            radius: q.radius.unwrap_or(32).clamp(8, 64),
                            directions: q.directions.clamp(4, 32),
                            z_factor: q.z_factor,
                        },
                        default_rescale: (45.0, 135.0),
                        default_cmap: None,
                    },
                    AlgorithmId::Shadows => ZarrAlg::DemStencil {
                        alg: DemAlgorithm::Shadows {
                            azimuth_deg: q.azimuth_param.unwrap_or(q.azimuth),
                            altitude_deg: q.altitude.unwrap_or(25.0).clamp(0.0, 90.0),
                            radius: q.radius.unwrap_or(32).clamp(8, 64),
                            z_factor: q.z_factor,
                            penumbra_deg: q.penumbra_deg,
                        },
                        default_rescale: (0.0, 1.0),
                        default_cmap: None,
                    },
                    AlgorithmId::Terrarium => ZarrAlg::TerrainRgb(DemAlgorithm::Terrarium),
                    AlgorithmId::TerrainRgb => ZarrAlg::TerrainRgb(DemAlgorithm::TerrainRgb),
                    AlgorithmId::Contours => ZarrAlg::TerrainRgb(DemAlgorithm::Contours {
                        increment: q.contour_increment.max(1e-6),
                        thickness: q.contour_thickness,
                        minz: q.contour_minz,
                        maxz: q.contour_maxz,
                    }),
                    AlgorithmId::Ceil => ZarrAlg::Ceil,
                    AlgorithmId::Floor => ZarrAlg::Floor,
                    AlgorithmId::Bitonal => ZarrAlg::Bitonal { threshold: q.threshold },
                    AlgorithmId::Lee => ZarrAlg::Speckle(cogzilla_kernel::SpeckleAlgorithm::Lee {
                        window: q.speckle_window,
                        looks: q.speckle_looks,
                        to_db: q.speckle_to_db,
                    }),
                    AlgorithmId::GammaMap => ZarrAlg::Speckle(cogzilla_kernel::SpeckleAlgorithm::GammaMap {
                        window: q.speckle_window,
                        looks: q.speckle_looks,
                        to_db: q.speckle_to_db,
                    }),
                    _ => {
                        return Err(ZarrError::InvalidSelection {
                            detail: format!("algorithm '{name}' is not supported on single-band /zarr/*"),
                        });
                    }
                };
                if matches!(parsed, ZarrAlg::DemStencil { .. } | ZarrAlg::TerrainRgb(_))
                    && q.rescale.is_some_and(|r| r.is_percentile())
                {
                    return Err(ZarrError::InvalidSelection {
                        detail: format!(
                            "rescale=auto / percentile rescale is not supported with DEM algorithm '{name}'"
                        ),
                    });
                }
                Some(parsed)
            }
            None => None,
        };
        if let Some(ref prog) = expr
            && prog.halo_pixels() > 0
            && matches!(alg, Some(ZarrAlg::Speckle(_)))
        {
            return Err(ZarrError::InvalidSelection {
                detail: format!(
                    "spatial operator '{}' cannot be combined with speckle filtering on Zarr",
                    prog.first_spatial_op_name().unwrap_or("focal")
                ),
            });
        }
        let custom_cmap = match q.custom_colormap_json.as_deref() {
            Some(j) => Some(
                CustomColormap::from_json_str_with_type(
                    j,
                    q.rescale.is_some(),
                    q.colormap_type_linear,
                )
                .map_err(|e| ZarrError::InvalidSelection {
                    detail: format!("invalid colormap JSON: {e}"),
                })?,
            ),
            None => None,
        };
        let color_formula = match q.color_formula.as_deref() {
            Some(s) => Some(
                ColorFormula::parse(s).map_err(|e| ZarrError::InvalidSelection {
                    detail: format!("invalid color_formula '{s}': {e}"),
                })?,
            ),
            None => None,
        };
        Ok(Self {
            expr,
            alg,
            custom_cmap,
            color_formula,
        })
    }
}

fn parse_output_format(ext: Option<&str>, q_fmt: Option<&str>) -> (OutputFormat, &'static str) {
    let raw = ext.or(q_fmt).unwrap_or("png").to_ascii_lowercase();
    match raw.as_str() {
        "tif" | "tiff" => (OutputFormat::RawF32, "image/tiff; application=geotiff"),
        // Zarr encoders treat `OutputFormat::RawF32` as GeoTIFF, so do not route raw binary
        // extensions through `parse_ext_format`'s `RawF32` sentinel.
        "f32" | "bin" | "raw" => (OutputFormat::Png, "image/png"),
        other => super::parse_ext_format(other, Some(80.0), 85)
            .unwrap_or((OutputFormat::Png, "image/png")),
    }
}

fn binary_ok_with_etag_hdr(
    body: Bytes,
    content_type: &'static str,
    etag_hdr: HeaderValue,
    if_none_match: Option<&str>,
) -> Response<Full<Bytes>> {
    let etag = etag_hdr.to_str().unwrap_or("");
    let cc = zarr_cache_control_header().clone();
    if let Some(inm) = if_none_match
        && super::etag_matches(inm, etag)
    {
        return Response::builder()
            .status(StatusCode::NOT_MODIFIED)
            .header(ETAG, etag_hdr)
            .header(CACHE_CONTROL, cc)
            .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
            .body(Full::new(Bytes::new()))
            .unwrap();
    }
    Response::builder()
        .status(StatusCode::OK)
        .header(CONTENT_TYPE, HeaderValue::from_static(content_type))
        .header(ETAG, etag_hdr)
        .header(CACHE_CONTROL, cc)
        .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
        .body(Full::new(body))
        .unwrap()
}

fn binary_ok_with_etag(
    body: Bytes,
    content_type: &'static str,
    etag_key: &str,
    if_none_match: Option<&str>,
) -> Response<Full<Bytes>> {
    let etag_hdr = crate::tile_cache::compute_tile_etag(Some(etag_key), &body);
    binary_ok_with_etag_hdr(body, content_type, etag_hdr, if_none_match)
}

fn binary_ok_from_cached_tile(
    tile: crate::tile_cache::CachedTile,
    if_none_match: Option<&str>,
) -> Response<Full<Bytes>> {
    let etag_hdr = tile
        .etag
        .unwrap_or_else(|| crate::tile_cache::compute_tile_etag(None, &tile.bytes));
    binary_ok_with_etag_hdr(tile.bytes, tile.content_type, etag_hdr, if_none_match)
}

pub(super) fn zarr_err_to_engine_err(err: ZarrError) -> crate::engine::EngineError {
    use crate::engine::EngineError;
    if matches!(err, ZarrError::CapExceeded { .. } | ZarrError::ChunkTooLarge { .. }) {
        ZARR_METRICS.cap_refusals.fetch_add(1, Ordering::Relaxed);
    }
    match classify_zarr_error(&err) {
        super::HttpErrorClass::NotFound => EngineError::NotFound(err.to_string()),
        super::HttpErrorClass::Forbidden => {
            EngineError::Io(cogzilla_io::IoError::Forbidden(err.to_string()))
        }
        super::HttpErrorClass::NotImplemented => EngineError::NotImplemented(err.to_string()),
        super::HttpErrorClass::UpstreamFault => EngineError::BadGateway(err.to_string()),
        super::HttpErrorClass::UpstreamTimeout => EngineError::Io(cogzilla_io::IoError::HttpStatus {
            status: 504,
            url: err.to_string(),
        }),
        super::HttpErrorClass::ClientFault | super::HttpErrorClass::Internal => {
            EngineError::BadRequest(err.to_string())
        }
    }
}

/// Main dispatcher for all `/zarr/*` routes.
pub(super) async fn handle<B>(
    ctx: super::RequestCtx<'_>,
    method: Method,
    sub: &[&str],
    pq: super::query::RequestParams,
    zp: super::query::ZarrParams,
    req: Request<B>,
) -> super::Resp
where
    B: hyper::body::Body,
    B::Error: std::fmt::Display,
{
    let super::RequestCtx {
        engine,
        path,
        raw_query,
        host,
        forwarded_prefix: _,
        if_none_match,
    } = ctx;
    let accept_hdr = req
        .headers()
        .get(hyper::header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let post_body = if method == Method::POST {
        match super::read_limited_body(req.into_body()).await {
            Ok(b) => Some(b),
            Err(e) => return super::error_to_http_response(&e),
        }
    } else {
        None
    };
    let io = &engine.store;
    let is_head = method == Method::HEAD;
    let dispatch_method = if is_head { Method::GET } else { method };
    let q = ZarrQuery::from_parts(pq, zp);
    if (dispatch_method == Method::GET || dispatch_method == Method::POST) && sub == ["statistics"] {
        let mut resp = match stats::handle_statistics(
            engine,
            &dispatch_method,
            &q,
            accept_hdr.as_deref(),
            post_body.unwrap_or_default(),
        )
        .await
        {
            Ok(r) => r,
            Err(e) => super::error_to_http_response(&e),
        };
        if is_head {
            use hyper::body::Body as _;
            if let Some(len) = resp.body().size_hint().exact()
                && !resp.headers().contains_key(hyper::header::CONTENT_LENGTH)
            {
                resp.headers_mut()
                    .insert(hyper::header::CONTENT_LENGTH, HeaderValue::from(len));
            }
            *resp.body_mut() = super::RespBody::empty();
        }
        return resp;
    }
    if sub == ["timeseries"] {
        if dispatch_method != Method::POST {
            return super::method_not_allowed_resp("POST");
        }
        return match timeseries::handle_post_timeseries(
            engine,
            &q,
            accept_hdr.as_deref(),
            post_body.unwrap_or_default(),
        )
        .await
        {
            Ok(r) => r,
            Err(e) => super::error_to_http_response(&e),
        };
    }
    if let ["timeseries", coords] = sub {
        if dispatch_method != Method::GET {
            return super::method_not_allowed_resp("GET, HEAD");
        }
        let mut resp = match timeseries::handle_get_timeseries_point(
            engine,
            &q,
            &percent_decode(coords),
            accept_hdr.as_deref(),
        )
        .await
        {
            Ok(r) => r,
            Err(e) => super::error_to_http_response(&e),
        };
        if is_head {
            use hyper::body::Body as _;
            if let Some(len) = resp.body().size_hint().exact()
                && !resp.headers().contains_key(hyper::header::CONTENT_LENGTH)
            {
                resp.headers_mut()
                    .insert(hyper::header::CONTENT_LENGTH, HeaderValue::from(len));
            }
            *resp.body_mut() = super::RespBody::empty();
        }
        return resp;
    }
    let result = match (dispatch_method, sub) {
        // Metadata & introspection family (#372)
        (Method::GET, ["info"]) => handle_info(io, &q, false).await,
        (Method::GET, ["info.geojson"]) => handle_info(io, &q, true).await,
        (Method::GET, ["bounds"]) => handle_bounds(io, &q).await,
        (Method::GET, ["validate"]) => handle_validate(io, &q).await,
        (Method::GET, ["dataset"]) | (Method::GET, ["dataset", "keys"]) => {
            handle_dataset_keys(io, &q).await
        }
        (Method::GET, ["dataset", "dict"]) => handle_dataset_dict(io, &q).await,
        (Method::GET, ["dataset", "dimensions"]) => handle_dataset_dimensions(io, &q).await,
        (Method::GET, ["dataset", "coordinates", name]) => {
            handle_dataset_coordinate(io, &q, &percent_decode(name)).await
        }

        // Raster family (#373): OGC Tilesets, TileJSON, Map HTML, WMTS, Tiles, Point, Preview, BBox, GET Statistics
        (Method::GET, ["tiles"]) => handle_tileset_list(io, &q, host, raw_query).await,
        (Method::GET, ["tiles", tms]) => handle_tileset(io, &q, tms, host, raw_query).await,
        (Method::GET, ["tilejson.json"]) => {
            handle_tilejson(io, &q, "WebMercatorQuad", host, raw_query).await
        }
        (Method::GET, [tms, "tilejson.json"]) => handle_tilejson(io, &q, tms, host, raw_query).await,
        (Method::GET, ["map.html"]) => handle_map_html("WebMercatorQuad", host, raw_query),
        (Method::GET, [tms, "map.html"]) => handle_map_html(tms, host, raw_query),
        (Method::GET, ["WMTSCapabilities.xml"]) => {
            handle_wmts(io, &q, "WebMercatorQuad", host, raw_query).await
        }
        (Method::GET, [tms, "WMTSCapabilities.xml"]) => handle_wmts(io, &q, tms, host, raw_query).await,
        (Method::GET, ["tiles", tms, zs, xs, ys]) => {
            handle_tile(engine, &q, path, tms, zs, xs, ys, raw_query, if_none_match).await
        }
        (Method::GET, ["tiles", zs, xs, ys]) => {
            handle_tile(
                engine,
                &q,
                path,
                "WebMercatorQuad",
                zs,
                xs,
                ys,
                raw_query,
                if_none_match,
            )
            .await
        }
        (Method::GET, ["point", coords]) => handle_point(io, &q, &percent_decode(coords)).await,
        (Method::GET, ["preview"]) => handle_preview(engine, &q, None, None, raw_query, if_none_match).await,
        (Method::GET, [seg]) if seg.starts_with("preview.") => {
            let ext = seg.strip_prefix("preview.");
            handle_preview(engine, &q, None, ext, raw_query, if_none_match).await
        }
        (Method::GET, ["preview", dims_seg]) => match parse_dims_ext(dims_seg) {
            Ok((dims, ext)) => handle_preview(engine, &q, Some(dims), ext, raw_query, if_none_match).await,
            Err(e) => Err(e),
        },
        (Method::GET, ["bbox", bbox_seg]) => {
            let (bbox_str, ext) = split_bbox_ext(&percent_decode(bbox_seg));
            handle_bbox(engine, &q, &bbox_str, None, ext.as_deref(), raw_query, if_none_match).await
        }
        (Method::GET, ["bbox", bbox_seg, dims_seg]) => match parse_dims_ext(dims_seg) {
            Ok((dims, ext)) => {
                handle_bbox(
                    engine,
                    &q,
                    &percent_decode(bbox_seg),
                    Some(dims),
                    ext,
                    raw_query,
                    if_none_match,
                )
                .await
            }
            Err(e) => Err(e),
        },
        (Method::GET, ["contours"]) => {
            handle_get_contours(engine, &q, raw_query, if_none_match).await
        }
        // POST batch points (#733) & feature route (#374)
        (Method::POST, ["points"]) => {
            handle_post_points(io, &q, post_body.unwrap_or_default()).await
        }
        (_, ["points"]) => {
            return super::method_not_allowed_resp("POST");
        }
        (Method::POST, ["profile"]) => {
            handle_post_profile(io, &q, raw_query, post_body.unwrap_or_default()).await
        }
        (_, ["profile"]) => {
            return super::method_not_allowed_resp("POST");
        }
        (Method::POST, ["feature"]) => {
            handle_post_feature(engine, &q, None, None, post_body.unwrap_or_default()).await
        }
        (Method::POST, [seg]) if seg.starts_with("feature.") => {
            let ext = seg.strip_prefix("feature.");
            handle_post_feature(engine, &q, None, ext, post_body.unwrap_or_default()).await
        }
        (Method::POST, ["feature", dims_seg]) => match parse_dims_ext(dims_seg) {
            Ok((dims, ext)) => {
                handle_post_feature(engine, &q, Some(dims), ext, post_body.unwrap_or_default()).await
            }
            Err(e) => Err(e),
        },
        _ => {
            return Response::builder()
                .status(StatusCode::NOT_FOUND)
                .header(CONTENT_TYPE, HeaderValue::from_static("application/json"))
                .header(ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"))
                .body(super::RespBody::Full(Full::new(Bytes::from(
                    r#"{"detail":"Zarr route not found"}"#,
                ))))
                .unwrap();
        }
    };

    let result: Result<Response<Full<Bytes>>, ZarrError> = result;
    let mut resp = match result {
        Ok(resp) => resp.map(super::RespBody::Full),
        Err(err) => zarr_error_to_response(&err).map(super::RespBody::Full),
    };
    if resp.status() == StatusCode::NOT_MODIFIED {
        engine
            .stats
            .http_304_not_modified
            .fetch_add(1, Ordering::Relaxed);
    }
    if is_head {
        use hyper::body::Body as _;
        if let Some(len) = resp.body().size_hint().exact()
            && !resp.headers().contains_key(hyper::header::CONTENT_LENGTH)
        {
            resp.headers_mut().insert(
                hyper::header::CONTENT_LENGTH,
                HeaderValue::from(len),
            );
        }
        *resp.body_mut() = super::RespBody::Full(Full::new(Bytes::new()));
    }
    resp
}

fn parse_dims_ext(seg: &str) -> Result<((u32, u32), Option<&str>), ZarrError> {
    let (dims_part, ext) = match seg.rfind('.') {
        Some(pos) => (&seg[..pos], Some(&seg[pos + 1..])),
        None => (seg, None),
    };
    let Some((ws, hs)) = dims_part.split_once('x').or_else(|| dims_part.split_once('X')) else {
        return Err(ZarrError::InvalidSelection {
            detail: format!("invalid dimensions segment {seg:?} (expected WxH)"),
        });
    };
    let (Ok(w), Ok(h)) = (ws.parse::<u32>(), hs.parse::<u32>()) else {
        return Err(ZarrError::InvalidSelection {
            detail: format!("invalid width/height in {seg:?}"),
        });
    };
    if w == 0 || h == 0 || w > 2048 || h > 2048 {
        return Err(ZarrError::InvalidSelection {
            detail: format!("dimensions {w}x{h} out of allowed range 1..=2048"),
        });
    }
    Ok(((w, h), ext))
}

fn split_bbox_ext(seg: &str) -> (String, Option<String>) {
    // e.g. "-123,37,-121.5,38.5.png" -> ("-123,37,-121.5,38.5", Some("png"))
    if let Some(pos) = seg.rfind('.') {
        let after = &seg[pos + 1..];
        if !after.is_empty() && after.bytes().all(|b| b.is_ascii_alphabetic()) {
            return (seg[..pos].to_string(), Some(after.to_string()));
        }
    }
    (seg.to_string(), None)
}

async fn maybe_upgrade_kerchunk_parquet(
    store: &ServerZarrStore,
    manifest_uri: &str,
    hierarchy: Arc<ZarrHierarchy>,
) -> Result<(Arc<ZarrHierarchy>, Option<Arc<dyn ZarrStore>>), ZarrError> {
    if hierarchy.open_mode == cogzilla_zarr::OpenMode::V2Consolidated
        && let Some(zmeta_bytes) = store.get(".zmetadata").await?
        && cogzilla_zarr::is_kerchunk_parquet_store(manifest_uri, &zmeta_bytes)
    {
        let pstore = cogzilla_zarr::ParquetRefStore::from_zmetadata_bytes(
            store.clone(),
            manifest_uri,
            &zmeta_bytes,
        )?;
        let h = Arc::new(pstore.hierarchy().clone());
        let vs: Arc<dyn ZarrStore> = Arc::new(pstore);
        return Ok((h, Some(vs)));
    }
    Ok((hierarchy, None))
}

async fn open_remote_hierarchy(
    store: &ServerZarrStore,
    base_uri: &str,
    io: &cogzilla_io::CogStore,
) -> Result<(Arc<ZarrHierarchy>, Option<Arc<dyn ZarrStore>>), ZarrError> {
    if cogzilla_zarr::is_kerchunk_json_path(base_uri) {
        let bytes = match io
            .fetch_uri_bytes(base_uri, cogzilla_zarr::MAX_KERCHUNK_MANIFEST_BYTES)
            .await
        {
            Ok(b) => b,
            Err(err) => {
                let _ = map_io_err::<()>(base_uri.to_string(), err)?;
                return Err(ZarrError::NotFound {
                    key: base_uri.to_string(),
                });
            }
        };
        let kstore = cogzilla_zarr::KerchunkStore::from_json_bytes(
            store.clone(),
            base_uri,
            &bytes,
        )?;
        let hierarchy = Arc::new(kstore.open_hierarchy().await?);
        let vs: Arc<dyn ZarrStore> = Arc::new(kstore);
        return Ok((hierarchy, Some(vs)));
    }
    let hierarchy = Arc::new(ZarrHierarchy::open(store).await?);
    maybe_upgrade_kerchunk_parquet(store, base_uri, hierarchy).await
}

async fn open_icechunk_store(
    io: &Arc<cogzilla_io::CogStore>,
    url: &str,
    backing: ServerZarrStore,
    ice_ref: &IcechunkRef,
) -> Result<(ServerZarrStore, Arc<ZarrHierarchy>, String), ZarrError> {
    let ref_cache = zarr_ref_cache();
    let cache = zarr_hierarchy_cache();
    let ttl = io.remote_cache_ttl();

    let snapshot_id = match ice_ref {
        IcechunkRef::Snapshot(s) => s.clone(),
        _ => {
            let rkey = format!("{url}#ref:{}", ice_ref.cache_key_suffix());
            let cached_hit = ref_cache.get(&rkey).and_then(|e| {
                let fresh = e.immutable
                    || (backing.is_remote_store()
                        && ttl > Duration::ZERO
                        && e.fetched_at.elapsed() < ttl);
                fresh.then(|| e.snapshot_id.clone())
            });
            if let Some(sid) = cached_hit {
                sid
            } else {
                let sid = cogzilla_zarr::icechunk::resolve_snapshot_id(&backing, ice_ref).await?;
                if ref_cache.len() >= 1024 {
                    ref_cache.clear();
                }
                ref_cache.insert(
                    rkey,
                    CachedZarrRef {
                        snapshot_id: sid.clone(),
                        fetched_at: Instant::now(),
                        immutable: ice_ref.is_immutable(),
                    },
                );
                sid
            }
        }
    };

    let hkey = format!("{url}#snap:{snapshot_id}");
    if let Some(entry) = cache.map.get(&hkey)
        && let Some(ref vs) = entry.virtual_store
    {
        cache.touch(&entry);
        return Ok((
            ServerZarrStore::Virtual(Arc::clone(vs)),
            Arc::clone(&entry.hierarchy),
            entry.validator.clone(),
        ));
    }

    let open_lock = cache.acquire_lock(&hkey);
    let _guard = open_lock.lock().await;
    if let Some(entry) = cache.map.get(&hkey)
        && let Some(ref vs) = entry.virtual_store
    {
        cache.touch(&entry);
        let res = (
            ServerZarrStore::Virtual(Arc::clone(vs)),
            Arc::clone(&entry.hierarchy),
            entry.validator.clone(),
        );
        drop(_guard);
        cache.release_lock(&hkey, &open_lock);
        return Ok(res);
    }

    let backing_arc: Arc<dyn ZarrStore> = Arc::new(backing);
    let ice = match IcechunkStore::open_snapshot(backing_arc, &snapshot_id).await {
        Ok(i) => i,
        Err(e) => {
            drop(_guard);
            cache.release_lock(&hkey, &open_lock);
            return Err(e);
        }
    };
    let hierarchy = ice.hierarchy();
    let vstore: Arc<dyn ZarrStore> = ice;
    let validator = format!("icechunk:{snapshot_id}");
    ZARR_METRICS.stores_opened.fetch_add(1, Ordering::Relaxed);
    let stamp = cache.budget.touch();
    cache.insert_and_evict(
        hkey.clone(),
        CachedZarrStore {
            hierarchy: Arc::clone(&hierarchy),
            virtual_store: Some(Arc::clone(&vstore)),
            validator: validator.clone(),
            fetched_at: Instant::now(),
            last_used: AtomicU64::new(stamp),
        },
        io.max_open_uris(),
    );
    drop(_guard);
    cache.release_lock(&hkey, &open_lock);
    Ok((ServerZarrStore::Virtual(vstore), hierarchy, validator))
}

async fn open_store_and_hierarchy(
    io: &Arc<cogzilla_io::CogStore>,
    q: &ZarrQuery,
) -> Result<(ServerZarrStore, Arc<ZarrHierarchy>, String), ZarrError> {
    let url = q.url.as_deref().unwrap_or("");
    let ice_ref = IcechunkRef::from_parts(
        q.snapshot.as_deref(),
        q.branch.as_deref(),
        q.tag.as_deref(),
    )?;
    open_store_and_hierarchy_with_ref(io, url, &ice_ref).await
}

async fn open_store_and_hierarchy_url(
    io: &Arc<cogzilla_io::CogStore>,
    url: &str,
) -> Result<(ServerZarrStore, Arc<ZarrHierarchy>, String), ZarrError> {
    open_store_and_hierarchy_with_ref(io, url, &IcechunkRef::Default).await
}

async fn open_store_and_hierarchy_with_ref(
    io: &Arc<cogzilla_io::CogStore>,
    url: &str,
    ice_ref: &IcechunkRef,
) -> Result<(ServerZarrStore, Arc<ZarrHierarchy>, String), ZarrError> {
    let store = ServerZarrStore::from_url(url, Arc::clone(io))?;
    if *ice_ref != IcechunkRef::Default {
        return open_icechunk_store(io, url, store, ice_ref).await;
    }
    let cache = zarr_hierarchy_cache();

    match &store {
        ServerZarrStore::Virtual(vs) => {
            let hierarchy = Arc::new(ZarrHierarchy::open(vs.as_ref()).await?);
            Ok((store, hierarchy, "virtual".into()))
        }
        ServerZarrStore::Local {
            fs,
            single_file,
            ..
        } => {
            let validator = match single_file {
                Some(file_path) => local_file_validator(file_path),
                None => local_store_validator(fs.root()),
            };
            if single_file.is_none()
                && validator == "fs:none"
                && cogzilla_zarr::icechunk::looks_like_icechunk(&store, ice_ref).await
            {
                return open_icechunk_store(io, url, store, ice_ref).await;
            }
            if let Some(entry) = cache.map.get(url)
                && entry.validator == validator
            {
                cache.touch(&entry);
                let out_store = match &entry.virtual_store {
                    Some(vs) => ServerZarrStore::Virtual(Arc::clone(vs)),
                    None => store,
                };
                return Ok((out_store, Arc::clone(&entry.hierarchy), validator));
            }
            let (out_store, hierarchy, virtual_store) = if let Some(file_path) = single_file {
                let path_owned = file_path.to_path_buf();
                let url_owned = url.to_string();
                let bytes = tokio::task::spawn_blocking(move || -> Result<Vec<u8>, ZarrError> {
                    let meta = std::fs::metadata(&path_owned).map_err(|e| ZarrError::Io {
                        key: url_owned.clone(),
                        message: e.to_string(),
                    })?;
                    if meta.len() > cogzilla_zarr::MAX_KERCHUNK_MANIFEST_BYTES as u64 {
                        return Err(ZarrError::CapExceeded {
                            kind: "kerchunk_manifest_bytes",
                            computed: usize::try_from(meta.len()).unwrap_or(usize::MAX),
                            cap: cogzilla_zarr::MAX_KERCHUNK_MANIFEST_BYTES,
                        });
                    }
                    std::fs::read(&path_owned).map_err(|e| ZarrError::Io {
                        key: url_owned,
                        message: e.to_string(),
                    })
                })
                .await
                .map_err(|e| ZarrError::Io {
                    key: url.to_string(),
                    message: e.to_string(),
                })??;
                let kstore = cogzilla_zarr::KerchunkStore::from_json_bytes(
                    store.clone(),
                    url,
                    &bytes,
                )?;
                let h = Arc::new(kstore.open_hierarchy().await?);
                let vs: Arc<dyn ZarrStore> = Arc::new(kstore);
                (ServerZarrStore::Virtual(Arc::clone(&vs)), h, Some(vs))
            } else {
                let h = Arc::new(ZarrHierarchy::open(&store).await?);
                let (h, vs_opt) = maybe_upgrade_kerchunk_parquet(&store, url, h).await?;
                let out_s = match &vs_opt {
                    Some(vs) => ServerZarrStore::Virtual(Arc::clone(vs)),
                    None => store,
                };
                (out_s, h, vs_opt)
            };
            ZARR_METRICS.stores_opened.fetch_add(1, Ordering::Relaxed);
            let stamp = cache.budget.touch();
            cache.insert_and_evict(
                url.to_string(),
                CachedZarrStore {
                    hierarchy: Arc::clone(&hierarchy),
                    virtual_store,
                    validator: validator.clone(),
                    fetched_at: Instant::now(),
                    last_used: AtomicU64::new(stamp),
                },
                io.max_open_uris(),
            );
            Ok((out_store, hierarchy, validator))
        }
        ServerZarrStore::Remote { base_uri, io } => {
            let ttl = io.remote_cache_ttl();
            if ttl > Duration::ZERO
                && let Some(entry) = cache.map.get(url)
                && entry.fetched_at.elapsed() < ttl
            {
                cache.touch(&entry);
                let out_store = match &entry.virtual_store {
                    Some(vs) => ServerZarrStore::Virtual(Arc::clone(vs)),
                    None => store,
                };
                return Ok((out_store, Arc::clone(&entry.hierarchy), entry.validator.clone()));
            }

            // Singleflight cold open / TTL revalidation per remote Zarr URL so concurrent viewport
            // requests do 1 open instead of N duplicate HEAD + metadata GETs.
            let open_lock = cache.acquire_lock(url);
            let _guard = open_lock.lock().await;

            if ttl > Duration::ZERO
                && let Some(entry) = cache.map.get(url)
                && entry.fetched_at.elapsed() < ttl
            {
                cache.touch(&entry);
                let out_store = match &entry.virtual_store {
                    Some(vs) => ServerZarrStore::Virtual(Arc::clone(vs)),
                    None => store,
                };
                let res = (out_store, Arc::clone(&entry.hierarchy), entry.validator.clone());
                drop(_guard);
                cache.release_lock(url, &open_lock);
                return Ok(res);
            }

            // Probe root metadata validator cheaply via shared CogStore HEAD (ETag / Last-Modified)
            let mut remote_validator = String::new();
            if cogzilla_zarr::is_kerchunk_json_path(base_uri) {
                if let Some(v) = io.head_uri_validator(base_uri).await {
                    remote_validator = format!("kerchunk:{v}");
                }
            } else {
                for meta_name in ["zarr.json", ".zmetadata"] {
                    if let Some(v) = io.head_uri_validator(&format!("{base_uri}/{meta_name}")).await {
                        remote_validator = format!("{meta_name}:{v}");
                        break;
                    }
                }
            }

            if !remote_validator.is_empty()
                && let Some(mut entry) = cache.map.get_mut(url)
                && entry.validator == remote_validator
            {
                entry.fetched_at = Instant::now();
                cache.touch(&entry);
                let out_store = match &entry.virtual_store {
                    Some(vs) => ServerZarrStore::Virtual(Arc::clone(vs)),
                    None => store,
                };
                let res = (out_store, Arc::clone(&entry.hierarchy), remote_validator);
                drop(_guard);
                cache.release_lock(url, &open_lock);
                return Ok(res);
            }

            let open_res = open_remote_hierarchy(&store, base_uri, io).await;
            let (hierarchy, virtual_store) = match open_res {
                Ok(pair) => pair,
                Err(ZarrError::NotAZarrStore { .. })
                    if cogzilla_zarr::icechunk::looks_like_icechunk(&store, ice_ref).await =>
                {
                    let backing_clone = store.clone();
                    drop(_guard);
                    cache.release_lock(url, &open_lock);
                    return open_icechunk_store(io, url, backing_clone, ice_ref).await;
                }
                Err(e) => {
                    drop(_guard);
                    cache.release_lock(url, &open_lock);
                    return Err(e);
                }
            };
            ZARR_METRICS.stores_opened.fetch_add(1, Ordering::Relaxed);
            let validator = if remote_validator.is_empty() {
                format!("http:gen:{}", ZARR_METRICS.stores_opened.load(Ordering::Relaxed))
            } else {
                remote_validator
            };
            let max_open = io.max_open_uris();
            let out_store = match &virtual_store {
                Some(vs) => ServerZarrStore::Virtual(Arc::clone(vs)),
                None => store,
            };
            let stamp = cache.budget.touch();
            cache.insert_and_evict(
                url.to_string(),
                CachedZarrStore {
                    hierarchy: Arc::clone(&hierarchy),
                    virtual_store,
                    validator: validator.clone(),
                    fetched_at: Instant::now(),
                    last_used: AtomicU64::new(stamp),
                },
                max_open,
            );
            drop(_guard);
            cache.release_lock(url, &open_lock);
            Ok((out_store, hierarchy, validator))
        }
    }
}

// ============================================================================
// Raster route family (#373) — all pixels flow through BandSource + cogzilla-kernel
// ============================================================================

struct TemporalPlan {
    op: TemporalOp,
    params: TemporalParams,
    time_axis: usize,
    pinned: Vec<(usize, u64)>,
    slices: Vec<TemporalSlice>,
}

struct ResolvedTemporalAxis {
    time_axis: usize,
    time_dim_name: String,
    pinned: Vec<(usize, u64)>,
    raw_slices: Vec<(usize, f64)>,
    time_labels: std::collections::HashMap<usize, Value>,
    cf_time: Option<CfTimeUnits>,
}

enum ZarrBandSelection {
    Single(Vec<(usize, u64)>),
    Temporal(TemporalPlan),
}

impl ZarrBandSelection {
    fn is_temporal(&self) -> bool {
        matches!(self, Self::Temporal(_))
    }

    fn single_band_idx(&self) -> Option<u64> {
        match self {
            Self::Single(pinned) => pinned.first().map(|&(_, idx)| idx),
            Self::Temporal(_) => None,
        }
    }
}

async fn coord_range_hint(
    store: &ServerZarrStore,
    group: &cogzilla_zarr::GroupView<'_>,
    dim: &str,
    len: u64,
    decode_times: bool,
) -> String {
    if let Some(meta) = group.array(dim)
        && meta.rank() == 1
        && len > 0
        && len <= 1_048_576
        && let Ok(vals) = read_coord_1d_values(store, &group.child_prefix(dim), meta).await
    {
        match vals {
            CoordValues::String(strs) if !strs.is_empty() => {
                return format!(
                    "[{:?}..{:?}] (len={len})",
                    strs.first().unwrap(),
                    strs.last().unwrap()
                );
            }
            CoordValues::Numeric(nums) if !nums.is_empty() => {
                let min = nums.iter().copied().fold(f64::INFINITY, f64::min);
                let max = nums.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                if decode_times
                    && !meta.is_string()
                    && let Ok(Some(cf)) = CfTimeUnits::from_meta(meta)
                {
                    return format!(
                        "[{}..{}] (len={len})",
                        cf.decode_to_iso(min),
                        cf.decode_to_iso(max)
                    );
                }
                return format!("[{min}..{max}] (len={len})");
            }
            _ => {}
        }
    }
    format!("indices [0..{}] (len={len})", len.saturating_sub(1))
}

async fn resolve_non_spatial_slices(
    store: &ServerZarrStore,
    hierarchy: &ZarrHierarchy,
    group: &cogzilla_zarr::GroupView<'_>,
    sel_var: &cogzilla_zarr::SelectedVariable<'_>,
    q: &ZarrQuery,
) -> Result<Vec<(usize, u64)>, ZarrError> {
    resolve_non_spatial_slices_parts(
        store,
        hierarchy,
        group,
        &sel_var.name,
        sel_var.meta.rank(),
        &sel_var.dims,
        &q.sel,
        q.bidx,
        q.decode_times,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn resolve_non_spatial_slices_parts(
    store: &ServerZarrStore,
    hierarchy: &ZarrHierarchy,
    group: &cogzilla_zarr::GroupView<'_>,
    var_name: &str,
    rank: usize,
    dims: &cogzilla_zarr::ArrangedDims,
    sel_params: &[String],
    bidx_0based: Option<u64>,
    decode_times: bool,
) -> Result<Vec<(usize, u64)>, ZarrError> {
    let specs = if sel_params.is_empty() {
        Vec::new()
    } else {
        parse_sel_params(sel_params)?
    };

    for spec in &specs {
        if spec.values.iter().any(|v| v.contains("..")) {
            return Err(ZarrError::InvalidSel {
                detail: "sel range syntax '..' requires ?temporal_op=...".into(),
            });
        }
    }

    let selectable: Vec<&str> = dims
        .non_spatial
        .iter()
        .filter_map(|ns| ns.name.as_deref())
        .collect();

    for spec in &specs {
        if !selectable.contains(&spec.dim.as_str()) {
            return Err(ZarrError::InvalidSelection {
                detail: format!(
                    "unknown or spatial dimension {:?} in sel (selectable non-spatial dimensions: {:?})",
                    spec.dim, selectable
                ),
            });
        }
    }

    if rank == 2 {
        return Ok(Vec::new());
    }

    let mut pinned = Vec::with_capacity(dims.non_spatial.len());
    let mut missing: Vec<(String, u64)> = Vec::new();

    for ns in &dims.non_spatial {
        let matched_spec = ns
            .name
            .as_deref()
            .and_then(|dname| specs.iter().find(|s| s.dim == dname));

        if let Some(spec) = matched_spec {
            let dim = &spec.dim;
            let (coord_meta, coord_prefix) = if let Some(cm) = group.array(dim) {
                (Some(cm), group.child_prefix(dim))
            } else if let Ok(root_g) = hierarchy.group(None)
                && let Some(cm) = root_g.array(dim)
            {
                (Some(cm), root_g.child_prefix(dim))
            } else {
                (None, String::new())
            };
            let coord_meta = coord_meta.ok_or_else(|| ZarrError::InvalidSelection {
                detail: format!(
                    "dimension {dim:?} has no 1D coordinate array; cannot resolve sel={:?}",
                    spec.values
                ),
            })?;
            let vals = read_coord_1d_values(store, &coord_prefix, coord_meta).await?;
            let cf = if decode_times && !coord_meta.is_string() {
                CfTimeUnits::from_meta(coord_meta)?
            } else {
                None
            };
            let idxs = resolve_sel_indices_values(spec, &vals, cf.as_ref())?;
            if idxs.len() > 1 {
                return Err(ZarrError::InvalidSelection {
                    detail: format!(
                        "dimension {dim:?} matched {} slices via sel=; single-band raster route requires a single pinned value",
                        idxs.len()
                    ),
                });
            }
            pinned.push((ns.axis, idxs[0] as u64));
        } else if rank == 3 {
            pinned.push((ns.axis, bidx_0based.unwrap_or(0)));
        } else if ns.len == 1 {
            pinned.push((ns.axis, 0));
        } else {
            let label = ns
                .name
                .clone()
                .unwrap_or_else(|| format!("axis_{}", ns.axis));
            missing.push((label, ns.len));
        }
    }

    if !missing.is_empty() {
        let mut parts = Vec::with_capacity(missing.len());
        for (dim, len) in &missing {
            let range = coord_range_hint(store, group, dim, *len, decode_times).await;
            parts.push(format!("{dim} {range}"));
        }
        return Err(ZarrError::InvalidSelection {
            detail: format!(
                "{}D variable {:?} requires ?sel= pinning for all non-spatial dimensions; missing: {}",
                rank,
                var_name,
                parts.join(", ")
            ),
        });
    }

    Ok(pinned)
}

fn find_coord_meta<'a>(
    hierarchy: &'a ZarrHierarchy,
    group: &'a cogzilla_zarr::GroupView<'a>,
    dim_name: &str,
) -> (Option<&'a cogzilla_zarr::ArrayMeta>, String) {
    if let Some(cm) = group.array(dim_name) {
        (Some(cm), group.child_prefix(dim_name))
    } else if let Ok(root_g) = hierarchy.group(None)
        && let Some(cm) = root_g.array(dim_name)
    {
        (Some(cm), root_g.child_prefix(dim_name))
    } else {
        (None, String::new())
    }
}

async fn resolve_temporal_axis_and_slices(
    store: &ServerZarrStore,
    hierarchy: &ZarrHierarchy,
    group: &cogzilla_zarr::GroupView<'_>,
    sel_var: &cogzilla_zarr::SelectedVariable<'_>,
    q: &ZarrQuery,
    require_numeric_time: bool,
) -> Result<ResolvedTemporalAxis, ZarrError> {
    if sel_var.meta.rank() < 3 || sel_var.dims.non_spatial.is_empty() {
        return Err(ZarrError::InvalidSelection {
            detail: format!(
                "temporal selection requires at least a 3-D array with a temporal/extra dimension, got {}D",
                sel_var.meta.rank()
            ),
        });
    }
    let specs = if q.sel.is_empty() {
        Vec::new()
    } else {
        parse_sel_params(&q.sel)?
    };
    let selectable: Vec<&str> = sel_var
        .dims
        .non_spatial
        .iter()
        .filter_map(|ns| ns.name.as_deref())
        .collect();
    for spec in &specs {
        if !selectable.contains(&spec.dim.as_str()) {
            return Err(ZarrError::InvalidSelection {
                detail: format!(
                    "unknown or spatial dimension {:?} in sel (selectable non-spatial dimensions: {:?})",
                    spec.dim, selectable
                ),
            });
        }
    }

    // Identify the single unpinned temporal axis for 3-D and N-D (`rank >= 3`) arrays.
    let time_axis = if sel_var.dims.non_spatial.len() == 1 {
        sel_var.dims.non_spatial[0].axis
    } else {
        let mut range_or_multi_axes = Vec::new();
        for ns in &sel_var.dims.non_spatial {
            if let Some(name) = ns.name.as_deref()
                && let Some(spec) = specs.iter().find(|s| s.dim == name)
                && (spec.values.iter().any(|v| v.contains("..")) || spec.values.len() > 1)
            {
                range_or_multi_axes.push(ns.axis);
            }
        }
        if range_or_multi_axes.len() > 1 {
            return Err(ZarrError::InvalidSelection {
                detail: "temporal selection can only vary along a single non-spatial dimension".into(),
            });
        }
        if let Some(&ax) = range_or_multi_axes.first() {
            ax
        } else {
            let is_time_name = |n: Option<&str>| {
                n.is_some_and(|s| matches!(s.to_ascii_lowercase().as_str(), "time" | "t"))
            };
            let unpinned_time = sel_var.dims.non_spatial.iter().find(|ns| {
                is_time_name(ns.name.as_deref())
                    && ns
                        .name
                        .as_deref()
                        .is_none_or(|n| !specs.iter().any(|s| s.dim == n))
            });
            let unpinned_multi = sel_var.dims.non_spatial.iter().find(|ns| {
                ns.len > 1
                    && ns
                        .name
                        .as_deref()
                        .is_none_or(|n| !specs.iter().any(|s| s.dim == n))
            });
            let named_time = sel_var
                .dims
                .non_spatial
                .iter()
                .find(|ns| is_time_name(ns.name.as_deref()));
            unpinned_time
                .or(unpinned_multi)
                .or(named_time)
                .unwrap_or(&sel_var.dims.non_spatial[0])
                .axis
        }
    };

    let time_ns = sel_var
        .dims
        .non_spatial
        .iter()
        .find(|ns| ns.axis == time_axis)
        .expect("resolved time_axis in non_spatial");
    let time_dim_name = time_ns
        .name
        .clone()
        .unwrap_or_else(|| format!("axis_{time_axis}"));
    let depth = sel_var.meta.shape[time_axis] as usize;
    if depth == 0 {
        return Err(ZarrError::InvalidSelection {
            detail: format!("temporal dimension {time_dim_name:?} has length 0"),
        });
    }

    // Pin all non-temporal, non-spatial dimensions.
    let mut pinned = Vec::with_capacity(sel_var.dims.non_spatial.len().saturating_sub(1));
    let mut missing: Vec<(String, u64)> = Vec::new();
    for ns in &sel_var.dims.non_spatial {
        if ns.axis == time_axis {
            continue;
        }
        let matched_spec = ns
            .name
            .as_deref()
            .and_then(|dname| specs.iter().find(|s| s.dim == dname));
        if let Some(spec) = matched_spec {
            let dim = &spec.dim;
            let (coord_meta, coord_prefix) = find_coord_meta(hierarchy, group, dim);
            let coord_meta = coord_meta.ok_or_else(|| ZarrError::InvalidSelection {
                detail: format!(
                    "dimension {dim:?} has no 1D coordinate array; cannot resolve sel={:?}",
                    spec.values
                ),
            })?;
            let vals = read_coord_1d_values(store, &coord_prefix, coord_meta).await?;
            let cf = if q.decode_times && !coord_meta.is_string() {
                CfTimeUnits::from_meta(coord_meta)?
            } else {
                None
            };
            let idxs = resolve_sel_indices_values(spec, &vals, cf.as_ref())?;
            if idxs.len() > 1 {
                return Err(ZarrError::InvalidSelection {
                    detail: format!(
                        "dimension {dim:?} matched {} slices via sel=; non-temporal dimensions require a single pinned value",
                        idxs.len()
                    ),
                });
            }
            pinned.push((ns.axis, idxs[0] as u64));
        } else if ns.len == 1 {
            pinned.push((ns.axis, 0));
        } else {
            let label = ns
                .name
                .clone()
                .unwrap_or_else(|| format!("axis_{}", ns.axis));
            missing.push((label, ns.len));
        }
    }
    if !missing.is_empty() {
        let mut parts = Vec::with_capacity(missing.len());
        for (dim, len) in &missing {
            let range = coord_range_hint(store, group, dim, *len, q.decode_times).await;
            parts.push(format!("{dim} {range}"));
        }
        return Err(ZarrError::InvalidSelection {
            detail: format!(
                "{}D variable {:?} requires ?sel= pinning for all non-temporal dimensions; missing: {}",
                sel_var.meta.rank(),
                sel_var.name,
                parts.join(", ")
            ),
        });
    }

    let matching_spec = specs.iter().find(|spec| {
        time_ns.name.as_deref() == Some(spec.dim.as_str())
            || (time_ns.name.is_none() && specs.len() == 1)
    });
    let (coord_meta, coord_prefix) = match time_ns.name.as_deref() {
        Some(name) => find_coord_meta(hierarchy, group, name),
        None => (None, String::new()),
    };

    let mut time_labels = std::collections::HashMap::new();
    let (raw_slices, cf_time) = if let Some(cm) = coord_meta {
        let vals = read_coord_1d_values(store, &coord_prefix, cm).await?;
        match vals {
            CoordValues::Numeric(nums) => {
                let cf = if q.decode_times {
                    CfTimeUnits::from_meta(cm)?
                } else {
                    None
                };
                let pairs: Vec<(usize, f64)> = if let Some(spec) = matching_spec {
                    if spec.values.iter().any(|v| v.contains("..")) {
                        resolve_sel_range_indices(spec, &nums, cf.as_ref())?
                    } else {
                        let idxs = resolve_sel_indices(spec, &nums, cf.as_ref())?;
                        idxs.into_iter().map(|i| (i, nums[i])).collect()
                    }
                } else {
                    nums.iter().copied().enumerate().collect()
                };
                for &(idx, val) in &pairs {
                    let lbl = match &cf {
                        Some(cft) => json!(cft.decode_to_iso(val)),
                        None => json!(val),
                    };
                    time_labels.insert(idx, lbl);
                }
                (pairs, cf)
            }
            CoordValues::String(strs) => {
                if require_numeric_time {
                    return Err(ZarrError::InvalidSelection {
                        detail: format!(
                            "temporal_op requires a numeric or CF time axis, got string coordinate {:?}",
                            time_dim_name
                        ),
                    });
                }
                let idxs = if let Some(spec) = matching_spec {
                    if spec.values.iter().any(|v| v.contains("..")) {
                        return Err(ZarrError::InvalidSel {
                            detail: format!(
                                "range '..' is not supported on string coordinate {:?}",
                                time_dim_name
                            ),
                        });
                    }
                    resolve_sel_indices_values(spec, &CoordValues::String(strs.clone()), None)?
                } else {
                    (0..strs.len()).collect()
                };
                let pairs: Vec<(usize, f64)> = idxs
                    .into_iter()
                    .enumerate()
                    .map(|(rank, idx)| {
                        time_labels.insert(idx, json!(strs[idx]));
                        (idx, rank as f64)
                    })
                    .collect();
                (pairs, None)
            }
        }
    } else {
        if let Some(spec) = matching_spec {
            return Err(ZarrError::InvalidSelection {
                detail: format!(
                    "dimension {:?} has no 1D coordinate array; cannot resolve sel={:?}",
                    time_dim_name, spec.values
                ),
            });
        }
        let pairs: Vec<(usize, f64)> = (0..depth)
            .map(|i| {
                time_labels.insert(i, json!(i));
                (i, i as f64)
            })
            .collect();
        (pairs, None)
    };

    Ok(ResolvedTemporalAxis {
        time_axis,
        time_dim_name,
        pinned,
        raw_slices,
        time_labels,
        cf_time,
    })
}

async fn resolve_zarr_selection(
    store: &ServerZarrStore,
    hierarchy: &ZarrHierarchy,
    group: &cogzilla_zarr::GroupView<'_>,
    sel_var: &cogzilla_zarr::SelectedVariable<'_>,
    q: &ZarrQuery,
) -> Result<ZarrBandSelection, ZarrError> {
    let parsed_op = q
        .temporal_op
        .as_deref()
        .map(parse_temporal_op)
        .transpose()?;
    let parsed_unit = q
        .trend_unit
        .as_deref()
        .map(cogzilla_zarr::TrendUnit::parse)
        .transpose()?;

    let Some(op) = parsed_op else {
        if parsed_unit.is_some() {
            return Err(ZarrError::InvalidSelection {
                detail: "parameter 'trend_unit' requires ?temporal_op=...".into(),
            });
        }
        let pinned = resolve_non_spatial_slices(store, hierarchy, group, sel_var, q).await?;
        return Ok(ZarrBandSelection::Single(pinned));
    };

    let resolved =
        resolve_temporal_axis_and_slices(store, hierarchy, group, sel_var, q, true).await?;
    let unit = resolve_trend_unit(parsed_unit, resolved.cf_time.as_ref())?;
    let harmonic_omega = if op.is_harmonic() {
        Some(harmonic_angular_freq(unit, resolved.cf_time.as_ref())?)
    } else {
        None
    };
    let params = TemporalParams {
        threshold: q.threshold_explicit,
        max_theil_sen_slices: MAX_THEIL_SEN_SLICES,
        harmonic_omega,
    };
    params.validate_for_op(op, resolved.raw_slices.len())?;

    let slices = normalize_temporal_slices(&resolved.raw_slices, unit, resolved.cf_time.as_ref())?;
    Ok(ZarrBandSelection::Temporal(TemporalPlan {
        op,
        params,
        time_axis: resolved.time_axis,
        pinned: resolved.pinned,
        slices,
    }))
}

#[allow(clippy::too_many_arguments)]
async fn read_zarr_window_for_query(
    store: &ServerZarrStore,
    sel_var: &cogzilla_zarr::SelectedVariable<'_>,
    selection: &ZarrBandSelection,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    max_concurrency: usize,
    caps: &ZarrCaps,
    q: &ZarrQuery,
    gpu: Option<&dyn TemporalCubeGpu>,
) -> Result<ZarrWindowBlocks, ZarrError> {
    let wb = match selection {
        ZarrBandSelection::Single(pinned) => {
            read_chunk_window_with_slices_and_caps(
                store,
                &sel_var.store_prefix,
                sel_var.meta,
                &sel_var.dims,
                pinned,
                x0,
                y0,
                x1,
                y1,
                max_concurrency,
                caps,
            )
            .await?
        }
        ZarrBandSelection::Temporal(plan) => {
            read_temporal_window_nd_with_caps_and_gpu(
                store,
                &sel_var.store_prefix,
                sel_var.meta,
                &sel_var.dims,
                plan.time_axis,
                &plan.pinned,
                plan.op,
                &plan.params,
                &plan.slices,
                x0,
                y0,
                x1,
                y1,
                max_concurrency,
                caps,
                effective_zarr_nodata(sel_var.meta.dtype, q.nodata).map(f64::from),
                q.unscale,
                gpu,
            )
            .await?
        }
    };
    record_window_metrics(&wb);
    Ok(wb)
}

fn effective_zarr_nodata(dtype: SampleType, nodata: Option<f32>) -> Option<f32> {
    nodata.map(|nd| {
        if dtype == SampleType::Float16 && !nd.is_nan() {
            cogzilla_codec::quantize_f16_nodata(nd)
        } else {
            nd
        }
    })
}

fn zarr_wide_f64_dtype(
    meta: &cogzilla_zarr::ArrayMeta,
    q: &ZarrQuery,
    selection: &ZarrBandSelection,
) -> Option<SampleType> {
    if meta.dtype.needs_f64()
        && !selection.is_temporal()
        && q.expression.is_none()
        && q.algorithm.is_none()
        && q.color_formula.is_none()
        && q.custom_colormap_json.is_none()
    {
        Some(if q.unscale && meta.scale_offset().is_some() {
            SampleType::Float64
        } else {
            meta.dtype
        })
    } else {
        None
    }
}

fn encode_zarr_f64_plane(
    vals: &[f64],
    out_w: u32,
    out_h: u32,
    dst_bounds: [f64; 4],
    dst_epsg: u16,
    out_dtype: SampleType,
    return_mask: bool,
    tiff_options: crate::geotiff::GeoTiffWriteOptions,
    fmt: OutputFormat,
) -> Bytes {
    match fmt {
        OutputFormat::Npy => encode_npy_typed_f64(
            vals,
            1,
            out_h as usize,
            out_w as usize,
            out_dtype,
            None,
            return_mask,
        ),
        OutputFormat::RawF32 => crate::geotiff::write_geotiff_typed_f64_with_options(
            vals,
            1,
            out_w,
            out_h,
            out_dtype,
            dst_bounds,
            dst_epsg,
            return_mask,
            tiff_options,
        ),
        _ => unreachable!("encode_zarr_f64_plane only supports Npy and RawF32 GeoTIFF"),
    }
}

fn configure_band_source<'a>(
    wb: &'a ZarrWindowBlocks,
    refs: &'a [Option<&'a cogzilla_codec::DecodedBand>],
    dtype: SampleType,
    q: &ZarrQuery,
    selection: &ZarrBandSelection,
) -> cogzilla_kernel::BandSource<'a> {
    let mut src = wb.as_band_source(refs);
    if !q.unscale || selection.is_temporal() {
        src.scale_offset = None;
    }
    if !selection.is_temporal()
        && let Some(nd) = effective_zarr_nodata(dtype, q.nodata)
    {
        src = src.with_nodata_override(Some(nd));
    }
    src
}

fn crs_is_separable_axis(crs: &CrsModel) -> bool {
    matches!(
        crs,
        CrsModel::Geographic
            | CrsModel::Epsg3857
            | CrsModel::WorldMercator
            | CrsModel::CylindricalEqualArea(_)
    )
}

fn crs_models_exact_same(
    dst_crs: &CrsModel,
    dst_epsg: Option<u16>,
    src_crs: &CrsModel,
    src_epsg: Option<u16>,
) -> bool {
    std::ptr::eq(dst_crs, src_crs)
        || (dst_epsg.is_some() && dst_epsg == src_epsg)
        || (matches!(dst_crs, CrsModel::Epsg3857) && matches!(src_crs, CrsModel::Epsg3857))
        || (dst_crs.is_wgs84_degrees() && src_crs.is_wgs84_degrees())
}

enum ZarrRectCoords {
    Separable {
        u_cols: Vec<f32>,
        v_rows: Vec<f32>,
    },
    SeparableMasked {
        u_cols: Vec<f32>,
        v_rows: Vec<f32>,
        mask_bits: Vec<u32>,
    },
    Exact2D {
        u_map: Vec<f32>,
        v_map: Vec<f32>,
    },
}

impl ZarrRectCoords {
    fn sample_plane_cpu(
        &self,
        src: &cogzilla_kernel::BandSource<'_>,
        grid_w: usize,
        grid_h: usize,
        mode: ResampleMode,
    ) -> Vec<f32> {
        let n_px = grid_w * grid_h;
        let mut plane = vec![f32::NAN; n_px];
        match self {
            Self::Separable { u_cols, v_rows } => {
                for py in 0..grid_h {
                    let v = v_rows[py];
                    if !v.is_finite() {
                        continue;
                    }
                    let row_off = py * grid_w;
                    for px in 0..grid_w {
                        let u = u_cols[px];
                        if u.is_finite() {
                            plane[row_off + px] = sample_general(src, u, v, mode);
                        }
                    }
                }
            }
            Self::SeparableMasked {
                u_cols,
                v_rows,
                mask_bits,
            } => {
                for py in 0..grid_h {
                    let v = v_rows[py];
                    if !v.is_finite() {
                        continue;
                    }
                    let row_off = py * grid_w;
                    for px in 0..grid_w {
                        let idx = row_off + px;
                        if (mask_bits[idx >> 5] >> (idx & 31)) & 1 == 0 {
                            continue;
                        }
                        let u = u_cols[px];
                        if u.is_finite() {
                            plane[idx] = sample_general(src, u, v, mode);
                        }
                    }
                }
            }
            Self::Exact2D { u_map, v_map } => {
                for i in 0..n_px {
                    let u = u_map[i];
                    let v = v_map[i];
                    if u.is_finite() && v.is_finite() {
                        plane[i] = sample_general(src, u, v, mode);
                    }
                }
            }
        }
        plane
    }

    fn as_bbox_coord_source(&self, dst_w: usize, dst_h: usize) -> crate::gpu_backend::BboxCoordSource<'_> {
        match self {
            Self::Separable { u_cols, v_rows } => crate::gpu_backend::BboxCoordSource::Separable {
                u: u_cols,
                v: v_rows,
            },
            Self::SeparableMasked {
                u_cols,
                v_rows,
                mask_bits,
            } => crate::gpu_backend::BboxCoordSource::SeparableMasked {
                u: u_cols,
                v: v_rows,
                mask_bits,
            },
            Self::Exact2D { u_map, v_map } => crate::gpu_backend::BboxCoordSource::Exact2D {
                dst_w,
                dst_h,
                u_map,
                v_map,
            },
        }
    }

    fn sample_plane_cpu_f64(
        &self,
        src: &cogzilla_kernel::BandSource<'_>,
        grid_w: usize,
        grid_h: usize,
        mode: ResampleMode,
    ) -> Vec<f64> {
        let n_px = grid_w * grid_h;
        let mut plane = vec![f64::NAN; n_px];
        match self {
            Self::Separable { u_cols, v_rows } => {
                for py in 0..grid_h {
                    let v = v_rows[py];
                    if !v.is_finite() {
                        continue;
                    }
                    let row_off = py * grid_w;
                    for px in 0..grid_w {
                        let u = u_cols[px];
                        if u.is_finite() {
                            plane[row_off + px] = sample_f64_general(src, u as f64, v as f64, mode);
                        }
                    }
                }
            }
            Self::SeparableMasked {
                u_cols,
                v_rows,
                mask_bits,
            } => {
                for py in 0..grid_h {
                    let v = v_rows[py];
                    if !v.is_finite() {
                        continue;
                    }
                    let row_off = py * grid_w;
                    for px in 0..grid_w {
                        let idx = row_off + px;
                        if (mask_bits[idx >> 5] >> (idx & 31)) & 1 == 0 {
                            continue;
                        }
                        let u = u_cols[px];
                        if u.is_finite() {
                            plane[idx] = sample_f64_general(src, u as f64, v as f64, mode);
                        }
                    }
                }
            }
            Self::Exact2D { u_map, v_map } => {
                for i in 0..n_px {
                    let u = u_map[i];
                    let v = v_map[i];
                    if u.is_finite() && v.is_finite() {
                        plane[i] = sample_f64_general(src, u as f64, v as f64, mode);
                    }
                }
            }
        }
        plane
    }
}

struct BuiltZarrRectCoords {
    coords: ZarrRectCoords,
    grid_w: usize,
    grid_h: usize,
    wx0: u32,
    wy0: u32,
    wx1: u32,
    wy1: u32,
    lon_wrap_shift: bool,
}

fn pack_polygon_center_mask_bits(
    pm: &crate::stats::PolygonMask,
    dst_crs: &CrsModel,
    dst_bounds: [f64; 4],
    out_w: usize,
    out_h: usize,
) -> (Vec<u32>, usize) {
    let n_px = out_w * out_h;
    let [min_x, min_y, max_x, max_y] = dst_bounds;
    let step_x = (max_x - min_x) / (out_w.max(1) as f64);
    let step_y = (max_y - min_y) / (out_h.max(1) as f64);
    let mut words = vec![0u32; n_px.div_ceil(32)];
    let mut covered = 0usize;
    for py in 0..out_h {
        let dy = max_y - (py as f64 + 0.5) * step_y;
        let row_off = py * out_w;
        for px in 0..out_w {
            let dx = min_x + (px as f64 + 0.5) * step_x;
            let (lon, lat) = dst_crs.to_lonlat_deg(dx, dy);
            if lon.is_finite() && lat.is_finite() && pm.contains(lon, lat) {
                let idx = row_off + px;
                words[idx >> 5] |= 1u32 << (idx & 31);
                covered += 1;
            }
        }
    }
    (words, covered)
}

#[allow(clippy::too_many_arguments)]
fn build_zarr_rect_coords(
    dst_crs: &CrsModel,
    dst_epsg: Option<u16>,
    dst_bounds: [f64; 4],
    geo: &ZarrGeo,
    ifd_w: u32,
    ifd_h: u32,
    out_w: u32,
    out_h: u32,
    halo: usize,
    poly_mask: Option<&crate::stats::PolygonMask>,
    mask_mode_all_touched: bool,
) -> Result<Option<BuiltZarrRectCoords>, ZarrError> {
    let crs_to_pixel = geo.affine.invert().ok_or_else(|| ZarrError::IrregularGrid {
        dim: geo.x_dim.clone(),
        index: 0,
        detail: "singular affine transform".into(),
    })?;
    let [min_x, min_y, max_x, max_y] = dst_bounds;
    let step_x = (max_x - min_x) / (out_w.max(1) as f64);
    let step_y = (max_y - min_y) / (out_h.max(1) as f64);
    let exact_same = crs_models_exact_same(dst_crs, dst_epsg, &geo.crs.model, geo.crs.epsg);
    let min_lon_360 = geo.crs.model.geographic_0_360_min_lon(&geo.affine, ifd_w);
    let fw = ifd_w as f32;
    let fh = ifd_h as f32;
    let pad = 2u32;

    if halo == 0
        && crs_to_pixel.is_axis_aligned()
        && (exact_same || (crs_is_separable_axis(dst_crs) && crs_is_separable_axis(&geo.crs.model)))
    {
        let w = out_w as usize;
        let h = out_h as usize;
        let mut u_cols = vec![f32::NAN; w];
        let mut v_rows = vec![f32::NAN; h];
        let mut min_u = f32::INFINITY;
        let mut max_u = f32::NEG_INFINITY;
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        let mut any_u = false;
        let mut any_v = false;
        let (origin_x, origin_y) = match dst_crs {
            CrsModel::CylindricalEqualArea(cea) => (cea.false_easting, cea.false_northing),
            _ => (0.0, 0.0),
        };
        let mut wrapped = false;

        for (px, slot) in u_cols.iter_mut().enumerate() {
            let dx = min_x + (px as f64 + 0.5) * step_x;
            let mut sx = if exact_same {
                dx
            } else if matches!(dst_crs, CrsModel::Geographic) {
                let lon = if dx > 180.0 { dx - 360.0 } else { dx };
                geo.crs.model.from_lonlat_deg(lon, 0.0).0
            } else if matches!(dst_crs, CrsModel::Epsg3857) {
                geo.crs.model.from_3857(dx, origin_y).0
            } else {
                let (lon, _) = dst_crs.to_lonlat_deg(dx, origin_y);
                if lon.is_finite() {
                    geo.crs.model.from_lonlat_deg(lon, 0.0).0
                } else {
                    f64::NAN
                }
            };
            if let Some(min_lon) = min_lon_360
                && sx.is_finite()
                && sx < min_lon
            {
                sx += 360.0;
                wrapped = true;
            }
            if sx.is_finite() {
                let uu = (crs_to_pixel.a * sx + crs_to_pixel.c - 0.5) as f32;
                *slot = uu;
                if uu >= -1.0 && uu <= fw {
                    any_u = true;
                    min_u = min_u.min(uu);
                    max_u = max_u.max(uu);
                }
            }
        }
        for (py, slot) in v_rows.iter_mut().enumerate() {
            let dy = max_y - (py as f64 + 0.5) * step_y;
            let sy = if exact_same {
                dy
            } else if matches!(dst_crs, CrsModel::Geographic) {
                geo.crs.model.from_lonlat_deg(0.0, dy).1
            } else if matches!(dst_crs, CrsModel::Epsg3857) {
                geo.crs.model.from_3857(origin_x, dy).1
            } else {
                let (_, lat) = dst_crs.to_lonlat_deg(origin_x, dy);
                if lat.is_finite() {
                    geo.crs.model.from_lonlat_deg(0.0, lat).1
                } else {
                    f64::NAN
                }
            };
            if sy.is_finite() {
                let vv = (crs_to_pixel.e * sy + crs_to_pixel.f - 0.5) as f32;
                *slot = vv;
                if vv >= -1.0 && vv <= fh {
                    any_v = true;
                    min_v = min_v.min(vv);
                    max_v = max_v.max(vv);
                }
            }
        }
        if !any_u || !any_v {
            return Ok(None);
        }
        let wx0 = (min_u.floor().max(0.0) as u32).saturating_sub(pad);
        let wy0 = (min_v.floor().max(0.0) as u32).saturating_sub(pad);
        let wx1 = ((max_u.ceil().max(0.0) as u32) + 1 + pad).min(ifd_w);
        let wy1 = ((max_v.ceil().max(0.0) as u32) + 1 + pad).min(ifd_h);

        let coords = if let Some(pm) = poly_mask {
            let (mask_bits, covered) = if mask_mode_all_touched {
                pm.rasterize_all_touched_bits(w, h, dst_bounds, dst_crs)
            } else {
                pack_polygon_center_mask_bits(pm, dst_crs, dst_bounds, w, h)
            };
            if !mask_mode_all_touched && covered == 0 {
                return Ok(None);
            }
            ZarrRectCoords::SeparableMasked {
                u_cols,
                v_rows,
                mask_bits,
            }
        } else {
            ZarrRectCoords::Separable { u_cols, v_rows }
        };

        return Ok(Some(BuiltZarrRectCoords {
            coords,
            grid_w: w,
            grid_h: h,
            wx0,
            wy0,
            wx1,
            wy1,
            lon_wrap_shift: wrapped || min_lon_360.is_some(),
        }));
    }

    let grid_w = (out_w as usize) + 2 * halo;
    let grid_h = (out_h as usize) + 2 * halo;
    let n_px = grid_w * grid_h;
    let mut u_map = vec![f32::NAN; n_px];
    let mut v_map = vec![f32::NAN; n_px];
    let mut min_u = f32::INFINITY;
    let mut max_u = f32::NEG_INFINITY;
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    let mut any_in = false;
    let mut wrapped = false;

    for py_g in 0..grid_h {
        let py_s = py_g as isize - halo as isize;
        let dy = max_y - (py_s as f64 + 0.5) * step_y;
        let row_off = py_g * grid_w;
        let row_in_interior = py_g >= halo && py_g < halo + (out_h as usize);
        for px_g in 0..grid_w {
            let px_s = px_g as isize - halo as isize;
            let dx = min_x + (px_s as f64 + 0.5) * step_x;
            let (mut sx, sy) = if exact_same {
                (dx, dy)
            } else {
                let (lon, lat) = dst_crs.to_lonlat_deg(dx, dy);
                if !lon.is_finite() || !lat.is_finite() {
                    continue;
                }
                if !mask_mode_all_touched
                    && let Some(pm) = poly_mask
                    && !pm.contains(lon, lat)
                {
                    continue;
                }
                geo.crs.model.from_lonlat_deg(lon, lat)
            };
            if exact_same && !mask_mode_all_touched && let Some(pm) = poly_mask {
                let (lon, lat) = dst_crs.to_lonlat_deg(dx, dy);
                if !lon.is_finite() || !lat.is_finite() || !pm.contains(lon, lat) {
                    continue;
                }
            }
            if let Some(min_lon) = min_lon_360
                && sx.is_finite()
                && sx < min_lon
            {
                sx += 360.0;
                wrapped = true;
            }
            if sx.is_finite() && sy.is_finite() {
                let (col, row) = crs_to_pixel.forward(sx, sy);
                let uu = (col - 0.5) as f32;
                let vv = (row - 0.5) as f32;
                u_map[row_off + px_g] = uu;
                v_map[row_off + px_g] = vv;
                if uu >= -1.0 && uu <= fw && vv >= -1.0 && vv <= fh {
                    if row_in_interior && px_g >= halo && px_g < halo + (out_w as usize) {
                        any_in = true;
                    }
                    min_u = min_u.min(uu);
                    max_u = max_u.max(uu);
                    min_v = min_v.min(vv);
                    max_v = max_v.max(vv);
                }
            }
        }
    }
    if !any_in {
        return Ok(None);
    }
    if mask_mode_all_touched
        && halo == 0
        && let Some(pm) = poly_mask
    {
        let keep = pm.rasterize_all_touched(grid_w, grid_h, dst_bounds, dst_crs);
        for (i, &k) in keep.iter().enumerate() {
            if !k {
                u_map[i] = f32::NAN;
                v_map[i] = f32::NAN;
            }
        }
    }

    let wx0 = (min_u.floor().max(0.0) as u32).saturating_sub(pad);
    let wy0 = (min_v.floor().max(0.0) as u32).saturating_sub(pad);
    let wx1 = ((max_u.ceil().max(0.0) as u32) + 1 + pad).min(ifd_w);
    let wy1 = ((max_v.ceil().max(0.0) as u32) + 1 + pad).min(ifd_h);

    Ok(Some(BuiltZarrRectCoords {
        coords: ZarrRectCoords::Exact2D { u_map, v_map },
        grid_w,
        grid_h,
        wx0,
        wy0,
        wx1,
        wy1,
        lon_wrap_shift: wrapped || min_lon_360.is_some(),
    }))
}

/// Build an exact `CoordPlan<N>` from any TMS bounds `[minx, miny, maxx, maxy]` in `dst_crs` into
/// the Zarr array's pixel grid (`geo.crs.model` + `geo.affine`).
fn build_general_tile_plan<const N: usize>(
    dst_crs: &CrsModel,
    dst_epsg: u16,
    dst_bounds: [f64; 4],
    geo: &ZarrGeo,
    ifd_w: u32,
    ifd_h: u32,
) -> Option<CoordPlan<N>> {
    let built = build_zarr_rect_coords(
        dst_crs,
        Some(dst_epsg),
        dst_bounds,
        geo,
        ifd_w,
        ifd_h,
        N as u32,
        N as u32,
        0,
        None,
        false,
    )
    .ok()??;
    match built.coords {
        ZarrRectCoords::Separable { u_cols, v_rows } => {
            let mut min_u = f32::INFINITY;
            let mut max_u = f32::NEG_INFINITY;
            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            let fw = ifd_w as f32;
            let fh = ifd_h as f32;
            for &uu in &u_cols {
                if uu.is_finite() && uu >= -1.0 && uu <= fw {
                    min_u = min_u.min(uu);
                    max_u = max_u.max(uu);
                }
            }
            for &vv in &v_rows {
                if vv.is_finite() && vv >= -1.0 && vv <= fh {
                    min_v = min_v.min(vv);
                    max_v = max_v.max(vv);
                }
            }
            let u: Box<[f32; N]> = u_cols.into_boxed_slice().try_into().ok()?;
            let v: Box<[f32; N]> = v_rows.into_boxed_slice().try_into().ok()?;
            let src_min_col = (min_u.floor() as i32).max(0);
            let src_max_col = (max_u.floor() as i32).saturating_add(1).min(ifd_w as i32 - 1);
            let src_min_row = (min_v.floor() as i32).max(0);
            let src_max_row = (max_v.floor() as i32).saturating_add(1).min(ifd_h as i32 - 1);
            if src_min_col > src_max_col || src_min_row > src_max_row {
                return None;
            }
            Some(CoordPlan::Separable1D {
                u,
                v,
                src_min_col,
                src_max_col,
                src_min_row,
                src_max_row,
                all_in_bounds: false,
            })
        }
        ZarrRectCoords::Exact2D { u_map, v_map } => {
            let mut min_u = f32::INFINITY;
            let mut max_u = f32::NEG_INFINITY;
            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            let fw = ifd_w as f32;
            let fh = ifd_h as f32;
            for (&uu, &vv) in u_map.iter().zip(v_map.iter()) {
                if uu.is_finite() && vv.is_finite() && uu >= -1.0 && uu <= fw && vv >= -1.0 && vv <= fh {
                    min_u = min_u.min(uu);
                    max_u = max_u.max(uu);
                    min_v = min_v.min(vv);
                    max_v = max_v.max(vv);
                }
            }
            let src_min_col = (min_u.floor() as i32).max(0);
            let src_max_col = (max_u.floor() as i32).saturating_add(1).min(ifd_w as i32 - 1);
            let src_min_row = (min_v.floor() as i32).max(0);
            let src_max_row = (max_v.floor() as i32).saturating_add(1).min(ifd_h as i32 - 1);
            if src_min_col > src_max_col || src_min_row > src_max_row {
                return None;
            }
            Some(CoordPlan::Exact2D {
                u: u_map.into_boxed_slice(),
                v: v_map.into_boxed_slice(),
                src_min_col,
                src_max_col,
                src_min_row,
                src_max_row,
                all_in_bounds: false,
            })
        }
        ZarrRectCoords::SeparableMasked { .. } => None,
    }
}

/// Compute the ground-resolution downsampling ratio (`tile_res_in_src_units / base_res`)
/// for multiscale Zarr overview selection, properly projecting a 1-pixel step from `dst_crs`
/// into `base_crs` so cross-CRS requests (e.g. `WebMercatorQuad` meters over `EPSG:4326`
/// degrees) do not compare meters against degrees.
fn multiscale_downsample_factor(
    dst_crs: &CrsModel,
    tile_bounds: [f64; 4],
    tile_size: u32,
    base_crs: &CrsModel,
    base_res: f64,
) -> f64 {
    if !base_res.is_finite() || base_res <= 0.0 {
        return 1.0;
    }
    let denom = tile_size.max(1) as f64;
    let step_x = (tile_bounds[2] - tile_bounds[0]).abs() / denom;
    let step_y = (tile_bounds[3] - tile_bounds[1]).abs() / denom;
    let same_crs = (matches!(dst_crs, CrsModel::Epsg3857)
        && matches!(base_crs, CrsModel::Epsg3857))
        || (dst_crs.is_wgs84_degrees() && base_crs.is_wgs84_degrees());
    if same_crs {
        return step_x.min(step_y) / base_res;
    }
    let cx = 0.5 * (tile_bounds[0] + tile_bounds[2]);
    let cy = 0.5 * (tile_bounds[1] + tile_bounds[3]);
    let project = |dx: f64, dy: f64| -> Option<(f64, f64)> {
        let (lon, lat) = dst_crs.to_lonlat_deg(dx, dy);
        if !lon.is_finite() || !lat.is_finite() {
            return None;
        }
        let (sx, sy) = base_crs.from_lonlat_deg(lon, lat);
        (sx.is_finite() && sy.is_finite()).then_some((sx, sy))
    };
    if let (Some((x0, y0)), Some((x1, y1)), Some((x2, y2))) = (
        project(cx, cy),
        project(cx + step_x, cy),
        project(cx, cy + step_y),
    ) {
        let is_geo = base_crs.is_geographic();
        let wrap_dx = |d: f64| {
            if is_geo && d.abs() > 180.0 {
                d - 360.0 * d.signum()
            } else {
                d
            }
        };
        let rx = wrap_dx(x1 - x0).hypot(y1 - y0);
        let ry = wrap_dx(x2 - x0).hypot(y2 - y0);
        let tile_res_src = rx.min(ry);
        if tile_res_src.is_finite() && tile_res_src > 0.0 {
            return tile_res_src / base_res;
        }
    }
    // Degenerate projection (e.g. pole): stay on the finest level rather than over-downsampling.
    1.0
}

#[allow(clippy::too_many_arguments)]
async fn handle_tile(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    path: &str,
    tms_id: &str,
    zs: &str,
    xs: &str,
    ys: &str,
    raw_query: &str,
    if_none_match: Option<&str>,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let tms = require_tms(tms_id)?;
    let (Some(z), Some(x), Some((y, scale_opt, ext_opt))) =
        (parse_u8_like(zs), parse_u32_like(xs), parse_y_scale_ext(ys))
    else {
        return Err(ZarrError::InvalidSelection {
            detail: format!("invalid tile coordinate z={zs} x={xs} y={ys}"),
        });
    };

    let tile_size = q
        .tilesize
        .unwrap_or_else(|| 256 * scale_opt.unwrap_or(1).clamp(1, 4));
    let max_ts = crate::config::Config::global().max_tilesize;
    if tile_size == 0 || tile_size > max_ts {
        return Err(ZarrError::InvalidSelection {
            detail: format!("tilesize {tile_size} out of allowed range 1..={max_ts}"),
        });
    }

    let _spec = ZarrRenderSpec::from_query(q)?;
    let out_dim = (tile_size as f32 + 2.0 * q.buffer).round() as u32;
    let Some(tile_bounds) = tms.tile_bounds(z, x, y, q.buffer, tile_size) else {
        return Err(ZarrError::NotFound {
            key: format!("tile {z}/{x}/{y} is out of matrix bounds for {tms_id}"),
        });
    };
    let dst_crs = tms.crs_model().map_err(|e| ZarrError::UnsupportedCrs {
        crs: tms_id.to_string(),
        detail: e.to_string(),
    })?;

    let (store, hierarchy, validator) = open_store_and_hierarchy(&engine.store, q).await?;
    // Honour GeoZarr / OME-Zarr `multiscales` when `?group=` is not explicitly pinned (#375).
    let mut effective_group = q.group.clone();
    if effective_group.is_none()
        && let Ok(root_g) = hierarchy.group(None)
        && let Ok(Some(pyr)) = MultiscalePyramid::discover(&hierarchy, &root_g, q.variable.as_deref())
    {
        let base_lvl = &pyr.levels[0];
        if let Ok(base_g) = hierarchy.group(Some(&base_lvl.group_path))
            && let Some(base_meta) = base_g.array(&base_lvl.variable)
            && let Ok(base_geo) = resolve_geo(&store, &base_g, base_meta).await
        {
            let base_res = base_geo.affine.a.abs().min(base_geo.affine.e.abs()).max(1e-9);
            let req_downsample = multiscale_downsample_factor(
                &dst_crs,
                tile_bounds,
                out_dim,
                &base_geo.crs.model,
                base_res,
            );
            let chosen = pyr.select_for_downsample(req_downsample);
            effective_group = Some(chosen.group_path.clone());
        }
    }
    let sel_var = select_variable(&hierarchy, effective_group.as_deref(), q.variable.as_deref())?;
    let group = hierarchy.group(effective_group.as_deref())?;
    let geo = resolve_geo(&store, &group, sel_var.meta).await?;
    let selection = resolve_zarr_selection(&store, &hierarchy, &group, &sel_var, q).await?;

    if ext_opt == Some("geojson") {
        if q.algorithm.as_deref() != Some("contours") {
            return Err(ZarrError::InvalidSelection {
                detail: ".geojson tile output is only supported when algorithm=contours".into(),
            });
        }
        let spec = zarr_contour_spec(q)?;
        let out_epsg = q.dst_crs.unwrap_or(4326);
        let out_crs = CrsModel::from_epsg(out_epsg).map_err(|e| ZarrError::UnsupportedCrs {
            crs: format!("EPSG:{out_epsg}"),
            detail: e.to_string(),
        })?;
        let n_cells = tile_size.clamp(16, 256);
        let (expanded_bbox, n_plus_1) =
            crate::stats::contours::expanded_corner_bbox(tile_bounds, n_cells);
        let cache_key = format!("{path}?{raw_query}#{validator}");
        let mode = if q.resample_explicit {
            q.resample_mode()
        } else {
            ResampleMode::Bilinear
        };
        let gpu = engine.gpu.as_deref().and_then(|g| g.temporal_cube_gpu());
        let rendered = engine
            .tile_cache
            .get_or_render(cache_key, || async {
                let (plane, render_spec, _halo) = render_zarr_rect_scalar_plane(
                    &store,
                    &sel_var,
                    &geo,
                    &selection,
                    &dst_crs,
                    expanded_bbox,
                    n_plus_1,
                    n_plus_1,
                    q,
                    Some(mode),
                    gpu,
                )
                .await
                .map_err(zarr_err_to_engine_err)?;
                let vals: Vec<f64> = if let Some(prog) = render_spec.expr.as_ref() {
                    plane
                        .into_iter()
                        .map(|v| {
                            if v.is_finite() {
                                prog.eval(&[v]) as f64
                            } else {
                                f64::NAN
                            }
                        })
                        .collect()
                } else {
                    plane.into_iter().map(f64::from).collect()
                };
                let grid = cogzilla_raster::ContourGrid::from_vertex_corners(
                    tile_bounds,
                    n_plus_1 as usize,
                    n_plus_1 as usize,
                    vals,
                )
                .map_err(crate::engine::EngineError::BadRequest)?;
                let bytes = crate::stats::contours::extract_contours_geojson(
                    &grid, &dst_crs, &out_crs, &spec,
                )?;
                Ok((Bytes::from(bytes), "application/geo+json"))
            })
            .await;
        engine.stats.tiles_served.fetch_add(1, Ordering::Relaxed);
        return match rendered {
            Ok(cached) => Ok(binary_ok_from_cached_tile(cached, if_none_match)),
            Err(e) => Ok(super::error_to_full_http_response(&e)),
        };
    }

    let ifd_w = sel_var.meta.shape[sel_var.dims.x_axis] as u32;
    let ifd_h = sel_var.meta.shape[sel_var.dims.y_axis] as u32;
    let crs_to_pixel = geo.affine.invert().ok_or_else(|| ZarrError::IrregularGrid {
        dim: geo.x_dim.clone(),
        index: 0,
        detail: "singular affine transform".into(),
    })?;

    let (fmt, content_type) = parse_output_format(ext_opt, q.format.as_deref());

    let caps = ZarrCaps::from_env();
    // Key on the full request path + query (which carries extension, format, tilesize, TMS, etc.)
    // plus the store freshness validator — the same seam used by the other four route families.
    let cache_key = format!("{path}?{raw_query}#{validator}");

    let rendered = engine
        .tile_cache
        .get_or_render_with_etag(cache_key, || async {
            let mut q_res = q.clone();
            let auto_etag = match &selection {
                ZarrBandSelection::Single(_) => {
                    crate::stats::auto_rescale::resolve_zarr_rescale(
                        engine,
                        &store,
                        &hierarchy,
                        &sel_var,
                        q.group.as_deref(),
                        q.variable.as_deref(),
                        selection.single_band_idx(),
                        &mut q_res.rescale,
                        q.expression.as_deref(),
                        q.algorithm.as_deref(),
                        q.threshold,
                        q.unscale,
                        q.nodata,
                        &validator,
                    )
                    .await
                    .map_err(zarr_err_to_engine_err)?
                }
                ZarrBandSelection::Temporal(_) => {
                    if q.rescale.as_ref().is_some_and(|r| r.is_percentile()) {
                        return Err(zarr_err_to_engine_err(ZarrError::InvalidSelection {
                            detail: "rescale=auto / percentile rescale is not supported with temporal_op".into(),
                        }));
                    }
                    None
                }
            };
            let q = &q_res;
            let (rmin, rmax) = q.numeric_rescale().unwrap_or((0.0, 255.0));
            let style = SingleBandStyle {
                rescale_min: rmin,
                rescale_max: rmax,
                colormap: q.colormap(),
                resample: q.resample_mode(),
                format: fmt,
            };
            let use_wide_f64 = zarr_wide_f64_dtype(sel_var.meta, q, &selection).is_some()
                && matches!(fmt, OutputFormat::Npy | OutputFormat::RawF32);
            let styled_tif = fmt == OutputFormat::RawF32
                && (q.rescale.is_some()
                    || q.colormap_explicit
                    || q.custom_colormap_json.is_some()
                    || q.color_formula.is_some());
            let body = if !use_wide_f64 && tile_size == 256 && !q.needs_general_render() && !styled_tif {
                let plan = if tms_id == "WebMercatorQuad" {
                    CoordPlan::<256>::build(
                        &geo.crs.model,
                        &crs_to_pixel,
                        None,
                        ifd_w,
                        ifd_h,
                        TileCoord { z, x, y },
                    )
                } else {
                    build_general_tile_plan::<256>(&dst_crs, tms.epsg, tile_bounds, &geo, ifd_w, ifd_h)
                };
                let Some(plan) = plan else {
                    return Err(crate::engine::EngineError::NotFound(format!(
                        "tile {tms_id}/{z}/{x}/{y} outside Zarr dataset bounds"
                    )));
                };
                let (c0, c1, r0, r1) = plan.src_pixel_bounds();
                let pad = 2u32;
                let wx0 = (c0.max(0) as u32).saturating_sub(pad);
                let wy0 = (r0.max(0) as u32).saturating_sub(pad);
                let wx1 = ((c1.max(0) as u32) + 1 + pad).min(ifd_w);
                let wy1 = ((r1.max(0) as u32) + 1 + pad).min(ifd_h);

                let gpu = engine.gpu.as_deref().and_then(|g| g.temporal_cube_gpu());
                let wb = read_zarr_window_for_query(
                    &store,
                    &sel_var,
                    &selection,
                    wx0,
                    wy0,
                    wx1,
                    wy1,
                    16,
                    &caps,
                    q,
                    gpu,
                )
                .await
                .map_err(zarr_err_to_engine_err)?;
                let refs = wb.block_refs();
                let src = configure_band_source(&wb, &refs, sel_var.meta.dtype, q, &selection);
                let store_url = q.url.as_deref().unwrap_or("");
                let lon_wrap_shift = geo
                    .crs
                    .model
                    .geographic_0_360_min_lon(&geo.affine, ifd_w)
                    .is_some();
                let cache_key = engine.gpu.as_ref().and_then(|_| {
                    make_zarr_slab_key(
                        store_url,
                        &validator,
                        &sel_var.store_prefix,
                        &selection,
                        lon_wrap_shift,
                        &src,
                    )
                });
                match fmt {
                    OutputFormat::RawF32 => {
                        let raw = if let Some(ref gpu) = engine.gpu
                            && let Some(gpu_raw) = gpu
                                .try_render_single_band_f32_with_key(
                                    cache_key,
                                    &plan,
                                    &src,
                                    style.resample,
                                )
                                .await
                        {
                            engine.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                            gpu_raw
                        } else {
                            render_single_band::<256>(
                                &plan,
                                &src,
                                &SingleBandStyle {
                                    format: OutputFormat::RawF32,
                                    ..style
                                },
                            )
                        };
                        let kind = resolve_zarr_tif_dtype(
                            sel_var.meta.dtype,
                            q,
                            None,
                            matches!(selection, ZarrBandSelection::Temporal(_)),
                        );
                        encode_zarr_raw_tif(&raw, 256, 256, tile_bounds, tms.epsg, q, kind)
                    }
                    OutputFormat::Npy => {
                        let raw = if let Some(ref gpu) = engine.gpu
                            && let Some(gpu_raw) = gpu
                                .try_render_single_band_f32_with_key(
                                    cache_key,
                                    &plan,
                                    &src,
                                    style.resample,
                                )
                                .await
                        {
                            engine.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                            gpu_raw
                        } else {
                            render_single_band::<256>(
                                &plan,
                                &src,
                                &SingleBandStyle {
                                    format: OutputFormat::RawF32,
                                    ..style
                                },
                            )
                        };
                        let plane: Vec<f32> = raw
                            .chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect();
                        encode_zarr_npy(&plane, 256, 256, q.return_mask)
                    }
                    _ => {
                        if let Some(ref gpu) = engine.gpu
                            && let Some(gpu_bytes) = gpu
                                .try_render_single_band_with_key(cache_key, &plan, &src, &style)
                                .await
                        {
                            engine.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                            gpu_bytes
                        } else {
                            render_single_band::<256>(&plan, &src, &style)
                        }
                    }
                }
            } else {
                // General tile size, buffered tile, or expression/algorithm/colormap/color_formula
                let gpu = engine.gpu.as_deref().and_then(|g| g.temporal_cube_gpu());
                render_zarr_rect_bytes(
                    engine,
                    q.url.as_deref().unwrap_or(""),
                    &validator,
                    &store,
                    &sel_var,
                    &geo,
                    &selection,
                    &dst_crs,
                    tile_bounds,
                    tms.epsg,
                    out_dim,
                    out_dim,
                    q,
                    fmt,
                    gpu,
                )
                .await
                .map_err(zarr_err_to_engine_err)?
            };
            Ok((body, content_type, auto_etag))
        })
        .await;

    engine.stats.tiles_served.fetch_add(1, Ordering::Relaxed);
    match rendered {
        Ok(mut cached) => {
            if validator.starts_with("icechunk:") {
                cached.etag = Some(crate::tile_cache::compute_tile_etag(
                    Some(&validator),
                    &cached.bytes,
                ));
            }
            let mut resp = binary_ok_from_cached_tile(cached, if_none_match);
            let is_crs84 = tms_id == "WorldCRS84Quad";
            super::attach_geo_headers(&mut resp, tile_bounds, Some(tms.epsg), is_crs84);
            Ok(resp)
        }
        Err(e) => Ok(super::error_to_full_http_response(&e)),
    }
}

#[allow(clippy::too_many_arguments)]
async fn render_zarr_rect_scalar_plane(
    store: &ServerZarrStore,
    sel_var: &cogzilla_zarr::SelectedVariable<'_>,
    geo: &ZarrGeo,
    selection: &ZarrBandSelection,
    dst_crs: &CrsModel,
    dst_bounds: [f64; 4],
    out_w: u32,
    out_h: u32,
    q: &ZarrQuery,
    mode_override: Option<ResampleMode>,
    gpu: Option<&dyn TemporalCubeGpu>,
) -> Result<(Vec<f32>, ZarrRenderSpec, usize), ZarrError> {
    let mut spec = ZarrRenderSpec::from_query(q)?;
    let ifd_w = sel_var.meta.shape[sel_var.dims.x_axis] as u32;
    let ifd_h = sel_var.meta.shape[sel_var.dims.y_axis] as u32;
    let step_x = (dst_bounds[2] - dst_bounds[0]) / (out_w.max(1) as f64);

    let expr_halo = spec.expr.as_ref().map_or(0, ExprProgram::halo_pixels);
    let alg_halo = match spec.alg {
        Some(ZarrAlg::DemStencil { alg, .. }) | Some(ZarrAlg::ShadedRelief { alg, .. }) => {
            alg.halo_pixels_for_pixel_size(step_x.abs().max(1e-9)).max(1) as usize
        }
        _ => 0,
    };
    let halo = expr_halo + alg_halo;
    let Some(built) = build_zarr_rect_coords(
        dst_crs,
        None,
        dst_bounds,
        geo,
        ifd_w,
        ifd_h,
        out_w,
        out_h,
        halo,
        None,
        false,
    )?
    else {
        return Err(ZarrError::NotFound {
            key: "requested bbox/tile lies outside Zarr dataset bounds".into(),
        });
    };

    let caps = ZarrCaps::from_env();
    let wb = read_zarr_window_for_query(
        store,
        sel_var,
        selection,
        built.wx0,
        built.wy0,
        built.wx1,
        built.wy1,
        16,
        &caps,
        q,
        gpu,
    )
    .await?;
    let refs = wb.block_refs();
    let src = configure_band_source(&wb, &refs, sel_var.meta.dtype, q, selection);

    let mode = mode_override.unwrap_or_else(|| q.resample_mode());
    let plane = built.coords.sample_plane_cpu(&src, built.grid_w, built.grid_h, mode);

    if expr_halo > 0
        && let Some(prog) = spec.expr.take()
    {
        let eval_w = (out_w as usize) + 2 * alg_halo;
        let eval_h = (out_h as usize) + 2 * alg_halo;
        let mut eval_out = vec![f32::NAN; eval_w * eval_h];
        prog.eval_plane_with_halo(&[&plane], built.grid_w, built.grid_h, &mut eval_out);
        return Ok((eval_out, spec, alg_halo));
    }

    Ok((plane, spec, alg_halo))
}

fn make_zarr_slab_key(
    store_url: &str,
    validator: &str,
    array_path: &str,
    selection: &ZarrBandSelection,
    lon_wrap_shift: bool,
    src: &cogzilla_kernel::BandSource<'_>,
) -> Option<crate::gpu_backend::SlabKey> {
    let (pinned_slices, temporal_op, temporal_slices) = match selection {
        ZarrBandSelection::Single(p) => (p.as_slice(), None, &[][..]),
        ZarrBandSelection::Temporal(plan) => (&[][..], Some(plan.op), plan.slices.as_slice()),
    };
    let zkey = crate::gpu_backend::ZarrGpuSourceKey {
        store_url,
        store_validator: validator,
        array_path,
        pinned_slices,
        temporal_op,
        temporal_slices,
        lon_wrap_shift: u32::from(lon_wrap_shift),
    };
    crate::gpu_backend::GpuBackend::zarr_slab_key(&zkey, 0, src)
}

fn make_zarr_multiband_key(
    store_url: &str,
    validator: &str,
    array_path: &str,
    selection: &ZarrBandSelection,
    lon_wrap_shift: bool,
    src: &cogzilla_kernel::BandSource<'_>,
) -> Option<crate::gpu_backend::MultiBandSlabKey> {
    let (pinned_slices, temporal_op, temporal_slices) = match selection {
        ZarrBandSelection::Single(p) => (p.as_slice(), None, &[][..]),
        ZarrBandSelection::Temporal(plan) => (&[][..], Some(plan.op), plan.slices.as_slice()),
    };
    let zkey = crate::gpu_backend::ZarrGpuSourceKey {
        store_url,
        store_validator: validator,
        array_path,
        pinned_slices,
        temporal_op,
        temporal_slices,
        lon_wrap_shift: u32::from(lon_wrap_shift),
    };
    crate::gpu_backend::GpuBackend::zarr_multiband_key(&zkey, &[1], std::slice::from_ref(src))
}

#[allow(clippy::too_many_arguments)]
fn try_render_zarr_gpu(
    engine: &TileEngine,
    store_url: &str,
    validator: &str,
    array_path: &str,
    selection: &ZarrBandSelection,
    built: &BuiltZarrRectCoords,
    src: &cogzilla_kernel::BandSource<'_>,
    dst_bounds: [f64; 4],
    dst_epsg: u16,
    out_w: u32,
    out_h: u32,
    q: &ZarrQuery,
    spec: &ZarrRenderSpec,
    fmt: OutputFormat,
) -> Option<Bytes> {
    let gpu = engine.gpu.as_ref()?;
    let coords = built.coords.as_bbox_coord_source(out_w as usize, out_h as usize);
    let cache_key = make_zarr_slab_key(
        store_url,
        validator,
        array_path,
        selection,
        built.lon_wrap_shift,
        src,
    );
    let dem_params = |alg: DemAlgorithm| -> (DemAlgorithm, f32, f32) {
        let mut dx = ((dst_bounds[2] - dst_bounds[0]) / (out_w.max(1) as f64))
            .abs()
            .max(1e-12);
        let mut dy = ((dst_bounds[3] - dst_bounds[1]) / (out_h.max(1) as f64))
            .abs()
            .max(1e-12);
        let eff_alg = alg.resolve_for_pixel_size(0.5 * (dx + dy));
        if matches!(eff_alg, DemAlgorithm::Curvature { .. })
            && CrsModel::from_epsg(dst_epsg).is_ok_and(|c| c.is_geographic())
        {
            let (mx, my) = cogzilla_proj::Ellipsoid::WGS84
                .meters_per_degree(0.5 * (dst_bounds[1] + dst_bounds[3]));
            dx = (dx * mx).max(1e-9);
            dy = (dy * my).max(1e-9);
        }
        (eff_alg, dx as f32, dy as f32)
    };

    if matches!(fmt, OutputFormat::Npy | OutputFormat::RawF32) {
        let f32_out = crate::gpu_backend::GpuBboxOutput::F32 {
            resample: q.resample_mode(),
        };
        let raw_opt = match (spec.expr.as_ref(), &spec.alg) {
            (None, None) => gpu
                .try_render_bbox(
                    coords,
                    &crate::gpu_backend::GpuBboxBands::Single { cache_key, src },
                    &f32_out,
                )
                .and_then(crate::gpu_backend::GpuBboxResult::into_bytes),
            (Some(prog), None) => {
                let mb_key = make_zarr_multiband_key(
                    store_url,
                    validator,
                    array_path,
                    selection,
                    built.lon_wrap_shift,
                    src,
                );
                gpu.try_render_bbox(
                    coords,
                    &crate::gpu_backend::GpuBboxBands::Expr {
                        cache_key: mb_key,
                        srcs: std::slice::from_ref(src),
                        prog,
                    },
                    &f32_out,
                )
                .and_then(crate::gpu_backend::GpuBboxResult::into_bytes)
            }
            (None, Some(ZarrAlg::DemStencil { alg, .. })) => {
                if matches!(alg, DemAlgorithm::Tpi { radius, .. } if *radius > 1) {
                    None
                } else {
                    let (eff_alg, dx_m, dy_m) = dem_params(*alg);
                    gpu.try_render_bbox(
                        coords,
                        &crate::gpu_backend::GpuBboxBands::Dem {
                            cache_key,
                            src,
                            algorithm: eff_alg,
                            dx_m,
                            dy_m,
                        },
                        &f32_out,
                    )
                    .and_then(crate::gpu_backend::GpuBboxResult::into_bytes)
                }
            }
            _ => None,
        }?;
        return Some(match fmt {
            OutputFormat::RawF32 => {
                crate::geotiff::encode_geotiff_f32_with_options(
                    out_w,
                    out_h,
                    &raw_opt,
                    dst_bounds,
                    dst_epsg,
                    q.return_mask,
                    q.tiff_options,
                )
            }
            OutputFormat::Npy => {
                let plane: Vec<f32> = raw_opt
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                encode_zarr_npy(&plane, out_w, out_h, q.return_mask)
            }
            _ => unreachable!(),
        });
    }

    if !matches!(
        fmt,
        OutputFormat::Png | OutputFormat::Webp { .. } | OutputFormat::Jpeg { .. } | OutputFormat::RawRgba
    ) {
        return None;
    }

    match (spec.expr.as_ref(), &spec.alg) {
        (None, None) => {
            let (rmin, rmax) = q.numeric_rescale().unwrap_or((0.0, 255.0));
            let cmap = q.colormap();
            let rgb_lut = crate::gpu_backend::GpuBackend::resolve_styled_rgb_lut(
                cmap,
                spec.custom_cmap.as_ref(),
                spec.color_formula.as_ref(),
            )?;
            let style = SingleBandStyle {
                rescale_min: rmin,
                rescale_max: rmax,
                colormap: cmap,
                resample: q.resample_mode(),
                format: fmt,
            };
            gpu.try_render_bbox(
                coords,
                &crate::gpu_backend::GpuBboxBands::Single { cache_key, src },
                &crate::gpu_backend::GpuBboxOutput::StyledLut {
                    style: &style,
                    rgb_lut: &rgb_lut,
                    return_mask: q.return_mask,
                },
            )
            .and_then(crate::gpu_backend::GpuBboxResult::into_bytes)
        }
        (Some(prog), None) => {
            let (rmin, rmax) = q.numeric_rescale().unwrap_or((0.0, 255.0));
            let cmap = q.colormap();
            let rgb_lut = crate::gpu_backend::GpuBackend::resolve_styled_rgb_lut(
                cmap,
                spec.custom_cmap.as_ref(),
                spec.color_formula.as_ref(),
            )?;
            let mb_key = make_zarr_multiband_key(
                store_url,
                validator,
                array_path,
                selection,
                built.lon_wrap_shift,
                src,
            );
            let style = SingleBandStyle {
                rescale_min: rmin,
                rescale_max: rmax,
                colormap: cmap,
                resample: q.resample_mode(),
                format: fmt,
            };
            gpu.try_render_bbox(
                coords,
                &crate::gpu_backend::GpuBboxBands::Expr {
                    cache_key: mb_key,
                    srcs: std::slice::from_ref(src),
                    prog,
                },
                &crate::gpu_backend::GpuBboxOutput::StyledLut {
                    style: &style,
                    rgb_lut: &rgb_lut,
                    return_mask: q.return_mask,
                },
            )
            .and_then(crate::gpu_backend::GpuBboxResult::into_bytes)
        }
        (
            None,
            Some(ZarrAlg::DemStencil {
                alg,
                default_rescale,
                default_cmap,
            }),
        ) => {
            if matches!(alg, DemAlgorithm::Tpi { radius, .. } if *radius > 1) {
                return None;
            }
            let (eff_alg, dx_m, dy_m) = dem_params(*alg);
            let cmap = if !q.colormap_explicit {
                default_cmap.unwrap_or_else(|| q.colormap())
            } else {
                q.colormap()
            };
            let (rmin, rmax) = q.numeric_rescale().unwrap_or(*default_rescale);
            let rgb_lut = crate::gpu_backend::GpuBackend::resolve_styled_rgb_lut(
                cmap,
                spec.custom_cmap.as_ref(),
                spec.color_formula.as_ref(),
            )?;
            let style = SingleBandStyle {
                rescale_min: rmin,
                rescale_max: rmax,
                colormap: cmap,
                resample: q.resample_mode(),
                format: fmt,
            };
            gpu.try_render_bbox(
                coords,
                &crate::gpu_backend::GpuBboxBands::Dem {
                    cache_key,
                    src,
                    algorithm: eff_alg,
                    dx_m,
                    dy_m,
                },
                &crate::gpu_backend::GpuBboxOutput::StyledLut {
                    style: &style,
                    rgb_lut: &rgb_lut,
                    return_mask: q.return_mask,
                },
            )
            .and_then(crate::gpu_backend::GpuBboxResult::into_bytes)
        }
        (None, Some(ZarrAlg::ShadedRelief { alg, default_rescale })) => {
            if spec.custom_cmap.is_some() || spec.color_formula.is_some() {
                return None;
            }
            let (eff_alg, dx_m, dy_m) = dem_params(*alg);
            let cmap = if q.colormap_explicit {
                q.colormap()
            } else {
                ColormapName::from_str_opt("terrain").unwrap_or(ColormapName::Viridis)
            };
            let (rmin, rmax) = q.numeric_rescale().unwrap_or(*default_rescale);
            let rgb_lut = crate::gpu_backend::GpuBackend::resolve_styled_rgb_lut(cmap, None, None)?;
            let style = SingleBandStyle {
                rescale_min: rmin,
                rescale_max: rmax,
                colormap: cmap,
                resample: q.resample_mode(),
                format: fmt,
            };
            gpu.try_render_bbox(
                coords,
                &crate::gpu_backend::GpuBboxBands::Dem {
                    cache_key,
                    src,
                    algorithm: eff_alg,
                    dx_m,
                    dy_m,
                },
                &crate::gpu_backend::GpuBboxOutput::StyledLut {
                    style: &style,
                    rgb_lut: &rgb_lut,
                    return_mask: q.return_mask,
                },
            )
            .and_then(crate::gpu_backend::GpuBboxResult::into_bytes)
        }
        (None, Some(ZarrAlg::TerrainRgb(alg))) => {
            if !alg.is_terrain_rgb_encoding()
                || spec.custom_cmap.is_some()
                || spec.color_formula.is_some()
            {
                return None;
            }
            gpu.try_render_bbox(
                coords,
                &crate::gpu_backend::GpuBboxBands::Terrain {
                    cache_key,
                    src,
                    algorithm: *alg,
                },
                &crate::gpu_backend::GpuBboxOutput::StyledTerrain {
                    resample: q.resample_mode(),
                    format: fmt,
                    return_mask: q.return_mask,
                },
            )
            .and_then(crate::gpu_backend::GpuBboxResult::into_bytes)
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
async fn render_zarr_coords_to_bytes(
    engine: &TileEngine,
    store_url: &str,
    validator: &str,
    store: &ServerZarrStore,
    sel_var: &cogzilla_zarr::SelectedVariable<'_>,
    geo: &ZarrGeo,
    selection: &ZarrBandSelection,
    dst_crs: &CrsModel,
    dst_bounds: [f64; 4],
    dst_epsg: u16,
    out_w: u32,
    out_h: u32,
    poly_mask: Option<&crate::stats::PolygonMask>,
    q: &ZarrQuery,
    fmt: OutputFormat,
) -> Result<Bytes, ZarrError> {
    let spec = ZarrRenderSpec::from_query(q)?;
    let ifd_w = sel_var.meta.shape[sel_var.dims.x_axis] as u32;
    let ifd_h = sel_var.meta.shape[sel_var.dims.y_axis] as u32;
    let Some(built) = build_zarr_rect_coords(
        dst_crs,
        Some(dst_epsg),
        dst_bounds,
        geo,
        ifd_w,
        ifd_h,
        out_w,
        out_h,
        0,
        poly_mask,
        true,
    )?
    else {
        return Err(ZarrError::NotFound {
            key: if poly_mask.is_some() {
                "GeoJSON feature does not intersect Zarr dataset bounds".into()
            } else {
                "requested bbox/tile lies outside Zarr dataset bounds".into()
            },
        });
    };

    let caps = ZarrCaps::from_env();
    let wb = read_zarr_window_for_query(
        store,
        sel_var,
        selection,
        built.wx0,
        built.wy0,
        built.wx1,
        built.wy1,
        16,
        &caps,
        q,
        engine.gpu.as_deref().and_then(|g| g.temporal_cube_gpu()),
    )
    .await?;
    let refs = wb.block_refs();
    let src = configure_band_source(&wb, &refs, sel_var.meta.dtype, q, selection);

    if matches!(fmt, OutputFormat::Npy | OutputFormat::RawF32)
        && let Some(out_dtype) = zarr_wide_f64_dtype(sel_var.meta, q, selection)
    {
        let vals =
            built
                .coords
                .sample_plane_cpu_f64(&src, built.grid_w, built.grid_h, q.resample_mode());
        return Ok(encode_zarr_f64_plane(
            &vals,
            out_w,
            out_h,
            dst_bounds,
            dst_epsg,
            out_dtype,
            q.return_mask,
            q.tiff_options,
            fmt,
        ));
    }

    if let Some(gpu_bytes) = try_render_zarr_gpu(
        engine,
        store_url,
        validator,
        &sel_var.store_prefix,
        selection,
        &built,
        &src,
        dst_bounds,
        dst_epsg,
        out_w,
        out_h,
        q,
        &spec,
        fmt,
    ) {
        engine.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
        return Ok(gpu_bytes);
    }

    let step_x = (dst_bounds[2] - dst_bounds[0]) / (out_w.max(1) as f64);
    let halo = if poly_mask.is_none() {
        match spec.alg {
            Some(ZarrAlg::DemStencil { alg, .. }) => {
                alg.halo_pixels_for_pixel_size(step_x.abs().max(1e-9)).max(1) as usize
            }
            _ => 0,
        }
    } else {
        0
    };
    let mode = q.resample_mode();
    if halo > 0
        && let Some(halo_built) = build_zarr_rect_coords(
            dst_crs,
            Some(dst_epsg),
            dst_bounds,
            geo,
            ifd_w,
            ifd_h,
            out_w,
            out_h,
            halo,
            None,
            false,
        )?
    {
        if halo_built.wx0 >= built.wx0
            && halo_built.wy0 >= built.wy0
            && halo_built.wx1 <= built.wx1
            && halo_built.wy1 <= built.wy1
        {
            let plane = halo_built.coords.sample_plane_cpu(
                &src,
                halo_built.grid_w,
                halo_built.grid_h,
                mode,
            );
            return Ok(encode_zarr_plane_with_halo_typed(
                &plane,
                out_w,
                out_h,
                halo,
                dst_bounds,
                dst_epsg,
                q,
                &spec,
                fmt,
                sel_var.meta.dtype,
                matches!(selection, ZarrBandSelection::Temporal(_)),
            ));
        }
        let wb_h = read_zarr_window_for_query(
            store,
            sel_var,
            selection,
            halo_built.wx0,
            halo_built.wy0,
            halo_built.wx1,
            halo_built.wy1,
            16,
            &caps,
            q,
            engine.gpu.as_deref().and_then(|g| g.temporal_cube_gpu()),
        )
        .await?;
        let refs_h = wb_h.block_refs();
        let src_h = configure_band_source(&wb_h, &refs_h, sel_var.meta.dtype, q, selection);
        let plane = halo_built.coords.sample_plane_cpu(
            &src_h,
            halo_built.grid_w,
            halo_built.grid_h,
            mode,
        );
        return Ok(encode_zarr_plane_with_halo_typed(
            &plane,
            out_w,
            out_h,
            halo,
            dst_bounds,
            dst_epsg,
            q,
            &spec,
            fmt,
            sel_var.meta.dtype,
            matches!(selection, ZarrBandSelection::Temporal(_)),
        ));
    }

    let plane = built
        .coords
        .sample_plane_cpu(&src, built.grid_w, built.grid_h, mode);
    Ok(encode_zarr_plane_typed(
        &plane,
        out_w,
        out_h,
        dst_bounds,
        dst_epsg,
        q,
        &spec,
        fmt,
        sel_var.meta.dtype,
        matches!(selection, ZarrBandSelection::Temporal(_)),
    ))
}

#[allow(clippy::too_many_arguments)]
async fn render_zarr_rect_bytes(
    engine: &TileEngine,
    store_url: &str,
    validator: &str,
    store: &ServerZarrStore,
    sel_var: &cogzilla_zarr::SelectedVariable<'_>,
    geo: &ZarrGeo,
    selection: &ZarrBandSelection,
    dst_crs: &CrsModel,
    dst_bounds: [f64; 4],
    dst_epsg: u16,
    out_w: u32,
    out_h: u32,
    q: &ZarrQuery,
    fmt: OutputFormat,
    _gpu: Option<&dyn TemporalCubeGpu>,
) -> Result<Bytes, ZarrError> {
    render_zarr_coords_to_bytes(
        engine,
        store_url,
        validator,
        store,
        sel_var,
        geo,
        selection,
        dst_crs,
        dst_bounds,
        dst_epsg,
        out_w,
        out_h,
        None,
        q,
        fmt,
    )
    .await
}

fn zarr_contour_spec(q: &ZarrQuery) -> Result<crate::stats::contours::ContourExtractSpec, ZarrError> {
    if let Some(msg) = q.algorithm_error.as_deref() {
        return Err(ZarrError::InvalidSelection {
            detail: msg.to_string(),
        });
    }
    crate::stats::contours::ContourExtractSpec::from_opts(
        q.contour_increment_f64,
        q.contour_minz_f64,
        q.contour_maxz_f64,
    )
    .map_err(|e| ZarrError::InvalidSelection {
        detail: e.to_string(),
    })
}

async fn handle_get_contours(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    raw_query: &str,
    if_none_match: Option<&str>,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let spec = zarr_contour_spec(q)?;
    let (store, hierarchy, validator) = open_store_and_hierarchy(&engine.store, q).await?;
    let eff_group = if q.group.is_none()
        && let Ok(root_g) = hierarchy.group(None)
        && let Ok(Some(pyr)) = MultiscalePyramid::discover(&hierarchy, &root_g, q.variable.as_deref())
    {
        Some(pyr.levels[0].group_path.clone())
    } else {
        q.group.clone()
    };
    let sel_var = select_variable(&hierarchy, eff_group.as_deref(), q.variable.as_deref())?;
    let group = hierarchy.group(eff_group.as_deref())?;
    let geo = resolve_geo(&store, &group, sel_var.meta).await?;
    let selection = resolve_zarr_selection(&store, &hierarchy, &group, &sel_var, q).await?;

    let dst_epsg = q.dst_crs.unwrap_or(4326);
    let dst_crs = CrsModel::from_epsg(dst_epsg).map_err(|e| ZarrError::UnsupportedCrs {
        crs: format!("EPSG:{dst_epsg}"),
        detail: e.to_string(),
    })?;

    let dst_bounds = if let Some(raw_bbox) = q.bbox_param {
        let (in_crs, in_epsg) = match q.bbox_crs.as_ref() {
            Some((c, e)) => (c.clone(), *e),
            None => match q.coord_crs {
                Some(code) => (
                    CrsModel::from_epsg(code).map_err(|e| ZarrError::UnsupportedCrs {
                        crs: format!("EPSG:{code}"),
                        detail: e.to_string(),
                    })?,
                    code,
                ),
                None => (CrsModel::Geographic, 4326),
            },
        };
        let norm_bbox = super::resolve_input_bbox(raw_bbox, Some(&in_crs))
            .map_err(|e| ZarrError::InvalidSelection { detail: e.to_string() })?;
        if in_epsg == dst_epsg {
            norm_bbox
        } else {
            reproject_bbox_between_crs(norm_bbox, &in_crs, &dst_crs)?
        }
    } else if dst_epsg == geo.crs.epsg.unwrap_or(4326)
        && ((dst_crs.is_wgs84_degrees() && geo.crs.model.is_wgs84_degrees())
            || (dst_crs.is_web_mercator() && geo.crs.model.is_web_mercator()))
    {
        geo.bounds
    } else {
        reproject_bbox_between_crs(geo.bounds, &geo.crs.model, &dst_crs)?
    };

    if q.width.is_some_and(|w| w < 2) || q.height.is_some_and(|h| h < 2) {
        return Err(ZarrError::InvalidSelection {
            detail: "contour grid width and height must be >= 2".into(),
        });
    }
    let ifd_w = sel_var.meta.shape[sel_var.dims.x_axis].max(2) as u32;
    let ifd_h = sel_var.meta.shape[sel_var.dims.y_axis].max(2) as u32;
    let max_dim = match q.max_size {
        Some(0) => 4096,
        Some(m) => m.clamp(2, 4096),
        None => crate::stats::contours::DEFAULT_CONTOUR_MAX_SIZE,
    };
    let (out_w, out_h) = match (q.width, q.height) {
        (Some(w), Some(h)) => (w.clamp(2, 4096), h.clamp(2, 4096)),
        (w_opt, h_opt) => {
            let aspect = ((dst_bounds[2] - dst_bounds[0]).abs()
                / (dst_bounds[3] - dst_bounds[1]).abs().max(1e-12))
            .clamp(0.05, 20.0);
            match (w_opt, h_opt) {
                (Some(w), None) => (
                    w.clamp(2, 4096),
                    (((w as f64) / aspect).round() as u32).clamp(2, 4096),
                ),
                (None, Some(h)) => (
                    (((h as f64) * aspect).round() as u32).clamp(2, 4096),
                    h.clamp(2, 4096),
                ),
                _ => {
                    let nat_max = ifd_w.max(ifd_h).max(2);
                    let scale = (max_dim as f64 / nat_max as f64).min(1.0);
                    let w = ((ifd_w as f64 * scale).round() as u32).clamp(2, 4096);
                    let h = ((ifd_h as f64 * scale).round() as u32).clamp(2, 4096);
                    (w, h)
                }
            }
        }
    };

    let mode = if q.resample_explicit {
        q.resample_mode()
    } else {
        ResampleMode::Bilinear
    };
    let (plane, render_spec, _halo) = render_zarr_rect_scalar_plane(
        &store,
        &sel_var,
        &geo,
        &selection,
        &dst_crs,
        dst_bounds,
        out_w,
        out_h,
        q,
        Some(mode),
        engine.gpu.as_deref().and_then(|g| g.temporal_cube_gpu()),
    )
    .await?;

    let vals: Vec<f64> = if let Some(prog) = render_spec.expr.as_ref() {
        plane
            .into_iter()
            .map(|v| {
                if v.is_finite() {
                    prog.eval(&[v]) as f64
                } else {
                    f64::NAN
                }
            })
            .collect()
    } else {
        plane.into_iter().map(f64::from).collect()
    };

    let grid = cogzilla_raster::ContourGrid::from_pixel_centers(
        dst_bounds,
        out_w as usize,
        out_h as usize,
        vals,
    )
    .map_err(|e| ZarrError::InvalidSelection { detail: e })?;
    let bytes = crate::stats::contours::extract_contours_geojson(&grid, &dst_crs, &dst_crs, &spec)
        .map_err(|e| ZarrError::InvalidSelection {
            detail: e.to_string(),
        })?;
    let etag_key = format!("zarr:contours:{out_w}x{out_h}?{raw_query}#{validator}");
    let mut resp = binary_ok_with_etag(Bytes::from(bytes), "application/geo+json", &etag_key, if_none_match);
    super::attach_geo_headers(&mut resp, dst_bounds, Some(dst_epsg), false);
    Ok(resp)
}

#[allow(clippy::too_many_arguments)]
async fn render_zarr_rect(
    engine: &TileEngine,
    store_url: &str,
    validator: &str,
    store: &ServerZarrStore,
    sel_var: &cogzilla_zarr::SelectedVariable<'_>,
    geo: &ZarrGeo,
    selection: &ZarrBandSelection,
    dst_crs: &CrsModel,
    dst_bounds: [f64; 4],
    dst_epsg: u16,
    out_w: u32,
    out_h: u32,
    q: &ZarrQuery,
    fmt: OutputFormat,
    content_type: &'static str,
    etag_key: &str,
    if_none_match: Option<&str>,
    gpu: Option<&dyn TemporalCubeGpu>,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let body = render_zarr_rect_bytes(
        engine,
        store_url,
        validator,
        store,
        sel_var,
        geo,
        selection,
        dst_crs,
        dst_bounds,
        dst_epsg,
        out_w,
        out_h,
        q,
        fmt,
        gpu,
    )
    .await?;
    let mut resp = binary_ok_with_etag(body, content_type, etag_key, if_none_match);
    super::attach_geo_headers(&mut resp, dst_bounds, Some(dst_epsg), false);
    Ok(resp)
}

fn f32_plane_to_le_bytes(plane: &[f32]) -> Vec<u8> {
    let mut raw = Vec::with_capacity(plane.len() * 4);
    for &v in plane {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    raw
}

fn encode_zarr_npy(plane: &[f32], out_w: u32, out_h: u32, return_mask: bool) -> Bytes {
    encode_npy_typed(
        plane,
        1,
        out_h as usize,
        out_w as usize,
        SampleType::Float32,
        None,
        return_mask,
    )
}

fn resolve_zarr_tif_dtype(
    src_dtype: SampleType,
    q: &ZarrQuery,
    spec: Option<&ZarrRenderSpec>,
    is_temporal: bool,
) -> SampleType {
    if q.unscale || is_temporal {
        return SampleType::Float32;
    }
    if let Some(alg) = spec.and_then(|s| s.alg.as_ref()) {
        return match alg {
            ZarrAlg::Bitonal { .. } | ZarrAlg::Ceil | ZarrAlg::Floor => SampleType::Uint8,
            _ => SampleType::Float32,
        };
    }
    if let Some(ref expr) = q.expression {
        let parts: Vec<String> = expr.split(';').map(str::to_string).collect();
        return super::array_type::band_math_type(parts.iter(), src_dtype);
    }
    src_dtype
}

fn encode_zarr_raw_tif(
    raw_f32_chw: &[u8],
    out_w: u32,
    out_h: u32,
    dst_bounds: [f64; 4],
    dst_epsg: u16,
    q: &ZarrQuery,
    kind: SampleType,
) -> Bytes {
    if matches!(kind, SampleType::Float32) {
        return encode_geotiff_f32_with_options(
            out_w,
            out_h,
            raw_f32_chw,
            dst_bounds,
            dst_epsg,
            q.return_mask,
            q.tiff_options,
        );
    }
    let resampled = q.resample_mode() != ResampleMode::Nearest;
    let is_cast_like = matches!(q.algorithm.as_deref(), Some("ceil" | "floor" | "bitonal"));
    let round_fn = if is_cast_like {
        None
    } else if !q.unscale && resampled && kind.storable_range().is_some() {
        Some(super::array_type::round_into(kind))
    } else {
        None
    };
    let nodata_fill =
        if kind.storable_range().is_some() && q.expression.is_none() && q.algorithm.is_none() {
            q.nodata.map(f64::from)
        } else {
            None
        };
    write_geotiff_typed_f32_chw_with_options(
        raw_f32_chw,
        out_w,
        out_h,
        kind,
        None,
        dst_bounds,
        dst_epsg,
        q.return_mask,
        nodata_fill,
        |v| match round_fn {
            Some(r) => super::array_type::astype(kind, r(v)),
            None if is_cast_like => super::array_type::astype(kind, v),
            None => v,
        },
        q.tiff_options,
    )
}

#[cfg(test)]
fn encode_zarr_plane(
    plane: &[f32],
    out_w: u32,
    out_h: u32,
    dst_bounds: [f64; 4],
    dst_epsg: u16,
    q: &ZarrQuery,
    spec: &ZarrRenderSpec,
    fmt: OutputFormat,
) -> Bytes {
    encode_zarr_plane_with_halo_typed(
        plane,
        out_w,
        out_h,
        0,
        dst_bounds,
        dst_epsg,
        q,
        spec,
        fmt,
        SampleType::Float32,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_zarr_plane_typed(
    plane: &[f32],
    out_w: u32,
    out_h: u32,
    dst_bounds: [f64; 4],
    dst_epsg: u16,
    q: &ZarrQuery,
    spec: &ZarrRenderSpec,
    fmt: OutputFormat,
    src_dtype: SampleType,
    is_temporal: bool,
) -> Bytes {
    encode_zarr_plane_with_halo_typed(
        plane,
        out_w,
        out_h,
        0,
        dst_bounds,
        dst_epsg,
        q,
        spec,
        fmt,
        src_dtype,
        is_temporal,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_zarr_plane_with_halo_typed(
    plane: &[f32],
    out_w: u32,
    out_h: u32,
    halo: usize,
    dst_bounds: [f64; 4],
    dst_epsg: u16,
    q: &ZarrQuery,
    spec: &ZarrRenderSpec,
    fmt: OutputFormat,
    src_dtype: SampleType,
    is_temporal: bool,
) -> Bytes {
    let w = out_w as usize;
    let h = out_h as usize;
    let rw = w + 2 * halo;
    let rh = h + 2 * halo;
    // Speckle filters always run in linear power space BEFORE optional expression (e.g. `db(b1)`).
    let (speckle_pre, speckle_rescale): (Option<Vec<f32>>, Option<(f32, f32)>) =
        if let Some(ZarrAlg::Speckle(alg)) = spec.alg {
            let filter_alg = if spec.expr.is_some() && alg.to_db() {
                match alg {
                    cogzilla_kernel::SpeckleAlgorithm::Lee { window, looks, .. } => {
                        cogzilla_kernel::SpeckleAlgorithm::Lee { window, looks, to_db: false }
                    }
                    cogzilla_kernel::SpeckleAlgorithm::GammaMap { window, looks, .. } => {
                        cogzilla_kernel::SpeckleAlgorithm::GammaMap { window, looks, to_db: false }
                    }
                }
            } else {
                alg
            };
            let def_r = if alg.to_db() || spec.expr.is_some() {
                (-25.0, 0.0)
            } else {
                (0.0, 0.5)
            };
            (
                Some(cogzilla_kernel::speckle_filter_unpadded(plane, w, h, filter_alg)),
                Some(def_r),
            )
        } else {
            (None, None)
        };
    let linear_plane: &[f32] = speckle_pre.as_deref().unwrap_or(plane);

    // 1. Optional single-band expression (`b1`).
    let expr_plane: Option<Vec<f32>> = spec.expr.as_ref().map(|prog| {
        linear_plane
            .iter()
            .map(|&v| if v.is_finite() { prog.eval(&[v]) } else { f32::NAN })
            .collect()
    });
    let base_plane: &[f32] = expr_plane.as_deref().unwrap_or(linear_plane);

    // 2. Optional algorithm transform.
    if let Some(ZarrAlg::ShadedRelief { alg, default_rescale }) = spec.alg {
        let (rmin, rmax) = q
            .rescale
            .as_ref()
            .and_then(super::query::RescaleSpec::as_numeric)
            .unwrap_or(default_rescale);
        let inv_range = 255.0 / cogzilla_kernel::safe_rescale_denom(rmin, rmax);
        let cmap = if q.colormap_explicit {
            q.colormap()
        } else {
            ColormapName::from_str_opt("terrain").unwrap_or(ColormapName::Viridis)
        };
        let lut_rgb = &cmap.lut().rgb;
        let mut rgba = vec![0u8; w * h * 4];
        if alg.uses_horizon_lighting() {
            let mut dx = ((dst_bounds[2] - dst_bounds[0]) / (out_w.max(1) as f64)).abs().max(1e-12);
            let mut dy = ((dst_bounds[3] - dst_bounds[1]) / (out_h.max(1) as f64)).abs().max(1e-12);
            if let Ok(dst_model) = CrsModel::from_epsg(dst_epsg) {
                if dst_model.is_geographic() {
                    let (mx, my) = cogzilla_proj::Ellipsoid::WGS84
                        .meters_per_degree(0.5 * (dst_bounds[1] + dst_bounds[3]));
                    dx = (dx * mx).max(1e-6);
                    dy = (dy * my).max(1e-6);
                } else if matches!(dst_model, CrsModel::Epsg3857) {
                    let c = cogzilla_proj::mercator_cos_lat(0.5 * (dst_bounds[1] + dst_bounds[3]));
                    dx = (dx * c).max(1e-6);
                    dy = (dy * c).max(1e-6);
                }
            }
            let all_fin = base_plane.iter().all(|v| v.is_finite());
            let h_rgba = cogzilla_kernel::eval_shaded_relief_horizon_plane(
                base_plane,
                w,
                h,
                halo,
                dx as f32,
                dy as f32,
                rmin,
                inv_range,
                lut_rgb,
                spec.custom_cmap.as_ref(),
                alg,
                all_fin,
            );
            for (idx, px) in h_rgba.into_iter().enumerate() {
                rgba[idx * 4..idx * 4 + 4].copy_from_slice(&px);
            }
        } else {
            for row in 0..h {
                let rg = row + halo;
                let rm = rg.saturating_sub(1);
                let rp = (rg + 1).min(rh.saturating_sub(1));
                for col in 0..w {
                    let cg = col + halo;
                    let cm = cg.saturating_sub(1);
                    let cp = (cg + 1).min(rw.saturating_sub(1));
                    let idx = row * w + col;
                    let zc = base_plane[rg * rw + cg];
                    let n = if rg > 0 { base_plane[rm * rw + cg] } else { f32::NAN };
                    let s = if rg + 1 < rh { base_plane[rp * rw + cg] } else { f32::NAN };
                    let west = if cg > 0 { base_plane[rg * rw + cm] } else { f32::NAN };
                    let east = if cg + 1 < rw { base_plane[rg * rw + cp] } else { f32::NAN };
                    let px = cogzilla_kernel::eval_shaded_relief_pixel(
                        n,
                        west,
                        zc,
                        east,
                        s,
                        rmin,
                        inv_range,
                        lut_rgb,
                        spec.custom_cmap.as_ref(),
                        alg,
                    );
                    rgba[idx * 4..idx * 4 + 4].copy_from_slice(&px);
                }
            }
        }
        if let Some(ref cf) = spec.color_formula {
            cf.apply_buffer_in_place(&mut rgba, 4);
        }
        return match fmt {
            OutputFormat::Npy => {
                let npix = w * h;
                let mut planes = vec![f32::NAN; npix * 3];
                for i in 0..npix {
                    if rgba[i * 4 + 3] > 0 {
                        planes[i] = f32::from(rgba[i * 4]);
                        planes[npix + i] = f32::from(rgba[i * 4 + 1]);
                        planes[2 * npix + i] = f32::from(rgba[i * 4 + 2]);
                    }
                }
                encode_npy_typed(&planes, 3, h, w, SampleType::Uint8, None, q.return_mask)
            }
            OutputFormat::RawF32 => encode_geotiff_rgba_with_options(
                out_w,
                out_h,
                &rgba,
                dst_bounds,
                dst_epsg,
                q.return_mask,
                q.tiff_options,
            ),
            _ => encode_rgba_output(w, h, &rgba, fmt, q.return_mask),
        };
    }
    let (derived_plane, default_rescale, default_cmap): (
        Option<Vec<f32>>,
        (f32, f32),
        Option<ColormapName>,
    ) =
        match spec.alg {
            Some(ZarrAlg::Speckle(_)) => (None, speckle_rescale.unwrap_or((0.0, 0.5)), None),
            Some(ZarrAlg::DemStencil {
                alg,
                default_rescale,
                default_cmap,
            }) => {
                let mut dx = ((dst_bounds[2] - dst_bounds[0]) / (out_w.max(1) as f64)).abs().max(1e-12);
                let mut dy = ((dst_bounds[3] - dst_bounds[1]) / (out_h.max(1) as f64)).abs().max(1e-12);
                let alg = alg.resolve_for_pixel_size(0.5 * (dx + dy));
                if let DemAlgorithm::Tpi {
                    radius, normalize, ..
                } = alg
                    && radius > 1
                {
                    let r = usize::from(radius);
                    let mut out = if halo == r {
                        eval_tpi_windowed(base_plane, w, h, r)
                    } else {
                        let pad_w = w + 2 * r;
                        let pad_h = h + 2 * r;
                        let mut padded = vec![f32::NAN; pad_w * pad_h];
                        for row in 0..h {
                            for col in 0..w {
                                padded[(row + r) * pad_w + (col + r)] =
                                    base_plane[(row + halo) * rw + (col + halo)];
                            }
                        }
                        eval_tpi_windowed(&padded, w, h, r)
                    };
                    if normalize {
                        let inv_r = (1.0 / ((radius as f64) * (0.5 * (dx + dy)).max(1e-9))) as f32;
                        for v in &mut out {
                            *v *= inv_r;
                        }
                    }
                    (Some(out), default_rescale, default_cmap)
                } else {
                    if alg.uses_ground_meters()
                        && let Ok(dst_model) = CrsModel::from_epsg(dst_epsg)
                    {
                        if dst_model.is_geographic() {
                            let (mx, my) = cogzilla_proj::Ellipsoid::WGS84
                                .meters_per_degree(0.5 * (dst_bounds[1] + dst_bounds[3]));
                            dx = (dx * mx).max(1e-9);
                            dy = (dy * my).max(1e-9);
                        } else if matches!(dst_model, CrsModel::Epsg3857) {
                            let c = cogzilla_proj::mercator_cos_lat(0.5 * (dst_bounds[1] + dst_bounds[3]));
                            dx = (dx * c).max(1e-9);
                            dy = (dy * c).max(1e-9);
                        }
                    }
                    if alg.is_horizon() {
                        let out = cogzilla_kernel::eval_horizon_plane(
                            base_plane,
                            w,
                            h,
                            halo,
                            dx as f32,
                            dy as f32,
                            alg,
                        );
                        (Some(out), default_rescale, default_cmap)
                    } else {
                        let inv_dx = (1.0 / dx) as f32;
                    let inv_dy = (1.0 / dy) as f32;
                    let mut out = vec![f32::NAN; w * h];
                    let at = |r: usize, c: usize, ok: bool| -> f32 {
                        if ok { base_plane[r * rw + c] } else { f32::NAN }
                    };
                    for row in 0..h {
                        let rg = row + halo;
                        let rm = rg.saturating_sub(1);
                        let rp = (rg + 1).min(rh.saturating_sub(1));
                        for col in 0..w {
                            let cg = col + halo;
                            let cm = cg.saturating_sub(1);
                            let cp = (cg + 1).min(rw.saturating_sub(1));
                            let stencil = DemStencil3x3::new(
                                at(rm, cm, rg > 0 && cg > 0),
                                at(rm, cg, rg > 0),
                                at(rm, cp, rg > 0 && cg + 1 < rw),
                                at(rg, cm, cg > 0),
                                base_plane[rg * rw + cg],
                                at(rg, cp, cg + 1 < rw),
                                at(rp, cm, rg + 1 < rh && cg > 0),
                                at(rp, cg, rg + 1 < rh),
                                at(rp, cp, rg + 1 < rh && cg + 1 < rw),
                            );
                            out[row * w + col] = eval_dem_stencil(stencil, inv_dx, inv_dy, alg);
                        }
                    }
                    (Some(out), default_rescale, default_cmap)
                    }
                }
            }
            Some(ZarrAlg::Ceil) => (
                Some(base_plane.iter().map(|&v| if v.is_finite() { v.ceil() } else { f32::NAN }).collect()),
                (0.0, 255.0),
                None,
            ),
            Some(ZarrAlg::Floor) => (
                Some(base_plane.iter().map(|&v| if v.is_finite() { v.floor() } else { f32::NAN }).collect()),
                (0.0, 255.0),
                None,
            ),
            Some(ZarrAlg::Bitonal { threshold }) => (
                Some(
                    base_plane
                        .iter()
                        .map(|&v| if v.is_finite() { if v >= threshold { 255.0 } else { 0.0 } } else { f32::NAN })
                        .collect(),
                ),
                (0.0, 255.0),
                None,
            ),
            _ => (None, (0.0, 255.0), None),
        };
    let final_plane: &[f32] = derived_plane.as_deref().unwrap_or(base_plane);

    // Terrain RGB encodings (`terrarium`, `terrainrgb`, `contours`) produce 3-band uint8 RGB
    // across PNG/JPEG/WebP, `.npy` (planar uint8 + optional mask), and `.tif` (RGBA GeoTIFF).
    if let Some(ZarrAlg::TerrainRgb(alg)) = spec.alg {
        let mut rgba = vec![0u8; final_plane.len() * 4];
        for (i, &val) in final_plane.iter().enumerate() {
            if val.is_finite() {
                let [r, g, b] = encode_terrain_pixel(alg, val);
                rgba[i * 4] = r;
                rgba[i * 4 + 1] = g;
                rgba[i * 4 + 2] = b;
                rgba[i * 4 + 3] = 255;
            }
        }
        if let Some(ref cf) = spec.color_formula {
            cf.apply_buffer_in_place(&mut rgba, 4);
        }
        return match fmt {
            OutputFormat::Npy => {
                let n = final_plane.len();
                let mut planar = vec![f32::NAN; n * 3];
                for i in 0..n {
                    if rgba[i * 4 + 3] > 0 {
                        planar[i] = f32::from(rgba[i * 4]);
                        planar[n + i] = f32::from(rgba[i * 4 + 1]);
                        planar[2 * n + i] = f32::from(rgba[i * 4 + 2]);
                    }
                }
                encode_npy_typed(
                    &planar,
                    3,
                    out_h as usize,
                    out_w as usize,
                    SampleType::Uint8,
                    None,
                    q.return_mask,
                )
            }
            OutputFormat::RawF32 => encode_geotiff_rgba_with_options(
                out_w,
                out_h,
                &rgba,
                dst_bounds,
                dst_epsg,
                q.return_mask,
                q.tiff_options,
            ),
            _ => encode_rgba_output(out_w as usize, out_h as usize, &rgba, fmt, q.return_mask),
        };
    }

    let styled_tif = fmt == OutputFormat::RawF32
        && (q.rescale.is_some()
            || q.colormap_explicit
            || spec.custom_cmap.is_some()
            || spec.color_formula.is_some());
    match fmt {
        OutputFormat::Npy => encode_zarr_npy(final_plane, out_w, out_h, q.return_mask),
        OutputFormat::RawF32 if !styled_tif => {
            let raw = f32_plane_to_le_bytes(final_plane);
            let kind = resolve_zarr_tif_dtype(src_dtype, q, Some(spec), is_temporal);
            encode_zarr_raw_tif(&raw, out_w, out_h, dst_bounds, dst_epsg, q, kind)
        }
        _ => {
            let mut rgba = vec![0u8; final_plane.len() * 4];
            let (rmin, rmax) = q.numeric_rescale().unwrap_or(default_rescale);
            let denom = if (rmax - rmin).abs() < 1e-12 {
                1.0
            } else {
                rmax - rmin
            };
            if let Some(ref custom) = spec.custom_cmap {
                let inv_range = 255.0 / denom;
                for (i, &val) in final_plane.iter().enumerate() {
                    if val.is_finite() {
                        let c = custom.lookup(val, rmin, inv_range);
                        rgba[i * 4] = c[0];
                        rgba[i * 4 + 1] = c[1];
                        rgba[i * 4 + 2] = c[2];
                        rgba[i * 4 + 3] = c[3];
                    }
                }
                if let Some(ref cf) = spec.color_formula {
                    cf.apply_buffer_in_place(&mut rgba, 4);
                }
            } else {
                let cmap = if !q.colormap_explicit {
                    default_cmap.unwrap_or_else(|| q.colormap())
                } else {
                    q.colormap()
                };
                let lut = cmap.lut();
                let cf_lut: Option<[u8; 256]> = spec.color_formula.as_ref().map(|cf| {
                    let mut t = [0u8; 256];
                    for (idx, slot) in t.iter_mut().enumerate() {
                        let (r, _, _) = cf.apply_rgb(idx as u8, idx as u8, idx as u8);
                        *slot = r;
                    }
                    t
                });
                let inv = 255.0 / cogzilla_kernel::safe_rescale_denom(rmin, rmax);
                for (i, &val) in final_plane.iter().enumerate() {
                    if val.is_finite() {
                        let mut idx = ((val - rmin) * inv).clamp(0.0, 255.0) as usize;
                        if let Some(ref t) = cf_lut {
                            idx = t[idx] as usize;
                        }
                        let c = lut.rgb[idx];
                        rgba[i * 4] = c[0];
                        rgba[i * 4 + 1] = c[1];
                        rgba[i * 4 + 2] = c[2];
                        rgba[i * 4 + 3] = 255;
                    }
                }
            }
            if fmt == OutputFormat::RawF32 {
                encode_geotiff_rgba_with_options(
                    out_w,
                    out_h,
                    &rgba,
                    dst_bounds,
                    dst_epsg,
                    q.return_mask,
                    q.tiff_options,
                )
            } else {
                encode_rgba_output(out_w as usize, out_h as usize, &rgba, fmt, q.return_mask)
            }
        }
    }
}

async fn handle_point(io: &Arc<cogzilla_io::CogStore>, q: &ZarrQuery, coords: &str) -> Result<Response<Full<Bytes>>, ZarrError> {
    if q.expression.is_some() {
        let spec = ZarrRenderSpec::from_query(q)?;
        if let Some(ref prog) = spec.expr
            && prog.halo_pixels() > 0
        {
            return Err(ZarrError::InvalidSelection {
                detail: format!(
                    "spatial operator '{}' requires a 2D neighborhood and cannot be evaluated on point queries",
                    prog.first_spatial_op_name().unwrap_or("focal")
                ),
            });
        }
    }
    let Some((xs, ys)) = coords.split_once(',') else {
        return Err(ZarrError::InvalidSelection {
            detail: format!("expected /zarr/point/{{lon}},{{lat}}, got {coords:?}"),
        });
    };
    let (Ok(px), Ok(py)) = (xs.trim().parse::<f64>(), ys.trim().parse::<f64>()) else {
        return Err(ZarrError::InvalidSelection {
            detail: format!("invalid coordinates {coords:?}"),
        });
    };
    let (store, hierarchy, _validator) = open_store_and_hierarchy(io, q).await?;
    let sel_var = select_variable(&hierarchy, q.group.as_deref(), q.variable.as_deref())?;
    let group = hierarchy.group(q.group.as_deref())?;
    let geo = resolve_geo(&store, &group, sel_var.meta).await?;
    let selection = resolve_zarr_selection(&store, &hierarchy, &group, &sel_var, q).await?;

    let (lon, lat) = if let Some(epsg) = q.coord_crs {
        let src_crs = CrsModel::from_epsg(epsg).map_err(|e| ZarrError::UnsupportedCrs {
            crs: format!("EPSG:{epsg}"),
            detail: e.to_string(),
        })?;
        let (lon, lat) = src_crs.to_lonlat_deg(px, py);
        let norm = normalize_geographic_lon(lon).ok_or_else(|| ZarrError::NotFound {
            key: format!("longitude {px} out of range"),
        })?;
        (norm, lat)
    } else {
        let lon = normalize_geographic_lon(px).ok_or_else(|| ZarrError::NotFound {
            key: format!("longitude {px} out of range"),
        })?;
        (lon, py)
    };

    let proj = crate::stats::point_batch::ZarrPointProjection::new(
        sel_var.meta,
        sel_var.dims.x_axis,
        sel_var.dims.y_axis,
        &geo,
    )?;
    let Some((col_f, row_f)) = proj.project_lonlat(lon, lat) else {
        return Err(ZarrError::NotFound {
            key: format!("point ({px}, {py}) outside Zarr dataset bounds"),
        });
    };
    let col = col_f.floor() as i32;
    let row = row_f.floor() as i32;
    if col < 0 || row < 0 || (col as i64) >= proj.ifd_w || (row as i64) >= proj.ifd_h {
        return Err(ZarrError::NotFound {
            key: format!("point ({px}, {py}) outside Zarr dataset bounds"),
        });
    }

    let caps = ZarrCaps::from_env();
    let wb = read_zarr_window_for_query(
        &store,
        &sel_var,
        &selection,
        col as u32,
        row as u32,
        (col as u32) + 1,
        (row as u32) + 1,
        1,
        &caps,
        q,
        None,
    )
    .await?;
    let refs = wb.block_refs();
    let src = configure_band_source(&wb, &refs, sel_var.meta.dtype, q, &selection);

    let val_json = if sel_var.meta.dtype.needs_f64() || selection.is_temporal() {
        let v = src.sample_f64_checked(col, row);
        if v.is_nan() { Value::Null } else { json!(v) }
    } else {
        let v = src.sample_checked(col, row);
        if v.is_nan() { Value::Null } else { json!(v) }
    };

    let body = json!({
        "coordinates": [px, py],
        "values": [val_json],
        "band_names": ["b1"],
    });
    Ok(json_ok(&body, "application/json"))
}

async fn handle_preview(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    dims: Option<(u32, u32)>,
    ext: Option<&str>,
    raw_query: &str,
    if_none_match: Option<&str>,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let _spec = ZarrRenderSpec::from_query(q)?;
    let (store, hierarchy, validator) = open_store_and_hierarchy(&engine.store, q).await?;
    let sel_var = select_variable(&hierarchy, q.group.as_deref(), q.variable.as_deref())?;
    let group = hierarchy.group(q.group.as_deref())?;
    let geo = resolve_geo(&store, &group, sel_var.meta).await?;
    let selection = resolve_zarr_selection(&store, &hierarchy, &group, &sel_var, q).await?;
    let mut q_res = q.clone();
    let auto_etag = match &selection {
        ZarrBandSelection::Single(_) => {
            crate::stats::auto_rescale::resolve_zarr_rescale(
                engine,
                &store,
                &hierarchy,
                &sel_var,
                q.group.as_deref(),
                q.variable.as_deref(),
                selection.single_band_idx(),
                &mut q_res.rescale,
                q.expression.as_deref(),
                q.algorithm.as_deref(),
                q.threshold,
                q.unscale,
                q.nodata,
                &validator,
            )
            .await?
        }
        ZarrBandSelection::Temporal(_) => {
            if q.rescale.as_ref().is_some_and(|r| r.is_percentile()) {
                return Err(ZarrError::InvalidSelection {
                    detail: "rescale=auto / percentile rescale is not supported with temporal_op".into(),
                });
            }
            None
        }
    };
    let q = &q_res;

    let ifd_w = sel_var.meta.shape[sel_var.dims.x_axis] as u32;
    let ifd_h = sel_var.meta.shape[sel_var.dims.y_axis] as u32;
    let (out_w, out_h) = match dims {
        Some((w, h)) => (w, h),
        None => {
            let max_s = q.max_size.unwrap_or(1024);
            if max_s == 0 || (ifd_w <= max_s && ifd_h <= max_s) {
                (ifd_w.min(2048), ifd_h.min(2048))
            } else {
                let scale = (max_s as f64) / (ifd_w.max(ifd_h) as f64);
                (
                    ((ifd_w as f64 * scale).round() as u32).max(1),
                    ((ifd_h as f64 * scale).round() as u32).max(1),
                )
            }
        }
    };

    let (fmt, content_type) = parse_output_format(ext, q.format.as_deref());
    let etag_key = match auto_etag {
        Some(tag) => format!("zarr:preview:{out_w}x{out_h}?{raw_query}#{validator}|{tag}"),
        None => format!("zarr:preview:{out_w}x{out_h}?{raw_query}#{validator}"),
    };
    render_zarr_rect(
        engine,
        q.url.as_deref().unwrap_or(""),
        &validator,
        &store,
        &sel_var,
        &geo,
        &selection,
        &geo.crs.model,
        geo.bounds,
        geo.crs.epsg.unwrap_or(4326),
        out_w,
        out_h,
        q,
        fmt,
        content_type,
        &etag_key,
        if_none_match,
        engine.gpu.as_deref().and_then(|g| g.temporal_cube_gpu()),
    )
    .await
}

fn reproject_bbox_between_crs(
    bbox: [f64; 4],
    src_crs: &CrsModel,
    dst_crs: &CrsModel,
) -> Result<[f64; 4], ZarrError> {
    let wgs_bbox = super::geo::bbox_to_wgs84(bbox, Some(src_crs)).map_err(|e| {
        ZarrError::InvalidSelection {
            detail: e.to_string(),
        }
    })?;
    super::geo::reproject_wgs84_bounds(wgs_bbox, dst_crs).map_err(|e| ZarrError::InvalidSelection {
        detail: e.to_string(),
    })
}

#[allow(clippy::too_many_arguments)]
async fn handle_bbox(
    engine: &Arc<TileEngine>,
    q: &ZarrQuery,
    bbox_str: &str,
    dims: Option<(u32, u32)>,
    ext: Option<&str>,
    raw_query: &str,
    if_none_match: Option<&str>,
) -> Result<Response<Full<Bytes>>, ZarrError> {
    let _spec = ZarrRenderSpec::from_query(q)?;
    let parts: Vec<f64> = bbox_str
        .split(',')
        .filter_map(|s| s.trim().parse::<f64>().ok())
        .collect();
    if parts.len() != 4 || parts.iter().any(|v| !v.is_finite()) {
        return Err(ZarrError::InvalidSelection {
            detail: format!("invalid bbox {bbox_str:?} (expected minx,miny,maxx,maxy)"),
        });
    }
    let (mut minx, miny, mut maxx, maxy) = (parts[0], parts[1], parts[2], parts[3]);
    let coord_epsg = q.coord_crs.unwrap_or(4326);
    let coord_crs = CrsModel::from_epsg(coord_epsg).map_err(|e| ZarrError::UnsupportedCrs {
        crs: format!("EPSG:{coord_epsg}"),
        detail: e.to_string(),
    })?;
    if coord_crs.is_geographic() && minx > maxx {
        maxx += 360.0;
    }
    if minx >= maxx || miny >= maxy {
        return Err(ZarrError::InvalidSelection {
            detail: format!("invalid bbox ordering ({minx},{miny},{maxx},{maxy})"),
        });
    }
    let _ = &mut minx;

    let dst_epsg = q.dst_crs.unwrap_or(coord_epsg);
    let dst_crs = if dst_epsg == coord_epsg {
        coord_crs.clone()
    } else {
        CrsModel::from_epsg(dst_epsg).map_err(|e| ZarrError::UnsupportedCrs {
            crs: format!("EPSG:{dst_epsg}"),
            detail: e.to_string(),
        })?
    };
    let dst_bounds = if dst_epsg == coord_epsg {
        [minx, miny, maxx, maxy]
    } else {
        reproject_bbox_between_crs([minx, miny, maxx, maxy], &coord_crs, &dst_crs)?
    };

    let (store, hierarchy, validator) = open_store_and_hierarchy(&engine.store, q).await?;
    let sel_var = select_variable(&hierarchy, q.group.as_deref(), q.variable.as_deref())?;
    let group = hierarchy.group(q.group.as_deref())?;
    let geo = resolve_geo(&store, &group, sel_var.meta).await?;
    let selection = resolve_zarr_selection(&store, &hierarchy, &group, &sel_var, q).await?;
    let mut q_res = q.clone();
    let auto_etag = match &selection {
        ZarrBandSelection::Single(_) => {
            crate::stats::auto_rescale::resolve_zarr_rescale(
                engine,
                &store,
                &hierarchy,
                &sel_var,
                q.group.as_deref(),
                q.variable.as_deref(),
                selection.single_band_idx(),
                &mut q_res.rescale,
                q.expression.as_deref(),
                q.algorithm.as_deref(),
                q.threshold,
                q.unscale,
                q.nodata,
                &validator,
            )
            .await?
        }
        ZarrBandSelection::Temporal(_) => {
            if q.rescale.as_ref().is_some_and(|r| r.is_percentile()) {
                return Err(ZarrError::InvalidSelection {
                    detail: "rescale=auto / percentile rescale is not supported with temporal_op".into(),
                });
            }
            None
        }
    };
    let q = &q_res;

    let (out_w, out_h) = dims.unwrap_or((256, 256));
    let (fmt, content_type) = parse_output_format(ext, q.format.as_deref());
    let etag_key = match auto_etag {
        Some(tag) => format!("zarr:bbox:{bbox_str}:{out_w}x{out_h}?{raw_query}#{validator}|{tag}"),
        None => format!("zarr:bbox:{bbox_str}:{out_w}x{out_h}?{raw_query}#{validator}"),
    };
    render_zarr_rect(
        engine,
        q.url.as_deref().unwrap_or(""),
        &validator,
        &store,
        &sel_var,
        &geo,
        &selection,
        &dst_crs,
        dst_bounds,
        dst_epsg,
        out_w,
        out_h,
        q,
        fmt,
        content_type,
        &etag_key,
        if_none_match,
        engine.gpu.as_deref().and_then(|g| g.temporal_cube_gpu()),
    )
    .await
}

// ============================================================================
// STAC format-polymorphic Zarr bridge (#715)
// ============================================================================

/// An opened, georeferenced, slice-pinned Zarr variable ready to participate in `/stac/*`
/// alongside `Arc<OpenedCog>` handles.
#[derive(Clone)]
pub(crate) struct OpenedZarrAsset {
    pub(crate) store: ServerZarrStore,
    pub(crate) store_url: String,
    pub(crate) validator: String,
    pub(crate) store_prefix: String,
    pub(crate) group_path: Option<String>,
    pub(crate) variable: String,
    pub(crate) meta: cogzilla_zarr::ArrayMeta,
    pub(crate) dims: cogzilla_zarr::ArrangedDims,
    pub(crate) pinned: Vec<(usize, u64)>,
    pub(crate) valid_min: Option<f64>,
    pub(crate) valid_max: Option<f64>,
    pub(crate) dtype: SampleType,
    pub(crate) geo: ZarrGeo,
    pub(crate) wgs84_bounds: [f64; 4],
}

/// Open a STAC Zarr asset via the shared `ZarrHierarchyCache` & `CogStore` pipeline (#715).
#[allow(clippy::too_many_arguments)]
pub(crate) async fn open_zarr_asset(
    io: &Arc<cogzilla_io::CogStore>,
    href: &str,
    variable_hint: Option<&str>,
    group_hint: Option<&str>,
    sel: &[String],
    bidx_0based: Option<u64>,
    decode_times: bool,
    cube_vars_hint: Option<&[String]>,
    require_pinned: bool,
) -> Result<Arc<OpenedZarrAsset>, crate::engine::EngineError> {
    let (store, hierarchy, validator) = open_store_and_hierarchy_url(io, href)
        .await
        .map_err(zarr_err_to_engine_err)?;
    let group = hierarchy
        .group(group_hint)
        .map_err(zarr_err_to_engine_err)?;

    let effective_var = match variable_hint {
        Some(v) => Some(v.to_string()),
        None => {
            let group_vars = group.data_variables();
            if group_vars.len() == 1 {
                Some(group_vars[0].clone())
            } else if let Some(hint_list) = cube_vars_hint {
                let matching: Vec<&String> = hint_list
                    .iter()
                    .filter(|v| group_vars.contains(v))
                    .collect();
                if matching.len() == 1 {
                    Some(matching[0].clone())
                } else {
                    None
                }
            } else {
                None
            }
        }
    };

    let sel_var = select_variable(&hierarchy, group_hint, effective_var.as_deref())
        .map_err(zarr_err_to_engine_err)?;
    let geo = resolve_geo(&store, &group, sel_var.meta)
        .await
        .map_err(zarr_err_to_engine_err)?;

    let pinned = if require_pinned {
        resolve_non_spatial_slices_parts(
            &store,
            &hierarchy,
            &group,
            &sel_var.name,
            sel_var.meta.rank(),
            &sel_var.dims,
            sel,
            bidx_0based,
            decode_times,
        )
        .await
        .map_err(zarr_err_to_engine_err)?
    } else {
        Vec::new()
    };

    let width = sel_var.meta.shape[sel_var.dims.x_axis] as u32;
    let height = sel_var.meta.shape[sel_var.dims.y_axis] as u32;
    let wgs84_bounds = geo
        .crs
        .model
        .wgs84_bounds(&geo.affine, None, width, height);

    Ok(Arc::new(OpenedZarrAsset {
        store,
        store_url: href.to_string(),
        validator,
        store_prefix: sel_var.store_prefix,
        group_path: group_hint.map(str::to_string),
        variable: sel_var.name,
        meta: sel_var.meta.clone(),
        dims: sel_var.dims,
        pinned,
        valid_min: sel_var.valid_min,
        valid_max: sel_var.valid_max,
        dtype: sel_var.meta.dtype,
        geo,
        wgs84_bounds,
    }))
}

/// Build `/stac/info` metadata JSON matching `/zarr/info` for a Zarr STAC asset.
pub(crate) fn build_zarr_asset_info_value(z: &OpenedZarrAsset) -> Value {
    let width = z.meta.shape[z.dims.x_axis] as u32;
    let height = z.meta.shape[z.dims.y_axis] as u32;
    let nodata_val = z.meta.effective_nodata();
    let (nodata_type, nodata_json) = match nodata_val {
        None => ("None", Value::Null),
        Some(v) if v.is_nan() => ("Nodata", Value::String("nan".into())),
        Some(v) => ("Nodata", json!(v)),
    };
    let non_spatial_dims: Vec<Value> = z
        .dims
        .non_spatial
        .iter()
        .map(|ns| json!({ "axis": ns.axis, "name": ns.name, "size": ns.len }))
        .collect();
    let mut info = json!({
        "bounds": z.geo.bounds,
        "wgs84_bounds": z.wgs84_bounds,
        "crs": z.geo.crs.description,
        "width": width,
        "height": height,
        "count": 1,
        "dtype": z.meta.dtype_label(),
        "driver": "Zarr",
        "nodata_type": nodata_type,
        "nodata_value": nodata_json,
        "band_metadata": [["b1", z.meta.attributes]],
        "band_descriptions": [["b1", z.variable]],
        "colorinterp": ["undefined"],
        "variable": z.variable,
        "group": z.group_path.as_deref().unwrap_or(""),
        "dimensions": z.meta.dimension_names,
        "non_spatial_dimensions": non_spatial_dims,
        "attributes": z.meta.attributes,
    });
    if let Some(vmin) = z.valid_min {
        info["valid_min"] = json!(vmin);
    }
    if let Some(vmax) = z.valid_max {
        info["valid_max"] = json!(vmax);
    }
    info
}

pub(crate) fn zarr_zoom_range(tms: &crate::tms::TmsDef, z: &OpenedZarrAsset) -> (u8, u8) {
    let w = z.meta.shape[z.dims.x_axis] as u32;
    let h = z.meta.shape[z.dims.y_axis] as u32;
    tms.zoom_range_for_cog(&z.geo.crs.model, &z.geo.affine, w, h, 1.0)
}

pub(crate) fn zarr_asset_covers_bbox(
    z: &OpenedZarrAsset,
    dst_crs: &CrsModel,
    dst_bounds: [f64; 4],
) -> bool {
    let Some(crs_to_pixel) = z.geo.affine.invert() else {
        return false;
    };
    let fw = z.meta.shape[z.dims.x_axis] as f64;
    let fh = z.meta.shape[z.dims.y_axis] as f64;
    let [min_x, min_y, max_x, max_y] = dst_bounds;
    let samples = 8usize;
    for py in 0..=samples {
        let fy = min_y + (max_y - min_y) * (py as f64 / samples as f64);
        for px in 0..=samples {
            let fx = min_x + (max_x - min_x) * (px as f64 / samples as f64);
            let (lon, lat) = dst_crs.to_lonlat_deg(fx, fy);
            if !lon.is_finite() || !lat.is_finite() {
                continue;
            }
            let (sx, sy) = z.geo.crs.model.from_lonlat_deg(lon, lat);
            if !sx.is_finite() || !sy.is_finite() {
                continue;
            }
            let (col, row) = crs_to_pixel.forward(sx, sy);
            if col >= -0.5 && col <= fw + 0.5 && row >= -0.5 && row <= fh + 0.5 {
                return true;
            }
        }
    }
    false
}

/// Sample an `OpenedZarrAsset` into an `(out_w * out_h)` `f32` plane over `(dst_bounds, dst_crs)`
/// for multi-asset STAC compositing & band math.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn sample_zarr_plane(
    engine: &TileEngine,
    z: &OpenedZarrAsset,
    dst_bounds: [f64; 4],
    dst_crs: &CrsModel,
    out_w: u32,
    out_h: u32,
    poly_mask: Option<&crate::stats::PolygonMask>,
    resample: ResampleMode,
    nodata_override: Option<f32>,
    unscale: bool,
) -> Result<Vec<f32>, crate::engine::EngineError> {
    let n_px = (out_w as usize) * (out_h as usize);
    let ifd_w = z.meta.shape[z.dims.x_axis] as u32;
    let ifd_h = z.meta.shape[z.dims.y_axis] as u32;
    let Some(built) = build_zarr_rect_coords(
        dst_crs,
        None,
        dst_bounds,
        &z.geo,
        ifd_w,
        ifd_h,
        out_w,
        out_h,
        0,
        poly_mask,
        false,
    )
    .map_err(zarr_err_to_engine_err)?
    else {
        return Ok(vec![f32::NAN; n_px]);
    };

    let caps = ZarrCaps::from_env();
    let wb = read_chunk_window_with_slices_and_caps(
        &z.store,
        &z.store_prefix,
        &z.meta,
        &z.dims,
        &z.pinned,
        built.wx0,
        built.wy0,
        built.wx1,
        built.wy1,
        16,
        &caps,
    )
    .await
    .map_err(zarr_err_to_engine_err)?;
    record_window_metrics(&wb);
    let refs = wb.block_refs();
    let mut src = wb.as_band_source(&refs);
    if !unscale {
        src.scale_offset = None;
    }
    if let Some(nd) = effective_zarr_nodata(z.dtype, nodata_override) {
        src = src.with_nodata_override(Some(nd));
    }

    if let Some(ref gpu) = engine.gpu {
        let zkey = crate::gpu_backend::ZarrGpuSourceKey {
            store_url: &z.store_url,
            store_validator: &z.validator,
            array_path: &z.store_prefix,
            pinned_slices: &z.pinned,
            temporal_op: None,
            temporal_slices: &[],
            lon_wrap_shift: u32::from(built.lon_wrap_shift),
        };
        let cache_key = crate::gpu_backend::GpuBackend::zarr_slab_key(&zkey, 0, &src);
        let coords = built.coords.as_bbox_coord_source(out_w as usize, out_h as usize);
        if let Some(crate::gpu_backend::GpuBboxResult::Bytes(raw)) = gpu.try_render_bbox(
            coords,
            &crate::gpu_backend::GpuBboxBands::Single {
                cache_key,
                src: &src,
            },
            &crate::gpu_backend::GpuBboxOutput::F32 { resample },
        ) {
            engine.stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
            return Ok(raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect());
        }
    }

    Ok(built
        .coords
        .sample_plane_cpu(&src, built.grid_w, built.grid_h, resample))
}

/// Footprint validity check for an `OpenedZarrAsset` without fetching chunks.
pub(crate) fn sample_zarr_footprint(
    z: &OpenedZarrAsset,
    dst_bounds: [f64; 4],
    dst_crs: &CrsModel,
    out_w: u32,
    out_h: u32,
    poly_mask: Option<&crate::stats::PolygonMask>,
) -> Vec<bool> {
    let n_px = (out_w as usize) * (out_h as usize);
    let mut out = vec![false; n_px];
    let Some(crs_to_pixel) = z.geo.affine.invert() else {
        return out;
    };
    let ifd_w = z.meta.shape[z.dims.x_axis] as f64;
    let ifd_h = z.meta.shape[z.dims.y_axis] as f64;
    let [min_x, min_y, max_x, max_y] = dst_bounds;
    let step_x = (max_x - min_x) / (out_w.max(1) as f64);
    let step_y = (max_y - min_y) / (out_h.max(1) as f64);
    let same_3857 =
        matches!(dst_crs, CrsModel::Epsg3857) && matches!(z.geo.crs.model, CrsModel::Epsg3857);
    let same_geo = dst_crs.is_wgs84_degrees() && z.geo.crs.model.is_wgs84_degrees();
    let min_lon_360 = z
        .geo
        .crs
        .model
        .geographic_0_360_min_lon(&z.geo.affine, ifd_w as u32);

    for py in 0..out_h as usize {
        let dy = max_y - (py as f64 + 0.5) * step_y;
        let row_off = py * (out_w as usize);
        for px in 0..out_w as usize {
            let dx = min_x + (px as f64 + 0.5) * step_x;
            if let Some(pm) = poly_mask {
                let (lon, lat) = dst_crs.to_lonlat_deg(dx, dy);
                if !lon.is_finite() || !lat.is_finite() || !pm.contains(lon, lat) {
                    continue;
                }
            }
            let (mut sx, sy) = if same_3857 || same_geo {
                (dx, dy)
            } else {
                let (lon, lat) = dst_crs.to_lonlat_deg(dx, dy);
                if !lon.is_finite() || !lat.is_finite() {
                    continue;
                }
                z.geo.crs.model.from_lonlat_deg(lon, lat)
            };
            if let Some(min_lon) = min_lon_360
                && sx < min_lon
            {
                sx += 360.0;
            }
            if sx.is_finite() && sy.is_finite() {
                let (col, row) = crs_to_pixel.forward(sx, sy);
                if col >= 0.0 && col < ifd_w && row >= 0.0 && row < ifd_h {
                    out[row_off + px] = true;
                }
            }
        }
    }
    out
}

/// Exact single-point query against an `OpenedZarrAsset`, returning `{coordinates, values, band_names}`.
pub(crate) async fn query_zarr_point_value(
    z: &OpenedZarrAsset,
    lon: f64,
    lat: f64,
    orig_x: f64,
    orig_y: f64,
    unscale: bool,
    nodata_override: Option<f32>,
) -> Result<Value, crate::engine::EngineError> {
    let norm_lon = normalize_geographic_lon(lon).ok_or_else(|| {
        crate::engine::EngineError::NotFound(format!("longitude {lon} out of range"))
    })?;
    let ifd_w = z.meta.shape[z.dims.x_axis] as i32;
    let ifd_h = z.meta.shape[z.dims.y_axis] as i32;
    let (mut sx, sy) = z.geo.crs.model.from_lonlat_deg(norm_lon, lat);
    if let Some(min_lon) = z
        .geo
        .crs
        .model
        .geographic_0_360_min_lon(&z.geo.affine, ifd_w as u32)
        && sx < min_lon
    {
        sx += 360.0;
    }
    let crs_to_pixel = z
        .geo
        .affine
        .invert()
        .ok_or_else(|| crate::engine::EngineError::BadRequest("singular Zarr affine".into()))?;
    let (col_f, row_f) = crs_to_pixel.forward(sx, sy);
    let col = col_f.floor() as i32;
    let row = row_f.floor() as i32;
    if !col_f.is_finite()
        || !row_f.is_finite()
        || col < 0
        || row < 0
        || col >= ifd_w
        || row >= ifd_h
    {
        return Err(crate::engine::EngineError::NotFound(format!(
            "point ({orig_x}, {orig_y}) outside Zarr dataset bounds"
        )));
    }

    let caps = ZarrCaps::from_env();
    let wb = read_chunk_window_with_slices_and_caps(
        &z.store,
        &z.store_prefix,
        &z.meta,
        &z.dims,
        &z.pinned,
        col as u32,
        row as u32,
        (col as u32) + 1,
        (row as u32) + 1,
        1,
        &caps,
    )
    .await
    .map_err(zarr_err_to_engine_err)?;
    let refs = wb.block_refs();
    let mut src = wb.as_band_source(&refs);
    if !unscale {
        src.scale_offset = None;
    }
    if let Some(nd) = effective_zarr_nodata(z.dtype, nodata_override) {
        src = src.with_nodata_override(Some(nd));
    }

    let val_json = if z.meta.dtype.needs_f64() {
        let v = src.sample_f64_checked(col, row);
        if v.is_nan() { Value::Null } else { json!(v) }
    } else {
        let v = src.sample_checked(col, row);
        if v.is_nan() { Value::Null } else { json!(v) }
    };

    Ok(json!({
        "coordinates": [orig_x, orig_y],
        "values": [val_json],
        "band_names": ["b1"],
    }))
}

/// Compute single-asset statistics JSON `{ "b1": ... }` for a Zarr STAC asset.
pub(crate) async fn compute_zarr_asset_stats(
    engine: &TileEngine,
    z: &OpenedZarrAsset,
    max_size: u32,
    unscale: bool,
    nodata_override: Option<f32>,
    opts: &crate::stats::StatsOptions,
) -> Result<Value, crate::engine::EngineError> {
    let ifd_w = z.meta.shape[z.dims.x_axis] as u32;
    let ifd_h = z.meta.shape[z.dims.y_axis] as u32;
    let eff_nodata = effective_zarr_nodata(z.dtype, nodata_override);
    if z.dtype.needs_f64() {
        let pixels = if max_size > 0 && (ifd_w > max_size || ifd_h > max_size) {
            let scale = (max_size as f64) / (ifd_w.max(ifd_h) as f64);
            let ow = ((ifd_w as f64 * scale).round() as u32).clamp(1, 4096);
            let oh = ((ifd_h as f64 * scale).round() as u32).clamp(1, 4096);
            let Some(built) = build_zarr_rect_coords(
                &z.geo.crs.model,
                z.geo.crs.epsg,
                z.geo.bounds,
                &z.geo,
                ifd_w,
                ifd_h,
                ow,
                oh,
                0,
                None,
                false,
            )
            .map_err(zarr_err_to_engine_err)?
            else {
                let stats = crate::stats::compute_f64_band_stats(&[], &z.variable, opts);
                return Ok(json!({ "b1": stats }));
            };
            let caps = ZarrCaps::from_env();
            let wb = read_chunk_window_with_slices_and_caps(
                &z.store,
                &z.store_prefix,
                &z.meta,
                &z.dims,
                &z.pinned,
                built.wx0,
                built.wy0,
                built.wx1,
                built.wy1,
                16,
                &caps,
            )
            .await
            .map_err(zarr_err_to_engine_err)?;
            record_window_metrics(&wb);
            let refs = wb.block_refs();
            let mut src = wb.as_band_source(&refs);
            if !unscale {
                src.scale_offset = None;
            }
            if let Some(nd) = eff_nodata {
                src = src.with_nodata_override(Some(nd));
            }
            built
                .coords
                .sample_plane_cpu_f64(&src, built.grid_w, built.grid_h, ResampleMode::Nearest)
        } else {
            let caps = ZarrCaps::from_env();
            let wb = read_chunk_window_with_slices_and_caps(
                &z.store,
                &z.store_prefix,
                &z.meta,
                &z.dims,
                &z.pinned,
                0,
                0,
                ifd_w,
                ifd_h,
                16,
                &caps,
            )
            .await
            .map_err(zarr_err_to_engine_err)?;
            record_window_metrics(&wb);
            let refs = wb.block_refs();
            let mut src = wb.as_band_source(&refs);
            if !unscale {
                src.scale_offset = None;
            }
            if let Some(nd) = eff_nodata {
                src = src.with_nodata_override(Some(nd));
            }
            let mut px = Vec::with_capacity((ifd_w as usize) * (ifd_h as usize));
            for r in 0..ifd_h as i32 {
                for c in 0..ifd_w as i32 {
                    px.push(src.sample_f64_checked(c, r));
                }
            }
            px
        };
        let stats = crate::stats::compute_f64_band_stats(&pixels, &z.variable, opts);
        return Ok(json!({ "b1": stats }));
    }
    let plane: Vec<f32> = if max_size > 0 && (ifd_w > max_size || ifd_h > max_size) {
        let scale = (max_size as f64) / (ifd_w.max(ifd_h) as f64);
        let ow = ((ifd_w as f64 * scale).round() as u32).clamp(1, 4096);
        let oh = ((ifd_h as f64 * scale).round() as u32).clamp(1, 4096);
        sample_zarr_plane(
            engine,
            z,
            z.geo.bounds,
            &z.geo.crs.model,
            ow,
            oh,
            None,
            ResampleMode::Nearest,
            eff_nodata,
            unscale,
        )
        .await?
    } else {
        let caps = ZarrCaps::from_env();
        let wb = read_chunk_window_with_slices_and_caps(
            &z.store,
            &z.store_prefix,
            &z.meta,
            &z.dims,
            &z.pinned,
            0,
            0,
            ifd_w,
            ifd_h,
            16,
            &caps,
        )
        .await
        .map_err(zarr_err_to_engine_err)?;
        record_window_metrics(&wb);
        let refs = wb.block_refs();
        let mut src = wb.as_band_source(&refs);
        if !unscale {
            src.scale_offset = None;
        }
        if let Some(nd) = eff_nodata {
            src = src.with_nodata_override(Some(nd));
        }
        let mut px = Vec::with_capacity((ifd_w as usize) * (ifd_h as usize));
        for r in 0..ifd_h as i32 {
            for c in 0..ifd_w as i32 {
                px.push(src.sample_checked(c, r));
            }
        }
        px
    };
    let stats = crate::stats::compute_f32_band_stats_with_engine(engine, &plane, &z.variable, opts);
    Ok(json!({ "b1": stats }))
}

/// Exact analytical coverage-weighted zonal statistics on a single Zarr STAC asset.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn compute_zarr_polygon_stats(
    engine: &TileEngine,
    z: &OpenedZarrAsset,
    mask: &crate::stats::PolygonMask,
    area_weighted: bool,
    unscale: bool,
    nodata_override: Option<f32>,
    opts: &crate::stats::StatsOptions,
) -> Result<Value, crate::engine::EngineError> {
    stats::compute_zarr_mask_stats_for_asset(
        engine,
        &z.store,
        &z.store_prefix,
        &z.variable,
        &z.meta,
        &z.dims,
        &z.geo,
        &z.pinned,
        mask,
        area_weighted,
        unscale,
        nodata_override,
        opts,
    )
    .await
    .map_err(zarr_err_to_engine_err)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_zarr::SUPPORTED_CODECS;

    /// Asserts every single row of #388's failure-to-HTTP-status table: both the status code AND
    /// that the JSON `detail` message names the offending thing.
    #[test]
    fn status_table_covers_every_row_of_issue_388() {
        let cases: Vec<(ZarrError, StatusCode, &str)> = vec![
            (
                ZarrError::NotAZarrStore {
                    searched: "zarr.json, .zmetadata, .zgroup, .zarray",
                },
                StatusCode::BAD_REQUEST,
                "zarr.json",
            ),
            (
                ZarrError::NotFound {
                    key: "s3://bucket/missing.zarr".into(),
                },
                StatusCode::NOT_FOUND,
                "missing.zarr",
            ),
            (
                ZarrError::UpstreamRefused {
                    key: "s3://private/store".into(),
                    status: 403,
                },
                StatusCode::FORBIDDEN,
                "403",
            ),
            (
                ZarrError::UpstreamTimeout {
                    key: "https://example.com/zarr.json".into(),
                    detail: "timed out".into(),
                },
                StatusCode::GATEWAY_TIMEOUT,
                "zarr.json",
            ),
            (
                ZarrError::UpstreamError {
                    key: "https://example.com/c/0/0".into(),
                    detail: "truncated".into(),
                },
                StatusCode::BAD_GATEWAY,
                "c/0/0",
            ),
            (
                ZarrError::AmbiguousVariable {
                    available: vec!["temp".into(), "precip".into()],
                },
                StatusCode::BAD_REQUEST,
                "precip",
            ),
            (
                ZarrError::SelOutOfRange {
                    dim: "time".into(),
                    requested: "2025-01-01".into(),
                    min: "2000-01-01".into(),
                    max: "2000-06-01".into(),
                },
                StatusCode::BAD_REQUEST,
                "2000-06-01",
            ),
            (
                ZarrError::InvalidSel {
                    detail: "conflicting sel methods for dimension \"time\"".into(),
                },
                StatusCode::BAD_REQUEST,
                "conflicting",
            ),
            (
                ZarrError::UnsupportedRank(1),
                StatusCode::BAD_REQUEST,
                "1",
            ),
            (
                ZarrError::IrregularGrid {
                    dim: "x".into(),
                    index: 3,
                    detail: "non-uniform spacing".into(),
                },
                StatusCode::BAD_REQUEST,
                "index 3",
            ),
            (
                ZarrError::UnsupportedCrs {
                    crs: "polyconic".into(),
                    detail: "not modelled".into(),
                },
                StatusCode::BAD_REQUEST,
                "polyconic",
            ),
            (
                ZarrError::UnsupportedCodec {
                    codec: "mystery".into(),
                    chunk_key: "c/0/0".into(),
                    supported: SUPPORTED_CODECS,
                },
                StatusCode::NOT_IMPLEMENTED,
                "zstd",
            ),
            (
                ZarrError::MissingChunk {
                    chunk_key: "temp/c/1/2".into(),
                },
                StatusCode::BAD_GATEWAY,
                "temp/c/1/2",
            ),
            (
                ZarrError::Codec {
                    codec: "sharding_indexed".into(),
                    chunk_key: "data/c/0/0".into(),
                    detail: "crc32c mismatch".into(),
                },
                StatusCode::BAD_GATEWAY,
                "data/c/0/0",
            ),
            (
                ZarrError::CapExceeded {
                    kind: "covering chunk count",
                    computed: 512,
                    cap: 256,
                },
                StatusCode::BAD_REQUEST,
                "512",
            ),
        ];

        for (err, expected_status, expected_substr) in cases {
            let resp = zarr_error_to_response(&err);
            assert_eq!(resp.status(), expected_status, "wrong status for {err}");
            assert!(
                err.to_string().contains(expected_substr),
                "message {:?} missing {:?}",
                err.to_string(),
                expected_substr
            );
        }
    }

    #[tokio::test]
    async fn zarr_remote_chunk_cache_singleflights_16_concurrent_misses() {
        let cache = Arc::new(ZarrRemoteChunkCache::new(1024 * 1024));
        let fetches = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut handles = Vec::new();
        for _ in 0..16 {
            let c = cache.clone();
            let f = fetches.clone();
            handles.push(tokio::spawn(async move {
                c.get_or_fetch("https://example.invalid/store.zarr/elev/0.0", || async {
                    f.fetch_add(1, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(10)).await;
                    Ok(Some(Bytes::from_static(b"chunk-payload")))
                })
                .await
                .unwrap()
                .unwrap()
            }));
        }
        for h in handles {
            assert_eq!(h.await.unwrap(), b"chunk-payload");
        }
        assert_eq!(
            fetches.load(Ordering::SeqCst),
            1,
            "16 concurrent misses must coalesce into 1 upstream fetch"
        );
        assert_eq!(cache.inflight.len(), 0, "idle inflight lock must be pruned");
    }

    #[test]
    fn encode_zarr_npy_writes_valid_header_and_rio_tiler_f32_mask() {
        let plane = [12.5f32, f32::NAN, -3.25, 0.0];
        let with_mask = encode_zarr_npy(&plane, 2, 2, true);
        let (shape, start) = cogzilla_kernel::f32_npy_shape(&with_mask)
            .expect("encode_zarr_npy must produce a valid <f4 .npy header");
        assert_eq!(shape, vec![2, 2, 2]);
        let vals: Vec<f32> = with_mask[start..]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        // Data plane: NaN replaced by 0.0, valid values preserved
        assert_eq!(&vals[0..4], &[12.5, 0.0, -3.25, 0.0]);
        // Mask plane: f32::MAX where valid, f32::MIN where masked
        assert_eq!(&vals[4..8], &[f32::MAX, f32::MIN, f32::MAX, f32::MAX]);

        let no_mask = encode_zarr_npy(&plane, 2, 2, false);
        let (shape_nm, start_nm) = cogzilla_kernel::f32_npy_shape(&no_mask)
            .expect("return_mask=false must produce a valid <f4 .npy header");
        assert_eq!(shape_nm, vec![1, 2, 2]);
        let vals_nm: Vec<f32> = no_mask[start_nm..]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(vals_nm, vec![12.5, 0.0, -3.25, 0.0]);
    }

    #[test]
    fn multiscale_downsample_factor_handles_cross_crs_mercator_over_epsg4326() {
        // 128x128 EPSG:4326 base level over 1 deg x 1 deg -> 0.0078125 deg/px
        let base_res = 1.0 / 128.0;
        let tms = require_tms("WebMercatorQuad").unwrap();
        let b_z10 = tms.tile_bounds(10, 163, 396, 0.0, 256).unwrap();
        let b_z5 = tms.tile_bounds(5, 5, 12, 0.0, 256).unwrap();
        let f_z10 = multiscale_downsample_factor(
            &CrsModel::Epsg3857,
            b_z10,
            256,
            &CrsModel::Geographic,
            base_res,
        );
        let f_z5 = multiscale_downsample_factor(
            &CrsModel::Epsg3857,
            b_z5,
            256,
            &CrsModel::Geographic,
            base_res,
        );
        // At z=10 (~152 m/px ~= 0.0011 deg/px), factor must be < 1.0 (selects finest level 0).
        assert!(f_z10 < 1.0, "expected z10 downsample < 1.0, got {f_z10}");
        // At z=5 (~4892 m/px ~= 0.035 deg/px), factor must be > 4.0 (selects 4x coarser overview).
        assert!(f_z5 > 4.0 && f_z5 < 8.0, "expected z5 downsample in (4, 8), got {f_z5}");
    }

    #[test]
    fn hierarchy_cache_evicts_coldest_entry_instead_of_clearing_all() {
        let cache = ZarrHierarchyCache::new();
        let max_open = 3usize;
        let dummy = Arc::new(ZarrHierarchy {
            version: cogzilla_zarr::ZarrVersion::V3,
            open_mode: cogzilla_zarr::OpenMode::V3Consolidated,
            nodes: std::collections::BTreeMap::new(),
        });
        let mk = |stamp: u64| CachedZarrStore {
            hierarchy: Arc::clone(&dummy),
            virtual_store: None,
            validator: "v1".into(),
            fetched_at: Instant::now(),
            last_used: AtomicU64::new(stamp),
        };

        for name in ["store_a", "store_b", "store_c"] {
            let stamp = cache.budget.touch();
            cache.insert_and_evict(name.into(), mk(stamp), max_open);
        }
        assert_eq!(cache.len(), max_open);

        // Touch store_a so store_b becomes the coldest entry.
        {
            let a = cache.map.get("store_a").unwrap();
            cache.touch(&a);
        }

        // Inserting the (max_open + 1)-th store evicts only the coldest entry (store_b),
        // leaving max_open (3) warm entries cached instead of flushing to 0.
        let stamp_d = cache.budget.touch();
        cache.insert_and_evict("store_d".into(), mk(stamp_d), max_open);
        assert_eq!(
            cache.len(),
            max_open,
            "opening max_open_uris + 1 stores must leave max_open_uris entries cached"
        );
        assert!(!cache.map.contains_key("store_b"), "coldest entry must be evicted");
        assert!(cache.map.contains_key("store_a"), "recently touched entry must survive");
        assert!(cache.map.contains_key("store_c"));
        assert!(cache.map.contains_key("store_d"));
    }

    #[test]
    fn zarr_query_parses_dst_crs_and_shape_mask() {
        let parsed = super::super::query::parse_zarr_request(
            "url=file:///tmp/x.zarr&coord_crs=EPSG:4326&dst_crs=EPSG:3857&shape_mask=false",
        );
        let super::super::query::FamilyParams::Zarr(zp) = parsed.family else {
            unreachable!()
        };
        let q = ZarrQuery::from_parts(parsed.common, *zp);
        assert_eq!(q.coord_crs, Some(4326));
        assert_eq!(q.dst_crs, Some(3857));
        assert!(!q.shape_mask);

        // Unsupported dst_crs preserves raw EPSG code so handlers return 400 instead of silently falling back.
        let bad = super::super::query::parse_zarr_request("dst_crs=EPSG:9999");
        let super::super::query::FamilyParams::Zarr(zp_bad) = bad.family else {
            unreachable!()
        };
        let q_bad = ZarrQuery::from_parts(bad.common, *zp_bad);
        assert_eq!(q_bad.dst_crs, Some(9999));
        assert!(q_bad.shape_mask, "shape_mask defaults to true");
        assert!(q_bad.area_weighted, "area_weighted defaults to true");

        let st = super::super::query::parse_zarr_request(
            "categorical=true&c=10&c=20&p=10&p=90&histogram_bins=5&histogram_range=0,100&area_weighted=false",
        );
        let super::super::query::FamilyParams::Zarr(zp_st) = st.family else {
            unreachable!()
        };
        let q_st = ZarrQuery::from_parts(st.common, *zp_st);
        assert!(!q_st.area_weighted);
        let opts = q_st.stats_opts.expect("valid stats opts");
        assert!(opts.categorical);
        assert_eq!(opts.categories, Some(vec![10.0, 20.0]));
        assert_eq!(opts.percentiles, vec![10.0, 90.0]);
        assert_eq!(opts.histogram_bins, 5);
        assert_eq!(opts.histogram_range, Some((0.0, 100.0)));
    }

    #[test]
    fn reproject_bbox_between_crs_handles_4326_to_3857_and_back() {
        let wgs = [-122.5, 37.5, -122.0, 38.0];
        let m = reproject_bbox_between_crs(wgs, &CrsModel::Geographic, &CrsModel::Epsg3857)
            .expect("4326 -> 3857");
        assert!(m[0] < m[2] && m[1] < m[3]);
        assert!((m[0] - (-13636637.0)).abs() < 2000.0);
        let back = reproject_bbox_between_crs(m, &CrsModel::Epsg3857, &CrsModel::Geographic)
            .expect("3857 -> 4326");
        for i in 0..4 {
            assert!(
                (back[i] - wgs[i]).abs() < 1e-4,
                "roundtrip mismatch at {i}: {} vs {}",
                back[i],
                wgs[i]
            );
        }
    }

    #[tokio::test]
    async fn shard_index_cache_deduplicates_concurrent_fetches_and_bounds_memory() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let cache = Arc::new(ZarrShardIndexCache::new(64));
        let calls = Arc::new(AtomicUsize::new(0));

        // 8 concurrent callers for the same shard footer should trigger exactly 1 upstream fetch.
        let mut handles = Vec::new();
        for _ in 0..8 {
            let c = Arc::clone(&cache);
            let n = Arc::clone(&calls);
            handles.push(tokio::spawn(async move {
                c.get_or_fetch("https://example.com/c/0/0#suffix:16", || async move {
                    n.fetch_add(1, Ordering::SeqCst);
                    tokio::time::sleep(std::time::Duration::from_millis(15)).await;
                    Ok(Some((Bytes::from(vec![7u8; 16]), 4096)))
                })
                .await
                .unwrap()
            }));
        }
        for h in handles {
            let (raw, tot) = h.await.unwrap().unwrap();
            assert_eq!(raw.len(), 16);
            assert_eq!(tot, 4096);
        }
        assert_eq!(calls.load(Ordering::SeqCst), 1, "singleflight must collapse 8 callers to 1 fetch");

        // Overflow the 64-byte budget with 6× 16-byte entries and verify eviction bounds memory.
        for i in 0..6 {
            cache.put(Arc::from(format!("k{i}")), Bytes::from(vec![i as u8; 16]), 1024);
        }
        assert!(cache.map.len() <= 4, "LRU budget must cap entries to <= 4 (64B / 16B)");
        cache.clear();
        assert!(cache.map.is_empty());
    }

    #[test]
    fn zarr_render_spec_applies_algorithms_expr_colormap_and_color_formula() {
        let parse_q = |qs: &str| {
            let parsed = super::super::query::parse_zarr_request(qs);
            let super::super::query::FamilyParams::Zarr(zp) = parsed.family else {
                unreachable!()
            };
            ZarrQuery::from_parts(parsed.common, *zp)
        };

        // 1. Unknown algorithm and invalid expression/color_formula must fail validation.
        for bad_qs in [
            "url=/tmp/a.zarr&algorithm=not_an_alg",
            "url=/tmp/a.zarr&expression=b1+b2",
            "url=/tmp/a.zarr&color_formula=NotAFormula 1.0",
            "url=/tmp/a.zarr&colormap={bad_json}",
        ] {
            let q = parse_q(bad_qs);
            assert!(
                ZarrRenderSpec::from_query(&q).is_err(),
                "expected ZarrRenderSpec error for {bad_qs}"
            );
        }

        // 2. Expression b1*2+5 transforms plane values exactly in .npy output.
        let q_expr = parse_q("url=/tmp/a.zarr&expression=b1*2+5");
        let spec_expr = ZarrRenderSpec::from_query(&q_expr).unwrap();
        let plane = vec![10.0f32, 20.0, 30.0, 40.0];
        let npy = encode_zarr_plane(
            &plane,
            2,
            2,
            [0.0, 0.0, 2.0, 2.0],
            3857,
            &q_expr,
            &spec_expr,
            OutputFormat::Npy,
        );
        // Header ends at newline; data is 4 f32s + 4 mask f32s.
        let hdr_end = npy.iter().position(|&b| b == b'\n').unwrap() + 1;
        let vals: Vec<f32> = npy[hdr_end..hdr_end + 16]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        assert_eq!(vals, vec![25.0, 45.0, 65.0, 85.0]);

        // 3. Slope on a 45-degree ramp (dz/dx = 1.0, dz/dy = 0.0) produces 45.0 deg.
        let q_slope = parse_q("url=/tmp/a.zarr&algorithm=slope");
        let spec_slope = ZarrRenderSpec::from_query(&q_slope).unwrap();
        let ramp: Vec<f32> = (0..9).map(|i| (i % 3) as f32).collect();
        let npy_s = encode_zarr_plane(
            &ramp,
            3,
            3,
            [0.0, 0.0, 3.0, 3.0],
            3857,
            &q_slope,
            &spec_slope,
            OutputFormat::Npy,
        );
        let hdr_s = npy_s.iter().position(|&b| b == b'\n').unwrap() + 1;
        let center_slope = f32::from_le_bytes([
            npy_s[hdr_s + 16],
            npy_s[hdr_s + 17],
            npy_s[hdr_s + 18],
            npy_s[hdr_s + 19],
        ]);
        assert!((center_slope - 45.0).abs() < 1e-3, "expected 45 deg slope, got {center_slope}");

        // 4. Hillshade PNG differs from raw PNG on a sloped ramp.
        let q_raw = parse_q("url=/tmp/a.zarr");
        let spec_raw = ZarrRenderSpec::from_query(&q_raw).unwrap();
        let png_raw = encode_zarr_plane(&ramp, 3, 3, [0.0, 0.0, 3.0, 3.0], 3857, &q_raw, &spec_raw, OutputFormat::Png);

        let q_hs = parse_q("url=/tmp/a.zarr&algorithm=hillshade");
        let spec_hs = ZarrRenderSpec::from_query(&q_hs).unwrap();
        let png_hs = encode_zarr_plane(&ramp, 3, 3, [0.0, 0.0, 3.0, 3.0], 3857, &q_hs, &spec_hs, OutputFormat::Png);
        assert_ne!(png_raw, png_hs, "hillshade PNG must differ from raw unshaded PNG");

        let q_mhs = parse_q("url=/tmp/a.zarr&algorithm=multidirectional_hillshade");
        let spec_mhs = ZarrRenderSpec::from_query(&q_mhs).unwrap();
        let png_mhs = encode_zarr_plane(&ramp, 3, 3, [0.0, 0.0, 3.0, 3.0], 3857, &q_mhs, &spec_mhs, OutputFormat::Png);
        assert_ne!(png_raw, png_mhs, "multidirectional_hillshade PNG must differ from raw PNG");

        let q_sr = parse_q("url=/tmp/a.zarr&algorithm=shaded_relief&rescale=0,2&multidirectional=true&blend_intensity=0.7");
        let spec_sr = ZarrRenderSpec::from_query(&q_sr).unwrap();
        let png_sr = encode_zarr_plane(&ramp, 3, 3, [0.0, 0.0, 3.0, 3.0], 3857, &q_sr, &spec_sr, OutputFormat::Png);
        assert!(matches!(png_sr[25], 2 | 6));
        assert_ne!(png_sr, png_raw, "shaded_relief PNG must differ from raw PNG");
        let npy_sr = encode_zarr_plane(&ramp, 3, 3, [0.0, 0.0, 3.0, 3.0], 3857, &q_sr, &spec_sr, OutputFormat::Npy);
        let npy_sr_hdr = std::str::from_utf8(&npy_sr[10..npy_sr.iter().position(|&b| b == b'\n').unwrap() + 1]).unwrap();
        assert!(npy_sr_hdr.contains("'descr': '|u1'"), "shaded_relief NPY must be uint8, got {npy_sr_hdr}");
        assert!(npy_sr_hdr.contains("'shape': (4, 3, 3)"), "shaded_relief NPY must be (4, H, W), got {npy_sr_hdr}");

        // 4b. Curvature on oblique z = 1e-3 * x * y evaluates z_xy != 0 (Gaussian = -1e-6) and
        // scales EPSG:4326 geographic degree boxes into metres^-1.
        let saddle: Vec<f32> = (0..9)
            .map(|i| {
                let x = ((i % 3) as f64 - 1.0) * 10.0;
                let y = (1.0 - (i / 3) as f64) * 10.0;
                (1e-3 * x * y) as f32
            })
            .collect();
        let q_kg = parse_q("url=/tmp/a.zarr&algorithm=curvature&algorithm_params=%7B%22kind%22%3A%22gaussian%22%7D");
        let spec_kg = ZarrRenderSpec::from_query(&q_kg).unwrap();
        let npy_kg = encode_zarr_plane(&saddle, 3, 3, [0.0, 0.0, 30.0, 30.0], 3857, &q_kg, &spec_kg, OutputFormat::Npy);
        let hdr_kg = npy_kg.iter().position(|&b| b == b'\n').unwrap() + 1;
        let center_k = f32::from_le_bytes(npy_kg[hdr_kg + 16..hdr_kg + 20].try_into().unwrap());
        assert!((center_k + 1e-6).abs() < 1e-8, "zarr gaussian saddle expected -1e-6, got {center_k}");
        // EPSG:4326 degree grid around equator -> metres conversion scales down deg^2 to physical m^-1.
        let npy_geo = encode_zarr_plane(&saddle, 3, 3, [0.0, 0.0, 0.0003, 0.0003], 4326, &q_kg, &spec_kg, OutputFormat::Npy);
        let hdr_g = npy_geo.iter().position(|&b| b == b'\n').unwrap() + 1;
        let center_kg = f32::from_le_bytes(npy_geo[hdr_g + 16..hdr_g + 20].try_into().unwrap());
        assert!(center_kg.abs() > 0.0 && center_kg.abs() < 1e-4, "4326 Gaussian must stay in m^-2, got {center_kg}");
        // Default PNG colormap for curvature uses diverging rdbu_r (different from viridis).
        let q_cm = parse_q("url=/tmp/a.zarr&algorithm=curvature");
        let spec_cm = ZarrRenderSpec::from_query(&q_cm).unwrap();
        let png_cm = encode_zarr_plane(&saddle, 3, 3, [0.0, 0.0, 30.0, 30.0], 3857, &q_cm, &spec_cm, OutputFormat::Png);
        assert_eq!(&png_cm[0..4], b"\x89PNG");

        // 4c. TRI, Roughness, and TPI match GDAL 3x3 exact formulas in Zarr.
        let spike: Vec<f32> = vec![10.0, 12.0, 14.0, 8.0, 25.0, 11.0, 6.0, 9.0, 15.0];
        for (qs, expected) in [
            ("url=/tmp/a.zarr&algorithm=roughness", 19.0f32),
            ("url=/tmp/a.zarr&algorithm=tpi", 14.375f32),
        ] {
            let q = parse_q(qs);
            let sp = ZarrRenderSpec::from_query(&q).unwrap();
            let npy = encode_zarr_plane(&spike, 3, 3, [0.0, 0.0, 3.0, 3.0], 3857, &q, &sp, OutputFormat::Npy);
            let h = npy.iter().position(|&b| b == b'\n').unwrap() + 1;
            let got = f32::from_le_bytes(npy[h + 16..h + 20].try_into().unwrap());
            assert!((got - expected).abs() < 1e-4, "{qs}: got={got} want={expected}");
        }

        // 5. Rescaled custom JSON colormap must scale [rmin, rmax] -> [0, 255] (inv_range = 255 / denom),
        // producing the exact same PNG as direct lookup on [0.0, 255.0].
        let cm_qs = "colormap=%7B%220%22%3A%5B255%2C0%2C0%2C255%5D%2C%22255%22%3A%5B0%2C0%2C255%2C255%5D%7D";
        let q_cm_rescaled = parse_q(&format!("url=/tmp/a.zarr&rescale=0,100&{cm_qs}"));
        let spec_cm_rescaled = ZarrRenderSpec::from_query(&q_cm_rescaled).unwrap();
        let png_cm_rescaled = encode_zarr_plane(
            &[0.0, 100.0],
            2,
            1,
            [0.0, 0.0, 2.0, 1.0],
            3857,
            &q_cm_rescaled,
            &spec_cm_rescaled,
            OutputFormat::Png,
        );
        let q_cm_direct = parse_q(&format!("url=/tmp/a.zarr&{cm_qs}"));
        let spec_cm_direct = ZarrRenderSpec::from_query(&q_cm_direct).unwrap();
        let png_cm_direct = encode_zarr_plane(
            &[0.0, 255.0],
            2,
            1,
            [0.0, 0.0, 2.0, 1.0],
            3857,
            &q_cm_direct,
            &spec_cm_direct,
            OutputFormat::Png,
        );
        assert_eq!(
            png_cm_rescaled, png_cm_direct,
            "rescaled custom JSON colormap [0, 100] must match direct lookup [0, 255]"
        );

        // 6. Color formula modifies rendered PNG bytes.
        let q_cf = parse_q("url=/tmp/a.zarr&rescale=0,255&color_formula=Gamma%20RGB%202.0");
        let spec_cf = ZarrRenderSpec::from_query(&q_cf).unwrap();
        let png_base = encode_zarr_plane(&[64.0, 128.0], 2, 1, [0.0, 0.0, 2.0, 1.0], 3857, &q_raw, &spec_raw, OutputFormat::Png);
        let png_cf = encode_zarr_plane(&[64.0, 128.0], 2, 1, [0.0, 0.0, 2.0, 1.0], 3857, &q_cf, &spec_cf, OutputFormat::Png);
        assert_ne!(png_base, png_cf, "color_formula must alter rendered PNG");

        // 7. Terrarium on .npy produces 4-band uint8 (R, G, B, mask) and on .tif produces RGBA GeoTIFF.
        let q_ter = parse_q("url=/tmp/a.zarr&algorithm=terrarium");
        let spec_ter = ZarrRenderSpec::from_query(&q_ter).unwrap();
        let npy_ter = encode_zarr_plane(&[100.0, 200.5], 2, 1, [0.0, 0.0, 2.0, 1.0], 3857, &q_ter, &spec_ter, OutputFormat::Npy);
        let hdr_t = npy_ter.iter().position(|&b| b == b'\n').unwrap() + 1;
        let hdr_str = std::str::from_utf8(&npy_ter[10..hdr_t]).unwrap();
        assert!(hdr_str.contains("'|u1'") && hdr_str.contains("(4, 1, 2)"), "expected (4,1,2) u8 npy, got {hdr_str}");
        let body_t = &npy_ter[hdr_t..];
        assert_eq!(body_t.len(), 8);
        // Pixel 0: 100.0m -> (128, 100, 0); Pixel 1: 200.5m -> (128, 200, 128); mask = 255, 255
        assert_eq!(body_t, &[128, 128, 100, 200, 0, 128, 255, 255]);
        let tif_ter = encode_zarr_plane(&[100.0, 200.5], 2, 1, [0.0, 0.0, 2.0, 1.0], 3857, &q_ter, &spec_ter, OutputFormat::RawF32);
        assert_eq!(&tif_ter[..2], b"II", "terrarium .tif must emit valid little-endian GeoTIFF");
    }

    #[tokio::test]
    async fn virtual_zarr_coalesces_adjacent_http_byteranges_under_default_config_and_blocks_file_pivot() {
        use cogzilla_zarr::{
            ArrayMeta, ChunkKeyEncoding, ChunkLocation, CodecSpec, Endianness,
            VirtualChunkResolver, VirtualZarrStore, ZarrError, ZarrStore, ZarrVersion,
            hdf5_fletcher32, read_chunk_window,
        };
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        // Construct a single NetCDF4-like remote payload with two contiguous fletcher32-protected chunks.
        let c0_vals: [f32; 4] = [11.0, 22.0, 33.0, 44.0];
        let c1_vals: [f32; 4] = [55.0, 66.0, 77.0, 88.0];
        let mk = |vs: [f32; 4]| {
            let mut b: Vec<u8> = vs.iter().flat_map(|v| v.to_le_bytes()).collect();
            b.extend_from_slice(&hdf5_fletcher32(&b).to_le_bytes());
            b
        };
        let c0 = mk(c0_vals);
        let c1 = mk(c1_vals);
        let mut blob = Vec::new();
        blob.extend_from_slice(&c0);
        blob.extend_from_slice(&c1);
        let blob = Arc::new(blob);

        let range_requests = Arc::new(AtomicU64::new(0));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let blob_srv = Arc::clone(&blob);
        let rr_srv = Arc::clone(&range_requests);
        let srv = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let blob_h = Arc::clone(&blob_srv);
                let rr_h = Arc::clone(&rr_srv);
                tokio::spawn(async move {
                    let mut buf = [0u8; 4096];
                    while let Ok(n) = sock.read(&mut buf).await {
                        if n == 0 {
                            break;
                        }
                        let req_str = String::from_utf8_lossy(&buf[..n]);
                        let mut range_hdr = None;
                        for line in req_str.lines() {
                            if let Some((k, v)) = line.split_once(':')
                                && k.trim().eq_ignore_ascii_case("range")
                            {
                                range_hdr = Some(v.trim().to_string());
                            }
                        }
                        let (status, body) = if let Some(r) = range_hdr {
                            rr_h.fetch_add(1, Ordering::Relaxed);
                            let spec = r.strip_prefix("bytes=").unwrap();
                            let (s_str, e_str) = spec.split_once('-').unwrap();
                            let s: usize = s_str.parse().unwrap();
                            let e: usize = e_str.parse::<usize>().unwrap().min(blob_h.len() - 1);
                            (
                                format!(
                                    "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {s}-{e}/{}\r\nContent-Length: {}\r\n\r\n",
                                    blob_h.len(),
                                    e - s + 1
                                ),
                                blob_h[s..=e].to_vec(),
                            )
                        } else {
                            (
                                format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", blob_h.len()),
                                blob_h.as_ref().clone(),
                            )
                        };
                        if sock.write_all(status.as_bytes()).await.is_err()
                            || sock.write_all(&body).await.is_err()
                        {
                            break;
                        }
                    }
                });
            }
        });

        struct RemoteResolver {
            data_uri: Arc<str>,
            c0_len: u64,
            c1_len: u64,
        }
        impl VirtualChunkResolver for RemoteResolver {
            fn resolve_chunk<'a>(
                &'a self,
                key: &'a str,
            ) -> BoxFuture<'a, Result<Option<ChunkLocation>, ZarrError>> {
                let loc = match key {
                    "t/0.0" => Some(ChunkLocation::ByteRange {
                        uri: Arc::clone(&self.data_uri),
                        offset: 0,
                        length: self.c0_len,
                    }),
                    "t/0.1" => Some(ChunkLocation::ByteRange {
                        uri: Arc::clone(&self.data_uri),
                        offset: self.c0_len,
                        length: self.c1_len,
                    }),
                    "t/evil" => Some(ChunkLocation::ByteRange {
                        uri: Arc::from("file:///etc/passwd"),
                        offset: 0,
                        length: 16,
                    }),
                    _ => None,
                };
                Box::pin(async move { Ok(loc) })
            }
        }

        // Default CogStore (COGZILLA_RANGE_COALESCE_MS = 0): batch coalescing still collapses adjacent chunks!
        let io = Arc::new(cogzilla_io::CogStore::new(8 * 1024 * 1024));
        let server_store = ServerZarrStore::from_url(&format!("http://{addr}/manifest.json"), io).unwrap();
        let data_uri: Arc<str> = Arc::from(format!("http://{addr}/granule.nc"));
        let vstore = VirtualZarrStore::new(
            server_store,
            RemoteResolver {
                data_uri,
                c0_len: c0.len() as u64,
                c1_len: c1.len() as u64,
            },
            true,
        );

        let meta = ArrayMeta {
            version: ZarrVersion::V2,
            shape: vec![2, 4],
            chunk_shape: vec![2, 2],
            dtype: cogzilla_raster::SampleType::Float32,
            string_dtype: None,
            endianness: Endianness::Little,
            fill_value: None,
            codecs: vec![CodecSpec {
                name: "fletcher32".into(),
                configuration: Value::Null,
            }],
            chunk_key: ChunkKeyEncoding::V2 { separator: '.' },
            dimension_names: None,
            attributes: std::collections::BTreeMap::new(),
            order_f: false,
        };

        let blocks = read_chunk_window(&vstore, "t", &meta, 0, 0, 4, 2).await.unwrap();
        assert_eq!(blocks.blocks.len(), 2);
        assert_eq!(blocks.blocks[0].as_ref().unwrap().data.get_f32(0), 11.0);
        assert_eq!(blocks.blocks[1].as_ref().unwrap().data.get_f32(3), 88.0);
        assert_eq!(
            range_requests.load(Ordering::Relaxed),
            1,
            "adjacent virtual ByteRange chunks must coalesce into 1 HTTP Range GET even with default COGZILLA_RANGE_COALESCE_MS=0"
        );

        // Remote->local SSRF pivot must return 403 even when COGZILLA_ALLOWED_URL_PREFIXES is unset.
        let err = vstore.get_external_ranges("file:///etc/passwd", &[(0, 16)]).await.unwrap_err();
        assert_eq!(classify_zarr_error(&err).status(), StatusCode::FORBIDDEN);
        let err_local = vstore.get_external_ranges("/etc/passwd", &[(0, 16)]).await.unwrap_err();
        assert_eq!(classify_zarr_error(&err_local).status(), StatusCode::FORBIDDEN);

        srv.abort();
    }

    #[tokio::test]
    async fn kerchunk_json_serves_info_tiles_point_with_fletcher32_and_range_coalescing() {
        use cogzilla_zarr::hdf5_fletcher32;
        use http_body_util::BodyExt;
        use std::collections::HashMap;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        fn b64(data: &[u8]) -> String {
            const TAB: &[u8; 64] =
                b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
            for chunk in data.chunks(3) {
                let b0 = chunk[0] as usize;
                let b1 = *chunk.get(1).unwrap_or(&0) as usize;
                let b2 = *chunk.get(2).unwrap_or(&0) as usize;
                let n = (b0 << 16) | (b1 << 8) | b2;
                out.push(TAB[(n >> 18) & 63] as char);
                out.push(TAB[(n >> 12) & 63] as char);
                out.push(if chunk.len() > 1 { TAB[(n >> 6) & 63] as char } else { '=' });
                out.push(if chunk.len() > 2 { TAB[n & 63] as char } else { '=' });
            }
            out
        }

        let mk_f32_fletcher_zlib = |vals: &[f32]| {
            let mut raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            raw.extend_from_slice(&hdf5_fletcher32(&raw).to_le_bytes());
            cogzilla_codec::compress_zlib(&raw).unwrap()
        };
        // 32x32 virtual NetCDF4/HDF5 SST field tiled into four 16x16 chunks with varied Kerchunk
        // backing forms (2x coalesced ByteRange in granule.nc, 1x inline base64, 1x WholeObject).
        let mut q0 = Vec::with_capacity(256);
        let mut q1 = Vec::with_capacity(256);
        let mut q2 = Vec::with_capacity(256);
        let mut q3 = Vec::with_capacity(256);
        for r in 0..32usize {
            for c in 0..32usize {
                let x = (c as f32) / 31.0;
                let y = (r as f32) / 31.0;
                let v = 10.0
                    + 70.0 * (0.5 + 0.5 * ((x * 4.5).sin() * (y * 3.8).cos()))
                    + 20.0 * (1.0 - y);
                match (r < 16, c < 16) {
                    (true, true) => q0.push(v),
                    (true, false) => q1.push(v),
                    (false, true) => q2.push(v),
                    (false, false) => q3.push(v),
                }
            }
        }
        // Known sample at (lon=1.0, lat=1.0) -> col=16, row=15 -> q1[15*16 + 0] = q1[240].
        q1[15 * 16] = 35.0;

        let c0 = mk_f32_fletcher_zlib(&q0);
        let c1 = mk_f32_fletcher_zlib(&q1);
        let c2_inline = mk_f32_fletcher_zlib(&q2);
        let c3_whole = mk_f32_fletcher_zlib(&q3);

        let mut nc_blob = Vec::new();
        nc_blob.extend_from_slice(&c0);
        nc_blob.extend_from_slice(&c1);

        let lat_bytes: Vec<u8> = (0..32)
            .map(|r| 31.0f64 - (r as f64) * 2.0)
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let lon_bytes: Vec<u8> = (0..32)
            .map(|c| -31.0f64 + (c as f64) * 2.0)
            .flat_map(|v| v.to_le_bytes())
            .collect();

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let manifest = serde_json::json!({
            "version": 1,
            "templates": {
                "cdn": format!("http://{addr}/netcdf")
            },
            "refs": {
                ".zgroup": r#"{"zarr_format":2}"#,
                "lat/.zarray": r#"{"zarr_format":2,"shape":[32],"chunks":[32],"dtype":"<f8","fill_value":null,"order":"C","compressor":null}"#,
                "lat/.zattrs": r#"{"_ARRAY_DIMENSIONS":["lat"],"units":"degrees_north"}"#,
                "lat/0": format!("base64:{}", b64(&lat_bytes)),
                "lon/.zarray": r#"{"zarr_format":2,"shape":[32],"chunks":[32],"dtype":"<f8","fill_value":null,"order":"C","compressor":null}"#,
                "lon/.zattrs": r#"{"_ARRAY_DIMENSIONS":["lon"],"units":"degrees_east"}"#,
                "lon/0": format!("base64:{}", b64(&lon_bytes)),
                "temp/.zarray": r#"{"zarr_format":2,"shape":[32,32],"chunks":[16,16],"dtype":"<f4","fill_value":"NaN","order":"C","dimension_separator":".","filters":[{"id":"fletcher32"}],"compressor":{"id":"zlib","level":6}}"#,
                "temp/.zattrs": r#"{"_ARRAY_DIMENSIONS":["lat","lon"],"units":"K"}"#,
                "temp/0.0": ["{{cdn}}/granule.nc", 0, c0.len()],
                "temp/0.1": ["{{cdn}}/granule.nc", c0.len(), c1.len()],
                "temp/1.0": format!("base64:{}", b64(&c2_inline)),
                "temp/1.1": ["./whole_c3.bin"]
            }
        });
        let manifest_bytes = serde_json::to_vec(&manifest).unwrap();

        let mut routes: HashMap<String, Vec<u8>> = HashMap::new();
        routes.insert("/refs.json".into(), manifest_bytes);
        routes.insert("/netcdf/granule.nc".into(), nc_blob);
        routes.insert("/whole_c3.bin".into(), c3_whole);
        let routes = Arc::new(routes);

        let manifest_gets = Arc::new(AtomicU64::new(0));
        let granule_range_gets = Arc::new(AtomicU64::new(0));

        let routes_srv = Arc::clone(&routes);
        let mg_srv = Arc::clone(&manifest_gets);
        let gr_srv = Arc::clone(&granule_range_gets);
        let srv = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let routes_h = Arc::clone(&routes_srv);
                let mg_h = Arc::clone(&mg_srv);
                let gr_h = Arc::clone(&gr_srv);
                tokio::spawn(async move {
                    let mut buf = [0u8; 8192];
                    while let Ok(n) = sock.read(&mut buf).await {
                        if n == 0 {
                            break;
                        }
                        let req_str = String::from_utf8_lossy(&buf[..n]);
                        let mut lines = req_str.lines();
                        let first = lines.next().unwrap_or("");
                        let mut parts = first.split_whitespace();
                        let method = parts.next().unwrap_or("GET");
                        let path = parts.next().unwrap_or("/");
                        let mut range_hdr = None;
                        for line in lines {
                            if let Some((k, v)) = line.split_once(':')
                                && k.trim().eq_ignore_ascii_case("range")
                            {
                                range_hdr = Some(v.trim().to_string());
                            }
                        }
                        let (hdr, body) = if let Some(blob) = routes_h.get(path) {
                            if path == "/refs.json" && method == "GET" {
                                mg_h.fetch_add(1, Ordering::Relaxed);
                            }
                            if method == "HEAD" {
                                (
                                    format!(
                                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nETag: \"kc-v1\"\r\n\r\n",
                                        blob.len()
                                    ),
                                    Vec::new(),
                                )
                            } else if let Some(r) = range_hdr {
                                if path == "/netcdf/granule.nc" {
                                    gr_h.fetch_add(1, Ordering::Relaxed);
                                }
                                let spec = r.strip_prefix("bytes=").unwrap();
                                let (s_str, e_str) = spec.split_once('-').unwrap();
                                let s: usize = s_str.parse().unwrap();
                                let e: usize = e_str.parse::<usize>().unwrap().min(blob.len() - 1);
                                (
                                    format!(
                                        "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {s}-{e}/{}\r\nContent-Length: {}\r\n\r\n",
                                        blob.len(),
                                        e - s + 1
                                    ),
                                    blob[s..=e].to_vec(),
                                )
                            } else {
                                (
                                    format!(
                                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nETag: \"kc-v1\"\r\n\r\n",
                                        blob.len()
                                    ),
                                    blob.clone(),
                                )
                            }
                        } else {
                            (
                                "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n".into(),
                                Vec::new(),
                            )
                        };
                        if sock.write_all(hdr.as_bytes()).await.is_err()
                            || (!body.is_empty() && sock.write_all(&body).await.is_err())
                        {
                            break;
                        }
                    }
                });
            }
        });

        let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
        let manifest_url = format!("http://{addr}/refs.json");

        // 1) /zarr/info (cold open parses refs.json once)
        let r_info = super::super::handle_request(
            engine.clone(),
            Request::builder()
                .uri(format!("/zarr/info?url={manifest_url}&variable=temp"))
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
        assert_eq!(r_info.status(), StatusCode::OK);
        let info_bytes = r_info.into_body().collect().await.unwrap().to_bytes();
        let info_json: Value = serde_json::from_slice(&info_bytes).unwrap();
        assert_eq!(info_json["width"], serde_json::json!(32));
        assert_eq!(info_json["height"], serde_json::json!(32));
        assert_eq!(info_json["dtype"], "float32");

        // 2) /zarr/tiles/WebMercatorQuad/1/0/0.png -> hits ZarrHierarchyCache (0 manifest re-GETs!)
        // and coalesces granule.nc [c0, c1] adjacent byte ranges into 1 HTTP Range GET!
        let r_tile = super::super::handle_request(
            engine.clone(),
            Request::builder()
                .uri(format!(
                    "/zarr/preview/256x256.png?url={manifest_url}&variable=temp&colormap=viridis&rescale=0,100"
                ))
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
        assert_eq!(r_tile.status(), StatusCode::OK);
        let tile_bytes = r_tile.into_body().collect().await.unwrap().to_bytes();
        assert!(tile_bytes.starts_with(b"\x89PNG\r\n\x1a\n"), "valid PNG preview");
        if let Ok(demo_path) = std::env::var("COGZILLA_WRITE_KERCHUNK_PREVIEW") {
            let _ = std::fs::write(demo_path, &tile_bytes);
        }

        // 3) /zarr/point/1.0,1.0 -> reads pixel temp[lat=1.0, lon=1.0] = q1[15, 0] = 35.0
        let r_pt = super::super::handle_request(
            engine.clone(),
            Request::builder()
                .uri(format!("/zarr/point/1.0,1.0?url={manifest_url}&variable=temp"))
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
        assert_eq!(r_pt.status(), StatusCode::OK);
        let pt_bytes = r_pt.into_body().collect().await.unwrap().to_bytes();
        let pt_json: Value = serde_json::from_slice(&pt_bytes).unwrap();
        assert_eq!(pt_json["values"][0], serde_json::json!(35.0));

        // 4) Focal operators on /zarr/bbox & /zarr/tiles + 400 rejection on /zarr/{point,points,profile}
        let r_zb = super::super::handle_request(
            engine.clone(),
            Request::builder()
                .uri(format!("/zarr/bbox/-1.0,-1.0,1.0,1.0/16x16.npy?url={manifest_url}&variable=temp&expression=focal_max(b1,2)&return_mask=false"))
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
        assert_eq!(r_zb.status(), StatusCode::OK);
        let zb_bytes = r_zb.into_body().collect().await.unwrap().to_bytes();
        let zb_hdr = usize::from(u16::from_le_bytes([zb_bytes[8], zb_bytes[9]]));
        assert_eq!(zb_bytes.len() - (10 + zb_hdr), 16 * 16 * 4);

        let r_zp_err = super::super::handle_request(
            engine.clone(),
            Request::builder()
                .uri(format!("/zarr/point/1.0,1.0?url={manifest_url}&variable=temp&expression=focal_max(b1,2)"))
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
        assert_eq!(r_zp_err.status(), StatusCode::BAD_REQUEST);

        let r_zpts_err = super::super::handle_request(
            engine.clone(),
            Request::builder()
                .method(Method::POST)
                .uri(format!("/zarr/points?url={manifest_url}&variable=temp&expression=focal_mean(b1,2)"))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(r#"{"type":"Point","coordinates":[1.0,1.0]}"#)))
                .unwrap(),
        )
        .await
        .unwrap();
        assert_eq!(r_zpts_err.status(), StatusCode::BAD_REQUEST);

        let r_zprof_err = super::super::handle_request(
            engine.clone(),
            Request::builder()
                .method(Method::POST)
                .uri(format!("/zarr/profile?url={manifest_url}&variable=temp&expression=grad(b1)"))
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(r#"{"type":"LineString","coordinates":[[0.0,0.0],[1.0,1.0]]}"#)))
                .unwrap(),
        )
        .await
        .unwrap();
        assert_eq!(r_zprof_err.status(), StatusCode::BAD_REQUEST);

        assert_eq!(
            manifest_gets.load(Ordering::Relaxed),
            1,
            "refs.json must be downloaded and parsed only once across info + tile + point"
        );
        assert_eq!(
            granule_range_gets.load(Ordering::Relaxed),
            1,
            "adjacent granule.nc chunks must coalesce into 1 Range GET and stay cached for point"
        );

        eprintln!("KERCHUNK_INFO_JSON={info_json}");
        eprintln!("KERCHUNK_POINT_JSON={pt_json}");
        eprintln!("KERCHUNK_PNG_BYTES={}", tile_bytes.len());

        srv.abort();
    }

    #[tokio::test]
    async fn kerchunk_parquet_serves_info_preview_and_coalesces_single_rowgroup() {
        use cogzilla_parquet::compact::{CompactType, CompactWriter};
        use cogzilla_parquet::{CompressionCodec, Encoding, PARQUET_MAGIC, PhysicalType, Repetition};
        use cogzilla_zarr::hdf5_fletcher32;
        use http_body_util::BodyExt;
        use std::collections::HashMap;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        fn wrap_v1(num_values: usize, raw: &[u8], comp: &[u8]) -> (Vec<u8>, usize, usize) {
            let mut hdr = CompactWriter::new();
            let mut last = 0;
            hdr.write_i32_field(&mut last, 1, 0);
            hdr.write_i32_field(&mut last, 2, raw.len() as i32);
            hdr.write_i32_field(&mut last, 3, comp.len() as i32);
            hdr.write_field_hdr(&mut last, 5, CompactType::Struct);
            let mut dh = 0;
            hdr.write_i32_field(&mut dh, 1, num_values as i32);
            hdr.write_i32_field(&mut dh, 2, Encoding::Plain as i32);
            hdr.write_i32_field(&mut dh, 3, Encoding::Rle as i32);
            hdr.write_i32_field(&mut dh, 4, Encoding::Rle as i32);
            hdr.write_stop();
            hdr.write_stop();
            let mut page = hdr.buf;
            page.extend_from_slice(comp);
            let clen = page.len();
            (page, raw.len(), clen)
        }

        fn opt_bytes(vals: &[Option<&[u8]>]) -> (Vec<u8>, usize, usize) {
            let mut raw = Vec::new();
            let mut bits = 0u8;
            for (i, v) in vals.iter().enumerate() {
                if v.is_some() {
                    bits |= 1 << i;
                }
            }
            let def_rle = [0x03u8, bits];
            raw.extend_from_slice(&(def_rle.len() as u32).to_le_bytes());
            raw.extend_from_slice(&def_rle);
            for v in vals.iter().flatten() {
                raw.extend_from_slice(&(v.len() as u32).to_le_bytes());
                raw.extend_from_slice(v);
            }
            let comp = cogzilla_codec::compress_zstd(&raw, 3).unwrap();
            wrap_v1(vals.len(), &raw, &comp)
        }

        fn req_i64(vals: &[i64]) -> (Vec<u8>, usize, usize) {
            let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let comp = cogzilla_codec::compress_zstd(&raw, 3).unwrap();
            wrap_v1(vals.len(), &raw, &comp)
        }

        // Build 32x32 field into four 16x16 fletcher32+zlib chunks across 2 Parquet RowGroups:
        // RG0 = [0.0, 0.1] (padded far away from RG1 so we assert RG0 byte range is NEVER touched),
        // RG1 = [1.0, 1.1] stored inside granule.nc!
        let mk_chunk = |r0: usize, c0: usize| {
            let mut vals = Vec::with_capacity(256);
            for dr in 0..16usize {
                for dc in 0..16usize {
                    let x = (c0 + dc) as f32 / 31.0;
                    let y = (r0 + dr) as f32 / 31.0;
                    vals.push(20.0 + 60.0 * (0.5 + 0.5 * ((x * 5.0).cos() * (y * 4.0).sin())));
                }
            }
            let mut raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            raw.extend_from_slice(&hdf5_fletcher32(&raw).to_le_bytes());
            cogzilla_codec::compress_zlib(&raw).unwrap()
        };
        let q0 = mk_chunk(0, 0);
        let q1 = mk_chunk(0, 16);
        let q2 = mk_chunk(16, 0);
        let q3 = mk_chunk(16, 16);

        let mut nc_blob = Vec::new();
        let off_q0 = 0i64;
        nc_blob.extend_from_slice(&q0);
        let off_q1 = nc_blob.len() as i64;
        nc_blob.extend_from_slice(&q1);
        let off_q2 = nc_blob.len() as i64;
        nc_blob.extend_from_slice(&q2);
        let off_q3 = nc_blob.len() as i64;
        nc_blob.extend_from_slice(&q3);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let nc_uri = format!("http://{addr}/netcdf/pq_granule.nc");

        let rows = [
            (nc_uri.as_str(), off_q0, q0.len() as i64, None),
            (nc_uri.as_str(), off_q1, q1.len() as i64, None),
            (nc_uri.as_str(), off_q2, q2.len() as i64, None),
            (nc_uri.as_str(), off_q3, q3.len() as i64, None),
        ];
        let mut pfile = Vec::from(*PARQUET_MAGIC);
        let mut rgs_meta = Vec::new();
        let mut rg0_end = 0usize;
        for (rg_i, rg_slice) in rows.chunks(2).enumerate() {
            let mut cols_meta = Vec::new();
            let p_off = pfile.len() as i64;
            let p_page = opt_bytes(&[Some(rg_slice[0].0.as_bytes()), Some(rg_slice[1].0.as_bytes())]);
            pfile.extend_from_slice(&p_page.0);
            cols_meta.push((PhysicalType::ByteArray, "path", p_off, p_page.1, p_page.2));

            let o_off = pfile.len() as i64;
            let o_page = req_i64(&[rg_slice[0].1, rg_slice[1].1]);
            pfile.extend_from_slice(&o_page.0);
            cols_meta.push((PhysicalType::Int64, "offset", o_off, o_page.1, o_page.2));

            let s_off = pfile.len() as i64;
            let s_page = req_i64(&[rg_slice[0].2, rg_slice[1].2]);
            pfile.extend_from_slice(&s_page.0);
            cols_meta.push((PhysicalType::Int64, "size", s_off, s_page.1, s_page.2));

            let r_off = pfile.len() as i64;
            let r_page = opt_bytes(&[rg_slice[0].3, rg_slice[1].3]);
            pfile.extend_from_slice(&r_page.0);
            cols_meta.push((PhysicalType::ByteArray, "raw", r_off, r_page.1, r_page.2));

            if rg_i == 0 {
                rg0_end = pfile.len();
                // Pad 96 KiB between RG0 and RG1 so speculative 64 KiB suffix open stays strictly
                // above RG0 and only covers RG1 + footer (or proves RG0 bytes are never requested!).
                pfile.resize(pfile.len() + 96 * 1024, 0u8);
            }
            rgs_meta.push(cols_meta);
        }

        let mut fmd = CompactWriter::new();
        let mut fl = 0;
        fmd.write_i32_field(&mut fl, 1, 2);
        fmd.write_field_hdr(&mut fl, 2, CompactType::List);
        fmd.write_list_header(CompactType::Struct, 5);
        let mut sl = 0;
        fmd.write_str_field(&mut sl, 4, "schema");
        fmd.write_i32_field(&mut sl, 5, 4);
        fmd.write_stop();
        for (name, pt, rep) in [
            ("path", PhysicalType::ByteArray, Repetition::Optional),
            ("offset", PhysicalType::Int64, Repetition::Required),
            ("size", PhysicalType::Int64, Repetition::Required),
            ("raw", PhysicalType::ByteArray, Repetition::Optional),
        ] {
            let mut sl = 0;
            fmd.write_i32_field(&mut sl, 1, pt as i32);
            fmd.write_i32_field(&mut sl, 3, rep as i32);
            fmd.write_str_field(&mut sl, 4, name);
            fmd.write_stop();
        }
        fmd.write_i64_field(&mut fl, 3, 4);
        fmd.write_field_hdr(&mut fl, 4, CompactType::List);
        fmd.write_list_header(CompactType::Struct, rgs_meta.len());
        for rg_cols in &rgs_meta {
            let mut rl = 0;
            fmd.write_field_hdr(&mut rl, 1, CompactType::List);
            fmd.write_list_header(CompactType::Struct, rg_cols.len());
            for &(pt, name, off, uncomp, comp) in rg_cols {
                let mut cc = 0;
                fmd.write_i64_field(&mut cc, 2, off);
                fmd.write_field_hdr(&mut cc, 3, CompactType::Struct);
                let mut cm = 0;
                fmd.write_i32_field(&mut cm, 1, pt as i32);
                fmd.write_field_hdr(&mut cm, 2, CompactType::List);
                fmd.write_list_header(CompactType::I32, 1);
                fmd.write_i32(Encoding::Plain as i32);
                fmd.write_field_hdr(&mut cm, 3, CompactType::List);
                fmd.write_list_header(CompactType::Binary, 1);
                fmd.write_binary(name.as_bytes());
                fmd.write_i32_field(&mut cm, 4, CompressionCodec::Zstd as i32);
                fmd.write_i64_field(&mut cm, 5, 2);
                fmd.write_i64_field(&mut cm, 6, uncomp as i64);
                fmd.write_i64_field(&mut cm, 7, comp as i64);
                fmd.write_i64_field(&mut cm, 9, off);
                fmd.write_stop();
                fmd.write_stop();
            }
            fmd.write_i64_field(&mut rl, 2, 128);
            fmd.write_i64_field(&mut rl, 3, 2);
            fmd.write_stop();
        }
        fmd.write_stop();
        pfile.extend_from_slice(&fmd.buf);
        pfile.extend_from_slice(&(fmd.buf.len() as u32).to_le_bytes());
        pfile.extend_from_slice(PARQUET_MAGIC);

        let lat_bytes: Vec<u8> = (0..32)
            .map(|r| 31.0f64 - (r as f64) * 2.0)
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let lon_bytes: Vec<u8> = (0..32)
            .map(|c| -31.0f64 + (c as f64) * 2.0)
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut c_lat = Vec::new();
        for &b in &lat_bytes { c_lat.push(b); }
        let mut c_lon = Vec::new();
        for &b in &lon_bytes { c_lon.push(b); }

        let zmeta = serde_json::json!({
            "zarr_consolidated_format": 1,
            "record_size": 100000,
            "metadata": {
                ".zgroup": { "zarr_format": 2 },
                "lat/.zarray": { "zarr_format": 2, "shape": [32], "chunks": [32], "dtype": "<f8", "fill_value": null, "order": "C", "compressor": null },
                "lat/.zattrs": { "_ARRAY_DIMENSIONS": ["lat"], "units": "degrees_north" },
                "lon/.zarray": { "zarr_format": 2, "shape": [32], "chunks": [32], "dtype": "<f8", "fill_value": null, "order": "C", "compressor": null },
                "lon/.zattrs": { "_ARRAY_DIMENSIONS": ["lon"], "units": "degrees_east" },
                "sst/.zarray": {
                    "zarr_format": 2, "shape": [32, 32], "chunks": [16, 16],
                    "dtype": "<f4", "fill_value": "NaN", "order": "C", "dimension_separator": ".",
                    "filters": [{"id": "fletcher32"}], "compressor": {"id": "zlib", "level": 6}
                },
                "sst/.zattrs": { "_ARRAY_DIMENSIONS": ["lat", "lon"], "units": "degC" }
            }
        });

        let mut routes: HashMap<String, Vec<u8>> = HashMap::new();
        routes.insert("/store.parq/.zmetadata".into(), serde_json::to_vec(&zmeta).unwrap());
        routes.insert("/store.parq/lat/0".into(), c_lat);
        routes.insert("/store.parq/lon/0".into(), c_lon);
        routes.insert("/store.parq/sst/refs.0.parq".into(), pfile);
        routes.insert("/netcdf/pq_granule.nc".into(), nc_blob);
        let routes = Arc::new(routes);

        let parq_reqs = Arc::new(AtomicU64::new(0));
        let parq_rg0_touched = Arc::new(AtomicU64::new(0));
        let routes_srv = Arc::clone(&routes);
        let pq_srv = Arc::clone(&parq_reqs);
        let rg0_srv = Arc::clone(&parq_rg0_touched);

        let srv = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let routes_h = Arc::clone(&routes_srv);
                let pq_h = Arc::clone(&pq_srv);
                let rg0_h = Arc::clone(&rg0_srv);
                tokio::spawn(async move {
                    let mut buf = [0u8; 8192];
                    while let Ok(n) = sock.read(&mut buf).await {
                        if n == 0 {
                            break;
                        }
                        let req_str = String::from_utf8_lossy(&buf[..n]);
                        let mut lines = req_str.lines();
                        let first = lines.next().unwrap_or("");
                        let mut parts = first.split_whitespace();
                        let method = parts.next().unwrap_or("GET");
                        let path = parts.next().unwrap_or("/");
                        let mut range_hdr = None;
                        for line in lines {
                            if let Some((k, v)) = line.split_once(':')
                                && k.trim().eq_ignore_ascii_case("range")
                            {
                                range_hdr = Some(v.trim().to_string());
                            }
                        }
                        let (hdr, body) = if let Some(blob) = routes_h.get(path) {
                            if method == "HEAD" {
                                (
                                    format!(
                                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nETag: \"pq-v1\"\r\n\r\n",
                                        blob.len()
                                    ),
                                    Vec::new(),
                                )
                            } else if let Some(r) = range_hdr {
                                if path.contains("/sst/") && path.ends_with(".parq") {
                                    pq_h.fetch_add(1, Ordering::Relaxed);
                                }
                                let spec = r.strip_prefix("bytes=").unwrap();
                                let (s, e) = if let Some(suf) = spec.strip_prefix('-') {
                                    let tail_len: usize = suf.parse().unwrap();
                                    (blob.len().saturating_sub(tail_len), blob.len() - 1)
                                } else {
                                    let (s_str, e_str) = spec.split_once('-').unwrap();
                                    let s: usize = s_str.parse().unwrap();
                                    let e: usize = e_str.parse::<usize>().unwrap().min(blob.len() - 1);
                                    (s, e)
                                };
                                if path.ends_with(".parq") && s < rg0_end {
                                    rg0_h.fetch_add(1, Ordering::Relaxed);
                                }
                                (
                                    format!(
                                        "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {s}-{e}/{}\r\nContent-Length: {}\r\n\r\n",
                                        blob.len(),
                                        e - s + 1
                                    ),
                                    blob[s..=e].to_vec(),
                                )
                            } else {
                                if path.ends_with(".parq") {
                                    pq_h.fetch_add(1, Ordering::Relaxed);
                                    rg0_h.fetch_add(1, Ordering::Relaxed);
                                }
                                (
                                    format!(
                                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nETag: \"pq-v1\"\r\n\r\n",
                                        blob.len()
                                    ),
                                    blob.clone(),
                                )
                            }
                        } else {
                            (
                                "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n".into(),
                                Vec::new(),
                            )
                        };
                        if sock.write_all(hdr.as_bytes()).await.is_err()
                            || (!body.is_empty() && sock.write_all(&body).await.is_err())
                        {
                            break;
                        }
                    }
                });
            }
        });

        let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
        let store_url = format!("http://{addr}/store.parq");

        // 1) /zarr/info (opens .zmetadata with ZERO Parquet file reads!)
        let r_info = super::super::handle_request(
            engine.clone(),
            Request::builder()
                .uri(format!("/zarr/info?url={store_url}&variable=sst"))
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
        assert_eq!(r_info.status(), StatusCode::OK);
        assert_eq!(
            parq_reqs.load(Ordering::Relaxed),
            0,
            "opening Kerchunk Parquet /info must fetch 0 Parquet files"
        );

        // 2) Render southern-half bbox (-32,-32,32,-6) strictly inside RowGroup 1 (chunks 1.0 & 1.1)!
        let r_bbox = super::super::handle_request(
            engine.clone(),
            Request::builder()
                .uri(format!(
                    "/zarr/bbox/-32,-32,32,-6/256x104.png?url={store_url}&variable=sst&colormap=plasma&rescale=20,80"
                ))
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
        assert_eq!(r_bbox.status(), StatusCode::OK);
        let bbox_png = r_bbox.into_body().collect().await.unwrap().to_bytes();
        assert!(bbox_png.starts_with(b"\x89PNG\r\n\x1a\n"));
        if let Ok(p) = std::env::var("COGZILLA_WRITE_PARQUET_PREVIEW") {
            let _ = std::fs::write(p, &bbox_png);
        }

        // Only 1 suffix footer GET + 1 coalesced RowGroup 1 GET on refs.0.parq, and RG0 untouched!
        assert_eq!(parq_rg0_touched.load(Ordering::Relaxed), 0, "RowGroup 0 must NOT be read");
        assert!(
            parq_reqs.load(Ordering::Relaxed) <= 2,
            "expected <= 2 Range GETs (1 suffix footer + 1 coalesced RowGroup), got {}",
            parq_reqs.load(Ordering::Relaxed)
        );

        eprintln!("PARQUET_ZARR_RANGE_GETS={}", parq_reqs.load(Ordering::Relaxed));
        eprintln!("PARQUET_ZARR_PNG_BYTES={}", bbox_png.len());

        srv.abort();
    }

    // Compact back-to-front FlatBuffer encoder for HTTP Icechunk v1 tests.
    struct TestFb {
        buf: Vec<u8>,
        head: usize,
    }

    impl TestFb {
        fn new() -> Self {
            let cap = 64 * 1024;
            Self { buf: vec![0u8; cap], head: cap }
        }
        fn dist(&self) -> usize { self.buf.len() - self.head }
        fn align(&mut self, a: usize) {
            while !self.dist().is_multiple_of(a) {
                self.head -= 1;
                self.buf[self.head] = 0;
            }
        }
        fn push_raw(&mut self, b: &[u8]) -> usize {
            self.head -= b.len();
            self.buf[self.head..self.head + b.len()].copy_from_slice(b);
            self.dist()
        }
        fn finish(mut self, root: usize) -> Vec<u8> {
            self.align(4);
            let slot = self.dist() + 4;
            let rel = (slot - root) as u32;
            self.push_raw(&rel.to_le_bytes());
            self.buf[self.head..].to_vec()
        }
        fn push_str(&mut self, s: &str) -> usize {
            self.align(4);
            let pad = (4 - ((s.len() + 1) % 4)) % 4;
            for _ in 0..pad {
                self.head -= 1;
                self.buf[self.head] = 0;
            }
            self.push_raw(&[0]);
            self.push_raw(s.as_bytes());
            self.push_raw(&(s.len() as u32).to_le_bytes())
        }
        fn push_bytes(&mut self, b: &[u8]) -> usize {
            self.align(4);
            let pad = (4 - (b.len() % 4)) % 4;
            for _ in 0..pad {
                self.head -= 1;
                self.buf[self.head] = 0;
            }
            self.push_raw(b);
            self.push_raw(&(b.len() as u32).to_le_bytes())
        }
        fn push_u32_vec(&mut self, v: &[u32]) -> usize {
            self.align(4);
            for &x in v.iter().rev() { self.push_raw(&x.to_le_bytes()); }
            self.push_raw(&(v.len() as u32).to_le_bytes())
        }
        fn push_struct_vec(&mut self, items: &[&[u8]]) -> usize {
            self.align(4);
            for it in items.iter().rev() { self.push_raw(it); }
            self.push_raw(&(items.len() as u32).to_le_bytes())
        }
        fn push_table_vec(&mut self, targets: &[usize]) -> usize {
            self.align(4);
            for &t in targets.iter().rev() {
                let rel = (self.dist() + 4 - t) as u32;
                self.push_raw(&rel.to_le_bytes());
            }
            self.push_raw(&(targets.len() as u32).to_le_bytes())
        }
        fn push_table(&mut self, max_vt: usize, fields: &[(usize, Vec<u8>, Option<usize>)]) -> usize {
            let mut foffs = std::collections::HashMap::new();
            let mut cur = 4usize;
            for (vt, data, ind) in fields {
                if ind.is_some() {
                    cur = cur.div_ceil(4) * 4;
                    foffs.insert(*vt, cur);
                    cur += 4;
                } else {
                    if data.len() >= 8 { cur = cur.div_ceil(8) * 8; }
                    else if data.len() >= 4 { cur = cur.div_ceil(4) * 4; }
                    foffs.insert(*vt, cur);
                    cur += data.len();
                }
            }
            let tlen = cur.div_ceil(8) * 8;
            self.align(8);
            self.head -= tlen;
            let tp = self.head;
            let td = self.dist();
            self.buf[tp..tp + tlen].fill(0);
            for (vt, data, ind) in fields {
                let off = foffs[vt];
                if let Some(t) = ind {
                    let rel = (td - off - *t) as u32;
                    self.buf[tp + off..tp + off + 4].copy_from_slice(&rel.to_le_bytes());
                } else {
                    self.buf[tp + off..tp + off + data.len()].copy_from_slice(data);
                }
            }
            let vtl = max_vt + 2;
            self.align(4);
            let mut vtb = Vec::with_capacity(vtl);
            vtb.extend_from_slice(&(vtl as u16).to_le_bytes());
            vtb.extend_from_slice(&(tlen as u16).to_le_bytes());
            for vt in (4..vtl).step_by(2) {
                vtb.extend_from_slice(&(foffs.get(&vt).copied().unwrap_or(0) as u16).to_le_bytes());
            }
            let vd = self.push_raw(&vtb);
            let rel_vt = (vd as isize - td as isize) as i32;
            self.buf[tp..tp + 4].copy_from_slice(&rel_vt.to_le_bytes());
            td
        }
    }

    fn wrap_ic_zstd(file_type: u8, payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(39 + payload.len());
        out.extend_from_slice("ICE\u{1f9ca}CHUNK".as_bytes());
        out.extend_from_slice(b"cogzilla-test           ");
        out.push(1);
        out.push(file_type);
        out.push(1);
        out.extend_from_slice(&cogzilla_codec::compress_zstd(payload, 3).unwrap());
        out
    }

    #[allow(clippy::type_complexity)]
    fn build_ic_manifest(
        mid: [u8; 12],
        arr_chunks: Vec<(
            [u8; 8],
            Vec<(Vec<u32>, Option<Vec<u8>>, Option<([u8; 12], u64, u64)>, Option<(String, u64, u64)>)>,
        )>,
    ) -> Vec<u8> {
        let mut fb = TestFb::new();
        let mut am_tabs = Vec::with_capacity(arr_chunks.len());
        for (node_id, chunks) in arr_chunks {
            let mut ctabs = Vec::new();
            for (idx, inline, native, virt) in chunks {
                let ip = fb.push_u32_vec(&idx);
                let tab = if let Some(b) = inline {
                    let dp = fb.push_bytes(&b);
                    fb.push_table(6, &[(4, vec![], Some(ip)), (6, vec![], Some(dp))])
                } else if let Some((cid, off, len)) = native {
                    fb.push_table(12, &[(4, vec![], Some(ip)), (8, off.to_le_bytes().into(), None), (10, len.to_le_bytes().into(), None), (12, cid.into(), None)])
                } else {
                    let (loc, off, len) = virt.unwrap();
                    let lp = fb.push_str(&loc);
                    fb.push_table(14, &[(4, vec![], Some(ip)), (8, off.to_le_bytes().into(), None), (10, len.to_le_bytes().into(), None), (14, vec![], Some(lp))])
                };
                ctabs.push(tab);
            }
            let cvec = fb.push_table_vec(&ctabs);
            am_tabs.push(fb.push_table(6, &[(4, node_id.into(), None), (6, vec![], Some(cvec))]));
        }
        let avec = fb.push_table_vec(&am_tabs);
        let root = fb.push_table(6, &[(4, mid.into(), None), (6, vec![], Some(avec))]);
        wrap_ic_zstd(2, &fb.finish(root))
    }

    fn build_ic_snapshot(
        sid: [u8; 12],
        lat_id: [u8; 8],
        lon_id: [u8; 8],
        elev_id: [u8; 8],
        w: u64,
        h: u64,
        lat_json: &[u8],
        lon_json: &[u8],
        elev_json: &[u8],
        mid: [u8; 12],
    ) -> Vec<u8> {
        let mut fb = TestFb::new();
        let rp = fb.push_str("/");
        let rud = fb.push_bytes(br#"{"attributes":{}}"#);
        let gt = fb.push_table(4, &[]);
        let mut ntabs = vec![fb.push_table(
            12,
            &[(4, vec![0; 8], None), (6, vec![], Some(rp)), (8, vec![], Some(rud)), (10, vec![2], None), (12, vec![], Some(gt))],
        )];

        let mut push_arr = |nid: [u8; 8], path: &str, shape: &[u64], dims: &[&str], ud_bytes: &[u8]| {
            let mut dim_bytes = Vec::new();
            for &s in shape {
                let mut d = [0u8; 16];
                d[..8].copy_from_slice(&s.to_le_bytes());
                d[8..12].copy_from_slice(&1u32.to_le_bytes());
                dim_bytes.push(d);
            }
            let dim_slices: Vec<&[u8]> = dim_bytes.iter().map(|d| d.as_slice()).collect();
            let svec = fb.push_struct_vec(&dim_slices);
            let mut dn_tabs = Vec::new();
            for &nm in dims {
                let ns = fb.push_str(nm);
                dn_tabs.push(fb.push_table(4, &[(4, vec![], Some(ns))]));
            }
            let dvec = fb.push_table_vec(&dn_tabs);
            let mut e_bytes = Vec::new();
            for _ in shape {
                let mut e = [0u8; 8];
                e[4..8].copy_from_slice(&1u32.to_le_bytes());
                e_bytes.push(e);
            }
            let ex_slices: Vec<&[u8]> = e_bytes.iter().map(|e| e.as_slice()).collect();
            let exv = fb.push_struct_vec(&ex_slices);
            let mr = fb.push_table(6, &[(4, mid.into(), None), (6, vec![], Some(exv))]);
            let mvec = fb.push_table_vec(&[mr]);
            let ad = fb.push_table(8, &[(4, vec![], Some(svec)), (6, vec![], Some(dvec)), (8, vec![], Some(mvec))]);
            let ap = fb.push_str(path);
            let aud = fb.push_bytes(ud_bytes);
            fb.push_table(12, &[(4, nid.into(), None), (6, vec![], Some(ap)), (8, vec![], Some(aud)), (10, vec![1], None), (12, vec![], Some(ad))])
        };

        ntabs.push(push_arr(lat_id, "/lat", &[h], &["lat"], lat_json));
        ntabs.push(push_arr(lon_id, "/lon", &[w], &["lon"], lon_json));
        ntabs.push(push_arr(elev_id, "/elev", &[h, w], &["lat", "lon"], elev_json));

        let nvec = fb.push_table_vec(&ntabs);
        let root = fb.push_table(8, &[(4, sid.into(), None), (8, vec![], Some(nvec))]);
        wrap_ic_zstd(1, &fb.finish(root))
    }

    #[tokio::test]
    async fn icechunk_http_versioning_caching_etag_and_security() {
        use cogzilla_zarr::icechunk::encode_crockford;
        use http_body_util::BodyExt;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let dim: u64 = if std::env::var("COGZILLA_REAL_RAINIER_F32").is_ok() { 256 } else { 16 };
        let n_px = (dim * dim) as usize;
        let raw_t0: Vec<u8> = if let Ok(p) = std::env::var("COGZILLA_REAL_RAINIER_F32") {
            let b = std::fs::read(p).unwrap();
            assert_eq!(b.len(), n_px * 4);
            b
        } else {
            (0..n_px).flat_map(|i| (500.0 + (i as f32) * 10.0).to_le_bytes()).collect()
        };
        let raw_t1: Vec<u8> = raw_t0
            .chunks_exact(4)
            .flat_map(|c| {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let v2 = if dim == 256 {
                    if v >= 2200.0 { v } else { f32::NAN }
                } else {
                    v + 200.0
                };
                v2.to_le_bytes()
            })
            .collect();

        let (west, south, east, north) = (-121.92_f64, 46.72_f64, -121.62_f64, 46.98_f64);
        let dx = (east - west) / (dim as f64);
        let dy = -(north - south) / (dim as f64);
        let lat_raw: Vec<u8> = (0..dim).flat_map(|r| (north + (r as f64 + 0.5) * dy).to_le_bytes()).collect();
        let lon_raw: Vec<u8> = (0..dim).flat_map(|c| (west + (c as f64 + 0.5) * dx).to_le_bytes()).collect();
        let lat_json = serde_json::to_vec(&serde_json::json!({
            "zarr_format": 3, "node_type": "array", "shape": [dim], "data_type": "float64",
            "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [dim] } },
            "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
            "dimension_names": ["lat"], "attributes": { "units": "degrees_north" }
        })).unwrap();
        let lon_json = serde_json::to_vec(&serde_json::json!({
            "zarr_format": 3, "node_type": "array", "shape": [dim], "data_type": "float64",
            "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [dim] } },
            "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
            "dimension_names": ["lon"], "attributes": { "units": "degrees_east" }
        })).unwrap();
        let meta_json = serde_json::to_vec(&serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [dim, dim],
            "data_type": "float32",
            "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [dim, dim] } },
            "codecs": [
                { "name": "bytes", "configuration": { "endian": "little" } },
                { "name": "zstd", "configuration": { "level": 3 } }
            ],
            "dimension_names": ["lat", "lon"],
            "fill_value": "NaN",
            "attributes": { "units": "m" }
        }))
        .unwrap();

        let comp_t0 = cogzilla_codec::compress_zstd(&raw_t0, 3).unwrap();
        let comp_t1 = cogzilla_codec::compress_zstd(&raw_t1, 3).unwrap();

        let snap_t0 = [1u8; 12];
        let snap_t1 = [2u8; 12];
        let snap_t0_id = encode_crockford(&snap_t0);
        let snap_t1_id = encode_crockford(&snap_t1);
        let man0 = [10u8; 12];
        let man1 = [11u8; 12];
        let man0_id = encode_crockford(&man0);
        let man1_id = encode_crockford(&man1);
        let chk0 = [20u8; 12];
        let chk1 = [21u8; 12];
        let chk0_id = encode_crockford(&chk0);
        let chk1_id = encode_crockford(&chk1);
        let lat_id = [0xA1u8; 8];
        let lon_id = [0xA2u8; 8];
        let node_id = [0xAAu8; 8];

        let mut routes: std::collections::HashMap<String, Vec<u8>> = std::collections::HashMap::new();
        routes.insert(format!("/repo/snapshots/{snap_t0_id}"), build_ic_snapshot(snap_t0, lat_id, lon_id, node_id, dim, dim, &lat_json, &lon_json, &meta_json, man0));
        routes.insert(format!("/repo/snapshots/{snap_t1_id}"), build_ic_snapshot(snap_t1, lat_id, lon_id, node_id, dim, dim, &lat_json, &lon_json, &meta_json, man1));
        routes.insert(
            format!("/repo/manifests/{man0_id}"),
            build_ic_manifest(man0, vec![
                (lat_id, vec![(vec![0], Some(lat_raw.clone()), None, None)]),
                (lon_id, vec![(vec![0], Some(lon_raw.clone()), None, None)]),
                (node_id, vec![(vec![0, 0], None, Some((chk0, 0, comp_t0.len() as u64)), None)]),
            ]),
        );
        routes.insert(
            format!("/repo/manifests/{man1_id}"),
            build_ic_manifest(man1, vec![
                (lat_id, vec![(vec![0], Some(lat_raw.clone()), None, None)]),
                (lon_id, vec![(vec![0], Some(lon_raw.clone()), None, None)]),
                (node_id, vec![(vec![0, 0], None, Some((chk1, 0, comp_t1.len() as u64)), None)]),
            ]),
        );
        routes.insert(format!("/repo/chunks/{chk0_id}"), comp_t0);
        routes.insert(format!("/repo/chunks/{chk1_id}"), comp_t1);
        routes.insert("/repo/refs/tag.v1.0/ref.json".into(), format!(r#"{{"snapshot":"{snap_t0_id}"}}"#).into_bytes());
        routes.insert("/repo/refs/branch.main/ref.json".into(), format!(r#"{{"snapshot":"{snap_t1_id}"}}"#).into_bytes());

        // Also test SSRF pivot from remote Icechunk manifest -> file:///etc/passwd
        let snap_ssrf = [3u8; 12];
        let snap_ssrf_id = encode_crockford(&snap_ssrf);
        let man_ssrf = [12u8; 12];
        let man_ssrf_id = encode_crockford(&man_ssrf);
        routes.insert(format!("/repo/snapshots/{snap_ssrf_id}"), build_ic_snapshot(snap_ssrf, lat_id, lon_id, node_id, dim, dim, &lat_json, &lon_json, &meta_json, man_ssrf));
        routes.insert(
            format!("/repo/manifests/{man_ssrf_id}"),
            build_ic_manifest(man_ssrf, vec![
                (lat_id, vec![(vec![0], Some(lat_raw), None, None)]),
                (lon_id, vec![(vec![0], Some(lon_raw), None, None)]),
                (node_id, vec![(vec![0, 0], None, None, Some(("file:///etc/passwd".into(), 0, 16)))]),
            ]),
        );

        let routes = Arc::new(std::sync::Mutex::new(routes));
        let snap_t0_gets = Arc::new(AtomicU64::new(0));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let routes_s = Arc::clone(&routes);
        let s0_hits_s = Arc::clone(&snap_t0_gets);
        let t0_snap_path = format!("/repo/snapshots/{snap_t0_id}");

        let srv = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else { break; };
                let rh = Arc::clone(&routes_s);
                let s0h = Arc::clone(&s0_hits_s);
                let t0p = t0_snap_path.clone();
                tokio::spawn(async move {
                    let mut buf = [0u8; 4096];
                    while let Ok(n) = sock.read(&mut buf).await {
                        if n == 0 { break; }
                        let req = String::from_utf8_lossy(&buf[..n]);
                        let mut lines = req.lines();
                        let first = lines.next().unwrap_or("");
                        let target = first.split_whitespace().nth(1).unwrap_or("/");
                        if target == t0p { s0h.fetch_add(1, Ordering::Relaxed); }
                        let mut rng = None;
                        for line in lines {
                            if let Some((k, v)) = line.split_once(':') && k.trim().eq_ignore_ascii_case("range") {
                                rng = Some(v.trim().to_string());
                            }
                        }
                        let blob_opt = rh.lock().unwrap().get(target).cloned();
                        let (hdr, body) = if let Some(blob) = blob_opt {
                            if let Some(r) = rng {
                                let (ss, ee) = r.strip_prefix("bytes=").unwrap().split_once('-').unwrap();
                                let s: usize = ss.parse().unwrap();
                                let e: usize = ee.parse::<usize>().unwrap().min(blob.len() - 1);
                                (format!("HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {s}-{e}/{}\r\nContent-Length: {}\r\n\r\n", blob.len(), e - s + 1), blob[s..=e].to_vec())
                            } else {
                                (format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", blob.len()), blob)
                            }
                        } else {
                            ("HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n".into(), Vec::new())
                        };
                        if sock.write_all(hdr.as_bytes()).await.is_err() || (!body.is_empty() && sock.write_all(&body).await.is_err()) {
                            break;
                        }
                    }
                });
            }
        });

        let engine = Arc::new(crate::TileEngine::new(8 * 1024 * 1024));
        let repo_url = format!("http://{addr}/repo");

        // 1) Tag v1.0 -> snapshot t0 (baseline Mt. Rainier DEM)
        let r_tag = super::super::handle_request(
            engine.clone(),
            Request::builder().uri(format!("/zarr/preview.png?url={repo_url}&tag=v1.0&variable=elev&colormap_name=terrain&rescale=500,4400")).body(Full::new(Bytes::new())).unwrap(),
        ).await.unwrap();
        let st_t0 = r_tag.status();
        let etag_t0 = r_tag.headers().get(ETAG).and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
        let png_t0 = r_tag.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(st_t0, StatusCode::OK, "r_tag failed: {}", String::from_utf8_lossy(&png_t0));

        // Switch to ?snapshot=<t0> -> reuses cached snapshot (ZERO additional snapshot GETs!), and
        // repeat request with If-None-Match returns 304 Not Modified cleanly with zero network traffic.
        let before_pinned = snap_t0_gets.load(Ordering::Relaxed);
        let r_pinned = super::super::handle_request(
            engine.clone(),
            Request::builder().uri(format!("/zarr/preview.png?url={repo_url}&snapshot={snap_t0_id}&variable=elev&colormap_name=terrain&rescale=500,4400"))
                .body(Full::new(Bytes::new())).unwrap(),
        ).await.unwrap();
        assert_eq!(r_pinned.status(), StatusCode::OK);
        let etag_pinned = r_pinned.headers().get(ETAG).unwrap().to_str().unwrap().to_string();
        assert_eq!(snap_t0_gets.load(Ordering::Relaxed), before_pinned, "pinned ?snapshot= must reuse cached snapshot without upstream GETs");
        let r_pinned_304 = super::super::handle_request(
            engine.clone(),
            Request::builder().uri(format!("/zarr/preview.png?url={repo_url}&snapshot={snap_t0_id}&variable=elev&colormap_name=terrain&rescale=500,4400"))
                .header("if-none-match", &etag_pinned)
                .body(Full::new(Bytes::new())).unwrap(),
        ).await.unwrap();
        assert_eq!(r_pinned_304.status(), StatusCode::NOT_MODIFIED);
        assert_eq!(snap_t0_gets.load(Ordering::Relaxed), before_pinned);

        // 2) Branch main -> snapshot t1 (must yield distinct ETag & statistics!)
        let r_branch = super::super::handle_request(
            engine.clone(),
            Request::builder().uri(format!("/zarr/preview.png?url={repo_url}&branch=main&variable=elev&colormap_name=plasma&rescale=2200,4400")).body(Full::new(Bytes::new())).unwrap(),
        ).await.unwrap();
        let st_t1 = r_branch.status();
        let etag_t1 = r_branch.headers().get(ETAG).and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
        let png_t1 = r_branch.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(st_t1, StatusCode::OK, "r_branch failed: {}", String::from_utf8_lossy(&png_t1));
        assert_ne!(etag_t0, etag_t1);

        let r_stats0 = super::super::handle_request(
            engine.clone(),
            Request::builder().uri(format!("/zarr/statistics?url={repo_url}&tag=v1.0&variable=elev")).body(Full::new(Bytes::new())).unwrap(),
        ).await.unwrap();
        let r_stats1 = super::super::handle_request(
            engine.clone(),
            Request::builder().uri(format!("/zarr/statistics?url={repo_url}&branch=main&variable=elev")).body(Full::new(Bytes::new())).unwrap(),
        ).await.unwrap();
        let s0_json: Value = serde_json::from_slice(&r_stats0.into_body().collect().await.unwrap().to_bytes()).unwrap();
        let s1_json: Value = serde_json::from_slice(&r_stats1.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_ne!(s0_json["b1"]["min"], s1_json["b1"]["min"]);

        // 3) Security & error semantics:
        // Mutual exclusion -> 400
        let r_excl = super::super::handle_request(
            engine.clone(),
            Request::builder().uri(format!("/zarr/info?url={repo_url}&branch=main&snapshot={snap_t0_id}")).body(Full::new(Bytes::new())).unwrap(),
        ).await.unwrap();
        assert_eq!(r_excl.status(), StatusCode::BAD_REQUEST);
        // Traversal -> 400
        let r_trav = super::super::handle_request(
            engine.clone(),
            Request::builder().uri(format!("/zarr/info?url={repo_url}&branch=../../etc")).body(Full::new(Bytes::new())).unwrap(),
        ).await.unwrap();
        assert_eq!(r_trav.status(), StatusCode::BAD_REQUEST);
        // Unlistable HTTP branch -> 501
        let r_501 = super::super::handle_request(
            engine.clone(),
            Request::builder().uri(format!("/zarr/info?url={repo_url}&branch=dev")).body(Full::new(Bytes::new())).unwrap(),
        ).await.unwrap();
        assert_eq!(r_501.status(), StatusCode::NOT_IMPLEMENTED);
        // Remote->local file:// virtual chunk -> 403 Forbidden
        let r_403 = super::super::handle_request(
            engine.clone(),
            Request::builder().uri(format!("/zarr/preview.png?url={repo_url}&snapshot={snap_ssrf_id}&variable=elev")).body(Full::new(Bytes::new())).unwrap(),
        ).await.unwrap();
        assert_eq!(r_403.status(), StatusCode::FORBIDDEN);

        // 4) Local filesystem branch sequence listing (refs/branch.main/<seq>.json lex-first wins)
        let local_repo = std::env::temp_dir().join("cogzilla_icechunk_local_repo_test");
        let _ = std::fs::remove_dir_all(&local_repo);
        std::fs::create_dir_all(local_repo.join("snapshots")).unwrap();
        std::fs::create_dir_all(local_repo.join("manifests")).unwrap();
        std::fs::create_dir_all(local_repo.join("chunks")).unwrap();
        std::fs::create_dir_all(local_repo.join("refs/branch.main")).unwrap();
        for (k, v) in routes.lock().unwrap().iter() {
            if let Some(rel) = k.strip_prefix("/repo/") {
                if rel.starts_with("refs/branch.") { continue; }
                let dest = local_repo.join(rel);
                std::fs::create_dir_all(dest.parent().unwrap()).unwrap();
                std::fs::write(dest, v).unwrap();
            }
        }
        std::fs::write(local_repo.join("refs/branch.main/00000001.json"), format!(r#"{{"snapshot":"{snap_t1_id}"}}"#)).unwrap();
        std::fs::write(local_repo.join("refs/branch.main/00000002.json"), format!(r#"{{"snapshot":"{snap_t0_id}"}}"#)).unwrap();
        let r_local = super::super::handle_request(
            engine.clone(),
            Request::builder().uri(format!("/zarr/info?url={}", local_repo.display())).body(Full::new(Bytes::new())).unwrap(),
        ).await.unwrap();
        assert_eq!(r_local.status(), StatusCode::OK);
        let _ = std::fs::remove_dir_all(&local_repo);

        if let Ok(out_dir) = std::env::var("COGZILLA_ICECHUNK_PREVIEW_DIR") {
            std::fs::write(format!("{out_dir}/demo_714_t0.png"), &png_t0).unwrap();
            std::fs::write(format!("{out_dir}/demo_714_t1.png"), &png_t1).unwrap();
            eprintln!("ICECHUNK_TAG_ETAG={etag_t0}");
            eprintln!("ICECHUNK_BRANCH_ETAG={etag_t1}");
            eprintln!("ICECHUNK_T0_STATS={}", s0_json["b1"]);
            eprintln!("ICECHUNK_T1_STATS={}", s1_json["b1"]);
        }

        srv.abort();
    }

    fn write_test_zarr_v3(
        dir: &std::path::Path,
        gm_attrs: Value,
        x_vals: &[f64],
        y_vals: &[f64],
        x_units: Option<&str>,
        y_units: Option<&str>,
        data: &[f32],
    ) {
        let _ = std::fs::remove_dir_all(dir);
        std::fs::create_dir_all(dir.join("gm")).unwrap();
        std::fs::create_dir_all(dir.join("x/c")).unwrap();
        std::fs::create_dir_all(dir.join("y/c")).unwrap();
        std::fs::create_dir_all(dir.join("band/c/0")).unwrap();

        let root = serde_json::json!({"zarr_format": 3, "node_type": "group", "attributes": {}});
        std::fs::write(dir.join("zarr.json"), serde_json::to_vec(&root).unwrap()).unwrap();

        let gm_meta = serde_json::json!({
            "zarr_format": 3, "node_type": "array", "shape": [],
            "data_type": "int32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": []}},
            "chunk_key_encoding": {"name": "default"},
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "fill_value": 0,
            "attributes": gm_attrs
        });
        std::fs::write(dir.join("gm/zarr.json"), serde_json::to_vec(&gm_meta).unwrap()).unwrap();

        let mut x_attrs = serde_json::Map::new();
        x_attrs.insert("axis".into(), serde_json::json!("X"));
        if let Some(u) = x_units {
            x_attrs.insert("units".into(), serde_json::json!(u));
        }
        let x_meta = serde_json::json!({
            "zarr_format": 3, "node_type": "array", "shape": [x_vals.len()],
            "data_type": "float64",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [x_vals.len()]}},
            "chunk_key_encoding": {"name": "default"},
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "fill_value": 0.0,
            "dimension_names": ["x"],
            "attributes": x_attrs
        });
        std::fs::write(dir.join("x/zarr.json"), serde_json::to_vec(&x_meta).unwrap()).unwrap();
        let x_bytes: Vec<u8> = x_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(dir.join("x/c/0"), x_bytes).unwrap();

        let mut y_attrs = serde_json::Map::new();
        y_attrs.insert("axis".into(), serde_json::json!("Y"));
        if let Some(u) = y_units {
            y_attrs.insert("units".into(), serde_json::json!(u));
        }
        let y_meta = serde_json::json!({
            "zarr_format": 3, "node_type": "array", "shape": [y_vals.len()],
            "data_type": "float64",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [y_vals.len()]}},
            "chunk_key_encoding": {"name": "default"},
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "fill_value": 0.0,
            "dimension_names": ["y"],
            "attributes": y_attrs
        });
        std::fs::write(dir.join("y/zarr.json"), serde_json::to_vec(&y_meta).unwrap()).unwrap();
        let y_bytes: Vec<u8> = y_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(dir.join("y/c/0"), y_bytes).unwrap();

        let b_meta = serde_json::json!({
            "zarr_format": 3, "node_type": "array", "shape": [y_vals.len(), x_vals.len()],
            "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [y_vals.len(), x_vals.len()]}},
            "chunk_key_encoding": {"name": "default"},
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "fill_value": "NaN",
            "dimension_names": ["y", "x"],
            "attributes": {"grid_mapping": "gm"}
        });
        std::fs::write(dir.join("band/zarr.json"), serde_json::to_vec(&b_meta).unwrap()).unwrap();
        let b_bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(dir.join("band/c/0/0"), b_bytes).unwrap();
    }

    #[tokio::test]
    async fn zarr_info_point_tiles_support_geos_rad_m_omerc_rotated_pole_and_krovak() {
        use http_body_util::BodyExt;
        let base_tmp = std::env::temp_dir().join(format!("cogzilla_792_zarr_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base_tmp);
        std::fs::create_dir_all(&base_tmp).unwrap();
        let engine = Arc::new(TileEngine::new(32 * 1024 * 1024));

        // 1. GOES-16 full-disk geostationary in radians (sweep="x")
        let n = 64usize;
        let span = 0.151_872 * 2.0;
        let dx = span / (n as f64);
        let x_rad: Vec<f64> = (0..n).map(|i| -0.151_872 + (i as f64 + 0.5) * dx).collect();
        let y_rad: Vec<f64> = (0..n).map(|i| 0.151_872 - (i as f64 + 0.5) * dx).collect();
        let d_geos: Vec<f32> = (0..(n * n)).map(|i| (i as f32) + 10.0).collect();
        let dir_geos_rad = base_tmp.join("geos_rad.zarr");
        write_test_zarr_v3(
            &dir_geos_rad,
            serde_json::json!({
                "grid_mapping_name": "geostationary",
                "perspective_point_height": 35_786_023.0,
                "longitude_of_projection_origin": -75.0,
                "sweep_angle_axis": "x",
                "semi_major_axis": 6_378_137.0,
                "inverse_flattening": 298.257_222_101
            }),
            &x_rad,
            &y_rad,
            Some("rad"),
            Some("rad"),
            &d_geos,
        );
        let u_rad = dir_geos_rad.display().to_string();
        let r_info = super::super::handle_request(
            engine.clone(),
            Request::builder().uri(format!("/zarr/info?url={u_rad}&variable=band")).body(Full::new(Bytes::new())).unwrap(),
        ).await.unwrap();
        assert_eq!(r_info.status(), StatusCode::OK);
        let info: Value = serde_json::from_slice(&r_info.into_body().collect().await.unwrap().to_bytes()).unwrap();
        let wb = info["wgs84_bounds"].as_array().unwrap();
        assert!(wb[0].as_f64().unwrap() < -150.0 && wb[2].as_f64().unwrap() > 0.0, "wgs84_bounds={wb:?}");

        let r_pt = super::super::handle_request(
            engine.clone(),
            Request::builder().uri(format!("/zarr/point/-75.0,0.0?url={u_rad}&variable=band")).body(Full::new(Bytes::new())).unwrap(),
        ).await.unwrap();
        assert_eq!(r_pt.status(), StatusCode::OK);

        // Horizon-straddling tile (z=4/8/7: lon 0..22.5E, lat 0..21.9N) renders cleanly with Earth+space mask
        let r_tile = super::super::handle_request(
            engine.clone(),
            Request::builder().uri(format!("/zarr/tiles/WebMercatorQuad/4/8/7.npy?url={u_rad}&variable=band")).body(Full::new(Bytes::new())).unwrap(),
        ).await.unwrap();
        assert_eq!(r_tile.status(), StatusCode::OK);
        let npy = r_tile.into_body().collect().await.unwrap().to_bytes();
        let hdr = npy.iter().position(|&b| b == b'\n').unwrap() + 1;
        let payload = &npy[hdr..];
        let vals: Vec<f32> = payload.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        // Shape is [2, 256, 256]: band 0 = data, band 1 = mask (f32::MAX valid, f32::MIN space)
        let mask_plane = &vals[256 * 256..];
        let n_valid = mask_plane.iter().filter(|&&m| m > 0.0).count();
        assert!(n_valid > 0 && n_valid < 256 * 256, "expected Earth+space mix, got n_valid={n_valid}");

        // 2. Geostationary in metres (sweep="y")
        let x_m: Vec<f64> = x_rad.iter().map(|v| v * 35_785_831.0).collect();
        let y_m: Vec<f64> = y_rad.iter().map(|v| v * 35_785_831.0).collect();
        let dir_geos_m = base_tmp.join("geos_m.zarr");
        write_test_zarr_v3(
            &dir_geos_m,
            serde_json::json!({
                "grid_mapping_name": "geostationary",
                "perspective_point_height": 35_785_831.0,
                "longitude_of_projection_origin": 0.0,
                "sweep_angle_axis": "y"
            }),
            &x_m,
            &y_m,
            Some("m"),
            Some("m"),
            &d_geos,
        );
        let u_m = dir_geos_m.display().to_string();
        let r_pt_m = super::super::handle_request(
            engine.clone(),
            Request::builder().uri(format!("/zarr/point/0.0,0.0?url={u_m}&variable=band")).body(Full::new(Bytes::new())).unwrap(),
        ).await.unwrap();
        assert_eq!(r_pt_m.status(), StatusCode::OK);

        // 3. Rotated pole with 0..360 rlon [331.75..363.25] covering Central Europe (10E, 50N)
        let rlon: Vec<f64> = (0..n).map(|i| 331.75 + i as f64 * 0.5).collect();
        let rlat: Vec<f64> = (0..n).map(|i| 15.0 - i as f64 * 0.5).collect();
        let dir_rot = base_tmp.join("rotated.zarr");
        write_test_zarr_v3(
            &dir_rot,
            serde_json::json!({
                "grid_mapping_name": "rotated_latitude_longitude",
                "grid_north_pole_latitude": 39.25,
                "grid_north_pole_longitude": -162.0,
                "north_pole_grid_longitude": 0.0
            }),
            &rlon,
            &rlat,
            Some("degrees"),
            Some("degrees"),
            &d_geos,
        );
        let u_rot = dir_rot.display().to_string();
        let r_pt_rot = super::super::handle_request(
            engine.clone(),
            Request::builder().uri(format!("/zarr/point/10.0,50.0?url={u_rot}&variable=band")).body(Full::new(Bytes::new())).unwrap(),
        ).await.unwrap();
        assert_eq!(r_pt_rot.status(), StatusCode::OK);
        let r_tile_rot = super::super::handle_request(
            engine.clone(),
            Request::builder().uri(format!("/zarr/tiles/WebMercatorQuad/5/16/10.png?url={u_rot}&variable=band&rescale=0,5000")).body(Full::new(Bytes::new())).unwrap(),
        ).await.unwrap();
        assert_eq!(r_tile_rot.status(), StatusCode::OK);

        // 4. Oblique Mercator (CF "oblique_mercator")
        let crs_om = cogzilla_proj::CrsModel::from_epsg(26931).unwrap();
        let (jx, jy) = crs_om.from_lonlat_deg(-134.42, 58.30);
        let x_om: Vec<f64> = (0..n).map(|i| jx - 16_000.0 + (i as f64 + 0.5) * 500.0).collect();
        let y_om: Vec<f64> = (0..n).map(|i| jy + 16_000.0 - (i as f64 + 0.5) * 500.0).collect();
        let dir_om = base_tmp.join("omerc.zarr");
        write_test_zarr_v3(
            &dir_om,
            serde_json::json!({
                "grid_mapping_name": "oblique_mercator",
                "latitude_of_projection_origin": 57.0,
                "longitude_of_projection_origin": -133.666_666_666_667,
                "azimuth_of_central_line": 323.130_102_361_111,
                "rectified_grid_angle": 323.130_102_361_111,
                "scale_factor_at_projection_origin": 0.9999,
                "false_easting": 5_000_000.0,
                "false_northing": -5_000_000.0,
                "no_uoff": true,
                "semi_major_axis": 6_378_137.0,
                "inverse_flattening": 298.257_222_101
            }),
            &x_om,
            &y_om,
            Some("m"),
            Some("m"),
            &d_geos,
        );
        let u_om = dir_om.display().to_string();
        let r_pt_om = super::super::handle_request(
            engine.clone(),
            Request::builder().uri(format!("/zarr/point/-134.42,58.30?url={u_om}&variable=band")).body(Full::new(Bytes::new())).unwrap(),
        ).await.unwrap();
        assert_eq!(r_pt_om.status(), StatusCode::OK);

        // 5. Krovak (CF "krovak" with EPSG:5514 WKT) over Prague (14.42E, 50.08N)
        let crs_kr = cogzilla_proj::CrsModel::from_epsg(5514).unwrap();
        let (kx, ky) = crs_kr.from_lonlat_deg(14.42, 50.08);
        let x_kr: Vec<f64> = (0..n).map(|i| kx - 16_000.0 + (i as f64 + 0.5) * 500.0).collect();
        let y_kr: Vec<f64> = (0..n).map(|i| ky + 16_000.0 - (i as f64 + 0.5) * 500.0).collect();
        let dir_kr = base_tmp.join("krovak.zarr");
        write_test_zarr_v3(
            &dir_kr,
            serde_json::json!({
                "grid_mapping_name": "krovak",
                "crs_wkt": "PROJCRS[\"S-JTSK / Krovak East North\",ID[\"EPSG\",5514]]"
            }),
            &x_kr,
            &y_kr,
            Some("m"),
            Some("m"),
            &d_geos,
        );
        let u_kr = dir_kr.display().to_string();
        let r_pt_kr = super::super::handle_request(
            engine.clone(),
            Request::builder().uri(format!("/zarr/point/14.42,50.08?url={u_kr}&variable=band")).body(Full::new(Bytes::new())).unwrap(),
        ).await.unwrap();
        assert_eq!(r_pt_kr.status(), StatusCode::OK);

        let _ = std::fs::remove_dir_all(&base_tmp);
    }
}
