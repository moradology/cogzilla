//! Per-context Zarr caches (`ZarrCaches`): ref resolution, opened hierarchies, curvilinear BVHs,
//! remote chunks, shard indexes, and observability metrics (#855).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use bytes::Bytes;
use cogzilla_io::{ByteBudget, EvictTarget};
use cogzilla_zarr::{
    ArrayMeta, GroupView, TimeseriesTzSlab, ZarrError, ZarrGeo, ZarrHierarchy, ZarrStore,
    ZarrWindowBlocks, resolve_geo,
};
use serde::{Deserialize, Serialize};

pub(crate) use super::cache_map::{FlightLock, Timestamp};
use super::cache_map::{ZarrMap, new_flight_lock};

pub const MAX_ZARR_REMOTE_CHUNK_CACHE_BYTES: u64 = 128 * 1024 * 1024;
pub const MAX_ZARR_SHARD_INDEX_CACHE_BYTES: u64 = 16 * 1024 * 1024;

/// Observability counters for Zarr reads, holes, decoded bytes, cap refusals, and geo cache hits.
#[derive(Debug, Default)]
pub struct ZarrMetrics {
    pub stores_opened: AtomicU64,
    pub chunks_fetched: AtomicU64,
    pub chunk_holes: AtomicU64,
    pub bytes_decoded: AtomicU64,
    pub cap_refusals: AtomicU64,
    pub geo_cache_hits: AtomicU64,
    pub geo_cache_misses: AtomicU64,
}

/// Point-in-time snapshot of [`ZarrCaches`] telemetry and cache occupancy (for `/stats` & `/metrics`).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ZarrCacheStats {
    pub stores_opened: u64,
    pub chunks_fetched: u64,
    pub chunk_holes: u64,
    pub bytes_decoded: u64,
    pub cap_refusals: u64,
    pub geo_cache_hits: u64,
    pub geo_cache_misses: u64,
    pub hierarchy_cache_entries: usize,
    pub remote_chunk_cache_bytes: u64,
    pub shard_index_cache_bytes: u64,
}

/// Per-store-validator cache of resolved [`ZarrGeo`] (1D rectilinear lookup tables and 2D
/// curvilinear 16x16-patch BVH spatial indexes, #820) keyed by `(group_path, variable)`.
#[derive(Default)]
pub struct ZarrGeoCache {
    map: ZarrMap<(String, String), Arc<ZarrGeo>>,
    inflight: ZarrMap<(String, String), FlightLock>,
}

impl ZarrGeoCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.len() == 0
    }
}

/// Cached opened Zarr hierarchy + optional layered virtual store + per-validator [`ZarrGeoCache`].
pub struct CachedZarrStore {
    pub hierarchy: Arc<ZarrHierarchy>,
    pub virtual_store: Option<Arc<dyn ZarrStore>>,
    pub validator: String,
    pub geo_cache: Arc<ZarrGeoCache>,
    pub fetched_at: Timestamp,
    pub last_used: AtomicU64,
}

#[derive(Clone)]
pub struct CachedZarrRef {
    pub snapshot_id: String,
    pub fetched_at: Timestamp,
    pub immutable: bool,
}

/// Cache of resolved Icechunk snapshot IDs for immutable tags and TTL-bounded mutable branches.
#[derive(Default)]
pub struct ZarrRefCache {
    map: ZarrMap<String, CachedZarrRef>,
}

impl ZarrRefCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get_fresh(&self, key: &str, is_remote: bool, ttl: Duration) -> Option<String> {
        self.map.with_value(key, |e| {
            let fresh = e.immutable
                || (is_remote && ttl > Duration::ZERO && e.fetched_at.elapsed() < ttl);
            fresh.then(|| e.snapshot_id.clone())
        })?
    }

    pub fn insert(&self, key: String, snapshot_id: String, immutable: bool) {
        if self.map.len() >= 1024 {
            self.map.clear();
        }
        self.map.insert(
            key,
            CachedZarrRef {
                snapshot_id,
                fetched_at: Timestamp::now(),
                immutable,
            },
        );
    }

    pub fn clear(&self) {
        self.map.clear();
    }
}

/// `ByteBudget`/`EvictTarget`-bounded + singleflight-deduplicated Zarr hierarchy cache.
pub struct ZarrHierarchyCache {
    map: ZarrMap<String, CachedZarrStore>,
    inflight: ZarrMap<String, FlightLock>,
    budget: ByteBudget,
}

impl Default for ZarrHierarchyCache {
    fn default() -> Self {
        Self::new()
    }
}

impl ZarrHierarchyCache {
    pub fn new() -> Self {
        Self {
            map: ZarrMap::new(),
            inflight: ZarrMap::new(),
            budget: ByteBudget::new(1024),
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.map.len() == 0
    }

    #[inline(always)]
    pub fn clear(&self) {
        self.map.clear();
        self.inflight.clear();
    }

    pub(crate) fn acquire_lock(&self, url: &str) -> FlightLock {
        self.inflight
            .get_or_insert_with(url.to_string(), new_flight_lock)
    }

    pub(crate) fn release_lock(&self, url: &str, lock: &FlightLock) {
        self.inflight
            .remove_if(url, |_, v| Arc::ptr_eq(v, lock) && Arc::strong_count(v) <= 2);
    }

    #[inline(always)]
    pub(crate) fn touch(&self, entry: &CachedZarrStore) {
        entry
            .last_used
            .store(self.budget.touch(), Ordering::Relaxed);
    }

    #[inline(always)]
    pub(crate) fn next_stamp(&self) -> u64 {
        self.budget.touch()
    }

    pub(crate) fn get_if<R>(&self, key: &str, f: impl FnOnce(&CachedZarrStore) -> Option<R>) -> Option<R> {
        self.map.with_value(key, f)?
    }

    pub(crate) fn get_mut_if<R>(
        &self,
        key: &str,
        f: impl FnOnce(&mut CachedZarrStore) -> Option<R>,
    ) -> Option<R> {
        self.map.with_value_mut(key, f)?
    }

    pub(crate) fn insert_and_evict(&self, key: String, entry: CachedZarrStore, max_entries: usize) {
        self.map.insert(key, entry);
        let limit = max_entries.max(1) as u64;
        if self.map.len() as u64 > limit {
            self.budget.evict_to_limit(self, limit);
        }
    }

    pub fn geo_cache_for(&self, url: &str, validator: &str) -> Option<Arc<ZarrGeoCache>> {
        if let Some(gc) = self.map.with_value(url, |entry| {
            (entry.validator == validator).then(|| Arc::clone(&entry.geo_cache))
        })? {
            return Some(gc);
        }
        if let Some(sid) = validator.strip_prefix("icechunk:") {
            let hkey = format!("{url}#snap:{sid}");
            if let Some(gc) = self.map.with_value(&hkey, |entry| {
                (entry.validator == validator).then(|| Arc::clone(&entry.geo_cache))
            })? {
                return Some(gc);
            }
        }
        None
    }
}

impl EvictTarget for ZarrHierarchyCache {
    type Key = String;

    fn current_usage(&self) -> Option<u64> {
        Some(self.map.len() as u64)
    }

    fn candidates(&self) -> Vec<(u64, Self::Key)> {
        self.map
            .collect_candidates(|k, v| (v.last_used.load(Ordering::Relaxed), k.clone()))
    }

    fn remove_if_cold(&self, key: &Self::Key, expected_stamp: u64) -> Option<u64> {
        self.map
            .remove_if(key, |_, v| {
                v.last_used.load(Ordering::Relaxed) == expected_stamp
            })
            .map(|_| 1)
    }

    fn remove_now(&self, key: &Self::Key) -> Option<u64> {
        self.map.remove(key).map(|_| 1)
    }
}

struct ByteCacheEntry<M> {
    bytes: Bytes,
    meta: M,
    last_used: AtomicU64,
}

/// Shared bounded LRU byte cache with per-key singleflight deduplication.
struct SingleFlightByteCache<M: Copy> {
    map: ZarrMap<Arc<str>, ByteCacheEntry<M>>,
    inflight: ZarrMap<Arc<str>, FlightLock>,
    budget: ByteBudget,
    max_entry_bytes: u64,
}

impl<M: Copy> SingleFlightByteCache<M> {
    fn new(max_bytes: u64, max_entry_bytes: u64) -> Self {
        Self {
            map: ZarrMap::new(),
            inflight: ZarrMap::new(),
            budget: ByteBudget::new(max_bytes),
            max_entry_bytes,
        }
    }

    fn get(&self, key: &str) -> Option<(Bytes, M)> {
        self.map.with_value(key, |entry| {
            self.budget.touch_hit(&entry.last_used);
            (entry.bytes.clone(), entry.meta)
        })
    }

    fn acquire_lock(&self, key: &Arc<str>) -> FlightLock {
        self.inflight
            .get_or_insert_with(Arc::clone(key), new_flight_lock)
    }

    fn release_lock(&self, key: &Arc<str>, lock: &FlightLock) {
        self.inflight
            .remove_if(key, |_, v| Arc::ptr_eq(v, lock) && Arc::strong_count(v) <= 2);
    }

    fn put(&self, key: Arc<str>, bytes: Bytes, meta: M, evict_to_exact_limit: bool) {
        let len = bytes.len() as u64;
        if len == 0 || len > self.max_entry_bytes || len > self.budget.max_bytes() {
            return;
        }
        let mut now = self.budget.add(len);
        let stamp = self.budget.touch();
        if let Some(old) = self.map.insert(
            key,
            ByteCacheEntry {
                bytes,
                meta,
                last_used: AtomicU64::new(stamp),
            },
        ) {
            now = self.budget.sub(old.bytes.len() as u64);
        }
        if now > self.budget.max_bytes() {
            if evict_to_exact_limit {
                self.budget.evict_to_limit(self, self.budget.max_bytes());
            } else {
                self.budget.evict_to_budget(self);
            }
        }
    }

    async fn get_or_fetch<F, Fut>(
        &self,
        key: &str,
        evict_to_exact_limit: bool,
        fetch: F,
    ) -> Result<Option<(Vec<u8>, M)>, ZarrError>
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = Result<Option<(Bytes, M)>, ZarrError>>,
    {
        if let Some((bytes, meta)) = self.get(key) {
            return Ok(Some((bytes.to_vec(), meta)));
        }
        let arc_key: Arc<str> = Arc::from(key);
        let lock = self.acquire_lock(&arc_key);
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        let _guard = lock.lock().await;
        if let Some((bytes, meta)) = self.get(key) {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            drop(_guard);
            self.release_lock(&arc_key, &lock);
            return Ok(Some((bytes.to_vec(), meta)));
        }
        let res = fetch().await;
        let out = match res {
            Ok(Some((bytes, meta))) => {
                let vec = bytes.to_vec();
                self.put(Arc::clone(&arc_key), bytes, meta, evict_to_exact_limit);
                Ok(Some((vec, meta)))
            }
            Ok(None) => Ok(None),
            Err(e) => Err(e),
        };
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        drop(_guard);
        self.release_lock(&arc_key, &lock);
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

    fn current_bytes(&self) -> u64 {
        self.budget.current_bytes_acquire()
    }
    fn len(&self) -> usize {
        self.map.len()
    }
    fn is_empty(&self) -> bool {
        self.map.len() == 0
    }
    fn inflight_len(&self) -> usize {
        self.inflight.len()
    }
}

impl<M: Copy> EvictTarget for SingleFlightByteCache<M> {
    type Key = Arc<str>;

    fn candidates(&self) -> Vec<(u64, Arc<str>)> {
        self.map
            .collect_candidates(|k, v| (v.last_used.load(Ordering::Relaxed), Arc::clone(k)))
    }

    fn remove_if_cold(&self, key: &Arc<str>, expected_stamp: u64) -> Option<u64> {
        self.map
            .remove_if(key, |_, v| {
                v.last_used.load(Ordering::Relaxed) == expected_stamp
            })
            .map(|(_, v)| v.bytes.len() as u64)
    }

    fn remove_now(&self, key: &Arc<str>) -> Option<u64> {
        self.map.remove(key).map(|(_, v)| v.bytes.len() as u64)
    }
}

/// Bounded LRU remote Zarr chunk & shard-range cache backed by [`ByteBudget`] with per-key
/// singleflight deduplication and a bounded `size_cache` (up to 8,192 entries).
pub struct ZarrRemoteChunkCache {
    inner: SingleFlightByteCache<()>,
    size_cache: ZarrMap<Arc<str>, Option<u64>>,
}

impl ZarrRemoteChunkCache {
    pub fn new(max_bytes: u64) -> Self {
        Self {
            inner: SingleFlightByteCache::new(max_bytes, 16 * 1024 * 1024),
            size_cache: ZarrMap::new(),
        }
    }

    pub fn get(&self, uri: &str) -> Option<Bytes> {
        self.inner.get(uri).map(|(b, ())| b)
    }

    pub async fn get_or_fetch<F, Fut>(&self, key: &str, fetch: F) -> Result<Option<Vec<u8>>, ZarrError>
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = Result<Option<Bytes>, ZarrError>>,
    {
        self.inner
            .get_or_fetch(key, false, || async { Ok(fetch().await?.map(|b| (b, ()))) })
            .await
            .map(|o| o.map(|(v, ())| v))
    }

    pub async fn get_or_fetch_size<F, Fut>(
        &self,
        uri: &str,
        fetch: F,
    ) -> Result<Option<u64>, ZarrError>
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = Result<Option<u64>, ZarrError>>,
    {
        if let Some(sz) = self.size_cache.with_value(uri, |v| *v) {
            return Ok(sz);
        }
        let arc_key: Arc<str> = Arc::from(format!("sz:{uri}"));
        let lock = self.inner.acquire_lock(&arc_key);
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        let _guard = lock.lock().await;
        if let Some(sz) = self.size_cache.with_value(uri, |v| *v) {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            drop(_guard);
            self.inner.release_lock(&arc_key, &lock);
            return Ok(sz);
        }
        let res = fetch().await;
        if let Ok(sz) = &res {
            self.record_size(uri, *sz);
        }
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        drop(_guard);
        self.inner.release_lock(&arc_key, &lock);
        res
    }

    pub fn record_size(&self, uri: &str, sz: Option<u64>) {
        if self.size_cache.len() >= 8192 {
            self.size_cache.clear();
        }
        self.size_cache.insert(Arc::from(uri), sz);
    }

    pub fn put(&self, uri: Arc<str>, bytes: Bytes) {
        self.inner.put(uri, bytes, (), false);
    }

    pub fn clear(&self) {
        self.inner.clear();
        self.size_cache.clear();
    }

    pub fn current_bytes(&self) -> u64 {
        self.inner.current_bytes()
    }
    pub fn len(&self) -> usize {
        self.inner.len()
    }
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }
    pub fn inflight_len(&self) -> usize {
        self.inner.inflight_len()
    }
}

/// Dedicated bounded LRU cache for Zarr v3 `sharding_indexed` footer bytes + shard sizes,
/// separated from [`ZarrRemoteChunkCache`] so large inner-chunk reads can never evict tiny
/// shard indexes.
pub struct ZarrShardIndexCache {
    inner: SingleFlightByteCache<u64>,
}

impl ZarrShardIndexCache {
    pub fn new(max_bytes: u64) -> Self {
        Self {
            inner: SingleFlightByteCache::new(max_bytes, u64::MAX),
        }
    }

    pub fn get(&self, key: &str) -> Option<(Bytes, u64)> {
        self.inner.get(key)
    }

    pub fn put(&self, key: Arc<str>, bytes: Bytes, total_size: u64) {
        self.inner.put(key, bytes, total_size, true);
    }

    pub async fn get_or_fetch<F, Fut>(
        &self,
        key: &str,
        fetch: F,
    ) -> Result<Option<(Vec<u8>, u64)>, ZarrError>
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = Result<Option<(Bytes, u64)>, ZarrError>>,
    {
        self.inner.get_or_fetch(key, true, fetch).await
    }

    pub fn clear(&self) {
        self.inner.clear();
    }
    pub fn current_bytes(&self) -> u64 {
        self.inner.current_bytes()
    }
    pub fn len(&self) -> usize {
        self.inner.len()
    }
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }
    pub fn inflight_len(&self) -> usize {
        self.inner.inflight_len()
    }
}

/// All 5 Zarr caches + observability metrics scoped to a single [`crate::TilerContext`].
pub struct ZarrCaches {
    pub refs: ZarrRefCache,
    pub hierarchies: ZarrHierarchyCache,
    pub remote_chunks: ZarrRemoteChunkCache,
    pub shard_indexes: ZarrShardIndexCache,
    pub metrics: ZarrMetrics,
}

impl Default for ZarrCaches {
    fn default() -> Self {
        Self::new()
    }
}

impl ZarrCaches {
    pub fn new() -> Self {
        Self::with_budgets(
            MAX_ZARR_REMOTE_CHUNK_CACHE_BYTES,
            MAX_ZARR_SHARD_INDEX_CACHE_BYTES,
        )
    }

    pub fn with_budgets(remote_chunk_bytes: u64, shard_index_bytes: u64) -> Self {
        Self {
            refs: ZarrRefCache::new(),
            hierarchies: ZarrHierarchyCache::new(),
            remote_chunks: ZarrRemoteChunkCache::new(remote_chunk_bytes),
            shard_indexes: ZarrShardIndexCache::new(shard_index_bytes),
            metrics: ZarrMetrics::default(),
        }
    }

    /// Flush all cached Zarr refs, hierarchies (and their per-store `ZarrGeoCache`s),
    /// remote chunks, and shard indexes.
    pub fn clear(&self) {
        self.refs.clear();
        self.hierarchies.clear();
        self.remote_chunks.clear();
        self.shard_indexes.clear();
    }

    /// Snapshot current Zarr metrics and cache occupancy.
    pub fn stats(&self) -> ZarrCacheStats {
        ZarrCacheStats {
            stores_opened: self.metrics.stores_opened.load(Ordering::Relaxed),
            chunks_fetched: self.metrics.chunks_fetched.load(Ordering::Relaxed),
            chunk_holes: self.metrics.chunk_holes.load(Ordering::Relaxed),
            bytes_decoded: self.metrics.bytes_decoded.load(Ordering::Relaxed),
            cap_refusals: self.metrics.cap_refusals.load(Ordering::Relaxed),
            geo_cache_hits: self.metrics.geo_cache_hits.load(Ordering::Relaxed),
            geo_cache_misses: self.metrics.geo_cache_misses.load(Ordering::Relaxed),
            hierarchy_cache_entries: self.hierarchies.len(),
            remote_chunk_cache_bytes: self.remote_chunks.current_bytes(),
            shard_index_cache_bytes: self.shard_indexes.current_bytes(),
        }
    }

    /// Record chunk/hole/decoded-byte metrics for a completed Zarr window read.
    pub fn record_window_metrics(&self, wb: &ZarrWindowBlocks) {
        let mut present = 0u64;
        let mut holes = 0u64;
        let mut decoded_bytes = 0u64;
        for blk in &wb.blocks {
            match blk {
                Some(b) => {
                    present += 1;
                    decoded_bytes = decoded_bytes.saturating_add(b.data.len() as u64);
                }
                None => holes += 1,
            }
        }
        self.metrics
            .chunks_fetched
            .fetch_add(present, Ordering::Relaxed);
        self.metrics.chunk_holes.fetch_add(holes, Ordering::Relaxed);
        self.metrics
            .bytes_decoded
            .fetch_add(decoded_bytes, Ordering::Relaxed);
    }

    /// Record chunk/hole/decoded-byte metrics for a streamed timeseries `tz` slab.
    pub fn record_timeseries_slab_metrics(&self, slab: &TimeseriesTzSlab) {
        let mut present = 0u64;
        let mut holes = 0u64;
        let mut decoded_bytes = 0u64;
        for blk in &slab.chunks {
            match blk {
                Some(b) => {
                    present += 1;
                    decoded_bytes = decoded_bytes.saturating_add(b.len() as u64);
                }
                None => holes += 1,
            }
        }
        self.metrics
            .chunks_fetched
            .fetch_add(present, Ordering::Relaxed);
        self.metrics.chunk_holes.fetch_add(holes, Ordering::Relaxed);
        self.metrics
            .bytes_decoded
            .fetch_add(decoded_bytes, Ordering::Relaxed);
    }

    /// Record a Zarr cap refusal (called when `ZarrError::CapExceeded` / `ChunkTooLarge` is hit).
    #[inline]
    pub fn record_cap_refusal(&self) {
        self.metrics.cap_refusals.fetch_add(1, Ordering::Relaxed);
    }

    /// Resolve [`ZarrGeo`] for `(group_path, variable)` using the per-store [`ZarrGeoCache`]
    /// inside [`ZarrHierarchyCache`] so 1D rectilinear tables and 2D curvilinear 16x16-patch
    /// BVHs are built once per store validator and reused across every open/tile/bbox/preview/
    /// contours/point/stats/timeseries/STAC-open request (#820, #855).
    #[allow(clippy::too_many_arguments)]
    pub async fn resolve_geo_cached<Z: ZarrStore>(
        &self,
        url: Option<&str>,
        validator: &str,
        store: &Z,
        group: &GroupView<'_>,
        group_path: Option<&str>,
        variable: &str,
        meta: &ArrayMeta,
    ) -> Result<Arc<ZarrGeo>, ZarrError> {
        let Some(gc) = url.and_then(|u| self.hierarchies.geo_cache_for(u, validator)) else {
            self.metrics
                .geo_cache_misses
                .fetch_add(1, Ordering::Relaxed);
            return Ok(Arc::new(resolve_geo(store, group, meta).await?));
        };
        let key = (
            group_path.unwrap_or("").trim_matches('/').to_string(),
            variable.to_string(),
        );
        if let Some(hit) = gc.map.with_value(&key, Arc::clone) {
            self.metrics.geo_cache_hits.fetch_add(1, Ordering::Relaxed);
            return Ok(hit);
        }
        let lock = gc
            .inflight
            .get_or_insert_with(key.clone(), new_flight_lock);
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        let _guard = lock.lock().await;
        if let Some(hit) = gc.map.with_value(&key, Arc::clone) {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            drop(_guard);
            gc.inflight
                .remove_if(&key, |_, v| Arc::ptr_eq(v, &lock) && Arc::strong_count(v) <= 2);
            self.metrics.geo_cache_hits.fetch_add(1, Ordering::Relaxed);
            return Ok(hit);
        }
        self.metrics
            .geo_cache_misses
            .fetch_add(1, Ordering::Relaxed);
        let resolved = resolve_geo(store, group, meta).await;
        let out = match resolved {
            Ok(geo) => {
                let arc = Arc::new(geo);
                if gc.map.len() >= 256 {
                    gc.map.clear();
                }
                gc.map.insert(key.clone(), Arc::clone(&arc));
                Ok(arc)
            }
            Err(e) => Err(e),
        };
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        drop(_guard);
        gc.inflight
            .remove_if(&key, |_, v| Arc::ptr_eq(v, &lock) && Arc::strong_count(v) <= 2);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
            geo_cache: Arc::new(ZarrGeoCache::default()),
            fetched_at: Timestamp::now(),
            last_used: AtomicU64::new(stamp),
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
    }
}
