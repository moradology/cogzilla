//! Per-context Zarr caches and observability metrics (`ZarrCaches`).
//!
//! Moves all 5 Zarr caches out of process-global `OnceLock` singletons into a per-[`crate::TilerContext`]
//! [`ZarrCaches`] instance (full isolation across parallel `MemoryByteStore` unit tests and
//! `wasm32`-clean with `Instant` TTL checks gated off `wasm32`):
//! 1. [`ZarrRefCache`]: Icechunk immutable snapshot ID + TTL-bounded mutable branch/tag cache.
//! 2. [`ZarrHierarchyCache`]: `ByteBudget`/`EvictTarget`-bounded + singleflight-deduplicated store
//!    hierarchy + virtual store + per-validator [`ZarrGeoCache`].
//! 3. [`ZarrGeoCache`]: per-store-validator resolved `Arc<ZarrGeo>` (1D `Rectilinear1D` tables and
//!    2D `CurvilinearGrid2D` 16x16-patch BVH spatial indexes) keyed by `(group_path, variable)`.
//! 4. [`ZarrRemoteChunkCache`]: 128 MiB `ByteBudget`/`EvictTarget`-bounded + singleflight remote
//!    chunk & byte-range cache + `size_cache` (up to 8,192 entries).
//! 5. [`ZarrShardIndexCache`]: 16 MiB `ByteBudget`/`EvictTarget`-bounded + singleflight cache
//!    dedicated to Zarr v3 `sharding_indexed` footers + `total_size`.

use std::borrow::Borrow;
use std::hash::Hash;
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

/// Default byte budget for [`ZarrRemoteChunkCache`] (128 MiB).
pub const MAX_ZARR_REMOTE_CHUNK_CACHE_BYTES: u64 = 128 * 1024 * 1024;
/// Default byte budget for [`ZarrShardIndexCache`] (16 MiB).
pub const MAX_ZARR_SHARD_INDEX_CACHE_BYTES: u64 = 16 * 1024 * 1024;

/// Target-agnostic monotonic timestamp (`std::time::Instant` on native, no-op on `wasm32`
/// where `Instant::now()` panics at runtime).
#[derive(Clone, Copy, Debug)]
pub struct Timestamp {
    #[cfg(not(target_arch = "wasm32"))]
    inner: std::time::Instant,
}

impl Timestamp {
    #[inline]
    pub fn now() -> Self {
        Self {
            #[cfg(not(target_arch = "wasm32"))]
            inner: std::time::Instant::now(),
        }
    }

    #[inline]
    pub fn elapsed(&self) -> Duration {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.inner.elapsed()
        }
        #[cfg(target_arch = "wasm32")]
        {
            Duration::ZERO
        }
    }
}

/// Target-agnostic concurrent map supporting iteration, `remove_if`, and `retain` for `EvictTarget`.
struct ZarrMap<K, V> {
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    inner: dashmap::DashMap<K, V, ahash::RandomState>,
    #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
    inner: std::sync::RwLock<std::collections::HashMap<K, V>>,
}

impl<K: Eq + Hash, V> Default for ZarrMap<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Eq + Hash, V> ZarrMap<K, V> {
    fn new() -> Self {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            Self {
                inner: dashmap::DashMap::with_hasher(ahash::RandomState::new()),
            }
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            Self {
                inner: std::sync::RwLock::new(std::collections::HashMap::new()),
            }
        }
    }

    fn len(&self) -> usize {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.inner.len()
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            self.inner.read().map(|g| g.len()).unwrap_or(0)
        }
    }

    fn clear(&self) {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.inner.clear();
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            if let Ok(mut g) = self.inner.write() {
                g.clear();
            }
        }
    }

    fn insert(&self, key: K, val: V) -> Option<V> {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.inner.insert(key, val)
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            self.inner
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .insert(key, val)
        }
    }

    fn remove<Q>(&self, key: &Q) -> Option<(K, V)>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.inner.remove(key)
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            self.inner
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .remove_entry(key)
        }
    }

    fn remove_if<Q>(&self, key: &Q, pred: impl FnOnce(&K, &V) -> bool) -> Option<(K, V)>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.inner.remove_if(key, pred)
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            let mut g = self.inner.write().unwrap_or_else(|e| e.into_inner());
            let should_remove = g.get_key_value(key).is_some_and(|(k, v)| pred(k, v));
            if should_remove {
                g.remove_entry(key)
            } else {
                None
            }
        }
    }

    fn with_value<Q, R>(&self, key: &Q, f: impl FnOnce(&V) -> R) -> Option<R>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.inner.get(key).map(|r| f(r.value()))
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            self.inner.read().ok().and_then(|g| g.get(key).map(f))
        }
    }

    fn with_value_mut<Q, R>(&self, key: &Q, f: impl FnOnce(&mut V) -> R) -> Option<R>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.inner.get_mut(key).map(|mut r| f(r.value_mut()))
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            self.inner
                .write()
                .ok()
                .and_then(|mut g| g.get_mut(key).map(f))
        }
    }

    fn get_or_insert_with(&self, key: K, f: impl FnOnce() -> V) -> V
    where
        V: Clone,
    {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.inner.entry(key).or_insert_with(f).value().clone()
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            if let Ok(g) = self.inner.read()
                && let Some(v) = g.get(&key)
            {
                return v.clone();
            }
            let mut g = self.inner.write().unwrap_or_else(|e| e.into_inner());
            g.entry(key).or_insert_with(f).clone()
        }
    }

    fn collect_candidates<T>(&self, mut f: impl FnMut(&K, &V) -> T) -> Vec<T> {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.inner
                .iter()
                .map(|item| f(item.key(), item.value()))
                .collect()
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            self.inner
                .read()
                .map(|g| g.iter().map(|(k, v)| f(k, v)).collect())
                .unwrap_or_default()
        }
    }

    fn retain(&self, mut f: impl FnMut(&K, &mut V) -> bool) {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.inner.retain(|k, v| f(k, v));
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            if let Ok(mut g) = self.inner.write() {
                g.retain(|k, v| f(k, v));
            }
        }
    }
}

/// Target-agnostic singleflight async lock (`tokio::sync::Mutex` on native-io, no-op on wasm32).
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(crate) type FlightLock = Arc<tokio::sync::Mutex<()>>;
#[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
pub(crate) type FlightLock = Arc<()>;

#[inline]
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn new_flight_lock() -> FlightLock {
    Arc::new(tokio::sync::Mutex::new(()))
}

#[inline]
#[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
fn new_flight_lock() -> FlightLock {
    Arc::new(())
}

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

struct ZarrChunkEntry {
    bytes: Bytes,
    last_used: AtomicU64,
}

/// Bounded LRU remote Zarr chunk & shard-range cache backed by [`ByteBudget`] with per-key
/// singleflight deduplication and a bounded `size_cache` (up to 8,192 entries).
pub struct ZarrRemoteChunkCache {
    map: ZarrMap<Arc<str>, ZarrChunkEntry>,
    inflight: ZarrMap<Arc<str>, FlightLock>,
    size_cache: ZarrMap<Arc<str>, Option<u64>>,
    budget: ByteBudget,
}

impl ZarrRemoteChunkCache {
    pub fn new(max_bytes: u64) -> Self {
        Self {
            map: ZarrMap::new(),
            inflight: ZarrMap::new(),
            size_cache: ZarrMap::new(),
            budget: ByteBudget::new(max_bytes),
        }
    }

    pub fn get(&self, uri: &str) -> Option<Bytes> {
        self.map.with_value(uri, |entry| {
            self.budget.touch_hit(&entry.last_used);
            entry.bytes.clone()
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

    pub async fn get_or_fetch<F, Fut>(&self, key: &str, fetch: F) -> Result<Option<Vec<u8>>, ZarrError>
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = Result<Option<Bytes>, ZarrError>>,
    {
        if let Some(cached) = self.get(key) {
            return Ok(Some(cached.to_vec()));
        }
        let arc_key: Arc<str> = Arc::from(key);
        let lock = self.acquire_lock(&arc_key);
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        let _guard = lock.lock().await;
        if let Some(cached) = self.get(key) {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            drop(_guard);
            self.release_lock(&arc_key, &lock);
            return Ok(Some(cached.to_vec()));
        }
        let res = fetch().await;
        let out = match res {
            Ok(Some(bytes)) => {
                let vec = bytes.to_vec();
                self.put(Arc::clone(&arc_key), bytes);
                Ok(Some(vec))
            }
            Ok(None) => Ok(None),
            Err(e) => Err(e),
        };
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        drop(_guard);
        self.release_lock(&arc_key, &lock);
        out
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
        let lock = self.acquire_lock(&arc_key);
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        let _guard = lock.lock().await;
        if let Some(sz) = self.size_cache.with_value(uri, |v| *v) {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            drop(_guard);
            self.release_lock(&arc_key, &lock);
            return Ok(sz);
        }
        let res = fetch().await;
        if let Ok(sz) = &res {
            self.record_size(uri, *sz);
        }
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        drop(_guard);
        self.release_lock(&arc_key, &lock);
        res
    }

    pub fn record_size(&self, uri: &str, sz: Option<u64>) {
        if self.size_cache.len() >= 8192 {
            self.size_cache.clear();
        }
        self.size_cache.insert(Arc::from(uri), sz);
    }

    pub fn put(&self, uri: Arc<str>, bytes: Bytes) {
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

    pub fn clear(&self) {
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

    pub fn current_bytes(&self) -> u64 {
        self.budget.current_bytes_acquire()
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.len() == 0
    }

    pub fn inflight_len(&self) -> usize {
        self.inflight.len()
    }
}

impl EvictTarget for ZarrRemoteChunkCache {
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

struct ZarrShardIndexEntry {
    bytes: Bytes,
    total_size: u64,
    last_used: AtomicU64,
}

/// Dedicated bounded LRU cache for Zarr v3 `sharding_indexed` footer bytes + shard sizes,
/// separated from [`ZarrRemoteChunkCache`] so large inner-chunk reads can never evict tiny
/// shard indexes.
pub struct ZarrShardIndexCache {
    map: ZarrMap<Arc<str>, ZarrShardIndexEntry>,
    inflight: ZarrMap<Arc<str>, FlightLock>,
    budget: ByteBudget,
}

impl ZarrShardIndexCache {
    pub fn new(max_bytes: u64) -> Self {
        Self {
            map: ZarrMap::new(),
            inflight: ZarrMap::new(),
            budget: ByteBudget::new(max_bytes),
        }
    }

    pub fn get(&self, key: &str) -> Option<(Bytes, u64)> {
        self.map.with_value(key, |entry| {
            self.budget.touch_hit(&entry.last_used);
            (entry.bytes.clone(), entry.total_size)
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

    pub fn put(&self, key: Arc<str>, bytes: Bytes, total_size: u64) {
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

    pub async fn get_or_fetch<F, Fut>(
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
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        let _guard = lock.lock().await;
        if let Some((bytes, total_size)) = self.get(key) {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            drop(_guard);
            self.release_lock(&key_arc, &lock);
            return Ok(Some((bytes.to_vec(), total_size)));
        }
        let res = fetch().await;
        let out = match res {
            Ok(Some((bytes, total_size))) => {
                let vec = bytes.to_vec();
                self.put(Arc::clone(&key_arc), bytes, total_size);
                Ok(Some((vec, total_size)))
            }
            Ok(None) => Ok(None),
            Err(e) => Err(e),
        };
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        drop(_guard);
        self.release_lock(&key_arc, &lock);
        out
    }

    pub fn clear(&self) {
        let mut removed = 0u64;
        self.map.retain(|_, entry| {
            removed = removed.saturating_add(entry.bytes.len() as u64);
            false
        });
        if removed > 0 {
            self.budget.sub(removed);
        }
    }

    pub fn current_bytes(&self) -> u64 {
        self.budget.current_bytes_acquire()
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.len() == 0
    }

    pub fn inflight_len(&self) -> usize {
        self.inflight.len()
    }
}

impl EvictTarget for ZarrShardIndexCache {
    type Key = Arc<str>;

    fn current_usage(&self) -> Option<u64> {
        None
    }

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
