//! Per-context Zarr caches (`ZarrCaches`): ref resolution, opened hierarchies, curvilinear BVHs,
//! remote chunks, shard indexes, and observability metrics.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use bytes::Bytes;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use cogzilla_io::{FlightClaim, StripedFlightOwner, StripedFlights, UnprobedFlightClaim};
use cogzilla_io::{
    ByteBudget, ConditionalBytes, FlightLockGuard, FlightLockRegistry, RemoteValidator,
    SingleflightLruCache, StampedMapEvictTarget, SyncMap,
};
use cogzilla_zarr::{
    ArrayMeta, GroupView, MultiscalePyramid, TimeseriesTzSlab, ZarrError, ZarrGeo, ZarrHierarchy,
    ZarrStore, ZarrWindowBlocks, resolve_geo,
};
use serde::{Deserialize, Serialize};

/// Target-agnostic monotonic timestamp (`std::time::Instant` on native, no-op on `wasm32`
/// where `Instant::now()` panics at runtime).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Timestamp {
    #[cfg(not(target_arch = "wasm32"))]
    inner: std::time::Instant,
}

impl Timestamp {
    #[inline]
    pub(crate) fn now() -> Self {
        Self {
            #[cfg(not(target_arch = "wasm32"))]
            inner: std::time::Instant::now(),
        }
    }

    #[inline]
    pub(crate) fn elapsed(&self) -> Duration {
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

pub const MAX_ZARR_REMOTE_CHUNK_CACHE_BYTES: u64 = 128 * 1024 * 1024;
pub const MAX_ZARR_DECODED_CHUNK_CACHE_BYTES: u64 = 128 * 1024 * 1024;
pub const MAX_ZARR_SHARD_INDEX_CACHE_BYTES: u64 = 16 * 1024 * 1024;
pub const MAX_ZARR_GEO_CACHE_ENTRIES: usize = 256;
pub const MAX_ZARR_REF_CACHE_ENTRIES: usize = 1024;
pub const MAX_ZARR_SIZE_CACHE_ENTRIES: usize = 8192;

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

/// Point-in-time snapshot of [`ZarrMetrics`] counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ZarrMetricsSnapshot {
    pub stores_opened: u64,
    pub chunks_fetched: u64,
    pub chunk_holes: u64,
    pub bytes_decoded: u64,
    pub cap_refusals: u64,
    pub geo_cache_hits: u64,
    pub geo_cache_misses: u64,
}

impl ZarrMetrics {
    pub fn snapshot(&self) -> ZarrMetricsSnapshot {
        ZarrMetricsSnapshot {
            stores_opened: self.stores_opened.load(Ordering::Relaxed),
            chunks_fetched: self.chunks_fetched.load(Ordering::Relaxed),
            chunk_holes: self.chunk_holes.load(Ordering::Relaxed),
            bytes_decoded: self.bytes_decoded.load(Ordering::Relaxed),
            cap_refusals: self.cap_refusals.load(Ordering::Relaxed),
            geo_cache_hits: self.geo_cache_hits.load(Ordering::Relaxed),
            geo_cache_misses: self.geo_cache_misses.load(Ordering::Relaxed),
        }
    }
}

/// Point-in-time snapshot of [`ZarrCaches`] telemetry and cache occupancy.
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
    pub decoded_chunk_cache_bytes: u64,
    pub shard_index_cache_bytes: u64,
}

struct ZarrGeoEntry {
    value: Arc<ZarrGeo>,
    last_used: AtomicU64,
}

/// Per-store-validator bounded LRU cache of resolved [`ZarrGeo`] (1D rectilinear lookup tables
/// and 2D curvilinear 16x16-patch BVH spatial indexes, #820) keyed by `(group_path, variable)`.
pub struct ZarrGeoCache {
    map: SyncMap<(String, String), ZarrGeoEntry>,
    inflight: FlightLockRegistry<(String, String)>,
    /// Per-store-validator cache of discovered [`MultiscalePyramid`] keyed by `variable.unwrap_or("")` (#956).
    multiscales: SyncMap<String, Option<Arc<MultiscalePyramid>>>,
    clear_epoch: std::sync::RwLock<u64>,
    budget: ByteBudget,
}

impl Default for ZarrGeoCache {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for ZarrGeoCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZarrGeoCache")
            .field("len", &self.map.len())
            .finish_non_exhaustive()
    }
}

impl ZarrGeoCache {
    pub fn new() -> Self {
        Self::with_capacity(MAX_ZARR_GEO_CACHE_ENTRIES)
    }

    pub(crate) fn with_capacity(max_entries: usize) -> Self {
        Self {
            map: SyncMap::new(),
            inflight: FlightLockRegistry::new(),
            multiscales: SyncMap::new(),
            clear_epoch: std::sync::RwLock::new(0),
            budget: ByteBudget::new(max_entries.max(1) as u64),
        }
    }

    #[cfg(test)]
    pub(crate) fn inflight_len(&self) -> usize {
        self.inflight.len()
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.len() == 0
    }

    pub(crate) fn clear_epoch(&self) -> u64 {
        *self.clear_epoch.read().unwrap_or_else(|e| e.into_inner())
    }

    pub fn clear(&self) {
        let mut epoch = self.clear_epoch.write().unwrap_or_else(|e| e.into_inner());
        *epoch = epoch.wrapping_add(1);
        self.map.clear();
        self.inflight.clear();
        self.multiscales.clear();
    }

    fn enroll_with_epoch(&self, key: (String, String)) -> (u64, FlightLockGuard<'_, (String, String)>) {
        let epoch = self.clear_epoch.read().unwrap_or_else(|e| e.into_inner());
        (*epoch, self.inflight.enroll(key))
    }

    pub(crate) fn get(&self, key: &(String, String)) -> Option<Arc<ZarrGeo>> {
        self.map.with_value(key, |entry| {
            self.budget.touch_hit(&entry.last_used);
            Arc::clone(&entry.value)
        })
    }

    pub(crate) fn insert_if_epoch(&self, expected_epoch: u64, key: (String, String), value: Arc<ZarrGeo>) -> bool {
        {
            let epoch = self.clear_epoch.read().unwrap_or_else(|e| e.into_inner());
            if *epoch != expected_epoch {
                return false;
            }
            let stamp = self.budget.touch();
            self.map.insert(key, ZarrGeoEntry { value, last_used: AtomicU64::new(stamp) });
        }
        if (self.map.len() as u64) > self.budget.max_bytes() {
            let target = StampedMapEvictTarget::count_bounded(&self.map, |e| &e.last_used);
            self.budget.evict_to_budget(&target);
        }
        true
    }

    pub(crate) fn insert_multiscale_if_epoch(&self, expected_epoch: u64, var_key: String, value: Option<Arc<MultiscalePyramid>>) {
        let epoch = self.clear_epoch.read().unwrap_or_else(|e| e.into_inner());
        if *epoch == expected_epoch && self.multiscales.len() < MAX_ZARR_GEO_CACHE_ENTRIES {
            self.multiscales.insert(var_key, value);
        }
    }

    #[cfg(test)]
    pub(crate) fn insert(&self, key: (String, String), value: Arc<ZarrGeo>) {
        self.insert_if_epoch(self.clear_epoch(), key, value);
    }
}

/// Monotonic generation of a mutable Zarr store's chunk/data namespace.
///
/// Advances on cold open and after root-metadata TTL renewal even when root metadata is unchanged.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct DataGeneration(pub u64);

/// Monotonic open identifier for unvalidated remote or in-memory Zarr stores.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct OpenId(pub u64);

/// Root metadata object whose validator was probed for a remote Zarr store.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum RootObject {
    /// Zarr v3 root `zarr.json`.
    ZarrJson,
    /// Zarr v2 consolidated `.zmetadata`.
    ConsolidatedMetadata,
    /// Kerchunk JSON manifest file.
    KerchunkManifest,
}

/// Root-level metadata revision for a Zarr store, independent of mutable data generations.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum ZarrRootRevision {
    /// Remote store with a probed root object validator (ETag / Last-Modified).
    Remote {
        object: RootObject,
        validator: Arc<str>,
    },
    /// Remote store without a root validator; each open gets a distinct [`OpenId`].
    RemoteUnvalidated(OpenId),
    /// Non-remote in-memory store; each open gets a distinct [`OpenId`].
    Memory(OpenId),
    /// Local filesystem store with a computed metadata/file stamp.
    Local { validator: Arc<str> },
}

/// Typed source revision carried from store open through range, shard, decoded, geo, and render
/// caches.
///
/// Separates immutable content-addressed snapshots ([`Self::Icechunk`]) from ordinary mutable Zarr
/// stores ([`Self::Mutable`], where root metadata and data generation advance independently),
/// Parquet reference stores ([`Self::ParquetRefs`]), root-only stores ([`Self::Root`]), and bare
/// virtual stores ([`Self::Virtual`]).
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum ZarrSourceRevision {
    /// Content-addressed Icechunk snapshot with optional `config.yaml` digest.
    Icechunk {
        snapshot_id: Arc<str>,
        config_digest: Option<Arc<str>>,
    },
    /// Mutable store where root metadata and data generation advance independently.
    Mutable {
        root: ZarrRootRevision,
        data_generation: DataGeneration,
    },
    /// Kerchunk Parquet reference store where reference partitions revalidate independently.
    ParquetRefs {
        root: ZarrRootRevision,
        refs_generation: cogzilla_zarr::RefsGeneration,
    },
    /// Store identified solely by its root revision (e.g. local filesystem or Kerchunk JSON).
    Root(ZarrRootRevision),
    /// Bare virtual store without an underlying byte-store root revision.
    Virtual,
}

fn push_len_str(out: &mut String, s: &str) {
    use std::fmt::Write as _;
    let _ = write!(out, "{}:{s};", s.len());
}

fn write_root_revision(out: &mut String, root: &ZarrRootRevision) {
    use std::fmt::Write as _;
    match root {
        ZarrRootRevision::Remote { object, validator } => {
            let tag = match object {
                RootObject::ZarrJson => "rem:zj:",
                RootObject::ConsolidatedMetadata => "rem:zm:",
                RootObject::KerchunkManifest => "rem:kj:",
            };
            out.push_str(tag);
            push_len_str(out, validator);
        }
        ZarrRootRevision::RemoteUnvalidated(OpenId(id)) => {
            let _ = write!(out, "runv:{id};");
        }
        ZarrRootRevision::Memory(OpenId(id)) => {
            let _ = write!(out, "mem:{id};");
        }
        ZarrRootRevision::Local { validator } => {
            out.push_str("loc:");
            push_len_str(out, validator);
        }
    }
}

impl ZarrSourceRevision {
    /// Returns `true` iff this revision proves immutable snapshot / chunk-level freshness
    /// (currently a resolved Icechunk snapshot with a non-empty snapshot ID).
    pub fn is_chunk_immutable(&self) -> bool {
        matches!(self, Self::Icechunk { snapshot_id, .. } if !snapshot_id.is_empty())
    }

    /// Root-level metadata revision, when this store is backed by a byte-store or local root.
    pub fn root(&self) -> Option<&ZarrRootRevision> {
        match self {
            Self::Mutable { root, .. }
            | Self::ParquetRefs { root, .. }
            | Self::Root(root) => Some(root),
            Self::Icechunk { .. } | Self::Virtual => None,
        }
    }

    /// Mutable data generation, when this revision is [`Self::Mutable`].
    pub fn data_generation(&self) -> Option<DataGeneration> {
        match self {
            Self::Mutable {
                data_generation, ..
            } => Some(*data_generation),
            _ => None,
        }
    }

    /// Numeric mutable data generation (`0` for non-expiring / non-mutable revisions).
    pub(crate) fn data_generation_u64(&self) -> u64 {
        self.data_generation().map_or(0, |g| g.0)
    }

    /// Returns `true` iff this revision is backed by a local filesystem root (including local
    /// Parquet or local manifest-backed stores).
    pub fn is_local_mutable(&self) -> bool {
        matches!(self.root(), Some(ZarrRootRevision::Local { .. }))
    }

    /// Deterministic, collision-free cache-scope key encoding the full source revision.
    pub fn cache_scope_key(&self) -> String {
        use std::fmt::Write as _;
        let mut out = String::new();
        match self {
            Self::Icechunk {
                snapshot_id,
                config_digest,
            } => {
                out.push_str("ice:");
                push_len_str(&mut out, snapshot_id);
                match config_digest {
                    Some(d) => {
                        out.push('1');
                        push_len_str(&mut out, d);
                    }
                    None => out.push('0'),
                }
            }
            Self::Mutable {
                root,
                data_generation: DataGeneration(g),
            } => {
                out.push_str("mut:");
                write_root_revision(&mut out, root);
                let _ = write!(out, "g:{g};");
            }
            Self::ParquetRefs {
                root,
                refs_generation: cogzilla_zarr::RefsGeneration(r),
            } => {
                out.push_str("prq:");
                write_root_revision(&mut out, root);
                let _ = write!(out, "r:{r};");
            }
            Self::Root(root) => {
                out.push_str("root:");
                write_root_revision(&mut out, root);
            }
            Self::Virtual => out.push_str("virt:"),
        }
        out
    }

    /// Deterministic cache-scope key that drops only [`Self::Mutable`]'s `data_generation`.
    ///
    /// Preserves all other fields (including Parquet `refs_generation` and Icechunk
    /// `config_digest`).
    pub fn root_scope_key(&self) -> String {
        match self {
            Self::Mutable { root, .. } => {
                let mut out = String::from("mutr:");
                write_root_revision(&mut out, root);
                out
            }
            _ => self.cache_scope_key(),
        }
    }

    /// Stable ETag seed token that stays invariant across mutable data-generation TTL renewals
    /// while remaining sensitive to root metadata, Parquet refs, and Icechunk snapshot/config.
    pub fn stable_etag_token(&self) -> String {
        self.root_scope_key()
    }
}

/// Cached opened Zarr hierarchy + optional layered virtual store + per-revision [`ZarrGeoCache`].
pub(crate) struct CachedZarrStore {
    pub(crate) hierarchy: Arc<ZarrHierarchy>,
    pub(crate) virtual_store: Option<Arc<dyn ZarrStore>>,
    pub(crate) parquet_revalidator:
        Option<Arc<dyn super::kerchunk_parquet::ParquetRefsRevalidator>>,
    pub(crate) revision: ZarrSourceRevision,
    pub(crate) geo_cache: Arc<ZarrGeoCache>,
    pub(crate) fetched_at: Timestamp,
    pub(crate) last_used: AtomicU64,
}

impl std::fmt::Debug for CachedZarrStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CachedZarrStore")
            .field("revision", &self.revision)
            .field("has_virtual_store", &self.virtual_store.is_some())
            .field("geo_cache", &self.geo_cache)
            .finish_non_exhaustive()
    }
}

#[derive(Clone)]
struct CachedZarrRef {
    snapshot_id: String,
    fetched_at: Timestamp,
    immutable: bool,
}

impl std::fmt::Debug for CachedZarrRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CachedZarrRef")
            .field("snapshot_id", &self.snapshot_id)
            .field("immutable", &self.immutable)
            .finish_non_exhaustive()
    }
}

impl CachedZarrRef {
    fn is_fresh(&self, is_remote: bool, ttl: Duration) -> bool {
        self.immutable || (is_remote && ttl > Duration::ZERO && self.fetched_at.elapsed() < ttl)
    }
}

/// Bounded LRU cache of resolved Icechunk snapshot IDs for snapshot refs and TTL-bounded tag and
/// branch refs, deduplicated per ref key via [`SingleflightLruCache`].
pub struct ZarrRefCache {
    inner: SingleflightLruCache<CachedZarrRef>,
}

impl Default for ZarrRefCache {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for ZarrRefCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZarrRefCache")
            .field("len", &self.inner.len())
            .finish_non_exhaustive()
    }
}

impl ZarrRefCache {
    pub fn new() -> Self {
        Self::with_capacity(MAX_ZARR_REF_CACHE_ENTRIES)
    }

    pub(crate) fn with_capacity(max_entries: usize) -> Self {
        Self {
            inner: SingleflightLruCache::new(max_entries.max(1) as u64),
        }
    }

    pub fn len(&self) -> usize {
        self.inner.len()
    }

    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    pub fn get_fresh(&self, key: &str, is_remote: bool, ttl: Duration) -> Option<String> {
        self.inner
            .get(key)
            .filter(|e| e.is_fresh(is_remote, ttl))
            .map(|e| e.snapshot_id)
    }

    pub fn insert(&self, key: String, snapshot_id: String, immutable: bool) {
        self.inner.put(
            Arc::from(key),
            CachedZarrRef {
                snapshot_id,
                fetched_at: Timestamp::now(),
                immutable,
            },
            1,
        );
    }

    pub async fn get_or_try_resolve<E, F, Fut>(
        &self,
        key: &str,
        is_remote: bool,
        ttl: Duration,
        immutable: bool,
        resolve: F,
    ) -> Result<String, E>
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = Result<String, E>>,
    {
        if !immutable && (!is_remote || ttl.is_zero()) {
            return resolve().await;
        }
        match self
            .inner
            .get_or_try_refresh(
                key,
                |_, _| 1,
                |e| e.is_fresh(is_remote, ttl),
                |_| async move {
                    Ok(Some(CachedZarrRef {
                        snapshot_id: resolve().await?,
                        fetched_at: Timestamp::now(),
                        immutable,
                    }))
                },
            )
            .await?
        {
            Some(entry) => Ok(entry.snapshot_id),
            None => unreachable!("get_or_try_refresh always wraps resolved ref in Some"),
        }
    }

    pub fn clear(&self) {
        self.inner.clear();
    }
}

pub(crate) struct HierarchyFlightGuard<'a> {
    epoch: u64,
    _guard: FlightLockGuard<'a, String>,
}

impl HierarchyFlightGuard<'_> {
    #[inline(always)]
    pub(crate) fn epoch(&self) -> u64 {
        self.epoch
    }
}

/// `ByteBudget`/`EvictTarget`-bounded + singleflight-deduplicated Zarr hierarchy cache.
pub struct ZarrHierarchyCache {
    map: SyncMap<String, CachedZarrStore>,
    inflight: FlightLockRegistry<String>,
    clear_epoch: AtomicU64,
    /// Serializes miss-path epoch-checked publication (read lock) against `clear()` (write lock)
    /// without touching the warm hit path (#1663).
    publish_lock: std::sync::RwLock<()>,
    budget: ByteBudget,
}

impl std::fmt::Debug for ZarrHierarchyCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZarrHierarchyCache")
            .field("len", &self.map.len())
            .finish_non_exhaustive()
    }
}

impl Default for ZarrHierarchyCache {
    fn default() -> Self {
        Self::new()
    }
}

impl ZarrHierarchyCache {
    pub fn new() -> Self {
        Self {
            map: SyncMap::new(),
            inflight: FlightLockRegistry::new(),
            clear_epoch: AtomicU64::new(0),
            publish_lock: std::sync::RwLock::new(()),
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
    pub fn inflight_len(&self) -> usize {
        self.inflight.len()
    }

    #[inline(always)]
    pub(crate) fn clear_epoch(&self) -> u64 {
        self.clear_epoch.load(Ordering::Acquire)
    }

    pub fn clear(&self) {
        let _guard = self.publish_lock.write().unwrap_or_else(|e| e.into_inner());
        self.clear_epoch.fetch_add(1, Ordering::AcqRel);
        self.map.clear();
        self.inflight.clear();
    }

    /// Remove a single cached hierarchy entry by store URL without flushing unrelated stores (#1686).
    #[inline]
    pub fn remove(&self, url: &str) {
        self.map.remove(url);
    }

    /// Return whether a cached hierarchy entry exists for `url`.
    #[inline]
    pub fn contains(&self, url: &str) -> bool {
        self.map.with_value(url, |_| ()).is_some()
    }

    pub(crate) fn insert_if_epoch(
        &self,
        expected_epoch: u64,
        key: String,
        entry: CachedZarrStore,
        max_entries: usize,
    ) -> bool {
        let _guard = self.publish_lock.read().unwrap_or_else(|e| e.into_inner());
        if self.clear_epoch.load(Ordering::Acquire) != expected_epoch {
            return false;
        }
        self.insert_and_evict(key, entry, max_entries);
        true
    }

    fn enroll_with_epoch(&self, key: String) -> (u64, FlightLockGuard<'_, String>) {
        let _guard = self.publish_lock.read().unwrap_or_else(|e| e.into_inner());
        let epoch = self.clear_epoch.load(Ordering::Acquire);
        let guard = self.inflight.enroll(key);
        (epoch, guard)
    }

    pub(crate) async fn lock_inflight(&self, url: &str) -> HierarchyFlightGuard<'_> {
        loop {
            let (epoch, mut guard) = self.enroll_with_epoch(url.to_string());
            guard.acquire().await;
            if self.clear_epoch() == epoch {
                return HierarchyFlightGuard {
                    epoch,
                    _guard: guard,
                };
            }
        }
    }

    pub(crate) fn commit_revalidated_refs<R>(
        &self,
        url: &str,
        expected_root: &ZarrRootRevision,
        reval: &Arc<dyn super::kerchunk_parquet::ParquetRefsRevalidator>,
        on_commit: impl FnOnce(&mut CachedZarrStore) -> R,
    ) -> Option<R> {
        self.get_mut_if(url, |entry| {
            if entry.revision.root() != Some(expected_root)
                || !entry
                    .parquet_revalidator
                    .as_ref()
                    .is_some_and(|cur| Arc::ptr_eq(cur, reval))
            {
                return None;
            }
            let revision = ZarrSourceRevision::ParquetRefs {
                root: expected_root.clone(),
                refs_generation: cogzilla_zarr::RefsGeneration(reval.refs_generation()),
            };
            if entry.revision != revision {
                entry.revision = revision;
                #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
                {
                    entry.geo_cache = Arc::new(ZarrGeoCache::default());
                }
            }
            self.touch(entry);
            Some(on_commit(entry))
        })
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
            let target = StampedMapEvictTarget::count_bounded(&self.map, |e| &e.last_used);
            self.budget.evict_to_limit(&target, limit);
        }
    }

    pub fn geo_cache_for(
        &self,
        url: &str,
        revision: &ZarrSourceRevision,
    ) -> Option<Arc<ZarrGeoCache>> {
        if let ZarrSourceRevision::Icechunk { snapshot_id, .. } = revision {
            let hkey = format!("{url}#snap:{snapshot_id}");
            return self
                .map
                .with_value(&hkey, |entry| {
                    (entry.revision == *revision).then(|| Arc::clone(&entry.geo_cache))
                })
                .flatten();
        }
        self.map
            .with_value(url, |entry| {
                (entry.revision == *revision).then(|| Arc::clone(&entry.geo_cache))
            })
            .flatten()
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(crate) type RangeFlightOutcome = Result<Option<Bytes>, Arc<cogzilla_io::IoError>>;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(crate) struct OwnedRangeFlight<'a> {
    owner: StripedFlightOwner<'a, RangeFlightOutcome>,
    cache: &'a ZarrRemoteChunkCache,
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl OwnedRangeFlight<'_> {
    pub(crate) fn finish_ok(self, compact: Bytes) {
        // Guard ready-cache publication with `inner`'s `publish_lock.read()` + BOTH generation
        // AND active flight identity in the stripe (matching `clear()`'s `publish_lock.write()` ->
        // stripe lock order), so a leader detached by a concurrent `clear()` sweep can never
        // overwrite a replacement flight's cached value (#1703, #1842).
        let len = compact.len() as u64;
        self.owner.put_if_current(
            &self.cache.inner,
            Arc::clone(self.owner.key()),
            compact.clone().into(),
            len,
        );
        self.owner.finish(Ok(Some(compact)));
    }

    pub(crate) fn finish_missing(self) {
        self.owner.finish(Ok(None));
    }

    pub(crate) fn finish_err(self, err: Arc<cogzilla_io::IoError>) {
        self.owner.finish(Err(err));
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(crate) enum RangeClaim<'a> {
    Hit(Bytes),
    Owner(OwnedRangeFlight<'a>),
    Follower(tokio::sync::watch::Receiver<Option<RangeFlightOutcome>>),
}

/// Bytes cached from a remote store, with what it takes to keep using them after the TTL.
#[derive(Clone)]
struct CachedChunk {
    bytes: Bytes,
    /// Strong `ETag` the bytes were served with.
    validator: Option<RemoteValidator>,
    /// Data generation that last confirmed the bytes against the origin.
    generation: u64,
}

impl From<Bytes> for CachedChunk {
    fn from(bytes: Bytes) -> Self {
        Self {
            bytes,
            validator: None,
            generation: 0,
        }
    }
}

/// Bounded LRU remote Zarr chunk & shard-range cache backed by [`SingleflightLruCache`] with
/// per-key singleflight deduplication, per-object striped batch singleflight (`claim_many`),
/// and a bounded LRU `size_cache` (up to 8,192 entries).
pub struct ZarrRemoteChunkCache {
    inner: SingleflightLruCache<CachedChunk>,
    size_cache: SingleflightLruCache<Option<u64>>,
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    range_flights: StripedFlights<RangeFlightOutcome>,
}

impl std::fmt::Debug for ZarrRemoteChunkCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZarrRemoteChunkCache")
            .field("len", &self.inner.len())
            .field("current_bytes", &self.inner.current_bytes())
            .field("size_cache_len", &self.size_cache.len())
            .finish_non_exhaustive()
    }
}

impl ZarrRemoteChunkCache {
    pub fn new(max_bytes: u64) -> Self {
        Self::with_size_cache_capacity(max_bytes, MAX_ZARR_SIZE_CACHE_ENTRIES as u64)
    }

    pub(crate) fn with_size_cache_capacity(max_bytes: u64, max_size_entries: u64) -> Self {
        Self {
            inner: SingleflightLruCache::with_max_entry_bytes(max_bytes, 16 * 1024 * 1024),
            size_cache: SingleflightLruCache::new(max_size_entries.max(1)),
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            range_flights: StripedFlights::new(),
        }
    }

    /// Atomically classify a batch of byte-range cache keys belonging to `uri` as cache hits,
    /// followers of an in-flight batch, or newly owned misses under a single short per-object
    /// striped lock. This preserves batch coalescing across concurrent overlapping viewports
    /// without fragmenting identical multi-range misses across leaders.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub(crate) fn claim_many(&self, uri: &str, keys: &[Arc<str>]) -> Vec<RangeClaim<'_>> {
        self.range_flights.claim_many(
            uri,
            keys,
            || self.inner.clear_epoch(),
            |k| self.get(k),
            |claim| match claim {
                FlightClaim::Hit(hit) => RangeClaim::Hit(hit),
                FlightClaim::Follower(rx) => RangeClaim::Follower(rx),
                FlightClaim::Owner(owner) => RangeClaim::Owner(OwnedRangeFlight {
                    owner,
                    cache: self,
                }),
            },
        )
    }

    pub fn get(&self, uri: &str) -> Option<Bytes> {
        self.inner.get(uri).map(|c| c.bytes)
    }

    pub async fn get_or_fetch<F, Fut>(&self, key: &str, fetch: F) -> Result<Option<Vec<u8>>, ZarrError>
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = Result<Option<Bytes>, ZarrError>>,
    {
        self.inner
            .get_or_try_fetch_opt(
                key,
                |_, c| c.bytes.len() as u64,
                || async move { Ok(fetch().await?.map(CachedChunk::from)) },
            )
            .await
            .map(|o| o.map(|c| c.bytes.to_vec()))
    }

    /// Like [`Self::get_or_fetch`], for an object that may be overwritten in place. Bytes last
    /// confirmed before `generation` are only used again if `read`, given their `ETag`, reports
    /// [`ConditionalBytes::NotModified`].
    pub(crate) async fn get_or_revalidate<F, Fut>(
        &self,
        key: &str,
        generation: u64,
        read: F,
    ) -> Result<Option<Vec<u8>>, ZarrError>
    where
        F: FnOnce(Option<RemoteValidator>) -> Fut,
        Fut: std::future::Future<Output = Result<Option<ConditionalBytes>, ZarrError>>,
    {
        let refresh = |stale: Option<CachedChunk>| async move {
            let known = stale.as_ref().and_then(|c| c.validator.clone());
            match (read(known).await?, stale) {
                (None, _) => Ok(None),
                (Some(ConditionalBytes::Modified { bytes, validator }), _) => {
                    Ok(Some(CachedChunk {
                        bytes,
                        validator: validator.filter(|v| v.strong_etag().is_some()),
                        generation,
                    }))
                }
                (Some(ConditionalBytes::NotModified), Some(c)) => {
                    Ok(Some(CachedChunk { generation, ..c }))
                }
                (Some(ConditionalBytes::NotModified), None) => Err(ZarrError::UpstreamError {
                    key: cogzilla_io::redact_http_url(key),
                    detail: "304 Not Modified for an unconditional read".into(),
                }),
            }
        };
        self.inner
            .get_or_try_refresh(
                key,
                |_, c| c.bytes.len() as u64,
                |c| c.generation >= generation,
                refresh,
            )
            .await
            .map(|o| o.map(|c| c.bytes.to_vec()))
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
        self.size_cache.get_or_try_fetch(uri, |_, _| 1, fetch).await
    }

    pub fn record_size(&self, uri: &str, sz: Option<u64>) {
        self.size_cache.put(Arc::from(uri), sz, 1);
    }

    pub(crate) fn record_size_if_epoch(&self, uri: &str, sz: Option<u64>, expected_epoch: u64) {
        self.size_cache
            .put_if_epoch(Arc::from(uri), sz, 1, expected_epoch);
    }

    pub fn clear_epoch(&self) -> u64 {
        self.inner.clear_epoch()
    }

    pub fn size_clear_epoch(&self) -> u64 {
        self.size_cache.clear_epoch()
    }

    pub fn put_if_epoch(&self, uri: Arc<str>, bytes: Bytes, expected_epoch: u64) {
        let len = bytes.len() as u64;
        self.inner
            .put_if_epoch(uri, bytes.into(), len, expected_epoch);
    }

    pub fn cached_size(&self, uri: &str) -> Option<u64> {
        self.size_cache.get(uri).flatten()
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub(crate) fn remove(&self, key: &str) {
        self.inner.remove(key);
    }

    pub(crate) fn remove_size(&self, uri: &str) {
        self.size_cache.remove(uri);
    }

    pub fn put(&self, uri: Arc<str>, bytes: Bytes) {
        let len = bytes.len() as u64;
        self.inner.put(uri, bytes.into(), len);
    }

    pub fn clear(&self) {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        self.inner.clear_with(|| self.range_flights.clear_all());
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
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
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        let striped = self.range_flights.inflight_len();
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        let striped = 0;
        self.inner.inflight_len() + self.size_cache.inflight_len() + striped
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(crate) type TailFlightOutcome =
    Result<Option<(Bytes, u64, u64, Option<String>)>, Arc<cogzilla_io::IoError>>;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(crate) struct OwnedTailFlight<'a> {
    owner: StripedFlightOwner<'a, TailFlightOutcome>,
    cache: &'a ZarrShardIndexCache,
    generation: u64,
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl OwnedTailFlight<'_> {
    /// Record what this flight publishes as confirmed by data generation `generation`.
    pub(crate) fn confirming(mut self, generation: u64) -> Self {
        self.generation = generation;
        self
    }

    pub(crate) fn is_fresh(&self) -> bool {
        self.cache.inner.clear_epoch() == self.owner.start_epoch()
    }

    pub(crate) fn put_index_if_fresh(
        &self,
        key: Arc<str>,
        bytes: Bytes,
        total_size: u64,
        validator: Option<String>,
    ) {
        // Guard ready-cache publication with `inner`'s `publish_lock.read()` + BOTH active flight
        // identity in the stripe AND generation (matching `clear()`'s `publish_lock.write()` ->
        // stripe lock order), so a detached leader can never overwrite a replacement flight's
        // cached shard index.
        let len = bytes.len() as u64;
        let index = CachedShardIndex {
            bytes,
            total_size,
            validator,
            generation: self.generation,
        };
        self.owner
            .put_if_current(&self.cache.inner, key, index, len);
    }

    pub(crate) fn finish(self, outcome: TailFlightOutcome) {
        self.owner.finish(outcome);
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(crate) enum TailClaim<'a> {
    Owner(OwnedTailFlight<'a>),
    Follower(tokio::sync::watch::Receiver<Option<TailFlightOutcome>>),
}

/// Nonblocking reservation against the process/context-wide speculative suffix byte budget.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(crate) struct SpeculativeCreditGuard<'a> {
    counter: &'a AtomicU64,
    bytes: u64,
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl Drop for SpeculativeCreditGuard<'_> {
    fn drop(&mut self) {
        if self.bytes > 0 {
            self.counter.fetch_sub(self.bytes, Ordering::Relaxed);
        }
    }
}

#[derive(Clone)]
struct CachedShardIndex {
    bytes: Bytes,
    total_size: u64,
    validator: Option<String>,
    /// Data generation that last confirmed the index against the origin.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    generation: u64,
}

impl CachedShardIndex {
    fn new(bytes: Bytes, total_size: u64, validator: Option<String>) -> Self {
        Self {
            bytes,
            total_size,
            validator,
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            generation: 0,
        }
    }
}

/// Dedicated bounded LRU cache for Zarr v3 `sharding_indexed` footer bytes + shard sizes,
/// separated from [`ZarrRemoteChunkCache`] so large inner-chunk reads can never evict tiny
/// shard indexes.
pub struct ZarrShardIndexCache {
    inner: SingleflightLruCache<CachedShardIndex>,
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    tail_flights: StripedFlights<TailFlightOutcome>,
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    speculative_inflight_bytes: AtomicU64,
}

impl std::fmt::Debug for ZarrShardIndexCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZarrShardIndexCache")
            .field("len", &self.inner.len())
            .field("current_bytes", &self.inner.current_bytes())
            .finish_non_exhaustive()
    }
}

impl ZarrShardIndexCache {
    pub fn new(max_bytes: u64) -> Self {
        Self {
            inner: SingleflightLruCache::new(max_bytes),
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            tail_flights: StripedFlights::new(),
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            speculative_inflight_bytes: AtomicU64::new(0),
        }
    }

    /// Effective byte budget of the shard-index cache.
    pub fn max_bytes(&self) -> u64 {
        self.inner.max_bytes()
    }

    /// Canonical singleflight claim per shard URI (independent of speculative probe width), so
    /// concurrent tiles requesting the same cold shard share one suffix GET and its transient
    /// tail buffer before waking.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub(crate) fn claim_tail_flight(&self, canonical_key: &Arc<str>) -> TailClaim<'_> {
        match self
            .tail_flights
            .claim_one_unprobed(canonical_key, || self.inner.clear_epoch())
        {
            UnprobedFlightClaim::Follower(rx) => TailClaim::Follower(rx),
            UnprobedFlightClaim::Owner(owner) => TailClaim::Owner(OwnedTailFlight {
                owner,
                cache: self,
                generation: 0,
            }),
        }
    }

    /// Nonblocking speculative-byte credit reservation (returns `None` when `budget` is full).
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub(crate) fn try_reserve_speculative(
        &self,
        extra_bytes: u64,
        budget: u64,
    ) -> Option<SpeculativeCreditGuard<'_>> {
        if extra_bytes == 0 {
            return Some(SpeculativeCreditGuard {
                counter: &self.speculative_inflight_bytes,
                bytes: 0,
            });
        }
        let mut cur = self.speculative_inflight_bytes.load(Ordering::Relaxed);
        loop {
            let next = cur.checked_add(extra_bytes)?;
            if next > budget {
                return None;
            }
            match self.speculative_inflight_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    return Some(SpeculativeCreditGuard {
                        counter: &self.speculative_inflight_bytes,
                        bytes: extra_bytes,
                    });
                }
                Err(actual) => cur = actual,
            }
        }
    }

    pub fn get(&self, key: &str) -> Option<(Bytes, u64)> {
        self.inner.get(key).map(|i| (i.bytes, i.total_size))
    }

    /// The cached index, whether or not it was confirmed since the last TTL expiry.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub(crate) fn get_with_validator(&self, key: &str) -> Option<(Bytes, u64, Option<String>)> {
        self.get_confirmed(key, 0)
    }

    /// The cached index, if data generation `generation` or a later one confirmed it.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub(crate) fn get_confirmed(
        &self,
        key: &str,
        generation: u64,
    ) -> Option<(Bytes, u64, Option<String>)> {
        self.inner
            .get(key)
            .filter(|i| i.generation >= generation)
            .map(|i| (i.bytes, i.total_size, i.validator))
    }

    pub fn put(&self, key: Arc<str>, bytes: Bytes, total_size: u64) {
        self.put_with_validator(key, bytes, total_size, None);
    }

    pub(crate) fn put_with_validator(
        &self,
        key: Arc<str>,
        bytes: Bytes,
        total_size: u64,
        validator: Option<String>,
    ) {
        let len = bytes.len() as u64;
        self.inner
            .put(key, CachedShardIndex::new(bytes, total_size, validator), len);
    }

    pub(crate) fn remove_uri(&self, uri: &str) {
        let with_gen = format!("{uri}\0");
        let with_suffix = format!("{uri}#");
        self.inner.retain_keys(|k| {
            k != uri && !k.starts_with(&with_gen) && !k.starts_with(&with_suffix)
        });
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
        self.inner
            .get_or_try_fetch_opt(
                key,
                |_, i| i.bytes.len() as u64,
                || async move {
                    Ok(fetch()
                        .await?
                        .map(|(b, sz)| CachedShardIndex::new(b, sz, None)))
                },
            )
            .await
            .map(|o| o.map(|i| (i.bytes.to_vec(), i.total_size)))
    }

    #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
    pub(crate) async fn get_or_fetch_with_validator<F, Fut>(
        &self,
        key: &str,
        fetch: F,
    ) -> Result<Option<(Vec<u8>, u64, Option<String>)>, ZarrError>
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = Result<Option<(Bytes, u64, Option<String>)>, ZarrError>>,
    {
        self.inner
            .get_or_try_fetch_opt(
                key,
                |_, i| i.bytes.len() as u64,
                || async move {
                    Ok(fetch()
                        .await?
                        .map(|(b, sz, v)| CachedShardIndex::new(b, sz, v)))
                },
            )
            .await
            .map(|o| o.map(|i| (i.bytes.to_vec(), i.total_size, i.validator)))
    }

    pub fn clear(&self) {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        self.inner.clear_with(|| self.tail_flights.clear_all());
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        self.inner.clear();
    }

    /// Resize the shard-index cache budget in place, evicting excess `Ready` entries while
    /// preserving in-flight singleflight locks (or clearing entries and detaching tail flights
    /// when `max_bytes == 0`).
    pub fn set_max_bytes(&self, max_bytes: u64) {
        self.inner.set_max_bytes(max_bytes);
        if max_bytes == 0 {
            self.clear();
        }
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
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        let striped = self.tail_flights.inflight_len();
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        let striped = 0;
        self.inner.inflight_len() + striped
    }
}

/// Dedicated bounded LRU cache for already-decoded native-endian N-D Zarr chunks (2D/3D/4D/5D/N-D,
/// both sharded inner chunks and unsharded chunks). Prevents repeated gzip/zstd/blosc
/// decompression when distinct `?sel=` slices or overlapping tiles read from the same N-D chunk.
pub struct ZarrDecodedChunkCache {
    inner: SingleflightLruCache<Arc<cogzilla_zarr::ValidatedChunkEntry>>,
}

impl std::fmt::Debug for ZarrDecodedChunkCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZarrDecodedChunkCache")
            .field("len", &self.inner.len())
            .field("current_bytes", &self.inner.current_bytes())
            .finish_non_exhaustive()
    }
}

impl ZarrDecodedChunkCache {
    pub fn new(max_bytes: u64) -> Self {
        Self {
            inner: SingleflightLruCache::with_max_entry_bytes(max_bytes, 16 * 1024 * 1024),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.inner.max_bytes() > 0
    }

    /// Effective byte budget of the decoded-chunk cache.
    pub fn max_bytes(&self) -> u64 {
        self.inner.max_bytes()
    }

    /// Resize the decoded-chunk cache budget in place, evicting excess `Ready` entries while
    /// preserving in-flight singleflight locks.
    pub fn set_max_bytes(&self, max_bytes: u64) {
        self.inner.set_max_bytes(max_bytes);
    }

    pub fn get(&self, key: &str) -> Option<Arc<cogzilla_zarr::ValidatedChunkEntry>> {
        self.inner.get(key)
    }

    pub fn put(&self, key: Arc<str>, entry: Arc<cogzilla_zarr::ValidatedChunkEntry>) {
        let len = entry.byte_len();
        self.inner.put(key, entry, len);
    }

    pub fn clear_epoch(&self) -> u64 {
        self.inner.clear_epoch()
    }

    pub fn put_if_epoch(
        &self,
        key: Arc<str>,
        entry: Arc<cogzilla_zarr::ValidatedChunkEntry>,
        expected_epoch: u64,
    ) {
        let len = entry.byte_len();
        self.inner.put_if_epoch(key, entry, len, expected_epoch);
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
}

/// All Zarr caches + observability metrics scoped to a single [`crate::TilerContext`].
#[derive(Debug)]
pub struct ZarrCaches {
    pub refs: ZarrRefCache,
    pub hierarchies: ZarrHierarchyCache,
    pub remote_chunks: ZarrRemoteChunkCache,
    pub decoded_chunks: ZarrDecodedChunkCache,
    pub shard_indexes: ZarrShardIndexCache,
    pub metrics: ZarrMetrics,
    /// Shared transient working-memory budget for Zarr zonal & raster operations.
    pub working_mem: Arc<cogzilla_raster::WorkingMemoryBudget>,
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
        // Carve the decoded-chunk budget out of `remote_chunk_bytes` so total default Zarr chunk
        // cache memory remains bounded by `remote_chunk_bytes` instead of doubling.
        let decoded_chunk_bytes = (remote_chunk_bytes / 2).min(MAX_ZARR_DECODED_CHUNK_CACHE_BYTES);
        let raw_chunk_bytes = remote_chunk_bytes.saturating_sub(decoded_chunk_bytes);
        Self::with_split_budgets(raw_chunk_bytes, decoded_chunk_bytes, shard_index_bytes)
    }

    /// Construct `ZarrCaches` with explicit independent budgets for raw compressed chunks,
    /// decoded chunks, and sharding index footers. Passing `0` for `raw_chunk_bytes` disables
    /// raw compressed chunk retention (useful on WASM32 where compressed HTTP ranges are
    /// already cached once in JS `SharedFetchPool`).
    pub fn with_split_budgets(
        raw_chunk_bytes: u64,
        decoded_chunk_bytes: u64,
        shard_index_bytes: u64,
    ) -> Self {
        Self {
            refs: ZarrRefCache::new(),
            hierarchies: ZarrHierarchyCache::new(),
            remote_chunks: ZarrRemoteChunkCache::new(raw_chunk_bytes),
            decoded_chunks: ZarrDecodedChunkCache::new(decoded_chunk_bytes),
            shard_indexes: ZarrShardIndexCache::new(shard_index_bytes),
            metrics: ZarrMetrics::default(),
            working_mem: Arc::new(cogzilla_raster::WorkingMemoryBudget::unlimited()),
        }
    }

    /// Attach a shared transient [`cogzilla_raster::WorkingMemoryBudget`] to this cache bundle.
    pub fn with_working_mem(
        mut self,
        budget: Arc<cogzilla_raster::WorkingMemoryBudget>,
    ) -> Self {
        self.working_mem = budget;
        self
    }

    /// Flush all cached Zarr refs, hierarchies (and their per-store `ZarrGeoCache`s),
    /// remote chunks, decoded chunks, and shard indexes.
    pub fn clear(&self) {
        self.refs.clear();
        self.hierarchies.clear();
        self.remote_chunks.clear();
        self.decoded_chunks.clear();
        self.shard_indexes.clear();
    }

    /// Snapshot current Zarr metrics and cache occupancy.
    pub fn stats(&self) -> ZarrCacheStats {
        let m = self.metrics.snapshot();
        ZarrCacheStats {
            stores_opened: m.stores_opened,
            chunks_fetched: m.chunks_fetched,
            chunk_holes: m.chunk_holes,
            bytes_decoded: m.bytes_decoded,
            cap_refusals: m.cap_refusals,
            geo_cache_hits: m.geo_cache_hits,
            geo_cache_misses: m.geo_cache_misses,
            hierarchy_cache_entries: self.hierarchies.len(),
            remote_chunk_cache_bytes: self.remote_chunks.current_bytes(),
            decoded_chunk_cache_bytes: self.decoded_chunks.current_bytes(),
            shard_index_cache_bytes: self.shard_indexes.current_bytes(),
        }
    }

    /// Record chunk/hole/decoded-byte metrics for a completed Zarr window read.
    pub(crate) fn record_window_metrics(&self, wb: &ZarrWindowBlocks) {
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

    /// Record chunk/hole/decoded-byte metrics for an exact 64-bit integer Zarr window read.
    pub(crate) fn record_exact_int64_window_metrics(&self, wb: &cogzilla_zarr::ZarrExactInt64Window) {
        let mut present = 0u64;
        let mut holes = 0u64;
        let mut decoded_bytes = 0u64;
        for blk in &wb.blocks {
            match blk {
                Some(b) => {
                    present += 1;
                    decoded_bytes =
                        decoded_bytes.saturating_add((b.data.len() as u64).saturating_mul(8));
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
    pub(crate) fn record_timeseries_slab_metrics(&self, slab: &TimeseriesTzSlab) {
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

    /// Discover and cache the root [`MultiscalePyramid`] for `(url, revision, variable)`.
    /// Caches negative (`None`) results too so non-multiscale stores skip re-walking root attrs.
    pub(crate) fn discover_multiscale_cached(
        &self,
        url: Option<&str>,
        revision: &ZarrSourceRevision,
        hierarchy: &ZarrHierarchy,
        variable: Option<&str>,
    ) -> Option<Arc<MultiscalePyramid>> {
        let var_key = variable.unwrap_or("");
        if let Some(gc) = url.and_then(|u| self.hierarchies.geo_cache_for(u, revision)) {
            if let Some(hit) = gc.multiscales.with_value(var_key, Clone::clone) {
                return hit;
            }
            let start_epoch = gc.clear_epoch();
            let discovered = hierarchy
                .group(None)
                .ok()
                .and_then(|root_g| MultiscalePyramid::discover(hierarchy, &root_g, variable).ok().flatten())
                .map(Arc::new);
            gc.insert_multiscale_if_epoch(start_epoch, var_key.to_string(), discovered.clone());
            return discovered;
        }
        hierarchy
            .group(None)
            .ok()
            .and_then(|root_g| MultiscalePyramid::discover(hierarchy, &root_g, variable).ok().flatten())
            .map(Arc::new)
    }

    /// Resolve [`ZarrGeo`] for `(group_path, variable)` using the per-store `ZarrGeoCache`
    /// inside `ZarrHierarchyCache` so 1D rectilinear tables and 2D curvilinear 16x16-patch
    /// BVHs are built once per store validator.
    pub(crate) async fn resolve_geo_cached<Z: ZarrStore>(
        &self,
        params: &ZarrGeoResolveParams<'_, Z>,
    ) -> Result<Arc<ZarrGeo>, ZarrError> {
        let ZarrGeoResolveParams {
            url,
            revision,
            store,
            group,
            group_path,
            variable,
            meta,
        } = *params;
        let Some(gc) = url.and_then(|u| self.hierarchies.geo_cache_for(u, revision)) else {
            self.metrics
                .geo_cache_misses
                .fetch_add(1, Ordering::Relaxed);
            return Ok(Arc::new(resolve_geo(store, group, meta).await?));
        };
        let key = (
            group_path.unwrap_or("").trim_matches('/').to_string(),
            variable.to_string(),
        );
        if let Some(hit) = gc.get(&key) {
            self.metrics.geo_cache_hits.fetch_add(1, Ordering::Relaxed);
            return Ok(hit);
        }
        let (start_epoch, _guard) = loop {
            let (epoch, mut guard) = gc.enroll_with_epoch(key.clone());
            guard.acquire().await;
            if let Some(hit) = gc.get(&key) {
                self.metrics.geo_cache_hits.fetch_add(1, Ordering::Relaxed);
                return Ok(hit);
            }
            if gc.clear_epoch() == epoch {
                break (epoch, guard);
            }
        };
        self.metrics
            .geo_cache_misses
            .fetch_add(1, Ordering::Relaxed);
        let resolved = resolve_geo(store, group, meta).await;
        match resolved {
            Ok(geo) => {
                let arc = Arc::new(geo);
                gc.insert_if_epoch(start_epoch, key, Arc::clone(&arc));
                Ok(arc)
            }
            Err(e) => Err(e),
        }
    }
}

/// Parameters for [`ZarrCaches::resolve_geo_cached`].
pub(crate) struct ZarrGeoResolveParams<'a, Z: ZarrStore> {
    pub(crate) url: Option<&'a str>,
    pub(crate) revision: &'a ZarrSourceRevision,
    pub(crate) store: &'a Z,
    pub(crate) group: &'a GroupView<'a>,
    pub(crate) group_path: Option<&'a str>,
    pub(crate) variable: &'a str,
    pub(crate) meta: &'a ArrayMeta,
}

impl<Z: ZarrStore> std::fmt::Debug for ZarrGeoResolveParams<'_, Z> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZarrGeoResolveParams")
            .field("url", &self.url)
            .field("group_path", &self.group_path)
            .field("variable", &self.variable)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_v3_hierarchy() -> Arc<ZarrHierarchy> {
        Arc::new(ZarrHierarchy {
            version: cogzilla_zarr::ZarrVersion::V3,
            open_mode: cogzilla_zarr::OpenMode::V3Consolidated,
            nodes: std::collections::BTreeMap::new(),
            unlistable_groups: std::collections::BTreeSet::new(),
        })
    }

    fn test_cached_store(
        hierarchy: Arc<ZarrHierarchy>,
        revision: ZarrSourceRevision,
        stamp: u64,
    ) -> CachedZarrStore {
        CachedZarrStore {
            hierarchy,
            virtual_store: None,
            parquet_revalidator: None,
            revision,
            geo_cache: Arc::new(ZarrGeoCache::default()),
            fetched_at: Timestamp::now(),
            last_used: AtomicU64::new(stamp),
        }
    }

    #[test]
    fn hierarchy_cache_evicts_coldest_entry_instead_of_clearing_all() {
        let cache = ZarrHierarchyCache::new();
        let max_open = 3usize;
        let dummy = empty_v3_hierarchy();
        let mk = |stamp: u64| {
            test_cached_store(
                Arc::clone(&dummy),
                ZarrSourceRevision::Mutable {
                    root: ZarrRootRevision::Remote {
                        object: RootObject::ZarrJson,
                        validator: Arc::from("v1"),
                    },
                    data_generation: DataGeneration(1),
                },
                stamp,
            )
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

        cache.clear();
        assert_eq!(cache.len(), 0);
        assert!(cache.is_empty());
    }

    #[test]
    fn ref_cache_evicts_cold_entries_and_preserves_hot_entries() {
        let cache = ZarrRefCache::with_capacity(4);
        let ttl = Duration::from_secs(60);

        for name in ["ref_a", "ref_b", "ref_c", "ref_d"] {
            cache.insert(name.into(), format!("snap_{name}"), true);
        }
        assert_eq!(cache.len(), 4);

        // Touch ref_a so ref_b becomes the coldest entry.
        assert_eq!(
            cache.get_fresh("ref_a", false, ttl).as_deref(),
            Some("snap_ref_a")
        );

        // Inserting past capacity evicts ref_b without wiping the cache.
        cache.insert("ref_e".into(), "snap_ref_e".into(), true);
        assert!(cache.len() <= 4);
        assert!(cache.get_fresh("ref_b", false, ttl).is_none());
        assert_eq!(
            cache.get_fresh("ref_a", false, ttl).as_deref(),
            Some("snap_ref_a")
        );
        assert_eq!(
            cache.get_fresh("ref_e", false, ttl).as_deref(),
            Some("snap_ref_e")
        );

        cache.clear();
        assert_eq!(cache.len(), 0);
        assert!(cache.is_empty());
    }

    #[test]
    fn geo_cache_evicts_cold_entries_and_preserves_hot_entries() {
        let cache = ZarrGeoCache::with_capacity(4);
        let mk_geo = || {
            Arc::new(ZarrGeo {
                crs: cogzilla_zarr::ZarrCrs {
                    model: cogzilla_proj::CrsModel::Geographic,
                    epsg: Some(4326),
                    description: "EPSG:4326".into(),
                },
                grid: cogzilla_zarr::ZarrGrid::Regular(cogzilla_raster::Affine2D::from_gdal([
                    0.0, 1.0, 0.0, 0.0, 0.0, -1.0,
                ])),
                width: 16,
                height: 16,
                bounds: [0.0, -16.0, 16.0, 0.0],
                x_dim: "x".into(),
                y_dim: "y".into(),
                lon_0_360: false,
                lon_wrap_shift: 0,
            })
        };

        for var in ["var_a", "var_b", "var_c", "var_d"] {
            cache.insert(("".into(), var.into()), mk_geo());
        }
        assert_eq!(cache.len(), 4);

        // Touch var_a so var_b becomes the coldest entry.
        let key_a = ("".to_string(), "var_a".to_string());
        let key_b = ("".to_string(), "var_b".to_string());
        let key_e = ("".to_string(), "var_e".to_string());
        assert!(cache.get(&key_a).is_some());

        // Inserting past capacity evicts var_b while preserving hot var_a and new var_e.
        cache.insert(key_e.clone(), mk_geo());
        assert!(cache.len() <= 4);
        assert!(cache.get(&key_b).is_none());
        assert!(cache.get(&key_a).is_some());
        assert!(cache.get(&key_e).is_some());

        cache.clear();
        assert_eq!(cache.len(), 0);
        assert!(cache.is_empty());
    }

    #[test]
    fn remote_chunk_and_size_caches_evict_cold_entries_and_clear_resets_accounting() {
        let cache = ZarrRemoteChunkCache::with_size_cache_capacity(256, 4);

        // Byte-budgeted chunk cache: 4 x 64-byte chunks fill the 256-byte budget.
        for name in ["c_a", "c_b", "c_c", "c_d"] {
            cache.put(Arc::from(name), Bytes::from(vec![1u8; 64]));
        }
        assert_eq!(cache.current_bytes(), 256);
        assert_eq!(cache.len(), 4);

        // Touch c_a so c_b is coldest.
        assert!(cache.get("c_a").is_some());

        // Insert past budget: c_b evicts while c_a and c_e remain.
        cache.put(Arc::from("c_e"), Bytes::from(vec![2u8; 64]));
        assert!(cache.current_bytes() <= 256);
        assert!(cache.get("c_b").is_none());
        assert!(cache.get("c_a").is_some());
        assert!(cache.get("c_e").is_some());

        // Size cache: 4 entries fill the cap of 4.
        for (i, name) in ["sz_a", "sz_b", "sz_c", "sz_d"].into_iter().enumerate() {
            cache.record_size(name, Some((i as u64) + 10));
        }
        assert_eq!(cache.size_cache.len(), 4);
        assert_eq!(cache.size_cache.get("sz_a"), Some(Some(10)));

        // Insert past cap: sz_b evicts while hot sz_a and new sz_e survive.
        cache.record_size("sz_e", Some(99));
        assert!(cache.size_cache.len() <= 4);
        assert!(cache.size_cache.get("sz_b").is_none());
        assert_eq!(cache.size_cache.get("sz_a"), Some(Some(10)));
        assert_eq!(cache.size_cache.get("sz_e"), Some(Some(99)));

        cache.clear();
        assert_eq!(cache.current_bytes(), 0);
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.size_cache.len(), 0);
        assert_eq!(cache.size_cache.current_bytes(), 0);
    }

    #[test]
    fn shard_index_cache_evicts_cold_entries_and_clear_resets_accounting() {
        let cache = ZarrShardIndexCache::new(256);
        for name in ["s_a", "s_b", "s_c", "s_d"] {
            cache.put(Arc::from(name), Bytes::from(vec![7u8; 64]), 1024);
        }
        assert_eq!(cache.current_bytes(), 256);
        assert_eq!(cache.len(), 4);

        assert!(cache.get("s_a").is_some());
        cache.put(Arc::from("s_e"), Bytes::from(vec![8u8; 64]), 2048);
        assert!(cache.current_bytes() <= 256);
        assert!(cache.get("s_b").is_none());
        assert!(cache.get("s_a").is_some());
        assert!(cache.get("s_e").is_some());

        cache.clear();
        assert_eq!(cache.current_bytes(), 0);
        assert_eq!(cache.len(), 0);
        assert!(cache.is_empty());
    }

    #[test]
    fn decoded_chunk_cache_evicts_cold_entries_and_clear_resets_accounting() {
        use cogzilla_zarr::ValidatedChunkEntry;

        let cache = ZarrDecodedChunkCache::new(256);
        for name in ["c_a", "c_b", "c_c", "c_d"] {
            cache.put(
                Arc::from(name),
                Arc::new(ValidatedChunkEntry::unvalidated(vec![3u8; 64])),
            );
        }
        assert_eq!(cache.current_bytes(), 256);
        assert_eq!(cache.len(), 4);

        // Touch c_a so c_b is evicted when c_e (with validator byte weight) is inserted.
        assert!(cache.get("c_a").is_some());
        cache.put(
            Arc::from("c_e"),
            Arc::new(ValidatedChunkEntry::new(vec![4u8; 56], Some("etag-123".into()))),
        );
        assert_eq!(cache.current_bytes(), 256);
        assert!(cache.get("c_b").is_none());
        assert!(cache.get("c_a").is_some());
        assert_eq!(
            cache.get("c_e").as_deref().and_then(|e| e.validator.as_deref()),
            Some("etag-123")
        );

        // Entries larger than the per-entry cap (16 MiB) are skipped without evicting warm items.
        cache.put(
            Arc::from("huge"),
            Arc::new(ValidatedChunkEntry::unvalidated(vec![0u8; 16 * 1024 * 1024 + 1])),
        );
        assert!(cache.get("huge").is_none());
        assert!(cache.get("c_a").is_some());

        cache.clear();
        assert_eq!(cache.current_bytes(), 0);
        assert_eq!(cache.len(), 0);
        assert!(cache.is_empty());
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[test]
    fn range_flight_clear_epoch_prevents_stale_loader_from_republishing_after_clear() {
        let cache = ZarrRemoteChunkCache::new(1024);
        let uri = "https://example.test/shard/c/0/0";
        let key: Arc<str> = Arc::from("https://example.test/shard/c/0/0#r:0-16");

        // 1. Loader A claims ownership of `key` and pauses before finishing.
        let mut claims_a = cache.claim_many(uri, std::slice::from_ref(&key));
        let flight_a = match claims_a.pop().unwrap() {
            RangeClaim::Owner(f) => f,
            _ => panic!("expected loader A to own initial cold range flight"),
        };
        assert_eq!(cache.inflight_len(), 1);

        // 2. `clear()` advances the invalidation epoch and detaches A's in-flight slot.
        cache.clear();
        assert_eq!(cache.inflight_len(), 0);

        // 3. Post-clear loader B claims the same key: must become a fresh Owner, NOT a Follower of A.
        let mut claims_b = cache.claim_many(uri, std::slice::from_ref(&key));
        let flight_b = match claims_b.pop().unwrap() {
            RangeClaim::Owner(f) => f,
            RangeClaim::Follower(_) => {
                panic!("post-clear loader B must not join detached pre-clear flight A")
            }
            RangeClaim::Hit(_) => panic!("unexpected hit immediately after clear()"),
        };

        // 4. Loader B completes and publishes fresh data B.
        flight_b.finish_ok(Bytes::from_static(b"FRESH_B"));
        assert_eq!(cache.get(&key), Some(Bytes::from_static(b"FRESH_B")));

        // 5. Stale pre-clear loader A finishes LAST: must NOT overwrite B in ready cache.
        flight_a.finish_ok(Bytes::from_static(b"STALE_A"));
        assert_eq!(
            cache.get(&key),
            Some(Bytes::from_static(b"FRESH_B")),
            "stale pre-clear loader A must not clobber post-clear data B"
        );

        // 6. Subsequent post-clear caller hits B in ready cache.
        let mut claims_c = cache.claim_many(uri, std::slice::from_ref(&key));
        match claims_c.pop().unwrap() {
            RangeClaim::Hit(bytes) => assert_eq!(bytes, Bytes::from_static(b"FRESH_B")),
            _ => panic!("expected post-clear caller to hit FRESH_B"),
        }
        assert_eq!(cache.inflight_len(), 0);
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[tokio::test]
    async fn zarr_hierarchy_and_geo_inflight_drop_prunes_registry_1661() {
        use std::future::Future;
        use std::task::{Context, Poll, Waker};

        let mut cx = Context::from_waker(Waker::noop());

        // 1. ZarrHierarchyCache: leader + unpolled follower drop prunes inflight to 0.
        let hc = ZarrHierarchyCache::new();
        let g1 = hc.lock_inflight("https://example.com/a.zarr").await;
        assert_eq!(hc.inflight_len(), 1);
        let mut f2 = Box::pin(hc.lock_inflight("https://example.com/a.zarr"));
        assert!(matches!(f2.as_mut().poll(&mut cx), Poll::Pending));
        drop(g1);
        assert_eq!(hc.inflight_len(), 1);
        drop(f2);
        assert_eq!(hc.inflight_len(), 0);

        // 2. ZarrGeoCache: leader + unpolled follower drop prunes inflight to 0.
        let gc = ZarrGeoCache::new();
        let g_geo = gc.inflight.lock(("".into(), "temp".into())).await;
        assert_eq!(gc.inflight_len(), 1);
        let mut f_geo = Box::pin(gc.inflight.lock(("".into(), "temp".into())));
        assert!(matches!(f_geo.as_mut().poll(&mut cx), Poll::Pending));
        drop(g_geo);
        assert_eq!(gc.inflight_len(), 1);
        drop(f_geo);
        assert_eq!(gc.inflight_len(), 0);
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[test]
    fn hierarchy_cache_pre_clear_insert_if_epoch_cannot_overwrite_v2_1663() {
        let hc = ZarrHierarchyCache::new();
        let mk_rev = |val: &str| ZarrSourceRevision::Mutable {
            root: ZarrRootRevision::Remote {
                object: RootObject::ZarrJson,
                validator: Arc::from(val),
            },
            data_generation: DataGeneration(1),
        };
        let mk_entry = |val: &str| test_cached_store(empty_v3_hierarchy(), mk_rev(val), 1);

        let epoch_v1 = hc.clear_epoch();
        hc.clear();
        let epoch_v2 = hc.clear_epoch();
        assert_ne!(epoch_v1, epoch_v2);

        // v2 publishes in the new epoch.
        assert!(hc.insert_if_epoch(epoch_v2, "https://example.com/a.zarr".into(), mk_entry("v2"), 16));
        // Late v1 attempts to publish with its stale epoch -> rejected, v2 preserved.
        assert!(!hc.insert_if_epoch(epoch_v1, "https://example.com/a.zarr".into(), mk_entry("v1"), 16));
        let got = hc
            .get_if("https://example.com/a.zarr", |e| Some(e.revision.clone()))
            .unwrap();
        assert_eq!(got, mk_rev("v2"));
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[test]
    fn range_cache_detached_leader_finish_ok_cannot_overwrite_post_clear_entry() {
        let cache = ZarrRemoteChunkCache::new(1024 * 1024);
        let uri = "https://example.com/a.zarr/c/0/0";
        let key: Arc<str> = Arc::from("https://example.com/a.zarr/c/0/0@0..16");

        // Leader 1 claims the range key before a cache clear.
        let mut claims_1 = cache.claim_many(uri, std::slice::from_ref(&key));
        let leader_1 = match claims_1.pop().unwrap() {
            RangeClaim::Owner(owner) => owner,
            other => panic!("expected Owner for leader 1, got {}", matches!(other, RangeClaim::Hit(_))),
        };

        // Cache is cleared while leader 1 is still in flight.
        cache.clear();

        // Leader 2 claims the same key in the new epoch and publishes fresh bytes.
        let mut claims_2 = cache.claim_many(uri, std::slice::from_ref(&key));
        let leader_2 = match claims_2.pop().unwrap() {
            RangeClaim::Owner(owner) => owner,
            _ => panic!("expected Owner for leader 2 after clear"),
        };
        leader_2.finish_ok(Bytes::from_static(b"fresh_v2"));
        assert_eq!(cache.get(&key), Some(Bytes::from_static(b"fresh_v2")));

        // Stale detached leader 1 finishes late — must NOT overwrite fresh_v2!
        leader_1.finish_ok(Bytes::from_static(b"stale_v1"));
        assert_eq!(
            cache.get(&key),
            Some(Bytes::from_static(b"fresh_v2")),
            "detached pre-clear leader must not overwrite post-clear cached bytes"
        );
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[test]
    fn remote_chunk_cache_clear_epoch_gates_put_if_epoch() {
        let cache = ZarrRemoteChunkCache::new(1024 * 1024);
        let key: Arc<str> = Arc::from("https://example.com/a.zarr/c/0/0#tail");

        let epoch_0 = cache.clear_epoch();
        assert_eq!(epoch_0, cache.inner.clear_epoch());

        // `clear()` advances the single authoritative epoch on `self.inner` and rejects stale
        // `put_if_epoch` writes carrying `epoch_0`.
        cache.clear();
        let epoch_1 = cache.clear_epoch();
        assert_eq!(epoch_1, epoch_0 + 1);
        assert_eq!(epoch_1, cache.inner.clear_epoch());

        cache.put_if_epoch(Arc::clone(&key), Bytes::from_static(b"stale_v0"), epoch_0);
        assert_eq!(cache.get(&key), None);

        cache.put_if_epoch(Arc::clone(&key), Bytes::from_static(b"fresh_v1"), epoch_1);
        assert_eq!(cache.get(&key), Some(Bytes::from_static(b"fresh_v1")));

        // Subsequent `clear()` advances `clear_epoch()` again and rejects writes carrying `epoch_1`.
        cache.clear();
        let epoch_2 = cache.clear_epoch();
        assert_eq!(epoch_2, epoch_1 + 1);
        cache.put_if_epoch(Arc::clone(&key), Bytes::from_static(b"stale_v1"), epoch_1);
        assert_eq!(cache.get(&key), None);
        cache.put_if_epoch(Arc::clone(&key), Bytes::from_static(b"fresh_v2"), epoch_2);
        assert_eq!(cache.get(&key), Some(Bytes::from_static(b"fresh_v2")));
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[test]
    fn shard_index_cache_detached_leader_put_index_if_fresh_cannot_overwrite() {
        let cache = ZarrShardIndexCache::new(1024 * 1024);
        let key: Arc<str> = Arc::from("https://example.com/a.zarr/c/0/0");

        // 1. Pre-clear leader 1 claims ownership of the shard tail flight.
        let leader_1 = match cache.claim_tail_flight(&key) {
            TailClaim::Owner(owner) => owner,
            TailClaim::Follower(_) => panic!("expected Owner for leader 1"),
        };
        assert_eq!(cache.inflight_len(), 1);

        // 2. `clear()` advances epoch and detaches leader 1 from its stripe.
        cache.clear();
        assert_eq!(cache.inflight_len(), 0);

        // 3. Post-clear leader 2 claims the same key and publishes fresh_v2.
        let leader_2 = match cache.claim_tail_flight(&key) {
            TailClaim::Owner(owner) => owner,
            TailClaim::Follower(_) => panic!("expected Owner for leader 2 after clear"),
        };
        leader_2.put_index_if_fresh(
            Arc::clone(&key),
            Bytes::from_static(b"fresh_v2"),
            100,
            Some("v2".to_string()),
        );
        leader_2.finish(Ok(None));
        assert_eq!(
            cache.get_with_validator(&key),
            Some((Bytes::from_static(b"fresh_v2"), 100, Some("v2".to_string())))
        );

        // 4. Stale pre-clear leader 1 attempts `put_index_if_fresh` — must NOT overwrite fresh_v2.
        leader_1.put_index_if_fresh(
            Arc::clone(&key),
            Bytes::from_static(b"stale_v1"),
            50,
            Some("v1".to_string()),
        );
        assert_eq!(
            cache.get_with_validator(&key),
            Some((Bytes::from_static(b"fresh_v2"), 100, Some("v2".to_string()))),
            "pre-clear detached leader must not overwrite post-clear shard index"
        );
        leader_1.finish(Ok(None));

        // 5. Same-epoch detachment check: verify `Arc::ptr_eq` active-leader identity guard
        //    independently of `clear_epoch` by detaching leader 3 via `tail_flights.clear_all()`
        //    without bumping `clear_epoch`, then letting replacement leader 4 publish.
        let leader_3 = match cache.claim_tail_flight(&key) {
            TailClaim::Owner(owner) => owner,
            TailClaim::Follower(_) => panic!("expected Owner for leader 3"),
        };
        cache.tail_flights.clear_all();
        assert_eq!(cache.inflight_len(), 0);

        let leader_4 = match cache.claim_tail_flight(&key) {
            TailClaim::Owner(owner) => owner,
            TailClaim::Follower(_) => panic!("expected Owner for leader 4 after detachment"),
        };
        leader_4.put_index_if_fresh(
            Arc::clone(&key),
            Bytes::from_static(b"fresh_v4"),
            200,
            Some("v4".to_string()),
        );
        // Detached leader 3 still has the same `start_epoch`, but fails `Arc::ptr_eq`.
        leader_3.put_index_if_fresh(
            Arc::clone(&key),
            Bytes::from_static(b"detached_v3"),
            150,
            Some("v3".to_string()),
        );
        assert_eq!(
            cache.get_with_validator(&key),
            Some((Bytes::from_static(b"fresh_v4"), 200, Some("v4".to_string()))),
            "same-epoch detached leader must fail active-leader identity check"
        );
        leader_4.finish(Ok(None));
        leader_3.finish(Ok(None));
        assert_eq!(cache.inflight_len(), 0);
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[test]
    fn shard_index_cache_set_max_bytes_zero_detaches_tail_flights() {
        let cache = ZarrShardIndexCache::new(1024 * 1024);
        let key: Arc<str> = Arc::from("https://example.com/a.zarr/c/0/0");
        cache.put(Arc::clone(&key), Bytes::from_static(b"cached"), 64);
        let leader = match cache.claim_tail_flight(&key) {
            TailClaim::Owner(owner) => owner,
            TailClaim::Follower(_) => panic!("expected Owner for leader"),
        };
        assert_eq!(cache.inflight_len(), 1);
        assert_eq!(cache.len(), 1);

        cache.set_max_bytes(0);
        assert_eq!(cache.max_bytes(), 0);
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.inflight_len(), 0);

        // Detached leader cannot publish even if budget is raised back later.
        cache.set_max_bytes(1024);
        leader.put_index_if_fresh(Arc::clone(&key), Bytes::from_static(b"stale"), 64, None);
        assert!(cache.get(&key).is_none());
        leader.finish(Ok(None));
    }

    #[test]
    fn source_revision_encoding_and_icechunk_geo_cache_isolation_1986() {
        let root_with_marker = ZarrRootRevision::Remote {
            object: RootObject::ZarrJson,
            validator: Arc::from("\"etag#mgen:1|cfg:0\0\""),
        };
        let rev_g1 = ZarrSourceRevision::Mutable {
            root: root_with_marker.clone(),
            data_generation: DataGeneration(1),
        };
        let rev_g2 = ZarrSourceRevision::Mutable {
            root: root_with_marker.clone(),
            data_generation: DataGeneration(2),
        };
        assert_eq!(rev_g1.root_scope_key(), rev_g2.root_scope_key());
        assert_eq!(rev_g1.stable_etag_token(), rev_g2.stable_etag_token());
        assert_ne!(rev_g1.cache_scope_key(), rev_g2.cache_scope_key());
        assert_ne!(
            rev_g1.root_scope_key(),
            ZarrSourceRevision::Root(root_with_marker).root_scope_key()
        );

        let hc = ZarrHierarchyCache::new();
        let ice_cfg1 = ZarrSourceRevision::Icechunk {
            snapshot_id: Arc::from("snap-1"),
            config_digest: Some(Arc::from("cfg:1")),
        };
        let ice_cfg2 = ZarrSourceRevision::Icechunk {
            snapshot_id: Arc::from("snap-1"),
            config_digest: Some(Arc::from("cfg:2")),
        };
        let ice_none = ZarrSourceRevision::Icechunk {
            snapshot_id: Arc::from("snap-1"),
            config_digest: None,
        };
        hc.insert_and_evict(
            "https://example.com/repo#snap:snap-1".into(),
            test_cached_store(empty_v3_hierarchy(), ice_cfg1.clone(), 1),
            8,
        );
        assert!(hc.geo_cache_for("https://example.com/repo", &ice_cfg1).is_some());
        assert!(hc.geo_cache_for("https://example.com/repo", &ice_cfg2).is_none());
        assert!(hc.geo_cache_for("https://example.com/repo", &ice_none).is_none());
    }

    #[test]
    fn zarr_geo_cache_clear_blocks_stale_geo_and_multiscale_publish() {
        let gc = ZarrGeoCache::new();
        let start_epoch = gc.clear_epoch();
        gc.clear();
        assert_ne!(gc.clear_epoch(), start_epoch);

        let dummy_geo = Arc::new(ZarrGeo {
            crs: cogzilla_zarr::ZarrCrs {
                model: cogzilla_proj::CrsModel::Geographic,
                epsg: Some(4326),
                description: "EPSG:4326".into(),
            },
            grid: cogzilla_zarr::ZarrGrid::Regular(cogzilla_raster::Affine2D::from_gdal([
                0.0, 1.0, 0.0, 0.0, 0.0, -1.0,
            ])),
            width: 16,
            height: 16,
            bounds: [0.0, -16.0, 16.0, 0.0],
            x_dim: "x".into(),
            y_dim: "y".into(),
            lon_0_360: false,
            lon_wrap_shift: 0,
        });
        assert!(!gc.insert_if_epoch(start_epoch, ("".into(), "var".into()), dummy_geo));
        assert!(gc.is_empty());

        gc.insert_multiscale_if_epoch(start_epoch, "var".into(), None);
        assert!(gc.multiscales.is_empty());
    }
}
