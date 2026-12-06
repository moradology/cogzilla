//! Shared [`TilerContext`] and [`CatalogCaches`] execution state for all tiler readers.

use std::borrow::Borrow;
use std::hash::Hash;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use cogzilla_codec::DecodedTile;
use cogzilla_io::{
    CoarseBlockSample, IoError, OpenedCog, RawBlockCache, SingleflightBlockCache, SyncMap,
};
use cogzilla_kernel::ResampleMode;
use cogzilla_proj::CrsModel;

use crate::block_store::CogBlockStore;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use crate::cog::{
    block_in_place_if_multithread, default_cpu_render_permits, run_cpu_render_with_semaphore,
    run_heavy_cpu_render_with_semaphore,
};
use crate::engine_stats::EngineStats;
use crate::error::TilerError;

#[cfg(all(any(feature = "stac", feature = "mosaic"), not(target_arch = "wasm32")))]
pub(crate) const REMOTE_CATALOG_CACHE_TTL: std::time::Duration =
    std::time::Duration::from_secs(60);

#[cfg(all(any(feature = "stac", feature = "mosaic"), not(target_arch = "wasm32")))]
const MAX_LOCAL_DIR_DEPTH: usize = 32;
#[cfg(all(any(feature = "stac", feature = "mosaic"), not(target_arch = "wasm32")))]
const MAX_LOCAL_DIR_ENTRIES: usize = 10_000;
#[cfg(all(any(feature = "stac", feature = "mosaic"), not(target_arch = "wasm32")))]
const MAX_LOCAL_DIR_VISITED_DIRS: usize = 20_000;

#[cfg(all(any(feature = "stac", feature = "mosaic"), not(target_arch = "wasm32")))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LocalFileStamp {
    modified: Option<std::time::SystemTime>,
    len: u64,
    #[cfg(unix)]
    ino: u64,
}

#[cfg(all(any(feature = "stac", feature = "mosaic"), not(target_arch = "wasm32")))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LocalDirStamp {
    root: LocalFileStamp,
    entries: Arc<[(String, LocalFileStamp)]>,
}

#[cfg(all(any(feature = "stac", feature = "mosaic"), not(target_arch = "wasm32")))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum LocalStamp {
    File(LocalFileStamp),
    Dir(LocalDirStamp),
    /// Directory exceeded traversal limits; never treated as fresh so changes are never missed.
    AlwaysStale,
}

#[cfg(all(any(feature = "stac", feature = "mosaic"), not(target_arch = "wasm32")))]
#[derive(Debug, Clone)]
pub(crate) enum CacheValidator {
    Local(LocalStamp),
    Remote { fetched_at: std::time::Instant },
}

#[cfg(all(any(feature = "stac", feature = "mosaic"), not(target_arch = "wasm32")))]
impl CacheValidator {
    pub(crate) fn from_pre_stamp(pre_stamp: Option<LocalStamp>) -> Self {
        match pre_stamp {
            Some(stamp) => Self::Local(stamp),
            None => Self::Remote {
                fetched_at: std::time::Instant::now(),
            },
        }
    }

    pub(crate) fn is_fresh(&self, uri: &str) -> bool {
        match self {
            Self::Local(LocalStamp::AlwaysStale) => false,
            Self::Local(prev) => local_file_stamp(uri).is_some_and(|cur| &cur == prev),
            Self::Remote { fetched_at } => fetched_at.elapsed() < REMOTE_CATALOG_CACHE_TTL,
        }
    }
}

#[cfg(all(any(feature = "stac", feature = "mosaic"), not(target_arch = "wasm32")))]
fn file_stamp_from_meta(meta: &std::fs::Metadata) -> LocalFileStamp {
    #[cfg(unix)]
    let ino = std::os::unix::fs::MetadataExt::ino(meta);
    LocalFileStamp {
        modified: meta.modified().ok(),
        len: meta.len(),
        #[cfg(unix)]
        ino,
    }
}

#[cfg(all(any(feature = "stac", feature = "mosaic"), not(target_arch = "wasm32")))]
fn is_partition_or_manifest_file(rel_path: &str) -> bool {
    let lower = rel_path.to_ascii_lowercase();
    lower.ends_with(".parquet") || lower.ends_with(".geoparquet") || lower.ends_with(".json")
}

#[cfg(all(any(feature = "stac", feature = "mosaic"), not(target_arch = "wasm32")))]
fn local_dir_stamp(root: &std::path::Path, root_stamp: LocalFileStamp) -> LocalStamp {
    let mut stack: Vec<(std::path::PathBuf, usize)> = vec![(root.to_path_buf(), 0)];
    let mut visited_dirs: usize = 0;
    let mut entries: Vec<(String, LocalFileStamp)> = Vec::new();

    while let Some((dir, depth)) = stack.pop() {
        visited_dirs += 1;
        if visited_dirs > MAX_LOCAL_DIR_VISITED_DIRS {
            return LocalStamp::AlwaysStale;
        }
        let Ok(rd) = std::fs::read_dir(&dir) else {
            return LocalStamp::AlwaysStale;
        };
        for entry in rd.flatten() {
            let path = entry.path();
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_dir() {
                if depth >= MAX_LOCAL_DIR_DEPTH {
                    return LocalStamp::AlwaysStale;
                }
                stack.push((path, depth + 1));
            } else if ft.is_file()
                && let Ok(rel) = path.strip_prefix(root)
            {
                let rel_str = rel.to_string_lossy().replace('\\', "/");
                if is_partition_or_manifest_file(&rel_str) {
                    if entries.len() >= MAX_LOCAL_DIR_ENTRIES {
                        return LocalStamp::AlwaysStale;
                    }
                    let Ok(meta) = std::fs::metadata(&path) else {
                        return LocalStamp::AlwaysStale;
                    };
                    entries.push((rel_str, file_stamp_from_meta(&meta)));
                }
            }
        }
    }

    entries.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    LocalStamp::Dir(LocalDirStamp {
        root: root_stamp,
        entries: entries.into(),
    })
}

#[cfg(all(any(feature = "stac", feature = "mosaic"), not(target_arch = "wasm32")))]
pub(crate) fn local_file_stamp(uri: &str) -> Option<LocalStamp> {
    if cogzilla_io::is_remote_uri(uri) {
        return None;
    }
    let path = match cogzilla_io::strip_file_uri_prefix(uri) {
        Ok(Some(p)) => p,
        Ok(None) => uri,
        Err(_) => return None,
    };
    let meta = std::fs::metadata(path).ok()?;
    let stamp = file_stamp_from_meta(&meta);
    if meta.is_dir() {
        Some(local_dir_stamp(std::path::Path::new(path), stamp))
    } else {
        Some(LocalStamp::File(stamp))
    }
}

#[cfg(any(feature = "stac", feature = "mosaic"))]
struct CachedValidatedEntry<V> {
    value: Arc<V>,
    #[cfg(not(target_arch = "wasm32"))]
    validator: Option<CacheValidator>,
    #[cfg(not(target_arch = "wasm32"))]
    insert_id: u64,
    stamp: AtomicU64,
}

/// Bounded concurrent LRU cache of parsed catalog/STAC documents and their freshness validators.
///
/// Held per [`CatalogCaches`] (and standalone callers) so distinct [`TilerContext`] instances
/// are completely isolated, clearing the cache clears validators atomically, and inserts at
/// capacity evict only the least-recently-used entry.
#[cfg(any(feature = "stac", feature = "mosaic"))]
pub struct BoundedValidatedCache<V, const DEFAULT_CAP: usize> {
    map: SyncMap<String, CachedValidatedEntry<V>>,
    clock: AtomicU64,
    cap: usize,
}

#[cfg(any(feature = "stac", feature = "mosaic"))]
impl<V, const DEFAULT_CAP: usize> std::fmt::Debug for BoundedValidatedCache<V, DEFAULT_CAP> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BoundedValidatedCache")
            .field("len", &self.map.len())
            .field("cap", &self.cap)
            .finish()
    }
}

#[cfg(any(feature = "stac", feature = "mosaic"))]
impl<V, const DEFAULT_CAP: usize> Default for BoundedValidatedCache<V, DEFAULT_CAP> {
    fn default() -> Self {
        Self::new(DEFAULT_CAP)
    }
}

#[cfg(any(feature = "stac", feature = "mosaic"))]
impl<V, const DEFAULT_CAP: usize> BoundedValidatedCache<V, DEFAULT_CAP> {
    pub fn new(cap: usize) -> Self {
        Self {
            map: SyncMap::new(),
            clock: AtomicU64::new(0),
            cap: cap.max(1),
        }
    }

    #[inline]
    pub fn get(&self, key: &str) -> Option<Arc<V>> {
        self.map.with_value(key, |entry| {
            let ts = self.clock.fetch_add(1, Ordering::Relaxed) + 1;
            entry.stamp.fetch_max(ts, Ordering::Relaxed);
            Arc::clone(&entry.value)
        })
    }

    #[inline]
    pub fn get_cloned(&self, key: &str) -> Option<Arc<V>> {
        self.get(key)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn get_fresh(&self, key: &str, source_uri: &str) -> Option<Arc<V>> {
        self.get_fresh_with(key, |v| v.is_fresh(source_uri))
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn get_fresh_with(
        &self,
        key: &str,
        mut is_fresh: impl FnMut(&CacheValidator) -> bool,
    ) -> Option<Arc<V>> {
        for _ in 0..4 {
            let (value, validator, insert_id) = self.map.with_value(key, |e| {
                let ts = self.clock.fetch_add(1, Ordering::Relaxed) + 1;
                e.stamp.fetch_max(ts, Ordering::Relaxed);
                (Arc::clone(&e.value), e.validator.clone(), e.insert_id)
            })?;
            if validator.as_ref().is_some_and(&mut is_fresh) {
                return Some(value);
            }
            if self.map.remove_if(key, |_, e| e.insert_id == insert_id).is_some() {
                return None;
            }
        }
        None
    }

    fn evict_if_full(&self, incoming_key: &str) {
        while self.map.len() >= self.cap && !self.map.contains_key(incoming_key) {
            let Some(oldest) = self
                .map
                .find_min_by_key(|v| v.stamp.load(Ordering::Relaxed))
            else {
                break;
            };
            self.map.remove(&oldest);
        }
    }

    fn insert_entry(
        &self,
        key: String,
        value: Arc<V>,
        #[cfg(not(target_arch = "wasm32"))] validator: Option<CacheValidator>,
    ) {
        self.evict_if_full(&key);
        let ts = self.clock.fetch_add(1, Ordering::Relaxed) + 1;
        self.map.insert(
            key,
            CachedValidatedEntry {
                value,
                #[cfg(not(target_arch = "wasm32"))]
                validator,
                #[cfg(not(target_arch = "wasm32"))]
                insert_id: ts,
                stamp: AtomicU64::new(ts),
            },
        );
    }

    pub fn insert(&self, key: String, value: Arc<V>) {
        #[cfg(not(target_arch = "wasm32"))]
        self.insert_entry(key, value, None);
        #[cfg(target_arch = "wasm32")]
        self.insert_entry(key, value);
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn insert_with_validator(
        &self,
        key: String,
        value: Arc<V>,
        validator: CacheValidator,
    ) {
        self.insert_entry(key, value, Some(validator));
    }

    pub fn remove(&self, key: &str) -> Option<Arc<V>> {
        self.map.remove(key).map(|(_, entry)| entry.value)
    }

    pub fn clear(&self) {
        self.map.clear();
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    #[inline]
    pub fn contains_key(&self, key: &str) -> bool {
        self.map.contains_key(key)
    }

    #[cfg(all(test, feature = "native-io", not(target_arch = "wasm32")))]
    pub(crate) fn has_validator(&self, key: &str) -> bool {
        self.map
            .with_value(key, |entry| entry.validator.is_some())
            .unwrap_or(false)
    }
}

struct BoundedLruEntry<V> {
    value: V,
    stamp: AtomicU64,
}

/// Bounded concurrent LRU map backed by [`SyncMap`].
///
/// Hot-path lookups update per-entry recency via an atomic relaxed store (no write lock on
/// `DashMap`), and inserts at capacity evict only the least-recently-used entry. `get` returns
/// a clone of the stored value, so store `Arc<T>` for shared heavyweight values.
pub(crate) struct BoundedLruMap<K: Eq + Hash, V> {
    map: SyncMap<K, BoundedLruEntry<V>>,
    clock: AtomicU64,
    cap: usize,
}

impl<K: Eq + Hash + Clone, V: Clone> BoundedLruMap<K, V> {
    pub(crate) fn new(cap: usize) -> Self {
        Self {
            map: SyncMap::new(),
            clock: AtomicU64::new(0),
            cap: cap.max(1),
        }
    }

    #[inline]
    pub(crate) fn get<Q>(&self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.map.with_value(key, |entry| {
            let ts = self.clock.fetch_add(1, Ordering::Relaxed) + 1;
            entry.stamp.store(ts, Ordering::Relaxed);
            entry.value.clone()
        })
    }

    pub(crate) fn insert(&self, key: K, value: V) {
        while self.map.len() >= self.cap && !self.map.contains_key(&key) {
            let Some(oldest) = self
                .map
                .find_min_by_key(|v| v.stamp.load(Ordering::Relaxed))
            else {
                break;
            };
            self.map.remove(&oldest);
        }
        let ts = self.clock.fetch_add(1, Ordering::Relaxed) + 1;
        self.map.insert(
            key,
            BoundedLruEntry {
                value,
                stamp: AtomicU64::new(ts),
            },
        );
    }

    fn remove<Q>(&self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.map.remove(key).map(|(_, entry)| entry.value)
    }

    fn clear(&self) {
        self.map.clear();
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.map.len()
    }

    #[cfg(test)]
    pub(crate) fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.map.contains_key(key)
    }
}

const MAX_COG_CACHE_ENTRIES: usize = 4096;
const MAX_CRS_CACHE_ENTRIES: usize = 8192;
#[cfg(feature = "stac")]
const MAX_RPB_CACHE_ENTRIES: usize = 256;
#[cfg(feature = "mosaic")]
const MAX_MOSAICJSON_CACHE_ENTRIES: usize = 256;

/// Shared catalog & STAC metadata caches held on [`TilerContext<S>`] (#856).
#[cfg(any(feature = "stac", feature = "mosaic"))]
pub struct CatalogCaches {
    #[cfg(feature = "stac")]
    pub stac_cache: crate::stac::BoundedStacCache,
    #[cfg(feature = "stac")]
    pub rpb_cache: BoundedValidatedCache<cogzilla_tiff::RpcCoeffs, MAX_RPB_CACHE_ENTRIES>,
    #[cfg(feature = "mosaic")]
    pub mosaicjson_cache:
        BoundedValidatedCache<cogzilla_catalog::MosaicJsonCatalog, MAX_MOSAICJSON_CACHE_ENTRIES>,
    #[cfg(all(feature = "mosaic", feature = "native-io", not(target_arch = "wasm32")))]
    pub geoparquet_cache: crate::mosaic::catalog_ops::BoundedGeoparquetCache,
}

#[cfg(any(feature = "stac", feature = "mosaic"))]
impl std::fmt::Debug for CatalogCaches {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("CatalogCaches");
        #[cfg(feature = "stac")]
        s.field("stac_len", &self.stac_cache.len());
        #[cfg(feature = "stac")]
        s.field("rpb_len", &self.rpb_cache.len());
        #[cfg(feature = "mosaic")]
        s.field("mosaicjson_len", &self.mosaicjson_cache.len());
        #[cfg(all(feature = "mosaic", feature = "native-io", not(target_arch = "wasm32")))]
        s.field("geoparquet_len", &self.geoparquet_cache.len());
        s.finish_non_exhaustive()
    }
}

#[cfg(any(feature = "stac", feature = "mosaic"))]
impl Default for CatalogCaches {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(any(feature = "stac", feature = "mosaic"))]
impl CatalogCaches {
    pub fn new() -> Self {
        Self {
            #[cfg(feature = "stac")]
            stac_cache: crate::stac::BoundedStacCache::default(),
            #[cfg(feature = "stac")]
            rpb_cache: BoundedValidatedCache::default(),
            #[cfg(feature = "mosaic")]
            mosaicjson_cache: BoundedValidatedCache::default(),
            #[cfg(all(feature = "mosaic", feature = "native-io", not(target_arch = "wasm32")))]
            geoparquet_cache: crate::mosaic::catalog_ops::BoundedGeoparquetCache::default(),
        }
    }

    /// Clear all cached STAC items and catalog entries (along with their freshness validators).
    pub fn clear(&self) {
        #[cfg(feature = "stac")]
        self.stac_cache.clear();
        #[cfg(feature = "stac")]
        self.rpb_cache.clear();
        #[cfg(feature = "mosaic")]
        self.mosaicjson_cache.clear();
        #[cfg(all(feature = "mosaic", feature = "native-io", not(target_arch = "wasm32")))]
        self.geoparquet_cache.clear();
    }
}

/// Minimum estimated working-memory footprint before reserving from [`cogzilla_raster::WorkingMemoryBudget`].
///
/// Set to `8 MiB` so ordinary 256×256 and 512×512 map tiles (including 512² RGB fallback tiles
/// at `6 MiB` peak estimate) stay completely free of budget atomic traffic and can never be shed
/// by concurrent heavy `/bbox`, `/feature`, or `/statistics` bursts (#1755).
pub const WORKING_MEM_RESERVE_THRESHOLD: u64 = 8 * 1024 * 1024;

struct LeasedBytesOwner<T> {
    inner: T,
    _lease: cogzilla_raster::WorkingMemoryLease,
}

impl<T: AsRef<[u8]>> AsRef<[u8]> for LeasedBytesOwner<T> {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.inner.as_ref()
    }
}

/// Zero-copy wrapper attaching a [`cogzilla_raster::WorkingMemoryLease`] (shrunk to `bytes.len()`)
/// to a [`Bytes`] buffer so live memory stays charged until Hyper or downstream callers drop the
/// last clone (#1755).
pub fn attach_lease_to_bytes(
    bytes: Bytes,
    mut lease: cogzilla_raster::WorkingMemoryLease,
) -> Bytes {
    if lease.bytes() == 0 || bytes.is_empty() {
        return bytes;
    }
    lease.shrink_to(bytes.len() as u64);
    Bytes::from_owner(LeasedBytesOwner {
        inner: bytes,
        _lease: lease,
    })
}

/// Shared execution context for `cogzilla-tiler` readers (`CogReader<S>`, `MultiCogReader<S>`,
/// `ZarrReader<S>`, `StacReader<S>`, and `MosaicReader<S, C>`).
pub struct TilerContext<S: CogBlockStore> {
    pub store: S,
    pub block_cache: Arc<SingleflightBlockCache>,
    pub raw_block_cache: Arc<RawBlockCache>,
    cog_cache: BoundedLruMap<String, Arc<OpenedCog>>,
    crs_cache: BoundedLruMap<u64, Arc<CrsModel>>,
    pub auto_rescale_cache: Arc<crate::auto_rescale::AutoRescaleCache>,
    #[cfg(feature = "zarr")]
    pub zarr_caches: Arc<crate::zarr::ZarrCaches>,
    #[cfg(feature = "pmtiles")]
    pub pmtiles: Arc<crate::pmtiles::PmTilesState>,
    pub stats: Arc<EngineStats>,
    /// GPU backend slot: empty until background init finishes (or for good without a GPU).
    pub gpu: crate::gpu::GpuSlot,
    #[cfg(any(feature = "stac", feature = "mosaic"))]
    pub catalog_caches: Arc<CatalogCaches>,
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    cpu_render_sem: Arc<tokio::sync::Semaphore>,
    /// Bounded bulk-compute lane (sized via [`cogzilla_io::heavy_lane_permits`]) so heavy
    /// analytics/zonal/bbox tasks (`run_heavy_cpu`) can never saturate all cores, head-of-line
    /// block interactive tile renders (`run_cpu_render`), or starve Tokio async worker threads.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    heavy_lane_sem: Arc<tokio::sync::Semaphore>,
    /// Bounded early-admission bulkhead for large bulk bbox exports (`w * h > 512 * 512`),
    /// independent of the transient working-memory ceiling so raising `COGZILLA_MAX_WORKING_MEM_MB`
    /// cannot flood CPU/GPU queues with unbounded concurrent 4K exports. `None` when disabled
    /// via `COGZILLA_MAX_BULK_EXPORTS=0`.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    bulk_export_sem: Option<Arc<tokio::sync::Semaphore>>,
    /// Shared transient working-memory budget (#1746).
    pub working_mem: Arc<cogzilla_raster::WorkingMemoryBudget>,
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
tokio::task_local! {
    /// Set to `true` while executing inside an admitted outer bulk-export scope so nested
    /// sub-renders (such as `MosaicReader`'s 8-scene concurrent fan-out) inherit the outer
    /// request's single `BulkExportPermit` instead of re-acquiring one per scene.
    static IN_BULK_EXPORT_SCOPE: bool;
}

/// Pixel-count cutoff above which a bbox render acquires a [`BulkExportPermit`] (`> 1024²`).
/// Keeps ordinary `1024×1024` `/preview` requests and `1024²` mosaics unthrottled while
/// bounding `2048²` PNG and `4096²` `.npy` exports independently of `COGZILLA_MAX_WORKING_MEM_MB`.
pub(crate) const BULK_EXPORT_PIXEL_THRESHOLD: u32 = 1024 * 1024;

/// RAII permit for an admitted bulk bbox export (`w * h > 1024 * 1024`).
#[derive(Debug)]
pub struct BulkExportPermit {
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    _permit: Option<tokio::sync::OwnedSemaphorePermit>,
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn default_bulk_export_permits() -> Option<usize> {
    if let Ok(raw) = std::env::var("COGZILLA_MAX_BULK_EXPORTS")
        && let Ok(n) = raw.trim().parse::<usize>()
    {
        return (n > 0).then(|| n.min(tokio::sync::Semaphore::MAX_PERMITS));
    }
    Some((default_cpu_render_permits() / 3).clamp(2, 4))
}

impl<S: CogBlockStore> std::fmt::Debug for TilerContext<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TilerContext")
            .field("opened_cogs", &self.cog_cache.len())
            .field("cached_crs", &self.crs_cache.len())
            .field("has_gpu", &self.gpu.is_some())
            .field("stats", &self.stats)
            .finish_non_exhaustive()
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl TilerContext<cogzilla_io::CogStore> {
    /// Construct a `TilerContext<CogStore>` sharing `store`'s decoded-block and raw-block caches
    /// while keeping a full `cores`-permit CPU render semaphore (`ctx.cpu_render_sem`) and a
    /// `75%` heavy-analytics lane cap (`ctx.heavy_lane_sem`) so interactive 512px tiles retain
    /// full throughput and guaranteed headroom under heavy `/statistics` or `/bbox` bursts.
    pub fn from_cog_store(store: cogzilla_io::CogStore) -> Self {
        let block_cache = Arc::clone(&store.cache);
        let raw_block_cache = Arc::clone(&store.raw_cache);
        let shared_heavy_sem = Arc::clone(&store.heavy_cpu_sem);
        let shared_working_mem = Arc::clone(&store.working_mem);
        let mut ctx = Self::with_caches(store, block_cache, raw_block_cache);
        ctx.heavy_lane_sem = shared_heavy_sem;
        ctx.working_mem = Arc::clone(&shared_working_mem);
        #[cfg(feature = "zarr")]
        if let Some(zc) = Arc::get_mut(&mut ctx.zarr_caches) {
            zc.working_mem = shared_working_mem;
        }
        ctx
    }
}

impl<S: CogBlockStore> TilerContext<S> {
    /// Create a new `TilerContext<S>` with a fresh decoded-block cache of `cache_max_bytes`
    /// and a 32 MiB raw-block cache.
    #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
    pub fn new(store: S, cache_max_bytes: usize) -> Self {
        let block_cache = Arc::new(SingleflightBlockCache::new(cache_max_bytes));
        let raw_block_cache = Arc::new(RawBlockCache::new(32 * 1024 * 1024));
        Self::with_caches(store, block_cache, raw_block_cache)
    }

    /// Create a `TilerContext<S>` reusing caller-supplied block caches.
    #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
    pub fn with_caches(
        store: S,
        block_cache: Arc<SingleflightBlockCache>,
        raw_block_cache: Arc<RawBlockCache>,
    ) -> Self {
        // Wait (bounded) so a warm init is done before the context is used: a process that
        // exits while init is still in the driver can crash at exit. An init that runs past the
        // wait is kept, and the context moves from CPU to GPU when it finishes.
        let gpu = crate::gpu::GpuBackend::init_in_background(256 * 1024 * 1024);
        gpu.wait(crate::gpu::DEFAULT_GPU_INIT_TIMEOUT);
        Self::with_caches_and_gpu(store, block_cache, raw_block_cache, gpu)
    }

    /// [`Self::new`] with the GPU backend chosen by the caller: `GpuSlot::none()`
    /// for CPU only, or a slot shared with another context. No backend is initialised here,
    /// so a caller that would replace [`Self::gpu`] anyway does not pay for building one.
    #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
    pub fn new_with_gpu(
        store: S,
        cache_max_bytes: usize,
        gpu: crate::gpu::GpuSlot,
    ) -> Self {
        let block_cache = Arc::new(SingleflightBlockCache::new(cache_max_bytes));
        let raw_block_cache = Arc::new(RawBlockCache::new(32 * 1024 * 1024));
        Self::with_caches_and_gpu(store, block_cache, raw_block_cache, gpu)
    }

    /// [`Self::with_caches`] with the GPU backend chosen by the caller.
    #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
    pub fn with_caches_and_gpu(
        store: S,
        block_cache: Arc<SingleflightBlockCache>,
        raw_block_cache: Arc<RawBlockCache>,
        gpu: crate::gpu::GpuSlot,
    ) -> Self {
        Self {
            store,
            block_cache,
            raw_block_cache,
            cog_cache: BoundedLruMap::new(MAX_COG_CACHE_ENTRIES),
            crs_cache: BoundedLruMap::new(MAX_CRS_CACHE_ENTRIES),
            auto_rescale_cache: Arc::new(crate::auto_rescale::AutoRescaleCache::new()),
            #[cfg(feature = "zarr")]
            #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
            zarr_caches: Arc::new(crate::zarr::ZarrCaches::new()),
            #[cfg(feature = "pmtiles")]
            pmtiles: Arc::new(crate::pmtiles::PmTilesState::new()),
            stats: Arc::new(EngineStats::default()),
            gpu,
            #[cfg(any(feature = "stac", feature = "mosaic"))]
            catalog_caches: Arc::new(CatalogCaches::new()),
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            cpu_render_sem: Arc::new(tokio::sync::Semaphore::new(default_cpu_render_permits())),
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            heavy_lane_sem: Arc::new(tokio::sync::Semaphore::new(
                cogzilla_io::heavy_lane_permits(default_cpu_render_permits()),
            )),
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            bulk_export_sem: default_bulk_export_permits()
                .map(|n| Arc::new(tokio::sync::Semaphore::new(n))),
            working_mem: Arc::new(cogzilla_raster::WorkingMemoryBudget::unlimited()),
        }
    }

    /// Construct a `TilerContext` tuned for decoded-only retention (e.g. WASM32 workers backed by
    /// JS `SharedFetchPool`): disables redundant raw COG (`RawBlockCache`) and raw Zarr
    /// (`ZarrRemoteChunkCache`) retention (`0` bytes), giving decoded COG and decoded Zarr caches
    /// `decoded_cache_bytes` each and Zarr sharding footers up to `min(decoded_cache_bytes, 4 MiB)`.
    #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
    pub fn new_decoded_only(store: S, decoded_cache_bytes: usize) -> Self {
        let block_cache = Arc::new(SingleflightBlockCache::new(decoded_cache_bytes));
        let raw_block_cache = Arc::new(RawBlockCache::new(0));
        #[allow(unused_mut)]
        let mut ctx = Self::with_caches(store, block_cache, raw_block_cache);
        #[cfg(feature = "zarr")]
        {
            const MAX_SHARD_INDEX_BYTES: u64 = 4 * 1024 * 1024;
            ctx.zarr_caches = Arc::new(crate::zarr::ZarrCaches::with_split_budgets(
                0,
                decoded_cache_bytes as u64,
                (decoded_cache_bytes as u64).min(MAX_SHARD_INDEX_BYTES),
            ));
        }
        ctx
    }

    /// Attach a shared transient [`cogzilla_raster::WorkingMemoryBudget`] to this context (#1746).
    pub fn with_working_mem(
        mut self,
        budget: Arc<cogzilla_raster::WorkingMemoryBudget>,
    ) -> Self {
        #[cfg(feature = "zarr")]
        if let Some(zc) = Arc::get_mut(&mut self.zarr_caches) {
            zc.working_mem = Arc::clone(&budget);
        }
        self.working_mem = budget;
        self
    }

    /// Configure the maximum number of concurrent heavy CPU tile renders for this context.
    /// Clamped to at least 1 permit.
    #[cfg(all(test, feature = "native-io", not(target_arch = "wasm32")))]
    pub(crate) fn with_cpu_render_permits(mut self, permits: usize) -> Self {
        let total = permits.max(1);
        self.cpu_render_sem = Arc::new(tokio::sync::Semaphore::new(total));
        self.heavy_lane_sem = Arc::new(tokio::sync::Semaphore::new(
            cogzilla_io::heavy_lane_permits(total),
        ));
        self
    }

    /// Access this context's CPU tile render concurrency semaphore.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub fn cpu_render_semaphore(&self) -> &Arc<tokio::sync::Semaphore> {
        &self.cpu_render_sem
    }

    /// Run a synchronous CPU tile render, gating concurrent renders to this context's
    /// `cpu_render_semaphore` on native multi-threaded Tokio runtimes and running inline on
    /// `wasm32` / `!native-io`.
    #[inline]
    pub async fn run_cpu_render<R>(
        &self,
        n: usize,
        resample: ResampleMode,
        f: impl FnOnce() -> R,
    ) -> R {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            run_cpu_render_with_semaphore(&self.cpu_render_sem, n, resample, f).await
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            let _ = (n, resample);
            f()
        }
    }

    /// Run a potentially heavy synchronous CPU tile render (such as `expr_vm` tile evaluation)
    /// unconditionally off Tokio async workers on native multi-threaded runtimes, gated by
    /// `cpu_render_semaphore`.
    #[inline]
    pub async fn run_heavy_cpu_render<R>(&self, f: impl FnOnce() -> R) -> R {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            run_heavy_cpu_render_with_semaphore(&self.cpu_render_sem, f).await
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            f()
        }
    }

    /// Open a COG from `uri` via [`CogBlockStore`], hitting `CogStore::open_uri` directly
    /// when the store manages its own freshness-aware open cache, and caching parsed
    /// [`OpenedCog`] metadata in `cog_cache` for generic stores (`MemoryByteStore`,
    /// `FetchByteStore`).
    pub async fn open_cog(&self, uri: &str) -> Result<Arc<OpenedCog>, TilerError> {
        Ok(self.open_cog_io(uri).await?)
    }

    pub(crate) async fn open_cog_io(&self, uri: &str) -> Result<Arc<OpenedCog>, IoError> {
        if self.store.caches_opened_cogs() {
            let id = cogzilla_io::next_dataset_id();
            return self.store.open_cog(uri, id).await;
        }
        if let Some(hit) = self.cog_cache.get(uri) {
            return Ok(hit);
        }
        let id = cogzilla_io::next_dataset_id();
        let opened = self.store.open_cog(uri, id).await?;
        self.cog_cache.insert(uri.to_string(), Arc::clone(&opened));
        Ok(opened)
    }

    /// Clear the cached [`OpenedCog`] handle map (e.g. after underlying files are replaced
    /// or `POST /admin/clear-cache` bumps the store's invalidation epoch).
    pub fn clear_cog_cache(&self) {
        self.cog_cache.clear();
    }

    /// Number of currently cached opened COG handles.
    #[inline]
    pub fn cog_cache_len(&self) -> usize {
        self.cog_cache.len()
    }

    /// Evict only the cached handle, CRS model, and GPU slabs for a single invalidated URI/dataset (#1224).
    pub fn evict_cog_uri(&self, uri: &str, dataset_id: u64) {
        self.cog_cache.remove(uri);
        self.crs_cache.remove(&dataset_id);
        if let Some(gpu) = self.gpu.get() {
            gpu.slab_cache.evict_dataset(dataset_id);
            gpu.multi_slab_cache.evict_dataset(dataset_id);
        }
    }

    /// Evict the cached [`OpenedCog`], its CRS model, and GPU slabs for `uri` if currently cached.
    /// Returns `true` when an entry was removed.
    pub fn evict_cog_by_uri(&self, uri: &str) -> bool {
        let Some(cog) = self.cog_cache.remove(uri) else {
            return false;
        };
        self.crs_cache.remove(&cog.id);
        if let Some(gpu) = self.gpu.get() {
            gpu.slab_cache.evict_dataset(cog.id);
            gpu.multi_slab_cache.evict_dataset(cog.id);
        }
        true
    }

    /// Open a [`crate::cog_reader::CogReader`] handle for `uri`.
    pub async fn open_cog_reader(
        self: &Arc<Self>,
        uri: &str,
    ) -> Result<crate::cog_reader::CogReader<S>, TilerError> {
        let cog = self.open_cog(uri).await?;
        Ok(crate::cog_reader::CogReader {
            ctx: Arc::clone(self),
            cog,
        })
    }

    /// Synchronously satisfy cached/mmap COG blocks when supported by `S` (zero async overhead
    /// on `CogStore` local mmap / warm cache hits).
    pub fn try_get_blocks_sync(
        &self,
        cog: &OpenedCog,
        ifd_idx: usize,
        tile_indices: &[Option<u32>],
    ) -> Result<Option<Vec<Option<Arc<DecodedTile>>>>, IoError> {
        self.store
            .try_get_blocks_sync(&self.block_cache, cog, ifd_idx, tile_indices)
    }

    /// Fetch and decode internal COG blocks (with internal mask / alpha applied).
    pub async fn get_blocks(
        &self,
        cog: &OpenedCog,
        ifd_idx: usize,
        tile_indices: &[Option<u32>],
    ) -> Result<Vec<Option<Arc<DecodedTile>>>, IoError> {
        self.store
            .get_blocks(&self.block_cache, &self.raw_block_cache, cog, ifd_idx, tile_indices)
            .await
    }

    /// Fetch and decode internal COG blocks without applying internal mask IFDs.
    pub async fn get_blocks_unmasked(
        &self,
        cog: &OpenedCog,
        ifd_idx: usize,
        tile_indices: &[Option<u32>],
    ) -> Result<Vec<Option<Arc<DecodedTile>>>, IoError> {
        self.store
            .get_blocks_unmasked(
                &self.block_cache,
                &self.raw_block_cache,
                cog,
                ifd_idx,
                tile_indices,
            )
            .await
    }

    /// Fetch raw compressed bytes of a single internal COG block (used by zero-decode passthrough).
    pub async fn get_raw_block(
        &self,
        cog: &OpenedCog,
        ifd_idx: usize,
        tile_idx: u32,
        offset: u64,
        byte_len: u32,
    ) -> Result<Bytes, IoError> {
        self.store
            .get_raw_block(&self.raw_block_cache, cog, ifd_idx, tile_idx, offset, byte_len)
            .await
    }

    /// Sample coarse overview blocks for fast quantile/auto-rescale estimation (#730).
    pub async fn sample_coarse_blocks(
        &self,
        cog: &OpenedCog,
        bands_1based: &[u16],
        max_tiles: usize,
        apply_mask: bool,
    ) -> Result<CoarseBlockSample, IoError> {
        self.store
            .sample_coarse_blocks(
                &self.block_cache,
                &self.raw_block_cache,
                cog,
                bands_1based,
                max_tiles,
                apply_mask,
            )
            .await
    }

    /// Nonblocking early admission for large bulk bbox exports (`w * h > 1024 * 1024`).
    /// Skips re-acquiring when already inside an outer admitted bulk-export task scope (e.g.
    /// multi-scene mosaic fan-out). Fails fast with `WorkError::Busy` (HTTP 503) when saturated.
    pub fn try_acquire_bulk_export_permit(
        &self,
        est_bytes: u64,
    ) -> Result<BulkExportPermit, TilerError> {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            if IN_BULK_EXPORT_SCOPE.try_with(|&held| held).unwrap_or(false) {
                return Ok(BulkExportPermit { _permit: None });
            }
            let permit = match &self.bulk_export_sem {
                Some(sem) => Some(Arc::clone(sem).try_acquire_owned().map_err(|_| {
                    TilerError::Work(cogzilla_raster::WorkError::Busy {
                        needed: est_bytes,
                        available: 0,
                        limit: self.working_mem.limit_bytes(),
                    })
                })?),
                None => None,
            };
            Ok(BulkExportPermit { _permit: permit })
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            let _ = est_bytes;
            Ok(BulkExportPermit {})
        }
    }

    /// Run `fut` inside a task-local bulk-export scope so nested sub-renders (such as
    /// `MosaicReader`'s concurrent scene reads) inherit the outer request's single permit.
    pub async fn scope_bulk_export<F, T>(fut: F) -> T
    where
        F: std::future::Future<Output = T>,
    {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            IN_BULK_EXPORT_SCOPE.scope(true, fut).await
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            fut.await
        }
    }

    /// Run a heavy synchronous CPU computation on the bounded bulk-compute lane (sized via
    /// [`cogzilla_io::heavy_lane_permits`], gated by the unified `cpu_render_sem`), offloading via
    /// `block_in_place` on native multi-threaded Tokio runtimes and running inline on `wasm32`.
    pub async fn run_heavy_cpu<R>(&self, f: impl FnOnce() -> R) -> R {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            let _heavy_permit = self.heavy_lane_sem.acquire().await.ok();
            let _cpu_permit = self.cpu_render_sem.acquire().await.ok();
            block_in_place_if_multithread(true, f)
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            f()
        }
    }

    /// Returns the active GPU backend when the `gpu` feature is enabled and hardware initialized,
    /// or `None` on CPU-only builds / hosts without a usable GPU.
    #[inline]
    pub fn accelerated(&self) -> Option<&crate::gpu::GpuBackend> {
        self.gpu.as_deref()
    }

    /// Force `PolicyOverride::Always` on this context's GPU backend when exclusively owned,
    /// first waiting for a background init to finish (giving up if init stalls). An init still
    /// running after the wait is dropped from this context, so it stays on CPU instead of later
    /// picking up a GPU without the override.
    pub fn force_gpu_always(&mut self) {
        self.gpu.wait_unless_stalled(crate::gpu::DEFAULT_GPU_INIT_TIMEOUT);
        if self.gpu.is_pending() {
            self.gpu = crate::gpu::GpuSlot::none();
        }
        if let Some(gpu_arc) = self.gpu.get_mut()
            && let Some(gpu) = Arc::get_mut(gpu_arc)
        {
            gpu.set_policy_always();
        }
    }

    /// Synchronously clear all GPU VRAM slab caches.
    pub fn clear_gpu_caches(&self) {
        if let Some(gpu) = self.gpu.get() {
            gpu.slab_cache.clear();
            gpu.multi_slab_cache.clear();
        }
    }

    /// Build or fetch a shared `Arc<CrsModel>` for `cog` without deep-cloning `CrsModel` on hit (#955).
    pub fn get_or_build_crs_arc(&self, cog: &OpenedCog) -> Result<Arc<CrsModel>, TilerError> {
        if !cog.index.is_georeferenced {
            let msg = if cog.index.has_rpc {
                "dataset has no supported georeferencing (invalid or singular RPC coefficients and missing GeoTransform/GCPs); geographic operations require a valid georeferenced raster"
            } else {
                "dataset has no georeferencing (missing GeoTransform/GCPs; no valid RPCs); geographic operations require a valid georeferenced raster"
            };
            return Err(TilerError::BadRequest(msg.into()));
        }
        if let Some(c) = self.crs_cache.get(&cog.id) {
            return Ok(c);
        }
        let crs = Arc::new(if !cog.index.has_geo_transform && cog.index.rpc.is_some() {
            CrsModel::Geographic
        } else {
            CrsModel::from_geo_keys(&cog.index.geo_keys)?
        });
        self.crs_cache.insert(cog.id, Arc::clone(&crs));
        Ok(crs)
    }

    pub fn get_or_build_crs(&self, cog: &OpenedCog) -> Result<CrsModel, TilerError> {
        Ok((*self.get_or_build_crs_arc(cog)?).clone())
    }

    /// Compute and cache non-RPC WGS84 `[min_lon, min_lat, max_lon, max_lat]` bounds on `cog` (#955).
    #[inline]
    pub fn cached_wgs84_bounds(&self, cog: &OpenedCog) -> Result<[f64; 4], TilerError> {
        let crs = self.get_or_build_crs_arc(cog)?;
        let full = cog.index.full_res();
        Ok(cog.cached_wgs84_bounds(|| {
            crs.wgs84_bounds(
                &full.pixel_to_crs,
                full.gcp_poly.as_deref(),
                full.width,
                full.height,
            )
        }))
    }
}

#[cfg(all(test, feature = "native-io", not(target_arch = "wasm32")))]
mod runtime_tests {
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
                let spawned = tokio::task::spawn_local(async move {
                    ctx.run_heavy_cpu(|| 100u32).await
                })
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
        let ctx_a = TilerContext::new(MemoryByteStore::new(), 1024 * 1024)
            .with_cpu_render_permits(1);
        let ctx_b = TilerContext::new(MemoryByteStore::new(), 1024 * 1024)
            .with_cpu_render_permits(3);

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
        let val = ctx_b.run_cpu_render(512, ResampleMode::Cubic, || 77u32).await;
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
        caches.mosaicjson_cache.insert(extra.clone(), Arc::clone(&mj));
        assert_eq!(caches.mosaicjson_cache.len(), MAX_MOSAICJSON_CACHE_ENTRIES);
        assert!(caches.mosaicjson_cache.contains_key("mosaic-0"));
        assert!(!caches.mosaicjson_cache.contains_key("mosaic-1"));
        assert!(caches.mosaicjson_cache.contains_key("mosaic-2"));
        assert!(caches.mosaicjson_cache.contains_key(&extra));

        #[cfg(not(target_arch = "wasm32"))]
        {
            let cache: BoundedValidatedCache<&'static str, 8> = BoundedValidatedCache::new(8);
            let stale = CacheValidator::Local(LocalStamp::AlwaysStale);
            let fresh = CacheValidator::Remote { fetched_at: std::time::Instant::now() };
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
            assert_eq!(cache.get_fresh("k", "https://example.invalid/k").as_deref(), Some(&"v2-fresh"));
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn two_lane_compute_scheduling_keeps_full_tile_permits_and_caps_heavy_lane() {
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let store = cogzilla_io::CogStore::builder().cache_mb(4).build();
        let ctx = TilerContext::from_cog_store(store);
        assert!(
            Arc::ptr_eq(&ctx.heavy_lane_sem, &ctx.store.heavy_cpu_sem),
            "TilerContext and CogStore must share one authoritative heavy-lane semaphore (#1625)"
        );
        assert_eq!(ctx.cpu_render_semaphore().available_permits(), cores);
        assert_eq!(
            ctx.heavy_lane_sem.available_permits(),
            cogzilla_io::heavy_lane_permits(cores)
        );

        let two_core =
            TilerContext::new(MemoryByteStore::new(), 1024 * 1024).with_cpu_render_permits(2);
        assert_eq!(two_core.cpu_render_semaphore().available_permits(), 2);
        assert_eq!(two_core.heavy_lane_sem.available_permits(), 2);

        let bounded = Arc::new(
            TilerContext::new(MemoryByteStore::new(), 1024 * 1024).with_cpu_render_permits(4),
        );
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
        let budget = Arc::new(cogzilla_raster::WorkingMemoryBudget::new(4096));
        let lease = budget.try_acquire(2048).unwrap();
        assert_eq!(budget.live_bytes(), 2048);

        let bytes = attach_lease_to_bytes(Bytes::from(vec![7u8; 512]), lease);
        assert_eq!(bytes.len(), 512);
        // Shrunk immediately from 2048 B peak to 512 B output size.
        assert_eq!(budget.live_bytes(), 512);

        let clone = bytes.clone();
        drop(bytes);
        assert_eq!(budget.live_bytes(), 512, "charge stays live while clone exists");
        drop(clone);
        assert_eq!(budget.live_bytes(), 0, "charge releases when last clone drops");
    }
}
