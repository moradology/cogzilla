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
use crate::cog::block_in_place_if_multithread;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use crate::cog::{default_cpu_render_permits, run_cpu_render_with_semaphore};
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
        Err(()) => return None,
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
            entry.stamp.store(ts, Ordering::Relaxed);
            Arc::clone(&entry.value)
        })
    }

    #[inline]
    pub fn get_cloned(&self, key: &str) -> Option<Arc<V>> {
        self.get(key)
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[inline]
    pub(crate) fn get_with_validator(&self, key: &str) -> Option<(Arc<V>, Option<CacheValidator>)> {
        self.map.with_value(key, |entry| {
            let ts = self.clock.fetch_add(1, Ordering::Relaxed) + 1;
            entry.stamp.store(ts, Ordering::Relaxed);
            (Arc::clone(&entry.value), entry.validator.clone())
        })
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

    pub fn insert(&self, key: String, value: Arc<V>) {
        self.evict_if_full(&key);
        let ts = self.clock.fetch_add(1, Ordering::Relaxed) + 1;
        self.map.insert(
            key,
            CachedValidatedEntry {
                value,
                #[cfg(not(target_arch = "wasm32"))]
                validator: None,
                stamp: AtomicU64::new(ts),
            },
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn insert_with_validator(
        &self,
        key: String,
        value: Arc<V>,
        validator: CacheValidator,
    ) {
        self.evict_if_full(&key);
        let ts = self.clock.fetch_add(1, Ordering::Relaxed) + 1;
        self.map.insert(
            key,
            CachedValidatedEntry {
                value,
                validator: Some(validator),
                stamp: AtomicU64::new(ts),
            },
        );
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

    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn has_validator(&self, key: &str) -> bool {
        self.map
            .with_value(key, |entry| entry.validator.is_some())
            .unwrap_or(false)
    }
}

struct BoundedLruEntry<V> {
    value: Arc<V>,
    stamp: AtomicU64,
}

struct BoundedLruMap<K: Eq + Hash, V> {
    map: SyncMap<K, BoundedLruEntry<V>>,
    clock: AtomicU64,
    cap: usize,
}

impl<K: Eq + Hash + Clone, V> BoundedLruMap<K, V> {
    fn new(cap: usize) -> Self {
        Self {
            map: SyncMap::new(),
            clock: AtomicU64::new(0),
            cap: cap.max(1),
        }
    }

    #[inline]
    fn get<Q>(&self, key: &Q) -> Option<Arc<V>>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.map.with_value(key, |entry| {
            let ts = self.clock.fetch_add(1, Ordering::Relaxed) + 1;
            entry.stamp.store(ts, Ordering::Relaxed);
            Arc::clone(&entry.value)
        })
    }

    fn insert(&self, key: K, value: Arc<V>) {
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

    fn remove<Q>(&self, key: &Q) -> Option<Arc<V>>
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
    fn len(&self) -> usize {
        self.map.len()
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

/// Default raw compressed COG block cache ceiling used by [`TilerContext::new`] (32 MiB).
pub const DEFAULT_RAW_BLOCK_CACHE_BYTES: usize = 32 * 1024 * 1024;

/// Explicit byte ceilings for all four data caches owned by [`TilerContext`]:
/// decoded COG blocks, raw compressed COG blocks, Zarr remote chunks, and Zarr v3 shard indexes.
///
/// Setting any field to `0` disables retention for that cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheBudgets {
    /// Ceiling in bytes for [`SingleflightBlockCache`] (decoded COG blocks).
    pub block_cache_bytes: usize,
    /// Ceiling in bytes for [`RawBlockCache`] (raw compressed COG blocks).
    pub raw_block_cache_bytes: usize,
    /// Ceiling in bytes for Zarr remote chunk cache (`ZarrCaches::remote_chunks`).
    pub zarr_chunk_cache_bytes: u64,
    /// Ceiling in bytes for Zarr v3 shard-index cache (`ZarrCaches::shard_indexes`).
    pub zarr_shard_cache_bytes: u64,
}

impl CacheBudgets {
    /// Zero ceiling for every cache (disables retention across all four caches).
    pub const ZERO: Self = Self {
        block_cache_bytes: 0,
        raw_block_cache_bytes: 0,
        zarr_chunk_cache_bytes: 0,
        zarr_shard_cache_bytes: 0,
    };

    /// Partition a single aggregate byte ceiling `total_bytes` across all four caches so that
    /// `block_cache_bytes + raw_block_cache_bytes + zarr_chunk_cache_bytes + zarr_shard_cache_bytes
    /// == total_bytes`.
    ///
    /// Split proportions (exact integer 16ths):
    /// - `block_cache_bytes`: 50% (8/16, plus any integer-division remainder)
    /// - `zarr_chunk_cache_bytes`: 31.25% (5/16)
    /// - `raw_block_cache_bytes`: 12.5% (2/16)
    /// - `zarr_shard_cache_bytes`: 6.25% (1/16)
    ///
    /// Passing `0` returns [`Self::ZERO`].
    #[inline]
    pub const fn partition_total(total_bytes: usize) -> Self {
        if total_bytes == 0 {
            return Self::ZERO;
        }
        let raw_block_cache_bytes = total_bytes / 8;
        let sixteenth = total_bytes / 16;
        let zarr_chunk_usize = sixteenth * 5;
        let zarr_shard_usize = sixteenth;
        let block_cache_bytes = total_bytes
            - raw_block_cache_bytes
            - zarr_chunk_usize
            - zarr_shard_usize;
        Self {
            block_cache_bytes,
            raw_block_cache_bytes,
            zarr_chunk_cache_bytes: zarr_chunk_usize as u64,
            zarr_shard_cache_bytes: zarr_shard_usize as u64,
        }
    }

    /// Return the aggregate byte ceiling across all four caches.
    #[inline]
    pub const fn total_bytes(&self) -> u64 {
        (self.block_cache_bytes as u64)
            .saturating_add(self.raw_block_cache_bytes as u64)
            .saturating_add(self.zarr_chunk_cache_bytes)
            .saturating_add(self.zarr_shard_cache_bytes)
    }
}

/// Shared execution context for `cogzilla-tiler` readers (`CogReader<S>`, `MultiCogReader<S>`,
/// `ZarrReader<S>`, `StacReader<S>`, and `MosaicReader<S, C>`).
pub struct TilerContext<S: CogBlockStore> {
    pub store: S,
    pub block_cache: Arc<SingleflightBlockCache>,
    pub raw_block_cache: Arc<RawBlockCache>,
    cog_cache: BoundedLruMap<String, OpenedCog>,
    crs_cache: BoundedLruMap<u64, CrsModel>,
    next_cog_id: AtomicU64,
    pub auto_rescale_cache: Arc<crate::auto_rescale::AutoRescaleCache>,
    #[cfg(feature = "zarr")]
    pub zarr_caches: Arc<crate::zarr::ZarrCaches>,
    #[cfg(feature = "pmtiles")]
    pub pmtiles: Arc<crate::pmtiles::PmTilesState>,
    pub stats: Arc<EngineStats>,
    pub gpu: Option<Arc<crate::gpu::GpuBackend>>,
    #[cfg(any(feature = "stac", feature = "mosaic"))]
    pub catalog_caches: Arc<CatalogCaches>,
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    cpu_render_sem: Arc<tokio::sync::Semaphore>,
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
    /// Construct a `TilerContext<CogStore>` sharing `store`'s decoded-block and raw-block caches.
    pub fn from_cog_store(store: cogzilla_io::CogStore) -> Self {
        let block_cache = Arc::clone(&store.cache);
        let raw_block_cache = Arc::clone(&store.raw_cache);
        Self::with_caches(store, block_cache, raw_block_cache)
    }
}

impl<S: CogBlockStore> TilerContext<S> {
    /// Create a new `TilerContext<S>` with a fresh decoded-block cache of `cache_max_bytes`
    /// and a 32 MiB raw-block cache.
    #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
    pub fn new(store: S, cache_max_bytes: usize) -> Self {
        let block_cache = Arc::new(SingleflightBlockCache::new(cache_max_bytes));
        let raw_block_cache = Arc::new(RawBlockCache::new(DEFAULT_RAW_BLOCK_CACHE_BYTES));
        Self::with_caches(store, block_cache, raw_block_cache)
    }

    /// Create a new `TilerContext<S>` with explicit byte ceilings for all four data caches
    /// (decoded COG blocks, raw compressed COG blocks, Zarr remote chunks, and Zarr v3 shard
    /// indexes).
    ///
    /// Used by multi-worker browser/WASM pools to partition a fixed aggregate memory ceiling `B`
    /// across `N` workers so that both COG and Zarr caches remain strictly bounded to `<= B`.
    #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
    pub fn with_cache_budgets(store: S, budgets: CacheBudgets) -> Self {
        let block_cache = Arc::new(SingleflightBlockCache::new(budgets.block_cache_bytes));
        let raw_block_cache = Arc::new(RawBlockCache::new(budgets.raw_block_cache_bytes));
        Self::with_caches_inner(
            store,
            block_cache,
            raw_block_cache,
            Some((budgets.zarr_chunk_cache_bytes, budgets.zarr_shard_cache_bytes)),
        )
    }

    /// Create a `TilerContext<S>` reusing caller-supplied block caches.
    #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
    pub fn with_caches(
        store: S,
        block_cache: Arc<SingleflightBlockCache>,
        raw_block_cache: Arc<RawBlockCache>,
    ) -> Self {
        Self::with_caches_inner(store, block_cache, raw_block_cache, None)
    }

    #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
    fn with_caches_inner(
        store: S,
        block_cache: Arc<SingleflightBlockCache>,
        raw_block_cache: Arc<RawBlockCache>,
        zarr_budgets: Option<(u64, u64)>,
    ) -> Self {
        #[cfg(not(feature = "zarr"))]
        let _ = zarr_budgets;
        let gpu = crate::gpu::GpuBackend::try_init(256 * 1024 * 1024);
        Self {
            store,
            block_cache,
            raw_block_cache,
            cog_cache: BoundedLruMap::new(MAX_COG_CACHE_ENTRIES),
            crs_cache: BoundedLruMap::new(MAX_CRS_CACHE_ENTRIES),
            next_cog_id: AtomicU64::new(1),
            auto_rescale_cache: Arc::new(crate::auto_rescale::AutoRescaleCache::new()),
            #[cfg(feature = "zarr")]
            #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
            zarr_caches: Arc::new(match zarr_budgets {
                Some((chunk_bytes, shard_bytes)) => {
                    crate::zarr::ZarrCaches::with_budgets(chunk_bytes, shard_bytes)
                }
                None => crate::zarr::ZarrCaches::new(),
            }),
            #[cfg(feature = "pmtiles")]
            pmtiles: Arc::new(crate::pmtiles::PmTilesState::new()),
            stats: Arc::new(EngineStats::default()),
            gpu,
            #[cfg(any(feature = "stac", feature = "mosaic"))]
            catalog_caches: Arc::new(CatalogCaches::new()),
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            cpu_render_sem: Arc::new(tokio::sync::Semaphore::new(default_cpu_render_permits())),
        }
    }

    /// Configure the maximum number of concurrent heavy CPU tile renders for this context.
    /// Clamped to at least 1 permit.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub fn with_cpu_render_permits(mut self, permits: usize) -> Self {
        self.cpu_render_sem = Arc::new(tokio::sync::Semaphore::new(permits.max(1)));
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

    /// Open a COG from `uri` via [`CogBlockStore`], hitting `CogStore::open_uri` directly
    /// when the store manages its own freshness-aware open cache, and caching parsed
    /// [`OpenedCog`] metadata in `cog_cache` for generic stores (`MemoryByteStore`,
    /// `FetchByteStore`).
    pub async fn open_cog(&self, uri: &str) -> Result<Arc<OpenedCog>, TilerError> {
        if self.store.caches_opened_cogs() {
            let id = self.next_cog_id.fetch_add(1, Ordering::Relaxed);
            return Ok(self.store.open_cog(uri, id).await?);
        }
        if let Some(hit) = self.cog_cache.get(uri) {
            return Ok(hit);
        }
        let id = self.next_cog_id.fetch_add(1, Ordering::Relaxed);
        let opened = self.store.open_cog(uri, id).await?;
        self.cog_cache.insert(uri.to_string(), Arc::clone(&opened));
        Ok(opened)
    }

    /// Clear the cached [`OpenedCog`] handle map (e.g. after underlying files are replaced
    /// or `POST /admin/clear-cache` bumps the store's invalidation epoch).
    pub fn clear_cog_cache(&self) {
        self.cog_cache.clear();
    }

    /// Evict only the cached handle, CRS model, and GPU slabs for a single invalidated URI/dataset (#1224).
    pub fn evict_cog_uri(&self, uri: &str, dataset_id: u64) {
        self.cog_cache.remove(uri);
        self.crs_cache.remove(&dataset_id);
        if let Some(gpu) = &self.gpu {
            gpu.slab_cache.evict_dataset(dataset_id);
            gpu.multi_slab_cache.evict_dataset(dataset_id);
        }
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

    /// Run a heavy synchronous CPU computation, offloading via `block_in_place` on native
    /// multi-threaded Tokio runtimes and running inline on `wasm32`.
    pub async fn run_heavy_cpu<R>(&self, f: impl FnOnce() -> R) -> R {
        block_in_place_if_multithread(true, f)
    }

    /// Returns the active GPU backend when the `gpu` feature is enabled and hardware initialized,
    /// or `None` on CPU-only builds / hosts without a usable GPU.
    #[inline]
    pub fn accelerated(&self) -> Option<&crate::gpu::GpuBackend> {
        self.gpu.as_deref()
    }

    /// Force `PolicyOverride::Always` on this context's GPU backend when exclusively owned.
    pub fn force_gpu_always(&mut self) {
        if let Some(gpu_arc) = self.gpu.as_mut()
            && let Some(gpu) = Arc::get_mut(gpu_arc)
        {
            gpu.set_policy_always();
        }
    }

    /// Synchronously clear all GPU VRAM slab caches.
    pub fn clear_gpu_caches(&self) {
        if let Some(gpu) = &self.gpu {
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
    }
}

#[cfg(test)]
mod cache_budget_tests {
    use super::*;
    use cogzilla_io::{BlockKey, MemoryByteStore};
    use cogzilla_raster::{AlignedF32Slab, BlockStats, DecodedBand};

    fn make_decoded_tile(floats: usize) -> Arc<DecodedTile> {
        Arc::new(DecodedTile {
            bands: vec![DecodedBand {
                data: AlignedF32Slab::filled(floats, 1.0).into(),
                width: 32,
                height: (floats / 32).max(1) as u32,
                stats: BlockStats {
                    all_nodata: false,
                    no_nodata: true,
                    min: 1.0,
                    max: 1.0,
                },
            }],
        })
    }

    #[test]
    fn cache_budgets_partition_total_exact_and_zero_safe() {
        assert_eq!(CacheBudgets::partition_total(0), CacheBudgets::ZERO);
        assert_eq!(CacheBudgets::ZERO.total_bytes(), 0);

        for total in [
            1usize,
            7,
            8,
            15,
            16,
            1024,
            1024 * 1024,
            16 * 1024 * 1024,
            64 * 1024 * 1024,
        ] {
            let b = CacheBudgets::partition_total(total);
            assert_eq!(
                b.total_bytes(),
                total as u64,
                "partition_total({total}) must sum exactly to total"
            );
        }

        let b64 = CacheBudgets::partition_total(64 * 1024 * 1024);
        assert_eq!(b64.block_cache_bytes, 32 * 1024 * 1024);
        assert_eq!(b64.raw_block_cache_bytes, 8 * 1024 * 1024);
        assert_eq!(b64.zarr_chunk_cache_bytes, 20 * 1024 * 1024);
        assert_eq!(b64.zarr_shard_cache_bytes, 4 * 1024 * 1024);
    }

    #[test]
    fn with_cache_budgets_sets_exact_limits_and_enforces_under_load() {
        let budgets = CacheBudgets {
            block_cache_bytes: 32 * 1024,      // 32 KiB (8 tiles of 4 KiB)
            raw_block_cache_bytes: 8 * 1024,   // 8 KiB
            zarr_chunk_cache_bytes: 20 * 1024, // 20 KiB
            zarr_shard_cache_bytes: 4 * 1024,  // 4 KiB
        };
        let ctx = TilerContext::with_cache_budgets(MemoryByteStore::new(), budgets);

        assert_eq!(ctx.block_cache.max_bytes(), budgets.block_cache_bytes);
        assert_eq!(ctx.raw_block_cache.max_bytes(), budgets.raw_block_cache_bytes);
        #[cfg(feature = "zarr")]
        {
            assert_eq!(
                ctx.zarr_caches.remote_chunks.max_bytes(),
                budgets.zarr_chunk_cache_bytes
            );
            assert_eq!(
                ctx.zarr_caches.shard_indexes.max_bytes(),
                budgets.zarr_shard_cache_bytes
            );
        }

        // Load decoded COG block cache well past its 32 KiB ceiling (32 × 4 KiB = 128 KiB).
        let tile = make_decoded_tile(1024); // 4096 bytes
        for i in 0..32u32 {
            let key = BlockKey {
                dataset_id: 1,
                ifd_idx: 0,
                tile_idx: i,
            };
            ctx.block_cache.complete(key, Arc::clone(&tile));
        }
        assert!(
            ctx.block_cache.current_bytes() > 0
                && ctx.block_cache.current_bytes() <= budgets.block_cache_bytes,
            "decoded block cache bytes {} exceeded ceiling {}",
            ctx.block_cache.current_bytes(),
            budgets.block_cache_bytes
        );

        // Load raw compressed COG block cache past its 8 KiB ceiling (32 × 1 KiB = 32 KiB).
        let raw_payload = Bytes::from(vec![0xABu8; 1024]);
        for i in 0..32u32 {
            let key = BlockKey {
                dataset_id: 1,
                ifd_idx: 0,
                tile_idx: i,
            };
            ctx.raw_block_cache
                .put(key, raw_payload.clone(), 8 * 1024);
        }
        assert!(
            ctx.raw_block_cache.current_bytes() > 0
                && ctx.raw_block_cache.current_bytes() <= budgets.raw_block_cache_bytes,
            "raw block cache bytes {} exceeded ceiling {}",
            ctx.raw_block_cache.current_bytes(),
            budgets.raw_block_cache_bytes
        );

        // Load Zarr remote chunk and shard index caches well past their ceilings.
        #[cfg(feature = "zarr")]
        {
            let chunk_payload = Bytes::from(vec![0xCDu8; 2 * 1024]);
            for i in 0..32u32 {
                ctx.zarr_caches
                    .remote_chunks
                    .put(Arc::from(format!("zarr://store/c/{i}")), chunk_payload.clone());
            }
            assert!(
                ctx.zarr_caches.remote_chunks.current_bytes() > 0
                    && ctx.zarr_caches.remote_chunks.current_bytes()
                        <= budgets.zarr_chunk_cache_bytes,
                "zarr chunk cache bytes {} exceeded ceiling {}",
                ctx.zarr_caches.remote_chunks.current_bytes(),
                budgets.zarr_chunk_cache_bytes
            );

            let shard_payload = Bytes::from(vec![0xEFu8; 512]);
            for i in 0..32u32 {
                ctx.zarr_caches.shard_indexes.put(
                    Arc::from(format!("zarr://store/s/{i}")),
                    shard_payload.clone(),
                    4096,
                );
            }
            assert!(
                ctx.zarr_caches.shard_indexes.current_bytes() > 0
                    && ctx.zarr_caches.shard_indexes.current_bytes()
                        <= budgets.zarr_shard_cache_bytes,
                "zarr shard index cache bytes {} exceeded ceiling {}",
                ctx.zarr_caches.shard_indexes.current_bytes(),
                budgets.zarr_shard_cache_bytes
            );
        }
    }

    #[test]
    fn with_cache_budgets_zero_retains_zero_bytes_across_all_four_caches() {
        let ctx = TilerContext::with_cache_budgets(MemoryByteStore::new(), CacheBudgets::ZERO);
        assert_eq!(ctx.block_cache.max_bytes(), 0);
        assert_eq!(ctx.raw_block_cache.max_bytes(), 0);

        let key = BlockKey {
            dataset_id: 1,
            ifd_idx: 0,
            tile_idx: 0,
        };
        ctx.block_cache.complete(key, make_decoded_tile(1024));
        ctx.raw_block_cache
            .put(key, Bytes::from(vec![1u8; 256]), 4096);
        assert_eq!(ctx.block_cache.current_bytes(), 0);
        assert_eq!(ctx.block_cache.exact_ready_bytes(), 0);
        assert_eq!(ctx.raw_block_cache.current_bytes(), 0);

        #[cfg(feature = "zarr")]
        {
            assert_eq!(ctx.zarr_caches.remote_chunks.max_bytes(), 0);
            assert_eq!(ctx.zarr_caches.shard_indexes.max_bytes(), 0);
            ctx.zarr_caches
                .remote_chunks
                .put(Arc::from("zarr://s/c/0"), Bytes::from(vec![2u8; 1024]));
            ctx.zarr_caches.shard_indexes.put(
                Arc::from("zarr://s/sh/0"),
                Bytes::from(vec![3u8; 256]),
                1024,
            );
            assert_eq!(ctx.zarr_caches.remote_chunks.current_bytes(), 0);
            assert_eq!(ctx.zarr_caches.shard_indexes.current_bytes(), 0);
        }
    }
}
