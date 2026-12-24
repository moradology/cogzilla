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
pub(crate) const REMOTE_CATALOG_CACHE_TTL: std::time::Duration = std::time::Duration::from_secs(60);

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
}

/// Bounded concurrent LRU cache of parsed catalog/STAC documents and their freshness validators.
///
/// Held per [`CatalogCaches`] (and standalone callers) so distinct [`TilerContext`] instances
/// are completely isolated, clearing the cache clears validators atomically, and inserts at
/// capacity evict only the least-recently-used entry.
#[cfg(any(feature = "stac", feature = "mosaic"))]
pub struct BoundedValidatedCache<V, const DEFAULT_CAP: usize> {
    lru: BoundedLruMap<String, CachedValidatedEntry<V>>,
}

#[cfg(any(feature = "stac", feature = "mosaic"))]
impl<V, const DEFAULT_CAP: usize> std::fmt::Debug for BoundedValidatedCache<V, DEFAULT_CAP> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BoundedValidatedCache")
            .field("len", &self.lru.len())
            .field("cap", &self.lru.cap)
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
            lru: BoundedLruMap::new(cap),
        }
    }

    #[inline]
    pub fn get(&self, key: &str) -> Option<Arc<V>> {
        self.lru.get_with(key, |entry| Arc::clone(&entry.value))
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
            let (value, validator, insert_id) = self.lru.get_with(key, |e| {
                (Arc::clone(&e.value), e.validator.clone(), e.insert_id)
            })?;
            if validator.as_ref().is_some_and(&mut is_fresh) {
                return Some(value);
            }
            if self.lru.remove_if(key, |e| e.insert_id == insert_id) {
                return None;
            }
        }
        None
    }

    fn insert_entry(
        &self,
        key: String,
        value: Arc<V>,
        #[cfg(not(target_arch = "wasm32"))] validator: Option<CacheValidator>,
    ) {
        self.lru.insert_with(key, |_ts| CachedValidatedEntry {
            value,
            #[cfg(not(target_arch = "wasm32"))]
            validator,
            #[cfg(not(target_arch = "wasm32"))]
            insert_id: _ts,
        });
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

    /// The fresh entry for `uri`, or the value `load` reads from it. A local file is stamped
    /// before the read, so an edit made during the read is seen by the next lookup.
    #[cfg(feature = "stac")]
    pub(crate) async fn get_or_load<E>(
        &self,
        uri: &str,
        load: impl Future<Output = Result<V, E>>,
    ) -> Result<Arc<V>, E> {
        #[cfg(not(target_arch = "wasm32"))]
        let hit = self.get_fresh(uri, uri);
        #[cfg(target_arch = "wasm32")]
        let hit = self.get(uri);
        if let Some(hit) = hit {
            return Ok(hit);
        }
        #[cfg(not(target_arch = "wasm32"))]
        let pre_stamp = local_file_stamp(uri);
        let value = Arc::new(load.await?);
        #[cfg(not(target_arch = "wasm32"))]
        self.insert_with_validator(
            uri.to_string(),
            Arc::clone(&value),
            CacheValidator::from_pre_stamp(pre_stamp),
        );
        #[cfg(target_arch = "wasm32")]
        self.insert(uri.to_string(), Arc::clone(&value));
        Ok(value)
    }

    pub fn remove(&self, key: &str) -> Option<Arc<V>> {
        self.lru.remove(key).map(|entry| entry.value)
    }

    pub fn clear(&self) {
        self.lru.clear();
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.lru.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.lru.len() == 0
    }

    #[inline]
    pub fn contains_key(&self, key: &str) -> bool {
        self.lru.contains_key(key)
    }

    #[cfg(all(test, feature = "native-io", not(target_arch = "wasm32")))]
    pub(crate) fn has_validator(&self, key: &str) -> bool {
        self.lru
            .get_with(key, |entry| entry.validator.is_some())
            .unwrap_or(false)
    }
}

struct BoundedLruEntry<V> {
    value: V,
    stamp: AtomicU64,
}

/// Bounded concurrent LRU map backed by [`SyncMap`].
///
/// Hot-path lookups update per-entry recency via an atomic relaxed `fetch_max` (no write lock on
/// `DashMap`), and inserts at capacity evict only the least-recently-used entry. `get` returns
/// a clone of the stored value, so store `Arc<T>` for shared heavyweight values. This is the
/// single LRU core also used by [`BoundedValidatedCache`].
pub(crate) struct BoundedLruMap<K: Eq + Hash, V> {
    map: SyncMap<K, BoundedLruEntry<V>>,
    clock: AtomicU64,
    cap: usize,
}

impl<K: Eq + Hash + Clone, V> BoundedLruMap<K, V> {
    pub(crate) fn new(cap: usize) -> Self {
        Self {
            map: SyncMap::new(),
            clock: AtomicU64::new(0),
            cap: cap.max(1),
        }
    }

    #[inline]
    fn tick(&self) -> u64 {
        self.clock.fetch_add(1, Ordering::Relaxed) + 1
    }

    /// Looks up `key`, bumps its recency, and maps the entry value through `f`.
    #[inline]
    pub(crate) fn get_with<Q, R>(&self, key: &Q, f: impl FnOnce(&V) -> R) -> Option<R>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.map.with_value(key, |entry| {
            entry.stamp.fetch_max(self.tick(), Ordering::Relaxed);
            f(&entry.value)
        })
    }

    #[inline]
    pub(crate) fn get<Q>(&self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
        V: Clone,
    {
        self.get_with(key, V::clone)
    }

    pub(crate) fn insert(&self, key: K, value: V) {
        self.insert_with(key, |_| value);
    }

    /// Inserts the value built from the entry's insertion timestamp (unique per insert),
    /// evicting least-recently-used entries first while at capacity and `key` is absent.
    pub(crate) fn insert_with(&self, key: K, make: impl FnOnce(u64) -> V) {
        while self.map.len() >= self.cap && !self.map.contains_key(&key) {
            let Some(oldest) = self
                .map
                .find_min_by_key(|v| v.stamp.load(Ordering::Relaxed))
            else {
                break;
            };
            self.map.remove(&oldest);
        }
        let ts = self.tick();
        self.map.insert(
            key,
            BoundedLruEntry {
                value: make(ts),
                stamp: AtomicU64::new(ts),
            },
        );
    }

    /// Removes `key` only if `pred` holds for the current entry value; returns whether removed.
    #[cfg(all(any(feature = "stac", feature = "mosaic"), not(target_arch = "wasm32")))]
    fn remove_if<Q>(&self, key: &Q, pred: impl FnOnce(&V) -> bool) -> bool
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.map.remove_if(key, |_, e| pred(&e.value)).is_some()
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

    #[cfg(any(test, feature = "stac", feature = "mosaic"))]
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
const MAX_VIEW_CACHE_ENTRIES: usize = 1024;

/// Key of a memoized override view: the parent `OpenedCog::id` plus canonical override bits.
#[derive(Clone, PartialEq, Eq, Hash)]
struct ViewKey {
    parent: u64,
    rpc: bool,
    nodata_overridden: bool,
    bits: Box<[u64]>,
}

impl ViewKey {
    fn nodata(parent: u64, nd: f64) -> Self {
        let canon = |v: f64| {
            if v.is_nan() {
                f64::NAN.to_bits()
            } else {
                v.to_bits()
            }
        };
        let i = cogzilla_raster::exact_i64_from_f64(nd);
        let u = cogzilla_raster::exact_u64_from_f64(nd);
        Self {
            parent,
            rpc: false,
            nodata_overridden: false,
            bits: Box::new([
                canon(nd),
                u64::from(i.is_some()),
                i.unwrap_or(0) as u64,
                u64::from(u.is_some()),
                u.unwrap_or(0),
            ]),
        }
    }

    #[cfg(feature = "writer")]
    fn mask(parent: u64, nodata_overridden: bool) -> Self {
        Self {
            parent,
            rpc: false,
            nodata_overridden,
            bits: Box::default(),
        }
    }

    fn rpc(parent: u64, nodata_overridden: bool, r: &cogzilla_tiff::RpcCoeffs) -> Self {
        let c = |v: f64| if v == 0.0 { 0 } else { v.to_bits() };
        let mut bits = vec![
            r.err_bias,
            r.err_rand,
            r.line_off,
            r.samp_off,
            r.lat_off,
            r.long_off,
            r.height_off,
            r.line_scale,
            r.samp_scale,
            r.lat_scale,
            r.long_scale,
            r.height_scale,
        ]
        .into_iter()
        .map(c)
        .collect::<Vec<_>>();
        for arr in [
            &r.line_num_coeff,
            &r.line_den_coeff,
            &r.samp_num_coeff,
            &r.samp_den_coeff,
        ] {
            bits.extend(arr.iter().copied().map(c));
        }
        bits.push(u64::from(r.pixel_is_area));
        Self {
            parent,
            rpc: true,
            nodata_overridden,
            bits: bits.into_boxed_slice(),
        }
    }
}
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
    #[cfg(all(
        feature = "parquet",
        feature = "mosaic",
        feature = "native-io",
        not(target_arch = "wasm32")
    ))]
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
        #[cfg(all(
            feature = "parquet",
            feature = "mosaic",
            feature = "native-io",
            not(target_arch = "wasm32")
        ))]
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
            #[cfg(all(
                feature = "parquet",
                feature = "mosaic",
                feature = "native-io",
                not(target_arch = "wasm32")
            ))]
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
        #[cfg(all(
            feature = "parquet",
            feature = "mosaic",
            feature = "native-io",
            not(target_arch = "wasm32")
        ))]
        self.geoparquet_cache.clear();
    }
}

/// Minimum estimated working-memory footprint before reserving from [`cogzilla_rt::WorkingMemoryBudget`].
///
/// Set to `8 MiB` so ordinary 256×256 and 512×512 map tiles (including 512² RGB fallback tiles
/// at `6 MiB` peak estimate) stay completely free of budget atomic traffic and can never be shed
/// by concurrent heavy `/bbox`, `/feature`, or `/statistics` bursts (#1755).
pub const WORKING_MEM_RESERVE_THRESHOLD: u64 = 8 * 1024 * 1024;

struct LeasedBytesOwner<T> {
    inner: T,
    _lease: cogzilla_rt::WorkingMemoryLease,
}

impl<T: AsRef<[u8]>> AsRef<[u8]> for LeasedBytesOwner<T> {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.inner.as_ref()
    }
}

/// Zero-copy wrapper attaching a [`cogzilla_rt::WorkingMemoryLease`] (shrunk to `bytes.len()`)
/// to a [`Bytes`] buffer so live memory stays charged until Hyper or downstream callers drop the
/// last clone (#1755).
pub fn attach_lease_to_bytes(bytes: Bytes, mut lease: cogzilla_rt::WorkingMemoryLease) -> Bytes {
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
    /// Monotonic epoch bumped on `clear_cog_cache` / `evict_cog_uri` / `evict_cog_by_uri` so an
    /// awaited cold open that raced an invalidation cannot overwrite a newer handle (#3358).
    cog_cache_epoch: std::sync::atomic::AtomicU64,
    cog_cache_publish_lock: std::sync::RwLock<()>,
    /// CRS models per dataset id, with the grid generation they were built under.
    crs_cache: BoundedLruMap<u64, (u64, Arc<CrsModel>)>,
    /// Memoized `with_nodata` / `with_rpc` views for stores that do not memoize them themselves
    /// (everything but `CogStore`), so a per-request override keeps one stable `cog.id` and the
    /// decoded-block and CRS caches keep hitting. Evicted with the parent in `evict_cog_data`.
    view_cache: BoundedLruMap<ViewKey, Arc<OpenedCog>>,
    /// Horizontal datum shift grids attached to COG CRS models by source EPSG (#789).
    shift_grids: Arc<crate::shift_grid::ShiftGridRegistry>,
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
    /// Bounded bulk-compute lane (sized via [`cogzilla_io::internal::heavy_lane_permits`]) so heavy
    /// analytics/zonal/bbox tasks (`run_heavy_cpu`) can never saturate all cores, head-of-line
    /// block interactive tile renders (`run_cpu_render`), or starve Tokio async worker threads.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    heavy_lane_sem: Arc<tokio::sync::Semaphore>,
    /// Bounded early-admission bulkhead for large bulk bbox exports (`w * h > 1024 * 1024`),
    /// independent of the transient working-memory ceiling so raising `COGZILLA_MAX_WORKING_MEM_MB`
    /// cannot flood CPU/GPU queues with unbounded concurrent 4K exports. `None` when disabled
    /// via `COGZILLA_MAX_BULK_EXPORTS=0`.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    bulk_export_sem: Option<Arc<tokio::sync::Semaphore>>,
    /// Shared transient working-memory budget (#1746).
    pub working_mem: Arc<cogzilla_rt::WorkingMemoryBudget>,
    pub(crate) working_mem_configured: bool,
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
tokio::task_local! {
    /// Set to `true` while executing inside an admitted outer bulk-export scope so nested
    /// sub-renders (such as `MosaicReader`'s 8-scene concurrent fan-out) inherit the outer
    /// request's single `BulkExportPermit` instead of re-acquiring one per scene.
    static IN_BULK_EXPORT_SCOPE: bool;
}

/// Whether the current task is executing inside an admitted outer bulk-export scope (#3403).
#[inline]
pub(crate) fn in_bulk_export_scope() -> bool {
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    {
        IN_BULK_EXPORT_SCOPE.try_with(|&v| v).unwrap_or(false)
    }
    #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
    {
        false
    }
}

/// Pixel-count cutoff above which a bbox render acquires a [`BulkExportPermit`] (`> 1024²`).
/// Keeps ordinary `1024×1024` `/preview` requests and `1024²` mosaics unthrottled while
/// bounding `2048²` PNG and `4096²` `.npy` exports independently of `COGZILLA_MAX_WORKING_MEM_MB`.
pub(crate) const BULK_EXPORT_PIXEL_THRESHOLD: u32 = 1024 * 1024;

/// Snapshot returned by [`TilerContext::cache_stats`].
#[derive(Debug, Clone, Copy)]
pub struct TilerCacheStats {
    pub block_cache_ready_bytes: usize,
    pub block_cache_hits: u64,
    pub block_cache_misses: u64,
    #[cfg(feature = "zarr")]
    pub zarr: crate::zarr::ZarrCacheStats,
}

/// RAII permit for an admitted bulk bbox export (`w * h > 1024 * 1024`).
#[derive(Debug)]
pub struct BulkExportPermit {
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    _permit: Option<tokio::sync::OwnedSemaphorePermit>,
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn default_bulk_export_permits() -> Option<usize> {
    let key = "COGZILLA_MAX_BULK_EXPORTS";
    if let Some(n) = parse_bulk_limit(key, std::env::var(key).ok().as_deref()) {
        return (n > 0).then(|| n.min(tokio::sync::Semaphore::MAX_PERMITS));
    }
    Some((default_cpu_render_permits() / 3).clamp(2, 4))
}

#[cfg(all(
    any(feature = "native-io", feature = "gpu"),
    not(target_arch = "wasm32")
))]
pub(crate) fn parse_bulk_limit(key: &str, raw: Option<&str>) -> Option<usize> {
    let raw = raw?;
    raw.trim().parse().inspect_err(|_| {
        eprintln!("cogzilla-tiler: warning: {key}={raw:?} ignored (expected a nonnegative integer, using default)");
    }).ok()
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

impl<S: CogBlockStore> TilerContext<S> {
    /// Create a new `TilerContext<S>` with a shared decoded and raw block-cache budget.
    #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
    pub fn new(store: S, cache_max_bytes: usize) -> Self {
        let (block_cache, raw_block_cache) = store.block_caches(cache_max_bytes);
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
    pub fn new_with_gpu(store: S, cache_max_bytes: usize, gpu: crate::gpu::GpuSlot) -> Self {
        let (block_cache, raw_block_cache) = store.block_caches(cache_max_bytes);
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
        let (block_cache, raw_block_cache) = store
            .native_caches()
            .unwrap_or((block_cache, raw_block_cache));
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        let (heavy_lane_sem, working_mem, working_mem_configured) =
            match store.native_execution_resources() {
                Some((sem, wm, configured)) => (sem, wm, configured),
                None => (
                    Arc::new(tokio::sync::Semaphore::new(
                        cogzilla_io::internal::heavy_lane_permits(default_cpu_render_permits()),
                    )),
                    Arc::new(cogzilla_rt::WorkingMemoryBudget::unlimited()),
                    false,
                ),
            };
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        let (working_mem, working_mem_configured) = (
            Arc::new(cogzilla_rt::WorkingMemoryBudget::unlimited()),
            false,
        );
        Self {
            store,
            block_cache,
            raw_block_cache,
            cog_cache: BoundedLruMap::new(MAX_COG_CACHE_ENTRIES),
            cog_cache_epoch: std::sync::atomic::AtomicU64::new(0),
            cog_cache_publish_lock: std::sync::RwLock::new(()),
            crs_cache: BoundedLruMap::new(MAX_CRS_CACHE_ENTRIES),
            view_cache: BoundedLruMap::new(MAX_VIEW_CACHE_ENTRIES),
            shift_grids: Arc::default(),
            auto_rescale_cache: Arc::new(crate::auto_rescale::AutoRescaleCache::new()),
            #[cfg(feature = "zarr")]
            #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
            zarr_caches: Arc::new(
                crate::zarr::ZarrCaches::new().with_working_mem(Arc::clone(&working_mem)),
            ),
            #[cfg(feature = "pmtiles")]
            pmtiles: {
                let state = crate::pmtiles::PmTilesState::new();
                *state.working_mem.write().unwrap_or_else(|e| e.into_inner()) =
                    Arc::clone(&working_mem);
                Arc::new(state)
            },
            stats: Arc::new(EngineStats::default()),
            gpu,
            #[cfg(any(feature = "stac", feature = "mosaic"))]
            catalog_caches: Arc::new(CatalogCaches::new()),
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            cpu_render_sem: Arc::new(tokio::sync::Semaphore::new(default_cpu_render_permits())),
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            heavy_lane_sem,
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            bulk_export_sem: default_bulk_export_permits()
                .map(|n| Arc::new(tokio::sync::Semaphore::new(n))),
            working_mem,
            working_mem_configured,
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
            ctx.zarr_caches = Arc::new(
                crate::zarr::ZarrCaches::with_split_budgets(
                    0,
                    decoded_cache_bytes as u64,
                    (decoded_cache_bytes as u64).min(MAX_SHARD_INDEX_BYTES),
                )
                .with_working_mem(Arc::clone(&ctx.working_mem)),
            );
        }
        ctx
    }

    /// Replace the Zarr and PMTiles byte caches with ones sized to the given total budgets
    /// (`0` disables that cache). Call before sharing the context; keeps the working-memory budget.
    #[allow(unused_variables, unused_mut)]
    pub fn with_zarr_pmtiles_cache_bytes(mut self, zarr_bytes: u64, pmtiles_bytes: u64) -> Self {
        #[cfg(feature = "zarr")]
        {
            #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
            let caches = crate::zarr::ZarrCaches::with_total_budget(zarr_bytes)
                .with_working_mem(Arc::clone(&self.working_mem));
            self.zarr_caches = Arc::new(caches);
        }
        #[cfg(feature = "pmtiles")]
        {
            let state = crate::pmtiles::PmTilesState::with_total_budget(pmtiles_bytes);
            *state.working_mem.write().unwrap_or_else(|e| e.into_inner()) =
                Arc::clone(&self.working_mem);
            self.pmtiles = Arc::new(state);
        }
        self
    }

    /// Use `grids` to bridge matching COG source datums to WGS84 (#789). Call before sharing.
    pub fn with_shift_grids(mut self, grids: Arc<crate::shift_grid::ShiftGridRegistry>) -> Self {
        self.shift_grids = grids;
        self
    }

    /// Fetch the network datum grid window `cog` needs before its CRS is built (#789). A no-op
    /// unless `COGZILLA_PROJ_NETWORK` configured a grid store; every path that opens a COG
    /// without [`Self::open_cog`] must call it.
    pub async fn prepare_grids(&self, cog: &OpenedCog) {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        if !self.shift_grids.is_empty() {
            self.shift_grids.prepare(cog).await;
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        let _ = cog;
    }

    /// Datum shift and geoid grids (#789).
    pub fn shift_grids(&self) -> &Arc<crate::shift_grid::ShiftGridRegistry> {
        &self.shift_grids
    }

    /// Attach a shared transient [`cogzilla_rt::WorkingMemoryBudget`] to this context (#1746).
    pub fn with_working_mem(mut self, budget: Arc<cogzilla_rt::WorkingMemoryBudget>) -> Self {
        #[cfg(feature = "zarr")]
        if let Some(zc) = Arc::get_mut(&mut self.zarr_caches) {
            zc.working_mem = Arc::clone(&budget);
        }
        #[cfg(feature = "pmtiles")]
        {
            *self
                .pmtiles
                .working_mem
                .write()
                .unwrap_or_else(|e| e.into_inner()) = budget.clone();
        }
        self.working_mem_configured = true;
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
            cogzilla_io::internal::heavy_lane_permits(total),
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
        let cog = self.open_cog_io_uncached_grids(uri).await?;
        // Fetch the datum grid window this dataset needs before its CRS is built (#789);
        // a no-op unless `COGZILLA_PROJ_NETWORK` configured a grid store.
        self.prepare_grids(&cog).await;
        Ok(cog)
    }

    async fn open_cog_io_uncached_grids(&self, uri: &str) -> Result<Arc<OpenedCog>, IoError> {
        if self.store.caches_opened_cogs() {
            let id = cogzilla_io::internal::next_dataset_id();
            return self.store.open_cog(uri, id).await;
        }
        let mut stale = false;
        while let Some(hit) = self.cog_cache.get(uri) {
            if self.store.cached_cog_is_current(&hit).await? {
                return Ok(hit);
            }
            // Another open may have replaced this handle while its probe was pending.
            let removed_stale = {
                let _publish_guard = self
                    .cog_cache_publish_lock
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if self
                    .cog_cache
                    .map
                    .remove_if(uri, |_, e| e.value.id == hit.id)
                    .is_some()
                {
                    self.cog_cache_epoch
                        .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                    true
                } else {
                    false
                }
            };
            if removed_stale {
                self.evict_cog_data(hit.id);
                stale = true;
                break;
            }
        }
        let open_epoch = self
            .cog_cache_epoch
            .load(std::sync::atomic::Ordering::Acquire);
        let id = cogzilla_io::internal::next_dataset_id();
        let opened = if stale {
            self.store.reopen_stale_cog(uri, id).await?
        } else {
            self.store.open_cog(uri, id).await?
        };
        {
            let _publish_guard = self
                .cog_cache_publish_lock
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if self
                .cog_cache_epoch
                .load(std::sync::atomic::Ordering::Acquire)
                == open_epoch
            {
                self.cog_cache.insert(uri.to_string(), Arc::clone(&opened));
            }
        }
        Ok(opened)
    }

    /// Clear the cached [`OpenedCog`] handle map (e.g. after underlying files are replaced
    /// or `POST /admin/clear-cache` bumps the store's invalidation epoch).
    pub fn clear_cog_cache(&self) {
        {
            let _publish_guard = self
                .cog_cache_publish_lock
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.cog_cache_epoch
                .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            self.cog_cache.clear();
        }
        let mut ids = Vec::new();
        self.view_cache.map.for_each(|_, e| ids.push(e.value.id));
        self.view_cache.clear();
        for id in ids {
            self.evict_cog_data_only(id);
        }
    }

    /// Resize the decoded COG block cache in place, evicting excess entries.
    pub fn set_block_cache_bytes(&self, bytes: usize) {
        self.block_cache.set_max_bytes(bytes);
    }

    /// Resize the Zarr decoded-chunk and shard-index caches in place without touching the raw
    /// remote-chunk cache or detaching in-flight raw reads. The shard-index cache follows the
    /// decoded budget, capped at 4 MiB.
    #[cfg(feature = "zarr")]
    pub fn set_zarr_decoded_cache_bytes(&self, decoded_bytes: usize) {
        const MAX_SHARD_INDEX_BYTES: u64 = 4 * 1024 * 1024;
        self.zarr_caches
            .decoded_chunks
            .set_max_bytes(decoded_bytes as u64);
        self.zarr_caches
            .shard_indexes
            .set_max_bytes((decoded_bytes as u64).min(MAX_SHARD_INDEX_BYTES));
    }

    /// Flush all Zarr refs, hierarchies, chunks, and shard indexes.
    #[cfg(feature = "zarr")]
    pub fn clear_zarr_caches(&self) {
        self.zarr_caches.clear();
    }

    /// Whether a Zarr hierarchy for `url` is currently cached.
    #[cfg(feature = "zarr")]
    pub fn has_zarr_hierarchy(&self, url: &str) -> bool {
        self.zarr_caches.hierarchies.contains(url)
    }

    /// Flush the decoded and raw block caches owned by this context.
    pub fn clear_block_caches(&self) {
        self.block_cache.clear();
        self.raw_block_cache.clear();
    }

    /// Flush the catalog document, Zarr, and PMTiles caches owned by this context.
    pub fn clear_dataset_caches(&self) {
        #[cfg(any(feature = "stac", feature = "mosaic"))]
        self.catalog_caches.clear();
        #[cfg(feature = "zarr")]
        self.clear_zarr_caches();
        #[cfg(feature = "pmtiles")]
        crate::pmtiles::clear_pmtiles_cache(&self.pmtiles);
    }

    /// Point-in-time cache occupancy and hit/miss counters.
    pub fn cache_stats(&self) -> TilerCacheStats {
        TilerCacheStats {
            block_cache_ready_bytes: self.block_cache.exact_ready_bytes(),
            block_cache_hits: self
                .block_cache
                .hits
                .load(std::sync::atomic::Ordering::Relaxed),
            block_cache_misses: self
                .block_cache
                .misses
                .load(std::sync::atomic::Ordering::Relaxed),
            #[cfg(feature = "zarr")]
            zarr: self.zarr_caches.stats(),
        }
    }

    /// Number of currently cached opened COG handles.
    #[inline]
    pub fn cog_cache_len(&self) -> usize {
        self.cog_cache.len()
    }

    /// Evict only the cached handle, CRS model, and GPU slabs for a single invalidated URI/dataset (#1224).
    pub fn evict_cog_uri(&self, uri: &str, dataset_id: u64) {
        let removed_source_id = {
            let _publish_guard = self
                .cog_cache_publish_lock
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.cog_cache_epoch
                .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            if let Some(cog) = self.cog_cache.remove(uri) {
                self.evict_views_of(cog.id);
                Some(cog.source_id)
            } else {
                None
            }
        };
        self.crs_cache.remove(&dataset_id);
        if let Some(gpu) = self.gpu.get() {
            gpu.slab_cache.evict_cog_dataset(dataset_id);
            gpu.multi_slab_cache.evict_cog_dataset(dataset_id);
            if let Some(src_id) = removed_source_id
                && src_id != dataset_id
            {
                gpu.slab_cache.evict_cog_dataset(src_id);
                gpu.multi_slab_cache.evict_cog_dataset(src_id);
            }
        }
    }

    /// Evict the cached [`OpenedCog`], its decoded and raw blocks, CRS model, and GPU slabs for `uri`.
    /// Returns `true` when an entry was removed.
    pub fn evict_cog_by_uri(&self, uri: &str) -> bool {
        let cog = {
            let _publish_guard = self
                .cog_cache_publish_lock
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.cog_cache_epoch
                .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            let Some(cog) = self.cog_cache.remove(uri) else {
                return false;
            };
            cog
        };
        self.evict_cog_data(cog.id);
        true
    }

    /// `CogBlockStore::with_nodata`, memoized per `(cog.id, nodata)` so repeated requests with
    /// the same override reuse one view id (and its cached blocks) on generic stores. Stores that
    /// memoize natively (`caches_opened_cogs`) are delegated to directly.
    pub fn with_nodata(&self, cog: &Arc<OpenedCog>, nodata: Option<f64>) -> Arc<OpenedCog> {
        let Some(nd) = nodata else {
            return Arc::clone(cog);
        };
        if self.store.caches_opened_cogs() {
            return self.store.with_nodata(cog, nodata);
        }
        let key = ViewKey::nodata(cog.id, nd);
        self.memoized_view(key, cog, |s| s.with_nodata(cog, nodata))
    }

    /// Resolve a floating-point `nodata` override into a distinct [`OpenedCog`] view while
    /// preserving any exact 64-bit integer nodata sentinel (`nodata_i64` / `nodata_u64`) already
    /// installed on `cog` via `with_nodata_exact` when `nd` is its narrowed `f64` counterpart.
    pub(crate) fn resolve_nodata_views(
        &self,
        cogs: &[Arc<OpenedCog>],
        nodata: Option<f64>,
    ) -> (Vec<Arc<OpenedCog>>, Option<f64>) {
        let Some(nd) = nodata else {
            return (cogs.to_vec(), None);
        };
        let mut all_exact = !cogs.is_empty();
        let resolved = cogs
            .iter()
            .map(|cog| {
                let exact = cog.has_nodata_override()
                    && cog.index.nodata_f64.is_some_and(|own| own == nd)
                    && (cog.index.nodata_i64.is_some() || cog.index.nodata_u64.is_some());
                if exact {
                    Arc::clone(cog)
                } else {
                    all_exact = false;
                    self.with_nodata(cog, Some(nd))
                }
            })
            .collect();
        // When every COG already carries an exact 64-bit integer nodata view matching `nd`,
        // clear the narrowed `f64` override so downstream samplers do not mask adjacent integers
        // above 2^53.
        (resolved, if all_exact { None } else { Some(nd) })
    }

    /// Borrowed counterpart for the point API, which accepts an OpenedCog without its Arc.
    pub(crate) fn point_nodata_view(&self, cog: &OpenedCog, nd: f64) -> Option<Arc<OpenedCog>> {
        let key = ViewKey::nodata(cog.id, nd);
        if let Some(hit) = self.view_cache.get(&key) {
            return Some(hit);
        }
        let view = Arc::new(cog.nodata_view(nd, None, None)?);
        self.view_cache.insert(key, Arc::clone(&view));
        Some(view)
    }

    /// [`OpenedCog::mask_view`], memoized per `cog.id`.
    #[cfg(feature = "writer")]
    pub(crate) fn mask_view(&self, cog: &OpenedCog) -> Option<Arc<OpenedCog>> {
        let key = ViewKey::mask(cog.id, cog.has_nodata_override());
        if let Some(hit) = self.view_cache.get(&key) {
            return Some(hit);
        }
        let view = Arc::new(cog.mask_view()?);
        self.view_cache.insert(key, Arc::clone(&view));
        Some(view)
    }

    /// `CogBlockStore::with_rpc`, memoized per `(cog.id, rpc)`; see [`Self::with_nodata`].
    pub fn with_rpc(&self, cog: &Arc<OpenedCog>, rpc: cogzilla_tiff::RpcCoeffs) -> Arc<OpenedCog> {
        if self.store.caches_opened_cogs() {
            return self.store.with_rpc(cog, rpc);
        }
        let key = ViewKey::rpc(cog.id, cog.has_nodata_override(), &rpc);
        self.memoized_view(key, cog, |s| s.with_rpc(cog, rpc))
    }

    fn memoized_view(
        &self,
        key: ViewKey,
        cog: &Arc<OpenedCog>,
        make: impl FnOnce(&S) -> Arc<OpenedCog>,
    ) -> Arc<OpenedCog> {
        if let Some(hit) = self.view_cache.get(&key) {
            return hit;
        }
        let view = make(&self.store);
        // Identity results (override matches the file / invalid RPC) need no memo entry.
        if Arc::ptr_eq(&view, cog) {
            return view;
        }
        self.view_cache.insert(key, Arc::clone(&view));
        view
    }

    /// Drop every memoized view derived from parent `id`, evicting each view's cached data.
    fn evict_views_of(&self, id: u64) {
        let mut keys = Vec::new();
        self.view_cache.map.for_each(|k, _| {
            if k.parent == id {
                keys.push(k.clone());
            }
        });
        for k in keys {
            if let Some(view) = self.view_cache.remove(&k) {
                self.evict_cog_data_only(view.id);
            }
        }
    }

    fn evict_cog_data(&self, id: u64) {
        self.evict_views_of(id);
        self.evict_cog_data_only(id);
    }

    fn evict_cog_data_only(&self, id: u64) {
        self.shift_grids.forget(id);
        self.block_cache.evict_dataset(id);
        self.raw_block_cache.evict_dataset(id);
        self.crs_cache.remove(&id);
        if let Some(gpu) = self.gpu.get() {
            gpu.slab_cache.evict_dataset(id);
            gpu.multi_slab_cache.evict_dataset(id);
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
            .get_blocks(
                &self.block_cache,
                &self.raw_block_cache,
                cog,
                ifd_idx,
                tile_indices,
            )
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
            .get_raw_block(
                &self.raw_block_cache,
                cog,
                ifd_idx,
                tile_idx,
                offset,
                byte_len,
            )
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

    /// Reserve what an exact last-band sample of `bands` over `pixels` holds at once: coordinate
    /// maps, typed samples, encoded planes and scores. Bulk grids also take an export permit.
    #[cfg(feature = "mosaic")]
    pub(crate) fn reserve_exact_sampling(
        &self,
        pixels: usize,
        bands: usize,
    ) -> Result<
        (
            Option<cogzilla_rt::WorkingMemoryLease>,
            Option<BulkExportPermit>,
        ),
        TilerError,
    > {
        let bytes = pixels.saturating_mul(
            2 * size_of::<f64>()
                + bands.saturating_mul(size_of::<Option<u64>>() + size_of::<f64>())
                + size_of::<Option<cogzilla_kernel::pixel_selection::LastBandScore>>(),
        ) as u64;
        let bulk = (pixels > BULK_EXPORT_PIXEL_THRESHOLD as usize)
            .then(|| self.try_acquire_bulk_export_permit(bytes))
            .transpose()?;
        let lease = (bytes > WORKING_MEM_RESERVE_THRESHOLD)
            .then(|| {
                self.working_mem
                    .try_acquire_at(cogzilla_rt::WorkingMemorySite::BboxRender, bytes)
            })
            .transpose()?;
        Ok((lease, bulk))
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
                    TilerError::Work(cogzilla_rt::WorkError::Busy {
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
    /// [`cogzilla_io::internal::heavy_lane_permits`], gated by the unified `cpu_render_sem`), offloading via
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

    /// Run owned heavy work with admission permits held by the worker until it exits.
    pub async fn run_heavy_cpu_owned<R: cogzilla_io::MaybeSend + 'static>(
        &self,
        f: impl FnOnce(&cogzilla_rt::work::CancelProbe) -> Result<R, TilerError>
        + cogzilla_io::MaybeSend
        + 'static,
    ) -> Result<R, TilerError> {
        let probe = crate::work::current_cancel_probe();
        probe.check()?;
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            let heavy = self
                .heavy_lane_sem
                .clone()
                .acquire_owned()
                .await
                .map_err(|err| IoError::Fs(std::io::Error::other(err)))?;
            let cpu = self
                .cpu_render_sem
                .clone()
                .acquire_owned()
                .await
                .map_err(|err| IoError::Fs(std::io::Error::other(err)))?;
            let job = move || {
                let _permits = (heavy, cpu);
                probe.check()?;
                let result = f(&probe)?;
                probe.check()?;
                Ok(result)
            };
            let Ok(runtime) = tokio::runtime::Handle::try_current() else {
                return job();
            };
            runtime.spawn_blocking(job).await.map_err(|err| {
                if err.is_panic() {
                    std::panic::resume_unwind(err.into_panic());
                }
                IoError::Fs(std::io::Error::other(err))
            })?
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            f(&probe)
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
        self.gpu
            .wait_unless_stalled(crate::gpu::DEFAULT_GPU_INIT_TIMEOUT);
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
        if !cog.index.is_georeferenced() {
            let msg = if cog.index.has_unusable_rpc() {
                "dataset has no supported georeferencing (invalid or singular RPC coefficients and missing GeoTransform/GCPs); geographic operations require a valid georeferenced raster"
            } else {
                "dataset has no georeferencing (missing GeoTransform/GCPs; no valid RPCs); geographic operations require a valid georeferenced raster"
            };
            return Err(TilerError::BadRequest(msg.into()));
        }
        // A grid-file change makes models built from the old file stale.
        let generation = self.shift_grids.generation();
        if let Some((g, c)) = self.crs_cache.get(&cog.id)
            && g == generation
        {
            return Ok(c);
        }
        let mut cache_as = Some(generation);
        let crs = Arc::new(
            if !cog.index.has_geo_transform() && cog.index.rpc.is_some() {
                CrsModel::WGS84
            } else {
                let gk = &cog.index.geo_keys;
                let model = CrsModel::from_geokeys(gk)?;
                if self.shift_grids.is_empty() {
                    model
                } else {
                    // A model built before its network grid arrived must not stick (#789).
                    let own_datum = crate::shift_grid::own_datum_model(&model);
                    let footprint =
                        crate::shift_grid::dataset_lonlat_box(&cog.index, &own_datum, 0.0);
                    let (model, generation) = self
                        .shift_grids
                        .attach_prepared(model, gk, cog.id, footprint)?;
                    cache_as = generation;
                    model
                }
            },
        );
        if let Some(g) = cache_as {
            self.crs_cache.insert(cog.id, (g, Arc::clone(&crs)));
        }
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
        Ok(cog.cached_wgs84_bounds(|| crate::geo::ifd_wgs84_bounds(&crs, full)))
    }
}

#[cfg(all(test, feature = "native-io", not(target_arch = "wasm32")))]
mod runtime_tests;
