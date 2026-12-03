//! Opened PMTiles archive cache, leaf directory LRU, decoded tile LRU, and freshness validation.

use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use bytes::Bytes;
use cogzilla_codec::{DecodedBand, DecodedTile};
use cogzilla_io::{
    ByteBudget, CogSource, EvictTarget, IoError, RangeResponse, RemoteValidator,
    SingleflightLruCache,
};
use cogzilla_pmtiles::{DirEntry, MAX_METADATA_BYTES, PmTilesHeader, PmTilesMetadata};
use dashmap::DashMap;

use super::{PmTilesState, map_pmtiles_err};
use crate::block_store::CogBlockStore;
use crate::error::TilerError;

#[cfg(unix)]
pub(crate) fn file_inode(meta: &std::fs::Metadata) -> u64 {
    use std::os::unix::fs::MetadataExt;
    meta.ino()
}

#[cfg(not(unix))]
pub(crate) fn file_inode(_meta: &std::fs::Metadata) -> u64 {
    0
}

#[derive(Debug)]
pub enum PmTilesFreshness {
    Local {
        path: PathBuf,
        len: u64,
        mtime: Option<std::time::SystemTime>,
        inode: u64,
    },
    /// Backwards-compatible variant for remote backends carrying an `ETag` / `Last-Modified`
    /// validator that can be revalidated after `remote_cache_ttl()` elapses.
    /// Equivalent in freshness behavior to [`Self::Revalidatable`].
    Remote {
        validator: RemoteValidator,
        opened_at: Instant,
        last_checked_ms: AtomicU64,
        revalidate_lock: tokio::sync::Mutex<()>,
    },
    /// Backwards-compatible variant for immutable cloud/object-store backends that never
    /// require revalidation. Equivalent in freshness behavior to [`Self::Immutable`].
    Cloud,
    /// Native remote or generic `ByteStore` backend carrying an `ETag` / `Last-Modified`
    /// validator that can be revalidated after `remote_cache_ttl()` elapses.
    Revalidatable {
        validator: RemoteValidator,
        opened_at: Instant,
        last_checked_ms: AtomicU64,
        revalidate_lock: tokio::sync::Mutex<()>,
    },
    /// Generic `ByteStore` or remote backend without validators: reused only within
    /// `remote_cache_ttl()` and evicted/reopened once the TTL is zero or expired.
    Unversioned {
        opened_at: Instant,
    },
    /// Explicitly immutable backend that never requires revalidation.
    Immutable,
}

/// Type-erased byte-range reader backing an [`OpenedPmTiles`] opened from a generic [`cogzilla_io::ByteStore`].
pub trait PmTilesRangeReader: Send + Sync + 'static {
    fn fetch_range_validated<'a>(
        &'a self,
        start: u64,
        end: u64,
        validator: Option<&'a RemoteValidator>,
    ) -> Pin<Box<dyn Future<Output = Result<RangeResponse, IoError>> + Send + 'a>>;

    /// Revalidate a pinned [`RemoteValidator`] against the underlying store.
    ///
    /// Returns `Ok(true)` when the store confirms the validator still matches, `Ok(false)` when
    /// the object changed (`SourceChanged`) or stopped returning a matching validator, and
    /// `Err(_)` on transport/not-found failures.
    fn revalidate<'a>(
        &'a self,
        validator: &'a RemoteValidator,
    ) -> Pin<Box<dyn Future<Output = Result<bool, IoError>> + Send + 'a>> {
        let fut = self.fetch_range_validated(0, 1, Some(validator));
        Box::pin(async move {
            match fut.await {
                Ok(resp) => {
                    let etag_ok = validator
                        .etag
                        .as_ref()
                        .is_none_or(|exp| resp.etag.as_ref() == Some(exp));
                    let lm_ok = validator
                        .last_modified
                        .as_ref()
                        .is_none_or(|exp| resp.last_modified.as_ref() == Some(exp));
                    Ok(validator.is_present() && etag_ok && lm_ok)
                }
                Err(e) if matches!(e.root(), IoError::SourceChanged { .. }) => Ok(false),
                Err(e) => Err(e),
            }
        })
    }
}

/// Backing byte-range source for an [`OpenedPmTiles`].
///
/// Native `CogStore` opens preserve zero-overhead [`CogSource`] mmap slices and HTTP ETag
/// revalidation; generic [`cogzilla_io::ByteStore`] implementations (such as `MemoryByteStore`)
/// use the type-erased [`PmTilesRangeReader`] variant.
pub enum PmTilesBackend {
    Native(CogSource),
    Generic(Arc<dyn PmTilesRangeReader>),
}

impl std::fmt::Debug for PmTilesBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Native(_) => f.write_str("PmTilesBackend::Native(..)"),
            Self::Generic(_) => f.write_str("PmTilesBackend::Generic(..)"),
        }
    }
}

impl PmTilesBackend {
    pub async fn fetch_range_with_meta(
        &self,
        start: u64,
        end: u64,
        validator: Option<&RemoteValidator>,
    ) -> Result<RangeResponse, IoError> {
        match self {
            Self::Native(src) => src.fetch_range_with_meta(start, end, validator).await,
            Self::Generic(reader) => reader.fetch_range_validated(start, end, validator).await,
        }
    }

    pub async fn revalidate_remote(&self, validator: &RemoteValidator) -> Result<bool, IoError> {
        match self {
            Self::Native(src) => src.revalidate_remote(validator).await,
            Self::Generic(reader) => reader.revalidate(validator).await,
        }
    }
}

pub struct OpenedPmTiles {
    /// Owning [`cogzilla_io::ByteStore::store_id`] so distinct stores/contexts never share
    /// each other's HTTP client, credentials, limiter, metrics, or cached private payloads.
    pub store_id: u64,
    pub url: String,
    pub backend: PmTilesBackend,
    pub header: PmTilesHeader,
    pub root_dir: Vec<DirEntry>,
    pub metadata: tokio::sync::OnceCell<Arc<PmTilesMetadata>>,
    pub validator: String,
    pub remote_validator: Option<RemoteValidator>,
    pub freshness: PmTilesFreshness,
    pub last_used: AtomicU64,
}

impl std::fmt::Debug for OpenedPmTiles {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenedPmTiles")
            .field("store_id", &self.store_id)
            .field("url", &self.url)
            .field("header", &self.header)
            .field("root_dir_len", &self.root_dir.len())
            .field("validator", &self.validator)
            .finish_non_exhaustive()
    }
}

impl OpenedPmTiles {
    pub async fn fetch_range(
        &self,
        pmtiles: &PmTilesState,
        start: u64,
        end: u64,
    ) -> Result<Bytes, IoError> {
        match self
            .backend
            .fetch_range_with_meta(start, end, self.remote_validator.as_ref())
            .await
        {
            Ok(resp) => Ok(resp.bytes),
            Err(e) => {
                if matches!(e.root(), IoError::SourceChanged { .. }) {
                    pmtiles
                        .archive_cache
                        .remove_if_same(self.store_id, &self.url, self);
                }
                Err(e)
            }
        }
    }

    pub async fn metadata(&self, pmtiles: &PmTilesState) -> Result<Arc<PmTilesMetadata>, TilerError> {
        let meta = self
            .metadata
            .get_or_try_init(|| async {
                let len = self.header.json_metadata_bytes;
                if len == 0 {
                    return Ok(Arc::new(PmTilesMetadata::default()));
                }
                if len > MAX_METADATA_BYTES as u64 {
                    return Err(TilerError::BadRequest(format!(
                        "PMTiles metadata size {} exceeds {MAX_METADATA_BYTES} byte limit",
                        len
                    )));
                }
                let start = self.header.json_metadata_offset;
                let end = start.saturating_add(len);
                let raw = self.fetch_range(pmtiles, start, end).await?;
                if (raw.len() as u64) < len {
                    return Err(TilerError::BadGateway(format!(
                        "PMTiles metadata truncated: expected {len} bytes, got {}",
                        raw.len()
                    )));
                }
                let parsed = PmTilesMetadata::from_compressed(
                    &raw[..len as usize],
                    self.header.internal_compression,
                )
                .map_err(map_pmtiles_err)?;
                Ok(Arc::new(parsed))
            })
            .await?;
        Ok(Arc::clone(meta))
    }
}

pub struct PmTilesArchiveCache {
    pub map: DashMap<String, Arc<OpenedPmTiles>, ahash::RandomState>,
    inflight: DashMap<String, Arc<tokio::sync::Mutex<()>>, ahash::RandomState>,
    pub(crate) budget: ByteBudget,
}

impl std::fmt::Debug for PmTilesArchiveCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PmTilesArchiveCache")
            .field("len", &self.map.len())
            .finish_non_exhaustive()
    }
}

impl Default for PmTilesArchiveCache {
    fn default() -> Self {
        Self::new()
    }
}

pub(crate) fn archive_cache_key(store_id: u64, url: &str) -> String {
    format!("{store_id}\0{url}")
}

impl PmTilesArchiveCache {
    pub fn new() -> Self {
        Self {
            map: DashMap::with_hasher(ahash::RandomState::new()),
            inflight: DashMap::with_hasher(ahash::RandomState::new()),
            budget: ByteBudget::new(1024),
        }
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub fn clear(&self) {
        self.map.clear();
        self.inflight.clear();
    }

    pub(crate) fn get_entry(&self, store_id: u64, url: &str) -> Option<Arc<OpenedPmTiles>> {
        let key = archive_cache_key(store_id, url);
        self.map.get(&key).map(|e| Arc::clone(e.value()))
    }

    pub fn remove_entry(&self, store_id: u64, url: &str) {
        let key = archive_cache_key(store_id, url);
        self.map.remove(&key);
    }

    /// Remove the cached entry for `(store_id, url)` only if it is the exact same
    /// [`OpenedPmTiles`] instance as `expected` (by pointer identity).
    ///
    /// Prevents a late `SourceChanged` or stale freshness eviction for an older archive
    /// instance `A` from removing a newer instance `B` that another request already installed.
    pub fn remove_if_same(&self, store_id: u64, url: &str, expected: &OpenedPmTiles) -> bool {
        let key = archive_cache_key(store_id, url);
        let expected_ptr: *const OpenedPmTiles = expected;
        self.map
            .remove_if(&key, |_, v| std::ptr::eq(Arc::as_ptr(v), expected_ptr))
            .is_some()
    }

    pub(crate) fn acquire_lock(&self, store_id: u64, url: &str) -> Arc<tokio::sync::Mutex<()>> {
        self.inflight
            .entry(archive_cache_key(store_id, url))
            .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(())))
            .clone()
    }

    pub(crate) fn release_lock(
        &self,
        store_id: u64,
        url: &str,
        lock: &Arc<tokio::sync::Mutex<()>>,
    ) {
        let key = archive_cache_key(store_id, url);
        self.inflight
            .remove_if(&key, |_, v| Arc::ptr_eq(v, lock) && Arc::strong_count(v) <= 2);
    }

    pub(crate) fn touch(&self, entry: &OpenedPmTiles) {
        entry.last_used.store(self.budget.touch(), Ordering::Relaxed);
    }

    pub(crate) fn insert_and_evict(
        &self,
        key: String,
        entry: Arc<OpenedPmTiles>,
        max_entries: usize,
    ) {
        self.map.insert(key, entry);
        let limit = max_entries.max(1) as u64;
        if (self.map.len() as u64) > limit {
            self.budget.evict_to_limit(self, limit);
        }
    }
}

impl EvictTarget for PmTilesArchiveCache {
    type Key = String;

    fn current_usage(&self) -> Option<u64> {
        Some(self.map.len() as u64)
    }

    fn candidates(&self) -> Vec<(u64, Self::Key)> {
        self.map
            .iter()
            .map(|e| (e.value().last_used.load(Ordering::Relaxed), e.key().clone()))
            .collect()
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

pub struct PmTilesLeafDirCache {
    inner: SingleflightLruCache<Arc<Vec<DirEntry>>>,
}

impl std::fmt::Debug for PmTilesLeafDirCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PmTilesLeafDirCache")
            .field("current_bytes", &self.inner.current_bytes())
            .finish_non_exhaustive()
    }
}

impl PmTilesLeafDirCache {
    pub fn new(max_bytes: u64) -> Self {
        Self {
            inner: SingleflightLruCache::new(max_bytes),
        }
    }

    pub fn current_bytes(&self) -> u64 {
        self.inner.current_bytes()
    }

    pub fn get(&self, key: &str) -> Option<Arc<Vec<DirEntry>>> {
        self.inner.get(key)
    }

    pub fn put(&self, key: Arc<str>, entries: Arc<Vec<DirEntry>>) {
        let bytes = (entries.len() * std::mem::size_of::<DirEntry>() + key.len() + 64) as u64;
        self.inner.put(key, entries, bytes);
    }

    pub async fn get_or_fetch<F, Fut>(
        &self,
        key: &str,
        fetch: F,
    ) -> Result<Arc<Vec<DirEntry>>, TilerError>
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = Result<Arc<Vec<DirEntry>>, TilerError>>,
    {
        self.inner
            .get_or_try_fetch(
                key,
                |k, entries| {
                    (entries.len() * std::mem::size_of::<DirEntry>() + k.len() + 64) as u64
                },
                fetch,
            )
            .await
    }

    pub fn clear(&self) {
        self.inner.clear();
    }
}

#[derive(Debug, Clone)]
pub enum CachedDecodedTile {
    Elevation(Arc<DecodedBand>),
    Raster(Arc<DecodedTile>),
}

impl CachedDecodedTile {
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Elevation(b) => b.data.byte_len(),
            Self::Raster(t) => t.bands.iter().map(|b| b.data.byte_len()).sum(),
        }
    }
}

pub struct PmTilesDecodedTileCache {
    inner: SingleflightLruCache<Option<CachedDecodedTile>>,
}

impl std::fmt::Debug for PmTilesDecodedTileCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PmTilesDecodedTileCache")
            .field("current_bytes", &self.inner.current_bytes())
            .finish_non_exhaustive()
    }
}

impl PmTilesDecodedTileCache {
    pub fn new(max_bytes: u64) -> Self {
        Self {
            inner: SingleflightLruCache::new(max_bytes),
        }
    }

    pub fn current_bytes(&self) -> u64 {
        self.inner.current_bytes()
    }

    pub fn get(&self, key: &str) -> Option<Option<CachedDecodedTile>> {
        self.inner.get(key)
    }

    pub fn put(&self, key: Arc<str>, tile: Option<CachedDecodedTile>) {
        let bytes = (tile.as_ref().map_or(0, CachedDecodedTile::byte_len) + key.len() + 64) as u64;
        self.inner.put(key, tile, bytes);
    }

    pub async fn get_or_decode<F, Fut>(
        &self,
        key: &str,
        decode: F,
    ) -> Result<Option<CachedDecodedTile>, TilerError>
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = Result<Option<CachedDecodedTile>, TilerError>>,
    {
        self.inner
            .get_or_try_fetch(
                key,
                |k, tile| {
                    (tile.as_ref().map_or(0, CachedDecodedTile::byte_len) + k.len() + 64) as u64
                },
                decode,
            )
            .await
    }

    pub fn clear(&self) {
        self.inner.clear();
    }
}

pub async fn is_cached_archive_fresh<S: CogBlockStore>(
    io: &S,
    pmtiles: &PmTilesState,
    entry: &OpenedPmTiles,
) -> Result<bool, TilerError> {
    match &entry.freshness {
        PmTilesFreshness::Local {
            path,
            len,
            mtime,
            inode,
        } => {
            let meta = match std::fs::metadata(path) {
                Ok(m) => m,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    pmtiles
                        .archive_cache
                        .remove_if_same(entry.store_id, &entry.url, entry);
                    return Err(TilerError::NotFound(entry.url.clone()));
                }
                Err(e) => return Err(TilerError::Io(IoError::Fs(e))),
            };
            let unchanged = meta.len() == *len
                && meta.modified().ok() == *mtime
                && file_inode(&meta) == *inode;
            if !unchanged {
                pmtiles
                    .archive_cache
                    .remove_if_same(entry.store_id, &entry.url, entry);
            }
            Ok(unchanged)
        }
        PmTilesFreshness::Remote {
            validator,
            opened_at,
            last_checked_ms,
            revalidate_lock,
        }
        | PmTilesFreshness::Revalidatable {
            validator,
            opened_at,
            last_checked_ms,
            revalidate_lock,
        } => {
            let ttl = io.remote_cache_ttl();
            let elapsed_ms = opened_at.elapsed().as_millis() as u64;
            if ttl > Duration::ZERO
                && elapsed_ms.saturating_sub(last_checked_ms.load(Ordering::Relaxed))
                    < (ttl.as_millis() as u64)
            {
                return Ok(true);
            }
            let _guard = revalidate_lock.lock().await;
            let elapsed_ms = opened_at.elapsed().as_millis() as u64;
            if ttl > Duration::ZERO
                && elapsed_ms.saturating_sub(last_checked_ms.load(Ordering::Relaxed))
                    < (ttl.as_millis() as u64)
            {
                return Ok(true);
            }
            if validator.etag.is_none() && validator.last_modified.is_none() {
                pmtiles
                    .archive_cache
                    .remove_if_same(entry.store_id, &entry.url, entry);
                return Ok(false);
            }
            match entry.backend.revalidate_remote(validator).await {
                Ok(true) => {
                    last_checked_ms.store(opened_at.elapsed().as_millis() as u64, Ordering::Relaxed);
                    Ok(true)
                }
                Ok(false) => {
                    pmtiles
                        .archive_cache
                        .remove_if_same(entry.store_id, &entry.url, entry);
                    Ok(false)
                }
                Err(e) => {
                    pmtiles
                        .archive_cache
                        .remove_if_same(entry.store_id, &entry.url, entry);
                    Err(TilerError::Io(e))
                }
            }
        }
        PmTilesFreshness::Unversioned { opened_at } => {
            let ttl = io.remote_cache_ttl();
            if ttl > Duration::ZERO && opened_at.elapsed() < ttl {
                return Ok(true);
            }
            pmtiles
                .archive_cache
                .remove_if_same(entry.store_id, &entry.url, entry);
            Ok(false)
        }
        PmTilesFreshness::Cloud | PmTilesFreshness::Immutable => Ok(true),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_codec::{AlignedF32Slab, BandData, BlockStats};
    use cogzilla_pmtiles::{Compression, TileType};

    struct DummyRangeReader;

    impl PmTilesRangeReader for DummyRangeReader {
        fn fetch_range_validated<'a>(
            &'a self,
            _start: u64,
            _end: u64,
            _validator: Option<&'a RemoteValidator>,
        ) -> Pin<Box<dyn Future<Output = Result<RangeResponse, IoError>> + Send + 'a>> {
            Box::pin(async { Err(IoError::Transport("dummy".into())) })
        }
    }

    fn dummy_header() -> PmTilesHeader {
        PmTilesHeader {
            root_dir_offset: 127,
            root_dir_bytes: 0,
            json_metadata_offset: 0,
            json_metadata_bytes: 0,
            leaf_dirs_offset: 0,
            leaf_dirs_bytes: 0,
            tile_data_offset: 127,
            tile_data_bytes: 0,
            addressed_tiles_count: 0,
            tile_entries_count: 0,
            tile_contents_count: 0,
            clustered: true,
            internal_compression: Compression::None,
            tile_compression: Compression::None,
            tile_type: TileType::Png,
            min_zoom: 0,
            max_zoom: 0,
            min_lon_e7: -180_0000000,
            min_lat_e7: -85_0000000,
            max_lon_e7: 180_0000000,
            max_lat_e7: 85_0000000,
            center_zoom: 0,
            center_lon_e7: 0,
            center_lat_e7: 0,
        }
    }

    fn dummy_opened(store_id: u64, url: &str, stamp: u64) -> Arc<OpenedPmTiles> {
        Arc::new(OpenedPmTiles {
            store_id,
            url: url.to_string(),
            backend: PmTilesBackend::Generic(Arc::new(DummyRangeReader)),
            header: dummy_header(),
            root_dir: Vec::new(),
            metadata: tokio::sync::OnceCell::new(),
            validator: "v1".to_string(),
            remote_validator: None,
            freshness: PmTilesFreshness::Immutable,
            last_used: AtomicU64::new(stamp),
        })
    }

    #[test]
    fn archive_cache_evicts_cold_entries_and_preserves_hot_entries() {
        let cache = PmTilesArchiveCache::new();
        let max_entries = 4usize;

        for url in ["a.pmtiles", "b.pmtiles", "c.pmtiles", "d.pmtiles"] {
            let stamp = cache.budget.touch();
            cache.insert_and_evict(
                archive_cache_key(1, url),
                dummy_opened(1, url, stamp),
                max_entries,
            );
        }
        assert_eq!(cache.len(), max_entries);

        // Touch a.pmtiles so b.pmtiles becomes the coldest entry.
        let entry_a = cache.get_entry(1, "a.pmtiles").expect("a.pmtiles present");
        cache.touch(&entry_a);

        // Insert past capacity: only cold b.pmtiles is evicted; hot a.pmtiles survives.
        let stamp_e = cache.budget.touch();
        cache.insert_and_evict(
            archive_cache_key(1, "e.pmtiles"),
            dummy_opened(1, "e.pmtiles", stamp_e),
            max_entries,
        );
        assert_eq!(cache.len(), max_entries);
        assert!(cache.get_entry(1, "b.pmtiles").is_none());
        assert!(cache.get_entry(1, "a.pmtiles").is_some());
        assert!(cache.get_entry(1, "c.pmtiles").is_some());
        assert!(cache.get_entry(1, "d.pmtiles").is_some());
        assert!(cache.get_entry(1, "e.pmtiles").is_some());

        cache.clear();
        assert_eq!(cache.len(), 0);
        assert!(cache.is_empty());
    }

    #[test]
    fn leaf_dir_cache_evicts_cold_entries_and_clear_resets_accounting() {
        let entry_size = (4 * std::mem::size_of::<DirEntry>() + "leaf_a".len() + 64) as u64;
        let max_bytes = entry_size * 4;
        let cache = PmTilesLeafDirCache::new(max_bytes);
        let mk_dir = || {
            Arc::new(vec![
                DirEntry {
                    tile_id: 0,
                    offset: 0,
                    length: 10,
                    run_length: 1,
                };
                4
            ])
        };

        for key in ["leaf_a", "leaf_b", "leaf_c", "leaf_d"] {
            cache.put(Arc::from(key), mk_dir());
        }
        assert_eq!(cache.current_bytes(), max_bytes);

        // Touch leaf_a so leaf_b is coldest.
        assert!(cache.get("leaf_a").is_some());

        // Insert past budget: cold leaf_b evicts while hot leaf_a and new leaf_e survive.
        cache.put(Arc::from("leaf_e"), mk_dir());
        assert!(cache.current_bytes() <= max_bytes);
        assert!(cache.get("leaf_b").is_none());
        assert!(cache.get("leaf_a").is_some());
        assert!(cache.get("leaf_e").is_some());

        cache.clear();
        assert_eq!(cache.current_bytes(), 0);
        assert!(cache.get("leaf_a").is_none());
    }

    #[test]
    fn decoded_tile_cache_evicts_cold_entries_and_clear_resets_accounting() {
        let mk_tile = || {
            let mut slab = AlignedF32Slab::new_uninit(64);
            slab.as_mut_slice().fill(1.0);
            Some(CachedDecodedTile::Elevation(Arc::new(DecodedBand {
                width: 8,
                height: 8,
                data: BandData::F32(slab),
                stats: BlockStats {
                    all_nodata: false,
                    no_nodata: true,
                    min: 1.0,
                    max: 1.0,
                },
            })))
        };
        let entry_size = (64 * std::mem::size_of::<f32>() + "tile_a".len() + 64) as u64;
        let max_bytes = entry_size * 4;
        let cache = PmTilesDecodedTileCache::new(max_bytes);

        for key in ["tile_a", "tile_b", "tile_c", "tile_d"] {
            cache.put(Arc::from(key), mk_tile());
        }
        assert_eq!(cache.current_bytes(), max_bytes);

        // Touch tile_a so tile_b is coldest.
        assert!(cache.get("tile_a").is_some());

        // Insert past budget: cold tile_b evicts while hot tile_a and new tile_e survive.
        cache.put(Arc::from("tile_e"), mk_tile());
        assert!(cache.current_bytes() <= max_bytes);
        assert!(cache.get("tile_b").is_none());
        assert!(cache.get("tile_a").is_some());
        assert!(cache.get("tile_e").is_some());

        cache.clear();
        assert_eq!(cache.current_bytes(), 0);
        assert!(cache.get("tile_a").is_none());
    }

    #[tokio::test]
    async fn pmtiles_freshness_backwards_compatible_remote_and_cloud_variants() {
        use cogzilla_io::MemoryByteStore;

        struct ConstValidatorReader {
            etag: Arc<std::sync::RwLock<Option<String>>>,
        }

        impl PmTilesRangeReader for ConstValidatorReader {
            fn fetch_range_validated<'a>(
                &'a self,
                _start: u64,
                _end: u64,
                validator: Option<&'a RemoteValidator>,
            ) -> Pin<Box<dyn Future<Output = Result<RangeResponse, IoError>> + Send + 'a>> {
                let current = self.etag.read().unwrap().clone();
                let expected = validator.and_then(|v| v.etag.clone());
                Box::pin(async move {
                    if let Some(exp) = expected
                        && current.as_deref() != Some(exp.as_str())
                    {
                        return Err(IoError::SourceChanged {
                            url: "mem://compat.pmtiles".into(),
                        });
                    }
                    Ok(RangeResponse {
                        bytes: Bytes::from_static(b"x"),
                        total_size: Some(1),
                        etag: current,
                        last_modified: None,
                    })
                })
            }
        }

        let store = MemoryByteStore::new();
        let pmtiles = PmTilesState::new();
        let uri = "mem://compat.pmtiles";

        // 1. PmTilesFreshness::Cloud remains constructible and always fresh.
        let cloud_entry = Arc::new(OpenedPmTiles {
            store_id: store.store_id(),
            url: uri.to_string(),
            backend: PmTilesBackend::Generic(Arc::new(DummyRangeReader)),
            header: dummy_header(),
            root_dir: Vec::new(),
            metadata: tokio::sync::OnceCell::new(),
            validator: "cloud:v1".to_string(),
            remote_validator: None,
            freshness: PmTilesFreshness::Cloud,
            last_used: AtomicU64::new(1),
        });
        assert!(
            is_cached_archive_fresh(&store, &pmtiles, &cloud_entry)
                .await
                .expect("Cloud freshness check")
        );

        // 2. PmTilesFreshness::Remote remains constructible and revalidates when TTL == 0.
        let live_etag = Arc::new(std::sync::RwLock::new(Some("\"v1\"".to_string())));
        let rv = RemoteValidator {
            etag: Some("\"v1\"".to_string()),
            last_modified: None,
        };
        let remote_a = Arc::new(OpenedPmTiles {
            store_id: store.store_id(),
            url: uri.to_string(),
            backend: PmTilesBackend::Generic(Arc::new(ConstValidatorReader {
                etag: Arc::clone(&live_etag),
            })),
            header: dummy_header(),
            root_dir: Vec::new(),
            metadata: tokio::sync::OnceCell::new(),
            validator: "http:\"v1\"::1".to_string(),
            remote_validator: Some(rv.clone()),
            freshness: PmTilesFreshness::Remote {
                validator: rv,
                opened_at: Instant::now(),
                last_checked_ms: AtomicU64::new(0),
                revalidate_lock: tokio::sync::Mutex::new(()),
            },
            last_used: AtomicU64::new(1),
        });
        pmtiles.archive_cache.insert_and_evict(
            archive_cache_key(store.store_id(), uri),
            Arc::clone(&remote_a),
            16,
        );
        assert!(
            is_cached_archive_fresh(&store, &pmtiles, &remote_a)
                .await
                .expect("Remote freshness check matches v1")
        );
        assert!(pmtiles.archive_cache.get_entry(store.store_id(), uri).is_some());

        // 3. Instance-scoped eviction: install B, then trigger SourceChanged on late A -> B stays!
        *live_etag.write().unwrap() = Some("\"v2\"".to_string());
        let remote_b = dummy_opened(store.store_id(), uri, 2);
        pmtiles.archive_cache.insert_and_evict(
            archive_cache_key(store.store_id(), uri),
            Arc::clone(&remote_b),
            16,
        );

        let late_err = remote_a.fetch_range(&pmtiles, 0, 1).await.unwrap_err();
        assert!(matches!(late_err.root(), IoError::SourceChanged { .. }));
        let still_cached = pmtiles
            .archive_cache
            .get_entry(store.store_id(), uri)
            .expect("late SourceChanged on A must not evict already-installed B");
        assert!(Arc::ptr_eq(&still_cached, &remote_b));

        // Freshness check on stale A also must not evict already-installed B.
        assert!(
            !is_cached_archive_fresh(&store, &pmtiles, &remote_a)
                .await
                .expect("Remote freshness check detects v1 -> v2 change")
        );
        let still_cached_after_freshness = pmtiles
            .archive_cache
            .get_entry(store.store_id(), uri)
            .expect("stale freshness check on A must not evict B");
        assert!(Arc::ptr_eq(&still_cached_after_freshness, &remote_b));

        // Evicting B itself succeeds.
        assert!(
            pmtiles
                .archive_cache
                .remove_if_same(store.store_id(), uri, &remote_b)
        );
        assert!(pmtiles.archive_cache.get_entry(store.store_id(), uri).is_none());
    }

    #[tokio::test]
    async fn generic_revalidate_requires_all_pinned_validators_to_match() {
        struct DualValidatorReader {
            etag: Option<String>,
            last_modified: Option<String>,
        }
        impl PmTilesRangeReader for DualValidatorReader {
            fn fetch_range_validated<'a>(
                &'a self,
                _start: u64,
                _end: u64,
                _validator: Option<&'a RemoteValidator>,
            ) -> Pin<Box<dyn Future<Output = Result<RangeResponse, IoError>> + Send + 'a>> {
                let etag = self.etag.clone();
                let last_modified = self.last_modified.clone();
                Box::pin(async move {
                    Ok(RangeResponse {
                        bytes: Bytes::from_static(b"x"),
                        etag,
                        last_modified,
                        total_size: Some(1),
                    })
                })
            }
        }

        let pinned = RemoteValidator {
            etag: Some("\"v1\"".to_string()),
            last_modified: Some("Mon, 01 Jan 2025 00:00:00 GMT".to_string()),
        };

        // Both match -> Fresh (true).
        let matching = DualValidatorReader {
            etag: Some("\"v1\"".to_string()),
            last_modified: Some("Mon, 01 Jan 2025 00:00:00 GMT".to_string()),
        };
        assert!(matching.revalidate(&pinned).await.unwrap());

        // Same-second replacement: Last-Modified matches, ETag changed -> Changed (false).
        let same_second_replaced = DualValidatorReader {
            etag: Some("\"v2\"".to_string()),
            last_modified: Some("Mon, 01 Jan 2025 00:00:00 GMT".to_string()),
        };
        assert!(!same_second_replaced.revalidate(&pinned).await.unwrap());

        // ETag matches, Last-Modified changed -> Changed (false).
        let lm_changed = DualValidatorReader {
            etag: Some("\"v1\"".to_string()),
            last_modified: Some("Mon, 01 Jan 2025 00:00:01 GMT".to_string()),
        };
        assert!(!lm_changed.revalidate(&pinned).await.unwrap());
    }
}
