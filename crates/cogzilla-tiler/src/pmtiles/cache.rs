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
    CogSource, EntryBudget, EvictTarget, FlightLockGuard, FlightLockRegistry, IoError,
    RangeResponse, RemoteValidator, SingleflightLruCache,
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

pub(crate) struct ArchiveFlightGuard<'a> {
    epoch: u64,
    _guard: FlightLockGuard<'a, String>,
}

impl ArchiveFlightGuard<'_> {
    #[inline(always)]
    pub(crate) fn epoch(&self) -> u64 {
        self.epoch
    }
}

pub struct PmTilesArchiveCache {
    pub map: DashMap<String, Arc<OpenedPmTiles>, ahash::RandomState>,
    inflight: FlightLockRegistry<String>,
    clear_epoch: AtomicU64,
    publish_lock: std::sync::RwLock<()>,
    pub(crate) budget: EntryBudget,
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
            inflight: FlightLockRegistry::new(),
            clear_epoch: AtomicU64::new(0),
            publish_lock: std::sync::RwLock::new(()),
            budget: EntryBudget::new(crate::block_store::DEFAULT_MAX_OPEN_URIS as u64),
        }
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    #[inline(always)]
    pub fn inflight_len(&self) -> usize {
        self.inflight.len()
    }

    #[inline(always)]
    fn clear_epoch(&self) -> u64 {
        self.clear_epoch.load(Ordering::Acquire)
    }

    fn enroll_with_epoch(&self, key: String) -> (u64, FlightLockGuard<'_, String>) {
        let _guard = self.publish_lock.read().unwrap_or_else(|e| e.into_inner());
        let epoch = self.clear_epoch.load(Ordering::Acquire);
        let guard = self.inflight.enroll(key);
        (epoch, guard)
    }

    pub fn clear(&self) {
        let _guard = self.publish_lock.write().unwrap_or_else(|e| e.into_inner());
        self.clear_epoch.fetch_add(1, Ordering::AcqRel);
        self.map.clear();
        self.inflight.clear();
    }

    pub(crate) fn insert_if_epoch(
        &self,
        expected_epoch: u64,
        key: String,
        entry: Arc<OpenedPmTiles>,
        max_entries: usize,
    ) -> bool {
        let _guard = self.publish_lock.read().unwrap_or_else(|e| e.into_inner());
        if self.clear_epoch.load(Ordering::Acquire) != expected_epoch {
            return false;
        }
        self.insert_and_evict(key, entry, max_entries);
        true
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

    pub(crate) async fn lock_inflight(
        &self,
        store_id: u64,
        url: &str,
    ) -> ArchiveFlightGuard<'_> {
        let key = archive_cache_key(store_id, url);
        loop {
            let (epoch, mut guard) = self.enroll_with_epoch(key.clone());
            guard.acquire().await;
            if self.clear_epoch() == epoch {
                return ArchiveFlightGuard {
                    epoch,
                    _guard: guard,
                };
            }
        }
    }

    pub(crate) fn touch(&self, entry: &OpenedPmTiles) {
        self.budget.touch_hit(&entry.last_used);
    }

    pub(crate) fn insert_and_evict(
        &self,
        key: String,
        entry: Arc<OpenedPmTiles>,
        max_entries: usize,
    ) {
        let stamp = entry.last_used.load(Ordering::Relaxed);
        self.budget.set_limit(max_entries as u64);
        self.map.insert(key, entry);
        self.budget
            .evict_after_insert(self, || self.map.len() as u64, stamp);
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
        PmTilesFreshness::Revalidatable {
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
            let _guard = cogzilla_io::lock_tracking_upstream_wait(revalidate_lock).await;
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
        PmTilesFreshness::Immutable => Ok(true),
    }
}

#[cfg(test)]
mod tests;
