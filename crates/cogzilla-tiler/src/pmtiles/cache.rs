//! Opened PMTiles archive cache, leaf directory LRU, decoded tile LRU, and freshness validation.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use bytes::Bytes;
use cogzilla_codec::{DecodedBand, DecodedTile};
use cogzilla_io::{ByteBudget, CogSource, EvictTarget, IoError, RemoteValidator};
use cogzilla_pmtiles::{DirEntry, MAX_METADATA_BYTES, PmTilesHeader, PmTilesMetadata};
use dashmap::DashMap;

use super::{MAX_DECODED_TILE_CACHE_BYTES, MAX_LEAF_DIR_CACHE_BYTES, map_pmtiles_err};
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

pub enum PmTilesFreshness {
    Local {
        path: PathBuf,
        len: u64,
        mtime: Option<std::time::SystemTime>,
        inode: u64,
    },
    Remote {
        validator: RemoteValidator,
        opened_at: Instant,
        last_checked_ms: AtomicU64,
        revalidate_lock: tokio::sync::Mutex<()>,
    },
    Cloud,
}

pub struct OpenedPmTiles {
    pub url: String,
    pub source: CogSource,
    pub header: PmTilesHeader,
    pub root_dir: Vec<DirEntry>,
    pub metadata: tokio::sync::OnceCell<Arc<PmTilesMetadata>>,
    pub validator: String,
    pub remote_validator: Option<RemoteValidator>,
    pub freshness: PmTilesFreshness,
    pub last_used: AtomicU64,
}

impl OpenedPmTiles {
    pub async fn fetch_range(&self, start: u64, end: u64) -> Result<Bytes, IoError> {
        Ok(self
            .source
            .fetch_range_with_meta(start, end, self.remote_validator.as_ref())
            .await?
            .bytes)
    }

    pub async fn metadata(&self) -> Result<Arc<PmTilesMetadata>, TilerError> {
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
                let raw = self.fetch_range(start, end).await?;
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

impl Default for PmTilesArchiveCache {
    fn default() -> Self {
        Self::new()
    }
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

    pub(crate) fn acquire_lock(&self, url: &str) -> Arc<tokio::sync::Mutex<()>> {
        self.inflight
            .entry(url.to_string())
            .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(())))
            .clone()
    }

    pub(crate) fn release_lock(&self, url: &str, lock: &Arc<tokio::sync::Mutex<()>>) {
        self.inflight
            .remove_if(url, |_, v| Arc::ptr_eq(v, lock) && Arc::strong_count(v) <= 2);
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

pub fn pmtiles_archive_cache() -> &'static PmTilesArchiveCache {
    static CACHE: OnceLock<PmTilesArchiveCache> = OnceLock::new();
    CACHE.get_or_init(PmTilesArchiveCache::new)
}

struct LeafDirEntry {
    entries: Arc<Vec<DirEntry>>,
    bytes: usize,
    last_used: AtomicU64,
}

pub struct PmTilesLeafDirCache {
    map: DashMap<Arc<str>, LeafDirEntry, ahash::RandomState>,
    inflight: DashMap<Arc<str>, Arc<tokio::sync::Mutex<()>>, ahash::RandomState>,
    budget: ByteBudget,
}

impl PmTilesLeafDirCache {
    pub fn new(max_bytes: u64) -> Self {
        Self {
            map: DashMap::with_hasher(ahash::RandomState::new()),
            inflight: DashMap::with_hasher(ahash::RandomState::new()),
            budget: ByteBudget::new(max_bytes),
        }
    }

    pub fn current_bytes(&self) -> u64 {
        self.budget.current_bytes_acquire()
    }

    pub fn get(&self, key: &str) -> Option<Arc<Vec<DirEntry>>> {
        let entry = self.map.get(key)?;
        self.budget.touch_hit(&entry.last_used);
        Some(Arc::clone(&entry.entries))
    }

    pub fn put(&self, key: Arc<str>, entries: Arc<Vec<DirEntry>>) {
        let bytes = entries.len() * std::mem::size_of::<DirEntry>() + key.len() + 64;
        if (bytes as u64) > self.budget.max_bytes() {
            return;
        }
        let mut now = self.budget.add(bytes as u64);
        let stamp = self.budget.touch();
        if let Some(old) = self.map.insert(
            key,
            LeafDirEntry {
                entries,
                bytes,
                last_used: AtomicU64::new(stamp),
            },
        ) {
            now = self.budget.sub(old.bytes as u64);
        }
        if now > self.budget.max_bytes() {
            self.budget.evict_to_budget(self);
        }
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
        if let Some(hit) = self.get(key) {
            return Ok(hit);
        }
        let key_arc: Arc<str> = Arc::from(key);
        let lock = self
            .inflight
            .entry(key_arc.clone())
            .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(())))
            .clone();
        let _guard = lock.lock().await;
        if let Some(hit) = self.get(key) {
            drop(_guard);
            self.inflight
                .remove_if(&key_arc, |_, v| Arc::ptr_eq(v, &lock) && Arc::strong_count(v) <= 2);
            return Ok(hit);
        }
        let res = fetch().await;
        if let Ok(ref entries) = res {
            self.put(key_arc.clone(), Arc::clone(entries));
        }
        drop(_guard);
        self.inflight
            .remove_if(&key_arc, |_, v| Arc::ptr_eq(v, &lock) && Arc::strong_count(v) <= 2);
        res
    }

    pub fn clear(&self) {
        let mut removed = 0u64;
        self.map.retain(|_, entry| {
            removed = removed.saturating_add(entry.bytes as u64);
            false
        });
        if removed > 0 {
            self.budget.sub(removed);
        }
        self.inflight.clear();
    }
}

impl EvictTarget for PmTilesLeafDirCache {
    type Key = Arc<str>;

    fn candidates(&self) -> Vec<(u64, Arc<str>)> {
        self.map
            .iter()
            .map(|e| (e.value().last_used.load(Ordering::Relaxed), e.key().clone()))
            .collect()
    }

    fn remove_if_cold(&self, key: &Arc<str>, expected_stamp: u64) -> Option<u64> {
        self.map
            .remove_if(key, |_, v| {
                v.last_used.load(Ordering::Relaxed) == expected_stamp
            })
            .map(|(_, v)| v.bytes as u64)
    }

    fn remove_now(&self, key: &Arc<str>) -> Option<u64> {
        self.map.remove(key).map(|(_, v)| v.bytes as u64)
    }
}

pub fn pmtiles_leaf_dir_cache() -> &'static PmTilesLeafDirCache {
    static CACHE: OnceLock<PmTilesLeafDirCache> = OnceLock::new();
    CACHE.get_or_init(|| PmTilesLeafDirCache::new(MAX_LEAF_DIR_CACHE_BYTES))
}

#[derive(Clone)]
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

struct DecodedTileEntry {
    tile: Option<CachedDecodedTile>,
    bytes: usize,
    last_used: AtomicU64,
}

pub struct PmTilesDecodedTileCache {
    map: DashMap<Arc<str>, DecodedTileEntry, ahash::RandomState>,
    inflight: DashMap<Arc<str>, Arc<tokio::sync::Mutex<()>>, ahash::RandomState>,
    budget: ByteBudget,
}

impl PmTilesDecodedTileCache {
    pub fn new(max_bytes: u64) -> Self {
        Self {
            map: DashMap::with_hasher(ahash::RandomState::new()),
            inflight: DashMap::with_hasher(ahash::RandomState::new()),
            budget: ByteBudget::new(max_bytes),
        }
    }

    pub fn current_bytes(&self) -> u64 {
        self.budget.current_bytes_acquire()
    }

    pub fn get(&self, key: &str) -> Option<Option<CachedDecodedTile>> {
        let entry = self.map.get(key)?;
        self.budget.touch_hit(&entry.last_used);
        Some(entry.tile.clone())
    }

    pub fn put(&self, key: Arc<str>, tile: Option<CachedDecodedTile>) {
        let bytes = tile.as_ref().map_or(0, CachedDecodedTile::byte_len) + key.len() + 64;
        if (bytes as u64) > self.budget.max_bytes() {
            return;
        }
        let mut now = self.budget.add(bytes as u64);
        let stamp = self.budget.touch();
        if let Some(old) = self.map.insert(
            key,
            DecodedTileEntry {
                tile,
                bytes,
                last_used: AtomicU64::new(stamp),
            },
        ) {
            now = self.budget.sub(old.bytes as u64);
        }
        if now > self.budget.max_bytes() {
            self.budget.evict_to_budget(self);
        }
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
        if let Some(hit) = self.get(key) {
            return Ok(hit);
        }
        let key_arc: Arc<str> = Arc::from(key);
        let lock = self
            .inflight
            .entry(key_arc.clone())
            .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(())))
            .clone();
        let _guard = lock.lock().await;
        if let Some(hit) = self.get(key) {
            drop(_guard);
            self.inflight
                .remove_if(&key_arc, |_, v| Arc::ptr_eq(v, &lock) && Arc::strong_count(v) <= 2);
            return Ok(hit);
        }
        let res = decode().await;
        if let Ok(ref val) = res {
            self.put(key_arc.clone(), val.clone());
        }
        drop(_guard);
        self.inflight
            .remove_if(&key_arc, |_, v| Arc::ptr_eq(v, &lock) && Arc::strong_count(v) <= 2);
        res
    }

    pub fn clear(&self) {
        let mut removed = 0u64;
        self.map.retain(|_, entry| {
            removed = removed.saturating_add(entry.bytes as u64);
            false
        });
        if removed > 0 {
            self.budget.sub(removed);
        }
        self.inflight.clear();
    }
}

impl EvictTarget for PmTilesDecodedTileCache {
    type Key = Arc<str>;

    fn candidates(&self) -> Vec<(u64, Arc<str>)> {
        self.map
            .iter()
            .map(|e| (e.value().last_used.load(Ordering::Relaxed), e.key().clone()))
            .collect()
    }

    fn remove_if_cold(&self, key: &Arc<str>, expected_stamp: u64) -> Option<u64> {
        self.map
            .remove_if(key, |_, v| {
                v.last_used.load(Ordering::Relaxed) == expected_stamp
            })
            .map(|(_, v)| v.bytes as u64)
    }

    fn remove_now(&self, key: &Arc<str>) -> Option<u64> {
        self.map.remove(key).map(|(_, v)| v.bytes as u64)
    }
}

pub fn pmtiles_decoded_tile_cache() -> &'static PmTilesDecodedTileCache {
    static CACHE: OnceLock<PmTilesDecodedTileCache> = OnceLock::new();
    CACHE.get_or_init(|| PmTilesDecodedTileCache::new(MAX_DECODED_TILE_CACHE_BYTES))
}

/// Flush all cached PMTiles archives, leaf directories, and decoded tiles.
pub fn clear_pmtiles_cache() {
    pmtiles_archive_cache().clear();
    pmtiles_leaf_dir_cache().clear();
    pmtiles_decoded_tile_cache().clear();
}

pub async fn is_cached_archive_fresh(
    io: &cogzilla_io::CogStore,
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
                    pmtiles_archive_cache().map.remove(&entry.url);
                    return Err(TilerError::NotFound(entry.url.clone()));
                }
                Err(e) => return Err(TilerError::Io(IoError::Fs(e))),
            };
            let unchanged = meta.len() == *len
                && meta.modified().ok() == *mtime
                && file_inode(&meta) == *inode;
            if !unchanged {
                pmtiles_archive_cache().map.remove(&entry.url);
            }
            Ok(unchanged)
        }
        PmTilesFreshness::Remote {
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
                pmtiles_archive_cache().map.remove(&entry.url);
                return Ok(false);
            }
            match entry.source.revalidate_remote(validator).await {
                Ok(true) => {
                    last_checked_ms.store(opened_at.elapsed().as_millis() as u64, Ordering::Relaxed);
                    Ok(true)
                }
                Ok(false) => {
                    pmtiles_archive_cache().map.remove(&entry.url);
                    Ok(false)
                }
                Err(e) => {
                    pmtiles_archive_cache().map.remove(&entry.url);
                    Err(TilerError::Io(e))
                }
            }
        }
        PmTilesFreshness::Cloud => Ok(true),
    }
}
