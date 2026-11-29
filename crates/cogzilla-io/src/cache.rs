use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use cogzilla_codec::DecodedTile;
use dashmap::DashMap;
use tokio::sync::Notify;

use crate::backend::IoError;
use crate::budget::{ByteBudget, EvictTarget};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlockKey {
    pub dataset_id: u64,
    pub ifd_idx: u16,
    pub tile_idx: u32,
}

/// Shared singleflight slot for an in-flight block fetch/decode.
///
/// Carries the leader's terminal `Ok(tile)` or `Err(Arc<IoError>)` directly to parked waiters:
/// - `Some(Ok(tile))`: leader succeeded (waiters get the tile even if the cache evicts it before wakeup).
/// - `Some(Err(err))`: leader failed with an explicit upstream/decode error (waiters fail immediately
///   in 1 RTT instead of triggering `K` serialized retry storms).
/// - `None`: leader was cancelled/dropped before completing (waiters retry and elect a new leader).
pub struct InFlightBlock {
    pub notify: Notify,
    outcome: Mutex<Option<Result<Arc<DecodedTile>, Arc<IoError>>>>,
}

impl InFlightBlock {
    fn new() -> Self {
        Self {
            notify: Notify::new(),
            outcome: Mutex::new(None),
        }
    }

    pub fn notified(&self) -> tokio::sync::futures::Notified<'_> {
        self.notify.notified()
    }

    pub fn take_outcome(&self) -> Option<Result<Arc<DecodedTile>, Arc<IoError>>> {
        self.outcome
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    fn set_outcome(&self, res: Result<Arc<DecodedTile>, Arc<IoError>>) {
        *self.outcome.lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
    }
}

enum CacheEntry {
    Ready {
        tile: Arc<DecodedTile>,
        /// Value of the cache clock when this block was last inserted or read.
        last_used: AtomicU64,
    },
    InFlight(Arc<InFlightBlock>),
}

#[inline(always)]
fn tile_bytes(tile: &DecodedTile) -> usize {
    tile.bands.iter().map(|b| b.data.byte_len()).sum()
}

/// Sharded lock-free singleflight cache for decoded `AlignedF32Slab` COG blocks.
/// Deduplicates concurrent misses across parallel HTTP tile requests (`BM-07: PanBurst32`).
///
/// Eviction is least-recently-used, approximated with a per-entry timestamp: every insert and hit
/// stamps the entry from a shared counter, and eviction removes the entries with the oldest stamps.
/// Hits stay lock-free (one relaxed store into the entry).
pub struct SingleflightBlockCache {
    map: DashMap<BlockKey, CacheEntry, ahash::RandomState>,
    budget: ByteBudget,
    /// Optional peer L2 compressed-block cache sharing the same total `--cache-mb` RAM budget.
    peer_raw: Option<Arc<RawBlockCache>>,
    pub hits: AtomicU64,
    pub misses: AtomicU64,
    pub coalesced_waiters: AtomicU64,
}

pub enum LookupResult {
    Hit(Arc<DecodedTile>),
    /// Caller owns the miss and MUST call `complete(key, tile)`, `fail(key, err)`, or `abort(key)`!
    Owner,
    /// Another worker is currently fetching/decoding this block; await this flight and check its outcome.
    Wait(Arc<InFlightBlock>),
}

impl SingleflightBlockCache {
    pub fn new(max_bytes: usize) -> Self {
        Self::new_with_peer(max_bytes, None)
    }

    pub fn new_with_peer(max_bytes: usize, peer_raw: Option<Arc<RawBlockCache>>) -> Self {
        Self {
            map: DashMap::with_capacity_and_hasher(2048, ahash::RandomState::new()),
            budget: ByteBudget::new(max_bytes as u64),
            peer_raw,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            coalesced_waiters: AtomicU64::new(0),
        }
    }

    #[inline(always)]
    fn effective_limit(&self) -> u64 {
        let max = self.budget.max_bytes();
        match &self.peer_raw {
            Some(peer) => {
                let peer_bytes = peer.current_bytes() as u64;
                max.saturating_sub(peer_bytes).max(max / 2)
            }
            None => max,
        }
    }

    #[inline(always)]
    fn tick(&self) -> u64 {
        self.budget.touch()
    }

    /// Check current state of `key`: `Some(Ok(tile))` if ready, `Some(Err(current_flight))` if
    /// in-flight (returning the live owner's `InFlightBlock`), or `None` if removed/aborted.
    #[inline(always)]
    pub fn peek_state(&self, key: &BlockKey) -> Option<Result<Arc<DecodedTile>, Arc<InFlightBlock>>> {
        self.map.get(key).map(|entry| match entry.value() {
            CacheEntry::Ready { tile, last_used } => {
                self.hits.fetch_add(1, Ordering::Relaxed);
                self.budget.touch_hit(last_used);
                Ok(tile.clone())
            }
            CacheEntry::InFlight(f) => Err(f.clone()),
        })
    }

    #[inline(always)]
    pub fn try_get_fast(&self, key: &BlockKey) -> Option<Arc<DecodedTile>> {
        if let Some(entry) = self.map.get(key)
            && let CacheEntry::Ready { tile, last_used } = entry.value() {
                self.hits.fetch_add(1, Ordering::Relaxed);
                self.budget.touch_hit(last_used);
                return Some(tile.clone());
            }
        None
    }

    /// Acquire either a cached tile, singleflight ownership to fetch it, or a waiter handle.
    pub fn acquire(&self, key: BlockKey) -> LookupResult {
        if let Some(tile) = self.try_get_fast(&key) {
            return LookupResult::Hit(tile);
        }

        use dashmap::mapref::entry::Entry;
        match self.map.entry(key) {
            Entry::Occupied(occ) => match occ.get() {
                CacheEntry::Ready { tile, last_used } => {
                    self.hits.fetch_add(1, Ordering::Relaxed);
                    self.budget.touch_hit(last_used);
                    LookupResult::Hit(tile.clone())
                }
                CacheEntry::InFlight(flight) => {
                    self.coalesced_waiters.fetch_add(1, Ordering::Relaxed);
                    LookupResult::Wait(flight.clone())
                }
            },
            Entry::Vacant(vac) => {
                self.misses.fetch_add(1, Ordering::Relaxed);
                vac.insert(CacheEntry::InFlight(Arc::new(InFlightBlock::new())));
                LookupResult::Owner
            }
        }
    }

    /// Complete an in-flight fetch, storing the decoded tile and waking all singleflight waiters.
    pub fn complete(&self, key: BlockKey, tile: Arc<DecodedTile>) {
        let new_bytes = tile_bytes(&tile) as u64;
        // Account for `new_bytes` *before* making the entry visible in `self.map` so a concurrent
        // eviction or `clear()` can never subtract `new_bytes` before we add it (which would clamp
        // `saturating_sub` to 0 and permanently leak `new_bytes` into `current_bytes`).
        let mut now_bytes = self.budget.add(new_bytes);
        let entry = CacheEntry::Ready {
            tile: tile.clone(),
            last_used: AtomicU64::new(self.tick()),
        };
        let (flight, old_bytes) = match self.map.insert(key, entry) {
            Some(CacheEntry::InFlight(f)) => (Some(f), 0),
            Some(CacheEntry::Ready { tile: old, .. }) => (None, tile_bytes(&old) as u64),
            None => (None, 0),
        };
        if let Some(f) = flight {
            f.set_outcome(Ok(tile));
            f.notify.notify_waiters();
        }
        if old_bytes > 0 {
            now_bytes = self.budget.sub(old_bytes);
        }
        let limit = self.effective_limit();
        if now_bytes > limit {
            self.budget.evict_to_limit(self, limit);
        }
    }

    /// Fail an in-flight fetch with an explicit upstream/decode error, broadcasting the shared
    /// error to all parked waiters so they fail in 1 RTT instead of retrying serially.
    pub fn fail(&self, key: &BlockKey, err: Arc<IoError>) {
        // Set outcome *inside* `remove_if` while holding the shard write lock so no waiter can
        // observe the key removed before `take_outcome()` is populated.
        if let Some((_, CacheEntry::InFlight(f))) = self.map.remove_if(key, |_, v| {
            if let CacheEntry::InFlight(f) = v {
                f.set_outcome(Err(err.clone()));
                true
            } else {
                false
            }
        }) {
            f.notify.notify_waiters();
        }
    }

    /// Abort an in-flight fetch on leader cancellation so parked waiters can take over cleanly.
    pub fn abort(&self, key: &BlockKey) {
        if let Some((_, CacheEntry::InFlight(f))) =
            self.map.remove_if(key, |_, v| matches!(v, CacheEntry::InFlight(_)))
        {
            f.notify.notify_waiters();
        }
    }

    /// Create an RAII guard that automatically calls `abort(&key)` on `Drop` (e.g. HTTP client
    /// disconnect or panic) unless `complete(tile)` is called.
    pub fn guard(self: &Arc<Self>, key: BlockKey) -> InFlightGuard {
        InFlightGuard {
            cache: self.clone(),
            key,
            done: false,
        }
    }

    /// Clear all cached Ready blocks while preserving active InFlight singleflight entries so
    /// parked waiters never deadlock.
    pub fn clear(&self) {
        let mut removed_bytes = 0u64;
        self.map.retain(|_, entry| match entry {
            CacheEntry::InFlight(_) => true,
            CacheEntry::Ready { tile, .. } => {
                removed_bytes = removed_bytes.saturating_add(tile_bytes(tile) as u64);
                false
            }
        });
        self.budget.sub(removed_bytes);
    }

    pub fn current_bytes(&self) -> usize {
        self.budget.current_bytes_acquire() as usize
    }

    /// Recompute actual Ready bytes in the map (for diagnostics and invariant tests).
    pub fn exact_ready_bytes(&self) -> usize {
        self.map
            .iter()
            .map(|item| match item.value() {
                CacheEntry::Ready { tile, .. } => tile_bytes(tile),
                CacheEntry::InFlight(_) => 0,
            })
            .sum()
    }

    /// Number of currently in-flight entries (should be 0 when idle).
    pub fn in_flight_count(&self) -> usize {
        self.map
            .iter()
            .filter(|item| matches!(item.value(), CacheEntry::InFlight(_)))
            .count()
    }
}

impl EvictTarget for SingleflightBlockCache {
    type Key = BlockKey;

    fn candidates(&self) -> Vec<(u64, BlockKey)> {
        self.map
            .iter()
            .filter_map(|item| match item.value() {
                CacheEntry::Ready { last_used, .. } => {
                    Some((last_used.load(Ordering::Relaxed), *item.key()))
                }
                CacheEntry::InFlight(_) => None,
            })
            .collect()
    }

    fn remove_if_cold(&self, key: &BlockKey, expected_stamp: u64) -> Option<u64> {
        let removed = self.map.remove_if(key, |_, v| {
            matches!(v, CacheEntry::Ready { last_used, .. }
                if last_used.load(Ordering::Relaxed) == expected_stamp)
        });
        match removed {
            Some((_, CacheEntry::Ready { tile, .. })) => Some(tile_bytes(&tile) as u64),
            _ => None,
        }
    }

    fn remove_now(&self, key: &BlockKey) -> Option<u64> {
        let removed = self
            .map
            .remove_if(key, |_, v| matches!(v, CacheEntry::Ready { .. }));
        match removed {
            Some((_, CacheEntry::Ready { tile, .. })) => Some(tile_bytes(&tile) as u64),
            _ => None,
        }
    }
}

/// RAII guard guaranteeing an `InFlight` singleflight slot is always completed or aborted,
/// even if the owning HTTP request future is cancelled/dropped mid-S3 fetch.
pub struct InFlightGuard {
    cache: Arc<SingleflightBlockCache>,
    key: BlockKey,
    done: bool,
}

impl InFlightGuard {
    pub fn complete(mut self, tile: Arc<DecodedTile>) {
        self.done = true;
        self.cache.complete(self.key, tile);
    }

    pub fn fail(mut self, err: Arc<IoError>) {
        self.done = true;
        self.cache.fail(&self.key, err);
    }

    pub fn key(&self) -> BlockKey {
        self.key
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        if !self.done {
            self.cache.abort(&self.key);
        }
    }
}

struct RawEntry {
    bytes: Bytes,
    last_used: AtomicU64,
}

/// Tier-1.5 compressed-in-RAM block cache for remote COGs (DEFLATE/ZSTD/LZW/JPEG/WebP).
///
/// Retains the raw compressed tile bytes already fetched from HTTP/S3/GCS/Azure whenever they
/// compress at least 2x smaller than the decoded slab. When L1 decoded slabs evict under memory
/// pressure, L2 serves the compressed block in ~0.2ms of local CPU instead of a 10-150ms remote
/// Range request, multiplying effective RAM cache capacity 2-10x within the same `--cache-mb`.
pub struct RawBlockCache {
    map: DashMap<BlockKey, RawEntry, ahash::RandomState>,
    budget: ByteBudget,
    pub hits: AtomicU64,
    pub misses: AtomicU64,
}

impl RawBlockCache {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            map: DashMap::with_hasher(ahash::RandomState::new()),
            budget: ByteBudget::new(max_bytes as u64),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }

    #[inline(always)]
    pub fn get(&self, key: &BlockKey) -> Option<Bytes> {
        if self.budget.max_bytes() == 0 {
            return None;
        }
        if let Some(entry) = self.map.get(key) {
            self.hits.fetch_add(1, Ordering::Relaxed);
            self.budget.touch_hit(&entry.last_used);
            return Some(entry.bytes.clone());
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        None
    }

    /// Store raw compressed block bytes if compression ratio is >= 2x and size fits within budget.
    pub fn put(&self, key: BlockKey, bytes: Bytes, decoded_bytes: usize) {
        let _ = self.put_checked(key, bytes, decoded_bytes);
    }

    /// Store raw compressed block bytes if compression ratio is >= 2x and size fits within budget,
    /// returning `true` when the entry was retained in `RawBlockCache`.
    pub(crate) fn put_checked(&self, key: BlockKey, bytes: Bytes, decoded_bytes: usize) -> bool {
        let max = self.budget.max_bytes();
        if max == 0 || bytes.is_empty() {
            return false;
        }
        let len = bytes.len();
        // Only cache genuinely compressed blocks (>= 2x savings vs decoded slab) and cap single entry.
        if len.saturating_mul(2) > decoded_bytes || (len as u64) > (max / 4).max(1) {
            return false;
        }
        let new_bytes = len as u64;
        let mut now_bytes = self.budget.add(new_bytes);
        let entry = RawEntry {
            bytes,
            last_used: AtomicU64::new(self.budget.touch()),
        };
        if let Some(old) = self.map.insert(key, entry) {
            now_bytes = self.budget.sub(old.bytes.len() as u64);
        }
        if now_bytes > max {
            self.budget.evict_to_budget(self);
        }
        true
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

    pub fn current_bytes(&self) -> usize {
        self.budget.current_bytes_acquire() as usize
    }
}

impl EvictTarget for RawBlockCache {
    type Key = BlockKey;

    fn candidates(&self) -> Vec<(u64, BlockKey)> {
        self.map
            .iter()
            .map(|item| (item.value().last_used.load(Ordering::Relaxed), *item.key()))
            .collect()
    }

    fn remove_if_cold(&self, key: &BlockKey, expected_stamp: u64) -> Option<u64> {
        self.map
            .remove_if(key, |_, v| v.last_used.load(Ordering::Relaxed) == expected_stamp)
            .map(|(_, v)| v.bytes.len() as u64)
    }

    fn remove_now(&self, key: &BlockKey) -> Option<u64> {
        self.map.remove(key).map(|(_, v)| v.bytes.len() as u64)
    }
}

/// Content-addressed key for sharing compressed byte ranges across cluster nodes.
///
/// Keyed by `(uri, validator, offset, len)` rather than process-local
/// `BlockKey::dataset_id`, unifying COG blocks (`RawBlockCache` / `DiskBlockCache` /
/// `get_raw_block`), sidecar mask/alpha blocks, and Zarr chunk/shard byte ranges.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ContentKey {
    pub uri: String,
    pub validator: String,
    pub offset: u64,
    pub len: u32,
}

impl ContentKey {
    pub fn new(
        uri: impl Into<String>,
        validator: impl Into<String>,
        offset: u64,
        len: u32,
    ) -> Self {
        Self {
            uri: uri.into(),
            validator: validator.into(),
            offset,
            len,
        }
    }

    /// Deterministic 128-bit SHA-256 content digest over `(uri, validator, offset, len)`.
    pub fn digest_128(&self) -> [u8; 16] {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update((self.uri.len() as u64).to_le_bytes());
        h.update(self.uri.as_bytes());
        h.update((self.validator.len() as u64).to_le_bytes());
        h.update(self.validator.as_bytes());
        h.update(self.offset.to_le_bytes());
        h.update(self.len.to_le_bytes());
        let digest = h.finalize();
        let mut out = [0u8; 16];
        out.copy_from_slice(&digest[..16]);
        out
    }
}

#[inline]
fn uri_fingerprint(uri: &str) -> u64 {
    ahash::RandomState::with_seeds(
        0x517c_c1b7_2722_0a95,
        0x94d0_49bb_1331_11eb,
        0xbf58_476d_1ce4_e5b9,
        0x9e37_79b9_7f4a_7c15,
    )
    .hash_one(uri)
}

struct CogRangeRef {
    uri_hash: u64,
    block_key: BlockKey,
    disk_uri: Option<Arc<str>>,
    expected_len: u32,
    last_used: AtomicU64,
}

struct CogRefIndex {
    map: DashMap<[u8; 16], CogRangeRef, ahash::RandomState>,
    budget: ByteBudget,
}

impl EvictTarget for CogRefIndex {
    type Key = [u8; 16];

    fn candidates(&self) -> Vec<(u64, Self::Key)> {
        self.map
            .iter()
            .map(|item| (item.value().last_used.load(Ordering::Relaxed), *item.key()))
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

struct InlineRangeEntry {
    uri_hash: u64,
    bytes: Bytes,
    last_used: AtomicU64,
}

struct InlineRangeCache {
    map: DashMap<[u8; 16], InlineRangeEntry, ahash::RandomState>,
    budget: ByteBudget,
}

impl EvictTarget for InlineRangeCache {
    type Key = [u8; 16];

    fn candidates(&self) -> Vec<(u64, Self::Key)> {
        self.map
            .iter()
            .map(|item| (item.value().last_used.load(Ordering::Relaxed), *item.key()))
            .collect()
    }

    fn remove_if_cold(&self, key: &Self::Key, expected_stamp: u64) -> Option<u64> {
        self.map
            .remove_if(key, |_, v| v.last_used.load(Ordering::Relaxed) == expected_stamp)
            .map(|(_, v)| v.bytes.len() as u64)
    }

    fn remove_now(&self, key: &Self::Key) -> Option<u64> {
        self.map.remove(key).map(|(_, v)| v.bytes.len() as u64)
    }
}

/// Content-addressed L2 lookup index mapping `SHA-256(uri, validator, offset, len)` digests
/// to either existing `RawBlockCache`/`DiskBlockCache` blocks or bounded inline range payloads
/// (Zarr chunks/shards, passthrough blocks, sidecar mask/alpha blocks).
pub struct ContentRangeIndex {
    refs: CogRefIndex,
    inline: InlineRangeCache,
}

impl ContentRangeIndex {
    const DEFAULT_MAX_INDEX_ENTRIES: u64 = 65_536;

    pub fn new(max_inline_bytes: usize) -> Self {
        Self {
            refs: CogRefIndex {
                map: DashMap::with_hasher(ahash::RandomState::new()),
                budget: ByteBudget::new(Self::DEFAULT_MAX_INDEX_ENTRIES),
            },
            inline: InlineRangeCache {
                map: DashMap::with_hasher(ahash::RandomState::new()),
                budget: ByteBudget::new(max_inline_bytes as u64),
            },
        }
    }

    /// Record a `(uri, validator, offset, len) -> BlockKey` mapping for a COG block stored in
    /// `RawBlockCache` and/or `DiskBlockCache`.
    pub fn register_cog_block(
        &self,
        key: &ContentKey,
        block_key: BlockKey,
        disk_uri: Option<Arc<str>>,
    ) {
        if key.len == 0 {
            return;
        }
        let digest = key.digest_128();
        let entry = CogRangeRef {
            uri_hash: uri_fingerprint(&key.uri),
            block_key,
            disk_uri,
            expected_len: key.len,
            last_used: AtomicU64::new(self.refs.budget.touch()),
        };
        let mut now = self.refs.budget.add(1);
        if self.refs.map.insert(digest, entry).is_some() {
            now = self.refs.budget.sub(1);
        }
        if now > self.refs.budget.max_bytes() {
            self.refs.budget.evict_to_budget(&self.refs);
        }
    }

    /// Look up a `CogRangeRef` matching `key` (`expected_len == key.len`).
    pub fn get_cog_ref(&self, key: &ContentKey) -> Option<(BlockKey, Option<Arc<str>>)> {
        let digest = key.digest_128();
        let entry = self.refs.map.get(&digest)?;
        if entry.expected_len != key.len {
            return None;
        }
        self.refs.budget.touch_hit(&entry.last_used);
        Some((entry.block_key, entry.disk_uri.clone()))
    }

    /// Remove a stale COG reference (e.g. after both L2 RAM and disk cache evicted it).
    pub fn remove_cog_ref(&self, key: &ContentKey) {
        let digest = key.digest_128();
        if self.refs.map.remove(&digest).is_some() {
            self.refs.budget.sub(1);
        }
    }

    /// Cache raw byte-range payloads (Zarr shards/chunks, passthrough tiles, sidecar blocks).
    pub fn put_bytes(&self, key: &ContentKey, bytes: Bytes) {
        let max = self.inline.budget.max_bytes();
        if max == 0 || bytes.is_empty() || bytes.len() != key.len as usize {
            return;
        }
        let len = bytes.len() as u64;
        if len > (max / 4).max(1) {
            return;
        }
        let digest = key.digest_128();
        let mut now = self.inline.budget.add(len);
        let entry = InlineRangeEntry {
            uri_hash: uri_fingerprint(&key.uri),
            bytes,
            last_used: AtomicU64::new(self.inline.budget.touch()),
        };
        if let Some(old) = self.inline.map.insert(digest, entry) {
            now = self.inline.budget.sub(old.bytes.len() as u64);
        }
        if now > max {
            self.inline.budget.evict_to_budget(&self.inline);
        }
    }

    /// Look up inline range bytes matching `key`.
    pub fn get_inline(&self, key: &ContentKey) -> Option<Bytes> {
        if self.inline.budget.max_bytes() == 0 {
            return None;
        }
        let digest = key.digest_128();
        let entry = self.inline.map.get(&digest)?;
        if entry.bytes.len() != key.len as usize {
            return None;
        }
        self.inline.budget.touch_hit(&entry.last_used);
        Some(entry.bytes.clone())
    }

    /// Invalidate all indexed entries associated with `uri`.
    pub fn invalidate_uri(&self, uri: &str) {
        let target = uri_fingerprint(uri);
        let mut removed_refs = 0u64;
        self.refs.map.retain(|_, v| {
            if v.uri_hash == target {
                removed_refs += 1;
                false
            } else {
                true
            }
        });
        if removed_refs > 0 {
            self.refs.budget.sub(removed_refs);
        }
        let mut removed_bytes = 0u64;
        self.inline.map.retain(|_, v| {
            if v.uri_hash == target {
                removed_bytes = removed_bytes.saturating_add(v.bytes.len() as u64);
                false
            } else {
                true
            }
        });
        if removed_bytes > 0 {
            self.inline.budget.sub(removed_bytes);
        }
    }

    /// Clear all indexed entries (called on `POST /admin/clear-cache`).
    pub fn clear(&self) {
        let mut removed_refs = 0u64;
        self.refs.map.retain(|_, _| {
            removed_refs += 1;
            false
        });
        if removed_refs > 0 {
            self.refs.budget.sub(removed_refs);
        }
        let mut removed_bytes = 0u64;
        self.inline.map.retain(|_, v| {
            removed_bytes = removed_bytes.saturating_add(v.bytes.len() as u64);
            false
        });
        if removed_bytes > 0 {
            self.inline.budget.sub(removed_bytes);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_codec::{AlignedF32Slab, BlockStats, DecodedBand};

    const BLOCK_FLOATS: usize = 1024;
    const BLOCK_BYTES: usize = BLOCK_FLOATS * 4;

    fn key(i: u32) -> BlockKey {
        BlockKey {
            dataset_id: 1,
            ifd_idx: 0,
            tile_idx: i,
        }
    }

    #[test]
    fn raw_block_cache_caches_compressed_and_skips_incompressible() {
        let rc = RawBlockCache::new(1024);
        let k_comp = key(1);
        let k_raw = key(2);
        // 100 bytes compressed vs 1000 bytes decoded (10x ratio) -> cached
        rc.put(k_comp, Bytes::from(vec![7u8; 100]), 1000);
        assert_eq!(rc.get(&k_comp).map(|b| b.len()), Some(100));
        // 600 bytes vs 1000 bytes decoded (<2x ratio) -> skipped
        rc.put(k_raw, Bytes::from(vec![9u8; 600]), 1000);
        assert!(rc.get(&k_raw).is_none());
        assert_eq!(rc.current_bytes(), 100);
    }

    fn block() -> Arc<DecodedTile> {
        Arc::new(DecodedTile {
            bands: vec![DecodedBand {
                data: AlignedF32Slab::filled(BLOCK_FLOATS, 1.0).into(),
                width: 32,
                height: 32,
                stats: BlockStats {
                    all_nodata: false,
                    no_nodata: true,
                    min: 1.0,
                    max: 1.0,
                },
            }],
        })
    }

    fn insert(cache: &SingleflightBlockCache, i: u32) {
        assert!(matches!(cache.acquire(key(i)), LookupResult::Owner));
        cache.complete(key(i), block());
    }

    fn contains(cache: &SingleflightBlockCache, i: u32) -> bool {
        cache.map.contains_key(&key(i))
    }

    #[test]
    fn evicts_oldest_inserted_blocks_first() {
        let cache = SingleflightBlockCache::new(16 * BLOCK_BYTES);
        for i in 0..16 {
            insert(&cache, i);
        }
        assert_eq!(cache.current_bytes(), 16 * BLOCK_BYTES);

        // The 17th block pushes the cache over its cap: the oldest quarter (4 blocks) goes.
        insert(&cache, 16);
        for i in 0..4 {
            assert!(!contains(&cache, i), "block {i} should have been evicted");
        }
        for i in 4..=16 {
            assert!(contains(&cache, i), "block {i} should have been kept");
        }
        assert_eq!(cache.current_bytes(), 13 * BLOCK_BYTES);
    }

    #[test]
    fn recently_read_blocks_survive_eviction() {
        let cache = SingleflightBlockCache::new(16 * BLOCK_BYTES);
        for i in 0..16 {
            insert(&cache, i);
        }
        // Blocks 0 and 2 are the oldest by insertion but the most recently read, through each
        // of the hit paths.
        assert!(cache.try_get_fast(&key(0)).is_some());
        assert!(matches!(cache.acquire(key(2)), LookupResult::Hit(_)));
        assert!(matches!(cache.peek_state(&key(3)), Some(Ok(_))));

        insert(&cache, 16);
        for i in [0, 2, 3] {
            assert!(contains(&cache, i), "recently read block {i} was evicted");
        }
        // The four coldest blocks are now 1, 4, 5 and 6.
        for i in [1, 4, 5, 6] {
            assert!(!contains(&cache, i), "cold block {i} should have been evicted");
        }
        assert_eq!(cache.current_bytes(), 13 * BLOCK_BYTES);
    }

    #[test]
    fn a_hot_block_outlives_many_rounds_of_churn() {
        let cache = SingleflightBlockCache::new(16 * BLOCK_BYTES);
        insert(&cache, 0);
        for i in 1..2000 {
            insert(&cache, i);
            assert!(
                cache.try_get_fast(&key(0)).is_some(),
                "hot block evicted after {i} inserts"
            );
        }
        assert!(cache.current_bytes() <= 16 * BLOCK_BYTES);
    }

    #[test]
    fn in_flight_entries_are_never_evicted() {
        let cache = SingleflightBlockCache::new(4 * BLOCK_BYTES);
        assert!(matches!(cache.acquire(key(999)), LookupResult::Owner));
        for i in 0..64 {
            insert(&cache, i);
        }
        assert!(matches!(cache.acquire(key(999)), LookupResult::Wait(_)));
    }

    #[test]
    fn clear_preserves_in_flight_entries_and_zeros_ready_bytes() {
        let cache = SingleflightBlockCache::new(8 * BLOCK_BYTES);
        insert(&cache, 1);
        insert(&cache, 2);
        assert_eq!(cache.current_bytes(), 2 * BLOCK_BYTES);
        assert!(matches!(cache.acquire(key(99)), LookupResult::Owner));
        cache.clear();
        assert_eq!(cache.current_bytes(), 0);
        assert!(!contains(&cache, 1));
        assert!(
            matches!(cache.acquire(key(99)), LookupResult::Wait(_)),
            "clear() must never delete InFlight singleflight entries"
        );
    }

    #[test]
    fn singleflight_fail_broadcasts_error_while_drop_signals_cancellation() {
        let cache = Arc::new(SingleflightBlockCache::new(8 * BLOCK_BYTES));
        // 1. Explicit fail() delivers Err(Arc<IoError>) directly to parked waiters.
        assert!(matches!(cache.acquire(key(1)), LookupResult::Owner));
        let guard = cache.guard(key(1));
        let LookupResult::Wait(flight) = cache.acquire(key(1)) else {
            panic!("expected Wait");
        };
        guard.fail(Arc::new(IoError::HttpStatus {
            status: 503,
            url: "https://example.com/a.tif".into(),
        }));
        match flight.take_outcome() {
            Some(Err(err)) => assert!(matches!(err.root(), IoError::HttpStatus { status: 503, .. })),
            _ => panic!("expected shared 503 error"),
        }
        assert!(cache.peek_state(&key(1)).is_none());

        // 2. Dropping guard (cancellation) leaves outcome == None so waiters take over.
        assert!(matches!(cache.acquire(key(2)), LookupResult::Owner));
        let guard2 = cache.guard(key(2));
        let LookupResult::Wait(flight2) = cache.acquire(key(2)) else {
            panic!("expected Wait");
        };
        drop(guard2);
        assert!(flight2.take_outcome().is_none());
        assert!(cache.peek_state(&key(2)).is_none());
    }

    #[test]
    fn content_key_digest_is_deterministic_and_collision_free_across_fields() {
        let k1 = ContentKey::new("https://example.com/a.tif", "\"v1\"", 1024, 512);
        let k2 = ContentKey::new("https://example.com/a.tif", "\"v1\"", 1024, 512);
        let k3 = ContentKey::new("https://example.com/a.tif", "\"v2\"", 1024, 512);
        let k4 = ContentKey::new("https://example.com/a.tif\"v1\"", "", 1024, 512);
        assert_eq!(k1.digest_128(), k2.digest_128());
        assert_ne!(k1.digest_128(), k3.digest_128());
        assert_ne!(k1.digest_128(), k4.digest_128());
    }

    #[test]
    fn content_range_index_registers_looks_up_and_invalidates() {
        let idx = ContentRangeIndex::new(4096);
        let ck_cog = ContentKey::new("s3://b/a.tif", "\"e1\"", 4096, 128);
        idx.register_cog_block(&ck_cog, key(7), Some(Arc::from("s3://b/a.tif#v=\"e1\"")));
        assert_eq!(
            idx.get_cog_ref(&ck_cog).map(|(bk, _)| bk),
            Some(key(7))
        );
        // Mismatched length must not match
        let ck_wrong_len = ContentKey::new("s3://b/a.tif", "\"e1\"", 4096, 129);
        assert!(idx.get_cog_ref(&ck_wrong_len).is_none());

        let ck_zarr = ContentKey::new("s3://b/zarr/c/0/0", "", 0, 100);
        idx.put_bytes(&ck_zarr, Bytes::from(vec![42u8; 100]));
        assert_eq!(idx.get_inline(&ck_zarr).map(|b| b.len()), Some(100));

        idx.invalidate_uri("s3://b/a.tif");
        assert!(idx.get_cog_ref(&ck_cog).is_none());
        assert!(idx.get_inline(&ck_zarr).is_some());

        idx.clear();
        assert!(idx.get_inline(&ck_zarr).is_none());
    }
}
