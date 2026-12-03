#![forbid(unsafe_code)]

#[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
use std::future::Future;
#[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
use std::pin::Pin;
#[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
use std::cell::RefCell;
#[cfg(not(all(target_arch = "wasm32", not(target_feature = "atomics"))))]
use std::sync::Mutex;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
use std::task::{Context, Poll};

use bytes::Bytes;
use cogzilla_codec::DecodedTile;

use crate::backend::IoError;
use crate::budget::{ByteBudget, EvictTarget, SampledCandidates};
use crate::sync_map::SyncMap;

/// Target-agnostic singleflight notifier: delegates to `tokio::sync::Notify` under `native-io`
/// and uses a lightweight generation counter + waker list under `!native-io` / `wasm32`.
pub struct SingleflightNotify {
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    inner: tokio::sync::Notify,
    #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
    state: RefCell<(u64, Vec<std::task::Waker>)>,
    #[cfg(all(
        not(all(feature = "native-io", not(target_arch = "wasm32"))),
        not(all(target_arch = "wasm32", not(target_feature = "atomics")))
    ))]
    state: Mutex<(u64, Vec<std::task::Waker>)>,
}

impl std::fmt::Debug for SingleflightNotify {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SingleflightNotify").finish_non_exhaustive()
    }
}

impl SingleflightNotify {
    pub fn new() -> Self {
        Self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            inner: tokio::sync::Notify::new(),
            #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
            state: RefCell::new((0, Vec::new())),
            #[cfg(all(
                not(all(feature = "native-io", not(target_arch = "wasm32"))),
                not(all(target_arch = "wasm32", not(target_feature = "atomics")))
            ))]
            state: Mutex::new((0, Vec::new())),
        }
    }

    pub fn notify_waiters(&self) {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.inner.notify_waiters();
        }
        #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
        {
            let wakers = {
                let mut guard = self.state.borrow_mut();
                guard.0 = guard.0.wrapping_add(1);
                std::mem::take(&mut guard.1)
            };
            for w in wakers {
                w.wake();
            }
        }
        #[cfg(all(
            not(all(feature = "native-io", not(target_arch = "wasm32"))),
            not(all(target_arch = "wasm32", not(target_feature = "atomics")))
        ))]
        {
            let wakers = {
                let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                guard.0 = guard.0.wrapping_add(1);
                std::mem::take(&mut guard.1)
            };
            for w in wakers {
                w.wake();
            }
        }
    }

    pub fn notified(&self) -> SingleflightNotified<'_> {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.inner.notified()
        }
        #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
        {
            let start_gen = self.state.borrow().0;
            SingleflightNotified {
                notify: self,
                start_gen,
            }
        }
        #[cfg(all(
            not(all(feature = "native-io", not(target_arch = "wasm32"))),
            not(all(target_arch = "wasm32", not(target_feature = "atomics")))
        ))]
        {
            let start_gen = self.state.lock().unwrap_or_else(|e| e.into_inner()).0;
            SingleflightNotified {
                notify: self,
                start_gen,
            }
        }
    }
}

impl Default for SingleflightNotify {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub type SingleflightNotified<'a> = tokio::sync::futures::Notified<'a>;

#[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
pub struct SingleflightNotified<'a> {
    notify: &'a SingleflightNotify,
    start_gen: u64,
}

#[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
impl std::fmt::Debug for SingleflightNotified<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SingleflightNotified").finish_non_exhaustive()
    }
}

#[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
impl SingleflightNotified<'_> {
    pub fn enable(self: Pin<&mut Self>) -> bool {
        // `start_gen` is captured eagerly in `notified()`.
        false
    }
}

#[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
impl Future for SingleflightNotified<'_> {
    type Output = ();

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
        let mut guard = self.notify.state.borrow_mut();
        #[cfg(not(all(target_arch = "wasm32", not(target_feature = "atomics"))))]
        let mut guard = self.notify.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.0 != self.start_gen {
            Poll::Ready(())
        } else {
            guard.1.push(cx.waker().clone());
            Poll::Pending
        }
    }
}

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
    pub notify: SingleflightNotify,
    #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
    outcome: RefCell<Option<Result<Arc<DecodedTile>, Arc<IoError>>>>,
    #[cfg(not(all(target_arch = "wasm32", not(target_feature = "atomics"))))]
    outcome: Mutex<Option<Result<Arc<DecodedTile>, Arc<IoError>>>>,
}

impl std::fmt::Debug for InFlightBlock {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InFlightBlock").finish_non_exhaustive()
    }
}

impl InFlightBlock {
    fn new() -> Self {
        Self {
            notify: SingleflightNotify::new(),
            #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
            outcome: RefCell::new(None),
            #[cfg(not(all(target_arch = "wasm32", not(target_feature = "atomics"))))]
            outcome: Mutex::new(None),
        }
    }

    pub fn notified(&self) -> SingleflightNotified<'_> {
        self.notify.notified()
    }

    pub fn take_outcome(&self) -> Option<Result<Arc<DecodedTile>, Arc<IoError>>> {
        #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
        {
            self.outcome.borrow().clone()
        }
        #[cfg(not(all(target_arch = "wasm32", not(target_feature = "atomics"))))]
        {
            self.outcome
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
        }
    }

    fn set_outcome(&self, res: Result<Arc<DecodedTile>, Arc<IoError>>) {
        #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
        {
            *self.outcome.borrow_mut() = Some(res);
        }
        #[cfg(not(all(target_arch = "wasm32", not(target_feature = "atomics"))))]
        {
            *self.outcome.lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
        }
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
    map: SyncMap<BlockKey, CacheEntry>,
    budget: ByteBudget,
    /// Optional peer L2 compressed-block cache sharing the same total RAM cache budget.
    peer_raw: Option<Arc<RawBlockCache>>,
    pub hits: AtomicU64,
    pub misses: AtomicU64,
    pub coalesced_waiters: AtomicU64,
}

impl std::fmt::Debug for SingleflightBlockCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SingleflightBlockCache")
            .field("entries", &self.map.len())
            .field("current_bytes", &self.budget.current_bytes())
            .field("max_bytes", &self.budget.max_bytes())
            .field("hits", &self.hits.load(Ordering::Relaxed))
            .field("misses", &self.misses.load(Ordering::Relaxed))
            .field("coalesced_waiters", &self.coalesced_waiters.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

#[derive(Debug)]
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
            map: SyncMap::with_capacity(2048),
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

    /// Resize the decoded-block cache budget in place, evicting excess `Ready` entries while
    /// preserving all `InFlight` singleflight flights and their waiters.
    pub fn set_max_bytes(&self, max_bytes: usize) {
        self.budget.set_max_bytes(max_bytes as u64);
        self.budget
            .evict_with_limit(self, || self.effective_limit());
    }

    #[inline(always)]
    fn tick(&self) -> u64 {
        self.budget.touch()
    }

    /// Check current state of `key`: `Some(Ok(tile))` if ready, `Some(Err(current_flight))` if
    /// in-flight (returning the live owner's `InFlightBlock`), or `None` if removed/aborted.
    #[inline(always)]
    pub fn peek_state(&self, key: &BlockKey) -> Option<Result<Arc<DecodedTile>, Arc<InFlightBlock>>> {
        self.map.with_value(key, |val| match val {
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
        self.map
            .with_value(key, |val| match val {
                CacheEntry::Ready { tile, last_used } => {
                    self.hits.fetch_add(1, Ordering::Relaxed);
                    self.budget.touch_hit(last_used);
                    Some(tile.clone())
                }
                CacheEntry::InFlight(_) => None,
            })
            .flatten()
    }

    /// Acquire either a cached tile, singleflight ownership to fetch it, or a waiter handle.
    pub fn acquire(&self, key: BlockKey) -> LookupResult {
        if let Some(tile) = self.try_get_fast(&key) {
            return LookupResult::Hit(tile);
        }

        self.map.acquire_or_insert(
            key,
            |val| match val {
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
            || {
                self.misses.fetch_add(1, Ordering::Relaxed);
                #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
                let flight = Arc::new(InFlightBlock::new());
                (CacheEntry::InFlight(flight), LookupResult::Owner)
            },
        )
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

    /// Evict all cached ready blocks belonging to `dataset_id`, leaving in-flight fetches
    /// and all other datasets untouched.
    pub fn evict_dataset(&self, dataset_id: u64) {
        let mut removed_bytes = 0u64;
        self.map.retain(|key, entry| {
            if key.dataset_id != dataset_id {
                return true;
            }
            match entry {
                CacheEntry::InFlight(_) => true,
                CacheEntry::Ready { tile, .. } => {
                    removed_bytes = removed_bytes.saturating_add(tile_bytes(tile) as u64);
                    false
                }
            }
        });
        if removed_bytes > 0 {
            self.budget.sub(removed_bytes);
        }
    }

    pub fn current_bytes(&self) -> usize {
        self.budget.current_bytes_acquire() as usize
    }

    /// Recompute actual Ready bytes in the map (for diagnostics and invariant tests).
    pub fn exact_ready_bytes(&self) -> usize {
        let mut total = 0usize;
        self.map.for_each(|_, val| {
            if let CacheEntry::Ready { tile, .. } = val {
                total += tile_bytes(tile);
            }
        });
        total
    }

    /// Number of currently in-flight entries (should be 0 when idle).
    pub fn in_flight_count(&self) -> usize {
        let mut count = 0usize;
        self.map.for_each(|_, val| {
            if matches!(val, CacheEntry::InFlight(_)) {
                count += 1;
            }
        });
        count
    }
}

impl EvictTarget for SingleflightBlockCache {
    type Key = BlockKey;

    fn candidates(&self) -> Vec<(u64, BlockKey)> {
        let mut out = Vec::new();
        self.map.for_each(|k, val| {
            if let CacheEntry::Ready { last_used, .. } = val {
                out.push((last_used.load(Ordering::Relaxed), *k));
            }
        });
        out
    }

    fn sample_candidates(
        &self,
        start_shard: usize,
        shard_count: usize,
    ) -> Option<SampledCandidates<BlockKey>> {
        let total = self.map.shard_count();
        if total <= 1 {
            return None;
        }
        let mut out = Vec::new();
        self.map
            .for_each_in_shards(start_shard, shard_count, |k, val| {
                if let CacheEntry::Ready { last_used, .. } = val {
                    out.push((last_used.load(Ordering::Relaxed), *k));
                }
            });
        Some((out, total))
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

impl std::fmt::Debug for InFlightGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InFlightGuard")
            .field("key", &self.key)
            .field("done", &self.done)
            .finish_non_exhaustive()
    }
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
/// Range request, multiplying effective RAM cache capacity 2-10x within the same memory budget.
pub struct RawBlockCache {
    map: SyncMap<BlockKey, RawEntry>,
    budget: ByteBudget,
    pub hits: AtomicU64,
    pub misses: AtomicU64,
}

impl std::fmt::Debug for RawBlockCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RawBlockCache")
            .field("entries", &self.map.len())
            .field("current_bytes", &self.budget.current_bytes())
            .field("max_bytes", &self.budget.max_bytes())
            .field("hits", &self.hits.load(Ordering::Relaxed))
            .field("misses", &self.misses.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl RawBlockCache {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            map: SyncMap::new(),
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
        if let Some(bytes) = self.map.with_value(key, |entry| {
            self.hits.fetch_add(1, Ordering::Relaxed);
            self.budget.touch_hit(&entry.last_used);
            entry.bytes.clone()
        }) {
            return Some(bytes);
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        None
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.budget.max_bytes() > 0
    }

    /// Non-touching pre-copy admission check for opportunistic stashing (e.g. bridged gap blocks).
    ///
    /// Returns `true` iff the cache is enabled, `len` satisfies the >=2x compression ratio and
    /// per-entry size cap, and `key` is not already present (without mutating hit/miss counters
    /// or LRU recency).
    #[inline]
    pub fn would_admit(&self, key: &BlockKey, len: usize, decoded_bytes: usize) -> bool {
        let max = self.budget.max_bytes();
        if max == 0 || len == 0 {
            return false;
        }
        if len.saturating_mul(2) > decoded_bytes || (len as u64) > (max / 4).max(1) {
            return false;
        }
        self.map.with_value(key, |_| ()).is_none()
    }

    /// Store raw compressed block bytes if compression ratio is >= 2x and size fits within budget.
    pub fn put(&self, key: BlockKey, bytes: Bytes, decoded_bytes: usize) {
        let max = self.budget.max_bytes();
        if max == 0 || bytes.is_empty() {
            return;
        }
        let len = bytes.len();
        // Only cache genuinely compressed blocks (>= 2x savings vs decoded slab) and cap single entry.
        if len.saturating_mul(2) > decoded_bytes || (len as u64) > (max / 4).max(1) {
            return;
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

    /// Evict all cached raw compressed blocks belonging to `dataset_id`.
    pub fn evict_dataset(&self, dataset_id: u64) {
        let mut removed = 0u64;
        self.map.retain(|key, entry| {
            if key.dataset_id != dataset_id {
                return true;
            }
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
        let mut out = Vec::new();
        self.map.for_each(|k, v| {
            out.push((v.last_used.load(Ordering::Relaxed), *k));
        });
        out
    }

    fn sample_candidates(
        &self,
        start_shard: usize,
        shard_count: usize,
    ) -> Option<SampledCandidates<BlockKey>> {
        let total = self.map.shard_count();
        if total <= 1 {
            return None;
        }
        let mut out = Vec::new();
        self.map
            .for_each_in_shards(start_shard, shard_count, |k, v| {
                out.push((v.last_used.load(Ordering::Relaxed), *k));
            });
        Some((out, total))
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

        // The 17th block pushes the cache over its cap: sharded caches drop the oldest eighth
        // (2 blocks); single-shard builds fall back to a full sweep and drop a quarter (4 blocks).
        let evicted: u32 = if cfg!(all(feature = "native-io", not(target_arch = "wasm32"))) {
            2
        } else {
            4
        };
        insert(&cache, 16);
        for i in 0..evicted {
            assert!(!contains(&cache, i), "block {i} should have been evicted");
        }
        for i in evicted..=16 {
            assert!(contains(&cache, i), "block {i} should have been kept");
        }
        assert_eq!(cache.current_bytes(), (17 - evicted as usize) * BLOCK_BYTES);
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
        // Coldest blocks after touching 0, 2, 3 are 1, 4, 5, 6, ...
        // Sharded caches drop the oldest eighth (2 blocks: 1, 4); single-shard builds drop a
        // quarter (4 blocks: 1, 4, 5, 6).
        let (evicted, kept): (&[u32], &[u32]) =
            if cfg!(all(feature = "native-io", not(target_arch = "wasm32"))) {
                (&[1, 4], &[5, 6])
            } else {
                (&[1, 4, 5, 6], &[7, 8])
            };
        for &i in evicted {
            assert!(!contains(&cache, i), "cold block {i} should have been evicted");
        }
        for &i in kept {
            assert!(contains(&cache, i), "block {i} should have been kept");
        }
        assert_eq!(cache.current_bytes(), (17 - evicted.len()) * BLOCK_BYTES);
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
}
