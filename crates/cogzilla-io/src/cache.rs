use std::future::Future;
use std::hash::Hash;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicU64, Ordering};
use std::task::{Context, Poll};

use bytes::Bytes;
use cogzilla_codec::DecodedTile;

use crate::backend::IoError;
use crate::budget::{ByteBudget, EvictTarget};

/// Target-agnostic singleflight notifier: delegates to `tokio::sync::Notify` under `native-io`
/// and uses a lightweight generation counter + waker list under `!native-io` / `wasm32`.
pub struct SingleflightNotify {
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    inner: tokio::sync::Notify,
    #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
    state: Mutex<(u64, Vec<std::task::Waker>)>,
}

impl SingleflightNotify {
    pub fn new() -> Self {
        Self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            inner: tokio::sync::Notify::new(),
            #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
            state: Mutex::new((0, Vec::new())),
        }
    }

    pub fn notify_waiters(&self) {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.inner.notify_waiters();
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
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
            SingleflightNotified {
                inner: self.inner.notified(),
            }
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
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

pub struct SingleflightNotified<'a> {
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    inner: tokio::sync::futures::Notified<'a>,
    #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
    notify: &'a SingleflightNotify,
    #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
    start_gen: u64,
}

impl SingleflightNotified<'_> {
    pub fn enable(self: Pin<&mut Self>) -> bool {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            // SAFETY: structural projection to pinned `inner` field.
            let inner = unsafe { self.map_unchecked_mut(|s| &mut s.inner) };
            inner.enable()
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            // `start_gen` is captured eagerly in `notified()`.
            false
        }
    }
}

impl Future for SingleflightNotified<'_> {
    type Output = ();

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            // SAFETY: structural projection to pinned `inner` field.
            let inner = unsafe { self.map_unchecked_mut(|s| &mut s.inner) };
            inner.poll(cx)
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            let mut guard = self.notify.state.lock().unwrap_or_else(|e| e.into_inner());
            if guard.0 != self.start_gen {
                Poll::Ready(())
            } else {
                guard.1.push(cx.waker().clone());
                Poll::Pending
            }
        }
    }
}

/// Target-agnostic concurrent map backend: sharded `DashMap` with `ahash` on `native-io`,
/// and `std::sync::RwLock<HashMap>` on `!native-io` / `wasm32` (avoiding `ahash` -> `getrandom`).
struct MapBackend<K, V> {
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    inner: dashmap::DashMap<K, V, ahash::RandomState>,
    #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
    inner: std::sync::RwLock<std::collections::HashMap<K, V>>,
}

impl<K: Eq + Hash, V> MapBackend<K, V> {
    fn new() -> Self {
        Self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            inner: dashmap::DashMap::with_hasher(ahash::RandomState::new()),
            #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
            inner: std::sync::RwLock::new(std::collections::HashMap::new()),
        }
    }

    fn with_capacity(cap: usize) -> Self {
        Self {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            inner: dashmap::DashMap::with_capacity_and_hasher(cap, ahash::RandomState::new()),
            #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
            inner: std::sync::RwLock::new(std::collections::HashMap::with_capacity(cap)),
        }
    }

    #[inline(always)]
    fn get_with<R>(&self, key: &K, f: impl FnOnce(&V) -> R) -> Option<R> {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.inner.get(key).map(|entry| f(entry.value()))
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            let guard = self.inner.read().unwrap_or_else(|e| e.into_inner());
            guard.get(key).map(f)
        }
    }

    #[inline(always)]
    fn acquire_or_insert<R>(
        &self,
        key: K,
        on_occupied: impl FnOnce(&V) -> R,
        make_vacant: impl FnOnce() -> (V, R),
    ) -> R {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            use dashmap::mapref::entry::Entry;
            match self.inner.entry(key) {
                Entry::Occupied(occ) => on_occupied(occ.get()),
                Entry::Vacant(vac) => {
                    let (v, res) = make_vacant();
                    vac.insert(v);
                    res
                }
            }
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            use std::collections::hash_map::Entry;
            let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
            match guard.entry(key) {
                Entry::Occupied(occ) => on_occupied(occ.get()),
                Entry::Vacant(vac) => {
                    let (v, res) = make_vacant();
                    vac.insert(v);
                    res
                }
            }
        }
    }

    #[inline(always)]
    fn insert(&self, key: K, val: V) -> Option<V> {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.inner.insert(key, val)
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            self.inner.write().unwrap_or_else(|e| e.into_inner()).insert(key, val)
        }
    }

    #[inline(always)]
    fn remove(&self, key: &K) -> Option<(K, V)> {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.inner.remove(key)
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            self.inner.write().unwrap_or_else(|e| e.into_inner()).remove_entry(key)
        }
    }

    #[inline(always)]
    fn remove_if(&self, key: &K, pred: impl FnOnce(&K, &V) -> bool) -> Option<(K, V)> {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.inner.remove_if(key, pred)
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
            let should_remove = guard.get_key_value(key).is_some_and(|(k, v)| pred(k, v));
            if should_remove {
                guard.remove_entry(key)
            } else {
                None
            }
        }
    }

    fn retain(&self, mut f: impl FnMut(&K, &mut V) -> bool) {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.inner.retain(|k, v| f(k, v));
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            self.inner.write().unwrap_or_else(|e| e.into_inner()).retain(|k, v| f(k, v));
        }
    }

    fn for_each(&self, mut f: impl FnMut(&K, &V)) {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            for item in self.inner.iter() {
                f(item.key(), item.value());
            }
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            let guard = self.inner.read().unwrap_or_else(|e| e.into_inner());
            for (k, v) in guard.iter() {
                f(k, v);
            }
        }
    }

    #[cfg(test)]
    fn contains_key(&self, key: &K) -> bool {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            self.inner.contains_key(key)
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        {
            self.inner.read().unwrap_or_else(|e| e.into_inner()).contains_key(key)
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
    outcome: Mutex<Option<Result<Arc<DecodedTile>, Arc<IoError>>>>,
}

impl InFlightBlock {
    fn new() -> Self {
        Self {
            notify: SingleflightNotify::new(),
            outcome: Mutex::new(None),
        }
    }

    pub fn notified(&self) -> SingleflightNotified<'_> {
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
    map: MapBackend<BlockKey, CacheEntry>,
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
            map: MapBackend::with_capacity(2048),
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
        self.map.get_with(key, |val| match val {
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
            .get_with(key, |val| match val {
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
                (
                    CacheEntry::InFlight(Arc::new(InFlightBlock::new())),
                    LookupResult::Owner,
                )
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
    map: MapBackend<BlockKey, RawEntry>,
    budget: ByteBudget,
    pub hits: AtomicU64,
    pub misses: AtomicU64,
}

impl RawBlockCache {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            map: MapBackend::new(),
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
        if let Some(bytes) = self.map.get_with(key, |entry| {
            self.hits.fetch_add(1, Ordering::Relaxed);
            self.budget.touch_hit(&entry.last_used);
            entry.bytes.clone()
        }) {
            return Some(bytes);
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        None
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
}
