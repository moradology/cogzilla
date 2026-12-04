#![forbid(unsafe_code)]

#[cfg(any(test, not(all(feature = "native-io", not(target_arch = "wasm32")))))]
use std::future::Future;
#[cfg(any(test, not(all(feature = "native-io", not(target_arch = "wasm32")))))]
use std::pin::Pin;
#[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
use std::cell::RefCell;
#[cfg(not(all(target_arch = "wasm32", not(target_feature = "atomics"))))]
use std::sync::Mutex;
use std::sync::{Arc, RwLock};
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(any(test, not(all(feature = "native-io", not(target_arch = "wasm32")))))]
use std::task::{Context, Poll};

use bytes::Bytes;
use cogzilla_codec::DecodedTile;

use crate::backend::IoError;
use crate::budget::{ByteBudget, EvictTarget, SampledCandidates};
use crate::sync_map::SyncMap;

#[cfg(any(test, not(all(feature = "native-io", not(target_arch = "wasm32")))))]
struct PortableNotifyState {
    generation: u64,
    next_id: u64,
    wakers: Vec<(u64, std::task::Waker)>,
}

#[cfg(any(test, not(all(feature = "native-io", not(target_arch = "wasm32")))))]
impl PortableNotifyState {
    fn new() -> Self {
        Self {
            generation: 0,
            next_id: 1,
            wakers: Vec::new(),
        }
    }
}

/// Portable generation-counted singleflight notifier with per-waiter registration and
/// unregister-on-drop cleanup so cancelled or repolled waiters never retain wakers (#1662).
#[cfg(any(test, not(all(feature = "native-io", not(target_arch = "wasm32")))))]
pub(crate) struct PortableNotify {
    #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
    state: RefCell<PortableNotifyState>,
    #[cfg(not(all(target_arch = "wasm32", not(target_feature = "atomics"))))]
    state: Mutex<PortableNotifyState>,
}

#[cfg(any(test, not(all(feature = "native-io", not(target_arch = "wasm32")))))]
impl PortableNotify {
    fn new() -> Self {
        Self {
            #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
            state: RefCell::new(PortableNotifyState::new()),
            #[cfg(not(all(target_arch = "wasm32", not(target_feature = "atomics"))))]
            state: Mutex::new(PortableNotifyState::new()),
        }
    }

    fn with_state<R>(&self, f: impl FnOnce(&mut PortableNotifyState) -> R) -> R {
        #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
        {
            f(&mut self.state.borrow_mut())
        }
        #[cfg(not(all(target_arch = "wasm32", not(target_feature = "atomics"))))]
        {
            f(&mut self.state.lock().unwrap_or_else(|e| e.into_inner()))
        }
    }

    pub(crate) fn notify_waiters(&self) {
        let wakers = self.with_state(|st| {
            st.generation = st.generation.wrapping_add(1);
            std::mem::take(&mut st.wakers)
        });
        for (_, w) in wakers {
            w.wake();
        }
    }

    pub(crate) fn notified(&self) -> PortableNotified<'_> {
        let start_gen = self.with_state(|st| st.generation);
        PortableNotified {
            notify: self,
            start_gen,
            reg_id: None,
        }
    }
}

#[cfg(any(test, not(all(feature = "native-io", not(target_arch = "wasm32")))))]
pub struct PortableNotified<'a> {
    notify: &'a PortableNotify,
    start_gen: u64,
    reg_id: Option<u64>,
}

#[cfg(any(test, not(all(feature = "native-io", not(target_arch = "wasm32")))))]
impl std::fmt::Debug for PortableNotified<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PortableNotified").finish_non_exhaustive()
    }
}

#[cfg(any(test, not(all(feature = "native-io", not(target_arch = "wasm32")))))]
impl PortableNotified<'_> {
    pub fn enable(self: Pin<&mut Self>) -> bool {
        // `start_gen` is captured eagerly in `notified()`.
        false
    }
}

#[cfg(any(test, not(all(feature = "native-io", not(target_arch = "wasm32")))))]
impl Future for PortableNotified<'_> {
    type Output = ();

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        let this = self.as_mut().get_mut();
        // Drop any replaced waker *after* releasing the state lock/RefCell borrow so a re-entrant
        // waker destructor can never deadlock or trigger BorrowMutError (#1662).
        let (poll_res, retired_waker) = this.notify.with_state(|st| {
            if st.generation != this.start_gen {
                this.reg_id = None;
                return (Poll::Ready(()), None);
            }
            let mut retired = None;
            if let Some(id) = this.reg_id {
                if let Some((_, existing)) = st.wakers.iter_mut().find(|(eid, _)| *eid == id) {
                    if !existing.will_wake(cx.waker()) {
                        retired = Some(std::mem::replace(existing, cx.waker().clone()));
                    }
                } else {
                    st.wakers.push((id, cx.waker().clone()));
                }
            } else {
                let id = st.next_id;
                st.next_id = st.next_id.wrapping_add(1).max(1);
                st.wakers.push((id, cx.waker().clone()));
                this.reg_id = Some(id);
            }
            (Poll::Pending, retired)
        });
        drop(retired_waker);
        poll_res
    }
}

#[cfg(any(test, not(all(feature = "native-io", not(target_arch = "wasm32")))))]
impl Drop for PortableNotified<'_> {
    fn drop(&mut self) {
        if let Some(id) = self.reg_id.take() {
            // Move removed waker out and drop it outside the lock/RefCell borrow (#1662).
            let removed = self.notify.with_state(|st| {
                st.wakers
                    .iter()
                    .position(|(eid, _)| *eid == id)
                    .map(|idx| st.wakers.swap_remove(idx).1)
            });
            drop(removed);
        }
    }
}

/// Target-agnostic singleflight notifier: delegates to `tokio::sync::Notify` under `native-io`
/// and uses `PortableNotify` under `!native-io` / `wasm32`.
pub struct SingleflightNotify {
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    inner: tokio::sync::Notify,
    #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
    inner: PortableNotify,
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
            #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
            inner: PortableNotify::new(),
        }
    }

    pub fn notify_waiters(&self) {
        self.inner.notify_waiters();
    }

    pub fn notified(&self) -> SingleflightNotified<'_> {
        self.inner.notified()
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
pub type SingleflightNotified<'a> = PortableNotified<'a>;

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
    start_epoch: u64,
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
    fn new(start_epoch: u64) -> Self {
        Self {
            notify: SingleflightNotify::new(),
            start_epoch,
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
    /// Monotonically incremented on every [`Self::clear`] under `publish_lock.write()` so
    /// pre-clear singleflight leaders cannot publish stale tiles after invalidation.
    clear_epoch: AtomicU64,
    /// Serializes invalidation (`clear`, `evict_dataset` taking `.write()`) against singleflight
    /// miss registration and tile publication (`acquire` miss path, `complete`, `complete_flight`
    /// taking `.read()`). Lock order: `publish_lock` -> `map` shard -> `flight.outcome`;
    /// `flight.notify` is always signalled after releasing all locks.
    publish_lock: RwLock<()>,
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
    /// Caller owns the miss and MUST wrap the returned flight in [`SingleflightBlockCache::guard`]
    /// (or call `complete`, `fail`, or `abort`).
    Owner(Arc<InFlightBlock>),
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
            clear_epoch: AtomicU64::new(0),
            publish_lock: RwLock::new(()),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            coalesced_waiters: AtomicU64::new(0),
        }
    }

    /// Current invalidation epoch incremented on every [`Self::clear`].
    #[inline]
    pub fn clear_epoch(&self) -> u64 {
        self.clear_epoch.load(Ordering::Acquire)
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

        let _publish_guard = self.publish_lock.read().unwrap_or_else(|e| e.into_inner());
        let start_epoch = self.clear_epoch.load(Ordering::Acquire);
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
                let flight = Arc::new(InFlightBlock::new(start_epoch));
                let owner_flight = flight.clone();
                (CacheEntry::InFlight(flight), LookupResult::Owner(owner_flight))
            },
        )
    }

    /// Complete an in-flight fetch, storing the decoded tile and waking all singleflight waiters.
    pub fn complete(&self, key: BlockKey, tile: Arc<DecodedTile>) {
        let new_bytes = tile_bytes(&tile) as u64;
        let (flight, now_bytes) = {
            let _publish_guard = self.publish_lock.read().unwrap_or_else(|e| e.into_inner());
            // Account for `new_bytes` *before* making the entry visible in `self.map` so a
            // concurrent eviction can never subtract `new_bytes` before we add it (which would
            // clamp `saturating_sub` to 0 and permanently leak `new_bytes` into `current_bytes`).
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
            if let Some(ref f) = flight {
                f.set_outcome(Ok(tile));
            }
            if old_bytes > 0 {
                now_bytes = self.budget.sub(old_bytes);
            }
            (flight, now_bytes)
        };
        if let Some(f) = flight {
            f.notify.notify_waiters();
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

    /// Identity- and epoch-checked completion for an [`InFlightGuard`]: publishes `tile` into
    /// `self.map` only if `clear_epoch` matches `flight.start_epoch` AND `flight` is still the
    /// active `InFlight` entry under `publish_lock.read()`, and unconditionally sets `flight`'s
    /// outcome and wakes all enrolled waiters (#1662).
    fn complete_flight(
        &self,
        key: BlockKey,
        flight: &Arc<InFlightBlock>,
        tile: Arc<DecodedTile>,
    ) {
        let new_bytes = tile_bytes(&tile) as u64;
        let stamp = self.tick();
        // Guard ready-cache publication with `publish_lock.read()` + BOTH `clear_epoch` AND active
        // flight identity in `self.map` (matching `clear()` / `evict_dataset()`'s
        // `publish_lock.write()` -> shard lock order) so a pre-clear or pre-evict leader can never
        // publish stale tiles or inflate `budget` after invalidation.
        let now_bytes = {
            let _publish_guard = self.publish_lock.read().unwrap_or_else(|e| e.into_inner());
            if self.clear_epoch.load(Ordering::Acquire) == flight.start_epoch {
                self.map
                    .with_value_mut(&key, |entry| match entry {
                        CacheEntry::InFlight(cur) if Arc::ptr_eq(cur, flight) => {
                            let now = self.budget.add(new_bytes);
                            flight.set_outcome(Ok(tile.clone()));
                            *entry = CacheEntry::Ready {
                                tile: tile.clone(),
                                last_used: AtomicU64::new(stamp),
                            };
                            Some(now)
                        }
                        _ => None,
                    })
                    .flatten()
            } else {
                None
            }
        };
        if now_bytes.is_none() {
            flight.set_outcome(Ok(tile));
        }
        flight.notify.notify_waiters();
        if let Some(now) = now_bytes {
            let limit = self.effective_limit();
            if now > limit {
                self.budget.evict_to_limit(self, limit);
            }
        }
    }

    /// Identity-checked failure for an [`InFlightGuard`]: records `err` on `flight`, removes
    /// `key` only if `flight` is still the active entry, and unconditionally wakes waiters (#1662).
    fn fail_flight(&self, key: &BlockKey, flight: &Arc<InFlightBlock>, err: Arc<IoError>) {
        flight.set_outcome(Err(err));
        self.map.remove_if(key, |_, v| {
            matches!(v, CacheEntry::InFlight(cur) if Arc::ptr_eq(cur, flight))
        });
        flight.notify.notify_waiters();
    }

    /// Identity-checked abort for an [`InFlightGuard`]: removes `key` only if `flight` is still
    /// the active entry, and unconditionally wakes waiters (#1662).
    fn abort_flight(&self, key: &BlockKey, flight: &Arc<InFlightBlock>) {
        self.map.remove_if(key, |_, v| {
            matches!(v, CacheEntry::InFlight(cur) if Arc::ptr_eq(cur, flight))
        });
        flight.notify.notify_waiters();
    }

    /// Create an RAII guard pinned to `flight` that automatically aborts on `Drop` (e.g. HTTP
    /// client disconnect or panic) unless `complete(tile)` or `fail(err)` is called.
    pub fn guard(self: &Arc<Self>, key: BlockKey, flight: Arc<InFlightBlock>) -> InFlightGuard {
        InFlightGuard {
            cache: self.clone(),
            key,
            flight,
            done: false,
        }
    }

    /// Clear all cached Ready blocks and detach active InFlight singleflight entries under
    /// `publish_lock.write()`, bumping `clear_epoch` so pre-clear leaders cannot publish stale
    /// tiles after invalidation while parked waiters are woken cleanly without deadlocking.
    pub fn clear(&self) {
        let mut removed_bytes = 0u64;
        let mut detached_flights: Vec<Arc<InFlightBlock>> = Vec::new();
        {
            let _publish_guard = self.publish_lock.write().unwrap_or_else(|e| e.into_inner());
            self.clear_epoch.fetch_add(1, Ordering::AcqRel);
            self.map.retain(|_, entry| match entry {
                CacheEntry::InFlight(f) => {
                    detached_flights.push(f.clone());
                    false
                }
                CacheEntry::Ready { tile, .. } => {
                    removed_bytes = removed_bytes.saturating_add(tile_bytes(tile) as u64);
                    false
                }
            });
            if removed_bytes > 0 {
                self.budget.sub(removed_bytes);
            }
        }
        for flight in detached_flights {
            flight.notify.notify_waiters();
        }
    }

    /// Evict all cached ready blocks and detach active in-flight singleflight entries belonging
    /// to `dataset_id` under `publish_lock.write()`, waking parked waiters on detached flights
    /// while leaving all other datasets untouched.
    pub fn evict_dataset(&self, dataset_id: u64) {
        let mut removed_bytes = 0u64;
        let mut detached_flights: Vec<Arc<InFlightBlock>> = Vec::new();
        {
            let _publish_guard = self.publish_lock.write().unwrap_or_else(|e| e.into_inner());
            self.map.retain(|key, entry| {
                if key.dataset_id != dataset_id {
                    return true;
                }
                match entry {
                    CacheEntry::InFlight(f) => {
                        detached_flights.push(f.clone());
                        false
                    }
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
        for flight in detached_flights {
            flight.notify.notify_waiters();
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
    flight: Arc<InFlightBlock>,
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
        self.cache.complete_flight(self.key, &self.flight, tile);
    }

    pub fn fail(mut self, err: Arc<IoError>) {
        self.done = true;
        self.cache.fail_flight(&self.key, &self.flight, err);
    }

    pub fn key(&self) -> BlockKey {
        self.key
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        if !self.done {
            self.cache.abort_flight(&self.key, &self.flight);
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

    fn block_with_value(val: f32) -> Arc<DecodedTile> {
        Arc::new(DecodedTile {
            bands: vec![DecodedBand {
                data: AlignedF32Slab::filled(BLOCK_FLOATS, val).into(),
                width: 32,
                height: 32,
                stats: BlockStats {
                    all_nodata: false,
                    no_nodata: true,
                    min: val,
                    max: val,
                },
            }],
        })
    }

    fn block() -> Arc<DecodedTile> {
        block_with_value(1.0)
    }

    fn key_for_dataset(dataset_id: u64, tile_idx: u32) -> BlockKey {
        BlockKey {
            dataset_id,
            ifd_idx: 0,
            tile_idx,
        }
    }

    fn first_sample(tile: &DecodedTile) -> f32 {
        tile.bands[0].stats.min
    }

    fn insert(cache: &SingleflightBlockCache, i: u32) {
        assert!(matches!(cache.acquire(key(i)), LookupResult::Owner(_)));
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
        assert!(matches!(cache.acquire(key(999)), LookupResult::Owner(_)));
        for i in 0..64 {
            insert(&cache, i);
        }
        assert!(matches!(cache.acquire(key(999)), LookupResult::Wait(_)));
    }

    #[test]
    fn clear_detaches_in_flight_entries_and_zeros_ready_bytes() {
        let cache = SingleflightBlockCache::new(8 * BLOCK_BYTES);
        insert(&cache, 1);
        insert(&cache, 2);
        assert_eq!(cache.current_bytes(), 2 * BLOCK_BYTES);
        let epoch_before = cache.clear_epoch();
        assert!(matches!(cache.acquire(key(99)), LookupResult::Owner(_)));
        cache.clear();
        assert_eq!(cache.clear_epoch(), epoch_before + 1);
        assert_eq!(cache.current_bytes(), 0);
        assert_eq!(cache.in_flight_count(), 0);
        assert!(!contains(&cache, 1));
        assert!(!contains(&cache, 99));
        assert!(
            matches!(cache.acquire(key(99)), LookupResult::Owner(_)),
            "post-clear acquire must elect a fresh leader instead of joining a pre-clear flight"
        );
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[tokio::test]
    async fn clear_blocks_stale_in_flight_leader_publish_and_wakes_waiter() {
        let cache = Arc::new(SingleflightBlockCache::new(8 * BLOCK_BYTES));
        let k1 = key(42);
        let LookupResult::Owner(f1) = cache.acquire(k1) else {
            panic!("expected Owner");
        };
        let guard1 = cache.guard(k1, f1.clone());
        let LookupResult::Wait(waiter_f1) = cache.acquire(k1) else {
            panic!("expected Wait");
        };

        let notified_on_clear = waiter_f1.notified();
        tokio::pin!(notified_on_clear);
        notified_on_clear.as_mut().enable();

        // Clear while leader 1 is in-flight: must detach f1 and wake parked waiters.
        cache.clear();
        tokio::time::timeout(std::time::Duration::from_millis(200), notified_on_clear)
            .await
            .expect("clear() must wake waiters parked on detached flights");
        assert!(cache.peek_state(&k1).is_none());
        assert_eq!(cache.in_flight_count(), 0);

        // Even if a follower re-parks on the old flight handle before leader 1 finishes,
        // leader 1's completion must still wake it and deliver the outcome without caching stale data.
        let notified_on_complete = waiter_f1.notified();
        tokio::pin!(notified_on_complete);
        notified_on_complete.as_mut().enable();

        guard1.complete(block_with_value(1.0));
        tokio::time::timeout(std::time::Duration::from_millis(200), notified_on_complete)
            .await
            .expect("detached leader completion must still wake followers");
        match waiter_f1.take_outcome() {
            Some(Ok(tile)) => assert_eq!(first_sample(&tile), 1.0),
            other => panic!("expected Ok(stale tile) on detached flight outcome, got {other:?}"),
        }
        assert!(
            cache.try_get_fast(&k1).is_none(),
            "pre-clear leader must not publish stale tile into cache"
        );
        assert_eq!(cache.current_bytes(), 0);
        assert_eq!(cache.exact_ready_bytes(), 0);

        // Replacement-leader race: post-clear leader publishes fresh tile; late pre-clear leader
        // must not overwrite it or corrupt byte accounting.
        let k2 = key(43);
        let LookupResult::Owner(stale_f) = cache.acquire(k2) else {
            panic!("expected Owner");
        };
        let stale_guard = cache.guard(k2, stale_f);
        cache.clear();

        let LookupResult::Owner(fresh_f) = cache.acquire(k2) else {
            panic!("expected fresh post-clear Owner");
        };
        let fresh_guard = cache.guard(k2, fresh_f);
        fresh_guard.complete(block_with_value(2.0));
        stale_guard.complete(block_with_value(99.0));

        let cached = cache
            .try_get_fast(&k2)
            .expect("fresh post-clear tile must remain cached");
        assert_eq!(first_sample(&cached), 2.0);
        assert_eq!(cache.current_bytes(), BLOCK_BYTES);
        assert_eq!(cache.exact_ready_bytes(), BLOCK_BYTES);
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[tokio::test]
    async fn evict_dataset_blocks_stale_in_flight_leader_publish_and_preserves_other_datasets() {
        let cache = Arc::new(SingleflightBlockCache::new(8 * BLOCK_BYTES));
        let ds1_ready = key_for_dataset(1, 1);
        let ds1_inflight = key_for_dataset(1, 2);
        let ds2_ready = key_for_dataset(2, 1);
        let ds2_inflight = key_for_dataset(2, 2);

        // Seed ready tiles in both datasets.
        assert!(matches!(cache.acquire(ds1_ready), LookupResult::Owner(_)));
        cache.complete(ds1_ready, block_with_value(1.0));
        assert!(matches!(cache.acquire(ds2_ready), LookupResult::Owner(_)));
        cache.complete(ds2_ready, block_with_value(2.0));
        assert_eq!(cache.current_bytes(), 2 * BLOCK_BYTES);

        // Start in-flight leaders in both datasets, plus a waiter on dataset 1.
        let LookupResult::Owner(f1) = cache.acquire(ds1_inflight) else {
            panic!("expected Owner for ds1");
        };
        let guard1 = cache.guard(ds1_inflight, f1);
        let LookupResult::Wait(waiter_f1) = cache.acquire(ds1_inflight) else {
            panic!("expected Wait for ds1");
        };
        let LookupResult::Owner(f2) = cache.acquire(ds2_inflight) else {
            panic!("expected Owner for ds2");
        };
        let guard2 = cache.guard(ds2_inflight, f2.clone());

        let notified_on_evict = waiter_f1.notified();
        tokio::pin!(notified_on_evict);
        notified_on_evict.as_mut().enable();

        // Evict dataset 1: must remove ds1 ready + detach ds1 inflight and wake ds1 waiter,
        // while leaving dataset 2's ready and in-flight entries intact.
        cache.evict_dataset(1);
        tokio::time::timeout(std::time::Duration::from_millis(200), notified_on_evict)
            .await
            .expect("evict_dataset() must wake waiters on detached flights");
        assert!(cache.try_get_fast(&ds1_ready).is_none());
        assert!(cache.peek_state(&ds1_inflight).is_none());
        assert!(cache.try_get_fast(&ds2_ready).is_some());
        match cache.peek_state(&ds2_inflight) {
            Some(Err(live)) => assert!(Arc::ptr_eq(&live, &f2), "ds2 flight must stay live"),
            other => panic!("expected live ds2 flight, got {other:?}"),
        }
        assert_eq!(cache.current_bytes(), BLOCK_BYTES);

        // Pre-evict dataset 1 leader completes: must not publish stale tile into cache,
        // while still delivering its outcome to its own waiter.
        let notified_on_complete = waiter_f1.notified();
        tokio::pin!(notified_on_complete);
        notified_on_complete.as_mut().enable();

        guard1.complete(block_with_value(10.0));
        tokio::time::timeout(std::time::Duration::from_millis(200), notified_on_complete)
            .await
            .expect("detached ds1 leader completion must still wake followers");
        match waiter_f1.take_outcome() {
            Some(Ok(tile)) => assert_eq!(first_sample(&tile), 10.0),
            other => panic!("expected Ok(stale tile) on detached ds1 flight, got {other:?}"),
        }
        assert!(
            cache.try_get_fast(&ds1_inflight).is_none(),
            "pre-evict leader must not publish stale tile into cache"
        );
        assert_eq!(cache.current_bytes(), BLOCK_BYTES);
        assert_eq!(cache.exact_ready_bytes(), BLOCK_BYTES);

        // Untouched dataset 2 leader completes normally and publishes its tile.
        guard2.complete(block_with_value(20.0));
        let cached_ds2 = cache
            .try_get_fast(&ds2_inflight)
            .expect("untouched ds2 leader must publish normally");
        assert_eq!(first_sample(&cached_ds2), 20.0);
        assert_eq!(cache.current_bytes(), 2 * BLOCK_BYTES);
        assert_eq!(cache.exact_ready_bytes(), 2 * BLOCK_BYTES);

        // Replacement-leader race on dataset 1 after evict_dataset(1).
        let ds1_race = key_for_dataset(1, 3);
        let LookupResult::Owner(stale_f) = cache.acquire(ds1_race) else {
            panic!("expected Owner");
        };
        let stale_guard = cache.guard(ds1_race, stale_f);
        cache.evict_dataset(1);

        let LookupResult::Owner(fresh_f) = cache.acquire(ds1_race) else {
            panic!("expected fresh post-evict Owner");
        };
        let fresh_guard = cache.guard(ds1_race, fresh_f);
        fresh_guard.complete(block_with_value(30.0));
        stale_guard.complete(block_with_value(99.0));

        let cached_fresh = cache
            .try_get_fast(&ds1_race)
            .expect("fresh post-evict tile must remain cached");
        assert_eq!(first_sample(&cached_fresh), 30.0);
        assert_eq!(cache.current_bytes(), 3 * BLOCK_BYTES);
        assert_eq!(cache.exact_ready_bytes(), 3 * BLOCK_BYTES);
    }

    #[test]
    fn singleflight_fail_broadcasts_error_while_drop_signals_cancellation() {
        let cache = Arc::new(SingleflightBlockCache::new(8 * BLOCK_BYTES));
        // 1. Explicit fail() delivers Err(Arc<IoError>) directly to parked waiters.
        let LookupResult::Owner(f1) = cache.acquire(key(1)) else {
            panic!("expected Owner");
        };
        let guard = cache.guard(key(1), f1);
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
        let LookupResult::Owner(f2) = cache.acquire(key(2)) else {
            panic!("expected Owner");
        };
        let guard2 = cache.guard(key(2), f2);
        let LookupResult::Wait(flight2) = cache.acquire(key(2)) else {
            panic!("expected Wait");
        };
        drop(guard2);
        assert!(flight2.take_outcome().is_none());
        assert!(cache.peek_state(&key(2)).is_none());
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[tokio::test]
    async fn detached_inflight_guard_drop_wakes_old_waiter_and_preserves_new_leader_1662() {
        let cache = Arc::new(SingleflightBlockCache::new(8 * BLOCK_BYTES));
        let LookupResult::Owner(f1) = cache.acquire(key(10)) else {
            panic!("expected Owner");
        };
        let guard1 = cache.guard(key(10), f1.clone());
        let LookupResult::Wait(waiter_f1) = cache.acquire(key(10)) else {
            panic!("expected Wait");
        };

        let notified = waiter_f1.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();

        // Detach f1 directly from the map WITHOUT notifying waiters, then install a second leader.
        let _ = cache.map.remove(&key(10));
        let LookupResult::Owner(f2) = cache.acquire(key(10)) else {
            panic!("expected second Owner");
        };
        let _guard2 = cache.guard(key(10), f2.clone());

        // Dropping stale guard1 must wake f1's waiters AND must NOT evict f2's live slot.
        drop(guard1);
        tokio::time::timeout(std::time::Duration::from_millis(200), notified)
            .await
            .expect("detached guard1 drop must wake f1 waiters");
        match cache.peek_state(&key(10)) {
            Some(Err(live)) => assert!(Arc::ptr_eq(&live, &f2), "f2 must remain the live flight"),
            other => panic!("expected live f2, got {other:?}"),
        }
        assert_eq!(cache.current_bytes(), 0);
    }

    #[test]
    fn portable_notify_unregisters_cancelled_and_repolled_wakers_1662() {
        use std::sync::atomic::AtomicUsize;
        use std::task::{Wake, Waker};

        struct CountingWake(AtomicUsize);
        impl Wake for CountingWake {
            fn wake(self: Arc<Self>) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let notify = PortableNotify::new();
        let wake_dropped = Arc::new(CountingWake(AtomicUsize::new(0)));
        let wake_live = Arc::new(CountingWake(AtomicUsize::new(0)));

        let w1 = Waker::from(wake_dropped.clone());
        let w2 = Waker::from(wake_live.clone());
        let mut cx1 = Context::from_waker(&w1);
        let mut cx2 = Context::from_waker(&w2);

        let mut f_dropped = Box::pin(notify.notified());
        let mut f_live = Box::pin(notify.notified());

        // Repeated polls of the same waiter must not duplicate waker references.
        for _ in 0..5 {
            assert!(matches!(f_dropped.as_mut().poll(&mut cx1), Poll::Pending));
        }
        assert_eq!(Arc::strong_count(&wake_dropped), 3); // local + w1 + 1 stored slot

        assert!(matches!(f_live.as_mut().poll(&mut cx2), Poll::Pending));

        // Dropping the cancelled waiter must release its waker BEFORE notify_waiters fires.
        drop(f_dropped);
        drop(w1);
        assert_eq!(
            Arc::strong_count(&wake_dropped),
            1,
            "dropped PortableNotified must unregister its waker immediately"
        );

        // Surviving waiter must still be woken cleanly.
        notify.notify_waiters();
        assert_eq!(wake_live.0.load(Ordering::SeqCst), 1);
        assert!(matches!(f_live.as_mut().poll(&mut cx2), Poll::Ready(())));
        assert_eq!(wake_dropped.0.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn take_outcome_recheck_across_complete_fail_cancel_and_replacement_1662() {
        let cache = Arc::new(SingleflightBlockCache::new(8 * BLOCK_BYTES));

        // 1. Complete + clear (peek_state == None): waiter's take_outcome() still returns its
        //    exact tile, and a newer flight on the same key starts clean without leaking stale
        //    outcomes in either direction.
        let tile1 = block();
        let tile2 = block();
        let LookupResult::Owner(f1) = cache.acquire(key(20)) else {
            panic!("expected Owner for f1");
        };
        let guard1 = cache.guard(key(20), f1);
        let LookupResult::Wait(w1) = cache.acquire(key(20)) else {
            panic!("expected Wait for w1");
        };
        assert!(w1.take_outcome().is_none());

        guard1.complete(tile1.clone());
        cache.clear();
        assert!(cache.peek_state(&key(20)).is_none());
        match w1.take_outcome() {
            Some(Ok(got)) => assert!(Arc::ptr_eq(&got, &tile1)),
            other => panic!("expected Ok(tile1) after clear, got {other:?}"),
        }

        // Start a replacement flight on the same key and complete it with tile2.
        let LookupResult::Owner(f2) = cache.acquire(key(20)) else {
            panic!("expected Owner for f2");
        };
        let guard2 = cache.guard(key(20), f2);
        let LookupResult::Wait(w2) = cache.acquire(key(20)) else {
            panic!("expected Wait for w2");
        };
        assert!(w2.take_outcome().is_none(), "new flight must not inherit f1 outcome");
        guard2.complete(tile2.clone());
        match w2.take_outcome() {
            Some(Ok(got)) => assert!(Arc::ptr_eq(&got, &tile2)),
            other => panic!("expected Ok(tile2), got {other:?}"),
        }
        match w1.take_outcome() {
            Some(Ok(got)) => assert!(
                Arc::ptr_eq(&got, &tile1),
                "w1 must retain tile1 and never observe f2's outcome"
            ),
            other => panic!("expected Ok(tile1), got {other:?}"),
        }

        // 2. Detached complete & detached fail: when a stale flight has been replaced in the map
        //    by a live flight, completing or failing the stale guard populates only the stale
        //    flight's take_outcome(), leaves the live flight untouched with outcome == None, and
        //    does not charge cache bytes for a detached completion.
        cache.clear();
        let LookupResult::Owner(stale_ok) = cache.acquire(key(21)) else {
            panic!("expected Owner");
        };
        let stale_ok_guard = cache.guard(key(21), stale_ok);
        let LookupResult::Wait(stale_ok_waiter) = cache.acquire(key(21)) else {
            panic!("expected Wait");
        };
        let _ = cache.map.remove(&key(21));
        let LookupResult::Owner(live_flight) = cache.acquire(key(21)) else {
            panic!("expected Owner for live replacement");
        };
        let live_guard = cache.guard(key(21), live_flight.clone());

        let detached_tile = block();
        stale_ok_guard.complete(detached_tile.clone());
        match stale_ok_waiter.take_outcome() {
            Some(Ok(got)) => assert!(Arc::ptr_eq(&got, &detached_tile)),
            other => panic!("expected Ok(detached_tile), got {other:?}"),
        }
        assert!(live_flight.take_outcome().is_none());
        assert_eq!(cache.current_bytes(), 0, "detached complete must not charge budget");
        match cache.peek_state(&key(21)) {
            Some(Err(cur)) => assert!(Arc::ptr_eq(&cur, &live_flight)),
            other => panic!("expected live_flight still active, got {other:?}"),
        }
        drop(live_guard);
        assert!(live_flight.take_outcome().is_none());
        assert!(cache.peek_state(&key(21)).is_none());

        // 3. Detached fail with live replacement.
        let LookupResult::Owner(stale_err) = cache.acquire(key(22)) else {
            panic!("expected Owner");
        };
        let stale_err_guard = cache.guard(key(22), stale_err);
        let LookupResult::Wait(stale_err_waiter) = cache.acquire(key(22)) else {
            panic!("expected Wait");
        };
        let _ = cache.map.remove(&key(22));
        let LookupResult::Owner(live_flight2) = cache.acquire(key(22)) else {
            panic!("expected Owner for live replacement");
        };
        let live_guard2 = cache.guard(key(22), live_flight2.clone());

        stale_err_guard.fail(Arc::new(IoError::HttpStatus {
            status: 502,
            url: "https://example.com/detached.tif".into(),
        }));
        match stale_err_waiter.take_outcome() {
            Some(Err(err)) => assert!(matches!(err.root(), IoError::HttpStatus { status: 502, .. })),
            other => panic!("expected Err(502) on detached flight, got {other:?}"),
        }
        assert!(live_flight2.take_outcome().is_none());
        match cache.peek_state(&key(22)) {
            Some(Err(cur)) => assert!(Arc::ptr_eq(&cur, &live_flight2)),
            other => panic!("expected live_flight2 still active, got {other:?}"),
        }
        live_guard2.complete(tile2.clone());
        match live_flight2.take_outcome() {
            Some(Ok(got)) => assert!(Arc::ptr_eq(&got, &tile2)),
            other => panic!("expected Ok(tile2) on live_flight2, got {other:?}"),
        }
        // Stale waiter still sees its own 502 error, not live_flight2's tile.
        match stale_err_waiter.take_outcome() {
            Some(Err(err)) => assert!(matches!(err.root(), IoError::HttpStatus { status: 502, .. })),
            other => panic!("expected stale waiter to keep Err(502), got {other:?}"),
        }
    }
}
