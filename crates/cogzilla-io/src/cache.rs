#![forbid(unsafe_code)]

#[cfg(any(test, not(all(feature = "native-io", not(target_arch = "wasm32")))))]
use std::future::Future;
#[cfg(any(test, not(all(feature = "native-io", not(target_arch = "wasm32")))))]
use std::pin::Pin;
#[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
use std::cell::RefCell;
#[cfg(not(all(target_arch = "wasm32", not(target_feature = "atomics"))))]
use std::sync::Mutex;
use std::borrow::Borrow;
use std::collections::HashMap;
use std::hash::Hash;
use std::sync::{Arc, RwLock};
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(any(test, not(all(feature = "native-io", not(target_arch = "wasm32")))))]
use std::task::{Context, Poll};

use bytes::Bytes;
use cogzilla_codec::DecodedTile;

use crate::backend::IoError;
use crate::budget::{ByteBudget, EvictTarget, SampledCandidates, StampedMapEvictTarget};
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

/// Shared singleflight slot carrying a leader's terminal `Ok(Arc<V>)` or `Err(Arc<E>)` to parked
/// waiters (or `None` if the leader was cancelled before completing, signalling waiters to retry).
pub struct FlightCell<V, E> {
    pub notify: SingleflightNotify,
    start_epoch: u64,
    #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
    outcome: RefCell<Option<Result<Arc<V>, Arc<E>>>>,
    #[cfg(not(all(target_arch = "wasm32", not(target_feature = "atomics"))))]
    outcome: Mutex<Option<Result<Arc<V>, Arc<E>>>>,
}

impl<V, E> std::fmt::Debug for FlightCell<V, E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FlightCell").finish_non_exhaustive()
    }
}

impl<V, E> FlightCell<V, E> {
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

    fn with_outcome<R>(&self, f: impl FnOnce(&mut Option<Result<Arc<V>, Arc<E>>>) -> R) -> R {
        #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
        { f(&mut self.outcome.borrow_mut()) }
        #[cfg(not(all(target_arch = "wasm32", not(target_feature = "atomics"))))]
        { f(&mut self.outcome.lock().unwrap_or_else(|e| e.into_inner())) }
    }

    pub fn notified(&self) -> SingleflightNotified<'_> {
        self.notify.notified()
    }

    pub fn take_outcome(&self) -> Option<Result<Arc<V>, Arc<E>>> {
        self.with_outcome(|slot| slot.clone())
    }

    fn set_outcome(&self, res: Result<Arc<V>, Arc<E>>) {
        self.with_outcome(|slot| *slot = Some(res));
    }
}

/// Result of [`BroadcastFlight::claim`].
#[derive(Debug)]
pub enum BroadcastClaim<V, E> {
    Hit(Arc<V>),
    Owner(Arc<FlightCell<V, E>>),
    Wait(Arc<FlightCell<V, E>>),
}

/// Broadcast-on-error singleflight registry with one authoritative `clear_epoch` and canonical
/// lock order (`flights` lock -> caller ready map -> `cell.outcome`; notifications after unlock).
pub struct BroadcastFlight<K, V, E> {
    flights: RwLock<HashMap<K, Arc<FlightCell<V, E>>>>,
    clear_epoch: AtomicU64,
}

impl<K, V, E> Default for BroadcastFlight<K, V, E> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K, V, E> std::fmt::Debug for BroadcastFlight<K, V, E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BroadcastFlight")
            .field("inflight", &self.len())
            .field("epoch", &self.epoch())
            .finish_non_exhaustive()
    }
}

impl<K, V, E> BroadcastFlight<K, V, E> {
    pub fn new() -> Self {
        Self { flights: RwLock::new(HashMap::new()), clear_epoch: AtomicU64::new(0) }
    }

    #[inline]
    pub fn epoch(&self) -> u64 {
        self.clear_epoch.load(Ordering::Acquire)
    }

    pub fn len(&self) -> usize {
        self.flights.read().unwrap_or_else(|e| e.into_inner()).len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn read_with<R>(&self, f: impl FnOnce(usize) -> R) -> R {
        f(self.flights.read().unwrap_or_else(|e| e.into_inner()).len())
    }

    pub fn exclusive<R>(&self, f: impl FnOnce() -> R) -> R {
        let _guard = self.flights.write().unwrap_or_else(|e| e.into_inner());
        f()
    }

    pub fn if_epoch(&self, expected_epoch: u64, publish: impl FnOnce()) -> bool {
        let _guard = self.flights.read().unwrap_or_else(|e| e.into_inner());
        if self.clear_epoch.load(Ordering::Acquire) != expected_epoch {
            return false;
        }
        publish();
        true
    }

    pub fn clear(&self, wake: bool, clear_ready: impl FnOnce()) {
        self.detach_inner(wake, true, |_| true, clear_ready);
    }

    pub fn detach_where(&self, wake: bool, pred: impl FnMut(&K) -> bool, update_ready: impl FnOnce()) {
        self.detach_inner(wake, false, pred, update_ready);
    }

    fn detach_inner(
        &self,
        wake: bool,
        bump_epoch: bool,
        mut pred: impl FnMut(&K) -> bool,
        update_ready: impl FnOnce(),
    ) {
        let detached = {
            let mut guard = self.flights.write().unwrap_or_else(|e| e.into_inner());
            if bump_epoch {
                self.clear_epoch.fetch_add(1, Ordering::AcqRel);
            }
            let mut detached = Vec::new();
            guard.retain(|k, c| {
                if !pred(k) { return true; }
                if wake { detached.push(Arc::clone(c)); }
                false
            });
            update_ready();
            detached
        };
        for cell in detached {
            cell.notify.notify_waiters();
        }
    }
}

impl<K: Eq + Hash, V, E> BroadcastFlight<K, V, E> {
    pub fn claim(&self, key: K, ready: impl FnOnce() -> Option<Arc<V>>) -> BroadcastClaim<V, E> {
        let mut guard = self.flights.write().unwrap_or_else(|e| e.into_inner());
        if let Some(hit) = ready() {
            return BroadcastClaim::Hit(hit);
        }
        if let Some(cell) = guard.get(&key) {
            return BroadcastClaim::Wait(Arc::clone(cell));
        }
        #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
        let cell = Arc::new(FlightCell::new(self.clear_epoch.load(Ordering::Acquire)));
        guard.insert(key, Arc::clone(&cell));
        BroadcastClaim::Owner(cell)
    }

    #[allow(clippy::type_complexity)]
    pub fn peek<Q: ?Sized + Eq + Hash>(
        &self,
        key: &Q,
        ready: impl FnOnce() -> Option<Arc<V>>,
    ) -> Option<Result<Arc<V>, Arc<FlightCell<V, E>>>>
    where
        K: Borrow<Q>,
    {
        let guard = self.flights.read().unwrap_or_else(|e| e.into_inner());
        ready().map(Ok).or_else(|| guard.get(key).map(|c| Err(Arc::clone(c))))
    }

    pub fn replace<Q: ?Sized + Eq + Hash, R>(
        &self,
        key: &Q,
        wake: bool,
        update_ready: impl FnOnce() -> R,
    ) -> R
    where
        K: Borrow<Q>,
    {
        let (displaced, out) = {
            let mut guard = self.flights.write().unwrap_or_else(|e| e.into_inner());
            (guard.remove(key), update_ready())
        };
        if wake && let Some(cell) = displaced {
            cell.notify.notify_waiters();
        }
        out
    }

    pub fn guard(self: &Arc<Self>, key: K, cell: Arc<FlightCell<V, E>>) -> FlightGuard<K, V, E> {
        FlightGuard { registry: Arc::clone(self), key, cell, done: false }
    }

    pub async fn wait<Q: ?Sized + Eq + Hash, G>(
        &self,
        key: &Q,
        cell: &Arc<FlightCell<V, E>>,
        on_park: impl FnOnce() -> G,
    ) -> Option<Result<Arc<V>, Arc<E>>>
    where
        K: Borrow<Q>,
    {
        if let Some(res) = cell.take_outcome() {
            return Some(res);
        }
        let fut = cell.notify.notified();
        let mut fut = std::pin::pin!(fut);
        fut.as_mut().enable();
        if let Some(res) = cell.take_outcome() {
            return Some(res);
        }
        let still_active = self
            .flights
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(key)
            .is_some_and(|cur| Arc::ptr_eq(cur, cell));
        if still_active {
            let _park_guard = on_park();
            fut.await;
        }
        cell.take_outcome()
    }
}

/// RAII leader guard for [`BroadcastFlight`]: auto-aborts and wakes waiters on `Drop`.
pub struct FlightGuard<K: Eq + Hash, V, E> {
    registry: Arc<BroadcastFlight<K, V, E>>,
    key: K,
    cell: Arc<FlightCell<V, E>>,
    done: bool,
}

impl<K: Eq + Hash + std::fmt::Debug, V, E> std::fmt::Debug for FlightGuard<K, V, E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FlightGuard").field("key", &self.key).field("done", &self.done).finish_non_exhaustive()
    }
}

impl<K: Eq + Hash, V, E> FlightGuard<K, V, E> {
    #[inline]
    pub fn key(&self) -> &K {
        &self.key
    }

    pub fn finish<R>(
        mut self,
        res: Result<Arc<V>, Arc<E>>,
        publish: impl FnOnce(&Arc<V>) -> R,
    ) -> Option<R> {
        let published = {
            let mut guard = self.registry.flights.write().unwrap_or_else(|e| e.into_inner());
            let is_active = guard.get(&self.key).is_some_and(|cur| Arc::ptr_eq(cur, &self.cell));
            let published = match &res {
                Ok(val) if is_active && self.registry.clear_epoch.load(Ordering::Acquire) == self.cell.start_epoch => {
                    Some(publish(val))
                }
                _ => None,
            };
            self.cell.set_outcome(res);
            if is_active {
                guard.remove(&self.key);
            }
            published
        };
        self.done = true;
        self.cell.notify.notify_waiters();
        published
    }
}

impl<K: Eq + Hash, V, E> Drop for FlightGuard<K, V, E> {
    fn drop(&mut self) {
        if !self.done {
            {
                let mut guard = self.registry.flights.write().unwrap_or_else(|e| e.into_inner());
                if guard.get(&self.key).is_some_and(|cur| Arc::ptr_eq(cur, &self.cell)) {
                    guard.remove(&self.key);
                }
            }
            self.cell.notify.notify_waiters();
        }
    }
}

/// Shared singleflight slot for an in-flight block fetch/decode.
pub type InFlightBlock = FlightCell<DecodedTile, IoError>;

struct ReadyBlock {
    tile: Arc<DecodedTile>,
    last_used: AtomicU64,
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
    ready: SyncMap<BlockKey, ReadyBlock>,
    flights: Arc<BroadcastFlight<BlockKey, DecodedTile, IoError>>,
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
            .field("entries", &self.ready.len())
            .field("current_bytes", &self.budget.current_bytes())
            .field("max_bytes", &self.budget.max_bytes())
            .field("hits", &self.hits.load(Ordering::Relaxed))
            .field("misses", &self.misses.load(Ordering::Relaxed))
            .field(
                "coalesced_waiters",
                &self.coalesced_waiters.load(Ordering::Relaxed),
            )
            .finish_non_exhaustive()
    }
}

#[derive(Debug)]
pub enum LookupResult {
    Hit(Arc<DecodedTile>),
    /// Caller owns the miss and MUST wrap the returned flight in [`SingleflightBlockCache::guard`]
    /// so completion, failure, and cancellation are flight-identity and epoch checked.
    Owner(Arc<InFlightBlock>),
    /// Another worker is currently fetching/decoding this block; await this flight and check its outcome.
    Wait(Arc<InFlightBlock>),
}

impl SingleflightBlockCache {
    pub fn new(max_bytes: usize) -> Self {
        Self::new_with_peer(max_bytes, None)
    }

    pub fn new_with_peer(max_bytes: usize, peer_raw: Option<Arc<RawBlockCache>>) -> Self {
        #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
        let flights = Arc::new(BroadcastFlight::new());
        Self {
            ready: SyncMap::with_capacity(2048),
            flights,
            budget: ByteBudget::new(max_bytes as u64),
            peer_raw,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            coalesced_waiters: AtomicU64::new(0),
        }
    }

    /// Current invalidation epoch incremented on every [`Self::clear`].
    #[inline]
    pub fn clear_epoch(&self) -> u64 {
        self.flights.epoch()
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

    fn put_ready_locked(&self, key: BlockKey, tile: Arc<DecodedTile>) -> u64 {
        let new_bytes = tile_bytes(&tile) as u64;
        let mut now_bytes = self.budget.add(new_bytes);
        let entry = ReadyBlock {
            tile,
            last_used: AtomicU64::new(self.budget.touch()),
        };
        if let Some(old) = self.ready.insert(key, entry) {
            let old_bytes = tile_bytes(&old.tile) as u64;
            if old_bytes > 0 {
                now_bytes = self.budget.sub(old_bytes);
            }
        }
        now_bytes
    }

    fn maybe_evict(&self, now_bytes: u64) {
        let limit = self.effective_limit();
        if now_bytes > limit {
            self.budget.evict_to_limit(self, limit);
        }
    }

    /// Check current state of `key`: `Some(Ok(tile))` if ready, `Some(Err(current_flight))` if
    /// in-flight (returning the live owner's `InFlightBlock`), or `None` if removed/aborted.
    #[inline(always)]
    pub fn peek_state(&self, key: &BlockKey) -> Option<Result<Arc<DecodedTile>, Arc<InFlightBlock>>> {
        self.flights.peek(key, || self.try_get_fast(key))
    }

    #[inline(always)]
    pub fn try_get_fast(&self, key: &BlockKey) -> Option<Arc<DecodedTile>> {
        self.ready.with_value(key, |entry| {
            self.hits.fetch_add(1, Ordering::Relaxed);
            self.budget.touch_hit(&entry.last_used);
            Arc::clone(&entry.tile)
        })
    }

    /// Acquire either a cached tile, singleflight ownership to fetch it, or a waiter handle.
    pub fn acquire(&self, key: BlockKey) -> LookupResult {
        if let Some(tile) = self.try_get_fast(&key) {
            return LookupResult::Hit(tile);
        }
        match self.flights.claim(key, || self.try_get_fast(&key)) {
            BroadcastClaim::Hit(tile) => LookupResult::Hit(tile),
            BroadcastClaim::Owner(flight) => {
                self.misses.fetch_add(1, Ordering::Relaxed);
                LookupResult::Owner(flight)
            }
            BroadcastClaim::Wait(flight) => {
                self.coalesced_waiters.fetch_add(1, Ordering::Relaxed);
                LookupResult::Wait(flight)
            }
        }
    }

    /// Insert a ready tile directly (for non-singleflight paths such as synthetic sparse/fill
    /// blocks). Singleflight owners MUST use [`Self::guard`] so publication is flight-identity and
    /// `clear_epoch` checked.
    pub fn insert_ready(&self, key: BlockKey, tile: Arc<DecodedTile>) {
        let now_bytes = self
            .flights
            .replace(&key, true, || self.put_ready_locked(key, tile));
        self.maybe_evict(now_bytes);
    }

    /// Create an RAII guard pinned to `flight` that automatically aborts on `Drop` (e.g. HTTP
    /// client disconnect or panic) unless `complete(tile)` or `fail(err)` is called.
    pub fn guard(self: &Arc<Self>, key: BlockKey, flight: Arc<InFlightBlock>) -> InFlightGuard {
        InFlightGuard {
            cache: Arc::clone(self),
            inner: self.flights.guard(key, flight),
        }
    }

    /// Park until `flight` completes, fails, or is detached/aborted.
    pub(crate) async fn wait_flight<G>(
        &self,
        key: &BlockKey,
        flight: &Arc<InFlightBlock>,
        on_park: impl FnOnce() -> G,
    ) -> Option<Result<Arc<DecodedTile>, Arc<IoError>>> {
        self.flights.wait(key, flight, on_park).await
    }

    /// Clear all cached Ready blocks and detach active InFlight singleflight entries under
    /// `flights.write()`, bumping `clear_epoch` so pre-clear leaders cannot publish stale tiles
    /// after invalidation while parked waiters are woken cleanly without deadlocking.
    pub fn clear(&self) {
        self.flights.clear(true, || {
            self.budget
                .remove_where(&self.ready, |_, entry| Some(tile_bytes(&entry.tile) as u64));
        });
    }

    /// Evict all cached ready blocks and detach active in-flight singleflight entries belonging
    /// to `dataset_id`, waking parked waiters on detached flights while leaving all other
    /// datasets untouched.
    pub fn evict_dataset(&self, dataset_id: u64) {
        self.flights.detach_where(
            true,
            |k| k.dataset_id == dataset_id,
            || {
                self.budget.remove_where(&self.ready, |k, entry| {
                    (k.dataset_id == dataset_id).then_some(tile_bytes(&entry.tile) as u64)
                });
            },
        );
    }

    pub fn current_bytes(&self) -> usize {
        self.budget.current_bytes_acquire() as usize
    }

    /// Recompute actual Ready bytes in the map (for diagnostics and invariant tests).
    pub fn exact_ready_bytes(&self) -> usize {
        let mut total = 0usize;
        self.ready.for_each(|_, entry| {
            total += tile_bytes(&entry.tile);
        });
        total
    }

    /// Number of currently in-flight entries (should be 0 when idle).
    pub fn in_flight_count(&self) -> usize {
        self.flights.len()
    }

    #[inline]
    fn evict_target(&self) -> StampedMapEvictTarget<'_, BlockKey, ReadyBlock> {
        StampedMapEvictTarget::byte_bounded(
            &self.ready,
            |e| &e.last_used,
            |e| tile_bytes(&e.tile) as u64,
        )
    }
}

impl EvictTarget for SingleflightBlockCache {
    type Key = BlockKey;

    fn candidates(&self) -> Vec<(u64, BlockKey)> {
        self.evict_target().candidates()
    }

    fn sample_candidates(
        &self,
        start_shard: usize,
        shard_count: usize,
    ) -> Option<SampledCandidates<BlockKey>> {
        self.evict_target()
            .sample_candidates(start_shard, shard_count)
    }

    fn remove_if_cold(&self, key: &BlockKey, expected_stamp: u64) -> Option<u64> {
        self.evict_target().remove_if_cold(key, expected_stamp)
    }

    fn remove_now(&self, key: &BlockKey) -> Option<u64> {
        self.evict_target().remove_now(key)
    }
}

/// RAII guard guaranteeing an `InFlight` singleflight slot is always completed or aborted,
/// even if the owning HTTP request future is cancelled/dropped mid-S3 fetch.
pub struct InFlightGuard {
    cache: Arc<SingleflightBlockCache>,
    inner: FlightGuard<BlockKey, DecodedTile, IoError>,
}

impl std::fmt::Debug for InFlightGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InFlightGuard")
            .field("inner", &self.inner)
            .finish_non_exhaustive()
    }
}

impl InFlightGuard {
    pub fn complete(self, tile: Arc<DecodedTile>) {
        let key = *self.inner.key();
        if let Some(now) = self
            .inner
            .finish(Ok(tile), |t| self.cache.put_ready_locked(key, Arc::clone(t)))
        {
            self.cache.maybe_evict(now);
        }
    }

    pub fn fail(self, err: Arc<IoError>) {
        self.inner.finish(Err(err), |_| {});
    }

    pub fn key(&self) -> BlockKey {
        *self.inner.key()
    }
}

struct RawEntry {
    bytes: Bytes,
    last_used: AtomicU64,
}

/// Tier-1.5 raw block cache for remote COGs.
///
/// Retains the raw compressed tile bytes already fetched from HTTP/S3/GCS/Azure whenever they
/// compress at least 2x smaller than the decoded slab. When L1 decoded slabs evict under memory
/// pressure, L2 serves the compressed block in ~0.2ms of local CPU instead of a 10-150ms remote
/// Range request, multiplying effective RAM cache capacity 2-10x within the same memory budget.
/// A complete single strip obtained during header discovery can also be admitted to avoid a second read.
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
        let len = bytes.len();
        if len.saturating_mul(2) <= decoded_bytes {
            self.put_if_fits(key, len, || bytes);
        }
    }

    /// Retain a strip obtained while opening its COG to avoid fetching it again.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub(crate) fn put_prefetched_strip(&self, key: BlockKey, bytes: &[u8]) {
        self.put_if_fits(key, bytes.len(), || Bytes::copy_from_slice(bytes));
    }

    fn put_if_fits(&self, key: BlockKey, len: usize, bytes: impl FnOnce() -> Bytes) {
        let max = self.budget.max_bytes();
        if max == 0 || len == 0 || (len as u64) > (max / 4).max(1) {
            return;
        }
        let bytes = bytes();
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
        self.budget
            .remove_where(&self.map, |_, entry| Some(entry.bytes.len() as u64));
    }

    /// Evict all cached raw compressed blocks belonging to `dataset_id`.
    pub fn evict_dataset(&self, dataset_id: u64) {
        self.budget.remove_where(&self.map, |key, entry| {
            (key.dataset_id == dataset_id).then_some(entry.bytes.len() as u64)
        });
    }

    fn eviction_target(
        &self,
    ) -> crate::budget::StampedMapEvictTarget<'_, BlockKey, RawEntry> {
        crate::budget::StampedMapEvictTarget::byte_bounded(
            &self.map,
            |e| &e.last_used,
            |e| e.bytes.len() as u64,
        )
    }

    pub fn current_bytes(&self) -> usize {
        self.budget.current_bytes_acquire() as usize
    }
}

impl EvictTarget for RawBlockCache {
    type Key = BlockKey;

    fn candidates(&self) -> Vec<(u64, BlockKey)> {
        self.eviction_target().candidates()
    }

    fn sample_candidates(
        &self,
        start_shard: usize,
        shard_count: usize,
    ) -> Option<SampledCandidates<BlockKey>> {
        self.eviction_target()
            .sample_candidates(start_shard, shard_count)
    }

    fn remove_if_cold(&self, key: &BlockKey, expected_stamp: u64) -> Option<u64> {
        self.eviction_target().remove_if_cold(key, expected_stamp)
    }

    fn remove_now(&self, key: &BlockKey) -> Option<u64> {
        self.eviction_target().remove_now(key)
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
        cache.insert_ready(key(i), block());
    }

    fn contains(cache: &SingleflightBlockCache, i: u32) -> bool {
        cache.ready.contains_key(&key(i))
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
        let LookupResult::Owner(f_ds1) = cache.acquire(ds1_ready) else {
            panic!("expected Owner");
        };
        cache.guard(ds1_ready, f_ds1).complete(block_with_value(1.0));
        let LookupResult::Owner(f_ds2) = cache.acquire(ds2_ready) else {
            panic!("expected Owner");
        };
        cache.guard(ds2_ready, f_ds2).complete(block_with_value(2.0));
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
        cache.flights.replace(&key(10), false, || {});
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
        cache.flights.replace(&key(21), false, || {});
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
        cache.flights.replace(&key(22), false, || {});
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

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn broadcast_flight_clear_detach_where_and_follower_cancel() {
        let flights: Arc<BroadcastFlight<u32, u32, &'static str>> = Arc::new(BroadcastFlight::new());
        let BroadcastClaim::Owner(c1) = flights.claim(1, || None) else { panic!("expected Owner") };
        let g1 = flights.guard(1, c1.clone());
        let BroadcastClaim::Wait(w_cancel) = flights.claim(1, || None) else { panic!("expected Wait") };
        let BroadcastClaim::Wait(w_keep) = flights.claim(1, || None) else { panic!("expected Wait") };

        // Cancel one follower mid-wait while keeping a second follower parked.
        let cancelled = tokio::spawn({
            let f = Arc::clone(&flights);
            async move { f.wait(&1, &w_cancel, || ()).await }
        });
        let waiter = tokio::spawn({
            let f = Arc::clone(&flights);
            async move { f.wait(&1, &w_keep, || ()).await }
        });
        tokio::task::yield_now().await;
        cancelled.abort();
        let _ = cancelled.await;

        // `clear(true, ...)` bumps epoch, detaches active flights, and wakes surviving followers.
        flights.clear(true, || {});
        assert_eq!(flights.epoch(), 1);
        assert!(flights.is_empty());
        assert!(waiter.await.unwrap().is_none());

        // Replacement leader in the new epoch is unaffected when detached leader `g1` finishes.
        let BroadcastClaim::Owner(c2) = flights.claim(1, || None) else { panic!("expected Owner") };
        let g2 = flights.guard(1, c2.clone());
        let mut published_stale = false;
        assert!(g1.finish(Ok(Arc::new(11)), |_| { published_stale = true; }).is_none());
        assert!(!published_stale);
        assert!(matches!(c1.take_outcome(), Some(Ok(v)) if *v == 11));
        assert!(matches!(flights.peek(&1, || None), Some(Err(cur)) if Arc::ptr_eq(&cur, &c2)));

        // `detach_where` detaches only matching keys without bumping epoch.
        let BroadcastClaim::Owner(c3) = flights.claim(2, || None) else { panic!("expected Owner") };
        let g3 = flights.guard(2, c3);
        flights.detach_where(true, |k| *k == 1, || {});
        assert_eq!(flights.epoch(), 1);
        assert!(g2.finish(Ok(Arc::new(22)), |_| ()).is_none());
        assert!(g3.finish(Ok(Arc::new(33)), |_| ()).is_some());
        assert!(flights.is_empty());
    }
}
