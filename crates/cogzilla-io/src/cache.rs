#![forbid(unsafe_code)]

use std::borrow::Borrow;
#[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
use std::cell::RefCell;
#[cfg(any(test, not(all(feature = "native-io", not(target_arch = "wasm32")))))]
use std::future::Future;
use std::hash::Hash;
#[cfg(any(test, not(all(feature = "native-io", not(target_arch = "wasm32")))))]
use std::pin::Pin;
#[cfg(not(all(target_arch = "wasm32", not(target_feature = "atomics"))))]
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
#[cfg(any(test, not(all(feature = "native-io", not(target_arch = "wasm32")))))]
use std::task::{Context, Poll};

use bytes::Bytes;
use cogzilla_codec::DecodedTile;
#[cfg(target_arch = "wasm32")]
use rustc_hash::FxHashMap as FlightMap;
#[cfg(not(target_arch = "wasm32"))]
use std::collections::HashMap as FlightMap;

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
    pub ifd_idx: usize,
    pub tile_idx: u32,
}

#[cfg(any(test, all(feature = "native-io", not(target_arch = "wasm32"))))]
impl BlockKey {
    /// Key for the decoded tile before masking. Valid indices into the IFD slice
    /// fit in `isize`, so their complements are disjoint from all masked keys.
    pub(crate) fn unmasked(self) -> Self {
        Self {
            ifd_idx: !self.ifd_idx,
            ..self
        }
    }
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
        {
            f(&mut self.outcome.borrow_mut())
        }
        #[cfg(not(all(target_arch = "wasm32", not(target_feature = "atomics"))))]
        {
            f(&mut self.outcome.lock().unwrap_or_else(|e| e.into_inner()))
        }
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
    flights: RwLock<FlightMap<K, Arc<FlightCell<V, E>>>>,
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
        Self {
            flights: RwLock::new(FlightMap::default()),
            clear_epoch: AtomicU64::new(0),
        }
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

    pub fn detach_where(
        &self,
        wake: bool,
        pred: impl FnMut(&K) -> bool,
        update_ready: impl FnOnce(),
    ) {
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
                if !pred(k) {
                    return true;
                }
                if wake {
                    detached.push(Arc::clone(c));
                }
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
        ready()
            .map(Ok)
            .or_else(|| guard.get(key).map(|c| Err(Arc::clone(c))))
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
        FlightGuard {
            registry: Arc::clone(self),
            key,
            cell,
            done: false,
        }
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
        f.debug_struct("FlightGuard")
            .field("key", &self.key)
            .field("done", &self.done)
            .finish_non_exhaustive()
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
            let mut guard = self
                .registry
                .flights
                .write()
                .unwrap_or_else(|e| e.into_inner());
            let is_active = guard
                .get(&self.key)
                .is_some_and(|cur| Arc::ptr_eq(cur, &self.cell));
            let published = match &res {
                Ok(val)
                    if is_active
                        && self.registry.clear_epoch.load(Ordering::Acquire)
                            == self.cell.start_epoch =>
                {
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
                let mut guard = self
                    .registry
                    .flights
                    .write()
                    .unwrap_or_else(|e| e.into_inner());
                if guard
                    .get(&self.key)
                    .is_some_and(|cur| Arc::ptr_eq(cur, &self.cell))
                {
                    guard.remove(&self.key);
                }
            }
            self.cell.notify.notify_waiters();
        }
    }
}

/// Shared singleflight slot for an in-flight block fetch/decode.
pub type InFlightBlock = FlightCell<DecodedTile, IoError>;

// The view id uniquely identifies decoded pixels. Keep the source as eviction
// metadata even after the originating view leaves the metadata LRU.
#[derive(Clone, Copy, Debug)]
struct ViewBlock {
    key: BlockKey,
    source_id: u64,
}

impl Borrow<BlockKey> for ViewBlock {
    fn borrow(&self) -> &BlockKey {
        &self.key
    }
}

impl Hash for ViewBlock {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.key.hash(state);
    }
}

impl PartialEq for ViewBlock {
    fn eq(&self, other: &Self) -> bool {
        self.key == other.key
    }
}
impl Eq for ViewBlock {}

struct ReadyBlock {
    source_id: u64,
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
    flights: Arc<BroadcastFlight<ViewBlock, DecodedTile, IoError>>,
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

/// Non-`Clone` ownership token minted exclusively by [`SingleflightBlockCache::acquire`] for
/// a flight leader (#3358). Followers receive `LookupResult::Wait(Arc<InFlightBlock>)` and
/// cannot construct a [`BlockOwner`] or arm an [`InFlightGuard`].
#[derive(Debug)]
pub struct BlockOwner(Arc<InFlightBlock>);

impl BlockOwner {
    /// Inspect the underlying flight cell (read-only) for wait/outcome tests.
    #[cfg(test)]
    pub(crate) fn flight(&self) -> &Arc<InFlightBlock> {
        &self.0
    }
}

#[derive(Debug)]
pub enum LookupResult {
    Hit(Arc<DecodedTile>),
    /// Caller owns the miss and MUST wrap the returned [`BlockOwner`] in
    /// [`SingleflightBlockCache::guard`] so completion, failure, and cancellation are
    /// flight-identity and epoch checked.
    Owner(BlockOwner),
    /// Another worker is currently fetching/decoding this block; await this flight and check its outcome.
    Wait(Arc<InFlightBlock>),
}

impl SingleflightBlockCache {
    pub fn new(max_bytes: usize) -> Self {
        Self::new_with_peer(max_bytes, None)
    }

    /// Construct decoded and compressed caches sharing a total block-cache limit.
    pub fn linked_pair(total: usize) -> (Arc<Self>, Arc<RawBlockCache>) {
        Self::linked_pair_with_raw(total, total / 2)
    }

    pub(crate) fn linked_pair_with_raw(
        total: usize,
        raw_limit: usize,
    ) -> (Arc<Self>, Arc<RawBlockCache>) {
        let raw = Arc::new(RawBlockCache::new(raw_limit));
        let decoded = Arc::new(Self::new_with_peer(total, Some(raw.clone())));
        // Only this constructor owns the fresh pair.
        assert!(raw.decoded.set(Arc::downgrade(&decoded)).is_ok());
        (decoded, raw)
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

    fn put_ready_locked(&self, block: ViewBlock, tile: Arc<DecodedTile>) -> (u64, u64) {
        let new_bytes = tile_bytes(&tile) as u64;
        let reservation = self.budget.reserve(new_bytes);
        let stamp = reservation.stamp();
        let entry = ReadyBlock {
            source_id: block.source_id,
            tile,
            last_used: AtomicU64::new(stamp),
        };
        let old = self.ready.insert(block.key, entry);
        (
            reservation.commit(old.map_or(0, |entry| tile_bytes(&entry.tile) as u64)),
            stamp,
        )
    }

    fn maybe_evict(&self, (now_bytes, stamp): (u64, u64)) {
        let limit = self.effective_limit();
        if now_bytes > limit {
            self.budget
                .evict_after_insert(self, || self.effective_limit(), stamp);
        }
    }

    /// Check current state of `key`: `Some(Ok(tile))` if ready, `Some(Err(current_flight))` if
    /// in-flight (returning the live owner's `InFlightBlock`), or `None` if removed/aborted.
    #[inline(always)]
    pub fn peek_state(
        &self,
        key: &BlockKey,
    ) -> Option<Result<Arc<DecodedTile>, Arc<InFlightBlock>>> {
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
        self.acquire_for_source(key, key.dataset_id)
    }

    pub(crate) fn acquire_for_source(&self, key: BlockKey, source_id: u64) -> LookupResult {
        if let Some(tile) = self.try_get_fast(&key) {
            return LookupResult::Hit(tile);
        }
        match self
            .flights
            .claim(ViewBlock { key, source_id }, || self.try_get_fast(&key))
        {
            BroadcastClaim::Hit(tile) => LookupResult::Hit(tile),
            BroadcastClaim::Owner(flight) => {
                self.misses.fetch_add(1, Ordering::Relaxed);
                LookupResult::Owner(BlockOwner(flight))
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
        let now_bytes = self.flights.replace(&key, true, || {
            self.put_ready_locked(
                ViewBlock {
                    key,
                    source_id: key.dataset_id,
                },
                tile,
            )
        });
        self.maybe_evict(now_bytes);
    }

    /// Create an RAII guard pinned to `owner` that automatically aborts on `Drop` (e.g. HTTP
    /// client disconnect or panic) unless `complete(tile)` or `fail(err)` is called.
    pub fn guard(self: &Arc<Self>, key: BlockKey, owner: BlockOwner) -> InFlightGuard {
        self.guard_for_source(key, key.dataset_id, owner)
    }

    pub(crate) fn guard_for_source(
        self: &Arc<Self>,
        key: BlockKey,
        source_id: u64,
        owner: BlockOwner,
    ) -> InFlightGuard {
        InFlightGuard {
            cache: Arc::clone(self),
            inner: self.flights.guard(ViewBlock { key, source_id }, owner.0),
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
        self.evict_matching(|key, _| key.dataset_id == dataset_id);
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub(crate) fn evict_source(&self, source_id: u64) {
        self.evict_matching(|_, source| source == source_id);
    }

    fn evict_matching(&self, matches: impl Fn(&BlockKey, u64) -> bool) {
        self.flights.detach_where(
            true,
            |block| matches(&block.key, block.source_id),
            || {
                self.budget.remove_where(&self.ready, |key, entry| {
                    matches(key, entry.source_id).then(|| tile_bytes(&entry.tile) as u64)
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
#[doc(hidden)]
pub struct InFlightGuard {
    cache: Arc<SingleflightBlockCache>,
    inner: FlightGuard<ViewBlock, DecodedTile, IoError>,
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
        if let Some(now) = self.inner.finish(Ok(tile), |t| {
            self.cache.put_ready_locked(key, Arc::clone(t))
        }) {
            self.cache.maybe_evict(now);
        }
    }

    pub fn fail(self, err: Arc<IoError>) {
        self.inner.finish(Err(err), |_| {});
    }

    pub fn key(&self) -> BlockKey {
        self.inner.key().key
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
    decoded: std::sync::OnceLock<std::sync::Weak<SingleflightBlockCache>>,
    budget: ByteBudget,
    /// Monotonic epoch bumped on `clear()` and `evict_dataset()` so awaited misses that started
    /// before an invalidation cannot repopulate the raw cache (#3358).
    epoch: AtomicU64,
    /// Serializes conditional `put_if_epoch` commits against `clear()` / `evict_dataset()` so a
    /// paused miss can never resurrect a stale entry after invalidation (#3401).
    publish_lock: std::sync::RwLock<()>,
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
            decoded: std::sync::OnceLock::new(),
            budget: ByteBudget::new(max_bytes as u64),
            epoch: AtomicU64::new(0),
            publish_lock: std::sync::RwLock::new(()),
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

    /// Current invalidation epoch for conditional [`Self::put_if_epoch`] publication (#3358).
    #[inline]
    pub fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    /// Store raw compressed block bytes only if the cache has not been cleared or evicted since
    /// `expected_epoch` was captured (#3358).
    pub fn put_if_epoch(
        &self,
        expected_epoch: u64,
        key: BlockKey,
        bytes: Bytes,
        decoded_bytes: usize,
    ) {
        let len = bytes.len();
        if len.saturating_mul(2) > decoded_bytes {
            return;
        }
        self.put_if_fits_checked(Some(expected_epoch), key, len, || bytes);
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
        self.put_if_fits_checked(None, key, len, bytes);
    }

    fn put_if_fits_checked(
        &self,
        expected_epoch: Option<u64>,
        key: BlockKey,
        len: usize,
        bytes: impl FnOnce() -> Bytes,
    ) {
        let max = self.budget.max_bytes();
        if max == 0 || len == 0 || (len as u64) > (max / 4).max(1) {
            return;
        }
        let bytes = bytes();
        let new_bytes = len as u64;
        {
            let _publish_guard = self
                .publish_lock
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(exp) = expected_epoch
                && self.epoch.load(Ordering::Acquire) != exp
            {
                return;
            }
            let reservation = self.budget.reserve(new_bytes);
            let stamp = reservation.stamp();
            let entry = RawEntry {
                bytes,
                last_used: AtomicU64::new(stamp),
            };
            let old = self.map.insert(key, entry);
            if reservation.commit(old.map_or(0, |entry| entry.bytes.len() as u64))
                > self.budget.max_bytes()
            {
                self.budget
                    .evict_after_insert(self, || self.budget.max_bytes(), stamp);
            }
        }
        // Run peer decoded-cache eviction outside `publish_lock` to avoid lock ordering cycles.
        if let Some(peer) = self.decoded.get().and_then(std::sync::Weak::upgrade)
            && peer.budget.current_bytes_acquire() > peer.effective_limit()
        {
            peer.budget
                .evict_with_limit(&*peer, || peer.effective_limit());
        }
    }

    pub fn clear(&self) {
        let _publish_guard = self
            .publish_lock
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.epoch.fetch_add(1, Ordering::AcqRel);
        self.budget
            .remove_where(&self.map, |_, entry| Some(entry.bytes.len() as u64));
    }

    /// Evict all cached raw compressed blocks belonging to `dataset_id`.
    pub fn evict_dataset(&self, dataset_id: u64) {
        let _publish_guard = self
            .publish_lock
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.epoch.fetch_add(1, Ordering::AcqRel);
        self.budget.remove_where(&self.map, |key, entry| {
            (key.dataset_id == dataset_id).then_some(entry.bytes.len() as u64)
        });
    }

    fn eviction_target(&self) -> crate::budget::StampedMapEvictTarget<'_, BlockKey, RawEntry> {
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
mod tests;
