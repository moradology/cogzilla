//! Unified versioned singleflight + LRU + clear-epoch cache primitive
//! ([`VersionedSingleflightCache`]).
//!
//! Encodes by construction:
//! - One canonical lock order: `gate -> flights shard -> ready shard -> flight outcome`, with
//!   `notify_waiters()` and `ByteBudget` eviction sweeps always executed outside all locks.
//! - One authoritative `clear_epoch: AtomicU64`, advanced only under `gate.write()`.
//! - Identity-checked leader publication: verifies both `start_epoch == clear_epoch` and
//!   `Arc::ptr_eq` against the active flight slot under `gate.read()`.
//! - Explicit error-sharing policy via [`FlightPolicy`]: [`RetrySerially`] vs [`Broadcast<E>`].
//! - Portable wait/wakeup via [`SingleflightNotify`] (`tokio::sync::Notify` on `native-io`,
//!   `PortableNotify` on `wasm32` / `!native-io`).

use std::borrow::Borrow;
use std::future::Future;
use std::hash::Hash;
use std::marker::PhantomData;
use std::pin::pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};

use crate::budget::{ByteBudget, EvictTarget, SampledCandidates, StampedMapEvictTarget};
use crate::cache::{SingleflightNotified, SingleflightNotify};
use crate::sync_map::SyncMap;

mod sealed {
    pub trait Sealed {}
}

/// Per-key serialized singleflight policy: one leader holds a lease while followers wait,
/// reprobe the ready cache, and retry serially on leader failure or `Ok(None)`.
#[derive(Debug, Clone, Copy, Default)]
pub struct RetrySerially;

/// Broadcast singleflight policy: one leader runs while followers subscribe to its terminal
/// `Result<V, Arc<E>>` outcome in 1 RTT.
pub struct Broadcast<E>(PhantomData<fn() -> E>);

impl<E> std::fmt::Debug for Broadcast<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Broadcast").finish()
    }
}

/// Sealed trait selecting the per-flight outcome storage for [`VersionedSingleflightCache`].
pub trait FlightPolicy<V>: sealed::Sealed {
    /// Stored outcome type for active flights.
    type Outcome;
}

impl sealed::Sealed for RetrySerially {}
impl<V> FlightPolicy<V> for RetrySerially {
    type Outcome = ();
}

impl<E> sealed::Sealed for Broadcast<E> {}
impl<V, E> FlightPolicy<V> for Broadcast<E> {
    type Outcome = Result<V, Arc<E>>;
}

/// Ready-cache entry storing a value, its budget weight, and its recency stamp.
struct Stamped<V> {
    value: V,
    weight: u64,
    last_used: AtomicU64,
}

/// Target-agnostic cell for a broadcast flight's terminal outcome.
struct OutcomeCell<T> {
    #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
    inner: std::cell::RefCell<Option<T>>,
    #[cfg(not(all(target_arch = "wasm32", not(target_feature = "atomics"))))]
    inner: std::sync::Mutex<Option<T>>,
}

impl<T> OutcomeCell<T> {
    fn new() -> Self {
        Self {
            #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
            inner: std::cell::RefCell::new(None),
            #[cfg(not(all(target_arch = "wasm32", not(target_feature = "atomics"))))]
            inner: std::sync::Mutex::new(None),
        }
    }

    fn get_cloned(&self) -> Option<T>
    where
        T: Clone,
    {
        #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
        {
            self.inner.borrow().clone()
        }
        #[cfg(not(all(target_arch = "wasm32", not(target_feature = "atomics"))))]
        {
            self.inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone()
        }
    }

    fn set(&self, val: T) {
        #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
        {
            *self.inner.borrow_mut() = Some(val);
        }
        #[cfg(not(all(target_arch = "wasm32", not(target_feature = "atomics"))))]
        {
            *self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(val);
        }
    }
}

/// Shared singleflight slot for an in-flight load.
pub struct Flight<Out, M = ()> {
    notify: SingleflightNotify,
    start_epoch: u64,
    outcome: OutcomeCell<Out>,
    meta: M,
}

impl<Out, M> std::fmt::Debug for Flight<Out, M> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Flight")
            .field("start_epoch", &self.start_epoch)
            .finish_non_exhaustive()
    }
}

impl<Out, M> Flight<Out, M> {
    fn new(start_epoch: u64, meta: M) -> Self {
        Self {
            notify: SingleflightNotify::new(),
            start_epoch,
            outcome: OutcomeCell::new(),
            meta,
        }
    }

    /// Epoch captured atomically when this flight was enrolled.
    #[inline(always)]
    pub fn start_epoch(&self) -> u64 {
        self.start_epoch
    }

    /// Register a wakeup handle for this flight's completion or cancellation.
    #[inline(always)]
    pub fn notified(&self) -> SingleflightNotified<'_> {
        self.notify.notified()
    }

    /// Non-destructively clone the flight's terminal outcome if completed.
    #[inline]
    pub fn take_outcome(&self) -> Option<Out>
    where
        Out: Clone,
    {
        self.outcome.get_cloned()
    }

    #[inline]
    pub(crate) fn notify_waiters(&self) {
        self.notify.notify_waiters();
    }

    #[inline]
    fn set_outcome(&self, out: Out) {
        self.outcome.set(out);
    }
}

/// Type alias for a [`Broadcast`] flight handle.
pub type BroadcastFlight<V, E, M = ()> = Flight<Result<V, Arc<E>>, M>;

/// Type alias for the state returned by [`VersionedSingleflightCache::peek_state`].
pub type PeekState<V, E, M = ()> = Option<Result<V, Arc<BroadcastFlight<V, E, M>>>>;

/// Result of claiming a key in a [`Broadcast`] cache.
pub enum BroadcastClaim<V, E, M = ()> {
    /// Warm ready-cache hit.
    Hit(V),
    /// Caller owns the flight and must complete, fail, or abort it (ideally via [`BroadcastGuard`]).
    Leader(Arc<BroadcastFlight<V, E, M>>),
    /// Another caller is already loading this key; wait on this flight handle.
    Wait(Arc<BroadcastFlight<V, E, M>>),
}

impl<V: std::fmt::Debug, E, M> std::fmt::Debug for BroadcastClaim<V, E, M> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Hit(v) => f.debug_tuple("Hit").field(v).finish(),
            Self::Leader(fl) => f.debug_tuple("Leader").field(fl).finish(),
            Self::Wait(fl) => f.debug_tuple("Wait").field(fl).finish(),
        }
    }
}

/// Unified versioned singleflight + LRU + clear-epoch cache.
///
/// - `K`: cache key.
/// - `V`: cached value (does not require `Clone` for projection/lease APIs).
/// - `P`: [`FlightPolicy`] ([`RetrySerially`] or [`Broadcast<E>`]).
/// - `S`: optional state protected by the cache's publication `RwLock<S>` gate (defaults to `()`).
/// - `M`: optional per-flight metadata inspected during scoped eviction (defaults to `()`).
pub struct VersionedSingleflightCache<K, V, P = RetrySerially, S = (), M = ()>
where
    K: Eq + Hash + Clone,
    P: FlightPolicy<V>,
{
    ready: SyncMap<K, Stamped<V>>,
    flights: SyncMap<K, Arc<Flight<P::Outcome, M>>>,
    gate: RwLock<S>,
    clear_epoch: AtomicU64,
    budget: ByteBudget,
    max_entry_weight: u64,
}

impl<K, V, P, S, M> std::fmt::Debug for VersionedSingleflightCache<K, V, P, S, M>
where
    K: Eq + Hash + Clone,
    P: FlightPolicy<V>,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VersionedSingleflightCache")
            .field("entries", &self.ready.len())
            .field("inflight", &self.flights.len())
            .field("current_weight", &self.budget.current_bytes())
            .field("limit", &self.budget.max_bytes())
            .field("max_entry_weight", &self.max_entry_weight)
            .finish_non_exhaustive()
    }
}

impl<K, V, P, S, M> VersionedSingleflightCache<K, V, P, S, M>
where
    K: Eq + Hash + Clone,
    P: FlightPolicy<V>,
{
    /// Create a cache with budget `limit` and default state `S::default()`.
    pub fn new(limit: u64) -> Self
    where
        S: Default,
    {
        Self::with_max_entry_weight(limit, u64::MAX)
    }

    /// Create a cache with budget `limit` and per-entry weight cap `max_entry_weight`.
    pub fn with_max_entry_weight(limit: u64, max_entry_weight: u64) -> Self
    where
        S: Default,
    {
        Self::with_capacity(0, limit, max_entry_weight)
    }

    /// Create a cache with preallocated ready-map capacity, budget `limit`, and per-entry cap.
    pub fn with_capacity(capacity: usize, limit: u64, max_entry_weight: u64) -> Self
    where
        S: Default,
    {
        Self {
            ready: SyncMap::with_capacity(capacity),
            flights: SyncMap::new(),
            gate: RwLock::new(S::default()),
            clear_epoch: AtomicU64::new(0),
            budget: ByteBudget::new(limit),
            max_entry_weight,
        }
    }

    /// Create a cache with explicit gate-protected state `state`.
    pub fn with_state(limit: u64, max_entry_weight: u64, state: S) -> Self {
        Self {
            ready: SyncMap::new(),
            flights: SyncMap::new(),
            gate: RwLock::new(state),
            clear_epoch: AtomicU64::new(0),
            budget: ByteBudget::new(limit),
            max_entry_weight,
        }
    }

    #[inline(always)]
    pub(crate) fn read_gate(&self) -> RwLockReadGuard<'_, S> {
        self.gate
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    #[inline(always)]
    fn write_gate(&self) -> RwLockWriteGuard<'_, S> {
        self.gate
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Current clear epoch, advanced atomically on every [`Self::clear`] or [`Self::clear_with`].
    #[inline(always)]
    pub fn clear_epoch(&self) -> u64 {
        self.clear_epoch.load(Ordering::Acquire)
    }

    /// Number of ready entries currently cached.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.ready.len()
    }

    /// Whether the ready cache has zero entries.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.ready.is_empty()
    }

    /// Number of currently active singleflight slots.
    #[inline(always)]
    pub fn inflight_len(&self) -> usize {
        self.flights.len()
    }

    /// Current tracked weight (bytes or entry count) of ready entries.
    #[inline(always)]
    pub fn current_weight(&self) -> u64 {
        self.budget.current_bytes_acquire()
    }

    /// Configured budget limit.
    #[inline(always)]
    pub fn limit(&self) -> u64 {
        self.budget.max_bytes()
    }

    /// Recompute exact sum of ready entry weights (for diagnostics and invariant tests).
    pub fn exact_ready_weight(&self) -> u64 {
        let mut total = 0u64;
        self.ready.for_each(|_, entry| {
            total = total.saturating_add(entry.weight);
        });
        total
    }

    /// Inspect the gate-protected state under `gate.read()`.
    #[inline]
    pub fn with_state_ref<R>(&self, f: impl FnOnce(&S) -> R) -> R {
        let state = self.read_gate();
        f(&state)
    }

    /// Check whether `key` is currently present in the ready cache without touching recency.
    #[inline(always)]
    pub fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        self.ready.contains_key(key)
    }

    /// Inspect a ready entry without touching its recency stamp.
    #[inline(always)]
    pub fn peek_if<Q, R>(&self, key: &Q, f: impl FnOnce(&V) -> R) -> Option<R>
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        self.ready.with_value(key, |entry| f(&entry.value))
    }

    /// Lock-free hot hit: clone the cached value and touch its recency stamp.
    #[inline(always)]
    pub fn get<Q>(&self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
        V: Clone,
    {
        self.ready.with_value(key, |entry| {
            self.budget.touch_hit(&entry.last_used);
            entry.value.clone()
        })
    }

    /// Conditional projection on a ready entry; touches recency only when `f` returns `Some`.
    #[inline(always)]
    pub fn get_if<Q, R>(&self, key: &Q, f: impl FnOnce(&V) -> Option<R>) -> Option<R>
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        self.ready
            .with_value(key, |entry| {
                let res = f(&entry.value);
                if res.is_some() {
                    self.budget.touch_hit(&entry.last_used);
                }
                res
            })
            .flatten()
    }

    /// Mutable conditional projection on a ready entry; touches recency only when `f` returns `Some`.
    #[inline(always)]
    pub fn get_mut_if<Q, R>(&self, key: &Q, f: impl FnOnce(&mut V) -> Option<R>) -> Option<R>
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        self.ready
            .with_value_mut(key, |entry| {
                let res = f(&mut entry.value);
                if res.is_some() {
                    self.budget.touch_hit(&entry.last_used);
                }
                res
            })
            .flatten()
    }

    #[inline]
    fn insert_ready_raw(&self, key: K, value: V, weight: u64) -> u64 {
        let mut now = if weight > 0 {
            self.budget.add(weight)
        } else {
            self.budget.current_bytes_acquire()
        };
        let stamp = self.budget.touch();
        if let Some(old) = self.ready.insert(
            key,
            Stamped {
                value,
                weight,
                last_used: AtomicU64::new(stamp),
            },
        ) && old.weight > 0
        {
            now = self.budget.sub(old.weight);
        }
        now
    }

    /// Insert into the ready cache under an already-held lock, enforcing bounded weight admission.
    /// Returns `Some(now_weight)` if admitted so the caller can trigger eviction outside locks.
    #[inline]
    pub(crate) fn insert_ready_bounded_raw(
        &self,
        key: K,
        value: V,
        weight: u64,
        limit: u64,
    ) -> Option<u64> {
        if weight == 0 || weight > self.max_entry_weight || weight > limit {
            return None;
        }
        Some(self.insert_ready_raw(key, value, weight))
    }

    /// Insert a ready entry respecting `max_entry_weight` and the configured `limit`.
    /// Returns `true` if admitted.
    pub fn put(&self, key: K, value: V, weight: u64) -> bool {
        let limit = self.budget.max_bytes();
        let Some(now) = self.insert_ready_bounded_raw(key, value, weight, limit) else {
            return false;
        };
        if now > self.budget.max_bytes() {
            self.budget.evict_to_budget(self);
        }
        true
    }

    /// Insert a ready entry bounded by an explicit per-call `limit` without mutating the cache's
    /// default budget ceiling.
    pub fn put_with_limit(&self, key: K, value: V, weight: u64, limit: u64) -> bool {
        let Some(now) = self.insert_ready_bounded_raw(key, value, weight, limit) else {
            return false;
        };
        if now > limit {
            self.budget.evict_to_limit(self, limit);
        }
        true
    }

    /// Insert `value` only if `self.clear_epoch() == expected_epoch`, synchronized against
    /// concurrent `clear()` calls via `gate.read()`.
    pub fn put_if_epoch(&self, expected_epoch: u64, key: K, value: V, weight: u64) -> bool {
        let now = {
            let _gate = self.read_gate();
            if self.clear_epoch.load(Ordering::Acquire) != expected_epoch {
                return false;
            }
            let limit = self.budget.max_bytes();
            self.insert_ready_bounded_raw(key, value, weight, limit)
        };
        if let Some(now) = now {
            if now > self.budget.max_bytes() {
                self.budget.evict_to_budget(self);
            }
            true
        } else {
            false
        }
    }

    /// Like [`Self::put_if_epoch`], using an explicit per-call `limit`.
    pub fn put_if_epoch_with_limit(
        &self,
        expected_epoch: u64,
        key: K,
        value: V,
        weight: u64,
        limit: u64,
    ) -> bool {
        let now = {
            let _gate = self.read_gate();
            if self.clear_epoch.load(Ordering::Acquire) != expected_epoch {
                return false;
            }
            self.insert_ready_bounded_raw(key, value, weight, limit)
        };
        if let Some(now) = now {
            if now > limit {
                self.budget.evict_to_limit(self, limit);
            }
            true
        } else {
            false
        }
    }

    /// Authoritatively insert a ready entry, detaching and waking any active flight for `key`.
    /// Always admits the entry (even if `weight == 0` or `weight > limit`) and evicts using
    /// `limit_fn` outside all locks.
    pub fn put_authoritative_with_limit(
        &self,
        key: K,
        value: V,
        weight: u64,
        limit_fn: impl Fn() -> u64,
    ) {
        let (detached, now) = {
            let _gate = self.write_gate();
            let detached = self.flights.remove(&key).map(|(_, f)| f);
            let now = self.insert_ready_raw(key, value, weight);
            (detached, now)
        };
        if let Some(f) = detached {
            f.notify_waiters();
        }
        let limit = limit_fn();
        if now > limit {
            self.budget.evict_with_limit(self, limit_fn);
        }
    }

    /// Atomically return an existing ready value for `key` or insert `value` and return it.
    /// Guarantees concurrent creators receive the winning entry.
    pub fn get_or_insert(&self, key: K, value: V, weight: u64) -> V
    where
        V: Clone,
    {
        if let Some(hit) = self.get(&key) {
            return hit;
        }
        let stamp = self.budget.touch();
        let (result, inserted_now) = self.ready.try_acquire_or_insert(
            key,
            |existing| {
                self.budget.touch_hit(&existing.last_used);
                (existing.value.clone(), None)
            },
            || {
                // Charge weight before the entry becomes visible in `ready` so a concurrent
                // `clear()` cannot observe and subtract it first.
                let now = if weight > 0 {
                    self.budget.add(weight)
                } else {
                    self.budget.current_bytes_acquire()
                };
                let ret = value.clone();
                (
                    Some(Stamped {
                        value,
                        weight,
                        last_used: AtomicU64::new(stamp),
                    }),
                    (ret, Some(now)),
                )
            },
        );
        if let Some(now) = inserted_now
            && now > self.budget.max_bytes()
        {
            self.budget.evict_to_budget(self);
        }
        result
    }

    /// Remove a ready entry by key without touching in-flight slots.
    pub fn remove_ready<Q>(&self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        self.ready.remove(key).map(|(_, entry)| {
            if entry.weight > 0 {
                self.budget.sub(entry.weight);
            }
            entry.value
        })
    }

    /// Conditionally remove a ready entry if `pred(&value)` returns `true`.
    pub fn remove_ready_if<Q>(&self, key: &Q, pred: impl FnOnce(&V) -> bool) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        self.ready
            .remove_if(key, |_, entry| pred(&entry.value))
            .map(|(_, entry)| {
                if entry.weight > 0 {
                    self.budget.sub(entry.weight);
                }
                entry.value
            })
    }

    /// Remove a ready entry and detach any active flight for `key` under `gate.write()`,
    /// waking detached waiters outside all locks.
    pub fn invalidate_key<Q>(&self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        let (detached, removed) = {
            let _gate = self.write_gate();
            let detached = self.flights.remove(key).map(|(_, f)| f);
            let removed = self.remove_ready(key);
            (detached, removed)
        };
        if let Some(f) = detached {
            f.notify_waiters();
        }
        removed
    }

    /// Scoped eviction under `gate.write()`: detaches matching flights and removes matching ready
    /// entries without advancing `clear_epoch`. Detached waiters are woken outside all locks.
    pub fn evict_where(
        &self,
        mut ready_pred: impl FnMut(&K, &V) -> bool,
        mut flight_pred: impl FnMut(&K, &M) -> bool,
    ) {
        self.write_transaction(|txn| {
            txn.detach_flights_where(|k, m| flight_pred(k, m));
            txn.remove_ready_where(|k, v| ready_pred(k, v));
        });
    }

    /// Clear all ready entries and detach all active flights under `gate.write()`, bumping
    /// `clear_epoch` and invoking `on_clear(&mut state)` atomically before waking detached
    /// waiters outside all locks.
    pub fn clear_with(&self, on_clear: impl FnOnce(&mut S)) {
        self.write_transaction(|txn| {
            txn.bump_clear_epoch();
            on_clear(txn.state_mut());
            txn.detach_all_flights();
            txn.clear_ready();
        });
    }

    /// Clear all ready entries, detach all active flights, and advance `clear_epoch`.
    pub fn clear(&self) {
        self.clear_with(|_| {});
    }

    /// Run a custom write transaction under `gate.write()`. Any flights detached during the
    /// transaction are automatically woken after `gate.write()` is released.
    pub fn write_transaction<R>(
        &self,
        f: impl FnOnce(&mut WriteTxn<'_, K, V, P, S, M>) -> R,
    ) -> R {
        let mut detached: Vec<Arc<Flight<P::Outcome, M>>> = Vec::new();
        let out = {
            let mut state = self.write_gate();
            let mut txn = WriteTxn {
                cache: self,
                state: &mut state,
                detached: &mut detached,
            };
            f(&mut txn)
        };
        for flight in detached {
            flight.notify_waiters();
        }
        out
    }

    /// Resize the cache budget in place, clearing if `limit == 0` or evicting excess ready
    /// entries otherwise.
    pub fn set_limit(&self, limit: u64) {
        self.budget.set_max_bytes(limit);
        if limit == 0 {
            self.clear();
        } else {
            self.budget.evict_to_budget(self);
        }
    }

    /// Resize the cache budget in place using a custom eviction ceiling `limit_fn` (without
    /// clearing on `limit == 0`, preserving active flights).
    pub fn set_limit_with_fn(&self, limit: u64, limit_fn: impl Fn() -> u64) {
        self.budget.set_max_bytes(limit);
        self.budget.evict_with_limit(self, limit_fn);
    }

    /// Trigger eviction against the configured budget ceiling.
    pub fn evict_to_budget(&self) {
        self.budget.evict_to_budget(self);
    }

    /// Trigger eviction against an explicit dynamic limit function.
    pub fn evict_with_limit(&self, limit_fn: impl Fn() -> u64) {
        self.budget.evict_with_limit(self, limit_fn);
    }
}

impl<K, V, P, S, M> EvictTarget for VersionedSingleflightCache<K, V, P, S, M>
where
    K: Eq + Hash + Clone,
    P: FlightPolicy<V>,
{
    type Key = K;

    fn candidates(&self) -> Vec<(u64, K)> {
        StampedMapEvictTarget::byte_bounded(&self.ready, |e| &e.last_used, |e| e.weight)
            .candidates()
    }

    fn sample_candidates(
        &self,
        start_shard: usize,
        shard_count: usize,
    ) -> Option<SampledCandidates<K>> {
        StampedMapEvictTarget::byte_bounded(&self.ready, |e| &e.last_used, |e| e.weight)
            .sample_candidates(start_shard, shard_count)
    }

    fn remove_if_cold(&self, key: &K, expected_stamp: u64) -> Option<u64> {
        StampedMapEvictTarget::byte_bounded(&self.ready, |e| &e.last_used, |e| e.weight)
            .remove_if_cold(key, expected_stamp)
    }

    fn remove_now(&self, key: &K) -> Option<u64> {
        StampedMapEvictTarget::byte_bounded(&self.ready, |e| &e.last_used, |e| e.weight)
            .remove_now(key)
    }
}

/// Scoped write transaction executing under `gate.write()`.
///
/// Any flights detached through this handle are collected and woken automatically after
/// `gate.write()` drops.
pub struct WriteTxn<'a, K, V, P, S, M>
where
    K: Eq + Hash + Clone,
    P: FlightPolicy<V>,
{
    cache: &'a VersionedSingleflightCache<K, V, P, S, M>,
    state: &'a mut S,
    detached: &'a mut Vec<Arc<Flight<P::Outcome, M>>>,
}

impl<K, V, P, S, M> std::fmt::Debug for WriteTxn<'_, K, V, P, S, M>
where
    K: Eq + Hash + Clone,
    P: FlightPolicy<V>,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WriteTxn")
            .field("detached", &self.detached.len())
            .finish_non_exhaustive()
    }
}

impl<K, V, P, S, M> WriteTxn<'_, K, V, P, S, M>
where
    K: Eq + Hash + Clone,
    P: FlightPolicy<V>,
{
    /// Mutable access to the gate-protected state `S`.
    #[inline(always)]
    pub fn state_mut(&mut self) -> &mut S {
        self.state
    }

    /// Advance the cache's sole authoritative `clear_epoch`.
    #[inline]
    pub fn bump_clear_epoch(&mut self) -> u64 {
        self.cache.clear_epoch.fetch_add(1, Ordering::AcqRel) + 1
    }

    /// Detach all active flights (to be woken after `gate.write()` drops).
    pub fn detach_all_flights(&mut self) {
        self.detach_flights_where(|_, _| true);
    }

    /// Detach active flights matching `pred(key, meta)`.
    pub fn detach_flights_where(&mut self, mut pred: impl FnMut(&K, &M) -> bool) {
        self.cache.flights.retain(|k, flight| {
            if pred(k, &flight.meta) {
                self.detached.push(Arc::clone(flight));
                false
            } else {
                true
            }
        });
    }

    /// Detach a single active flight by key, if present (waking parked waiters after `gate.write()` drops).
    pub fn detach_flight_key<Q>(&mut self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        if let Some((_, flight)) = self.cache.flights.remove(key) {
            self.detached.push(flight);
            true
        } else {
            false
        }
    }

    /// Unlink a single active flight by key without waking its already-parked waiters; the
    /// leader's completion, failure, or drop will wake them while new callers start a fresh flight.
    pub fn unlink_flight_key<Q>(&mut self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        self.cache.flights.remove(key).is_some()
    }

    /// Clear all ready entries and subtract their total weight from the budget.
    pub fn clear_ready(&mut self) {
        self.remove_ready_where(|_, _| true);
    }

    /// Remove ready entries matching `pred(key, value)` and batch-subtract their weight.
    pub fn remove_ready_where(&mut self, mut pred: impl FnMut(&K, &V) -> bool) {
        self.cache.budget.remove_where(&self.cache.ready, |k, entry| {
            pred(k, &entry.value).then_some(entry.weight)
        });
    }

    /// Remove a ready entry by key.
    pub fn remove_ready_key<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        self.cache.remove_ready(key)
    }

    /// Conditionally remove a ready entry by key if `pred(&value)` returns `true`.
    pub fn remove_ready_key_if<Q>(&mut self, key: &Q, pred: impl FnOnce(&V) -> bool) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        self.cache.remove_ready_if(key, pred)
    }
}

// ============================================================================
// RetrySerially specialization
// ============================================================================

/// Active per-key singleflight lease returned by [`VersionedSingleflightCache::lock_current`].
///
/// Automatically unlinks itself by pointer identity and wakes parked waiters on [`Drop`].
pub struct RetryLease<'a, K, V, S = (), M = ()>
where
    K: Eq + Hash + Clone,
{
    cache: &'a VersionedSingleflightCache<K, V, RetrySerially, S, M>,
    key: K,
    flight: Arc<Flight<(), M>>,
}

impl<K, V, S, M> std::fmt::Debug for RetryLease<'_, K, V, S, M>
where
    K: Eq + Hash + Clone + std::fmt::Debug,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RetryLease")
            .field("key", &self.key)
            .field("start_epoch", &self.flight.start_epoch)
            .finish_non_exhaustive()
    }
}

impl<K, V, S, M> RetryLease<'_, K, V, S, M>
where
    K: Eq + Hash + Clone,
{
    /// Epoch captured when this lease was enrolled.
    #[inline(always)]
    pub fn start_epoch(&self) -> u64 {
        self.flight.start_epoch
    }

    /// Key owned by this lease.
    #[inline(always)]
    pub fn key(&self) -> &K {
        &self.key
    }

    /// Publish `value` into the ready cache under `gate.read() -> flights shard -> ready shard`
    /// ONLY if `clear_epoch == self.start_epoch()` AND this lease is still the active flight
    /// (`Arc::ptr_eq`).
    pub fn put_if_current(&self, value: V, weight: u64) -> bool {
        let now = {
            let _gate = self.cache.read_gate();
            if self.cache.clear_epoch.load(Ordering::Acquire) != self.flight.start_epoch {
                return false;
            }
            let limit = self.cache.budget.max_bytes();
            self.cache
                .flights
                .with_value(&self.key, |cur| {
                    if Arc::ptr_eq(cur, &self.flight) {
                        self.cache
                            .insert_ready_bounded_raw(self.key.clone(), value, weight, limit)
                    } else {
                        None
                    }
                })
                .flatten()
        };
        if let Some(now) = now {
            if now > self.cache.budget.max_bytes() {
                self.cache.budget.evict_to_budget(self.cache);
            }
            true
        } else {
            false
        }
    }

    /// Like [`Self::put_if_current`], bounding eviction by an explicit per-call `limit`.
    pub fn put_if_current_with_limit(&self, value: V, weight: u64, limit: u64) -> bool {
        let now = {
            let _gate = self.cache.read_gate();
            if self.cache.clear_epoch.load(Ordering::Acquire) != self.flight.start_epoch {
                return false;
            }
            self.cache
                .flights
                .with_value(&self.key, |cur| {
                    if Arc::ptr_eq(cur, &self.flight) {
                        self.cache
                            .insert_ready_bounded_raw(self.key.clone(), value, weight, limit)
                    } else {
                        None
                    }
                })
                .flatten()
        };
        if let Some(now) = now {
            if now > limit {
                self.cache.budget.evict_to_limit(self.cache, limit);
            }
            true
        } else {
            false
        }
    }
}

impl<K, V, S, M> Drop for RetryLease<'_, K, V, S, M>
where
    K: Eq + Hash + Clone,
{
    fn drop(&mut self) {
        self.cache
            .flights
            .remove_if(&self.key, |_, cur| Arc::ptr_eq(cur, &self.flight));
        self.flight.notify_waiters();
    }
}

enum RetryEnroll<M> {
    Owner(Arc<Flight<(), M>>),
    Wait(Arc<Flight<(), M>>),
}

impl<K, V, S, M> VersionedSingleflightCache<K, V, RetrySerially, S, M>
where
    K: Eq + Hash + Clone,
    M: Default,
{
    fn enroll_retry(&self, key: K) -> RetryEnroll<M> {
        let _gate = self.read_gate();
        let start_epoch = self.clear_epoch.load(Ordering::Acquire);
        self.flights.acquire_or_insert(
            key,
            |existing| RetryEnroll::Wait(Arc::clone(existing)),
            || {
                #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
                let flight = Arc::new(Flight::new(start_epoch, M::default()));
                (Arc::clone(&flight), RetryEnroll::Owner(flight))
            },
        )
    }

    async fn wait_for_retry_flight(&self, key: &K, flight: &Arc<Flight<(), M>>) {
        let mut notified = pin!(flight.notified());
        notified.as_mut().enable();
        let still_active = self
            .flights
            .with_value(key, |cur| Arc::ptr_eq(cur, flight))
            .unwrap_or(false);
        if still_active {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            let _upstream_wait = crate::upstream_wait::track_upstream_wait();
            notified.await;
        }
    }

    /// Acquire the exclusive per-key singleflight lease in the current epoch.
    pub async fn lock_current(&self, key: K) -> RetryLease<'_, K, V, S, M> {
        loop {
            match self.enroll_retry(key.clone()) {
                RetryEnroll::Owner(flight) => {
                    return RetryLease {
                        cache: self,
                        key,
                        flight,
                    };
                }
                RetryEnroll::Wait(flight) => {
                    self.wait_for_retry_flight(&key, &flight).await;
                }
            }
        }
    }

    /// Return the cached value for `key`, or run `fetch` under a per-key singleflight lease and
    /// cache every `Ok(value)` result.
    pub async fn get_or_try_fetch<Q, E, F, Fut>(
        &self,
        key: &Q,
        to_owned: impl FnOnce(&Q) -> K,
        weight_of: impl FnOnce(&K, &V) -> u64,
        fetch: F,
    ) -> Result<V, E>
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
        V: Clone,
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<V, E>>,
    {
        self.get_or_try_refresh(
            key,
            to_owned,
            weight_of,
            |_| true,
            |_| async move { fetch().await.map(Some) },
        )
        .await
        .map(|opt| match opt {
            Some(v) => v,
            None => unreachable!("get_or_try_fetch always wraps Ok values in Some"),
        })
    }

    /// Return the cached value for `key`, or run `fetch` under a per-key singleflight lease and
    /// cache `Ok(Some(value))` results (leaving `Ok(None)` uncached).
    pub async fn get_or_try_fetch_opt<Q, E, F, Fut>(
        &self,
        key: &Q,
        to_owned: impl FnOnce(&Q) -> K,
        weight_of: impl FnOnce(&K, &V) -> u64,
        fetch: F,
    ) -> Result<Option<V>, E>
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
        V: Clone,
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<Option<V>, E>>,
    {
        self.get_or_try_refresh(key, to_owned, weight_of, |_| true, |_| fetch())
            .await
    }

    /// Return a fresh cached value for `key`, or acquire a per-key singleflight lease and run
    /// `refresh(stale_value)`. Followers wait and reprobe the ready cache, retrying serially if
    /// the leader fails or returns `Ok(None)`.
    pub async fn get_or_try_refresh<Q, E, F, Fut>(
        &self,
        key: &Q,
        to_owned: impl FnOnce(&Q) -> K,
        weight_of: impl FnOnce(&K, &V) -> u64,
        is_fresh: impl Fn(&V) -> bool,
        refresh: F,
    ) -> Result<Option<V>, E>
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
        V: Clone,
        F: FnOnce(Option<V>) -> Fut,
        Fut: Future<Output = Result<Option<V>, E>>,
    {
        if let Some(hit) = self.get_if(key, |v| is_fresh(v).then(|| v.clone())) {
            return Ok(Some(hit));
        }
        let owned_key = to_owned(key);
        let (lease, stale) = loop {
            match self.enroll_retry(owned_key.clone()) {
                RetryEnroll::Owner(flight) => {
                    let lease = RetryLease {
                        cache: self,
                        key: owned_key.clone(),
                        flight,
                    };
                    let cached = self.get(key);
                    if cached.as_ref().is_some_and(&is_fresh) {
                        return Ok(cached);
                    }
                    if self.clear_epoch() == lease.start_epoch() {
                        break (lease, cached);
                    }
                }
                RetryEnroll::Wait(flight) => {
                    self.wait_for_retry_flight(&owned_key, &flight).await;
                    if let Some(hit) = self.get_if(key, |v| is_fresh(v).then(|| v.clone())) {
                        return Ok(Some(hit));
                    }
                }
            }
        };
        let res = refresh(stale).await;
        if let Ok(Some(ref val)) = res {
            let weight = weight_of(lease.key(), val);
            lease.put_if_current(val.clone(), weight);
        }
        res
    }
}

// ============================================================================
// Broadcast<E> specialization
// ============================================================================

/// RAII guard for a [`Broadcast`] flight that automatically aborts on [`Drop`] unless
/// [`Self::complete`], [`Self::complete_if`], or [`Self::fail`] is called.
pub struct BroadcastGuard<'a, K, V, E, S = (), M = ()>
where
    K: Eq + Hash + Clone,
{
    cache: &'a VersionedSingleflightCache<K, V, Broadcast<E>, S, M>,
    key: K,
    flight: Arc<Flight<Result<V, Arc<E>>, M>>,
    done: bool,
}

impl<K, V, E, S, M> std::fmt::Debug for BroadcastGuard<'_, K, V, E, S, M>
where
    K: Eq + Hash + Clone + std::fmt::Debug,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BroadcastGuard")
            .field("key", &self.key)
            .field("done", &self.done)
            .finish_non_exhaustive()
    }
}

impl<K, V, E, S, M> BroadcastGuard<'_, K, V, E, S, M>
where
    K: Eq + Hash + Clone,
{
    /// Complete the flight, publishing `value` to the ready cache if epoch, identity, and
    /// bounded weight checks pass, and broadcasting `Ok(value)` to all followers.
    pub fn complete(mut self, value: V, weight: u64) -> bool
    where
        V: Clone,
    {
        let published = self.cache.complete_flight(
            self.key.clone(),
            &self.flight,
            value,
            weight,
            false,
            |_, _| true,
            || self.cache.budget.max_bytes(),
        );
        self.done = true;
        published
    }

    /// Complete the flight with a custom state admission predicate `admit(&S, &V) -> bool`.
    pub fn complete_if(
        mut self,
        value: V,
        weight: u64,
        admit: impl FnOnce(&S, &V) -> bool,
    ) -> bool
    where
        V: Clone,
    {
        let published = self.cache.complete_flight(
            self.key.clone(),
            &self.flight,
            value,
            weight,
            false,
            admit,
            || self.cache.budget.max_bytes(),
        );
        self.done = true;
        published
    }

    /// Fail the flight, broadcasting `Err(err)` to all enrolled followers.
    pub fn fail(mut self, err: Arc<E>) {
        self.cache.fail_flight(&self.key, &self.flight, err);
        self.done = true;
    }
}

impl<K, V, E, S, M> Drop for BroadcastGuard<'_, K, V, E, S, M>
where
    K: Eq + Hash + Clone,
{
    fn drop(&mut self) {
        if !self.done {
            self.cache.abort_flight(&self.key, &self.flight);
        }
    }
}

impl<K, V, E, S, M> VersionedSingleflightCache<K, V, Broadcast<E>, S, M>
where
    K: Eq + Hash + Clone,
{
    /// Inspect whether `key` is ready (`Some(Ok(v))`, touching recency), in-flight
    /// (`Some(Err(flight))`), or absent (`None`).
    pub fn peek_state<Q>(&self, key: &Q) -> PeekState<V, E, M>
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
        V: Clone,
    {
        if let Some(v) = self.get(key) {
            return Some(Ok(v));
        }
        self.flights.with_value(key, |f| Err(Arc::clone(f)))
    }

    /// Check whether `flight` is still the active flight registered for `key`.
    #[inline]
    pub fn is_flight_active<Q>(&self, key: &Q, flight: &Arc<Flight<Result<V, Arc<E>>, M>>) -> bool
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        self.flights
            .with_value(key, |cur| Arc::ptr_eq(cur, flight))
            .unwrap_or(false)
    }

    /// Acquire a ready hit, become the singleflight leader, or wait on an existing leader.
    pub fn acquire(&self, key: K) -> BroadcastClaim<V, E, M>
    where
        V: Clone,
        M: Default,
    {
        self.acquire_with_meta(key, M::default())
    }

    /// Like [`Self::acquire`], attaching `meta` to a newly created flight slot.
    pub fn acquire_with_meta(&self, key: K, meta: M) -> BroadcastClaim<V, E, M>
    where
        V: Clone,
    {
        if let Some(hit) = self.get(&key) {
            return BroadcastClaim::Hit(hit);
        }
        let _gate = self.read_gate();
        let start_epoch = self.clear_epoch.load(Ordering::Acquire);
        self.flights.try_acquire_or_insert(
            key.clone(),
            |existing| BroadcastClaim::Wait(Arc::clone(existing)),
            || {
                if let Some(hit) = self.get(&key) {
                    return (None, BroadcastClaim::Hit(hit));
                }
                #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
                let flight = Arc::new(Flight::new(start_epoch, meta));
                let leader = Arc::clone(&flight);
                (Some(flight), BroadcastClaim::Leader(leader))
            },
        )
    }

    /// Wrap an owned flight handle in a drop-safe [`BroadcastGuard`].
    pub fn broadcast_guard(
        &self,
        key: K,
        flight: Arc<Flight<Result<V, Arc<E>>, M>>,
    ) -> BroadcastGuard<'_, K, V, E, S, M> {
        BroadcastGuard {
            cache: self,
            key,
            flight,
            done: false,
        }
    }

    /// Identity- and epoch-checked leader completion for a [`Broadcast`] flight.
    ///
    /// Lock order: `gate.read() -> flights shard -> ready shard -> flight.outcome`;
    /// `notify_waiters()` and eviction always run after releasing all locks.
    /// Returns `true` if the value was published into the ready cache.
    #[allow(clippy::too_many_arguments)]
    pub fn complete_flight(
        &self,
        key: K,
        flight: &Arc<Flight<Result<V, Arc<E>>, M>>,
        value: V,
        weight: u64,
        allow_unbounded: bool,
        admit: impl FnOnce(&S, &V) -> bool,
        limit_fn: impl Fn() -> u64,
    ) -> bool
    where
        V: Clone,
    {
        let mut published_now: Option<u64> = None;
        let mut outcome_set = false;
        {
            let state = self.read_gate();
            let epoch_ok = self.clear_epoch.load(Ordering::Acquire) == flight.start_epoch;
            let limit = limit_fn();
            let weight_ok =
                allow_unbounded || (weight > 0 && weight <= self.max_entry_weight && weight <= limit);
            let mut admit_opt = Some(admit);
            let mut val_opt = Some(value.clone());

            self.flights.remove_if(&key, |_, cur| {
                if !Arc::ptr_eq(cur, flight) {
                    return false;
                }
                if epoch_ok
                    && weight_ok
                    && let Some(admit_fn) = admit_opt.take()
                    && let Some(v) = val_opt.take()
                    && admit_fn(&state, &v)
                {
                    published_now = Some(self.insert_ready_raw(key.clone(), v, weight));
                }
                flight.set_outcome(Ok(value.clone()));
                outcome_set = true;
                true
            });
        }
        if !outcome_set {
            flight.set_outcome(Ok(value));
        }
        flight.notify_waiters();
        if let Some(now) = published_now {
            let limit = limit_fn();
            if now > limit {
                self.budget.evict_with_limit(self, limit_fn);
            }
            true
        } else {
            false
        }
    }

    /// Identity-checked failure for a [`Broadcast`] flight: records `Err(err)` on `flight`,
    /// removes `key` only if `flight` is still active, and wakes all followers.
    pub fn fail_flight(&self, key: &K, flight: &Arc<Flight<Result<V, Arc<E>>, M>>, err: Arc<E>) {
        flight.set_outcome(Err(err));
        self.flights
            .remove_if(key, |_, cur| Arc::ptr_eq(cur, flight));
        flight.notify_waiters();
    }

    /// Identity-checked cancellation/abort for a [`Broadcast`] flight: removes `key` only if
    /// `flight` is still active and wakes all followers so they can retry.
    pub fn abort_flight(&self, key: &K, flight: &Arc<Flight<Result<V, Arc<E>>, M>>) {
        self.flights
            .remove_if(key, |_, cur| Arc::ptr_eq(cur, flight));
        flight.notify_waiters();
    }

    /// Wait for an existing [`Broadcast`] flight to complete or abort.
    /// Returns `Some(outcome)` if the leader completed/failed, or `None` if aborted/detached.
    pub async fn wait_broadcast<Q>(
        &self,
        key: &Q,
        flight: &Arc<Flight<Result<V, Arc<E>>, M>>,
        track_upstream: bool,
    ) -> Option<Result<V, Arc<E>>>
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
        V: Clone,
    {
        let mut notified = pin!(flight.notified());
        notified.as_mut().enable();
        if let Some(out) = flight.take_outcome() {
            return Some(out);
        }
        if self.is_flight_active(key, flight) {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            let _upstream_wait = track_upstream.then(crate::upstream_wait::track_upstream_wait);
            #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
            let _ = track_upstream;
            notified.await;
        }
        flight.take_outcome()
    }

    /// High-level broadcast singleflight helper: returns a warm hit, runs `fetch` as leader
    /// (broadcasting `Ok(v)` or `Err(Arc<E>)` to followers), or waits on an active leader.
    pub async fn get_or_try_broadcast<F, Fut>(
        &self,
        key: K,
        meta: M,
        weight_of: impl FnOnce(&V) -> u64,
        admit: impl FnOnce(&S, &V) -> bool,
        track_upstream: bool,
        fetch: F,
    ) -> Result<V, Arc<E>>
    where
        V: Clone,
        M: Clone,
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<V, E>>,
    {
        loop {
            match self.acquire_with_meta(key.clone(), meta.clone()) {
                BroadcastClaim::Hit(v) => return Ok(v),
                BroadcastClaim::Leader(flight) => {
                    let guard = self.broadcast_guard(key.clone(), flight);
                    return match fetch().await {
                        Ok(val) => {
                            let weight = weight_of(&val);
                            guard.complete_if(val.clone(), weight, admit);
                            Ok(val)
                        }
                        Err(e) => {
                            let shared = Arc::new(e);
                            guard.fail(Arc::clone(&shared));
                            Err(shared)
                        }
                    };
                }
                BroadcastClaim::Wait(flight) => {
                    if let Some(outcome) = self.wait_broadcast(&key, &flight, track_upstream).await
                    {
                        return outcome;
                    }
                    // Leader aborted or detached without setting an outcome: retry.
                }
            }
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    #[tokio::test]
    async fn broadcast_same_epoch_evict_where_detached_leader_cannot_overwrite_replacement() {
        let cache: VersionedSingleflightCache<String, String, Broadcast<String>> =
            VersionedSingleflightCache::new(16);

        let BroadcastClaim::Leader(f1) = cache.acquire("k".into()) else {
            panic!("expected leader 1");
        };
        let BroadcastClaim::Wait(w1) = cache.acquire("k".into()) else {
            panic!("expected waiter on leader 1");
        };
        let g1 = cache.broadcast_guard("k".into(), Arc::clone(&f1));
        let epoch_before = cache.clear_epoch();

        // Scoped eviction detaches f1 WITHOUT bumping clear_epoch.
        cache.evict_where(|k, _| k == "k", |k, _| k == "k");
        assert_eq!(cache.clear_epoch(), epoch_before);
        assert_eq!(cache.inflight_len(), 0);

        // Replacement leader f2 enrolls in the same epoch and completes.
        let BroadcastClaim::Leader(f2) = cache.acquire("k".into()) else {
            panic!("expected replacement leader 2");
        };
        let g2 = cache.broadcast_guard("k".into(), Arc::clone(&f2));
        assert!(g2.complete("fresh".into(), 1));
        assert_eq!(cache.get("k").as_deref(), Some("fresh"));

        // Detached leader f1 completes late: rejected from ready cache by Arc::ptr_eq,
        // yet its attached waiter w1 still receives f1's outcome without deadlocking.
        assert!(!g1.complete("stale".into(), 1));
        assert_eq!(cache.get("k").as_deref(), Some("fresh"));
        assert_eq!(w1.take_outcome(), Some(Ok("stale".into())));
        assert_eq!(cache.inflight_len(), 0);
        assert_eq!(cache.current_weight(), cache.exact_ready_weight());
    }

    #[tokio::test]
    async fn broadcast_rejected_admission_still_delivers_outcome_to_followers() {
        let cache = Arc::new(VersionedSingleflightCache::<
            String,
            String,
            Broadcast<String>,
            bool,
        >::with_state(16, u64::MAX, false));

        let BroadcastClaim::Leader(f1) = cache.acquire("k".into()) else {
            panic!("expected leader");
        };
        let BroadcastClaim::Wait(w1) = cache.acquire("k".into()) else {
            panic!("expected waiter");
        };
        let g1 = cache.broadcast_guard("k".into(), f1);

        let c_wait = Arc::clone(&cache);
        let waiter = tokio::spawn(async move { c_wait.wait_broadcast("k", &w1, false).await });
        tokio::task::yield_now().await;

        // Admission predicate returns false based on gate state (`*admit_allowed == false`).
        assert!(!g1.complete_if("computed".into(), 1, |allowed, _| *allowed));
        assert!(cache.get("k").is_none(), "rejected value must not be cached");
        assert_eq!(
            waiter.await.unwrap(),
            Some(Ok("computed".into())),
            "attached follower must still receive leader's computed value"
        );
        assert_eq!(cache.inflight_len(), 0);
    }

    #[tokio::test]
    async fn retry_serially_queued_follower_crosses_clear_and_coalesces_in_new_epoch() {
        let cache = Arc::new(VersionedSingleflightCache::<String, String, RetrySerially>::new(16));
        let calls = Arc::new(AtomicUsize::new(0));

        // Leader 1 acquires lease in epoch 0.
        let lease1 = cache.lock_current("k".into()).await;
        assert_eq!(lease1.start_epoch(), 0);

        // Follower queues on epoch 0.
        let c_f = Arc::clone(&cache);
        let calls_f = Arc::clone(&calls);
        let follower = tokio::spawn(async move {
            c_f.get_or_try_fetch(
                "k",
                str::to_string,
                |_, _| 1,
                || {
                    calls_f.fetch_add(1, Ordering::SeqCst);
                    async { Ok::<_, ()>("v2".to_string()) }
                },
            )
            .await
        });
        tokio::task::yield_now().await;

        // Clear detaches lease1, bumps epoch to 1, and wakes queued follower immediately.
        cache.clear();
        assert_eq!(cache.clear_epoch(), 1);

        let res = tokio::time::timeout(Duration::from_secs(2), follower)
            .await
            .expect("queued follower must wake on clear")
            .unwrap();
        assert_eq!(res, Ok("v2".to_string()));
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // Pre-clear leader1 attempting to publish stale v1 is rejected.
        assert!(!lease1.put_if_current("v1".into(), 1));
        assert_eq!(cache.get("k").as_deref(), Some("v2"));
        drop(lease1);
        assert_eq!(cache.inflight_len(), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrency_stress_clear_evict_where_detached_leader_and_follower_cancel() {
        let cache = Arc::new(VersionedSingleflightCache::<
            u64,
            u64,
            Broadcast<String>,
        >::new(16));
        let mut tasks = Vec::new();

        // 12 worker tasks hammering acquire/complete/fail/abort + follower cancellation.
        for tid in 0..12u64 {
            let c = Arc::clone(&cache);
            tasks.push(tokio::spawn(async move {
                let mut rng = tid.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x517c_c1b7_2722_0a95;
                for step in 0..120u64 {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let key = rng % 32;
                    match c.acquire(key) {
                        BroadcastClaim::Hit(_) => {}
                        BroadcastClaim::Leader(flight) => {
                            let guard = c.broadcast_guard(key, flight);
                            if step.is_multiple_of(3) {
                                tokio::task::yield_now().await;
                            }
                            match rng % 5 {
                                0 => drop(guard), // cancel/abort
                                1 => guard.fail(Arc::new("boom".into())),
                                _ => {
                                    let _ = guard.complete(key, 1);
                                }
                            }
                        }
                        BroadcastClaim::Wait(flight) => {
                            if rng.is_multiple_of(4) {
                                // Simulate mid-wait follower cancellation.
                                let fut = c.wait_broadcast(&key, &flight, false);
                                let _ = tokio::time::timeout(Duration::from_micros(1), fut).await;
                            } else {
                                let _ = tokio::time::timeout(
                                    Duration::from_secs(2),
                                    c.wait_broadcast(&key, &flight, false),
                                )
                                .await
                                .expect("broadcast waiter deadlocked");
                            }
                        }
                    }
                }
            }));
        }

        // 2 invalidator tasks concurrently running `evict_where` and `clear`.
        for inv in 0..2u64 {
            let c = Arc::clone(&cache);
            tasks.push(tokio::spawn(async move {
                for step in 0..40u64 {
                    if (step + inv).is_multiple_of(5) {
                        c.clear();
                    } else {
                        let parity = step & 1;
                        c.evict_where(|k, _| (k & 1) == parity, |k, _| (k & 1) == parity);
                    }
                    tokio::task::yield_now().await;
                }
            }));
        }

        for h in tasks {
            tokio::time::timeout(Duration::from_secs(10), h)
                .await
                .expect("stress task deadlocked")
                .unwrap();
        }

        assert_eq!(cache.inflight_len(), 0, "no leaked in-flight slots");
        assert_eq!(
            cache.current_weight(),
            cache.exact_ready_weight(),
            "atomic weight must match exact ready weight"
        );
        assert!(
            cache.current_weight() <= cache.limit(),
            "settled weight {} must be <= limit {}",
            cache.current_weight(),
            cache.limit()
        );
    }
}
