use std::future::Future;
use std::sync::{Arc, Weak};
use std::task::{Context, Poll};
use std::time::Duration;

use bytes::Bytes;
use dashmap::DashMap;
use dashmap::mapref::entry::Entry;
use futures_util::stream::{self, FuturesUnordered, StreamExt};
use futures_util::task::AtomicWaker;
use parking_lot::Mutex;
use tokio::sync::{Notify, oneshot};
use tokio::time::Instant;

use crate::backend::{IoError, RangeResponse, RemoteValidator, TileByteReq, coalesce_ranges};
use crate::byte_store::{
    ByteStore, DEFAULT_RANGE_GAP_BYTES, DEFAULT_RANGE_MAX_SPAN_BYTES, MaybeSend,
    slice_coalesced_span_item, slice_coalesced_span_items,
};
use crate::coalescer::{
    DEFAULT_SERVER_COALESCE_MAX_MS, DEFAULT_SERVER_COALESCE_MS, current_batching_deadline,
};

const FLUSH_ITEM_THRESHOLD: usize = 64;
const FLUSH_BYTE_THRESHOLD: u64 = 16 * 1024 * 1024;
const MIN_BURST_IDLE_US: u64 = 1_500;
const MAX_BUILDER_WINDOW: Duration = Duration::from_secs(60);

/// Configuration for [`CoalescedStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoalesceConfig {
    /// Micro-batching collection window for cross-request coalescing.
    ///
    /// Set to `Duration::ZERO` (or use [`CoalesceConfig::immediate`]) to skip cross-request
    /// waiting while still coalescing multi-range [`ByteStore::get_ranges`] calls with
    /// `gap_threshold` and `max_span_bytes`.
    pub window: Duration,
    /// Upper bound for sliding-window extension when mergeable arrivals extend a burst.
    /// Equal to `window` for a fixed window.
    pub max_window: Duration,
    /// Maximum byte gap between adjacent ranges merged into one span.
    pub gap_threshold: u64,
    /// Maximum total byte length of a single merged span.
    pub max_span_bytes: u64,
    /// Maximum concurrent merged spans dispatched per batch flush.
    pub max_span_concurrency: usize,
}

impl Default for CoalesceConfig {
    fn default() -> Self {
        Self::adaptive(
            Duration::from_millis(DEFAULT_SERVER_COALESCE_MS),
            Duration::from_millis(DEFAULT_SERVER_COALESCE_MAX_MS),
        )
    }
}

impl CoalesceConfig {
    /// Fixed cross-request coalescing window (non-adaptive).
    pub fn fixed(window: Duration) -> Self {
        let window = window.min(MAX_BUILDER_WINDOW);
        Self {
            window,
            max_window: window,
            gap_threshold: DEFAULT_RANGE_GAP_BYTES,
            max_span_bytes: DEFAULT_RANGE_MAX_SPAN_BYTES,
            max_span_concurrency: 16,
        }
    }

    /// Adaptive sliding coalescing window (`window` initial, extending up to `max_window` on
    /// mergeable arrivals).
    pub fn adaptive(window: Duration, max_window: Duration) -> Self {
        let window = window.min(MAX_BUILDER_WINDOW);
        let max_window = max_window.min(MAX_BUILDER_WINDOW).max(window);
        Self {
            window,
            max_window,
            gap_threshold: DEFAULT_RANGE_GAP_BYTES,
            max_span_bytes: DEFAULT_RANGE_MAX_SPAN_BYTES,
            max_span_concurrency: 16,
        }
    }

    /// Immediate dispatch (`window == 0`): no cross-request sleep, while still coalescing
    /// multi-range `get_ranges` / `get_ranges_validated` batches with custom `gap_threshold`
    /// and `max_span_bytes`.
    pub fn immediate() -> Self {
        Self::fixed(Duration::ZERO)
    }

    /// Override the maximum byte gap between merged ranges.
    #[inline]
    pub fn with_gap_threshold(mut self, gap_threshold: u64) -> Self {
        self.gap_threshold = gap_threshold;
        self
    }

    /// Override the maximum merged span length in bytes.
    #[inline]
    pub fn with_max_span_bytes(mut self, max_span_bytes: u64) -> Self {
        self.max_span_bytes = max_span_bytes.max(1);
        self
    }

    /// Override the maximum number of concurrent merged spans per batch flush.
    #[inline]
    pub fn with_max_span_concurrency(mut self, max_span_concurrency: usize) -> Self {
        self.max_span_concurrency = max_span_concurrency.max(1);
        self
    }
}

struct PendingWaiter {
    offset: u64,
    len: u32,
    tx: oneshot::Sender<Result<RangeResponse, IoError>>,
}

struct ByteSpanFlight {
    start: u64,
    end: u64,
    validator: Option<RemoteValidator>,
    cancellation: AtomicWaker,
    state: Mutex<FlightState>,
    /// Keep the parent `ObjectFlights` entry alive in the active registry until this flight drops.
    _object: Arc<ObjectFlights>,
}

#[derive(Default)]
struct FlightState {
    waiters: Vec<PendingWaiter>,
    closed: bool,
}

impl ByteSpanFlight {
    fn new(
        start: u64,
        end: u64,
        validator: Option<RemoteValidator>,
        waiters: Vec<PendingWaiter>,
        object: Arc<ObjectFlights>,
    ) -> Self {
        Self {
            start,
            end,
            validator,
            cancellation: AtomicWaker::new(),
            state: Mutex::new(FlightState {
                waiters,
                closed: false,
            }),
            _object: object,
        }
    }

    fn covers(&self, offset: u64, len: u32, validator: Option<&RemoteValidator>) -> bool {
        self.validator.as_ref() == validator
            && self.start <= offset
            && offset
                .checked_add(u64::from(len))
                .is_some_and(|end| end <= self.end)
    }

    fn attach(&self, waiter: PendingWaiter) -> Result<(), PendingWaiter> {
        let mut state = self.state.lock();
        if state.closed {
            return Err(waiter);
        }
        state.waiters.push(waiter);
        self.cancellation.wake();
        Ok(())
    }

    fn poll_cancelled(&self, cx: &mut Context<'_>) -> Poll<()> {
        self.cancellation.register(cx.waker());
        let mut state = self.state.lock();
        state
            .waiters
            .retain_mut(|w| w.tx.poll_closed(cx).is_pending());
        if state.waiters.is_empty() {
            state.closed = true;
            Poll::Ready(())
        } else {
            Poll::Pending
        }
    }

    fn finish(&self, uri: &str, result: Result<RangeResponse, IoError>) {
        let waiters = {
            let mut state = self.state.lock();
            state.closed = true;
            std::mem::take(&mut state.waiters)
        };
        match result {
            Ok(resp) => {
                for w in waiters {
                    if w.tx.is_closed() {
                        continue;
                    }
                    let req = TileByteReq {
                        slot: 0,
                        offset: w.offset,
                        len: w.len,
                    };
                    let outcome = slice_coalesced_span_item(uri, self.start, self.end, req, &resp)
                        .map(|slice| RangeResponse {
                            bytes: slice,
                            etag: resp.etag.clone(),
                            last_modified: resp.last_modified.clone(),
                            total_size: resp.total_size,
                        });
                    let _ = w.tx.send(outcome);
                }
            }
            Err(err) => {
                let mut live: Vec<PendingWaiter> =
                    waiters.into_iter().filter(|w| !w.tx.is_closed()).collect();
                if live.len() == 1 {
                    if let Some(w) = live.pop() {
                        let _ = w.tx.send(Err(err));
                    }
                } else if !live.is_empty() {
                    let shared = Arc::new(err);
                    for w in live {
                        let _ = w.tx.send(Err(IoError::Shared(Arc::clone(&shared))));
                    }
                }
            }
        }
    }
}

type ActiveRegistry = DashMap<String, Weak<ObjectFlights>, ahash::RandomState>;

struct ObjectFlights {
    registry: Arc<ActiveRegistry>,
    uri: String,
    spans: Mutex<Vec<Weak<ByteSpanFlight>>>,
}

impl Drop for ObjectFlights {
    fn drop(&mut self) {
        self.registry
            .remove_if(&self.uri, |_, weak| std::ptr::eq(weak.as_ptr(), self));
    }
}

type BatchKey = (String, Option<RemoteValidator>);
type PendingBatchMap = DashMap<BatchKey, PendingBatch, ahash::RandomState>;

struct PendingBatch {
    uri: String,
    validator: Option<RemoteValidator>,
    items: Vec<PendingWaiter>,
    total_bytes: u64,
    span_concurrency: usize,
    deadline: Arc<Mutex<Instant>>,
    hard_deadline: Instant,
    flush_notify: Arc<Notify>,
}

/// Ensures that if the spawned flusher task is dropped before taking its batch (e.g. runtime
/// teardown), the pending slot is pruned and all waiting `oneshot` receivers wake immediately.
struct BatchOwnerGuard {
    pending: Arc<PendingBatchMap>,
    key: Option<BatchKey>,
    notify: Arc<Notify>,
}

impl BatchOwnerGuard {
    fn take_batch(&mut self) -> Option<PendingBatch> {
        let key = self.key.take()?;
        self.pending
            .remove_if(&key, |_, batch| Arc::ptr_eq(&batch.flush_notify, &self.notify))
            .map(|(_, batch)| batch)
    }
}

impl Drop for BatchOwnerGuard {
    fn drop(&mut self) {
        drop(self.take_batch());
    }
}

fn attach_to_active(
    spans: &[Weak<ByteSpanFlight>],
    mut waiter: PendingWaiter,
    validator: Option<&RemoteValidator>,
) -> Option<PendingWaiter> {
    for flight in spans.iter().filter_map(Weak::upgrade) {
        if flight.covers(waiter.offset, waiter.len, validator) {
            match flight.attach(waiter) {
                Ok(()) => return None,
                Err(returned) => waiter = returned,
            }
        }
    }
    Some(waiter)
}

fn classify_arrival(
    items: &[PendingWaiter],
    old_count: usize,
    bytes: u64,
    gap: u64,
    limit: u64,
) -> (bool, bool) {
    if items.len() >= FLUSH_ITEM_THRESHOLD || bytes >= FLUSH_BYTE_THRESHOLD {
        return (true, false);
    }
    if let [item] = items {
        return (u64::from(item.len) >= limit, false);
    }
    let reqs = items
        .iter()
        .enumerate()
        .map(|(slot, item)| TileByteReq {
            slot,
            offset: item.offset,
            len: item.len,
        })
        .collect();
    let spans = coalesce_ranges(reqs, gap, limit);
    let saturated = spans
        .iter()
        .any(|span| span.end.saturating_sub(span.start) >= limit);
    let merge = spans.iter().any(|span| {
        span.items.iter().any(|r| r.slot < old_count)
            && span.items.iter().any(|r| r.slot >= old_count)
    });
    (saturated, merge)
}

#[inline]
fn recv_coalesced(
    res: Result<Result<RangeResponse, IoError>, oneshot::error::RecvError>,
) -> Result<RangeResponse, IoError> {
    res.unwrap_or_else(|_| {
        Err(IoError::Fs(std::io::Error::other(
            "byte-store range coalescer batch task dropped",
        )))
    })
}

/// Composable cross-request and multi-range coalescing middleware for any [`ByteStore`].
///
/// - Merges concurrent `get_range` / `get_range_validated` / `get_ranges` / `get_ranges_validated`
///   requests targeting the same `(uri, validator)` into minimal contiguous spans via
///   [`coalesce_ranges`].
/// - Zero-copy [`Bytes::slice`] fan-out preserving exact EOF clamping and truncation rejection
///   invariants (`total_size` known vs. unknown).
/// - Active-flight attachment: late arrivals covered by an already-dispatched span attach without
///   issuing a duplicate inner request.
/// - 100% cancel-safe: prunes cancelled callers before dispatch and aborts the in-flight inner
///   fetch if and only if every waiter on that span cancels.
/// - Cooperates with [`crate::BatchingBudget`] (`already_batched()` dispatches immediately).
#[derive(Clone)]
pub struct CoalescedStore<S> {
    inner: S,
    config: CoalesceConfig,
    pending: Arc<PendingBatchMap>,
    active: Arc<ActiveRegistry>,
    store_id: u64,
}

impl<S: std::fmt::Debug> std::fmt::Debug for CoalescedStore<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CoalescedStore")
            .field("inner", &self.inner)
            .field("config", &self.config)
            .field("pending_batches", &self.pending.len())
            .field("active_objects", &self.active.len())
            .finish_non_exhaustive()
    }
}

impl<S> CoalescedStore<S> {
    /// Wrap `inner` with the given [`CoalesceConfig`].
    pub fn new(inner: S, config: CoalesceConfig) -> Self {
        Self {
            inner,
            config,
            pending: Arc::new(DashMap::with_hasher(ahash::RandomState::new())),
            active: Arc::new(DashMap::with_hasher(ahash::RandomState::new())),
            store_id: super::next_middleware_store_id(),
        }
    }

    /// Access the active [`CoalesceConfig`].
    #[inline]
    pub fn config(&self) -> CoalesceConfig {
        self.config
    }

    /// Number of currently queued pending batches (useful for diagnostics and tests).
    #[inline]
    pub fn pending_batches(&self) -> usize {
        self.pending.len()
    }

    /// Borrow the wrapped inner store.
    #[inline]
    pub fn inner(&self) -> &S {
        &self.inner
    }

    /// Unwrap and return the inner store.
    #[inline]
    pub fn into_inner(self) -> S {
        self.inner
    }

    fn object_flights(&self, uri: &str) -> Arc<ObjectFlights> {
        let mut entry = self.active.entry(uri.to_string()).or_default();
        if let Some(object) = entry.upgrade() {
            return object;
        }
        let object = Arc::new(ObjectFlights {
            registry: Arc::clone(&self.active),
            uri: uri.to_string(),
            spans: Mutex::new(Vec::new()),
        });
        *entry = Arc::downgrade(&object);
        object
    }
}

impl<S: ByteStore> CoalescedStore<S> {
    fn enqueue_ranges(
        &self,
        uri: &str,
        validator: Option<RemoteValidator>,
        ranges: &[(u64, u32)],
        span_concurrency: usize,
    ) -> Vec<oneshot::Receiver<Result<RangeResponse, IoError>>> {
        if ranges.is_empty() {
            return Vec::new();
        }
        let mut receivers = Vec::with_capacity(ranges.len());
        let mut new_items = Vec::with_capacity(ranges.len());
        let mut added_bytes = 0u64;

        let object = self.object_flights(uri);
        let mut spans = object.spans.lock();
        spans.retain(|w| w.strong_count() > 0);
        for &(offset, len) in ranges {
            let (tx, rx) = oneshot::channel();
            receivers.push(rx);
            let waiter = PendingWaiter { offset, len, tx };
            if let Some(waiter) = attach_to_active(&spans, waiter, validator.as_ref()) {
                new_items.push(waiter);
                added_bytes = added_bytes.saturating_add(u64::from(len));
            }
        }
        if new_items.is_empty() {
            return receivers;
        }

        let window = self.config.window;
        let max_window = self.config.max_window.max(window);
        let window_us = window.as_micros() as u64;
        let burst_idle_us = (window_us / 2).max(MIN_BURST_IDLE_US).min(window_us);
        let adaptive_sliding = max_window > window;

        let now = Instant::now();
        let budget = current_batching_deadline().unwrap_or(now + max_window);
        let gap = self.config.gap_threshold;
        let span_limit = self.config.max_span_bytes;

        let key = (uri.to_string(), validator.clone());
        let spawn_flusher = match self.pending.entry(key.clone()) {
            Entry::Occupied(mut entry) => {
                let batch = entry.get_mut();
                let before = batch.items.len();
                batch.items.retain(|it| !it.tx.is_closed());
                if batch.items.len() != before {
                    batch.total_bytes = batch.items.iter().map(|it| u64::from(it.len)).sum();
                }
                batch.span_concurrency = batch.span_concurrency.min(span_concurrency);
                let old_count = batch.items.len();
                batch.items.extend(new_items);
                batch.total_bytes = batch.total_bytes.saturating_add(added_bytes);
                let (flush, merge) =
                    classify_arrival(&batch.items, old_count, batch.total_bytes, gap, span_limit);
                batch.hard_deadline = batch.hard_deadline.min(budget);
                let mut deadline = batch.deadline.lock();
                let next = if flush || *deadline <= now {
                    now
                } else if adaptive_sliding && merge {
                    (*deadline).max(now + Duration::from_micros(burst_idle_us))
                } else {
                    *deadline
                }
                .min(batch.hard_deadline);
                if next < *deadline {
                    batch.flush_notify.notify_one();
                }
                *deadline = next;
                None
            }
            Entry::Vacant(entry) => {
                let notify = Arc::new(Notify::new());
                let hard_deadline = budget.min(now + max_window);
                let (flush, _) =
                    classify_arrival(&new_items, 0, added_bytes, gap, span_limit);
                let until = if flush {
                    now
                } else {
                    (now + window).min(hard_deadline)
                };
                let deadline = Arc::new(Mutex::new(until));
                entry.insert(PendingBatch {
                    uri: uri.to_string(),
                    validator,
                    items: new_items,
                    total_bytes: added_bytes,
                    span_concurrency,
                    deadline: Arc::clone(&deadline),
                    hard_deadline,
                    flush_notify: Arc::clone(&notify),
                });
                Some((notify, deadline))
            }
        };

        drop(spans);

        if let Some((notify, deadline)) = spawn_flusher {
            let inner = self.inner.clone();
            let owner_guard = BatchOwnerGuard {
                pending: Arc::clone(&self.pending),
                key: Some(key),
                notify,
            };
            tokio::spawn(async move {
                loop {
                    let until = *deadline.lock();
                    if until <= Instant::now() {
                        break;
                    }
                    tokio::select! {
                        _ = owner_guard.notify.notified() => {},
                        _ = tokio::time::sleep_until(until) => {},
                    }
                }
                execute_batch(inner, owner_guard, object, gap, span_limit).await;
            });
        }

        receivers
    }

    async fn fetch_immediate_ranges(
        &self,
        uri: &str,
        reqs: &[TileByteReq],
        max_concurrency: usize,
        validator: Option<&RemoteValidator>,
    ) -> Result<Vec<Bytes>, IoError> {
        let count = reqs.len();
        if count == 0 {
            return Ok(Vec::new());
        }
        let indexed: Vec<TileByteReq> = reqs
            .iter()
            .enumerate()
            .map(|(slot, r)| TileByteReq {
                slot,
                offset: r.offset,
                len: r.len,
            })
            .collect();
        let spans = coalesce_ranges(
            indexed,
            self.config.gap_threshold,
            self.config.max_span_bytes,
        );
        let mut results = vec![Bytes::new(); count];
        let concurrency = max_concurrency
            .min(self.config.max_span_concurrency)
            .max(1);
        let uri_owned = uri.to_string();
        let val_owned = validator.cloned();
        let inner = self.inner.clone();

        let mut fetches = stream::iter(spans.into_iter().map(|span| {
            let s = inner.clone();
            let u = uri_owned.clone();
            let v = val_owned.clone();
            async move {
                let len = span.end.saturating_sub(span.start);
                let resp = match v.as_ref() {
                    Some(val) => s.get_range_validated(&u, span.start, len, Some(val)).await?,
                    None => s.get_range(&u, span.start, len).await?,
                };
                Ok::<_, IoError>((span, resp))
            }
        }))
        .buffer_unordered(concurrency);

        while let Some(res) = fetches.next().await {
            let (span, resp) = res?;
            slice_coalesced_span_items(&uri_owned, span, &resp, &mut results)?;
        }
        Ok(results)
    }
}

async fn execute_batch<S: ByteStore>(
    inner: S,
    mut owner: BatchOwnerGuard,
    object: Arc<ObjectFlights>,
    gap_threshold: u64,
    max_span_bytes: u64,
) {
    let (uri, span_concurrency, flights) = {
        let mut active = object.spans.lock();
        let Some(mut batch) = owner.take_batch() else {
            return;
        };
        batch.items.retain(|it| !it.tx.is_closed());
        let items: Vec<PendingWaiter> = batch
            .items
            .drain(..)
            .filter_map(|w| attach_to_active(&active, w, batch.validator.as_ref()))
            .collect();
        if items.is_empty() {
            return;
        }
        let reqs: Vec<TileByteReq> = items
            .iter()
            .enumerate()
            .map(|(slot, it)| TileByteReq {
                slot,
                offset: it.offset,
                len: it.len,
            })
            .collect();
        let mut items: Vec<Option<PendingWaiter>> = items.into_iter().map(Some).collect();
        let spans = coalesce_ranges(reqs, gap_threshold, max_span_bytes);
        let flights: Vec<Arc<ByteSpanFlight>> = spans
            .into_iter()
            .map(|span| {
                let waiters = span
                    .items
                    .iter()
                    .filter_map(|req| items[req.slot].take())
                    .collect();
                let flight = Arc::new(ByteSpanFlight::new(
                    span.start,
                    span.end,
                    batch.validator.clone(),
                    waiters,
                    Arc::clone(&object),
                ));
                active.push(Arc::downgrade(&flight));
                flight
            })
            .collect();
        (batch.uri, batch.span_concurrency, flights)
    };

    let concurrency = span_concurrency.min(flights.len()).max(1);
    let uri_ref = &uri;
    let inner_ref = &inner;
    let mut fetches = stream::iter(flights)
        .map(|flight| async move {
            let len = flight.end.saturating_sub(flight.start);
            let fetch = async {
                match flight.validator.as_ref() {
                    Some(val) => {
                        inner_ref
                            .get_range_validated(uri_ref, flight.start, len, Some(val))
                            .await
                    }
                    None => inner_ref.get_range(uri_ref, flight.start, len).await,
                }
            };
            let res = tokio::select! {
                biased;
                () = std::future::poll_fn(|cx| flight.poll_cancelled(cx)) => return,
                res = fetch => res,
            };
            flight.finish(uri_ref, res);
        })
        .buffer_unordered(concurrency);

    while fetches.next().await.is_some() {}
}

impl<S: ByteStore> ByteStore for CoalescedStore<S> {
    fn decode_working_memory(&self) -> Option<&Arc<cogzilla_rt::WorkingMemoryBudget>> {
        self.inner.decode_working_memory()
    }

    fn get_range(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
    ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
        self.get_range_validated(uri, offset, len, None)
    }

    fn get_range_validated(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
        validator: Option<&RemoteValidator>,
    ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
        let store = self.clone();
        let uri_owned = uri.to_string();
        let val_owned = validator.filter(|v| v.is_present()).cloned();
        async move {
            // Bypass coalescer for zero-length reads, >4 GiB reads, or immediate-mode single reads.
            let Ok(len_u32) = u32::try_from(len) else {
                return match val_owned.as_ref() {
                    Some(v) => {
                        store
                            .inner
                            .get_range_validated(&uri_owned, offset, len, Some(v))
                            .await
                    }
                    None => store.inner.get_range(&uri_owned, offset, len).await,
                };
            };
            if len_u32 == 0 || store.config.window.is_zero() {
                return match val_owned.as_ref() {
                    Some(v) => {
                        store
                            .inner
                            .get_range_validated(&uri_owned, offset, len, Some(v))
                            .await
                    }
                    None => store.inner.get_range(&uri_owned, offset, len).await,
                };
            }

            let mut receivers = store.enqueue_ranges(
                &uri_owned,
                val_owned,
                &[(offset, len_u32)],
                store.config.max_span_concurrency,
            );
            let Some(rx) = receivers.pop() else {
                return Err(IoError::Transport("coalescer returned empty receiver list".into()));
            };
            recv_coalesced(rx.await)
        }
    }

    fn get_suffix(
        &self,
        uri: &str,
        suffix_len: u64,
    ) -> impl Future<Output = Result<Option<RangeResponse>, IoError>> + MaybeSend {
        self.inner.get_suffix(uri, suffix_len)
    }

    fn get_size(
        &self,
        uri: &str,
    ) -> impl Future<Output = Result<Option<u64>, IoError>> + MaybeSend {
        self.inner.get_size(uri)
    }

    fn get_ranges(
        &self,
        uri: &str,
        reqs: &[TileByteReq],
        max_concurrency: usize,
    ) -> impl Future<Output = Result<Vec<Bytes>, IoError>> + MaybeSend {
        self.get_ranges_validated(uri, reqs, max_concurrency, None)
    }

    fn get_ranges_validated(
        &self,
        uri: &str,
        reqs: &[TileByteReq],
        max_concurrency: usize,
        validator: Option<&RemoteValidator>,
    ) -> impl Future<Output = Result<Vec<Bytes>, IoError>> + MaybeSend {
        let store = self.clone();
        let uri_owned = uri.to_string();
        let reqs_owned = reqs.to_vec();
        let val_owned = validator.filter(|v| v.is_present()).cloned();
        async move {
            if reqs_owned.is_empty() {
                return Ok(Vec::new());
            }
            if store.config.window.is_zero() {
                return store
                    .fetch_immediate_ranges(
                        &uri_owned,
                        &reqs_owned,
                        max_concurrency,
                        val_owned.as_ref(),
                    )
                    .await;
            }

            let ranges: Vec<(u64, u32)> = reqs_owned.iter().map(|r| (r.offset, r.len)).collect();
            let concurrency = max_concurrency
                .min(store.config.max_span_concurrency)
                .max(1);
            let receivers = store.enqueue_ranges(&uri_owned, val_owned, &ranges, concurrency);
            let mut out = vec![Bytes::new(); receivers.len()];
            let mut pending: FuturesUnordered<_> = receivers
                .into_iter()
                .enumerate()
                .map(|(slot, rx)| async move { (slot, recv_coalesced(rx.await)) })
                .collect();
            while let Some((slot, res)) = pending.next().await {
                out[slot] = res?.bytes;
            }
            Ok(out)
        }
    }

    fn get_bytes_capped(
        &self,
        uri: &str,
        max_bytes: usize,
    ) -> impl Future<Output = Result<Bytes, IoError>> + MaybeSend {
        self.inner.get_bytes_capped(uri, max_bytes)
    }

    fn list_prefix(
        &self,
        uri_prefix: &str,
        max_keys: usize,
    ) -> impl Future<Output = Result<Vec<String>, IoError>> + MaybeSend {
        self.inner.list_prefix(uri_prefix, max_keys)
    }

    fn head_validator(&self, uri: &str) -> impl Future<Output = Option<String>> + MaybeSend {
        self.inner.head_validator(uri)
    }

    fn get_object_conditional(
        &self,
        uri: &str,
        max_bytes: usize,
        validator: Option<&RemoteValidator>,
    ) -> impl Future<Output = Result<crate::ConditionalBytes, IoError>> + MaybeSend {
        self.inner
            .get_object_conditional(uri, max_bytes, validator)
    }

    fn is_unchanged(
        &self,
        uri: &str,
        validator: &RemoteValidator,
    ) -> impl Future<Output = bool> + MaybeSend {
        self.inner.is_unchanged(uri, validator)
    }

    fn remote_cache_ttl(&self) -> std::time::Duration {
        self.inner.remote_cache_ttl()
    }

    fn max_open_uris(&self) -> usize {
        self.inner.max_open_uris()
    }

    fn is_local_fs(&self) -> bool {
        self.inner.is_local_fs()
    }

    fn store_id(&self) -> u64 {
        self.store_id
    }
}
