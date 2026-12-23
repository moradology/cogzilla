//! Adaptive batching policy shared by [`super::RemoteRangeCoalescer`] and
//! [`crate::CoalescedStore`]: per-origin telemetry, sparse bypass, span limits, the sliding
//! window, batch ownership, and attachment to active spans. Each adapter supplies its object
//! identity, origin fingerprint, transport, and reply type through [`SpanState`].

use std::future::Future;
use std::hash::Hash;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Weak};
use std::task::{Context, Poll};
use std::time::Duration;

use dashmap::DashMap;
use dashmap::mapref::entry::Entry;
use futures_util::stream::{self, StreamExt};
use futures_util::task::AtomicWaker;
use parking_lot::Mutex;
use tokio::sync::{Notify, oneshot};
use tokio::time::Instant;

use super::current_batching_deadline;
use crate::backend::{CoalescedSpan, RemoteValidator, TileByteReq, coalesce_ranges};

const FLUSH_ITEM_THRESHOLD: usize = 64;
const FLUSH_BYTE_THRESHOLD: u64 = 16 * 1024 * 1024;
const SPARSE_IDLE_US: u64 = 20_000;
const LOW_RTT_US: u64 = 6_000;
const MIN_BURST_IDLE_US: u64 = 1_500;
const COLD_SPAN_CAP_BYTES: u64 = 2 * 1024 * 1024;
const MAX_TRACKED_ORIGINS: usize = 256;

/// The adapter-specific half of a [`Flight`], guarded by the flight's lock.
pub(crate) trait SpanState: Sized {
    /// Identity of one object generation. Only requests for equal keys share spans.
    type ObjectKey: Clone + Eq + Hash;
    /// Keeps batches for one object apart when they need different handling.
    type Kind: Copy + Eq + Hash;
    /// What a batch needs, beyond its object key, to issue its GETs.
    type Target;
    type Reply;

    fn new(start: u64, validator: Option<&RemoteValidator>, waiters: Vec<Waiter<Self>>) -> Self;
    fn waiters(&mut self) -> &mut Vec<Waiter<Self>>;
    fn is_closed(&self) -> bool;
    fn close(&mut self);

    /// Answer `waiter` from bytes that have already arrived, or hand it back to wait.
    fn deliver_ready(&mut self, _start: u64, waiter: Waiter<Self>) -> Option<Waiter<Self>> {
        Some(waiter)
    }
}

/// One caller's range and the channel its reply goes to.
pub(crate) struct Waiter<S: SpanState> {
    pub(crate) offset: u64,
    pub(crate) len: u32,
    pub(crate) kind: S::Kind,
    pub(crate) tx: oneshot::Sender<S::Reply>,
}

/// One dispatched wire span. Attachment, delivery, and the decision to abort the last waiter
/// share one lock. No lock is held over network I/O.
pub(crate) struct Flight<S> {
    pub(crate) start: u64,
    pub(crate) end: u64,
    pub(crate) validator: Option<RemoteValidator>,
    pub(crate) cancellation: AtomicWaker,
    pub(crate) state: Mutex<S>,
}

impl<S: SpanState> Flight<S> {
    pub(crate) fn new(
        start: u64,
        end: u64,
        validator: Option<RemoteValidator>,
        waiters: Vec<Waiter<S>>,
    ) -> Self {
        let state = Mutex::new(S::new(start, validator.as_ref(), waiters));
        Self {
            start,
            end,
            validator,
            cancellation: AtomicWaker::new(),
            state,
        }
    }

    fn covers(&self, offset: u64, len: u32, validator: Option<&RemoteValidator>) -> bool {
        self.validator.as_ref() == validator
            && self.start <= offset
            && offset
                .checked_add(u64::from(len))
                .is_some_and(|end| end <= self.end)
    }

    fn attach(&self, waiter: Waiter<S>) -> Result<(), Waiter<S>> {
        let mut state = self.state.lock();
        if state.is_closed() {
            return Err(waiter);
        }
        if let Some(waiter) = state.deliver_ready(self.start, waiter) {
            state.waiters().push(waiter);
            self.cancellation.wake();
        }
        Ok(())
    }

    pub(crate) fn poll_cancelled(&self, cx: &mut Context<'_>) -> Poll<()> {
        self.cancellation.register(cx.waker());
        let mut state = self.state.lock();
        let waiters = state.waiters();
        waiters.retain_mut(|waiter| waiter.tx.poll_closed(cx).is_pending());
        if waiters.is_empty() {
            state.close();
            Poll::Ready(())
        } else {
            Poll::Pending
        }
    }
}

/// Active spans of one object generation, registered for as long as a caller or batch holds it.
/// Removing it from [`SpanBatcher::objects`] starts a new generation: pending batches are keyed by
/// its address, so later requests can reach neither its batches nor its spans.
pub(crate) struct ObjectFlights<S: SpanState> {
    batcher: Arc<SpanBatcher<S>>,
    pub(crate) key: S::ObjectKey,
    pub(crate) spans: Mutex<Vec<Weak<Flight<S>>>>,
}

impl<S: SpanState> Drop for ObjectFlights<S> {
    fn drop(&mut self) {
        self.batcher
            .objects
            .remove_if(&self.key, |_, weak| std::ptr::eq(weak.as_ptr(), self));
    }
}

impl<S: SpanState> ObjectFlights<S> {
    /// Whether an active span already covers one of `ranges`.
    pub(crate) fn covers_any(
        &self,
        validator: Option<&RemoteValidator>,
        mut ranges: impl Iterator<Item = (u64, u32)>,
    ) -> bool {
        let spans = self.spans.lock();
        ranges.any(|(offset, len)| {
            spans
                .iter()
                .filter_map(Weak::upgrade)
                .any(|flight| flight.covers(offset, len, validator))
        })
    }
}

fn attach_to_active<S: SpanState>(
    spans: &[Weak<Flight<S>>],
    mut waiter: Waiter<S>,
    validator: Option<&RemoteValidator>,
) -> Option<Waiter<S>> {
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

/// Lock-free per-origin adaptive telemetry (4 atomics, zero mutexes on hot path).
#[derive(Default)]
pub(crate) struct OriginState {
    last_enqueue_us: AtomicU64,
    ewma_rtt_us: AtomicU64,
    solo_streak: AtomicU32,
    pub(super) pending_batches: AtomicU32,
}

impl OriginState {
    #[inline]
    pub(super) fn record_rtt(&self, elapsed: Duration) {
        let sample = (elapsed.as_micros() as u64).max(1);
        let prev = self.ewma_rtt_us.load(Ordering::Relaxed);
        let next = if prev == 0 {
            sample
        } else {
            prev.saturating_add(sample) / 2
        };
        self.ewma_rtt_us.store(next, Ordering::Relaxed);
    }

    #[inline]
    fn record_batch(&self, enqueue_us: u64, callers: usize, pruned_cancelled: usize, any_ok: bool) {
        if callers > 1 || pruned_cancelled > 0 {
            self.solo_streak.store(0, Ordering::Relaxed);
        } else if any_ok && self.last_enqueue_us.load(Ordering::Relaxed) == enqueue_us {
            let cur = self.solo_streak.load(Ordering::Relaxed);
            if cur < 16 {
                self.solo_streak.store(cur + 1, Ordering::Relaxed);
            }
        }
    }
}

pub(crate) struct AdaptiveState {
    pub(crate) enabled: bool,
    epoch: Instant,
    origins: parking_lot::RwLock<ahash::AHashMap<u64, Arc<OriginState>>>,
}

impl AdaptiveState {
    #[inline]
    fn now_us(&self) -> u64 {
        (Instant::now()
            .saturating_duration_since(self.epoch)
            .as_micros() as u64)
            .max(1)
    }

    /// Telemetry for the origin with `fingerprint`, or `None` when adaptive batching is off or
    /// every tracked origin is busy.
    pub(crate) fn origin_state(
        &self,
        fingerprint: impl FnOnce() -> u64,
    ) -> Option<Arc<OriginState>> {
        if !self.enabled {
            return None;
        }
        let fp = fingerprint();
        if let Some(existing) = self.origins.read().get(&fp) {
            return Some(Arc::clone(existing));
        }
        let mut origins = self.origins.write();
        if origins.len() >= MAX_TRACKED_ORIGINS && !origins.contains_key(&fp) {
            let oldest = origins
                .iter()
                .filter(|(_, state)| {
                    state.pending_batches.load(Ordering::Acquire) == 0
                        && Arc::strong_count(state) == 1
                })
                .min_by_key(|(_, state)| state.last_enqueue_us.load(Ordering::Relaxed))
                .map(|(&key, _)| key)?;
            origins.remove(&oldest);
        }
        Some(Arc::clone(origins.entry(fp).or_default()))
    }

    /// Bypass check for sparse single-tile streams and low-RTT VPC origins.
    ///
    /// Returns `Ok` when the caller should fetch directly at 0 ms wait, or `Err` carrying the
    /// resolved origin state so the batching path avoids a second origin lookup. `covered`
    /// reports whether an active span could serve the request instead.
    pub(crate) fn try_bypass_sparse(
        &self,
        fingerprint: impl FnOnce() -> u64,
        covered: impl FnOnce() -> bool,
    ) -> Result<SparseBypassGuard, Option<Arc<OriginState>>> {
        let origin = self.origin_state(fingerprint).ok_or(None)?;
        let enqueue_us = self.now_us();
        let prev_us = origin.last_enqueue_us.swap(enqueue_us, Ordering::Relaxed);
        let gap_us = if prev_us == 0 {
            u64::MAX
        } else {
            enqueue_us.saturating_sub(prev_us)
        };
        let pending = origin.pending_batches.load(Ordering::Acquire);
        let solo = origin.solo_streak.load(Ordering::Relaxed);
        let rtt_us = origin.ewma_rtt_us.load(Ordering::Relaxed);
        if pending == 0
            && gap_us >= SPARSE_IDLE_US
            && (solo >= 1 || (rtt_us > 0 && rtt_us < LOW_RTT_US))
            && !covered()
        {
            Ok(SparseBypassGuard {
                origin,
                enqueue_us,
                started_at: Instant::now(),
            })
        } else {
            Err(Some(origin))
        }
    }
}

pub(crate) struct SparseBypassGuard {
    origin: Arc<OriginState>,
    enqueue_us: u64,
    started_at: Instant,
}

impl SparseBypassGuard {
    #[inline]
    pub(crate) fn finish_ok(self) {
        self.origin.record_rtt(self.started_at.elapsed());
        self.origin.record_batch(self.enqueue_us, 1, 0, true);
    }
}

struct PendingBatch<S: SpanState> {
    target: S::Target,
    items: Vec<Waiter<S>>,
    total_bytes: u64,
    span_concurrency: usize,
    callers: usize,
    pruned_at_enqueue: usize,
    enqueue_us: u64,
    deadline: Arc<Mutex<Instant>>,
    hard_deadline: Instant,
    origin: Option<Arc<OriginState>>,
    flush_notify: Arc<Notify>,
}

impl<S: SpanState> PendingBatch<S> {
    /// Lazily drop cancelled callers so pan-cancel churn cannot inflate bytes or spans.
    fn prune_cancelled(&mut self) -> usize {
        let before = self.items.len();
        self.items.retain(|it| !it.tx.is_closed());
        before - self.items.len()
    }
}

/// Address of the [`ObjectFlights`] (which the batch's owner keeps alive), kind, and validator.
type BatchKey<S> = (usize, <S as SpanState>::Kind, Option<RemoteValidator>);

/// One caller's ranges for [`SpanBatcher::enqueue`].
pub(crate) struct BatchRequest<'a, S: SpanState> {
    pub(crate) kind: S::Kind,
    pub(crate) target: S::Target,
    pub(crate) validator: Option<RemoteValidator>,
    pub(crate) ranges: &'a [(u64, u32)],
    pub(crate) span_concurrency: usize,
    pub(crate) origin: Option<Arc<OriginState>>,
}

pub(crate) struct SpanBatcher<S: SpanState> {
    pub(crate) window: Duration,
    pub(crate) max_window: Duration,
    pub(crate) gap_threshold: u64,
    pub(crate) max_span_bytes: u64,
    pub(crate) adaptive: AdaptiveState,
    pending: DashMap<BatchKey<S>, PendingBatch<S>, ahash::RandomState>,
    pub(crate) objects: DashMap<S::ObjectKey, Weak<ObjectFlights<S>>, ahash::RandomState>,
}

impl<S: SpanState> SpanBatcher<S> {
    pub(crate) fn new(
        window: Duration,
        max_window: Duration,
        gap_threshold: u64,
        max_span_bytes: u64,
        adaptive: bool,
    ) -> Arc<Self> {
        Arc::new(Self {
            window,
            max_window: max_window.max(window),
            gap_threshold,
            max_span_bytes,
            adaptive: AdaptiveState {
                enabled: adaptive,
                epoch: Instant::now(),
                origins: Default::default(),
            },
            pending: Default::default(),
            objects: Default::default(),
        })
    }

    pub(crate) fn pending_len(&self) -> usize {
        self.pending.len()
    }

    pub(crate) fn object_flights(self: &Arc<Self>, key: S::ObjectKey) -> Arc<ObjectFlights<S>> {
        let mut entry = self.objects.entry(key).or_default();
        if let Some(object) = entry.upgrade() {
            return object;
        }
        let object = Arc::new(ObjectFlights {
            batcher: Arc::clone(self),
            key: entry.key().clone(),
            spans: Mutex::new(Vec::new()),
        });
        *entry = Arc::downgrade(&object);
        object
    }

    /// Before an origin's RTT is measured (cold TCP/TLS pool), cap merged spans to avoid
    /// slow-start stragglers on wide multi-block rows. Warm or untracked origins get the full
    /// `max_span_bytes`.
    fn span_limit(&self, origin: Option<&OriginState>) -> u64 {
        if origin.is_some_and(|o| o.ewma_rtt_us.load(Ordering::Relaxed) == 0) {
            self.max_span_bytes.min(COLD_SPAN_CAP_BYTES)
        } else {
            self.max_span_bytes
        }
    }

    /// Whether to flush now, and whether an item from `old_count` on merges with an earlier one.
    /// Uses the wire planner so gaps, overlaps and the span cap match dispatch exactly.
    fn classify_arrival(
        &self,
        items: &[Waiter<S>],
        old_count: usize,
        bytes: u64,
        limit: u64,
    ) -> (bool, bool) {
        if items.len() >= FLUSH_ITEM_THRESHOLD || bytes >= FLUSH_BYTE_THRESHOLD {
            return (true, false);
        }
        if let [item] = items {
            return (u64::from(item.len) >= limit, false);
        }
        let spans = coalesce_ranges(wire_requests(items), self.gap_threshold, limit);
        let saturated = spans.iter().any(|span| span.end - span.start >= limit);
        let merge = spans.iter().any(|span| {
            span.items.iter().any(|r| r.slot < old_count)
                && span.items.iter().any(|r| r.slot >= old_count)
        });
        (saturated, merge)
    }

    /// Attach `request` to active spans, and add what they do not cover to the pending batch for
    /// its object, kind and validator. `join` folds the caller into that batch's target. When
    /// this opens a new batch, the caller must spawn a task that drives the returned owner.
    pub(crate) fn enqueue(
        &self,
        object: Arc<ObjectFlights<S>>,
        request: BatchRequest<'_, S>,
        join: impl FnOnce(&mut S::Target),
    ) -> (Vec<oneshot::Receiver<S::Reply>>, Option<BatchOwner<S>>) {
        let BatchRequest {
            kind,
            mut target,
            validator,
            ranges,
            span_concurrency,
            origin,
        } = request;
        let mut receivers = Vec::with_capacity(ranges.len());
        let mut new_items = Vec::with_capacity(ranges.len());
        let mut added_bytes = 0u64;
        let mut spans = object.spans.lock();
        spans.retain(|weak| weak.strong_count() > 0);
        for &(offset, len) in ranges {
            let (tx, rx) = oneshot::channel();
            receivers.push(rx);
            let item = Waiter {
                offset,
                len,
                kind,
                tx,
            };
            if let Some(item) = attach_to_active(&spans, item, validator.as_ref()) {
                new_items.push(item);
                added_bytes = added_bytes.saturating_add(u64::from(len));
            }
        }
        if new_items.is_empty() {
            return (receivers, None);
        }

        let now_us = self.adaptive.now_us();
        if let Some(ref origin) = origin {
            origin.last_enqueue_us.store(now_us, Ordering::Relaxed);
        }

        let window_us = self.window.as_micros() as u64;
        let burst_idle_us = (window_us / 2).max(MIN_BURST_IDLE_US).min(window_us);
        let adaptive_sliding = self.adaptive.enabled && self.max_window > self.window;

        let now = Instant::now();
        let budget = current_batching_deadline().unwrap_or(now + self.max_window);
        let span_limit = self.span_limit(origin.as_deref());

        let key = (Arc::as_ptr(&object) as usize, kind, validator);
        let (notify, deadline) = match self.pending.entry(key.clone()) {
            Entry::Occupied(mut entry) => {
                let batch = entry.get_mut();
                let pruned = batch.prune_cancelled();
                if pruned > 0 {
                    batch.pruned_at_enqueue += pruned;
                    batch.total_bytes = batch.items.iter().map(|it| u64::from(it.len)).sum();
                    if batch.items.is_empty() {
                        batch.callers = 0;
                    }
                }
                batch.span_concurrency = batch.span_concurrency.min(span_concurrency);
                batch.callers = batch.callers.saturating_add(1);
                batch.enqueue_us = now_us;
                let old_count = batch.items.len();
                batch.items.extend(new_items);
                batch.total_bytes = batch.total_bytes.saturating_add(added_bytes);
                join(&mut batch.target);
                let (flush, merge) =
                    self.classify_arrival(&batch.items, old_count, batch.total_bytes, span_limit);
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
                return (receivers, None);
            }
            Entry::Vacant(entry) => {
                let notify = Arc::new(Notify::new());
                let hard_deadline = budget.min(now + self.max_window);
                let (flush, _) = self.classify_arrival(&new_items, 0, added_bytes, span_limit);
                let until = if flush {
                    now
                } else {
                    (now + self.window).min(hard_deadline)
                };
                let deadline = Arc::new(Mutex::new(until));
                if let Some(ref origin) = origin {
                    origin.pending_batches.fetch_add(1, Ordering::Release);
                }
                join(&mut target);
                entry.insert(PendingBatch {
                    target,
                    items: new_items,
                    total_bytes: added_bytes,
                    span_concurrency,
                    callers: 1,
                    pruned_at_enqueue: 0,
                    enqueue_us: now_us,
                    deadline: deadline.clone(),
                    hard_deadline,
                    origin: origin.clone(),
                    flush_notify: notify.clone(),
                });
                (notify, deadline)
            }
        };
        drop(spans);
        let owner = BatchOwner {
            object,
            key: Some(key),
            deadline,
            notify,
            origin,
        };
        (receivers, Some(owner))
    }
}

fn wire_requests<S: SpanState>(items: &[Waiter<S>]) -> Vec<TileByteReq> {
    items
        .iter()
        .enumerate()
        .map(|(slot, item)| TileByteReq {
            slot,
            offset: item.offset,
            len: item.len,
        })
        .collect()
}

/// Owns a newly installed [`PendingBatch`] from before `tokio::spawn` until `take_batch()`.
/// If the flusher task is dropped before taking its batch (e.g. runtime teardown before first
/// poll or mid-window), `Drop` detaches the batch, closes all oneshot senders so surviving
/// receivers wake immediately, and prunes the idle dataset slot (#1660).
pub(crate) struct BatchOwner<S: SpanState> {
    pub(crate) object: Arc<ObjectFlights<S>>,
    key: Option<BatchKey<S>>,
    deadline: Arc<Mutex<Instant>>,
    notify: Arc<Notify>,
    origin: Option<Arc<OriginState>>,
}

impl<S: SpanState> BatchOwner<S> {
    /// Sleep until the batch's deadline, which later arrivals can move in either direction.
    pub(crate) async fn wait(&self) {
        loop {
            let until = *self.deadline.lock();
            if until <= Instant::now() {
                break;
            }
            tokio::select! {
                _ = self.notify.notified() => {},
                _ = tokio::time::sleep_until(until) => {},
            }
        }
    }

    fn take_batch(&mut self) -> Option<(BatchKey<S>, PendingBatch<S>)> {
        let key = self.key.take()?;
        if let Some(origin) = self.origin.take() {
            origin.pending_batches.fetch_sub(1, Ordering::Release);
        }
        self.object.batcher.pending.remove_if(&key, |_, batch| {
            Arc::ptr_eq(&batch.flush_notify, &self.notify)
        })
    }

    /// Close the batch and promote its live, still uncovered ranges to active spans.
    pub(crate) fn promote(&mut self) -> Option<(S::Target, Wave<S>)> {
        let object = Arc::clone(&self.object);
        // Serialize batch removal and promotion with enqueue, including across batch kinds.
        let mut active = object.spans.lock();
        let ((_, _, validator), mut batch) = self.take_batch()?;
        let pruned_cancelled = batch.pruned_at_enqueue + batch.prune_cancelled();
        let items: Vec<_> = batch
            .items
            .into_iter()
            .filter_map(|item| attach_to_active(&active, item, validator.as_ref()))
            .collect();
        let reqs = wire_requests(&items);
        let mut items: Vec<_> = items.into_iter().map(Some).collect();
        let batcher = &object.batcher;
        let span_limit = batcher.span_limit(batch.origin.as_deref());
        let flights = coalesce_ranges(reqs, batcher.gap_threshold, span_limit)
            .into_iter()
            .map(|span| {
                let waiters = span
                    .items
                    .iter()
                    .filter_map(|req| items[req.slot].take())
                    .collect();
                let flight = Arc::new(Flight::new(
                    span.start,
                    span.end,
                    validator.clone(),
                    waiters,
                ));
                active.push(Arc::downgrade(&flight));
                (span, flight)
            })
            .collect();
        let wave = Wave {
            flights,
            span_concurrency: batch.span_concurrency,
            origin: batch.origin,
            enqueue_us: batch.enqueue_us,
            callers: batch.callers,
            pruned_cancelled,
        };
        Some((batch.target, wave))
    }
}

impl<S: SpanState> Drop for BatchOwner<S> {
    fn drop(&mut self) {
        drop(self.take_batch());
    }
}

/// The active spans promoted from one batch.
pub(crate) struct Wave<S> {
    flights: Vec<(CoalescedSpan, Arc<Flight<S>>)>,
    span_concurrency: usize,
    origin: Option<Arc<OriginState>>,
    enqueue_us: u64,
    callers: usize,
    pruned_cancelled: usize,
}

impl<S> Wave<S> {
    /// Drive `fetch` (which reports success) over every span, then update the origin telemetry.
    pub(crate) async fn run<F: Future<Output = bool>>(
        self,
        mut fetch: impl FnMut(CoalescedSpan, Arc<Flight<S>>) -> F,
    ) {
        let started_at = Instant::now();
        let concurrency = self.span_concurrency.min(self.flights.len()).max(1);
        let mut fetches = stream::iter(self.flights)
            .map(|(span, flight)| fetch(span, flight))
            .buffer_unordered(concurrency);
        let mut any_ok = false;
        while let Some(ok) = fetches.next().await {
            any_ok |= ok;
        }
        if let Some(origin) = self.origin {
            if any_ok {
                origin.record_rtt(started_at.elapsed());
            }
            origin.record_batch(self.enqueue_us, self.callers, self.pruned_cancelled, any_ok);
        }
    }
}
