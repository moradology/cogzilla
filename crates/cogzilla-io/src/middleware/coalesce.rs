use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use futures_util::stream::{self, StreamExt};

use crate::backend::{IoError, RangeResponse, RemoteValidator, TileByteReq, coalesce_ranges};
use crate::byte_store::{
    ByteStore, DEFAULT_RANGE_GAP_BYTES, DEFAULT_RANGE_MAX_SPAN_BYTES, MaybeSend,
    slice_coalesced_span_items,
};

const DEFAULT_COALESCE_WINDOW_MS: u64 = 3;
const DEFAULT_COALESCE_MAX_WINDOW_MS: u64 = 10;
const MAX_BUILDER_WINDOW: Duration = Duration::from_secs(60);

/// Configuration for [`CoalescedStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoalesceConfig {
    /// Micro-batching collection window for cross-request coalescing (native targets).
    ///
    /// Set to `Duration::ZERO` (or use [`CoalesceConfig::immediate`]) to skip cross-request
    /// waiting while still coalescing multi-range [`ByteStore::get_ranges`] calls with
    /// `gap_threshold` and `max_span_bytes`.
    pub window: Duration,
    /// Upper bound for adaptive sliding-window extension when mergeable arrivals extend a burst.
    /// When `max_window > window`, adaptive mode also enables per-origin sparse-solo and low-RTT
    /// (`< 6 ms`) zero-wait bypass. Equal to `window` for a fixed (non-adaptive) window.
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
            Duration::from_millis(DEFAULT_COALESCE_WINDOW_MS),
            Duration::from_millis(DEFAULT_COALESCE_MAX_WINDOW_MS),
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
    /// mergeable arrivals, with per-origin sparse-solo and `< 6 ms` low-RTT 0 ms bypass).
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

async fn fetch_immediate_ranges<S: ByteStore>(
    inner: S,
    config: CoalesceConfig,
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
    let spans = coalesce_ranges(indexed, config.gap_threshold, config.max_span_bytes);
    let mut results = vec![Bytes::new(); count];
    let concurrency = max_concurrency.min(config.max_span_concurrency).max(1);
    let uri_owned = uri.to_string();
    let val_owned = validator.cloned();

    let mut fetches = stream::iter(spans.into_iter().map(|span| {
        let s = inner.clone();
        let u = uri_owned.clone();
        let v = val_owned.clone();
        async move {
            let len = span.end.saturating_sub(span.start);
            let resp = match v.as_ref() {
                Some(val) => {
                    s.get_range_validated(&u, span.start, len, Some(val))
                        .await?
                }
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

// ============================================================================
// Portable (`wasm32` / `--no-default-features`) implementation
// ============================================================================

#[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
mod portable {
    use super::*;

    /// Composable range-coalescing middleware for any [`ByteStore`].
    ///
    /// On `wasm32` / `--no-default-features`, coalesces intra-request multi-range
    /// [`ByteStore::get_ranges`] / [`ByteStore::get_ranges_validated`] batches using
    /// `config.gap_threshold` and `config.max_span_bytes` with zero-copy [`Bytes::slice`] and
    /// exact EOF/truncation checks.
    #[derive(Debug, Clone)]
    pub struct CoalescedStore<S> {
        inner: S,
        config: CoalesceConfig,
        store_id: u64,
    }

    impl<S> CoalescedStore<S> {
        /// Wrap `inner` with the given [`CoalesceConfig`].
        pub fn new(inner: S, config: CoalesceConfig) -> Self {
            Self {
                inner,
                config,
                store_id: crate::middleware::next_middleware_store_id(),
            }
        }

        /// Access the active [`CoalesceConfig`].
        #[inline]
        pub fn config(&self) -> CoalesceConfig {
            self.config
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
            self.inner.get_range(uri, offset, len)
        }

        fn get_range_validated(
            &self,
            uri: &str,
            offset: u64,
            len: u64,
            validator: Option<&RemoteValidator>,
        ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
            self.inner.get_range_validated(uri, offset, len, validator)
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
            let inner = self.inner.clone();
            let config = self.config;
            let uri_owned = uri.to_string();
            let reqs_owned = reqs.to_vec();
            let val_owned = validator.filter(|v| v.is_present()).cloned();
            async move {
                crate::byte_store::validate_ranges(&reqs_owned)?;
                fetch_immediate_ranges(
                    inner,
                    config,
                    &uri_owned,
                    &reqs_owned,
                    max_concurrency,
                    val_owned.as_ref(),
                )
                .await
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

        fn head_validator_probe(
            &self,
            uri: &str,
        ) -> impl Future<Output = Result<crate::HeadProbe, IoError>> + MaybeSend {
            self.inner.head_validator_probe(uri)
        }

        fn provider_mount_id(&self, uri: &str) -> Option<u64> {
            self.inner.provider_mount_id(uri)
        }

        fn get_object_conditional(
            &self,
            uri: &str,
            max_bytes: usize,
            validator: Option<&RemoteValidator>,
        ) -> impl Future<Output = Result<crate::ConditionalBytes, IoError>> + MaybeSend {
            self.inner.get_object_conditional(uri, max_bytes, validator)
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

        fn handles_custom_uri(&self, uri: &str) -> bool {
            self.inner.handles_custom_uri(uri)
        }

        fn store_id(&self) -> u64 {
            self.store_id
        }
    }
}

#[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
pub use portable::CoalescedStore;

// ============================================================================
// Native (`native-io`) cross-request coalescer implementation
// ============================================================================

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
mod native {
    use std::hash::{Hash, Hasher};
    use std::sync::Weak;
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
    use std::task::{Context, Poll};

    use dashmap::DashMap;
    use dashmap::mapref::entry::Entry;
    use futures_util::stream::FuturesUnordered;
    use futures_util::task::AtomicWaker;
    use parking_lot::Mutex;
    use tokio::sync::{Notify, oneshot};
    use tokio::time::Instant;

    use super::*;
    use crate::byte_store::slice_coalesced_span_item;
    use crate::coalescer::current_batching_deadline;

    const FLUSH_ITEM_THRESHOLD: usize = 64;
    const FLUSH_BYTE_THRESHOLD: u64 = 16 * 1024 * 1024;
    const SPARSE_IDLE_US: u64 = 20_000;
    const LOW_RTT_US: u64 = 6_000;
    const MIN_BURST_IDLE_US: u64 = 1_500;
    const COLD_SPAN_CAP_BYTES: u64 = 2 * 1024 * 1024;
    const MAX_TRACKED_ORIGINS: usize = 256;

    /// Zero-allocation origin fingerprint derived from `uri`.
    fn uri_origin_fingerprint(uri: &str) -> u64 {
        let mut h = ahash::AHasher::default();
        if let Some((scheme, rest)) = uri.split_once("://") {
            let authority = rest.split('/').next().unwrap_or(rest);
            scheme.hash(&mut h);
            authority.hash(&mut h);
        } else {
            0u8.hash(&mut h);
        }
        h.finish()
    }

    /// Lock-free per-origin adaptive telemetry (4 atomics, zero mutexes on hot path).
    #[derive(Default)]
    struct OriginState {
        last_enqueue_us: AtomicU64,
        ewma_rtt_us: AtomicU64,
        solo_streak: AtomicU32,
        pending_batches: AtomicU32,
    }

    impl OriginState {
        #[inline]
        fn record_rtt(&self, elapsed: Duration) {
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
        fn record_batch(
            &self,
            enqueue_us: u64,
            callers: usize,
            pruned_cancelled: usize,
            any_ok: bool,
        ) {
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

    struct AdaptiveState {
        enabled: bool,
        epoch: Instant,
        origins: parking_lot::RwLock<ahash::AHashMap<u64, Arc<OriginState>>>,
    }

    impl AdaptiveState {
        fn new(enabled: bool) -> Self {
            Self {
                enabled,
                epoch: Instant::now(),
                origins: Default::default(),
            }
        }

        #[inline]
        fn now_us(&self) -> u64 {
            (Instant::now()
                .saturating_duration_since(self.epoch)
                .as_micros() as u64)
                .max(1)
        }

        fn origin_state(&self, uri: &str) -> Option<Arc<OriginState>> {
            let fp = uri_origin_fingerprint(uri);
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
    }

    struct SparseBypassGuard {
        origin: Arc<OriginState>,
        enqueue_us: u64,
        started_at: Instant,
    }

    impl SparseBypassGuard {
        #[inline]
        fn finish_ok(self) {
            self.origin.record_rtt(self.started_at.elapsed());
            self.origin.record_batch(self.enqueue_us, 1, 0, true);
        }
    }

    fn effective_span_limit(max_span: u64, adaptive: bool, origin: Option<&OriginState>) -> u64 {
        if adaptive && origin.is_some_and(|o| o.ewma_rtt_us.load(Ordering::Relaxed) == 0) {
            max_span.min(COLD_SPAN_CAP_BYTES)
        } else {
            max_span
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
                        let outcome = slice_coalesced_span_item(
                            uri, self.start, self.end, req, &resp,
                        )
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
        callers: usize,
        pruned_at_enqueue: usize,
        enqueue_us: u64,
        deadline: Arc<Mutex<Instant>>,
        hard_deadline: Instant,
        origin: Option<Arc<OriginState>>,
        flush_notify: Arc<Notify>,
    }

    struct BatchOwnerGuard {
        pending: Arc<PendingBatchMap>,
        key: Option<BatchKey>,
        notify: Arc<Notify>,
        origin: Option<Arc<OriginState>>,
    }

    impl BatchOwnerGuard {
        fn take_batch(&mut self) -> Option<PendingBatch> {
            let key = self.key.take()?;
            if let Some(origin) = self.origin.take() {
                origin.pending_batches.fetch_sub(1, Ordering::Release);
            }
            self.pending
                .remove_if(&key, |_, batch| {
                    Arc::ptr_eq(&batch.flush_notify, &self.notify)
                })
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
    /// - Adaptive mode (`max_window > window`) bypasses quiet solo streams (`>= 20 ms` idle) and
    ///   low-RTT (`< 6 ms`) origins at 0 ms wait, and caps cold origins to 2 MiB spans until warm.
    /// - Zero-copy [`Bytes::slice`] fan-out preserving exact EOF clamping and truncation rejection
    ///   invariants (`total_size` known vs. unknown).
    /// - Active-flight attachment: late arrivals covered by an already-dispatched span attach without
    ///   issuing a duplicate inner request.
    /// - 100% cancel-safe: prunes cancelled callers before dispatch and aborts the in-flight inner
    ///   fetch if and only if every waiter on that span cancels.
    /// - Cooperates with [`crate::BatchingBudget`] and charges coalesced receiver waits to
    ///   [`crate::UpstreamWaitTracker`].
    #[derive(Clone)]
    pub struct CoalescedStore<S> {
        inner: S,
        config: CoalesceConfig,
        pending: Arc<PendingBatchMap>,
        active: Arc<ActiveRegistry>,
        adaptive: Arc<AdaptiveState>,
        store_id: u64,
    }

    impl<S: std::fmt::Debug> std::fmt::Debug for CoalescedStore<S> {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("CoalescedStore")
                .field("inner", &self.inner)
                .field("config", &self.config)
                .field("adaptive", &self.adaptive.enabled)
                .field("pending_batches", &self.pending.len())
                .field("active_objects", &self.active.len())
                .finish_non_exhaustive()
        }
    }

    impl<S> CoalescedStore<S> {
        /// Wrap `inner` with the given [`CoalesceConfig`].
        pub fn new(inner: S, config: CoalesceConfig) -> Self {
            let adaptive_enabled = !config.window.is_zero() && config.max_window > config.window;
            Self {
                inner,
                config,
                pending: Arc::new(DashMap::with_hasher(ahash::RandomState::new())),
                active: Arc::new(DashMap::with_hasher(ahash::RandomState::new())),
                adaptive: Arc::new(AdaptiveState::new(adaptive_enabled)),
                store_id: crate::middleware::next_middleware_store_id(),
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

        fn try_bypass_sparse(
            &self,
            uri: &str,
            validator: Option<&RemoteValidator>,
            mut ranges: impl Iterator<Item = (u64, u32)>,
        ) -> Result<SparseBypassGuard, Option<Arc<OriginState>>> {
            if !self.adaptive.enabled {
                return Err(None);
            }
            let origin = self.adaptive.origin_state(uri).ok_or(None)?;
            let now_us = self.adaptive.now_us();
            let prev_us = origin.last_enqueue_us.swap(now_us, Ordering::Relaxed);
            let gap_us = if prev_us == 0 {
                u64::MAX
            } else {
                now_us.saturating_sub(prev_us)
            };
            let pending = origin.pending_batches.load(Ordering::Acquire);
            let solo = origin.solo_streak.load(Ordering::Relaxed);
            let rtt_us = origin.ewma_rtt_us.load(Ordering::Relaxed);
            if pending == 0
                && gap_us >= SPARSE_IDLE_US
                && (solo >= 1 || (rtt_us > 0 && rtt_us < LOW_RTT_US))
            {
                if !self.active.is_empty()
                    && let Some(object) = self.active.get(uri).and_then(|v| v.upgrade())
                    && {
                        let spans = object.spans.lock();
                        ranges.any(|(offset, len)| {
                            spans
                                .iter()
                                .filter_map(Weak::upgrade)
                                .any(|flight| flight.covers(offset, len, validator))
                        })
                    }
                {
                    return Err(Some(origin));
                }
                Ok(SparseBypassGuard {
                    origin,
                    enqueue_us: now_us,
                    started_at: Instant::now(),
                })
            } else {
                Err(Some(origin))
            }
        }
    }

    impl<S: ByteStore> CoalescedStore<S> {
        fn enqueue_ranges(
            &self,
            uri: &str,
            validator: Option<RemoteValidator>,
            ranges: &[(u64, u32)],
            span_concurrency: usize,
            origin_hint: Option<Arc<OriginState>>,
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

            let origin = origin_hint.or_else(|| {
                if self.adaptive.enabled {
                    self.adaptive.origin_state(uri)
                } else {
                    None
                }
            });
            let now_us = self.adaptive.now_us();
            if let Some(ref origin) = origin {
                origin.last_enqueue_us.store(now_us, Ordering::Relaxed);
            }

            let window = self.config.window;
            let max_window = self.config.max_window.max(window);
            let window_us = window.as_micros() as u64;
            let burst_idle_us = (window_us / 2).max(MIN_BURST_IDLE_US).min(window_us);
            let adaptive_sliding = self.adaptive.enabled && max_window > window;

            let now = Instant::now();
            let budget = current_batching_deadline().unwrap_or(now + max_window);
            let gap = self.config.gap_threshold;
            let span_limit = effective_span_limit(
                self.config.max_span_bytes,
                self.adaptive.enabled,
                origin.as_deref(),
            );

            let key = (uri.to_string(), validator.clone());
            let spawn_flusher = match self.pending.entry(key.clone()) {
                Entry::Occupied(mut entry) => {
                    let batch = entry.get_mut();
                    let before = batch.items.len();
                    batch.items.retain(|it| !it.tx.is_closed());
                    if batch.items.len() != before {
                        batch.pruned_at_enqueue += before - batch.items.len();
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
                    let (flush, merge) = classify_arrival(
                        &batch.items,
                        old_count,
                        batch.total_bytes,
                        gap,
                        span_limit,
                    );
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
                    let (flush, _) = classify_arrival(&new_items, 0, added_bytes, gap, span_limit);
                    let until = if flush {
                        now
                    } else {
                        (now + window).min(hard_deadline)
                    };
                    let deadline = Arc::new(Mutex::new(until));
                    if let Some(ref origin) = origin {
                        origin.pending_batches.fetch_add(1, Ordering::Release);
                    }
                    entry.insert(PendingBatch {
                        uri: uri.to_string(),
                        validator,
                        items: new_items,
                        total_bytes: added_bytes,
                        span_concurrency,
                        callers: 1,
                        pruned_at_enqueue: 0,
                        enqueue_us: now_us,
                        deadline: Arc::clone(&deadline),
                        hard_deadline,
                        origin: origin.clone(),
                        flush_notify: Arc::clone(&notify),
                    });
                    Some((notify, deadline))
                }
            };

            drop(spans);

            if let Some((notify, deadline)) = spawn_flusher {
                let inner = self.inner.clone();
                let adaptive_enabled = self.adaptive.enabled;
                let max_span = self.config.max_span_bytes;
                let owner_guard = BatchOwnerGuard {
                    pending: Arc::clone(&self.pending),
                    key: Some(key),
                    notify,
                    origin,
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
                    execute_batch(inner, owner_guard, object, gap, max_span, adaptive_enabled)
                        .await;
                });
            }

            receivers
        }
    }

    async fn execute_batch<S: ByteStore>(
        inner: S,
        mut owner: BatchOwnerGuard,
        object: Arc<ObjectFlights>,
        gap_threshold: u64,
        max_span_bytes: u64,
        adaptive_enabled: bool,
    ) {
        let (uri, span_concurrency, flights, origin, enqueue_us, callers, pruned_cancelled) = {
            let mut active = object.spans.lock();
            let Some(mut batch) = owner.take_batch() else {
                return;
            };
            let submitted = batch.items.len();
            batch.items.retain(|it| !it.tx.is_closed());
            let pruned_cancelled = batch.pruned_at_enqueue + (submitted - batch.items.len());
            let items: Vec<PendingWaiter> = batch
                .items
                .drain(..)
                .filter_map(|w| attach_to_active(&active, w, batch.validator.as_ref()))
                .collect();
            if items.is_empty() {
                if adaptive_enabled && let Some(origin) = batch.origin {
                    origin.record_batch(batch.enqueue_us, batch.callers, pruned_cancelled, false);
                }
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
            let eff_max_span =
                effective_span_limit(max_span_bytes, adaptive_enabled, batch.origin.as_deref());
            let spans = coalesce_ranges(reqs, gap_threshold, eff_max_span);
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
            (
                batch.uri,
                batch.span_concurrency,
                flights,
                batch.origin,
                batch.enqueue_us,
                batch.callers,
                pruned_cancelled,
            )
        };

        let t0 = Instant::now();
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
                    () = std::future::poll_fn(|cx| flight.poll_cancelled(cx)) => return false,
                    res = fetch => res,
                };
                let ok = res.is_ok();
                flight.finish(uri_ref, res);
                ok
            })
            .buffer_unordered(concurrency);

        let mut any_ok = false;
        while let Some(ok) = fetches.next().await {
            any_ok |= ok;
        }

        if adaptive_enabled && let Some(origin) = origin {
            if any_ok {
                origin.record_rtt(t0.elapsed());
            }
            origin.record_batch(enqueue_us, callers, pruned_cancelled, any_ok);
        }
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
                crate::byte_store::checked_range_end(offset, len)?;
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

                let origin_hint = match store.try_bypass_sparse(
                    &uri_owned,
                    val_owned.as_ref(),
                    std::iter::once((offset, len_u32)),
                ) {
                    Ok(bypass) => {
                        let _upstream_wait = crate::upstream_wait::track_upstream_wait();
                        let res = match val_owned.as_ref() {
                            Some(v) => {
                                store
                                    .inner
                                    .get_range_validated(&uri_owned, offset, len, Some(v))
                                    .await
                            }
                            None => store.inner.get_range(&uri_owned, offset, len).await,
                        };
                        if res.is_ok() {
                            bypass.finish_ok();
                        }
                        return res;
                    }
                    Err(origin) => origin,
                };

                let mut receivers = store.enqueue_ranges(
                    &uri_owned,
                    val_owned,
                    &[(offset, len_u32)],
                    store.config.max_span_concurrency,
                    origin_hint,
                );
                let Some(rx) = receivers.pop() else {
                    return Err(IoError::Transport(
                        "coalescer returned empty receiver list".into(),
                    ));
                };
                let _upstream_wait = crate::upstream_wait::track_upstream_wait();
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
                crate::byte_store::validate_ranges(&reqs_owned)?;
                if reqs_owned.is_empty() {
                    return Ok(Vec::new());
                }
                if store.config.window.is_zero() {
                    let _upstream_wait = crate::upstream_wait::track_upstream_wait();
                    return fetch_immediate_ranges(
                        store.inner.clone(),
                        store.config,
                        &uri_owned,
                        &reqs_owned,
                        max_concurrency,
                        val_owned.as_ref(),
                    )
                    .await;
                }

                let origin_hint = match store.try_bypass_sparse(
                    &uri_owned,
                    val_owned.as_ref(),
                    reqs_owned.iter().map(|r| (r.offset, r.len)),
                ) {
                    Ok(bypass) => {
                        let _upstream_wait = crate::upstream_wait::track_upstream_wait();
                        let res = fetch_immediate_ranges(
                            store.inner.clone(),
                            store.config,
                            &uri_owned,
                            &reqs_owned,
                            max_concurrency,
                            val_owned.as_ref(),
                        )
                        .await;
                        if res.is_ok() {
                            bypass.finish_ok();
                        }
                        return res;
                    }
                    Err(origin) => origin,
                };

                let ranges: Vec<(u64, u32)> =
                    reqs_owned.iter().map(|r| (r.offset, r.len)).collect();
                let concurrency = max_concurrency
                    .min(store.config.max_span_concurrency)
                    .max(1);
                let receivers =
                    store.enqueue_ranges(&uri_owned, val_owned, &ranges, concurrency, origin_hint);
                let mut out = vec![Bytes::new(); receivers.len()];
                let mut pending: FuturesUnordered<_> = receivers
                    .into_iter()
                    .enumerate()
                    .map(|(slot, rx)| async move { (slot, recv_coalesced(rx.await)) })
                    .collect();
                let _upstream_wait = crate::upstream_wait::track_upstream_wait();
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

        fn head_validator_probe(
            &self,
            uri: &str,
        ) -> impl Future<Output = Result<crate::HeadProbe, IoError>> + MaybeSend {
            self.inner.head_validator_probe(uri)
        }

        fn provider_mount_id(&self, uri: &str) -> Option<u64> {
            self.inner.provider_mount_id(uri)
        }

        fn get_object_conditional(
            &self,
            uri: &str,
            max_bytes: usize,
            validator: Option<&RemoteValidator>,
        ) -> impl Future<Output = Result<crate::ConditionalBytes, IoError>> + MaybeSend {
            self.inner.get_object_conditional(uri, max_bytes, validator)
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

        fn handles_custom_uri(&self, uri: &str) -> bool {
            self.inner.handles_custom_uri(uri)
        }

        fn store_id(&self) -> u64 {
            self.store_id
        }
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use native::CoalescedStore;
