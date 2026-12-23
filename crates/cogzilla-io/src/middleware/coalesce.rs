use std::future::Future;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use crate::backend::RangeResponse;
use crate::backend::{IoError, RemoteValidator, TileByteReq};
use crate::byte_store::{
    ByteStore, DEFAULT_RANGE_GAP_BYTES, DEFAULT_RANGE_MAX_SPAN_BYTES, MaybeSend,
    fetch_coalesced_ranges, forward_byte_store, index_tile_reqs,
};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use crate::coalescer::batching::SpanBatcher;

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

/// Composable cross-request and multi-range coalescing middleware for any [`ByteStore`].
///
/// - Merges concurrent `get_range` / `get_range_validated` / `get_ranges` / `get_ranges_validated`
///   requests targeting the same `(uri, validator)` into minimal contiguous spans via
///   [`crate::internal::coalesce_ranges`].
/// - Adaptive mode (`max_window > window`) bypasses quiet solo streams (`>= 20 ms` idle) and
///   low-RTT (`< 6 ms`) origins at 0 ms wait, and caps cold origins to 2 MiB spans until warm.
/// - Zero-copy [`Bytes::slice`] fan-out preserving exact EOF clamping and truncation rejection
///   invariants (`total_size` known vs. unknown).
/// - Active-flight attachment: late arrivals covered by an already-dispatched span attach without
///   issuing a duplicate inner request.
/// - [`ByteStore::invalidate_source`] detaches the URI's pending batches and active spans: their
///   callers still get an answer, but later reads never join them.
/// - 100% cancel-safe: prunes cancelled callers before dispatch and aborts the in-flight inner
///   fetch if and only if every waiter on that span cancels.
/// - Cooperates with `BatchingBudget` and charges coalesced receiver waits to
///   `UpstreamWaitTracker`.
///
/// On `wasm32` / `--no-default-features` there is no cross-request batching: only the ranges of
/// one [`ByteStore::get_ranges`] / [`ByteStore::get_ranges_validated`] call are coalesced.
#[derive(Clone)]
pub struct CoalescedStore<S> {
    inner: S,
    config: CoalesceConfig,
    store_id: u64,
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    batcher: Arc<SpanBatcher<native::FlightState>>,
}

impl<S: std::fmt::Debug> std::fmt::Debug for CoalescedStore<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("CoalescedStore");
        s.field("inner", &self.inner).field("config", &self.config);
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        s.field("adaptive", &self.batcher.adaptive.enabled)
            .field("pending_batches", &self.batcher.pending_len())
            .field("active_objects", &self.batcher.objects.len());
        s.finish_non_exhaustive()
    }
}

impl<S> CoalescedStore<S> {
    /// Wrap `inner` with the given [`CoalesceConfig`].
    pub fn new(inner: S, config: CoalesceConfig) -> Self {
        Self {
            inner,
            config,
            store_id: super::next_middleware_store_id(),
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            batcher: SpanBatcher::new(
                config.window,
                config.max_window,
                config.gap_threshold,
                config.max_span_bytes,
                !config.window.is_zero() && config.max_window > config.window,
            ),
        }
    }

    /// Access the active [`CoalesceConfig`].
    #[inline]
    pub fn config(&self) -> CoalesceConfig {
        self.config
    }

    /// Number of currently queued pending batches (useful for diagnostics and tests).
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[inline]
    pub fn pending_batches(&self) -> usize {
        self.batcher.pending_len()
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
    #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
    forward_byte_store!(inner; get_range, get_range_validated);

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    fn get_range(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
    ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
        self.get_range_validated(uri, offset, len, None)
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    fn get_range_validated(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
        validator: Option<&RemoteValidator>,
    ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
        use crate::byte_store::{checked_range_end, get_range_pinned};
        let store = self.clone();
        let uri_owned = uri.to_string();
        let val_owned = validator.filter(|v| v.is_present()).cloned();
        async move {
            checked_range_end(offset, len)?;
            let val = val_owned.as_ref();
            let len_u32 = match u32::try_from(len) {
                Ok(n) if n > 0 && !store.config.window.is_zero() => n,
                _ => return get_range_pinned(&store.inner, &uri_owned, offset, len, val).await,
            };

            let range = (offset, len_u32);
            let origin_hint = match store.try_bypass_sparse(&uri_owned, val, std::iter::once(range))
            {
                Ok(bypass) => {
                    let _upstream_wait = crate::upstream_wait::track_upstream_wait();
                    let res = get_range_pinned(&store.inner, &uri_owned, offset, len, val).await;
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
                &[range],
                store.config.max_span_concurrency,
                origin_hint,
            );
            let Some(rx) = receivers.pop() else {
                return Err(IoError::Transport(
                    "coalescer returned empty receiver list".into(),
                ));
            };
            let _upstream_wait = crate::upstream_wait::track_upstream_wait();
            native::recv_coalesced(rx.await)
        }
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
        let reqs_owned = index_tile_reqs(reqs);
        let val_owned = validator.filter(|v| v.is_present()).cloned();
        async move {
            if reqs_owned.is_empty() {
                return Ok(Vec::new());
            }
            let config = store.config;
            let concurrency = max_concurrency.min(config.max_span_concurrency).max(1);
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            let bypass = if config.window.is_zero() {
                None
            } else {
                crate::byte_store::validate_ranges(&reqs_owned)?;
                let ranges = reqs_owned.iter().map(|r| (r.offset, r.len));
                match store.try_bypass_sparse(&uri_owned, val_owned.as_ref(), ranges.clone()) {
                    Ok(bypass) => Some(bypass),
                    Err(origin) => {
                        use futures_util::stream::{FuturesUnordered, StreamExt};
                        let ranges: Vec<(u64, u32)> = ranges.collect();
                        let receivers = store.enqueue_ranges(
                            &uri_owned,
                            val_owned,
                            &ranges,
                            concurrency,
                            origin,
                        );
                        let mut out = vec![Bytes::new(); receivers.len()];
                        let mut pending: FuturesUnordered<_> =
                            receivers
                                .into_iter()
                                .enumerate()
                                .map(|(slot, rx)| async move {
                                    (slot, native::recv_coalesced(rx.await))
                                })
                                .collect();
                        let _upstream_wait = crate::upstream_wait::track_upstream_wait();
                        while let Some((slot, res)) = pending.next().await {
                            out[slot] = res?.bytes;
                        }
                        return Ok(out);
                    }
                }
            };
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            let _upstream_wait = crate::upstream_wait::track_upstream_wait();
            let limits = (config.gap_threshold, config.max_span_bytes);
            let inner = store.inner.clone();
            let res = fetch_coalesced_ranges(
                inner,
                uri_owned,
                reqs_owned,
                limits,
                concurrency,
                val_owned,
            )
            .await;
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            if res.is_ok()
                && let Some(bypass) = bypass
            {
                bypass.finish_ok();
            }
            res
        }
    }

    forward_byte_store!(
        inner;
        get_suffix, get_size, get_bytes_capped, list_prefix, head_validator, head_validator_probe,
        get_object_conditional, is_unchanged, properties,
    );

    fn invalidate_source(&self, uri: &str) {
        self.inner.invalidate_source(uri);
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        self.batcher.objects.remove(uri);
    }

    fn invalidate_all_sources(&self) {
        self.inner.invalidate_all_sources();
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        self.batcher.objects.clear();
    }

    fn store_id(&self) -> u64 {
        self.store_id
    }
}

/// Cross-request batching over the policy in [`crate::coalescer::batching`].
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
mod native {
    use std::hash::{Hash, Hasher};

    use tokio::sync::oneshot;

    use super::*;
    use crate::byte_store::{get_range_pinned, slice_coalesced_span_item};
    use crate::coalescer::batching::{
        BatchOwner, BatchRequest, Flight, OriginState, SpanState, SparseBypassGuard, Waiter,
    };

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

    pub(super) struct FlightState {
        waiters: Vec<Waiter<Self>>,
        closed: bool,
    }

    impl SpanState for FlightState {
        type ObjectKey = String;
        type Kind = ();
        type Target = ();
        type Reply = Result<RangeResponse, IoError>;

        fn new(_: u64, _: Option<&RemoteValidator>, waiters: Vec<Waiter<Self>>) -> Self {
            Self {
                waiters,
                closed: false,
            }
        }

        fn waiters(&mut self) -> &mut Vec<Waiter<Self>> {
            &mut self.waiters
        }

        fn is_closed(&self) -> bool {
            self.closed
        }

        fn close(&mut self) {
            self.closed = true;
        }
    }

    impl Flight<FlightState> {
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
                    let mut live: Vec<_> =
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

    #[inline]
    pub(super) fn recv_coalesced(
        res: Result<Result<RangeResponse, IoError>, oneshot::error::RecvError>,
    ) -> Result<RangeResponse, IoError> {
        res.unwrap_or_else(|_| {
            Err(IoError::Fs(std::io::Error::other(
                "byte-store range coalescer batch task dropped",
            )))
        })
    }

    impl<S: ByteStore> CoalescedStore<S> {
        pub(super) fn try_bypass_sparse(
            &self,
            uri: &str,
            validator: Option<&RemoteValidator>,
            ranges: impl Iterator<Item = (u64, u32)>,
        ) -> Result<SparseBypassGuard, Option<Arc<OriginState>>> {
            let objects = &self.batcher.objects;
            self.batcher.adaptive.try_bypass_sparse(
                || uri_origin_fingerprint(uri),
                || {
                    !objects.is_empty()
                        && objects
                            .get(uri)
                            .and_then(|v| v.upgrade())
                            .is_some_and(|object| object.covers_any(validator, ranges))
                },
            )
        }

        pub(super) fn enqueue_ranges(
            &self,
            uri: &str,
            validator: Option<RemoteValidator>,
            ranges: &[(u64, u32)],
            span_concurrency: usize,
            origin_hint: Option<Arc<OriginState>>,
        ) -> Vec<oneshot::Receiver<Result<RangeResponse, IoError>>> {
            let adaptive = &self.batcher.adaptive;
            let origin =
                origin_hint.or_else(|| adaptive.origin_state(|| uri_origin_fingerprint(uri)));
            let object = self.batcher.object_flights(uri.to_string());
            let request = BatchRequest {
                kind: (),
                target: (),
                validator,
                ranges,
                span_concurrency,
                origin,
            };
            let (receivers, owner) = self.batcher.enqueue(object, request, |()| {});
            if let Some(owner) = owner {
                tokio::spawn(execute_batch(self.inner.clone(), owner));
            }
            receivers
        }
    }

    async fn execute_batch<S: ByteStore>(inner: S, mut owner: BatchOwner<FlightState>) {
        owner.wait().await;
        let Some(((), wave)) = owner.promote() else {
            return;
        };
        let (inner, uri) = (&inner, &owner.object.key);
        wave.run(|_, flight| async move {
            let len = flight.end.saturating_sub(flight.start);
            let fetch = get_range_pinned(inner, uri, flight.start, len, flight.validator.as_ref());
            let res = tokio::select! {
                biased;
                () = std::future::poll_fn(|cx| flight.poll_cancelled(cx)) => return false,
                res = fetch => res,
            };
            let ok = res.is_ok();
            flight.finish(uri, res);
            ok
        })
        .await;
    }
}
