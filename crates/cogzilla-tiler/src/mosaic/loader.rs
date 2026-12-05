//! Bounded, ordered, pull-driven read-ahead loader shared across mosaic frontends.

use std::future::Future;

use futures_util::stream::{FuturesOrdered, StreamExt};

/// Pull-driven, bounded, strictly ordered future loader for front-to-back mosaic scene reads.
///
/// Construction admits nothing. Each [`Self::next`] pull admits only as many new futures from
/// `source` as needed to bring the in-flight queue up to `ahead.max(1)`, awaits the head future
/// in insertion order, and returns without refilling. Dropping `OrderedLoads` (or cancelling the
/// enclosing request future that owns it) synchronously drops [`FuturesOrdered`], all queued
/// futures, and any leases they hold without starting additional reads.
pub(crate) struct OrderedLoads<I: Iterator>
where
    I::Item: Future,
{
    source: I,
    pending: FuturesOrdered<I::Item>,
}

impl<I: Iterator> OrderedLoads<I>
where
    I::Item: Future,
{
    /// Wrap a lazy iterator of scene-read futures without admitting any work yet.
    #[inline]
    pub(crate) fn new(source: I) -> Self {
        Self {
            source,
            pending: FuturesOrdered::new(),
        }
    }

    /// Admit up to `ahead.max(1)` total in-flight reads and await the next result in order.
    ///
    /// If the caller lowers `ahead` below the current number of pending reads, no new reads are
    /// admitted and existing in-flight reads drain in order without discarding completed results.
    pub(crate) async fn next(&mut self, ahead: usize) -> Option<<I::Item as Future>::Output> {
        let vacancies = ahead.max(1).saturating_sub(self.pending.len());
        for read in self.source.by_ref().take(vacancies) {
            self.pending.push_back(read);
        }
        self.pending.next().await
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[cfg_attr(not(feature = "server-compat"), allow(unreachable_pub))]
pub(crate) mod headers {
    use std::collections::{HashMap, HashSet};
    use std::future::Future;
    use std::sync::Arc;

    use cogzilla_io::{IoError, OpenedCog};
    use futures_util::{StreamExt, stream};

    use crate::array_type::DtypeRule;
    use crate::block_store::CogBlockStore;
    use crate::{TilerContext, TilerError};

    const HEADER_OPENS_AHEAD: usize = 8;

    /// The header results observed by one mosaic request. The renderer consumes
    /// failures in scene order and applies its own scene-error policy.
    #[derive(Debug, Default)]
    pub struct MosaicHeaders {
        by_href: HashMap<String, Result<Arc<OpenedCog>, Arc<IoError>>>,
        sample_types: DtypeRule,
    }

    impl MosaicHeaders {
        /// Probe the caller's admitted assets, with bounded in-flight opens.
        /// Precision-only callers can stop at the first wide type. A complete
        /// scan is required when using the combined rule to choose an output dtype.
        pub fn scan<S: CogBlockStore>(
            tiler: &TilerContext<S>,
            mut hrefs: Vec<String>,
            first: &[Arc<OpenedCog>],
            stop_at_wide: bool,
        ) -> impl Future<Output = Self> + Send {
            async move {
                let mut headers = Self::default();
                for cog in first {
                    headers.record(cog.uri.clone(), Ok(Arc::clone(cog)));
                }
                if stop_at_wide && headers.needs_f64() {
                    return headers;
                }
                let mut seen: HashSet<_> = first.iter().map(|cog| cog.uri.clone()).collect();
                hrefs.retain(|href| seen.insert(href.clone()));
                let mut opens = stream::iter(hrefs)
                    .map(|href| async move {
                        let result = tiler.open_cog_io(&href).await;
                        (href, result)
                    })
                    .buffer_unordered(HEADER_OPENS_AHEAD);
                while let Some((href, result)) = opens.next().await {
                    headers.record(href, result);
                    if stop_at_wide && headers.needs_f64() {
                        break;
                    }
                }
                headers
            }
        }

        fn record(&mut self, href: String, result: Result<Arc<OpenedCog>, IoError>) {
            if let Ok(cog) = &result {
                self.sample_types.insert(cog.index.full_res().sample_type);
            }
            self.by_href.insert(href, result.map_err(Arc::new));
        }

        pub const fn sample_types(&self) -> DtypeRule {
            self.sample_types
        }

        pub(crate) fn needs_f64(&self) -> bool {
            self.sample_types.has_wide_input()
        }

        /// Return the recorded open result, if this asset was probed.
        pub fn get(&self, href: &str) -> Option<Result<Arc<OpenedCog>, IoError>> {
            self.by_href
                .get(href)
                .map(|result| result.clone().map_err(IoError::Shared))
        }

        pub(crate) async fn open<S: CogBlockStore>(
            &self,
            tiler: &TilerContext<S>,
            href: &str,
            nodata: Option<f64>,
        ) -> Result<Arc<OpenedCog>, TilerError> {
            let cog = match self.get(href) {
                Some(result) => result?,
                None => tiler.open_cog(href).await?,
            };
            Ok(tiler.store.with_nodata(&cog, nodata))
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::future::Future;
    use std::pin::Pin;
    use std::rc::Rc;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::{Context, Poll, Waker};

    use super::OrderedLoads;

    struct GateState {
        ready: bool,
        waker: Option<Waker>,
    }

    #[derive(Clone)]
    struct GateHandle(Rc<RefCell<GateState>>);

    impl GateHandle {
        fn new() -> Self {
            Self(Rc::new(RefCell::new(GateState {
                ready: false,
                waker: None,
            })))
        }

        fn release(&self) {
            let mut st = self.0.borrow_mut();
            st.ready = true;
            if let Some(w) = st.waker.take() {
                w.wake();
            }
        }
    }

    struct TrackedRead {
        id: usize,
        gate: GateHandle,
        polled: bool,
        first_polls: Arc<AtomicUsize>,
        drops: Arc<AtomicUsize>,
    }

    impl Future for TrackedRead {
        type Output = usize;

        fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
            if !self.polled {
                self.polled = true;
                self.first_polls.fetch_add(1, Ordering::SeqCst);
            }
            let mut st = self.gate.0.borrow_mut();
            if st.ready {
                Poll::Ready(self.id)
            } else {
                st.waker = Some(cx.waker().clone());
                Poll::Pending
            }
        }
    }

    impl Drop for TrackedRead {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[tokio::test]
    async fn ordered_loads_preserves_order_respects_lowered_bound_and_drops_on_cancel() {
        let local = tokio::task::LocalSet::new();
        local
            .run_until(async {
                let gates: Vec<GateHandle> = (0..5).map(|_| GateHandle::new()).collect();
                let constructed = Arc::new(AtomicUsize::new(0));
                let first_polls = Arc::new(AtomicUsize::new(0));
                let drops = Arc::new(AtomicUsize::new(0));

                let mut loader = OrderedLoads::new((0..5).map(|id| {
                    constructed.fetch_add(1, Ordering::SeqCst);
                    TrackedRead {
                        id,
                        gate: gates[id].clone(),
                        polled: false,
                        first_polls: Arc::clone(&first_polls),
                        drops: Arc::clone(&drops),
                    }
                }));

                // Construction admits nothing.
                assert_eq!(constructed.load(Ordering::SeqCst), 0);

                // Complete rear items (1, 2) BEFORE head (0) — delivery must stay strictly ordered.
                gates[1].release();
                gates[2].release();

                let next0 = tokio::task::spawn_local({
                    let g0 = gates[0].clone();
                    async move {
                        tokio::task::yield_now().await;
                        g0.release();
                    }
                });
                assert_eq!(loader.next(3).await, Some(0));
                next0.await.unwrap();
                assert_eq!(constructed.load(Ordering::SeqCst), 3);
                assert_eq!(first_polls.load(Ordering::SeqCst), 3);
                // Futures 0, 1, and 2 have all completed and been dropped (1 and 2 are buffered
                // outputs inside FuturesOrdered).
                assert_eq!(drops.load(Ordering::SeqCst), 3);

                // Lowering `ahead` to 1 while items 1 and 2 are already buffered
                // must drain item 1 without admitting item 3.
                assert_eq!(loader.next(1).await, Some(1));
                assert_eq!(constructed.load(Ordering::SeqCst), 3);

                // Pull item 2 with ahead=2 -> admits item 3 (still gated), delivers 2.
                assert_eq!(loader.next(2).await, Some(2));
                assert_eq!(constructed.load(Ordering::SeqCst), 4);
                assert_eq!(drops.load(Ordering::SeqCst), 3);

                // Dropping the loader while item 3 is in-flight releases its future/lease
                // immediately and never constructs item 4.
                drop(loader);
                assert_eq!(drops.load(Ordering::SeqCst), 4);
                assert_eq!(constructed.load(Ordering::SeqCst), 4);
            })
            .await;
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) mod gated_store {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use crate::CogBlockStore;
    use cogzilla_io::{ByteStore, IoError, MemoryByteStore, RangeResponse};
    use tokio::sync::Notify;

    #[derive(Clone)]
    pub(crate) enum GateMode {
        Disabled,
        Exact(String),
        #[cfg(feature = "native-io")]
        Prefix(String),
    }

    struct InFlightGuard(Arc<AtomicUsize>);
    impl Drop for InFlightGuard {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::SeqCst);
        }
    }

    #[derive(Clone)]
    pub(crate) struct GatedStore {
        inner: MemoryByteStore,
        pub(crate) opened: Arc<Mutex<Vec<String>>>,
        pub(crate) active: Arc<AtomicUsize>,
        gate_mode: GateMode,
        signal_uri: Option<String>,
        released: Arc<AtomicBool>,
        gate: Arc<Notify>,
        pub(crate) entered: Arc<Notify>,
        pub(crate) signaled: Arc<Notify>,
    }

    impl GatedStore {
        pub(crate) fn new(inner: MemoryByteStore, gate_mode: GateMode, signal_uri: Option<&str>) -> Self {
            let released = matches!(gate_mode, GateMode::Disabled);
            Self {
                inner,
                opened: Arc::new(Mutex::new(Vec::new())),
                active: Arc::new(AtomicUsize::new(0)),
                gate_mode,
                signal_uri: signal_uri.map(str::to_string),
                released: Arc::new(AtomicBool::new(released)),
                gate: Arc::new(Notify::new()),
                entered: Arc::new(Notify::new()),
                signaled: Arc::new(Notify::new()),
            }
        }

        pub(crate) fn release(&self) {
            self.released.store(true, Ordering::SeqCst);
            self.gate.notify_waiters();
        }

        pub(crate) fn spawn_release_after_signal(
            self,
            timeout_msg: &'static str,
        ) -> tokio::task::JoinHandle<()> {
            tokio::spawn(async move {
                let res = tokio::time::timeout(std::time::Duration::from_secs(5), async {
                    self.entered.notified().await;
                    self.signaled.notified().await;
                })
                .await;
                self.release();
                res.expect(timeout_msg);
            })
        }

        fn matches_gate(&self, uri: &str) -> bool {
            match &self.gate_mode {
                GateMode::Disabled => false,
                GateMode::Exact(target) => uri == target,
                #[cfg(feature = "native-io")]
                GateMode::Prefix(prefix) => uri.starts_with(prefix),
            }
        }

        async fn maybe_gate(&self, uri: &str) -> InFlightGuard {
            self.opened.lock().unwrap().push(uri.to_string());
            self.active.fetch_add(1, Ordering::SeqCst);
            let guard = InFlightGuard(Arc::clone(&self.active));
            if self.matches_gate(uri) && !self.released.load(Ordering::SeqCst) {
                let notified = self.gate.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                if !self.released.load(Ordering::SeqCst) {
                    self.entered.notify_one();
                    notified.await;
                }
            }
            guard
        }

        fn maybe_signal(&self, uri: &str) {
            if self.signal_uri.as_deref() == Some(uri) {
                self.signaled.notify_one();
            }
        }
    }

    impl ByteStore for GatedStore {
        async fn get_range(&self, uri: &str, offset: u64, len: u64) -> Result<RangeResponse, IoError> {
            let _g = self.maybe_gate(uri).await;
            let res = self.inner.get_range(uri, offset, len).await;
            self.maybe_signal(uri);
            res
        }
        async fn get_suffix(&self, uri: &str, len: u64) -> Result<Option<RangeResponse>, IoError> {
            let _g = self.maybe_gate(uri).await;
            let res = self.inner.get_suffix(uri, len).await;
            self.maybe_signal(uri);
            res
        }
        async fn get_size(&self, uri: &str) -> Result<Option<u64>, IoError> {
            let _g = self.maybe_gate(uri).await;
            let res = self.inner.get_size(uri).await;
            self.maybe_signal(uri);
            res
        }
        async fn get_bytes_capped(&self, uri: &str, max_bytes: usize) -> Result<bytes::Bytes, IoError> {
            let _g = self.maybe_gate(uri).await;
            let res = self.inner.get_bytes_capped(uri, max_bytes).await;
            self.maybe_signal(uri);
            res
        }
    }
    impl CogBlockStore for GatedStore {}
}
