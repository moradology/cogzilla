//! Cross-tile byte-range coalescer for single-threaded `wasm32` (`#1392`, `#1384`, `#1394`,
//! `#1402`, `#1385`, `#1393`).
//!
//! Batches concurrent `ByteStore::get_range_validated` misses targeting the same `(uri, validator)`
//! across neighboring viewport tiles, prunes canceled callers before dispatch, merges
//! overlapping/adjacent/gap-bounded spans with `cogzilla_io::internal::coalesce_ranges`, streams `206`
//! merged responses via `Response.body` (`ReadableStream`) so each tile wakes as soon as its
//! sub-range arrives, and aborts a shared in-flight `AbortController` only when its final
//! consumer cancels.

#[cfg(target_arch = "wasm32")]
use std::cell::{Cell, RefCell};
#[cfg(target_arch = "wasm32")]
use std::future::Future;
#[cfg(target_arch = "wasm32")]
use std::pin::Pin;
#[cfg(target_arch = "wasm32")]
use std::rc::Rc;
#[cfg(target_arch = "wasm32")]
use std::task::{Context, Poll, Waker};

/// Tunable policy for cross-tile WASM range coalescing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoalescerConfig {
    /// Enable cross-tile range coalescing (when `false`, falls back to per-tile coalescing only).
    pub enabled: bool,
    /// Batching window in milliseconds:
    /// - `0`: flush on the next microtask turn.
    /// - `> 0`: wait up to `window_ms` via `setTimeout` (default `1 ms` so staggered
    ///   `Worker.postMessage` viewport tiles merge across macrotask boundaries), flushing early
    ///   if `early_flush_items` or `early_flush_bytes` is reached.
    pub window_ms: u32,
    /// Maximum unrequested gap (bytes) bridged between two queued ranges.
    pub max_gap_bytes: u64,
    /// Maximum merged span length (bytes).
    pub max_span_bytes: u64,
    /// Trigger an immediate flush when a batch reaches this many queued ranges.
    pub early_flush_items: usize,
    /// Trigger an immediate flush when a batch reaches this many queued bytes.
    pub early_flush_bytes: u64,
    /// Stream merged `206` spans via `Response.body` (`ReadableStream`) so earlier blocks wake
    /// decoders before the full merged span finishes (`#1402`).
    pub streaming: bool,
}

impl Default for CoalescerConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            window_ms: 1,
            // Shared with `cogzilla_io::store::DEFAULT_RANGE_GAP_KB` (32 KiB): bridges COG
            // inter-tile alignment/leader padding (4B..32KiB) with 0% measured byte
            // amplification across dense/sparse COGs and sharded Zarr v3 while capping
            // worst-case bridged gap bytes at 32 KiB for browser/mobile links.
            max_gap_bytes: cogzilla_tiler::DEFAULT_RANGE_GAP_KB * 1024,
            max_span_bytes: 2 * 1024 * 1024,
            early_flush_items: 32,
            early_flush_bytes: 2 * 1024 * 1024,
            streaming: true,
        }
    }
}

impl CoalescerConfig {
    /// Apply batching settings independently of the streaming toggle.
    pub fn with_user_settings(
        self,
        enabled: bool,
        window_ms: u32,
        max_gap_bytes: u32,
        max_span_bytes: u32,
    ) -> Self {
        let mut cfg = Self {
            enabled,
            window_ms,
            max_gap_bytes: u64::from(max_gap_bytes),
            streaming: self.streaming,
            ..Self::default()
        };
        if max_span_bytes > 0 {
            cfg.max_span_bytes = u64::from(max_span_bytes);
            cfg.early_flush_bytes = cfg.early_flush_bytes.max(cfg.max_span_bytes);
        }
        cfg
    }
}

#[cfg(target_arch = "wasm32")]
pub(crate) mod wasm_impl {
    use super::*;
    use bytes::Bytes;
    use cogzilla_tiler::{
        EofOutcome, FetchByteStore, IoError, RangeResponse, RemoteValidator, SpanProtocol,
        TileByteReq, WebResponseStreamReader, coalesce_ranges, resolve_span_extent,
    };
    use rustc_hash::FxHashMap;
    use wasm_bindgen::JsCast;
    use wasm_bindgen::JsValue;
    use wasm_bindgen::closure::Closure;
    use wasm_bindgen_futures::{JsFuture, spawn_local};

    use crate::range_cache::{CompressedRangeCache, RangeFetchHandle};

    pub(crate) fn clone_io_error(err: &IoError) -> IoError {
        match err {
            IoError::HttpStatus { status, url } => IoError::HttpStatus {
                status: *status,
                url: url.clone(),
            },
            IoError::SourceChanged { url } => IoError::SourceChanged { url: url.clone() },
            IoError::RangeNotSupported { url } => IoError::RangeNotSupported { url: url.clone() },
            IoError::ResponseTooLarge { limit, actual } => IoError::ResponseTooLarge {
                limit: *limit,
                actual: *actual,
            },
            IoError::Unsupported(s) => IoError::Unsupported(s.clone()),
            other => IoError::Transport(other.to_string()),
        }
    }

    #[derive(Clone, PartialEq, Eq, Hash)]
    struct BatchKey {
        uri: String,
        etag: Option<String>,
        last_modified: Option<String>,
    }

    impl BatchKey {
        fn new(uri: &str, validator: Option<&RemoteValidator>) -> Self {
            Self {
                uri: uri.to_string(),
                etag: validator.and_then(|v| v.etag.clone()),
                last_modified: validator.and_then(|v| v.last_modified.clone()),
            }
        }

        fn validator(&self) -> Option<RemoteValidator> {
            if self.etag.is_none() && self.last_modified.is_none() {
                None
            } else {
                Some(RemoteValidator {
                    etag: self.etag.clone(),
                    last_modified: self.last_modified.clone(),
                })
            }
        }
    }

    /// Ref-counted in-flight span handle (`#1385` / `#1393`): aborts the underlying JS
    /// `AbortController` only when its final consumer cancels.
    struct SpanFlight {
        live_waiters: Cell<usize>,
        aborted: Cell<bool>,
        abort_controller: Option<JsValue>,
        abort_waker: RefCell<Option<Waker>>,
    }

    impl SpanFlight {
        fn new(live_waiters: usize, abort_controller: Option<JsValue>) -> Rc<Self> {
            Rc::new(Self {
                live_waiters: Cell::new(live_waiters),
                aborted: Cell::new(false),
                abort_controller,
                abort_waker: RefCell::new(None),
            })
        }

        fn add_waiter(&self) {
            self.live_waiters
                .set(self.live_waiters.get().saturating_add(1));
        }

        fn set_abort_waker(&self, waker: Waker) {
            *self.abort_waker.borrow_mut() = Some(waker);
        }

        fn release_one(&self, cancelled: bool) {
            let prev = self.live_waiters.get();
            if prev == 0 {
                return;
            }
            let next = prev - 1;
            self.live_waiters.set(next);
            if next == 0 && cancelled && !self.aborted.replace(true) {
                if let Some(ref ac) = self.abort_controller {
                    abort_controller(ac);
                }
                if let Some(w) = self.abort_waker.borrow_mut().take() {
                    w.wake();
                }
            }
        }

        fn is_aborted(&self) -> bool {
            self.aborted.get()
        }
    }

    enum WaiterState {
        Pending {
            waker: Option<Waker>,
            flight: Option<Rc<SpanFlight>>,
        },
        Ready(Result<RangeResponse, IoError>),
        Consumed,
        Cancelled,
    }

    impl WaiterState {
        fn new() -> Self {
            Self::Pending {
                waker: None,
                flight: None,
            }
        }

        fn is_cancelled(&self) -> bool {
            matches!(self, Self::Cancelled)
        }

        fn attach_flight(&mut self, flight: Rc<SpanFlight>) {
            if let Self::Pending { flight: slot, .. } = self {
                *slot = Some(flight);
            }
        }

        /// Transition out of `Pending` into `next`, returning any parked `(waker, flight)`.
        /// No-op once completed, consumed, or cancelled, making double-release of `flight` unrepresentable.
        fn finish_pending(
            &mut self,
            next: Self,
        ) -> Option<(Option<Waker>, Option<Rc<SpanFlight>>)> {
            matches!(self, Self::Pending { .. }).then(|| {
                let Self::Pending { waker, flight } = std::mem::replace(self, next) else {
                    unreachable!()
                };
                (waker, flight)
            })
        }
    }

    struct WaiterFuture {
        state: Rc<RefCell<WaiterState>>,
    }

    impl Future for WaiterFuture {
        type Output = Result<RangeResponse, IoError>;

        fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
            let mut st = self.state.borrow_mut();
            match &mut *st {
                WaiterState::Pending { waker, .. } => {
                    *waker = Some(cx.waker().clone());
                    Poll::Pending
                }
                WaiterState::Ready(_) => {
                    let WaiterState::Ready(res) =
                        std::mem::replace(&mut *st, WaiterState::Consumed)
                    else {
                        unreachable!()
                    };
                    Poll::Ready(res)
                }
                WaiterState::Consumed | WaiterState::Cancelled => Poll::Pending,
            }
        }
    }

    impl Drop for WaiterFuture {
        fn drop(&mut self) {
            let flight = self
                .state
                .borrow_mut()
                .finish_pending(WaiterState::Cancelled)
                .and_then(|(_waker, flight)| flight);
            if let Some(f) = flight {
                f.release_one(true);
            }
        }
    }

    fn complete_waiter(waiter: &Rc<RefCell<WaiterState>>, res: Result<RangeResponse, IoError>) {
        let Some((waker, flight)) = waiter.borrow_mut().finish_pending(WaiterState::Ready(res))
        else {
            return;
        };
        if let Some(f) = flight {
            f.release_one(false);
        }
        if let Some(w) = waker {
            w.wake();
        }
    }

    struct QueuedRange {
        offset: u64,
        len: u32,
        waiter: Rc<RefCell<WaiterState>>,
    }

    struct PendingBatch {
        items: Vec<QueuedRange>,
        queued_bytes: u64,
        enqueued_seq: u64,
        max_concurrency: Option<usize>,
        flushed: bool,
    }

    impl PendingBatch {
        fn new(enqueued_seq: u64) -> Self {
            Self {
                items: Vec::new(),
                queued_bytes: 0,
                enqueued_seq,
                max_concurrency: None,
                flushed: false,
            }
        }

        fn push(
            &mut self,
            range: QueuedRange,
            max_concurrency: Option<usize>,
            cfg: &CoalescerConfig,
        ) -> bool {
            self.queued_bytes = self.queued_bytes.saturating_add(u64::from(range.len));
            self.max_concurrency = match (self.max_concurrency, max_concurrency) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            };
            self.items.push(range);
            self.items.len() >= cfg.early_flush_items || self.queued_bytes >= cfg.early_flush_bytes
        }
    }

    type ExtraWaiterList = Rc<RefCell<Option<Vec<(TileByteReq, Rc<RefCell<WaiterState>>)>>>>;

    /// Active dispatched span entry allowing late subscribers whose required prefix bytes have
    /// not yet been passed to attach without launching a duplicate GET (#3357).
    struct ActiveSpanFlight {
        id: u64,
        key: BatchKey,
        start: u64,
        end: u64,
        stream_pos: Rc<Cell<u64>>,
        flight: Rc<SpanFlight>,
        extra_waiters: ExtraWaiterList,
    }

    /// Single-threaded async concurrency gate bounding active merged wire spans (`#3357`, `#3399`).
    pub(crate) struct SpanConcurrencyGate {
        in_flight: Cell<usize>,
        next_waiter_id: Cell<u64>,
        waiters: RefCell<std::collections::BTreeMap<u64, Waker>>,
    }

    pub(crate) struct SpanConcurrencyPermit {
        gate: Rc<SpanConcurrencyGate>,
    }

    impl Drop for SpanConcurrencyPermit {
        fn drop(&mut self) {
            self.gate.release();
        }
    }

    impl SpanConcurrencyGate {
        fn new() -> Rc<Self> {
            Rc::new(Self {
                in_flight: Cell::new(0),
                next_waiter_id: Cell::new(1),
                waiters: RefCell::new(std::collections::BTreeMap::new()),
            })
        }

        fn alloc_waiter_id(&self) -> u64 {
            let id = self.next_waiter_id.get();
            self.next_waiter_id.set(id.wrapping_add(1).max(1));
            id
        }

        fn release(&self) {
            self.in_flight.set(self.in_flight.get().saturating_sub(1));
            let waiters: Vec<Waker> = {
                let mut map = self.waiters.borrow_mut();
                std::mem::take(&mut *map).into_values().collect()
            };
            for w in waiters {
                w.wake();
            }
        }

        async fn acquire(
            self: &Rc<Self>,
            limit: Option<usize>,
            flight: Option<&Rc<SpanFlight>>,
        ) -> Option<SpanConcurrencyPermit> {
            struct AcquireFut {
                gate: Rc<SpanConcurrencyGate>,
                limit: Option<usize>,
                flight: Option<Rc<SpanFlight>>,
                waiter_id: Option<u64>,
            }
            impl Drop for AcquireFut {
                fn drop(&mut self) {
                    if let Some(id) = self.waiter_id.take() {
                        self.gate.waiters.borrow_mut().remove(&id);
                    }
                }
            }
            impl Future for AcquireFut {
                type Output = Option<SpanConcurrencyPermit>;
                fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
                    if self.flight.as_ref().is_some_and(|f| f.is_aborted()) {
                        if let Some(id) = self.waiter_id.take() {
                            self.gate.waiters.borrow_mut().remove(&id);
                        }
                        return Poll::Ready(None);
                    }
                    let cur = self.gate.in_flight.get();
                    if self.limit.is_none_or(|lim| cur < lim.max(1)) {
                        if let Some(id) = self.waiter_id.take() {
                            self.gate.waiters.borrow_mut().remove(&id);
                        }
                        self.gate.in_flight.set(cur + 1);
                        Poll::Ready(Some(SpanConcurrencyPermit {
                            gate: Rc::clone(&self.gate),
                        }))
                    } else {
                        if let Some(ref f) = self.flight {
                            f.set_abort_waker(cx.waker().clone());
                        }
                        let id = match self.waiter_id {
                            Some(id) => id,
                            None => {
                                let id = self.gate.alloc_waiter_id();
                                self.waiter_id = Some(id);
                                id
                            }
                        };
                        self.gate
                            .waiters
                            .borrow_mut()
                            .insert(id, cx.waker().clone());
                        Poll::Pending
                    }
                }
            }
            AcquireFut {
                gate: Rc::clone(self),
                limit,
                flight: flight.cloned(),
                waiter_id: None,
            }
            .await
        }
    }

    async fn yield_microtask() {
        let p = js_sys::Promise::resolve(&JsValue::UNDEFINED);
        let _ = JsFuture::from(p).await;
    }

    /// Yield one macrotask turn between slices of a long warm-cache batch render so pending
    /// `cancel_render(id)` messages and expired timers can run (`#1323`), without paying
    /// `setTimeout(cb, 0)`'s 1–4 ms minimum clamp where a zero-clamp primitive exists:
    ///
    /// - On Node.js (`globalThis.setImmediate`), schedules a two-turn `setImmediate` hop (`~0.1 ms`,
    ///   stepping across `poll -> check -> timers -> check` so expired timers and I/O run).
    /// - On Browsers / Web Workers (`globalThis.MessageChannel`), posts a zero-delay `MessagePort`
    ///   task (`~0.02 ms`, avoiding HTML5's 4 ms nested `setTimeout` clamp while delivering
    ///   `Worker.onmessage` and expired timers).
    /// - Falls back to `setTimeout(cb, 0)` or a microtask tick otherwise.
    pub(crate) async fn yield_macrotask() {
        let global = js_sys::global();
        if let Ok(set_immediate) = js_sys::Reflect::get(&global, &JsValue::from_str("setImmediate"))
            .and_then(|v| v.dyn_into::<js_sys::Function>())
        {
            let promise = js_sys::Promise::new(&mut |resolve, _reject| {
                let g2 = global.clone();
                let si2 = set_immediate.clone();
                let outer = Closure::once_into_js(move || {
                    let inner = Closure::once_into_js(move || {
                        let _ = resolve.call0(&JsValue::UNDEFINED);
                    });
                    let _ = si2.call1(&g2, &inner);
                });
                let _ = set_immediate.call1(&global, &outer);
            });
            let _ = JsFuture::from(promise).await;
            return;
        }

        if let Ok(mc_ctor) = js_sys::Reflect::get(&global, &JsValue::from_str("MessageChannel"))
            .and_then(|v| v.dyn_into::<js_sys::Function>())
            && let Ok(ch) = js_sys::Reflect::construct(&mc_ctor, &js_sys::Array::new())
            && let Ok(port1) = js_sys::Reflect::get(&ch, &JsValue::from_str("port1"))
            && let Ok(port2) = js_sys::Reflect::get(&ch, &JsValue::from_str("port2"))
            && let Ok(post_fn) = js_sys::Reflect::get(&port2, &JsValue::from_str("postMessage"))
                .and_then(|v| v.dyn_into::<js_sys::Function>())
        {
            let promise = js_sys::Promise::new(&mut |resolve, _reject| {
                let p1_cleanup = port1.clone();
                let p2_cleanup = port2.clone();
                let cb = Closure::once_into_js(move || {
                    let _ = js_sys::Reflect::set(
                        &p1_cleanup,
                        &JsValue::from_str("onmessage"),
                        &JsValue::NULL,
                    );
                    if let Ok(close1) =
                        js_sys::Reflect::get(&p1_cleanup, &JsValue::from_str("close"))
                            .and_then(|v| v.dyn_into::<js_sys::Function>())
                    {
                        let _ = close1.call0(&p1_cleanup);
                    }
                    if let Ok(close2) =
                        js_sys::Reflect::get(&p2_cleanup, &JsValue::from_str("close"))
                            .and_then(|v| v.dyn_into::<js_sys::Function>())
                    {
                        let _ = close2.call0(&p2_cleanup);
                    }
                    let _ = resolve.call0(&JsValue::UNDEFINED);
                });
                let _ = js_sys::Reflect::set(&port1, &JsValue::from_str("onmessage"), &cb);
                let _ = post_fn.call1(&port2, &JsValue::NULL);
            });
            let _ = JsFuture::from(promise).await;
            return;
        }

        let Ok(set_timeout) = js_sys::Reflect::get(&global, &JsValue::from_str("setTimeout"))
            .and_then(|v| v.dyn_into::<js_sys::Function>())
        else {
            yield_microtask().await;
            return;
        };
        let promise = js_sys::Promise::new(&mut |resolve, _reject| {
            let cb = Closure::once_into_js(move || {
                let _ = resolve.call0(&JsValue::UNDEFINED);
            });
            let _ = set_timeout.call2(&global, &cb, &JsValue::from_f64(0.0));
        });
        let _ = JsFuture::from(promise).await;
    }

    async fn sleep_ms(ms: u32) {
        if ms == 0 {
            yield_microtask().await;
            return;
        }
        let global = js_sys::global();
        let Ok(set_timeout) = js_sys::Reflect::get(&global, &JsValue::from_str("setTimeout"))
            .and_then(|v| v.dyn_into::<js_sys::Function>())
        else {
            yield_microtask().await;
            return;
        };
        let promise = js_sys::Promise::new(&mut |resolve, _reject| {
            let cb = Closure::once_into_js(move || {
                let _ = resolve.call0(&JsValue::UNDEFINED);
            });
            let _ = set_timeout.call2(&global, &cb, &JsValue::from_f64(f64::from(ms)));
        });
        let _ = JsFuture::from(promise).await;
    }

    pub(crate) fn create_abort_controller() -> Option<(JsValue, JsValue)> {
        let global = js_sys::global();
        let ctor = js_sys::Reflect::get(&global, &JsValue::from_str("AbortController"))
            .ok()?
            .dyn_into::<js_sys::Function>()
            .ok()?;
        let ac = js_sys::Reflect::construct(&ctor, &js_sys::Array::new()).ok()?;
        let signal = js_sys::Reflect::get(&ac, &JsValue::from_str("signal")).ok()?;
        Some((ac, signal))
    }

    pub(crate) fn abort_controller(ac: &JsValue) {
        if let Ok(abort_fn) = js_sys::Reflect::get(ac, &JsValue::from_str("abort"))
            && let Ok(f) = abort_fn.dyn_into::<js_sys::Function>()
        {
            let _ = f.call0(ac);
        }
    }

    /// Complete all waiters in a coalesced span from an already-buffered [`RangeResponse`],
    /// sharing the exact same EOF, truncation, and cache-publication rules between the streaming
    /// fallback and standard `FetchByteStore` paths.
    #[allow(clippy::too_many_arguments)]
    fn finish_buffered_span<F>(
        uri: &str,
        span_start: u64,
        span_len: u64,
        rr: &RangeResponse,
        span_waiters: &[(TileByteReq, Rc<RefCell<WaiterState>>)],
        range_cache: &Rc<RefCell<CompressedRangeCache>>,
        fetch_handle: Option<&RangeFetchHandle>,
        on_remote_bytes: &F,
    ) where
        F: Fn(u64),
    {
        finish_buffered_span_with_eof(
            uri,
            span_start,
            span_len,
            rr,
            None,
            span_waiters,
            range_cache,
            fetch_handle,
            on_remote_bytes,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_buffered_span_with_eof<F>(
        uri: &str,
        span_start: u64,
        span_len: u64,
        rr: &RangeResponse,
        eof: Option<EofOutcome>,
        span_waiters: &[(TileByteReq, Rc<RefCell<WaiterState>>)],
        range_cache: &Rc<RefCell<CompressedRangeCache>>,
        fetch_handle: Option<&RangeFetchHandle>,
        on_remote_bytes: &F,
    ) where
        F: Fn(u64),
    {
        let fetched = rr.bytes.len() as u64;
        let expected_span_len = rr
            .total_size
            .map_or(span_len, |t| span_len.min(t.saturating_sub(span_start)));
        if fetched > 0 {
            on_remote_bytes(fetched);
        }
        if let Some(fh) = fetch_handle {
            if fetched > 0 && fetched >= expected_span_len {
                range_cache
                    .borrow_mut()
                    .insert_for_fetch(uri, span_start, rr, fh);
            } else {
                // Even empty or short responses carry validator metadata and must fence older
                // in-flight fetches and evict stale spans from superseded generations.
                let fence = RangeResponse {
                    bytes: Bytes::new(),
                    etag: rr.etag.clone(),
                    last_modified: rr.last_modified.clone(),
                    total_size: rr.total_size,
                };
                range_cache
                    .borrow_mut()
                    .insert_for_fetch(uri, span_start, &fence, fh);
            }
        }
        let allow_short = eof.map_or(rr.total_size.is_none(), |e| e.allow_short_eof);
        for (req, w) in span_waiters {
            let res = if allow_short {
                slice_coalesced_range(span_start, &rr.bytes, rr.total_size, req.offset, req.len)
            } else {
                let effective_total = rr.total_size.or_else(|| eof.map(|e| e.verified_end));
                slice_coalesced_range(span_start, &rr.bytes, effective_total, req.offset, req.len)
            }
            .map(|bytes| RangeResponse {
                bytes,
                etag: rr.etag.clone(),
                last_modified: rr.last_modified.clone(),
                total_size: rr.total_size,
            });
            complete_waiter(w, res);
        }
    }

    /// Fetch a merged `206` span via `globalThis.fetch` + `AbortController` + `ReadableStream`,
    /// delivering each completed waiter immediately as its sub-range finishes arriving (`#1402`).
    ///
    /// Returns `Ok(true)` if handled via streaming (or reusing the fetched `Response`),
    /// `Ok(false)` if the caller should fall back to `FetchByteStore::get_range_validated`.
    #[allow(clippy::too_many_arguments)]
    async fn try_stream_merged_span<F>(
        inner: &FetchByteStore,
        uri: &str,
        span_start: u64,
        span_len: u64,
        validator: Option<&RemoteValidator>,
        span_waiters: &mut Vec<(TileByteReq, Rc<RefCell<WaiterState>>)>,
        extra_waiters: &ExtraWaiterList,
        stream_pos_cell: &Rc<Cell<u64>>,
        flight: &Rc<SpanFlight>,
        signal: Option<&JsValue>,
        range_cache: &Rc<RefCell<CompressedRangeCache>>,
        fetch_handle: Option<&RangeFetchHandle>,
        on_remote_bytes: &F,
    ) -> Result<bool, IoError>
    where
        F: Fn(u64),
    {
        if flight.is_aborted() || span_len == 0 {
            return Ok(true);
        }
        let (this_arg, fetch_fn) = if let Some(custom) = inner.custom_fetch() {
            (JsValue::UNDEFINED, custom)
        } else {
            let global = js_sys::global();
            let Ok(fetch_fn) = js_sys::Reflect::get(&global, &JsValue::from_str("fetch"))
                .and_then(|v| v.dyn_into::<js_sys::Function>())
            else {
                return Ok(false);
            };
            (global.into(), fetch_fn)
        };

        let init = js_sys::Object::new();
        let _ = js_sys::Reflect::set(
            &init,
            &JsValue::from_str("method"),
            &JsValue::from_str("GET"),
        );
        let _ = js_sys::Reflect::set(
            &init,
            &JsValue::from_str("mode"),
            &JsValue::from_str("cors"),
        );
        if let Some(sig) = signal {
            let _ = js_sys::Reflect::set(&init, &JsValue::from_str("signal"), sig);
        }
        let headers = js_sys::Object::new();
        let end_incl = span_start.saturating_add(span_len).saturating_sub(1);
        let range_hdr = format!("bytes={span_start}-{end_incl}");
        let _ = js_sys::Reflect::set(
            &headers,
            &JsValue::from_str("Range"),
            &JsValue::from_str(&range_hdr),
        );
        // Avoid sending `If-Match` / `If-Unmodified-Since` in browser `fetch()`: neither header
        // is CORS-safelisted, so adding `If-Match` after the initial `Range`-only header read
        // splits Chromium's CORS preflight cache (`Access-Control-Allow-Headers: range` vs
        // `if-match, range`) and triggers a storm of redundant `OPTIONS` preflights on the first
        // tile burst — and breaks static hosts that only allow `Range`. Response `ETag` and
        // `Last-Modified` are still verified below and return `IoError::SourceChanged` on drift.
        let _ = js_sys::Reflect::set(&init, &JsValue::from_str("headers"), &headers);

        let promise = fetch_fn
            .call2(&this_arg, &JsValue::from_str(uri), &init)
            .map_err(|e| IoError::Transport(format!("fetch() call failed: {e:?}")))?
            .dyn_into::<js_sys::Promise>()
            .map_err(|_| IoError::Transport("fetch() did not return Promise".into()))?;

        let resp_val = JsFuture::from(promise)
            .await
            .map_err(|e| IoError::Transport(format!("fetch() rejected: {e:?}")))?;

        let status = js_sys::Reflect::get(&resp_val, &JsValue::from_str("status"))
            .ok()
            .and_then(|v| v.as_f64())
            .map(|n| n as u16)
            .unwrap_or(0);

        let cancel_resp_body = || {
            // CSP-safe fire-and-forget body cancel (#1665).
            if let Ok(body) = js_sys::Reflect::get(&resp_val, &JsValue::from_str("body"))
                && !body.is_null()
                && !body.is_undefined()
                && let Ok(cancel) = js_sys::Reflect::get(&body, &JsValue::from_str("cancel"))
                    .and_then(|v| v.dyn_into::<js_sys::Function>())
                && let Ok(p) = cancel.call0(&body)
                && let Ok(promise) = p.dyn_into::<js_sys::Promise>()
            {
                spawn_local(async move {
                    let _ = JsFuture::from(promise).await;
                });
            }
        };

        let resp_headers =
            js_sys::Reflect::get(&resp_val, &JsValue::from_str("headers")).unwrap_or(JsValue::NULL);
        let hdrs = cogzilla_tiler::BrowserResponseHeaders::from_lookup(status, |name| {
            let f = js_sys::Reflect::get(&resp_headers, &JsValue::from_str("get"))
                .ok()?
                .dyn_into::<js_sys::Function>()
                .ok()?;
            f.call1(&resp_headers, &JsValue::from_str(name))
                .ok()?
                .as_string()
        });

        let redacted_url = cogzilla_tiler::redact_http_url(uri);
        let cap = cogzilla_tiler::ignored_range_200_cap(span_len);
        let spec = cogzilla_tiler::ReadSpec {
            url_redacted: &redacted_url,
            shape: cogzilla_tiler::ReadShape::From(span_start),
            pin: cogzilla_tiler::PinPolicy::VerifyEcho(validator),
            max_full_response_len: Some(cap as u64),
        };
        let decision = match cogzilla_tiler::classify_read(&spec, &hdrs.as_head()) {
            Ok(
                d @ (cogzilla_tiler::ReadDecision::Partial { .. }
                | cogzilla_tiler::ReadDecision::Full),
            ) => d,
            Ok(cogzilla_tiler::ReadDecision::Unsatisfiable) => {
                // Invalidate known size immediately on first 416 response before fallback.
                inner.invalidate_known_size(uri);
                cancel_resp_body();
                return Ok(false);
            }
            Ok(cogzilla_tiler::ReadDecision::Retryable) => {
                // Transient 429/5xx: fall back to FetchByteStore for a second attempt.
                cancel_resp_body();
                return Ok(false);
            }
            Err(err) => {
                if status == 412 || status == 416 || matches!(err, IoError::SourceChanged { .. }) {
                    inner.invalidate_known_size(uri);
                }
                cancel_resp_body();
                return Err(err);
            }
        };
        let extent = match resolve_span_extent(
            decision,
            &hdrs.as_head(),
            span_start,
            span_start.saturating_add(span_len),
            cap as u64,
            &redacted_url,
        ) {
            Ok(ext) => ext,
            Err(err) => {
                cancel_resp_body();
                return Err(err);
            }
        };
        let mut protocol = SpanProtocol::new(span_start, validator);
        protocol.on_headers(extent);
        let etag = hdrs.etag;
        let last_modified = hdrs.last_modified;

        let Some(reader) = WebResponseStreamReader::try_open(&resp_val) else {
            // Avoid blindly materializing an unbounded body (e.g., chunked 200 without
            // Content-Length) via `arrayBuffer()` — fall back to FetchByteStore's bounded reader.
            if extent.expected_body_len().is_none() {
                cancel_resp_body();
                return Ok(false);
            }
            // Reuse the already-fetched 206/200 `Response` via `arrayBuffer()` instead of issuing a
            // duplicate GET through `FetchByteStore`.
            if let Ok(ab_fn) = js_sys::Reflect::get(&resp_val, &JsValue::from_str("arrayBuffer"))
                .and_then(|v| v.dyn_into::<js_sys::Function>())
                && let Ok(p) = ab_fn.call0(&resp_val)
                && let Ok(promise) = p.dyn_into::<js_sys::Promise>()
            {
                let ab = JsFuture::from(promise).await.map_err(|e| {
                    IoError::Transport(format!("Response.arrayBuffer() failed: {e:?}"))
                })?;
                if let Some(extra) = extra_waiters.borrow_mut().take() {
                    span_waiters.extend(extra);
                }
                if flight.is_aborted() {
                    return Ok(true);
                }
                let u8arr = js_sys::Uint8Array::new(&ab);
                let raw_bytes = Bytes::from(u8arr.to_vec());
                protocol.on_chunk(raw_bytes.len() as u64, &redacted_url)?;
                let eof = protocol.on_eof(&redacted_url)?;
                let rr = RangeResponse {
                    bytes: raw_bytes,
                    etag,
                    last_modified,
                    total_size: eof.total_size,
                };
                finish_buffered_span_with_eof(
                    uri,
                    span_start,
                    span_len,
                    &rr,
                    Some(eof),
                    span_waiters,
                    range_cache,
                    fetch_handle,
                    on_remote_bytes,
                );
                return Ok(true);
            }
            return Ok(false);
        };

        struct StreamSlot {
            start: u64,
            end: u64,
            len: usize,
            buf: Option<Vec<u8>>,
            written: usize,
            done: bool,
            waiters: Vec<Rc<RefCell<WaiterState>>>,
        }

        let total_size = extent.total_size();
        let max_slot_alloc = usize::try_from(extent.max_body_len()).unwrap_or(usize::MAX);
        let fixed_extent = extent.expected_body_len().is_some();
        let mut slot_index: FxHashMap<(u64, usize), usize> = FxHashMap::default();
        let mut slots: Vec<StreamSlot> = Vec::with_capacity(span_waiters.len());
        let add_waiter = |req: TileByteReq,
                          w: &Rc<RefCell<WaiterState>>,
                          slots: &mut Vec<StreamSlot>,
                          slot_index: &mut FxHashMap<(u64, usize), usize>|
         -> bool {
            if w.borrow().is_cancelled() {
                return false;
            }
            let expected_len = total_size.map_or(u64::from(req.len), |t| {
                u64::from(req.len).min(t.saturating_sub(req.offset))
            }) as usize;
            if expected_len == 0 && total_size.is_some() {
                let empty = RangeResponse {
                    bytes: Bytes::new(),
                    etag: etag.clone(),
                    last_modified: last_modified.clone(),
                    total_size,
                };
                if let Some(fh) = fetch_handle {
                    range_cache
                        .borrow_mut()
                        .insert_for_fetch(uri, req.offset, &empty, fh);
                }
                complete_waiter(w, Ok(empty));
                return false;
            }
            // Only join an active (non-done) slot so rejoining a previously canceled or completed
            // offset never strands the waiter in a skipped slot (#3399).
            if let Some(&idx) = slot_index.get(&(req.offset, expected_len))
                && !slots[idx].done
            {
                slots[idx].waiters.push(Rc::clone(w));
                false
            } else {
                let idx = slots.len();
                slot_index.insert((req.offset, expected_len), idx);
                slots.push(StreamSlot {
                    start: req.offset,
                    end: req.offset.saturating_add(expected_len as u64),
                    len: expected_len,
                    buf: None,
                    written: 0,
                    done: false,
                    waiters: vec![Rc::clone(w)],
                });
                true
            }
        };

        if let Some(extra) = extra_waiters.borrow_mut().as_mut() {
            span_waiters.extend(extra.drain(..));
        }
        for (req, w) in span_waiters.iter() {
            let _ = add_waiter(*req, w, &mut slots, &mut slot_index);
        }

        let mut active = slots.len();
        let mut stream_pos = span_start;
        let mut clean_eof = false;
        let mut chunk_err: Option<IoError> = None;
        let mut chunk_buf = Vec::new();

        loop {
            if let Some(extra) = extra_waiters.borrow_mut().as_mut() {
                for (req, w) in extra.drain(..) {
                    span_waiters.push((req, Rc::clone(&w)));
                    if add_waiter(req, &w, &mut slots, &mut slot_index) {
                        active += 1;
                    }
                }
            }
            if active == 0 || flight.is_aborted() {
                reader.cancel_detached();
                break;
            }
            let Some(u8arr) = reader.next_chunk().await? else {
                clean_eof = true;
                break;
            };
            // Drain waiters that attached while `next_chunk().await` was suspended BEFORE
            // advancing `stream_pos` or copying `chunk_buf`, so interior late joiners never miss
            // the chunk that crosses their offset (#3399).
            if let Some(extra) = extra_waiters.borrow_mut().as_mut() {
                for (req, w) in extra.drain(..) {
                    span_waiters.push((req, Rc::clone(&w)));
                    if add_waiter(req, &w, &mut slots, &mut slot_index) {
                        active += 1;
                    }
                }
            }
            let chunk_len = u8arr.length() as usize;
            if chunk_len == 0 {
                continue;
            }
            if let Err(err) = protocol.on_chunk(chunk_len as u64, &redacted_url) {
                reader.cancel_detached();
                chunk_err = Some(err);
                break;
            }
            chunk_buf.resize(chunk_len, 0);
            u8arr.copy_to(&mut chunk_buf);

            let chunk_start = stream_pos;
            let chunk_end = stream_pos.saturating_add(chunk_len as u64);
            stream_pos = chunk_end;
            stream_pos_cell.set(stream_pos);
            on_remote_bytes(chunk_len as u64);

            for (slot_idx, slot) in slots.iter_mut().enumerate() {
                if slot.done {
                    continue;
                }
                slot.waiters.retain(|w| !w.borrow().is_cancelled());
                if slot.waiters.is_empty() {
                    slot.done = true;
                    slot.buf = None;
                    if slot_index.get(&(slot.start, slot.len)) == Some(&slot_idx) {
                        slot_index.remove(&(slot.start, slot.len));
                    }
                    active = active.saturating_sub(1);
                    continue;
                }
                if slot.start >= chunk_end || slot.end <= chunk_start {
                    continue;
                }
                let copy_start = slot.start.max(chunk_start);
                let copy_end = slot.end.min(chunk_end);
                let copy_len = usize::try_from(copy_end.saturating_sub(copy_start)).unwrap_or(0);
                if copy_len == 0 {
                    continue;
                }
                let src_off = usize::try_from(copy_start - chunk_start).unwrap_or(0);
                let dst_off = usize::try_from(copy_start - slot.start).unwrap_or(0);
                let needed_end = dst_off.saturating_add(copy_len);
                let buf = slot.buf.get_or_insert_with(|| {
                    if fixed_extent {
                        vec![0u8; slot.len.min(max_slot_alloc)]
                    } else {
                        Vec::new()
                    }
                });
                if buf.len() < needed_end && needed_end <= max_slot_alloc {
                    buf.resize(needed_end, 0);
                }
                if src_off + copy_len <= chunk_buf.len() && needed_end <= buf.len() {
                    buf[dst_off..needed_end]
                        .copy_from_slice(&chunk_buf[src_off..src_off + copy_len]);
                    slot.written += copy_len;
                }
                if slot.written >= slot.len
                    && protocol.can_publish_slice(slot.start, slot.len as u64)
                {
                    slot.done = true;
                    if slot_index.get(&(slot.start, slot.len)) == Some(&slot_idx) {
                        slot_index.remove(&(slot.start, slot.len));
                    }
                    active = active.saturating_sub(1);
                    protocol.mark_prefix_delivered();
                    let completed_bytes = Bytes::from(slot.buf.take().unwrap_or_default());
                    let rr = RangeResponse {
                        bytes: completed_bytes,
                        etag: etag.clone(),
                        last_modified: last_modified.clone(),
                        total_size,
                    };
                    if let Some(fh) = fetch_handle {
                        range_cache
                            .borrow_mut()
                            .insert_for_fetch(uri, slot.start, &rr, fh);
                    }
                    for w in &slot.waiters {
                        complete_waiter(w, Ok(rr.clone()));
                    }
                }
            }
        }

        // Stop accepting late attachments now that streaming has ended.
        if let Some(extra) = extra_waiters.borrow_mut().take() {
            for (req, w) in extra {
                span_waiters.push((req, Rc::clone(&w)));
                let _ = add_waiter(req, &w, &mut slots, &mut slot_index);
            }
        }
        drop(reader);
        if flight.is_aborted() {
            return Ok(true);
        }

        let eof_res = if let Some(err) = chunk_err {
            protocol.close();
            Err(err)
        } else if clean_eof {
            protocol.on_eof(&redacted_url)
        } else {
            protocol.close();
            Err(IoError::Transport(format!(
                "coalesced range stream ended unexpectedly for {redacted_url}"
            )))
        };

        // Complete or fail remaining slots using the verified EOF framing outcome (#3357).
        for slot in slots {
            if slot.done {
                continue;
            }
            let live_waiters: Vec<_> = slot
                .waiters
                .into_iter()
                .filter(|w| !w.borrow().is_cancelled())
                .collect();
            if live_waiters.is_empty() {
                continue;
            }
            match &eof_res {
                Ok(eof) => {
                    if slot.written >= slot.len {
                        let rr = RangeResponse {
                            bytes: Bytes::from(slot.buf.unwrap_or_default()),
                            etag: etag.clone(),
                            last_modified: last_modified.clone(),
                            total_size: eof.total_size,
                        };
                        if let Some(fh) = fetch_handle {
                            range_cache
                                .borrow_mut()
                                .insert_for_fetch(uri, slot.start, &rr, fh);
                        }
                        for w in &live_waiters {
                            complete_waiter(w, Ok(rr.clone()));
                        }
                    } else if eof.allow_short_eof {
                        let mut buf = slot.buf.unwrap_or_default();
                        buf.truncate(slot.written);
                        if let Some(fh) = fetch_handle {
                            let fence = RangeResponse {
                                bytes: Bytes::new(),
                                etag: etag.clone(),
                                last_modified: last_modified.clone(),
                                total_size: eof.total_size,
                            };
                            range_cache
                                .borrow_mut()
                                .insert_for_fetch(uri, slot.start, &fence, fh);
                        }
                        let rr = RangeResponse {
                            bytes: Bytes::from(buf),
                            etag: etag.clone(),
                            last_modified: last_modified.clone(),
                            total_size: eof.total_size,
                        };
                        for w in &live_waiters {
                            complete_waiter(w, Ok(rr.clone()));
                        }
                    } else {
                        for w in &live_waiters {
                            complete_waiter(
                                w,
                                Err(IoError::Transport(format!(
                                    "truncated coalesced range at offset {}: expected {}, received {}",
                                    slot.start, slot.len, slot.written
                                ))),
                            );
                        }
                    }
                }
                Err(err) => {
                    for w in &live_waiters {
                        complete_waiter(w, Err(clone_io_error(err)));
                    }
                }
            }
        }
        Ok(true)
    }

    /// Per-store cross-tile range coalescer shared by all clones of `WasmByteStore`.
    #[derive(Clone)]
    pub(crate) struct WasmRangeCoalescer {
        config: Rc<RefCell<CoalescerConfig>>,
        pending: Rc<RefCell<FxHashMap<BatchKey, Rc<RefCell<PendingBatch>>>>>,
        active_flights: Rc<RefCell<Vec<ActiveSpanFlight>>>,
        next_flight_id: Rc<Cell<u64>>,
        invalidation_seq: Rc<Cell<u64>>,
        range_cache: Rc<RefCell<CompressedRangeCache>>,
        concurrency_gate: Rc<SpanConcurrencyGate>,
    }

    impl Default for WasmRangeCoalescer {
        fn default() -> Self {
            Self {
                config: Rc::new(RefCell::new(CoalescerConfig::default())),
                pending: Rc::new(RefCell::new(FxHashMap::default())),
                active_flights: Rc::new(RefCell::new(Vec::new())),
                next_flight_id: Rc::new(Cell::new(1)),
                invalidation_seq: Rc::new(Cell::new(0)),
                range_cache: Rc::new(RefCell::new(CompressedRangeCache::default())),
                concurrency_gate: SpanConcurrencyGate::new(),
            }
        }
    }

    impl WasmRangeCoalescer {
        pub(crate) fn config(&self) -> CoalescerConfig {
            *self.config.borrow()
        }

        pub(crate) fn set_config(&self, cfg: CoalescerConfig) {
            *self.config.borrow_mut() = cfg;
        }

        pub(crate) fn range_cache(&self) -> &Rc<RefCell<CompressedRangeCache>> {
            &self.range_cache
        }

        pub(crate) async fn acquire_concurrency(
            &self,
            limit: Option<usize>,
        ) -> Option<SpanConcurrencyPermit> {
            self.concurrency_gate.acquire(limit, None).await
        }

        fn bump_invalidation_seq(&self) {
            self.invalidation_seq
                .set(self.invalidation_seq.get().wrapping_add(1));
        }

        /// Detach any unflushed pending batches and active flights for `uri` so subsequent
        /// enqueues cannot mix with pre-invalidation ranges or publish into a newer epoch (#3357).
        pub(crate) fn invalidate_uri(&self, uri: &str) {
            self.bump_invalidation_seq();
            self.pending.borrow_mut().retain(|k, _| k.uri != uri);
            self.active_flights
                .borrow_mut()
                .retain(|f| f.key.uri != uri);
            self.range_cache.borrow_mut().invalidate_uri(uri);
        }

        #[cfg(feature = "zarr")]
        pub(crate) fn detach_prefix(&self, match_fn: impl Fn(&str) -> bool) {
            self.bump_invalidation_seq();
            self.pending.borrow_mut().retain(|k, _| !match_fn(&k.uri));
            self.active_flights
                .borrow_mut()
                .retain(|f| !match_fn(&f.key.uri));
        }

        pub(crate) fn clear(&self) {
            self.bump_invalidation_seq();
            self.pending.borrow_mut().clear();
            self.active_flights.borrow_mut().clear();
            self.range_cache.borrow_mut().clear();
        }

        fn try_attach_active(
            &self,
            key: &BatchKey,
            offset: u64,
            len: u32,
            waiter: &Rc<RefCell<WaiterState>>,
        ) -> bool {
            let Some(req_end) = offset.checked_add(u64::from(len)) else {
                return false;
            };
            let active = self.active_flights.borrow();
            for entry in active.iter() {
                if entry.key != *key
                    || entry.flight.is_aborted()
                    || offset < entry.start
                    || req_end > entry.end
                    || entry.stream_pos.get() > offset
                {
                    continue;
                }
                let mut extra_opt = entry.extra_waiters.borrow_mut();
                if let Some(extra) = extra_opt.as_mut() {
                    entry.flight.add_waiter();
                    waiter.borrow_mut().attach_flight(Rc::clone(&entry.flight));
                    extra.push((
                        TileByteReq {
                            slot: 0,
                            offset,
                            len,
                        },
                        Rc::clone(waiter),
                    ));
                    return true;
                }
            }
            false
        }

        #[allow(clippy::too_many_arguments)]
        pub(crate) async fn fetch_range_with_concurrency<F>(
            &self,
            inner: FetchByteStore,
            uri: String,
            offset: u64,
            len: u64,
            validator: Option<RemoteValidator>,
            max_concurrency: Option<usize>,
            on_remote_bytes: F,
        ) -> Result<RangeResponse, IoError>
        where
            F: Fn(u64) + Clone + 'static,
        {
            if len > 0 && offset.checked_add(len).is_none() {
                return Err(IoError::Transport(format!(
                    "byte range overflow: offset={offset}, len={len}"
                )));
            }
            if let Some(hit) =
                self.range_cache
                    .borrow_mut()
                    .get(&uri, offset, len, validator.as_ref())
            {
                return Ok(hit);
            }

            let Ok(len_u32) = u32::try_from(len) else {
                struct AbortOnDrop(Option<JsValue>);
                impl Drop for AbortOnDrop {
                    fn drop(&mut self) {
                        if let Some(ac) = self.0.take()
                            && let Ok(abort_fn) =
                                js_sys::Reflect::get(&ac, &JsValue::from_str("abort"))
                            && let Ok(f) = abort_fn.dyn_into::<js_sys::Function>()
                        {
                            let _ = f.call0(&ac);
                        }
                    }
                }
                let _permit = self.concurrency_gate.acquire(max_concurrency, None).await;
                let (ac, sig) = match create_abort_controller() {
                    Some((a, s)) => (Some(a), Some(s)),
                    None => (None, None),
                };
                let mut abort_guard = AbortOnDrop(ac);
                let rr = inner
                    .get_range_validated_with_signal(
                        &uri,
                        offset,
                        len,
                        validator.as_ref(),
                        sig.as_ref(),
                    )
                    .await?;
                abort_guard.0 = None;
                let fetched = rr.bytes.len() as u64;
                if fetched > 0 {
                    on_remote_bytes(fetched);
                }
                return Ok(rr);
            };
            let cfg = self.config();
            let key = BatchKey::new(&uri, validator.as_ref());
            let waiter = Rc::new(RefCell::new(WaiterState::new()));

            if self.try_attach_active(&key, offset, len_u32, &waiter) {
                return WaiterFuture { state: waiter }.await;
            }

            let (batch_rc, is_new, should_early_flush) = {
                let mut map = self.pending.borrow_mut();
                let batch = map.entry(key.clone()).or_insert_with(|| {
                    Rc::new(RefCell::new(PendingBatch::new(self.invalidation_seq.get())))
                });
                let mut pending = batch.borrow_mut();
                let is_new = pending.items.is_empty();
                let range = QueuedRange {
                    offset,
                    len: len_u32,
                    waiter: Rc::clone(&waiter),
                };
                let early = pending.push(range, max_concurrency, &cfg);
                (Rc::clone(batch), is_new, early)
            };

            if should_early_flush {
                self.flush_batch(key, batch_rc, inner, cfg, on_remote_bytes);
            } else if is_new {
                let coalescer = self.clone();
                let window_ms = cfg.window_ms;
                spawn_local(async move {
                    sleep_ms(window_ms).await;
                    coalescer.flush_batch(key, batch_rc, inner, cfg, on_remote_bytes);
                });
            }

            WaiterFuture { state: waiter }.await
        }

        fn flush_batch<F>(
            &self,
            key: BatchKey,
            batch_rc: Rc<RefCell<PendingBatch>>,
            inner: FetchByteStore,
            cfg: CoalescerConfig,
            on_remote_bytes: F,
        ) where
            F: Fn(u64) + Clone + 'static,
        {
            let (items, enqueued_seq, batch_max_concurrency) = {
                let mut map = self.pending.borrow_mut();
                if map.get(&key).is_some_and(|cur| Rc::ptr_eq(cur, &batch_rc)) {
                    map.remove(&key);
                }
                let mut batch = batch_rc.borrow_mut();
                if batch.flushed {
                    return;
                }
                batch.flushed = true;
                (
                    std::mem::take(&mut batch.items),
                    batch.enqueued_seq,
                    batch.max_concurrency,
                )
            };
            // Pre-dispatch pruning (#1393 / #1385): drop any caller that canceled before flush!
            let items: Vec<QueuedRange> = items
                .into_iter()
                .filter(|q| !q.waiter.borrow().is_cancelled())
                .collect();
            if items.is_empty() {
                return;
            }

            let batch_still_current = enqueued_seq == self.invalidation_seq.get();
            let reqs: Vec<TileByteReq> = items
                .iter()
                .enumerate()
                .map(|(slot, q)| TileByteReq {
                    slot,
                    offset: q.offset,
                    len: q.len,
                })
                .collect();
            let spans = coalesce_ranges(reqs, cfg.max_gap_bytes, cfg.max_span_bytes);
            let waiters: Vec<Rc<RefCell<WaiterState>>> =
                items.into_iter().map(|q| q.waiter).collect();
            let validator = key.validator();

            for span in spans {
                let mut span_waiters: Vec<(TileByteReq, Rc<RefCell<WaiterState>>)> = span
                    .items
                    .into_iter()
                    .map(|req| {
                        let w = Rc::clone(&waiters[req.slot]);
                        (req, w)
                    })
                    .collect();
                let inner_c = inner.clone();
                let uri_c = key.uri.clone();
                let val_c = validator.clone();
                let on_bytes_c = on_remote_bytes.clone();
                let range_cache_c = Rc::clone(&self.range_cache);
                let gate_c = Rc::clone(&self.concurrency_gate);
                let active_flights_c = Rc::clone(&self.active_flights);
                // Mint a distinct monotonic fetch handle per independent wire GET (so an earlier
                // span can never roll back a newer span's ETag in `range_cache`), and omit cache
                // publication altogether if this batch was detached by an invalidation (#3357).
                let fetch_handle_c =
                    batch_still_current.then(|| range_cache_c.borrow_mut().begin_fetch(&uri_c));
                let span_start = span.start;
                let span_len = span.end.saturating_sub(span.start);
                let use_streaming = cfg.streaming;

                let (ac, sig) = match create_abort_controller() {
                    Some((a, s)) => (Some(a), Some(s)),
                    None => (None, None),
                };
                let flight = SpanFlight::new(span_waiters.len(), ac);
                for (_, w) in &span_waiters {
                    w.borrow_mut().attach_flight(Rc::clone(&flight));
                }
                let extra_waiters: ExtraWaiterList = Rc::new(RefCell::new(Some(Vec::new())));
                let stream_pos_cell = Rc::new(Cell::new(span_start));
                let flight_id = self.next_flight_id.get();
                self.next_flight_id.set(flight_id.wrapping_add(1));
                if batch_still_current {
                    self.active_flights.borrow_mut().push(ActiveSpanFlight {
                        id: flight_id,
                        key: key.clone(),
                        start: span_start,
                        end: span.end,
                        stream_pos: Rc::clone(&stream_pos_cell),
                        flight: Rc::clone(&flight),
                        extra_waiters: Rc::clone(&extra_waiters),
                    });
                }

                struct ActiveFlightCleanup {
                    flights: Rc<RefCell<Vec<ActiveSpanFlight>>>,
                    id: u64,
                }
                impl Drop for ActiveFlightCleanup {
                    fn drop(&mut self) {
                        self.flights.borrow_mut().retain(|f| f.id != self.id);
                    }
                }

                spawn_local(async move {
                    let _cleanup = ActiveFlightCleanup {
                        flights: active_flights_c,
                        id: flight_id,
                    };
                    let Some(_permit) = gate_c.acquire(batch_max_concurrency, Some(&flight)).await
                    else {
                        return;
                    };
                    if flight.is_aborted() {
                        return;
                    }
                    if use_streaming {
                        match try_stream_merged_span(
                            &inner_c,
                            &uri_c,
                            span_start,
                            span_len,
                            val_c.as_ref(),
                            &mut span_waiters,
                            &extra_waiters,
                            &stream_pos_cell,
                            &flight,
                            sig.as_ref(),
                            &range_cache_c,
                            fetch_handle_c.as_ref(),
                            &on_bytes_c,
                        )
                        .await
                        {
                            Ok(true) => return,
                            Ok(false) => {} // fall through to standard FetchByteStore
                            Err(err) => {
                                if let Some(extra) = extra_waiters.borrow_mut().take() {
                                    span_waiters.extend(extra);
                                }
                                let last_idx = span_waiters.len().saturating_sub(1);
                                let mut err_opt = Some(err);
                                for (idx, (_req, w)) in span_waiters.into_iter().enumerate() {
                                    let e = if idx == last_idx {
                                        err_opt.take().unwrap_or_else(|| {
                                            IoError::Transport("coalesced span fetch failed".into())
                                        })
                                    } else if let Some(ref orig) = err_opt {
                                        clone_io_error(orig)
                                    } else {
                                        IoError::Transport("coalesced span fetch failed".into())
                                    };
                                    complete_waiter(&w, Err(e));
                                }
                                return;
                            }
                        }
                    }

                    if flight.is_aborted() {
                        return;
                    }
                    let fetch_res = inner_c
                        .get_range_validated_with_signal(
                            &uri_c,
                            span_start,
                            span_len,
                            val_c.as_ref(),
                            sig.as_ref(),
                        )
                        .await;
                    if let Some(extra) = extra_waiters.borrow_mut().take() {
                        span_waiters.extend(extra);
                    }
                    if flight.is_aborted() {
                        return;
                    }
                    match fetch_res {
                        Ok(rr) => {
                            finish_buffered_span(
                                &uri_c,
                                span_start,
                                span_len,
                                &rr,
                                &span_waiters,
                                &range_cache_c,
                                fetch_handle_c.as_ref(),
                                &on_bytes_c,
                            );
                        }
                        Err(err) => {
                            let last_idx = span_waiters.len().saturating_sub(1);
                            let mut err_opt = Some(err);
                            for (idx, (_req, w)) in span_waiters.into_iter().enumerate() {
                                let e = if idx == last_idx {
                                    err_opt.take().unwrap_or_else(|| {
                                        IoError::Transport("coalesced span fetch failed".into())
                                    })
                                } else if let Some(ref orig) = err_opt {
                                    clone_io_error(orig)
                                } else {
                                    IoError::Transport("coalesced span fetch failed".into())
                                };
                                complete_waiter(&w, Err(e));
                            }
                        }
                    }
                });
            }
        }
    }
}

/// Slice a single requested `[offset..offset+len]` sub-range out of a fetched coalesced span,
/// enforcing `total_size` truncation checks when known and treating short reads as clean EOF when
/// `total_size` is unknown.
#[cfg(target_arch = "wasm32")]
pub(crate) use wasm_impl::clone_io_error;

#[cfg(target_arch = "wasm32")]
pub(crate) fn slice_coalesced_range(
    span_start: u64,
    bytes: &bytes::Bytes,
    total_size: Option<u64>,
    offset: u64,
    len: u32,
) -> Result<bytes::Bytes, cogzilla_tiler::IoError> {
    let rel_start = usize::try_from(offset.saturating_sub(span_start)).unwrap_or(usize::MAX);
    let expected_len = total_size.map_or(u64::from(len), |t| {
        u64::from(len).min(t.saturating_sub(offset))
    }) as usize;
    let rel_end = rel_start.saturating_add(expected_len);
    if expected_len == 0 {
        Ok(bytes::Bytes::new())
    } else if rel_start <= bytes.len() && rel_end <= bytes.len() {
        Ok(bytes.slice(rel_start..rel_end))
    } else if total_size.is_none() {
        // Unknown total length (no Content-Range or /*): treat clean short read as EOF.
        let s = rel_start.min(bytes.len());
        Ok(bytes.slice(s..bytes.len()))
    } else {
        let received = bytes.len().saturating_sub(rel_start);
        Err(cogzilla_tiler::IoError::Transport(format!(
            "truncated coalesced range at offset {offset}: expected {expected_len}, received {received}"
        )))
    }
}

#[cfg(test)]
mod tests;
