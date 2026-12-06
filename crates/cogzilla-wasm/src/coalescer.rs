//! Cross-tile byte-range coalescer for single-threaded `wasm32` (`#1392`, `#1384`, `#1394`,
//! `#1402`, `#1385`, `#1393`).
//!
//! Batches concurrent `ByteStore::get_range_validated` misses targeting the same `(uri, validator)`
//! across neighboring viewport tiles, prunes canceled callers before dispatch, merges
//! overlapping/adjacent/gap-bounded spans with `cogzilla_io::coalesce_ranges`, streams `206`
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
            // Matches `cogzilla_io::store::DEFAULT_RANGE_GAP_KB` (32 KiB): bridges COG
            // inter-tile alignment/leader padding (4B..32KiB) with 0% measured byte
            // amplification across dense/sparse COGs and sharded Zarr v3 while capping
            // worst-case bridged gap bytes at 32 KiB for browser/mobile links.
            max_gap_bytes: 32 * 1024,
            max_span_bytes: 2 * 1024 * 1024,
            early_flush_items: 32,
            early_flush_bytes: 2 * 1024 * 1024,
            streaming: true,
        }
    }
}

#[cfg(target_arch = "wasm32")]
pub(crate) mod wasm_impl {
    use super::*;
    use bytes::Bytes;
    use cogzilla_tiler::{
        FetchByteStore, IoError, RangeResponse, RemoteValidator, TileByteReq, coalesce_ranges,
    };
    use rustc_hash::FxHashMap;
    use wasm_bindgen::JsCast;
    use wasm_bindgen::JsValue;
    use wasm_bindgen::closure::Closure;
    use wasm_bindgen_futures::{JsFuture, spawn_local};

    use crate::range_cache::CompressedRangeCache;

    fn clone_io_error(err: &IoError) -> IoError {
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
    }

    impl SpanFlight {
        fn new(live_waiters: usize, abort_controller: Option<JsValue>) -> Rc<Self> {
            Rc::new(Self {
                live_waiters: Cell::new(live_waiters),
                aborted: Cell::new(false),
                abort_controller,
            })
        }

        fn release_one(&self, cancelled: bool) {
            let prev = self.live_waiters.get();
            if prev == 0 {
                return;
            }
            let next = prev - 1;
            self.live_waiters.set(next);
            if next == 0
                && cancelled
                && !self.aborted.replace(true)
                && let Some(ref ac) = self.abort_controller
            {
                abort_controller(ac);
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
            Self::Pending { waker: None, flight: None }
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
        fn finish_pending(&mut self, next: Self) -> Option<(Option<Waker>, Option<Rc<SpanFlight>>)> {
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
        flushed: bool,
    }

    async fn yield_microtask() {
        let p = js_sys::Promise::resolve(&JsValue::UNDEFINED);
        let _ = JsFuture::from(p).await;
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
        fetch_epoch: u64,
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
            if fetched >= expected_span_len {
                range_cache
                    .borrow_mut()
                    .insert_for_fetch(uri, span_start, rr, fetch_epoch);
            }
        }
        for (req, w) in span_waiters {
            let rel_start =
                usize::try_from(req.offset.saturating_sub(span_start)).unwrap_or(usize::MAX);
            let expected_len = rr.total_size.map_or(u64::from(req.len), |t| {
                u64::from(req.len).min(t.saturating_sub(req.offset))
            }) as usize;
            let rel_end = rel_start.saturating_add(expected_len);
            if expected_len == 0 {
                complete_waiter(
                    w,
                    Ok(RangeResponse {
                        bytes: Bytes::new(),
                        etag: rr.etag.clone(),
                        last_modified: rr.last_modified.clone(),
                        total_size: rr.total_size,
                    }),
                );
            } else if rel_start <= rr.bytes.len() && rel_end <= rr.bytes.len() {
                let slice = rr.bytes.slice(rel_start..rel_end);
                complete_waiter(
                    w,
                    Ok(RangeResponse {
                        bytes: slice,
                        etag: rr.etag.clone(),
                        last_modified: rr.last_modified.clone(),
                        total_size: rr.total_size,
                    }),
                );
            } else if rr.total_size.is_none() {
                // Unknown total length (no Content-Range or /*): treat clean short read as EOF.
                let s = rel_start.min(rr.bytes.len());
                complete_waiter(
                    w,
                    Ok(RangeResponse {
                        bytes: rr.bytes.slice(s..rr.bytes.len()),
                        etag: rr.etag.clone(),
                        last_modified: rr.last_modified.clone(),
                        total_size: rr.total_size,
                    }),
                );
            } else {
                let received = rr.bytes.len().saturating_sub(rel_start);
                complete_waiter(
                    w,
                    Err(IoError::Transport(format!(
                        "truncated coalesced range at offset {}: expected {}, received {}",
                        req.offset, expected_len, received
                    ))),
                );
            }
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
        span_waiters: &[(TileByteReq, Rc<RefCell<WaiterState>>)],
        flight: &Rc<SpanFlight>,
        signal: Option<&JsValue>,
        range_cache: &Rc<RefCell<CompressedRangeCache>>,
        fetch_epoch: u64,
        on_remote_bytes: &F,
    ) -> Result<bool, IoError>
    where
        F: Fn(u64),
    {
        if flight.is_aborted() || span_len == 0 {
            return Ok(true);
        }
        let global = js_sys::global();
        let Ok(fetch_fn) = js_sys::Reflect::get(&global, &JsValue::from_str("fetch"))
            .and_then(|v| v.dyn_into::<js_sys::Function>())
        else {
            return Ok(false);
        };

        let init = js_sys::Object::new();
        let _ = js_sys::Reflect::set(&init, &JsValue::from_str("method"), &JsValue::from_str("GET"));
        let _ = js_sys::Reflect::set(&init, &JsValue::from_str("mode"), &JsValue::from_str("cors"));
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
            .call2(&global, &JsValue::from_str(uri), &init)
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

        let resp_headers = js_sys::Reflect::get(&resp_val, &JsValue::from_str("headers"))
            .unwrap_or(JsValue::NULL);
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
        let total_size = match cogzilla_tiler::classify_read(&spec, &hdrs.as_head()) {
            Ok(cogzilla_tiler::ReadDecision::Partial { total }) => total,
            Ok(cogzilla_tiler::ReadDecision::Full) => {
                // Valid 200 OK (offset 0, bounded): fall back to FetchByteStore for bounded 200 buffering.
                cancel_resp_body();
                return Ok(false);
            }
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
        let etag = hdrs.etag;
        let last_modified = hdrs.last_modified;

        let body = js_sys::Reflect::get(&resp_val, &JsValue::from_str("body"))
            .unwrap_or(JsValue::NULL);
        let reader_opt = if !body.is_null() && !body.is_undefined() {
            js_sys::Reflect::get(&body, &JsValue::from_str("getReader"))
                .ok()
                .and_then(|v| v.dyn_into::<js_sys::Function>().ok())
                .and_then(|get_reader| get_reader.call0(&body).ok())
                .and_then(|reader| {
                    let read_fn = js_sys::Reflect::get(&reader, &JsValue::from_str("read"))
                        .ok()?
                        .dyn_into::<js_sys::Function>()
                        .ok()?;
                    Some((reader, read_fn))
                })
        } else {
            None
        };
        let Some((reader, read_fn)) = reader_opt else {
            // Reuse the already-fetched 206 `Response` via `arrayBuffer()` instead of issuing a
            // duplicate GET through `FetchByteStore`.
            if let Ok(ab_fn) = js_sys::Reflect::get(&resp_val, &JsValue::from_str("arrayBuffer"))
                .and_then(|v| v.dyn_into::<js_sys::Function>())
                && let Ok(p) = ab_fn.call0(&resp_val)
                && let Ok(promise) = p.dyn_into::<js_sys::Promise>()
            {
                let ab = JsFuture::from(promise)
                    .await
                    .map_err(|e| IoError::Transport(format!("Response.arrayBuffer() failed: {e:?}")))?;
                if flight.is_aborted() {
                    return Ok(true);
                }
                let u8arr = js_sys::Uint8Array::new(&ab);
                let mut vec = vec![0u8; u8arr.length() as usize];
                u8arr.copy_to(&mut vec);
                let rr = RangeResponse {
                    bytes: Bytes::from(vec),
                    etag,
                    last_modified,
                    total_size,
                };
                finish_buffered_span(
                    uri,
                    span_start,
                    span_len,
                    &rr,
                    span_waiters,
                    range_cache,
                    fetch_epoch,
                    on_remote_bytes,
                );
                return Ok(true);
            }
            return Ok(false);
        };
        let cancel_fn = js_sys::Reflect::get(&reader, &JsValue::from_str("cancel"))
            .ok()
            .and_then(|v| v.dyn_into::<js_sys::Function>().ok());
        let release_fn = js_sys::Reflect::get(&reader, &JsValue::from_str("releaseLock"))
            .ok()
            .and_then(|v| v.dyn_into::<js_sys::Function>().ok());

        struct ReaderLockGuard {
            reader: JsValue,
            release_fn: Option<js_sys::Function>,
        }
        impl Drop for ReaderLockGuard {
            fn drop(&mut self) {
                if let Some(release) = self.release_fn.take() {
                    let _ = release.call0(&self.reader);
                }
            }
        }
        let _lock_guard = ReaderLockGuard {
            reader: reader.clone(),
            release_fn,
        };

        struct StreamSlot {
            start: u64,
            end: u64,
            len: usize,
            buf: Option<Vec<u8>>,
            written: usize,
            done: bool,
            waiter: Rc<RefCell<WaiterState>>,
        }

        let mut slots: Vec<StreamSlot> = Vec::with_capacity(span_waiters.len());
        for (req, w) in span_waiters {
            if w.borrow().is_cancelled() {
                continue;
            }
            let expected_len = total_size.map_or(u64::from(req.len), |t| {
                u64::from(req.len).min(t.saturating_sub(req.offset))
            }) as usize;
            if expected_len == 0 {
                complete_waiter(
                    w,
                    Ok(RangeResponse {
                        bytes: Bytes::new(),
                        etag: etag.clone(),
                        last_modified: last_modified.clone(),
                        total_size,
                    }),
                );
                continue;
            }
            slots.push(StreamSlot {
                start: req.offset,
                end: req.offset.saturating_add(expected_len as u64),
                len: expected_len,
                buf: None,
                written: 0,
                done: false,
                waiter: Rc::clone(w),
            });
        }
        slots.sort_by_key(|s| s.start);

        let mut active = slots.len();
        let mut stream_pos = span_start;
        let mut total_bytes_read: u64 = 0;
        let mut clean_eof = false;

        loop {
            if active == 0 || flight.is_aborted() {
                // CSP-safe fire-and-forget reader.cancel(): never blocks on an idle cloned
                // Response sibling and never invokes `new Function()` (#1665).
                if let Some(ref cancel) = cancel_fn
                    && let Ok(p) = cancel.call0(&reader)
                    && let Ok(promise) = p.dyn_into::<js_sys::Promise>()
                {
                    spawn_local(async move {
                        let _ = JsFuture::from(promise).await;
                    });
                }
                break;
            }
            let read_promise = read_fn
                .call0(&reader)
                .map_err(|e| IoError::Transport(format!("ReadableStream.read() failed: {e:?}")))?
                .dyn_into::<js_sys::Promise>()
                .map_err(|_| IoError::Transport("ReadableStream.read() returned non-Promise".into()))?;
            let chunk_obj = JsFuture::from(read_promise)
                .await
                .map_err(|e| IoError::Transport(format!("ReadableStream.read() rejected: {e:?}")))?;
            let done = js_sys::Reflect::get(&chunk_obj, &JsValue::from_str("done"))
                .ok()
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            if done {
                clean_eof = true;
                break;
            }
            let val = js_sys::Reflect::get(&chunk_obj, &JsValue::from_str("value"))
                .unwrap_or(JsValue::UNDEFINED);
            if val.is_null() || val.is_undefined() {
                continue;
            }
            let u8arr = js_sys::Uint8Array::new(&val);
            let chunk_len = u8arr.length() as usize;
            if chunk_len == 0 {
                continue;
            }
            let mut chunk_buf = vec![0u8; chunk_len];
            u8arr.copy_to(&mut chunk_buf);

            let chunk_start = stream_pos;
            let chunk_end = stream_pos.saturating_add(chunk_len as u64);
            stream_pos = chunk_end;
            total_bytes_read = total_bytes_read.saturating_add(chunk_len as u64);

            for slot in &mut slots {
                if slot.done {
                    continue;
                }
                if slot.waiter.borrow().is_cancelled() {
                    slot.done = true;
                    slot.buf = None;
                    active = active.saturating_sub(1);
                    continue;
                }
                if slot.start >= chunk_end {
                    break;
                }
                if slot.end <= chunk_start {
                    continue;
                }
                let copy_start = slot.start.max(chunk_start);
                let copy_end = slot.end.min(chunk_end);
                let copy_len = usize::try_from(copy_end.saturating_sub(copy_start)).unwrap_or(0);
                if copy_len == 0 {
                    continue;
                }
                let buf = slot.buf.get_or_insert_with(|| vec![0u8; slot.len]);
                let src_off = usize::try_from(copy_start - chunk_start).unwrap_or(0);
                let dst_off = usize::try_from(copy_start - slot.start).unwrap_or(0);
                if src_off + copy_len <= chunk_buf.len() && dst_off + copy_len <= buf.len() {
                    buf[dst_off..dst_off + copy_len]
                        .copy_from_slice(&chunk_buf[src_off..src_off + copy_len]);
                    slot.written += copy_len;
                }
                if slot.written >= slot.len {
                    slot.done = true;
                    active = active.saturating_sub(1);
                    let completed_bytes = Bytes::from(slot.buf.take().unwrap_or_default());
                    let rr = RangeResponse {
                        bytes: completed_bytes,
                        etag: etag.clone(),
                        last_modified: last_modified.clone(),
                        total_size,
                    };
                    range_cache
                        .borrow_mut()
                        .insert_for_fetch(uri, slot.start, &rr, fetch_epoch);
                    complete_waiter(&slot.waiter, Ok(rr));
                }
            }
        }

        drop(_lock_guard);
        if total_bytes_read > 0 {
            on_remote_bytes(total_bytes_read);
        }

        // Handle remaining incomplete (non-cancelled) slots with the same EOF contract as the
        // buffered path: a clean EOF with unknown total length satisfies range probes, whereas a
        // known-length truncation or aborted stream fails with Transport.
        for slot in slots {
            if !slot.done && !slot.waiter.borrow().is_cancelled() {
                if clean_eof && total_size.is_none() {
                    let mut buf = slot.buf.unwrap_or_default();
                    buf.truncate(slot.written);
                    complete_waiter(
                        &slot.waiter,
                        Ok(RangeResponse {
                            bytes: Bytes::from(buf),
                            etag: etag.clone(),
                            last_modified: last_modified.clone(),
                            total_size,
                        }),
                    );
                } else {
                    complete_waiter(
                        &slot.waiter,
                        Err(IoError::Transport(format!(
                            "truncated coalesced range at offset {}: expected {}, received {}",
                            slot.start, slot.len, slot.written
                        ))),
                    );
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
        range_cache: Rc<RefCell<CompressedRangeCache>>,
    }

    impl Default for WasmRangeCoalescer {
        fn default() -> Self {
            Self {
                config: Rc::new(RefCell::new(CoalescerConfig::default())),
                pending: Rc::new(RefCell::new(FxHashMap::default())),
                range_cache: Rc::new(RefCell::new(CompressedRangeCache::default())),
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

        pub(crate) async fn fetch_range<F>(
            &self,
            inner: FetchByteStore,
            uri: String,
            offset: u64,
            len: u64,
            validator: Option<RemoteValidator>,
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
            if let Some(hit) = self
                .range_cache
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

            let (batch_rc, is_new, should_early_flush) = {
                let mut map = self.pending.borrow_mut();
                if let Some(existing) = map.get(&key).cloned() {
                    let mut b = existing.borrow_mut();
                    b.items.push(QueuedRange {
                        offset,
                        len: len_u32,
                        waiter: Rc::clone(&waiter),
                    });
                    b.queued_bytes = b.queued_bytes.saturating_add(len);
                    let early = b.items.len() >= cfg.early_flush_items
                        || b.queued_bytes >= cfg.early_flush_bytes;
                    drop(b);
                    (existing, false, early)
                } else {
                    let batch = Rc::new(RefCell::new(PendingBatch {
                        items: vec![QueuedRange {
                            offset,
                            len: len_u32,
                            waiter: Rc::clone(&waiter),
                        }],
                        queued_bytes: len,
                        flushed: false,
                    }));
                    let early = 1 >= cfg.early_flush_items || len >= cfg.early_flush_bytes;
                    map.insert(key.clone(), Rc::clone(&batch));
                    (batch, true, early)
                }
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
            let items = {
                let mut b = batch_rc.borrow_mut();
                if b.flushed {
                    return;
                }
                b.flushed = true;
                std::mem::take(&mut b.items)
            };
            {
                let mut map = self.pending.borrow_mut();
                if map
                    .get(&key)
                    .is_some_and(|cur| Rc::ptr_eq(cur, &batch_rc))
                {
                    map.remove(&key);
                }
            }
            // Pre-dispatch pruning (#1393 / #1385): drop any caller that canceled before flush!
            let items: Vec<QueuedRange> = items
                .into_iter()
                .filter(|q| !q.waiter.borrow().is_cancelled())
                .collect();
            if items.is_empty() {
                return;
            }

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
                let span_waiters: Vec<(TileByteReq, Rc<RefCell<WaiterState>>)> = span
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
                let fetch_epoch = range_cache_c.borrow_mut().begin_fetch();

                spawn_local(async move {
                    if use_streaming {
                        match try_stream_merged_span(
                            &inner_c,
                            &uri_c,
                            span_start,
                            span_len,
                            val_c.as_ref(),
                            &span_waiters,
                            &flight,
                            sig.as_ref(),
                            &range_cache_c,
                            fetch_epoch,
                            &on_bytes_c,
                        )
                        .await
                        {
                            Ok(true) => return,
                            Ok(false) => {} // fall through to standard FetchByteStore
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
                                fetch_epoch,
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

#[cfg(test)]
mod tests {
    use super::CoalescerConfig;
    use cogzilla_tiler::{
        TileByteReq, coalesce_ranges, parse_content_range_total_str,
        validate_content_range_headers,
    };

    #[test]
    fn default_config_uses_1ms_window_streaming_and_32k_gap_coalescing() {
        let cfg = CoalescerConfig::default();
        assert!(cfg.enabled);
        assert!(cfg.streaming);
        assert_eq!(cfg.window_ms, 1);
        assert_eq!(cfg.max_gap_bytes, 32 * 1024);
        assert_eq!(cfg.max_span_bytes, 2 * 1024 * 1024);
        assert!(cfg.early_flush_items >= 16);
        assert!(cfg.early_flush_bytes >= cfg.max_span_bytes);
    }

    #[test]
    fn custom_config_copy_and_equality() {
        let a = CoalescerConfig {
            enabled: false,
            window_ms: 0,
            max_gap_bytes: 0,
            max_span_bytes: 64 * 1024,
            early_flush_items: 4,
            early_flush_bytes: 64 * 1024,
            streaming: false,
        };
        let b = a;
        assert_eq!(a, b);
        assert_ne!(a, CoalescerConfig::default());
    }

    #[test]
    fn coalescing_empty_and_single_inputs() {
        assert!(coalesce_ranges(vec![], 32 * 1024, 2 * 1024 * 1024).is_empty());

        let single = coalesce_ranges(
            vec![TileByteReq {
                slot: 7,
                offset: 4096,
                len: 256,
            }],
            0,
            1024,
        );
        assert_eq!(single.len(), 1);
        assert_eq!((single[0].start, single[0].end), (4096, 4352));
        assert_eq!(single[0].items.len(), 1);
        assert_eq!(single[0].items[0].slot, 7);
    }

    #[test]
    fn coalescing_respects_gap_threshold_and_zero_gap_mode() {
        let reqs = vec![
            TileByteReq { slot: 0, offset: 1000, len: 500 },
            TileByteReq { slot: 1, offset: 1500, len: 500 }, // adjacent
            TileByteReq { slot: 2, offset: 1200, len: 400 }, // overlapping
            TileByteReq { slot: 3, offset: 2001, len: 100 }, // 1-byte gap
            TileByteReq { slot: 4, offset: 50_000, len: 100 }, // > 32 KiB gap
        ];
        let zero_spans = coalesce_ranges(reqs.clone(), 0, 2 * 1024 * 1024);
        assert_eq!(zero_spans.len(), 3);
        assert_eq!((zero_spans[0].start, zero_spans[0].end), (1000, 2000));
        assert_eq!((zero_spans[1].start, zero_spans[1].end), (2001, 2101));
        assert_eq!((zero_spans[2].start, zero_spans[2].end), (50_000, 50_100));

        let cfg = CoalescerConfig::default();
        let default_spans = coalesce_ranges(reqs, cfg.max_gap_bytes, cfg.max_span_bytes);
        assert_eq!(default_spans.len(), 2);
        assert_eq!((default_spans[0].start, default_spans[0].end), (1000, 2101));
        assert_eq!(default_spans[0].items.len(), 4);
        assert_eq!((default_spans[1].start, default_spans[1].end), (50_000, 50_100));
    }

    #[test]
    fn coalescing_gap_exact_boundary_merges_and_plus_one_splits() {
        let gap = 1024u64;
        let max_span = 100_000u64;

        let exact_gap = vec![
            TileByteReq { slot: 0, offset: 0, len: 100 },
            TileByteReq { slot: 1, offset: 100 + gap, len: 100 },
        ];
        let merged = coalesce_ranges(exact_gap, gap, max_span);
        assert_eq!(merged.len(), 1);
        assert_eq!((merged[0].start, merged[0].end), (0, 200 + gap));
        assert_eq!(merged[0].items.len(), 2);

        let over_gap = vec![
            TileByteReq { slot: 0, offset: 0, len: 100 },
            TileByteReq { slot: 1, offset: 100 + gap + 1, len: 100 },
        ];
        let split = coalesce_ranges(over_gap, gap, max_span);
        assert_eq!(split.len(), 2);
        assert_eq!((split[0].start, split[0].end), (0, 100));
        assert_eq!((split[1].start, split[1].end), (100 + gap + 1, 200 + gap + 1));
    }

    #[test]
    fn coalescing_max_span_cap_exact_boundary_and_chain_splitting() {
        // Exact max_span_bytes merges; +1 byte splits.
        let exact = coalesce_ranges(
            vec![
                TileByteReq { slot: 0, offset: 0, len: 500 },
                TileByteReq { slot: 1, offset: 500, len: 500 },
            ],
            1024,
            1000,
        );
        assert_eq!(exact.len(), 1);
        assert_eq!((exact[0].start, exact[0].end), (0, 1000));

        let over = coalesce_ranges(
            vec![
                TileByteReq { slot: 0, offset: 0, len: 500 },
                TileByteReq { slot: 1, offset: 500, len: 501 },
            ],
            1024,
            1000,
        );
        assert_eq!(over.len(), 2);
        assert_eq!((over[0].start, over[0].end), (0, 500));
        assert_eq!((over[1].start, over[1].end), (500, 1001));

        // Chain of 6 adjacent 400-byte ranges with max_span = 1000 -> 3 spans of 800 bytes each.
        let chain: Vec<TileByteReq> = (0..6u64)
            .map(|i| TileByteReq {
                slot: i as usize,
                offset: i * 400,
                len: 400,
            })
            .collect();
        let spans = coalesce_ranges(chain, 0, 1000);
        assert_eq!(spans.len(), 3);
        for span in &spans {
            assert!(span.end - span.start <= 1000);
            assert_eq!(span.items.len(), 2);
        }
        assert_eq!((spans[0].start, spans[0].end), (0, 800));
        assert_eq!((spans[1].start, spans[1].end), (800, 1600));
        assert_eq!((spans[2].start, spans[2].end), (1600, 2400));
    }

    #[test]
    fn coalescing_single_oversized_range_still_emits_span() {
        let spans = coalesce_ranges(
            vec![
                TileByteReq { slot: 0, offset: 0, len: 5000 },
                TileByteReq { slot: 1, offset: 5000, len: 100 },
            ],
            1024,
            1000,
        );
        assert_eq!(spans.len(), 2);
        assert_eq!((spans[0].start, spans[0].end), (0, 5000));
        assert_eq!((spans[1].start, spans[1].end), (5000, 5100));
    }

    #[test]
    fn coalescing_out_of_order_duplicates_and_contained_ranges_preserve_slots() {
        let reqs = vec![
            TileByteReq { slot: 3, offset: 2000, len: 200 },
            TileByteReq { slot: 1, offset: 100, len: 500 }, // outer: 100..600
            TileByteReq { slot: 4, offset: 2000, len: 200 }, // exact duplicate of slot 3
            TileByteReq { slot: 2, offset: 200, len: 100 }, // strictly contained in 100..600
            TileByteReq { slot: 0, offset: 50, len: 100 },  // partial overlap: 50..150
        ];
        let spans = coalesce_ranges(reqs, 0, 10_000);
        assert_eq!(spans.len(), 2);

        assert_eq!((spans[0].start, spans[0].end), (50, 600));
        let mut s0_slots: Vec<usize> = spans[0].items.iter().map(|i| i.slot).collect();
        s0_slots.sort_unstable();
        assert_eq!(s0_slots, vec![0, 1, 2]);

        assert_eq!((spans[1].start, spans[1].end), (2000, 2200));
        let mut s1_slots: Vec<usize> = spans[1].items.iter().map(|i| i.slot).collect();
        s1_slots.sort_unstable();
        assert_eq!(s1_slots, vec![3, 4]);
    }

    #[test]
    fn parse_content_range_total_handles_valid_wildcard_and_malformed_headers() {
        assert_eq!(parse_content_range_total_str("bytes 0-99/1000"), Some(1000));
        assert_eq!(
            parse_content_range_total_str("  bytes 100-199 / 9876543210  "),
            Some(9_876_543_210)
        );
        assert_eq!(parse_content_range_total_str("bytes 0-99/*"), None);
        assert_eq!(parse_content_range_total_str("bytes 0-99/ * "), None);
        assert_eq!(parse_content_range_total_str("bytes 0-99"), None);
        assert_eq!(parse_content_range_total_str("bytes 0-99/notanumber"), None);
        assert_eq!(parse_content_range_total_str(""), None);
    }

    #[test]
    fn content_range_starts_at_validates_prefix_case_and_offset() {
        assert!(validate_content_range_headers(None, Some("bytes 0-99/1000"), 0));
        assert!(validate_content_range_headers(
            None,
            Some("  bytes 4096-8191/65536  "),
            4096
        ));
        assert!(validate_content_range_headers(None, Some("BYTES 128-255/*"), 128));
        assert!(!validate_content_range_headers(None, Some("bytes 0-99/1000"), 1));
        assert!(!validate_content_range_headers(None, Some("items 0-99/1000"), 0));
        assert!(!validate_content_range_headers(None, Some("bytes */1000"), 0));
        assert!(!validate_content_range_headers(None, Some("bytes abc-99/1000"), 0));
        assert!(!validate_content_range_headers(None, Some(""), 0));
        assert!(!validate_content_range_headers(
            Some("multipart/byteranges; boundary=abc"),
            Some("bytes 0-99/1000"),
            0
        ));
    }

    #[test]
    fn coalescing_near_u64_max_does_not_wrap_or_panic_1665() {
        let spans = coalesce_ranges(
            vec![
                TileByteReq { slot: 0, offset: u64::MAX, len: 1 },
                TileByteReq { slot: 1, offset: u64::MAX - 10, len: 20 },
            ],
            32 * 1024,
            1024 * 1024,
        );
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].start, u64::MAX - 10);
        assert_eq!(spans[0].end, u64::MAX);
        assert_eq!(spans[0].items.len(), 2);
    }
}
