//! Cross-tile byte-range coalescer for single-threaded `wasm32` (`#1392`, `#1384`, `#1394`).
//!
//! Batches concurrent `ByteStore::get_range_validated` misses targeting the same `(uri, validator)`
//! across neighboring viewport tiles, merges overlapping/adjacent (or gap-bounded) spans with
//! `cogzilla_io::byte_store::coalesce_ranges`, dispatches one `fetch()` per merged span, and
//! slices each caller's exact sub-range without altering block/chunk cache keys.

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
    /// When `true` (default), flush on the next microtask (`0 ms`) whenever `<= 1` tile render is
    /// in flight (zero timer wait on metadata opens and single-tile loads), and wait up to
    /// `window_ms` via `setTimeout` when `> 1` renders are concurrently in flight (catching
    /// staggered `postMessage` viewport bursts in Web Workers).
    pub adaptive_window: bool,
    /// Batching window in milliseconds when waiting for concurrent ranges:
    /// - `0`: always flush on the next microtask turn.
    /// - `> 0`: wait up to `window_ms` via `setTimeout` (when `adaptive_window` is `false` or
    ///   multiple renders are in flight), flushing early if `early_flush_items` or
    ///   `early_flush_bytes` is reached.
    pub window_ms: u32,
    /// Maximum unrequested gap (bytes) bridged between two queued ranges.
    pub max_gap_bytes: u64,
    /// Maximum merged span length (bytes).
    pub max_span_bytes: u64,
    /// Trigger an immediate flush when a batch reaches this many queued ranges.
    pub early_flush_items: usize,
    /// Trigger an immediate flush when a batch reaches this many queued bytes.
    pub early_flush_bytes: u64,
}

impl Default for CoalescerConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            adaptive_window: true,
            window_ms: 1,
            // Matches `cogzilla_io::store::DEFAULT_RANGE_GAP_KB` (32 KiB): bridges COG
            // inter-tile alignment/leader padding (4B..32KiB) with 0% measured byte
            // amplification across dense/sparse COGs and sharded Zarr v3 while capping
            // worst-case bridged gap bytes at 32 KiB for browser/mobile links.
            max_gap_bytes: 32 * 1024,
            max_span_bytes: 2 * 1024 * 1024,
            early_flush_items: 32,
            early_flush_bytes: 2 * 1024 * 1024,
        }
    }
}

/// Resolve the effective batching window (ms) given `cfg` and the number of in-flight renders.
#[inline]
pub fn effective_window_ms(cfg: CoalescerConfig, active_renders: u32) -> u32 {
    if !cfg.enabled || cfg.window_ms == 0 {
        return 0;
    }
    if cfg.adaptive_window && active_renders <= 1 {
        0
    } else {
        cfg.window_ms
    }
}

#[cfg(target_arch = "wasm32")]
pub(crate) mod wasm_impl {
    use super::*;
    use bytes::Bytes;
    use cogzilla_tiler::{
        ByteStore, FetchByteStore, IoError, RangeResponse, RemoteValidator, TileByteReq,
        coalesce_ranges,
    };
    use rustc_hash::FxHashMap;
    use wasm_bindgen::JsCast;
    use wasm_bindgen::JsValue;
    use wasm_bindgen::closure::Closure;
    use wasm_bindgen_futures::{JsFuture, spawn_local};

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

    struct WaiterState {
        result: Option<Result<RangeResponse, IoError>>,
        waker: Option<Waker>,
    }

    struct WaiterFuture {
        state: Rc<RefCell<WaiterState>>,
    }

    impl Future for WaiterFuture {
        type Output = Result<RangeResponse, IoError>;

        fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
            let mut st = self.state.borrow_mut();
            if let Some(res) = st.result.take() {
                Poll::Ready(res)
            } else {
                st.waker = Some(cx.waker().clone());
                Poll::Pending
            }
        }
    }

    fn complete_waiter(waiter: &Rc<RefCell<WaiterState>>, res: Result<RangeResponse, IoError>) {
        let waker = {
            let mut st = waiter.borrow_mut();
            st.result = Some(res);
            st.waker.take()
        };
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

    /// Yield one microtask turn so all synchronous enqueues in the current JS tick land in the batch.
    async fn yield_microtask() {
        let p = js_sys::Promise::resolve(&JsValue::UNDEFINED);
        let _ = JsFuture::from(p).await;
    }

    /// Sleep `ms` milliseconds via `globalThis.setTimeout` (falls back to microtask if unavailable).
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

    /// RAII guard tracking an in-flight tile render so the adaptive coalescer flushes on the
    /// microtask (`0 ms`) when `<= 1` render is active and waits up to `window_ms` when multiple
    /// renders are concurrently in flight.
    pub struct RenderFlightGuard {
        active_renders: Rc<Cell<u32>>,
    }

    impl Drop for RenderFlightGuard {
        fn drop(&mut self) {
            let cur = self.active_renders.get();
            self.active_renders.set(cur.saturating_sub(1));
        }
    }

    /// Per-store cross-tile range coalescer shared by all clones of `WasmByteStore`.
    #[derive(Clone)]
    pub(crate) struct WasmRangeCoalescer {
        config: Rc<RefCell<CoalescerConfig>>,
        pending: Rc<RefCell<FxHashMap<BatchKey, Rc<RefCell<PendingBatch>>>>>,
        active_renders: Rc<Cell<u32>>,
    }

    impl Default for WasmRangeCoalescer {
        fn default() -> Self {
            Self {
                config: Rc::new(RefCell::new(CoalescerConfig::default())),
                pending: Rc::new(RefCell::new(FxHashMap::default())),
                active_renders: Rc::new(Cell::new(0)),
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

        pub(crate) fn enter_render(&self) -> RenderFlightGuard {
            let cur = self.active_renders.get();
            self.active_renders.set(cur.saturating_add(1));
            RenderFlightGuard {
                active_renders: Rc::clone(&self.active_renders),
            }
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
            let Ok(len_u32) = u32::try_from(len) else {
                let rr = inner
                    .get_range_validated(&uri, offset, len, validator.as_ref())
                    .await?;
                let fetched = rr.bytes.len() as u64;
                if fetched > 0 {
                    on_remote_bytes(fetched);
                }
                return Ok(rr);
            };
            let cfg = self.config();
            let key = BatchKey::new(&uri, validator.as_ref());
            let waiter = Rc::new(RefCell::new(WaiterState {
                result: None,
                waker: None,
            }));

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
                let window_ms = effective_window_ms(cfg, self.active_renders.get());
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
                let span_start = span.start;
                let span_len = span.end.saturating_sub(span.start);

                spawn_local(async move {
                    let fetch_res = inner_c
                        .get_range_validated(&uri_c, span_start, span_len, val_c.as_ref())
                        .await;
                    match fetch_res {
                        Ok(rr) => {
                            let fetched = rr.bytes.len() as u64;
                            if fetched > 0 {
                                on_bytes_c(fetched);
                            }
                            for (req, w) in span_waiters {
                                let rel_start =
                                    usize::try_from(req.offset.saturating_sub(span_start))
                                        .unwrap_or(usize::MAX);
                                let rel_end = rel_start.saturating_add(req.len as usize);
                                let slice = if rel_start <= rr.bytes.len()
                                    && rel_end <= rr.bytes.len()
                                {
                                    rr.bytes.slice(rel_start..rel_end)
                                } else if rel_start < rr.bytes.len() {
                                    rr.bytes.slice(rel_start..rr.bytes.len())
                                } else {
                                    Bytes::new()
                                };
                                complete_waiter(
                                    &w,
                                    Ok(RangeResponse {
                                        bytes: slice,
                                        etag: rr.etag.clone(),
                                        last_modified: rr.last_modified.clone(),
                                        total_size: rr.total_size,
                                    }),
                                );
                            }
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
    use super::{CoalescerConfig, effective_window_ms};
    use cogzilla_tiler::{TileByteReq, coalesce_ranges};

    #[test]
    fn default_config_uses_adaptive_1ms_and_32k_gap_coalescing() {
        let cfg = CoalescerConfig::default();
        assert!(cfg.enabled);
        assert!(cfg.adaptive_window);
        assert_eq!(cfg.window_ms, 1);
        assert_eq!(cfg.max_gap_bytes, 32 * 1024);
        assert_eq!(cfg.max_span_bytes, 2 * 1024 * 1024);
        assert!(cfg.early_flush_items >= 16);
        assert!(cfg.early_flush_bytes >= cfg.max_span_bytes);

        // Adaptive: 0ms on metadata opens (0 renders) and single-tile loads (1 render);
        // 1ms when >= 2 renders are concurrently in flight.
        assert_eq!(effective_window_ms(cfg, 0), 0);
        assert_eq!(effective_window_ms(cfg, 1), 0);
        assert_eq!(effective_window_ms(cfg, 2), 1);
        assert_eq!(effective_window_ms(cfg, 16), 1);

        // Non-adaptive fixed 1ms uses 1ms even for single-tile loads
        let mut fixed = cfg;
        fixed.adaptive_window = false;
        assert_eq!(effective_window_ms(fixed, 0), 1);
        assert_eq!(effective_window_ms(fixed, 1), 1);
        assert_eq!(effective_window_ms(fixed, 2), 1);

        // Disabled always returns 0
        let mut disabled = cfg;
        disabled.enabled = false;
        assert_eq!(effective_window_ms(disabled, 8), 0);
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
        // Zero-gap mode splits at the 1-byte gap
        let zero_spans = coalesce_ranges(reqs.clone(), 0, 2 * 1024 * 1024);
        assert_eq!(zero_spans.len(), 3);
        assert_eq!((zero_spans[0].start, zero_spans[0].end), (1000, 2000));
        assert_eq!((zero_spans[1].start, zero_spans[1].end), (2001, 2101));
        assert_eq!((zero_spans[2].start, zero_spans[2].end), (50_000, 50_100));

        // Default 32 KiB gap bridges the 1-byte gap but splits the >32 KiB gap
        let cfg = CoalescerConfig::default();
        let default_spans = coalesce_ranges(reqs, cfg.max_gap_bytes, cfg.max_span_bytes);
        assert_eq!(default_spans.len(), 2);
        assert_eq!((default_spans[0].start, default_spans[0].end), (1000, 2101));
        assert_eq!(default_spans[0].items.len(), 4);
        assert_eq!((default_spans[1].start, default_spans[1].end), (50_000, 50_100));
    }
}
