//! Browser/WASM [`ByteStore`] + [`CogBlockStore`] + [`ZarrByteStore`] implementation.
//!
//! - On `wasm32`: wraps `cogzilla_tiler::FetchByteStore` with single-flight `Promise` coalescing
//!   for concurrent MapLibre tile fetches, a `local://` in-memory drag-and-drop overlay, and
//!   telemetry counters (`cache_hits`, `cache_misses`, `remote_bytes_fetched`).
//! - On native host targets (unit/parity tests): wraps [`cogzilla_tiler::MemoryByteStore`] with the
//!   same `local://` overlay and telemetry surface.

use rustc_hash::FxHashMap;
use std::future::Future;

use bytes::Bytes;
#[cfg(target_arch = "wasm32")]
use cogzilla_tiler::RemoteValidator;
use cogzilla_tiler::{ByteStore, CogBlockStore, IoError, MaybeSend, RangeResponse, ZarrByteStore};

use crate::coalescer::CoalescerConfig;

/// Telemetry snapshot from [`WasmByteStore`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StoreTelemetrySnapshot {
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub remote_bytes_fetched: u64,
}

fn slice_local_range(local: &Bytes, offset: u64, len: u64) -> RangeResponse {
    let total = local.len() as u64;
    let s = usize::try_from(offset).unwrap_or(usize::MAX).min(local.len());
    let e = usize::try_from(offset.saturating_add(len))
        .unwrap_or(usize::MAX)
        .min(local.len());
    let slice = if s < e { local.slice(s..e) } else { Bytes::new() };
    RangeResponse {
        bytes: slice,
        etag: None,
        last_modified: None,
        total_size: Some(total),
    }
}

fn slice_local_suffix(local: &Bytes, suffix_len: u64) -> RangeResponse {
    let total = local.len() as u64;
    let n = usize::try_from(suffix_len)
        .unwrap_or(usize::MAX)
        .min(local.len());
    RangeResponse {
        bytes: local.slice(local.len() - n..),
        etag: None,
        last_modified: None,
        total_size: Some(total),
    }
}

fn check_local_capped(local: Bytes, max_bytes: usize) -> Result<Bytes, IoError> {
    if local.len() > max_bytes {
        return Err(IoError::ResponseTooLarge {
            limit: max_bytes,
            actual: Some(local.len() as u64),
        });
    }
    Ok(local)
}

#[cfg(target_arch = "wasm32")]
mod imp {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    use cogzilla_tiler::{FetchByteStore, TileByteReq, coalesce_ranges};
    use futures_util::future::try_join_all;
    use futures_util::stream::{self, StreamExt};
    use wasm_bindgen::JsValue;
    use wasm_bindgen_futures::{JsFuture, future_to_promise};

    use crate::coalescer::wasm_impl::{
        WasmRangeCoalescer, abort_controller, create_abort_controller,
    };

    #[derive(Clone)]
    enum ClonedIoError {
        HttpStatus { status: u16, url: String },
        SourceChanged { url: String },
        RangeNotSupported { url: String },
        ResponseTooLarge { limit: usize, actual: Option<u64> },
        Unsupported(String),
        Transport(String),
    }

    impl ClonedIoError {
        fn from_io(err: &IoError) -> Self {
            match err {
                IoError::HttpStatus { status, url } => Self::HttpStatus {
                    status: *status,
                    url: url.clone(),
                },
                IoError::SourceChanged { url } => Self::SourceChanged { url: url.clone() },
                IoError::RangeNotSupported { url } => Self::RangeNotSupported { url: url.clone() },
                IoError::ResponseTooLarge { limit, actual } => Self::ResponseTooLarge {
                    limit: *limit,
                    actual: *actual,
                },
                IoError::Unsupported(s) => Self::Unsupported(s.clone()),
                other => Self::Transport(other.to_string()),
            }
        }

        fn into_io(self) -> IoError {
            match self {
                Self::HttpStatus { status, url } => IoError::HttpStatus { status, url },
                Self::SourceChanged { url } => IoError::SourceChanged { url },
                Self::RangeNotSupported { url } => IoError::RangeNotSupported { url },
                Self::ResponseTooLarge { limit, actual } => {
                    IoError::ResponseTooLarge { limit, actual }
                }
                Self::Unsupported(s) => IoError::Unsupported(s),
                Self::Transport(s) => IoError::Transport(s),
            }
        }
    }

    struct FlightEntry<T> {
        promise: js_sys::Promise,
        outcome: Rc<RefCell<Option<Result<T, ClonedIoError>>>>,
        subscribers: std::cell::Cell<usize>,
        abort_controller: Option<JsValue>,
    }

    type FlightSlot<T> = Rc<FlightEntry<T>>;

    type RangeFlightKey = (String, u64, u64, Option<String>, Option<String>);

    #[derive(Default)]
    struct InFlight {
        ranges: FxHashMap<RangeFlightKey, FlightSlot<RangeResponse>>,
        suffixes: FxHashMap<(String, u64), FlightSlot<Option<RangeResponse>>>,
        capped: FxHashMap<(String, usize), FlightSlot<Bytes>>,
        sizes: FxHashMap<String, FlightSlot<Option<u64>>>,
    }

    #[derive(Default)]
    struct Telemetry {
        cache_hits: u64,
        cache_misses: u64,
        remote_bytes_fetched: u64,
    }

    /// Single-threaded `wasm32` byte store wrapping [`FetchByteStore`] with `local://`
    /// drag-and-drop overlay (both in-memory `Bytes` and lazy `Blob`/`File.slice()` handles),
    /// single-flight `Promise` coalescing, and cross-tile range coalescing.
    #[derive(Clone, Default)]
    pub struct WasmByteStore {
        inner: FetchByteStore,
        local: Rc<RefCell<FxHashMap<String, Bytes>>>,
        local_blobs: Rc<RefCell<FxHashMap<String, web_sys::Blob>>>,
        in_flight: Rc<RefCell<InFlight>>,
        telemetry: Rc<RefCell<Telemetry>>,
        coalescer: WasmRangeCoalescer,
        cache_reload: bool,
    }

    async fn read_blob_slice(
        blob: &web_sys::Blob,
        start: u64,
        end: u64,
    ) -> Result<Bytes, IoError> {
        let total = blob.size().max(0.0) as u64;
        let s = start.min(total);
        let e = end.min(total);
        if s >= e {
            return Ok(Bytes::new());
        }
        let sliced = blob
            .slice_with_f64_and_f64(s as f64, e as f64)
            .map_err(|err| IoError::Transport(format!("Blob.slice() failed: {err:?}")))?;
        let buf = JsFuture::from(sliced.array_buffer())
            .await
            .map_err(|err| IoError::Transport(format!("Blob.arrayBuffer() failed: {err:?}")))?;
        let u8arr = js_sys::Uint8Array::new(&buf);
        let mut vec = vec![0u8; u8arr.length() as usize];
        u8arr.copy_to(&mut vec);
        Ok(Bytes::from(vec))
    }

    impl WasmByteStore {
        pub fn new() -> Self {
            Self::default()
        }

        /// Return a shallow clone that bypasses local range/in-flight caches and sets
        /// `RequestInit.cache = "reload"` on every browser `fetch()` call.
        pub fn with_cache_reload(&self) -> Self {
            Self {
                inner: self.inner.with_cache_reload(),
                local: Rc::clone(&self.local),
                local_blobs: Rc::clone(&self.local_blobs),
                in_flight: Rc::clone(&self.in_flight),
                telemetry: Rc::clone(&self.telemetry),
                coalescer: self.coalescer.clone(),
                cache_reload: true,
            }
        }

        pub fn coalescer_config(&self) -> CoalescerConfig {
            self.coalescer.config()
        }

        pub fn set_coalescer_config(&self, cfg: CoalescerConfig) {
            self.coalescer.set_config(cfg);
        }

        pub fn compressed_range_cache_bytes(&self) -> usize {
            self.coalescer.range_cache().borrow().max_bytes()
        }

        pub fn set_compressed_range_cache_bytes(&self, max_bytes: usize) {
            self.coalescer.range_cache().borrow_mut().set_max_bytes(max_bytes);
        }

        pub fn clear_compressed_range_cache(&self) {
            self.coalescer.range_cache().borrow_mut().clear();
        }

        /// Evict cached compressed ranges and known total size for a single URI
        /// (e.g. after `IoError::SourceChanged` on mid-flight ETag rotation).
        pub fn invalidate_uri(&self, uri: &str) {
            self.coalescer.range_cache().borrow_mut().invalidate_uri(uri);
            self.inner.invalidate_known_size(uri);
        }

        pub fn register_local(&self, uri: impl Into<String>, bytes: impl Into<Bytes>) {
            let key = uri.into();
            self.local_blobs.borrow_mut().remove(&key);
            self.local.borrow_mut().insert(key, bytes.into());
        }

        pub fn register_local_blob(&self, uri: impl Into<String>, blob: web_sys::Blob) {
            let key = uri.into();
            self.local.borrow_mut().remove(&key);
            self.local_blobs.borrow_mut().insert(key, blob);
        }

        pub fn remove_local(&self, uri: &str) -> Option<Bytes> {
            self.local_blobs.borrow_mut().remove(uri);
            self.local.borrow_mut().remove(uri)
        }

        pub fn clear_local(&self) {
            self.local.borrow_mut().clear();
            self.local_blobs.borrow_mut().clear();
        }

        pub fn snapshot_telemetry(&self) -> StoreTelemetrySnapshot {
            let t = self.telemetry.borrow();
            StoreTelemetrySnapshot {
                cache_hits: t.cache_hits,
                cache_misses: t.cache_misses,
                remote_bytes_fetched: t.remote_bytes_fetched,
            }
        }

        fn lookup_local(&self, uri: &str) -> Option<Bytes> {
            self.local.borrow().get(uri).cloned()
        }

        fn lookup_local_blob(&self, uri: &str) -> Option<web_sys::Blob> {
            self.local_blobs.borrow().get(uri).cloned()
        }

        async fn singleflight<K, T, F, Fut, B>(
            &self,
            map_of: fn(&mut InFlight) -> &mut FxHashMap<K, FlightSlot<T>>,
            key: K,
            label: &'static str,
            remote_bytes: B,
            fetch: F,
        ) -> Result<T, IoError>
        where
            K: Eq + std::hash::Hash + Clone + 'static,
            T: Clone + 'static,
            F: FnOnce(Option<JsValue>) -> Fut + 'static,
            Fut: Future<Output = Result<T, IoError>> + 'static,
            B: FnOnce(&T) -> u64 + 'static,
        {
            struct SubscriberGuard<K: Eq + std::hash::Hash + Clone + 'static, T: 'static> {
                in_flight: Rc<RefCell<InFlight>>,
                map_of: fn(&mut InFlight) -> &mut FxHashMap<K, FlightSlot<T>>,
                key: K,
                entry: FlightSlot<T>,
            }
            impl<K: Eq + std::hash::Hash + Clone + 'static, T: 'static> Drop for SubscriberGuard<K, T> {
                fn drop(&mut self) {
                    let prev = self.entry.subscribers.get();
                    if prev > 0 {
                        self.entry.subscribers.set(prev - 1);
                    }
                    // When the last subscriber drops while the flight is still in progress,
                    // detach it by identity and abort its underlying `fetch()` transfer so a
                    // fresh same-key request does not join a stalled zero-subscriber promise
                    // and cancelled requests do not continue downloading (#1665).
                    if self.entry.subscribers.get() == 0 {
                        let mut guard = self.in_flight.borrow_mut();
                        let map = (self.map_of)(&mut guard);
                        if map.get(&self.key).is_some_and(|cur| Rc::ptr_eq(cur, &self.entry)) {
                            map.remove(&self.key);
                        }
                        drop(guard);
                        if self.entry.outcome.borrow().is_none()
                            && let Some(ref ac) = self.entry.abort_controller
                        {
                            abort_controller(ac);
                        }
                    }
                }
            }

            let existing = map_of(&mut self.in_flight.borrow_mut()).get(&key).cloned();
            let entry = if let Some(hit) = existing {
                self.telemetry.borrow_mut().cache_hits += 1;
                hit.subscribers.set(hit.subscribers.get().saturating_add(1));
                hit
            } else {
                self.telemetry.borrow_mut().cache_misses += 1;
                let (ac, sig) = match create_abort_controller() {
                    Some((a, s)) => (Some(a), Some(s)),
                    None => (None, None),
                };
                let outcome: Rc<RefCell<Option<Result<T, ClonedIoError>>>> =
                    Rc::new(RefCell::new(None));
                let outcome_w = Rc::clone(&outcome);
                let telemetry = Rc::clone(&self.telemetry);
                let in_flight = Rc::clone(&self.in_flight);
                let key_w = key.clone();
                let entry_ref: Rc<RefCell<Option<FlightSlot<T>>>> = Rc::new(RefCell::new(None));
                let entry_ref_w = Rc::clone(&entry_ref);
                let p = future_to_promise(async move {
                    let stored = match fetch(sig).await {
                        Ok(val) => {
                            let n = remote_bytes(&val);
                            if n > 0 {
                                telemetry.borrow_mut().remote_bytes_fetched += n;
                            }
                            Ok(val)
                        }
                        Err(e) => Err(ClonedIoError::from_io(&e)),
                    };
                    *outcome_w.borrow_mut() = Some(stored);
                    if let Some(me) = entry_ref_w.borrow_mut().take() {
                        let mut guard = in_flight.borrow_mut();
                        let map = map_of(&mut guard);
                        if map.get(&key_w).is_some_and(|cur| Rc::ptr_eq(cur, &me)) {
                            map.remove(&key_w);
                        }
                    }
                    Ok(JsValue::UNDEFINED)
                });
                let created = Rc::new(FlightEntry {
                    promise: p,
                    outcome,
                    subscribers: std::cell::Cell::new(1),
                    abort_controller: ac,
                });
                *entry_ref.borrow_mut() = Some(Rc::clone(&created));
                map_of(&mut self.in_flight.borrow_mut()).insert(key.clone(), Rc::clone(&created));
                created
            };

            let _sub_guard = SubscriberGuard {
                in_flight: Rc::clone(&self.in_flight),
                map_of,
                key,
                entry: Rc::clone(&entry),
            };
            let _ = JsFuture::from(entry.promise.clone()).await;
            let res = entry.outcome.borrow().clone().unwrap_or_else(|| {
                Err(ClonedIoError::Transport(format!(
                    "in-flight {label} promise resolved without outcome"
                )))
            });
            res.map_err(ClonedIoError::into_io)
        }
    }

    impl ByteStore for WasmByteStore {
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
            validator: Option<&cogzilla_tiler::RemoteValidator>,
        ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
            let store = self.clone();
            let uri_owned = uri.to_string();
            let validator_owned = validator.cloned();
            async move {
                if len == 0 {
                    return Ok(RangeResponse {
                        bytes: Bytes::new(),
                        etag: None,
                        last_modified: None,
                        total_size: None,
                    });
                }
                if offset.checked_add(len).is_none() {
                    return Err(IoError::Transport(format!(
                        "byte range overflow: offset={offset}, len={len}"
                    )));
                }
                if let Some(local) = store.lookup_local(&uri_owned) {
                    return Ok(slice_local_range(&local, offset, len));
                }
                if let Some(blob) = store.lookup_local_blob(&uri_owned) {
                    let total = blob.size().max(0.0) as u64;
                    let bytes = read_blob_slice(&blob, offset, offset.saturating_add(len)).await?;
                    return Ok(RangeResponse {
                        bytes,
                        etag: None,
                        last_modified: None,
                        total_size: Some(total),
                    });
                }
                let inner = store.inner.clone();
                if store.cache_reload {
                    store.coalescer.range_cache().borrow_mut().invalidate_uri(&uri_owned);
                    store.telemetry.borrow_mut().cache_misses += 1;
                    let rr = inner
                        .get_range_validated_with_signal(
                            &uri_owned,
                            offset,
                            len,
                            validator_owned.as_ref(),
                            None,
                        )
                        .await?;
                    let n = rr.bytes.len() as u64;
                    if n > 0 {
                        store.telemetry.borrow_mut().remote_bytes_fetched += n;
                    }
                    return Ok(rr);
                }
                let key: RangeFlightKey = (
                    uri_owned.clone(),
                    offset,
                    len,
                    validator_owned.as_ref().and_then(|v| v.etag.clone()),
                    validator_owned.as_ref().and_then(|v| v.last_modified.clone()),
                );
                if store.coalescer.config().enabled {
                    let coalescer = store.coalescer.clone();
                    let telemetry = Rc::clone(&store.telemetry);
                    if let Some(hit) = coalescer.range_cache().borrow_mut().get(
                        &uri_owned,
                        offset,
                        len,
                        validator_owned.as_ref(),
                    ) {
                        telemetry.borrow_mut().cache_hits += 1;
                        return Ok(hit);
                    }
                    telemetry.borrow_mut().cache_misses += 1;
                    let res = coalescer
                        .fetch_range(
                            inner,
                            uri_owned.clone(),
                            offset,
                            len,
                            validator_owned,
                            move |n| {
                                telemetry.borrow_mut().remote_bytes_fetched += n;
                            },
                        )
                        .await;
                    if let Err(ref err) = res
                        && matches!(err.root(), IoError::SourceChanged { .. })
                    {
                        store.invalidate_uri(&uri_owned);
                    }
                    res
                } else {
                    let uri_for_err = uri_owned.clone();
                    let res = store
                        .singleflight(
                            |f| &mut f.ranges,
                            key,
                            "range",
                            |rr| rr.bytes.len() as u64,
                            move |signal| async move {
                                inner
                                    .get_range_validated_with_signal(
                                        &uri_owned,
                                        offset,
                                        len,
                                        validator_owned.as_ref(),
                                        signal.as_ref(),
                                    )
                                    .await
                            },
                        )
                        .await;
                    if let Err(ref err) = res
                        && matches!(err.root(), IoError::SourceChanged { .. })
                    {
                        store.invalidate_uri(&uri_for_err);
                    }
                    res
                }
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
            let val_owned = validator.cloned();
            let indexed: Vec<TileByteReq> = reqs
                .iter()
                .enumerate()
                .map(|(idx, r)| TileByteReq {
                    slot: idx,
                    offset: r.offset,
                    len: r.len,
                })
                .collect();
            let count = indexed.len();
            let concurrency = max_concurrency.max(1);
            async move {
                if count == 0 {
                    return Ok(Vec::new());
                }
                for r in &indexed {
                    if r.len > 0 && r.offset.checked_add(u64::from(r.len)).is_none() {
                        return Err(IoError::Transport(format!(
                            "byte range overflow: offset={}, len={}",
                            r.offset, r.len
                        )));
                    }
                }
                if let Some(local) = store.lookup_local(&uri_owned) {
                    return Ok(indexed
                        .into_iter()
                        .map(|r| slice_local_range(&local, r.offset, u64::from(r.len)).bytes)
                        .collect());
                }
                let cfg = store.coalescer.config();
                if cfg.enabled {
                    let futs = indexed.into_iter().map(|r| {
                        let s = store.clone();
                        let u = uri_owned.clone();
                        let v = val_owned.clone();
                        async move {
                            let rr = s
                                .get_range_validated(&u, r.offset, u64::from(r.len), v.as_ref())
                                .await?;
                            Ok::<_, IoError>(rr.bytes)
                        }
                    });
                    return try_join_all(futs).await;
                }
                // Use the same gap and span thresholds when cross-tile coalescing is disabled
                // so enabled vs disabled compares cross-tile batching apples-to-apples.
                let spans = coalesce_ranges(indexed, cfg.max_gap_bytes, cfg.max_span_bytes);
                let mut results: Vec<Bytes> = vec![Bytes::new(); count];
                let mut fetches = stream::iter(spans.into_iter().map(|span| {
                    let s = store.clone();
                    let u = uri_owned.clone();
                    let v = val_owned.clone();
                    async move {
                        let len = span.end.saturating_sub(span.start);
                        let resp = s
                            .get_range_validated(&u, span.start, len, v.as_ref())
                            .await?;
                        Ok::<_, IoError>((span, resp.bytes, resp.total_size))
                    }
                }))
                .buffer_unordered(concurrency);

                while let Some(res) = fetches.next().await {
                    let (span, bytes, total_size) = res?;
                    for item in span.items {
                        let rel_start = usize::try_from(item.offset.saturating_sub(span.start))
                            .unwrap_or(usize::MAX);
                        let expected_len = total_size
                            .map_or(u64::from(item.len), |t| {
                                u64::from(item.len).min(t.saturating_sub(item.offset))
                            }) as usize;
                        let rel_end = rel_start.saturating_add(expected_len);
                        if expected_len == 0 {
                            results[item.slot] = Bytes::new();
                        } else if rel_start <= bytes.len() && rel_end <= bytes.len() {
                            results[item.slot] = bytes.slice(rel_start..rel_end);
                        } else if total_size.is_none() {
                            // Unknown total length (no Content-Range or /*): treat short read as EOF.
                            let s = rel_start.min(bytes.len());
                            results[item.slot] = bytes.slice(s..bytes.len());
                        } else {
                            let received = bytes.len().saturating_sub(rel_start);
                            return Err(IoError::Transport(format!(
                                "truncated coalesced range at offset {}: expected {}, received {}",
                                item.offset, expected_len, received
                            )));
                        }
                    }
                }
                Ok(results)
            }
        }

        fn get_suffix(
            &self,
            uri: &str,
            suffix_len: u64,
        ) -> impl Future<Output = Result<Option<RangeResponse>, IoError>> + MaybeSend {
            let store = self.clone();
            let uri_owned = uri.to_string();
            async move {
                if let Some(local) = store.lookup_local(&uri_owned) {
                    return Ok(Some(slice_local_suffix(&local, suffix_len)));
                }
                if let Some(blob) = store.lookup_local_blob(&uri_owned) {
                    let total = blob.size().max(0.0) as u64;
                    let start = total.saturating_sub(suffix_len);
                    let bytes = read_blob_slice(&blob, start, total).await?;
                    return Ok(Some(RangeResponse {
                        bytes,
                        etag: None,
                        last_modified: None,
                        total_size: Some(total),
                    }));
                }
                let inner = store.inner.clone();
                if store.cache_reload {
                    store.coalescer.range_cache().borrow_mut().invalidate_uri(&uri_owned);
                    store.telemetry.borrow_mut().cache_misses += 1;
                    let res = inner
                        .get_suffix_with_signal(&uri_owned, suffix_len, None)
                        .await?;
                    if let Some(ref rr) = res {
                        let n = rr.bytes.len() as u64;
                        if n > 0 {
                            store.telemetry.borrow_mut().remote_bytes_fetched += n;
                        }
                    }
                    return Ok(res);
                }
                let key = (uri_owned.clone(), suffix_len);
                store
                    .singleflight(
                        |f| &mut f.suffixes,
                        key,
                        "suffix",
                        |res| res.as_ref().map_or(0, |rr| rr.bytes.len() as u64),
                        move |signal| async move {
                            inner
                                .get_suffix_with_signal(&uri_owned, suffix_len, signal.as_ref())
                                .await
                        },
                    )
                    .await
            }
        }

        fn get_size(
            &self,
            uri: &str,
        ) -> impl Future<Output = Result<Option<u64>, IoError>> + MaybeSend {
            let store = self.clone();
            let uri_owned = uri.to_string();
            async move {
                if let Some(local) = store.lookup_local(&uri_owned) {
                    return Ok(Some(local.len() as u64));
                }
                if let Some(blob) = store.lookup_local_blob(&uri_owned) {
                    return Ok(Some(blob.size().max(0.0) as u64));
                }
                let inner = store.inner.clone();
                if store.cache_reload {
                    store.coalescer.range_cache().borrow_mut().invalidate_uri(&uri_owned);
                    store.telemetry.borrow_mut().cache_misses += 1;
                    return inner.get_size_with_signal(&uri_owned, None).await;
                }
                let key = uri_owned.clone();
                store
                    .singleflight(
                        |f| &mut f.sizes,
                        key,
                        "size",
                        |_| 0,
                        move |signal| async move {
                            inner.get_size_with_signal(&uri_owned, signal.as_ref()).await
                        },
                    )
                    .await
            }
        }

        fn get_bytes_capped(
            &self,
            uri: &str,
            max_bytes: usize,
        ) -> impl Future<Output = Result<Bytes, IoError>> + MaybeSend {
            let store = self.clone();
            let uri_owned = uri.to_string();
            async move {
                if let Some(local) = store.lookup_local(&uri_owned) {
                    return check_local_capped(local, max_bytes);
                }
                if let Some(blob) = store.lookup_local_blob(&uri_owned) {
                    let total = blob.size().max(0.0) as u64;
                    if total > max_bytes as u64 {
                        return Err(IoError::ResponseTooLarge {
                            limit: max_bytes,
                            actual: Some(total),
                        });
                    }
                    return read_blob_slice(&blob, 0, total).await;
                }
                let inner = store.inner.clone();
                if store.cache_reload {
                    store.coalescer.range_cache().borrow_mut().invalidate_uri(&uri_owned);
                    store.telemetry.borrow_mut().cache_misses += 1;
                    let bytes = inner
                        .get_bytes_capped_with_signal(&uri_owned, max_bytes, None)
                        .await?;
                    let n = bytes.len() as u64;
                    if n > 0 {
                        store.telemetry.borrow_mut().remote_bytes_fetched += n;
                    }
                    return Ok(bytes);
                }
                let key = (uri_owned.clone(), max_bytes);
                store
                    .singleflight(
                        |f| &mut f.capped,
                        key,
                        "capped-get",
                        |bytes| bytes.len() as u64,
                        move |signal| async move {
                            inner
                                .get_bytes_capped_with_signal(&uri_owned, max_bytes, signal.as_ref())
                                .await
                        },
                    )
                    .await
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod imp {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, RwLock};

    use cogzilla_tiler::MemoryByteStore;

    #[derive(Default)]
    struct AtomicTelemetry {
        cache_hits: AtomicU64,
        cache_misses: AtomicU64,
        remote_bytes_fetched: AtomicU64,
    }

    /// Host-target [`WasmByteStore`] backed by [`MemoryByteStore`] plus the same `local://`
    /// overlay and telemetry surface as the `wasm32` store.
    #[derive(Clone, Default)]
    pub struct WasmByteStore {
        inner: MemoryByteStore,
        local: Arc<RwLock<FxHashMap<String, Bytes>>>,
        telemetry: Arc<AtomicTelemetry>,
        coalescer_config: Arc<RwLock<CoalescerConfig>>,
        cache_reload: bool,
        reload_uris: Arc<RwLock<Vec<String>>>,
    }

    impl WasmByteStore {
        pub fn new() -> Self {
            Self {
                inner: MemoryByteStore::new(),
                local: Arc::new(RwLock::new(FxHashMap::default())),
                telemetry: Arc::new(AtomicTelemetry::default()),
                coalescer_config: Arc::new(RwLock::new(CoalescerConfig::default())),
                cache_reload: false,
                reload_uris: Arc::new(RwLock::new(Vec::new())),
            }
        }

        /// Return a shallow clone that marks fetches as `cache: "reload"` (recorded in
        /// `reload_uris()` on host targets for unit testing).
        pub fn with_cache_reload(&self) -> Self {
            Self {
                inner: self.inner.clone(),
                local: Arc::clone(&self.local),
                telemetry: Arc::clone(&self.telemetry),
                coalescer_config: Arc::clone(&self.coalescer_config),
                cache_reload: true,
                reload_uris: Arc::clone(&self.reload_uris),
            }
        }

        /// URIs fetched through a `with_cache_reload()` handle (host test helper).
        pub fn reload_uris(&self) -> Vec<String> {
            self.reload_uris
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
        }

        /// Clear recorded `reload_uris` (host test helper).
        pub fn clear_reload_uris(&self) {
            self.reload_uris
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .clear();
        }

        pub fn coalescer_config(&self) -> CoalescerConfig {
            *self
                .coalescer_config
                .read()
                .unwrap_or_else(|e| e.into_inner())
        }

        pub fn set_coalescer_config(&self, cfg: CoalescerConfig) {
            *self
                .coalescer_config
                .write()
                .unwrap_or_else(|e| e.into_inner()) = cfg;
        }

        pub fn compressed_range_cache_bytes(&self) -> usize {
            crate::range_cache::DEFAULT_COMPRESSED_RANGE_CACHE_BYTES
        }

        pub fn set_compressed_range_cache_bytes(&self, _max_bytes: usize) {}

        pub fn clear_compressed_range_cache(&self) {}

        /// Evict cached compressed ranges and known total size for a single URI.
        pub fn invalidate_uri(&self, _uri: &str) {}

        /// Seed a simulated remote object for native host tests.
        pub fn insert_remote(&self, uri: impl Into<String>, bytes: impl Into<Bytes>) {
            self.inner.insert(uri, bytes);
        }

        pub fn register_local(&self, uri: impl Into<String>, bytes: impl Into<Bytes>) {
            self.local
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .insert(uri.into(), bytes.into());
        }

        pub fn remove_local(&self, uri: &str) -> Option<Bytes> {
            self.local
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .remove(uri)
        }

        pub fn clear_local(&self) {
            self.local
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .clear();
        }

        pub fn snapshot_telemetry(&self) -> StoreTelemetrySnapshot {
            StoreTelemetrySnapshot {
                cache_hits: self.telemetry.cache_hits.load(Ordering::Relaxed),
                cache_misses: self.telemetry.cache_misses.load(Ordering::Relaxed),
                remote_bytes_fetched: self.telemetry.remote_bytes_fetched.load(Ordering::Relaxed),
            }
        }

        fn lookup_local(&self, uri: &str) -> Option<Bytes> {
            self.local
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .get(uri)
                .cloned()
        }
    }

    impl ByteStore for WasmByteStore {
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
            validator: Option<&cogzilla_tiler::RemoteValidator>,
        ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
            let store = self.clone();
            let uri_owned = uri.to_string();
            let val_owned = validator.cloned();
            async move {
                if let Some(local) = store.lookup_local(&uri_owned) {
                    return Ok(slice_local_range(&local, offset, len));
                }
                if store.cache_reload {
                    store
                        .reload_uris
                        .write()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(uri_owned.clone());
                }
                store.telemetry.cache_misses.fetch_add(1, Ordering::Relaxed);
                let rr = store
                    .inner
                    .get_range_validated(&uri_owned, offset, len, val_owned.as_ref())
                    .await?;
                store
                    .telemetry
                    .remote_bytes_fetched
                    .fetch_add(rr.bytes.len() as u64, Ordering::Relaxed);
                Ok(rr)
            }
        }

        fn get_suffix(
            &self,
            uri: &str,
            suffix_len: u64,
        ) -> impl Future<Output = Result<Option<RangeResponse>, IoError>> + MaybeSend {
            let store = self.clone();
            let uri_owned = uri.to_string();
            async move {
                if let Some(local) = store.lookup_local(&uri_owned) {
                    return Ok(Some(slice_local_suffix(&local, suffix_len)));
                }
                if store.cache_reload {
                    store
                        .reload_uris
                        .write()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(uri_owned.clone());
                }
                store.telemetry.cache_misses.fetch_add(1, Ordering::Relaxed);
                let res = store.inner.get_suffix(&uri_owned, suffix_len).await?;
                if let Some(ref rr) = res {
                    store
                        .telemetry
                        .remote_bytes_fetched
                        .fetch_add(rr.bytes.len() as u64, Ordering::Relaxed);
                }
                Ok(res)
            }
        }

        fn get_size(
            &self,
            uri: &str,
        ) -> impl Future<Output = Result<Option<u64>, IoError>> + MaybeSend {
            let store = self.clone();
            let uri_owned = uri.to_string();
            async move {
                if let Some(local) = store.lookup_local(&uri_owned) {
                    return Ok(Some(local.len() as u64));
                }
                if store.cache_reload {
                    store
                        .reload_uris
                        .write()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(uri_owned.clone());
                }
                store.telemetry.cache_misses.fetch_add(1, Ordering::Relaxed);
                store.inner.get_size(&uri_owned).await
            }
        }

        fn get_bytes_capped(
            &self,
            uri: &str,
            max_bytes: usize,
        ) -> impl Future<Output = Result<Bytes, IoError>> + MaybeSend {
            let store = self.clone();
            let uri_owned = uri.to_string();
            async move {
                if let Some(local) = store.lookup_local(&uri_owned) {
                    return check_local_capped(local, max_bytes);
                }
                if store.cache_reload {
                    store
                        .reload_uris
                        .write()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(uri_owned.clone());
                }
                store.telemetry.cache_misses.fetch_add(1, Ordering::Relaxed);
                let bytes = store.inner.get_bytes_capped(&uri_owned, max_bytes).await?;
                store
                    .telemetry
                    .remote_bytes_fetched
                    .fetch_add(bytes.len() as u64, Ordering::Relaxed);
                Ok(bytes)
            }
        }
    }
}

pub use imp::WasmByteStore;

impl CogBlockStore for WasmByteStore {}
impl ZarrByteStore for WasmByteStore {}
