use super::*;
use std::cell::RefCell;
use std::rc::Rc;

use cogzilla_tiler::{FetchByteStore, TileByteReq, coalesce_ranges};
use futures_util::future::try_join_all;
use futures_util::stream::{self, StreamExt};
use wasm_bindgen::JsValue;
use wasm_bindgen_futures::{JsFuture, future_to_promise};

use crate::coalescer::wasm_impl::{WasmRangeCoalescer, abort_controller, create_abort_controller};

/// Abort handle exists only while pending, so aborting a settled flight is unrepresentable.
enum FlightState<T> {
    Pending {
        subscribers: usize,
        abort: Option<JsValue>,
    },
    Settled(Result<T, IoError>),
}

struct FlightEntry<T> {
    promise: js_sys::Promise,
    state: RefCell<FlightState<T>>,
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

impl InFlight {
    fn detach_uri(&mut self, uri: &str) {
        self.ranges.retain(|k, _| k.0 != uri);
        self.suffixes.retain(|k, _| k.0 != uri);
        self.capped.retain(|k, _| k.0 != uri);
        self.sizes.retain(|k, _| k != uri);
    }

    #[cfg(feature = "zarr")]
    fn detach_prefix(&mut self, normalized_prefix: &str) {
        self.ranges
            .retain(|k, _| !uri_matches_prefix(&k.0, normalized_prefix));
        self.suffixes
            .retain(|k, _| !uri_matches_prefix(&k.0, normalized_prefix));
        self.capped
            .retain(|k, _| !uri_matches_prefix(&k.0, normalized_prefix));
        self.sizes
            .retain(|k, _| !uri_matches_prefix(k, normalized_prefix));
    }
}

#[derive(Clone, Default)]
pub(super) struct Backend {
    pub(super) inner: FetchByteStore,
    local_blobs: Rc<RefCell<FxHashMap<String, web_sys::Blob>>>,
    in_flight: Rc<RefCell<InFlight>>,
    coalescer: WasmRangeCoalescer,
}

impl Backend {
    pub(super) fn with_cache_reload(&self) -> Self {
        Self {
            inner: self.inner.with_cache_reload(),
            local_blobs: Rc::clone(&self.local_blobs),
            in_flight: Rc::clone(&self.in_flight),
            coalescer: self.coalescer.clone(),
        }
    }

    #[cfg(feature = "zarr")]
    pub(super) fn on_mark_prefix_reload(&self, base_url: &str) {
        if let Some(prefix) = normalize_reload_prefix(base_url) {
            self.in_flight.borrow_mut().detach_prefix(&prefix);
            self.coalescer
                .detach_prefix(|uri| uri_matches_prefix(uri, &prefix));
        }
    }

    pub(super) fn coalescer_config(&self) -> CoalescerConfig {
        self.coalescer.config()
    }

    pub(super) fn set_coalescer_config(&self, cfg: CoalescerConfig) {
        self.coalescer.set_config(cfg);
    }

    pub(super) fn compressed_range_cache_bytes(&self) -> usize {
        self.coalescer.range_cache().borrow().max_bytes()
    }

    pub(super) fn compressed_range_cache_stats(&self) -> CompressedRangeCacheStats {
        let rc = self.coalescer.range_cache().borrow();
        CompressedRangeCacheStats {
            used_bytes: rc.used_bytes(),
            max_bytes: rc.max_bytes(),
            hits: rc.hits(),
        }
    }

    pub(super) fn set_fetch(&self, fetch_fn: Option<js_sys::Function>) {
        self.inner.set_fetch(fetch_fn);
    }

    pub(super) fn custom_fetch(&self) -> Option<js_sys::Function> {
        self.inner.custom_fetch()
    }

    pub(super) fn set_compressed_range_cache_bytes(&self, max_bytes: usize) {
        self.coalescer
            .range_cache()
            .borrow_mut()
            .set_max_bytes(max_bytes);
    }

    pub(super) fn clear_compressed_range_cache(&self) {
        self.coalescer.clear();
    }

    pub(super) fn invalidate_uri(&self, uri: &str) {
        self.inner.invalidate_known_size(uri);
        self.coalescer.invalidate_uri(uri);
        self.in_flight.borrow_mut().detach_uri(uri);
    }

    pub(super) fn invalidate_all(&self) {
        self.inner.invalidate_all_sources();
        self.coalescer.clear();
        *self.in_flight.borrow_mut() = InFlight::default();
    }

    pub(super) fn remove_local_blob(&self, uri: &str) {
        self.local_blobs.borrow_mut().remove(uri);
    }

    pub(super) fn clear_local_blobs(&self) {
        self.local_blobs.borrow_mut().clear();
    }
}

async fn read_blob_slice(blob: &web_sys::Blob, start: u64, end: u64) -> Result<Bytes, IoError> {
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
    Ok(Bytes::from(u8arr.to_vec()))
}

impl WasmByteStore {
    fn get_range_validated_with_concurrency(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
        validator: Option<&cogzilla_tiler::RemoteValidator>,
        max_concurrency: Option<usize>,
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
            checked_range_end(offset, len)?;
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
            #[cfg(feature = "zarr")]
            let reval_key = format!("{uri_owned}\0r:{offset}:{len}");
            #[cfg(not(feature = "zarr"))]
            let reval_key = "";
            if let Some(trigger) = store.reload_trigger(&uri_owned, &reval_key) {
                let _permit = if max_concurrency.is_some() {
                    store
                        .backend
                        .coalescer
                        .acquire_concurrency(max_concurrency)
                        .await
                } else {
                    None
                };
                return store
                    .run_reload(
                        &uri_owned,
                        &reval_key,
                        trigger,
                        |inner| {
                            let uri = uri_owned.clone();
                            let val = validator_owned.clone();
                            async move {
                                inner
                                    .get_range_validated_with_signal(
                                        &uri,
                                        offset,
                                        len,
                                        val.as_ref(),
                                        None,
                                    )
                                    .await
                            }
                        },
                        |rr| (rr.bytes.len() as u64, true),
                    )
                    .await;
            }
            let inner = store.backend.inner.clone();
            let res = if store.backend.coalescer.config().enabled {
                let coalescer = store.backend.coalescer.clone();
                let telemetry = store.telemetry.clone();
                if let Some(hit) = coalescer.range_cache().borrow_mut().get(
                    &uri_owned,
                    offset,
                    len,
                    validator_owned.as_ref(),
                ) {
                    telemetry.write(|t| t.cache_hits += 1);
                    return Ok(hit);
                }
                telemetry.write(|t| t.cache_misses += 1);
                coalescer
                    .fetch_range_with_concurrency(
                        inner,
                        uri_owned.clone(),
                        offset,
                        len,
                        validator_owned,
                        max_concurrency,
                        move |n| telemetry.write(|t| t.remote_bytes_fetched += n),
                    )
                    .await
            } else {
                let key: RangeFlightKey = (
                    uri_owned.clone(),
                    offset,
                    len,
                    validator_owned.as_ref().and_then(|v| v.etag.clone()),
                    validator_owned
                        .as_ref()
                        .and_then(|v| v.last_modified.clone()),
                );
                let uri_req = uri_owned.clone();
                store
                    .singleflight(
                        |f| &mut f.ranges,
                        key,
                        "range",
                        |rr| rr.bytes.len() as u64,
                        move |signal| async move {
                            inner
                                .get_range_validated_with_signal(
                                    &uri_req,
                                    offset,
                                    len,
                                    validator_owned.as_ref(),
                                    signal.as_ref(),
                                )
                                .await
                        },
                    )
                    .await
            };
            if let Err(ref err) = res
                && matches!(err.root(), IoError::SourceChanged { .. })
            {
                store.invalidate_uri(&uri_owned);
            }
            res
        }
    }
    pub fn register_local_blob(&self, uri: impl Into<String>, blob: web_sys::Blob) {
        let key = uri.into();
        self.local.write(|m| {
            m.remove(&key);
        });
        self.backend.local_blobs.borrow_mut().insert(key, blob);
    }

    pub(super) fn lookup_local_blob(&self, uri: &str) -> Option<web_sys::Blob> {
        self.backend.local_blobs.borrow().get(uri).cloned()
    }

    async fn run_reload<T, Fut>(
        &self,
        uri: &str,
        _reval_key: &str,
        trigger: ReloadTrigger,
        fetch: impl FnOnce(FetchByteStore) -> Fut,
        bytes_and_reval: impl FnOnce(&T) -> (u64, bool),
    ) -> Result<T, IoError>
    where
        Fut: Future<Output = Result<T, IoError>>,
    {
        let reload_inner = match trigger {
            ReloadTrigger::Always => self.backend.inner.clone(),
            #[cfg(feature = "zarr")]
            ReloadTrigger::PrefixOnce(_) => self.backend.inner.with_cache_reload(),
        };
        if self.reload_policy != ReloadPolicy::ReloadEvictedCog {
            // Local only: the GET below carries `cache: "reload"`, which retires the URL in
            // `SharedFetchPool` while still letting concurrent workers share one reload.
            self.backend.invalidate_uri(uri);
        }
        self.telemetry.write(|t| t.cache_misses += 1);
        let val = fetch(reload_inner).await?;
        let (n, _should_reval) = bytes_and_reval(&val);
        if n > 0 {
            self.telemetry.write(|t| t.remote_bytes_fetched += n);
        }
        #[cfg(feature = "zarr")]
        if _should_reval && let ReloadTrigger::PrefixOnce(ref ticket) = trigger {
            self.mark_revalidated(_reval_key, ticket);
        }
        Ok(val)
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
                let abort = match &mut *self.entry.state.borrow_mut() {
                    FlightState::Pending { subscribers, abort } => {
                        *subscribers = subscribers.saturating_sub(1);
                        if *subscribers != 0 {
                            return;
                        }
                        abort.take()
                    }
                    FlightState::Settled(_) => return,
                };
                // When the last subscriber drops while the flight is still in progress,
                // detach it by identity and abort its underlying `fetch()` transfer so a
                // fresh same-key request does not join a stalled zero-subscriber promise
                // and cancelled requests do not continue downloading (#1665).
                let mut guard = self.in_flight.borrow_mut();
                let map = (self.map_of)(&mut guard);
                if map
                    .get(&self.key)
                    .is_some_and(|cur| Rc::ptr_eq(cur, &self.entry))
                {
                    map.remove(&self.key);
                }
                drop(guard);
                if let Some(ac) = abort {
                    abort_controller(&ac);
                }
            }
        }

        let existing = map_of(&mut self.backend.in_flight.borrow_mut())
            .get(&key)
            .cloned();
        let entry = if let Some(hit) = existing {
            self.telemetry.write(|t| t.cache_hits += 1);
            if let FlightState::Pending { subscribers, .. } = &mut *hit.state.borrow_mut() {
                *subscribers = subscribers.saturating_add(1);
            }
            hit
        } else {
            self.telemetry.write(|t| t.cache_misses += 1);
            let (ac, sig) = create_abort_controller().unzip();
            let telemetry = self.telemetry.clone();
            let in_flight = Rc::clone(&self.backend.in_flight);
            let key_w = key.clone();
            let entry_ref: Rc<RefCell<Option<FlightSlot<T>>>> = Rc::new(RefCell::new(None));
            let entry_ref_w = Rc::clone(&entry_ref);
            // Type-erase so all `singleflight` instantiations share one `future_to_promise`.
            let flight: std::pin::Pin<Box<dyn Future<Output = Result<JsValue, JsValue>>>> =
                Box::pin(async move {
                    let stored = fetch(sig).await.inspect(|val| {
                        let n = remote_bytes(val);
                        if n > 0 {
                            telemetry.write(|t| t.remote_bytes_fetched += n);
                        }
                    });
                    let me = entry_ref_w.borrow_mut().take();
                    if let Some(me) = me {
                        *me.state.borrow_mut() = FlightState::Settled(stored);
                        let mut guard = in_flight.borrow_mut();
                        let map = map_of(&mut guard);
                        if map.get(&key_w).is_some_and(|cur| Rc::ptr_eq(cur, &me)) {
                            map.remove(&key_w);
                        }
                    }
                    Ok(JsValue::UNDEFINED)
                });
            let p = future_to_promise(flight);
            let created = Rc::new(FlightEntry {
                promise: p,
                state: RefCell::new(FlightState::Pending {
                    subscribers: 1,
                    abort: ac,
                }),
            });
            *entry_ref.borrow_mut() = Some(Rc::clone(&created));
            map_of(&mut self.backend.in_flight.borrow_mut())
                .insert(key.clone(), Rc::clone(&created));
            created
        };

        let _sub_guard = SubscriberGuard {
            in_flight: Rc::clone(&self.backend.in_flight),
            map_of,
            key,
            entry: Rc::clone(&entry),
        };
        let _ = JsFuture::from(entry.promise.clone()).await;
        match &*entry.state.borrow() {
            FlightState::Settled(Ok(v)) => Ok(v.clone()),
            FlightState::Settled(Err(e)) => Err(crate::coalescer::clone_io_error(e)),
            FlightState::Pending { .. } => Err(IoError::Transport(format!(
                "in-flight {label} promise resolved without outcome"
            ))),
        }
    }
}

impl ByteStore for WasmByteStore {
    fn invalidate_source(&self, uri: &str) {
        self.invalidate_uri(uri);
    }

    fn invalidate_all_sources(&self) {
        self.invalidate_all();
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
        validator: Option<&cogzilla_tiler::RemoteValidator>,
    ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
        self.get_range_validated_with_concurrency(uri, offset, len, validator, None)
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
                checked_range_end(r.offset, u64::from(r.len))?;
            }
            if let Some(local) = store.lookup_local(&uri_owned) {
                return Ok(indexed
                    .into_iter()
                    .map(|r| slice_bytes_range(&local, r.offset, u64::from(r.len)))
                    .collect());
            }
            let cfg = store.backend.coalescer.config();
            if cfg.enabled {
                let futs = indexed.into_iter().map(|r| {
                    let s = store.clone();
                    let u = uri_owned.clone();
                    let v = val_owned.clone();
                    async move {
                        let rr = s
                            .get_range_validated_with_concurrency(
                                &u,
                                r.offset,
                                u64::from(r.len),
                                v.as_ref(),
                                Some(concurrency),
                            )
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
                    results[item.slot] = crate::coalescer::slice_coalesced_range(
                        span.start,
                        &bytes,
                        total_size,
                        item.offset,
                        item.len,
                    )?;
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
            #[cfg(feature = "zarr")]
            let reval_key = format!("{uri_owned}\0s:{suffix_len}");
            #[cfg(not(feature = "zarr"))]
            let reval_key = "";
            if let Some(trigger) = store.reload_trigger(&uri_owned, &reval_key) {
                return store
                    .run_reload(
                        &uri_owned,
                        &reval_key,
                        trigger,
                        |inner| {
                            let uri = uri_owned.clone();
                            async move {
                                inner.get_suffix_with_signal(&uri, suffix_len, None).await
                            }
                        },
                        |res| {
                            (
                                res.as_ref().map_or(0, |rr| rr.bytes.len() as u64),
                                res.is_some(),
                            )
                        },
                    )
                    .await;
            }
            let inner = store.backend.inner.clone();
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
            #[cfg(feature = "zarr")]
            let reval_key = format!("{uri_owned}\0size");
            #[cfg(not(feature = "zarr"))]
            let reval_key = "";
            if let Some(trigger) = store.reload_trigger(&uri_owned, &reval_key) {
                return store
                    .run_reload(
                        &uri_owned,
                        &reval_key,
                        trigger,
                        |inner| {
                            // The transport never pools a HEAD, so report this one explicitly.
                            store.notify_invalidation(Invalidation::Uri(&uri_owned));
                            let uri = uri_owned.clone();
                            async move { inner.get_size_with_signal(&uri, None).await }
                        },
                        |_| (0, true),
                    )
                    .await;
            }
            let inner = store.backend.inner.clone();
            let key = uri_owned.clone();
            store
                .singleflight(
                    |f| &mut f.sizes,
                    key,
                    "size",
                    |_| 0,
                    move |signal| async move {
                        inner
                            .get_size_with_signal(&uri_owned, signal.as_ref())
                            .await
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
                return check_bytes_capped(local, max_bytes);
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
            if let Some(trigger) = store.reload_trigger(&uri_owned, &uri_owned) {
                return store
                    .run_reload(
                        &uri_owned,
                        &uri_owned,
                        trigger,
                        |inner| {
                            let uri = uri_owned.clone();
                            async move {
                                inner
                                    .get_bytes_capped_with_signal(&uri, max_bytes, None)
                                    .await
                            }
                        },
                        |bytes| (bytes.len() as u64, true),
                    )
                    .await;
            }
            let inner = store.backend.inner.clone();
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
