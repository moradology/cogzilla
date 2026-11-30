//! Browser/WASM [`ByteStore`] + [`CogBlockStore`] + [`ZarrByteStore`] implementation.
//!
//! - On `wasm32`: wraps [`cogzilla_io::FetchByteStore`] with single-flight `Promise` coalescing
//!   for concurrent MapLibre tile fetches, a `local://` in-memory drag-and-drop overlay, and
//!   telemetry counters (`cache_hits`, `cache_misses`, `remote_bytes_fetched`).
//! - On native host targets (unit/parity tests): wraps [`cogzilla_io::MemoryByteStore`] with the
//!   same `local://` overlay and telemetry surface.

use std::collections::HashMap;
use std::future::Future;

use bytes::Bytes;
use cogzilla_io::{ByteStore, IoError, MaybeSend, RangeResponse};
#[cfg(target_arch = "wasm32")]
use cogzilla_io::RemoteValidator;
use cogzilla_tiler::{CogBlockStore, ZarrByteStore};

/// Telemetry snapshot from [`WasmByteStore`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StoreTelemetrySnapshot {
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub remote_bytes_fetched: u64,
}

#[cfg(target_arch = "wasm32")]
mod imp {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    use cogzilla_io::FetchByteStore;
    use wasm_bindgen::JsValue;
    use wasm_bindgen_futures::{JsFuture, future_to_promise};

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

    type FlightSlot<T> = (js_sys::Promise, Rc<RefCell<Option<Result<T, ClonedIoError>>>>);

    #[derive(Default)]
    struct InFlight {
        ranges: HashMap<(String, u64, u64), FlightSlot<RangeResponse>>,
        suffixes: HashMap<(String, u64), FlightSlot<Option<RangeResponse>>>,
        capped: HashMap<(String, usize), FlightSlot<Bytes>>,
        sizes: HashMap<String, FlightSlot<Option<u64>>>,
    }

    #[derive(Default)]
    struct Telemetry {
        cache_hits: u64,
        cache_misses: u64,
        remote_bytes_fetched: u64,
    }

    /// Single-threaded `wasm32` byte store wrapping [`FetchByteStore`] with `local://`
    /// drag-and-drop overlay and single-flight `Promise` coalescing.
    #[derive(Clone, Default)]
    pub struct WasmByteStore {
        inner: FetchByteStore,
        local: Rc<RefCell<HashMap<String, Bytes>>>,
        in_flight: Rc<RefCell<InFlight>>,
        telemetry: Rc<RefCell<Telemetry>>,
    }

    impl WasmByteStore {
        pub fn new() -> Self {
            Self::default()
        }

        pub fn register_local(&self, uri: impl Into<String>, bytes: impl Into<Bytes>) {
            self.local.borrow_mut().insert(uri.into(), bytes.into());
        }

        pub fn remove_local(&self, uri: &str) -> Option<Bytes> {
            self.local.borrow_mut().remove(uri)
        }

        pub fn clear_local(&self) {
            self.local.borrow_mut().clear();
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
            validator: Option<&RemoteValidator>,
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
                if let Some(local) = store.lookup_local(&uri_owned) {
                    let total = local.len() as u64;
                    let s = usize::try_from(offset).unwrap_or(usize::MAX).min(local.len());
                    let e = usize::try_from(offset.saturating_add(len))
                        .unwrap_or(usize::MAX)
                        .min(local.len());
                    let slice = if s < e { local.slice(s..e) } else { Bytes::new() };
                    return Ok(RangeResponse {
                        bytes: slice,
                        etag: None,
                        last_modified: None,
                        total_size: Some(total),
                    });
                }

                let key = (uri_owned.clone(), offset, len);
                let existing = store.in_flight.borrow().ranges.get(&key).cloned();
                let (promise, slot) = if let Some(hit) = existing {
                    store.telemetry.borrow_mut().cache_hits += 1;
                    hit
                } else {
                    store.telemetry.borrow_mut().cache_misses += 1;
                    let slot: Rc<RefCell<Option<Result<RangeResponse, ClonedIoError>>>> =
                        Rc::new(RefCell::new(None));
                    let slot_w = Rc::clone(&slot);
                    let inner = store.inner.clone();
                    let telemetry = Rc::clone(&store.telemetry);
                    let in_flight = Rc::clone(&store.in_flight);
                    let key_w = key.clone();
                    let uri_w = uri_owned.clone();
                    let p = future_to_promise(async move {
                        let res = inner
                            .get_range_validated(&uri_w, offset, len, validator_owned.as_ref())
                            .await;
                        let stored = match res {
                            Ok(rr) => {
                                telemetry.borrow_mut().remote_bytes_fetched += rr.bytes.len() as u64;
                                Ok(rr)
                            }
                            Err(e) => Err(ClonedIoError::from_io(&e)),
                        };
                        *slot_w.borrow_mut() = Some(stored);
                        in_flight.borrow_mut().ranges.remove(&key_w);
                        Ok(JsValue::UNDEFINED)
                    });
                    store
                        .in_flight
                        .borrow_mut()
                        .ranges
                        .insert(key, (p.clone(), Rc::clone(&slot)));
                    (p, slot)
                };

                let _ = JsFuture::from(promise).await;
                let res = slot.borrow().clone().unwrap_or_else(|| {
                    Err(ClonedIoError::Transport(
                        "in-flight range promise resolved without outcome".into(),
                    ))
                });
                res.map_err(ClonedIoError::into_io)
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
                    let total = local.len() as u64;
                    let n = usize::try_from(suffix_len)
                        .unwrap_or(usize::MAX)
                        .min(local.len());
                    return Ok(Some(RangeResponse {
                        bytes: local.slice(local.len() - n..),
                        etag: None,
                        last_modified: None,
                        total_size: Some(total),
                    }));
                }

                let key = (uri_owned.clone(), suffix_len);
                let existing = store.in_flight.borrow().suffixes.get(&key).cloned();
                let (promise, slot) = if let Some(hit) = existing {
                    store.telemetry.borrow_mut().cache_hits += 1;
                    hit
                } else {
                    store.telemetry.borrow_mut().cache_misses += 1;
                    let slot: Rc<RefCell<Option<Result<Option<RangeResponse>, ClonedIoError>>>> =
                        Rc::new(RefCell::new(None));
                    let slot_w = Rc::clone(&slot);
                    let inner = store.inner.clone();
                    let telemetry = Rc::clone(&store.telemetry);
                    let in_flight = Rc::clone(&store.in_flight);
                    let key_w = key.clone();
                    let uri_w = uri_owned.clone();
                    let p = future_to_promise(async move {
                        let res = inner.get_suffix(&uri_w, suffix_len).await;
                        let stored = match res {
                            Ok(Some(rr)) => {
                                telemetry.borrow_mut().remote_bytes_fetched += rr.bytes.len() as u64;
                                Ok(Some(rr))
                            }
                            Ok(None) => Ok(None),
                            Err(e) => Err(ClonedIoError::from_io(&e)),
                        };
                        *slot_w.borrow_mut() = Some(stored);
                        in_flight.borrow_mut().suffixes.remove(&key_w);
                        Ok(JsValue::UNDEFINED)
                    });
                    store
                        .in_flight
                        .borrow_mut()
                        .suffixes
                        .insert(key, (p.clone(), Rc::clone(&slot)));
                    (p, slot)
                };

                let _ = JsFuture::from(promise).await;
                let res = slot.borrow().clone().unwrap_or_else(|| {
                    Err(ClonedIoError::Transport(
                        "in-flight suffix promise resolved without outcome".into(),
                    ))
                });
                res.map_err(ClonedIoError::into_io)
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

                let existing = store.in_flight.borrow().sizes.get(&uri_owned).cloned();
                let (promise, slot) = if let Some(hit) = existing {
                    store.telemetry.borrow_mut().cache_hits += 1;
                    hit
                } else {
                    store.telemetry.borrow_mut().cache_misses += 1;
                    let slot: Rc<RefCell<Option<Result<Option<u64>, ClonedIoError>>>> =
                        Rc::new(RefCell::new(None));
                    let slot_w = Rc::clone(&slot);
                    let inner = store.inner.clone();
                    let in_flight = Rc::clone(&store.in_flight);
                    let uri_w = uri_owned.clone();
                    let p = future_to_promise(async move {
                        let stored = inner
                            .get_size(&uri_w)
                            .await
                            .map_err(|e| ClonedIoError::from_io(&e));
                        *slot_w.borrow_mut() = Some(stored);
                        in_flight.borrow_mut().sizes.remove(&uri_w);
                        Ok(JsValue::UNDEFINED)
                    });
                    store
                        .in_flight
                        .borrow_mut()
                        .sizes
                        .insert(uri_owned, (p.clone(), Rc::clone(&slot)));
                    (p, slot)
                };

                let _ = JsFuture::from(promise).await;
                let res = slot.borrow().clone().unwrap_or_else(|| {
                    Err(ClonedIoError::Transport(
                        "in-flight size promise resolved without outcome".into(),
                    ))
                });
                res.map_err(ClonedIoError::into_io)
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
                    if local.len() > max_bytes {
                        return Err(IoError::ResponseTooLarge {
                            limit: max_bytes,
                            actual: Some(local.len() as u64),
                        });
                    }
                    return Ok(local);
                }

                let key = (uri_owned.clone(), max_bytes);
                let existing = store.in_flight.borrow().capped.get(&key).cloned();
                let (promise, slot) = if let Some(hit) = existing {
                    store.telemetry.borrow_mut().cache_hits += 1;
                    hit
                } else {
                    store.telemetry.borrow_mut().cache_misses += 1;
                    let slot: Rc<RefCell<Option<Result<Bytes, ClonedIoError>>>> =
                        Rc::new(RefCell::new(None));
                    let slot_w = Rc::clone(&slot);
                    let inner = store.inner.clone();
                    let telemetry = Rc::clone(&store.telemetry);
                    let in_flight = Rc::clone(&store.in_flight);
                    let key_w = key.clone();
                    let uri_w = uri_owned.clone();
                    let p = future_to_promise(async move {
                        let res = inner.get_bytes_capped(&uri_w, max_bytes).await;
                        let stored = match res {
                            Ok(bytes) => {
                                telemetry.borrow_mut().remote_bytes_fetched += bytes.len() as u64;
                                Ok(bytes)
                            }
                            Err(e) => Err(ClonedIoError::from_io(&e)),
                        };
                        *slot_w.borrow_mut() = Some(stored);
                        in_flight.borrow_mut().capped.remove(&key_w);
                        Ok(JsValue::UNDEFINED)
                    });
                    store
                        .in_flight
                        .borrow_mut()
                        .capped
                        .insert(key, (p.clone(), Rc::clone(&slot)));
                    (p, slot)
                };

                let _ = JsFuture::from(promise).await;
                let res = slot.borrow().clone().unwrap_or_else(|| {
                    Err(ClonedIoError::Transport(
                        "in-flight capped-get promise resolved without outcome".into(),
                    ))
                });
                res.map_err(ClonedIoError::into_io)
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod imp {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, RwLock};

    use cogzilla_io::MemoryByteStore;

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
        local: Arc<RwLock<HashMap<String, Bytes>>>,
        telemetry: Arc<AtomicTelemetry>,
    }

    impl WasmByteStore {
        pub fn new() -> Self {
            Self {
                inner: MemoryByteStore::new(),
                local: Arc::new(RwLock::new(HashMap::new())),
                telemetry: Arc::new(AtomicTelemetry::default()),
            }
        }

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
            let store = self.clone();
            let uri_owned = uri.to_string();
            async move {
                if let Some(local) = store.lookup_local(&uri_owned) {
                    let total = local.len() as u64;
                    let s = usize::try_from(offset).unwrap_or(usize::MAX).min(local.len());
                    let e = usize::try_from(offset.saturating_add(len))
                        .unwrap_or(usize::MAX)
                        .min(local.len());
                    let slice = if s < e { local.slice(s..e) } else { Bytes::new() };
                    return Ok(RangeResponse {
                        bytes: slice,
                        etag: None,
                        last_modified: None,
                        total_size: Some(total),
                    });
                }
                store.telemetry.cache_misses.fetch_add(1, Ordering::Relaxed);
                let rr = store.inner.get_range(&uri_owned, offset, len).await?;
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
                    let total = local.len() as u64;
                    let n = usize::try_from(suffix_len)
                        .unwrap_or(usize::MAX)
                        .min(local.len());
                    return Ok(Some(RangeResponse {
                        bytes: local.slice(local.len() - n..),
                        etag: None,
                        last_modified: None,
                        total_size: Some(total),
                    }));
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
                    if local.len() > max_bytes {
                        return Err(IoError::ResponseTooLarge {
                            limit: max_bytes,
                            actual: Some(local.len() as u64),
                        });
                    }
                    return Ok(local);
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
