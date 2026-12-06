//! Browser/WASM [`ByteStore`] + [`CogBlockStore`] + [`ZarrByteStore`] implementation.
//!
//! - On `wasm32`: wraps `cogzilla_tiler::FetchByteStore` with single-flight `Promise` coalescing
//!   for concurrent MapLibre tile fetches, a `local://` in-memory drag-and-drop overlay, and
//!   telemetry counters (`cache_hits`, `cache_misses`, `remote_bytes_fetched`).
//! - On native host targets (unit/parity tests): wraps [`cogzilla_tiler::MemoryByteStore`] with the
//!   same `local://` overlay and telemetry surface.

use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;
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

const MAX_RELOAD_PREFIXES: usize = 64;
const MAX_REVALIDATED_KEYS_PER_PREFIX: usize = 4096;

/// Normalize a store base URL into a path-boundary-safe prefix so `.../a.zarr` matches
/// `.../a.zarr/...` (and `.../a.zarr?...`) and never matches `.../a.zarr2/...`.
fn normalize_reload_prefix(base_url: &str) -> Option<String> {
    let without_frag = base_url.split('#').next().unwrap_or(base_url);
    let without_query = without_frag.split('?').next().unwrap_or(without_frag);
    let trimmed = without_query.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return None;
    }
    Some(trimmed.to_string())
}

fn uri_matches_prefix(uri: &str, normalized_prefix: &str) -> bool {
    let Some(rest) = uri.strip_prefix(normalized_prefix) else {
        return false;
    };
    rest.is_empty() || rest.starts_with('/') || rest.starts_with('?') || rest.starts_with('#')
}

#[derive(Default)]
struct PrefixReloadEntry {
    revision: u64,
    revalidated: FxHashSet<String>,
    order: VecDeque<String>,
}

impl PrefixReloadEntry {
    fn new(revision: u64) -> Self {
        Self {
            revision,
            revalidated: FxHashSet::default(),
            order: VecDeque::new(),
        }
    }

    fn record_revalidated(&mut self, key: &str) {
        if self.revalidated.contains(key) {
            return;
        }
        if self.revalidated.len() >= MAX_REVALIDATED_KEYS_PER_PREFIX
            && let Some(oldest) = self.order.pop_front()
        {
            self.revalidated.remove(&oldest);
        }
        let owned = key.to_string();
        self.revalidated.insert(owned.clone());
        self.order.push_back(owned);
    }
}

#[derive(Clone, Debug)]
struct ReloadTicket {
    matched: Vec<(String, u64)>,
}

/// Bounded per-prefix reload-once tracker.
///
/// When a dynamic Zarr store (`latest`) rolls over to a new revision at the same URL prefix,
/// calling [`Self::mark_prefix`] forces the next fetch of each URL under that prefix to bypass
/// `SharedFetchPool` and browser HTTP caches via `cache: "reload"`. Once a URL succeeds, it is
/// recorded for that prefix revision so subsequent fetches return to normal cached mode (#1888).
#[derive(Default)]
struct PrefixReloadState {
    next_revision: u64,
    prefixes: FxHashMap<String, PrefixReloadEntry>,
}

impl PrefixReloadState {
    fn mark_prefix(&mut self, base_url: &str) {
        let Some(prefix) = normalize_reload_prefix(base_url) else {
            return;
        };
        self.next_revision = self.next_revision.wrapping_add(1).max(1);
        let rev = self.next_revision;
        self.prefixes.insert(prefix, PrefixReloadEntry::new(rev));
        if self.prefixes.len() > MAX_RELOAD_PREFIXES
            && let Some(oldest_key) = self
                .prefixes
                .iter()
                .min_by_key(|(_, entry)| entry.revision)
                .map(|(k, _)| k.clone())
        {
            self.prefixes.remove(&oldest_key);
        }
    }

    fn clear(&mut self) {
        self.prefixes.clear();
    }

    fn check_needs_reload(&self, uri: &str, reval_key: &str) -> Option<ReloadTicket> {
        if self.prefixes.is_empty() {
            return None;
        }
        let mut matched = Vec::new();
        for (prefix, entry) in &self.prefixes {
            if uri_matches_prefix(uri, prefix) && !entry.revalidated.contains(reval_key) {
                matched.push((prefix.clone(), entry.revision));
            }
        }
        if matched.is_empty() {
            None
        } else {
            Some(ReloadTicket { matched })
        }
    }

    fn mark_revalidated(&mut self, reval_key: &str, ticket: &ReloadTicket) {
        for (prefix, rev) in &ticket.matched {
            if let Some(entry) = self.prefixes.get_mut(prefix)
                && entry.revision == *rev
            {
                entry.record_revalidated(reval_key);
            }
        }
    }
}

#[cfg(target_arch = "wasm32")]
struct SharedCell<T>(std::rc::Rc<std::cell::RefCell<T>>);

#[cfg(not(target_arch = "wasm32"))]
struct SharedCell<T>(std::sync::Arc<std::sync::RwLock<T>>);

impl<T> Clone for SharedCell<T> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<T: Default> Default for SharedCell<T> {
    fn default() -> Self {
        #[cfg(target_arch = "wasm32")]
        {
            Self(std::rc::Rc::new(std::cell::RefCell::new(T::default())))
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            Self(std::sync::Arc::new(std::sync::RwLock::new(T::default())))
        }
    }
}

impl<T> SharedCell<T> {
    #[inline]
    fn read<R>(&self, f: impl FnOnce(&T) -> R) -> R {
        #[cfg(target_arch = "wasm32")]
        {
            f(&self.0.borrow())
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            f(&self.0.read().unwrap_or_else(|e| e.into_inner()))
        }
    }

    #[inline]
    fn write<R>(&self, f: impl FnOnce(&mut T) -> R) -> R {
        #[cfg(target_arch = "wasm32")]
        {
            f(&mut self.0.borrow_mut())
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            f(&mut self.0.write().unwrap_or_else(|e| e.into_inner()))
        }
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum ReloadPolicy {
    #[default]
    Normal,
    AlwaysReload,
    IgnorePrefixReload,
}

enum ReloadTrigger {
    Always,
    PrefixOnce(ReloadTicket),
}

/// Browser/host byte store with `local://` overlay, per-prefix reload-once tracking,
/// and telemetry counters (`cache_hits`, `cache_misses`, `remote_bytes_fetched`).
///
/// - On `wasm32`: wraps `cogzilla_tiler::FetchByteStore` with lazy `Blob`/`File.slice()`
///   local handles, single-flight `Promise` coalescing, and cross-tile range coalescing.
/// - On native host targets: wraps [`cogzilla_tiler::MemoryByteStore`] with reload URI recording.
#[derive(Clone, Default)]
pub struct WasmByteStore {
    backend: imp::Backend,
    local: SharedCell<FxHashMap<String, Bytes>>,
    telemetry: SharedCell<StoreTelemetrySnapshot>,
    reload_policy: ReloadPolicy,
    reload_prefixes: SharedCell<PrefixReloadState>,
}

impl WasmByteStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Return a shallow clone that bypasses local range/in-flight caches and sets
    /// `RequestInit.cache = "reload"` on every browser `fetch()` call (recorded in
    /// `reload_uris()` on host targets for unit testing).
    pub fn with_cache_reload(&self) -> Self {
        Self {
            backend: self.backend.with_cache_reload(),
            local: self.local.clone(),
            telemetry: self.telemetry.clone(),
            reload_policy: ReloadPolicy::AlwaysReload,
            reload_prefixes: self.reload_prefixes.clone(),
        }
    }

    /// Return a shallow clone that ignores per-prefix `latest` reload-once marks so static
    /// selectors never issue `cache: "reload"` fetches.
    pub fn without_prefix_reload(&self) -> Self {
        let mut cloned = self.clone();
        cloned.reload_policy = ReloadPolicy::IgnorePrefixReload;
        cloned
    }

    /// Mark a store base URL prefix so the next fetch of each URL under that prefix
    /// sends `cache: "reload"` once before returning to normal cached fetches.
    pub fn mark_prefix_needs_reload(&self, base_url: &str) {
        self.reload_prefixes.write(|p| p.mark_prefix(base_url));
        self.backend.on_mark_prefix_reload(base_url);
    }

    /// Clear all active per-prefix reload-once state.
    pub fn clear_reload_prefixes(&self) {
        self.reload_prefixes.write(PrefixReloadState::clear);
    }

    fn reload_trigger(&self, uri: &str, reval_key: &str) -> Option<ReloadTrigger> {
        match self.reload_policy {
            ReloadPolicy::AlwaysReload => Some(ReloadTrigger::Always),
            ReloadPolicy::IgnorePrefixReload => None,
            ReloadPolicy::Normal => self
                .reload_prefixes
                .read(|p| p.check_needs_reload(uri, reval_key))
                .map(ReloadTrigger::PrefixOnce),
        }
    }

    fn mark_revalidated(&self, reval_key: &str, ticket: &ReloadTicket) {
        self.reload_prefixes
            .write(|p| p.mark_revalidated(reval_key, ticket));
    }

    pub fn coalescer_config(&self) -> CoalescerConfig {
        self.backend.coalescer_config()
    }

    pub fn set_coalescer_config(&self, cfg: CoalescerConfig) {
        self.backend.set_coalescer_config(cfg);
    }

    pub fn compressed_range_cache_bytes(&self) -> usize {
        self.backend.compressed_range_cache_bytes()
    }

    pub fn set_compressed_range_cache_bytes(&self, max_bytes: usize) {
        self.backend.set_compressed_range_cache_bytes(max_bytes);
    }

    pub fn clear_compressed_range_cache(&self) {
        self.backend.clear_compressed_range_cache();
    }

    /// Evict cached compressed ranges and known total size for a single URI
    /// (e.g. after `IoError::SourceChanged` on mid-flight ETag rotation), and detach
    /// any pre-invalidation in-flight promises for that URI.
    pub fn invalidate_uri(&self, uri: &str) {
        self.backend.invalidate_uri(uri);
    }

    pub fn register_local(&self, uri: impl Into<String>, bytes: impl Into<Bytes>) {
        let key = uri.into();
        self.backend.remove_local_blob(&key);
        self.local.write(|m| {
            m.insert(key, bytes.into());
        });
    }

    pub fn remove_local(&self, uri: &str) -> Option<Bytes> {
        self.backend.remove_local_blob(uri);
        self.local.write(|m| m.remove(uri))
    }

    pub fn clear_local(&self) {
        self.local.write(FxHashMap::clear);
        self.backend.clear_local_blobs();
    }

    pub fn snapshot_telemetry(&self) -> StoreTelemetrySnapshot {
        self.telemetry.read(|t| *t)
    }

    fn lookup_local(&self, uri: &str) -> Option<Bytes> {
        self.local.read(|m| m.get(uri).cloned())
    }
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

    impl InFlight {
        fn detach_uri(&mut self, uri: &str) {
            self.ranges.retain(|k, _| k.0 != uri);
            self.suffixes.retain(|k, _| k.0 != uri);
            self.capped.retain(|k, _| k.0 != uri);
            self.sizes.retain(|k, _| k != uri);
        }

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
        inner: FetchByteStore,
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

        pub(super) fn on_mark_prefix_reload(&self, base_url: &str) {
            if let Some(prefix) = normalize_reload_prefix(base_url) {
                self.in_flight.borrow_mut().detach_prefix(&prefix);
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

        pub(super) fn set_compressed_range_cache_bytes(&self, max_bytes: usize) {
            self.coalescer
                .range_cache()
                .borrow_mut()
                .set_max_bytes(max_bytes);
        }

        pub(super) fn clear_compressed_range_cache(&self) {
            self.coalescer.range_cache().borrow_mut().clear();
        }

        pub(super) fn invalidate_uri(&self, uri: &str) {
            self.coalescer
                .range_cache()
                .borrow_mut()
                .invalidate_uri(uri);
            self.inner.invalidate_known_size(uri);
            self.in_flight.borrow_mut().detach_uri(uri);
        }

        pub(super) fn remove_local_blob(&self, uri: &str) {
            self.local_blobs.borrow_mut().remove(uri);
        }

        pub(super) fn clear_local_blobs(&self) {
            self.local_blobs.borrow_mut().clear();
        }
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
        pub fn register_local_blob(&self, uri: impl Into<String>, blob: web_sys::Blob) {
            let key = uri.into();
            self.local.write(|m| {
                m.remove(&key);
            });
            self.backend.local_blobs.borrow_mut().insert(key, blob);
        }

        fn lookup_local_blob(&self, uri: &str) -> Option<web_sys::Blob> {
            self.backend.local_blobs.borrow().get(uri).cloned()
        }

        async fn run_reload<T, Fut>(
            &self,
            uri: &str,
            reval_key: &str,
            trigger: ReloadTrigger,
            fetch: impl FnOnce(FetchByteStore) -> Fut,
            bytes_and_reval: impl FnOnce(&T) -> (u64, bool),
        ) -> Result<T, IoError>
        where
            Fut: Future<Output = Result<T, IoError>>,
        {
            let reload_inner = match trigger {
                ReloadTrigger::Always => self.backend.inner.clone(),
                ReloadTrigger::PrefixOnce(_) => self.backend.inner.with_cache_reload(),
            };
            self.invalidate_uri(uri);
            self.telemetry.write(|t| t.cache_misses += 1);
            let val = fetch(reload_inner).await?;
            let (n, should_reval) = bytes_and_reval(&val);
            if n > 0 {
                self.telemetry.write(|t| t.remote_bytes_fetched += n);
            }
            if should_reval && let ReloadTrigger::PrefixOnce(ref ticket) = trigger {
                self.mark_revalidated(reval_key, ticket);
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

            let existing = map_of(&mut self.backend.in_flight.borrow_mut())
                .get(&key)
                .cloned();
            let entry = if let Some(hit) = existing {
                self.telemetry.write(|t| t.cache_hits += 1);
                hit.subscribers.set(hit.subscribers.get().saturating_add(1));
                hit
            } else {
                self.telemetry.write(|t| t.cache_misses += 1);
                let (ac, sig) = match create_abort_controller() {
                    Some((a, s)) => (Some(a), Some(s)),
                    None => (None, None),
                };
                let outcome: Rc<RefCell<Option<Result<T, ClonedIoError>>>> =
                    Rc::new(RefCell::new(None));
                let outcome_w = Rc::clone(&outcome);
                let telemetry = self.telemetry.clone();
                let in_flight = Rc::clone(&self.backend.in_flight);
                let key_w = key.clone();
                let entry_ref: Rc<RefCell<Option<FlightSlot<T>>>> = Rc::new(RefCell::new(None));
                let entry_ref_w = Rc::clone(&entry_ref);
                let p = future_to_promise(async move {
                    let stored = match fetch(sig).await {
                        Ok(val) => {
                            let n = remote_bytes(&val);
                            if n > 0 {
                                telemetry.write(|t| t.remote_bytes_fetched += n);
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
                let reval_key = format!("{uri_owned}\0r:{offset}:{len}");
                if let Some(trigger) = store.reload_trigger(&uri_owned, &reval_key) {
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
                        .fetch_range(
                            inner,
                            uri_owned.clone(),
                            offset,
                            len,
                            validator_owned,
                            move |n| telemetry.write(|t| t.remote_bytes_fetched += n),
                        )
                        .await
                } else {
                    let key: RangeFlightKey = (
                        uri_owned.clone(),
                        offset,
                        len,
                        validator_owned.as_ref().and_then(|v| v.etag.clone()),
                        validator_owned.as_ref().and_then(|v| v.last_modified.clone()),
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
                let cfg = store.backend.coalescer.config();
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
                let reval_key = format!("{uri_owned}\0s:{suffix_len}");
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
                let reval_key = format!("{uri_owned}\0size");
                if let Some(trigger) = store.reload_trigger(&uri_owned, &reval_key) {
                    return store
                        .run_reload(
                            &uri_owned,
                            &reval_key,
                            trigger,
                            |inner| {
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
}

#[cfg(not(target_arch = "wasm32"))]
mod imp {
    use super::*;
    use cogzilla_tiler::MemoryByteStore;

    #[derive(Clone, Default)]
    pub(super) struct Backend {
        inner: MemoryByteStore,
        coalescer_config: SharedCell<CoalescerConfig>,
        reload_uris: SharedCell<Vec<String>>,
    }

    impl Backend {
        pub(super) fn with_cache_reload(&self) -> Self {
            self.clone()
        }

        pub(super) fn on_mark_prefix_reload(&self, _base_url: &str) {}

        pub(super) fn coalescer_config(&self) -> CoalescerConfig {
            self.coalescer_config.read(|c| *c)
        }

        pub(super) fn set_coalescer_config(&self, cfg: CoalescerConfig) {
            self.coalescer_config.write(|c| *c = cfg);
        }

        pub(super) fn compressed_range_cache_bytes(&self) -> usize {
            crate::range_cache::DEFAULT_COMPRESSED_RANGE_CACHE_BYTES
        }

        pub(super) fn set_compressed_range_cache_bytes(&self, _max_bytes: usize) {}

        pub(super) fn clear_compressed_range_cache(&self) {}

        pub(super) fn invalidate_uri(&self, _uri: &str) {}

        pub(super) fn remove_local_blob(&self, _uri: &str) {}

        pub(super) fn clear_local_blobs(&self) {}
    }

    impl WasmByteStore {
        /// URIs fetched through a `with_cache_reload()` handle (host test helper).
        pub fn reload_uris(&self) -> Vec<String> {
            self.backend.reload_uris.read(Clone::clone)
        }

        /// Clear recorded `reload_uris` (host test helper).
        pub fn clear_reload_uris(&self) {
            self.backend.reload_uris.write(Vec::clear);
        }

        /// Seed a simulated remote object for native host tests.
        pub fn insert_remote(&self, uri: impl Into<String>, bytes: impl Into<Bytes>) {
            self.backend.inner.insert(uri, bytes);
        }

        async fn run_host_fetch<T, Fut>(
            &self,
            uri: &str,
            reval_key: &str,
            fetch: Fut,
            bytes_and_reval: impl FnOnce(&T) -> (u64, bool),
        ) -> Result<T, IoError>
        where
            Fut: Future<Output = Result<T, IoError>>,
        {
            let trigger = self.reload_trigger(uri, reval_key);
            if trigger.is_some() {
                self.backend.reload_uris.write(|v| v.push(uri.to_string()));
            }
            self.telemetry.write(|t| t.cache_misses += 1);
            let val = fetch.await?;
            let (n, should_reval) = bytes_and_reval(&val);
            if n > 0 {
                self.telemetry.write(|t| t.remote_bytes_fetched += n);
            }
            if should_reval && let Some(ReloadTrigger::PrefixOnce(ref ticket)) = trigger {
                self.mark_revalidated(reval_key, ticket);
            }
            Ok(val)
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
                let reval_key = format!("{uri_owned}\0r:{offset}:{len}");
                let fut = store.backend.inner.get_range_validated(
                    &uri_owned,
                    offset,
                    len,
                    val_owned.as_ref(),
                );
                store
                    .run_host_fetch(&uri_owned, &reval_key, fut, |rr| {
                        (rr.bytes.len() as u64, true)
                    })
                    .await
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
                let reval_key = format!("{uri_owned}\0s:{suffix_len}");
                let fut = store.backend.inner.get_suffix(&uri_owned, suffix_len);
                store
                    .run_host_fetch(&uri_owned, &reval_key, fut, |res| {
                        (
                            res.as_ref().map_or(0, |rr| rr.bytes.len() as u64),
                            res.is_some(),
                        )
                    })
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
                let reval_key = format!("{uri_owned}\0size");
                let fut = store.backend.inner.get_size(&uri_owned);
                store
                    .run_host_fetch(&uri_owned, &reval_key, fut, |_| (0, true))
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
                let fut = store.backend.inner.get_bytes_capped(&uri_owned, max_bytes);
                store
                    .run_host_fetch(&uri_owned, &uri_owned, fut, |b| (b.len() as u64, true))
                    .await
            }
        }
    }
}

impl CogBlockStore for WasmByteStore {}
impl ZarrByteStore for WasmByteStore {}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn prefix_matching_respects_path_boundaries() {
        let p = normalize_reload_prefix("https://example.test/a.zarr/").unwrap();
        assert_eq!(p, "https://example.test/a.zarr");
        assert!(uri_matches_prefix("https://example.test/a.zarr", &p));
        assert!(uri_matches_prefix("https://example.test/a.zarr/zarr.json", &p));
        assert!(uri_matches_prefix(
            "https://example.test/a.zarr/temperature_2m/c/1/0/0?sig=abc",
            &p
        ));
        assert!(uri_matches_prefix("https://example.test/a.zarr?sig=abc", &p));
        assert!(!uri_matches_prefix(
            "https://example.test/a.zarr2/temperature_2m/c/1/0/0",
            &p
        ));
        assert!(!uri_matches_prefix("https://example.test/a.zarr_backup/zarr.json", &p));

        // Signed base URL normalizes cleanly to its path prefix.
        let p_signed = normalize_reload_prefix("https://example.test/a.zarr?sig=1").unwrap();
        assert_eq!(p_signed, "https://example.test/a.zarr");
    }

    #[test]
    fn prefix_reload_state_handles_rollover_races_and_bounds() {
        let mut state = PrefixReloadState::default();
        let base = "https://example.test/live.zarr";
        let chunk = "https://example.test/live.zarr/temperature_2m/c/1/0/0";

        state.mark_prefix(base);
        let t1 = state
            .check_needs_reload(chunk, chunk)
            .expect("first rollover must require reload");

        // Second rollover arrives before the first fetch completes.
        state.mark_prefix(base);
        // Completing the stale ticket must NOT suppress reload for the newer revision.
        state.mark_revalidated(chunk, &t1);
        let t2 = state
            .check_needs_reload(chunk, chunk)
            .expect("newer revision must still require reload");
        state.mark_revalidated(chunk, &t2);
        assert!(
            state.check_needs_reload(chunk, chunk).is_none(),
            "current revision must stop reloading once revalidated"
        );

        // Prefix count is strictly bounded.
        for i in 0..(MAX_RELOAD_PREFIXES + 16) {
            state.mark_prefix(&format!("https://example.test/store-{i}.zarr"));
        }
        assert!(state.prefixes.len() <= MAX_RELOAD_PREFIXES);
    }

    #[tokio::test]
    async fn wasm_byte_store_reload_once_semantics_and_transient_error_retry() {
        let store = WasmByteStore::new();
        let base = "https://example.test/a.zarr";
        let chunk = format!("{base}/temperature_2m/c/1/0/0");
        let sibling = "https://example.test/a.zarr2/temperature_2m/c/1/0/0".to_string();
        store.insert_remote(&sibling, Bytes::from_static(b"sibling"));

        store.mark_prefix_needs_reload(base);

        // Sibling prefix `a.zarr2` must NOT reload.
        let got = store.get_bytes_capped(&sibling, 1024).await.unwrap();
        assert_eq!(got, Bytes::from_static(b"sibling"));
        assert!(store.reload_uris().is_empty());

        // Missing chunk fails transiently -> must NOT be marked revalidated.
        assert!(store.get_bytes_capped(&chunk, 1024).await.is_err());
        assert_eq!(store.reload_uris(), vec![chunk.clone()]);
        store.clear_reload_uris();

        // Once the object is available, the next fetch STILL reloads once, then caches.
        store.insert_remote(&chunk, Bytes::from_static(b"v2"));
        let got = store.get_bytes_capped(&chunk, 1024).await.unwrap();
        assert_eq!(got, Bytes::from_static(b"v2"));
        assert_eq!(store.reload_uris(), vec![chunk.clone()]);
        store.clear_reload_uris();

        // Subsequent fetch in the same revision returns to normal cached mode.
        let got2 = store.get_bytes_capped(&chunk, 1024).await.unwrap();
        assert_eq!(got2, Bytes::from_static(b"v2"));
        assert!(store.reload_uris().is_empty());

        // Marking the prefix again triggers one more reload.
        store.mark_prefix_needs_reload(base);
        let _ = store.get_bytes_capped(&chunk, 1024).await.unwrap();
        assert_eq!(store.reload_uris(), vec![chunk.clone()]);
        store.clear_reload_uris();

        // `clear_reload_prefixes` clears any pending reload state.
        store.mark_prefix_needs_reload(base);
        store.clear_reload_prefixes();
        let _ = store.get_bytes_capped(&chunk, 1024).await.unwrap();
        assert!(store.reload_uris().is_empty());
    }
}
