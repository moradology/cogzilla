//! Browser/WASM [`ByteStore`] + [`CogBlockStore`] implementation.
//!
//! - On `wasm32`: wraps `cogzilla_tiler::FetchByteStore` with single-flight `Promise` coalescing
//!   for concurrent MapLibre tile fetches, a `local://` in-memory drag-and-drop overlay, and
//!   telemetry counters (`cache_hits`, `cache_misses`, `remote_bytes_fetched`).
//! - On native host targets (unit/parity tests): wraps [`cogzilla_tiler::MemoryByteStore`] with the
//!   same `local://` overlay and telemetry surface.

use rustc_hash::FxHashMap;
#[cfg(feature = "zarr")]
use rustc_hash::FxHashSet;
#[cfg(feature = "zarr")]
use std::collections::VecDeque;
use std::future::Future;
use std::sync::{Arc, Weak};
use std::time::Duration;

use crate::engine::FreshnessClock;

use bytes::Bytes;
#[cfg(target_arch = "wasm32")]
use cogzilla_tiler::RemoteValidator;
use cogzilla_tiler::{
    ByteStore, CogBlockStore, IoError, MaybeSend, RangeResponse, check_bytes_capped,
    slice_bytes_range, slice_bytes_suffix,
};

use crate::coalescer::CoalescerConfig;

/// Telemetry snapshot from [`WasmByteStore`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StoreTelemetrySnapshot {
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub remote_bytes_fetched: u64,
}

/// Compressed HTTP byte-range cache snapshot (`#1494`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CompressedRangeCacheStats {
    pub used_bytes: usize,
    pub max_bytes: usize,
    pub hits: u64,
}

fn checked_range_end(offset: u64, len: u64) -> Result<u64, IoError> {
    offset
        .checked_add(len)
        .ok_or_else(|| IoError::InvalidUri(format!("byte range {offset}+{len} overflows u64")))
}

fn slice_local_range(local: &Bytes, offset: u64, len: u64) -> RangeResponse {
    let total = local.len() as u64;
    RangeResponse {
        bytes: slice_bytes_range(local, offset, len),
        etag: None,
        last_modified: None,
        total_size: Some(total),
    }
}

fn slice_local_suffix(local: &Bytes, suffix_len: u64) -> RangeResponse {
    let total = local.len() as u64;
    RangeResponse {
        bytes: slice_bytes_suffix(local, suffix_len),
        etag: None,
        last_modified: None,
        total_size: Some(total),
    }
}

#[cfg(feature = "zarr")]
const MAX_RELOAD_PREFIXES: usize = 64;
#[cfg(feature = "zarr")]
const MAX_REVALIDATED_KEYS_PER_PREFIX: usize = 4096;

/// Normalize a store base URL into a path-boundary-safe prefix so `.../a.zarr` matches
/// `.../a.zarr/...` (and `.../a.zarr?...`) and never matches `.../a.zarr2/...`.
#[cfg(feature = "zarr")]
fn normalize_reload_prefix(base_url: &str) -> Option<String> {
    let without_frag = base_url.split('#').next().unwrap_or(base_url);
    let without_query = without_frag.split('?').next().unwrap_or(without_frag);
    let trimmed = without_query.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return None;
    }
    Some(trimmed.to_string())
}

#[cfg(feature = "zarr")]
fn uri_matches_prefix(uri: &str, normalized_prefix: &str) -> bool {
    let Some(rest) = uri.strip_prefix(normalized_prefix) else {
        return false;
    };
    rest.is_empty() || rest.starts_with('/') || rest.starts_with('?') || rest.starts_with('#')
}

#[derive(Default)]
#[cfg(feature = "zarr")]
struct PrefixReloadEntry {
    revision: u64,
    revalidated: FxHashSet<String>,
    order: VecDeque<String>,
}

#[cfg(feature = "zarr")]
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
#[cfg(feature = "zarr")]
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
#[cfg(feature = "zarr")]
struct PrefixReloadState {
    next_revision: u64,
    prefixes: FxHashMap<String, PrefixReloadEntry>,
}

#[cfg(feature = "zarr")]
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

/// Sources retired by [`WasmByteStore`], as reported to an [`InvalidationHook`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Invalidation<'a> {
    Uri(&'a str),
    /// Every URI at or below a store base URL.
    #[cfg(feature = "zarr")]
    Prefix(&'a str),
    All,
}

/// Tells the installed transport to detach its own shared fetches (`#3513`).
#[cfg(target_arch = "wasm32")]
pub type InvalidationHook = std::rc::Rc<dyn Fn(Invalidation<'_>)>;
#[cfg(not(target_arch = "wasm32"))]
pub type InvalidationHook = Arc<dyn Fn(Invalidation<'_>) + Send + Sync>;

/// Injectable `fetch` transport.
#[cfg(target_arch = "wasm32")]
pub type FetchFn = js_sys::Function;
/// Stand-in for the JS `fetch` function, which host targets cannot call.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FetchFn;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum ReloadPolicy {
    #[default]
    Normal,
    AlwaysReload,
    ReloadEvictedCog,
    #[cfg(feature = "zarr")]
    IgnorePrefixReload,
}

enum ReloadTrigger {
    Always,
    #[cfg(feature = "zarr")]
    PrefixOnce(ReloadTicket),
}

struct CogFreshness {
    checked: FreshnessClock,
    max_age: Duration,
    total_size: Option<u64>,
    current: Option<bool>,
}

struct CogEntry {
    handle: Weak<cogzilla_tiler::OpenedCog>,
    freshness: Arc<futures_util::lock::Mutex<CogFreshness>>,
}

fn response_max_age(header: Option<&str>) -> Duration {
    let mut limit = Duration::MAX;
    for directive in header.unwrap_or_default().split(',') {
        let (name, value) = directive
            .trim()
            .split_once('=')
            .unwrap_or((directive.trim(), ""));
        let name = name.trim();
        if name.eq_ignore_ascii_case("no-store") || name.eq_ignore_ascii_case("no-cache") {
            return Duration::ZERO;
        }
        if name.eq_ignore_ascii_case("max-age") {
            let seconds = value.trim().trim_matches('"').parse().unwrap_or(0);
            limit = limit.min(Duration::from_secs(seconds));
        }
    }
    limit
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
    cog_entries: SharedCell<FxHashMap<u64, CogEntry>>,
    cog_ttl: SharedCell<Option<Duration>>,
    local: SharedCell<FxHashMap<String, Bytes>>,
    telemetry: SharedCell<StoreTelemetrySnapshot>,
    reload_policy: ReloadPolicy,
    invalidation_hook: SharedCell<Option<InvalidationHook>>,
    #[cfg(feature = "zarr")]
    reload_prefixes: SharedCell<PrefixReloadState>,
}

impl WasmByteStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` when `uri` is backed by an in-memory [`Bytes`] buffer (as opposed to an
    /// async HTTP `fetch()` or `Blob.slice()` source), allowing batch renders to execute on the
    /// stack without per-tile `FuturesUnordered` task allocations.
    pub(crate) fn is_in_memory_local(&self, uri: &str) -> bool {
        self.local.read(|m| m.contains_key(uri))
    }

    /// Return a shallow clone that bypasses local range/in-flight caches and sets
    /// `RequestInit.cache = "reload"` on every browser `fetch()` call (recorded in
    /// `reload_uris()` on host targets for unit testing).
    pub fn with_cache_reload(&self) -> Self {
        Self {
            backend: self.backend.with_cache_reload(),
            reload_policy: ReloadPolicy::AlwaysReload,
            ..self.clone()
        }
    }

    /// Return a shallow clone that ignores per-prefix `latest` reload-once marks so static
    /// selectors never issue `cache: "reload"` fetches.
    #[cfg(feature = "zarr")]
    pub fn without_prefix_reload(&self) -> Self {
        let mut cloned = self.clone();
        cloned.reload_policy = ReloadPolicy::IgnorePrefixReload;
        cloned
    }

    /// Mark a store base URL prefix so the next fetch of each URL under that prefix
    /// sends `cache: "reload"` once before returning to normal cached fetches.
    #[cfg(feature = "zarr")]
    pub fn mark_prefix_needs_reload(&self, base_url: &str) {
        if let Some(prefix) = normalize_reload_prefix(base_url) {
            self.notify_invalidation(Invalidation::Prefix(&prefix));
        }
        self.reload_prefixes.write(|p| p.mark_prefix(base_url));
        self.backend.on_mark_prefix_reload(base_url);
    }

    /// Clear all active per-prefix reload-once state.
    #[cfg(feature = "zarr")]
    pub fn clear_reload_prefixes(&self) {
        self.reload_prefixes.write(PrefixReloadState::clear);
    }

    fn reload_trigger(&self, uri: &str, reval_key: &str) -> Option<ReloadTrigger> {
        #[cfg(not(feature = "zarr"))]
        let _ = (uri, reval_key);
        match self.reload_policy {
            #[cfg(not(feature = "zarr"))]
            ReloadPolicy::Normal => None,
            ReloadPolicy::AlwaysReload | ReloadPolicy::ReloadEvictedCog => {
                Some(ReloadTrigger::Always)
            }
            #[cfg(feature = "zarr")]
            ReloadPolicy::IgnorePrefixReload => None,
            #[cfg(feature = "zarr")]
            ReloadPolicy::Normal => self
                .reload_prefixes
                .read(|p| p.check_needs_reload(uri, reval_key))
                .map(ReloadTrigger::PrefixOnce),
        }
    }

    #[cfg(feature = "zarr")]
    fn mark_revalidated(&self, reval_key: &str, ticket: &ReloadTicket) {
        self.reload_prefixes
            .write(|p| p.mark_revalidated(reval_key, ticket));
    }

    /// Set the maximum time a warm COG can be reused without probing its source.
    pub fn set_cog_latest_ttl(&self, ttl: Duration) {
        self.cog_ttl.write(|value| *value = Some(ttl));
    }

    /// Maximum reuse interval for cacheable COGs (60 seconds by default).
    pub fn cog_latest_ttl(&self) -> Duration {
        self.cog_ttl
            .read(|value| value.unwrap_or(Duration::from_secs(60)))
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

    pub fn compressed_range_cache_stats(&self) -> CompressedRangeCacheStats {
        self.backend.compressed_range_cache_stats()
    }

    /// Replace the transport and drop the invalidation hook, which belongs to the old one.
    pub fn set_fetch(&self, fetch_fn: Option<FetchFn>) {
        self.set_invalidation_hook(None);
        self.backend.set_fetch(fetch_fn);
    }

    pub fn custom_fetch(&self) -> Option<FetchFn> {
        self.backend.custom_fetch()
    }

    /// Return an empty store with this one's settings, transport, and invalidation hook.
    pub fn fresh_with_same_config(&self) -> Self {
        let store = Self::new();
        store.set_cog_latest_ttl(self.cog_latest_ttl());
        store.set_coalescer_config(self.coalescer_config());
        store.set_compressed_range_cache_bytes(self.compressed_range_cache_bytes());
        store.set_fetch(self.custom_fetch());
        // After `set_fetch`, which clears the hook.
        store.set_invalidation_hook(self.invalidation_hook());
        store
    }

    pub fn set_compressed_range_cache_bytes(&self, max_bytes: usize) {
        self.backend.set_compressed_range_cache_bytes(max_bytes);
    }

    pub fn clear_compressed_range_cache(&self) {
        self.backend.clear_compressed_range_cache();
    }

    /// Evict cached compressed ranges and known total size for a single URI
    /// (e.g. after `IoError::SourceChanged` on mid-flight ETag rotation), and detach
    /// any pre-invalidation in-flight promises for that URI, here and in the transport.
    pub fn invalidate_uri(&self, uri: &str) {
        self.notify_invalidation(Invalidation::Uri(uri));
        self.backend.invalidate_uri(uri);
    }

    /// [`Self::invalidate_uri`] for every source.
    pub fn invalidate_all(&self) {
        self.notify_invalidation(Invalidation::All);
        self.backend.invalidate_all();
    }

    /// Install or clear the hook through which a transport that shares fetches learns of
    /// invalidations. It is shared by all clones, is cleared by [`Self::set_fetch`], and must
    /// not call back into the store.
    pub fn set_invalidation_hook(&self, hook: Option<InvalidationHook>) {
        self.invalidation_hook.write(|slot| *slot = hook);
    }

    pub fn invalidation_hook(&self) -> Option<InvalidationHook> {
        self.invalidation_hook.read(Clone::clone)
    }

    /// Runs before local state is retired, so no read of the new generation can reach the
    /// transport while it still shares fetches of the old one.
    fn notify_invalidation(&self, what: Invalidation<'_>) {
        if let Some(hook) = self.invalidation_hook() {
            hook(what);
        }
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

mod cog;

#[cfg(target_arch = "wasm32")]
#[path = "store/backend_wasm.rs"]
mod imp;

#[cfg(not(target_arch = "wasm32"))]
#[path = "store/backend_native.rs"]
mod imp;

#[cfg(all(test, feature = "zarr", not(target_arch = "wasm32")))]
mod tests;
