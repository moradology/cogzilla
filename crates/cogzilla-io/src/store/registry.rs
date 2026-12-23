use super::SourceFreshness;
use super::header::parse_cog_with_growing_header;
use super::header::{parse_local_cog, prefetched_single_strip};
use super::opened::{default_sparse_fill, physical_sparse_fill, resolve_exact_nodata_ints};
use super::uri::is_cloud_scheme;
use super::{INITIAL_HEADER_FETCH_BYTES, OpenedCog, next_dataset_id};
use crate::backend::IoError;
use crate::backend::{CogSource, IoMetrics};
use crate::cache::{BlockKey, SingleflightBlockCache};
use crate::disk_cache::DiskBlockCache;
use crate::limiter::OriginLimiterPool;
use crate::s3::S3Config;
use dashmap::DashMap;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32"), unix))]
pub(super) fn file_inode(meta: &std::fs::Metadata) -> u64 {
    use std::os::unix::fs::MetadataExt;
    meta.ino()
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32"), not(unix)))]
pub(super) fn file_inode(_meta: &std::fs::Metadata) -> u64 {
    0
}

#[inline]
fn canon_f64_bits(v: f64) -> u64 {
    if v == 0.0 {
        0.0f64.to_bits()
    } else {
        v.to_bits()
    }
}

/// Normalize and validate a custom URI scheme (e.g. `"mem"` or `"mycorp://"` -> `"mycorp"`).
///
/// Rejects empty, malformed RFC 3986 schemes, and `"file"` (to prevent shadowing local path
/// handling).
pub(super) fn next_scheme_mount_id() -> u64 {
    static NEXT_SCHEME_MOUNT_ID: AtomicU64 = AtomicU64::new(1);
    NEXT_SCHEME_MOUNT_ID.fetch_add(1, Ordering::Relaxed)
}

pub(super) fn normalize_custom_scheme(raw: &str) -> Result<String, IoError> {
    let trimmed = raw.trim().strip_suffix("://").unwrap_or(raw.trim());
    let lower = trimmed.to_ascii_lowercase();
    let valid = !lower.is_empty()
        && lower.as_bytes()[0].is_ascii_alphabetic()
        && lower
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'));
    if !valid {
        return Err(IoError::InvalidUri(format!(
            "invalid custom URI scheme '{raw}' (must match RFC 3986 scheme syntax [a-z][a-z0-9+.-]*)"
        )));
    }
    if lower == "file" {
        return Err(IoError::InvalidUri(
            "cannot override built-in 'file' URI scheme with a custom ByteStore".into(),
        ));
    }
    Ok(lower)
}

/// Exact collision-free cache key for [`CogStore::with_rpc`] views.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) struct RpcViewKey {
    parent_id: u64,
    scalars: [u64; 12],
    line_num_coeff: [u64; 20],
    line_den_coeff: [u64; 20],
    samp_num_coeff: [u64; 20],
    samp_den_coeff: [u64; 20],
    pixel_is_area: bool,
}

impl RpcViewKey {
    pub(super) fn new(parent_id: u64, rpc: &cogzilla_tiff::RpcCoeffs) -> Self {
        Self {
            parent_id,
            scalars: [
                canon_f64_bits(rpc.err_bias),
                canon_f64_bits(rpc.err_rand),
                canon_f64_bits(rpc.line_off),
                canon_f64_bits(rpc.samp_off),
                canon_f64_bits(rpc.lat_off),
                canon_f64_bits(rpc.long_off),
                canon_f64_bits(rpc.height_off),
                canon_f64_bits(rpc.line_scale),
                canon_f64_bits(rpc.samp_scale),
                canon_f64_bits(rpc.lat_scale),
                canon_f64_bits(rpc.long_scale),
                canon_f64_bits(rpc.height_scale),
            ],
            line_num_coeff: rpc.line_num_coeff.map(canon_f64_bits),
            line_den_coeff: rpc.line_den_coeff.map(canon_f64_bits),
            samp_num_coeff: rpc.samp_num_coeff.map(canon_f64_bits),
            samp_den_coeff: rpc.samp_den_coeff.map(canon_f64_bits),
            pixel_is_area: rpc.pixel_is_area,
        }
    }
}

pub(super) const MAX_NODATA_VIEWS: usize = 256;
pub(super) const MAX_RPC_VIEWS: usize = 256;

pub(super) struct ViewCacheEntry {
    view: Arc<OpenedCog>,
    stamp: AtomicU64,
}

/// Bounded concurrent LRU cache of derived [`OpenedCog`] views (`?nodata=` overrides and external
/// RPC sensor models). Evicts only the least-recently-used view at capacity rather than clearing
/// every warm client's view and invalidating their decoded block cache IDs (#1022).
pub(super) struct BoundedViewCache<K: Eq + std::hash::Hash + Clone> {
    map: crate::sync_map::SyncMap<K, ViewCacheEntry>,
    budget: crate::budget::EntryBudget,
}

impl<K: Eq + std::hash::Hash + Clone> BoundedViewCache<K> {
    pub(super) fn new(cap: usize) -> Self {
        Self {
            map: crate::sync_map::SyncMap::new(),
            budget: crate::budget::EntryBudget::new(cap.max(1) as u64),
        }
    }

    #[inline]
    pub(super) fn get(&self, key: &K) -> Option<Arc<OpenedCog>> {
        self.map.with_value(key, |entry| {
            self.budget.touch_hit(&entry.stamp);
            Arc::clone(&entry.view)
        })
    }

    fn get_or_insert(&self, key: K, view: Arc<OpenedCog>) -> Arc<OpenedCog> {
        let ts = self.budget.touch();
        let winner = self.map.entry_or_insert_with(
            key,
            || ViewCacheEntry {
                view,
                stamp: AtomicU64::new(ts),
            },
            |entry, _| {
                entry.stamp.store(ts, Ordering::Relaxed);
                Arc::clone(&entry.view)
            },
        );
        if (self.map.len() as u64) > self.budget.limit() {
            let target =
                crate::budget::StampedMapEvictTarget::count_bounded(&self.map, |e| &e.stamp);
            self.budget
                .evict_after_insert(&target, || self.map.len() as u64, ts);
        }
        winner
    }

    fn retain(&self, mut f: impl FnMut(&K, &Arc<OpenedCog>) -> bool) {
        self.map.retain(|k, entry| f(k, &entry.view));
    }

    fn clear(&self) {
        self.map.clear();
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.map.len()
    }

    #[cfg(test)]
    pub(super) fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}

pub(super) struct CogStoreInner {
    pub(super) store_id: u64,
    pub(super) datasets_by_name: DashMap<String, Arc<OpenedCog>, ahash::RandomState>,
    pub(super) datasets_by_uri: crate::sync_map::SyncMap<String, ViewCacheEntry>,
    pub(super) uri_flights: Arc<crate::cache::BroadcastFlight<String, OpenedCog, IoError>>,
    /// `?nodata=` views keyed by `(parent OpenedCog::id, override bits)`; see [`CogStore::with_nodata`].
    pub(super) nodata_views: BoundedViewCache<(u64, u64, Option<i64>, Option<u64>)>,
    /// External RPC views keyed by `(parent OpenedCog::id, canonical RpcCoeffs bits)`; see [`CogStore::with_rpc`].
    pub(super) rpc_views: BoundedViewCache<RpcViewKey>,
    pub(super) uri_budget: crate::budget::EntryBudget,
    pub(super) dynamic_creds: Arc<crate::s3::DynamicCredsCache>,
    pub(super) gcs_token_cache: Arc<crate::cloud::GcsTokenCache>,
    pub(super) azure_token_cache: Arc<crate::cloud::AzureTokenCache>,
    /// Custom URI scheme stores (lowercased scheme name without `://`) registered via
    /// [`crate::CogStoreBuilder::register_scheme_store`] or [`CogStore::register_scheme_store`],
    /// paired with a monotonic `mount_id` so remounting invalidates cached handles and namespaces
    /// persistent disk-cache keys (#3358).
    pub(super) scheme_stores:
        DashMap<String, (u64, Arc<dyn crate::erased::ErasedByteStore>), ahash::RandomState>,
    /// Optional catch-all fallback [`crate::ByteStore`] for any URI whose scheme is not
    /// explicitly matched in `scheme_stores` (configured via [`crate::CogStoreBuilder::fallback_store`]
    /// or [`CogStore::from_byte_store`]). Still subject to `CogStore::allowlist`.
    pub(super) fallback_store: Option<(u64, Arc<dyn crate::erased::ErasedByteStore>)>,
}

impl crate::budget::EvictTarget for CogStore {
    type Key = String;

    fn candidates(&self) -> Vec<(u64, Self::Key)> {
        self.uri_evict_target().candidates()
    }

    fn sample_candidates(
        &self,
        start_shard: usize,
        shard_count: usize,
    ) -> Option<crate::budget::SampledCandidates<Self::Key>> {
        self.uri_evict_target()
            .sample_candidates(start_shard, shard_count)
    }

    fn remove_if_cold(&self, key: &Self::Key, expected_stamp: u64) -> Option<u64> {
        self.evict_open_uri(|| {
            self.inner.datasets_by_uri.remove_if(key, |_, e| {
                e.stamp.load(Ordering::Relaxed) == expected_stamp
            })
        })
    }

    fn remove_now(&self, key: &Self::Key) -> Option<u64> {
        self.evict_open_uri(|| self.inner.datasets_by_uri.remove(key))
    }
}

type InvalidationLogEntry = (u64, Option<InvalidatedSource>);
type InvalidationLog = std::sync::Mutex<std::collections::VecDeque<InvalidationLogEntry>>;

/// Manages opened COGs (local mmap + remote HTTP/S3) and the shared singleflight block cache.
#[derive(Clone)]
pub struct CogStore {
    pub(super) inner: Arc<CogStoreInner>,
    pub cache: Arc<SingleflightBlockCache>,
    pub raw_cache: Arc<crate::cache::RawBlockCache>,
    pub disk_cache: Option<Arc<DiskBlockCache>>,
    pub(super) range_coalescer: Arc<crate::coalescer::RemoteRangeCoalescer>,
    pub upstream_limiter: Arc<OriginLimiterPool>,
    /// Bounds concurrent heavy CPU offloads (`spawn_blocking` for >2 MiB blocks, large stats/bbox)
    /// to `num_cpus` so pathological workloads never oversubscribe OS threads or starve Tokio I/O.
    pub heavy_cpu_sem: Arc<tokio::sync::Semaphore>,
    /// Process-wide transient working-memory budget shared with `TilerContext` and HTTP handlers (#1746).
    pub working_mem: Arc<cogzilla_rt::WorkingMemoryBudget>,
    pub(super) working_mem_configured: bool,
    pub client: reqwest::Client,
    /// Separate client with redirects disabled for S3/GCS/Azure so 307 region redirects are
    /// handled explicitly (with SigV4 re-signing) instead of failing the HTTP allowlist redirect hook.
    pub cloud_client: reqwest::Client,
    /// Store-scoped URL/path allowlist (defaults to [`crate::allowlist::UrlAllowlist::from_env`]).
    pub allowlist: Arc<crate::allowlist::UrlAllowlist>,
    pub(super) custom_ca_certs: Vec<reqwest::Certificate>,
    pub(super) http_connect_timeout: Duration,
    pub(super) http_read_timeout: Duration,
    pub s3_cfg: Option<S3Config>,
    #[cfg(test)]
    pub(super) gcs_cfg: Option<crate::cloud::GcsConfig>,
    pub metrics: Arc<IoMetrics>,
    /// Bounded TTL for remote source cache revalidation (default 5s).
    pub remote_cache_ttl: Duration,
    /// Monotonic counter incremented whenever any cached source is invalidated or deleted,
    /// allowing downstream caches (e.g. rendered tile cache) to flush stale entries in O(1).
    pub invalidation_epoch: Arc<AtomicU64>,
    /// Bounded log of recent `(epoch, Option<InvalidatedSource>)` events so downstream caches
    /// can evict only the invalidated URI instead of flushing every dataset's tiles (#1224).
    /// `None` marks a full store-wide flush (`clear_open_uris` / `reload_dataset`).
    pub(super) invalidation_log: Arc<InvalidationLog>,
}

/// The in-process generation of a COG source consulted by a render.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CogSourceVersion {
    pub uri: String,
    pub source_id: u64,
}

struct CogReadScope {
    store_id: u64,
    sources: HashMap<String, u64>,
    complete: bool,
}

tokio::task_local! {
    static COG_READ_SCOPE: std::cell::RefCell<CogReadScope>;
}

/// Identifies a single invalidated COG source for scoped downstream cache eviction (#1224).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InvalidatedSource {
    pub uri: String,
    pub dataset_id: u64,
    pub source_id: u64,
}

/// Result of [`CogStore::drain_invalidations_since`] describing how downstream caches should sync.
#[derive(Debug, Clone)]
pub enum InvalidationDelta {
    /// No invalidations occurred since `seen_epoch`.
    None,
    /// A store-wide flush occurred (or the caller fell behind the bounded log): flush everything.
    FullFlush { new_epoch: u64 },
    /// Only the listed sources were invalidated since `seen_epoch`.
    Scoped {
        new_epoch: u64,
        sources: Vec<InvalidatedSource>,
    },
}

const INVALIDATION_LOG_CAP: usize = 1024;

thread_local! {
    /// Invalidations this thread is forwarding to mounted stores, as
    /// `(store_id, URI, or None for every URI)`.
    static FORWARDING: std::cell::RefCell<Vec<(u64, Option<String>)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

impl std::fmt::Debug for CogStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CogStore")
            .field("cache", &self.cache)
            .field("raw_cache", &self.raw_cache)
            .field("disk_cache", &self.disk_cache.is_some())
            .field("upstream_limiter", &self.upstream_limiter)
            .field("remote_cache_ttl", &self.remote_cache_ttl)
            .field(
                "invalidation_epoch",
                &self.invalidation_epoch.load(Ordering::Relaxed),
            )
            .finish_non_exhaustive()
    }
}

impl CogStore {
    pub(super) fn cached_or_open_source(&self, uri: &str) -> Result<CogSource, IoError> {
        if let Some(src) = self
            .inner
            .datasets_by_uri
            .with_value(uri, |e| e.view.source.clone())
            .flatten()
            && !matches!(src, CogSource::LocalFile { .. })
        {
            return Ok(src);
        }
        self.open_source(uri)
    }

    pub(super) fn resolve_cog_source(&self, cog: &OpenedCog) -> Result<CogSource, IoError> {
        if let Some(src) = &cog.source {
            return Ok(src.clone());
        }
        self.open_source(&cog.uri)
    }
}

impl CogStore {
    #[inline(always)]
    fn uri_tick(&self) -> u64 {
        self.inner.uri_budget.touch()
    }

    #[inline]
    fn uri_evict_target(&self) -> crate::budget::StampedMapEvictTarget<'_, String, ViewCacheEntry> {
        crate::budget::StampedMapEvictTarget::count_bounded(&self.inner.datasets_by_uri, |e| {
            &e.stamp
        })
    }

    /// Number of currently cached opened-COG URI entries (including active opens).
    pub fn open_uri_count(&self) -> usize {
        self.inner
            .uri_flights
            .read_with(|flights| self.inner.datasets_by_uri.len() + flights)
    }

    #[inline]
    fn get_ready_uri(&self, uri: &str) -> Option<Arc<OpenedCog>> {
        self.inner.datasets_by_uri.with_value(uri, |entry| {
            self.inner.uri_budget.touch_hit(&entry.stamp);
            Arc::clone(&entry.view)
        })
    }

    #[inline]
    fn insert_ready_uri_locked(&self, uri: String, cog: Arc<OpenedCog>) -> u64 {
        let stamp = self.uri_tick();
        self.inner.datasets_by_uri.insert(
            uri,
            ViewCacheEntry {
                view: cog,
                stamp: AtomicU64::new(stamp),
            },
        );
        stamp
    }

    /// Open a local COG without publishing it in the store.
    pub fn open_local_cog_for_path(&self, path: &Path) -> Result<Arc<OpenedCog>, IoError> {
        let uri = path.to_string_lossy().to_string();
        let source = CogSource::open_local(path)?;
        let meta = source
            .local_metadata()?
            .ok_or_else(|| IoError::Fs(std::io::Error::other("missing local file descriptor")))?;
        let index = parse_local_cog(&source)?;
        let id = next_dataset_id();
        let physical_fill = physical_sparse_fill(&index);
        let sparse_fill_scalar = default_sparse_fill(&index);
        let sparse_fill = sparse_fill_scalar.map(cogzilla_raster::ScalarValue::as_f64);
        let n_ifds = index.ifds.len();
        Ok(Arc::new(OpenedCog {
            id,
            source_id: id,
            sparse_fill,
            sparse_fill_scalar,
            physical_fill,
            uri,
            index: Arc::new(index),
            validator: None,
            wgs84_bounds: std::sync::OnceLock::new(),
            physical_indices: Arc::from_iter((0..n_ifds).map(|_| std::sync::OnceLock::new())),
            source: Some(source),
            freshness: Some(SourceFreshness::Local {
                path: path.to_path_buf(),
                len: meta.len(),
                mtime: meta.modified().ok(),
                inode: file_inode(&meta),
            }),
        }))
    }

    pub fn register_local(
        &self,
        name: impl Into<String>,
        path: impl AsRef<Path>,
    ) -> Result<Arc<OpenedCog>, IoError> {
        let cog = self.open_local_cog_for_path(path.as_ref())?;
        self.register_opened_local(name.into(), &cog);
        Ok(cog)
    }

    /// Publish a previously opened local COG by name and URI.
    /// When rebinding an existing name to a different COG, advances `invalidation_epoch` so
    /// downstream encoded tile caches flush stale warm tiles for that name (#3358).
    pub fn register_opened_local(&self, name: String, cog: &Arc<OpenedCog>) {
        let uri = &cog.uri;
        let replaced = self
            .inner
            .datasets_by_name
            .insert(name, cog.clone())
            .is_some_and(|prev| prev.id != cog.id);
        self.inner.uri_flights.replace(uri, false, || {
            self.insert_ready_uri_locked(uri.clone(), cog.clone());
            if replaced {
                self.record_invalidation(None);
            }
        });
    }

    /// The COG as read with `nodata` in place of its own `GDAL_NODATA` (GDAL's nodata override,
    /// which TiTiler's `?nodata=` is): pixels equal to `nodata` are masked and pixels equal to
    /// the file's own nodata become valid data. Returns `cog` itself when there is no override or
    /// it matches the file's nodata. The view has its own id, so its decoded blocks are cached
    /// apart from the file's; views are kept per `(cog, nodata)` in a bounded LRU cache.
    pub fn with_nodata(&self, cog: &Arc<OpenedCog>, nodata: Option<f64>) -> Arc<OpenedCog> {
        self.with_nodata_exact(cog, nodata, None, None)
    }

    /// Like [`Self::with_nodata`], preserving exact `i64`/`u64` integer tokens above `2^53`
    /// (parsed directly from the query string before `f64` conversion) so `Int64`/`UInt64`
    /// nodata overrides never round to an adjacent integer ID (#1681).
    pub fn with_nodata_exact(
        &self,
        cog: &Arc<OpenedCog>,
        nodata: Option<f64>,
        exact_i64: Option<i64>,
        exact_u64: Option<u64>,
    ) -> Arc<OpenedCog> {
        let Some(nd) = nodata else { return cog.clone() };
        let (nd_i64, nd_u64) = resolve_exact_nodata_ints(nd, exact_i64, exact_u64);
        let key = (
            cog.id,
            if nd.is_nan() {
                f64::NAN.to_bits()
            } else {
                nd.to_bits()
            },
            nd_i64,
            nd_u64,
        );
        if let Some(v) = self.inner.nodata_views.get(&key) {
            return v;
        }
        let Some(view) = cog.nodata_view(nd, nd_i64, nd_u64) else {
            return cog.clone();
        };
        self.inner.nodata_views.get_or_insert(key, Arc::new(view))
    }

    /// Return a memoized view of `cog` with an external RPC00B sensor model attached (e.g. from
    /// STAC `rpc:*` metadata or `.RPB` sidecar). Repeated calls with the same `(cog.id, rpc)`
    /// return the same `Arc<OpenedCog>` and `id`, so decoded block caches, raw caches, range
    /// coalescers, and downstream CRS/nodata caches all hit across requests (#1225).
    pub fn with_rpc(&self, cog: &Arc<OpenedCog>, rpc: cogzilla_tiff::RpcCoeffs) -> Arc<OpenedCog> {
        if !rpc.is_valid() {
            return cog.clone();
        }
        if cog.index.rpc.as_deref() == Some(&rpc) {
            return cog.clone();
        }
        let key = RpcViewKey::new(cog.id, &rpc);
        if let Some(v) = self.inner.rpc_views.get(&key) {
            return v;
        }
        let Some(view) = cog.rpc_view(rpc) else {
            return cog.clone();
        };
        self.inner.rpc_views.get_or_insert(key, Arc::new(view))
    }
}

impl CogStore {
    pub fn get_registered(&self, name: &str) -> Option<Arc<OpenedCog>> {
        self.inner.datasets_by_name.get(name).map(|v| v.clone())
    }

    /// Look up a dataset registered via [`Self::register_local`] and validate its backing file's
    /// `stat(len, mtime, inode)` freshness — identical to dynamically opened local COGs.
    ///
    /// When the backing file has changed on disk, this evicts stale URI/view entries, advances
    /// `invalidation_epoch` (so downstream tile caches flush stale tiles), reopens the COG with a
    /// fresh `OpenedCog::id` (so old and new decoded blocks are never mixed), and updates the
    /// registration in place. If the file was truncated to an invalid TIFF or deleted, this still
    /// advances `invalidation_epoch` and returns `Err(...)` while keeping the registration name so
    /// subsequent requests notice if the file is later restored.
    pub fn get_registered_fresh(&self, name: &str) -> Result<Option<Arc<OpenedCog>>, IoError> {
        let Some(cog) = self.inner.datasets_by_name.get(name).map(|v| v.clone()) else {
            return Ok(None);
        };
        let Some(SourceFreshness::Local {
            path,
            len,
            mtime,
            inode,
        }) = cog.freshness.as_ref()
        else {
            return Ok(Some(cog));
        };
        let meta = match std::fs::metadata(path) {
            Ok(m) => m,
            Err(e) => {
                self.invalidate_registered_cog(&cog);
                return Err(IoError::Fs(e));
            }
        };
        let same =
            meta.len() == *len && meta.modified().ok() == *mtime && file_inode(&meta) == *inode;
        if same {
            return Ok(Some(cog));
        }

        // File changed on disk: invalidate old views/URI cache and unconditionally advance
        // `invalidation_epoch` before attempting reopen so TileCache never serves stale tiles
        // even if the new file fails TIFF header parsing (e.g. truncated in place).
        self.invalidate_registered_cog(&cog);
        let reopened = self.open_local_cog_for_path(path)?;
        // Compare-and-swap into `datasets_by_name`: if another task rebound `name` to a
        // different dataset concurrently, preserve the newer binding instead of overwriting it (#3358).
        let (winner, installed) = {
            if let Some(mut entry) = self.inner.datasets_by_name.get_mut(name) {
                if entry.value().id == cog.id {
                    *entry.value_mut() = Arc::clone(&reopened);
                    (Some(Arc::clone(&reopened)), true)
                } else {
                    (Some(Arc::clone(entry.value())), false)
                }
            } else {
                (None, false)
            }
        };
        if installed {
            let uri = &reopened.uri;
            self.inner.uri_flights.replace(uri, false, || {
                self.insert_ready_uri_locked(uri.clone(), reopened.clone());
            });
        }
        Ok(winner)
    }

    fn invalidate_registered_cog(&self, cog: &OpenedCog) {
        self.inner.uri_flights.exclusive(|| {
            let _ = self
                .inner
                .datasets_by_uri
                .remove_if(&cog.uri, |_, e| e.view.id == cog.id);
            self.record_invalidation(None);
        });
        self.evict_source_blocks(cog);
    }

    /// Drop the entry `remove` takes out of `datasets_by_uri`, with every block and view of it.
    fn evict_open_uri(
        &self,
        remove: impl FnOnce() -> Option<(String, ViewCacheEntry)>,
    ) -> Option<u64> {
        let mut evicted_view: Option<Arc<OpenedCog>> = None;
        self.inner.uri_flights.exclusive(|| {
            if let Some((uri, evicted)) = remove() {
                self.record_invalidation(Some(InvalidatedSource {
                    uri,
                    dataset_id: evicted.view.id,
                    source_id: evicted.view.source_id,
                }));
                evicted_view = Some(evicted.view);
            }
        });
        let view = evicted_view?;
        self.evict_source_blocks(&view);
        Some(1)
    }

    fn evict_source_blocks(&self, cog: &OpenedCog) {
        self.inner
            .nodata_views
            .retain(|_, view| view.source_id != cog.source_id);
        self.inner
            .rpc_views
            .retain(|_, view| view.source_id != cog.source_id);
        self.cache.evict_source(cog.source_id);
        self.raw_cache.evict_dataset(cog.source_id);
    }

    fn record_invalidation(&self, source: Option<InvalidatedSource>) {
        // Hold the log lock across the epoch bump so entries are appended in strictly
        // monotonic epoch order and `drain_invalidations_since` never observes a gap.
        let mut log = self
            .invalidation_log
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let ep = self.invalidation_epoch.fetch_add(1, Ordering::AcqRel) + 1;
        if source.is_some() {
            self.metrics
                .invalidations_scoped
                .fetch_add(1, Ordering::Relaxed);
        } else {
            self.metrics
                .invalidations_full_clear
                .fetch_add(1, Ordering::Relaxed);
        }
        if log.len() >= INVALIDATION_LOG_CAP {
            log.pop_front();
            self.metrics
                .invalidations_log_overflow
                .fetch_add(1, Ordering::Relaxed);
        }
        log.push_back((ep, source));
    }

    /// Return all invalidations recorded after `seen_epoch` so downstream caches can evict only
    /// affected URIs/datasets instead of flushing every dataset's tiles (#1224).
    pub fn drain_invalidations_since(&self, seen_epoch: u64) -> InvalidationDelta {
        let log = self
            .invalidation_log
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let cur = self.invalidation_epoch.load(Ordering::Acquire);
        if cur == seen_epoch {
            return InvalidationDelta::None;
        }
        // If the log overflowed past `seen_epoch + 1`, fall back to a full flush.
        let Some(&(oldest_ep, _)) = log.front() else {
            return InvalidationDelta::FullFlush { new_epoch: cur };
        };
        if oldest_ep > seen_epoch.saturating_add(1) {
            return InvalidationDelta::FullFlush { new_epoch: cur };
        }
        let mut sources = Vec::new();
        for (ep, entry) in log.iter() {
            if *ep <= seen_epoch {
                continue;
            }
            match entry {
                None => return InvalidationDelta::FullFlush { new_epoch: cur },
                Some(src) => sources.push(src.clone()),
            }
        }
        InvalidationDelta::Scoped {
            new_epoch: cur,
            sources,
        }
    }

    pub(super) fn uri_invalidated_since(&self, epoch: u64, uri: &str) -> bool {
        if self.invalidation_epoch.load(Ordering::Acquire) == epoch {
            return false;
        }
        match self.drain_invalidations_since(epoch) {
            InvalidationDelta::None => false,
            InvalidationDelta::FullFlush { .. } => true,
            InvalidationDelta::Scoped { sources, .. } => {
                sources.iter().any(|source| source.uri == uri)
            }
        }
    }

    /// Run `forward` unless this thread is already forwarding the same invalidation for this
    /// store, which happens when stores are mounted on themselves or on each other.
    fn forward_invalidation(&self, uri: Option<&str>, forward: impl FnOnce()) {
        struct Pop;
        impl Drop for Pop {
            fn drop(&mut self) {
                FORWARDING.with_borrow_mut(Vec::pop);
            }
        }
        let key = (self.inner.store_id, uri.map(str::to_owned));
        if FORWARDING.with_borrow(|active| active.contains(&key)) {
            return;
        }
        FORWARDING.with_borrow_mut(|active| active.push(key));
        let _pop = Pop;
        forward();
    }

    /// Evict a cached URI (optionally only if its `OpenedCog::id` matches `expected_id`) and
    /// advance `invalidation_epoch` so downstream caches flush stale rendered tiles.
    ///
    /// When `expected_id` is `None`, the object is taken to be replaced: the mounted scheme or
    /// fallback store serving `uri` is invalidated first.
    ///
    /// When `expected_id` is `None`, also removes any active `OpenSlot::InFlight` slot so
    /// post-invalidation callers start a fresh open instead of joining the pre-invalidation
    /// flight (existing waiters still wake from the removed `Arc<OpenFlight>`).
    pub fn invalidate_uri(&self, uri: &str, expected_id: Option<u64>) {
        // Mounted store first; see `ByteStore::invalidate_source`. No map or flight lock is held.
        if expected_id.is_none()
            && let Some(store) = self.custom_scheme_store(uri)
        {
            self.forward_invalidation(Some(uri), || store.invalidate_source(uri));
        }
        let removed = match expected_id {
            Some(id) => self.inner.uri_flights.exclusive(|| {
                let removed = self
                    .inner
                    .datasets_by_uri
                    .remove_if(uri, |_, e| e.view.id == id)
                    .map(|(_, e)| e.view);
                if let Some(ref cog) = removed {
                    self.record_invalidation(Some(InvalidatedSource {
                        uri: uri.to_string(),
                        dataset_id: cog.id,
                        source_id: cog.source_id,
                    }));
                }
                removed
            }),
            None => self.inner.uri_flights.replace(uri, false, || {
                let removed = self.inner.datasets_by_uri.remove(uri).map(|(_, e)| e.view);
                let (dataset_id, source_id) =
                    removed.as_ref().map_or((0, 0), |c| (c.id, c.source_id));
                self.record_invalidation(Some(InvalidatedSource {
                    uri: uri.to_string(),
                    dataset_id,
                    source_id,
                }));
                removed
            }),
        };
        if let Some(cog) = removed {
            self.evict_source_blocks(&cog);
        }
    }

    /// Evict all cached `OpenedCog` and `InFlight` entries, here and in every mounted scheme or
    /// fallback store, and advance `invalidation_epoch`.
    /// Existing in-flight waiters still wake when their flight completes, while post-clear
    /// callers immediately start fresh opens.
    pub fn clear_open_uris(&self) {
        self.clear_open_uris_in_memory();
        if let Some(ref dc) = self.disk_cache {
            dc.clear();
        }
    }

    /// [`Self::clear_open_uris`] without wiping the persistent disk cache, which other stores may
    /// share.
    pub(super) fn clear_open_uris_in_memory(&self) {
        // Mounted stores first; see `ByteStore::invalidate_source`. Collected up front so no
        // `scheme_stores` shard lock is held while calling into them.
        let mounted: Vec<_> = self
            .inner
            .scheme_stores
            .iter()
            .map(|r| Arc::clone(&r.value().1))
            .chain(self.inner.fallback_store.iter().map(|(_, s)| Arc::clone(s)))
            .collect();
        self.forward_invalidation(None, || {
            for store in &mounted {
                store.invalidate_all_sources();
            }
        });
        self.inner.uri_flights.clear(false, || {
            self.inner.datasets_by_uri.clear();
            self.record_invalidation(None);
        });
        self.inner.nodata_views.clear();
        self.inner.rpc_views.clear();
    }

    /// Validate a cached `OpenedCog` against its backing source.
    /// - Local files: one `stat()` checking `(len, mtime, inode)` (~1–2 µs); returns `Err(NotFound)`
    ///   if deleted or `Ok(false)` if modified.
    /// - Remote HTTP and cloud (`s3://`, `gs://`, `az://`, `abfs(s)://`) objects: zero network
    ///   calls within `remote_cache_ttl`. On expiry, revalidate strong ETags and reopen otherwise.
    async fn is_cached_cog_fresh(&self, uri: &str, cog: &Arc<OpenedCog>) -> Result<bool, IoError> {
        let Some(freshness) = cog.freshness.as_ref() else {
            return Ok(true);
        };
        match freshness {
            SourceFreshness::Local {
                path,
                len,
                mtime,
                inode,
            } => match std::fs::metadata(path) {
                Ok(meta) => {
                    let same = meta.len() == *len
                        && meta.modified().ok() == *mtime
                        && file_inode(&meta) == *inode;
                    if !same {
                        self.invalidate_uri(uri, Some(cog.id));
                    }
                    Ok(same)
                }
                Err(e) => {
                    if e.kind() == std::io::ErrorKind::NotFound {
                        self.invalidate_uri(uri, Some(cog.id));
                    }
                    Err(IoError::Fs(e))
                }
            },
            SourceFreshness::Remote {
                store_id: _,
                mount_id,
                validator,
                opened_at,
                last_checked_ms,
                revalidate_seq,
                revalidate_lock,
            } => {
                // If this URI came from a custom scheme mount that has since been replaced,
                // immediately retire the stale handle regardless of TTL (#3358).
                if let Some(expected_mid) = mount_id
                    && self.custom_scheme_mount_id(uri) != Some(*expected_mid)
                {
                    self.invalidate_uri(uri, Some(cog.id));
                    return Ok(false);
                }
                let ttl_ms = self.remote_cache_ttl.as_millis() as u64;
                let now_ms = opened_at.elapsed().as_millis() as u64;
                let prev_ms = last_checked_ms.load(Ordering::Acquire);
                if ttl_ms > 0 && now_ms.saturating_sub(prev_ms) < ttl_ms {
                    return Ok(true);
                }
                // Singleflight TTL revalidation: serialize concurrent waiters and re-check TTL
                // (and whether this cog was already invalidated) after acquiring the lock.
                let seen_seq = revalidate_seq.load(Ordering::Acquire);
                let mut last_failure =
                    crate::upstream_wait::lock_tracking_upstream_wait(revalidate_lock).await;
                let now_ms = opened_at.elapsed().as_millis() as u64;
                let prev_ms = last_checked_ms.load(Ordering::Acquire);
                if ttl_ms > 0 && now_ms.saturating_sub(prev_ms) < ttl_ms {
                    return Ok(true);
                }
                let still_cached = self
                    .inner
                    .datasets_by_uri
                    .with_value(uri, |e| e.view.id == cog.id)
                    .unwrap_or(false);
                if !still_cached {
                    return Ok(false);
                }
                // A check that failed while we were queued answers for us too; otherwise
                // every waiter would sit through its own attempt against a failing origin.
                if let Some((failed_seq, e)) = last_failure.as_ref()
                    && *failed_seq > seen_seq
                {
                    return Err(IoError::Shared(Arc::clone(e)));
                }
                if validator.strong_etag().is_some() {
                    let src = self.resolve_cog_source(cog)?;
                    match src.revalidate_remote(validator).await {
                        Ok(true) => {
                            *last_failure = None;
                            last_checked_ms
                                .store(opened_at.elapsed().as_millis() as u64, Ordering::Release);
                            Ok(true)
                        }
                        Ok(false) => {
                            *last_failure = None;
                            self.invalidate_uri(uri, Some(cog.id));
                            Ok(false)
                        }
                        Err(e) => {
                            // Anything else (5xx, 429, auth, timeouts) says nothing about the
                            // bytes: keep them, and leave `last_checked_ms` for a later retry.
                            // `416` means the object is now empty.
                            if matches!(
                                e.root(),
                                IoError::SourceChanged { .. }
                                    | IoError::HttpStatus {
                                        status: 404 | 410 | 416,
                                        ..
                                    }
                            ) {
                                *last_failure = None;
                                self.invalidate_uri(uri, Some(cog.id));
                                return Err(e);
                            }
                            let seq = revalidate_seq.fetch_add(1, Ordering::AcqRel) + 1;
                            let e = Arc::new(e);
                            *last_failure = Some((seq, Arc::clone(&e)));
                            Err(IoError::Shared(e))
                        }
                    }
                } else {
                    self.invalidate_uri(uri, Some(cog.id));
                    Ok(false)
                }
            }
        }
    }

    /// Validate freshness of any already-cached URIs in `uris` (without opening uncached ones).
    ///
    /// Returns [`crate::UriFreshness::Fresh`] only when every URI in `uris` was resident and
    /// confirmed fresh, [`crate::UriFreshness::Changed`] if any URI changed (and was invalidated),
    /// or [`crate::UriFreshness::Unknown`] if any URI was absent/evicted from `datasets_by_uri`.
    pub async fn ensure_uris_fresh(&self, uris: &[String]) -> Result<crate::UriFreshness, IoError> {
        let mut any_changed = false;
        let mut any_unknown = false;
        for uri in uris {
            let cached_hit = self
                .inner
                .datasets_by_uri
                .with_value(uri, |e| Arc::clone(&e.view));
            if let Some(cog) = cached_hit {
                if !self.is_cached_cog_fresh(uri, &cog).await? {
                    any_changed = true;
                }
            } else {
                any_unknown = true;
            }
        }
        if any_changed {
            Ok(crate::UriFreshness::Changed)
        } else if any_unknown {
            Ok(crate::UriFreshness::Unknown)
        } else {
            Ok(crate::UriFreshness::Fresh)
        }
    }

    fn custom_scheme_entry(
        &self,
        uri: &str,
    ) -> Option<(Option<u64>, Arc<dyn crate::erased::ErasedByteStore>)> {
        if !self.inner.scheme_stores.is_empty()
            && let Some((raw_scheme, _)) = uri.split_once("://")
            && !raw_scheme.is_empty()
        {
            let found = if raw_scheme.bytes().all(|b| !b.is_ascii_uppercase()) {
                self.inner
                    .scheme_stores
                    .get(raw_scheme)
                    .map(|r| (Some(r.value().0), Arc::clone(&r.value().1)))
            } else {
                let lower = raw_scheme.to_ascii_lowercase();
                self.inner
                    .scheme_stores
                    .get(&lower)
                    .map(|r| (Some(r.value().0), Arc::clone(&r.value().1)))
            };
            if found.is_some() {
                return found;
            }
        }
        self.inner
            .fallback_store
            .as_ref()
            .map(|(mid, s)| (Some(*mid), Arc::clone(s)))
    }

    pub(super) fn custom_scheme_store(
        &self,
        uri: &str,
    ) -> Option<Arc<dyn crate::erased::ErasedByteStore>> {
        self.custom_scheme_entry(uri).map(|(_, s)| s)
    }

    /// Monotonic mount/provider ID for `uri` when routed through a mounted scheme or fallback
    /// provider (#3400).
    pub fn custom_scheme_mount_id(&self, uri: &str) -> Option<u64> {
        self.custom_scheme_entry(uri).and_then(|(mid, _)| mid)
    }

    /// Register a custom [`crate::ByteStore`] for a URI scheme (e.g. `"mem"` or `"mycorp"`).
    ///
    /// URIs matching `<scheme>://...` are routed through `store` while still enforcing this
    /// `CogStore`'s [`crate::UrlAllowlist`], singleflight L1 decoded/raw block caches, range
    /// coalescing, and optional disk cache.
    pub fn register_scheme_store<S: crate::byte_store::ByteStore>(
        &self,
        scheme: &str,
        store: S,
    ) -> Result<(), IoError> {
        self.register_erased_scheme_store(scheme, Arc::new(store))
    }

    /// Register an already-erased [`crate::ErasedByteStore`] for a URI scheme.
    ///
    /// Remounting an existing scheme assigns a new monotonic `mount_id`, evicts all cached
    /// `<scheme>://` handles and blocks, and advances `invalidation_epoch` so in-flight opens
    /// from the prior provider cannot publish into the new mount (#3358).
    pub fn register_erased_scheme_store(
        &self,
        scheme: &str,
        store: Arc<dyn crate::erased::ErasedByteStore>,
    ) -> Result<(), IoError> {
        let normalized = normalize_custom_scheme(scheme)?;
        let mount_id = next_scheme_mount_id();
        let mut evicted_views: Vec<Arc<OpenedCog>> = Vec::new();
        let scheme_prefix = format!("{normalized}://");
        // Detach any in-flight opens for `<scheme>://` so new callers cannot join a prior
        // provider's flight, replace the scheme mount atomically, and advance `invalidation_epoch`.
        self.inner.uri_flights.detach_where(
            true,
            |uri| {
                uri.get(..scheme_prefix.len())
                    .is_some_and(|p| p.eq_ignore_ascii_case(&scheme_prefix))
            },
            || {
                self.inner
                    .scheme_stores
                    .insert(normalized.clone(), (mount_id, store));
                self.inner.datasets_by_uri.retain(|uri, entry| {
                    let matches = uri
                        .get(..scheme_prefix.len())
                        .is_some_and(|p| p.eq_ignore_ascii_case(&scheme_prefix));
                    if matches {
                        evicted_views.push(Arc::clone(&entry.view));
                        false
                    } else {
                        true
                    }
                });
                self.record_invalidation(None);
            },
        );
        for view in evicted_views {
            self.evict_source_blocks(&view);
        }
        Ok(())
    }

    pub(super) fn open_source_with_mount_id(
        &self,
        uri: &str,
    ) -> Result<(CogSource, Option<u64>), IoError> {
        if let Some((mount_id, store)) = self.custom_scheme_entry(uri) {
            return Ok((
                CogSource::Custom {
                    uri: uri.to_string(),
                    store,
                },
                mount_id,
            ));
        }
        let src = CogSource::open_remote_with_configs(
            uri,
            if is_cloud_scheme(uri) {
                self.cloud_client.clone()
            } else {
                self.client.clone()
            },
            self.s3_cfg.clone(),
            self.gcs_cfg_override(),
            self.metrics.clone(),
            self.limiter_for_uri(uri),
            crate::backend::CloudAuthCaches {
                dynamic_creds: self.inner.dynamic_creds.clone(),
                gcs_token_cache: self.inner.gcs_token_cache.clone(),
                azure_token_cache: self.inner.azure_token_cache.clone(),
            },
        )?;
        Ok((src, None))
    }

    pub(super) fn open_source_unchecked(&self, uri: &str) -> Result<CogSource, IoError> {
        self.open_source_with_mount_id(uri).map(|(src, _)| src)
    }

    /// Open a ranged [`CogSource`] for any allowed local, HTTP(S), S3, GCS, or Azure URI using
    /// this store's configured HTTP clients, credentials cache, metrics, and AIMD limiter.
    pub fn open_source(&self, uri: &str) -> Result<CogSource, IoError> {
        self.allowlist.check_url(uri)?;
        self.open_source_unchecked(uri)
    }

    /// Capture the COG versions opened by a render on this store in the current task.
    ///
    /// A failed open or two different versions of the same URI makes the result
    /// unsuitable for a warm cache. Detached tasks do not inherit the capture.
    pub async fn capture_cog_reads<T>(
        &self,
        render: impl std::future::Future<Output = T>,
    ) -> (T, Option<Vec<CogSourceVersion>>) {
        // A nested scope would otherwise hide its reads from the outer render.
        let _ = COG_READ_SCOPE.try_with(|scope| scope.borrow_mut().complete = false);
        let scope = std::cell::RefCell::new(CogReadScope {
            store_id: self.store_id(),
            sources: HashMap::new(),
            complete: true,
        });
        COG_READ_SCOPE
            .scope(scope, async {
                let result = render.await;
                let sources = COG_READ_SCOPE.with(|scope| {
                    let mut scope = scope.borrow_mut();
                    (scope.complete && !scope.sources.is_empty()).then(|| {
                        scope
                            .sources
                            .drain()
                            .map(|(uri, source_id)| CogSourceVersion { uri, source_id })
                            .collect()
                    })
                });
                (result, sources)
            })
            .await
    }

    /// Merge dependency tokens captured in a spawned child task (e.g., `JoinSet` multi-URL
    /// opens) back into the current task's [`Self::capture_cog_reads`] scope (#3358).
    /// Passing `None` marks the current scope incomplete (a child read failed or was uncacheable).
    pub fn record_captured_cog_reads(&self, sources: Option<&[CogSourceVersion]>) {
        let store_id = self.store_id();
        let _ = COG_READ_SCOPE.try_with(|scope| {
            let mut scope = scope.borrow_mut();
            if scope.store_id != store_id {
                return;
            }
            let Some(sources) = sources else {
                scope.complete = false;
                return;
            };
            for src in sources {
                match scope.sources.get(&src.uri) {
                    Some(&existing) if existing != src.source_id => scope.complete = false,
                    _ => {
                        scope.sources.insert(src.uri.clone(), src.source_id);
                    }
                }
            }
        });
    }

    /// Check that the metadata cache still holds the exact generations used by a render.
    pub fn cog_sources_are_current(&self, sources: &[CogSourceVersion]) -> bool {
        sources.iter().all(|source| {
            self.inner.datasets_by_uri.with_value(&source.uri, |entry| {
                entry.view.source_id == source.source_id
            }) == Some(true)
        })
    }

    /// Validate the original generations without opening a missing or replaced source.
    pub async fn revalidate_cog_sources(&self, sources: &[CogSourceVersion]) -> bool {
        for source in sources {
            let Some(cog) = self.get_ready_uri(&source.uri) else {
                return false;
            };
            if cog.source_id != source.source_id
                || !matches!(self.is_cached_cog_fresh(&source.uri, &cog).await, Ok(true))
            {
                return false;
            }
        }
        // An earlier dependency can be replaced while a later one awaits its validator.
        self.cog_sources_are_current(sources)
    }

    /// Open (or fetch from metadata cache) any local path, `file://`, `http(s)://`, or `s3://` COG.
    /// Singleflight-deduplicated so a 32-tile cold burst against a new S3 COG issues only 1 header GET.
    pub async fn open_uri(&self, uri: &str) -> Result<Arc<OpenedCog>, IoError> {
        let result = self.open_uri_inner(uri).await;
        let _ = COG_READ_SCOPE.try_with(|scope| {
            let mut scope = scope.borrow_mut();
            if scope.store_id != self.store_id() {
                scope.complete = false;
            } else if let Ok(cog) = &result {
                match scope.sources.get(uri) {
                    Some(&source_id) if source_id != cog.source_id => scope.complete = false,
                    Some(_) => {}
                    None => {
                        scope.sources.insert(uri.to_owned(), cog.source_id);
                    }
                }
            } else {
                scope.complete = false;
            }
        });
        result
    }

    async fn open_uri_inner(&self, uri: &str) -> Result<Arc<OpenedCog>, IoError> {
        self.allowlist.check_url(uri)?;
        loop {
            if let Some(cog) = self.get_ready_uri(uri) {
                if self.is_cached_cog_fresh(uri, &cog).await? {
                    return Ok(cog);
                }
                continue;
            }

            let my_flight = match self
                .inner
                .uri_flights
                .claim(uri.to_string(), || self.get_ready_uri(uri))
            {
                crate::cache::BroadcastClaim::Hit(cog) => {
                    if self.is_cached_cog_fresh(uri, &cog).await? {
                        return Ok(cog);
                    }
                    continue;
                }
                crate::cache::BroadcastClaim::Wait(flight) => {
                    if let Some(outcome) = self
                        .inner
                        .uri_flights
                        .wait(uri, &flight, || {
                            crate::allowlist::is_remote_uri(uri)
                                .then(crate::upstream_wait::track_upstream_wait)
                        })
                        .await
                    {
                        return outcome.map_err(IoError::Shared);
                    }
                    continue;
                }
                crate::cache::BroadcastClaim::Owner(flight) => flight,
            };

            let guard = self.inner.uri_flights.guard(uri.to_string(), my_flight);
            let start_epoch = self.invalidation_epoch.load(Ordering::Acquire);

            let open_res: Result<_, IoError> = async {
                let (source, mount_id) = self.open_source_with_mount_id(uri)?;

                let (index, freshness, prefetched_strip) = match &source {
                    CogSource::LocalFile { .. } => {
                        let local_path = crate::backend::resolve_local_or_reject_scheme(uri)?;
                        let meta = source.local_metadata()?.ok_or_else(|| {
                            IoError::Fs(std::io::Error::other("missing local file descriptor"))
                        })?;
                        let idx = parse_local_cog(&source)?;
                        let fresh = SourceFreshness::Local {
                            path: std::path::PathBuf::from(local_path),
                            len: meta.len(),
                            mtime: meta.modified().ok(),
                            inode: file_inode(&meta),
                        };
                        (idx, fresh, None)
                    }
                    CogSource::RemoteS3 { .. }
                    | CogSource::RemoteHttp { .. }
                    | CogSource::RemoteGcs { .. }
                    | CogSource::RemoteAzure { .. }
                    | CogSource::Custom { .. } => {
                        // Speculative 128 KiB single-RTT header read for COGs; if any IFD or tag
                        // array lies further in the file (e.g. non-COG GeoTIFFs with trailing IFDs),
                        // jump directly to its offset with a bounded range request instead of
                        // downloading the intervening pixel data.
                        let mut first_resp = source
                            .fetch_range_with_meta(0, INITIAL_HEADER_FETCH_BYTES, None)
                            .await?;
                        let validator = crate::backend::RemoteValidator {
                            etag: first_resp.etag.take(),
                            last_modified: first_resp.last_modified.take(),
                        };
                        let source_ref = &source;
                        let validator_ref = &validator;
                        let idx = parse_cog_with_growing_header(
                            first_resp.bytes.to_vec(),
                            |fetch_start, fetch_end| async move {
                                Ok(source_ref
                                    .fetch_range_with_meta(
                                        fetch_start,
                                        fetch_end,
                                        Some(validator_ref),
                                    )
                                    .await?
                                    .bytes)
                            },
                        )
                        .await?;
                        let fresh = SourceFreshness::Remote {
                            store_id: self.store_id(),
                            mount_id,
                            validator,
                            opened_at: std::time::Instant::now(),
                            last_checked_ms: AtomicU64::new(0),
                            revalidate_seq: AtomicU64::new(0),
                            revalidate_lock: Default::default(),
                        };
                        let strip = if self.raw_cache.is_enabled() {
                            prefetched_single_strip(&idx, &first_resp)
                        } else {
                            None
                        };
                        (idx, fresh, strip)
                    }
                };

                let id = next_dataset_id();
                let physical_fill = physical_sparse_fill(&index);
                let sparse_fill_scalar = default_sparse_fill(&index);
                let sparse_fill = sparse_fill_scalar.map(cogzilla_raster::ScalarValue::as_f64);
                let validator = match &freshness {
                    SourceFreshness::Remote { validator, .. } => Some(validator.clone()),
                    SourceFreshness::Local { .. } => None,
                };
                let n_ifds = index.ifds.len();
                let cog = Arc::new(OpenedCog {
                    id,
                    source_id: id,
                    sparse_fill,
                    sparse_fill_scalar,
                    physical_fill,
                    uri: uri.to_string(),
                    index: Arc::new(index),
                    validator,
                    wgs84_bounds: std::sync::OnceLock::new(),
                    physical_indices: Arc::from_iter(
                        (0..n_ifds).map(|_| std::sync::OnceLock::new()),
                    ),
                    source: Some(source),
                    freshness: Some(freshness),
                });
                Ok((cog, prefetched_strip))
            }
            .await;

            match open_res {
                Ok((cog, prefetched_strip)) => {
                    let published = guard
                        .finish(Ok(Arc::clone(&cog)), |c| {
                            if !self.uri_invalidated_since(start_epoch, uri) {
                                if let Some(strip) = &prefetched_strip {
                                    let key = BlockKey {
                                        dataset_id: c.source_id,
                                        ifd_idx: 0,
                                        tile_idx: 0,
                                    };
                                    self.raw_cache.put_prefetched_strip(key, strip);
                                }
                                Some(self.insert_ready_uri_locked(uri.to_string(), Arc::clone(c)))
                            } else {
                                None
                            }
                        })
                        .flatten();
                    if let Some(stamp) = published {
                        self.inner.uri_budget.evict_after_insert(
                            self,
                            || self.open_uri_count() as u64,
                            stamp,
                        );
                    }
                    return Ok(cog);
                }
                Err(err) => {
                    let shared = Arc::new(err);
                    guard.finish(Err(Arc::clone(&shared)), |_| {});
                    return Err(IoError::Shared(shared));
                }
            }
        }
    }
}
