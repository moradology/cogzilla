use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use cogzilla_tiler::deps::io::{ByteBudget, CogSourceVersion, EvictTarget, SampledCandidates, SyncMap};
use dashmap::DashMap;
use hyper::header::{HeaderName, HeaderValue};
use tokio::sync::Notify;

use crate::engine::EngineError;

fn etag_hasher() -> ahash::RandomState {
    ahash::RandomState::with_seeds(
        0x243f_6a88_85a3_08d3,
        0x1319_8a2e_0370_7344,
        0xa409_3822_299f_31d0,
        0x082e_fa98_ec4e_6c89,
    )
}

/// Returns `true` for binary tile/image media types that should be ETag-hashed and
/// (in AWS Lambda) base64-encoded as `Body::Binary`.
pub fn is_binary_content_type(ct: &str) -> bool {
    let media = ct.split(';').next().unwrap_or(ct).trim();
    media.starts_with("image/")
        || matches!(
            media,
            "application/octet-stream"
                | "application/x-binary"
                | "application/x-npy"
                | "application/vnd.mapbox-vector-tile"
                | "application/x-protobuf"
        )
}

/// Fast, deterministic weak ETag (`W/"cgz-<ahash64>-<len>"`) for rendered tile bytes,
/// optionally folding in a request/freshness key (e.g. store validator or scene identity).
pub fn compute_tile_etag(key: Option<&str>, bytes: &[u8]) -> HeaderValue {
    let h = match key {
        Some(k) => etag_hasher().hash_one((k, bytes)),
        None => etag_hasher().hash_one(bytes),
    };
    let s = format!("W/\"cgz-{h:016x}-{}\"", bytes.len());
    HeaderValue::from_str(&s).unwrap_or_else(|_| HeaderValue::from_static("W/\"cgz-0\""))
}

#[derive(Clone, Debug)]
pub struct CachedTile {
    pub bytes: Bytes,
    pub content_type: &'static str,
    pub etag: Option<HeaderValue>,
    /// Explicit completeness flag set at render time: `true` when one or more upstream assets
    /// failed during a partial/mosaic render so caching, ETag, and `Cache-Control: no-store`
    /// never depend on re-parsing diagnostic headers (#1631).
    pub has_failed_assets: bool,
    /// Extra response metadata headers (e.g. `x-assets`, `x-failed-assets`) carried alongside
    /// the encoded tile so singleflight waiters and warm cache hits receive identical headers.
    /// Tiles with `has_failed_assets == true` are broadcast to concurrent singleflight waiters,
    /// but are never inserted into the warm tile cache.
    pub extra_headers: Arc<[(HeaderName, HeaderValue)]>,
}

impl CachedTile {
    /// Returns `true` when this tile was rendered with one or more failed upstream assets.
    #[inline]
    pub fn has_failed_assets(&self) -> bool {
        self.has_failed_assets
    }
}

/// Extra response headers and explicit completeness metadata produced while rendering a tile.
///
/// Carrying `has_failed_assets` as structured data ensures [`TileCache`] and HTTP response
/// helpers never have to re-parse serialized `x-failed-assets` header strings (#1631).
#[derive(Clone, Debug, Default)]
pub struct TileHeaders {
    pub headers: Vec<(HeaderName, HeaderValue)>,
    pub has_failed_assets: bool,
}

impl TileHeaders {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_assets(&mut self, items: &[String]) {
        push_redacted_asset_header(&mut self.headers, "x-assets", items);
    }

    pub fn push_failed_assets(&mut self, items: &[String]) {
        if !items.is_empty() {
            self.has_failed_assets = true;
            push_redacted_asset_header(&mut self.headers, "x-failed-assets", items);
        }
    }
}

/// Returns `true` if `extra_headers` contains a non-empty `x-failed-assets` header,
/// indicating one or more upstream scenes failed during a partial/mosaic render.
pub fn has_failed_assets(extra_headers: &[(HeaderName, HeaderValue)]) -> bool {
    extra_headers.iter().any(|(name, value)| {
        if !name.as_str().eq_ignore_ascii_case("x-failed-assets") {
            return false;
        }
        match value.to_str() {
            Ok(s) => {
                let trimmed = s.trim();
                !trimmed.is_empty() && trimmed != "[]"
            }
            Err(_) => !value.as_bytes().is_empty(),
        }
    })
}

/// Format a redacted JSON asset list header (`x-assets` / `x-failed-assets`) and append it
/// to `headers` if non-empty.
pub fn push_redacted_asset_header(
    headers: &mut Vec<(HeaderName, HeaderValue)>,
    name: &'static str,
    items: &[String],
) {
    if let Some(j) = crate::api::format_redacted_asset_header(items)
        && let Ok(hv) = HeaderValue::from_str(&j)
    {
        headers.push((HeaderName::from_static(name), hv));
    }
}

/// Attach cached extra response headers (e.g. `x-assets`, `x-failed-assets`) onto a `2xx`
/// HTTP response. When `has_failed_assets` is `true`, enforces `Cache-Control: no-store`
/// and strips any `ETag` so browsers and CDNs do not cache partial tiles.
pub fn attach_cached_headers<B>(
    resp: &mut hyper::Response<B>,
    extra: &[(HeaderName, HeaderValue)],
    has_failed_assets: bool,
) {
    if resp.status().is_success() {
        let map = resp.headers_mut();
        for (name, value) in extra {
            map.insert(name.clone(), value.clone());
        }
        if has_failed_assets {
            map.insert(
                hyper::header::CACHE_CONTROL,
                HeaderValue::from_static("no-store"),
            );
            map.remove(hyper::header::ETAG);
        }
    }
}

/// Attach `X-Failed-Assets` to a `2xx` response built outside the tile cache, with the same
/// `Cache-Control: no-store` and no-`ETag` policy as [`attach_cached_headers`]. No-op when
/// `failed` is empty.
pub fn attach_failed_assets<B>(resp: &mut hyper::Response<B>, failed: &[String]) {
    let mut extra = TileHeaders::new();
    extra.push_failed_assets(failed);
    attach_cached_headers(resp, &extra.headers, extra.has_failed_assets);
}

type SourceVersions = Arc<[CogSourceVersion]>;
pub(crate) type SourceValidator<'a> =
    dyn Fn(SourceVersions) -> Pin<Box<dyn Future<Output = bool> + Send + 'a>> + Sync + 'a;

type RenderOutput = (Bytes, &'static str, Option<String>, TileHeaders);

struct RenderedTile {
    output: RenderOutput,
    sources: Option<SourceVersions>,
}

impl From<RenderOutput> for RenderedTile {
    fn from(output: RenderOutput) -> Self {
        Self { output, sources: None }
    }
}

struct ReadyEntry {
    tile: CachedTile,
    sources: Option<SourceVersions>,
    generation: u64,
    byte_len: usize,
    last_used: AtomicU64,
}

struct InFlightSlot {
    notify: Notify,
    result: std::sync::Mutex<Option<Result<CachedTile, Arc<EngineError>>>>,
    stale: std::sync::atomic::AtomicBool,
}

struct InFlightGuard<'a> {
    inflight: &'a DashMap<Arc<str>, Arc<InFlightSlot>, ahash::RandomState>,
    key: Arc<str>,
    slot: Arc<InFlightSlot>,
    completed: bool,
}

impl<'a> InFlightGuard<'a> {
    /// Publish the result to all currently enrolled singleflight waiters immediately while
    /// keeping the slot in `self.inflight` until [`Self::detach`] runs (so waiters never block
    /// behind ready-cache LRU eviction while `evict_uris` still observes the flight).
    fn deliver_and_notify(&self, res: Result<CachedTile, Arc<EngineError>>) {
        {
            let mut lock = self
                .slot
                .result
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *lock = Some(res);
        }
        self.slot.notify.notify_waiters();
    }

    fn detach(mut self) {
        self.completed = true;
        self.inflight
            .remove_if(&self.key, |_, v| Arc::ptr_eq(v, &self.slot));
        // Wake any waiter that enrolled between `deliver_and_notify` and `remove_if`.
        self.slot.notify.notify_waiters();
    }

    fn complete(self, res: Result<CachedTile, Arc<EngineError>>) {
        self.deliver_and_notify(res);
        self.detach();
    }
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        if !self.completed {
            // Owner task was cancelled/dropped: remove slot and wake waiters so they can retry.
            self.inflight
                .remove_if(&self.key, |_, v| Arc::ptr_eq(v, &self.slot));
            self.slot.notify.notify_waiters();
        }
    }
}

/// Request-level tile singleflight deduplicator + optional bounded LRU encoded-tile micro-cache.
///
/// - **Always on (singleflight):** When N concurrent requests arrive for the exact same rendered
///   tile key `(path, query)`, only 1 request runs resampling + encoding; the other N-1 waiters
///   receive a zero-copy `Bytes::clone()` of the result.
/// - **Opt-in (`max_bytes > 0`):** Also retains recently encoded tiles in a bounded LRU map so
///   repeated identical tile requests return in ~1 µs without resampling or re-encoding.
pub struct TileCache {
    ready: SyncMap<Arc<str>, ReadyEntry>,
    inflight: DashMap<Arc<str>, Arc<InFlightSlot>, ahash::RandomState>,
    /// Serializes invalidation (`clear` / `evict_uris`, write lock) against ready-cache
    /// publication (read lock) so an older render can never pass the staleness check and
    /// then overwrite `ready` after an invalidation completes.
    publish_lock: std::sync::RwLock<()>,
    budget: ByteBudget,
    clear_epoch: AtomicU64,
    pub hits: AtomicU64,
    pub misses: AtomicU64,
    pub coalesced: AtomicU64,
}

impl std::fmt::Debug for TileCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TileCache")
            .field("ready_entries", &self.ready.len())
            .field("inflight_entries", &self.inflight.len())
            .field("hits", &self.hits.load(Ordering::Relaxed))
            .field("misses", &self.misses.load(Ordering::Relaxed))
            .field("coalesced", &self.coalesced.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

/// Controls warm-LRU retention and singleflight deduplication for a [`TileCache`] render.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CachePolicy {
    /// Read from / insert into the warm LRU ready map and coalesce concurrent identical renders.
    CacheAndCoalesce,
    /// Skip warm LRU ready-map lookup and insertion, but still coalesce concurrent identical
    /// in-flight renders (and compute deterministic `ETag`s).
    CoalesceOnly,
    /// Bypass both warm LRU retention AND singleflight coalescing (used for mutable local
    /// filesystem Zarr stores where in-place chunk rewrites can occur without changing metadata
    /// validators).
    Bypass,
}

impl CachePolicy {
    /// [`Self::CacheAndCoalesce`] when the warm cache may be used, else [`Self::CoalesceOnly`].
    pub(crate) const fn from_cache_ready(ready: bool) -> Self {
        if ready {
            Self::CacheAndCoalesce
        } else {
            Self::CoalesceOnly
        }
    }
}

impl TileCache {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            ready: SyncMap::new(),
            inflight: DashMap::with_hasher(ahash::RandomState::new()),
            publish_lock: std::sync::RwLock::new(()),
            budget: ByteBudget::new(max_bytes as u64),
            clear_epoch: AtomicU64::new(0),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            coalesced: AtomicU64::new(0),
        }
    }

    pub fn current_bytes(&self) -> usize {
        self.budget.current_bytes() as usize
    }

    pub fn max_bytes(&self) -> usize {
        self.budget.max_bytes() as usize
    }

    pub fn clear(&self) {
        let _publish_guard = self
            .publish_lock
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.clear_epoch.fetch_add(1, Ordering::AcqRel);
        // Detach and mark all in-flight renders stale so post-clear callers never join a
        // pre-clear render and pre-clear completions never repopulate `ready`.
        self.inflight.retain(|_, slot| {
            slot.stale.store(true, Ordering::Release);
            false
        });
        let mut removed = 0u64;
        self.ready.retain(|_, entry| {
            removed = removed.saturating_add(entry.byte_len as u64);
            false
        });
        if removed > 0 {
            self.budget.sub(removed);
        }
    }

    /// Evict cached tiles that may have been derived from any URI in `uris`, leaving unrelated
    /// single-URI `/cog/` tiles cached (#1224). Also marks and detaches matching in-flight renders
    /// so post-invalidation callers start fresh renders and stale completions never repopulate
    /// `ready`.
    pub fn evict_uris(&self, uris: &[&str]) {
        self.evict_matching_uris(uris, true);
    }

    /// Legacy URI checks may report uncertainty for a whole candidate list.
    /// Entries with recorded versions perform their own checks on lookup.
    pub(crate) fn evict_for_unverified_uris(&self, uris: &[&str]) {
        self.evict_matching_uris(uris, false);
    }

    fn evict_matching_uris(&self, uris: &[&str], include_versioned: bool) {
        if uris.is_empty() {
            return;
        }
        let _publish_guard = self
            .publish_lock
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.inflight.retain(|key, slot| {
            if tile_key_affected_by_uris(key, uris) {
                slot.stale.store(true, Ordering::Release);
                false
            } else {
                true
            }
        });
        let mut removed = 0u64;
        self.ready.retain(|key, entry| {
            let affected = match &entry.sources {
                Some(sources) => include_versioned
                    && sources.iter().any(|source| uris.contains(&source.uri.as_str())),
                None => tile_key_affected_by_uris(key, uris),
            };
            if affected {
                removed = removed.saturating_add(entry.byte_len as u64);
                false
            } else {
                true
            }
        });
        if removed > 0 {
            self.budget.sub(removed);
        }
    }

    #[inline]
    fn tick(&self) -> u64 {
        self.budget.touch()
    }

    fn insert_ready(&self, key: Arc<str>, tile: CachedTile, sources: Option<SourceVersions>) {
        if self.budget.max_bytes() == 0 || tile.has_failed_assets() {
            return;
        }
        let headers_bytes: usize = tile
            .extra_headers
            .iter()
            .map(|(k, v)| k.as_str().len() + v.len() + 16)
            .sum();
        let source_bytes = sources.as_ref().map_or(0, |sources| {
            sources.iter().map(|source| {
                std::mem::size_of::<CogSourceVersion>() + source.uri.capacity()
            }).sum()
        });
        let byte_len = tile.bytes.len() + key.len() + headers_bytes + source_bytes + 64;
        if (byte_len as u64) > self.budget.max_bytes() {
            return;
        }
        let stamp = self.tick();
        // Reserve `byte_len` before inserting so concurrent eviction/clear cannot subtract first.
        let mut now = self.budget.add(byte_len as u64);
        let old_len = self
            .ready
            .insert(
                key,
                ReadyEntry {
                    tile,
                    sources,
                    generation: stamp,
                    byte_len,
                    last_used: AtomicU64::new(stamp),
                },
            )
            .map(|old| old.byte_len as u64)
            .unwrap_or(0);

        if old_len > 0 {
            now = self.budget.sub(old_len);
        }
        if now > self.budget.max_bytes() {
            self.budget.evict_to_budget(self);
        }
    }

    /// Look up an encoded tile directly in the ready micro-cache (test-only; production
    /// callers must use [`Self::get_or_render`] so singleflight coalescing is never bypassed).
    #[cfg(test)]
    pub fn get(&self, key: &str) -> Option<CachedTile> {
        if self.budget.max_bytes() == 0 {
            return None;
        }
        let tile = self.ready.with_value(key, |entry| {
            self.budget.touch_hit(&entry.last_used);
            entry.tile.clone()
        })?;
        self.hits.fetch_add(1, Ordering::Relaxed);
        Some(tile)
    }

    /// Insert a rendered encoded tile directly into the ready micro-cache (test-only).
    #[cfg(test)]
    pub fn insert(&self, key: String, bytes: Bytes, content_type: &'static str) {
        if self.budget.max_bytes() == 0 {
            return;
        }
        let tile = CachedTile {
            bytes,
            content_type,
            etag: None,
            has_failed_assets: false,
            extra_headers: Arc::from([]),
        };
        self.insert_ready(Arc::from(key), tile, None);
    }

    /// Execute `render_fn` with request-level singleflight deduplication and optional LRU caching.
    pub async fn get_or_render<F, Fut>(
        &self,
        key: String,
        render_fn: F,
    ) -> Result<CachedTile, EngineError>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<(Bytes, &'static str), EngineError>>,
    {
        self.get_or_render_maybe_cached(key, true, render_fn).await
    }

    /// Like [`Self::get_or_render`], but only reads from / inserts into the warm LRU ready map
    /// when `cache_ready` is `true` (still deduplicating concurrent identical in-flight renders
    /// and computing deterministic `ETag`s).
    pub async fn get_or_render_maybe_cached<F, Fut>(
        &self,
        key: String,
        cache_ready: bool,
        render_fn: F,
    ) -> Result<CachedTile, EngineError>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<(Bytes, &'static str), EngineError>>,
    {
        let policy = CachePolicy::from_cache_ready(cache_ready);
        self.get_or_render_with_policy(key, policy, render_fn).await
    }

    /// Like [`Self::get_or_render`], with an explicit [`CachePolicy`] controlling ready-map
    /// retention and singleflight coalescing independently.
    pub async fn get_or_render_with_policy<F, Fut>(
        &self,
        key: String,
        policy: CachePolicy,
        render_fn: F,
    ) -> Result<CachedTile, EngineError>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<(Bytes, &'static str), EngineError>>,
    {
        self.get_or_render_full(key, false, policy, None, || async move {
            let (bytes, ct) = render_fn().await?;
            Ok((bytes, ct, None, TileHeaders::default()))
        })
        .await
    }

    /// Like [`Self::get_or_render`], but always generates a deterministic weak `ETag` even for
    /// non-binary representations such as `application/json`.
    pub async fn get_or_render_with_forced_etag<F, Fut>(
        &self,
        key: String,
        render_fn: F,
    ) -> Result<CachedTile, EngineError>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<(Bytes, &'static str), EngineError>>,
    {
        self.get_or_render_full(key, true, CachePolicy::CacheAndCoalesce, None, || async move {
            let (bytes, ct) = render_fn().await?;
            Ok((bytes, ct, None, TileHeaders::default()))
        })
        .await
    }

    /// Like [`Self::get_or_render`], but lets `render_fn` return extra response headers
    /// (e.g. `x-assets`, `x-failed-assets`) and explicit `has_failed_assets` metadata that are
    /// cached and broadcast to all singleflight waiters and warm cache hits.
    pub async fn get_or_render_with_headers<F, Fut>(
        &self,
        key: String,
        render_fn: F,
    ) -> Result<CachedTile, EngineError>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<(Bytes, &'static str, TileHeaders), EngineError>>,
    {
        self.get_or_render_full(key, false, CachePolicy::CacheAndCoalesce, None, || async move {
            let (bytes, ct, headers) = render_fn().await?;
            Ok((bytes, ct, None, headers))
        })
        .await
    }

    /// Like [`Self::get_or_render`], but lets `render_fn` supply an optional extra salt (e.g.
    /// resolved `rescale=auto` bounds + dataset validator) folded into the stored `ETag` while
    /// keeping warm [`TileCache`] lookups keyed strictly on `key`.
    pub async fn get_or_render_with_etag<F, Fut>(
        &self,
        key: String,
        render_fn: F,
    ) -> Result<CachedTile, EngineError>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<(Bytes, &'static str, Option<String>), EngineError>>,
    {
        self.get_or_render_with_etag_maybe_cached(key, true, render_fn)
            .await
    }

    /// Like [`Self::get_or_render_with_etag`], but skips warm LRU ready-map lookup and insertion
    /// when `cache_ready` is `false` (still coalescing concurrent identical renders).
    pub async fn get_or_render_with_etag_maybe_cached<F, Fut>(
        &self,
        key: String,
        cache_ready: bool,
        render_fn: F,
    ) -> Result<CachedTile, EngineError>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<(Bytes, &'static str, Option<String>), EngineError>>,
    {
        let policy = CachePolicy::from_cache_ready(cache_ready);
        self.get_or_render_with_etag_policy(key, policy, render_fn)
            .await
    }

    /// Like [`Self::get_or_render_with_etag`], with an explicit [`CachePolicy`].
    pub async fn get_or_render_with_etag_policy<F, Fut>(
        &self,
        key: String,
        policy: CachePolicy,
        render_fn: F,
    ) -> Result<CachedTile, EngineError>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<(Bytes, &'static str, Option<String>), EngineError>>,
    {
        self.get_or_render_full(key, false, policy, None, || async move {
            let (bytes, ct, etag_extra) = render_fn().await?;
            Ok((bytes, ct, etag_extra, TileHeaders::default()))
        })
        .await
    }

    /// Like [`Self::get_or_render_with_etag`], but also caches extra response headers
    /// (e.g. `x-assets`, `x-failed-assets`) and explicit `has_failed_assets` metadata alongside
    /// the encoded tile and ETag.
    pub async fn get_or_render_with_etag_and_headers<F, Fut>(
        &self,
        key: String,
        render_fn: F,
    ) -> Result<CachedTile, EngineError>
    where
        F: FnOnce() -> Fut,
        Fut: Future<
            Output = Result<
                (Bytes, &'static str, Option<String>, TileHeaders),
                EngineError,
            >,
        >,
    {
        self.get_or_render_full(key, false, CachePolicy::CacheAndCoalesce, None, render_fn)
            .await
    }

    /// Like [`Self::get_or_render_with_etag_and_headers`], but skips warm LRU ready-map lookup
    /// and insertion when `cache_ready` is `false` (still coalescing concurrent identical renders).
    pub async fn get_or_render_with_etag_and_headers_maybe_cached<F, Fut>(
        &self,
        key: String,
        cache_ready: bool,
        render_fn: F,
    ) -> Result<CachedTile, EngineError>
    where
        F: FnOnce() -> Fut,
        Fut: Future<
            Output = Result<
                (Bytes, &'static str, Option<String>, TileHeaders),
                EngineError,
            >,
        >,
    {
        let policy = CachePolicy::from_cache_ready(cache_ready);
        self.get_or_render_with_etag_and_headers_policy(key, policy, render_fn)
            .await
    }

    /// Like [`Self::get_or_render_with_etag_and_headers`], with an explicit [`CachePolicy`].
    pub async fn get_or_render_with_etag_and_headers_policy<F, Fut>(
        &self,
        key: String,
        policy: CachePolicy,
        render_fn: F,
    ) -> Result<CachedTile, EngineError>
    where
        F: FnOnce() -> Fut,
        Fut: Future<
            Output = Result<
                (Bytes, &'static str, Option<String>, TileHeaders),
                EngineError,
            >,
        >,
    {
        self.get_or_render_full(key, false, policy, None, render_fn).await
    }

    /// Validate an exact ready entry's source generations before serving it.
    /// An incomplete source trace can be shared by waiters but is never retained.
    #[cfg(any(feature = "pgstac", test))]
    pub(crate) async fn get_or_render_with_sources<F, Fut>(
        &self,
        key: String,
        validate: &SourceValidator<'_>,
        render_fn: F,
    ) -> Result<CachedTile, EngineError>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<(Bytes, &'static str, Option<Vec<CogSourceVersion>>), EngineError>>,
    {
        self.get_or_render_full(key, false, CachePolicy::CacheAndCoalesce, Some(validate), || async move {
            let (bytes, ct, sources) = render_fn().await?;
            Ok(RenderedTile {
                output: (bytes, ct, None, TileHeaders::default()),
                sources: sources.filter(|sources| !sources.is_empty()).map(Arc::from),
            })
        }).await
    }

    async fn ready_hit(
        &self,
        key: &str,
        validate: Option<&SourceValidator<'_>>,
    ) -> Option<CachedTile> {
        let get_tile = |entry: &ReadyEntry| {
            self.budget.touch_hit(&entry.last_used);
            self.hits.fetch_add(1, Ordering::Relaxed);
            entry.tile.clone()
        };
        let Some(validate) = validate else {
            return self.ready.with_value(key, |entry| entry.sources.is_none().then(|| get_tile(entry)))?;
        };
        loop {
            let (generation, sources) =
                self.ready.with_value(key, |entry| (entry.generation, entry.sources.clone()))?;
            if let Some(sources) = sources
                && validate(sources).await
            {
                if let Some(tile) = self.ready.with_value(key, |entry| {
                    (entry.generation == generation).then(|| get_tile(entry))
                }).flatten() {
                    return Some(tile);
                }
            } else {
                // Once an entry can be removed here, the render that published
                // it has detached. A miss cannot join that completed flight.
                let _publish_guard = self.publish_lock.write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some((_, entry)) =
                    self.ready.remove_if(key, |_, entry| entry.generation == generation)
                {
                    self.budget.sub(entry.byte_len as u64);
                }
            }
            // Validation awaited without holding the map lock. A concurrent
            // replacement must be validated on its own source versions.
        }
    }

    async fn get_or_render_full<F, Fut, Product>(
        &self,
        key: String,
        force_etag: bool,
        policy: CachePolicy,
        validate: Option<&SourceValidator<'_>>,
        render_fn: F,
    ) -> Result<CachedTile, EngineError>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<Product, EngineError>>,
        Product: Into<RenderedTile>,
    {
        let use_ready = matches!(policy, CachePolicy::CacheAndCoalesce) && self.max_bytes() > 0;
        let use_coalesce = !matches!(policy, CachePolicy::Bypass);

        let key: Arc<str> = Arc::from(key);

        // 2. Acquire singleflight ownership unless the caller explicitly requested
        // `CachePolicy::Bypass` (e.g. mutable local filesystem Zarr stores where chunks can be
        // rewritten in place without changing metadata validators). Keeping a single
        // `render_fn().await` site below avoids duplicating `Fut` in this async state machine.
        let singleflight = if use_coalesce {
            loop {
                // Re-check in case a previous singleflight owner just published.
                if use_ready && let Some(tile) = self.ready_hit(&key, validate).await {
                    return Ok(tile);
                }

                use dashmap::mapref::entry::Entry;
                match self.inflight.entry(key.clone()) {
                    Entry::Occupied(occ) => {
                        let slot = occ.get().clone();
                        drop(occ);
                        self.coalesced.fetch_add(1, Ordering::Relaxed);
                        let notified = slot.notify.notified();
                        tokio::pin!(notified);
                        notified.as_mut().enable();

                        if let Some(res) = slot
                            .result
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .clone()
                        {
                            return res.map_err(EngineError::Shared);
                        }
                        let still_present = self
                            .inflight
                            .get(&key)
                            .map(|v| Arc::ptr_eq(v.value(), &slot))
                            .unwrap_or(false);
                        if still_present {
                            // Idle until the render that owns this tile finishes; that render
                            // reports its own local work to admission control.
                            let _wait = cogzilla_tiler::deps::io::track_upstream_wait();
                            notified.await;
                        }
                        if let Some(res) = slot
                            .result
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .clone()
                        {
                            return res.map_err(EngineError::Shared);
                        }
                        // Owner cancelled without a result: loop to retry and become the new owner.
                        continue;
                    }
                    Entry::Vacant(vac) => {
                        // Retry validation outside the shard lock if the previous owner published.
                        if use_ready
                            && self.ready.with_value(&key, |entry| {
                                validate.is_some() || entry.sources.is_none()
                            }) == Some(true)
                        {
                            continue;
                        }
                        let slot = Arc::new(InFlightSlot {
                            notify: Notify::new(),
                            result: std::sync::Mutex::new(None),
                            stale: std::sync::atomic::AtomicBool::new(false),
                        });
                        let slot_ref = Arc::clone(&slot);
                        let _ = vac.insert(slot.clone());

                        // We own this render!
                        self.misses.fetch_add(1, Ordering::Relaxed);
                        let guard = InFlightGuard {
                            inflight: &self.inflight,
                            key: key.clone(),
                            slot,
                            completed: false,
                        };
                        let start_epoch = self.clear_epoch.load(Ordering::Acquire);
                        break Some((guard, slot_ref, start_epoch));
                    }
                }
            }
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
            None
        };

        match Box::pin(render_fn()).await {
            Ok(product) => {
                let RenderedTile { output: (bytes, content_type, etag_extra, extra_headers), sources } =
                    product.into();
                let has_failed = extra_headers.has_failed_assets;
                let etag = (!has_failed && (force_etag || is_binary_content_type(content_type)))
                    .then(|| match etag_extra {
                        Some(extra) => compute_tile_etag(Some(&format!("{key}|{extra}")), &bytes),
                        None => compute_tile_etag(Some(&key), &bytes),
                    });
                let tile = CachedTile {
                    bytes,
                    content_type,
                    etag,
                    has_failed_assets: has_failed,
                    extra_headers: Arc::from(extra_headers.headers),
                };
                if let Some((guard, slot_ref, start_epoch)) = singleflight {
                    // Wake all singleflight waiters immediately BEFORE any ready-cache LRU
                    // eviction scan, while keeping the slot in `inflight` until ready-cache
                    // publication finishes so concurrent `clear()`/`evict_uris()` cannot miss both.
                    guard.deliver_and_notify(Ok(tile.clone()));
                    // Publish into `ready` under `publish_lock.read()` BEFORE detaching `inflight`
                    // so a concurrent `clear()` or scoped `evict_uris()` (write lock) cannot slip
                    // between the staleness check and `ready` insertion (#1626).
                    let retain = use_ready && !has_failed && (validate.is_none() || sources.is_some());
                    let _publish_guard = retain.then(|| {
                        self.publish_lock.read().unwrap_or_else(std::sync::PoisonError::into_inner)
                    });
                    if retain
                        && !slot_ref.stale.load(Ordering::Acquire)
                        && self.clear_epoch.load(Ordering::Acquire) == start_epoch
                    {
                        self.insert_ready(key, tile.clone(), sources);
                    }
                    guard.detach();
                }
                Ok(tile)
            }
            Err(e) => {
                if let Some((guard, _, _)) = singleflight {
                    let shared = Arc::new(e);
                    guard.complete(Err(shared.clone()));
                    Err(EngineError::Shared(shared))
                } else {
                    Err(e)
                }
            }
        }
    }
}

impl EvictTarget for TileCache {
    type Key = Arc<str>;

    fn candidates(&self) -> Vec<(u64, Arc<str>)> {
        self.ready
            .collect_candidates(|k, r| (r.last_used.load(Ordering::Relaxed), Arc::clone(k)))
    }

    fn sample_candidates(
        &self,
        start_shard: usize,
        shard_count: usize,
    ) -> Option<SampledCandidates<Arc<str>>> {
        if self.ready.shard_count() <= 1 {
            return None;
        }
        Some(
            self.ready
                .collect_candidates_in_shards(start_shard, shard_count, |k, r| {
                    (r.last_used.load(Ordering::Relaxed), Arc::clone(k))
                }),
        )
    }

    fn remove_if_cold(&self, key: &Arc<str>, expected_stamp: u64) -> Option<u64> {
        let (_, entry) = self
            .ready
            .remove_if(key, |_, e| e.last_used.load(Ordering::Relaxed) == expected_stamp)?;
        Some(entry.byte_len as u64)
    }

    fn remove_now(&self, key: &Arc<str>) -> Option<u64> {
        let (_, entry) = self.ready.remove(key)?;
        Some(entry.byte_len as u64)
    }
}

/// Returns `true` if `key` may have been derived from any URI in `uris`.
///
/// Single-COG routes (`/cog/...` or `GET:/cog/...`) carry all of their source URIs in `*url=`
/// query parameters (`url=`, `dem_url=`, etc.), so an unrelated `/cog/` entry is guaranteed
/// unaffected and stays cached. Multi-asset or registered-name routes (`/stac/`, `/mosaicjson/`,
/// `/pgstac/`, `/datasets/`, `/tiles/`) are conservatively evicted so stale tiles are never served.
fn tile_key_affected_by_uris(key: &str, uris: &[&str]) -> bool {
    let path_part = key.split('?').next().unwrap_or(key);
    let is_cog_route = path_part.starts_with("/cog/") || path_part.starts_with("GET:/cog/");
    if !is_cog_route {
        return true;
    }
    let Some((_, rest)) = key.split_once('?') else {
        return true;
    };
    let query = rest.split('#').next().unwrap_or(rest);
    let mut saw_url_param = false;
    for pair in query.split('&') {
        let Some((k, v)) = pair.split_once('=') else {
            continue;
        };
        // The request parser percent-decodes keys (`dem%5Furl` is `dem_url`), so this must too.
        let k = crate::api::parsing::query_key(k);
        if k.eq_ignore_ascii_case("url") || k.to_ascii_lowercase().ends_with("_url") {
            saw_url_param = true;
            if uris.contains(&v) {
                return true;
            }
            if v.contains('%') || v.contains('+') {
                let decoded = crate::api::parsing::percent_decode(v);
                if uris.iter().any(|u| *u == decoded) {
                    return true;
                }
            }
        }
    }
    !saw_url_param
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    #[test]
    fn binary_content_type_includes_npy_mvt_and_images() {
        assert!(is_binary_content_type("application/x-npy"));
        assert!(is_binary_content_type("application/x-npy; charset=binary"));
        assert!(is_binary_content_type("application/vnd.mapbox-vector-tile"));
        assert!(is_binary_content_type("application/vnd.mapbox-vector-tile; charset=binary"));
        assert!(is_binary_content_type("application/x-protobuf"));
        assert!(is_binary_content_type("image/png"));
        assert!(is_binary_content_type("image/webp"));
        assert!(is_binary_content_type("application/octet-stream"));
        assert!(is_binary_content_type("application/x-binary"));
        assert!(!is_binary_content_type("application/json"));
        assert!(!is_binary_content_type("application/geo+json"));
        assert!(!is_binary_content_type("text/plain; charset=utf-8"));
    }

    #[tokio::test]
    async fn singleflight_collapses_32_concurrent_renders_into_one() {
        let cache = Arc::new(TileCache::new(0)); // singleflight only, no retention
        let calls = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::new();
        for _ in 0..32 {
            let c = cache.clone();
            let n = calls.clone();
            handles.push(tokio::spawn(async move {
                c.get_or_render("tile_k".into(), || async move {
                    n.fetch_add(1, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(25)).await;
                    Ok((Bytes::from_static(b"PNG_DATA"), "image/png"))
                })
                .await
                .unwrap()
            }));
        }
        for h in handles {
            let res = h.await.unwrap();
            assert_eq!(res.bytes.as_ref(), b"PNG_DATA");
            assert_eq!(res.content_type, "image/png");
        }
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(cache.coalesced.load(Ordering::Relaxed), 31);
    }

    #[tokio::test]
    async fn cancelled_owner_wakes_waiter_and_never_deadlocks() {
        let cache = Arc::new(TileCache::new(0));
        let c1 = cache.clone();
        let owner = tokio::spawn(async move {
            let _ = c1
                .get_or_render("cancel_k".into(), || async move {
                    tokio::time::sleep(Duration::from_secs(10)).await;
                    Ok((Bytes::from_static(b"NEVER"), "image/png"))
                })
                .await;
        });
        tokio::time::sleep(Duration::from_millis(10)).await;
        let c2 = cache.clone();
        let waiter = tokio::spawn(async move {
            c2.get_or_render("cancel_k".into(), || async move {
                Ok((Bytes::from_static(b"RECOVERED"), "image/png"))
            })
            .await
            .unwrap()
        });
        tokio::time::sleep(Duration::from_millis(10)).await;
        owner.abort();
        let res = tokio::time::timeout(Duration::from_secs(2), waiter)
            .await
            .expect("waiter should not deadlock")
            .unwrap();
        assert_eq!(res.bytes.as_ref(), b"RECOVERED");
    }

    #[tokio::test]
    async fn lru_micro_cache_hits_and_enforces_byte_cap() {
        let cache = TileCache::new(1024);
        let calls = Arc::new(AtomicUsize::new(0));
        for _ in 0..5 {
            let n = calls.clone();
            let res = cache
                .get_or_render("k1".into(), || async move {
                    n.fetch_add(1, Ordering::SeqCst);
                    Ok((Bytes::from(vec![7u8; 256]), "image/png"))
                })
                .await
                .unwrap();
            assert_eq!(res.bytes.len(), 256);
        }
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(cache.hits.load(Ordering::Relaxed), 4);

        // Insert 10 more entries of 256 bytes each -> cap 1024 must be enforced
        for i in 0..10 {
            let _ = cache
                .get_or_render(format!("overflow_{i}"), || async move {
                    Ok((Bytes::from(vec![1u8; 256]), "image/png"))
                })
                .await
                .unwrap();
        }
        assert!(cache.current_bytes() <= 1024);
    }

    #[tokio::test]
    async fn clear_during_inflight_render_does_not_poison_ready_cache() {
        let cache = Arc::new(TileCache::new(64 * 1024));
        let started = Arc::new(Notify::new());
        let proceed = Arc::new(Notify::new());

        let c1 = cache.clone();
        let s1 = started.clone();
        let p1 = proceed.clone();
        let h1 = tokio::spawn(async move {
            c1.get_or_render("tile_k".into(), || async move {
                s1.notify_one();
                p1.notified().await;
                Ok((Bytes::from_static(b"STALE_V1"), "image/png"))
            })
            .await
            .unwrap()
        });

        started.notified().await;
        // Source changed / admin clear fires while v1 render is still in flight.
        cache.clear();
        proceed.notify_one();

        let v1 = h1.await.unwrap();
        assert_eq!(v1.bytes.as_ref(), b"STALE_V1");
        // Subsequent request must NOT get cached STALE_V1; it must render FRESH_V2.
        let v2 = cache
            .get_or_render("tile_k".into(), || async move {
                Ok((Bytes::from_static(b"FRESH_V2"), "image/png"))
            })
            .await
            .unwrap();
        assert_eq!(v2.bytes.as_ref(), b"FRESH_V2");
    }

    #[tokio::test]
    async fn hot_tile_survives_churn_and_concurrent_herd_stays_bounded() {
        // 1. Hot entry survives repeated churn under two-pass cold-first eviction.
        let cap = 1024usize;
        let cache = Arc::new(TileCache::new(cap));
        cache.insert("hot".into(), Bytes::from(vec![9u8; 160]), "image/png");
        for round in 0..40 {
            assert!(cache.get("hot").is_some(), "hot tile evicted at round {round}");
            cache.insert(
                format!("cold_{round}"),
                Bytes::from(vec![1u8; 160]),
                "image/png",
            );
        }
        assert!(cache.get("hot").is_some());
        assert!(cache.current_bytes() <= cap);

        // 2. Concurrent thundering herd of readers + writers stays strictly bounded and exact.
        let herd_cap = 4096usize;
        let herd = Arc::new(TileCache::new(herd_cap));
        let mut tasks = Vec::new();
        for t in 0..16usize {
            let c = herd.clone();
            tasks.push(tokio::spawn(async move {
                for i in 0..64usize {
                    let key = format!("k_{}_{}", t, i);
                    c.insert(key.clone(), Bytes::from(vec![(i & 0xff) as u8; 200]), "image/png");
                    let _ = c.get(&format!("k_{}_{}", t, i.saturating_sub(1)));
                }
            }));
        }
        for h in tasks {
            h.await.unwrap();
        }
        let mut exact = 0usize;
        herd.ready.for_each(|_, e| exact += e.byte_len);
        assert_eq!(herd.current_bytes(), exact, "byte accounting drifted under concurrent herd");
        assert!(
            herd.current_bytes() <= herd_cap,
            "current_bytes {} exceeded cap {}",
            herd.current_bytes(),
            herd_cap
        );
    }

    #[tokio::test]
    async fn singleflight_and_warm_hit_preserve_leader_response_headers() {
        let cache = Arc::new(TileCache::new(64 * 1024));
        let calls = Arc::new(AtomicUsize::new(0));
        let mut expected_headers = TileHeaders::new();
        expected_headers.push_assets(&["scene_a.tif".to_string(), "scene_b.tif".to_string()]);
        assert_eq!(expected_headers.headers.len(), 1);
        assert!(!expected_headers.has_failed_assets);

        let mut handles = Vec::new();
        for _ in 0..8 {
            let c = cache.clone();
            let n = calls.clone();
            let hdrs = expected_headers.clone();
            handles.push(tokio::spawn(async move {
                c.get_or_render_with_headers("mosaic_tile_k".into(), || async move {
                    n.fetch_add(1, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(25)).await;
                    Ok((Bytes::from_static(b"PNG_TILE"), "image/png", hdrs))
                })
                .await
                .unwrap()
            }));
        }

        for h in handles {
            let tile = h.await.unwrap();
            assert_eq!(tile.bytes.as_ref(), b"PNG_TILE");
            assert_eq!(tile.content_type, "image/png");
            assert!(tile.etag.is_some());
            assert!(!tile.has_failed_assets());
            assert_eq!(tile.extra_headers.as_ref(), expected_headers.headers.as_slice());
        }
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(cache.coalesced.load(Ordering::Relaxed), 7);

        // Warm cache hit must return the exact same extra headers without re-running render_fn.
        let warm = cache
            .get_or_render_with_headers("mosaic_tile_k".into(), || async move {
                panic!("warm hit must not invoke render_fn");
            })
            .await
            .unwrap();
        assert_eq!(warm.bytes.as_ref(), b"PNG_TILE");
        assert!(warm.etag.is_some());
        assert_eq!(warm.extra_headers.as_ref(), expected_headers.headers.as_slice());
        assert_eq!(cache.hits.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn tile_key_affected_by_uris_decodes_percent_escaped_keys() {
        let d = ["d.tif"];
        for key in [
            "/cog/tiles/WebMercatorQuad/1/0/0.png?url=a.tif&dem_url=d.tif",
            "/cog/tiles/WebMercatorQuad/1/0/0.png?url=a.tif&dem%5Furl=d.tif",
            "/cog/tiles/WebMercatorQuad/1/0/0.png?%75rl=d.tif&foo_url=x",
        ] {
            assert!(tile_key_affected_by_uris(key, &d), "{key}");
        }
        // An unrelated source still leaves the tile cached.
        assert!(!tile_key_affected_by_uris(
            "/cog/tiles/WebMercatorQuad/1/0/0.png?url=a.tif&dem%5Furl=d.tif",
            &["other.tif"]
        ));
    }

    #[test]
    fn has_failed_assets_detects_non_empty_header_only() {
        assert!(!has_failed_assets(&[]));
        assert!(!has_failed_assets(&[(
            HeaderName::from_static("x-assets"),
            HeaderValue::from_static("[\"scene_a.tif\"]"),
        )]));
        assert!(!has_failed_assets(&[(
            HeaderName::from_static("x-failed-assets"),
            HeaderValue::from_static(""),
        )]));
        assert!(!has_failed_assets(&[(
            HeaderName::from_static("x-failed-assets"),
            HeaderValue::from_static("[]"),
        )]));
        assert!(has_failed_assets(&[(
            HeaderName::from_static("x-failed-assets"),
            HeaderValue::from_static("[\"scene_bad.tif\"]"),
        )]));
    }

    #[tokio::test]
    async fn failed_assets_tile_coalesces_singleflight_but_is_not_cached() {
        let cache = Arc::new(TileCache::new(64 * 1024));
        let calls = Arc::new(AtomicUsize::new(0));
        let mut partial_headers = TileHeaders::new();
        partial_headers.push_assets(&["scene_ok.tif".to_string()]);
        partial_headers.push_failed_assets(&["scene_bad.tif".to_string()]);
        assert_eq!(partial_headers.headers.len(), 2);
        assert!(partial_headers.has_failed_assets);

        // 1. Concurrent requests still coalesce via singleflight and receive the partial tile.
        let mut handles = Vec::new();
        for _ in 0..8 {
            let c = cache.clone();
            let n = calls.clone();
            let hdrs = partial_headers.clone();
            handles.push(tokio::spawn(async move {
                c.get_or_render_with_headers("partial_tile_k".into(), || async move {
                    n.fetch_add(1, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(25)).await;
                    Ok((Bytes::from_static(b"HOLED_PNG"), "image/png", hdrs))
                })
                .await
                .unwrap()
            }));
        }
        for h in handles {
            let tile = h.await.unwrap();
            assert_eq!(tile.bytes.as_ref(), b"HOLED_PNG");
            assert!(tile.has_failed_assets());
            assert!(tile.etag.is_none(), "partial tile must not carry an ETag");
            assert_eq!(tile.extra_headers.as_ref(), partial_headers.headers.as_slice());
        }
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(cache.coalesced.load(Ordering::Relaxed), 7);

        // 2. Partial tile must NOT be stored in the warm TileCache.
        assert!(cache.get("partial_tile_k").is_none());
        assert_eq!(cache.current_bytes(), 0);

        // 3. Once the upstream scene recovers, the next request re-renders and caches the complete tile.
        let mut complete_headers = TileHeaders::new();
        complete_headers.push_assets(&["scene_ok.tif".to_string(), "scene_bad.tif".to_string()]);
        let recovered = cache
            .get_or_render_with_headers("partial_tile_k".into(), || {
                let n = calls.clone();
                let hdrs = complete_headers.clone();
                async move {
                    n.fetch_add(1, Ordering::SeqCst);
                    Ok((Bytes::from_static(b"COMPLETE_PNG"), "image/png", hdrs))
                }
            })
            .await
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(recovered.bytes.as_ref(), b"COMPLETE_PNG");
        assert!(!recovered.has_failed_assets());
        assert!(recovered.etag.is_some());

        // 4. Subsequent request hits the warm cache with the complete tile.
        let warm = cache
            .get_or_render_with_headers("partial_tile_k".into(), || async move {
                panic!("recovered complete tile must be served from warm cache");
            })
            .await
            .unwrap();
        assert_eq!(warm.bytes.as_ref(), b"COMPLETE_PNG");
        assert_eq!(warm.extra_headers.as_ref(), complete_headers.headers.as_slice());
        assert_eq!(cache.hits.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn has_failed_assets_flag_controls_cacheability_without_header_parsing_1631() {
        let cache = TileCache::new(64 * 1024);

        // Explicit `has_failed_assets: true` skips caching and omits ETag even with no headers.
        let tile = cache
            .get_or_render_with_headers("flag_only_failed".into(), || async {
                Ok((
                    Bytes::from_static(b"PARTIAL"),
                    "image/png",
                    TileHeaders {
                        headers: Vec::new(),
                        has_failed_assets: true,
                    },
                ))
            })
            .await
            .unwrap();
        assert!(tile.has_failed_assets());
        assert!(tile.etag.is_none());
        assert!(cache.get("flag_only_failed").is_none());
    }

    #[tokio::test]
    async fn evict_uris_keeps_unrelated_cog_tiles_and_evicts_matching_1224() {
        let cache = TileCache::new(64 * 1024);
        let key_a_raw = "/cog/tiles/WebMercatorQuad/0/0/0.png?url=http://origin-a/a.tif";
        let key_a_enc = "/cog/tiles/WebMercatorQuad/1/0/0.png?url=http%3A%2F%2Forigin-a%2Fa.tif";
        let key_a_dem =
            "/cog/tiles/WebMercatorQuad/1/0/1.png?url=http://origin-b/b.tif&dem_url=http://origin-a/a.tif";
        let key_b = "/cog/tiles/WebMercatorQuad/0/0/0.png?url=http%3A%2F%2Forigin-b%2Fb.tif";
        let key_mosaic = "/mosaicjson/tiles/WebMercatorQuad/0/0/0.png?url=http://origin-b/m.json";

        for k in [key_a_raw, key_a_enc, key_a_dem, key_b, key_mosaic] {
            cache
                .get_or_render(k.to_string(), || async {
                    Ok((Bytes::from_static(b"PNG_DATA"), "image/png"))
                })
                .await
                .unwrap();
        }
        assert!(cache.current_bytes() > 0);

        // Invalidating origin-a/a.tif must evict A's tiles (raw, percent-encoded, dem_url) and
        // conservatively evict non-/cog/ entries, while keeping origin-b/b.tif cached!
        cache.evict_uris(&["http://origin-a/a.tif"]);

        let hits_before = cache.hits.load(Ordering::Relaxed);
        let b_tile = cache
            .get_or_render(key_b.to_string(), || async {
                panic!("unrelated COG B tile must remain cached after A invalidation");
            })
            .await
            .unwrap();
        assert_eq!(b_tile.bytes.as_ref(), b"PNG_DATA");
        assert_eq!(cache.hits.load(Ordering::Relaxed), hits_before + 1);

        // A's tiles must have been evicted (miss -> re-render).
        for evicted_key in [key_a_raw, key_a_enc, key_a_dem, key_mosaic] {
            let mut rendered = false;
            cache
                .get_or_render(evicted_key.to_string(), || {
                    rendered = true;
                    async { Ok((Bytes::from_static(b"FRESH_PNG"), "image/png")) }
                })
                .await
                .unwrap();
            assert!(rendered, "{evicted_key} must be evicted on A invalidation");
        }
    }

    #[test]
    fn tile_key_affected_by_uris_decodes_plus_percent_utf8_and_malformed() {
        // `+` and `%20` both decode to ASCII space in query values.
        assert!(tile_key_affected_by_uris(
            "/cog/tiles/WebMercatorQuad/0/0/0.png?url=http://origin-a/my+scene%20v1.tif",
            &["http://origin-a/my scene v1.tif"],
        ));
        assert!(!tile_key_affected_by_uris(
            "/cog/tiles/WebMercatorQuad/0/0/0.png?url=http://origin-a/my+scene%20v1.tif",
            &["http://origin-a/other.tif"],
        ));

        // Multi-byte UTF-8 percent-encoded sequences decode losslessly.
        assert!(tile_key_affected_by_uris(
            "/cog/tiles/WebMercatorQuad/0/0/0.png?url=http%3A%2F%2Forigin-a%2Fcaf%C3%A9.tif",
            &["http://origin-a/café.tif"],
        ));

        // Malformed `%ZZ` and truncated `%2` sequences pass through literally without panicking.
        assert!(tile_key_affected_by_uris(
            "/cog/tiles/WebMercatorQuad/0/0/0.png?url=http%3A%2F%2Forigin-a%2Fbad%ZZ%2",
            &["http://origin-a/bad%ZZ%2"],
        ));
        assert!(!tile_key_affected_by_uris(
            "/cog/tiles/WebMercatorQuad/0/0/0.png?url=http%3A%2F%2Forigin-a%2Fbad%ZZ%2",
            &["http://origin-a/other.tif"],
        ));

        // Invalid UTF-8 bytes are decoded lossily to U+FFFD.
        assert!(tile_key_affected_by_uris(
            "/cog/tiles/WebMercatorQuad/0/0/0.png?url=http%3A%2F%2Forigin-a%2F%FF.tif",
            &["http://origin-a/\u{FFFD}.tif"],
        ));
    }

    #[tokio::test]
    async fn dependency_validation_only_applies_to_the_entry_it_checked() {
        let uri = "https://origin.test/a.tif";
        let key = "/collections/first/tiles/0/0/0.png";
        let sources = |source_id| Some(vec![CogSourceVersion { uri: uri.into(), source_id }]);
        let always_fresh: &SourceValidator<'_> = &|_| Box::pin(async { true });

        for old_is_fresh in [true, false] {
            let cache = TileCache::new(64 * 1024);
            cache.get_or_render_with_sources(key.into(), always_fresh, || async {
                Ok((Bytes::from_static(b"old"), "image/png", sources(1)))
            }).await.unwrap();

            let started = Notify::new();
            let release = Notify::new();
            let checked = std::sync::Mutex::new(Vec::new());
            let validate: &SourceValidator<'_> = &|versions| {
                let (started, release, checked) = (&started, &release, &checked);
                Box::pin(async move {
                    let source_id = versions[0].source_id;
                    checked.lock().unwrap().push(source_id);
                    if source_id == 1 {
                        started.notify_one();
                        release.notified().await;
                        old_is_fresh
                    } else {
                        true
                    }
                })
            };

            let request = cache.get_or_render_with_sources(key.into(), validate, || async {
                panic!("the replacement tile should be a cache hit")
            });
            tokio::pin!(request);
            tokio::select! {
                _ = started.notified() => {}
                _ = &mut request => panic!("the first validation should wait for release"),
            }

            cache.evict_uris(&[uri]);
            cache.get_or_render_with_sources(key.into(), always_fresh, || async {
                Ok((Bytes::from_static(b"new"), "image/png", sources(2)))
            }).await.unwrap();

            release.notify_one();
            assert_eq!(&request.await.unwrap().bytes[..], b"new");
            assert_eq!(*checked.lock().unwrap(), [1, 2]);
        }
    }

    #[tokio::test]
    async fn invalidated_source_render_cannot_replace_new_ready_tile() {
        let cache = TileCache::new(64 * 1024);
        let uri = "https://origin.test/a.tif";
        let key = "/collections/first/tiles/0/0/0.png";
        let validate: &SourceValidator<'_> = &|_| Box::pin(async { true });
        let sources = |source_id| Some(vec![CogSourceVersion { uri: uri.into(), source_id }]);
        let started = Notify::new();
        let release = Notify::new();
        let old = cache.get_or_render_with_sources(key.into(), validate, || async {
            started.notify_one();
            release.notified().await;
            Ok((Bytes::from_static(b"old"), "image/png", sources(1)))
        });
        tokio::pin!(old);
        tokio::select! {
            _ = started.notified() => {}
            _ = &mut old => panic!("the old render should wait for release"),
        }

        cache.evict_uris(&[uri]);
        let new = cache.get_or_render_with_sources(key.into(), validate, || async {
            Ok((Bytes::from_static(b"new"), "image/png", sources(2)))
        }).await.unwrap();
        assert_eq!(&new.bytes[..], b"new");
        release.notify_one();
        let _ = old.await.unwrap();

        let ready = cache.get_or_render_with_sources(key.into(), validate, || async {
            panic!("the new render should still be cached")
        }).await.unwrap();
        assert_eq!(&ready.bytes[..], b"new");
    }

    #[tokio::test]
    async fn source_checked_render_without_a_complete_trace_is_not_retained() {
        let cache = TileCache::new(64 * 1024);
        let key = "/collections/first/tiles/0/0/0.png";
        let validate: &SourceValidator<'_> = &|_| Box::pin(async {
            panic!("an incomplete trace must never become a ready entry")
        });
        for (bytes, sources) in [(b"one", None), (b"two", Some(Vec::new()))] {
            let tile = cache.get_or_render_with_sources(key.into(), validate, || async {
                Ok((Bytes::from_static(bytes), "image/png", sources))
            }).await.unwrap();
            assert_eq!(&tile.bytes[..], bytes);
        }
        assert_eq!(cache.current_bytes(), 0);
    }

    #[tokio::test]
    async fn evict_uris_detaches_inflight_so_stale_completion_never_clobbers_fresh_tile_1626() {
        let cache = Arc::new(TileCache::new(1024 * 1024));
        let uri = "http://origin-a/scene.tif";
        let key = format!("/cog/tiles/WebMercatorQuad/0/0/0.png?url={uri}");

        let started_a = Arc::new(tokio::sync::Notify::new());
        let release_a = Arc::new(tokio::sync::Notify::new());

        let c_a = Arc::clone(&cache);
        let k_a = key.clone();
        let s_a = Arc::clone(&started_a);
        let r_a = Arc::clone(&release_a);
        let task_a = tokio::spawn(async move {
            c_a.get_or_render(k_a, || async move {
                s_a.notify_one();
                r_a.notified().await;
                Ok((Bytes::from_static(b"OLD_A"), "image/png"))
            })
            .await
            .unwrap()
        });

        started_a.notified().await;

        // Source is replaced while A is in flight -> evict_uris detaches A's inflight slot.
        cache.evict_uris(&[uri]);

        // New caller B arrives after invalidation: must NOT join stale A, must render B.
        let tile_b = cache
            .get_or_render(key.clone(), || async {
                Ok((Bytes::from_static(b"NEW_B"), "image/png"))
            })
            .await
            .unwrap();
        assert_eq!(tile_b.bytes.as_ref(), b"NEW_B");

        // Now let stale A finish LAST: it returns OLD_A to its own caller, but must NOT
        // overwrite NEW_B in `ready`.
        release_a.notify_one();
        let tile_a = task_a.await.unwrap();
        assert_eq!(tile_a.bytes.as_ref(), b"OLD_A");

        // Subsequent warm lookup must serve NEW_B (and its ETag), never OLD_A.
        let warm = cache
            .get_or_render(key, || async {
                panic!("expected warm hit for NEW_B, not a re-render");
            })
            .await
            .unwrap();
        assert_eq!(warm.bytes.as_ref(), b"NEW_B");
        assert_eq!(warm.etag, tile_b.etag);
        assert_ne!(warm.etag, tile_a.etag);
    }

    #[tokio::test]
    async fn uncached_local_render_bypasses_singleflight_on_inflight_chunk_rewrite_1703() {
        use std::sync::atomic::AtomicU8;

        let cache = Arc::new(TileCache::new(1024 * 1024));
        let key = "/zarr/tiles/WebMercatorQuad/0/0/0.png?url=/tmp/local.zarr#fs:zarr.json:1:100:42"
            .to_string();
        let chunk_version = Arc::new(AtomicU8::new(1));

        let entered_a = Arc::new(tokio::sync::Notify::new());
        let release_a = Arc::new(tokio::sync::Notify::new());

        // Start in-flight render A for a mutable local Zarr store (`CachePolicy::Bypass`).
        let c_a = Arc::clone(&cache);
        let k_a = key.clone();
        let v_a = Arc::clone(&chunk_version);
        let e_a = Arc::clone(&entered_a);
        let r_a = Arc::clone(&release_a);
        let task_a = tokio::spawn(async move {
            c_a.get_or_render_with_policy(k_a, CachePolicy::Bypass, || async move {
                let seen = v_a.load(Ordering::SeqCst);
                e_a.notify_one();
                r_a.notified().await;
                Ok((Bytes::from(format!("CHUNK_V{seen}")), "image/png"))
            })
            .await
            .unwrap()
        });

        entered_a.notified().await;

        // Chunk-only rewrite happens in place while render A is still in flight (metadata
        // validator / `key` is unchanged).
        chunk_version.store(2, Ordering::SeqCst);

        // Post-rewrite request B arrives while A is paused: must NOT coalesce onto stale A,
        // and must complete immediately with CHUNK_V2.
        let v_b = Arc::clone(&chunk_version);
        let tile_b = cache
            .get_or_render_with_policy(key, CachePolicy::Bypass, || async move {
                let seen = v_b.load(Ordering::SeqCst);
                Ok((Bytes::from(format!("CHUNK_V{seen}")), "image/png"))
            })
            .await
            .unwrap();
        assert_eq!(tile_b.bytes.as_ref(), b"CHUNK_V2");
        assert_eq!(
            cache.coalesced.load(Ordering::Relaxed),
            0,
            "mutable local render must not coalesce onto pre-rewrite in-flight render"
        );

        release_a.notify_one();
        let tile_a = task_a.await.unwrap();
        assert_eq!(tile_a.bytes.as_ref(), b"CHUNK_V1");
        assert_eq!(cache.ready.len(), 0);
    }

    #[tokio::test]
    async fn maybe_cached_false_coalesces_concurrent_renders_without_retaining_ready_1703() {
        let cache = Arc::new(TileCache::new(1024 * 1024));
        let key = "/tiles/coalesce-only/0/0/0.png".to_string();
        let render_calls = Arc::new(AtomicUsize::new(0));
        let entered = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());

        let c1 = Arc::clone(&cache);
        let k1 = key.clone();
        let calls1 = Arc::clone(&render_calls);
        let e1 = Arc::clone(&entered);
        let r1 = Arc::clone(&release);
        let t1 = tokio::spawn(async move {
            c1.get_or_render_maybe_cached(k1, false, || async move {
                calls1.fetch_add(1, Ordering::SeqCst);
                e1.notify_one();
                r1.notified().await;
                Ok((Bytes::from_static(b"COALESCED_V1"), "image/png"))
            })
            .await
            .unwrap()
        });

        entered.notified().await;

        let c2 = Arc::clone(&cache);
        let k2 = key.clone();
        let calls2 = Arc::clone(&render_calls);
        let t2 = tokio::spawn(async move {
            c2.get_or_render_maybe_cached(k2, false, || async move {
                calls2.fetch_add(1, Ordering::SeqCst);
                Ok((Bytes::from_static(b"SHOULD_NOT_RUN"), "image/png"))
            })
            .await
            .unwrap()
        });

        // Wait until t2 registers as a coalesced follower before releasing t1.
        for _ in 0..100 {
            if cache.coalesced.load(Ordering::Relaxed) >= 1 {
                break;
            }
            tokio::task::yield_now().await;
        }
        release.notify_one();

        let res1 = t1.await.unwrap();
        let res2 = t2.await.unwrap();
        assert_eq!(res1.bytes.as_ref(), b"COALESCED_V1");
        assert_eq!(res2.bytes.as_ref(), b"COALESCED_V1");
        assert_eq!(render_calls.load(Ordering::SeqCst), 1);
        assert_eq!(cache.coalesced.load(Ordering::Relaxed), 1);
        assert_eq!(
            cache.ready.len(),
            0,
            "coalescing-only mode must not retain result in warm ready cache"
        );

        // Subsequent sequential call must re-render because ready map was not populated.
        let calls3 = Arc::clone(&render_calls);
        let res3 = cache
            .get_or_render_maybe_cached(key, false, || async move {
                calls3.fetch_add(1, Ordering::SeqCst);
                Ok((Bytes::from_static(b"FRESH_V2"), "image/png"))
            })
            .await
            .unwrap();
        assert_eq!(res3.bytes.as_ref(), b"FRESH_V2");
        assert_eq!(render_calls.load(Ordering::SeqCst), 2);
        assert_eq!(cache.ready.len(), 0);
    }

    #[tokio::test]
    async fn cached_tile_render_releases_working_memory_budget_1759() {
        let budget = Arc::new(cogzilla_tiler::deps::raster::WorkingMemoryBudget::new(
            64 * 1024 * 1024,
        ));
        let cache = TileCache::new(4 * 1024 * 1024);
        let budget_c = Arc::clone(&budget);
        let tile = cache
            .get_or_render_with_etag("/cog/tiles/0/0/0.npy?url=mem://test.tif".to_string(), || async move {
                let _lease = budget_c.try_acquire(16 * 1024 * 1024)?;
                Ok((Bytes::from(vec![42u8; 64 * 1024]), "application/x-npy", None))
            })
            .await
            .expect("cached tile render succeeds");
        assert_eq!(tile.bytes.len(), 64 * 1024);
        assert_eq!(cache.ready.len(), 1, "rendered tile must remain cached");
        assert_eq!(budget.peak_bytes(), 16 * 1024 * 1024);
        assert_eq!(
            budget.live_bytes(),
            0,
            "live_bytes must return to 0 while tile stays resident in TileCache"
        );
    }
}
