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
mod tests;
