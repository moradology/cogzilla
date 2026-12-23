use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use bytes::Bytes;
use cogzilla_tiler::{ByteBudget, CogSourceVersion, StampedMapEvictTarget, SyncMap};
use dashmap::DashMap;
use hyper::header::{HeaderName, HeaderValue};
use tokio::sync::watch;

use cogzilla_tiler::TilerError;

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
                | "application/vnd.quantized-mesh"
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

/// Every URI a tile's bytes can depend on: its manifests as well as its rasters.
#[derive(Clone, Debug)]
struct SourceUris {
    /// COGs that the render may read, and records in the tile's [`SourceVersions`] if it does.
    /// A tile with versions keeps only the recorded ones.
    recorded: Arc<[String]>,
    /// Everything else.
    other: Arc<[String]>,
}

impl SourceUris {
    fn iter(&self) -> impl Iterator<Item = &String> {
        self.recorded.iter().chain(self.other.iter())
    }
}

/// Cache key plus, when the route knows it, the complete list of URIs the tile depends on.
#[derive(Clone, Debug)]
pub(crate) struct TileKey {
    key: Arc<str>,
    source_uris: Option<SourceUris>,
}

impl From<String> for TileKey {
    fn from(key: String) -> Self {
        Self {
            key: Arc::from(key),
            source_uris: None,
        }
    }
}

impl TileKey {
    /// Scope invalidation of this tile to `uris` (#3480).
    ///
    /// They must cover every URI whose change could alter the bytes stored under `key`,
    /// manifests included, because [`TileCache::evict_uris`] keeps the tile when none of them is
    /// invalidated. Leave the key unscoped when any of them is unknown. An empty list says
    /// nothing about the tile, so it counts as unknown.
    pub(crate) fn scoped<'a>(key: String, uris: impl IntoIterator<Item = &'a String>) -> Self {
        Self::scoped_with_reads(key, [], uris)
    }

    /// Like [`Self::scoped`], for a render that records which of the `cogs` it opened. Once it is
    /// cached with those versions, the `cogs` it skipped no longer affect the tile.
    pub(crate) fn scoped_with_reads<'a>(
        key: String,
        cogs: impl IntoIterator<Item = &'a String>,
        other: impl IntoIterator<Item = &'a String>,
    ) -> Self {
        let uris = SourceUris {
            recorded: cogs.into_iter().cloned().collect(),
            other: other.into_iter().cloned().collect(),
        };
        let known = uris.iter().next().is_some();
        Self {
            key: Arc::from(key),
            source_uris: known.then_some(uris),
        }
    }
}

type RenderOutput = (Bytes, &'static str, Option<String>, TileHeaders);

/// Rendered tile payload accepted by [`TileCache::get_or_render`] and friends via [`From`].
#[derive(Debug)]
pub struct RenderedTile {
    output: RenderOutput,
    sources: Option<SourceVersions>,
}

impl From<(Bytes, &'static str)> for RenderedTile {
    fn from((bytes, ct): (Bytes, &'static str)) -> Self {
        Self {
            output: (bytes, ct, None, TileHeaders::default()),
            sources: None,
        }
    }
}

impl From<(Bytes, &'static str, TileHeaders)> for RenderedTile {
    fn from((bytes, ct, headers): (Bytes, &'static str, TileHeaders)) -> Self {
        Self {
            output: (bytes, ct, None, headers),
            sources: None,
        }
    }
}

impl From<(Bytes, &'static str, Option<String>)> for RenderedTile {
    fn from((bytes, ct, etag_extra): (Bytes, &'static str, Option<String>)) -> Self {
        Self {
            output: (bytes, ct, etag_extra, TileHeaders::default()),
            sources: None,
        }
    }
}

impl From<RenderOutput> for RenderedTile {
    fn from(output: RenderOutput) -> Self {
        Self {
            output,
            sources: None,
        }
    }
}

struct ReadyEntry {
    tile: CachedTile,
    sources: Option<SourceVersions>,
    /// See [`InFlightSlot::source_uris`].
    source_uris: Option<SourceUris>,
    generation: u64,
    byte_len: usize,
    last_used: AtomicU64,
}

type InFlightResult = Result<CachedTile, Arc<TilerError>>;

struct InFlightSlot {
    rx: watch::Receiver<Option<InFlightResult>>,
    stale: AtomicBool,
    /// Complete source list when the route resolved it before claiming the key. `None` means
    /// unknown, so outside `/cog/` any invalidated URI affects the tile (#3480).
    source_uris: Option<SourceUris>,
}

/// Read-only singleflight follower handle (#3358).
///
/// Followers can only await the leader's result; they cannot publish into [`TileCache`] or
/// arm a [`PublishPermit`].
#[derive(Debug)]
pub struct TileSubscription {
    rx: watch::Receiver<Option<InFlightResult>>,
}

impl TileSubscription {
    /// Wait for the flight leader to publish a result. Returns `None` if the leader was
    /// dropped/cancelled before publishing so the caller should re-claim.
    pub async fn wait(mut self) -> Option<Result<CachedTile, TilerError>> {
        if let Some(res) = self.rx.borrow().clone() {
            return Some(res.map_err(TilerError::Shared));
        }
        let res = {
            let _wait = cogzilla_tiler::track_upstream_wait();
            self.rx
                .wait_for(Option::is_some)
                .await
                .ok()
                .and_then(|v| v.clone())
        };
        res.map(|r| r.map_err(TilerError::Shared))
    }
}

/// Non-`Clone` unique publication authority for a [`TileCache`] flight (#3358).
///
/// Bound to `(key, slot, captured_epoch)`, auto-aborts (detaching the flight slot without
/// broadcasting) on `Drop`, and is the sole way to publish a flight result into `ready`.
pub struct PublishPermit<'a> {
    cache: &'a TileCache,
    key: Arc<str>,
    slot: Arc<InFlightSlot>,
    tx: watch::Sender<Option<InFlightResult>>,
    captured_epoch: u64,
    finished: bool,
    detached: bool,
}

impl std::fmt::Debug for PublishPermit<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PublishPermit")
            .field("key", &self.key)
            .field("captured_epoch", &self.captured_epoch)
            .field("finished", &self.finished)
            .finish_non_exhaustive()
    }
}

impl<'a> PublishPermit<'a> {
    #[inline]
    fn detach_slot(&mut self) {
        if !self.detached {
            self.detached = true;
            self.cache
                .inflight
                .remove_if(&self.key, |_, v| Arc::ptr_eq(v, &self.slot));
        }
    }

    /// Publish a rendered tile to all enrolled waiters and (when `retain` is `true` and
    /// neither the flight slot nor the cache epoch was invalidated) into the warm `ready` map.
    pub fn publish(mut self, tile: CachedTile, retain: bool, sources: Option<SourceVersions>) {
        self.finished = true;
        // Wake all singleflight waiters immediately BEFORE any ready-cache LRU eviction scan,
        // while keeping the slot in `inflight` until ready-cache publication finishes so
        // concurrent `clear()`/`evict_uris()` cannot miss both.
        self.tx.send_replace(Some(Ok(tile.clone())));
        let _publish_guard = retain.then(|| {
            self.cache
                .publish_lock
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        });
        let outcome = if !retain {
            PublicationResult::BroadcastOnly
        } else if self.cache.epoch.load(Ordering::Acquire) != self.captured_epoch {
            PublicationResult::EpochMismatch
        } else if self.slot.stale.load(Ordering::Acquire) {
            PublicationResult::StaleSlot
        } else {
            let has_failed = tile.has_failed_assets();
            let max_bytes = self.cache.budget.max_bytes();
            if self.cache.insert_ready(
                Arc::clone(&self.key),
                tile,
                sources,
                self.slot.source_uris.clone(),
            ) {
                PublicationResult::Inserted
            } else if max_bytes > 0 && !has_failed {
                PublicationResult::Oversize
            } else {
                PublicationResult::BroadcastOnly
            }
        };
        self.cache.record_publication(outcome);
        // Detach the matching inflight slot BEFORE releasing `_publish_guard` so a validator
        // acquiring the write guard to evict a rejected `ready` entry can never subsequently
        // join the completed flight (#3401).
        self.detach_slot();
    }

    /// Broadcast a terminal error to all enrolled waiters and detach the flight slot.
    pub fn fail(mut self, err: Arc<TilerError>) {
        self.finished = true;
        self.cache.record_publication(PublicationResult::Failed);
        self.tx.send_replace(Some(Err(err)));
        self.detach_slot();
    }

    /// Explicitly abort without broadcasting so a live follower can re-claim leadership.
    pub fn abort(self) {
        drop(self);
    }
}

impl Drop for PublishPermit<'_> {
    fn drop(&mut self) {
        if !self.finished {
            self.cache.record_publication(PublicationResult::Abandoned);
        }
        // Remove the slot from `inflight` before `self.tx` drops and wakes cancelled waiters.
        self.detach_slot();
    }
}

/// Outcome of claiming a [`TileCache`] key (#3358).
#[derive(Debug)]
pub enum TileClaim<'a> {
    /// Lock-free/sharded warm cache hit.
    Hit(CachedTile),
    /// Another task owns the in-flight render; await it via [`TileSubscription::wait`].
    Follow(TileSubscription),
    /// This caller owns the unique non-`Clone` [`PublishPermit`] for this flight.
    Lead(PublishPermit<'a>),
}

enum ElectOutcome<'a> {
    Follow(TileSubscription),
    Lead(PublishPermit<'a>),
    RetryValidation,
}

/// Bounded per-claim outcome recorded by [`TileCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum CacheClaim {
    Hit = 0,
    Follow = 1,
    Lead = 2,
    Bypass = 3,
}

impl CacheClaim {
    pub const ALL: [Self; 4] = [Self::Hit, Self::Follow, Self::Lead, Self::Bypass];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hit => "hit",
            Self::Follow => "follow",
            Self::Lead => "lead",
            Self::Bypass => "bypass",
        }
    }
}

/// Bounded terminal outcome of a [`PublishPermit`] recorded by [`TileCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum PublicationResult {
    Inserted = 0,
    BroadcastOnly = 1,
    Oversize = 2,
    StaleSlot = 3,
    EpochMismatch = 4,
    Failed = 5,
    Abandoned = 6,
}

impl PublicationResult {
    pub const ALL: [Self; 7] = [
        Self::Inserted,
        Self::BroadcastOnly,
        Self::Oversize,
        Self::StaleSlot,
        Self::EpochMismatch,
        Self::Failed,
        Self::Abandoned,
    ];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Inserted => "inserted",
            Self::BroadcastOnly => "broadcast_only",
            Self::Oversize => "oversize",
            Self::StaleSlot => "stale_slot",
            Self::EpochMismatch => "epoch_mismatch",
            Self::Failed => "failed",
            Self::Abandoned => "abandoned",
        }
    }
}

/// Request-local disposition returned alongside a [`CachedTile`] (never stored inside `CachedTile`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileCacheDisposition {
    pub claim: CacheClaim,
    pub flight_wait: std::time::Duration,
}

/// Snapshot of bounded [`TileCache`] owner-emitted claim and publication counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileCacheTelemetrySnapshot {
    pub claims: [u64; 4],
    pub publications: [u64; 7],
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
    /// Monotonic epoch bumped on every `clear()` so pre-clear permits and bindings can never
    /// publish into a post-clear cache (#3358).
    epoch: AtomicU64,
    budget: ByteBudget,
    pub hits: AtomicU64,
    pub misses: AtomicU64,
    pub coalesced: AtomicU64,
    claims: [AtomicU64; 4],
    publications: [AtomicU64; 7],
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
            epoch: AtomicU64::new(0),
            budget: ByteBudget::new(max_bytes as u64),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            coalesced: AtomicU64::new(0),
            claims: std::array::from_fn(|_| AtomicU64::new(0)),
            publications: std::array::from_fn(|_| AtomicU64::new(0)),
        }
    }

    #[inline]
    fn record_claim(&self, claim: CacheClaim) {
        self.claims[claim.index()].fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    fn record_publication(&self, result: PublicationResult) {
        self.publications[result.index()].fetch_add(1, Ordering::Relaxed);
    }

    /// Snapshot bounded owner-emitted claim and publication counters.
    pub fn telemetry_snapshot(&self) -> TileCacheTelemetrySnapshot {
        TileCacheTelemetrySnapshot {
            claims: std::array::from_fn(|i| self.claims[i].load(Ordering::Relaxed)),
            publications: std::array::from_fn(|i| self.publications[i].load(Ordering::Relaxed)),
        }
    }

    pub fn current_bytes(&self) -> usize {
        self.budget.current_bytes() as usize
    }

    pub fn max_bytes(&self) -> usize {
        self.budget.max_bytes() as usize
    }

    /// Monotonic cache epoch incremented on every [`Self::clear`].
    #[inline]
    pub fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    /// Lock-free/sharded warm lookup for unversioned ready entries (#3358).
    pub fn try_get_fast(&self, key: &str) -> Option<CachedTile> {
        if self.budget.max_bytes() == 0 {
            return None;
        }
        let tile = self.ready.with_value(key, |entry| {
            entry.sources.is_none().then(|| {
                self.budget.touch_hit(&entry.last_used);
                entry.tile.clone()
            })
        })??;
        self.hits.fetch_add(1, Ordering::Relaxed);
        Some(tile)
    }

    /// Claim `key` for singleflight execution, returning either a warm `Hit`, a read-only
    /// `Follow(TileSubscription)`, or a unique non-`Clone` `Lead(PublishPermit)` (#3358).
    pub fn claim(&self, key: Arc<str>, use_ready: bool) -> TileClaim<'_> {
        self.claim_with_epoch(key, use_ready, None)
    }

    fn claim_with_epoch(
        &self,
        key: Arc<str>,
        use_ready: bool,
        expected_epoch: Option<u64>,
    ) -> TileClaim<'_> {
        loop {
            if use_ready && let Some(tile) = self.try_get_fast(&key) {
                self.record_claim(CacheClaim::Hit);
                return TileClaim::Hit(tile);
            }
            match self.elect_slot(key.clone(), use_ready, false, expected_epoch, None) {
                ElectOutcome::Follow(sub) => {
                    self.record_claim(CacheClaim::Follow);
                    return TileClaim::Follow(sub);
                }
                ElectOutcome::Lead(permit) => {
                    self.record_claim(CacheClaim::Lead);
                    return TileClaim::Lead(permit);
                }
                ElectOutcome::RetryValidation => continue,
            }
        }
    }

    fn elect_slot(
        &self,
        key: Arc<str>,
        use_ready: bool,
        has_validator: bool,
        expected_epoch: Option<u64>,
        source_uris: Option<SourceUris>,
    ) -> ElectOutcome<'_> {
        use dashmap::mapref::entry::Entry;
        match self.inflight.entry(key.clone()) {
            Entry::Occupied(occ) => {
                let rx = occ.get().rx.clone();
                drop(occ);
                self.coalesced.fetch_add(1, Ordering::Relaxed);
                ElectOutcome::Follow(TileSubscription { rx })
            }
            Entry::Vacant(vac) => {
                // Retry ready lookup/validation outside the shard lock if the previous owner
                // just published into `ready` before we acquired the vacant slot (#3401).
                if use_ready
                    && self
                        .ready
                        .with_value(&key, |entry| has_validator || entry.sources.is_none())
                        == Some(true)
                {
                    return ElectOutcome::RetryValidation;
                }
                let captured_epoch = expected_epoch.unwrap_or_else(|| self.epoch());
                let (tx, rx) = watch::channel(None);
                let slot = Arc::new(InFlightSlot {
                    rx,
                    stale: AtomicBool::new(false),
                    source_uris,
                });
                let _ = vac.insert(Arc::clone(&slot));
                self.misses.fetch_add(1, Ordering::Relaxed);
                ElectOutcome::Lead(PublishPermit {
                    cache: self,
                    key,
                    slot,
                    tx,
                    captured_epoch,
                    finished: false,
                    detached: false,
                })
            }
        }
    }

    pub fn clear(&self) {
        let _publish_guard = self
            .publish_lock
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.epoch.fetch_add(1, Ordering::AcqRel);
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

    /// Evict cached tiles that may have been derived from any URI in `uris`, leaving `/cog/`
    /// tiles (#1224) and tiles with a known source list (#3480) cached when unrelated. Also marks
    /// and detaches matching in-flight renders so post-invalidation callers start fresh renders
    /// and stale completions never repopulate `ready`.
    pub fn evict_uris(&self, uris: &[&str]) {
        self.evict_matching_uris(uris, true);
    }

    /// Evict ready tiles known to depend on any URI in `uris`, whose freshness is unknown.
    /// Entries with recorded versions perform their own checks on lookup.
    pub(crate) fn evict_for_unverified_uris(&self, uris: &[&str]) {
        self.evict_matching_uris(uris, false);
    }

    fn evict_matching_uris(&self, uris: &[&str], include_versioned: bool) {
        if uris.is_empty() {
            return;
        }
        let uri_set: ahash::HashSet<&str> = uris.iter().copied().collect();
        let names_uri = |key: &str, source_uris: &Option<SourceUris>| {
            source_uris
                .iter()
                .flat_map(|sources| sources.iter())
                .any(|uri| uri_set.contains(uri.as_str()))
                || tile_key_url_param_matches(key, uris) == Some(true)
        };
        let affected_by_uris = |key: &str, source_uris: &Option<SourceUris>| match source_uris {
            Some(_) => names_uri(key, source_uris),
            None => tile_key_affected_by_uris(key, uris),
        };
        let _publish_guard = self
            .publish_lock
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // Only detach live in-flight renders on observed invalidation (`include_versioned == true`);
        // unverified cold-URI uncertainty (`evict_for_unverified_uris`) must not detach unrelated
        // non-COG flights (e.g. concurrent cold STAC bursts) (#3401).
        if include_versioned {
            self.inflight.retain(|key, slot| {
                if affected_by_uris(key, &slot.source_uris) {
                    slot.stale.store(true, Ordering::Release);
                    false
                } else {
                    true
                }
            });
        }
        let mut removed = 0u64;
        self.ready.retain(|key, entry| {
            let affected = match &entry.sources {
                Some(sources) => {
                    include_versioned
                        && (sources
                            .iter()
                            .any(|source| uri_set.contains(source.uri.as_str()))
                            || names_uri(key, &entry.source_uris))
                }
                None if include_versioned => affected_by_uris(key, &entry.source_uris),
                // On cold-URI uncertainty (`evict_for_unverified_uris`), only evict unversioned
                // entries whose source list or `url=` names one of `uris`, preserving unrelated
                // warm non-COG/STAC tiles (#3401).
                None => names_uri(key, &entry.source_uris),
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

    fn insert_ready(
        &self,
        key: Arc<str>,
        tile: CachedTile,
        sources: Option<SourceVersions>,
        mut source_uris: Option<SourceUris>,
    ) -> bool {
        if self.budget.max_bytes() == 0 || tile.has_failed_assets() {
            return false;
        }
        let headers_bytes: usize = tile
            .extra_headers
            .iter()
            .map(|(k, v)| k.as_str().len() + v.len() + 16)
            .sum();
        let source_bytes = sources.as_ref().map_or(0, |sources| {
            sources
                .iter()
                .map(|source| std::mem::size_of::<CogSourceVersion>() + source.uri.capacity())
                .sum()
        });
        if sources.is_some()
            && let Some(uris) = &mut source_uris
        {
            uris.recorded = Arc::from([]);
        }
        let source_uri_bytes: usize = source_uris.as_ref().map_or(0, |uris| {
            uris.iter()
                .map(|uri| std::mem::size_of::<String>() + uri.capacity())
                .sum()
        });
        let byte_len =
            tile.bytes.len() + key.len() + headers_bytes + source_bytes + source_uri_bytes + 64;
        if (byte_len as u64) > self.budget.max_bytes() {
            return false;
        }
        // Reserve `byte_len` before inserting so concurrent eviction/clear cannot subtract first.
        let reservation = self.budget.reserve(byte_len as u64);
        let stamp = reservation.stamp();
        let old_len = self
            .ready
            .insert(
                key,
                ReadyEntry {
                    tile,
                    sources,
                    source_uris,
                    generation: stamp,
                    byte_len,
                    last_used: AtomicU64::new(stamp),
                },
            )
            .map(|old| old.byte_len as u64)
            .unwrap_or(0);

        if reservation.commit(old_len) > self.budget.max_bytes() {
            let target = StampedMapEvictTarget::byte_bounded(
                &self.ready,
                |e| &e.last_used,
                |e| e.byte_len as u64,
            );
            self.budget
                .evict_after_insert(&target, || self.budget.max_bytes(), stamp);
        }
        true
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
        self.insert_ready(Arc::from(key), tile, None, None);
    }

    /// Execute `render_fn` with request-level singleflight deduplication and optional LRU caching.
    ///
    /// `render_fn` may return any tuple convertible into [`RenderedTile`]: `(Bytes, &'static str)`,
    /// `(Bytes, &'static str, TileHeaders)`, `(Bytes, &'static str, Option<String>)`, or
    /// `(Bytes, &'static str, Option<String>, TileHeaders)`.
    pub async fn get_or_render<F, Fut, Product>(
        &self,
        key: String,
        render_fn: F,
    ) -> Result<CachedTile, TilerError>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<Product, TilerError>>,
        Product: Into<RenderedTile>,
    {
        Ok(self
            .get_or_render_full(key, false, CachePolicy::CacheAndCoalesce, None, render_fn)
            .await?
            .0)
    }

    /// Like [`Self::get_or_render`], returning the per-call [`TileCacheDisposition`] alongside
    /// the [`CachedTile`] without storing request-specific state inside the cache entry.
    pub(crate) async fn get_or_render_with_disposition<F, Fut, Product>(
        &self,
        key: impl Into<TileKey>,
        render_fn: F,
    ) -> Result<(CachedTile, TileCacheDisposition), TilerError>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<Product, TilerError>>,
        Product: Into<RenderedTile>,
    {
        self.get_or_render_full(key, false, CachePolicy::CacheAndCoalesce, None, render_fn)
            .await
    }

    /// Like [`Self::get_or_render`], with an explicit [`CachePolicy`] controlling ready-map
    /// retention and singleflight coalescing independently.
    pub async fn get_or_render_with_policy<F, Fut, Product>(
        &self,
        key: String,
        policy: CachePolicy,
        render_fn: F,
    ) -> Result<CachedTile, TilerError>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<Product, TilerError>>,
        Product: Into<RenderedTile>,
    {
        Ok(self
            .get_or_render_full(key, false, policy, None, render_fn)
            .await?
            .0)
    }

    /// Like [`Self::get_or_render_with_policy`], for a [`TileKey`] that may carry its sources.
    pub(crate) async fn get_or_render_keyed<F, Fut, Product>(
        &self,
        key: TileKey,
        policy: CachePolicy,
        render_fn: F,
    ) -> Result<CachedTile, TilerError>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<Product, TilerError>>,
        Product: Into<RenderedTile>,
    {
        Ok(self
            .get_or_render_full(key, false, policy, None, render_fn)
            .await?
            .0)
    }

    /// Like [`Self::get_or_render`], but always generates a deterministic weak `ETag` even for
    /// non-binary representations such as `application/json`.
    pub async fn get_or_render_with_forced_etag<F, Fut, Product>(
        &self,
        key: String,
        render_fn: F,
    ) -> Result<CachedTile, TilerError>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<Product, TilerError>>,
        Product: Into<RenderedTile>,
    {
        Ok(self
            .get_or_render_full(key, true, CachePolicy::CacheAndCoalesce, None, render_fn)
            .await?
            .0)
    }

    /// Validate an exact ready entry's source generations before serving it.
    /// An incomplete source trace can be shared by waiters but is never retained.
    #[cfg(test)]
    pub(crate) async fn get_or_render_with_sources<F, Fut>(
        &self,
        key: String,
        validate: &SourceValidator<'_>,
        render_fn: F,
    ) -> Result<CachedTile, TilerError>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<(RenderedTile, Option<Vec<CogSourceVersion>>), TilerError>>,
    {
        Ok(self
            .get_or_render_with_sources_and_disposition(key, validate, render_fn)
            .await?
            .0)
    }

    /// Validate an exact ready entry's source generations before serving it, returning both the
    /// [`CachedTile`] and the per-call [`TileCacheDisposition`].
    pub(crate) async fn get_or_render_with_sources_and_disposition<F, Fut>(
        &self,
        key: impl Into<TileKey>,
        validate: &SourceValidator<'_>,
        render_fn: F,
    ) -> Result<(CachedTile, TileCacheDisposition), TilerError>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<(RenderedTile, Option<Vec<CogSourceVersion>>), TilerError>>,
    {
        self.get_or_render_full(
            key,
            false,
            CachePolicy::CacheAndCoalesce,
            Some(validate),
            || async move {
                let (mut tile, sources) = render_fn().await?;
                tile.sources = sources.filter(|sources| !sources.is_empty()).map(Arc::from);
                Ok(tile)
            },
        )
        .await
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
            return self.ready.with_value(key, |entry| {
                entry.sources.is_none().then(|| get_tile(entry))
            })?;
        };
        loop {
            let (generation, sources) = self
                .ready
                .with_value(key, |entry| (entry.generation, entry.sources.clone()))?;
            if let Some(sources) = sources
                && validate(sources).await
            {
                if let Some(tile) = self
                    .ready
                    .with_value(key, |entry| {
                        (entry.generation == generation).then(|| get_tile(entry))
                    })
                    .flatten()
                {
                    return Some(tile);
                }
            } else {
                // Once an entry can be removed here, the render that published
                // it has detached. A miss cannot join that completed flight.
                let _publish_guard = self
                    .publish_lock
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some((_, entry)) = self
                    .ready
                    .remove_if(key, |_, entry| entry.generation == generation)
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
        key: impl Into<TileKey>,
        force_etag: bool,
        policy: CachePolicy,
        validate: Option<&SourceValidator<'_>>,
        render_fn: F,
    ) -> Result<(CachedTile, TileCacheDisposition), TilerError>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<Product, TilerError>>,
        Product: Into<RenderedTile>,
    {
        let use_ready = matches!(policy, CachePolicy::CacheAndCoalesce) && self.max_bytes() > 0;
        let use_coalesce = !matches!(policy, CachePolicy::Bypass);

        let TileKey { key, source_uris } = key.into();
        let mut total_flight_wait = std::time::Duration::ZERO;

        // 2. Acquire singleflight ownership (`PublishPermit`) unless the caller explicitly
        // requested `CachePolicy::Bypass`.
        let (permit, claim) = if use_coalesce {
            loop {
                // Re-check in case a previous singleflight owner just published.
                if use_ready && let Some(tile) = self.ready_hit(&key, validate).await {
                    self.record_claim(CacheClaim::Hit);
                    return Ok((
                        tile,
                        TileCacheDisposition {
                            claim: CacheClaim::Hit,
                            flight_wait: total_flight_wait,
                        },
                    ));
                }

                match self.elect_slot(
                    key.clone(),
                    use_ready,
                    validate.is_some(),
                    None,
                    source_uris.clone(),
                ) {
                    ElectOutcome::Follow(sub) => {
                        let wait_start = std::time::Instant::now();
                        let res = sub.wait().await;
                        total_flight_wait = total_flight_wait.saturating_add(wait_start.elapsed());
                        if let Some(res) = res {
                            self.record_claim(CacheClaim::Follow);
                            return res.map(|tile| {
                                (
                                    tile,
                                    TileCacheDisposition {
                                        claim: CacheClaim::Follow,
                                        flight_wait: total_flight_wait,
                                    },
                                )
                            });
                        }
                        // Owner dropped/cancelled without publishing a result: loop to retry and become the new owner.
                        continue;
                    }
                    ElectOutcome::RetryValidation => continue,
                    ElectOutcome::Lead(permit) => {
                        self.record_claim(CacheClaim::Lead);
                        break (Some(permit), CacheClaim::Lead);
                    }
                }
            }
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
            self.record_claim(CacheClaim::Bypass);
            (None, CacheClaim::Bypass)
        };

        match Box::pin(render_fn()).await {
            Ok(product) => {
                let RenderedTile {
                    output: (bytes, content_type, etag_extra, extra_headers),
                    sources,
                } = product.into();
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
                if let Some(permit) = permit {
                    let retain =
                        use_ready && !has_failed && (validate.is_none() || sources.is_some());
                    permit.publish(tile.clone(), retain, sources);
                }
                Ok((
                    tile,
                    TileCacheDisposition {
                        claim,
                        flight_wait: total_flight_wait,
                    },
                ))
            }
            // Dropping the unpublished permit lets a live subscriber become the owner.
            Err(e) if e.kind() == cogzilla_tiler::ErrorKind::Cancelled => Err(e),
            Err(e) => {
                if let Some(permit) = permit {
                    let shared = Arc::new(e);
                    permit.fail(shared.clone());
                    Err(TilerError::Shared(shared))
                } else {
                    Err(e)
                }
            }
        }
    }
}

/// Whether a `*url=` query parameter of `key` names any URI in `uris`, or `None` if `key` has no
/// such parameter.
fn tile_key_url_param_matches(key: &str, uris: &[&str]) -> Option<bool> {
    let (_, rest) = key.split_once('?')?;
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
                return Some(true);
            }
            if v.contains('%') || v.contains('+') {
                let decoded = crate::api::parsing::percent_decode(v);
                if uris.iter().any(|u| *u == decoded) {
                    return Some(true);
                }
            }
        }
    }
    saw_url_param.then_some(false)
}

/// Returns `true` if `key`, whose source list is unknown, may derive from any URI in `uris`.
///
/// Single-COG routes (`/cog/...` or `GET:/cog/...`) carry all of their source URIs in `*url=`
/// query parameters (`url=`, `dem_url=`, etc.), so an unrelated `/cog/` entry is guaranteed
/// unaffected and stays cached. Any other route is conservatively evicted so stale tiles are
/// never served.
fn tile_key_affected_by_uris(key: &str, uris: &[&str]) -> bool {
    let path_part = key.split('?').next().unwrap_or(key);
    let is_cog_route = path_part.starts_with("/cog/") || path_part.starts_with("GET:/cog/");
    if !is_cog_route {
        return true;
    }
    tile_key_url_param_matches(key, uris).unwrap_or(true)
}

#[cfg(test)]
mod tests;
