use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::{ConditionalBytes, RemoteValidator, SingleflightLruCache};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use cogzilla_io::{FlightClaim, StripedFlightOwner, StripedFlights};
use cogzilla_zarr::ZarrError;

use super::MAX_ZARR_SIZE_CACHE_ENTRIES;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(crate) type RangeFlightOutcome = Result<Option<Bytes>, Arc<cogzilla_io::IoError>>;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(crate) struct OwnedRangeFlight<'a> {
    owner: StripedFlightOwner<'a, RangeFlightOutcome>,
    cache: &'a ZarrRemoteChunkCache,
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl OwnedRangeFlight<'_> {
    pub(crate) fn finish_ok(self, compact: Bytes) {
        // Guard ready-cache publication with `inner`'s `publish_lock.read()` + BOTH generation
        // AND active flight identity in the stripe (matching `clear()`'s `publish_lock.write()` ->
        // stripe lock order), so a leader detached by a concurrent `clear()` sweep can never
        // overwrite a replacement flight's cached value (#1703, #1842).
        let len = compact.len() as u64;
        self.owner.put_if_current(
            &self.cache.inner,
            Arc::clone(self.owner.key()),
            compact.clone().into(),
            len,
        );
        self.owner.finish(Ok(Some(compact)));
    }

    pub(crate) fn finish_missing(self) {
        self.owner.finish(Ok(None));
    }

    pub(crate) fn finish_err(self, err: Arc<cogzilla_io::IoError>) {
        self.owner.finish(Err(err));
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(crate) enum RangeClaim<'a> {
    Hit(Bytes),
    Owner(OwnedRangeFlight<'a>),
    Follower(tokio::sync::watch::Receiver<Option<RangeFlightOutcome>>),
}

/// Bytes cached from a remote store, with what it takes to keep using them after the TTL.
#[derive(Clone)]
pub(super) struct CachedChunk {
    bytes: Bytes,
    /// Origin metadata. Only strong ETags can revalidate cached bytes.
    validator: Option<RemoteValidator>,
    /// Data generation that last confirmed the bytes against the origin.
    generation: u64,
}

impl From<Bytes> for CachedChunk {
    fn from(bytes: Bytes) -> Self {
        Self {
            bytes,
            validator: None,
            generation: 0,
        }
    }
}

/// Bounded LRU remote Zarr chunk & shard-range cache backed by [`SingleflightLruCache`] with
/// per-key singleflight deduplication, per-object striped batch singleflight (`claim_many`),
/// and a bounded LRU `size_cache` (up to 8,192 entries).
pub struct ZarrRemoteChunkCache {
    pub(super) inner: SingleflightLruCache<CachedChunk>,
    pub(super) size_cache: SingleflightLruCache<Option<u64>>,
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    range_flights: StripedFlights<RangeFlightOutcome>,
}

impl std::fmt::Debug for ZarrRemoteChunkCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZarrRemoteChunkCache")
            .field("len", &self.inner.len())
            .field("current_bytes", &self.inner.current_bytes())
            .field("size_cache_len", &self.size_cache.len())
            .finish_non_exhaustive()
    }
}

impl ZarrRemoteChunkCache {
    /// Effective byte budget of the raw compressed-chunk cache.
    pub fn max_bytes(&self) -> u64 {
        self.inner.max_bytes()
    }

    pub fn new(max_bytes: u64) -> Self {
        Self::with_size_cache_capacity(max_bytes, MAX_ZARR_SIZE_CACHE_ENTRIES as u64)
    }

    pub(crate) fn with_size_cache_capacity(max_bytes: u64, max_size_entries: u64) -> Self {
        Self {
            inner: SingleflightLruCache::with_max_entry_bytes(max_bytes, 16 * 1024 * 1024),
            size_cache: SingleflightLruCache::new(max_size_entries.max(1)),
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            range_flights: StripedFlights::new(),
        }
    }

    /// Atomically classify a batch of byte-range cache keys belonging to `uri` as cache hits,
    /// followers of an in-flight batch, or newly owned misses under a single short per-object
    /// striped lock. This preserves batch coalescing across concurrent overlapping viewports
    /// without fragmenting identical multi-range misses across leaders.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub(crate) fn claim_many(&self, uri: &str, keys: &[Arc<str>]) -> Vec<RangeClaim<'_>> {
        self.range_flights.claim_many(
            uri,
            keys,
            || self.inner.clear_epoch(),
            |k| self.get(k),
            |claim| match claim {
                FlightClaim::Hit(hit) => RangeClaim::Hit(hit),
                FlightClaim::Follower(rx) => RangeClaim::Follower(rx),
                FlightClaim::Owner(owner) => {
                    RangeClaim::Owner(OwnedRangeFlight { owner, cache: self })
                }
            },
        )
    }

    pub fn get(&self, uri: &str) -> Option<Bytes> {
        self.inner.get(uri).map(|c| c.bytes)
    }

    pub async fn get_or_fetch<F, Fut>(
        &self,
        key: &str,
        fetch: F,
    ) -> Result<Option<Vec<u8>>, ZarrError>
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = Result<Option<Bytes>, ZarrError>>,
    {
        self.inner
            .get_or_try_fetch_opt(
                key,
                |_, c| c.bytes.len() as u64,
                || async move { Ok(fetch().await?.map(CachedChunk::from)) },
            )
            .await
            .map(|o| o.map(|c| c.bytes.to_vec()))
    }

    /// Like [`Self::get_or_fetch`], for an object that may be overwritten in place. Bytes last
    /// confirmed before `generation` are only used again if `read`, given their `ETag`, reports
    /// [`ConditionalBytes::NotModified`].
    pub(crate) async fn get_or_revalidate<F, Fut>(
        &self,
        key: &str,
        generation: u64,
        read: F,
    ) -> Result<Option<(Vec<u8>, Option<RemoteValidator>)>, ZarrError>
    where
        F: FnOnce(Option<RemoteValidator>) -> Fut,
        Fut: std::future::Future<Output = Result<Option<ConditionalBytes>, ZarrError>>,
    {
        let refresh = |stale: Option<CachedChunk>| async move {
            let known = stale
                .as_ref()
                .and_then(|c| c.validator.clone())
                .filter(|v| v.strong_etag().is_some());
            match (read(known).await?, stale) {
                (None, _) => Ok(None),
                (Some(ConditionalBytes::Modified { bytes, validator }), _) => {
                    Ok(Some(CachedChunk {
                        bytes,
                        validator,
                        generation,
                    }))
                }
                (Some(ConditionalBytes::NotModified), Some(c)) => {
                    Ok(Some(CachedChunk { generation, ..c }))
                }
                (Some(ConditionalBytes::NotModified), None) => Err(ZarrError::UpstreamError {
                    key: cogzilla_io::redact_http_url(key),
                    detail: "304 Not Modified for an unconditional read".into(),
                }),
            }
        };
        self.inner
            .get_or_try_refresh(
                key,
                |_, c| c.bytes.len() as u64,
                |c| c.generation >= generation,
                refresh,
            )
            .await
            .map(|o| o.map(|c| (c.bytes.to_vec(), c.validator)))
    }

    pub async fn get_or_fetch_size<F, Fut>(
        &self,
        uri: &str,
        fetch: F,
    ) -> Result<Option<u64>, ZarrError>
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = Result<Option<u64>, ZarrError>>,
    {
        self.size_cache.get_or_try_fetch(uri, |_, _| 1, fetch).await
    }

    pub fn record_size(&self, uri: &str, sz: Option<u64>) {
        self.size_cache.put(Arc::from(uri), sz, 1);
    }

    pub(crate) fn record_size_if_epoch(&self, uri: &str, sz: Option<u64>, expected_epoch: u64) {
        self.size_cache
            .put_if_epoch(Arc::from(uri), sz, 1, expected_epoch);
    }

    pub fn clear_epoch(&self) -> u64 {
        self.inner.clear_epoch()
    }

    pub fn size_clear_epoch(&self) -> u64 {
        self.size_cache.clear_epoch()
    }

    pub fn put_if_epoch(&self, uri: Arc<str>, bytes: Bytes, expected_epoch: u64) {
        let len = bytes.len() as u64;
        self.inner
            .put_if_epoch(uri, bytes.into(), len, expected_epoch);
    }

    pub fn cached_size(&self, uri: &str) -> Option<u64> {
        self.size_cache.get(uri).flatten()
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub(crate) fn remove(&self, key: &str) {
        self.inner.remove(key);
    }

    pub(crate) fn remove_size(&self, uri: &str) {
        self.size_cache.remove(uri);
    }

    pub fn put(&self, uri: Arc<str>, bytes: Bytes) {
        let len = bytes.len() as u64;
        self.inner.put(uri, bytes.into(), len);
    }

    pub fn clear(&self) {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        self.inner.clear_with(|| self.range_flights.clear_all());
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        self.inner.clear();
        self.size_cache.clear();
    }

    pub fn current_bytes(&self) -> u64 {
        self.inner.current_bytes()
    }

    /// Resize the raw-chunk cache budget in place (`0` disables retention).
    pub fn set_max_bytes(&self, max_bytes: u64) {
        self.inner.set_max_bytes(max_bytes);
    }
    pub fn len(&self) -> usize {
        self.inner.len()
    }
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }
    pub fn inflight_len(&self) -> usize {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        let striped = self.range_flights.inflight_len();
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        let striped = 0;
        self.inner.inflight_len() + self.size_cache.inflight_len() + striped
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
struct OwnedDecodedFlight<'a> {
    owner: StripedFlightOwner<'a, cogzilla_zarr::DecodedFlightResult>,
    cache: &'a ZarrDecodedChunkCache,
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl cogzilla_zarr::DecodedChunkFlightLeader for OwnedDecodedFlight<'_> {
    fn finish(self: Box<Self>, result: cogzilla_zarr::DecodedFlightResult) {
        if let cogzilla_zarr::DecodedFlightResult::Ready(ref entry) = result {
            self.owner.put_if_current(
                &self.cache.inner,
                Arc::clone(self.owner.key()),
                Arc::clone(entry),
                entry.byte_len(),
            );
        }
        self.owner.finish(result);
    }
}

/// Dedicated bounded LRU cache for already-decoded native-endian N-D Zarr chunks (2D/3D/4D/5D/N-D,
/// both sharded inner chunks and unsharded chunks) with cross-tile striped batch singleflight.
/// Prevents repeated fetches and gzip/zstd/blosc decompression when distinct `?sel=` slices or
/// overlapping tiles read from the same N-D chunk.
pub struct ZarrDecodedChunkCache {
    inner: SingleflightLruCache<Arc<cogzilla_zarr::ValidatedChunkEntry>>,
    /// Last observed start-index revisions, counted by shard independently of raw bytes.
    pub(in crate::zarr) prefix_validators: SingleflightLruCache<Bytes>,
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    decoded_flights: StripedFlights<cogzilla_zarr::DecodedFlightResult>,
}

impl std::fmt::Debug for ZarrDecodedChunkCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZarrDecodedChunkCache")
            .field("len", &self.inner.len())
            .field("current_bytes", &self.inner.current_bytes())
            .finish_non_exhaustive()
    }
}

impl ZarrDecodedChunkCache {
    pub fn new(max_bytes: u64) -> Self {
        Self {
            inner: SingleflightLruCache::with_max_entry_bytes(max_bytes, 16 * 1024 * 1024),
            prefix_validators: SingleflightLruCache::new(MAX_ZARR_SIZE_CACHE_ENTRIES as u64),
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            decoded_flights: StripedFlights::new(),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.inner.max_bytes() > 0
    }

    /// Effective byte budget of the decoded-chunk cache.
    pub fn max_bytes(&self) -> u64 {
        self.inner.max_bytes()
    }

    /// Resize the decoded-chunk cache budget in place, evicting excess `Ready` entries while
    /// preserving in-flight singleflight locks (detaching flights when disabled with `0`).
    pub fn set_max_bytes(&self, max_bytes: u64) {
        self.inner.set_max_bytes(max_bytes);
        if max_bytes == 0 {
            self.clear();
        }
    }

    pub fn get(&self, key: &str) -> Option<Arc<cogzilla_zarr::ValidatedChunkEntry>> {
        self.inner.get(key)
    }

    pub fn put(&self, key: Arc<str>, entry: Arc<cogzilla_zarr::ValidatedChunkEntry>) {
        let len = entry.byte_len();
        self.inner.put(key, entry, len);
    }

    pub fn clear_epoch(&self) -> u64 {
        self.inner.clear_epoch()
    }

    pub fn put_if_epoch(
        &self,
        key: Arc<str>,
        entry: Arc<cogzilla_zarr::ValidatedChunkEntry>,
        expected_epoch: u64,
    ) {
        let len = entry.byte_len();
        self.inner.put_if_epoch(key, entry, len, expected_epoch);
    }

    /// Atomically classify a batch of decoded-chunk cache keys for `group` as cache hits,
    /// followers of an in-flight fetch+decode, or newly owned misses.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub(crate) fn claim_many<'a>(
        &'a self,
        group: &str,
        keys: &[Arc<str>],
        expected_epoch: u64,
    ) -> Option<Vec<cogzilla_zarr::DecodedChunkClaim<'a>>> {
        if !self.is_enabled() || self.inner.clear_epoch() != expected_epoch {
            return None;
        }
        let mut stale = false;
        let claims = self.decoded_flights.claim_many(
            group,
            keys,
            || {
                let cur = self.inner.clear_epoch();
                if cur != expected_epoch {
                    stale = true;
                }
                cur
            },
            |k| self.get(k),
            |claim| match claim {
                FlightClaim::Hit(entry) => cogzilla_zarr::DecodedChunkClaim::Hit(entry),
                FlightClaim::Owner(owner) => {
                    cogzilla_zarr::DecodedChunkClaim::Owner(Box::new(OwnedDecodedFlight {
                        owner,
                        cache: self,
                    }))
                }
                FlightClaim::Follower(mut rx) => {
                    cogzilla_zarr::DecodedChunkClaim::Follower(Box::pin(async move {
                        loop {
                            if let Some(res) = rx.borrow().clone() {
                                return Some(res);
                            }
                            if rx.changed().await.is_err() {
                                return rx.borrow().clone();
                            }
                        }
                    }))
                }
            },
        );
        if stale {
            drop(claims);
            return None;
        }
        Some(claims)
    }

    pub fn clear(&self) {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        self.inner.clear_with(|| self.decoded_flights.clear_all());
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        self.inner.clear();
        self.prefix_validators.clear();
    }

    pub fn current_bytes(&self) -> u64 {
        self.inner.current_bytes()
    }

    pub fn len(&self) -> usize {
        self.inner.len()
    }

    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }
}
