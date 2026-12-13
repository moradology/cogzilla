use std::sync::Arc;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(doc)]
use super::ZarrRemoteChunkCache;
use bytes::Bytes;
use cogzilla_io::SingleflightLruCache;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use cogzilla_io::{StripedFlightOwner, StripedFlights, UnprobedFlightClaim};
use cogzilla_zarr::ZarrError;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(crate) type TailFlightOutcome =
    Result<Option<(Bytes, u64, u64, Option<String>)>, Arc<cogzilla_io::IoError>>;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(crate) struct OwnedTailFlight<'a> {
    owner: StripedFlightOwner<'a, TailFlightOutcome>,
    cache: &'a ZarrShardIndexCache,
    generation: u64,
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl OwnedTailFlight<'_> {
    /// Record what this flight publishes as confirmed by data generation `generation`.
    pub(crate) fn confirming(mut self, generation: u64) -> Self {
        self.generation = generation;
        self
    }

    pub(crate) fn is_fresh(&self) -> bool {
        self.cache.inner.clear_epoch() == self.owner.start_epoch()
    }

    pub(crate) fn put_index_if_fresh(
        &self,
        key: Arc<str>,
        bytes: Bytes,
        total_size: u64,
        validator: Option<String>,
    ) {
        // Guard ready-cache publication with `inner`'s `publish_lock.read()` + BOTH active flight
        // identity in the stripe AND generation (matching `clear()`'s `publish_lock.write()` ->
        // stripe lock order), so a detached leader can never overwrite a replacement flight's
        // cached shard index.
        let len = bytes.len() as u64;
        let index = CachedShardIndex {
            bytes,
            total_size,
            validator,
            generation: self.generation,
        };
        self.owner
            .put_if_current(&self.cache.inner, key, index, len);
    }

    pub(crate) fn finish(self, outcome: TailFlightOutcome) {
        self.owner.finish(outcome);
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(crate) enum TailClaim<'a> {
    Owner(OwnedTailFlight<'a>),
    Follower(tokio::sync::watch::Receiver<Option<TailFlightOutcome>>),
}

/// Nonblocking reservation against the process/context-wide speculative suffix byte budget.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(crate) struct SpeculativeCreditGuard<'a> {
    counter: &'a AtomicU64,
    bytes: u64,
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl Drop for SpeculativeCreditGuard<'_> {
    fn drop(&mut self) {
        if self.bytes > 0 {
            self.counter.fetch_sub(self.bytes, Ordering::Relaxed);
        }
    }
}

#[derive(Clone)]
struct CachedShardIndex {
    bytes: Bytes,
    total_size: u64,
    validator: Option<String>,
    /// Data generation that last confirmed the index against the origin.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    generation: u64,
}

impl CachedShardIndex {
    fn new(bytes: Bytes, total_size: u64, validator: Option<String>) -> Self {
        Self {
            bytes,
            total_size,
            validator,
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            generation: 0,
        }
    }
}

/// Dedicated bounded LRU cache for Zarr v3 `sharding_indexed` footer bytes + shard sizes,
/// separated from [`ZarrRemoteChunkCache`] so large inner-chunk reads can never evict tiny
/// shard indexes.
pub struct ZarrShardIndexCache {
    inner: SingleflightLruCache<CachedShardIndex>,
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub(super) tail_flights: StripedFlights<TailFlightOutcome>,
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    speculative_inflight_bytes: AtomicU64,
}

impl std::fmt::Debug for ZarrShardIndexCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZarrShardIndexCache")
            .field("len", &self.inner.len())
            .field("current_bytes", &self.inner.current_bytes())
            .finish_non_exhaustive()
    }
}

impl ZarrShardIndexCache {
    pub fn new(max_bytes: u64) -> Self {
        Self {
            inner: SingleflightLruCache::new(max_bytes),
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            tail_flights: StripedFlights::new(),
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            speculative_inflight_bytes: AtomicU64::new(0),
        }
    }

    /// Effective byte budget of the shard-index cache.
    pub fn max_bytes(&self) -> u64 {
        self.inner.max_bytes()
    }

    /// Canonical singleflight claim per shard URI (independent of speculative probe width), so
    /// concurrent tiles requesting the same cold shard share one suffix GET and its transient
    /// tail buffer before waking.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub(crate) fn claim_tail_flight(&self, canonical_key: &Arc<str>) -> TailClaim<'_> {
        match self
            .tail_flights
            .claim_one_unprobed(canonical_key, || self.inner.clear_epoch())
        {
            UnprobedFlightClaim::Follower(rx) => TailClaim::Follower(rx),
            UnprobedFlightClaim::Owner(owner) => TailClaim::Owner(OwnedTailFlight {
                owner,
                cache: self,
                generation: 0,
            }),
        }
    }

    /// Nonblocking speculative-byte credit reservation (returns `None` when `budget` is full).
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub(crate) fn try_reserve_speculative(
        &self,
        extra_bytes: u64,
        budget: u64,
    ) -> Option<SpeculativeCreditGuard<'_>> {
        if extra_bytes == 0 {
            return Some(SpeculativeCreditGuard {
                counter: &self.speculative_inflight_bytes,
                bytes: 0,
            });
        }
        let mut cur = self.speculative_inflight_bytes.load(Ordering::Relaxed);
        loop {
            let next = cur.checked_add(extra_bytes)?;
            if next > budget {
                return None;
            }
            match self.speculative_inflight_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    return Some(SpeculativeCreditGuard {
                        counter: &self.speculative_inflight_bytes,
                        bytes: extra_bytes,
                    });
                }
                Err(actual) => cur = actual,
            }
        }
    }

    pub fn get(&self, key: &str) -> Option<(Bytes, u64)> {
        self.inner.get(key).map(|i| (i.bytes, i.total_size))
    }

    /// The cached index, whether or not it was confirmed since the last TTL expiry.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub(crate) fn get_with_validator(&self, key: &str) -> Option<(Bytes, u64, Option<String>)> {
        self.get_confirmed(key, 0)
    }

    /// The cached index, if data generation `generation` or a later one confirmed it.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub(crate) fn get_confirmed(
        &self,
        key: &str,
        generation: u64,
    ) -> Option<(Bytes, u64, Option<String>)> {
        self.inner
            .get(key)
            .filter(|i| i.generation >= generation)
            .map(|i| (i.bytes, i.total_size, i.validator))
    }

    pub fn put(&self, key: Arc<str>, bytes: Bytes, total_size: u64) {
        self.put_with_validator(key, bytes, total_size, None);
    }

    pub(crate) fn put_with_validator(
        &self,
        key: Arc<str>,
        bytes: Bytes,
        total_size: u64,
        validator: Option<String>,
    ) {
        let len = bytes.len() as u64;
        self.inner.put(
            key,
            CachedShardIndex::new(bytes, total_size, validator),
            len,
        );
    }

    pub(crate) fn remove_uri(&self, uri: &str) {
        let with_gen = format!("{uri}\0");
        let with_suffix = format!("{uri}#");
        self.inner
            .retain_keys(|k| k != uri && !k.starts_with(&with_gen) && !k.starts_with(&with_suffix));
    }

    pub async fn get_or_fetch<F, Fut>(
        &self,
        key: &str,
        fetch: F,
    ) -> Result<Option<(Vec<u8>, u64)>, ZarrError>
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = Result<Option<(Bytes, u64)>, ZarrError>>,
    {
        self.inner
            .get_or_try_fetch_opt(
                key,
                |_, i| i.bytes.len() as u64,
                || async move {
                    Ok(fetch()
                        .await?
                        .map(|(b, sz)| CachedShardIndex::new(b, sz, None)))
                },
            )
            .await
            .map(|o| o.map(|i| (i.bytes.to_vec(), i.total_size)))
    }

    #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
    pub(crate) async fn get_or_fetch_with_validator<F, Fut>(
        &self,
        key: &str,
        fetch: F,
    ) -> Result<Option<(Vec<u8>, u64, Option<String>)>, ZarrError>
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = Result<Option<(Bytes, u64, Option<String>)>, ZarrError>>,
    {
        self.inner
            .get_or_try_fetch_opt(
                key,
                |_, i| i.bytes.len() as u64,
                || async move {
                    Ok(fetch()
                        .await?
                        .map(|(b, sz, v)| CachedShardIndex::new(b, sz, v)))
                },
            )
            .await
            .map(|o| o.map(|i| (i.bytes.to_vec(), i.total_size, i.validator)))
    }

    pub fn clear(&self) {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        self.inner.clear_with(|| self.tail_flights.clear_all());
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        self.inner.clear();
    }

    /// Resize the shard-index cache budget in place, evicting excess `Ready` entries while
    /// preserving in-flight singleflight locks (or clearing entries and detaching tail flights
    /// when `max_bytes == 0`).
    pub fn set_max_bytes(&self, max_bytes: u64) {
        self.inner.set_max_bytes(max_bytes);
        if max_bytes == 0 {
            self.clear();
        }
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
    pub fn inflight_len(&self) -> usize {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        let striped = self.tail_flights.inflight_len();
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        let striped = 0;
        self.inner.inflight_len() + striped
    }
}
