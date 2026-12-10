use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;

use crate::backend::{IoError, RangeResponse, RemoteValidator, TileByteReq};
use crate::budget::SingleflightLruCache;
use crate::byte_store::{ByteStore, MaybeSend, check_bytes_capped};

#[derive(Clone)]
struct CachedRange {
    resp: RangeResponse,
    /// `true` when populated from a full `RangeResponse` (`get_range` / `get_range_validated` /
    /// `get_suffix`), so `total_size` and validator metadata are exact. `false` when populated
    /// from `get_ranges` / `get_ranges_validated` (which only returns `Bytes` slices).
    from_full_resp: bool,
}

impl CachedRange {
    fn entry_bytes(key: &Arc<str>, entry: &Self) -> u64 {
        let meta = entry.resp.etag.as_ref().map_or(0, String::len)
            + entry.resp.last_modified.as_ref().map_or(0, String::len);
        (entry.resp.bytes.len().max(1) + key.len() + meta) as u64
    }

    fn matches_validator(&self, uri: &str, validator: &RemoteValidator) -> bool {
        if !validator.is_present() {
            return true;
        }
        if !self.from_full_resp && self.resp.etag.is_none() && self.resp.last_modified.is_none() {
            // An unvalidated `get_ranges` entry carries no origin validator metadata, so it
            // cannot satisfy a pinned validator without revalidating against the inner store.
            return false;
        }
        validator.check_response(uri, &self.resp).is_ok()
    }
}

/// Target-portable in-memory singleflight LRU cache middleware for any [`ByteStore`].
///
/// - Zero-copy [`Bytes`] hits backed by [`SingleflightLruCache`] and [`crate::ByteBudget`].
/// - Per-key async singleflight deduplication collapses concurrent misses on the same range into
///   one inner fetch.
/// - Partial hits in [`ByteStore::get_ranges`] / [`ByteStore::get_ranges_validated`] serve cached
///   ranges immediately and forward only the missing ranges to the inner store (preserving
///   downstream coalescing).
/// - Strictly validator-aware: pinned [`RemoteValidator`] reads never return stale cached entries.
/// - Works identically on native, `wasm32`, and `--no-default-features`.
#[derive(Clone)]
pub struct CachedStore<S> {
    inner: S,
    range_cache: Arc<SingleflightLruCache<CachedRange>>,
    object_cache: Arc<SingleflightLruCache<Bytes>>,
    hits: Arc<AtomicU64>,
    misses: Arc<AtomicU64>,
    store_id: u64,
}

impl<S: std::fmt::Debug> std::fmt::Debug for CachedStore<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CachedStore")
            .field("inner", &self.inner)
            .field("range_bytes", &self.range_cache.current_bytes())
            .field("object_bytes", &self.object_cache.current_bytes())
            .field("max_bytes", &self.range_cache.max_bytes())
            .field("hits", &self.hits())
            .field("misses", &self.misses())
            .finish_non_exhaustive()
    }
}

impl<S> CachedStore<S> {
    /// Wrap `inner` with an in-memory singleflight LRU cache bounded by `max_bytes`.
    pub fn new(inner: S, max_bytes: u64) -> Self {
        Self::with_max_entry_bytes(inner, max_bytes, u64::MAX)
    }

    /// Wrap `inner` with explicit `max_bytes` total budget and `max_entry_bytes` per-entry cap.
    pub fn with_max_entry_bytes(inner: S, max_bytes: u64, max_entry_bytes: u64) -> Self {
        Self {
            inner,
            range_cache: Arc::new(SingleflightLruCache::with_max_entry_bytes(
                max_bytes,
                max_entry_bytes,
            )),
            object_cache: Arc::new(SingleflightLruCache::with_max_entry_bytes(
                max_bytes,
                max_entry_bytes,
            )),
            hits: Arc::new(AtomicU64::new(0)),
            misses: Arc::new(AtomicU64::new(0)),
            store_id: super::next_middleware_store_id(),
        }
    }

    /// Total cache hits across range, suffix, and capped-object reads.
    #[inline]
    pub fn hits(&self) -> u64 {
        self.hits.load(Ordering::Relaxed)
    }

    /// Total cache misses across range, suffix, and capped-object reads.
    #[inline]
    pub fn misses(&self) -> u64 {
        self.misses.load(Ordering::Relaxed)
    }

    /// Current cached byte usage across range and object caches.
    #[inline]
    pub fn current_bytes(&self) -> u64 {
        self.range_cache
            .current_bytes()
            .saturating_add(self.object_cache.current_bytes())
    }

    /// Configured per-tier maximum byte budget.
    #[inline]
    pub fn max_bytes(&self) -> u64 {
        self.range_cache.max_bytes()
    }

    /// Clear all cached ranges and objects.
    pub fn clear(&self) {
        self.range_cache.clear();
        self.object_cache.clear();
    }

    /// Evict all cached entries associated with `uri`.
    pub fn invalidate_uri(&self, uri: &str) {
        let prefix = format!("{uri}\0");
        self.range_cache.retain_keys(|k| !k.starts_with(&prefix));
        self.object_cache.remove(uri);
    }

    /// Borrow the wrapped inner store.
    #[inline]
    pub fn inner(&self) -> &S {
        &self.inner
    }

    /// Unwrap and return the inner store.
    #[inline]
    pub fn into_inner(self) -> S {
        self.inner
    }
}

#[inline]
fn range_key(uri: &str, offset: u64, len: u64) -> String {
    format!("{uri}\0r\0{offset}\0{len}")
}

#[inline]
fn suffix_key(uri: &str, suffix_len: u64) -> String {
    format!("{uri}\0s\0{suffix_len}")
}

impl<S: ByteStore> ByteStore for CachedStore<S> {
    fn decode_working_memory(&self) -> Option<&Arc<cogzilla_rt::WorkingMemoryBudget>> {
        self.inner.decode_working_memory()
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
        validator: Option<&RemoteValidator>,
    ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
        let store = self.clone();
        let uri_owned = uri.to_string();
        let val_owned = validator.filter(|v| v.is_present()).cloned();
        async move {
            if store.range_cache.max_bytes() == 0 {
                store.misses.fetch_add(1, Ordering::Relaxed);
                return match val_owned.as_ref() {
                    Some(v) => {
                        store
                            .inner
                            .get_range_validated(&uri_owned, offset, len, Some(v))
                            .await
                    }
                    None => store.inner.get_range(&uri_owned, offset, len).await,
                };
            }

            let key = range_key(&uri_owned, offset, len);
            let is_fresh = |entry: &CachedRange| -> bool {
                if !entry.from_full_resp {
                    return false;
                }
                match val_owned.as_ref() {
                    Some(v) => entry.matches_validator(&uri_owned, v),
                    None => true,
                }
            };

            if let Some(hit) = store.range_cache.get(&key).filter(is_fresh) {
                store.hits.fetch_add(1, Ordering::Relaxed);
                return Ok(hit.resp);
            }

            let mut fetched_inner = false;
            let res = store
                .range_cache
                .get_or_try_refresh(
                    &key,
                    CachedRange::entry_bytes,
                    is_fresh,
                    |_| {
                        fetched_inner = true;
                        let inner = store.inner.clone();
                        let u = uri_owned.clone();
                        let v = val_owned.clone();
                        async move {
                            let resp = match v.as_ref() {
                                Some(val) => {
                                    inner.get_range_validated(&u, offset, len, Some(val)).await?
                                }
                                None => inner.get_range(&u, offset, len).await?,
                            };
                            Ok::<_, IoError>(Some(CachedRange {
                                resp,
                                from_full_resp: true,
                            }))
                        }
                    },
                )
                .await?;

            if fetched_inner {
                store.misses.fetch_add(1, Ordering::Relaxed);
            } else {
                store.hits.fetch_add(1, Ordering::Relaxed);
            }
            match res {
                Some(entry) => Ok(entry.resp),
                None => Err(IoError::Transport(
                    "cached range refresh unexpectedly returned None".into(),
                )),
            }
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
            if store.range_cache.max_bytes() == 0 {
                store.misses.fetch_add(1, Ordering::Relaxed);
                return store.inner.get_suffix(&uri_owned, suffix_len).await;
            }
            let key = suffix_key(&uri_owned, suffix_len);
            if let Some(hit) = store.range_cache.get(&key) {
                store.hits.fetch_add(1, Ordering::Relaxed);
                return Ok(Some(hit.resp));
            }
            let mut fetched_inner = false;
            let res = store
                .range_cache
                .get_or_try_fetch_opt(&key, CachedRange::entry_bytes, || {
                    fetched_inner = true;
                    let inner = store.inner.clone();
                    let u = uri_owned.clone();
                    async move {
                        let opt = inner.get_suffix(&u, suffix_len).await?;
                        Ok::<_, IoError>(opt.map(|resp| CachedRange {
                            resp,
                            from_full_resp: true,
                        }))
                    }
                })
                .await?;
            if fetched_inner {
                store.misses.fetch_add(1, Ordering::Relaxed);
            } else {
                store.hits.fetch_add(1, Ordering::Relaxed);
            }
            Ok(res.map(|entry| entry.resp))
        }
    }

    fn get_size(
        &self,
        uri: &str,
    ) -> impl Future<Output = Result<Option<u64>, IoError>> + MaybeSend {
        self.inner.get_size(uri)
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
        let reqs_owned = reqs.to_vec();
        let val_owned = validator.filter(|v| v.is_present()).cloned();
        async move {
            if reqs_owned.is_empty() {
                return Ok(Vec::new());
            }
            if store.range_cache.max_bytes() == 0 {
                store
                    .misses
                    .fetch_add(reqs_owned.len() as u64, Ordering::Relaxed);
                return match val_owned.as_ref() {
                    Some(v) => {
                        store
                            .inner
                            .get_ranges_validated(&uri_owned, &reqs_owned, max_concurrency, Some(v))
                            .await
                    }
                    None => {
                        store
                            .inner
                            .get_ranges(&uri_owned, &reqs_owned, max_concurrency)
                            .await
                    }
                };
            }

            let mut results = vec![Bytes::new(); reqs_owned.len()];
            let mut missing_slots = Vec::new();
            let mut missing_reqs = Vec::new();
            let mut hit_count = 0u64;

            for (idx, req) in reqs_owned.iter().enumerate() {
                let key = range_key(&uri_owned, req.offset, u64::from(req.len));
                if let Some(entry) = store.range_cache.get(&key) {
                    let valid = match val_owned.as_ref() {
                        Some(v) => entry.matches_validator(&uri_owned, v),
                        None => true,
                    };
                    if valid {
                        results[idx] = entry.resp.bytes;
                        hit_count += 1;
                        continue;
                    }
                }
                missing_slots.push(idx);
                missing_reqs.push(TileByteReq {
                    slot: missing_reqs.len(),
                    offset: req.offset,
                    len: req.len,
                });
            }

            if hit_count > 0 {
                store.hits.fetch_add(hit_count, Ordering::Relaxed);
            }
            if missing_reqs.is_empty() {
                return Ok(results);
            }

            store
                .misses
                .fetch_add(missing_reqs.len() as u64, Ordering::Relaxed);
            let epoch = store.range_cache.clear_epoch();
            let fetched = match val_owned.as_ref() {
                Some(v) => {
                    store
                        .inner
                        .get_ranges_validated(&uri_owned, &missing_reqs, max_concurrency, Some(v))
                        .await?
                }
                None => {
                    store
                        .inner
                        .get_ranges(&uri_owned, &missing_reqs, max_concurrency)
                        .await?
                }
            };

            for ((slot, req), bytes) in missing_slots
                .into_iter()
                .zip(missing_reqs.iter())
                .zip(fetched)
            {
                let key: Arc<str> = Arc::from(range_key(&uri_owned, req.offset, u64::from(req.len)));
                let entry = CachedRange {
                    resp: RangeResponse {
                        bytes: bytes.clone(),
                        etag: val_owned.as_ref().and_then(|v| v.etag.clone()),
                        last_modified: val_owned.as_ref().and_then(|v| v.last_modified.clone()),
                        total_size: None,
                    },
                    from_full_resp: false,
                };
                let weight = CachedRange::entry_bytes(&key, &entry);
                store.range_cache.put_if_epoch(key, entry, weight, epoch);
                results[slot] = bytes;
            }
            Ok(results)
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
            if store.object_cache.max_bytes() == 0 {
                store.misses.fetch_add(1, Ordering::Relaxed);
                return store.inner.get_bytes_capped(&uri_owned, max_bytes).await;
            }
            if let Some(hit) = store.object_cache.get(&uri_owned) {
                store.hits.fetch_add(1, Ordering::Relaxed);
                return check_bytes_capped(hit, max_bytes);
            }
            store.misses.fetch_add(1, Ordering::Relaxed);
            let epoch = store.object_cache.clear_epoch();
            let data = store.inner.get_bytes_capped(&uri_owned, max_bytes).await?;
            let key: Arc<str> = Arc::from(uri_owned.as_str());
            let weight = (data.len().max(1) + key.len()) as u64;
            store.object_cache.put_if_epoch(key, data.clone(), weight, epoch);
            Ok(data)
        }
    }

    fn list_prefix(
        &self,
        uri_prefix: &str,
        max_keys: usize,
    ) -> impl Future<Output = Result<Vec<String>, IoError>> + MaybeSend {
        self.inner.list_prefix(uri_prefix, max_keys)
    }

    fn head_validator(&self, uri: &str) -> impl Future<Output = Option<String>> + MaybeSend {
        self.inner.head_validator(uri)
    }

    fn get_object_conditional(
        &self,
        uri: &str,
        max_bytes: usize,
        validator: Option<&RemoteValidator>,
    ) -> impl Future<Output = Result<crate::ConditionalBytes, IoError>> + MaybeSend {
        self.inner
            .get_object_conditional(uri, max_bytes, validator)
    }

    fn is_unchanged(
        &self,
        uri: &str,
        validator: &RemoteValidator,
    ) -> impl Future<Output = bool> + MaybeSend {
        self.inner.is_unchanged(uri, validator)
    }

    fn remote_cache_ttl(&self) -> std::time::Duration {
        self.inner.remote_cache_ttl()
    }

    fn max_open_uris(&self) -> usize {
        self.inner.max_open_uris()
    }

    fn is_local_fs(&self) -> bool {
        self.inner.is_local_fs()
    }

    fn store_id(&self) -> u64 {
        self.store_id
    }
}
