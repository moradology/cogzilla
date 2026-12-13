use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;

use crate::ConditionalBytes;
use crate::backend::{IoError, RangeResponse, RemoteValidator, TileByteReq};
use crate::budget::SingleflightLruCache;
use crate::byte_store::{ByteStore, MaybeSend, check_bytes_capped};

#[derive(Clone)]
enum CachedValue {
    Range {
        resp: RangeResponse,
        /// `true` when populated from a full `RangeResponse` (`get_range` / `get_range_validated` /
        /// `get_suffix`), so `total_size` and validator metadata are exact. `false` when populated
        /// from `get_ranges` / `get_ranges_validated` (which only returns `Bytes` slices).
        from_full_resp: bool,
    },
    Object {
        bytes: Bytes,
        validator: Option<RemoteValidator>,
        /// `true` when populated from `get_object_conditional` (so `validator` reflects the
        /// origin's validator metadata, even when `None`). `false` when populated from
        /// `get_bytes_capped` (which only returns `Bytes` without validator metadata).
        from_conditional: bool,
    },
}

impl CachedValue {
    fn entry_bytes(key: &Arc<str>, entry: &Self) -> u64 {
        let (payload, meta) = match entry {
            Self::Range { resp, .. } => {
                let meta = resp.etag.as_ref().map_or(0, String::len)
                    + resp.last_modified.as_ref().map_or(0, String::len);
                (resp.bytes.len().max(1), meta)
            }
            Self::Object {
                bytes, validator, ..
            } => {
                let meta = validator.as_ref().map_or(0, |v| {
                    v.etag.as_ref().map_or(0, String::len)
                        + v.last_modified.as_ref().map_or(0, String::len)
                });
                (bytes.len().max(1), meta)
            }
        };
        (payload + key.len() + meta) as u64
    }

    fn as_range(&self) -> Option<(&RangeResponse, bool)> {
        match self {
            Self::Range {
                resp,
                from_full_resp,
            } => Some((resp, *from_full_resp)),
            Self::Object { .. } => None,
        }
    }

    fn matches_validator(&self, uri: &str, validator: &RemoteValidator) -> bool {
        let Some((resp, from_full_resp)) = self.as_range() else {
            return false;
        };
        if !validator.is_present() {
            return true;
        }
        if !from_full_resp && resp.etag.is_none() && resp.last_modified.is_none() {
            // An unvalidated `get_ranges` entry carries no origin validator metadata, so it
            // cannot satisfy a pinned validator without revalidating against the inner store.
            return false;
        }
        validator.check_response(uri, resp).is_ok()
    }
}

/// Target-portable in-memory singleflight LRU cache middleware for any [`ByteStore`].
///
/// - Unified byte budget (`max_bytes`) shared across byte-range, suffix, and capped-object reads
///   via a single [`SingleflightLruCache`] so total memory never exceeds `max_bytes`.
/// - Zero-copy [`Bytes`] hits with per-key async singleflight deduplication on `get_range`,
///   `get_range_validated`, `get_suffix`, `get_bytes_capped`, and unconditional
///   `get_object_conditional` (preventing origin stampedes on cold Zarr/STAC metadata reads).
/// - Partial hits in [`ByteStore::get_ranges`] / [`ByteStore::get_ranges_validated`] serve cached
///   ranges immediately and forward only the missing ranges to the inner store (preserving
///   downstream coalescing).
/// - Strictly validator-aware: pinned [`RemoteValidator`] reads never return stale cached entries.
/// - Works identically on native, `wasm32`, and `--no-default-features`.
#[derive(Clone)]
pub struct CachedStore<S> {
    inner: S,
    cache: Arc<SingleflightLruCache<CachedValue>>,
    hits: Arc<AtomicU64>,
    misses: Arc<AtomicU64>,
    store_id: u64,
}

impl<S: std::fmt::Debug> std::fmt::Debug for CachedStore<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CachedStore")
            .field("inner", &self.inner)
            .field("current_bytes", &self.cache.current_bytes())
            .field("max_bytes", &self.cache.max_bytes())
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
            cache: Arc::new(SingleflightLruCache::with_max_entry_bytes(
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

    /// Current cached byte usage across all cached ranges, suffixes, and objects.
    #[inline]
    pub fn current_bytes(&self) -> u64 {
        self.cache.current_bytes()
    }

    /// Configured unified maximum byte budget.
    #[inline]
    pub fn max_bytes(&self) -> u64 {
        self.cache.max_bytes()
    }

    /// Clear all cached ranges, suffixes, and objects.
    pub fn clear(&self) {
        self.cache.clear();
    }

    /// Evict all cached entries associated with `uri`.
    pub fn invalidate_uri(&self, uri: &str) {
        let prefix = format!("{uri}\0");
        self.cache.retain_keys(|k| !k.starts_with(&prefix));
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

#[inline]
fn object_key(uri: &str) -> String {
    format!("{uri}\0o")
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
            if store.cache.max_bytes() == 0 {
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
            let is_fresh = |entry: &CachedValue| -> bool {
                let Some((_, from_full_resp)) = entry.as_range() else {
                    return false;
                };
                if !from_full_resp {
                    return false;
                }
                match val_owned.as_ref() {
                    Some(v) => entry.matches_validator(&uri_owned, v),
                    None => true,
                }
            };

            if let Some(CachedValue::Range { resp, .. }) = store.cache.get(&key).filter(is_fresh) {
                store.hits.fetch_add(1, Ordering::Relaxed);
                return Ok(resp);
            }

            let mut fetched_inner = false;
            let res = store
                .cache
                .get_or_try_refresh(&key, CachedValue::entry_bytes, is_fresh, |_| {
                    fetched_inner = true;
                    let inner = store.inner.clone();
                    let u = uri_owned.clone();
                    let v = val_owned.clone();
                    async move {
                        let resp = match v.as_ref() {
                            Some(val) => {
                                inner
                                    .get_range_validated(&u, offset, len, Some(val))
                                    .await?
                            }
                            None => inner.get_range(&u, offset, len).await?,
                        };
                        Ok::<_, IoError>(Some(CachedValue::Range {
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
            match res {
                Some(CachedValue::Range { resp, .. }) => Ok(resp),
                _ => Err(IoError::Transport(
                    "cached range refresh unexpectedly returned non-range entry".into(),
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
            if store.cache.max_bytes() == 0 {
                store.misses.fetch_add(1, Ordering::Relaxed);
                return store.inner.get_suffix(&uri_owned, suffix_len).await;
            }
            let key = suffix_key(&uri_owned, suffix_len);
            if let Some(CachedValue::Range { resp, .. }) = store.cache.get(&key) {
                store.hits.fetch_add(1, Ordering::Relaxed);
                return Ok(Some(resp));
            }
            let mut fetched_inner = false;
            let res = store
                .cache
                .get_or_try_fetch_opt(&key, CachedValue::entry_bytes, || {
                    fetched_inner = true;
                    let inner = store.inner.clone();
                    let u = uri_owned.clone();
                    async move {
                        let opt = inner.get_suffix(&u, suffix_len).await?;
                        Ok::<_, IoError>(opt.map(|resp| CachedValue::Range {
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
            Ok(match res {
                Some(CachedValue::Range { resp, .. }) => Some(resp),
                _ => None,
            })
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
            if store.cache.max_bytes() == 0 {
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
                if let Some(entry) = store.cache.get(&key) {
                    let valid = match val_owned.as_ref() {
                        Some(v) => entry.matches_validator(&uri_owned, v),
                        None => entry.as_range().is_some(),
                    };
                    if valid && let CachedValue::Range { resp, .. } = entry {
                        results[idx] = resp.bytes;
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
            let epoch = store.cache.clear_epoch();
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
                let key: Arc<str> =
                    Arc::from(range_key(&uri_owned, req.offset, u64::from(req.len)));
                let entry = CachedValue::Range {
                    resp: RangeResponse {
                        bytes: bytes.clone(),
                        etag: val_owned.as_ref().and_then(|v| v.etag.clone()),
                        last_modified: val_owned.as_ref().and_then(|v| v.last_modified.clone()),
                        total_size: None,
                    },
                    from_full_resp: false,
                };
                let weight = CachedValue::entry_bytes(&key, &entry);
                store.cache.put_if_epoch(key, entry, weight, epoch);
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
            if store.cache.max_bytes() == 0 {
                store.misses.fetch_add(1, Ordering::Relaxed);
                return store.inner.get_bytes_capped(&uri_owned, max_bytes).await;
            }
            let key = object_key(&uri_owned);
            if let Some(CachedValue::Object { bytes, .. }) = store.cache.get(&key) {
                store.hits.fetch_add(1, Ordering::Relaxed);
                return check_bytes_capped(bytes, max_bytes);
            }

            let mut fetched_inner = false;
            let res = store
                .cache
                .get_or_try_refresh(
                    &key,
                    CachedValue::entry_bytes,
                    |v| matches!(v, CachedValue::Object { .. }),
                    |_| {
                        fetched_inner = true;
                        let inner = store.inner.clone();
                        let u = uri_owned.clone();
                        async move {
                            let bytes = inner.get_bytes_capped(&u, max_bytes).await?;
                            Ok::<_, IoError>(Some(CachedValue::Object {
                                bytes,
                                validator: None,
                                from_conditional: false,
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
                Some(CachedValue::Object { bytes, .. }) => check_bytes_capped(bytes, max_bytes),
                _ => Err(IoError::Transport(
                    "cached object refresh unexpectedly returned non-object entry".into(),
                )),
            }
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
    ) -> impl Future<Output = Result<ConditionalBytes, IoError>> + MaybeSend {
        let store = self.clone();
        let uri_owned = uri.to_string();
        let val_owned = validator.filter(|v| v.is_present()).cloned();
        async move {
            // Conditional requests with a pinned validator must revalidate with the inner store.
            if let Some(val) = val_owned {
                let epoch = store.cache.clear_epoch();
                let res = store
                    .inner
                    .get_object_conditional(&uri_owned, max_bytes, Some(&val))
                    .await?;
                if let ConditionalBytes::Modified {
                    ref bytes,
                    ref validator,
                } = res
                    && store.cache.max_bytes() > 0
                {
                    let key: Arc<str> = Arc::from(object_key(&uri_owned));
                    let entry = CachedValue::Object {
                        bytes: bytes.clone(),
                        validator: validator.clone(),
                        from_conditional: true,
                    };
                    let weight = CachedValue::entry_bytes(&key, &entry);
                    store.cache.put_if_epoch(key, entry, weight, epoch);
                }
                return Ok(res);
            }

            // Unconditional object reads use singleflight deduplication via the unified cache.
            if store.cache.max_bytes() == 0 {
                store.misses.fetch_add(1, Ordering::Relaxed);
                return store
                    .inner
                    .get_object_conditional(&uri_owned, max_bytes, None)
                    .await;
            }
            let key = object_key(&uri_owned);
            if let Some(CachedValue::Object {
                bytes,
                validator,
                from_conditional: true,
            }) = store.cache.get(&key)
            {
                store.hits.fetch_add(1, Ordering::Relaxed);
                let bytes = check_bytes_capped(bytes, max_bytes)?;
                return Ok(ConditionalBytes::Modified { bytes, validator });
            }

            let mut fetched_inner = false;
            let res = store
                .cache
                .get_or_try_refresh(
                    &key,
                    CachedValue::entry_bytes,
                    |v| {
                        matches!(
                            v,
                            CachedValue::Object {
                                from_conditional: true,
                                ..
                            }
                        )
                    },
                    |_| {
                        fetched_inner = true;
                        let inner = store.inner.clone();
                        let u = uri_owned.clone();
                        async move {
                            match inner.get_object_conditional(&u, max_bytes, None).await? {
                                ConditionalBytes::Modified { bytes, validator } => {
                                    Ok::<_, IoError>(Some(CachedValue::Object {
                                        bytes,
                                        validator,
                                        from_conditional: true,
                                    }))
                                }
                                ConditionalBytes::NotModified => Ok(None),
                            }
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
                Some(CachedValue::Object {
                    bytes, validator, ..
                }) => {
                    let bytes = check_bytes_capped(bytes, max_bytes)?;
                    Ok(ConditionalBytes::Modified { bytes, validator })
                }
                None => Ok(ConditionalBytes::NotModified),
                _ => Err(IoError::Transport(
                    "cached object conditional refresh returned non-object entry".into(),
                )),
            }
        }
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

    fn handles_custom_uri(&self, uri: &str) -> bool {
        self.inner.handles_custom_uri(uri)
    }

    fn store_id(&self) -> u64 {
        self.store_id
    }
}
