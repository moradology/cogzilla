use std::future::Future;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use bytes::Bytes;

use crate::ConditionalBytes;
use crate::backend::{IoError, RangeResponse, RemoteValidator, TileByteReq};
use crate::budget::{SingleflightLruCache, SourceEpochGate, SourceFetchHandle};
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
    /// Serializes publication with URI invalidation and orders overlapping object reads.
    generations: Arc<Mutex<SourceEpochGate<Arc<str>>>>,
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
            generations: Arc::new(Mutex::new(SourceEpochGate::new())),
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
        let mut generations = self
            .generations
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        generations.clear();
        self.cache.clear();
    }

    /// Evict cached entries and retire outstanding reads associated with `uri`.
    pub fn invalidate_uri(&self, uri: &str) {
        let prefix = format!("{uri}\0");
        let mut generations = self
            .generations
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        generations.invalidate(&Arc::from(uri));
        self.cache.detach_flights(&prefix);
        self.cache.retain_keys(|k| !k.starts_with(&prefix));
    }

    fn begin_read(&self, uri: &str) -> SourceFetchHandle<Arc<str>> {
        self.generations
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .begin_fetch(Arc::from(uri))
    }

    fn publish(&self, read: &SourceFetchHandle<Arc<str>>, key: Arc<str>, entry: CachedValue) {
        let weight = CachedValue::entry_bytes(&key, &entry);
        let generations = self
            .generations
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        // Ranges and suffixes have independent keys. Only whole-object writes compete
        // for the same slot, even when the two reads used different APIs.
        if matches!(entry, CachedValue::Object { .. }) {
            if !generations.is_latest_or_equal(read) {
                return;
            }
            generations.record_publish(read);
        } else if !generations.is_valid(read) {
            return;
        }
        self.cache.put(key, entry, weight);
    }

    async fn read_cached<Fut>(
        &self,
        uri: &str,
        key: String,
        is_fresh: impl Fn(&CachedValue) -> bool,
        fetch: impl FnOnce() -> Fut,
    ) -> Result<Option<CachedValue>, IoError>
    where
        Fut: Future<Output = Result<Option<CachedValue>, IoError>>,
    {
        if let Some(hit) = self.cache.get(&key).filter(&is_fresh) {
            self.hits.fetch_add(1, Ordering::Relaxed);
            return Ok(Some(hit));
        }
        let read = self.begin_read(uri);
        let key: Arc<str> = Arc::from(key);
        let _flight = self.cache.lock_flight(&key).await;
        if let Some(hit) = self.cache.get(&key).filter(is_fresh) {
            self.hits.fetch_add(1, Ordering::Relaxed);
            return Ok(Some(hit));
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        let result = fetch().await?;
        if let Some(entry) = &result {
            self.publish(&read, key, entry.clone());
        }
        Ok(result)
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

/// Strong validator shared by every cached range in `hits`, or `None` when any range lacks
/// validator metadata or the ranges disagree (revision consistency cannot be established).
fn consistent_validator(hits: &[(Option<String>, Option<String>)]) -> Option<RemoteValidator> {
    let (first, rest) = hits.split_first()?;
    if rest.iter().any(|h| h != first) {
        return None;
    }
    let v = RemoteValidator {
        etag: first.0.clone(),
        last_modified: first.1.clone(),
    };
    v.strong_etag().is_some().then_some(v)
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

            let res = store
                .read_cached(&uri_owned, key, is_fresh, || async {
                    let resp = match val_owned.as_ref() {
                        Some(val) => {
                            store
                                .inner
                                .get_range_validated(&uri_owned, offset, len, Some(val))
                                .await?
                        }
                        None => store.inner.get_range(&uri_owned, offset, len).await?,
                    };
                    Ok(Some(CachedValue::Range {
                        resp,
                        from_full_resp: true,
                    }))
                })
                .await?;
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
            let res = store
                .read_cached(
                    &uri_owned,
                    key,
                    |_| true,
                    || async {
                        let opt = store.inner.get_suffix(&uri_owned, suffix_len).await?;
                        Ok(opt.map(|resp| CachedValue::Range {
                            resp,
                            from_full_resp: true,
                        }))
                    },
                )
                .await?;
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

            let read = store.begin_read(&uri_owned);
            let mut results = vec![Bytes::new(); reqs_owned.len()];
            let mut missing_slots = Vec::new();
            let mut missing_reqs = Vec::new();
            let mut hit_count = 0u64;
            // Validators carried by the cached ranges served in this batch.
            let mut hit_validators: Vec<(Option<String>, Option<String>)> = Vec::new();

            for (idx, req) in reqs_owned.iter().enumerate() {
                let key = range_key(&uri_owned, req.offset, u64::from(req.len));
                if let Some(entry) = store.cache.get(&key) {
                    let valid = match val_owned.as_ref() {
                        Some(v) => entry.matches_validator(&uri_owned, v),
                        None => entry.as_range().is_some(),
                    };
                    if valid && let CachedValue::Range { resp, .. } = entry {
                        hit_validators.push((resp.etag.clone(), resp.last_modified.clone()));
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

            // Check all hits before returning or combining them with pinned misses.
            let mut pin = val_owned.clone();
            if hit_count > 0 && pin.is_none() {
                pin = consistent_validator(&hit_validators);
            }
            if hit_count > 0
                && pin
                    .as_ref()
                    .and_then(RemoteValidator::strong_etag)
                    .is_none()
            {
                missing_slots = (0..reqs_owned.len()).collect();
                missing_reqs = reqs_owned
                    .iter()
                    .enumerate()
                    .map(|(i, r)| TileByteReq {
                        slot: i,
                        offset: r.offset,
                        len: r.len,
                    })
                    .collect();
                hit_count = 0;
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
            let fetched = match pin.as_ref() {
                Some(v) => {
                    match store
                        .inner
                        .get_ranges_validated(&uri_owned, &missing_reqs, max_concurrency, Some(v))
                        .await
                    {
                        Ok(f) => f,
                        Err(e)
                            if val_owned.is_none()
                                && matches!(e.root(), IoError::SourceChanged { .. }) =>
                        {
                            // The object was replaced since the hits were cached: the hits are
                            // stale, so refetch the complete batch from the current revision.
                            pin = None;
                            missing_slots = (0..reqs_owned.len()).collect();
                            missing_reqs = reqs_owned
                                .iter()
                                .enumerate()
                                .map(|(i, r)| TileByteReq {
                                    slot: i,
                                    offset: r.offset,
                                    len: r.len,
                                })
                                .collect();
                            store
                                .misses
                                .fetch_add(missing_reqs.len() as u64, Ordering::Relaxed);
                            store
                                .inner
                                .get_ranges(&uri_owned, &missing_reqs, max_concurrency)
                                .await?
                        }
                        Err(e) => return Err(e),
                    }
                }
                None => {
                    store
                        .inner
                        .get_ranges(&uri_owned, &missing_reqs, max_concurrency)
                        .await?
                }
            };
            let val_owned = pin;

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
                store.publish(&read, key, entry);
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
            let res = store
                .read_cached(
                    &uri_owned,
                    key,
                    |_| true,
                    || async {
                        let bytes = store.inner.get_bytes_capped(&uri_owned, max_bytes).await?;
                        Ok(Some(CachedValue::Object {
                            bytes,
                            validator: None,
                            from_conditional: false,
                        }))
                    },
                )
                .await?;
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

    fn head_validator_probe(
        &self,
        uri: &str,
    ) -> impl Future<Output = Result<crate::HeadProbe, IoError>> + MaybeSend {
        self.inner.head_validator_probe(uri)
    }

    fn provider_mount_id(&self, uri: &str) -> Option<u64> {
        self.inner.provider_mount_id(uri)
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
                let read = store.begin_read(&uri_owned);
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
                    store.publish(&read, key, entry);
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
            let res = store
                .read_cached(
                    &uri_owned,
                    key,
                    |v| {
                        matches!(
                            v,
                            CachedValue::Object {
                                from_conditional: true,
                                ..
                            }
                        )
                    },
                    || async {
                        match store
                            .inner
                            .get_object_conditional(&uri_owned, max_bytes, None)
                            .await?
                        {
                            ConditionalBytes::Modified { bytes, validator } => {
                                Ok(Some(CachedValue::Object {
                                    bytes,
                                    validator,
                                    from_conditional: true,
                                }))
                            }
                            ConditionalBytes::NotModified => Ok(None),
                        }
                    },
                )
                .await?;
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

#[cfg(all(test, feature = "native-io", not(target_arch = "wasm32")))]
mod tests {
    use std::collections::HashMap;
    use std::sync::atomic::AtomicUsize;

    use futures_util::FutureExt;
    use tokio::sync::Notify;

    use super::*;
    use crate::ByteStore;

    const URI: &str = "mem://cache-consistency/obj";

    /// Minimal origin: a single object whose revision (`etag` + fill byte) can be swapped, and
    /// whose object reads can be held open to force completion reordering.
    #[derive(Clone)]
    struct RevStore {
        rev: Arc<Mutex<(String, u8)>>,
        started: Arc<AtomicUsize>,
        gates: Arc<Mutex<HashMap<String, Arc<Notify>>>>,
    }

    impl RevStore {
        fn new(etag: &str, fill: u8) -> Self {
            Self {
                rev: Arc::new(Mutex::new((etag.into(), fill))),
                started: Arc::new(AtomicUsize::new(0)),
                gates: Arc::new(Mutex::new(HashMap::new())),
            }
        }

        fn set_rev(&self, etag: &str, fill: u8) {
            *self.rev.lock().unwrap() = (etag.into(), fill);
        }
    }

    impl ByteStore for RevStore {
        fn get_range(
            &self,
            _uri: &str,
            _offset: u64,
            len: u64,
        ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
            let (etag, fill) = self.rev.lock().unwrap().clone();
            let pending = self.gates.lock().unwrap().get(&etag).cloned();
            async move {
                if let Some(gate) = pending {
                    gate.notified().await;
                }
                Ok(RangeResponse {
                    bytes: Bytes::from(vec![fill; len as usize]),
                    etag: Some(etag),
                    last_modified: None,
                    total_size: Some(1024),
                })
            }
        }

        async fn get_suffix(
            &self,
            _uri: &str,
            _suffix_len: u64,
        ) -> Result<Option<RangeResponse>, IoError> {
            Ok(None)
        }

        async fn get_size(&self, _uri: &str) -> Result<Option<u64>, IoError> {
            Ok(Some(1024))
        }

        async fn get_bytes_capped(&self, _uri: &str, _max_bytes: usize) -> Result<Bytes, IoError> {
            let (rev, _) = self.rev.lock().unwrap().clone();
            gate(self, &rev).notified().await;
            Ok(Bytes::from(rev))
        }

        fn get_object_conditional(
            &self,
            _uri: &str,
            _max_bytes: usize,
            validator: Option<&RemoteValidator>,
        ) -> impl Future<Output = Result<ConditionalBytes, IoError>> + MaybeSend {
            let pinned = validator
                .and_then(|v| v.etag.clone())
                .unwrap_or_else(|| self.rev.lock().unwrap().0.clone());
            let gates = self.gates.clone();
            let started = self.started.clone();
            async move {
                let gate = gates
                    .lock()
                    .unwrap()
                    .entry(pinned.clone())
                    .or_insert_with(|| Arc::new(Notify::new()))
                    .clone();
                started.fetch_add(1, Ordering::SeqCst);
                gate.notified().await;
                // The pinned etag names the revision this read observes.
                Ok(ConditionalBytes::Modified {
                    bytes: Bytes::from(pinned.clone().into_bytes()),
                    validator: Some(RemoteValidator {
                        etag: Some(pinned),
                        last_modified: None,
                    }),
                })
            }
        }
    }

    async fn wait_started(store: &RevStore, n: usize) {
        while store.started.load(Ordering::SeqCst) < n {
            tokio::task::yield_now().await;
        }
    }

    fn gate(store: &RevStore, name: &str) -> Arc<Notify> {
        store
            .gates
            .lock()
            .unwrap()
            .entry(name.into())
            .or_insert_with(|| Arc::new(Notify::new()))
            .clone()
    }

    fn pin(etag: &str) -> RemoteValidator {
        RemoteValidator {
            etag: Some(etag.into()),
            last_modified: None,
        }
    }

    #[tokio::test]
    async fn older_unconditional_reads_cannot_overwrite_conditional_refresh() {
        for capped in [true, false] {
            let origin = RevStore::new("A", 0);
            let store = CachedStore::new(origin.clone(), 1 << 20);
            let old = async {
                if capped {
                    store.get_bytes_capped(URI, 64).await.unwrap();
                } else {
                    store.get_object_conditional(URI, 64, None).await.unwrap();
                }
            };
            tokio::pin!(old);
            assert!(old.as_mut().now_or_never().is_none());
            gate(&origin, "B").notify_one();
            store
                .get_object_conditional(URI, 64, Some(&pin("B")))
                .await
                .unwrap();
            gate(&origin, "A").notify_one();
            old.await;
            assert_eq!(
                store.get_bytes_capped(URI, 64).await.unwrap().as_ref(),
                b"B"
            );
        }
    }

    #[tokio::test]
    async fn invalidate_detaches_flight_and_rejects_old_publication() {
        let origin = RevStore::new("A", 0);
        let store = CachedStore::new(origin.clone(), 1 << 20);
        let old = store.get_bytes_capped(URI, 64);
        tokio::pin!(old);
        assert!(old.as_mut().now_or_never().is_none());
        store.invalidate_uri(URI);
        origin.set_rev("B", 0);
        gate(&origin, "B").notify_one();
        let fresh = store
            .get_bytes_capped(URI, 64)
            .now_or_never()
            .expect("new read queued behind invalidated flight")
            .unwrap();
        assert_eq!(fresh.as_ref(), b"B");
        gate(&origin, "A").notify_one();
        assert_eq!(old.await.unwrap().as_ref(), b"A");
        assert_eq!(
            store.get_bytes_capped(URI, 64).await.unwrap().as_ref(),
            b"B"
        );
    }

    #[tokio::test]
    async fn invalidation_rejects_pending_range_and_batch_writes_only_for_that_uri() {
        let origin = RevStore::new("A", b'A');
        let store = CachedStore::new(origin.clone(), 1 << 20);
        let pending = gate(&origin, "A");
        let reqs = [TileByteReq {
            slot: 0,
            offset: 8,
            len: 4,
        }];
        let range = store.get_range(URI, 0, 4);
        let batch = store.get_ranges(URI, &reqs, 1);
        let other = store.get_range("other", 0, 4);
        tokio::pin!(range, batch, other);
        assert!(range.as_mut().now_or_never().is_none());
        assert!(batch.as_mut().now_or_never().is_none());
        assert!(other.as_mut().now_or_never().is_none());
        store.invalidate_uri(URI);
        pending.notify_waiters();
        range.await.unwrap();
        batch.await.unwrap();
        other.await.unwrap();
        assert!(store.cache.get(&range_key(URI, 0, 4)).is_none());
        assert!(store.cache.get(&range_key(URI, 8, 4)).is_none());
        assert!(store.cache.get(&range_key("other", 0, 4)).is_some());
    }

    #[tokio::test]
    async fn all_hits_must_share_a_revision() {
        let origin = RevStore::new("\"A\"", b'A');
        let store = CachedStore::new(origin.clone(), 1 << 20);
        assert_eq!(
            store.get_range(URI, 0, 4).await.unwrap().bytes.as_ref(),
            b"AAAA"
        );
        origin.set_rev("\"B\"", b'B');
        assert_eq!(
            store.get_range(URI, 8, 4).await.unwrap().bytes.as_ref(),
            b"BBBB"
        );
        let reqs = [
            TileByteReq {
                slot: 0,
                offset: 0,
                len: 4,
            },
            TileByteReq {
                slot: 1,
                offset: 8,
                len: 4,
            },
        ];
        let batch = store.get_ranges(URI, &reqs, 4).await.unwrap();
        assert_eq!(batch, vec![Bytes::from_static(b"BBBB"); 2]);
        // Both entries now lack validators, so another all-hit batch must refetch.
        origin.set_rev("\"C\"", b'C');
        let batch = store.get_ranges(URI, &reqs, 4).await.unwrap();
        assert_eq!(batch, vec![Bytes::from_static(b"CCCC"); 2]);
    }

    #[tokio::test]
    async fn older_conditional_refresh_cannot_overwrite_newer_publication() {
        let origin = RevStore::new("unused", 0);
        let store = CachedStore::new(origin.clone(), 1 << 20);

        let (s1, s2) = (store.clone(), store.clone());
        let b =
            tokio::spawn(async move { s1.get_object_conditional(URI, 64, Some(&pin("B"))).await });
        wait_started(&origin, 1).await;
        let c =
            tokio::spawn(async move { s2.get_object_conditional(URI, 64, Some(&pin("C"))).await });
        wait_started(&origin, 2).await;

        // Newer read (C) publishes first; older read (B) completes last.
        gate(&origin, "C").notify_one();
        c.await.unwrap().unwrap();
        gate(&origin, "B").notify_one();
        b.await.unwrap().unwrap();

        match store.cache.get(&object_key(URI)) {
            Some(CachedValue::Object {
                bytes, validator, ..
            }) => {
                assert_eq!(bytes.as_ref(), b"C", "stale B must not overwrite C");
                assert_eq!(validator.and_then(|v| v.etag).as_deref(), Some("C"));
            }
            _ => panic!("expected cached object"),
        }
    }

    #[tokio::test]
    async fn partial_range_hit_refetches_whole_batch_after_replacement() {
        let origin = RevStore::new("\"A\"", b'A');
        let store = CachedStore::new(origin.clone(), 1 << 20);

        // Cache [0,4) from revision A (full response, carries etag "A").
        let r = store.get_range(URI, 0, 4).await.unwrap();
        assert_eq!(r.bytes.as_ref(), b"AAAA");

        // Object is replaced before the batch is issued.
        origin.set_rev("\"B\"", b'B');
        let reqs = [
            TileByteReq {
                slot: 0,
                offset: 0,
                len: 4,
            },
            TileByteReq {
                slot: 1,
                offset: 8,
                len: 4,
            },
        ];
        let out = store.get_ranges(URI, &reqs, 4).await.unwrap();
        assert_eq!(
            out[0].as_ref(),
            b"BBBB",
            "hit from revision A must be discarded"
        );
        assert_eq!(out[1].as_ref(), b"BBBB");
    }

    #[tokio::test]
    async fn partial_range_hit_without_validator_refetches_whole_batch() {
        let origin = RevStore::new("\"A\"", b'A');
        let store = CachedStore::new(origin.clone(), 1 << 20);

        // Populate via an unvalidated batch: cached entries carry no validator.
        let warm = [TileByteReq {
            slot: 0,
            offset: 0,
            len: 4,
        }];
        store.get_ranges(URI, &warm, 4).await.unwrap();

        origin.set_rev("\"B\"", b'B');
        let reqs = [
            TileByteReq {
                slot: 0,
                offset: 0,
                len: 4,
            },
            TileByteReq {
                slot: 1,
                offset: 8,
                len: 4,
            },
        ];
        let out = store.get_ranges(URI, &reqs, 4).await.unwrap();
        assert_eq!(out[0].as_ref(), b"BBBB");
        assert_eq!(out[1].as_ref(), b"BBBB");
    }
}
