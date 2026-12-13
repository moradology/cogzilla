use std::future::Future;
use std::sync::Arc;

use bytes::{BufMut, Bytes, BytesMut};

use crate::backend::{IoError, RangeResponse, RemoteValidator, TileByteReq};
use crate::byte_store::{ByteStore, MaybeSend};
use crate::disk_cache::{DiskBlockCache, DiskCacheStats};

const FLAG_VERSION_MASK: u8 = 0x01;
const FLAG_FROM_FULL_RESP: u8 = 0x02;
const FLAG_HAS_TOTAL_SIZE: u8 = 0x04;

/// Serialize a `RangeResponse` (or `get_ranges` slice) with a compact metadata prefix so
/// decoding on disk hit can slice the payload zero-copy via `Bytes::slice`.
fn encode_disk_range(resp: &RangeResponse, from_full_resp: bool) -> Option<Bytes> {
    let etag_bytes = resp.etag.as_deref().unwrap_or("").as_bytes();
    let lm_bytes = resp.last_modified.as_deref().unwrap_or("").as_bytes();
    let etag_len = u16::try_from(etag_bytes.len()).ok()?;
    let lm_len = u16::try_from(lm_bytes.len()).ok()?;

    let mut flags = FLAG_VERSION_MASK;
    if from_full_resp {
        flags |= FLAG_FROM_FULL_RESP;
    }
    if resp.total_size.is_some() {
        flags |= FLAG_HAS_TOTAL_SIZE;
    }

    let header_len = 1
        + if resp.total_size.is_some() { 8 } else { 0 }
        + 2
        + etag_bytes.len()
        + 2
        + lm_bytes.len();
    let mut buf = BytesMut::with_capacity(header_len + resp.bytes.len());
    buf.put_u8(flags);
    if let Some(total) = resp.total_size {
        buf.put_u64_le(total);
    }
    buf.put_u16_le(etag_len);
    buf.put_slice(etag_bytes);
    buf.put_u16_le(lm_len);
    buf.put_slice(lm_bytes);
    buf.put_slice(&resp.bytes);
    Some(buf.freeze())
}

struct DecodedDiskRange {
    resp: RangeResponse,
    from_full_resp: bool,
}

impl DecodedDiskRange {
    fn matches_validator(&self, uri: &str, validator: &RemoteValidator) -> bool {
        if !validator.is_present() {
            return true;
        }
        if !self.from_full_resp && self.resp.etag.is_none() && self.resp.last_modified.is_none() {
            return false;
        }
        validator.check_response(uri, &self.resp).is_ok()
    }
}

fn decode_disk_range(raw: Bytes) -> Option<DecodedDiskRange> {
    let slice = raw.as_ref();
    let flags = *slice.first()?;
    if (flags & FLAG_VERSION_MASK) != FLAG_VERSION_MASK {
        return None;
    }
    let from_full_resp = (flags & FLAG_FROM_FULL_RESP) != 0;
    let has_total = (flags & FLAG_HAS_TOTAL_SIZE) != 0;
    let mut pos = 1usize;

    let total_size = if has_total {
        let bytes: [u8; 8] = slice.get(pos..pos + 8)?.try_into().ok()?;
        pos += 8;
        Some(u64::from_le_bytes(bytes))
    } else {
        None
    };

    let etag_len = u16::from_le_bytes(slice.get(pos..pos + 2)?.try_into().ok()?) as usize;
    pos += 2;
    let etag_slice = slice.get(pos..pos + etag_len)?;
    let etag = if etag_len == 0 {
        None
    } else {
        Some(std::str::from_utf8(etag_slice).ok()?.to_string())
    };
    pos += etag_len;

    let lm_len = u16::from_le_bytes(slice.get(pos..pos + 2)?.try_into().ok()?) as usize;
    pos += 2;
    let lm_slice = slice.get(pos..pos + lm_len)?;
    let last_modified = if lm_len == 0 {
        None
    } else {
        Some(std::str::from_utf8(lm_slice).ok()?.to_string())
    };
    pos += lm_len;

    // Zero-copy slice of the payload directly out of the disk-read `Bytes`.
    let bytes = raw.slice(pos..);
    Some(DecodedDiskRange {
        resp: RangeResponse {
            bytes,
            etag,
            last_modified,
            total_size,
        },
        from_full_resp,
    })
}

/// Persistent, crash-safe tier-2 disk cache middleware for any [`ByteStore`], backed by
/// [`DiskBlockCache`].
///
/// - Stores byte-range payloads atomically on local disk with CRC32 verification and LRU
///   eviction via [`DiskBlockCache`].
/// - Misses check the in-memory index synchronously (zero blocking-pool hops on misses).
/// - Background writes never block callers; call [`DiskCachedStore::flush`] (or
///   [`DiskBlockCache::flush`]) during graceful shutdown to persist queued writes.
/// - Partial hits in [`ByteStore::get_ranges`] / [`ByteStore::get_ranges_validated`] forward only
///   the missing ranges to the inner store.
/// - Validator-aware: pinned [`RemoteValidator`] reads verify cached metadata and refresh stale
///   entries cleanly.
#[derive(Debug, Clone)]
pub struct DiskCachedStore<S> {
    inner: S,
    cache: Arc<DiskBlockCache>,
    store_id: u64,
}

impl<S> DiskCachedStore<S> {
    /// Wrap `inner` with an existing [`Arc<DiskBlockCache>`].
    pub fn new(inner: S, cache: Arc<DiskBlockCache>) -> Self {
        Self {
            inner,
            cache,
            store_id: super::next_middleware_store_id(),
        }
    }

    /// Access the underlying [`DiskBlockCache`].
    #[inline]
    pub fn cache(&self) -> &Arc<DiskBlockCache> {
        &self.cache
    }

    /// Snapshot disk cache hit/miss/eviction statistics.
    #[inline]
    pub fn stats(&self) -> DiskCacheStats {
        self.cache.stats()
    }

    /// Block until all queued background disk writes have been flushed to disk.
    #[inline]
    pub fn flush(&self) {
        self.cache.flush();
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

impl<S: ByteStore> ByteStore for DiskCachedStore<S> {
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
            let key = DiskBlockCache::range_key_bytes(&uri_owned, offset, len);
            let mut stale_hit = false;
            if let Some(raw) = store.cache.get_by_key(key).await {
                if let Some(decoded) = decode_disk_range(raw) {
                    let valid = decoded.from_full_resp
                        && match val_owned.as_ref() {
                            Some(v) => decoded.matches_validator(&uri_owned, v),
                            None => true,
                        };
                    if valid {
                        return Ok(decoded.resp);
                    }
                    stale_hit = true;
                } else {
                    stale_hit = true;
                }
            }

            let resp = match val_owned.as_ref() {
                Some(v) => {
                    store
                        .inner
                        .get_range_validated(&uri_owned, offset, len, Some(v))
                        .await?
                }
                None => store.inner.get_range(&uri_owned, offset, len).await?,
            };
            if let Some(encoded) = encode_disk_range(&resp, true) {
                if stale_hit {
                    store.cache.invalidate(key);
                }
                store.cache.put_async_by_key(key, encoded);
            }
            Ok(resp)
        }
    }

    fn get_suffix(
        &self,
        uri: &str,
        suffix_len: u64,
    ) -> impl Future<Output = Result<Option<RangeResponse>, IoError>> + MaybeSend {
        self.inner.get_suffix(uri, suffix_len)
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

            let mut results = vec![Bytes::new(); reqs_owned.len()];
            let mut missing_slots = Vec::new();
            let mut missing_reqs = Vec::new();
            let mut stale_keys = Vec::new();

            for (idx, req) in reqs_owned.iter().enumerate() {
                let key =
                    DiskBlockCache::range_key_bytes(&uri_owned, req.offset, u64::from(req.len));
                if let Some(raw) = store.cache.get_by_key(key).await {
                    if let Some(decoded) = decode_disk_range(raw) {
                        let valid = match val_owned.as_ref() {
                            Some(v) => decoded.matches_validator(&uri_owned, v),
                            None => true,
                        };
                        if valid {
                            results[idx] = decoded.resp.bytes;
                            continue;
                        }
                    }
                    stale_keys.push(key);
                }
                missing_slots.push((idx, key));
                missing_reqs.push(TileByteReq {
                    slot: missing_reqs.len(),
                    offset: req.offset,
                    len: req.len,
                });
            }

            if missing_reqs.is_empty() {
                return Ok(results);
            }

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

            for stale_key in stale_keys {
                store.cache.invalidate(stale_key);
            }

            for ((slot, key), bytes) in missing_slots.into_iter().zip(fetched) {
                let resp = RangeResponse {
                    bytes: bytes.clone(),
                    etag: val_owned.as_ref().and_then(|v| v.etag.clone()),
                    last_modified: val_owned.as_ref().and_then(|v| v.last_modified.clone()),
                    total_size: None,
                };
                if let Some(encoded) = encode_disk_range(&resp, false) {
                    store.cache.put_async_by_key(key, encoded);
                }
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
        self.inner.get_bytes_capped(uri, max_bytes)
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
        self.inner.get_object_conditional(uri, max_bytes, validator)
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
