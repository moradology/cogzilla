use std::future::Future;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use bytes::{BufMut, Bytes, BytesMut};

use crate::backend::{IoError, RangeResponse, RemoteValidator, TileByteReq};
use crate::byte_store::{ByteStore, MaybeSend};
use crate::disk_cache::{DiskBlockCache, DiskCacheStats};

/// A source revision expressed by the origin's ETag or Last-Modified validator.
pub type Revision = RemoteValidator;

/// Freshness contract for single and batched disk range reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FreshnessPolicy {
    /// Trust cached bytes indefinitely unless a caller supplies a different revision.
    Immutable,
    /// Require this revision on disk hits and origin reads.
    Pinned(Revision),
    /// Confirm unpinned hits with the origin. Validator-less hits always miss.
    Revalidate,
    /// Reuse bytes for at most this long from their original insertion.
    BoundedStaleness(Duration),
    /// Forward reads without consulting or populating the disk cache.
    Bypass,
}

impl FreshnessPolicy {
    fn validator<'a>(
        &'a self,
        uri: &str,
        caller: Option<&'a Revision>,
    ) -> Result<Option<&'a Revision>, IoError> {
        let caller = caller.filter(|v| v.is_present());
        let Self::Pinned(pin) = self else {
            return Ok(caller);
        };
        if !pin.is_present() || caller.is_some_and(|v| v != pin) {
            return Err(IoError::SourceChanged {
                url: crate::redact_http_url(uri),
            });
        }
        Ok(Some(pin))
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

// Version 1 used bit 0 and had no timestamp. Unknown formats are cache misses.
const VERSION: u8 = 0x08;
const FLAG_FROM_FULL_RESP: u8 = 0x02;
const FLAG_HAS_TOTAL_SIZE: u8 = 0x04;

/// Serialize a `RangeResponse` (or `get_ranges` slice) with a compact metadata prefix so
/// decoding on disk hit can slice the payload zero-copy via `Bytes::slice`.
fn encode_disk_range(resp: &RangeResponse, from_full_resp: bool) -> Option<Bytes> {
    let etag_bytes = resp.etag.as_deref().unwrap_or("").as_bytes();
    let lm_bytes = resp.last_modified.as_deref().unwrap_or("").as_bytes();
    let etag_len = u16::try_from(etag_bytes.len()).ok()?;
    let lm_len = u16::try_from(lm_bytes.len()).ok()?;

    let mut flags = VERSION;
    if from_full_resp {
        flags |= FLAG_FROM_FULL_RESP;
    }
    if resp.total_size.is_some() {
        flags |= FLAG_HAS_TOTAL_SIZE;
    }

    let header_len = 1
        + 8
        + if resp.total_size.is_some() { 8 } else { 0 }
        + 2
        + etag_bytes.len()
        + 2
        + lm_bytes.len();
    let mut buf = BytesMut::with_capacity(header_len + resp.bytes.len());
    buf.put_u8(flags);
    buf.put_u64_le(now_ms());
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
    cached_at_ms: u64,
}

impl DecodedDiskRange {
    fn within_ttl(&self, now: u64, ttl: Duration) -> bool {
        now.checked_sub(self.cached_at_ms)
            .is_some_and(|age| u128::from(age) < ttl.as_millis())
    }
}

fn decode_disk_range(raw: Bytes) -> Option<DecodedDiskRange> {
    let slice = raw.as_ref();
    let flags = *slice.first()?;
    if flags & !(FLAG_FROM_FULL_RESP | FLAG_HAS_TOTAL_SIZE) != VERSION {
        return None;
    }
    let from_full_resp = (flags & FLAG_FROM_FULL_RESP) != 0;
    let has_total = (flags & FLAG_HAS_TOTAL_SIZE) != 0;
    let cached_at_ms = u64::from_le_bytes(slice.get(1..9)?.try_into().ok()?);
    let mut pos = 9usize;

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
        cached_at_ms,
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
    policy: FreshnessPolicy,
}

impl<S> DiskCachedStore<S> {
    /// Wrap `inner` with a disk cache that revalidates unpinned hits.
    pub fn new(inner: S, cache: Arc<DiskBlockCache>) -> Self {
        Self::with_policy(inner, cache, FreshnessPolicy::Revalidate)
    }

    /// Wrap `inner` with the given disk range freshness contract.
    pub fn with_policy(inner: S, cache: Arc<DiskBlockCache>, policy: FreshnessPolicy) -> Self {
        Self {
            policy,
            inner,
            cache,
            store_id: super::next_middleware_store_id(),
        }
    }

    /// The configured disk range freshness contract.
    pub fn policy(&self) -> &FreshnessPolicy {
        &self.policy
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

impl<S: ByteStore> DiskCachedStore<S> {
    /// A successful revalidation pins the rest of this batch, including misses,
    /// so a partial hit cannot mix the confirmed revision with a later one.
    async fn lookup(
        &self,
        uri: &str,
        key: [u8; 16],
        require_metadata: bool,
        validator: &mut Option<Revision>,
    ) -> Option<(RangeResponse, u32)> {
        let (raw, generation) = self.cache.get_by_key_with_gen(key).await?;
        if let Some(entry) = decode_disk_range(raw)
            && (!require_metadata || entry.from_full_resp)
            && validator.as_ref().is_none_or(|v| {
                v.check_headers(
                    uri,
                    entry.resp.etag.as_deref(),
                    entry.resp.last_modified.as_deref(),
                    false,
                )
                .is_ok()
            })
        {
            let fresh = match self.policy {
                FreshnessPolicy::Revalidate if validator.is_none() => {
                    if let Some(revision) = Revision::from_response(&entry.resp)
                        && self.inner.is_unchanged(uri, &revision).await
                    {
                        *validator = Some(revision);
                        true
                    } else {
                        false
                    }
                }
                FreshnessPolicy::BoundedStaleness(ttl) => entry.within_ttl(now_ms(), ttl),
                FreshnessPolicy::Bypass => false,
                FreshnessPolicy::Immutable
                | FreshnessPolicy::Pinned(_)
                | FreshnessPolicy::Revalidate => true,
            };
            if fresh {
                return Some((entry.resp, generation));
            }
        }
        // Retire stale or undecodable bytes before the origin read, even when
        // that read returns SourceChanged. Never remove a concurrent replacement.
        self.cache.invalidate_if_gen(key, generation);
        None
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

    async fn get_range_validated(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
        validator: Option<&RemoteValidator>,
    ) -> Result<RangeResponse, IoError> {
        if self.policy == FreshnessPolicy::Bypass {
            return self
                .inner
                .get_range_validated(uri, offset, len, validator)
                .await;
        }
        let mut revision = self.policy.validator(uri, validator)?.cloned();
        let key = DiskBlockCache::range_key_bytes(uri, offset, len);
        if let Some((resp, _)) = self.lookup(uri, key, true, &mut revision).await {
            return Ok(resp);
        }
        let resp = self
            .inner
            .get_range_validated(uri, offset, len, revision.as_ref())
            .await?;
        let should_cache = !(matches!(self.policy, FreshnessPolicy::Revalidate)
            && Revision::from_response(&resp).is_none());
        if should_cache && let Some(encoded) = encode_disk_range(&resp, true) {
            self.cache.put_async_by_key(key, encoded);
        }
        Ok(resp)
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

    async fn get_ranges_validated(
        &self,
        uri: &str,
        reqs: &[TileByteReq],
        max_concurrency: usize,
        validator: Option<&RemoteValidator>,
    ) -> Result<Vec<Bytes>, IoError> {
        if self.policy == FreshnessPolicy::Bypass {
            return self
                .inner
                .get_ranges_validated(uri, reqs, max_concurrency, validator)
                .await;
        }
        let caller_pinned = validator.is_some_and(RemoteValidator::is_present)
            || matches!(self.policy, FreshnessPolicy::Pinned(_));
        let mut revision = self.policy.validator(uri, validator)?.cloned();
        let mut results = vec![Bytes::new(); reqs.len()];
        let mut missing_slots = Vec::new();
        let mut missing_reqs = Vec::new();
        let mut hits = Vec::new();

        for (idx, req) in reqs.iter().enumerate() {
            let key = DiskBlockCache::range_key_bytes(uri, req.offset, u64::from(req.len));
            if let Some((resp, generation)) = self.lookup(uri, key, false, &mut revision).await {
                results[idx] = resp.bytes;
                hits.push((key, generation));
            } else {
                missing_slots.push((idx, key));
                missing_reqs.push(TileByteReq {
                    slot: missing_reqs.len(),
                    ..*req
                });
            }
        }
        if missing_reqs.is_empty() {
            return Ok(results);
        }

        let fetched = match self
            .inner
            .get_ranges_validated(uri, &missing_reqs, max_concurrency, revision.as_ref())
            .await
        {
            Ok(fetched) => fetched,
            Err(err) if matches!(err.root(), IoError::SourceChanged { .. }) => {
                for &(key, generation) in &hits {
                    self.cache.invalidate_if_gen(key, generation);
                }
                if !caller_pinned {
                    // The object rotated between a revalidated hit and fetching the
                    // remaining ranges. Drop the stale hits and fetch the full batch
                    // cleanly so unpinned callers see a consistent new revision.
                    return self
                        .inner
                        .get_ranges_validated(uri, reqs, max_concurrency, None)
                        .await;
                }
                return Err(err);
            }
            Err(err) => return Err(err),
        };

        // Batch responses contain only bytes. Only a validated fetch supplies
        // evidence of a revision, never an unrelated HEAD before or after it.
        // Under `Revalidate`, skip writing validator-less batch entries that can
        // never be revalidated on subsequent lookups.
        let should_cache =
            !(matches!(self.policy, FreshnessPolicy::Revalidate) && revision.is_none());
        for ((slot, key), bytes) in missing_slots.into_iter().zip(fetched) {
            if should_cache {
                let resp = RangeResponse {
                    bytes: bytes.clone(),
                    etag: revision.as_ref().and_then(|v| v.etag.clone()),
                    last_modified: revision.as_ref().and_then(|v| v.last_modified.clone()),
                    total_size: None,
                };
                if let Some(encoded) = encode_disk_range(&resp, false) {
                    self.cache.put_async_by_key(key, encoded);
                }
            }
            results[slot] = bytes;
        }
        Ok(results)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disk_record_requires_timestamp_and_expires_at_ttl_boundary() {
        let resp = RangeResponse {
            bytes: Bytes::from_static(b"data"),
            etag: Some("v1".into()),
            last_modified: None,
            total_size: Some(42),
        };
        let raw = encode_disk_range(&resp, true).unwrap();
        let entry = decode_disk_range(raw.clone()).unwrap();
        let inserted = entry.cached_at_ms;
        let ttl = Duration::from_millis(100);
        assert!(inserted > 0);
        assert!(entry.within_ttl(inserted + 99, ttl));
        assert!(!entry.within_ttl(inserted + 100, ttl));
        assert!(!entry.within_ttl(inserted, Duration::ZERO));
        for end in 0..raw.len() - resp.bytes.len() {
            assert!(decode_disk_range(raw.slice(..end)).is_none());
        }
        let mut legacy = vec![0x01 | FLAG_FROM_FULL_RESP | FLAG_HAS_TOTAL_SIZE];
        legacy.extend_from_slice(&raw[9..]);
        assert!(decode_disk_range(legacy.into()).is_none());
    }
}
