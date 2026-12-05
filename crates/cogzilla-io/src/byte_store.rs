//! Generic async byte-range storage seam (`ByteStore`) with zero dynamic dispatch on hot paths.
//!
//! Implementations:
//! - [`MemoryByteStore`]: deterministic in-memory store with atomic request/byte counters (all targets).
//! - `FetchByteStore` (`wasm32` only): browser `fetch()` range client with local drag-and-drop overlay.
//! - `CogStore` and `CogSource` (`native-io` only): zero-copy mmap + HTTP/S3/GCS/Azure.

use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use futures_util::stream::{self, StreamExt};

use crate::backend::{
    CoalescedSpan, IoError, RangeResponse, RemoteValidator, TileByteReq, coalesce_ranges,
};

/// Slice one requested item out of a fetched coalesced span response using EOF-aware clamping.
///
/// When `resp.total_size` is known, the item's expected length is clamped to
/// `min(item.len, total.saturating_sub(item.offset))`: genuine EOF overlap returns the bytes up
/// to EOF and items wholly past EOF return empty, while a response shorter than the known
/// expected length fails with retryable [`IoError::Transport`] instead of silently returning
/// truncated `Ok(Bytes)` (#1685). When `resp.total_size` is unknown (`None`), the item must be
/// covered in full (`item.len` bytes); a shorter span cannot be distinguished from in-transit
/// truncation and fails with retryable [`IoError::Transport`] (#1677).
pub(crate) fn slice_coalesced_span_item(
    uri: &str,
    span_start: u64,
    span_end: u64,
    item: TileByteReq,
    resp: &RangeResponse,
) -> Result<Bytes, IoError> {
    let bytes = &resp.bytes;
    let rel_start =
        usize::try_from(item.offset.saturating_sub(span_start)).unwrap_or(usize::MAX);
    let expected_len = match resp.total_size {
        Some(total) => {
            usize::try_from(u64::from(item.len).min(total.saturating_sub(item.offset)))
                .unwrap_or(usize::MAX)
        }
        None => item.len as usize,
    };
    if expected_len == 0 {
        return Ok(Bytes::new());
    }
    if let Some(rel_end) = rel_start.checked_add(expected_len)
        && rel_end <= bytes.len()
    {
        Ok(bytes.slice(rel_start..rel_end))
    } else {
        Err(IoError::Transport(format!(
            "short multi-range response for {}: item at offset {}..{} expected {expected_len} bytes (total_size={:?}), span {}..{} returned {} bytes",
            crate::error::redact_http_url(uri),
            item.offset,
            item.offset.saturating_add(u64::from(item.len)),
            resp.total_size,
            span_start,
            span_end,
            bytes.len(),
        )))
    }
}

/// Slice all requested items out of a fetched coalesced span response into `results`.
pub(crate) fn slice_coalesced_span_items(
    uri: &str,
    span: CoalescedSpan,
    resp: &RangeResponse,
    results: &mut [Bytes],
) -> Result<(), IoError> {
    for item in span.items {
        results[item.slot] = slice_coalesced_span_item(uri, span.start, span.end, item, resp)?;
    }
    Ok(())
}

/// Default gap threshold for coalescing adjacent ranges in [`ByteStore::get_ranges`].
pub const DEFAULT_RANGE_GAP_BYTES: u64 = 64 * 1024;
/// Default maximum coalesced span length in [`ByteStore::get_ranges`].
pub const DEFAULT_RANGE_MAX_SPAN_BYTES: u64 = 4 * 1024 * 1024;
/// Maximum number of active source blocks permitted in a single raster block read (`CogStore` and
/// `bbox` pre-allocation checks share this single constant).
pub const MAX_BLOCKS_PER_REQUEST: usize = 512;
/// Maximum `200 OK` body buffered when an origin ignores a `Range` request (`#1383`).
///
/// Allows small COGs, Zarr shards, and metadata objects (`<= 4 MiB`) to succeed transparently
/// on range-ignoring static hosts while failing fast and canceling the HTTP stream on large
/// objects instead of downloading and buffering tens of megabytes.
pub const DEFAULT_MAX_IGNORED_RANGE_200_BYTES: usize = 4 * 1024 * 1024;
/// Hard ceiling for any single ignored-range `200 OK` fallback read.
#[cfg(any(target_arch = "wasm32", test))]
const HARD_MAX_IGNORED_RANGE_200_BYTES: usize = 64 * 1024 * 1024;

/// Compute the byte cap for a `200 OK` response when the origin ignored a `Range` header (`#1383`).
#[cfg(any(target_arch = "wasm32", test))]
#[inline]
pub fn ignored_range_200_cap(requested_len: u64) -> usize {
    usize::try_from(requested_len).unwrap_or(usize::MAX).clamp(
        DEFAULT_MAX_IGNORED_RANGE_200_BYTES,
        HARD_MAX_IGNORED_RANGE_200_BYTES,
    )
}

/// Owned header fields extracted from a browser `Response` for
/// [`crate::range_classify::classify_read`].
#[cfg(target_arch = "wasm32")]
#[derive(Debug)]
pub struct BrowserResponseHeaders {
    pub status: u16,
    pub content_length: Option<u64>,
    pub content_type: Option<String>,
    pub content_range: Option<String>,
    pub etag: Option<String>,
    pub last_modified: Option<String>,
}

#[cfg(target_arch = "wasm32")]
impl BrowserResponseHeaders {
    /// Extract classification headers from a `web_sys::Response`.
    pub fn from_web_response(resp: &web_sys::Response) -> Self {
        let headers = resp.headers();
        Self::from_lookup(resp.status(), |name| headers.get(name).ok().flatten())
    }

    /// Extract classification headers from an arbitrary header lookup closure (used by
    /// `cogzilla-wasm`'s streaming `fetch()` coalescer).
    pub fn from_lookup(status: u16, mut get: impl FnMut(&str) -> Option<String>) -> Self {
        let content_type = get("content-type");
        let content_range = get("content-range");
        let content_length = get("content-length").and_then(|s| s.trim().parse::<u64>().ok());
        let etag = get("etag");
        let last_modified = get("last-modified");
        Self {
            status,
            content_length,
            content_type,
            content_range,
            etag,
            last_modified,
        }
    }

    /// Borrow a [`crate::range_classify::ResponseHead`] from these extracted headers.
    pub fn as_head(&self) -> crate::range_classify::ResponseHead<'_> {
        crate::range_classify::ResponseHead {
            status: self.status,
            content_length: self.content_length,
            content_type: self.content_type.as_deref(),
            content_range: self.content_range.as_deref(),
            validators: crate::range_classify::ValidatorHeaders {
                etag: self.etag.as_deref(),
                last_modified: self.last_modified.as_deref(),
            },
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub trait MaybeSend: Send {}
#[cfg(not(target_arch = "wasm32"))]
impl<T: Send> MaybeSend for T {}

#[cfg(target_arch = "wasm32")]
pub trait MaybeSend {}
#[cfg(target_arch = "wasm32")]
impl<T> MaybeSend for T {}

#[cfg(not(target_arch = "wasm32"))]
pub trait MaybeSync: Sync {}
#[cfg(not(target_arch = "wasm32"))]
impl<T: Sync> MaybeSync for T {}

#[cfg(target_arch = "wasm32")]
pub trait MaybeSync {}
#[cfg(target_arch = "wasm32")]
impl<T> MaybeSync for T {}

/// Zero-vtable generic async byte-range store trait.
///
/// Uses RPITIT (`impl Future`) and conditional [`MaybeSend`]/[`MaybeSync`] bounds so native
/// callers monomorphize statically without `Box<dyn Future>` allocations while single-threaded
/// `wasm32` implementations (`JsFuture`, `Rc<RefCell<_>>`) compile cleanly.
///
/// # Range convention
/// All `ByteStore` range methods (`get_range`, `get_range_validated`, and `get_ranges` via
/// [`TileByteReq`]) consistently use `(offset, len)` (byte offset + byte length), in contrast to
/// lower-level half-open `[start, end)` methods such as `CogSource::fetch_range` and
/// `CogStore::fetch_uri_range`. Prefer [`crate::ByteRange`] (via [`crate::ByteRange::to_offset_len`]
/// or `CogStore::fetch_uri_byte_range` / `CogStore::fetch_uri_byte_ranges`) when converting between
/// the two conventions.
pub trait ByteStore: Clone + MaybeSync + MaybeSend + 'static {
    /// Fetch exact byte slice `[offset .. offset + len)` from `uri`.
    fn get_range(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
    ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend;

    /// Optional validator-aware range fetch (response `ETag` / `Last-Modified` check; native
    /// backends may also send `If-Match`, while browser `fetch()` relies on response-header
    /// verification to avoid splitting CORS preflight caches).
    /// Default delegates to [`ByteStore::get_range`] and verifies any returned validators
    /// against `validator`.
    fn get_range_validated(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
        validator: Option<&RemoteValidator>,
    ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
        let fut = self.get_range(uri, offset, len);
        let uri_owned = uri.to_string();
        let val_owned = validator.cloned();
        async move {
            let resp = fut.await?;
            if let Some(ref v) = val_owned {
                v.check_response(&uri_owned, &resp)?;
            }
            Ok(resp)
        }
    }

    /// Fetch up to the last `suffix_len` bytes of `uri` in 1 RTT (e.g. `Range: bytes=-N`),
    /// returning `Ok(Some(RangeResponse { total_size: Some(..), .. }))`, or `Ok(None)` when
    /// suffix ranges are unsupported / total size is unknown so callers can fall back to
    /// [`ByteStore::get_size`] + [`ByteStore::get_range`].
    fn get_suffix(
        &self,
        uri: &str,
        suffix_len: u64,
    ) -> impl Future<Output = Result<Option<RangeResponse>, IoError>> + MaybeSend;

    /// Return total object byte size (`Ok(None)` on `404`), used for Parquet/PMTiles/zone fallback.
    fn get_size(
        &self,
        uri: &str,
    ) -> impl Future<Output = Result<Option<u64>, IoError>> + MaybeSend;

    /// Coalesced multi-range fetch (`TileByteReq` batch -> `Vec<Bytes>` in input order).
    ///
    /// Default implementation coalesces adjacent ranges via [`coalesce_ranges`] and drives
    /// concurrent [`ByteStore::get_range`] calls with `futures_util::stream::StreamExt::buffer_unordered`
    /// (zero `tokio::spawn`).
    fn get_ranges(
        &self,
        uri: &str,
        reqs: &[TileByteReq],
        max_concurrency: usize,
    ) -> impl Future<Output = Result<Vec<Bytes>, IoError>> + MaybeSend {
        fetch_coalesced_ranges(
            self.clone(),
            uri.to_string(),
            index_tile_reqs(reqs),
            max_concurrency.max(1),
            None,
        )
    }

    /// Validator-aware coalesced multi-range fetch (`TileByteReq` batch -> `Vec<Bytes>` in input order).
    ///
    /// When `validator` is `None` (or empty), delegates directly to [`ByteStore::get_ranges`] so
    /// external implementations retain their optimized unpinned batching. When a validator is
    /// pinned, coalesces spans and fetches each via [`ByteStore::get_range_validated`], verifying
    /// response validators before slicing results.
    fn get_ranges_validated(
        &self,
        uri: &str,
        reqs: &[TileByteReq],
        max_concurrency: usize,
        validator: Option<&RemoteValidator>,
    ) -> impl Future<Output = Result<Vec<Bytes>, IoError>> + MaybeSend {
        let store = self.clone();
        let uri_owned = uri.to_string();
        let val_owned = validator.cloned();
        let indexed = index_tile_reqs(reqs);
        let concurrency = max_concurrency.max(1);
        async move {
            if indexed.is_empty() {
                return Ok(Vec::new());
            }
            if val_owned.as_ref().is_none_or(|v| !v.is_present()) {
                return store.get_ranges(&uri_owned, &indexed, concurrency).await;
            }
            fetch_coalesced_ranges(store, uri_owned, indexed, concurrency, val_owned).await
        }
    }

    /// Fetch complete bounded object (`<= max_bytes`), used for small JSON/STAC/Zarr metadata docs.
    fn get_bytes_capped(
        &self,
        uri: &str,
        max_bytes: usize,
    ) -> impl Future<Output = Result<Bytes, IoError>> + MaybeSend;

    /// List object names relative to `uri_prefix` (sorted lexicographically, capped at `max_keys`),
    /// used for Icechunk branch sequence resolution under `refs/branch.<name>/`.
    /// Default returns `Err(IoError::Unsupported(...))` for backends without prefix listing.
    fn list_prefix(
        &self,
        _uri_prefix: &str,
        _max_keys: usize,
    ) -> impl Future<Output = Result<Vec<String>, IoError>> + MaybeSend {
        async {
            Err(IoError::Unsupported(
                "prefix listing is not supported by this ByteStore backend".into(),
            ))
        }
    }

    /// Process-unique identifier for cache isolation (preserved across `Clone`).
    ///
    /// Downstream caches (such as PMTiles archive/tile caches) key entries by `store_id()` so
    /// distinct store instances never share cached payloads. Backends without per-instance
    /// identity default to `0`.
    fn store_id(&self) -> u64 {
        0
    }
}

fn index_tile_reqs(reqs: &[TileByteReq]) -> Vec<TileByteReq> {
    reqs.iter()
        .enumerate()
        .map(|(idx, r)| TileByteReq {
            slot: idx,
            offset: r.offset,
            len: r.len,
        })
        .collect()
}

async fn fetch_coalesced_ranges<S: ByteStore>(
    store: S,
    uri_owned: String,
    indexed: Vec<TileByteReq>,
    concurrency: usize,
    validator: Option<RemoteValidator>,
) -> Result<Vec<Bytes>, IoError> {
    let count = indexed.len();
    if count == 0 {
        return Ok(Vec::new());
    }
    let spans = coalesce_ranges(
        indexed,
        DEFAULT_RANGE_GAP_BYTES,
        DEFAULT_RANGE_MAX_SPAN_BYTES,
    );
    let mut results: Vec<Bytes> = vec![Bytes::new(); count];
    let mut fetches = stream::iter(spans.into_iter().map(|span| {
        let s = store.clone();
        let u = uri_owned.clone();
        let v = validator.clone();
        async move {
            let len = span.end.saturating_sub(span.start);
            let resp = match v.as_ref() {
                Some(val) => s.get_range_validated(&u, span.start, len, Some(val)).await?,
                None => s.get_range(&u, span.start, len).await?,
            };
            Ok::<_, IoError>((span, resp))
        }
    }))
    .buffer_unordered(concurrency);

    while let Some(res) = fetches.next().await {
        let (span, resp) = res?;
        slice_coalesced_span_items(&uri_owned, span, &resp, &mut results)?;
    }
    Ok(results)
}

impl<T: ByteStore> ByteStore for Arc<T> {
    fn get_range(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
    ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
        (**self).get_range(uri, offset, len)
    }

    fn get_range_validated(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
        validator: Option<&RemoteValidator>,
    ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
        (**self).get_range_validated(uri, offset, len, validator)
    }

    fn get_suffix(
        &self,
        uri: &str,
        suffix_len: u64,
    ) -> impl Future<Output = Result<Option<RangeResponse>, IoError>> + MaybeSend {
        (**self).get_suffix(uri, suffix_len)
    }

    fn get_size(
        &self,
        uri: &str,
    ) -> impl Future<Output = Result<Option<u64>, IoError>> + MaybeSend {
        (**self).get_size(uri)
    }

    fn get_ranges(
        &self,
        uri: &str,
        reqs: &[TileByteReq],
        max_concurrency: usize,
    ) -> impl Future<Output = Result<Vec<Bytes>, IoError>> + MaybeSend {
        (**self).get_ranges(uri, reqs, max_concurrency)
    }

    fn get_ranges_validated(
        &self,
        uri: &str,
        reqs: &[TileByteReq],
        max_concurrency: usize,
        validator: Option<&RemoteValidator>,
    ) -> impl Future<Output = Result<Vec<Bytes>, IoError>> + MaybeSend {
        (**self).get_ranges_validated(uri, reqs, max_concurrency, validator)
    }

    fn get_bytes_capped(
        &self,
        uri: &str,
        max_bytes: usize,
    ) -> impl Future<Output = Result<Bytes, IoError>> + MaybeSend {
        (**self).get_bytes_capped(uri, max_bytes)
    }

    fn list_prefix(
        &self,
        uri_prefix: &str,
        max_keys: usize,
    ) -> impl Future<Output = Result<Vec<String>, IoError>> + MaybeSend {
        (**self).list_prefix(uri_prefix, max_keys)
    }

    fn store_id(&self) -> u64 {
        (**self).store_id()
    }
}

/// Process-unique counter for [`MemoryByteStore`] IDs (disjoint from `CogStore`'s low IDs).
static NEXT_MEM_STORE_ID: AtomicU64 = AtomicU64::new(1 << 62);

/// Versioned entry stored inside [`MemoryByteStore`].
#[derive(Clone)]
struct MemoryObject {
    bytes: Bytes,
    etag: String,
}

/// Deterministic in-memory [`ByteStore`] with built-in atomic request and byte counters.
///
/// Works identically on native and `wasm32` targets without sockets or filesystem I/O.
#[derive(Clone)]
pub struct MemoryByteStore {
    store_id: u64,
    objects: Arc<crate::sync_map::SyncMap<String, MemoryObject>>,
    next_version: Arc<AtomicU64>,
    requests: Arc<AtomicU64>,
    bytes_read: Arc<AtomicU64>,
}

impl Default for MemoryByteStore {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for MemoryByteStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemoryByteStore")
            .field("store_id", &self.store_id)
            .field("objects", &self.objects.len())
            .field("requests", &self.requests.load(Ordering::Relaxed))
            .field("bytes_read", &self.bytes_read.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl MemoryByteStore {
    pub fn new() -> Self {
        Self {
            store_id: NEXT_MEM_STORE_ID.fetch_add(1, Ordering::Relaxed),
            objects: Arc::new(crate::sync_map::SyncMap::new()),
            next_version: Arc::new(AtomicU64::new(0)),
            requests: Arc::new(AtomicU64::new(0)),
            bytes_read: Arc::new(AtomicU64::new(0)),
        }
    }

    pub fn store_id(&self) -> u64 {
        self.store_id
    }

    pub fn insert(&self, uri: impl Into<String>, bytes: impl Into<Bytes>) {
        let ver = self.next_version.fetch_add(1, Ordering::Relaxed) + 1;
        let obj = MemoryObject {
            bytes: bytes.into(),
            etag: format!("\"mem-{ver}\""),
        };
        self.objects.insert(uri.into(), obj);
    }

    pub fn remove(&self, uri: &str) -> Option<Bytes> {
        self.objects.remove(uri).map(|(_, v)| v.bytes)
    }

    fn lookup(&self, uri: &str) -> Option<MemoryObject> {
        self.objects.get_cloned(uri)
    }

    fn lookup_or_404(&self, uri: &str) -> Result<MemoryObject, IoError> {
        self.lookup(uri).ok_or_else(|| IoError::HttpStatus {
            status: 404,
            url: uri.to_string(),
        })
    }

    pub fn requests(&self) -> u64 {
        self.requests.load(Ordering::Relaxed)
    }

    pub fn bytes_read(&self) -> u64 {
        self.bytes_read.load(Ordering::Relaxed)
    }

    pub fn reset_counters(&self) {
        self.requests.store(0, Ordering::Relaxed);
        self.bytes_read.store(0, Ordering::Relaxed);
    }
}

impl ByteStore for MemoryByteStore {
    fn get_range(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
    ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
        let store = self.clone();
        let uri_owned = uri.to_string();
        async move {
            store.requests.fetch_add(1, Ordering::Relaxed);
            let obj = store.lookup_or_404(&uri_owned)?;
            let data = obj.bytes;
            let total = data.len() as u64;
            let s = usize::try_from(offset).unwrap_or(usize::MAX).min(data.len());
            let e = usize::try_from(offset.saturating_add(len))
                .unwrap_or(usize::MAX)
                .min(data.len());
            let slice = if s < e { data.slice(s..e) } else { Bytes::new() };
            store
                .bytes_read
                .fetch_add(slice.len() as u64, Ordering::Relaxed);
            Ok(RangeResponse {
                bytes: slice,
                etag: Some(obj.etag),
                last_modified: None,
                total_size: Some(total),
            })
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
            store.requests.fetch_add(1, Ordering::Relaxed);
            let obj = store.lookup_or_404(&uri_owned)?;
            let data = obj.bytes;
            let total = data.len() as u64;
            let slice = if suffix_len == 0 {
                Bytes::new()
            } else {
                let n = usize::try_from(suffix_len).unwrap_or(usize::MAX).min(data.len());
                let slice = data.slice(data.len() - n..);
                store
                    .bytes_read
                    .fetch_add(slice.len() as u64, Ordering::Relaxed);
                slice
            };
            Ok(Some(RangeResponse {
                bytes: slice,
                etag: Some(obj.etag),
                last_modified: None,
                total_size: Some(total),
            }))
        }
    }

    fn get_size(
        &self,
        uri: &str,
    ) -> impl Future<Output = Result<Option<u64>, IoError>> + MaybeSend {
        let store = self.clone();
        let uri_owned = uri.to_string();
        async move {
            store.requests.fetch_add(1, Ordering::Relaxed);
            Ok(store.lookup(&uri_owned).map(|obj| obj.bytes.len() as u64))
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
            store.requests.fetch_add(1, Ordering::Relaxed);
            let obj = store.lookup_or_404(&uri_owned)?;
            let data = obj.bytes;
            if data.len() > max_bytes {
                return Err(IoError::ResponseTooLarge {
                    limit: max_bytes,
                    actual: Some(data.len() as u64),
                });
            }
            store
                .bytes_read
                .fetch_add(data.len() as u64, Ordering::Relaxed);
            Ok(data)
        }
    }

    fn list_prefix(
        &self,
        uri_prefix: &str,
        max_keys: usize,
    ) -> impl Future<Output = Result<Vec<String>, IoError>> + MaybeSend {
        let store = self.clone();
        let prefix = uri_prefix.to_string();
        async move {
            let mut out: Vec<String> = Vec::new();
            store.objects.for_each(|k, _| {
                if let Some(rest) = k.strip_prefix(&prefix) {
                    let rel = rest.trim_start_matches('/');
                    if !rel.is_empty() {
                        out.push(rel.to_string());
                    }
                }
            });
            out.sort();
            if out.len() > max_keys {
                out.truncate(max_keys);
            }
            Ok(out)
        }
    }

    fn store_id(&self) -> u64 {
        self.store_id
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl ByteStore for crate::backend::CogSource {
    fn get_range(
        &self,
        _uri: &str,
        offset: u64,
        len: u64,
    ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
        let src = self.clone();
        async move {
            src.fetch_range_with_meta(offset, offset.saturating_add(len), None)
                .await
        }
    }

    fn get_range_validated(
        &self,
        _uri: &str,
        offset: u64,
        len: u64,
        validator: Option<&RemoteValidator>,
    ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
        let src = self.clone();
        let val = validator.cloned();
        async move {
            src.fetch_range_with_meta(offset, offset.saturating_add(len), val.as_ref())
                .await
        }
    }

    fn get_suffix(
        &self,
        _uri: &str,
        suffix_len: u64,
    ) -> impl Future<Output = Result<Option<RangeResponse>, IoError>> + MaybeSend {
        let src = self.clone();
        async move { src.fetch_suffix_with_meta(suffix_len).await }
    }

    fn get_size(
        &self,
        _uri: &str,
    ) -> impl Future<Output = Result<Option<u64>, IoError>> + MaybeSend {
        let src = self.clone();
        async move { src.fetch_size().await }
    }

    fn get_bytes_capped(
        &self,
        _uri: &str,
        max_bytes: usize,
    ) -> impl Future<Output = Result<Bytes, IoError>> + MaybeSend {
        let src = self.clone();
        async move {
            let probe = (max_bytes as u64).saturating_add(1);
            let rr = src.fetch_range_with_meta(0, probe, None).await?;
            if rr.bytes.len() > max_bytes || rr.total_size.is_some_and(|t| t > max_bytes as u64) {
                return Err(IoError::ResponseTooLarge {
                    limit: max_bytes,
                    actual: rr.total_size.or(Some(rr.bytes.len() as u64)),
                });
            }
            Ok(rr.bytes)
        }
    }
}

/// Cached object size and validator for CORS-safelisted explicit suffix ranges (#1401).
#[cfg(any(target_arch = "wasm32", test))]
#[derive(Debug, Clone, PartialEq, Eq)]
struct KnownObjectSize {
    size: u64,
    etag: Option<String>,
    last_modified: Option<String>,
}

#[cfg(target_arch = "wasm32")]
const MAX_KNOWN_OBJECT_SIZES: usize = 1024;

/// Compute an inclusive `bytes=start-end` tail range (CORS-safelisted) for a known object size (#1401).
#[cfg(any(target_arch = "wasm32", test))]
#[inline]
fn explicit_suffix_range(total_size: u64, suffix_len: u64) -> Option<(u64, u64)> {
    if total_size == 0 || suffix_len == 0 {
        return None;
    }
    let start = total_size.saturating_sub(suffix_len);
    Some((start, total_size - 1))
}

/// Verify that a `206 Partial Content` response to an explicit `bytes=start-end` tail request
/// still matches the cached object size and validator (#1401).
#[cfg(any(target_arch = "wasm32", test))]
#[inline]
fn known_size_response_matches(
    known: &KnownObjectSize,
    expected_len: usize,
    actual_len: usize,
    cr_total: Option<u64>,
    etag: Option<&str>,
    last_modified: Option<&str>,
) -> bool {
    if actual_len != expected_len {
        return false;
    }
    if cr_total.is_some_and(|t| t != known.size) {
        return false;
    }
    if let (Some(prev), Some(cur)) = (known.etag.as_deref(), etag)
        && prev != cur
    {
        return false;
    }
    if let (Some(prev), Some(cur)) = (known.last_modified.as_deref(), last_modified)
        && prev != cur
    {
        return false;
    }
    true
}

/// Browser `fetch()` range client for `wasm32` (supports both `Window` and `WorkerGlobalScope`
/// plus an in-memory local overlay for drag-and-drop `File`/`ArrayBuffer` objects).
#[cfg(target_arch = "wasm32")]
#[derive(Clone, Default)]
pub struct FetchByteStore {
    local: std::rc::Rc<std::cell::RefCell<rustc_hash::FxHashMap<String, Bytes>>>,
    known_sizes: std::rc::Rc<std::cell::RefCell<rustc_hash::FxHashMap<String, (u64, KnownObjectSize)>>>,
    size_epoch: std::rc::Rc<std::cell::Cell<u64>>,
    min_size_epoch: std::rc::Rc<std::cell::Cell<u64>>,
    telemetry: std::rc::Rc<std::cell::RefCell<FetchTelemetry>>,
    cache_reload: bool,
}

#[cfg(target_arch = "wasm32")]
#[derive(Default)]
struct FetchTelemetry {
    requests: u64,
    bytes_read: u64,
}

#[cfg(target_arch = "wasm32")]
impl std::fmt::Debug for FetchByteStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("FetchByteStore");
        if let Ok(local) = self.local.try_borrow() {
            s.field("local_entries", &local.len());
        }
        if let Ok(t) = self.telemetry.try_borrow() {
            s.field("requests", &t.requests)
                .field("bytes_read", &t.bytes_read);
        }
        s.finish()
    }
}

#[cfg(target_arch = "wasm32")]
impl FetchByteStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Return a shallow clone that sets `RequestInit.cache = "reload"` on every browser `fetch()`
    /// call and skips cached `known_sizes` fast paths.
    pub fn with_cache_reload(&self) -> Self {
        let mut cloned = self.clone();
        cloned.cache_reload = true;
        cloned
    }

    /// Register an in-memory byte buffer under `uri` (e.g. a drag-and-drop local file).
    pub fn register_local_bytes(&self, uri: impl Into<String>, bytes: impl Into<Bytes>) {
        let key = uri.into();
        self.invalidate_known_size(&key);
        self.local.borrow_mut().insert(key, bytes.into());
    }

    pub fn remove_local_bytes(&self, uri: &str) -> Option<Bytes> {
        self.invalidate_known_size(uri);
        self.local.borrow_mut().remove(uri)
    }

    fn next_size_epoch(&self) -> u64 {
        let ep = self.size_epoch.get().wrapping_add(1).max(1);
        self.size_epoch.set(ep);
        ep
    }

    fn record_known_size_at(
        &self,
        uri: &str,
        req_epoch: u64,
        size: u64,
        etag: Option<&str>,
        last_modified: Option<&str>,
    ) {
        if size == 0 || req_epoch < self.min_size_epoch.get() {
            return;
        }
        let mut map = self.known_sizes.borrow_mut();
        if map.get(uri).is_some_and(|(ep, _)| *ep > req_epoch) {
            return;
        }
        if map.len() >= MAX_KNOWN_OBJECT_SIZES && !map.contains_key(uri) {
            map.clear();
            let floor = self.next_size_epoch();
            self.min_size_epoch.set(floor);
        }
        map.insert(
            uri.to_string(),
            (
                req_epoch,
                KnownObjectSize {
                    size,
                    etag: etag.map(str::to_string),
                    last_modified: last_modified.map(str::to_string),
                },
            ),
        );
    }

    pub fn invalidate_known_size(&self, uri: &str) {
        let floor = self.next_size_epoch();
        self.min_size_epoch.set(floor);
        self.known_sizes.borrow_mut().remove(uri);
    }

    pub fn requests(&self) -> u64 {
        self.telemetry.borrow().requests
    }

    pub fn bytes_read(&self) -> u64 {
        self.telemetry.borrow().bytes_read
    }

    pub fn reset_counters(&self) {
        let mut t = self.telemetry.borrow_mut();
        t.requests = 0;
        t.bytes_read = 0;
    }

    async fn fetch_request(req: &web_sys::Request) -> Result<web_sys::Response, IoError> {
        use wasm_bindgen::JsCast;
        use wasm_bindgen_futures::JsFuture;

        let global = js_sys::global();
        let promise = if let Some(win) = global.dyn_ref::<web_sys::Window>() {
            win.fetch_with_request(req)
        } else if let Some(worker) = global.dyn_ref::<web_sys::WorkerGlobalScope>() {
            worker.fetch_with_request(req)
        } else if let Ok(fetch_fn) =
            js_sys::Reflect::get(&global, &wasm_bindgen::JsValue::from_str("fetch"))
                .and_then(|v| v.dyn_into::<js_sys::Function>())
        {
            fetch_fn
                .call1(&global, req.as_ref())
                .map_err(|e| IoError::Transport(format!("globalThis.fetch() threw: {e:?}")))?
                .dyn_into::<js_sys::Promise>()
                .map_err(|_| {
                    IoError::Transport("globalThis.fetch() did not return a Promise".to_string())
                })?
        } else {
            return Err(IoError::Transport(
                "neither Window, WorkerGlobalScope, nor globalThis.fetch available".to_string(),
            ));
        };
        let resp_val = JsFuture::from(promise)
            .await
            .map_err(|e| IoError::Transport(format!("fetch() failed: {e:?}")))?;
        resp_val
            .dyn_into::<web_sys::Response>()
            .map_err(|_| IoError::Transport("fetch() returned non-Response value".to_string()))
    }

    async fn read_response_bytes(resp: &web_sys::Response) -> Result<Bytes, IoError> {
        use wasm_bindgen_futures::JsFuture;

        let buf_promise = resp
            .array_buffer()
            .map_err(|e| IoError::Transport(format!("Response.arrayBuffer() failed: {e:?}")))?;
        let buf = JsFuture::from(buf_promise)
            .await
            .map_err(|e| IoError::Transport(format!("Response.arrayBuffer() rejected: {e:?}")))?;
        let u8arr = js_sys::Uint8Array::new(&buf);
        let mut vec = vec![0u8; u8arr.length() as usize];
        u8arr.copy_to(&mut vec);
        Ok(Bytes::from(vec))
    }

    /// Cancel an unconsumed `Response.body` `ReadableStream` without blocking (CSP-safe: avoids
    /// `new Function()` and never hangs on an idle cloned `Response` sibling, #1665).
    fn cancel_response_body(resp: &web_sys::Response) {
        use wasm_bindgen::{JsCast, JsValue};
        use wasm_bindgen_futures::{JsFuture, spawn_local};

        let Ok(body) = js_sys::Reflect::get(resp.as_ref(), &JsValue::from_str("body")) else {
            return;
        };
        if body.is_null() || body.is_undefined() {
            return;
        }
        let Ok(cancel_fn) = js_sys::Reflect::get(&body, &JsValue::from_str("cancel")) else {
            return;
        };
        let Ok(cancel_fn) = cancel_fn.dyn_into::<js_sys::Function>() else {
            return;
        };
        if let Ok(p) = cancel_fn.call0(&body)
            && let Ok(promise) = p.dyn_into::<js_sys::Promise>()
        {
            spawn_local(async move {
                let _ = JsFuture::from(promise).await;
            });
        }
    }

    /// Stream `resp.body` up to `max_bytes`, canceling the `ReadableStream` immediately if
    /// `Content-Length` or streamed bytes exceed `max_bytes` (`#1383`).
    ///
    /// Returns `Ok((bytes, true))` on complete read within `max_bytes`, or
    /// `Err((bytes_transferred, known_content_length))` when the cap is exceeded.
    async fn read_response_bytes_bounded(
        resp: &web_sys::Response,
        max_bytes: usize,
    ) -> Result<Result<Bytes, (u64, Option<u64>)>, IoError> {
        use wasm_bindgen::{JsCast, JsValue};
        use wasm_bindgen_futures::JsFuture;

        if let Some(cl) = resp
            .headers()
            .get("content-length")
            .ok()
            .flatten()
            .and_then(|s| s.trim().parse::<u64>().ok())
            && cl > max_bytes as u64
        {
            Self::cancel_response_body(resp);
            return Ok(Err((0, Some(cl))));
        }

        let body = js_sys::Reflect::get(resp.as_ref(), &JsValue::from_str("body"))
            .unwrap_or(JsValue::NULL);
        if !body.is_null() && !body.is_undefined()
            && let Ok(get_reader_val) =
                js_sys::Reflect::get(&body, &JsValue::from_str("getReader"))
            && let Ok(get_reader) = get_reader_val.dyn_into::<js_sys::Function>()
            && let Ok(reader) = get_reader.call0(&body)
            && let Ok(read_fn_val) = js_sys::Reflect::get(&reader, &JsValue::from_str("read"))
            && let Ok(read_fn) = read_fn_val.dyn_into::<js_sys::Function>()
        {
            let cancel_fn = js_sys::Reflect::get(&reader, &JsValue::from_str("cancel"))
                .ok()
                .and_then(|v| v.dyn_into::<js_sys::Function>().ok());
            let release_fn = js_sys::Reflect::get(&reader, &JsValue::from_str("releaseLock"))
                .ok()
                .and_then(|v| v.dyn_into::<js_sys::Function>().ok());

            struct ReaderLockGuard {
                reader: JsValue,
                release_fn: Option<js_sys::Function>,
            }
            impl Drop for ReaderLockGuard {
                fn drop(&mut self) {
                    if let Some(release) = self.release_fn.take() {
                        let _ = release.call0(&self.reader);
                    }
                }
            }
            let _lock_guard = ReaderLockGuard {
                reader: reader.clone(),
                release_fn,
            };

            let mut out = Vec::new();
            let mut total_read: u64 = 0;

            loop {
                let read_promise = read_fn
                    .call0(&reader)
                    .map_err(|e| IoError::Transport(format!("ReadableStream.read() failed: {e:?}")))?
                    .dyn_into::<js_sys::Promise>()
                    .map_err(|_| {
                        IoError::Transport("ReadableStream.read() did not return Promise".into())
                    })?;
                let chunk_obj = JsFuture::from(read_promise)
                    .await
                    .map_err(|e| IoError::Transport(format!("ReadableStream.read() rejected: {e:?}")))?;
                let done = js_sys::Reflect::get(&chunk_obj, &JsValue::from_str("done"))
                    .ok()
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                if done {
                    break;
                }
                let val = js_sys::Reflect::get(&chunk_obj, &JsValue::from_str("value"))
                    .unwrap_or(JsValue::UNDEFINED);
                if val.is_null() || val.is_undefined() {
                    continue;
                }
                let u8arr = js_sys::Uint8Array::new(&val);
                let chunk_len = u8arr.length() as usize;
                total_read = total_read.saturating_add(chunk_len as u64);
                if out.len().saturating_add(chunk_len) > max_bytes {
                    // CSP-safe fire-and-forget reader.cancel(): never blocks on an idle cloned
                    // Response sibling and never invokes `new Function()` (#1665).
                    if let Some(cancel) = cancel_fn
                        && let Ok(p) = cancel.call0(&reader)
                        && let Ok(promise) = p.dyn_into::<js_sys::Promise>()
                    {
                        wasm_bindgen_futures::spawn_local(async move {
                            let _ = JsFuture::from(promise).await;
                        });
                    }
                    return Ok(Err((total_read, None)));
                }
                let prev_len = out.len();
                out.resize(prev_len + chunk_len, 0);
                u8arr.copy_to(&mut out[prev_len..]);
            }

            return Ok(Ok(Bytes::from(out)));
        }

        // Fallback when Response.body is unavailable
        let bytes = Self::read_response_bytes(resp).await?;
        if bytes.len() > max_bytes {
            let n = bytes.len() as u64;
            return Ok(Err((n, Some(n))));
        }
        Ok(Ok(bytes))
    }

    fn build_request_with_signal(
        &self,
        uri: &str,
        method: &str,
        range_header: Option<&str>,
        signal: Option<&wasm_bindgen::JsValue>,
    ) -> Result<web_sys::Request, IoError> {
        let init = web_sys::RequestInit::new();
        init.set_method(method);
        init.set_mode(web_sys::RequestMode::Cors);
        if self.cache_reload {
            init.set_cache(web_sys::RequestCache::Reload);
        }

        let headers = web_sys::Headers::new()
            .map_err(|e| IoError::Transport(format!("Headers::new failed: {e:?}")))?;
        if let Some(range) = range_header {
            headers
                .set("Range", range)
                .map_err(|e| IoError::Transport(format!("Headers::set Range failed: {e:?}")))?;
        }
        init.set_headers(&headers.into());
        if let Some(sig) = signal {
            let _ = js_sys::Reflect::set(
                init.as_ref(),
                &wasm_bindgen::JsValue::from_str("signal"),
                sig,
            );
        }

        web_sys::Request::new_with_str_and_init(uri, &init)
            .map_err(|e| IoError::Transport(format!("Request::new failed: {e:?}")))
    }

    /// Fetch `[offset, offset + len)` with an optional `AbortSignal` (`JsValue`) so browser
    /// callers can cancel in-flight buffered/fallback fetches when all subscribers drop (#1665).
    ///
    /// Note: intentionally omits `If-Match` on browser `fetch()` because it is not CORS-safelisted
    /// and splits Chromium's preflight cache between the initial `Range`-only header read and
    /// subsequent tile reads; response `ETag` and `Last-Modified` are verified via
    /// [`RemoteValidator::check_response`] below.
    pub async fn get_range_validated_with_signal(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
        validator: Option<&RemoteValidator>,
        signal: Option<&wasm_bindgen::JsValue>,
    ) -> Result<RangeResponse, IoError> {
        let store = self.clone();
        let uri_owned = uri.to_string();
        let val_owned = validator.cloned();
        if len == 0 {
            return Ok(RangeResponse {
                bytes: Bytes::new(),
                etag: None,
                last_modified: None,
                total_size: None,
            });
        }
        if offset.checked_add(len).is_none() {
            return Err(IoError::Transport(format!(
                "byte range overflow: offset={offset}, len={len}"
            )));
        }
        if let Some(local) = store.local.borrow().get(&uri_owned).cloned() {
            store.telemetry.borrow_mut().requests += 1;
            let total = local.len() as u64;
            let s = usize::try_from(offset).unwrap_or(usize::MAX).min(local.len());
            let e = usize::try_from(offset.saturating_add(len))
                .unwrap_or(usize::MAX)
                .min(local.len());
            let slice = if s < e { local.slice(s..e) } else { Bytes::new() };
            store.telemetry.borrow_mut().bytes_read += slice.len() as u64;
            return Ok(RangeResponse {
                bytes: slice,
                etag: None,
                last_modified: None,
                total_size: Some(total),
            });
        }

        store.telemetry.borrow_mut().requests += 1;
        let req_epoch = store.next_size_epoch();
        let end_incl = offset.saturating_add(len).saturating_sub(1);
        let range_hdr = format!("bytes={offset}-{end_incl}");
        let req = store.build_request_with_signal(
            &uri_owned,
            "GET",
            Some(&range_hdr),
            signal,
        )?;
        let resp = Self::fetch_request(&req).await?;
        let redacted_url = crate::backend::redact_http_url(&uri_owned);
        let hdrs = BrowserResponseHeaders::from_web_response(&resp);

        let cap = ignored_range_200_cap(len);
        let spec = crate::range_classify::ReadSpec {
            url_redacted: &redacted_url,
            shape: crate::range_classify::ReadShape::From(offset),
            pin: crate::range_classify::PinPolicy::VerifyEcho(val_owned.as_ref()),
            max_full_response_len: Some(cap as u64),
        };
        match crate::range_classify::classify_read(&spec, &hdrs.as_head()) {
            Ok(crate::range_classify::ReadDecision::Partial { total }) => {
                if let Some(total_size) = total {
                    store.record_known_size_at(
                        &uri_owned,
                        req_epoch,
                        total_size,
                        hdrs.etag.as_deref(),
                        hdrs.last_modified.as_deref(),
                    );
                }
                let bytes = Self::read_response_bytes(&resp).await?;
                store.telemetry.borrow_mut().bytes_read += bytes.len() as u64;
                Ok(RangeResponse {
                    bytes,
                    etag: hdrs.etag,
                    last_modified: hdrs.last_modified,
                    total_size: total,
                })
            }
            Ok(crate::range_classify::ReadDecision::Full) => {
                let bytes = match Self::read_response_bytes_bounded(&resp, cap).await? {
                    Ok(b) => b,
                    Err((transferred, _cl)) => {
                        store.telemetry.borrow_mut().bytes_read += transferred;
                        return Err(IoError::RangeNotSupported { url: redacted_url });
                    }
                };
                let total_size = Some(bytes.len() as u64);
                store.record_known_size_at(
                    &uri_owned,
                    req_epoch,
                    bytes.len() as u64,
                    hdrs.etag.as_deref(),
                    hdrs.last_modified.as_deref(),
                );
                // Count ALL bytes transferred on the 200 OK response, not just the sliced prefix (#1383).
                store.telemetry.borrow_mut().bytes_read += bytes.len() as u64;
                let max_len = usize::try_from(len).unwrap_or(usize::MAX);
                let out = if bytes.len() > max_len {
                    bytes.slice(..max_len)
                } else {
                    bytes
                };
                Ok(RangeResponse {
                    bytes: out,
                    etag: hdrs.etag,
                    last_modified: hdrs.last_modified,
                    total_size,
                })
            }
            Ok(crate::range_classify::ReadDecision::Unsatisfiable) => {
                store.invalidate_known_size(&uri_owned);
                Self::cancel_response_body(&resp);
                Ok(RangeResponse {
                    bytes: Bytes::new(),
                    etag: None,
                    last_modified: None,
                    total_size: None,
                })
            }
            Ok(crate::range_classify::ReadDecision::Retryable) => {
                Self::cancel_response_body(&resp);
                Err(IoError::HttpStatus {
                    status: hdrs.status,
                    url: redacted_url,
                })
            }
            Err(err) => {
                if hdrs.status == 412
                    || hdrs.status == 416
                    || matches!(err, IoError::SourceChanged { .. })
                {
                    store.invalidate_known_size(&uri_owned);
                }
                Self::cancel_response_body(&resp);
                Err(err)
            }
        }
    }

    /// Suffix fetch with an optional JS `AbortSignal` attached to the underlying `fetch()`
    /// request(s) so dropping the last subscriber aborts the browser transfer.
    pub async fn get_suffix_with_signal(
        &self,
        uri: &str,
        suffix_len: u64,
        signal: Option<&wasm_bindgen::JsValue>,
    ) -> Result<Option<RangeResponse>, IoError> {
        let store = self.clone();
        let uri_owned = uri.to_string();
        if suffix_len == 0 || suffix_len > 64 * 1024 * 1024 {
            return Ok(None);
        }
        if let Some(local) = store.local.borrow().get(&uri_owned).cloned() {
            store.telemetry.borrow_mut().requests += 1;
            let total = local.len() as u64;
            let n = usize::try_from(suffix_len)
                .unwrap_or(usize::MAX)
                .min(local.len());
            let slice = local.slice(local.len() - n..);
            store.telemetry.borrow_mut().bytes_read += slice.len() as u64;
            return Ok(Some(RangeResponse {
                bytes: slice,
                etag: None,
                last_modified: None,
                total_size: Some(total),
            }));
        }

        // Fast path (#1401): when the object's total size was already observed from an earlier
        // `Content-Range`, `200 OK`, or `HEAD`, issue a CORS-safelisted `bytes=start-end`
        // range instead of `bytes=-N` to avoid an extra cross-origin `OPTIONS` preflight.
        let req_epoch = store.next_size_epoch();
        let known_opt = if store.cache_reload {
            None
        } else {
            store
                .known_sizes
                .borrow()
                .get(&uri_owned)
                .map(|(_, k)| k.clone())
        };
        let redacted_url = crate::backend::redact_http_url(&uri_owned);
        let cap = ignored_range_200_cap(suffix_len);
        if let Some(known) = known_opt
            && let Some((start, end_incl)) = explicit_suffix_range(known.size, suffix_len)
        {
            let expected_len = usize::try_from(end_incl - start + 1).unwrap_or(usize::MAX);
            store.telemetry.borrow_mut().requests += 1;
            let range_hdr = format!("bytes={start}-{end_incl}");
            let req = store.build_request_with_signal(&uri_owned, "GET", Some(&range_hdr), signal)?;
            let resp = Self::fetch_request(&req).await?;
            let hdrs = BrowserResponseHeaders::from_web_response(&resp);
            if hdrs.status == 400 {
                store.invalidate_known_size(&uri_owned);
                Self::cancel_response_body(&resp);
            } else {
                let spec = crate::range_classify::ReadSpec {
                    url_redacted: &redacted_url,
                    shape: if hdrs.status == 200 {
                        crate::range_classify::ReadShape::Suffix
                    } else {
                        crate::range_classify::ReadShape::From(start)
                    },
                    pin: crate::range_classify::PinPolicy::VerifyEcho(None),
                    max_full_response_len: Some(cap as u64),
                };
                match crate::range_classify::classify_read(&spec, &hdrs.as_head()) {
                    Ok(crate::range_classify::ReadDecision::Partial { total }) => {
                        let bytes = Self::read_response_bytes(&resp).await?;
                        store.telemetry.borrow_mut().bytes_read += bytes.len() as u64;
                        if known_size_response_matches(
                            &known,
                            expected_len,
                            bytes.len(),
                            total,
                            hdrs.etag.as_deref(),
                            hdrs.last_modified.as_deref(),
                        ) {
                            store.record_known_size_at(
                                &uri_owned,
                                req_epoch,
                                known.size,
                                hdrs.etag.as_deref().or(known.etag.as_deref()),
                                hdrs.last_modified
                                    .as_deref()
                                    .or(known.last_modified.as_deref()),
                            );
                            return Ok(Some(RangeResponse {
                                bytes,
                                etag: hdrs.etag,
                                last_modified: hdrs.last_modified,
                                total_size: Some(known.size),
                            }));
                        }
                        // Object size or validator changed; drop stale cache entry and fall back.
                        store.invalidate_known_size(&uri_owned);
                    }
                    Ok(crate::range_classify::ReadDecision::Full) => {
                        return store
                            .finish_full_suffix_response(
                                &uri_owned,
                                req_epoch,
                                suffix_len,
                                cap,
                                redacted_url,
                                &resp,
                                hdrs,
                            )
                            .await;
                    }
                    Ok(crate::range_classify::ReadDecision::Unsatisfiable) => {
                        store.invalidate_known_size(&uri_owned);
                        Self::cancel_response_body(&resp);
                    }
                    Ok(crate::range_classify::ReadDecision::Retryable) => {
                        Self::cancel_response_body(&resp);
                        return Err(IoError::HttpStatus {
                            status: hdrs.status,
                            url: redacted_url,
                        });
                    }
                    Err(err) => {
                        if hdrs.status == 412 || matches!(err, IoError::SourceChanged { .. }) {
                            store.invalidate_known_size(&uri_owned);
                        }
                        Self::cancel_response_body(&resp);
                        return Err(err);
                    }
                }
            }
        }

        store.telemetry.borrow_mut().requests += 1;
        let range_hdr = format!("bytes=-{suffix_len}");
        let req = store.build_request_with_signal(&uri_owned, "GET", Some(&range_hdr), signal)?;
        let resp = Self::fetch_request(&req).await?;
        let hdrs = BrowserResponseHeaders::from_web_response(&resp);
        if hdrs.status == 400 {
            store.invalidate_known_size(&uri_owned);
            Self::cancel_response_body(&resp);
            return Ok(None);
        }
        let spec = crate::range_classify::ReadSpec {
            url_redacted: &redacted_url,
            shape: crate::range_classify::ReadShape::Suffix,
            pin: crate::range_classify::PinPolicy::VerifyEcho(None),
            max_full_response_len: Some(cap as u64),
        };
        match crate::range_classify::classify_read(&spec, &hdrs.as_head()) {
            Ok(crate::range_classify::ReadDecision::Unsatisfiable) => {
                store.invalidate_known_size(&uri_owned);
                Self::cancel_response_body(&resp);
                Ok(None)
            }
            Ok(crate::range_classify::ReadDecision::Partial { total }) => {
                let bytes = Self::read_response_bytes(&resp).await?;
                store.telemetry.borrow_mut().bytes_read += bytes.len() as u64;
                let Some(total_size) = total else {
                    return Ok(None);
                };
                store.record_known_size_at(
                    &uri_owned,
                    req_epoch,
                    total_size,
                    hdrs.etag.as_deref(),
                    hdrs.last_modified.as_deref(),
                );
                Ok(Some(RangeResponse {
                    bytes,
                    etag: hdrs.etag,
                    last_modified: hdrs.last_modified,
                    total_size: Some(total_size),
                }))
            }
            Ok(crate::range_classify::ReadDecision::Full) => {
                // 200 OK full object returned: bound buffered bytes and cancel stream if oversized (#1383).
                store
                    .finish_full_suffix_response(
                        &uri_owned,
                        req_epoch,
                        suffix_len,
                        cap,
                        redacted_url,
                        &resp,
                        hdrs,
                    )
                    .await
            }
            Ok(crate::range_classify::ReadDecision::Retryable) => {
                Self::cancel_response_body(&resp);
                Err(IoError::HttpStatus {
                    status: hdrs.status,
                    url: redacted_url,
                })
            }
            Err(IoError::RangeNotSupported { .. }) if hdrs.status == 206 => {
                Self::cancel_response_body(&resp);
                Ok(None)
            }
            Err(err) => {
                if hdrs.status == 412 || matches!(err, IoError::SourceChanged { .. }) {
                    store.invalidate_known_size(&uri_owned);
                }
                Self::cancel_response_body(&resp);
                Err(err)
            }
        }
    }

    async fn finish_full_suffix_response(
        &self,
        uri: &str,
        req_epoch: u64,
        suffix_len: u64,
        cap: usize,
        redacted_url: String,
        resp: &web_sys::Response,
        hdrs: BrowserResponseHeaders,
    ) -> Result<Option<RangeResponse>, IoError> {
        let bytes = match Self::read_response_bytes_bounded(resp, cap).await? {
            Ok(b) => b,
            Err((transferred, _cl)) => {
                self.telemetry.borrow_mut().bytes_read += transferred;
                return Err(IoError::RangeNotSupported { url: redacted_url });
            }
        };
        let total_size = bytes.len() as u64;
        self.record_known_size_at(
            uri,
            req_epoch,
            total_size,
            hdrs.etag.as_deref(),
            hdrs.last_modified.as_deref(),
        );
        self.telemetry.borrow_mut().bytes_read += total_size;
        let n = usize::try_from(suffix_len)
            .unwrap_or(usize::MAX)
            .min(bytes.len());
        Ok(Some(RangeResponse {
            bytes: bytes.slice(bytes.len() - n..),
            etag: hdrs.etag,
            last_modified: hdrs.last_modified,
            total_size: Some(total_size),
        }))
    }

    /// `HEAD` size probe with an optional JS `AbortSignal`.
    pub async fn get_size_with_signal(
        &self,
        uri: &str,
        signal: Option<&wasm_bindgen::JsValue>,
    ) -> Result<Option<u64>, IoError> {
        let store = self.clone();
        let uri_owned = uri.to_string();
        if let Some(local) = store.local.borrow().get(&uri_owned) {
            store.telemetry.borrow_mut().requests += 1;
            return Ok(Some(local.len() as u64));
        }
        store.telemetry.borrow_mut().requests += 1;
        let req_epoch = store.next_size_epoch();
        let req = store.build_request_with_signal(&uri_owned, "HEAD", None, signal)?;
        let resp = Self::fetch_request(&req).await?;
        let status = resp.status();
        if status == 404 {
            return Ok(None);
        }
        if !(200..300).contains(&status) {
            return Err(IoError::HttpStatus {
                status,
                url: crate::backend::redact_http_url(&uri_owned),
            });
        }
        let headers = resp.headers();
        let cl = headers
            .get("content-length")
            .ok()
            .flatten()
            .and_then(|s| s.trim().parse::<u64>().ok());
        if let Some(total) = cl {
            let etag = headers.get("etag").ok().flatten();
            let last_modified = headers.get("last-modified").ok().flatten();
            store.record_known_size_at(
                &uri_owned,
                req_epoch,
                total,
                etag.as_deref(),
                last_modified.as_deref(),
            );
        }
        Ok(cl)
    }

    /// Bounded full-object `GET` with an optional JS `AbortSignal`.
    pub async fn get_bytes_capped_with_signal(
        &self,
        uri: &str,
        max_bytes: usize,
        signal: Option<&wasm_bindgen::JsValue>,
    ) -> Result<Bytes, IoError> {
        let store = self.clone();
        let uri_owned = uri.to_string();
        if let Some(local) = store.local.borrow().get(&uri_owned).cloned() {
            store.telemetry.borrow_mut().requests += 1;
            if local.len() > max_bytes {
                return Err(IoError::ResponseTooLarge {
                    limit: max_bytes,
                    actual: Some(local.len() as u64),
                });
            }
            store.telemetry.borrow_mut().bytes_read += local.len() as u64;
            return Ok(local);
        }
        store.telemetry.borrow_mut().requests += 1;
        let req = store.build_request_with_signal(&uri_owned, "GET", None, signal)?;
        let resp = Self::fetch_request(&req).await?;
        let status = resp.status();
        if !(200..300).contains(&status) {
            return Err(IoError::HttpStatus {
                status,
                url: crate::backend::redact_http_url(&uri_owned),
            });
        }
        let bytes = match Self::read_response_bytes_bounded(&resp, max_bytes).await? {
            Ok(b) => b,
            Err((transferred, cl)) => {
                store.telemetry.borrow_mut().bytes_read += transferred;
                return Err(IoError::ResponseTooLarge {
                    limit: max_bytes,
                    actual: cl.or(Some(transferred)),
                });
            }
        };
        store.telemetry.borrow_mut().bytes_read += bytes.len() as u64;
        Ok(bytes)
    }
}

#[cfg(target_arch = "wasm32")]
impl ByteStore for FetchByteStore {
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
        let val_owned = validator.cloned();
        async move {
            store
                .get_range_validated_with_signal(&uri_owned, offset, len, val_owned.as_ref(), None)
                .await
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
            store
                .get_suffix_with_signal(&uri_owned, suffix_len, None)
                .await
        }
    }

    fn get_size(
        &self,
        uri: &str,
    ) -> impl Future<Output = Result<Option<u64>, IoError>> + MaybeSend {
        let store = self.clone();
        let uri_owned = uri.to_string();
        async move { store.get_size_with_signal(&uri_owned, None).await }
    }

    fn get_bytes_capped(
        &self,
        uri: &str,
        max_bytes: usize,
    ) -> impl Future<Output = Result<Bytes, IoError>> + MaybeSend {
        let store = self.clone();
        let uri_owned = uri.to_string();
        async move {
            store
                .get_bytes_capped_with_signal(&uri_owned, max_bytes, None)
                .await
        }
    }
}

/// Byte and request budget tracker for [`PinnedTailReader`] operations (`max_bytes == 0` = unbounded).
#[derive(Debug, Clone, Copy, Default)]
pub struct ReadBudget {
    pub max_bytes: u64,
    pub bytes_read: u64,
    pub range_requests: usize,
}

impl ReadBudget {
    /// Remaining byte allowance (`u64::MAX` when unbounded).
    #[must_use]
    pub const fn remaining(&self) -> u64 {
        if self.max_bytes > 0 { self.max_bytes.saturating_sub(self.bytes_read) } else { u64::MAX }
    }

    fn ensure_remaining(&self, min_bytes: u64) -> Result<(), IoError> {
        if self.max_bytes > 0 && self.remaining() < min_bytes {
            return Err(IoError::InvalidZone(format!(
                "max_zones_bytes ({}) too small to read footer",
                self.max_bytes
            )));
        }
        Ok(())
    }

    /// Check that adding `extra` bytes would not exceed `max_bytes`.
    pub fn check_add(&self, extra: u64) -> Result<(), IoError> {
        let next = self.bytes_read.saturating_add(extra);
        if self.max_bytes > 0 && next > self.max_bytes {
            return Err(IoError::InvalidZone(format!(
                "source read ({next} B) exceeds max_zones_bytes ({} B)",
                self.max_bytes
            )));
        }
        Ok(())
    }

    /// Record `got` bytes and 1 range request, checking against `max_bytes`.
    pub fn record(&mut self, got: u64) -> Result<(), IoError> {
        self.bytes_read = self.bytes_read.saturating_add(got);
        self.range_requests += 1;
        self.check_add(0)
    }
}

/// Revision-pinned tail buffer and cached range reader over any [`ByteStore`].
#[derive(Debug, Clone)]
pub struct PinnedTailReader {
    pub uri: String,
    pub file_size: u64,
    pub tail: Bytes,
    pub tail_start: u64,
    pub validator: Option<RemoteValidator>,
}

impl PinnedTailReader {
    /// Wrap an already-fetched complete file buffer with zero additional I/O.
    #[must_use]
    pub fn from_full_bytes(
        uri: String,
        tail: Bytes,
        validator: Option<RemoteValidator>,
    ) -> Self {
        let file_size = tail.len() as u64;
        Self { uri, file_size, tail, tail_start: 0, validator }
    }

    /// Discover file size and fetch up to `suffix_len` trailing bytes via a 1-RTT speculative
    /// `get_suffix` (falling back to a 3-attempt `get_size` + `get_range_validated` race-retry
    /// loop). Returns `Ok(None)` when the object does not exist (`get_size` returned `None`).
    pub async fn open<S: ByteStore>(
        store: &S,
        uri: &str,
        suffix_len: u64,
        min_file_size: u64,
        mut validator: Option<RemoteValidator>,
        mut budget: Option<&mut ReadBudget>,
    ) -> Result<Option<Self>, IoError> {
        if let Some(b) = budget.as_deref() {
            b.ensure_remaining(min_file_size)?;
        }
        let eff_suffix = budget.as_deref().map_or(suffix_len, |b| suffix_len.min(b.remaining()));
        if let Some(rr) = store.get_suffix(uri, eff_suffix).await?
            && let Some(file_size) = rr.total_size
        {
            if let Some(ref v) = validator {
                v.check_response(uri, &rr)?;
            } else {
                validator = RemoteValidator::from_response(&rr);
            }
            if let Some(b) = budget.as_deref_mut() {
                b.record(rr.bytes.len() as u64)?;
            }
            let tail_start = file_size.saturating_sub(rr.bytes.len() as u64);
            return Ok(Some(Self { uri: uri.to_string(), file_size, tail: rr.bytes, tail_start, validator }));
        }

        const MAX_ATTEMPTS: usize = 3;
        for attempt in 0..MAX_ATTEMPTS {
            if let Some(b) = budget.as_deref() {
                b.ensure_remaining(min_file_size)?;
            }
            let Some(file_size) = store.get_size(uri).await? else {
                return Ok(None);
            };
            if file_size < min_file_size {
                return Err(IoError::InvalidZone(format!("file too small ({file_size} bytes)")));
            }
            let cap = budget.as_deref().map_or(suffix_len, |b| suffix_len.min(b.remaining()));
            let len = file_size.min(cap);
            let tail_start = file_size.saturating_sub(len);
            let rr = store.get_range_validated(uri, tail_start, len, validator.as_ref()).await?;
            if let Some(b) = budget.as_deref_mut() {
                b.record(rr.bytes.len() as u64)?;
            }
            if rr.total_size.is_none_or(|t| t == file_size) && rr.bytes.len() as u64 == len {
                if validator.is_none() {
                    validator = RemoteValidator::from_response(&rr);
                }
                return Ok(Some(Self { uri: uri.to_string(), file_size, tail: rr.bytes, tail_start, validator }));
            }
            if attempt + 1 >= MAX_ATTEMPTS {
                return Err(IoError::SourceChanged { url: crate::redact_http_url(uri) });
            }
        }
        unreachable!()
    }

    fn slice_cached(&self, start: u64, len: u64) -> Option<Bytes> {
        let end = start.saturating_add(len);
        (start >= self.tail_start && end <= self.file_size).then(|| {
            let (s, e) = ((start - self.tail_start) as usize, (end - self.tail_start) as usize);
            (e <= self.tail.len()).then(|| self.tail.slice(s..e))
        })?
    }

    /// Fetch `[offset, offset + len)` from the cached tail or via `get_range_validated`,
    /// populating `self.validator` if still `None`.
    pub async fn fetch_range<S: ByteStore>(
        &mut self,
        store: &S,
        offset: u64,
        len: u64,
        budget: Option<&mut ReadBudget>,
    ) -> Result<Bytes, IoError> {
        if let Some(hit) = self.slice_cached(offset, len) {
            return Ok(hit);
        }
        if let Some(b) = budget.as_deref() {
            b.check_add(len)?;
        }
        let rr = store
            .get_range_validated(&self.uri, offset, len, self.validator.as_ref())
            .await?;
        if self.validator.is_none() {
            self.validator = RemoteValidator::from_response(&rr);
        }
        if let Some(b) = budget {
            b.record(rr.bytes.len() as u64)?;
        }
        Ok(rr.bytes)
    }

    /// Read `ranges` (`(offset, len)`) pinned to `self.validator`, serving tail-covered spans
    /// zero-copy from `self.tail` and batching uncached spans via `get_ranges_validated`.
    pub async fn read_ranges<S: ByteStore>(
        &self,
        store: &S,
        ranges: &[(u64, u64)],
        max_concurrency: usize,
        mut budget: Option<&mut ReadBudget>,
    ) -> Result<Vec<Bytes>, IoError> {
        let mut results: Vec<Bytes> = vec![Bytes::new(); ranges.len()];
        let mut uncached_slots: Vec<usize> = Vec::new();
        let mut uncached_ranges: Vec<(u64, u64)> = Vec::new();
        let mut need_bytes = 0u64;

        for (slot, &(start, len)) in ranges.iter().enumerate() {
            if len == 0 {
                continue;
            }
            if let Some(hit) = self.slice_cached(start, len) {
                results[slot] = hit;
                continue;
            }
            need_bytes = need_bytes.saturating_add(len);
            uncached_slots.push(slot);
            uncached_ranges.push((start, len));
        }

        if uncached_ranges.is_empty() {
            return Ok(results);
        }
        if let Some(b) = budget.as_deref() {
            b.check_add(need_bytes)?;
        }

        if uncached_ranges.iter().all(|&(_, len)| u32::try_from(len).is_ok()) {
            let reqs: Vec<TileByteReq> = uncached_ranges
                .iter()
                .enumerate()
                .map(|(slot, &(offset, len))| TileByteReq { slot, offset, len: len as u32 })
                .collect();
            let fetched = store
                .get_ranges_validated(&self.uri, &reqs, max_concurrency, self.validator.as_ref())
                .await?;
            let mut got_bytes = 0u64;
            for ((slot, req), bytes) in uncached_slots.into_iter().zip(reqs.iter()).zip(fetched) {
                if bytes.len() < req.len as usize {
                    return Err(IoError::InvalidZone("truncated column chunk bytes".into()));
                }
                got_bytes = got_bytes.saturating_add(bytes.len() as u64);
                results[slot] = bytes;
            }
            if let Some(b) = budget.as_deref_mut() {
                b.record(got_bytes)?;
            }
        } else {
            for (slot, (offset, len)) in uncached_slots.into_iter().zip(uncached_ranges) {
                let rr = store
                    .get_range_validated(&self.uri, offset, len, self.validator.as_ref())
                    .await?;
                if (rr.bytes.len() as u64) < len {
                    return Err(IoError::InvalidZone("truncated column chunk bytes".into()));
                }
                if let Some(b) = budget.as_deref_mut() {
                    b.record(rr.bytes.len() as u64)?;
                }
                results[slot] = rr.bytes;
            }
        }
        Ok(results)
    }
}

#[cfg(all(test, feature = "native-io", not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::cache::{RawBlockCache, SingleflightBlockCache};
    use crate::store::{CogStore, fetch_cog_blocks_with_store, open_cog_with_store};

    /// Build a minimal uncompressed tiled TIFF in memory.
    ///
    /// Supports:
    /// - `ifd_offset_override`: place the IFD past 128 KiB to test lazy sparse `NeedRange` fetch.
    /// - `planar_rgba`: 4-band planar RGBA (`ExtraSamples = 2`, unassociated alpha) where tile 0
    ///   has known color + alpha values (half transparent, half opaque).
    /// - `with_mask_ifd`: 1-band uint8 TIFF + internal 1-bit transparency `mask_ifd` (subfile type 4).
    fn build_test_tiff(
        ifd_offset_override: Option<usize>,
        planar_rgba: bool,
        with_mask_ifd: bool,
    ) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"II");
        buf.extend_from_slice(&42u16.to_le_bytes());

        let tw = 16u32;
        let th = 16u32;
        let px = (tw * th) as usize;

        if planar_rgba {
            // 4 planes (R, G, B, A), 1 tile per plane = 4 tiles of 256 bytes each.
            let tile_r = vec![100u8; px];
            let tile_g = vec![150u8; px];
            let tile_b = vec![200u8; px];
            let mut tile_a = vec![255u8; px];
            // Top half transparent (alpha=0), bottom half opaque (alpha=255)
            for p in &mut tile_a[..px / 2] {
                *p = 0;
            }

            let ifd_off = ifd_offset_override.unwrap_or(8);
            buf.extend_from_slice(&(ifd_off as u32).to_le_bytes());
            if buf.len() < ifd_off {
                buf.resize(ifd_off, 0);
            }

            let num_entries = 13u16;
            let extra_start = ifd_off + 2 + (num_entries as usize) * 12 + 4;
            let bps_off = extra_start;
            let offs_off = bps_off + 8; // 4 * u16
            let cnts_off = offs_off + 16; // 4 * u32
            let data_off = cnts_off + 16; // 4 * u32

            let t0 = data_off as u32;
            let t1 = t0 + px as u32;
            let t2 = t1 + px as u32;
            let t3 = t2 + px as u32;

            let entries: [(u16, u16, u32, u32); 13] = [
                (256, 4, 1, tw),              // ImageWidth
                (257, 4, 1, th),              // ImageLength
                (258, 3, 4, bps_off as u32),  // BitsPerSample = [8,8,8,8]
                (259, 3, 1, 1),               // Compression = None
                (262, 3, 1, 2),               // Photometric = RGB
                (277, 3, 1, 4),               // SamplesPerPixel = 4
                (284, 3, 1, 2),               // PlanarConfiguration = Planar
                (322, 4, 1, tw),              // TileWidth
                (323, 4, 1, th),              // TileLength
                (324, 4, 4, offs_off as u32), // TileOffsets
                (325, 4, 4, cnts_off as u32), // TileByteCounts
                (338, 3, 1, 2),               // ExtraSamples = Unassociated Alpha
                (339, 3, 1, 1),               // SampleFormat = UnsignedInt
            ];
            buf.extend_from_slice(&num_entries.to_le_bytes());
            for (tag, ty, cnt, val) in entries {
                buf.extend_from_slice(&tag.to_le_bytes());
                buf.extend_from_slice(&ty.to_le_bytes());
                buf.extend_from_slice(&cnt.to_le_bytes());
                buf.extend_from_slice(&val.to_le_bytes());
            }
            buf.extend_from_slice(&0u32.to_le_bytes()); // next IFD
            for _ in 0..4 {
                buf.extend_from_slice(&8u16.to_le_bytes());
            }
            for o in [t0, t1, t2, t3] {
                buf.extend_from_slice(&o.to_le_bytes());
            }
            for _ in 0..4 {
                buf.extend_from_slice(&(px as u32).to_le_bytes());
            }
            buf.extend_from_slice(&tile_r);
            buf.extend_from_slice(&tile_g);
            buf.extend_from_slice(&tile_b);
            buf.extend_from_slice(&tile_a);
            return buf;
        }

        // Single-band uint8 tiled TIFF, optionally with internal 1-bit mask IFD.
        let tile_data = vec![77u8; px];
        // 1-bit mask: 16x16 = 256 bits = 32 bytes. Top 8 rows = 0x00 (masked), bottom 8 rows = 0xFF (valid).
        let mut mask_data = vec![0xFFu8; px / 8];
        for b in &mut mask_data[..px / 16] {
            *b = 0x00;
        }

        let ifd0_off = ifd_offset_override.unwrap_or(8);
        buf.extend_from_slice(&(ifd0_off as u32).to_le_bytes());
        if buf.len() < ifd0_off {
            buf.resize(ifd0_off, 0);
        }

        let n0 = 11u16;
        let ifd0_end = ifd0_off + 2 + (n0 as usize) * 12 + 4;
        let data0_off = ifd0_end;
        let ifd1_off = if with_mask_ifd {
            data0_off + tile_data.len()
        } else {
            0
        };
        let n1 = 12u16;
        let mask_data_off = ifd1_off + 2 + (n1 as usize) * 12 + 4;

        let entries0: [(u16, u16, u32, u32); 11] = [
            (256, 4, 1, tw),
            (257, 4, 1, th),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (277, 3, 1, 1),
            (284, 3, 1, 1),
            (322, 4, 1, tw),
            (323, 4, 1, th),
            (324, 4, 1, data0_off as u32),
            (325, 4, 1, tile_data.len() as u32),
        ];
        buf.extend_from_slice(&n0.to_le_bytes());
        for (tag, ty, cnt, val) in entries0 {
            buf.extend_from_slice(&tag.to_le_bytes());
            buf.extend_from_slice(&ty.to_le_bytes());
            buf.extend_from_slice(&cnt.to_le_bytes());
            buf.extend_from_slice(&val.to_le_bytes());
        }
        buf.extend_from_slice(&(ifd1_off as u32).to_le_bytes());
        buf.extend_from_slice(&tile_data);

        if with_mask_ifd {
            let entries1: [(u16, u16, u32, u32); 12] = [
                (254, 4, 1, 4), // NewSubfileType = 4 (transparency mask)
                (256, 4, 1, tw),
                (257, 4, 1, th),
                (258, 3, 1, 1), // 1-bit mask
                (259, 3, 1, 1),
                (262, 3, 1, 4), // Photometric = TransparencyMask
                (277, 3, 1, 1),
                (284, 3, 1, 1),
                (322, 4, 1, tw),
                (323, 4, 1, th),
                (324, 4, 1, mask_data_off as u32),
                (325, 4, 1, mask_data.len() as u32),
            ];
            buf.extend_from_slice(&n1.to_le_bytes());
            for (tag, ty, cnt, val) in entries1 {
                buf.extend_from_slice(&tag.to_le_bytes());
                buf.extend_from_slice(&ty.to_le_bytes());
                buf.extend_from_slice(&cnt.to_le_bytes());
                buf.extend_from_slice(&val.to_le_bytes());
            }
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&mask_data);
        }

        buf
    }

    #[tokio::test]
    async fn memory_byte_store_suffix_size_capped_and_coalesced_ranges() {
        let store = Arc::new(MemoryByteStore::new());
        let data: Vec<u8> = (0..200_000u32).map(|i| (i & 0xFF) as u8).collect();
        store.insert("mem://blob.bin", data.clone());
        store.insert("mem://tiny.bin", vec![1u8, 2, 3, 4, 5]);

        // 1. get_suffix when object > suffix_len
        let suf = store.get_suffix("mem://blob.bin", 1024).await.unwrap().unwrap();
        assert_eq!(suf.total_size, Some(200_000));
        assert_eq!(suf.bytes.as_ref(), &data[200_000 - 1024..]);

        // 2. get_suffix when object < suffix_len
        let suf_tiny = store.get_suffix("mem://tiny.bin", 1024).await.unwrap().unwrap();
        assert_eq!(suf_tiny.total_size, Some(5));
        assert_eq!(suf_tiny.bytes.as_ref(), &[1u8, 2, 3, 4, 5]);

        // 3. get_size present & missing
        assert_eq!(store.get_size("mem://blob.bin").await.unwrap(), Some(200_000));
        assert_eq!(store.get_size("mem://missing.bin").await.unwrap(), None);

        // 4. get_bytes_capped enforces limit
        assert_eq!(
            store.get_bytes_capped("mem://tiny.bin", 5).await.unwrap().as_ref(),
            &[1u8, 2, 3, 4, 5]
        );
        assert!(matches!(
            store.get_bytes_capped("mem://tiny.bin", 4).await,
            Err(IoError::ResponseTooLarge { limit: 4, actual: Some(5) })
        ));

        // 5. Coalesced get_ranges merges nearby ranges (gap <= 64 KiB) and keeps distant ones separate
        store.reset_counters();
        let reqs = vec![
            TileByteReq { slot: 10, offset: 100, len: 50 },
            TileByteReq { slot: 20, offset: 200, len: 50 }, // 50 B gap -> coalesced with first
            TileByteReq { slot: 30, offset: 150_000, len: 64 }, // > 64 KiB gap -> separate span
        ];
        let out = store.get_ranges("mem://blob.bin", &reqs, 4).await.unwrap();
        assert_eq!(out.len(), 3);
        assert_eq!(out[0].as_ref(), &data[100..150]);
        assert_eq!(out[1].as_ref(), &data[200..250]);
        assert_eq!(out[2].as_ref(), &data[150_000..150_064]);
        // Only 2 underlying range requests for 3 tiles, and bounded byte amplification!
        assert_eq!(store.requests(), 2);
        assert_eq!(store.bytes_read(), (250 - 100) + 64);
    }

    #[tokio::test]
    async fn open_cog_with_store_one_rtt_and_sparse_trailing_ifd() {
        let store = MemoryByteStore::new();

        // 1. Standard COG (IFD at offset 8): opens in exactly 1 RTT
        let cog_bytes = build_test_tiff(None, false, false);
        store.insert("mem://cog.tif", cog_bytes);
        let opened = open_cog_with_store(&store, "mem://cog.tif", 1).await.unwrap();
        assert_eq!(store.requests(), 1);
        assert_eq!(opened.index.ifds[0].width, 16);
        assert_eq!(opened.index.ifds[0].height, 16);

        // 2. Non-COG TIFF with IFD past 128 KiB: 1st speculative 128 KiB read + 1 lazy NeedRange seek = 2 RTTs
        store.reset_counters();
        let trailing_bytes = build_test_tiff(Some(200 * 1024), false, false);
        store.insert("mem://trailing.tif", trailing_bytes);
        let opened_trailing = open_cog_with_store(&store, "mem://trailing.tif", 2).await.unwrap();
        assert_eq!(store.requests(), 2);
        assert_eq!(opened_trailing.index.ifds[0].width, 16);
    }

    #[tokio::test]
    async fn masked_and_planar_alpha_decode_parity_with_cog_store() {
        let mem_store = MemoryByteStore::new();
        let cog_store = CogStore::new(4 * 1024 * 1024);
        let cache = Arc::new(SingleflightBlockCache::new(4 * 1024 * 1024));
        let raw_cache = Arc::new(RawBlockCache::new(2 * 1024 * 1024));

        // A. Internal 1-bit mask_ifd parity
        let masked_bytes = build_test_tiff(None, false, true);
        let masked_path = std::env::temp_dir().join(format!(
            "byte_store_masked_parity_{}.tif",
            std::process::id()
        ));
        std::fs::write(&masked_path, &masked_bytes).unwrap();
        mem_store.insert("mem://masked.tif", masked_bytes);

        let cog_local = cog_store
            .open_uri(masked_path.to_str().unwrap())
            .await
            .unwrap();
        let cog_mem = open_cog_with_store(&mem_store, "mem://masked.tif", 10)
            .await
            .unwrap();

        let local_tiles = cog_store
            .get_blocks(&cog_local, 0, &[Some(0)])
            .await
            .unwrap();
        let mem_tiles = fetch_cog_blocks_with_store::<_, true>(
            &mem_store,
            &cache,
            Some(&raw_cache),
            &cog_mem,
            0,
            &[0],
            4,
        )
        .await
        .unwrap();

        let lb = local_tiles[0].as_ref().unwrap().bands[0].data.as_f32_slice().unwrap();
        let mb = mem_tiles[0].as_ref().unwrap().bands[0].data.as_f32_slice().unwrap();
        assert_eq!(lb.len(), mb.len());
        // Top half NaN (masked), bottom half 77.0 (valid)
        for i in 0..128 {
            assert!(lb[i].is_nan() && mb[i].is_nan(), "pixel {i} should be masked");
        }
        for i in 128..256 {
            assert_eq!(lb[i], 77.0);
            assert_eq!(mb[i], 77.0);
        }
        let _ = std::fs::remove_file(&masked_path);

        // B. Planar RGBA alpha-plane parity
        let planar_bytes = build_test_tiff(None, true, false);
        let planar_path = std::env::temp_dir().join(format!(
            "byte_store_planar_parity_{}.tif",
            std::process::id()
        ));
        std::fs::write(&planar_path, &planar_bytes).unwrap();
        mem_store.insert("mem://planar.tif", planar_bytes);

        let cog_local_p = cog_store
            .open_uri(planar_path.to_str().unwrap())
            .await
            .unwrap();
        let cog_mem_p = open_cog_with_store(&mem_store, "mem://planar.tif", 11)
            .await
            .unwrap();

        let local_p = cog_store
            .get_blocks(&cog_local_p, 0, &[Some(0)])
            .await
            .unwrap();
        let mem_p = fetch_cog_blocks_with_store::<_, true>(
            &mem_store,
            &cache,
            Some(&raw_cache),
            &cog_mem_p,
            0,
            &[0],
            4,
        )
        .await
        .unwrap();

        let lbp = local_p[0].as_ref().unwrap().bands[0].data.as_f32_slice().unwrap();
        let mbp = mem_p[0].as_ref().unwrap().bands[0].data.as_f32_slice().unwrap();
        assert_eq!(lbp.len(), mbp.len());
        for i in 0..128 {
            assert!(lbp[i].is_nan() && mbp[i].is_nan(), "planar pixel {i} should be masked by alpha=0");
        }
        for i in 128..256 {
            assert_eq!(lbp[i], 100.0);
            assert_eq!(mbp[i], 100.0);
        }
        let _ = std::fs::remove_file(&planar_path);
    }

    fn is_not_found_error(err: &IoError) -> bool {
        match err.root() {
            IoError::HttpStatus { status: 404, .. } => true,
            IoError::Fs(io_err) => io_err.kind() == std::io::ErrorKind::NotFound,
            _ => false,
        }
    }

    fn is_too_large_error(err: &IoError) -> bool {
        matches!(err.root(), IoError::ResponseTooLarge { .. })
    }

    /// Reusable `ByteStore` contract conformance suite (#1021).
    ///
    /// Exercises size/head, range reads (start, middle, end, clamped past EOF, zero-length),
    /// suffix reads, capped full reads, coalesced multi-range reads, missing-URI handling,
    /// and `store_id()` invariants against any `ByteStore` implementation.
    async fn assert_byte_store_conformance<S: ByteStore>(
        store: &S,
        uri: &str,
        expected: &[u8],
        missing_uri: &str,
    ) {
        assert!(
            expected.len() >= 64,
            "conformance fixture must be at least 64 bytes"
        );
        let total = expected.len() as u64;

        // 1. store_id() is non-zero and preserved across Clone
        let id = store.store_id();
        assert_ne!(id, 0, "ByteStore::store_id() must be non-zero");
        assert_eq!(
            store.clone().store_id(),
            id,
            "ByteStore::store_id() must be preserved across Clone"
        );

        // 2. get_size / head matches expected length
        assert_eq!(
            store.get_size(uri).await.unwrap(),
            Some(total),
            "get_size() must match expected payload length"
        );

        // 3. get_range: start, middle, end, clamped past EOF, past-EOF empty, zero-length
        let start = store.get_range(uri, 0, 16).await.unwrap();
        assert_eq!(start.bytes.as_ref(), &expected[..16]);

        let mid_off = (expected.len() / 2) as u64;
        let mid = store.get_range(uri, mid_off, 32).await.unwrap();
        assert_eq!(
            mid.bytes.as_ref(),
            &expected[mid_off as usize..mid_off as usize + 32]
        );

        let end_off = total - 16;
        let end = store.get_range(uri, end_off, 16).await.unwrap();
        assert_eq!(end.bytes.as_ref(), &expected[expected.len() - 16..]);

        let clamped_off = total - 8;
        let clamped = store.get_range(uri, clamped_off, 64).await.unwrap();
        assert_eq!(clamped.bytes.as_ref(), &expected[expected.len() - 8..]);

        let past_eof = store.get_range(uri, total + 128, 16).await.unwrap();
        assert!(
            past_eof.bytes.is_empty(),
            "get_range starting past EOF must return empty bytes"
        );

        let zero_len = store.get_range(uri, 10, 0).await.unwrap();
        assert!(
            zero_len.bytes.is_empty(),
            "zero-length get_range must return empty bytes"
        );

        // 4. get_suffix (when supported by backend)
        if let Some(suf) = store.get_suffix(uri, 24).await.unwrap() {
            assert_eq!(suf.total_size, Some(total));
            assert_eq!(suf.bytes.as_ref(), &expected[expected.len() - 24..]);
        }
        if let Some(suf_all) = store.get_suffix(uri, total + 64).await.unwrap() {
            assert_eq!(suf_all.total_size, Some(total));
            assert_eq!(suf_all.bytes.as_ref(), expected);
        }

        // 5. get_bytes_capped full read + cap enforcement
        let full = store.get_bytes_capped(uri, expected.len()).await.unwrap();
        assert_eq!(full.as_ref(), expected);
        let too_small = store.get_bytes_capped(uri, expected.len() - 1).await;
        assert!(
            too_small.as_ref().is_err_and(is_too_large_error),
            "expected ResponseTooLarge/limit error when max_bytes < payload length, got {too_small:?}"
        );

        // 6. get_ranges preserves input order and slices accurately
        let reqs = [
            TileByteReq {
                slot: 0,
                offset: total - 12,
                len: 12,
            },
            TileByteReq {
                slot: 1,
                offset: 0,
                len: 10,
            },
            TileByteReq {
                slot: 2,
                offset: mid_off,
                len: 18,
            },
        ];
        let batch = store.get_ranges(uri, &reqs, 2).await.unwrap();
        assert_eq!(batch.len(), 3);
        assert_eq!(batch[0].as_ref(), &expected[expected.len() - 12..]);
        assert_eq!(batch[1].as_ref(), &expected[..10]);
        assert_eq!(
            batch[2].as_ref(),
            &expected[mid_off as usize..mid_off as usize + 18]
        );

        // 7. Missing URI returns NotFound (404 or fs::ErrorKind::NotFound)
        let missing_range = store.get_range(missing_uri, 0, 16).await;
        assert!(
            missing_range.as_ref().is_err_and(is_not_found_error),
            "expected NotFound for missing URI get_range, got {missing_range:?}"
        );
        let missing_full = store.get_bytes_capped(missing_uri, 1024).await;
        assert!(
            missing_full.as_ref().is_err_and(is_not_found_error),
            "expected NotFound for missing URI get_bytes_capped, got {missing_full:?}"
        );
        assert_eq!(
            store.get_size(missing_uri).await.unwrap(),
            None,
            "get_size(missing) must return Ok(None) across all ByteStore backends"
        );
    }

    #[tokio::test]
    async fn byte_store_conformance_memory_byte_store() {
        let store1 = MemoryByteStore::new();
        let store2 = MemoryByteStore::new();
        assert_ne!(
            store1.store_id(),
            store2.store_id(),
            "distinct MemoryByteStore instances must have distinct store_id()"
        );

        let payload: Vec<u8> = (0..4096u32).map(|i| ((i * 31 + 7) & 0xFF) as u8).collect();
        store1.insert("mem://conformance/blob.bin", payload.clone());

        assert_byte_store_conformance(
            &store1,
            "mem://conformance/blob.bin",
            &payload,
            "mem://conformance/does_not_exist.bin",
        )
        .await;
    }

    #[tokio::test]
    async fn byte_store_conformance_cog_store_local_file() {
        let store1 = CogStore::new(4 * 1024 * 1024);
        let store2 = CogStore::new(4 * 1024 * 1024);
        assert_ne!(
            store1.store_id(),
            store2.store_id(),
            "distinct CogStore instances must have distinct store_id()"
        );
        let mem = MemoryByteStore::new();
        assert_ne!(
            store1.store_id(),
            mem.store_id(),
            "CogStore and MemoryByteStore store_id() spaces must be disjoint"
        );

        let payload: Vec<u8> = (0..4096u32).map(|i| ((i * 17 + 3) & 0xFF) as u8).collect();
        let tmp_path = std::env::temp_dir().join(format!(
            "cogzilla_byte_store_conformance_{}.bin",
            std::process::id()
        ));
        let missing_path = std::env::temp_dir().join(format!(
            "cogzilla_byte_store_conformance_missing_{}.bin",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&missing_path);
        std::fs::write(&tmp_path, &payload).unwrap();

        assert_byte_store_conformance(
            &store1,
            tmp_path.to_str().unwrap(),
            &payload,
            missing_path.to_str().unwrap(),
        )
        .await;

        let _ = std::fs::remove_file(&tmp_path);
    }

    #[test]
    fn explicit_suffix_range_and_validator_matching_1401() {
        assert_eq!(explicit_suffix_range(0, 64), None);
        assert_eq!(explicit_suffix_range(1000, 0), None);
        assert_eq!(explicit_suffix_range(1000, 64), Some((936, 999)));
        assert_eq!(explicit_suffix_range(32, 64), Some((0, 31)));

        let known = KnownObjectSize {
            size: 1000,
            etag: Some("\"v1\"".into()),
            last_modified: Some("Mon, 01 Jan 2026 00:00:00 GMT".into()),
        };
        // Exact match with exposed Content-Range and matching ETag.
        assert!(known_size_response_matches(
            &known,
            64,
            64,
            Some(1000),
            Some("\"v1\""),
            None
        ));
        // CORS-hidden Content-Range (None) still accepted when length + validator match.
        assert!(known_size_response_matches(&known, 64, 64, None, None, None));
        // Mismatched byte length, resized Content-Range, or changed ETag/Last-Modified triggers fallback.
        assert!(!known_size_response_matches(&known, 64, 63, Some(1000), Some("\"v1\""), None));
        assert!(!known_size_response_matches(&known, 64, 64, Some(2000), Some("\"v1\""), None));
        assert!(!known_size_response_matches(&known, 64, 64, Some(1000), Some("\"v2\""), None));
        assert!(!known_size_response_matches(
            &known,
            64,
            64,
            Some(1000),
            None,
            Some("Tue, 02 Jan 2026 00:00:00 GMT")
        ));
    }

    #[test]
    fn ignored_range_200_cap_bounds_small_and_large_requests_1383() {
        assert_eq!(ignored_range_200_cap(0), DEFAULT_MAX_IGNORED_RANGE_200_BYTES);
        assert_eq!(ignored_range_200_cap(128 * 1024), DEFAULT_MAX_IGNORED_RANGE_200_BYTES);
        assert_eq!(ignored_range_200_cap(8 * 1024 * 1024), 8 * 1024 * 1024);
        assert_eq!(ignored_range_200_cap(u64::MAX), HARD_MAX_IGNORED_RANGE_200_BYTES);
    }

    #[derive(Clone)]
    struct MockRangeStore {
        resp: RangeResponse,
    }

    impl ByteStore for MockRangeStore {
        async fn get_range(
            &self,
            _uri: &str,
            _offset: u64,
            _len: u64,
        ) -> Result<RangeResponse, IoError> {
            Ok(self.resp.clone())
        }

        async fn get_suffix(
            &self,
            _uri: &str,
            _suffix_len: u64,
        ) -> Result<Option<RangeResponse>, IoError> {
            Ok(None)
        }

        async fn get_size(&self, _uri: &str) -> Result<Option<u64>, IoError> {
            Ok(self.resp.total_size)
        }

        async fn get_bytes_capped(&self, _uri: &str, _max_bytes: usize) -> Result<Bytes, IoError> {
            Ok(self.resp.bytes.clone())
        }
    }

    #[tokio::test]
    async fn get_ranges_rejects_known_total_truncation_and_honors_eof_1685() {
        let val = RemoteValidator {
            etag: Some("\"v1\"".into()),
            last_modified: None,
        };
        let reqs = [
            TileByteReq { slot: 0, offset: 4, len: 4 },
            TileByteReq { slot: 1, offset: 10, len: 4 }, // overlaps EOF at 12 (expects 2)
            TileByteReq { slot: 2, offset: 16, len: 4 }, // wholly past EOF (expects 0)
        ];

        // 1. Known total_size=12, full span 4..12 (8 bytes) returned -> exact slices + EOF clip + empty.
        let ok_store = MockRangeStore {
            resp: RangeResponse {
                bytes: Bytes::from_static(b"456789ab"),
                etag: Some("\"v1\"".into()),
                last_modified: None,
                total_size: Some(12),
            },
        };
        for out in [
            ok_store.get_ranges("https://ex/a", &reqs, 2).await.unwrap(),
            ok_store
                .get_ranges_validated("https://ex/a", &reqs, 2, Some(&val))
                .await
                .unwrap(),
        ] {
            assert_eq!(out[0].as_ref(), b"4567");
            assert_eq!(out[1].as_ref(), b"ab");
            assert!(out[2].is_empty());
        }

        // 2. Known total_size=12, truncated to 2 bytes -> retryable Transport error on both paths.
        let trunc_store = MockRangeStore {
            resp: RangeResponse {
                bytes: Bytes::from_static(b"45"),
                etag: Some("\"v1\"".into()),
                last_modified: None,
                total_size: Some(12),
            },
        };
        let err = trunc_store
            .get_ranges("https://user:pass@ex/a?sig=secret", &reqs[..1], 2)
            .await
            .unwrap_err();
        assert!(matches!(err, IoError::Transport(_)));
        assert!(
            !err.to_string().contains("secret") && !err.to_string().contains("pass"),
            "truncation error must redact credentials/query: {err}"
        );
        assert!(matches!(
            trunc_store
                .get_ranges_validated("https://ex/a", &reqs[..1], 2, Some(&val))
                .await,
            Err(IoError::Transport(_))
        ));

        // 3. Unknown total_size=None with full coverage -> exact slices on both paths (#1677).
        let unknown_full_reqs = [
            TileByteReq { slot: 0, offset: 4, len: 4 },
            TileByteReq { slot: 1, offset: 10, len: 4 },
        ];
        let unknown_ok_store = MockRangeStore {
            resp: RangeResponse {
                bytes: Bytes::from_static(b"456789abcd"),
                etag: Some("\"v1\"".into()),
                last_modified: None,
                total_size: None,
            },
        };
        for out in [
            unknown_ok_store
                .get_ranges("https://ex/a", &unknown_full_reqs, 2)
                .await
                .unwrap(),
            unknown_ok_store
                .get_ranges_validated("https://ex/a", &unknown_full_reqs, 2, Some(&val))
                .await
                .unwrap(),
        ] {
            assert_eq!(out[0].as_ref(), b"4567");
            assert_eq!(out[1].as_ref(), b"abcd");
        }

        // 4. Unknown total_size=None with short/truncated span -> retryable Transport error on
        //    both paths instead of leniently returning truncated or empty bytes (#1677).
        let unknown_short_store = MockRangeStore {
            resp: RangeResponse {
                bytes: Bytes::from_static(b"45"),
                etag: Some("\"v1\"".into()),
                last_modified: None,
                total_size: None,
            },
        };
        let err = unknown_short_store
            .get_ranges("https://user:pass@ex/a?sig=secret", &reqs[..1], 2)
            .await
            .unwrap_err();
        assert!(matches!(err, IoError::Transport(_)));
        assert!(
            !err.to_string().contains("secret") && !err.to_string().contains("pass"),
            "unknown-total truncation error must redact credentials/query: {err}"
        );
        assert!(matches!(
            unknown_short_store
                .get_ranges_validated("https://ex/a", &reqs[..1], 2, Some(&val))
                .await,
            Err(IoError::Transport(_))
        ));
        // Second item completely past the returned span also fails with Transport (not empty Ok).
        let unknown_partial_span_store = MockRangeStore {
            resp: RangeResponse {
                bytes: Bytes::from_static(b"4567"),
                etag: Some("\"v1\"".into()),
                last_modified: None,
                total_size: None,
            },
        };
        assert!(matches!(
            unknown_partial_span_store
                .get_ranges("https://ex/a", &unknown_full_reqs, 2)
                .await,
            Err(IoError::Transport(_))
        ));
        assert!(matches!(
            unknown_partial_span_store
                .get_ranges_validated("https://ex/a", &unknown_full_reqs, 2, Some(&val))
                .await,
            Err(IoError::Transport(_))
        ));
    }
}
