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
use futures_util::future::Either;
use futures_util::stream::{self, StreamExt};

use crate::backend::{
    CoalescedSpan, IoError, RangeResponse, RemoteValidator, TileByteReq, coalesce_ranges,
};

/// Expands to the listed [`ByteStore`] methods, each forwarding to `self.$inner()`. `properties`
/// covers the synchronous getters except `store_id`. `unpinned` instead routes the range methods
/// that take no validator to this store's own validated ones.
macro_rules! forward_byte_store {
    ($inner:ident; $($method:ident),+ $(,)?) => {
        $($crate::byte_store::forward_byte_store!(@ $inner $method);)+
    };
    (@ $inner:ident get_range) => {
        fn get_range(
            &self,
            uri: &str,
            offset: u64,
            len: u64,
        ) -> impl std::future::Future<Output = Result<$crate::RangeResponse, $crate::IoError>> + $crate::byte_store::MaybeSend {
            self.$inner().get_range(uri, offset, len)
        }
    };
    (@ $inner:ident get_range_validated) => {
        fn get_range_validated(
            &self,
            uri: &str,
            offset: u64,
            len: u64,
            validator: Option<&$crate::RemoteValidator>,
        ) -> impl std::future::Future<Output = Result<$crate::RangeResponse, $crate::IoError>> + $crate::byte_store::MaybeSend {
            self.$inner().get_range_validated(uri, offset, len, validator)
        }
    };
    (@ $inner:ident get_byte_range) => {
        fn get_byte_range(
            &self,
            uri: &str,
            range: $crate::ByteRange,
        ) -> impl std::future::Future<Output = Result<$crate::RangeResponse, $crate::IoError>> + $crate::byte_store::MaybeSend {
            self.$inner().get_byte_range(uri, range)
        }
    };
    (@ $inner:ident get_byte_range_validated) => {
        fn get_byte_range_validated(
            &self,
            uri: &str,
            range: $crate::ByteRange,
            validator: Option<&$crate::RemoteValidator>,
        ) -> impl std::future::Future<Output = Result<$crate::RangeResponse, $crate::IoError>> + $crate::byte_store::MaybeSend {
            self.$inner().get_byte_range_validated(uri, range, validator)
        }
    };
    (@ $inner:ident get_suffix) => {
        fn get_suffix(
            &self,
            uri: &str,
            suffix_len: u64,
        ) -> impl std::future::Future<Output = Result<Option<$crate::RangeResponse>, $crate::IoError>> + $crate::byte_store::MaybeSend {
            self.$inner().get_suffix(uri, suffix_len)
        }
    };
    (@ $inner:ident get_size) => {
        fn get_size(
            &self,
            uri: &str,
        ) -> impl std::future::Future<Output = Result<Option<u64>, $crate::IoError>> + $crate::byte_store::MaybeSend {
            self.$inner().get_size(uri)
        }
    };
    (@ $inner:ident get_ranges) => {
        fn get_ranges(
            &self,
            uri: &str,
            reqs: &[$crate::TileByteReq],
            max_concurrency: usize,
        ) -> impl std::future::Future<Output = Result<Vec<$crate::Bytes>, $crate::IoError>> + $crate::byte_store::MaybeSend {
            self.$inner().get_ranges(uri, reqs, max_concurrency)
        }
    };
    (@ $inner:ident get_ranges_validated) => {
        fn get_ranges_validated(
            &self,
            uri: &str,
            reqs: &[$crate::TileByteReq],
            max_concurrency: usize,
            validator: Option<&$crate::RemoteValidator>,
        ) -> impl std::future::Future<Output = Result<Vec<$crate::Bytes>, $crate::IoError>> + $crate::byte_store::MaybeSend {
            self.$inner().get_ranges_validated(uri, reqs, max_concurrency, validator)
        }
    };
    (@ $inner:ident get_bytes_capped) => {
        fn get_bytes_capped(
            &self,
            uri: &str,
            max_bytes: usize,
        ) -> impl std::future::Future<Output = Result<$crate::Bytes, $crate::IoError>> + $crate::byte_store::MaybeSend {
            self.$inner().get_bytes_capped(uri, max_bytes)
        }
    };
    (@ $inner:ident list_prefix) => {
        fn list_prefix(
            &self,
            uri_prefix: &str,
            max_keys: usize,
        ) -> impl std::future::Future<Output = Result<Vec<String>, $crate::IoError>> + $crate::byte_store::MaybeSend {
            self.$inner().list_prefix(uri_prefix, max_keys)
        }
    };
    (@ $inner:ident head_validator) => {
        fn head_validator(
            &self,
            uri: &str,
        ) -> impl std::future::Future<Output = Option<String>> + $crate::byte_store::MaybeSend {
            self.$inner().head_validator(uri)
        }
    };
    (@ $inner:ident head_validator_probe) => {
        fn head_validator_probe(
            &self,
            uri: &str,
        ) -> impl std::future::Future<Output = Result<$crate::HeadProbe, $crate::IoError>> + $crate::byte_store::MaybeSend {
            self.$inner().head_validator_probe(uri)
        }
    };
    (@ $inner:ident get_object_conditional) => {
        fn get_object_conditional(
            &self,
            uri: &str,
            max_bytes: usize,
            validator: Option<&$crate::RemoteValidator>,
        ) -> impl std::future::Future<Output = Result<$crate::ConditionalBytes, $crate::IoError>> + $crate::byte_store::MaybeSend {
            self.$inner().get_object_conditional(uri, max_bytes, validator)
        }
    };
    (@ $inner:ident is_unchanged) => {
        fn is_unchanged(
            &self,
            uri: &str,
            validator: &$crate::RemoteValidator,
        ) -> impl std::future::Future<Output = bool> + $crate::byte_store::MaybeSend {
            self.$inner().is_unchanged(uri, validator)
        }
    };
    (@ $inner:ident unpinned) => {
        fn get_range(
            &self,
            uri: &str,
            offset: u64,
            len: u64,
        ) -> impl std::future::Future<Output = Result<$crate::RangeResponse, $crate::IoError>> + $crate::byte_store::MaybeSend {
            self.get_range_validated(uri, offset, len, None)
        }
        fn get_ranges(
            &self,
            uri: &str,
            reqs: &[$crate::TileByteReq],
            max_concurrency: usize,
        ) -> impl std::future::Future<Output = Result<Vec<$crate::Bytes>, $crate::IoError>> + $crate::byte_store::MaybeSend {
            self.get_ranges_validated(uri, reqs, max_concurrency, None)
        }
    };
    (@ $inner:ident properties) => {
        fn decode_working_memory(
            &self,
        ) -> Option<&std::sync::Arc<cogzilla_rt::WorkingMemoryBudget>> {
            self.$inner().decode_working_memory()
        }
        fn provider_mount_id(&self, uri: &str) -> Option<u64> {
            self.$inner().provider_mount_id(uri)
        }
        fn remote_cache_ttl(&self) -> std::time::Duration {
            self.$inner().remote_cache_ttl()
        }
        fn max_open_uris(&self) -> usize {
            self.$inner().max_open_uris()
        }
        fn is_local_fs(&self) -> bool {
            self.$inner().is_local_fs()
        }
        fn handles_custom_uri(&self, uri: &str) -> bool {
            self.$inner().handles_custom_uri(uri)
        }
    };
}
pub(crate) use forward_byte_store;

pub(crate) fn checked_range_end(offset: u64, len: u64) -> Result<u64, IoError> {
    offset
        .checked_add(len)
        .ok_or_else(|| IoError::InvalidUri(format!("byte range {offset}+{len} overflows u64")))
}

pub(crate) fn validate_ranges(reqs: &[TileByteReq]) -> Result<(), IoError> {
    for req in reqs {
        checked_range_end(req.offset, u64::from(req.len))?;
    }
    Ok(())
}

/// Return the requested byte range, clamped to the end of the buffer.
pub fn slice_bytes_range(bytes: &Bytes, offset: u64, len: u64) -> Bytes {
    let total = bytes.len() as u64;
    let start = offset.min(total) as usize;
    let end = offset.saturating_add(len).min(total) as usize;
    bytes.slice(start..end)
}

/// Return up to the last `suffix_len` bytes of the buffer.
pub fn slice_bytes_suffix(bytes: &Bytes, suffix_len: u64) -> Bytes {
    let len = suffix_len.min(bytes.len() as u64) as usize;
    bytes.slice(bytes.len() - len..)
}

/// Return the buffer if its length is at most `max_bytes`.
pub fn check_bytes_capped(bytes: Bytes, max_bytes: usize) -> Result<Bytes, IoError> {
    if bytes.len() > max_bytes {
        return Err(IoError::ResponseTooLarge {
            limit: max_bytes,
            actual: Some(bytes.len() as u64),
        });
    }
    Ok(bytes)
}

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
    let rel_start = usize::try_from(item.offset.saturating_sub(span_start)).unwrap_or(usize::MAX);
    let expected_len = match resp.total_size {
        Some(total) => usize::try_from(u64::from(item.len).min(total.saturating_sub(item.offset)))
            .unwrap_or(usize::MAX),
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

pub use cogzilla_rt::{MaybeSend, MaybeSync};

/// Result of a typed freshness `HEAD` probe (`#3400`).
///
/// Distinguishes confirmed absence (`404`/`410`) from unsupported `HEAD` (`405`/`501`, or `2xx`
/// with no validator headers) so callers like Zarr warm validation never mistake an unsupported
/// `HEAD` for a confirmed-absent `zarr.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HeadProbe {
    /// Origin returned a freshness validator string.
    Found(String),
    /// Origin explicitly confirmed the object does not exist (`404`/`410`).
    Absent,
    /// Origin does not support `HEAD` or returned no usable validator headers.
    Unsupported,
}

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
    /// Host budget for transient format decoding.
    fn decode_working_memory(&self) -> Option<&Arc<cogzilla_rt::WorkingMemoryBudget>> {
        None
    }

    /// Fetch `[offset .. offset + len)` from `uri`, clipping at EOF.
    /// Implementations must return [`IoError::InvalidUri`] if the exclusive end overflows `u64`.
    ///
    /// Prefer [`ByteStore::get_byte_range`] with [`crate::ByteRange`] to avoid mixing up
    /// `(offset, len)` with half-open `[start, end)` bounds.
    fn get_range(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
    ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend;

    /// Fetch a typed half-open [`crate::ByteRange`] (`[range.start, range.end)`) from `uri`.
    ///
    /// Rejects reversed ranges (`range.start > range.end`) with [`IoError::InvalidUri`]
    /// (consistent with `ZarrStore::get_range`), while preserving valid empty ranges
    /// (`range.start == range.end`). Converts valid ranges via [`crate::ByteRange::to_offset_len`],
    /// preventing `(offset, len)` vs `[start, end)` mistakes.
    fn get_byte_range(
        &self,
        uri: &str,
        range: crate::ByteRange,
    ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
        async move {
            if range.start > range.end {
                return Err(IoError::InvalidUri(format!(
                    "invalid reversed byte range {}..{} for {uri}",
                    range.start, range.end
                )));
            }
            let (offset, len) = range.to_offset_len();
            self.get_range(uri, offset, len).await
        }
    }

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

    /// Validator-aware typed [`crate::ByteRange`] fetch, rejecting reversed ranges
    /// (`range.start > range.end`) with [`IoError::InvalidUri`] and delegating valid ranges to
    /// [`ByteStore::get_range_validated`] via [`crate::ByteRange::to_offset_len`].
    fn get_byte_range_validated(
        &self,
        uri: &str,
        range: crate::ByteRange,
        validator: Option<&RemoteValidator>,
    ) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend {
        async move {
            if range.start > range.end {
                return Err(IoError::InvalidUri(format!(
                    "invalid reversed byte range {}..{} for {uri}",
                    range.start, range.end
                )));
            }
            let (offset, len) = range.to_offset_len();
            self.get_range_validated(uri, offset, len, validator).await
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
    fn get_size(&self, uri: &str)
    -> impl Future<Output = Result<Option<u64>, IoError>> + MaybeSend;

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
            (DEFAULT_RANGE_GAP_BYTES, DEFAULT_RANGE_MAX_SPAN_BYTES),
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
            let limits = (DEFAULT_RANGE_GAP_BYTES, DEFAULT_RANGE_MAX_SPAN_BYTES);
            fetch_coalesced_ranges(store, uri_owned, indexed, limits, concurrency, val_owned).await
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

    /// Cheap freshness validator probe (`ETag` / `Last-Modified` via HEAD); `None` if unsupported.
    fn head_validator(&self, _uri: &str) -> impl Future<Output = Option<String>> + MaybeSend {
        async { None }
    }

    /// Typed freshness validator probe distinguishing confirmed absence (`HeadProbe::Absent`),
    /// unsupported `HEAD` (`HeadProbe::Unsupported`), and transport/HTTP errors (`Err(...)`)
    /// (#3400).
    fn head_validator_probe(
        &self,
        uri: &str,
    ) -> impl Future<Output = Result<HeadProbe, IoError>> + MaybeSend {
        let fut = self.head_validator(uri);
        async move {
            Ok(match fut.await {
                Some(v) => HeadProbe::Found(v),
                None => HeadProbe::Unsupported,
            })
        }
    }

    /// Monotonic provider/mount generation for `uri`, when routed through a mounted scheme or
    /// fallback provider (#3400). Derived caches (PMTiles, Zarr) include this in their lookup
    /// keys so scheme remounts never serve stale dataset hierarchies.
    fn provider_mount_id(&self, _uri: &str) -> Option<u64> {
        None
    }

    /// Read a whole object (`<= max_bytes`), unless the copy that had `validator` is still current.
    fn get_object_conditional(
        &self,
        uri: &str,
        max_bytes: usize,
        _validator: Option<&RemoteValidator>,
    ) -> impl Future<Output = Result<crate::ConditionalBytes, IoError>> + MaybeSend {
        let fut = self.get_bytes_capped(uri, max_bytes);
        async move {
            Ok(crate::ConditionalBytes::Modified {
                bytes: fut.await?,
                validator: None,
            })
        }
    }

    /// Whether the origin confirms that `uri` still has `validator`.
    fn is_unchanged(
        &self,
        _uri: &str,
        _validator: &RemoteValidator,
    ) -> impl Future<Output = bool> + MaybeSend {
        async { false }
    }

    /// Remote metadata cache TTL (`Duration::ZERO` disables TTL short-circuiting).
    fn remote_cache_ttl(&self) -> std::time::Duration {
        std::time::Duration::ZERO
    }

    /// Maximum cached open hierarchies a consumer should keep for this store.
    fn max_open_uris(&self) -> usize {
        1024
    }

    /// Whether non-remote URIs should resolve against the local OS filesystem.
    fn is_local_fs(&self) -> bool {
        false
    }

    /// Whether this store handles `uri` through a registered custom scheme or fallback backend
    /// (rather than local filesystem paths).
    fn handles_custom_uri(&self, _uri: &str) -> bool {
        false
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

pub(crate) fn index_tile_reqs(reqs: &[TileByteReq]) -> Vec<TileByteReq> {
    reqs.iter()
        .enumerate()
        .map(|(idx, r)| TileByteReq {
            slot: idx,
            offset: r.offset,
            len: r.len,
        })
        .collect()
}

/// `get_range`, or `get_range_validated` when `validator` is set: a store may implement the two
/// differently.
pub(crate) fn get_range_pinned<'a, S: ByteStore>(
    store: &'a S,
    uri: &'a str,
    offset: u64,
    len: u64,
    validator: Option<&'a RemoteValidator>,
) -> impl Future<Output = Result<RangeResponse, IoError>> + MaybeSend + 'a {
    match validator {
        Some(_) => Either::Left(store.get_range_validated(uri, offset, len, validator)),
        None => Either::Right(store.get_range(uri, offset, len)),
    }
}

/// Fetch `indexed` (slots `0..n`) as spans merged under `(gap_threshold, max_span_bytes)`.
pub(crate) async fn fetch_coalesced_ranges<S: ByteStore>(
    store: S,
    uri_owned: String,
    indexed: Vec<TileByteReq>,
    (gap_threshold, max_span_bytes): (u64, u64),
    concurrency: usize,
    validator: Option<RemoteValidator>,
) -> Result<Vec<Bytes>, IoError> {
    validate_ranges(&indexed)?;
    let count = indexed.len();
    if count == 0 {
        return Ok(Vec::new());
    }
    let spans = coalesce_ranges(indexed, gap_threshold, max_span_bytes);
    let mut results: Vec<Bytes> = vec![Bytes::new(); count];
    let mut fetches = stream::iter(spans.into_iter().map(|span| {
        let s = store.clone();
        let u = uri_owned.clone();
        let v = validator.clone();
        async move {
            let len = span.end.saturating_sub(span.start);
            let resp = get_range_pinned(&s, &u, span.start, len, v.as_ref()).await?;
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
    forward_byte_store!(
        as_ref;
        get_range, get_byte_range, get_range_validated, get_byte_range_validated, get_suffix,
        get_size, get_ranges, get_ranges_validated, get_bytes_capped, list_prefix, head_validator,
        head_validator_probe, get_object_conditional, is_unchanged, properties,
    );

    fn store_id(&self) -> u64 {
        self.as_ref().store_id()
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
            checked_range_end(offset, len)?;
            store.requests.fetch_add(1, Ordering::Relaxed);
            let obj = store.lookup_or_404(&uri_owned)?;
            let data = obj.bytes;
            let total = data.len() as u64;
            let slice = slice_bytes_range(&data, offset, len);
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
            let slice = slice_bytes_suffix(&data, suffix_len);
            store
                .bytes_read
                .fetch_add(slice.len() as u64, Ordering::Relaxed);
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
            let data = check_bytes_capped(obj.bytes, max_bytes)?;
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
            src.fetch_range_with_meta(offset, checked_range_end(offset, len)?, None)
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
            src.fetch_range_with_meta(offset, checked_range_end(offset, len)?, val.as_ref())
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

#[cfg(target_arch = "wasm32")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum BrowserRangeMode {
    Strict,
    SuffixFastPath,
    SuffixFallback,
}

#[cfg(target_arch = "wasm32")]
struct BrowserRangeFetch<'a> {
    uri: &'a str,
    redacted_url: &'a str,
    range_hdr: &'a str,
    cap: usize,
    validator: Option<&'a RemoteValidator>,
    signal: Option<&'a wasm_bindgen::JsValue>,
}

#[cfg(target_arch = "wasm32")]
enum BrowserRangeOutcome {
    Partial {
        bytes: Bytes,
        hdrs: BrowserResponseHeaders,
        total: Option<u64>,
    },
    Full(RangeResponse),
    Unsatisfiable,
}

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
    known_sizes:
        std::rc::Rc<std::cell::RefCell<rustc_hash::FxHashMap<String, (u64, KnownObjectSize)>>>,
    size_epoch: std::rc::Rc<std::cell::Cell<u64>>,
    min_size_epoch: std::rc::Rc<std::cell::Cell<u64>>,
    telemetry: std::rc::Rc<std::cell::RefCell<FetchTelemetry>>,
    capture_cache_control: Option<std::rc::Rc<std::cell::RefCell<Option<String>>>>,
    cache_reload: bool,
    custom_fetch: std::rc::Rc<std::cell::RefCell<Option<js_sys::Function>>>,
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
use wasm_bindgen::{JsCast, JsValue};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_futures::JsFuture;

/// RAII wrapper around a browser `ReadableStreamDefaultReader` acquired from `Response.body`.
///
/// Automatically releases the stream lock on drop and supports CSP-safe fire-and-forget
/// cancellation (`cancel_detached`) without blocking on an idle cloned `Response` sibling (#1665).
#[cfg(target_arch = "wasm32")]
#[derive(Debug)]
pub struct WebResponseStreamReader {
    reader: JsValue,
    read_fn: js_sys::Function,
    cancel_fn: Option<js_sys::Function>,
    release_fn: Option<js_sys::Function>,
}

#[cfg(target_arch = "wasm32")]
impl WebResponseStreamReader {
    /// Acquire a `ReadableStreamDefaultReader` from a JS `Response` value's `.body`, if available.
    pub fn try_open(resp: &JsValue) -> Option<Self> {
        let body = js_sys::Reflect::get(resp, &JsValue::from_str("body")).ok()?;
        if body.is_null() || body.is_undefined() {
            return None;
        }
        let get_reader = js_sys::Reflect::get(&body, &JsValue::from_str("getReader"))
            .ok()?
            .dyn_into::<js_sys::Function>()
            .ok()?;
        let reader = get_reader.call0(&body).ok()?;
        let read_fn = js_sys::Reflect::get(&reader, &JsValue::from_str("read"))
            .ok()?
            .dyn_into::<js_sys::Function>()
            .ok()?;
        let cancel_fn = js_sys::Reflect::get(&reader, &JsValue::from_str("cancel"))
            .ok()
            .and_then(|v| v.dyn_into::<js_sys::Function>().ok());
        let release_fn = js_sys::Reflect::get(&reader, &JsValue::from_str("releaseLock"))
            .ok()
            .and_then(|v| v.dyn_into::<js_sys::Function>().ok());
        Some(Self {
            reader,
            read_fn,
            cancel_fn,
            release_fn,
        })
    }

    /// Read the next non-null `Uint8Array` chunk, or `Ok(None)` on clean EOF.
    pub async fn next_chunk(&self) -> Result<Option<js_sys::Uint8Array>, IoError> {
        loop {
            let read_promise = self
                .read_fn
                .call0(&self.reader)
                .map_err(|e| IoError::Transport(format!("ReadableStream.read() failed: {e:?}")))?
                .dyn_into::<js_sys::Promise>()
                .map_err(|_| {
                    IoError::Transport("ReadableStream.read() did not return Promise".into())
                })?;
            let chunk_obj = JsFuture::from(read_promise).await.map_err(|e| {
                IoError::Transport(format!("ReadableStream.read() rejected: {e:?}"))
            })?;
            let done = js_sys::Reflect::get(&chunk_obj, &JsValue::from_str("done"))
                .ok()
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            if done {
                return Ok(None);
            }
            let val = js_sys::Reflect::get(&chunk_obj, &JsValue::from_str("value"))
                .unwrap_or(JsValue::UNDEFINED);
            if val.is_null() || val.is_undefined() {
                continue;
            }
            return Ok(Some(js_sys::Uint8Array::new(&val)));
        }
    }

    /// CSP-safe fire-and-forget `reader.cancel()`: never blocks on an idle cloned `Response`
    /// sibling and never invokes `new Function()` (#1665).
    pub fn cancel_detached(&self) {
        if let Some(ref cancel) = self.cancel_fn
            && let Ok(p) = cancel.call0(&self.reader)
            && let Ok(promise) = p.dyn_into::<js_sys::Promise>()
        {
            wasm_bindgen_futures::spawn_local(async move {
                let _ = JsFuture::from(promise).await;
            });
        }
    }
}

#[cfg(target_arch = "wasm32")]
impl Drop for WebResponseStreamReader {
    fn drop(&mut self) {
        if let Some(release) = self.release_fn.take() {
            let _ = release.call0(&self.reader);
        }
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

    /// Read an opening header or freshness probe together with its HTTP cache policy.
    pub async fn get_range_with_cache_control(
        &self,
        uri: &str,
        len: u64,
    ) -> Result<(RangeResponse, Option<String>), IoError> {
        let mut store = self.clone();
        let header = std::rc::Rc::new(std::cell::RefCell::new(None));
        store.capture_cache_control = Some(header.clone());
        let response = store.get_range(uri, 0, len).await?;
        Ok((response, header.take()))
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

    /// Install or clear an injectable JS `fetch(input, init?) -> Promise<Response>` transport
    /// (`#1494`). Passing `None` restores the default `Window`/`WorkerGlobalScope`/`globalThis.fetch`.
    pub fn set_fetch(&self, fetch_fn: Option<js_sys::Function>) {
        *self.custom_fetch.borrow_mut() = fetch_fn;
    }

    /// Return the currently installed custom JS fetch transport, if any.
    pub fn custom_fetch(&self) -> Option<js_sys::Function> {
        self.custom_fetch.borrow().clone()
    }

    async fn fetch_request(&self, req: &web_sys::Request) -> Result<web_sys::Response, IoError> {
        use wasm_bindgen::JsCast;
        use wasm_bindgen_futures::JsFuture;

        let promise = if let Some(fetch_fn) = self.custom_fetch() {
            fetch_fn
                .call1(&wasm_bindgen::JsValue::UNDEFINED, req.as_ref())
                .map_err(|e| IoError::Transport(format!("custom fetch() threw: {e:?}")))?
                .dyn_into::<js_sys::Promise>()
                .map_err(|_| {
                    IoError::Transport("custom fetch() did not return a Promise".to_string())
                })?
        } else {
            let global = js_sys::global();
            if let Some(win) = global.dyn_ref::<web_sys::Window>() {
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
                        IoError::Transport(
                            "globalThis.fetch() did not return a Promise".to_string(),
                        )
                    })?
            } else {
                return Err(IoError::Transport(
                    "neither Window, WorkerGlobalScope, nor globalThis.fetch available".to_string(),
                ));
            }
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
        Ok(Bytes::from(u8arr.to_vec()))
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
        let content_length = resp
            .headers()
            .get("content-length")
            .ok()
            .flatten()
            .and_then(|s| s.trim().parse::<u64>().ok());
        if let Some(cl) = content_length
            && cl > max_bytes as u64
        {
            Self::cancel_response_body(resp);
            return Ok(Err((0, Some(cl))));
        }

        if let Some(reader) = WebResponseStreamReader::try_open(resp.as_ref()) {
            const MAX_INITIAL_STREAM_CAPACITY: u64 = 64 * 1024;
            let initial_cap = content_length.unwrap_or(0).min(MAX_INITIAL_STREAM_CAPACITY) as usize;
            let mut out = Vec::with_capacity(initial_cap);
            let mut total_read: u64 = 0;

            while let Some(u8arr) = reader.next_chunk().await? {
                let chunk_len = u8arr.length() as usize;
                total_read = total_read.saturating_add(chunk_len as u64);
                if out.len().saturating_add(chunk_len) > max_bytes {
                    reader.cancel_detached();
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
        let end = checked_range_end(offset, len)?;
        if let Some(local) = store.local.borrow().get(&uri_owned).cloned() {
            store.telemetry.borrow_mut().requests += 1;
            let total = local.len() as u64;
            let slice = slice_bytes_range(&local, offset, len);
            store.telemetry.borrow_mut().bytes_read += slice.len() as u64;
            return Ok(RangeResponse {
                bytes: slice,
                etag: None,
                last_modified: None,
                total_size: Some(total),
            });
        }

        let req_epoch = store.next_size_epoch();
        let end_incl = end - 1;
        let range_hdr = format!("bytes={offset}-{end_incl}");
        let redacted_url = crate::backend::redact_http_url(&uri_owned);
        let p = BrowserRangeFetch {
            uri: &uri_owned,
            redacted_url: &redacted_url,
            range_hdr: &range_hdr,
            cap: ignored_range_200_cap(len),
            validator: val_owned.as_ref(),
            signal,
        };
        let max_len = usize::try_from(len).unwrap_or(usize::MAX);
        match store
            .fetch_and_classify_range(
                &p,
                req_epoch,
                BrowserRangeMode::Strict,
                |_| crate::range_classify::ReadShape::From(offset),
                |b| {
                    if b.len() > max_len {
                        b.slice(..max_len)
                    } else {
                        b
                    }
                },
            )
            .await?
        {
            BrowserRangeOutcome::Partial { bytes, hdrs, total } => {
                if let Some(total_size) = total {
                    store.record_known_size_at(
                        &uri_owned,
                        req_epoch,
                        total_size,
                        hdrs.etag.as_deref(),
                        hdrs.last_modified.as_deref(),
                    );
                }
                Ok(RangeResponse {
                    bytes,
                    etag: hdrs.etag,
                    last_modified: hdrs.last_modified,
                    total_size: total,
                })
            }
            BrowserRangeOutcome::Full(resp) => Ok(resp),
            BrowserRangeOutcome::Unsatisfiable => Ok(RangeResponse {
                bytes: Bytes::new(),
                etag: None,
                last_modified: None,
                total_size: None,
            }),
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
            let slice = slice_bytes_suffix(&local, suffix_len);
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
        let slice_suffix = |b: Bytes| slice_bytes_suffix(&b, suffix_len);
        if let Some(known) = known_opt
            && let Some((start, end_incl)) = explicit_suffix_range(known.size, suffix_len)
        {
            let expected_len = usize::try_from(end_incl - start + 1).unwrap_or(usize::MAX);
            let range_hdr = format!("bytes={start}-{end_incl}");
            let p = BrowserRangeFetch {
                uri: &uri_owned,
                redacted_url: &redacted_url,
                range_hdr: &range_hdr,
                cap,
                validator: None,
                signal,
            };
            match store
                .fetch_and_classify_range(
                    &p,
                    req_epoch,
                    BrowserRangeMode::SuffixFastPath,
                    |status| {
                        if status == 200 {
                            crate::range_classify::ReadShape::Suffix
                        } else {
                            crate::range_classify::ReadShape::From(start)
                        }
                    },
                    slice_suffix,
                )
                .await?
            {
                BrowserRangeOutcome::Partial { bytes, hdrs, total } => {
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
                BrowserRangeOutcome::Full(resp) => return Ok(Some(resp)),
                BrowserRangeOutcome::Unsatisfiable => {}
            }
        }

        let range_hdr = format!("bytes=-{suffix_len}");
        let p = BrowserRangeFetch {
            uri: &uri_owned,
            redacted_url: &redacted_url,
            range_hdr: &range_hdr,
            cap,
            validator: None,
            signal,
        };
        match store
            .fetch_and_classify_range(
                &p,
                req_epoch,
                BrowserRangeMode::SuffixFallback,
                |_| crate::range_classify::ReadShape::Suffix,
                slice_suffix,
            )
            .await?
        {
            BrowserRangeOutcome::Unsatisfiable => Ok(None),
            BrowserRangeOutcome::Partial { bytes, hdrs, total } => {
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
            BrowserRangeOutcome::Full(resp) => Ok(Some(resp)),
        }
    }

    async fn fetch_and_classify_range(
        &self,
        p: &BrowserRangeFetch<'_>,
        req_epoch: u64,
        mode: BrowserRangeMode,
        shape: impl FnOnce(u16) -> crate::range_classify::ReadShape,
        slice_full: impl FnOnce(Bytes) -> Bytes,
    ) -> Result<BrowserRangeOutcome, IoError> {
        self.telemetry.borrow_mut().requests += 1;
        let req = self.build_request_with_signal(p.uri, "GET", Some(p.range_hdr), p.signal)?;
        let resp = self.fetch_request(&req).await?;
        if let Some(header) = &self.capture_cache_control {
            header.replace(resp.headers().get("cache-control").ok().flatten());
        }
        let hdrs = BrowserResponseHeaders::from_web_response(&resp);
        if mode != BrowserRangeMode::Strict && hdrs.status == 400 {
            self.invalidate_known_size(p.uri);
            Self::cancel_response_body(&resp);
            return Ok(BrowserRangeOutcome::Unsatisfiable);
        }
        let spec = crate::range_classify::ReadSpec {
            url_redacted: p.redacted_url,
            shape: shape(hdrs.status),
            pin: crate::range_classify::PinPolicy::VerifyEcho(p.validator),
            max_full_response_len: Some(p.cap as u64),
        };
        let head = hdrs.as_head();
        match crate::range_classify::classify_read(&spec, &head) {
            Ok(decision @ crate::range_classify::ReadDecision::Partial { total }) => {
                let expected_len = match spec.shape {
                    crate::range_classify::ReadShape::From(start) => {
                        crate::range_classify::resolve_span_extent(
                            decision,
                            &head,
                            start,
                            u64::MAX,
                            p.cap as u64,
                            p.redacted_url,
                        )?
                        .expected_body_len()
                    }
                    _ => head.content_length,
                };
                let bytes = Self::read_response_bytes(&resp).await?;
                self.telemetry.borrow_mut().bytes_read += bytes.len() as u64;
                if let Some(expected) = expected_len
                    && bytes.len() as u64 != expected
                {
                    return Err(IoError::Transport(format!(
                        "206 body length mismatch for {}: expected {expected} bytes, received {}",
                        p.redacted_url,
                        bytes.len()
                    )));
                }
                Ok(BrowserRangeOutcome::Partial { bytes, hdrs, total })
            }
            Ok(crate::range_classify::ReadDecision::Full) => {
                let bytes = match Self::read_response_bytes_bounded(&resp, p.cap).await? {
                    Ok(b) => b,
                    Err((transferred, _cl)) => {
                        self.telemetry.borrow_mut().bytes_read += transferred;
                        return Err(IoError::RangeNotSupported {
                            url: p.redacted_url.to_string(),
                        });
                    }
                };
                let total_size = bytes.len() as u64;
                self.record_known_size_at(
                    p.uri,
                    req_epoch,
                    total_size,
                    hdrs.etag.as_deref(),
                    hdrs.last_modified.as_deref(),
                );
                // Count ALL bytes transferred on the 200 OK response, not just the sliced subset (#1383).
                self.telemetry.borrow_mut().bytes_read += total_size;
                Ok(BrowserRangeOutcome::Full(RangeResponse {
                    bytes: slice_full(bytes),
                    etag: hdrs.etag,
                    last_modified: hdrs.last_modified,
                    total_size: Some(total_size),
                }))
            }
            Ok(crate::range_classify::ReadDecision::Unsatisfiable) => {
                self.invalidate_known_size(p.uri);
                Self::cancel_response_body(&resp);
                Ok(BrowserRangeOutcome::Unsatisfiable)
            }
            Ok(crate::range_classify::ReadDecision::Retryable) => {
                Self::cancel_response_body(&resp);
                Err(IoError::HttpStatus {
                    status: hdrs.status,
                    url: p.redacted_url.to_string(),
                })
            }
            Err(IoError::RangeNotSupported { .. })
                if mode == BrowserRangeMode::SuffixFallback && hdrs.status == 206 =>
            {
                Self::cancel_response_body(&resp);
                Ok(BrowserRangeOutcome::Unsatisfiable)
            }
            Err(err) => {
                if hdrs.status == 412
                    || hdrs.status == 416
                    || matches!(err, IoError::SourceChanged { .. })
                {
                    self.invalidate_known_size(p.uri);
                }
                Self::cancel_response_body(&resp);
                Err(err)
            }
        }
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
        let resp = self.fetch_request(&req).await?;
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
            let local = check_bytes_capped(local, max_bytes)?;
            store.telemetry.borrow_mut().bytes_read += local.len() as u64;
            return Ok(local);
        }
        store.telemetry.borrow_mut().requests += 1;
        let req = store.build_request_with_signal(&uri_owned, "GET", None, signal)?;
        let resp = self.fetch_request(&req).await?;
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
        if self.max_bytes > 0 {
            self.max_bytes.saturating_sub(self.bytes_read)
        } else {
            u64::MAX
        }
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
    pub fn from_full_bytes(uri: String, tail: Bytes, validator: Option<RemoteValidator>) -> Self {
        let file_size = tail.len() as u64;
        Self {
            uri,
            file_size,
            tail,
            tail_start: 0,
            validator,
        }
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
        let eff_suffix = budget
            .as_deref()
            .map_or(suffix_len, |b| suffix_len.min(b.remaining()));
        let suffix_res = match store.get_suffix(uri, eff_suffix).await {
            Ok(opt) => opt,
            Err(e) if e.kind() == cogzilla_rt::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e),
        };
        if let Some(rr) = suffix_res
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
            if file_size < min_file_size {
                return Err(IoError::InvalidZone(format!(
                    "file too small ({file_size} bytes)"
                )));
            }
            let tail_start = file_size.saturating_sub(rr.bytes.len() as u64);
            return Ok(Some(Self {
                uri: uri.to_string(),
                file_size,
                tail: rr.bytes,
                tail_start,
                validator,
            }));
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
                return Err(IoError::InvalidZone(format!(
                    "file too small ({file_size} bytes)"
                )));
            }
            let cap = budget
                .as_deref()
                .map_or(suffix_len, |b| suffix_len.min(b.remaining()));
            let len = file_size.min(cap);
            let tail_start = file_size.saturating_sub(len);
            let rr = store
                .get_range_validated(uri, tail_start, len, validator.as_ref())
                .await?;
            if let Some(b) = budget.as_deref_mut() {
                b.record(rr.bytes.len() as u64)?;
            }
            if rr.total_size.is_none_or(|t| t == file_size) && rr.bytes.len() as u64 == len {
                if validator.is_none() {
                    validator = RemoteValidator::from_response(&rr);
                }
                return Ok(Some(Self {
                    uri: uri.to_string(),
                    file_size,
                    tail: rr.bytes,
                    tail_start,
                    validator,
                }));
            }
            if attempt + 1 >= MAX_ATTEMPTS {
                return Err(IoError::SourceChanged {
                    url: crate::redact_http_url(uri),
                });
            }
        }
        unreachable!()
    }

    fn slice_cached(&self, start: u64, len: u64) -> Option<Bytes> {
        let end = start.saturating_add(len);
        (start >= self.tail_start && end <= self.file_size).then(|| {
            let (s, e) = (
                (start - self.tail_start) as usize,
                (end - self.tail_start) as usize,
            );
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

        if uncached_ranges
            .iter()
            .all(|&(_, len)| u32::try_from(len).is_ok())
        {
            let reqs: Vec<TileByteReq> = uncached_ranges
                .iter()
                .enumerate()
                .map(|(slot, &(offset, len))| TileByteReq {
                    slot,
                    offset,
                    len: len as u32,
                })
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
mod tests;
