//! Core async Zarr store and virtual chunk resolution traits.
//!
//! Leaf module shared by `hierarchy`, `virtual_store`, `sharding`, `kerchunk`,
//! `icechunk`, `reader`, and `geo`.

use std::sync::Arc;

use cogzilla_raster::ByteRange;
use futures_util::stream::{self, StreamExt};

use crate::ZarrError;

/// Suffix byte payload paired with the total object size in bytes.
pub type SuffixWithSize = (Vec<u8>, u64);
/// Byte range payload paired with an optional object revision validator.
pub type RangeWithValidator = (Vec<u8>, Option<String>);
/// Start index bytes (or the entire shard), object size when known, and revision validator.
pub type ShardIndexPrefix = (Vec<u8>, Option<u64>, Option<String>);
/// Suffix byte payload paired with total object size and an optional object revision validator.
pub type SuffixWithSizeAndValidator = (Vec<u8>, u64, Option<String>);

/// A single manifest target read. External URIs must not be joined to the store root.
#[derive(Debug, Clone, Copy)]
pub enum ExternalRead {
    Whole { max_bytes: usize },
    Range { offset: u64, len: u64 },
    Suffix(u64),
}

/// Revision and size metadata observed with an external payload.
#[derive(Debug)]
pub struct ExternalResponse {
    pub bytes: Vec<u8>,
    pub total_size: Option<u64>,
    pub validator: Option<String>,
    /// Modification time in whole Unix seconds for Icechunk checksum_last_modified.
    pub last_modified_secs: Option<u64>,
}

/// Monotonic generation of a Parquet reference table revalidation.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct RefsGeneration(pub u64);

/// Decoded native-endian N-D chunk payload paired with an optional source revision validator
/// (e.g. shard object `ETag` / `Last-Modified` / `fs:` stamp).
#[derive(Debug)]
pub struct ValidatedChunkEntry {
    pub payload: Vec<u8>,
    pub validator: Option<String>,
    // One replaceable plane per validated payload. Reserve its maximum weight at
    // insertion so changing slices or masks never grows an existing LRU entry.
    pub(crate) band: std::sync::Mutex<Option<crate::reader::CachedBand>>,
    pub(crate) band_bytes: usize,
}

impl Clone for ValidatedChunkEntry {
    fn clone(&self) -> Self {
        Self {
            band_bytes: self.band_bytes,
            ..Self::new(self.payload.clone(), self.validator.clone())
        }
    }
}

impl PartialEq for ValidatedChunkEntry {
    fn eq(&self, other: &Self) -> bool {
        self.payload == other.payload && self.validator == other.validator
    }
}

impl Eq for ValidatedChunkEntry {}

impl ValidatedChunkEntry {
    pub fn new(payload: Vec<u8>, validator: Option<String>) -> Self {
        Self {
            payload,
            validator,
            band: Default::default(),
            band_bytes: 0,
        }
    }

    pub fn unvalidated(payload: Vec<u8>) -> Self {
        Self::new(payload, None)
    }

    /// Byte weight used for decoded-chunk cache accounting.
    pub fn byte_len(&self) -> u64 {
        (self.payload.len() as u64)
            .saturating_add(self.band_bytes as u64)
            .saturating_add(self.validator.as_ref().map_or(0, |v| v.len() as u64))
    }
}

/// Terminal outcome of an in-flight decoded chunk singleflight shared across concurrent callers.
#[derive(Debug, Clone)]
pub enum DecodedFlightResult {
    /// Chunk (or extracted 2-D plane) was fetched and decoded successfully.
    Ready(Arc<ValidatedChunkEntry>),
    /// Chunk is an unwritten hole (absent from store or shard sentinel), carrying the observed
    /// shard validator (when sharded) so followers reconcile revision transitions (#1703).
    Missing { validator: Option<String> },
    /// Leader fetch or decode failed; waiters should retry independently.
    Failed,
}

/// Leader handle for an active decoded-chunk singleflight slot.
///
/// Calling [`Self::finish`] publishes `Ready` entries into the decoded cache (if the cache epoch
/// has not advanced) and wakes all waiting followers. Dropping without calling `finish` detaches
/// the flight and wakes followers with `None` so they re-claim cleanly.
pub trait DecodedChunkFlightLeader: MaybeSend + MaybeSync {
    fn finish(self: Box<Self>, result: DecodedFlightResult);
}

/// Classification of one key returned by [`ZarrStore::claim_decoded_chunks_at`].
pub enum DecodedChunkClaim<'a> {
    /// Already present in the decoded-chunk cache.
    Hit(Arc<ValidatedChunkEntry>),
    /// Caller is elected leader responsible for fetching, decoding, and finishing this key.
    Owner(Box<dyn DecodedChunkFlightLeader + 'a>),
    /// Another concurrent caller is fetching/decoding this key; await the future for its outcome
    /// (`None` if the leader was cancelled before publishing).
    Follower(BoxFuture<'static, Option<DecodedFlightResult>>),
}

impl std::fmt::Debug for DecodedChunkClaim<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Hit(entry) => f.debug_tuple("Hit").field(&entry.payload.len()).finish(),
            Self::Owner(_) => f.write_str("Owner(..)"),
            Self::Follower(_) => f.write_str("Follower(..)"),
        }
    }
}

/// Composable token pinning decoded-chunk cache lookups and publications to both the backing
/// cache clear epoch and any mutable virtual reference generation.
///
/// Captured once via [`ZarrStore::decoded_chunk_token`] before lookup, fetch, and decode, then
/// passed to [`ZarrStore::get_decoded_chunk_at`] / [`ZarrStore::put_decoded_chunk_at`] on the
/// same store handle.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct DecodedChunkToken {
    /// Backing decoded-chunk cache clear epoch.
    pub clear_epoch: u64,
    /// Optional Parquet reference generation when reading through a Parquet reference store.
    pub refs_generation: Option<RefsGeneration>,
}

pub use cogzilla_rt::{BoxFuture, MaybeSend, MaybeSync, is_local_or_non_remote_uri};

/// Resolved backing location of a logical Zarr chunk key (or shard object).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChunkLocation {
    /// Normal Zarr store key relative to the store root.
    StoreKey(String),
    /// Inline bytes embedded directly inside a manifest (`base64:` / small literal strings).
    Inline(Vec<u8>),
    /// Byte slice `[offset .. offset + length)` inside an external URI or local path.
    ByteRange {
        uri: Arc<str>,
        offset: u64,
        length: u64,
    },
    /// Entire external object (`[uri]` reference in Kerchunk v1).
    WholeObject { uri: Arc<str> },
}

/// Batched payloads in key order, with `None` for unwritten chunks.
pub type ChunkBatch = Vec<Option<Vec<u8>>>;

/// Async resolver translating logical Zarr keys (e.g. `"temp/0.0"` or `"0/c/0/0"`) into
/// [`ChunkLocation`]s.
pub trait VirtualChunkResolver: MaybeSend + MaybeSync {
    fn resolve_chunk<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<Option<ChunkLocation>, ZarrError>>;

    /// Let a manifest reader keep private conditions (such as Icechunk checksums)
    /// attached to each read. Bare chunk locations cannot represent those conditions.
    fn read_chunks<'a>(
        &'a self,
        _keys: &'a [String],
        _concurrency: usize,
    ) -> Option<BoxFuture<'a, Result<ChunkBatch, ZarrError>>> {
        None
    }

    /// Batch resolution hook allowing stores (e.g. Kerchunk Parquet, Icechunk) to deduplicate
    /// footer/manifest/row-group reads across all keys in a single window fetch.
    fn resolve_chunks<'a>(
        &'a self,
        keys: &'a [String],
    ) -> BoxFuture<'a, Result<Vec<Option<ChunkLocation>>, ZarrError>> {
        Box::pin(async move {
            let fetched: Vec<Result<(usize, Option<ChunkLocation>), ZarrError>> =
                stream::iter(0..keys.len())
                    .map(|slot| async move {
                        let loc = self.resolve_chunk(&keys[slot]).await?;
                        Ok((slot, loc))
                    })
                    .buffer_unordered(16)
                    .collect()
                    .await;
            let mut out = vec![None; keys.len()];
            for item in fetched {
                let (slot, loc) = item?;
                out[slot] = loc;
            }
            Ok(out)
        })
    }
}

/// Return `offset + len`, or the `range {offset}+{len} overflows u64` I/O error for `key`.
pub(crate) fn checked_range_end(key: &str, offset: u64, len: u64) -> Result<u64, ZarrError> {
    offset.checked_add(len).ok_or_else(|| ZarrError::Io {
        key: key.to_string(),
        message: format!("range {offset}+{len} overflows u64"),
    })
}

/// Convert `(offset, len)` ranges into half-open `(offset, end)` spans, rejecting `u64` overflow.
fn checked_spans(key: &str, ranges: &[(u64, u64)]) -> Result<Vec<(u64, u64)>, ZarrError> {
    let mut spans = Vec::with_capacity(ranges.len());
    for &(offset, len) in ranges {
        spans.push((offset, checked_range_end(key, offset, len)?));
    }
    Ok(spans)
}

/// Fetch `spans` with bounded concurrency, returning results in span order.
async fn fetch_spans_buffered<'a, F>(
    spans: Vec<(u64, u64)>,
    fetch: F,
) -> Result<Vec<Option<Vec<u8>>>, ZarrError>
where
    F: FnMut((u64, u64)) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>>,
{
    const DEFAULT_RANGE_CONCURRENCY: usize = 4;
    let len = spans.len();
    let mut results = stream::iter(spans)
        .map(fetch)
        .buffered(DEFAULT_RANGE_CONCURRENCY);
    let mut out = Vec::with_capacity(len);
    while let Some(res) = results.next().await {
        out.push(res?);
    }
    Ok(out)
}

/// Normalize a local path or `file://` URI into a plain OS path string.
/// Returns `Err` for non-local `file://host/...` URIs.
pub(crate) fn local_path_from_uri(uri: &str) -> Result<&str, ZarrError> {
    if let Some(rest) = uri.strip_prefix("file://") {
        if rest.starts_with("localhost/") {
            Ok(&rest["localhost".len()..])
        } else if rest == "localhost" {
            Ok("/")
        } else if rest.starts_with('/') {
            Ok(rest)
        } else {
            Err(ZarrError::Forbidden(uri.to_string()))
        }
    } else {
        Ok(uri)
    }
}

/// Suffix slice returned by [`ZarrStore::get_shard_index_tail`], covering `[start..total_size)`
/// where the last `index_bytes` hold the encoded shard index and any leading bytes are
/// speculatively fetched shard payload bytes, paired with an optional object revision validator
/// (e.g. HTTP `ETag`/`Last-Modified` or local `fs:` stamp) captured atomically with the index.
#[derive(Debug, Clone)]
pub struct ShardIndexTail {
    pub raw: Vec<u8>,
    pub start: u64,
    pub total_size: u64,
    pub validator: Option<String>,
}

impl ShardIndexTail {
    /// Tail holding exactly the bytes of a suffix read.
    pub fn from_suffix((raw, total_size, validator): SuffixWithSizeAndValidator) -> Self {
        Self {
            start: total_size.saturating_sub(raw.len() as u64),
            raw,
            total_size,
            validator,
        }
    }
}

/// Minimal async key-value store abstraction for Zarr metadata and chunk reads.
///
/// `cogzilla-zarr` does not own HTTP/S3/GCS/Azure transport; callers can pass an implementation
/// backed by `cogzilla-io`, while local workloads and tests can use
/// [`crate::hierarchy::MemoryStore`] or [`crate::hierarchy::FsStore`].
pub trait ZarrStore: MaybeSend + MaybeSync {
    /// Fetch raw bytes at `key` (relative to the store root, forward-slash separated, no leading
    /// `/`). Returns `Ok(None)` when the key does not exist.
    fn get<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>>;

    /// Fetch a whole object and any validator observed with these exact bytes.
    fn get_with_validator<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<Option<RangeWithValidator>, ZarrError>> {
        Box::pin(async move { Ok(self.get(key).await?.map(|bytes| (bytes, None))) })
    }

    /// Fetch raw bytes for an already-resolved [`ChunkLocation::StoreKey`] without re-running
    /// [`VirtualChunkResolver`] lookup.
    ///
    /// Default delegates to [`Self::get`]; virtual wrappers override this to read directly from
    /// their backing store so `A -> StoreKey("B")` does not re-resolve `B` through the manifest.
    fn get_resolved_store_key<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        self.get(key)
    }

    /// Fetch half-open byte range `[start..end)` of `key`. Default falls back to `get(key)` and slices.
    ///
    /// Note: takes half-open `[start, end)` bounds (unlike `cogzilla_io::ByteStore::get_range`,
    /// which takes `(offset, len)`). Prefer [`Self::get_byte_range`] with [`ByteRange`] to avoid
    /// mixing up the two conventions.
    fn get_range<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        Box::pin(async move {
            let Some(all) = self.get(key).await? else {
                return Ok(None);
            };
            let s = usize::try_from(start).unwrap_or(all.len());
            let e = usize::try_from(end).unwrap_or(all.len());
            if s > e || e > all.len() {
                return Err(ZarrError::Io {
                    key: key.to_string(),
                    message: format!("range {start}..{end} out of bounds for len {}", all.len()),
                });
            }
            Ok(Some(all[s..e].to_vec()))
        })
    }

    /// Fetch a typed half-open [`ByteRange`] (`[range.start, range.end)`) of `key`.
    ///
    /// Zero-overhead default helper around [`Self::get_range`] that eliminates ambiguity between
    /// half-open `[start, end)` bounds and `(offset, len)` pairs.
    fn get_byte_range<'a>(
        &'a self,
        key: &'a str,
        range: ByteRange,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        self.get_range(key, range.start, range.end)
    }

    /// Fetch byte range `[start..end)` of `key`, optionally returning an object revision
    /// validator captured alongside the bytes. Default delegates to [`Self::get_range`].
    fn get_range_with_validator<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
    ) -> BoxFuture<'a, Result<Option<RangeWithValidator>, ZarrError>> {
        Box::pin(async move { Ok(self.get_range(key, start, end).await?.map(|b| (b, None))) })
    }

    /// Fetch byte range `[start..end)` of `key`, verifying that the backing object still matches
    /// `validator` when supported and returning [`ZarrError::SourceChanged`] on revision mismatch.
    fn get_range_validated<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
        validator: Option<&'a str>,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        let Some(expected) = validator else {
            return self.get_range(key, start, end);
        };
        Box::pin(async move {
            let Some((bytes, observed)) = self.get_range_with_validator(key, start, end).await?
            else {
                return Ok(None);
            };
            if observed.as_deref() != Some(expected) {
                return Err(ZarrError::SourceChanged {
                    key: key.to_string(),
                });
            }
            Ok(Some(bytes))
        })
    }

    /// Validator-aware typed [`ByteRange`] fetch, delegating to [`Self::get_range_validated`].
    fn get_byte_range_validated<'a>(
        &'a self,
        key: &'a str,
        range: ByteRange,
        validator: Option<&'a str>,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        self.get_range_validated(key, range.start, range.end, validator)
    }

    /// Return the byte length of `key`, or `Ok(None)` if missing.
    fn size<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<u64>, ZarrError>> {
        Box::pin(async move { Ok(self.get(key).await?.map(|b| b.len() as u64)) })
    }

    /// Fetch the leading index of a shard. Prefer the size and validator from the same
    /// response as the bytes. Stores without range support may return the entire shard.
    fn get_shard_index_prefix<'a>(
        &'a self,
        key: &'a str,
        index_bytes: u64,
    ) -> BoxFuture<'a, Result<Option<ShardIndexPrefix>, ZarrError>> {
        Box::pin(async move {
            let Some((bytes, validator)) =
                self.get_range_with_validator(key, 0, index_bytes).await?
            else {
                return Ok(None);
            };
            Ok(Some((bytes, self.size(key).await?, validator)))
        })
    }

    /// Whether a decoded inner chunk is consistent with the last observed start index.
    /// Stores without a shared prefix revision cache only reconcile within each window.
    fn shard_prefix_matches(&self, _key: &str, _validator: Option<&str>) -> bool {
        true
    }

    /// Fetch the last `suffix_bytes` of `key` AND return `(bytes, total_size)` in a single
    /// round-trip when supported (e.g. HTTP/S3 `Range: bytes=-N` + `Content-Range`).
    /// Clamps `start = total_size.saturating_sub(suffix_bytes)` when the object is smaller than
    /// `suffix_bytes`.
    fn get_suffix_with_size<'a>(
        &'a self,
        key: &'a str,
        suffix_bytes: u64,
    ) -> BoxFuture<'a, Result<Option<SuffixWithSize>, ZarrError>> {
        Box::pin(async move {
            let Some(total_size) = self.size(key).await? else {
                return Ok(None);
            };
            let start = total_size.saturating_sub(suffix_bytes);
            let Some(raw) = self.get_range(key, start, total_size).await? else {
                return Ok(None);
            };
            Ok(Some((raw, total_size)))
        })
    }

    /// Fetch the last `suffix_bytes` of `key` together with `total_size` and an optional object
    /// revision validator. Default delegates to [`Self::get_suffix_with_size`].
    fn get_suffix_with_size_and_validator<'a>(
        &'a self,
        key: &'a str,
        suffix_bytes: u64,
    ) -> BoxFuture<'a, Result<Option<SuffixWithSizeAndValidator>, ZarrError>> {
        Box::pin(async move {
            Ok(self
                .get_suffix_with_size(key, suffix_bytes)
                .await?
                .map(|(raw, total_size)| (raw, total_size, None)))
        })
    }

    /// Fetch the trailing shard index (`index_bytes`) and optionally a bounded speculative tail of
    /// payload bytes in a single round-trip when `demanded_chunks` / `total_inner_chunks` /
    /// `uncompressed_shard_bytes` warrants it, together with an optional object revision validator
    /// captured atomically with the shard index. Default delegates to
    /// [`Self::get_suffix_with_size_and_validator`] for the exact `index_bytes`.
    fn get_shard_index_tail<'a>(
        &'a self,
        key: &'a str,
        index_bytes: u64,
        _demanded_chunks: usize,
        _total_inner_chunks: usize,
        _uncompressed_shard_bytes: u64,
    ) -> BoxFuture<'a, Result<Option<ShardIndexTail>, ZarrError>> {
        Box::pin(async move {
            let suffix = self
                .get_suffix_with_size_and_validator(key, index_bytes)
                .await?;
            Ok(suffix.map(ShardIndexTail::from_suffix))
        })
    }

    /// Fetch multiple `(offset, length)` byte ranges from a single store `key` in caller order.
    /// Remote backends override this to coalesce adjacent column/chunk reads into fewer HTTP GETs.
    fn get_ranges_for_key<'a>(
        &'a self,
        key: &'a str,
        ranges: &'a [(u64, u64)],
    ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
        Box::pin(async move {
            let spans = checked_spans(key, ranges)?;
            fetch_spans_buffered(spans, |(offset, end)| self.get_range(key, offset, end)).await
        })
    }

    /// Validator-aware variant of [`Self::get_ranges_for_key`].
    ///
    /// When `validator` is `Some(_)`, backends that support revision validation verify the object
    /// matches `validator` and return [`ZarrError::SourceChanged`] if it changed concurrently.
    fn get_ranges_for_key_validated<'a>(
        &'a self,
        key: &'a str,
        ranges: &'a [(u64, u64)],
        validator: Option<&'a str>,
    ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
        let Some(val) = validator else {
            return self.get_ranges_for_key(key, ranges);
        };
        Box::pin(async move {
            let spans = checked_spans(key, ranges)?;
            fetch_spans_buffered(spans, |(offset, end)| {
                self.get_range_validated(key, offset, end, Some(val))
            })
            .await
        })
    }

    /// List immediate child directory/node names under `prefix` (empty string `""` for the store
    /// root). Returns `Ok(None)` when the backend does not support directory listing (e.g. plain
    /// HTTP without an index).
    fn list_dir<'a>(
        &'a self,
        _prefix: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<String>>, ZarrError>> {
        Box::pin(async { Ok(None) })
    }

    /// List object/entry names (relative to `prefix`, sorted lexicographically, capped at
    /// `max_keys`) including leaf objects/files (used for Icechunk branch sequence resolution
    /// under `refs/branch.<name>/`).
    fn list_prefix_objects<'a>(
        &'a self,
        _prefix: &'a str,
        _max_keys: usize,
    ) -> BoxFuture<'a, Result<Option<Vec<String>>, ZarrError>> {
        Box::pin(async { Ok(None) })
    }

    /// Optional resolver for virtual Zarr stores (Kerchunk, Icechunk) translating logical chunk
    /// keys to inline bytes, store keys, or external byte ranges.
    fn virtual_resolver(&self) -> Option<&dyn VirtualChunkResolver> {
        None
    }

    /// Whether missing root keys indicate a missing remote prefix. An opened virtual
    /// manifest already exists, even when it came from a remote origin.
    fn is_remote_store(&self) -> bool {
        false
    }

    /// Whether external references must follow remote-origin restrictions, including
    /// through virtual store wrappers.
    fn has_remote_origin(&self) -> bool {
        self.is_remote_store()
    }

    /// Whether this store has an active decoded-chunk cache. Callers skip key formatting and
    /// `Arc<Vec<u8>>` wrapping on cache misses when this returns `false`.
    fn has_decoded_chunk_cache(&self) -> bool {
        false
    }

    /// Capture a [`DecodedChunkToken`] for decoded-chunk cache lookups and publications on this
    /// store handle.
    ///
    /// Readers capture this token ONCE before lookup + fetch + decode, and pass it to
    /// [`Self::get_decoded_chunk_at`] / [`Self::put_decoded_chunk_at`] on the same store handle so
    /// neither a cache clear nor a concurrent reference-table revalidation can publish stale data
    /// into a cleared cache or newer revision.
    fn decoded_chunk_token(&self) -> DecodedChunkToken {
        DecodedChunkToken::default()
    }

    /// Look up an already-decoded native-endian N-D chunk entry pinned to `token` (obtained from
    /// [`Self::decoded_chunk_token`] on this store handle).
    ///
    /// Returns `None` on miss, stale token, or when decoded-chunk caching is disabled.
    fn get_decoded_chunk_at(
        &self,
        _key: &str,
        _token: DecodedChunkToken,
    ) -> Option<Arc<ValidatedChunkEntry>> {
        None
    }

    /// Cache a decoded native-endian N-D chunk entry pinned to `token` (obtained from
    /// [`Self::decoded_chunk_token`] on this store handle). Implementations must skip publication
    /// if the store's current clear epoch or reference generation no longer matches `token`.
    fn put_decoded_chunk_at(
        &self,
        _key: &str,
        _token: DecodedChunkToken,
        _entry: Arc<ValidatedChunkEntry>,
    ) {
    }

    /// Convenience wrapper that captures [`Self::decoded_chunk_token`] and calls
    /// [`Self::get_decoded_chunk_at`].
    fn get_decoded_chunk(&self, key: &str) -> Option<Arc<ValidatedChunkEntry>> {
        self.get_decoded_chunk_at(key, self.decoded_chunk_token())
    }

    /// Convenience wrapper that captures [`Self::decoded_chunk_token`] and calls
    /// [`Self::put_decoded_chunk_at`].
    fn put_decoded_chunk(&self, key: &str, entry: Arc<ValidatedChunkEntry>) {
        self.put_decoded_chunk_at(key, self.decoded_chunk_token(), entry);
    }

    /// Atomically classify `keys` against the decoded-chunk cache and active in-flight decodes
    /// pinned to `token` so overlapping concurrent requests fetch and decode each chunk once.
    ///
    /// Returns `None` when the store does not support decoded-chunk singleflight (or when
    /// `token` is stale), in which case callers fall back to [`Self::get_decoded_chunk_at`] /
    /// [`Self::put_decoded_chunk_at`].
    fn claim_decoded_chunks_at<'a>(
        &'a self,
        _keys: &[String],
        _token: DecodedChunkToken,
    ) -> Option<Vec<DecodedChunkClaim<'a>>> {
        None
    }

    /// Pre-flight SSRF & allowlist check for an external URI resolved from a virtual manifest.
    fn check_external_uri(&self, uri: &str) -> Result<(), ZarrError> {
        if self.has_remote_origin() && is_local_or_non_remote_uri(uri) {
            return Err(ZarrError::Forbidden(uri.to_string()));
        }
        Ok(())
    }

    /// Read an external object with any revision observed during the read.
    /// Backends with separate external transports should capture that transport's
    /// validator here. Never infer a revision from an unrelated metadata probe.
    fn get_external_with_validator<'a>(
        &'a self,
        uri: &'a str,
        request: ExternalRead,
    ) -> BoxFuture<'a, Result<Option<ExternalResponse>, ZarrError>> {
        Box::pin(async move {
            self.check_external_uri(uri)?;
            let response = match request {
                ExternalRead::Whole { max_bytes } => self
                    .get_external_object(uri, max_bytes)
                    .await?
                    .map(|bytes| (Some(bytes.len() as u64), bytes)),
                ExternalRead::Range { offset, len } => self
                    .get_external_ranges(uri, &[(offset, len)])
                    .await?
                    .pop()
                    .flatten()
                    .map(|bytes| (None, bytes)),
                ExternalRead::Suffix(n) => self
                    .get_external_suffix_with_size(uri, n)
                    .await?
                    .map(|(bytes, total)| (Some(total), bytes)),
            };
            Ok(response.map(|(total_size, bytes)| ExternalResponse {
                bytes,
                total_size,
                validator: None,
                last_modified_secs: None,
            }))
        })
    }

    /// Fetch multiple `(offset, length)` byte ranges from an external `uri` in caller order.
    fn get_external_ranges<'a>(
        &'a self,
        uri: &'a str,
        ranges: &'a [(u64, u64)],
    ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
        Box::pin(async move {
            self.check_external_uri(uri)?;
            let mut out = Vec::with_capacity(ranges.len());
            for &(offset, len) in ranges {
                let end = offset.checked_add(len).ok_or_else(|| ZarrError::Codec {
                    codec: "byte_range".into(),
                    chunk_key: uri.to_string(),
                    detail: format!("byte range {offset}+{len} overflows u64"),
                })?;
                out.push(self.get_range(uri, offset, end).await?);
            }
            Ok(out)
        })
    }

    /// Read the last `n` bytes of an external URI, with its full size.
    ///
    /// The default implementation is a small-object fallback bounded by
    /// [`crate::MAX_DECODED_CHUNK_BYTES`]; stores that support byte-range reads on large external
    /// objects (e.g. `FsStore`, `ByteStore`, `VirtualStore`) override this directly.
    fn get_external_suffix_with_size<'a>(
        &'a self,
        uri: &'a str,
        n: u64,
    ) -> BoxFuture<'a, Result<Option<SuffixWithSize>, ZarrError>> {
        Box::pin(async move {
            self.check_external_uri(uri)?;
            let Some(mut bytes) = self
                .get_external_object(uri, crate::MAX_DECODED_CHUNK_BYTES)
                .await?
            else {
                return Ok(None);
            };
            let total = bytes.len() as u64;
            let start = bytes
                .len()
                .saturating_sub(usize::try_from(n).unwrap_or(usize::MAX));
            Ok(Some((bytes.split_off(start), total)))
        })
    }

    /// Fetch an entire external object `uri` up to `max_bytes`.
    fn get_external_object<'a>(
        &'a self,
        uri: &'a str,
        max_bytes: usize,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        Box::pin(async move {
            self.check_external_uri(uri)?;
            match self.get(uri).await? {
                Some(bytes) if bytes.len() > max_bytes => Err(ZarrError::ChunkTooLarge {
                    chunk_key: uri.to_string(),
                    bytes: bytes.len(),
                    cap: max_bytes,
                }),
                other => Ok(other),
            }
        })
    }
}

#[cfg(test)]
mod tests;
